r"""
model.py - the squad + XI optimisation model (problem definition and exact solvers).

TWO STAGES, ONE ILP
  x_i = 1  player i is BOUGHT at the auction (squad)
  y_i = 1  player i PLAYS in the XI,           y_i <= x_i

  maximize   sum rating_i*y_i  +  RHO * sum rating_i*(x_i - y_i)
             \_____ XI value __/    \________ bench value ______/

  AUCTION (squad)                                MATCH DAY (XI)
    price . x <= P  (purse, crore)                 sum y = 11
    18 <= sum x <= 25                              overseas . y <= 4
    overseas . x <= 8                              keepers . y  >= 1
    keepers . x  >= 2                              batting options . y >= 5
    batting options . x >= 8                       bowling options . y >= 5
    bowling options . x >= 8

  "batting option" = Batter, Wicketkeeper or All-Rounder
  "bowling option" = Bowler or All-Rounder       (an all-rounder counts for both)
  RHO is a stopgap bench weight.  With no uncertainty a bench player never
  plays, so without RHO the model would buy the cheapest legal bench.  The
  later scenario (injury) model replaces RHO with real recourse value.

CONTENTS
  Problem            arrays for one candidate pool + the rule parameters
  evaluate()         independent feasibility + objective check (used on EVERY solver's output)
  best_xi()          exact best XI inside a given squad, by dynamic programming
  build_lp()         the joint ILP as matrices (shared by LP relaxation, B&B, scipy MILP)
  solve_pulp()       exact ILP / LP relaxation with PuLP (readable, gives shadow prices)
  solve_milp()       exact ILP with scipy HiGHS (cross-check, no extra install)
  lp_relaxation()    LP bound + shadow prices with scipy
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import config as C

# ---- rules not in config.py (this is the revised plan) ---------------------
RHO = 0.25                   # bench weight (stopgap, see above)
SQUAD_MIN_KEEPERS = 2
SQUAD_MIN_BAT = 8
SQUAD_MIN_BOWL = 8
XI_MIN_KEEPERS = 1
XI_MIN_BAT = 5
XI_MIN_BOWL = 5
BAT_ROLES = {"Batter", "Wicketkeeper", "All-Rounder"}
BOWL_ROLES = {"Bowler", "All-Rounder"}


# ---------------------------------------------------------------------------
# Problem container
# ---------------------------------------------------------------------------
@dataclass
class Problem:
    name: np.ndarray
    team: np.ndarray
    role: np.ndarray
    price: np.ndarray        # crore
    rating: np.ndarray       # expected runs above average over a season
    sd: np.ndarray           # rating uncertainty (used by later layers)
    overseas: np.ndarray     # 0/1
    keeper: np.ndarray       # 0/1
    bat: np.ndarray          # 0/1 batting option
    bowl: np.ndarray         # 0/1 bowling option
    purse: float = C.PURSE_CR
    rho: float = RHO

    @property
    def n(self) -> int:
        return len(self.price)

    def subset(self, idx) -> "Problem":
        idx = np.asarray(idx)
        return replace(self, **{f: getattr(self, f)[idx] for f in
                                ("name", "team", "role", "price", "rating", "sd",
                                 "overseas", "keeper", "bat", "bowl")})

    @classmethod
    def from_frame(cls, df: pd.DataFrame, purse: float = C.PURSE_CR, rho: float = RHO):
        role = df["role"].to_numpy()
        return cls(
            name=df["player"].to_numpy(), team=df["team"].to_numpy(), role=role,
            price=df["price_cr"].to_numpy(float), rating=df["rating"].to_numpy(float),
            sd=(df["rating_sd"].to_numpy(float) if "rating_sd" in df else np.zeros(len(df))),
            overseas=df["is_overseas"].to_numpy(int),
            keeper=(role == "Wicketkeeper").astype(int),
            bat=np.isin(role, list(BAT_ROLES)).astype(int),
            bowl=np.isin(role, list(BOWL_ROLES)).astype(int),
            purse=purse, rho=rho)


def load_pool(year: int = 2025, purse: float = C.PURSE_CR, rho: float = RHO, verbose=True) -> Problem:
    f = C.PROCESSED / f"players_{year}.csv"
    if not f.exists():
        f = C.PROCESSED / "players.csv"
    df = pd.read_csv(f)
    bad = df[(df.role == "Unknown") | df.price_cr.isna() | df.rating.isna()]
    if verbose and len(bad):
        print(f"[pool] dropping {len(bad)} of {len(df)} players (role Unknown / missing price or rating): "
              + ", ".join(bad.player.head(12)) + (" ..." if len(bad) > 12 else ""))
    df = df.drop(bad.index).reset_index(drop=True)
    if verbose:
        print(f"[pool] {len(df)} players from {f.name}; roles {df.role.value_counts().to_dict()}")
    return Problem.from_frame(df, purse, rho)


def synthetic_pool(n: int = 180, seed: int = C.SEED, purse: float = C.PURSE_CR, rho: float = RHO) -> Problem:
    """Made-up pool with the same shape as the real one (for testing / scaling runs)."""
    rng = np.random.default_rng(seed)
    role = rng.choice(["Batter", "Bowler", "All-Rounder", "Wicketkeeper"], n, p=[.30, .33, .24, .13])
    rating = rng.normal(18, 55, n) + np.where(role == "All-Rounder", 15, 0)
    price = np.clip(np.exp(rng.normal(1.0, 1.0, n) + 0.012 * rating), 0.2, 27.0).round(2)
    df = pd.DataFrame({"player": [f"P{i:04d}" for i in range(n)], "team": "T", "role": role,
                       "price_cr": price, "rating": rating, "rating_sd": rng.uniform(10, 60, n),
                       "is_overseas": (rng.random(n) < .3).astype(int)})
    return Problem.from_frame(df, purse, rho)


# ---------------------------------------------------------------------------
# Solution record + independent checker
# ---------------------------------------------------------------------------
@dataclass
class Solution:
    method: str
    x: np.ndarray | None          # bool, squad
    y: np.ndarray | None          # bool, XI
    obj: float                    # XI value + RHO * bench value (recomputed)
    xi_value: float
    cost: float
    seconds: float
    violations: list
    info: dict

    @property
    def feasible(self) -> bool:
        return self.x is not None and not self.violations


def evaluate(prob: Problem, x, y) -> dict:
    """Recompute cost, objective and every rule violation from scratch."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    v = []
    cost = float(prob.price[x].sum())
    if cost > prob.purse + 1e-6: v.append(f"purse {cost:.2f} > {prob.purse}")
    s = int(x.sum())
    if not C.SQUAD_MIN <= s <= C.SQUAD_MAX: v.append(f"squad size {s}")
    if prob.overseas[x].sum() > C.OVERSEAS_MAX_SQUAD: v.append("squad overseas")
    if prob.keeper[x].sum() < SQUAD_MIN_KEEPERS: v.append("squad keepers")
    if prob.bat[x].sum() < SQUAD_MIN_BAT: v.append("squad batting depth")
    if prob.bowl[x].sum() < SQUAD_MIN_BOWL: v.append("squad bowling depth")
    if (y & ~x).any(): v.append("XI player not in squad")
    if int(y.sum()) != C.XI_SIZE: v.append(f"XI size {int(y.sum())}")
    if prob.overseas[y].sum() > C.OVERSEAS_MAX_XI: v.append("XI overseas")
    if prob.keeper[y].sum() < XI_MIN_KEEPERS: v.append("XI keeper")
    if prob.bat[y].sum() < XI_MIN_BAT: v.append("XI batting options")
    if prob.bowl[y].sum() < XI_MIN_BOWL: v.append("XI bowling options")
    xi = float(prob.rating[y].sum())
    bench = float(prob.rating[x & ~y].sum())
    return dict(obj=xi + prob.rho * bench, xi_value=xi, bench_value=bench, cost=cost, violations=v)


def make_solution(prob, x, y, method, seconds, **info) -> Solution:
    if x is None:
        return Solution(method, None, None, float("-inf"), float("-inf"), float("nan"), seconds,
                        ["no solution"], info)
    e = evaluate(prob, x, y)
    return Solution(method, np.asarray(x, bool), np.asarray(y, bool), e["obj"], e["xi_value"],
                    e["cost"], seconds, e["violations"], info)


# ---------------------------------------------------------------------------
# Exact best XI inside a fixed squad (dynamic programming)
#   state = (players picked, overseas picked, keepers capped, bat capped, bowl capped)
#   -> 12*5*2*6*6 = 4320 states; one numpy pass per squad member.
# ---------------------------------------------------------------------------
_DIMS = (C.XI_SIZE + 1, C.OVERSEAS_MAX_XI + 1, XI_MIN_KEEPERS + 1, XI_MIN_BAT + 1, XI_MIN_BOWL + 1)
_S = int(np.prod(_DIMS))
_GRID = np.indices(_DIMS).reshape(5, -1)
_TGT: dict = {}


def _targets(o: int, k: int, b: int, w: int) -> np.ndarray:
    key = (o, k, b, w)
    if key not in _TGT:
        sz, ov, kp, bt, bw = _GRID
        nsz, nov = sz + 1, ov + o
        valid = (nsz <= C.XI_SIZE) & (nov <= C.OVERSEAS_MAX_XI)
        t = np.full(_S, -1, dtype=np.int64)
        t[valid] = np.ravel_multi_index(
            (nsz[valid], nov[valid], np.minimum(kp + k, XI_MIN_KEEPERS)[valid],
             np.minimum(bt + b, XI_MIN_BAT)[valid], np.minimum(bw + w, XI_MIN_BOWL)[valid]), _DIMS)
        _TGT[key] = t
    return _TGT[key]


def best_xi(prob: Problem, squad) -> tuple:
    """Return (max XI rating, indices of that XI) or (None, None) if no legal XI exists."""
    squad = np.asarray(squad, int)
    V = np.full(_S, -np.inf)
    V[0] = 0.0
    hist = [V]
    for i in squad:
        t = _targets(prob.overseas[i], prob.keeper[i], prob.bat[i], prob.bowl[i])
        nV = V.copy()
        src = np.nonzero((t >= 0) & np.isfinite(V))[0]
        np.maximum.at(nV, t[src], V[src] + prob.rating[i])
        V = nV
        hist.append(V)
    finals = np.array([np.ravel_multi_index((C.XI_SIZE, ov, XI_MIN_KEEPERS, XI_MIN_BAT, XI_MIN_BOWL), _DIMS)
                       for ov in range(C.OVERSEAS_MAX_XI + 1)])
    vals = V[finals]
    if not np.isfinite(vals).any():
        return None, None
    s = int(finals[np.argmax(vals)])
    best, chosen = float(V[s]), []
    for j in range(len(squad) - 1, -1, -1):
        prev, cur, i = hist[j], hist[j + 1], squad[j]
        if prev[s] == cur[s]:
            continue                                  # not taken
        t = _targets(prob.overseas[i], prob.keeper[i], prob.bat[i], prob.bowl[i])
        s = int(np.nonzero((t == s) & (prev + prob.rating[i] == cur[s]))[0][0])
        chosen.append(int(i))
    return best, np.array(sorted(chosen))


# ---------------------------------------------------------------------------
# The joint ILP as matrices.  z = [x_1..x_n, y_1..y_n];  maximise c.z
# ---------------------------------------------------------------------------
def build_lp(prob: Problem) -> dict:
    n = prob.n
    Z, ONE, I = np.zeros(n), np.ones(n), np.eye(n)
    rows, b, names, sgn = [], [], [], []

    def le(ax, ay, rhs, name):
        rows.append(np.concatenate([ax, ay])); b.append(rhs); names.append(name); sgn.append(1)

    def ge(ax, ay, rhs, name):                       # stored as  -a.z <= -rhs
        rows.append(-np.concatenate([ax, ay])); b.append(-rhs); names.append(name); sgn.append(-1)

    le(prob.price, Z, prob.purse, "purse")
    ge(ONE, Z, C.SQUAD_MIN, "squad_min")
    le(ONE, Z, C.SQUAD_MAX, "squad_max")
    le(prob.overseas, Z, C.OVERSEAS_MAX_SQUAD, "squad_overseas")
    ge(prob.keeper, Z, SQUAD_MIN_KEEPERS, "squad_keepers")
    ge(prob.bat, Z, SQUAD_MIN_BAT, "squad_bat")
    ge(prob.bowl, Z, SQUAD_MIN_BOWL, "squad_bowl")
    le(Z, prob.overseas, C.OVERSEAS_MAX_XI, "xi_overseas")
    ge(Z, prob.keeper, XI_MIN_KEEPERS, "xi_keepers")
    ge(Z, prob.bat, XI_MIN_BAT, "xi_bat")
    ge(Z, prob.bowl, XI_MIN_BOWL, "xi_bowl")
    A = np.vstack([np.array(rows), np.hstack([-I, I])])          # link rows: -x_i + y_i <= 0
    return dict(
        c=np.concatenate([prob.rho * prob.rating, (1 - prob.rho) * prob.rating]),
        A_ub=A, b_ub=np.concatenate([b, np.zeros(n)]),
        names=names + ["link"] * n, sgn=np.array(sgn + [1] * n),
        A_eq=np.concatenate([Z, ONE])[None, :], b_eq=np.array([float(C.XI_SIZE)]))


def _split(prob, z):
    n = prob.n
    return np.asarray(z[:n]) > 0.5, np.asarray(z[n:]) > 0.5


def solve_milp(prob: Problem, time_limit: float | None = None) -> Solution:
    """Exact ILP with scipy's HiGHS MILP solver."""
    import time
    from scipy.optimize import Bounds, LinearConstraint, milp
    t0 = time.perf_counter()
    m = build_lp(prob)
    cons = [LinearConstraint(m["A_ub"], -np.inf, m["b_ub"]), LinearConstraint(m["A_eq"], m["b_eq"], m["b_eq"])]
    opts = {"time_limit": time_limit} if time_limit else {}
    r = milp(-m["c"], constraints=cons, integrality=np.ones(2 * prob.n), bounds=Bounds(0, 1), options=opts)
    dt = time.perf_counter() - t0
    if r.x is None:
        return make_solution(prob, None, None, "ILP (scipy HiGHS)", dt, status=r.message)
    x, y = _split(prob, r.x)
    return make_solution(prob, x, y, "ILP (scipy HiGHS)", dt, status=r.message)


def lp_relaxation(prob: Problem) -> dict:
    """LP relaxation with scipy: upper bound + shadow prices (d objective / d right-hand side)."""
    from scipy.optimize import linprog
    m = build_lp(prob)
    r = linprog(-m["c"], A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"],
                bounds=(0, 1), method="highs")
    if r.status != 0:
        return dict(bound=float("nan"), z=None, duals={}, status=r.message)
    shadow = -r.ineqlin.marginals * m["sgn"]
    duals = {}
    for name, val in zip(m["names"], shadow):
        if name != "link":
            duals[name] = float(val)
    duals["xi_size"] = float(-r.eqlin.marginals[0])
    return dict(bound=float(-r.fun), z=r.x, duals=duals, status=r.message)


def solve_pulp(prob: Problem, relax: bool = False, msg: bool = False) -> Solution:
    """Exact ILP (or its LP relaxation) written out with PuLP.  `pip install pulp`."""
    import time
    import pulp
    t0 = time.perf_counter()
    idx = range(prob.n)
    cat = pulp.LpContinuous if relax else pulp.LpBinary
    x = pulp.LpVariable.dicts("x", idx, 0, 1, cat)
    y = pulp.LpVariable.dicts("y", idx, 0, 1, cat)
    m = pulp.LpProblem("ipl_squad_xi", pulp.LpMaximize)
    rho, r = prob.rho, prob.rating
    m += pulp.lpSum(r[i] * y[i] + rho * r[i] * (x[i] - y[i]) for i in idx)

    S = lambda a, v: pulp.lpSum(a[i] * v[i] for i in idx)
    m += S(prob.price, x) <= prob.purse, "purse"
    m += pulp.lpSum(x[i] for i in idx) >= C.SQUAD_MIN, "squad_min"
    m += pulp.lpSum(x[i] for i in idx) <= C.SQUAD_MAX, "squad_max"
    m += S(prob.overseas, x) <= C.OVERSEAS_MAX_SQUAD, "squad_overseas"
    m += S(prob.keeper, x) >= SQUAD_MIN_KEEPERS, "squad_keepers"
    m += S(prob.bat, x) >= SQUAD_MIN_BAT, "squad_bat"
    m += S(prob.bowl, x) >= SQUAD_MIN_BOWL, "squad_bowl"
    m += pulp.lpSum(y[i] for i in idx) == C.XI_SIZE, "xi_size"
    m += S(prob.overseas, y) <= C.OVERSEAS_MAX_XI, "xi_overseas"
    m += S(prob.keeper, y) >= XI_MIN_KEEPERS, "xi_keepers"
    m += S(prob.bat, y) >= XI_MIN_BAT, "xi_bat"
    m += S(prob.bowl, y) >= XI_MIN_BOWL, "xi_bowl"
    for i in idx:
        m += y[i] <= x[i], f"link_{i}"
    m.solve(pulp.PULP_CBC_CMD(msg=msg))
    dt = time.perf_counter() - t0
    status = pulp.LpStatus[m.status]
    if status != "Optimal":
        return make_solution(prob, None, None, "ILP (PuLP/CBC)", dt, status=status)
    xv = np.array([x[i].value() for i in idx])
    yv = np.array([y[i].value() for i in idx])
    info = dict(status=status, bound=pulp.value(m.objective))
    if relax:
        info["duals"] = {k: c.pi for k, c in m.constraints.items() if not k.startswith("link_")}
        return Solution("LP relaxation (PuLP)", None, None, pulp.value(m.objective), float("nan"),
                        float("nan"), dt, [], info)
    return make_solution(prob, xv > .5, yv > .5, "ILP (PuLP/CBC)", dt, **info)


# ---------------------------------------------------------------------------
def show(prob: Problem, sol: Solution):
    if sol.x is None:
        print(f"{sol.method}: no solution ({sol.info.get('status')})")
        return
    cols = lambda m: [(prob.name[i], prob.role[i], "OS" if prob.overseas[i] else "", prob.price[i], prob.rating[i])
                      for i in np.flatnonzero(m)]
    print(f"\n=== {sol.method} | objective {sol.obj:.1f} | XI value {sol.xi_value:.1f} | "
          f"cost {sol.cost:.2f} cr of {prob.purse:g} | squad {int(sol.x.sum())} ===")
    for title, mask in (("XI", sol.y), ("Bench", sol.x & ~sol.y)):
        print(f"-- {title}")
        for nm, ro, os_, pr, ra in sorted(cols(mask), key=lambda t: -t[4]):
            print(f"   {nm:26s} {ro:13s} {os_:2s} {pr:6.2f} cr  rating {ra:7.1f}")
    if sol.violations:
        print("!! VIOLATIONS:", sol.violations)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--purse", type=float, default=C.PURSE_CR)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--synthetic", action="store_true", help="use a made-up pool")
    a = ap.parse_args()
    P = synthetic_pool(purse=a.purse, rho=a.rho) if a.synthetic else load_pool(a.year, a.purse, a.rho)
    try:
        s = solve_pulp(P)
    except ImportError:
        print("[pulp not installed, using scipy HiGHS]")
        s = solve_milp(P)
    show(P, s)
    lp = lp_relaxation(P)
    print(f"\nLP relaxation bound {lp['bound']:.2f} | ILP optimum {s.obj:.2f} | "
          f"gap {100 * (lp['bound'] - s.obj) / abs(s.obj):.3f}%")
    print("Shadow prices (extra objective per unit of right-hand side):")
    for k, v in lp["duals"].items():
        if abs(v) > 1e-9:
            print(f"   {k:16s} {v:+.3f}")
