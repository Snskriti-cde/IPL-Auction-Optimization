"""
solvers.py - three ways to solve the squad + XI problem defined in model.py, and a
harness that compares them.

  exact_ilp          PuLP/CBC (falls back to scipy HiGHS if PuLP is missing)   -> optimal
  greedy_repair      rating-per-crore greedy with a feasibility look-ahead     -> fast, always legal, no optimality guarantee
  branch_and_bound   our own best-first B&B with LP-relaxation bounds          -> optimal (if it finishes)

Greedy works on the SQUAD only.  Given a squad, the best XI is found exactly by
model.best_xi (dynamic programming), so greedy never needs to search over y.
Every solution is re-checked by model.evaluate, so a solver cannot "cheat" on a rule.

Run:   python src/solvers.py                  # compare on the real 2025 pool
       python src/solvers.py --synthetic      # compare on a made-up pool
       python src/solvers.py --scaling        # runtime / quality vs pool size (-> results/scaling.csv)
"""
import argparse
import heapq
import time

import numpy as np

import config as C
import model as M
from model import Problem, Solution, best_xi, make_solution

MIN_PRICE = 0.2          # crore; used to avoid dividing by zero in rating-per-crore


# ---------------------------------------------------------------------------
# helpers shared by the heuristics
# ---------------------------------------------------------------------------
def _density(prob: Problem) -> np.ndarray:
    return prob.rating / np.maximum(prob.price, MIN_PRICE)


def _shortfall(prob: Problem, x: np.ndarray) -> int:
    """How far a squad is from the keeper / batting / bowling depth rules (0 = satisfied)."""
    return (max(0, M.SQUAD_MIN_KEEPERS - int(prob.keeper[x].sum()))
            + max(0, M.SQUAD_MIN_BAT - int(prob.bat[x].sum()))
            + max(0, M.SQUAD_MIN_BOWL - int(prob.bowl[x].sum())))


def _hard_ok(prob: Problem, x: np.ndarray) -> bool:
    s = int(x.sum())
    return (prob.price[x].sum() <= prob.purse + 1e-9 and s <= C.SQUAD_MAX
            and prob.overseas[x].sum() <= C.OVERSEAS_MAX_SQUAD)


def _completion(prob: Problem, x: np.ndarray, budget: float | None = None):
    """Cheapest-first set of outsiders that turns partial squad x into a LEGAL squad
    (size >= 18, keepers >= 2, batting >= 8, bowling >= 8, overseas <= 8).
    Greedy set cover: each step adds the outsider with the lowest price per unit of
    unmet need it covers (an all-rounder covers a batting AND a bowling need).
    Returns (list of indices, their cost), or (None, inf) if no completion fits."""
    x = x.copy()
    need_k = max(0, M.SQUAD_MIN_KEEPERS - int(prob.keeper[x].sum()))
    need_b = max(0, M.SQUAD_MIN_BAT - int(prob.bat[x].sum()))
    need_w = max(0, M.SQUAD_MIN_BOWL - int(prob.bowl[x].sum()))
    os_left = C.OVERSEAS_MAX_SQUAD - int(prob.overseas[x].sum())
    added, cost = [], 0.0
    price = np.maximum(prob.price, 1e-6)
    while need_k or need_b or need_w or x.sum() < C.SQUAD_MIN:
        if x.sum() >= C.SQUAD_MAX:
            return None, float("inf")
        ok = ~x & ((prob.overseas == 0) | (os_left > 0))
        if not ok.any():
            return None, float("inf")
        gain = ((need_k > 0) * prob.keeper + (need_b > 0) * prob.bat + (need_w > 0) * prob.bowl).astype(float)
        if need_k or need_b or need_w:
            ok &= gain > 0
            if not ok.any():
                return None, float("inf")
            score = np.where(ok, price / np.maximum(gain, 1e-9) - 1e-6 * prob.rating, np.inf)
        else:
            score = np.where(ok, price - 1e-6 * prob.rating, np.inf)   # cheapest, ties -> better rating
        j = int(np.argmin(score))
        x[j] = True; added.append(j); cost += prob.price[j]
        os_left -= int(prob.overseas[j])
        need_k = max(0, need_k - int(prob.keeper[j]))
        need_b = max(0, need_b - int(prob.bat[j]))
        need_w = max(0, need_w - int(prob.bowl[j]))
        if budget is not None and cost > budget + 1e-9:
            return None, float("inf")
    return added, cost


def _legal_squad(prob: Problem, x: np.ndarray) -> bool:
    return _hard_ok(prob, x) and x.sum() >= C.SQUAD_MIN and _shortfall(prob, x) == 0


def squad_to_solution(prob: Problem, x: np.ndarray, method: str, seconds: float, **info) -> Solution:
    """Attach the exact best XI to a squad and package it."""
    if x is None:
        return make_solution(prob, None, None, method, seconds, **info)
    v, xi = best_xi(prob, np.flatnonzero(x))
    if xi is None:
        sol = make_solution(prob, x, np.zeros(prob.n, bool), method, seconds, **info)
        sol.violations.append("no legal XI in squad")
        sol.obj = float("-inf")
        return sol
    y = np.zeros(prob.n, bool)
    y[xi] = True
    return make_solution(prob, x, y, method, seconds, **info)


# ---------------------------------------------------------------------------
# 1. Exact
# ---------------------------------------------------------------------------
def exact_ilp(prob: Problem) -> Solution:
    try:
        return M.solve_pulp(prob)
    except ImportError:
        return M.solve_milp(prob)


# ---------------------------------------------------------------------------
# 2. Greedy with feasibility look-ahead
#    Phase 1  scan players by rating-per-crore.  Take player i only if, AFTER taking him,
#             the remaining purse can still complete a LEGAL squad (checked with
#             _completion).  This is what makes the greedy never end up illegal.
#    Phase 2  add that cheapest completion (fillers for size / keeper / depth rules).
#    Phase 3  local improvement: repeatedly make the best single add or swap that raises a
#             quick proxy (top-11 ratings + RHO * rest) while the squad stays legal.
#    The final XI is then chosen exactly by best_xi (DP).
# ---------------------------------------------------------------------------
def _proxy(prob: Problem, mask: np.ndarray) -> float:
    r = np.sort(prob.rating[mask])[::-1]
    return float(r[:C.XI_SIZE].sum() + prob.rho * r[C.XI_SIZE:].sum())


def greedy_repair(prob: Problem, improve: bool = True, max_moves: int = 60) -> Solution:
    t0 = time.perf_counter()
    n, P = prob.n, prob.purse
    x = np.zeros(n, bool)
    cost, ov = 0.0, 0
    for i in np.argsort(-_density(prob)):                       # phase 1
        if prob.rating[i] <= 0 or x.sum() >= C.SQUAD_MAX:
            continue
        if prob.overseas[i] and ov >= C.OVERSEAS_MAX_SQUAD:
            continue
        if cost + prob.price[i] > P:
            continue
        trial = x.copy(); trial[i] = True
        _, fill = _completion(prob, trial, budget=P - cost - prob.price[i])
        if not np.isfinite(fill):
            continue                                            # would make a legal squad impossible
        x = trial; cost += prob.price[i]; ov += int(prob.overseas[i])

    add, _ = _completion(prob, x, budget=P - cost)              # phase 2
    if add is None:
        return make_solution(prob, None, None, "Greedy + repair", time.perf_counter() - t0,
                             status="no legal squad found")
    x[add] = True

    moves = 0
    while improve and moves < max_moves:                        # phase 3
        base, best, best_gain = _proxy(prob, x), None, 1e-9
        members, outsiders = np.flatnonzero(x), np.flatnonzero(~x)
        options = [(None, c) for c in outsiders] + [(v, c) for v in members for c in outsiders]
        for v, c in options:
            trial = x.copy(); trial[c] = True
            if v is not None:
                trial[v] = False
            if not _legal_squad(prob, trial):
                continue
            gain = _proxy(prob, trial) - base
            if gain > best_gain:
                best, best_gain = trial, gain
        if best is None:
            break
        x, moves = best, moves + 1
    return squad_to_solution(prob, x, "Greedy + repair", time.perf_counter() - t0, moves=moves)


# ---------------------------------------------------------------------------
# 3. Branch and bound with LP-relaxation bounds (best-first)
#    node   = lower/upper bounds on the 2n binary variables z = [x, y]
#    bound  = LP relaxation of the node (an upper bound on any integer solution below it)
#    prune  if bound <= incumbent * (1 + gap_tol)   [same 0.01% relative gap HiGHS uses]
#    branch on the most fractional XI variable y_j first, then squad variables x_j.
#    (Measured on the 2025 pool: y-first proves optimality in ~30 nodes, x-first or
#    "most fractional of all" needs ~4,300.  Fixing who PLAYS settles most of the LP's
#    fractional spread; the purse then only has to decide the cheap bench.)
#    primal heuristic: every `heur_every` nodes, round the node's LP x to a squad, repair it
#    to a legal squad, attach the exact best XI -> often a better incumbent, more pruning.
# ---------------------------------------------------------------------------
def _round_to_squad(prob: Problem, z: np.ndarray, dens: np.ndarray):
    n = prob.n
    order = np.argsort(-z[:n])                                  # most "bought" first
    x = np.zeros(n, bool)
    x[order[:max(C.SQUAD_MIN, int(round(z[:n].sum())))]] = True
    x = _repair(prob, x, dens)
    if not _legal_squad(prob, x):
        return None
    v, xi = best_xi(prob, np.flatnonzero(x))
    if xi is None:
        return None
    y = np.zeros(n, bool); y[xi] = True
    return x, y


def branch_and_bound(prob: Problem, time_limit: float = 60.0, node_limit: int = 50000,
                     incumbent: Solution | None = None, gap_tol: float = 1e-4,
                     heur_every: int = 20) -> Solution:
    from scipy.optimize import linprog
    t0 = time.perf_counter()
    m = M.build_lp(prob)
    n, n2 = prob.n, 2 * prob.n
    dens = _density(prob)
    best_val, best_z = -np.inf, None
    if incumbent is not None and incumbent.feasible:
        best_val, best_z = incumbent.obj, np.concatenate([incumbent.x, incumbent.y]).astype(float)

    def lp(lb, ub):
        r = linprog(-m["c"], A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"],
                    bounds=np.column_stack([lb, ub]), method="highs")
        return (-r.fun, r.x) if r.status == 0 else (None, None)

    def try_heuristic(z):
        nonlocal best_val, best_z
        r = _round_to_squad(prob, z, dens)
        if r is not None:
            e = M.evaluate(prob, *r)
            if not e["violations"] and e["obj"] > best_val:
                best_val, best_z = e["obj"], np.concatenate(r).astype(float)

    def prunable(bound):
        return bound <= best_val + gap_tol * abs(best_val) + 1e-9

    root, z0 = lp(np.zeros(n2), np.ones(n2))
    if root is None:
        return make_solution(prob, None, None, "Branch & bound", time.perf_counter() - t0, status="infeasible")
    try_heuristic(z0)
    heap = [(-root, 0, np.zeros(n2), np.ones(n2))]              # max-heap on parent bound
    counter, nodes, status = 1, 0, "optimal (gap <= %.2g%%)" % (100 * gap_tol)
    while heap:
        negb, _, lb, ub = heapq.heappop(heap)
        if prunable(-negb):
            continue
        if time.perf_counter() - t0 > time_limit or nodes >= node_limit:
            status = "stopped (limit)"; heapq.heappush(heap, (negb, 0, lb, ub)); break
        val, z = lp(lb, ub)
        nodes += 1
        if val is None or prunable(val):
            continue
        frac = np.abs(z - np.round(z))
        if frac.max() < 1e-6:                                   # integral -> new incumbent
            best_val, best_z = val, np.round(z)
            continue
        if nodes % heur_every == 0:
            try_heuristic(z)
        fy = frac[n:]
        j = n + int(np.argmax(fy)) if fy.max() >= 1e-6 else int(np.argmax(frac[:n]))
        for lo, hi in ((1.0, 1.0), (0.0, 0.0)):                 # branch z_j = 1 / z_j = 0
            l2, u2 = lb.copy(), ub.copy()
            l2[j], u2[j] = lo, hi
            heapq.heappush(heap, (-val, counter, l2, u2)); counter += 1
    open_bound = max([-h[0] for h in heap], default=-np.inf)
    final_bound = max(open_bound, best_val)
    dt = time.perf_counter() - t0
    if best_z is None:
        return make_solution(prob, None, None, "Branch & bound", dt, status=status, nodes=nodes)
    x, y = M._split(prob, best_z)
    return make_solution(prob, x, y, "Branch & bound", dt, status=status, nodes=nodes,
                         root_bound=root, final_bound=final_bound,
                         proven_gap_pct=100 * (final_bound - best_val) / abs(best_val))


# ---------------------------------------------------------------------------
# 4. Repair helper: turns any set of players into a LEGAL squad.
#    Used by branch & bound's rounding heuristic and by backtest.py's random squads.
# ---------------------------------------------------------------------------
def _repair(prob: Problem, x: np.ndarray, dens: np.ndarray) -> np.ndarray:
    """Make any bit-vector a LEGAL squad.
    1. enforce the caps (overseas <= 8, size <= 25, purse) by dropping low-value members;
    2. complete the size / keeper / depth rules with _completion; if the purse cannot pay
       for the completion, drop the worst-value member and try again."""
    x = x.copy(); P = prob.purse
    for _ in range(4 * C.SQUAD_MAX):
        idx = np.flatnonzero(x)
        if prob.overseas[idx].sum() > C.OVERSEAS_MAX_SQUAD:
            c = idx[prob.overseas[idx] == 1]; x[c[np.argmin(dens[c])]] = False; continue
        if len(idx) > C.SQUAD_MAX or prob.price[idx].sum() > P + 1e-9:
            x[idx[np.argmin(dens[idx])]] = False; continue
        add, _ = _completion(prob, x, budget=P - prob.price[idx].sum())
        if add is not None:
            x[add] = True
            return x
        if len(idx) == 0:
            break
        x[idx[np.argmin(dens[idx])]] = False                     # free money, retry
    return x


# ---------------------------------------------------------------------------
# Comparison harness
# ---------------------------------------------------------------------------
def _row(sol: Solution, opt: float) -> str:
    if sol.x is None or not np.isfinite(sol.obj):
        return f"{sol.method:22s}  no feasible solution found   {sol.seconds:8.3f}s"
    gap = 100 * (opt - sol.obj) / abs(opt)
    flag = "" if sol.feasible else f"  !! {sol.violations}"
    return (f"{sol.method:22s}  obj {sol.obj:9.2f}  XI {sol.xi_value:9.2f}  cost {sol.cost:7.2f}  "
            f"gap-to-opt {gap:6.3f}%  {sol.seconds:8.3f}s{flag}")


def compare(prob: Problem, show_squad=True):
    print(f"\nPool: {prob.n} players | purse {prob.purse:g} cr | RHO {prob.rho}")
    ex = exact_ilp(prob)
    if ex.x is None:
        print("Exact solver found no feasible squad: the rules are infeasible for this pool."); return
    if show_squad:
        M.show(prob, ex)
    opt = ex.obj
    lp = M.lp_relaxation(prob)
    print(f"\nLP relaxation bound {lp['bound']:.2f}  | ILP optimum {opt:.2f}  | "
          f"integrality gap {100 * (lp['bound'] - opt) / abs(opt):.4f}%")
    print("Shadow prices at the LP optimum: " + ", ".join(
        f"{k} {v:+.2f}" for k, v in lp["duals"].items() if abs(v) > 1e-9))

    rows = [ex]
    if ex.method.startswith("ILP (PuLP"):
        rows.append(M.solve_milp(prob))                         # independent cross-check
    g = greedy_repair(prob); rows.append(g)
    rows.append(branch_and_bound(prob, incumbent=g))
    print("\nMethod                  objective   XI value   cost       gap vs optimum   time")
    for r in rows:
        print(_row(r, opt))
    bb = rows[-1]
    print(f"\nB&B: {bb.info.get('nodes')} nodes, status {bb.info.get('status')}, "
          f"root bound {bb.info.get('root_bound', float('nan')):.2f}, "
          f"proven gap {bb.info.get('proven_gap_pct', float('nan')):.4f}%")
    return rows


def scaling(prob: Problem, real_sizes=(40, 60, 90, 130, 172), synth_sizes=(250, 500, 1000),
            reps: int = 3, seed=C.SEED):
    """Quality and runtime vs pool size.  Real sub-pools are random subsets of the 2025 pool;
    sizes above the real pool use synthetic players.  Each size is repeated `reps` times.
    An illegal or missing solution is counted as a FAILURE, never as a gap."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    recs = []
    jobs = [("real", n) for n in real_sizes if n <= prob.n] + [("synthetic", n) for n in synth_sizes]
    for kind, n in jobs:
        for r in range(reps):
            if kind == "real":
                sub = prob if n == prob.n and r == 0 else prob.subset(rng.choice(prob.n, n, replace=False))
            else:
                sub = M.synthetic_pool(n, seed=seed + r, purse=prob.purse, rho=prob.rho)
            ex = M.solve_milp(sub)
            if not ex.feasible:
                continue
            g = greedy_repair(sub)
            runs = [ex, g, branch_and_bound(sub, time_limit=60, incumbent=g)]
            for s in runs:
                ok = s.feasible and np.isfinite(s.obj)
                recs.append(dict(pool=kind, n=n, rep=r, method=s.method, legal=ok,
                                 gap_pct=100 * (ex.obj - s.obj) / abs(ex.obj) if ok else np.nan,
                                 seconds=s.seconds, nodes=s.info.get("nodes")))
    df = pd.DataFrame(recs)
    df.to_csv(C.RESULTS / "scaling.csv", index=False)
    summ = (df.groupby(["pool", "n", "method"], sort=False)
              .agg(legal=("legal", "mean"), mean_gap_pct=("gap_pct", "mean"),
                   max_gap_pct=("gap_pct", "max"), mean_sec=("seconds", "mean"))
              .reset_index())
    print(f"\nScaling ({reps} pools per size; gap vs exact HiGHS; legal = share of runs with a legal squad)")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nsaved {C.RESULTS / 'scaling.csv'}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--purse", type=float, default=C.PURSE_CR)
    ap.add_argument("--rho", type=float, default=M.RHO)
    ap.add_argument("--synthetic", type=int, nargs="?", const=180, default=0,
                    help="use a made-up pool (optionally give its size)")
    ap.add_argument("--scaling", action="store_true")
    a = ap.parse_args()
    P = (M.synthetic_pool(a.synthetic, purse=a.purse, rho=a.rho) if a.synthetic
         else M.load_pool(a.year, a.purse, a.rho))
    if a.scaling:
        scaling(P)
    else:
        compare(P)
