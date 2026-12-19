r"""
sensitivity.py - how does the optimal squad respond when the rules or the money change?

FOUR ANALYSES (all on the same model as model.py, solved exactly with HiGHS)

  1. Purse sweep (parametric analysis)
       Re-solve the ILP for purses 40, 50, ..., 200 cr.  The curve "best value vs purse"
       shows diminishing returns: the first crores buy a lot, the last ones very little.
       At every purse we also record the LP shadow price of the purse (marginal value of
       one more crore) and compare it with the ILP's actual step.

  2. Lagrangian relaxation of the purse
       Remove the purse constraint and instead CHARGE lambda rating points per crore spent:
           L(lambda) = lambda * P  +  max { c.z - lambda * price.x  :  all other rules }
       For every lambda >= 0, L(lambda) is an UPPER BOUND on the true optimum (weak
       duality).  We search for the lambda that makes the bound smallest (the Lagrangian
       dual).  lambda* is "the price of a crore in rating points", and each player's
       surplus  rating - lambda* x price  says whether he is a bargain or overpriced.

  3. Rule sensitivity
       Change one rule at a time (XI bowling minimum, overseas caps, keepers, depth) and
       re-solve.  Reports how much value the rule costs and which players change.

  4. Bench weight RHO
       RHO is an assumption, so we test 0, 0.1, 0.25, 0.5 and see whether the XI changes.

Run:   python src/sensitivity.py            (~20-40 s)
Writes results/sens_purse.csv, sens_rules.csv, sens_rho.csv, sens_lagrangian.csv,
       player_surplus.csv and the figures sens_purse.png, sens_lagrangian.png
"""
from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd

import config as C
import model as M


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def rule(module, name, value):
    """Temporarily change one rule constant (e.g. model.XI_MIN_BOWL) and restore it after."""
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def names(prob, mask):
    return set(prob.name[np.flatnonzero(mask)])


def summary(prob, sol, base=None) -> dict:
    d = dict(objective=sol.obj, xi_value=sol.xi_value, cost=sol.cost,
             squad_size=int(sol.x.sum()) if sol.x is not None else np.nan,
             feasible=sol.feasible)
    if base is not None and sol.feasible:
        d["delta_objective"] = sol.obj - base.obj
        d["xi_in"] = ", ".join(sorted(names(prob, sol.y) - names(prob, base.y)))
        d["xi_out"] = ", ".join(sorted(names(prob, base.y) - names(prob, sol.y)))
    return d


# ---------------------------------------------------------------------------
# 1. purse sweep
# ---------------------------------------------------------------------------
def purse_sweep(prob, purses=range(40, 201, 10)) -> pd.DataFrame:
    rows = []
    for P in purses:
        p = M.Problem(**{**prob.__dict__, "purse": float(P)})
        sol = M.solve_milp(p)
        lp = M.lp_relaxation(p)
        rows.append(dict(purse=P, **summary(p, sol), lp_bound=lp["bound"],
                         purse_shadow_price=lp["duals"].get("purse", np.nan),
                         xi=", ".join(sorted(names(p, sol.y))) if sol.feasible else ""))
    df = pd.DataFrame(rows)
    df["ilp_gain_per_cr"] = df.objective.diff() / df.purse.diff()   # actual integer slope
    return df


def finite_difference(prob, at=120.0, step=1.0) -> dict:
    vals = {}
    for P in (at - step, at, at + step):
        vals[P] = M.solve_milp(M.Problem(**{**prob.__dict__, "purse": P})).obj
    lp = M.lp_relaxation(M.Problem(**{**prob.__dict__, "purse": at}))
    return dict(purse=at, lp_shadow_price=lp["duals"]["purse"],
                ilp_step_down=(vals[at] - vals[at - step]) / step,
                ilp_step_up=(vals[at + step] - vals[at]) / step)


# ---------------------------------------------------------------------------
# 2. Lagrangian relaxation of the purse
# ---------------------------------------------------------------------------
def lagrangian_inner(prob, lam: float):
    """Solve  max c.z - lam * price.x  over every rule EXCEPT the purse (exact, HiGHS).
    Returns (L(lam), spend of the inner solution, x, y)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    m = M.build_lp(prob)
    keep = [i for i, nm in enumerate(m["names"]) if nm != "purse"]
    A, b = m["A_ub"][keep], m["b_ub"][keep]
    c = m["c"].copy()
    c[:prob.n] -= lam * prob.price                       # charge lam per crore on x
    r = milp(-c, constraints=[LinearConstraint(A, -np.inf, b),
                              LinearConstraint(m["A_eq"], m["b_eq"], m["b_eq"])],
             integrality=np.ones(2 * prob.n), bounds=Bounds(0, 1))
    z = r.x
    x, y = z[:prob.n] > .5, z[prob.n:] > .5
    L = -r.fun + lam * prob.purse
    return L, float(prob.price[x].sum()), x, y


def lagrangian_dual(prob, lam_max: float = 5.0, iters: int = 30):
    """Minimise the convex function L(lambda) over lambda >= 0.
    Subgradient of L at lambda is  (purse - spend).  If the inner squad overspends, the
    price of money is too low -> raise lambda; if it underspends -> lower lambda.
    Bisection on that sign finds lambda*."""
    trace = []
    lo, hi = 0.0, lam_max
    for lam in np.linspace(0, lam_max, 26):              # coarse picture for the plot
        L, spend, _, _ = lagrangian_inner(prob, lam)
        trace.append(dict(lam=lam, L=L, spend=spend, phase="grid"))
    for _ in range(iters):                               # bisection on the subgradient sign
        mid = (lo + hi) / 2
        L, spend, _, _ = lagrangian_inner(prob, mid)
        trace.append(dict(lam=mid, L=L, spend=spend, phase="bisection"))
        if spend > prob.purse:
            lo = mid
        else:
            hi = mid
    df = pd.DataFrame(trace)
    best = df.loc[df.L.idxmin()]
    return df, float(best.lam), float(best.L)


def player_surplus(prob, lam: float) -> pd.DataFrame:
    """rating - lam * price : value a player brings above what his price 'costs' in rating."""
    return (pd.DataFrame(dict(player=prob.name, role=prob.role, overseas=prob.overseas,
                              price_cr=prob.price, rating=prob.rating,
                              surplus=prob.rating - lam * prob.price))
            .sort_values("surplus", ascending=False).reset_index(drop=True))


# ---------------------------------------------------------------------------
# 3. rule sensitivity  and  4. RHO
# ---------------------------------------------------------------------------
RULES = [
    # (label, module, constant, values, note)
    ("XI bowling options >=", M, "XI_MIN_BOWL", [4, 5, 6, 7], "5 is the cricket minimum (20 overs, max 4 each)"),
    ("XI batting options >=", M, "XI_MIN_BAT", [4, 5, 6, 7], ""),
    ("XI overseas <=", C, "OVERSEAS_MAX_XI", [2, 3, 4, 5, 6], "IPL rule is 4"),
    ("squad overseas <=", C, "OVERSEAS_MAX_SQUAD", [6, 8, 10], "IPL rule is 8"),
    ("squad keepers >=", M, "SQUAD_MIN_KEEPERS", [1, 2, 3], ""),
    ("squad bowling options >=", M, "SQUAD_MIN_BOWL", [6, 8, 10, 12], ""),
    ("squad size >=", C, "SQUAD_MIN", [18, 20, 22], "IPL rule is 18"),
]


def rule_sweep(prob, base) -> pd.DataFrame:
    rows = []
    for label, mod, const, values, note in RULES:
        for v in values:
            with rule(mod, const, v):
                sol = M.solve_milp(prob)
                rows.append(dict(rule=label, value=v, is_ipl_value=(v == getattr(mod, const + "_DEFAULT", None)),
                                 note=note, **summary(prob, sol, base)))
    return pd.DataFrame(rows).drop(columns="is_ipl_value")


def rho_sweep(prob, base, rhos=(0.0, 0.1, 0.25, 0.5)) -> pd.DataFrame:
    rows = []
    for r in rhos:
        p = M.Problem(**{**prob.__dict__, "rho": r})
        sol = M.solve_milp(p)
        d = summary(p, sol, base)
        d["bench"] = ", ".join(sorted(names(p, sol.x & ~sol.y)))
        rows.append(dict(rho=r, **d))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def plot_purse(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df.purse, df.objective, "o-", label="ILP optimum")
    ax[0].plot(df.purse, df.lp_bound, "--", label="LP relaxation bound")
    ax[0].axvline(C.PURSE_CR, color="grey", lw=.8)
    ax[0].set(xlabel="purse (crore)", ylabel="objective (rating)", title="Value vs purse: diminishing returns")
    ax[0].legend()
    ax[1].step(df.purse, df.purse_shadow_price, where="mid", label="LP shadow price of purse")
    ax[1].plot(df.purse, df.ilp_gain_per_cr, "o", label="ILP gain per crore (actual)")
    ax[1].axvline(C.PURSE_CR, color="grey", lw=.8)
    ax[1].set(xlabel="purse (crore)", ylabel="rating per extra crore", title="Marginal value of money")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_lagrangian(df, lam_star, L_star, ilp, lp_bound, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = df[df.phase == "grid"].sort_values("lam")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(g.lam, g.L, "o-", label="L(lambda)  (upper bound for every lambda)")
    ax.axhline(ilp, color="green", ls="--", label=f"ILP optimum {ilp:.2f}")
    ax.axhline(lp_bound, color="orange", ls=":", label=f"LP bound {lp_bound:.2f}")
    ax.plot([lam_star], [L_star], "r*", ms=14, label=f"lambda* = {lam_star:.3f}")
    ax.set(xlabel="lambda (rating points per crore)", ylabel="bound", title="Lagrangian dual of the purse")
    ax.set_ylim(ilp - 10, max(g.L.min() + 80, lp_bound + 10)); ax.set_xlim(-0.1, 3)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    for mod, const in [(M, "XI_MIN_BOWL"), (M, "XI_MIN_BAT"), (C, "OVERSEAS_MAX_XI"), (C, "OVERSEAS_MAX_SQUAD"),
                       (M, "SQUAD_MIN_KEEPERS"), (M, "SQUAD_MIN_BOWL"), (C, "SQUAD_MIN")]:
        setattr(mod, const + "_DEFAULT", getattr(mod, const))
    prob = M.load_pool()
    base = M.solve_milp(prob)
    lp = M.lp_relaxation(prob)
    print(f"\nBaseline: objective {base.obj:.2f}, XI {base.xi_value:.2f}, cost {base.cost:.2f} cr, "
          f"LP bound {lp['bound']:.2f}")

    # 1 ---------------------------------------------------------------
    print("\n[1] PURSE SWEEP")
    ps = purse_sweep(prob)
    print(ps[["purse", "objective", "xi_value", "cost", "squad_size", "lp_bound",
              "purse_shadow_price", "ilp_gain_per_cr"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    fd = finite_difference(prob)
    print(f"\n    at 120 cr: LP shadow price {fd['lp_shadow_price']:+.3f}/cr | "
          f"ILP 119->120 {fd['ilp_step_down']:+.3f}/cr | ILP 120->121 {fd['ilp_step_up']:+.3f}/cr")
    ps.to_csv(C.RESULTS / "sens_purse.csv", index=False)
    plot_purse(ps, C.RESULTS / "sens_purse.png")

    # 2 ---------------------------------------------------------------
    print("\n[2] LAGRANGIAN RELAXATION OF THE PURSE")
    lg, lam_star, L_star = lagrangian_dual(prob)
    print(f"    lambda* = {lam_star:.4f} rating per crore")
    print(f"    bounds:  ILP optimum {base.obj:.3f}  <=  Lagrangian dual {L_star:.3f}  vs  LP bound {lp['bound']:.3f}")
    print(f"    Lagrangian gap {100 * (L_star - base.obj) / base.obj:.3f}%   LP gap {100 * (lp['bound'] - base.obj) / base.obj:.3f}%")
    lg.to_csv(C.RESULTS / "sens_lagrangian.csv", index=False)
    plot_lagrangian(lg, lam_star, L_star, base.obj, lp["bound"], C.RESULTS / "sens_lagrangian.png")
    sp = player_surplus(prob, lam_star)
    sp.to_csv(C.RESULTS / "player_surplus.csv", index=False)
    cols = ["player", "role", "price_cr", "rating", "surplus"]
    print("\n    Best value (rating - lambda* x price):")
    print(sp.head(8)[cols].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("\n    Most overpriced:")
    print(sp.tail(6)[cols].to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    # 3 ---------------------------------------------------------------
    print("\n[3] RULE SENSITIVITY (one rule changed at a time, purse 120)")
    rs = rule_sweep(prob, base)
    print(rs[["rule", "value", "objective", "delta_objective", "xi_in", "xi_out", "note"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    rs.to_csv(C.RESULTS / "sens_rules.csv", index=False)

    # 4 ---------------------------------------------------------------
    print("\n[4] BENCH WEIGHT RHO")
    rh = rho_sweep(prob, base)
    print(rh[["rho", "xi_value", "cost", "squad_size", "xi_in", "xi_out"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    rh.to_csv(C.RESULTS / "sens_rho.csv", index=False)
    print(f"\nsaved CSVs and figures to {C.RESULTS}")


if __name__ == "__main__":
    main()
