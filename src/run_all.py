r"""
run_all.py - run the whole project in one go and print a short, clean summary.

    python src/run_all.py              # everything except the slow scaling test (~30 s)
    python src/run_all.py --scaling    # also run the solver scaling test (+ ~1.5 min)

What it does, in order
  1. Optimal squad      exact ILP (HiGHS) + LP relaxation on the 2025 pool
  2. Solver comparison  greedy and our branch & bound vs the optimum
  3. Sensitivity        purse sweep, shadow prices, Lagrangian dual, rule and rho tests
  4. Backtest           2022-2025 auctions scored on the following season
  5. Self-tests         every solver legal, B&B = HiGHS, DP = ILP
The detailed output of each step goes to results/logs/, the tables and charts to
results/, and this summary is also saved as results/SUMMARY.md.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

LOGS = C.RESULTS / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
LINE = "-" * 66
summary_md: list[str] = []


def say(text: str = "", md: str | None = None):
    print(text)
    summary_md.append(text if md is None else md)


def header(n: int, title: str):
    say(f"\n[{n}] {title}", f"\n## {n}. {title}\n")


def quiet(step_name: str, fn, *args, **kwargs):
    """Run fn with its printed output redirected to results/logs/<step_name>.log."""
    buf = io.StringIO()
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf):
            out = fn(*args, **kwargs)
        ok = True
    except Exception:
        out, ok = None, False
        buf.write("\n" + traceback.format_exc())
    (LOGS / f"{step_name}.log").write_text(buf.getvalue(), encoding="utf-8")
    return out, ok, time.perf_counter() - t0


def failed(step: str):
    say(f"    !! {step} failed - see results/logs/{step}.log")


# ---------------------------------------------------------------------------
def step_optimal():
    import model as M
    header(1, "Optimal squad (2025 pool, 120 cr purse)")

    def run():
        P = M.load_pool()
        return P, M.solve_milp(P), M.lp_relaxation(P)

    res, ok, dt = quiet("1_optimal", run)
    if not ok:
        return failed("1_optimal")
    P, sol, lp = res
    gap = 100 * (lp["bound"] - sol.obj) / sol.obj
    say(f"    Pool                {P.n} players")
    say(f"    Best objective      {sol.obj:.2f}   (XI value {sol.xi_value:.2f} + 0.25 x bench)")
    say(f"    Money spent         {sol.cost:.2f} of {P.purse:g} cr   |   squad of {int(sol.x.sum())}")
    say(f"    LP bound            {lp['bound']:.2f}   (integrality gap {gap:.2f}%)")
    xi = [P.name[i] for i in np.argsort(-P.rating) if sol.y[i]]
    say(f"    XI                  {', '.join(xi)}")
    d = lp["duals"]
    say(f"    Shadow prices       purse {d.get('purse', 0):+.2f}/cr, 6th XI bowler {d.get('xi_bowl', 0):+.2f}, "
        f"5th XI overseas {d.get('xi_overseas', 0):+.2f}")
    return P


def step_methods():
    import solvers as S
    import model as M
    header(2, "Solver comparison (same model, same pool)")
    P = M.load_pool(verbose=False)
    rows, ok, dt = quiet("2_solvers", S.compare, P, False)
    if not ok or not rows:
        return failed("2_solvers")
    opt = rows[0].obj
    say(f"    {'Method':24s} {'Objective':>10s} {'Gap':>8s} {'Time':>8s}  Legal",
        "| Method | Objective | Gap to optimum | Time | Legal |\n|---|---|---|---|---|")
    for r in rows:
        name = {"ILP (scipy HiGHS)": "Exact ILP (HiGHS)", "ILP (PuLP/CBC)": "Exact ILP (PuLP/CBC)",
                "Greedy + repair": "Greedy", "Branch & bound": "Branch & bound (ours)"}.get(r.method, r.method)
        g = 100 * (opt - r.obj) / abs(opt) if np.isfinite(r.obj) else float("nan")
        legal = "yes" if r.feasible else "NO"
        say(f"    {name:24s} {r.obj:10.2f} {g:7.2f}% {r.seconds:7.2f}s  {legal}",
            f"| {name} | {r.obj:.2f} | {g:.2f}% | {r.seconds:.2f} s | {legal} |")
    bb = next((r for r in rows if r.method == "Branch & bound"), None)
    if bb is not None:
        say(f"    Our branch & bound: {bb.info.get('nodes')} nodes, proven gap "
            f"{bb.info.get('proven_gap_pct', float('nan')):.4f}%")


def step_scaling():
    import solvers as S
    import model as M
    header(6, "Scaling test (40 to 1000 players)")
    df, ok, dt = quiet("6_scaling", S.scaling, M.load_pool(verbose=False))
    if not ok:
        return failed("6_scaling")
    s = df.groupby(["n", "method"]).gap_pct.mean().unstack()
    say("    Mean gap to optimum (%) by pool size:")
    say("    " + s.round(2).to_string().replace("\n", "\n    "), "```\n" + s.round(2).to_string() + "\n```")
    say(f"    ({dt:.0f} s; full table in results/scaling.csv)")


def step_sensitivity():
    import sensitivity as SE
    header(3, "Sensitivity and duality")
    _, ok, dt = quiet("3_sensitivity", SE.main)
    if not ok:
        return failed("3_sensitivity")
    ps = pd.read_csv(C.RESULTS / "sens_purse.csv")
    lg = pd.read_csv(C.RESULTS / "sens_lagrangian.csv")
    rs = pd.read_csv(C.RESULTS / "sens_rules.csv")
    lam = lg.loc[lg.L.idxmin()]
    v = ps.set_index("purse")
    say(f"    Value of 1 extra crore   {v.purse_shadow_price.get(40, np.nan):.2f} at 40 cr  ->  "
        f"{v.purse_shadow_price.get(120, np.nan):.2f} at 120 cr  ->  {v.purse_shadow_price.get(200, np.nan):.2f} at 200 cr")
    say(f"    Lagrangian dual          lambda* = {lam.lam:.3f} rating/cr, bound {lam.L:.2f}  (= LP shadow price)")
    worst = rs[rs.delta_objective < 0].sort_values("delta_objective").head(3)
    for _, r in worst.iterrows():
        say(f"    Costly rule change       {r.rule} {r.value}:  {r.delta_objective:+.2f}")
    say("    Charts: results/sens_purse.png, results/sens_lagrangian.png")


def step_backtest():
    import backtest as B
    header(4, "Backtest: did the chosen XIs actually perform?")
    _, ok, dt = quiet("4_backtest", B.main)
    if not ok:
        return failed("4_backtest")
    bt = pd.read_csv(C.RESULTS / "backtest.csv")
    bt = bt[~bt.strategy.str.startswith("Random")]
    piv = bt.pivot(index="strategy", columns="year", values="pct_beats_random").round(0)
    piv["mean"] = piv.mean(axis=1).round(0)
    piv = piv.sort_values("mean", ascending=False).astype(int)
    piv.columns.name, piv.index.name = None, None
    say("    % of 300 random legal squads beaten (higher is better):")
    say("    " + piv.to_string().replace("\n", "\n    "), "```\n" + piv.to_string() + "\n```")
    say("    Chart: results/backtest.png")


def step_tests():
    header(5, "Self-tests")
    sys.path.insert(0, str(C.ROOT / "tests"))

    def run():
        import test_solvers as T
        T.test_all_solvers_legal_and_bnb_exact()
        T.test_dp_matches_ilp_xi()

    _, ok, dt = quiet("5_tests", run)
    say("    All tests passed: every solver legal, B&B = HiGHS, DP = ILP" if ok
        else "    !! A test FAILED - see results/logs/5_tests.log")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Run the whole IPL auction optimization project.")
    ap.add_argument("--scaling", action="store_true", help="also run the slow scaling test")
    a = ap.parse_args()
    if not (C.PROCESSED / "players_2025.csv").exists() and not (C.PROCESSED / "players.csv").exists():
        print("Missing data/processed/players_2025.csv. Run first:\n"
              "    python src/data_prep.py\n    python src/valuation.py")
        sys.exit(1)

    t0 = time.perf_counter()
    say(LINE, "# IPL Auction Optimization - results summary")
    say("  IPL AUCTION OPTIMIZATION - RESULTS SUMMARY", "")
    say(LINE, "")
    for step in (step_optimal, step_methods, step_sensitivity, step_backtest, step_tests):
        step()
    if a.scaling:
        step_scaling()
    say(f"\n{LINE}", "")
    say(f"  Done in {time.perf_counter() - t0:.0f} s. Tables and charts: results/   Logs: results/logs/",
        f"\n_Generated by `python src/run_all.py` in {time.perf_counter() - t0:.0f} s._")
    say(LINE, "")
    (C.RESULTS / "SUMMARY.md").write_text("\n".join(summary_md), encoding="utf-8")
    print("  Summary saved to results/SUMMARY.md")


if __name__ == "__main__":
    main()
