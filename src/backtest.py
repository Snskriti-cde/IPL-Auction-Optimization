r"""
backtest.py - out-of-sample test: did the optimised squads actually perform better?

THE QUESTION
  Every strategy chooses its squad and XI using ONLY information available before the
  auction (ratings from past seasons, prices, roles).  We then score the chosen XI with
  what really happened in the following season:
      realised XI value = sum of realized_value of the 11 chosen players
  (realized_value = runs above average the player actually produced that season, 0 if he
   did not play).  Nothing from that season is used to choose.

STRATEGIES (same rules, same purse)
  Optimal ILP      maximise expected rating                        (our model, HiGHS)
  Robust ILP       maximise rating - KAPPA * rating_sd             (penalise uncertain players)
  Greedy           rating-per-crore greedy from solvers.py
  Market           maximise total PRICE = "buy who the market valued most"
  Random           RANDOM_N random legal squads (XI picked by rating) -> a distribution
  Hindsight        maximise realized_value itself: the best squad possible with perfect
                   foresight.  Not a real strategy, it is the ceiling.

HOW TO READ THE RESULT
  For each auction year we report every strategy's realised XI value, its percentile among
  the random squads, and the share of the hindsight ceiling it captured.  A good strategy
  should beat most random squads in most years.  With only one squad per strategy per year,
  single numbers are noisy: look at the pattern across years, not one value.

AUCTIONS
  2022 and 2025 are mega auctions (full pools, the main test).  2023 and 2024 are small
  mini auctions; we treat each as a hypothetical fresh auction with a purse scaled to the
  pool (same share of total pool spend as 120 cr is of the 2025 pool), so read them as
  supporting evidence only.

Run:   python src/backtest.py          (~1 min)
Writes results/backtest.csv, backtest_random.csv, backtest.png
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import config as C
import model as M
import solvers as S

YEARS = (2022, 2023, 2024, 2025)
MEGA = {2022, 2025}
PURSE_REAL = {2022: 90.0, 2025: 120.0}      # actual mega-auction purses
KAPPA = 1.0                                  # robust penalty: rating - KAPPA * sd
RANDOM_N = 300


def load_year(year: int):
    df = pd.read_csv(C.PROCESSED / f"players_{year}.csv")
    df = df[(df.role != "Unknown") & df.price_cr.notna() & df.rating.notna()].reset_index(drop=True)
    df["realized_value"] = df["realized_value"].fillna(0.0)
    return df


def purse_for(year: int, df: pd.DataFrame, ref_share: float) -> float:
    if year in PURSE_REAL:
        return PURSE_REAL[year]
    return round(float(df.price_cr.sum()) * ref_share, 1)


def xi_by(prob, squad_mask, score):
    """Best legal XI inside a squad according to `score` (DP from model.py)."""
    p = replace(prob, rating=np.asarray(score, float))
    _, xi = M.best_xi(p, np.flatnonzero(squad_mask))
    y = np.zeros(prob.n, bool)
    if xi is not None:
        y[xi] = True
    return y


def solve_with(prob, score):
    """Exact ILP using `score` as the rating; returns (x, y)."""
    sol = M.solve_milp(replace(prob, rating=np.asarray(score, float)))
    return sol.x, sol.y


def random_squads(prob, n, seed):
    rng = np.random.default_rng(seed)
    dens = S._density(prob)
    out = []
    for _ in range(n * 3):
        if len(out) >= n:
            break
        x = np.zeros(prob.n, bool)
        x[rng.choice(prob.n, int(rng.integers(C.SQUAD_MIN, C.SQUAD_MAX + 1)), replace=False)] = True
        x = S._repair(prob, x, rng.permutation(dens))      # random tie-breaks, legal squad
        if S._legal_squad(prob, x):
            y = xi_by(prob, x, prob.rating)
            if y.sum() == C.XI_SIZE:
                out.append((x, y))
    return out


def run_year(year: int, ref_share: float, seed: int = C.SEED):
    df = load_year(year)
    P = purse_for(year, df, ref_share)
    prob = M.Problem.from_frame(df, purse=P)
    real = df.realized_value.to_numpy(float)
    sd = df.rating_sd.to_numpy(float) if "rating_sd" in df else np.zeros(len(df))

    picks = {}
    picks["Optimal ILP"] = solve_with(prob, prob.rating)
    picks[f"Robust ILP (r - {KAPPA:g} sd)"] = solve_with(prob, prob.rating - KAPPA * sd)
    g = S.greedy_repair(prob)
    picks["Greedy"] = (g.x, g.y)
    picks["Market (max price)"] = solve_with(prob, prob.price)
    picks["Hindsight (ceiling)"] = solve_with(prob, real)

    rnd = random_squads(prob, RANDOM_N, seed + year)
    rnd_vals = np.array([real[y].sum() for _, y in rnd])

    ceiling = real[picks["Hindsight (ceiling)"][1]].sum()
    rows = []
    for name, (x, y) in picks.items():
        if x is None:
            continue
        v = real[y].sum()
        rows.append(dict(year=year, auction="mega" if year in MEGA else "mini", purse=P, pool=prob.n,
                         strategy=name, expected_xi=float(prob.rating[y].sum()), realised_xi=float(v),
                         xi_players_who_played=int((df.played_that_season.to_numpy()[y] > 0).sum()),
                         cost=float(prob.price[x].sum()),
                         pct_beats_random=float(100 * (rnd_vals < v).mean()),
                         share_of_ceiling=float(100 * v / ceiling) if ceiling > 0 else np.nan))
    rows.append(dict(year=year, auction="mega" if year in MEGA else "mini", purse=P, pool=prob.n,
                     strategy=f"Random (median of {len(rnd)})", expected_xi=np.nan,
                     realised_xi=float(np.median(rnd_vals)), pct_beats_random=50.0,
                     share_of_ceiling=float(100 * np.median(rnd_vals) / ceiling) if ceiling > 0 else np.nan))
    rand_df = pd.DataFrame(dict(year=year, realised_xi=rnd_vals))
    return pd.DataFrame(rows), rand_df


def kappa_sweep(ref_share, kappas=(0, 0.5, 1, 1.5, 2, 3), seed=C.SEED) -> pd.DataFrame:
    """Robust ILP for several penalties KAPPA: is the robust result stable or a lucky choice?"""
    table = {}
    for yr in YEARS:
        df = load_year(yr)
        prob = M.Problem.from_frame(df, purse=purse_for(yr, df, ref_share))
        real, sd = df.realized_value.to_numpy(float), df.rating_sd.to_numpy(float)
        rnd = np.array([real[y].sum() for _, y in random_squads(prob, RANDOM_N, seed + yr)])
        for k in kappas:
            _, y = solve_with(prob, prob.rating - k * sd)
            v = real[y].sum()
            table.setdefault(f"kappa {k:g}", {})[yr] = f"{v:7.0f} ({100 * (rnd < v).mean():3.0f}%)"
    return pd.DataFrame(table).T


def plot(res, rnd, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    years = sorted(res.year.unique())
    fig, axes = plt.subplots(1, len(years), figsize=(4 * len(years), 4), sharey=False)
    marks = {"Optimal ILP": ("o", "C0"), f"Robust ILP (r - {KAPPA:g} sd)": ("s", "C2"),
             "Greedy": ("^", "C1"), "Market (max price)": ("D", "C3"), "Hindsight (ceiling)": ("*", "k")}
    for ax, yr in zip(np.atleast_1d(axes), years):
        r = rnd[rnd.year == yr].realised_xi
        ax.hist(r, bins=25, color="lightgrey", label="random legal squads")
        for name, (mk, col) in marks.items():
            row = res[(res.year == yr) & (res.strategy == name)]
            if len(row):
                v = row.realised_xi.iloc[0]
                ax.axvline(v, color=col, lw=1.5)
                ax.plot([v], [0], mk, color=col, ms=10, label=name, clip_on=False)
        kind = res[res.year == yr].auction.iloc[0]
        ax.set(title=f"{yr} ({kind} auction)", xlabel="realised XI value (runs above avg)")
    np.atleast_1d(axes)[0].set_ylabel("number of random squads")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle("Out-of-sample: how the chosen XIs actually performed the next season")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    pd.set_option("display.width", 220)
    ref = load_year(2025)
    ref_share = PURSE_REAL[2025] / float(ref.price_cr.sum())
    results, randoms = [], []
    for yr in YEARS:
        r, rd = run_year(yr, ref_share)
        results.append(r); randoms.append(rd)
        print(f"\n=== {yr} ({r.auction.iloc[0]} auction) | pool {r.pool.iloc[0]} | purse {r.purse.iloc[0]:g} cr ===")
        print(r[["strategy", "expected_xi", "realised_xi", "xi_players_who_played", "pct_beats_random",
                 "share_of_ceiling"]].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    res, rnd = pd.concat(results), pd.concat(randoms)
    res.to_csv(C.RESULTS / "backtest.csv", index=False)
    rnd.to_csv(C.RESULTS / "backtest_random.csv", index=False)
    plot(res, rnd, C.RESULTS / "backtest.png")

    print("\n=== SUMMARY: percentile vs random squads (higher = better) ===")
    piv = res[~res.strategy.str.startswith("Random")].pivot(index="strategy", columns="year", values="pct_beats_random")
    piv["mean (all)"] = piv.mean(axis=1)
    piv["mean (mega)"] = piv[[y for y in YEARS if y in MEGA]].mean(axis=1)
    print(piv.round(0).to_string())

    print("\n=== KAPPA SWEEP: realised XI value (percentile vs random) as the uncertainty penalty grows ===")
    ks = kappa_sweep(ref_share)
    print(ks.to_string())
    ks.to_csv(C.RESULTS / "backtest_kappa.csv")
    print(f"\nsaved backtest.csv, backtest_random.csv, backtest_kappa.csv, backtest.png to {C.RESULTS}")


if __name__ == "__main__":
    main()
