"""
valuation.py - turns pre-auction ball-by-ball history into ONE rating per
auctioned player, plus an uncertainty estimate.  Output feeds the optimizer.

INPUTS  (data/processed/, made by data_prep.py)
    player_season_stats.csv      one row per (player, season)
    auction_all.csv             all auctions, price in crore, name links
  optional hand-made files (data/)
    name_overrides.csv          auction_year,name,bbb_name         (fix name matches)
    player_overrides.csv        auction_year,name,role,is_overseas (fix roles/nationality)

OUTPUTS
    data/processed/players_<year>.csv   candidate pool for that auction year
    data/processed/players.csv          copy of the target year (default 2025)
    results/valuation_cv_<year>.csv     parameter-tuning table (for the report)
    data/processed/role_review_<year>.csv  players whose role still needs a human

Run:   python src/valuation.py                # target 2025
       python src/valuation.py --year 2024
       python src/valuation.py --all          # 2022..2025, for the rolling backtest

THE MODEL IN ONE PARAGRAPH
  1. For each player-season compute "value" = runs above an average player
     who faced the same phase mix (powerplay / middle / death) in that same
     season.  Wickets are converted to runs with WICKET_RUNS.
  2. Per-ball skill is estimated from PAST seasons only, with recency weights
     (decay^age) and shrinkage toward the "rookie" average:
            skill = (sum_w value + k * prior) / (sum_w balls + k)
     k and decay are chosen by WALK-FORWARD cross-validation (never by looking
     at the season being predicted).
  3. rating = skill_bat * expected_bat_balls + skill_bowl * expected_bowl_balls
     = expected runs above average over a season, if he plays his usual role.
  4. rating_sd = posterior standard deviation (wide for thin histories).
"""
import argparse
import re
import unicodedata

import numpy as np
import pandas as pd

import config as C

# ---------------------------------------------------------------------------
# Model assumptions (all documented; change here, nowhere else)
# ---------------------------------------------------------------------------
WICKET_RUNS = 12.0            # run-equivalent of one wicket (assumption, see sensitivity)
K_GRID = [0, 100, 300, 600, 1000, 1500, 2500, 4000, 8000]   # shrinkage strength (balls)
DECAY_GRID = [1.0, 0.85, 0.7, 0.5]                          # recency weight per year of age
CV_FIRST_TARGET = 2012        # first season used as a prediction target in tuning
MIN_TEST = {"bat": 60, "bowl": 48}      # min balls in target season to count in tuning
ROOKIE_MIN_YEAR = 2009        # 2008 is excluded: everybody is a "rookie" in year 1
VOL_MIN = {"bat": 30, "bowl": 24}       # min balls for a rookie season to count as "played"
POOL_YEARS_WITH_NATIONALITY = range(2022, 2027)

SIDES = ("bat", "bowl")


# ---------------------------------------------------------------------------
# 1. Season values: runs above a phase-adjusted league average
# ---------------------------------------------------------------------------
def season_values(stats: pd.DataFrame, wicket_runs: float = WICKET_RUNS) -> pd.DataFrame:
    s = stats.copy()
    # ---- batting ----------------------------------------------------------
    s["mid_balls"] = (s.bat_balls - s.pp_balls - s.death_balls).clip(lower=0)
    s["mid_runs"] = s.bat_runs - s.pp_runs - s.death_runs
    g = s.groupby("year")[["bat_runs", "bat_balls", "bat_outs", "pp_runs", "pp_balls",
                           "death_runs", "death_balls", "mid_runs", "mid_balls"]].sum()
    lg = pd.DataFrame({
        "b_pp": g.pp_runs / g.pp_balls, "b_d": g.death_runs / g.death_balls,
        "b_mid": g.mid_runs / g.mid_balls, "b_out": g.bat_outs / g.bat_balls})
    s = s.join(lg, on="year")
    exp_runs = s.pp_balls * s.b_pp + s.death_balls * s.b_d + s.mid_balls * s.b_mid
    s["bat_value"] = (s.bat_runs - exp_runs) - wicket_runs * (s.bat_outs - s.b_out * s.bat_balls)

    # ---- bowling ----------------------------------------------------------
    s["mid_bowl_balls"] = (s.bowl_balls - s.pp_bowl_balls - s.death_bowl_balls).clip(lower=0)
    s["mid_bowl_runs"] = s.bowl_runs - s.pp_bowl_runs - s.death_bowl_runs
    s["mid_bowl_wkts"] = s.bowl_wkts - s.pp_bowl_wkts - s.death_bowl_wkts
    g = s.groupby("year")[["pp_bowl_balls", "pp_bowl_runs", "pp_bowl_wkts",
                           "death_bowl_balls", "death_bowl_runs", "death_bowl_wkts",
                           "mid_bowl_balls", "mid_bowl_runs", "mid_bowl_wkts"]].sum()
    lg = pd.DataFrame({
        "c_pp": g.pp_bowl_runs / g.pp_bowl_balls, "c_d": g.death_bowl_runs / g.death_bowl_balls,
        "c_mid": g.mid_bowl_runs / g.mid_bowl_balls,
        "w_pp": g.pp_bowl_wkts / g.pp_bowl_balls, "w_d": g.death_bowl_wkts / g.death_bowl_balls,
        "w_mid": g.mid_bowl_wkts / g.mid_bowl_balls})
    s = s.join(lg, on="year")
    exp_conc = s.pp_bowl_balls * s.c_pp + s.death_bowl_balls * s.c_d + s.mid_bowl_balls * s.c_mid
    exp_wk = s.pp_bowl_balls * s.w_pp + s.death_bowl_balls * s.w_d + s.mid_bowl_balls * s.w_mid
    s["bowl_value"] = (exp_conc - s.bowl_runs) + wicket_runs * (s.bowl_wkts - exp_wk)

    first = s.groupby("player")["year"].transform("min")
    s["is_rookie_season"] = (s.year == first) & (s.year >= ROOKIE_MIN_YEAR)
    return s[["player", "year", "bat_balls", "bat_value", "bowl_balls", "bowl_value",
              "is_rookie_season"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Empirical-Bayes skill estimate from seasons BEFORE `as_of`
# ---------------------------------------------------------------------------
def rookie_prior(sv: pd.DataFrame, as_of: int, side: str):
    """Pooled per-ball value and typical volume of first-season players (< as_of)."""
    r = sv[sv.is_rookie_season & (sv.year < as_of) & (sv[f"{side}_balls"] > 0)]
    mu = r[f"{side}_value"].sum() / r[f"{side}_balls"].sum()
    played = r[r[f"{side}_balls"] >= VOL_MIN[side]]
    vol = float(played[f"{side}_balls"].median())
    return float(mu), vol


def history_agg(sv: pd.DataFrame, as_of: int, side: str, decay: float) -> pd.DataFrame:
    """Recency-weighted sums per player, using seasons < as_of only."""
    h = sv[(sv.year < as_of) & (sv[f"{side}_balls"] > 0)]
    w = decay ** (as_of - 1 - h.year)
    d = pd.DataFrame({"player": h.player, "w": w,
                      "N": w * h[f"{side}_balls"], "R": w * h[f"{side}_value"],
                      "seasons": 1})
    return d.groupby("player").sum()[["w", "N", "R", "seasons"]]


def noise_variance(sv: pd.DataFrame, as_of: int, side: str, min_balls: int = 10) -> float:
    """Per-ball variance of a season's value around a player's own mean
    (one-way ANOVA within-player estimate).  Used for the uncertainty."""
    h = sv[(sv.year < as_of) & (sv[f"{side}_balls"] >= min_balls)].copy()
    h["n"], h["v"] = h[f"{side}_balls"], h[f"{side}_value"]
    g = h.groupby("player")
    h["mbar"] = g.v.transform("sum") / g.n.transform("sum")
    h["cnt"] = g.n.transform("size")
    h = h[h.cnt >= 2]
    num = (h.n * (h.v / h.n - h.mbar) ** 2).sum()
    den = (h.groupby("player").size() - 1).sum()
    return float(num / den)


def tune(sv: pd.DataFrame, as_of: int, side: str) -> pd.DataFrame:
    """Walk-forward CV: predict each past season T (>= 2012) from seasons < T.
    Error = ball-weighted squared error of per-ball value on players with enough
    balls in T.  Never uses season >= as_of."""
    rows = []
    sums = {}                                         # (k, decay) -> [weighted SE, weight]
    prior_se = tot_w = 0.0
    for T in range(CV_FIRST_TARGET, as_of):
        mu, _ = rookie_prior(sv, T, side)
        test = sv[(sv.year == T) & (sv[f"{side}_balls"] >= MIN_TEST[side])]
        if test.empty:
            continue
        n_t = test[f"{side}_balls"].to_numpy()
        m_t = (test[f"{side}_value"] / test[f"{side}_balls"]).to_numpy()
        prior_se += float((n_t * (m_t - mu) ** 2).sum()); tot_w += float(n_t.sum())
        for d in DECAY_GRID:
            agg = history_agg(sv, T, side, d).reindex(test.player)
            N, R = agg.N.to_numpy(), agg.R.to_numpy()
            for k in K_GRID:
                with np.errstate(invalid="ignore", divide="ignore"):
                    pred = (R + k * mu) / (N + k)
                pred = np.where(np.isnan(pred) | ~np.isfinite(pred), mu, pred)   # no history -> prior
                acc = sums.setdefault((k, d), [0.0, 0.0])
                acc[0] += float((n_t * (m_t - pred) ** 2).sum()); acc[1] += float(n_t.sum())
    base = prior_se / tot_w
    for (k, d), (se, w) in sums.items():
        rows.append({"side": side, "k": k, "decay": d, "wmse": se / w,
                     "gain_vs_prior_pct": 100 * (1 - (se / w) / base)})
    out = pd.DataFrame(rows).sort_values("wmse").reset_index(drop=True)
    out["prior_only_wmse"] = base
    return out


# ---------------------------------------------------------------------------
# 3. Roles / nationality helpers
# ---------------------------------------------------------------------------
def load_auction() -> pd.DataFrame:
    au = pd.read_csv(C.PROCESSED / "auction_all.csv")
    au = au.drop_duplicates(["auction_year", "name", "team"]).reset_index(drop=True)
    if C.NAME_OVERRIDES.exists():                      # manual name fixes always win
        ov = pd.read_csv(C.NAME_OVERRIDES)
        key = {(int(r.auction_year), r["name"]): r.bbb_name for _, r in ov.iterrows()}
        hit = [(y, n) in key for y, n in zip(au.auction_year, au.name)]
        au.loc[hit, "bbb_name"] = [key[(y, n)] for y, n in zip(au.auction_year[hit], au.name[hit])]
        au.loc[hit, "match_conf"] = C.CONF_HIGH
    return au


def load_player_overrides() -> dict:
    f = C.ROOT / "data" / "player_overrides.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    return {(int(r.auction_year), r["name"]): r for _, r in d.iterrows()}


def derive_role(bat_balls: float, bowl_balls: float) -> str:
    """Role from career ball counts.  Cannot detect wicketkeepers (not in the data)."""
    if bowl_balls >= 150 and bat_balls >= 200:
        return "All-Rounder"
    if bowl_balls >= 150:
        return "Bowler"
    if bat_balls >= 60:
        return "Batter"
    return "Unknown"


def label_history(au: pd.DataFrame, as_of: int):
    """Latest known role label + 'ever a wicketkeeper' flag per player (auctions <= as_of)."""
    h = au[(au.auction_year <= as_of) & au.role_auction.notna()].copy()
    h["key"] = np.where(h.match_conf == C.CONF_HIGH, h.bbb_name, h.name)
    h = h.sort_values("auction_year")
    last = h.groupby("key")["role_auction"].last().to_dict()
    keeper = h[h.role_auction == "Wicketkeeper"].groupby("key").size().to_dict()
    return last, keeper


# ---------------------------------------------------------------------------
# 4. Build the pool for one auction year
# ---------------------------------------------------------------------------
def build_pool(as_of: int, stats: pd.DataFrame, au: pd.DataFrame, wicket_runs: float):
    assert as_of in POOL_YEARS_WITH_NATIONALITY, "pool needs nationality data (>= 2022)"
    sv = season_values(stats, wicket_runs)

    # --- tune on past seasons only, then fit the final skill estimates -----
    cv_tables, best, prior, sigma2, agg = [], {}, {}, {}, {}
    for side in SIDES:
        t = tune(sv, as_of, side)
        cv_tables.append(t)
        best[side] = (int(t.k.iloc[0]), float(t.decay.iloc[0]))
        prior[side] = rookie_prior(sv, as_of, side)
        sigma2[side] = noise_variance(sv, as_of, side)
        agg[side] = history_agg(sv, as_of, side, best[side][1])
    cv = pd.concat(cv_tables, ignore_index=True)

    pool = au[au.auction_year == as_of].copy().reset_index(drop=True)
    ovr = load_player_overrides()
    last_role, keeper_cnt = label_history(au, as_of)
    career = stats[stats.year < as_of].groupby("player")[["bat_balls", "bowl_balls"]].sum()

    recs = []
    for _, r in pool.iterrows():
        bbb = r.bbb_name if r.match_conf == C.CONF_HIGH else None
        key = bbb if bbb else r["name"]
        # ----- role & keeper -------------------------------------------------
        role = last_role.get(key) or last_role.get(r["name"])
        is_keeper = (keeper_cnt.get(key, 0) + keeper_cnt.get(r["name"], 0)) > 0
        if role is None:
            if bbb and bbb in career.index:
                role = derive_role(*career.loc[bbb, ["bat_balls", "bowl_balls"]])
            else:
                role = "Unknown"
        if is_keeper:
            role = "Wicketkeeper"
        overseas = (r.nationality == "Overseas")
        o = ovr.get((as_of, r["name"]))
        if o is not None:
            if isinstance(o.get("role"), str) and o["role"]:
                role = o["role"]; is_keeper = (role == "Wicketkeeper")
            if not pd.isna(o.get("is_overseas")):
                overseas = bool(int(o["is_overseas"]))

        # ----- skill, volume, uncertainty -----------------------------------
        out = {}
        for side in SIDES:
            k, d = best[side]
            mu, rookie_vol = prior[side]
            a = agg[side].loc[bbb] if (bbb and bbb in agg[side].index) else None
            if a is None:
                N, R, seasons, vol = 0.0, 0.0, 0, 0.0
            else:
                N, R, seasons = a.N, a.R, int(a.seasons)
                # expected volume: recency-weighted mean balls per ACTIVE season
                vol = N / a.w
            skill = (R + k * mu) / (N + k)
            sd_ball = np.sqrt(sigma2[side] / (N + max(k, 1)))
            if a is None:     # no pre-auction history: volume from role + rookie norm
                uses = {"bat": role in ("Batter", "Wicketkeeper", "All-Rounder", "Unknown"),
                        "bowl": role in ("Bowler", "All-Rounder", "Unknown")}[side]
                vol = rookie_vol * (0.5 if role == "Unknown" else 1.0) if uses else 0.0
            out[side] = dict(skill=skill, vol=vol, sd=vol * sd_ball, seasons=seasons, N=N)

        bat_rating = out["bat"]["skill"] * out["bat"]["vol"]
        bowl_rating = out["bowl"]["skill"] * out["bowl"]["vol"]
        recs.append({
            "player": r["name"], "bbb_name": bbb, "auction_year": as_of, "team": r.team,
            "role": role, "is_keeper": int(is_keeper), "is_overseas": int(overseas),
            "price_cr": r.price_cr, "base_price_cr": r.base_price_cr, "capped": r.capped,
            "match_conf": r.match_conf,
            "hist_bat_balls": round(out["bat"]["N"]), "hist_bowl_balls": round(out["bowl"]["N"]),
            "hist_seasons": max(out["bat"]["seasons"], out["bowl"]["seasons"]),
            "skill_bat": out["bat"]["skill"], "skill_bowl": out["bowl"]["skill"],
            "exp_bat_balls": out["bat"]["vol"], "exp_bowl_balls": out["bowl"]["vol"],
            "batting_rating": bat_rating, "bowling_rating": bowl_rating,
            "rating": bat_rating + bowl_rating,
            "rating_sd": float(np.hypot(out["bat"]["sd"], out["bowl"]["sd"])),
        })
    players = pd.DataFrame(recs)

    # --- realised value in the season after the auction (BACKTEST TARGET ONLY)
    real = sv[sv.year == as_of].set_index("player")
    rv = (real.bat_value + real.bowl_value)
    players["realized_value"] = players.bbb_name.map(rv).fillna(0.0)
    players["played_that_season"] = players.bbb_name.isin(real.index).astype(int)
    meta = dict(best=best, prior=prior, sigma2=sigma2, wicket_runs=wicket_runs)
    return players, cv, meta


# ---------------------------------------------------------------------------
# 5. Reports
# ---------------------------------------------------------------------------
def report(players: pd.DataFrame, cv: pd.DataFrame, meta: dict, as_of: int):
    print(f"\n=== VALUATION REPORT, auction {as_of} (ratings use seasons < {as_of}) ===")
    print(f"Wicket value assumption: {meta['wicket_runs']} runs")
    for side in SIDES:
        k, d = meta["best"][side]
        t = cv[cv.side == side]
        row = t.iloc[0]
        raw = t[(t.k == 0) & (t.decay == 1.0)].iloc[0]
        print(f"[{side}] tuned k={k} balls, decay={d} | rookie prior {meta['prior'][side][0]:+.4f} "
              f"runs/ball | noise var/ball {meta['sigma2'][side]:.2f}")
        print(f"       walk-forward error: prior-only {row.prior_only_wmse:.3f} | "
              f"raw career avg {raw.wmse:.3f} | tuned {row.wmse:.3f} "
              f"({row.gain_vs_prior_pct:.1f}% better than prior-only)")

    n = len(players); hist = players.hist_seasons > 0
    spend = players.price_cr.sum()
    print(f"\nPool: {n} players, spend {spend:.1f} cr | with pre-auction history: "
          f"{hist.sum()} players = {100*players.price_cr[hist].sum()/spend:.0f}% of spend")
    print("Roles:", players.role.value_counts().to_dict(),
          "| keepers:", int(players.is_keeper.sum()), "| overseas:", int(players.is_overseas.sum()))

    d = players[hist]
    if len(d) > 10:
        sp = lambda a, b: d[a].corr(d[b], method="spearman")
        print(f"\nBacktest on players with history (n={len(d)}), Spearman vs realised "
              f"{as_of} value:")
        print(f"   rating        : {sp('rating','realized_value'):+.3f}")
        print(f"   auction price : {sp('price_cr','realized_value'):+.3f}")
        top = lambda col: d.nlargest(15, col).realized_value.mean()
        print(f"   mean realised value of top-15 by rating: {top('rating'):+.1f} runs | "
              f"top-15 by price: {top('price_cr'):+.1f} runs | pool average: {d.realized_value.mean():+.1f}")
    unk = players[players.role == "Unknown"]
    if len(unk):
        print(f"\n!! {len(unk)} players have role 'Unknown' -> see role_review_{as_of}.csv "
              f"and add them to data/player_overrides.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--all", action="store_true", help="build 2022..2025 for rolling backtest")
    ap.add_argument("--wicket", type=float, default=WICKET_RUNS, help="runs per wicket")
    a = ap.parse_args()

    stats = pd.read_csv(C.PROCESSED / "player_season_stats.csv")
    au = load_auction()
    years = list(range(2022, 2026)) if a.all else [a.year]
    for y in years:
        players, cv, meta = build_pool(y, stats, au, a.wicket)
        players.to_csv(C.PROCESSED / f"players_{y}.csv", index=False)
        cv.to_csv(C.RESULTS / f"valuation_cv_{y}.csv", index=False)
        players[players.role == "Unknown"].to_csv(C.PROCESSED / f"role_review_{y}.csv", index=False)
        if y == a.year:
            players.to_csv(C.PROCESSED / "players.csv", index=False)
        report(players, cv, meta, y)
    print(f"\nWrote players.csv (auction {a.year}) to {C.PROCESSED}")


if __name__ == "__main__":
    main()
