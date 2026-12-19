"""
data_prep.py - turns the two raw sources into clean, linked tables.

INPUTS
  data/raw/ball_by_ball.csv           (one row per delivery, 2008-2026)
  data/raw/IPL_Auction/*.csv          (one file per auction year, 14 schemas)

OUTPUTS (data/processed/)
  player_season_stats.csv   one row per (player, season) with batting/bowling stats
  auction_all.csv           all auctions, unified schema, price in CRORE INR,
                            plus the matched ball-by-ball player name + confidence
  name_review.csv           rows a human should check (low confidence / unmatched)

Run:  python src/data_prep.py
"""
import re
import unicodedata

import pandas as pd

import config as C

TEAM_ALIAS = {                       # franchise renames -> one canonical name
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
BOWLER_CREDIT = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
NOT_OUT = {"retired hurt"}           # retired hurt is not a dismissal


def canon_team(s):
    s = str(s).strip()
    return TEAM_ALIAS.get(s, s)


# ---------------------------------------------------------------------------
# 1. BALL-BY-BALL  ->  per player per season statistics
# ---------------------------------------------------------------------------
def build_player_season_stats() -> pd.DataFrame:
    b = pd.read_csv(C.BBB_FILE, low_memory=False)
    b["year"] = pd.to_datetime(b["date"]).dt.year          # real calendar year
    b = b[b["innings"] <= 2].copy()                         # drop super overs
    b["batting_team"] = b["batting_team"].map(canon_team)
    b["bowling_team"] = b["bowling_team"].map(canon_team)

    # --- batting side: a wide is NOT a ball faced; a no-ball IS ------------
    b["faced"] = (b["wides"] == 0).astype(int)
    out_mask = (b["is_wicket"] == 1) & (~b["wicket_kind"].isin(NOT_OUT))
    b["four"] = (b["batter_runs"] == 4).astype(int)
    b["six"] = (b["batter_runs"] == 6).astype(int)

    bat = b.groupby(["batter", "year"]).agg(
        bat_runs=("batter_runs", "sum"), bat_balls=("faced", "sum"),
        fours=("four", "sum"), sixes=("six", "sum"),
    ).reset_index().rename(columns={"batter": "player"})
    # dismissals are credited to wicket_player_out (so a non-striker run-out counts)
    dis = b[out_mask].groupby(["wicket_player_out", "year"]).size().rename("bat_outs").reset_index()
    dis = dis.rename(columns={"wicket_player_out": "player"})
    # phase-specific batting (death overs = 16-20)
    d = b[b["is_death_overs"] == 1].groupby(["batter", "year"]).agg(
        death_runs=("batter_runs", "sum"), death_balls=("faced", "sum"),
    ).reset_index().rename(columns={"batter": "player"})
    pp = b[b["is_powerplay"] == 1].groupby(["batter", "year"]).agg(
        pp_runs=("batter_runs", "sum"), pp_balls=("faced", "sum"),
    ).reset_index().rename(columns={"batter": "player"})

    # --- bowling side: legal ball = no wide and no no-ball ------------------
    b["legal"] = ((b["wides"] == 0) & (b["noballs"] == 0)).astype(int)
    b["runs_against"] = b["batter_runs"] + b["wides"] + b["noballs"]   # byes/leg-byes not charged
    b["bowl_wkt"] = ((b["is_wicket"] == 1) & b["wicket_kind"].isin(BOWLER_CREDIT)).astype(int)
    bowl = b.groupby(["bowler", "year"]).agg(
        bowl_balls=("legal", "sum"), bowl_runs=("runs_against", "sum"), bowl_wkts=("bowl_wkt", "sum"),
    ).reset_index().rename(columns={"bowler": "player"})
    bd = b[b["is_death_overs"] == 1].groupby(["bowler", "year"]).agg(
        death_bowl_balls=("legal", "sum"), death_bowl_runs=("runs_against", "sum"),
        death_bowl_wkts=("bowl_wkt", "sum"),
    ).reset_index().rename(columns={"bowler": "player"})
    bpp = b[b["is_powerplay"] == 1].groupby(["bowler", "year"]).agg(
        pp_bowl_balls=("legal", "sum"), pp_bowl_runs=("runs_against", "sum"),
        pp_bowl_wkts=("bowl_wkt", "sum"),
    ).reset_index().rename(columns={"bowler": "player"})

    keys = ["player", "year"]
    stats = bat
    for part in (dis, d, pp, bowl, bd, bpp):
        stats = stats.merge(part, on=keys, how="outer")
    # a player who only bowled (or only batted) in a season has NaN for the other side
    num = [c for c in stats.columns if c not in keys]
    stats[num] = stats[num].fillna(0)

    # which franchise did he play for (team with most appearances that season)
    t1 = b[["batter", "year", "batting_team"]].set_axis(["player", "year", "team"], axis=1)
    t2 = b[["bowler", "year", "bowling_team"]].set_axis(["player", "year", "team"], axis=1)
    team = (pd.concat([t1, t2]).groupby(["player", "year"])["team"]
            .agg(lambda s: s.value_counts().idxmax()).reset_index())
    stats = stats.merge(team, on=keys, how="left")
    return stats.sort_values(keys).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. AUCTIONS -> one unified table (price in crore INR)
# ---------------------------------------------------------------------------
ROLE_MAP = {"batsman": "Batter", "batter": "Batter", "bowler": "Bowler",
            "all-rounder": "All-Rounder", "all rounder": "All-Rounder",
            "wicket keeper": "Wicketkeeper", "wicket-keeper": "Wicketkeeper",
            "wicketkeeper": "Wicketkeeper"}


def _digits(x):
    s = re.sub(r"[^\d]", "", str(x))
    return float(s) if s else float("nan")


def parse_auctions() -> pd.DataFrame:
    frames = []
    for f in sorted(C.AUCTION_DIR.glob("*.csv")):
        year = int(re.search(r"(\d{4})", f.name).group(1))
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        d = d.loc[:, [c for c in d.columns if not c.startswith("Unnamed") and c != ""]]
        price_col = next(c for c in d.columns if "Winning" in c or c.startswith("Price"))
        raw = d[price_col].map(_digits)
        price_cr = raw * C.USD_TO_INR_2013 / C.INR_PER_CRORE if year == 2013 else raw / C.INR_PER_CRORE
        out = pd.DataFrame({
            "auction_year": year,
            "name": d["Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
            "team": d["TeamName"].astype(str).str.strip().map(canon_team),
            "price_cr": price_cr,
            "role_auction": d["Role"].astype(str).str.strip().str.lower().map(ROLE_MAP) if "Role" in d else None,
            "nationality": d["Nationality"].astype(str).str.strip() if "Nationality" in d else None,
            "base_price_cr": d["BasePrices in Rs"].map(_digits) / C.INR_PER_CRORE if "BasePrices in Rs" in d else float("nan"),
            "capped": d["Capped/UnCapped"].astype(str).str.strip() if "Capped/UnCapped" in d else None,
        })
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. NAME MATCHING (auction full name -> ball-by-ball "initials + surname")
# ---------------------------------------------------------------------------
def _tokens(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z ]", " ", s).split()


def _bbb_signature(name):
    """('surname', {possible first-name initials}) for a name like 'PWH de Silva'."""
    t = _tokens(name)
    if not t:
        return None
    letters = set()
    for x in t[:-1]:
        letters.add(x[0].lower())
        if x.isupper() and len(x) <= 4:          # an initials block such as 'PWH'
            letters |= set(x.lower())
    return t[-1].lower(), letters


def _compatible(auction_name, sig):
    ta = _tokens(auction_name)
    if not ta or sig is None:
        return False
    last, letters = sig
    return ta[-1].lower() == last and (len(ta) == 1 or ta[0][0].lower() in letters)


def match_names(auction: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Precision-first matching.

    HIGH : candidate also played for the SAME franchise in the SAME season
           (surname + initial + team + year must all agree, and be unique).
    LOW  : only surname + initial agree and the candidate is unique overall.
           False positives exist at this level (e.g. 'Rahul Sharma' -> 'RG Sharma'),
           so LOW rows are NOT used downstream unless confirmed by hand.
    Manual fixes in data/name_overrides.csv (auction_year,name,bbb_name) win.
    """
    players = pd.unique(stats["player"])
    sig = {p: _bbb_signature(p) for p in players}
    by_last = {}
    for p, s in sig.items():
        if s:
            by_last.setdefault(s[0], []).append(p)
    played = stats.groupby(["year", "team"])["player"].agg(set).to_dict()

    overrides = {}
    if C.NAME_OVERRIDES.exists():
        ov = pd.read_csv(C.NAME_OVERRIDES)
        overrides = {(int(r.auction_year), r["name"]): r.bbb_name for _, r in ov.iterrows()}

    matched, conf = [], []
    for y, t, n in zip(auction["auction_year"], auction["team"], auction["name"]):
        if (y, n) in overrides:
            matched.append(overrides[(y, n)]); conf.append(C.CONF_HIGH); continue
        ta = _tokens(n)
        cands = [p for p in by_last.get(ta[-1].lower(), []) if _compatible(n, sig[p])] if ta else []
        same_team = [p for p in cands if p in played.get((y, t), set())]
        if len(same_team) == 1:
            matched.append(same_team[0]); conf.append(C.CONF_HIGH)
        elif len(cands) == 1:
            matched.append(cands[0]); conf.append(C.CONF_LOW)
        else:
            matched.append(None); conf.append("none" if not cands else "ambiguous")
    out = auction.copy()
    out["bbb_name"], out["match_conf"] = matched, conf
    return out


# ---------------------------------------------------------------------------
def main():
    print("[1/3] Aggregating ball-by-ball ...")
    stats = build_player_season_stats()
    stats.to_csv(C.PROCESSED / "player_season_stats.csv", index=False)
    print(f"      {len(stats):,} player-seasons, {stats['player'].nunique():,} players, "
          f"years {stats['year'].min()}-{stats['year'].max()}")

    print("[2/3] Parsing auctions ...")
    auction = parse_auctions()
    print(f"      {len(auction):,} sold players across {auction['auction_year'].nunique()} auctions")

    print("[3/3] Matching names ...")
    auction = match_names(auction, stats)
    auction.to_csv(C.PROCESSED / "auction_all.csv", index=False)
    review = auction[auction["match_conf"] != C.CONF_HIGH]
    review.to_csv(C.PROCESSED / "name_review.csv", index=False)

    print("\nMatch quality (share of sold players):")
    print(auction["match_conf"].value_counts(normalize=True).round(3).to_string())
    t = auction.groupby("auction_year")["match_conf"].apply(lambda s: round((s == C.CONF_HIGH).mean() * 100))
    print("\nHIGH-confidence match % by auction year:\n", t.to_dict())


if __name__ == "__main__":
    main()
