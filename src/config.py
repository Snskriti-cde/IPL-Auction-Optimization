"""
config.py - single source of truth for paths, rules and constants.

UNIT CONVENTION (important): every money value in the whole project is in
CRORE RUPEES (1 crore = 10,000,000 INR). Never mix lakh / crore / rupees
inside the code. Conversion happens ONCE, in data_prep.py.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
for _p in (PROCESSED, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

BBB_FILE = RAW / "ball_by_ball.csv"
AUCTION_DIR = RAW / "IPL_Auction"
NAME_OVERRIDES = ROOT / "data" / "name_overrides.csv"   # optional manual fixes

# ---- currency -------------------------------------------------------------
INR_PER_CRORE = 1e7
# The 2013 auction file is in US dollars. Approximate 2013 average rate.
USD_TO_INR_2013 = 54.4

# ---- IPL rules (2025 mega auction) ---------------------------------------
PURSE_CR = 120.0          # 2025 purse per franchise
SQUAD_MIN, SQUAD_MAX = 18, 25
OVERSEAS_MAX_SQUAD = 8
OVERSEAS_MAX_XI = 4
XI_SIZE = 11
XI_MIN_ROLE = {"Batter": 3, "Bowler": 3, "All-Rounder": 1, "Wicketkeeper": 1}

# ---- data hygiene ---------------------------------------------------------
# Name-matching confidence levels written by data_prep.py
CONF_HIGH = "high"        # team + season + surname + initial agree, unique
CONF_LOW = "low"          # only surname + initial agree: needs human review
SEED = 42
