"""Central configuration. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

import nflreadpy as nfl

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = Path(os.environ.get("DUCKDB_PATH", ROOT / "data" / "fantasy.duckdb"))
GOLD_DIR = ROOT / "data" / "gold"

# ESPN league
LEAGUE_ID = int(os.environ.get("ESPN_LEAGUE_ID", "436700"))
# Defaults to the current NFL season, so the pipeline keeps working next year without changes
SEASON = int(os.environ.get("NFL_SEASON") or nfl.get_current_season())
# previous seasons loaded as training/backtest data for the long-term (rest-of-season) model
HISTORY_SEASONS = int(os.environ.get("HISTORY_SEASONS", "1"))
# last fantasy week incl. playoffs; default: regular season + playoff rounds from ESPN settings
FANTASY_LAST_WEEK = (
    int(os.environ["FANTASY_LAST_WEEK"]) if os.environ.get("FANTASY_LAST_WEEK") else None
)
MY_TEAM_NAME = os.environ.get("MY_TEAM_NAME", "Show me your TDs")
MY_TEAM_ID = os.environ.get("MY_TEAM_ID")  # optional, overrides the name lookup

# Only needed for private leagues (cookies from espn.com). League 436700 is public.
ESPN_S2 = os.environ.get("ESPN_S2") or None
ESPN_SWID = os.environ.get("ESPN_SWID") or None

# How many free agents to pull per run
FREE_AGENT_POOL = int(os.environ.get("FREE_AGENT_POOL", "300"))

# Scoring: "ppr" | "half" | "std". Must match the dbt var `scoring` (dbt reads the same env var).
SCORING = os.environ.get("SCORING", "ppr")
if SCORING not in ("ppr", "half", "std"):
    raise ValueError(f"SCORING must be ppr, half or std, got {SCORING!r}")

# Player value = weighted blend of expected and actual fantasy points over the form window.
# Expected points (opportunity) are more stable week to week than actual points.
VALUE_WEIGHT_XFP = 0.6
VALUE_WEIGHT_PTS = 0.4
# Recent form vs. full season. Shrinks small samples (one game in the window) toward the season.
VALUE_WEIGHT_RECENT = 0.6

# Fallback lineup if the league settings are not available
DEFAULT_LINEUP = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1, "K": 1, "D/ST": 1}
FLEX_ELIGIBLE = ("RB", "WR", "TE")

MONTE_CARLO_RUNS = int(os.environ.get("MONTE_CARLO_RUNS", "10000"))

# --- Second-opinion sources -------------------------------------------------------------------
# Sleeper trending: platform-wide adds/drops in the lookback window
SLEEPER_LOOKBACK_HOURS = int(os.environ.get("SLEEPER_LOOKBACK_HOURS", "24"))
SLEEPER_LIMIT = int(os.environ.get("SLEEPER_LIMIT", "200"))
# Sleeper votes only from this many adds (agree) or drops (disagree) on; fewer = no vote
SLEEPER_MIN_ADDS = int(os.environ.get("SLEEPER_MIN_ADDS", "1000"))
# FantasyCalc trade values: league size used when ESPN data is unavailable
FANTASYCALC_DEFAULT_TEAMS = int(os.environ.get("FANTASYCALC_TEAMS", "10"))
# A trade is "market fair" if the FantasyCalc values differ by at most this share
MARKET_FAIR_TOLERANCE = 0.15
