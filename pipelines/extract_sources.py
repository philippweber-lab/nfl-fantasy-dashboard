"""Second-opinion sources that cross-check the model's recommendations.

- FantasyPros ECR (weekly): expert consensus rank + projection, joined via fantasypros_id
- Sleeper trending: adds / drops across Sleeper leagues, joined via sleeper_id
- FantasyCalc: market trade value from real trades, delivers the ESPN id directly

Every source is optional: if one fails, an empty table with the right schema is loaded so the
dbt models still build; the recommendations then show that source as "no data".
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import nflreadpy as nfl
import polars as pl
import requests

from pipelines import config

log = logging.getLogger(__name__)

SLEEPER_TRENDING_URL = "https://api.sleeper.app/v1/players/nfl/trending/{kind}"
FANTASYCALC_URL = "https://api.fantasycalc.com/values/current"
USER_AGENT = "nfl-fantasy-dashboard (github portfolio project)"

# Landed as text: the source CSV uses 'NA' for missing values, typing happens in dbt
ECR_SCHEMA = dict.fromkeys(
    [
        "page_pos",
        "scrape_date",
        "fantasypros_id",
        "player_name",
        "ecr",
        "pos_rank",
        "r2p_pts",
    ],
    pl.Utf8,
)
SLEEPER_SCHEMA = {"sleeper_id": pl.Utf8, "count": pl.Int64, "kind": pl.Utf8}
FANTASYCALC_SCHEMA = {
    "espn_id": pl.Utf8,
    "player_name": pl.Utf8,
    "position": pl.Utf8,
    "value": pl.Int64,
}


def _get_json(url: str, params: dict) -> list:
    resp = requests.get(url, params=params, timeout=30, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp.json()


# ----------------------------------------------------------------------------- FantasyPros
def extract_fp_ecr() -> pl.DataFrame:
    """Weekly expert consensus rankings (FantasyPros via DynastyProcess, updated weekly)."""
    df = nfl.load_ff_rankings(type="week")
    return df.select([pl.col(c).cast(pl.Utf8) for c in ECR_SCHEMA])


# ----------------------------------------------------------------------------- Sleeper
def parse_sleeper_trending(payload: list, kind: str) -> pl.DataFrame:
    rows = [
        {"sleeper_id": str(x["player_id"]), "count": int(x["count"]), "kind": kind}
        for x in payload
        if "player_id" in x
    ]
    return pl.DataFrame(rows, schema=SLEEPER_SCHEMA)


def extract_sleeper_trending() -> pl.DataFrame:
    params = {"lookback_hours": config.SLEEPER_LOOKBACK_HOURS, "limit": config.SLEEPER_LIMIT}
    return pl.concat(
        parse_sleeper_trending(_get_json(SLEEPER_TRENDING_URL.format(kind=kind), params), kind)
        for kind in ("add", "drop")
    )


# ----------------------------------------------------------------------------- FantasyCalc
def parse_fantasycalc(payload: list) -> pl.DataFrame:
    rows = []
    for entry in payload:
        p = entry.get("player") or {}
        rows.append(
            {
                "espn_id": str(p["espnId"]) if p.get("espnId") else None,
                "player_name": p.get("name"),
                "position": p.get("position"),
                "value": entry.get("value"),
            }
        )
    return pl.DataFrame(rows, schema=FANTASYCALC_SCHEMA)


def extract_fantasycalc(num_teams: int, scoring: str) -> pl.DataFrame:
    ppr = {"ppr": 1, "half": 0.5, "std": 0}[scoring]
    params = {"isDynasty": "false", "numQbs": 1, "numTeams": num_teams, "ppr": ppr}
    return parse_fantasycalc(_get_json(FANTASYCALC_URL, params))


# ----------------------------------------------------------------------------- orchestration
def _safe(name: str, fn: Callable[[], pl.DataFrame], schema: dict) -> pl.DataFrame:
    try:
        df = fn()
        log.info("source %-12s ok (%d rows)", name, df.height)
        return df
    except Exception as exc:  # noqa: BLE001 - a broken source must never stop the pipeline
        log.warning("source %-12s FAILED, loading empty table: %s", name, exc)
        return pl.DataFrame(schema=schema)


def empty_sources() -> dict[str, pl.DataFrame]:
    """The source tables with no rows (--skip-sources): dbt still finds every table it reads."""
    return {
        "fp_ecr_weekly": pl.DataFrame(schema=ECR_SCHEMA),
        "sleeper_trending": pl.DataFrame(schema=SLEEPER_SCHEMA),
        "fantasycalc_values": pl.DataFrame(schema=FANTASYCALC_SCHEMA),
    }


def extract_sources(num_teams: int) -> dict[str, pl.DataFrame]:
    return {
        "fp_ecr_weekly": _safe("fantasypros", extract_fp_ecr, ECR_SCHEMA),
        "sleeper_trending": _safe("sleeper", extract_sleeper_trending, SLEEPER_SCHEMA),
        "fantasycalc_values": _safe(
            "fantasycalc",
            lambda: extract_fantasycalc(num_teams, config.SCORING),
            FANTASYCALC_SCHEMA,
        ),
    }
