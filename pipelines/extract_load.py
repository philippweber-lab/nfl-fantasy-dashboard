"""Extract + Load: pull nflverse and ESPN league data, land it unchanged in DuckDB (`raw`).

All transformation happens afterwards in dbt (ELT, not ETL).

Usage:
    python -m pipelines.extract_load              # NFL + ESPN + second-opinion sources
    python -m pipelines.extract_load --mock-espn  # demo league instead of ESPN (no ESPN call)
    python -m pipelines.extract_load --skip-sources
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime

import duckdb
import nflreadpy as nfl
import polars as pl

from pipelines import config

log = logging.getLogger(__name__)

# Contract for the ESPN tables. The real extract and the demo league are both conformed to it,
# so an empty API response still produces a table with the columns dbt expects.
_PLAYER = {
    "espn_id": pl.Int64,
    "player_name": pl.Utf8,
    "position": pl.Utf8,
    "pro_team": pl.Utf8,
    "injury_status": pl.Utf8,
    "projected_avg_points": pl.Float64,
    "percent_owned": pl.Float64,
}
ESPN_SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "espn_teams": {
        "team_id": pl.Int64,
        "team_abbrev": pl.Utf8,
        "team_name": pl.Utf8,
        "wins": pl.Int64,
        "losses": pl.Int64,
        "ties": pl.Int64,
        "points_for": pl.Float64,
        "points_against": pl.Float64,
        "standing": pl.Int64,
    },
    "espn_rosters": {"team_id": pl.Int64, "lineup_slot": pl.Utf8, **_PLAYER},
    "espn_free_agents": _PLAYER,
    "espn_schedule": {
        "team_id": pl.Int64,
        "week": pl.Int64,
        "opponent_id": pl.Int64,
        "score": pl.Float64,
        "outcome": pl.Utf8,
    },
    "espn_box_players": {
        "team_id": pl.Int64,
        "week": pl.Int64,
        "espn_id": pl.Int64,
        "slot_position": pl.Utf8,
        "projected_points": pl.Float64,
    },
    "espn_settings": {"key": pl.Utf8, "value": pl.Utf8},
}


def conform(name: str, rows: list[dict] | pl.DataFrame) -> pl.DataFrame:
    """Build/cast an ESPN table to its contract: exactly these columns, these types.

    espn_api returns an empty list instead of None when a field is missing in ESPN's JSON
    (e.g. injuryStatus of a healthy free agent), so every list or dict becomes NULL here.
    """
    schema = ESPN_SCHEMAS[name]
    if isinstance(rows, pl.DataFrame):
        return rows.select([pl.col(c).cast(t) for c, t in schema.items()])
    clean = [
        {c: None if isinstance(r.get(c), (list, dict)) else r.get(c) for c in schema} for r in rows
    ]
    return pl.DataFrame(clean, schema=schema)


# ----------------------------------------------------------------------------- NFL (nflverse)
def extract_nfl(season: int, history: int = config.HISTORY_SEASONS) -> dict[str, pl.DataFrame]:
    """Current season plus `history` previous seasons (training data for the long-term model)."""
    seasons = list(range(season - history, season + 1))
    log.info("Loading nflverse data for %s", seasons)
    return {
        "nfl_player_stats": nfl.load_player_stats(seasons),
        "nfl_ff_opportunity": nfl.load_ff_opportunity(seasons=seasons),
        "nfl_ff_playerids": nfl.load_ff_playerids(),
        "nfl_schedules": nfl.load_schedules(seasons),
    }


# ----------------------------------------------------------------------------- ESPN league
def _player_row(p) -> dict:
    # getattr with default: espn_api attributes differ between versions and player types
    return {
        "espn_id": getattr(p, "playerId", None),
        "player_name": getattr(p, "name", None),
        "position": getattr(p, "position", None),
        "pro_team": getattr(p, "proTeam", None),
        "injury_status": getattr(p, "injuryStatus", None),
        "projected_avg_points": getattr(p, "projected_avg_points", None),
        "percent_owned": getattr(p, "percent_owned", None),
    }


def extract_espn(league_id: int, season: int) -> dict[str, pl.DataFrame]:
    from espn_api.football import League

    log.info("Loading ESPN league %s (%s)", league_id, season)
    league = League(league_id=league_id, year=season, espn_s2=config.ESPN_S2, swid=config.ESPN_SWID)
    week = league.current_week

    teams, rosters, schedule = [], [], []
    for t in league.teams:
        teams.append(
            {
                "team_id": t.team_id,
                "team_abbrev": getattr(t, "team_abbrev", None),
                "team_name": t.team_name,
                "wins": getattr(t, "wins", None),
                "losses": getattr(t, "losses", None),
                "ties": getattr(t, "ties", 0),
                "points_for": getattr(t, "points_for", None),
                "points_against": getattr(t, "points_against", None),
                "standing": getattr(t, "standing", None),
            }
        )
        rosters += [
            {"team_id": t.team_id, "lineup_slot": getattr(p, "lineupSlot", None), **_player_row(p)}
            for p in t.roster
        ]
        scores, outcomes = getattr(t, "scores", []), getattr(t, "outcomes", [])
        for i, opp in enumerate(getattr(t, "schedule", []), start=1):
            schedule.append(
                {
                    "team_id": t.team_id,
                    "week": i,
                    "opponent_id": getattr(opp, "team_id", None),
                    "score": scores[i - 1] if i <= len(scores) else None,
                    "outcome": outcomes[i - 1] if i <= len(outcomes) else None,
                }
            )

    free_agents = [_player_row(p) for p in league.free_agents(size=config.FREE_AGENT_POOL)]

    # Weekly ESPN projection for every rostered player of the current matchup week
    box_players = []
    for bs in league.box_scores(week):
        for team, lineup in ((bs.home_team, bs.home_lineup), (bs.away_team, bs.away_lineup)):
            if not team or isinstance(team, int):  # bye / empty side
                continue
            box_players += [
                {
                    "team_id": team.team_id,
                    "week": week,
                    "espn_id": getattr(p, "playerId", None),
                    "slot_position": getattr(p, "slot_position", None),
                    "projected_points": getattr(p, "projected_points", None),
                }
                for p in lineup
            ]

    s = league.settings
    settings = [
        {"key": "current_week", "value": str(week)},
        {"key": "reg_season_count", "value": str(getattr(s, "reg_season_count", ""))},
        {"key": "playoff_team_count", "value": str(getattr(s, "playoff_team_count", ""))},
        {
            "key": "playoff_matchup_period_length",
            "value": str(getattr(s, "playoff_matchup_period_length", "") or ""),
        },
        {
            "key": "position_slot_counts",
            "value": json.dumps(getattr(s, "position_slot_counts", {})),
        },
        {"key": "league_name", "value": str(getattr(s, "name", ""))},
        {"key": "source", "value": "espn"},
    ]

    return {
        "espn_teams": conform("espn_teams", teams),
        "espn_rosters": conform("espn_rosters", rosters),
        "espn_free_agents": conform("espn_free_agents", free_agents),
        "espn_schedule": conform("espn_schedule", schedule),
        "espn_box_players": conform("espn_box_players", box_players),
        "espn_settings": conform("espn_settings", settings),
    }


# ----------------------------------------------------------------------------- Load
def load(con: duckdb.DuckDBPyConnection, tables: dict[str, pl.DataFrame]) -> None:
    con.execute("create schema if not exists raw")
    loaded_at = datetime.now(UTC)
    for name, df in tables.items():
        df = df.with_columns(pl.lit(loaded_at).alias("_loaded_at"))
        con.register("_incoming", df.to_arrow())
        con.execute(f"create or replace table raw.{name} as select * from _incoming")
        con.unregister("_incoming")
        log.info("raw.%-22s %7d rows", name, df.height)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock-espn", action="store_true", help="generate a demo league")
    parser.add_argument(
        "--skip-sources", action="store_true", help="skip FantasyPros / Sleeper / FantasyCalc"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(config.DB_PATH)) as con:
        load(con, extract_nfl(config.SEASON))

        if args.mock_espn:
            from pipelines.mock_espn import build_mock_league

            espn = build_mock_league(con, config.SEASON, config.MY_TEAM_NAME)
            espn = {name: conform(name, df) for name, df in espn.items()}
        else:
            espn = extract_espn(config.LEAGUE_ID, config.SEASON)
        load(con, espn)

        from pipelines.extract_sources import empty_sources, extract_sources

        if args.skip_sources:
            load(con, empty_sources())
        else:
            num_teams = espn["espn_teams"].height or config.FANTASYCALC_DEFAULT_TEAMS
            load(con, extract_sources(num_teams))


if __name__ == "__main__":
    main()
