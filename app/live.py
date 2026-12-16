"""Live scores of the current fantasy week, read straight from ESPN.

The one deliberate exception to "the dashboard only reads data/gold": live points change by the
minute, while the pipeline runs once a day. Everything here except `fetch_espn` is a pure
function, so it can be tested without ESPN.

Live projection per team = points scored so far + the part of each starter's ESPN projection
that is still to be played. ESPN's API doesn't say how far a game has progressed, so a running
game counts as played in proportion to the time since kickoff (GAME_MINUTES).

Live win chance: same normal model as the weekly win chance (monte_carlo.win_pct), but each
team's spread shrinks with the share of its projection still to be played:
    sd_team = sigma * sqrt(share_left)
At kickoff of the first game this equals the weekly win chance; when every game is final it is
0 or 100 %.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import polars as pl

GAME_MINUTES = 190  # kickoff to final whistle, typical NFL game
FALLBACK_SIGMA = 25.0  # weekly score spread if the simulation hasn't run yet
BENCH = ("BE", "IR")
LIVE_SCHEMA = {
    "team_id": pl.Int64,
    "team_name": pl.Utf8,
    "opponent_id": pl.Int64,
    "espn_id": pl.Int64,
    "player_name": pl.Utf8,
    "position": pl.Utf8,
    "pro_team": pl.Utf8,
    "slot": pl.Utf8,
    "points": pl.Float64,
    "projected": pl.Float64,
    "kickoff": pl.Datetime,
    "on_bye": pl.Boolean,
}


# ----------------------------------------------------------------------------- ESPN
def box_rows(box_scores) -> list[dict]:
    """Flatten espn_api box scores into one row per player and fantasy team."""
    rows = []
    for bs in box_scores:
        sides = (
            (bs.home_team, bs.home_lineup, bs.away_team),
            (bs.away_team, bs.away_lineup, bs.home_team),
        )
        for team, lineup, opp in sides:
            if not team or isinstance(team, int):  # bye / empty side
                continue
            opp_id = None if not opp or isinstance(opp, int) else opp.team_id
            for p in lineup:
                rows.append(
                    {
                        "team_id": team.team_id,
                        "team_name": team.team_name,
                        "opponent_id": opp_id,
                        "espn_id": getattr(p, "playerId", None),
                        "player_name": getattr(p, "name", None),
                        "position": getattr(p, "position", None),
                        "pro_team": getattr(p, "proTeam", None),
                        "slot": getattr(p, "slot_position", None),
                        "points": getattr(p, "points", None) or 0.0,
                        "projected": getattr(p, "projected_points", None) or 0.0,
                        "kickoff": getattr(p, "game_date", None),
                        "on_bye": bool(getattr(p, "on_bye_week", False)),
                    }
                )
    return rows


def fetch_espn(
    league_id: int, season: int, espn_s2: str | None = None, swid: str | None = None
) -> tuple[int, pl.DataFrame]:
    """(current week, one row per player) from ESPN. Raises if ESPN can't be reached."""
    from espn_api.football import League

    league = League(league_id=league_id, year=season, espn_s2=espn_s2, swid=swid)
    week = league.current_week
    return week, pl.DataFrame(box_rows(league.box_scores(week)), schema=LIVE_SCHEMA)


# ----------------------------------------------------------------------------- logic
def game_status(kickoff: datetime | None, now: datetime, on_bye: bool) -> str:
    """bye | pre | live | final (kickoff and now in the same clock, as espn_api gives it)."""
    if on_bye or kickoff is None:
        return "bye"
    if now < kickoff:
        return "pre"
    return "live" if now < kickoff + timedelta(minutes=GAME_MINUTES) else "final"


def share_left(status: str, kickoff: datetime | None, now: datetime) -> float:
    """Share of a player's game still to be played."""
    if status == "pre":
        return 1.0
    if status == "live":
        played = (now - kickoff).total_seconds() / 60 / GAME_MINUTES
        return min(max(1.0 - played, 0.0), 1.0)
    return 0.0


def with_status(players: pl.DataFrame, now: datetime) -> pl.DataFrame:
    rows = []
    for r in players.iter_rows(named=True):
        status = game_status(r["kickoff"], now, r["on_bye"])
        left = share_left(status, r["kickoff"], now)
        rows.append({**r, "status": status, "remaining": round(r["projected"] * left, 2)})
    return pl.DataFrame(rows, schema={**players.schema, "status": pl.Utf8, "remaining": pl.Float64})


def team_totals(players: pl.DataFrame) -> dict:
    """Starters only: points so far, live projection, share of the projection still open."""
    starters = players.filter(~pl.col("slot").is_in(BENCH))
    points = float(starters["points"].sum())
    remaining = float(starters["remaining"].sum())
    projected = float(starters["projected"].sum())
    return {
        "points": round(points, 2),
        "live_proj": round(points + remaining, 2),
        "share_left": remaining / projected if projected > 0 else 0.0,
        "playing": int((starters["status"] == "live").sum()),
        "to_play": int((starters["status"] == "pre").sum()),
    }


def live_win_pct(mine: dict, theirs: dict, sigma: float) -> float:
    """P(my final score > theirs) in percent."""
    sd = sigma * math.sqrt(mine["share_left"] + theirs["share_left"])
    diff = mine["live_proj"] - theirs["live_proj"]
    if sd < 1e-9:
        return 100.0 if diff > 0 else 0.0 if diff < 0 else 50.0
    return round(50 * (1 + math.erf(diff / (sd * math.sqrt(2)))), 1)


def matchup(players: pl.DataFrame, team_id: int, sigma: float, now: datetime) -> dict | None:
    """Everything the live card needs for one team, or None if it has no game this week."""
    mine = players.filter(pl.col("team_id") == team_id)
    if mine.is_empty() or mine["opponent_id"][0] is None:
        return None
    opp_id = mine["opponent_id"][0]
    theirs = players.filter(pl.col("team_id") == opp_id)
    mine, theirs = with_status(mine, now), with_status(theirs, now)
    a, b = team_totals(mine), team_totals(theirs)
    return {
        "my_team": mine["team_name"][0],
        "opponent": theirs["team_name"][0] if theirs.height else None,
        "mine": a,
        "theirs": b,
        "win_pct": live_win_pct(a, b, sigma),
        "my_players": mine,
        "their_players": theirs,
    }
