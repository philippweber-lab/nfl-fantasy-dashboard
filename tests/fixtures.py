"""Small, hand-checkable leagues shared by the tests."""

import polars as pl

SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}
# this week's NFL games (one row per team): the fixture players' team XXX plays at YYY
GAMES = pl.DataFrame({"team": ["XXX", "YYY"], "opponent": ["YYY", "XXX"], "is_home": [False, True]})


def p(espn_id, pos, value, team=None, status="rostered", injury="ACTIVE", slot="BE"):
    return {
        "espn_id": espn_id,
        "player_name": f"P{espn_id}",
        "position": pos,
        "pro_team": "XXX",
        "nfl_team": "XXX",
        "value": float(value),
        "available": injury not in ("OUT", "INJURY_RESERVE"),
        "injury_status": injury,
        "fantasy_team_id": team,
        "status": status,
        "lineup_slot": slot,
    }


def league(extra: list[dict] | None = None) -> pl.DataFrame:
    """Team 1 is deep at RB and weak at WR, team 2 the opposite; two free agents."""
    rows = [
        p(1, "QB", 18, 1, slot="QB"),
        p(2, "RB", 16, 1, slot="RB"),
        p(3, "RB", 15, 1, slot="RB"),
        p(4, "RB", 14, 1, slot="RB/WR/TE"),
        p(5, "RB", 12, 1),
        p(6, "WR", 9, 1, slot="WR"),
        p(7, "WR", 6, 1, slot="WR"),
        p(8, "TE", 8, 1, slot="TE"),
        p(9, "WR", 3, 1),
        p(11, "QB", 17, 2),
        p(12, "RB", 8, 2),
        p(13, "RB", 6, 2),
        p(14, "WR", 16, 2),
        p(15, "WR", 15, 2),
        p(16, "WR", 14, 2),
        p(17, "WR", 13, 2),
        p(18, "TE", 7, 2),
        p(21, "WR", 7, None, "free_agent"),
        p(22, "RB", 5, None, "free_agent"),
        *(extra or []),
    ]
    return pl.DataFrame(rows).with_columns(
        trend=pl.lit(0.0),
        opportunity_trend=pl.lit(0.0),
        luck=pl.lit(0.0),
        ppg_recent=pl.col("value"),
        xfp_recent=pl.col("value"),
        targets_recent=pl.lit(0),
        carries_recent=pl.lit(0),
        percent_owned=pl.lit(10.0),
    )


def mc_league(scores: dict[int, list[float]] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """4 teams, 10 weeks, weeks 1-6 played (default: everyone scores 100), 7-10 remaining."""
    teams = pl.DataFrame(
        {
            "team_id": [1, 2, 3, 4],
            "team_name": list("ABCD"),
            "wins": [3] * 4,
            "losses": [3] * 4,
            "ties": [0] * 4,
            "points_for": [600.0] * 4,
            "standing": [1, 2, 3, 4],
        }
    )
    sched = []
    for week in range(1, 11):
        for a, b in ((1, 2), (3, 4)) if week % 2 else ((1, 3), (2, 4)):
            played = week <= 6
            for x, y in ((a, b), (b, a)):
                score = (scores[x][week - 1] if scores else 100.0) if played else None
                sched.append(
                    {
                        "team_id": x,
                        "week": week,
                        "opponent_id": y,
                        "score": score,
                        "outcome": "W" if played else "U",
                    }
                )
    return teams, pl.DataFrame(sched)
