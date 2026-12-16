"""Generate a realistic demo league from real nflverse data.

Lets you develop and demo the dashboard without calling ESPN. The caller conforms the output
to the same table contract as `extract_espn` (extract_load.ESPN_SCHEMAS).
"""

from __future__ import annotations

import json

import duckdb
import nflreadpy as nfl
import numpy as np
import polars as pl

N_TEAMS = 10
REG_SEASON_WEEKS = 14
ROSTER_SIZE = 15
ROSTER_CAPS = {"QB": 2, "RB": 7, "WR": 7, "TE": 2}
SLOTS = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "BE": 8}  # = ROSTER_SIZE
TEAM_NAMES = [
    "Gridiron Gurus",
    "Hail Mary Heroes",
    "Fourth and Long",
    "Blitz Brigade",
    "Red Zone Rebels",
    "Pocket Passers",
    "End Zone Elite",
    "Sack Masters",
    "Turf Titans",
]


def _player_pool(con: duckdb.DuckDBPyConnection, season: int) -> pl.DataFrame:
    return con.sql(
        f"""
        with ids as (
            select gsis_id, try_cast(nullif(cast(espn_id as varchar), 'NA') as bigint) as espn_id
            from raw.nfl_ff_playerids
            where gsis_id is not null and cast(gsis_id as varchar) <> 'NA'
            qualify row_number() over (partition by espn_id order by db_season desc) = 1
        )
        select i.espn_id, any_value(s.player_display_name) as player_name,
               any_value(s.position) as position, any_value(s.team) as pro_team,
               sum(s.fantasy_points_ppr) as total_points, avg(s.fantasy_points_ppr) as avg_points
        from raw.nfl_player_stats s join ids i on s.player_id = i.gsis_id
        where s.season = {season} and s.season_type = 'REG' and s.position in ('QB','RB','WR','TE')
          and i.espn_id is not null
        group by i.espn_id
        order by total_points desc
        """
    ).pl()


def build_mock_league(
    con: duckdb.DuckDBPyConnection, season: int, my_team_name: str
) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(42)
    pool = _player_pool(con, season)
    current_week = nfl.get_current_week()  # same NFL week a real ESPN league would be in
    playing = {
        r[0]
        for r in con.execute(
            "select home_team from raw.nfl_schedules where season = ? and week = ? "
            "union select away_team from raw.nfl_schedules where season = ? and week = ?",
            [season, current_week, season, current_week],
        ).fetchall()
    }

    from pipelines.recommend import lineup_slots, optimal_lineup

    names = [my_team_name] + TEAM_NAMES[: N_TEAMS - 1]
    rosters: list[dict] = []
    taken: set[int] = set()

    # Snake draft on a noisy "drafter opinion" with positional caps -> uneven, realistic rosters
    board = (
        pool.with_columns(draft_score=pl.col("total_points") * rng.uniform(0.75, 1.25, pool.height))
        .sort("draft_score", descending=True)
        .drop("draft_score")
        .to_dicts()
    )
    counts = {t: dict.fromkeys(ROSTER_CAPS, 0) for t in range(N_TEAMS)}
    for rnd in range(ROSTER_SIZE):
        order = range(N_TEAMS) if rnd % 2 == 0 else reversed(range(N_TEAMS))
        for team_idx in order:
            pick = next(
                p
                for p in board
                if p["espn_id"] not in taken
                and counts[team_idx][p["position"]] < ROSTER_CAPS[p["position"]]
            )
            taken.add(pick["espn_id"])
            counts[team_idx][pick["position"]] += 1
            rosters.append({"team_id": team_idx + 1, **pick})

    roster_df = pl.DataFrame(rosters)
    # Current lineup = what a reasonable manager would set (best by season average)
    slots = lineup_slots(SLOTS)
    lineup: dict = {}
    for (_tid,), grp in roster_df.group_by(["team_id"]):
        lineup |= optimal_lineup(grp.to_dicts(), slots, score_key="avg_points")
    roster_df = roster_df.with_columns(
        lineup_slot=pl.col("espn_id")
        .replace_strict(lineup, return_dtype=pl.Utf8)
        .replace({"FLEX": "RB/WR/TE"})
    )

    roster_df = roster_df.with_columns(
        injury_status=pl.lit("ACTIVE"),
        projected_avg_points=pl.col("avg_points") * rng.uniform(0.85, 1.1, roster_df.height),
        percent_owned=(100 - pl.int_range(pl.len()) / pl.len() * 40).cast(pl.Float64),
    )

    fa = pool.filter(~pl.col("espn_id").is_in(list(taken))).head(150)
    fa = fa.with_columns(
        injury_status=pl.lit("ACTIVE"),
        projected_avg_points=pl.col("avg_points") * rng.uniform(0.8, 1.15, fa.height),
        percent_owned=(40 - pl.int_range(pl.len()) / pl.len() * 39).cast(pl.Float64),
    )

    # Round-robin schedule, scores for played weeks
    team_ids = list(range(1, N_TEAMS + 1))
    strength = (
        roster_df.filter(pl.col("lineup_slot") != "BE")
        .group_by("team_id")
        .agg(pl.col("avg_points").sum().alias("s"))
        .sort("team_id")["s"]
        .to_list()
    )
    schedule = []
    rotation = team_ids[:]
    for week in range(1, REG_SEASON_WEEKS + 1):
        pairs = [(rotation[i], rotation[-1 - i]) for i in range(N_TEAMS // 2)]
        rotation = [rotation[0]] + [rotation[-1]] + rotation[1:-1]
        for a, b in pairs:
            played = week < current_week
            sa = float(rng.normal(strength[a - 1], 18)) if played else None
            sb = float(rng.normal(strength[b - 1], 18)) if played else None
            oa = ("W" if sa > sb else "L") if played else "U"
            ob = ("W" if sb > sa else "L") if played else "U"
            schedule += [
                {"team_id": a, "week": week, "opponent_id": b, "score": sa, "outcome": oa},
                {"team_id": b, "week": week, "opponent_id": a, "score": sb, "outcome": ob},
            ]
    sched_df = pl.DataFrame(schedule)

    played = sched_df.filter(pl.col("outcome") != "U")
    agg = played.group_by("team_id").agg(
        wins=(pl.col("outcome") == "W").sum().cast(pl.Int64),
        losses=(pl.col("outcome") == "L").sum().cast(pl.Int64),
        points_for=pl.col("score").sum(),
    )
    pa = (
        played.join(
            played.select(
                pl.col("team_id").alias("opponent_id"),
                pl.col("week"),
                pl.col("score").alias("opp_score"),
            ),
            on=["opponent_id", "week"],
        )
        .group_by("team_id")
        .agg(points_against=pl.col("opp_score").sum())
    )
    teams = (
        pl.DataFrame(
            {"team_id": team_ids, "team_name": names, "team_abbrev": [n[:4].upper() for n in names]}
        )
        .join(agg, on="team_id")
        .join(pa, on="team_id")
        .with_columns(ties=pl.lit(0))
        .sort(["wins", "points_for"], descending=True)
        .with_columns(standing=pl.int_range(1, pl.len() + 1))
    )

    box = roster_df.select(
        "team_id",
        pl.lit(current_week).alias("week"),
        "espn_id",
        pl.col("lineup_slot").alias("slot_position"),
        # ESPN projects 0 for players on bye
        pl.when(pl.col("pro_team").is_in(list(playing)))
        .then(pl.col("projected_avg_points") * rng.uniform(0.7, 1.3, roster_df.height))
        .otherwise(0.0)
        .alias("projected_points"),
    )

    settings = pl.DataFrame(
        [
            {"key": "current_week", "value": str(current_week)},
            {"key": "reg_season_count", "value": str(REG_SEASON_WEEKS)},
            {"key": "playoff_team_count", "value": "4"},
            {"key": "playoff_matchup_period_length", "value": "1"},
            {"key": "position_slot_counts", "value": json.dumps(SLOTS)},
            {"key": "league_name", "value": "Demo League (mock)"},
            {"key": "source", "value": "mock"},
        ]
    )

    return {
        "espn_teams": teams,
        "espn_rosters": roster_df,
        "espn_free_agents": fa,
        "espn_schedule": sched_df,
        "espn_box_players": box,
        "espn_settings": settings,
    }
