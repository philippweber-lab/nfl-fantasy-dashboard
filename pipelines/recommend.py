"""Gold layer: turn the dbt marts into concrete recommendations.

Writes to DuckDB schema `gold` and exports every table to data/gold/*.parquet for the dashboard.

    python -m pipelines.recommend
"""

from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime

import duckdb
import polars as pl

from pipelines import config
from pipelines.consensus import (
    beats,
    ensure_source_cols,
    market_view,
    summarize,
    trend_vote,
    unranked_on_bye,
)

log = logging.getLogger(__name__)

UNAVAILABLE = {"OUT", "INJURY_RESERVE", "SUSPENSION"}
TRADE_SCHEMA = {
    "partner": pl.Utf8,
    "give_id": pl.Int64,
    "get_id": pl.Int64,
    "give_fc_value": pl.Int64,
    "get_fc_value": pl.Int64,
    "give": pl.Utf8,
    "give_pos": pl.Utf8,
    "give_value": pl.Float64,
    "get": pl.Utf8,
    "get_pos": pl.Utf8,
    "get_value": pl.Float64,
    "my_gain_ppg": pl.Float64,
    "their_gain_ppg": pl.Float64,
    "give_outlook": pl.Int64,
    "get_outlook": pl.Int64,
    "give_trajectory": pl.Utf8,
    "get_trajectory": pl.Utf8,
    "ros_gain": pl.Float64,
}
# Long-term model output (pipelines/outlook.py), joined per player
OUTLOOK_COLS = {
    "ros_ppg": pl.Float64,
    "ros_points": pl.Float64,
    "outlook_score": pl.Int64,
    "trajectory": pl.Utf8,
}
# Display order of lineup slots (as on ESPN)
SLOT_ORDER = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FLEX": 4, "D/ST": 5, "K": 6, "BE": 9}
ESPN_SLOT_ALIASES = {"RB/WR/TE": "FLEX", "WR/TE": "FLEX", "RB/WR": "FLEX", "OP": "FLEX"}


# ----------------------------------------------------------------------------- inputs
def lineup_slots(position_slot_counts: str | dict | None) -> dict[str, int]:
    """ESPN slot counts -> {"QB": 1, ..., "FLEX": 1}. Falls back to config.DEFAULT_LINEUP."""
    counts = position_slot_counts
    if isinstance(counts, str):
        try:
            counts = json.loads(counts)
        except json.JSONDecodeError:
            counts = None
    if not counts:
        return dict(config.DEFAULT_LINEUP)
    slots: dict[str, int] = {}
    for slot, n in counts.items():
        if not n or slot in ("BE", "IR"):
            continue
        key = ESPN_SLOT_ALIASES.get(slot, slot)
        if key in ("QB", "RB", "WR", "TE", "K", "D/ST", "FLEX"):
            slots[key] = slots.get(key, 0) + int(n)
    return slots or dict(config.DEFAULT_LINEUP)


def ensure_outlook_cols(df: pl.DataFrame) -> pl.DataFrame:
    """Null long-term columns if the outlook step hasn't run (tests, partial pipelines)."""
    missing = [
        pl.lit(None, dtype=t).alias(c) for c, t in OUTLOOK_COLS.items() if c not in df.columns
    ]
    return df.with_columns(missing) if missing else df


def last_fantasy_week(settings: dict) -> int:
    """Last fantasy week incl. playoffs: regular season + playoff rounds (or FANTASY_LAST_WEEK)."""
    if config.FANTASY_LAST_WEEK:
        return config.FANTASY_LAST_WEEK
    rounds = math.ceil(math.log2(max(settings.get("playoff_team_count") or 4, 2)))
    return int(settings["reg_season_count"]) + rounds * (
        settings.get("playoff_weeks_per_round") or 1
    )


def add_value(players: pl.DataFrame) -> pl.DataFrame:
    """Player value in expected fantasy points per game (configured scoring).

    value = recent_weight * (w_xfp * xFP_recent + w_pts * PPG_recent)
          + (1 - recent_weight) * (w_xfp * xFP_season + w_pts * PPG_season)
    Players without nflverse stats (K, D/ST, unmapped rookies) fall back to ESPN's projection.
    """
    wx, wp, wr = config.VALUE_WEIGHT_XFP, config.VALUE_WEIGHT_PTS, config.VALUE_WEIGHT_RECENT
    recent = wx * pl.col("xfp_recent").fill_null(0) + wp * pl.col("ppg_recent").fill_null(0)
    season = wx * pl.col("xfp_pg").fill_null(pl.col("ppg")) + wp * pl.col("ppg")
    nfl_value = wr * recent + (1 - wr) * season
    return players.with_columns(
        value=pl.when(pl.col("games") > 0)
        .then(nfl_value)
        .otherwise(pl.col("espn_proj_avg"))
        .fill_null(0)
        .round(2),
        trend=(pl.col("ppg_recent") - pl.col("ppg")).round(2),
        opportunity_trend=(pl.col("xfp_recent") - pl.col("xfp_pg")).round(2),
        # >0: scored more than the opportunity "deserved" (regression risk), <0: buy-low
        luck=(pl.col("ppg_recent") - pl.col("xfp_recent")).round(2),
        available=~pl.col("injury_status").is_in(list(UNAVAILABLE)),
    )


# ----------------------------------------------------------------------------- lineup logic
def optimal_lineup(players: list[dict], slots: dict[str, int], score_key: str = "value") -> dict:
    """Greedy optimal lineup (exact for QB/RB/WR/TE/FLEX/K/DST structures).

    Returns {espn_id: slot} with slot in slots or "BE". Unavailable players are never started.
    """
    ranked = sorted(players, key=lambda p: p.get(score_key) or 0, reverse=True)
    assigned: dict = {}
    used = {k: 0 for k in slots}
    for p in ranked:
        pos = p["position"]
        if p.get("available", True) and used.get(pos, 0) < slots.get(pos, 0):
            assigned[p["espn_id"]] = pos
            used[pos] += 1
    for p in ranked:
        if p["espn_id"] in assigned or not p.get("available", True):
            continue
        if p["position"] in config.FLEX_ELIGIBLE and used.get("FLEX", 0) < slots.get("FLEX", 0):
            assigned[p["espn_id"]] = "FLEX"
            used["FLEX"] += 1
    return {p["espn_id"]: assigned.get(p["espn_id"], "BE") for p in players}


def lineup_points(players: list[dict], slots: dict[str, int], score_key: str = "value") -> float:
    lineup = optimal_lineup(players, slots, score_key)
    return sum((p.get(score_key) or 0) for p in players if lineup[p["espn_id"]] != "BE")


# ----------------------------------------------------------------------------- recommendations
def _replacements(
    mine: pl.DataFrame, slots: dict[str, int], keep: set[int]
) -> tuple[pl.DataFrame, dict | None]:
    """Who a waiver pickup would replace: the weakest available player at the same position,
    and as fallback (nobody releasable at that position) the weakest bench player overall.
    Players in `keep` (this week's starters) are never released."""
    avail = mine.filter(pl.col("available") & ~pl.col("espn_id").is_in(list(keep)))
    by_position = (
        avail.sort("value")
        .group_by("position", maintain_order=True)
        .agg(
            pl.col("espn_id").first().alias("replaces_id"),
            pl.col("player_name").first().alias("replaces"),
            pl.col("value").first().alias("replaces_value"),
            pl.col("fp_ecr").first().alias("replaces_fp_ecr"),
            pl.col("fp_pos_rank").first().alias("replaces_fp_pos_rank"),
            pl.col("fc_value").first().alias("replaces_fc_value"),
            pl.col("on_bye").first().alias("replaces_on_bye"),
            pl.col("ros_points").first().alias("replaces_ros_points"),
        )
    )
    lineup = optimal_lineup(mine.to_dicts(), slots)
    bench = avail.filter(
        pl.col("espn_id").is_in([pid for pid, slot in lineup.items() if slot == "BE"])
        & (pl.col("lineup_slot") != "IR")
    ).sort("value")
    fallback = None
    if bench.height:
        b = bench.row(0, named=True)
        fallback = {
            "replaces_id": b["espn_id"],
            "replaces": b["player_name"],
            "replaces_value": b["value"],
            "replaces_fc_value": b["fc_value"],
            "replaces_on_bye": b["on_bye"],
            "replaces_ros_points": b["ros_points"],
        }
    return by_position, fallback


def waiver_targets(
    players: pl.DataFrame,
    team_id: int,
    slots: dict[str, int],
    starting_this_week: set[int] | None = None,
    games: pl.DataFrame | None = None,
    top_n: int = 25,
) -> pl.DataFrame:
    """Free agents worth more than the player they would replace (never a starter of this week,
    consistent with drop_candidates). No suggestion when nobody on the roster can be released.

    upgrade      value difference (roster quality, incl. depth for byes and injuries)
    lineup_gain  change of the optimal starting lineup in points per week (0 = depth only)
    """
    players = mark_bye(ensure_outlook_cols(ensure_source_cols(players)), games)
    mine = players.filter(pl.col("fantasy_team_id") == team_id)
    by_position, fallback = _replacements(mine, slots, starting_this_week or set())

    candidates = (
        players.filter((pl.col("status") == "free_agent") & pl.col("available"))
        .join(by_position, on="position", how="left")
        .with_columns(same_position=pl.col("replaces_id").is_not_null())
    )
    if fallback:
        candidates = candidates.with_columns(
            [
                pl.when(pl.col("same_position")).then(pl.col(c)).otherwise(pl.lit(v)).alias(c)
                for c, v in fallback.items()
            ]
        )
    candidates = candidates.with_columns(
        upgrade=(pl.col("value") - pl.col("replaces_value")).round(2),
        ros_gain=(pl.col("ros_points") - pl.col("replaces_ros_points")).round(1),
    ).filter(pl.col("replaces_id").is_not_null() & (pl.col("upgrade") > 0))

    roster = mine.to_dicts()
    base = lineup_points(roster, slots)
    gains = [
        lineup_points([p for p in roster if p["espn_id"] != c["replaces_id"]] + [c], slots) - base
        for c in candidates.to_dicts()
    ]
    candidates = candidates.with_columns(
        lineup_gain=pl.Series(gains, dtype=pl.Float64).round(2),
        # positional expert ranks are only comparable within the same position
        sig_fantasypros=pl.when(pl.col("same_position")).then(
            beats(
                pl.col("fp_ecr"),
                pl.col("replaces_fp_ecr"),
                higher_is_better=False,
                worst=999,
                unknown=unranked_on_bye(pl.col("fp_ecr"), pl.col("on_bye"))
                | unranked_on_bye(pl.col("replaces_fp_ecr"), pl.col("replaces_on_bye")),
            )
        ),
        sig_sleeper=trend_vote(pl.col("sleeper_adds"), pl.col("sleeper_drops")),
        sig_fantasycalc=beats(
            pl.col("fc_value"), pl.col("replaces_fc_value"), higher_is_better=True, worst=0
        ),
    )
    if games is not None:
        candidates = with_game(candidates, games)
    else:
        candidates = candidates.with_columns(game=pl.lit(None, dtype=pl.Utf8))
    # Impact first (this week's lineup, then rest-of-season points), sources break ties
    return (
        summarize(candidates, ["sig_fantasypros", "sig_sleeper", "sig_fantasycalc"])
        .sort(
            ["lineup_gain", "ros_gain", "_confidence_rank", "upgrade"],
            descending=[True, True, False, True],
            nulls_last=True,
        )
        .head(top_n)
        .select(
            "espn_id",
            "player_name",
            "position",
            "pro_team",
            "game",
            "value",
            "upgrade",
            "lineup_gain",
            "replaces",
            "replaces_value",
            "replaces_fp_pos_rank",
            "replaces_fc_value",
            "ros_points",
            "replaces_ros_points",
            "ros_gain",
            "outlook_score",
            "trajectory",
            "same_position",
            "confidence",
            "sources_agree",
            "sources_total",
            "sig_fantasypros",
            "sig_sleeper",
            "sig_fantasycalc",
            "fp_pos_rank",
            "fp_proj",
            "sleeper_adds",
            "fc_value",
            "ppg_recent",
            "xfp_recent",
            "opportunity_trend",
            "luck",
            "targets_recent",
            "carries_recent",
            "percent_owned",
            "injury_status",
        )
    )


def drop_candidates(
    players: pl.DataFrame,
    team_id: int,
    slots: dict[str, int],
    starting_this_week: set[int] | None = None,
    games: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Bench players the best free agent at the same position beats, ranked by that margin.

    Bench = outside the value-optimal lineup. Players recommended to start THIS week are never
    suggested, so start/sit and drop advice cannot contradict each other.
    """
    players = mark_bye(ensure_outlook_cols(ensure_source_cols(players)), games)
    mine = players.filter(pl.col("fantasy_team_id") == team_id)
    lineup = optimal_lineup(mine.to_dicts(), slots)
    best_fa = (
        players.filter((pl.col("status") == "free_agent") & pl.col("available"))
        .sort("value", descending=True)
        .group_by("position", maintain_order=True)
        .agg(
            pl.col("player_name").first().alias("best_fa"),
            pl.col("value").first().alias("best_fa_value"),
            pl.col("fp_ecr").first().alias("best_fa_fp_ecr"),
            pl.col("fc_value").first().alias("best_fa_fc_value"),
            pl.col("sleeper_adds").first().alias("best_fa_adds"),
            pl.col("sleeper_drops").first().alias("best_fa_drops"),
            pl.col("on_bye").first().alias("best_fa_on_bye"),
        )
    )
    bench = (
        mine.with_columns(
            pl.col("espn_id").replace_strict(lineup, return_dtype=pl.Utf8).alias("optimal_slot")
        )
        .filter(
            (pl.col("optimal_slot") == "BE")
            & (pl.col("lineup_slot") != "IR")
            & ~pl.col("espn_id").is_in(list(starting_this_week or ()))
        )
        .join(best_fa, on="position", how="left")
        .with_columns(
            gain_if_swapped=(pl.col("best_fa_value") - pl.col("value")).round(2),
            # each source confirms the drop if it also prefers the free agent / sees an exit
            sig_fantasypros=beats(
                pl.col("best_fa_fp_ecr"),
                pl.col("fp_ecr"),
                higher_is_better=False,
                worst=999,
                unknown=unranked_on_bye(pl.col("best_fa_fp_ecr"), pl.col("best_fa_on_bye"))
                | unranked_on_bye(pl.col("fp_ecr"), pl.col("on_bye")),
            ),
            # the dropped player's own market first (heavy drops = agree, heavy adds = disagree),
            # otherwise whether the free agent replacing him is in demand
            sig_sleeper=pl.coalesce(
                trend_vote(pl.col("sleeper_drops"), pl.col("sleeper_adds")),
                trend_vote(pl.col("best_fa_adds"), pl.col("best_fa_drops")),
            ),
            sig_fantasycalc=beats(
                pl.col("best_fa_fc_value"), pl.col("fc_value"), higher_is_better=True, worst=0
            ),
        )
    )
    return (
        summarize(bench, ["sig_fantasypros", "sig_sleeper", "sig_fantasycalc"])
        .filter(pl.col("gain_if_swapped") > 0)
        .sort("gain_if_swapped", descending=True)
        .select(
            "espn_id",
            "player_name",
            "position",
            "pro_team",
            "value",
            "trend",
            "injury_status",
            "best_fa",
            "best_fa_value",
            "gain_if_swapped",
            "ros_points",
            "outlook_score",
            "trajectory",
            "confidence",
            "sources_agree",
            "sources_total",
            "sig_fantasypros",
            "sig_sleeper",
            "sig_fantasycalc",
            "fp_pos_rank",
            "fc_value",
        )
    )


def mark_bye(df: pl.DataFrame, games: pl.DataFrame | None) -> pl.DataFrame:
    """on_bye: the player's NFL team has no game this week (False if unknown)."""
    if games is None:
        return df.with_columns(on_bye=pl.lit(False))
    playing = games["team"].to_list()
    return df.with_columns(
        on_bye=pl.col("nfl_team").is_not_null() & ~pl.col("nfl_team").is_in(playing)
    )


def with_game(df: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """Add this week's game per player: 'vs MIA', '@ BUF' or 'BYE' (null if NFL team unknown).

    games: one row per NFL team playing this week (team, opponent, is_home).
    """
    label = pl.when(pl.col("is_home")).then(pl.lit("vs ")).otherwise(pl.lit("@ ")) + pl.col(
        "opponent"
    )
    return (
        df.join(
            games.select("team", label.alias("_game")),
            left_on="nfl_team",
            right_on="team",
            how="left",
        )
        .with_columns(
            game=pl.when(pl.col("nfl_team").is_null())
            .then(pl.lit(None, dtype=pl.Utf8))
            .otherwise(pl.col("_game").fill_null("BYE"))
        )
        .drop("_game")
    )


def start_sit(
    players: pl.DataFrame,
    box: pl.DataFrame,
    team_id: int,
    slots: dict[str, int],
    games: pl.DataFrame,
) -> pl.DataFrame:
    """Lineup for the current week.

    week_proj: ESPN's projection for this week, the model value if ESPN has none, 0 if the
    player is unavailable. The lineup, the matchup totals and the dashboard all use this number.
    """
    weekly = box.filter(pl.col("team_id") == team_id).select(
        "espn_id", pl.col("projected_points").alias("espn_week_proj"), "slot_position"
    )
    players = ensure_outlook_cols(ensure_source_cols(players))
    mine = (
        players.filter(pl.col("fantasy_team_id") == team_id)
        .join(weekly, on="espn_id", how="left")
        .with_columns(
            week_proj=pl.when(pl.col("available"))
            .then(pl.coalesce("espn_week_proj", "value"))
            .otherwise(0.0),
            current_slot=pl.coalesce("slot_position", "lineup_slot").replace(ESPN_SLOT_ALIASES),
        )
    )
    lineup = optimal_lineup(mine.to_dicts(), slots, score_key="week_proj")
    # Second opinion: the same optimizer on FantasyPros' expert projection
    has_fp = mine["fp_proj"].is_not_null().any()
    mine = mine.with_columns(
        expert_score=pl.when(pl.col("available"))
        .then(pl.coalesce("fp_proj", "week_proj"))
        .otherwise(0.0)
    )
    expert = optimal_lineup(mine.to_dicts(), slots, score_key="expert_score")
    return (
        mine.with_columns(
            pl.col("espn_id")
            .replace_strict(lineup, return_dtype=pl.Utf8)
            .alias("recommended_slot"),
            pl.col("espn_id").replace_strict(expert, return_dtype=pl.Utf8).alias("expert_slot"),
        )
        .with_columns(
            experts_agree=pl.when(pl.lit(has_fp) & pl.col("fp_proj").is_not_null())
            .then((pl.col("recommended_slot") == "BE") == (pl.col("expert_slot") == "BE"))
            .otherwise(pl.lit(None, dtype=pl.Boolean))
        )
        .with_columns(
            action=pl.when((pl.col("recommended_slot") != "BE") & (pl.col("current_slot") == "BE"))
            .then(pl.lit("START"))
            .when(
                (pl.col("recommended_slot") == "BE") & ~pl.col("current_slot").is_in(["BE", "IR"])
            )
            .then(pl.lit("SIT"))
            .otherwise(pl.lit("OK"))
        )
        .pipe(with_game, games)
        .with_columns(_order=pl.col("recommended_slot").replace_strict(SLOT_ORDER, default=8))
        .sort(["_order", "week_proj"], descending=[False, True])
        .select(
            "player_name",
            "position",
            "pro_team",
            "game",
            "current_slot",
            "recommended_slot",
            "action",
            "week_proj",
            "value",
            "injury_status",
            "fp_proj",
            "fp_pos_rank",
            "experts_agree",
            "outlook_score",
            "trajectory",
            "espn_id",
        )
    )


def team_strength(
    players: pl.DataFrame, teams: pl.DataFrame, slots: dict[str, int]
) -> pl.DataFrame:
    """Optimal starting lineup value per team and position, compared to the league median."""
    rows = []
    rostered = players.filter(pl.col("status") == "rostered")
    for (team_id,), grp in rostered.group_by(["fantasy_team_id"]):
        plist = grp.to_dicts()
        lineup = optimal_lineup(plist, slots)
        for pos in ("QB", "RB", "WR", "TE"):
            starters = [
                p["value"] for p in plist if lineup[p["espn_id"]] != "BE" and p["position"] == pos
            ]
            rows.append(
                {"team_id": team_id, "position": pos, "starter_value": round(sum(starters), 2)}
            )
    df = pl.DataFrame(rows)
    df = df.with_columns(
        vs_median=(
            pl.col("starter_value") - pl.col("starter_value").median().over("position")
        ).round(2)
    )
    totals = df.group_by("team_id").agg(lineup_value=pl.col("starter_value").sum().round(2))
    return (
        df.join(totals, on="team_id")
        .join(teams.select("team_id", "team_name"), on="team_id")
        .sort(["lineup_value", "position"], descending=[True, False])
    )


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else round(a - b, 1)


def trade_ideas(
    players: pl.DataFrame,
    teams: pl.DataFrame,
    team_id: int,
    slots: dict[str, int],
    top_n: int = 20,
) -> pl.DataFrame:
    """All 1-for-1 swaps with every other team; keep those that improve BOTH optimal lineups.

    Ranked by the smaller of the two gains (trades the partner also profits from are easier to
    sell). FantasyCalc adds a market check: is the swap fair in trade value?
    """
    players = ensure_outlook_cols(ensure_source_cols(players))
    rostered = players.filter(
        (pl.col("status") == "rostered")
        & pl.col("available")
        & pl.col("position").is_in(["QB", "RB", "WR", "TE"])
    )
    mine = rostered.filter(pl.col("fantasy_team_id") == team_id).to_dicts()
    all_mine = players.filter(pl.col("fantasy_team_id") == team_id).to_dicts()
    my_base = lineup_points(all_mine, slots)
    names = dict(teams.select("team_id", "team_name").iter_rows())

    ideas = []
    for (other_id,), grp in rostered.filter(pl.col("fantasy_team_id") != team_id).group_by(
        ["fantasy_team_id"]
    ):
        all_theirs = players.filter(pl.col("fantasy_team_id") == other_id).to_dicts()
        their_base = lineup_points(all_theirs, slots)
        for give in mine:
            for get in grp.to_dicts():
                my_new = [p for p in all_mine if p["espn_id"] != give["espn_id"]] + [get]
                their_new = [p for p in all_theirs if p["espn_id"] != get["espn_id"]] + [give]
                my_gain = lineup_points(my_new, slots) - my_base
                their_gain = lineup_points(their_new, slots) - their_base
                if my_gain > 0.25 and their_gain > 0:
                    ideas.append(
                        {
                            "partner": names.get(other_id, str(other_id)),
                            "give_id": give["espn_id"],
                            "get_id": get["espn_id"],
                            "give_fc_value": give.get("fc_value"),
                            "get_fc_value": get.get("fc_value"),
                            "give": give["player_name"],
                            "give_pos": give["position"],
                            "give_value": give["value"],
                            "get": get["player_name"],
                            "get_pos": get["position"],
                            "get_value": get["value"],
                            "my_gain_ppg": round(my_gain, 2),
                            "their_gain_ppg": round(their_gain, 2),
                            "give_outlook": give["outlook_score"],
                            "get_outlook": get["outlook_score"],
                            "give_trajectory": give["trajectory"],
                            "get_trajectory": get["trajectory"],
                            "ros_gain": _diff(get["ros_points"], give["ros_points"]),
                        }
                    )
    df = pl.DataFrame(ideas, schema=TRADE_SCHEMA)
    delta, label = market_view(pl.col("give_fc_value"), pl.col("get_fc_value"))
    return (
        df.with_columns(market_delta=delta, market_view=label)
        .sort(
            [pl.min_horizontal("my_gain_ppg", "their_gain_ppg"), "my_gain_ppg"],
            descending=True,
        )
        .unique(subset=["partner", "get"], keep="first", maintain_order=True)
        .head(top_n)
    )


def matchup_summary(
    lineup: pl.DataFrame,
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    team_id: int,
    week: int,
) -> pl.DataFrame:
    """This week's projection as set vs. optimized. The opponent's numbers are taken from the
    opponent's own row (monte_carlo.matchup_odds), so both sides are computed the same way."""
    current = lineup.filter(~pl.col("current_slot").is_in(["BE", "IR"]))["week_proj"].sum()
    optimized = lineup.filter(pl.col("recommended_slot") != "BE")["week_proj"].sum()

    game = schedule.filter((pl.col("team_id") == team_id) & (pl.col("week") == week))
    opp_id = game["opponent_id"][0] if game.height else None

    def team(tid):
        row = teams.filter(pl.col("team_id") == tid)
        return row.row(0, named=True) if row.height else {}

    me, opp = team(team_id), team(opp_id)
    return pl.DataFrame(
        [
            {
                "week": week,
                "my_team": me.get("team_name"),
                "my_proj_current": round(current, 1),
                "my_proj_optimized": round(optimized, 1),
                "opponent": opp.get("team_name"),
                "opponent_record": f"{opp['wins']}-{opp['losses']}" if opp else None,
            }
        ]
    )


# ----------------------------------------------------------------------------- orchestration
TEAM_TABLES = ("waiver_targets", "drop_candidates", "start_sit", "matchup", "trade_ideas")


def build_team_tables(
    players: pl.DataFrame,
    teams: pl.DataFrame,
    box: pl.DataFrame,
    schedule: pl.DataFrame,
    slots: dict[str, int],
    week: int,
    games: pl.DataFrame,
) -> dict[str, pl.DataFrame]:
    """Every team-specific recommendation for EVERY team, tagged with team_id.

    The dashboard only filters, so any team (e.g. this week's opponent) can be analysed with
    the same depth as my own. Columns prefixed `my_` are from the selected team's perspective.
    """
    out: dict[str, list[pl.DataFrame]] = {name: [] for name in TEAM_TABLES}
    for team_id in sorted(teams["team_id"].to_list()):
        lineup = start_sit(players, box, team_id, slots, games)
        starters = set(lineup.filter(pl.col("recommended_slot") != "BE")["espn_id"])
        tables = {
            "waiver_targets": waiver_targets(players, team_id, slots, starters, games),
            "drop_candidates": drop_candidates(players, team_id, slots, starters, games),
            "start_sit": lineup,
            "matchup": matchup_summary(lineup, teams, schedule, team_id, week),
            "trade_ideas": trade_ideas(players, teams, team_id, slots),
        }
        for name, df in tables.items():
            out[name].append(df.with_columns(team_id=pl.lit(team_id, dtype=pl.Int64)))
    return {name: pl.concat(frames, how="diagonal_relaxed") for name, frames in out.items()}


def resolve_my_team(teams: pl.DataFrame) -> int:
    if config.MY_TEAM_ID:
        return int(config.MY_TEAM_ID)
    match = teams.filter(
        pl.col("team_name").str.to_lowercase().str.strip_chars()
        == config.MY_TEAM_NAME.lower().strip()
    )
    if match.is_empty():
        raise SystemExit(
            f"Team '{config.MY_TEAM_NAME}' not found. Teams: {teams['team_name'].to_list()}"
            " -> set MY_TEAM_NAME or MY_TEAM_ID"
        )
    return int(match["team_id"][0])


def write_gold(con: duckdb.DuckDBPyConnection, tables: dict[str, pl.DataFrame]) -> None:
    con.execute("create schema if not exists gold")
    config.GOLD_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        con.register("_gold", df.to_arrow())
        con.execute(f"create or replace table gold.{name} as select * from _gold")
        con.unregister("_gold")
        df.write_parquet(config.GOLD_DIR / f"{name}.parquet")
        log.info("gold.%-18s %5d rows", name, df.height)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with duckdb.connect(str(config.DB_PATH)) as con:
        has_outlook = con.sql(
            "select count(*) from information_schema.tables "
            "where table_schema = 'gold' and table_name = 'outlook'"
        ).fetchall()[0][0]
        outlook_join = "left join gold.outlook o using (espn_id)" if has_outlook else ""
        outlook_cols = ", o.* exclude (espn_id)" if has_outlook else ""
        if not has_outlook:
            log.warning("gold.outlook missing - run pipelines.outlook first for long-term scores")
        players = ensure_outlook_cols(
            add_value(
                con.sql(
                    f"select f.*, s.* exclude (espn_id){outlook_cols} "
                    "from marts.mart_league_player_form f "
                    f"left join marts.mart_player_sources s using (espn_id) {outlook_join}"
                ).pl()
            )
        )
        built_with = set(players["scoring"].unique())
        if built_with != {config.SCORING}:
            raise SystemExit(
                f"dbt marts were built with scoring {built_with}, but SCORING={config.SCORING}. "
                "Run dbt build and this step with the same SCORING."
            )
        teams = con.sql("select * from staging.stg_espn__teams").pl()
        box = con.sql("select * from staging.stg_espn__box_players").pl()
        schedule = con.sql("select * from staging.stg_espn__schedule").pl()
        settings = con.sql("select * from staging.stg_espn__settings").pl().to_dicts()[0]

        slots = lineup_slots(settings["position_slot_counts"])
        my_team_id = resolve_my_team(teams)
        log.info("My team id %s, lineup slots %s", my_team_id, slots)

        # Which second-opinion sources delivered usable data in this run (shown in the dashboard,
        # so a failed source is visible instead of only in the pipeline log)
        sources = (
            con.sql(
                "select"
                " (select count(*) from staging.stg_fp__ecr_weekly) as fp_players,"
                " (select max(scrape_date) from staging.stg_fp__ecr_weekly)::varchar as fp_date,"
                " (select count(*) from staging.stg_sleeper__trending) as sleeper_players,"
                " (select count(*) from staging.stg_fantasycalc__values) as fc_players"
            )
            .pl()
            .to_dicts()[0]
        )

        strength = team_strength(players, teams, slots)
        # NFL games of the fantasy week (assumes ESPN matchup week = NFL week, the default setup)
        games = con.sql(
            "select team, opponent, is_home from staging.stg_nfl__schedule "
            "where season = ? and week = ?",
            params=[config.SEASON, settings["current_week"]],
        ).pl()
        per_team = build_team_tables(
            players, teams, box, schedule, slots, settings["current_week"], games
        )
        meta = pl.DataFrame(
            [
                {
                    "updated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
                    "league_name": settings["league_name"],
                    "league_id": config.LEAGUE_ID,
                    "source": settings["source"],
                    "season": config.SEASON,
                    "current_week": settings["current_week"],
                    "playoff_spots": settings["playoff_team_count"],
                    "last_nfl_week": players["last_nfl_week"].max(),
                    "ros_last_week": last_fantasy_week(settings),
                    "reg_season_weeks": settings["reg_season_count"],
                    "scoring": config.SCORING,
                    "my_team_id": my_team_id,
                    **sources,
                }
            ]
        )
        write_gold(
            con,
            {
                "meta": meta,
                "player_values": players.select(
                    "espn_id",
                    "player_name",
                    "position",
                    "pro_team",
                    "status",
                    "fantasy_team_name",
                    "value",
                    "ppg",
                    "ppg_recent",
                    "xfp_recent",
                    "trend",
                    "opportunity_trend",
                    "luck",
                    "percent_owned",
                    "injury_status",
                    "fp_pos_rank",
                    "fp_proj",
                    "sleeper_adds",
                    "sleeper_drops",
                    "fc_value",
                    "ros_ppg",
                    "ros_points",
                    "outlook_score",
                    "trajectory",
                ),
                **per_team,
                "team_strength": strength,
                "standings": teams.sort("standing"),
            },
        )


if __name__ == "__main__":
    main()
