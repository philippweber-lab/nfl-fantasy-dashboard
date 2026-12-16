"""Long-term (rest-of-season) outlook: is a player good for one week or for the rest of the season?

The weekly value model answers "who helps me now". This module answers "whose production
lasts", with a model that is FITTED and BACKTESTED instead of hand-weighted:

    features as of week W  (per player, configured scoring)
        xfp_recent, ppg_recent   expected / actual points per team game, last 3 weeks
        xfp_season, ppg_season   expected / actual points per game played, season to date
    target
        actual points per team game in weeks W+1 .. W+4 (missed games count as zero)

    ros_ppg = b0 + b1*xfp_recent + b2*ppg_recent + b3*xfp_season + b4*ppg_season
              (least squares, one model per position)

Backtest: fitted on the previous season(s) only, scored on the current season (out of sample)
against two baselines - "hot hand" (recent points) and the dashboard's weekly value formula.
The live model is then fitted on all completed weeks, the current season's included.

Outputs per league player
    ros_ppg        expected points per game for the rest of the season
    ros_games      remaining games of his NFL team until the last fantasy week (byes excluded)
    ros_points     ros_ppg * ros_games
    outlook_score  0-100: percentile of ros_points among league players at his position
    trajectory     ros_ppg vs. recent points: rising / steady / cooling / spike

    python -m pipelines.outlook
"""

from __future__ import annotations

import logging

import duckdb
import numpy as np
import polars as pl

from pipelines import config
from pipelines.recommend import last_fantasy_week, write_gold

log = logging.getLogger(__name__)

POSITIONS = ("QB", "RB", "WR", "TE")
FEATURES = ["xfp_recent", "ppg_recent", "xfp_season", "ppg_season"]
WINDOW = 3  # recent form, weeks
HORIZON = 4  # backtest target, weeks
MIN_GAMES = 2
MIN_RELEVANT_PPG = 4.0  # training rows: fantasy-relevant players only
# trajectory = ros_ppg / max(ppg_recent, TRAJ_FLOOR)
TRAJECTORY = [(1.10, "rising"), (0.85, "steady"), (0.65, "cooling"), (0.0, "spike")]
TRAJ_FLOOR = 3.0
# the dashboard's weekly value formula, as a baseline (see recommend.add_value)
VALUE_WEIGHTS = {
    "xfp_recent": config.VALUE_WEIGHT_RECENT * config.VALUE_WEIGHT_XFP,
    "ppg_recent": config.VALUE_WEIGHT_RECENT * config.VALUE_WEIGHT_PTS,
    "xfp_season": (1 - config.VALUE_WEIGHT_RECENT) * config.VALUE_WEIGHT_XFP,
    "ppg_season": (1 - config.VALUE_WEIGHT_RECENT) * config.VALUE_WEIGHT_PTS,
}


# ----------------------------------------------------------------------------- features
def features(pw: pl.DataFrame, team_weeks: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
    """Form per player as of `week` (inclusive).

    pw: one row per player and game (gsis_id, season, week, position, team, points, xfp).
    team_weeks: one row per team and week it played (season, week, team).
    Recent values are per TEAM game (bye neutral, missed game = 0), season values per game
    played - the same convention as the dbt mart behind the weekly value model.
    """
    hist = pw.filter((pl.col("season") == season) & (pl.col("week") <= week))
    recent = pl.col("week") > week - WINDOW
    per_player = (
        hist.sort("week")
        .group_by("gsis_id")
        .agg(
            pl.col("position").last(),
            pl.col("team").last(),
            games=pl.len(),
            ppg_season=pl.col("points").mean(),
            xfp_season=pl.col("xfp").mean(),
            pts_recent=pl.col("points").filter(recent).sum(),
            xfp_recent_sum=pl.col("xfp").filter(recent).sum(),
        )
    )
    team_games = (
        team_weeks.filter(
            (pl.col("season") == season)
            & (pl.col("week") <= week)
            & (pl.col("week") > week - WINDOW)
        )
        .group_by("team")
        .agg(team_games_recent=pl.col("week").n_unique())
    )
    n = pl.col("team_games_recent").fill_null(WINDOW).clip(lower_bound=1)
    return (
        per_player.join(team_games, on="team", how="left")
        .with_columns(
            ppg_recent=pl.col("pts_recent") / n,
            xfp_recent=pl.col("xfp_recent_sum") / n,
            xfp_season=pl.col("xfp_season").fill_null(pl.col("ppg_season")),
        )
        .with_columns(pl.col("xfp_recent").fill_null(pl.col("ppg_recent")))
        .select("gsis_id", "position", "team", "games", *FEATURES)
    )


def future_ppg(
    pw: pl.DataFrame, team_weeks: pl.DataFrame, feats: pl.DataFrame, season: int, week: int
) -> pl.DataFrame:
    """Actual points per team game in weeks week+1 .. week+HORIZON (team as of `week`)."""
    window = (pl.col("season") == season) & pl.col("week").is_between(week + 1, week + HORIZON)
    pts = pw.filter(window).group_by("gsis_id").agg(future_pts=pl.col("points").sum())
    tg = team_weeks.filter(window).group_by("team").agg(future_games=pl.col("week").n_unique())
    return (
        feats.join(pts, on="gsis_id", how="left")
        .join(tg, on="team", how="left")
        .filter(pl.col("future_games") >= 2)
        .with_columns(target=pl.col("future_pts").fill_null(0) / pl.col("future_games"))
        .drop("future_pts", "future_games")
    )


def training_frame(
    pw: pl.DataFrame, team_weeks: pl.DataFrame, complete_weeks: dict[int, int]
) -> pl.DataFrame:
    """(features as of W, actual future) for every season and every W with a full horizon."""
    frames = []
    for season, last in sorted(complete_weeks.items()):
        for week in range(WINDOW + 1, last - HORIZON + 1):
            f = features(pw, team_weeks, season, week)
            frames.append(
                future_ppg(pw, team_weeks, f, season, week).with_columns(
                    season=pl.lit(season), as_of=pl.lit(week)
                )
            )
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames).filter(
        (pl.col("games") >= MIN_GAMES)
        & (pl.max_horizontal("xfp_season", "ppg_season") >= MIN_RELEVANT_PPG)
        & pl.col("position").is_in(POSITIONS)
    )


# ----------------------------------------------------------------------------- model
def fit(train: pl.DataFrame) -> dict[str, list[float]]:
    """Least squares per position: coefficients [intercept, *FEATURES]."""
    coefs = {}
    for pos in POSITIONS:
        d = train.filter(pl.col("position") == pos)
        if d.height < 30:
            continue
        x = np.column_stack([np.ones(d.height), d.select(FEATURES).to_numpy()])
        beta, *_ = np.linalg.lstsq(x, d["target"].to_numpy(), rcond=None)
        coefs[pos] = [float(b) for b in beta]
    return coefs


def predict(df: pl.DataFrame, coefs: dict[str, list[float]]) -> pl.Series:
    """ros_ppg; positions without a model fall back to the weekly value formula."""
    out = []
    for r in df.select("position", *FEATURES).iter_rows(named=True):
        x = [r[f] or 0.0 for f in FEATURES]
        beta = coefs.get(r["position"])
        if beta:
            y = beta[0] + sum(b * v for b, v in zip(beta[1:], x, strict=True))
        else:
            y = sum(VALUE_WEIGHTS[f] * v for f, v in zip(FEATURES, x, strict=True))
        out.append(max(y, 0.0))
    return pl.Series("ros_ppg", out, dtype=pl.Float64)


def baseline_value() -> pl.Expr:
    return pl.sum_horizontal([pl.col(f) * w for f, w in VALUE_WEIGHTS.items()])


def trajectory(ros_ppg: pl.Expr, ppg_recent: pl.Expr) -> pl.Expr:
    ratio = ros_ppg / pl.max_horizontal(ppg_recent, pl.lit(TRAJ_FLOOR))
    expr = pl.lit(TRAJECTORY[-1][1])
    for threshold, label in reversed(TRAJECTORY[:-1]):
        expr = pl.when(ratio >= threshold).then(pl.lit(label)).otherwise(expr)
    return expr


def backtest(train: pl.DataFrame, test_season: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fit on earlier seasons, score the test season.

    Returns (MAE per position, check of the trajectory labels against what happened)."""
    past, test = (
        train.filter(pl.col("season") < test_season),
        train.filter(pl.col("season") == test_season),
    )
    if past.is_empty() or test.is_empty():
        return pl.DataFrame(), pl.DataFrame()
    test = test.with_columns(
        pred_fit=predict(test, fit(past)),
        pred_value=baseline_value(),
        pred_recent=pl.col("ppg_recent"),
    )
    err = lambda c: (pl.col(c) - pl.col("target")).abs().mean().round(2)  # noqa: E731
    mae = (
        pl.concat([test, test.with_columns(position=pl.lit("ALL"))])
        .group_by("position")
        .agg(
            n=pl.len(),
            mae_recent=err("pred_recent"),
            mae_value=err("pred_value"),
            mae_fit=err("pred_fit"),
        )
        .sort("position")
    )
    traj = (
        test.filter(pl.col("ppg_recent") >= TRAJ_FLOOR)
        .with_columns(trajectory=trajectory(pl.col("pred_fit"), pl.col("ppg_recent")))
        .group_by("trajectory")
        .agg(
            n=pl.len(),
            predicted_ratio=(pl.col("pred_fit") / pl.col("ppg_recent")).median().round(2),
            actual_ratio=(pl.col("target") / pl.col("ppg_recent")).median().round(2),
        )
        .sort("predicted_ratio", descending=True)
    )
    return mae, traj


# ----------------------------------------------------------------------------- league players
def remaining_games(
    schedule: pl.DataFrame, season: int, first_week: int, last_week: int
) -> pl.DataFrame:
    """Games per NFL team in weeks first_week..last_week (byes have no row)."""
    return (
        schedule.filter(
            (pl.col("season") == season) & pl.col("week").is_between(first_week, last_week)
        )
        .group_by("team")
        .agg(ros_games=pl.len())
    )


def league_outlook(
    league: pl.DataFrame, feats: pl.DataFrame, coefs: dict, games_left: pl.DataFrame
) -> pl.DataFrame:
    """league: espn_id, gsis_id, position, nfl_team (league player pool). Features come from
    `features()`, so prediction and trend use exactly what the model was trained on."""
    df = league.join(feats.drop("position", "team"), on="gsis_id", how="left").with_columns(
        pl.col(f).fill_null(0.0) for f in FEATURES
    )
    has_stats = pl.col("games").fill_null(0) > 0
    df = (
        df.with_columns(ros_ppg=predict(df, coefs))
        .with_columns(pl.when(has_stats).then(pl.col("ros_ppg")).alias("ros_ppg"))
        .join(games_left, left_on="nfl_team", right_on="team", how="left")
        .with_columns(pl.col("ros_games").fill_null(0))
        .with_columns(ros_points=(pl.col("ros_ppg") * pl.col("ros_games")).round(1))
    )
    return df.with_columns(
        outlook_score=pl.when(pl.col("ros_points").is_not_null())
        .then(
            (pl.col("ros_points").rank("average").over("position") - 1)
            / (pl.col("ros_points").count().over("position") - 1).clip(lower_bound=1)
            * 100
        )
        .round(0)
        .cast(pl.Int64),
        trajectory=pl.when(has_stats).then(trajectory(pl.col("ros_ppg"), pl.col("ppg_recent"))),
        ros_ppg=pl.col("ros_ppg").round(2),
    ).select("espn_id", "ros_ppg", "ros_games", "ros_points", "outlook_score", "trajectory")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = config.SCORING
    with duckdb.connect(str(config.DB_PATH)) as con:
        pw = con.sql(
            f"select gsis_id, season, week, position, team, points_{s} as points, "
            f"xfp_{s} as xfp from marts.fct_player_week "
            "where team is not null and position in ('QB', 'RB', 'WR', 'TE')"
        ).pl()
        team_weeks = pw.select("season", "week", "team").unique()
        schedule = con.sql("select season, week, team, played from staging.stg_nfl__schedule").pl()
        settings = con.sql("select * from staging.stg_espn__settings").pl().to_dicts()[0]
        league = con.sql(
            "select espn_id, gsis_id, position, nfl_team from marts.mart_league_player_form"
        ).pl()

        # last week with every game final, per season (the current week may be in progress)
        complete = dict(
            schedule.group_by("season", "week")
            .agg(pl.col("played").all())
            .filter(pl.col("played"))
            .group_by("season")
            .agg(pl.col("week").max())
            .iter_rows()
        )
        season = config.SEASON
        train = training_frame(pw, team_weeks, complete)
        mae, traj = backtest(train, season)
        if mae.height:
            log.info("Backtest %s (MAE, pts/g):\n%s", season, mae)
        coefs = fit(train)
        log.info("Model: %s", {k: [round(b, 2) for b in v] for k, v in coefs.items()})

        now = int(pw.filter(pl.col("season") == season)["week"].max())
        feats = features(pw, team_weeks, season, now)
        first = int(settings["current_week"]) + 1
        games_left = remaining_games(schedule, season, first, last_fantasy_week(settings))
        outlook = league_outlook(league, feats, coefs, games_left)

        model = pl.DataFrame(
            [
                {"position": pos, "coef": name, "value": round(b, 3)}
                for pos, beta in coefs.items()
                for name, b in zip(["intercept", *FEATURES], beta, strict=True)
            ]
        )
        write_gold(
            con,
            {
                "outlook": outlook,
                "outlook_model": model,
                "outlook_backtest": mae,
                "outlook_trajectory_check": traj,
            },
        )


if __name__ == "__main__":
    main()
