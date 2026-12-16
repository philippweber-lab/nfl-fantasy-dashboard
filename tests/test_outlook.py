import numpy as np
import polars as pl
import pytest

from pipelines import outlook as ol
from pipelines.recommend import last_fantasy_week, waiver_targets
from tests.fixtures import SLOTS, league


def weeks(rows):
    """rows: (gsis_id, week, team, points, xfp)"""
    return pl.DataFrame(
        [
            {
                "gsis_id": g,
                "season": 2026,
                "week": w,
                "position": "WR",
                "team": t,
                "points": p,
                "xfp": x,
            }
            for g, w, t, p, x in rows
        ]
    )


def test_recent_form_is_per_team_game_bye_neutral_missed_game_zero():
    # team A: bye in week 5; team B plays every week. Player b misses week 6.
    pw = weeks(
        [("a", 4, "A", 10, 8), ("a", 6, "A", 10, 8), ("b", 4, "B", 10, 8), ("b", 5, "B", 10, 8)]
    )
    tw = pl.DataFrame(
        {"season": [2026] * 5, "week": [4, 6, 4, 5, 6], "team": ["A", "A", "B", "B", "B"]}
    )
    f = {r["gsis_id"]: r for r in ol.features(pw, tw, 2026, 6).iter_rows(named=True)}
    assert f["a"]["ppg_recent"] == 10  # 20 pts / 2 team games (bye not counted)
    assert f["b"]["ppg_recent"] == pytest.approx(20 / 3)  # missed game counts as zero
    assert f["b"]["ppg_season"] == 10  # season average per game played


def test_fit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.uniform(0, 20, size=(n, 4))
    beta = [1.0, 0.5, 0.1, 0.3, 0.1]
    train = pl.DataFrame(dict(zip(ol.FEATURES, x.T, strict=True))).with_columns(
        position=pl.lit("WR"),
        target=pl.Series(beta[0] + x @ np.array(beta[1:]) + rng.normal(0, 0.1, n)),
    )
    got = ol.fit(train)["WR"]
    assert got == pytest.approx(beta, abs=0.05)
    pred = ol.predict(train.head(1), {"WR": beta})[0]
    assert pred == pytest.approx(beta[0] + float(x[0] @ np.array(beta[1:])))


def test_predict_never_negative_and_falls_back_to_value_formula():
    df = pl.DataFrame({"position": ["WR", "K"], **{f: [0.0, 10.0] for f in ol.FEATURES}})
    out = ol.predict(df, {"WR": [-5.0, 0.0, 0.0, 0.0, 0.0]}).to_list()
    assert out[0] == 0.0
    assert out[1] == pytest.approx(10.0 * sum(ol.VALUE_WEIGHTS.values()))


def test_trajectory_labels():
    df = pl.DataFrame({"ros": [12.0, 10.0, 8.0, 5.0, 4.0], "recent": [10.0] * 4 + [1.0]})
    labels = df.select(ol.trajectory(pl.col("ros"), pl.col("recent"))).to_series().to_list()
    # ratios 1.2, 1.0, 0.8, 0.5; tiny recent output is floored at 3 pts -> 4/3 = rising
    assert labels == ["rising", "steady", "cooling", "spike", "rising"]


def test_league_outlook_counts_byes_and_ranks_within_position():
    league_df = pl.DataFrame(
        {
            "espn_id": [1, 2, 3, 4],
            "gsis_id": ["a", "b", "c", None],
            "position": ["WR", "WR", "RB", "WR"],
            "nfl_team": ["A", "B", "A", None],
        }
    )
    feats = pl.DataFrame(
        {
            "gsis_id": ["a", "b", "c"],
            "position": ["WR"] * 3,
            "team": ["A", "B", "A"],
            "games": [5, 5, 5],
            **{f: [10.0, 10.0, 10.0] for f in ol.FEATURES},
        }
    )
    games_left = pl.DataFrame({"team": ["A", "B"], "ros_games": [5, 4]})  # B has a bye
    coefs = {"WR": [0.0, 1.0, 0.0, 0.0, 0.0], "RB": [0.0, 1.0, 0.0, 0.0, 0.0]}
    out = {
        r["espn_id"]: r
        for r in ol.league_outlook(league_df, feats, coefs, games_left).iter_rows(named=True)
    }
    assert out[1]["ros_points"] == 50.0 and out[2]["ros_points"] == 40.0
    assert out[1]["outlook_score"] == 100 and out[2]["outlook_score"] == 0
    assert out[1]["trajectory"] == "steady"
    assert out[4]["ros_ppg"] is None and out[4]["outlook_score"] is None  # no NFL data


def test_last_fantasy_week_adds_playoff_rounds():
    assert last_fantasy_week({"reg_season_count": 14, "playoff_team_count": 4}) == 16
    assert last_fantasy_week({"reg_season_count": 14, "playoff_team_count": 6}) == 17


def test_waiver_sorted_by_impact_before_confidence():
    extra = [
        {
            **league().row(0, named=True),
            "espn_id": 23,
            "player_name": "P23",
            "position": "WR",
            "value": 7.0,
            "fantasy_team_id": None,
            "status": "free_agent",
            "lineup_slot": "BE",
        },
    ]
    players = league(extra).with_columns(
        ros_points=pl.col("espn_id").replace_strict(
            {21: 20.0, 23: 40.0, 9: 10.0}, default=None, return_dtype=pl.Float64
        ),
        # P21 is confirmed by FantasyCalc, P23 is not
        fc_value=pl.col("espn_id").replace_strict(
            {21: 5000, 23: 100, 9: 1000}, default=None, return_dtype=pl.Int64
        ),
    )
    w = waiver_targets(players, team_id=1, slots=SLOTS)
    # same lineup gain (both replace WR 6 in the lineup): bigger rest-of-season gain first,
    # although only P21 is confirmed by FantasyCalc
    assert w["player_name"].to_list()[:2] == ["P23", "P21"]
    assert w["ros_gain"].to_list()[:2] == [30.0, 10.0]
