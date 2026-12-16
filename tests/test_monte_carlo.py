import polars as pl
import pytest

from pipelines.monte_carlo import (
    MIN_SIGMA,
    bracket_order,
    bracket_view,
    evaluate_trades,
    matchup_odds,
    pooled_sigma,
    schedule_outlook,
    simulate,
    simulate_playoffs,
    win_pct,
)
from tests.fixtures import mc_league

SIM = {"reg_season_weeks": 10, "playoff_teams": 2, "runs": 4000}


def test_strong_team_has_higher_odds():
    teams, schedule = mc_league()
    strength = pl.DataFrame({"team_id": [1, 2, 3, 4], "lineup_value": [160.0, 100.0, 100.0, 60.0]})
    odds = simulate(teams, schedule, strength, **SIM)
    by_team = dict(zip(odds["team_name"], odds["playoff_pct"], strict=True))
    assert by_team["A"] > by_team["B"] > by_team["D"]
    assert odds["games_left"].to_list() == [4, 4, 4, 4]


def test_sigma_ignores_differences_between_teams():
    # team A always scores 150, team B always 50: huge spread overall, zero week-to-week noise
    played = pl.DataFrame({"team_id": [1, 1, 1, 2, 2, 2], "score": [150.0] * 3 + [50.0] * 3})
    assert pooled_sigma(played) == MIN_SIGMA
    noisy = pl.DataFrame({"team_id": [1, 1, 2, 2], "score": [130.0, 170.0, 30.0, 70.0]})
    assert pooled_sigma(noisy) == pytest.approx(23.09, abs=0.01)  # sd of [-20, 20, -20, 20]


def test_trade_before_matches_table_and_gain_counts_in_full():
    teams, schedule = mc_league()
    strength = pl.DataFrame({"team_id": [1, 2, 3, 4], "lineup_value": [100.0] * 4})
    base = simulate(teams, schedule, strength, **SIM)
    trades = pl.DataFrame(
        {
            "team_id": [1, 3],
            "partner": ["B", "D"],
            "my_gain_ppg": [20.0, 5.0],
            "their_gain_ppg": [1.0, 1.0],
        }
    )
    out = evaluate_trades(trades, base, teams, schedule, strength, **SIM)
    base_pct = dict(base.select("team_id", "playoff_pct").iter_rows())
    for row in out.iter_rows(named=True):
        assert row["my_playoff_pct_before"] == base_pct[row["team_id"]]
        assert row["my_playoff_pct_after"] > row["my_playoff_pct_before"]
    # the +20 trade shifts team 1's expected score by the full 20 points
    shifted = simulate(teams, schedule, strength, mu_shift={1: 20.0, 2: 1.0}, **SIM)
    assert shifted.filter(pl.col("team_id") == 1)["exp_weekly_score"][0] == pytest.approx(120.0)
    a = out.filter(pl.col("team_id") == 1)["my_playoff_pct_after"][0]
    assert a == shifted.filter(pl.col("team_id") == 1)["playoff_pct"][0]


def test_win_pct_is_symmetric_and_monotonic():
    assert win_pct(100, 100, 20) == 50.0
    assert win_pct(110, 100, 20) + win_pct(100, 110, 20) == pytest.approx(100.0, abs=0.1)
    assert win_pct(120, 100, 20) > win_pct(110, 100, 20) > 50
    assert win_pct(110, 100, 20) == pytest.approx(63.8, abs=0.1)  # Phi(10 / (20 * sqrt 2))


def test_current_week_projection_overrides_season_mu():
    teams, schedule = mc_league()
    strength = pl.DataFrame({"team_id": [1, 2, 3, 4], "lineup_value": [100.0] * 4})
    base = simulate(teams, schedule, strength, **SIM)
    # team 1 projects 160 in week 7 only: better odds, season mu unchanged
    boosted = simulate(teams, schedule, strength, week_mu={7: {1: 160.0}}, **SIM)
    pct = lambda df: df.filter(pl.col("team_id") == 1)["playoff_pct"][0]  # noqa: E731
    assert pct(boosted) > pct(base)
    assert boosted["exp_weekly_score"].to_list() == base["exp_weekly_score"].to_list()


def test_schedule_outlook_lists_remaining_games_with_odds():
    teams, schedule = mc_league()
    strength = pl.DataFrame({"team_id": [1, 2, 3, 4], "lineup_value": [100.0] * 4})
    out = schedule_outlook(teams, schedule, strength, 10, week_mu={7: {1: 140.0}})
    mine = out.filter(pl.col("team_id") == 1).sort("week")
    assert mine["week"].to_list() == [7, 8, 9, 10]
    assert mine["opponent"].to_list() == ["B", "C", "B", "C"]
    assert mine["win_pct"][0] > 50 and mine["win_pct"][1:].to_list() == [50.0] * 3
    # both sides of a game add up to 100 %
    b = out.filter((pl.col("team_id") == 2) & (pl.col("week") == 7))["win_pct"][0]
    assert mine["win_pct"][0] + b == pytest.approx(100.0, abs=0.1)


def test_matchup_odds_as_set_and_optimized():
    _, schedule = mc_league()
    m = pl.DataFrame(
        {
            "team_id": [1, 2],
            "my_team": ["A", "B"],
            "opponent": ["B", "A"],
            "my_proj_current": [90.0, 100.0],
            "my_proj_optimized": [120.0, 100.0],
        }
    )
    out = {r["team_id"]: r for r in matchup_odds(m, schedule).iter_rows(named=True)}
    assert out[1]["win_pct_as_set"] < 50 < out[1]["win_pct_optimized"]
    assert out[1]["win_pct_optimized"] + out[2]["win_pct_optimized"] == pytest.approx(100, abs=0.1)
    assert out[1]["opponent_proj"] == 100.0 and out[1]["opponent_proj_optimized"] == 100.0


# ----------------------------------------------------------------------------- playoffs
def season_over(strong: int | None = None) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """mc_league with all 10 weeks played; seeds = standing 1..4."""
    teams, schedule = mc_league()
    schedule = schedule.with_columns(
        score=pl.lit(100.0),
        outcome=pl.when(pl.col("team_id") < pl.col("opponent_id"))
        .then(pl.lit("W"))
        .otherwise(pl.lit("L")),
    )
    values = {t: (160.0 if t == strong else 100.0) for t in (1, 2, 3, 4)}
    strength = pl.DataFrame({"team_id": list(values), "lineup_value": list(values.values())})
    return teams, schedule, strength


def playoff_game(week: int, winner: int, loser: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team_id": [winner, loser],
            "week": [week, week],
            "opponent_id": [loser, winner],
            "score": [120.0, 90.0],
            "outcome": ["W", "L"],
        }
    )


def test_bracket_order_keeps_top_seeds_apart():
    assert bracket_order(4) == [1, 4, 2, 3]
    assert bracket_order(8) == [1, 8, 4, 5, 2, 7, 3, 6]


def test_title_odds_add_up_and_follow_strength():
    teams, schedule, strength = season_over(strong=3)
    sim = {"reg_season_weeks": 10, "playoff_teams": 4, "runs": 4000}
    per_team, per_round = simulate_playoffs(teams, schedule, strength, **sim)
    assert per_team["champion_pct"].sum() == pytest.approx(100, abs=0.5)
    assert per_team["final_pct"].sum() == pytest.approx(200, abs=0.5)
    champ = dict(per_team.select("team_id", "champion_pct").iter_rows())
    assert champ[3] > 60 and champ[3] == max(champ.values())
    assert set(per_round["round_name"]) == {"Semifinals", "Final", "Champion"}


def test_byes_for_top_seeds_and_decided_games_are_kept():
    teams, schedule, strength = season_over()
    # 3 playoff teams: seed 1 has a bye; in week 11 seed 3 has already beaten seed 2
    schedule = pl.concat([schedule, playoff_game(11, winner=3, loser=2)])
    sim = {"reg_season_weeks": 10, "playoff_teams": 3, "runs": 2000}
    per_team = {
        r["team_id"]: r
        for r in simulate_playoffs(teams, schedule, strength, **sim)[0].iter_rows(named=True)
    }
    assert per_team[1]["bye_pct"] == 100.0 and per_team[1]["final_pct"] == 100.0
    assert per_team[2]["final_pct"] == 0.0 and per_team[3]["final_pct"] == 100.0
    assert per_team[4]["final_pct"] == 0.0


def test_bracket_view_shows_results_next_games_and_open_slots():
    teams, schedule, strength = season_over()
    schedule = pl.concat([schedule, playoff_game(11, winner=4, loser=1)])
    view = bracket_view(teams, schedule, strength, 10, 4, season_over=True)
    games = {(r["round"], r["game"]): r for r in view.iter_rows(named=True)}
    semi1, semi2, final = games[(1, 1)], games[(1, 2)], games[(2, 1)]
    assert (semi1["seed_a"], semi1["seed_b"], semi1["status"]) == (1, 4, "final")
    assert (semi1["score_a"], semi1["score_b"]) == (90.0, 120.0)
    assert semi2["status"] == "upcoming" and semi2["win_pct_a"] == 50.0
    # the final knows the semifinal winner, the other side is still open
    assert final["team_a_id"] == 4 and final["label_b"] == "Winner #2 / #3"
    assert final["weeks"] == "Week 12" and final["seeds_final"]
