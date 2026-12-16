"""Live scores: pure logic, no ESPN call."""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import components as ui  # noqa: E402
import live  # noqa: E402

NOW = datetime(2026, 12, 6, 15, 0)


def player(pid, slot, points, projected, kickoff, on_bye=False):
    return NS(
        playerId=pid,
        name=f"P{pid}",
        position="WR",
        proTeam="KC",
        slot_position=slot,
        points=points,
        projected_points=projected,
        game_date=kickoff,
        on_bye_week=on_bye,
    )


def league_now():
    """Team 1 vs team 2: one final, one running (half played), one not started, one bench."""
    t1, t2 = NS(team_id=1, team_name="Mine"), NS(team_id=2, team_name="Them")
    mine = [
        player(1, "WR", 20.0, 15.0, NOW - timedelta(hours=5)),  # final
        player(2, "RB", 6.0, 12.0, NOW - timedelta(minutes=95)),  # live, half played
        player(3, "TE", 0.0, 10.0, NOW + timedelta(hours=2)),  # not started
        player(4, "BE", 30.0, 10.0, NOW - timedelta(hours=5)),  # bench: never counts
    ]
    theirs = [player(5, "WR", 25.0, 15.0, NOW - timedelta(hours=5))]
    box = NS(home_team=t1, home_lineup=mine, away_team=t2, away_lineup=theirs)
    return live.box_rows([box])


def frame():
    import polars as pl

    return pl.DataFrame(league_now(), schema=live.LIVE_SCHEMA)


def test_game_status_and_share_left():
    kick = NOW - timedelta(minutes=95)
    assert live.game_status(None, NOW, False) == "bye"
    assert live.game_status(NOW + timedelta(minutes=1), NOW, False) == "pre"
    assert live.game_status(kick, NOW, False) == "live"
    assert live.game_status(NOW - timedelta(minutes=live.GAME_MINUTES), NOW, False) == "final"
    assert live.share_left("live", kick, NOW) == pytest.approx(0.5)
    assert live.share_left("pre", None, NOW) == 1.0 and live.share_left("final", kick, NOW) == 0


def test_box_rows_link_both_sides_of_a_matchup():
    rows = {r["espn_id"]: r for r in league_now()}
    assert rows[1]["opponent_id"] == 2 and rows[5]["opponent_id"] == 1
    assert rows[4]["slot"] == "BE"


def test_live_projection_counts_starters_and_what_is_left_to_play():
    m = live.matchup(frame(), team_id=1, sigma=25.0, now=NOW)
    # points 20 + 6 + 0 = 26; still to play: half of 12 + all of 10 = 16
    assert m["mine"]["points"] == 26.0 and m["mine"]["live_proj"] == 42.0
    assert m["mine"]["share_left"] == pytest.approx(16 / 37)
    assert (m["mine"]["playing"], m["mine"]["to_play"]) == (1, 1)
    assert m["theirs"]["live_proj"] == 25.0 and m["theirs"]["share_left"] == 0


def test_live_win_chance_matches_weekly_model_at_kickoff_and_is_certain_at_the_end():
    start = {"live_proj": 110.0, "share_left": 1.0}
    other = {"live_proj": 100.0, "share_left": 1.0}
    assert live.live_win_pct(start, other, 20.0) == pytest.approx(63.8, abs=0.1)
    done_a = {"live_proj": 101.0, "share_left": 0.0}
    done_b = {"live_proj": 100.0, "share_left": 0.0}
    assert live.live_win_pct(done_a, done_b, 20.0) == 100.0
    assert live.live_win_pct(done_b, done_a, 20.0) == 0.0


def test_no_matchup_and_card_rendering():
    assert live.matchup(frame(), team_id=99, sigma=25.0, now=NOW) is None
    html = ui.live_card(live.matchup(frame(), team_id=1, sigma=25.0, now=NOW), 14, NOW)
    assert "LIVE" in html and "Final" in html and "in 2 h" in html and "P4" not in html
    assert "unavailable" in ui.live_card(None, None, NOW, "Live scores are unavailable")
