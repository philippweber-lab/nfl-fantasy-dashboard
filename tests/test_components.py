"""Presentation helpers of the Streamlit app (pure functions, no Streamlit runtime)."""

import sys
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import components as ui  # noqa: E402


def row(name, cur, rec, action, proj, game="vs ARI"):
    return {
        "player_name": name,
        "position": "WR",
        "pro_team": "KC",
        "value": proj,
        "fp_proj": None,
        "fp_pos_rank": None,
        "experts_agree": None,
        "current_slot": cur,
        "recommended_slot": rec,
        "action": action,
        "week_proj": proj,
        "game": game,
        "injury_status": "ACTIVE",
    }


def test_lineup_changes_pair_by_slot_and_sum_to_total_gain():
    ss = pl.DataFrame(
        [
            row("A", "BE", "WR", "START", 15.0),
            row("B", "BE", "FLEX", "START", 12.0),
            row("C", "WR", "BE", "SIT", 0.0, "BYE"),
            row("D", "RB", "BE", "SIT", 5.0),  # chain move: RB -> FLEX elsewhere
            row("E", "FLEX", "RB", "OK", 14.0),
        ]
    )
    pairs = ui.lineup_changes(ss)
    assert [(s["player_name"], b["player_name"]) for s, b, _ in pairs] == [("A", "C"), ("B", "D")]
    assert sum(g for *_, g in pairs) == pytest.approx(22.0)
    assert "(bye)" in ui.lineup(ss, 11)


def test_lineup_change_into_empty_slot():
    pairs = ui.lineup_changes(pl.DataFrame([row("A", "BE", "TE", "START", 9.0)]))
    assert pairs[0][1] is None and pairs[0][2] == 9.0


def test_relative_update_time_and_ordinals():
    now = datetime(2026, 11, 22, 14, 0, tzinfo=UTC)
    assert ui.ago("2026-11-22 13:35", now) == "updated 25 min ago"
    assert ui.ago("2026-11-22 09:57", now) == "updated 4 h ago"
    assert ui.ago("2026-11-18 09:00", now) == "updated 4 days ago"
    assert [ui.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 21)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "21st",
    ]


def test_signal_chips_never_rely_on_color_alone():
    assert "✓" in ui.signal_chip("FP", "WR19", True)
    assert "✗" in ui.signal_chip("FP", "WR19", False)
    assert "no data" in ui.signal_chip("FP", "", None)


def test_percent_labels_never_claim_certainty():
    assert ui.pct_label(0.0) == "<0.1 %" and ui.pct_label(0.0, 0) == "<1 %"
    assert ui.pct_label(99.97) == ">99.9 %" and ui.pct_label(83.64, 0) == "84 %"
