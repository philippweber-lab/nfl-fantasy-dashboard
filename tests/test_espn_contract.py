"""Contract test against the live (unofficial) ESPN API.

espn_api can break whenever ESPN changes its backend. This test fails loudly when attributes the
pipeline relies on disappear. Skipped by default; run with: RUN_INTEGRATION=1 pytest -m integration
"""

import os

import pytest

from pipelines import config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="live API test"),
]


def test_league_exposes_required_fields():
    """Every attribute extract_load.extract_espn reads must exist on the live objects."""
    from espn_api.football import League

    league = League(
        league_id=config.LEAGUE_ID,
        year=config.SEASON,
        espn_s2=config.ESPN_S2,
        swid=config.ESPN_SWID,
    )
    assert league.current_week >= 1
    assert league.teams, "no teams returned"
    for attr in ("reg_season_count", "playoff_team_count", "position_slot_counts", "name"):
        assert hasattr(league.settings, attr), f"Settings.{attr} missing"

    team = league.teams[0]
    for attr in (
        "team_id",
        "team_abbrev",
        "team_name",
        "wins",
        "losses",
        "ties",
        "points_for",
        "points_against",
        "standing",
        "roster",
        "schedule",
        "scores",
        "outcomes",
    ):
        assert hasattr(team, attr), f"Team.{attr} missing"

    player = team.roster[0]
    for attr in (
        "playerId",
        "name",
        "position",
        "proTeam",
        "lineupSlot",
        "injuryStatus",
        "projected_avg_points",
        "percent_owned",
    ):
        assert hasattr(player, attr), f"Player.{attr} missing"

    box = league.box_scores(league.current_week)[0]
    box_player = box.home_lineup[0]
    for attr in ("playerId", "slot_position", "projected_points"):
        assert hasattr(box_player, attr), f"BoxPlayer.{attr} missing"

    free_agents = league.free_agents(size=10)
    assert free_agents, "free_agents() empty - public league may need ESPN_S2 / ESPN_SWID cookies"
