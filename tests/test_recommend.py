import polars as pl
import pytest

from pipelines.extract_load import ESPN_SCHEMAS
from pipelines.recommend import (
    OUTLOOK_COLS,
    add_value,
    build_team_tables,
    drop_candidates,
    ensure_outlook_cols,
    lineup_slots,
    optimal_lineup,
    start_sit,
    trade_ideas,
    waiver_targets,
    with_game,
)
from tests.fixtures import GAMES, SLOTS, league, p


def test_lineup_slots_maps_espn_flex():
    slots = lineup_slots('{"QB": 1, "RB": 2, "WR": 2, "TE": 1, "RB/WR/TE": 1, "BE": 7, "IR": 1}')
    assert slots == SLOTS


def test_lineup_slots_fallback():
    assert lineup_slots(None)["QB"] == 1


def test_optimal_lineup_fills_flex_with_best_leftover():
    roster = [
        p(1, "QB", 20),
        p(2, "RB", 15),
        p(3, "RB", 14),
        p(4, "RB", 13),
        p(5, "WR", 12),
        p(6, "WR", 11),
        p(7, "WR", 9),
        p(8, "TE", 8),
    ]
    lineup = optimal_lineup(roster, SLOTS)
    assert lineup[4] == "FLEX"  # 3rd RB (13) beats 3rd WR (9)
    assert lineup[7] == "BE"


def test_optimal_lineup_never_starts_injured():
    roster = [p(1, "QB", 25, injury="OUT"), p(2, "QB", 10)]
    assert optimal_lineup(roster, {"QB": 1}) == {1: "BE", 2: "QB"}


def test_add_value_falls_back_to_espn_projection():
    df = pl.DataFrame(
        {
            "games": [5, 0],
            "ppg": [10.0, None],
            "xfp_pg": [12.0, None],
            "ppg_recent": [14.0, 0.0],
            "xfp_recent": [16.0, 0.0],
            "espn_proj_avg": [9.0, 7.5],
            "injury_status": ["ACTIVE", "ACTIVE"],
        }
    )
    out = add_value(df)
    # 0.6 * (0.6*16 + 0.4*14) + 0.4 * (0.6*12 + 0.4*10) = 0.6*15.2 + 0.4*11.2 = 13.6
    assert out["value"][0] == pytest.approx(13.6)
    assert out["value"][1] == pytest.approx(7.5)  # K / D/ST / unmapped -> ESPN projection


# ----------------------------------------------------------------------------- waiver
def test_waiver_compares_against_weakest_same_position():
    w = waiver_targets(league(), team_id=1, slots=SLOTS)
    row = w.row(0, named=True)
    assert w.height == 1 and row["player_name"] == "P21"  # WR 7 > my weakest WR 3
    assert row["upgrade"] == pytest.approx(4.0) and row["same_position"]
    # WR 7 also starts over WR 6: +1 point per week in the optimal lineup
    assert row["lineup_gain"] == pytest.approx(1.0)


def test_waiver_depth_only_pickup_has_no_lineup_gain():
    w = waiver_targets(league([p(25, "RB", 13, None, "free_agent")]), team_id=1, slots=SLOTS)
    row = w.filter(pl.col("player_name") == "P25").row(0, named=True)
    # RB 13 replaces bench RB 12 but stays behind RB 14 in the FLEX: depth only
    assert row["upgrade"] == pytest.approx(1.0) and row["lineup_gain"] == pytest.approx(0.0)


def test_waiver_lineup_gain_when_pickup_starts():
    w = waiver_targets(league([p(23, "WR", 10, None, "free_agent")]), team_id=1, slots=SLOTS)
    row = w.filter(pl.col("player_name") == "P23").row(0, named=True)
    # WR 10 replaces WR 3 and starts over WR 6: +4 per week
    assert row["lineup_gain"] == pytest.approx(4.0)
    assert w["player_name"][0] == "P23"  # lineup impact ranks first


def test_waiver_without_player_at_position_replaces_weakest_bench():
    w = waiver_targets(league([p(24, "K", 8, None, "free_agent")]), team_id=1, slots=SLOTS)
    row = w.filter(pl.col("player_name") == "P24").row(0, named=True)
    assert row["replaces"] == "P9" and not row["same_position"]  # weakest bench player overall
    assert row["upgrade"] == pytest.approx(5.0)  # not "8 vs nothing"
    assert row["sig_fantasypros"] is None  # positional ranks are not comparable across positions


def test_waiver_never_releases_a_starter_of_this_week():
    # WR 3 starts this week (e.g. bye/injury elsewhere): the pickup replaces the next weakest WR
    w = waiver_targets(league(), team_id=1, slots=SLOTS, starting_this_week={9})
    row = w.filter(pl.col("player_name") == "P21").row(0, named=True)
    assert row["replaces"] == "P7" and row["upgrade"] == pytest.approx(1.0)


# ----------------------------------------------------------------------------- drops
def test_drop_candidates_only_where_free_agent_is_better():
    d = drop_candidates(league(), team_id=1, slots=SLOTS)
    # bench: RB 12 (best FA RB is 5 -> no) and WR 3 (best FA WR is 7 -> +4)
    assert d["player_name"].to_list() == ["P9"]
    assert d["gain_if_swapped"][0] == pytest.approx(4.0)


def test_player_starting_this_week_is_never_a_drop_candidate():
    d = drop_candidates(league(), team_id=1, slots=SLOTS, starting_this_week={9})
    assert d.is_empty()  # P9 would be the only candidate, but he starts this week


# ----------------------------------------------------------------------------- start/sit
def test_start_sit_flags_changes():
    box = pl.DataFrame(
        {
            "team_id": [1],
            "espn_id": [5],
            "projected_points": [30.0],
            "slot_position": ["BE"],
            "week": [12],
        }
    )
    s = start_sit(league(), box, team_id=1, slots=SLOTS, games=GAMES)
    actions = dict(zip(s["player_name"], s["action"], strict=True))
    assert actions["P5"] == "START"  # huge weekly projection -> start
    assert list(actions.values()).count("SIT") == 1
    assert set(s["game"]) == {"@ YYY"}


def test_with_game_labels_home_away_bye_and_unknown():
    df = pl.DataFrame({"nfl_team": ["XXX", "YYY", "ZZZ", None]})
    assert with_game(df, GAMES)["game"].to_list() == ["@ YYY", "vs XXX", "BYE", None]


def test_waiver_targets_show_this_weeks_game():
    w = waiver_targets(league(), team_id=1, slots=SLOTS, games=GAMES)
    assert set(w["game"]) == {"@ YYY"}


# ----------------------------------------------------------------------------- trades
def test_trade_ideas_find_win_win_swap():
    teams = pl.DataFrame({"team_id": [1, 2], "team_name": ["Me", "Them"]})
    t = trade_ideas(league(), teams, team_id=1, slots=SLOTS)
    best = t.row(0, named=True)
    assert best["give_pos"] == "RB" and best["get_pos"] == "WR"
    assert best["my_gain_ppg"] > 0 and best["their_gain_ppg"] > 0


def test_trade_ideas_empty_result_keeps_schema():
    teams = pl.DataFrame({"team_id": [1], "team_name": ["Me"]})
    players = league().filter(pl.col("fantasy_team_id").fill_null(0) != 2)
    t = trade_ideas(players, teams, team_id=1, slots=SLOTS)
    assert t.is_empty() and {"give", "get", "market_view"} <= set(t.columns)


# ----------------------------------------------------------------------------- all teams
def test_build_team_tables_covers_every_team():
    teams = pl.DataFrame(
        {"team_id": [1, 2], "team_name": ["Me", "Them"], "wins": [3, 3], "losses": [3, 3]}
    )
    box = pl.DataFrame(
        {
            "team_id": [1, 2],
            "week": [7, 7],
            "espn_id": [1, 11],
            "projected_points": [20.0, 18.0],
            "slot_position": ["QB", "QB"],
        }
    )
    schedule = pl.DataFrame({"team_id": [1, 2], "week": [7, 7], "opponent_id": [2, 1]})
    out = build_team_tables(league(), teams, box, schedule, SLOTS, week=7, games=GAMES)

    assert set(out) == {"waiver_targets", "drop_candidates", "start_sit", "matchup", "trade_ideas"}
    for name in ("start_sit", "matchup", "trade_ideas"):
        assert set(out[name]["team_id"]) == {1, 2}, name
    m = {r["team_id"]: r for r in out["matchup"].iter_rows(named=True)}
    assert m[1]["opponent"] == "Them" and m[2]["opponent"] == "Me"
    for tid in (1, 2):  # start/sit, waiver and drop advice never contradict each other
        start = out["start_sit"].filter(
            (pl.col("team_id") == tid) & (pl.col("recommended_slot") != "BE")
        )
        drops = out["drop_candidates"].filter(pl.col("team_id") == tid)["espn_id"]
        replaced = out["waiver_targets"].filter(pl.col("team_id") == tid)["replaces"]
        assert not set(start["espn_id"]) & set(drops)
        assert not set(start["player_name"]) & set(replaced)
    trades = out["trade_ideas"]
    assert (trades["my_gain_ppg"] > 0).all() and (trades["their_gain_ppg"] > 0).all()
    assert dict(trades.select("team_id", "partner").unique().iter_rows()) == {1: "Them", 2: "Me"}


def test_week_proj_falls_back_to_value_and_is_zero_when_out():
    league_df = league([p(30, "WR", 5, 1, injury="OUT")])
    s = start_sit(
        league_df,
        pl.DataFrame(schema=ESPN_SCHEMAS["espn_box_players"]),
        team_id=1,
        slots=SLOTS,
        games=GAMES,
    )
    proj = dict(zip(s["player_name"], s["week_proj"], strict=True))
    assert proj["P1"] == 18.0  # no ESPN projection -> model value
    assert proj["P30"] == 0.0  # out -> 0, never None


def test_no_waiver_suggestion_without_a_player_to_release():
    team1 = set(league().filter(pl.col("fantasy_team_id") == 1)["espn_id"])
    w = waiver_targets(league(), team_id=1, slots=SLOTS, starting_this_week=team1)
    assert w.is_empty()


def test_missing_outlook_columns_are_added_as_nulls():
    out = ensure_outlook_cols(league())
    assert set(OUTLOOK_COLS) <= set(out.columns)
    assert out["outlook_score"].null_count() == out.height
