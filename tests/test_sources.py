import polars as pl
import pytest

from pipelines.consensus import beats, market_view, summarize, trend_vote
from pipelines.extract_sources import parse_fantasycalc, parse_sleeper_trending
from pipelines.recommend import drop_candidates, start_sit, trade_ideas, waiver_targets
from tests.fixtures import GAMES, SLOTS, league

# ----------------------------------------------------------------------------- parsers
FANTASYCALC_SAMPLE = [  # shape of api.fantasycalc.com/values/current (trimmed)
    {
        "player": {
            "id": 9821,
            "name": "Player A",
            "mflId": "16162",
            "sleeperId": "9221",
            "position": "RB",
            "maybeTeam": "DET",
            "espnId": "4429795",
        },
        "value": 10820,
        "overallRank": 1,
        "positionRank": 1,
        "trend30Day": -10,
        "redraftValue": 10707,
        "maybeTier": 1,
        "maybeRosterPercent": 0.9989,
        "maybeTradeFrequency": 0.011,
    },
    {"player": {"id": 1, "name": "No ESPN id", "position": "WR"}, "value": 5},
]


def test_parse_fantasycalc_flattens_player_object():
    df = parse_fantasycalc(FANTASYCALC_SAMPLE)
    assert df.to_dicts() == [
        {"espn_id": "4429795", "player_name": "Player A", "position": "RB", "value": 10820},
        {"espn_id": None, "player_name": "No ESPN id", "position": "WR", "value": 5},
    ]


def test_parse_sleeper_trending():
    df = parse_sleeper_trending([{"count": 229743, "player_id": "12540"}], "add")
    assert df.to_dicts() == [{"sleeper_id": "12540", "count": 229743, "kind": "add"}]


def test_parsers_return_schema_on_empty_payload():
    assert parse_fantasycalc([]).columns == ["espn_id", "player_name", "position", "value"]
    assert parse_sleeper_trending([], "drop").columns == ["sleeper_id", "count", "kind"]


# ----------------------------------------------------------------------------- consensus
def test_beats_treats_unranked_as_worst_but_both_missing_as_unknown():
    df = pl.DataFrame({"a": [10.0, None, None, 30.0], "b": [20.0, 20.0, None, None]})
    out = df.select(beats(pl.col("a"), pl.col("b"), higher_is_better=False, worst=999))
    assert out.to_series().to_list() == [True, False, None, True]


def test_summarize_confidence_levels():
    df = pl.DataFrame(
        {
            "s1": [True, True, False, None, True],
            "s2": [True, False, False, None, None],
            "s3": [True, True, False, None, None],
        }
    )
    out = summarize(df, ["s1", "s2", "s3"])
    assert out["confidence"].to_list() == ["high", "high", "low", "unconfirmed", "medium"]
    assert out["sources_agree"].to_list() == [4, 3, 1, 1, 2]
    assert out["sources_total"].to_list() == [4, 4, 4, 1, 2]


def test_market_view_labels():
    df = pl.DataFrame({"give": [1000, 1000, 1000, None], "get": [1100, 1500, 600, 900]})
    delta, label = market_view(pl.col("give"), pl.col("get"))
    out = df.select(delta.alias("d"), label.alias("l"))
    assert out["l"].to_list() == ["fair", "favors you", "favors them", None]
    assert out["d"][1] == pytest.approx(0.333)


# ----------------------------------------------------------------------------- integration
def with_sources(df: pl.DataFrame) -> pl.DataFrame:
    """FA WR 21 is ranked by experts, trending on Sleeper and valued above my WR 9."""
    ecr = {21: 30.0, 9: 70.0, 7: 55.0}
    adds = {21: 5000}
    fc = {21: 2500, 9: 800, 3: 7000, 14: 7100}
    return df.with_columns(
        fp_ecr=pl.col("espn_id").replace_strict(ecr, default=None, return_dtype=pl.Float64),
        fp_proj=pl.lit(None, dtype=pl.Float64),
        sleeper_adds=pl.col("espn_id").replace_strict(adds, default=0, return_dtype=pl.Int64),
        sleeper_drops=pl.lit(0, dtype=pl.Int64),
        fc_value=pl.col("espn_id").replace_strict(fc, default=None, return_dtype=pl.Int64),
    )


def test_waiver_target_fully_confirmed():
    w = waiver_targets(with_sources(league()), team_id=1, slots=SLOTS)
    row = w.row(0, named=True)
    assert row["player_name"] == "P21"
    assert (row["sig_fantasypros"], row["sig_sleeper"], row["sig_fantasycalc"]) == (True,) * 3
    assert row["confidence"] == "high" and row["sources_agree"] == 4


def test_without_sources_everything_is_unconfirmed():
    w = waiver_targets(league(), team_id=1, slots=SLOTS)
    assert w["confidence"].to_list() == ["unconfirmed"]
    assert w["sources_total"].to_list() == [1]


def test_sleeper_votes_only_for_trending_players():
    df = pl.DataFrame({"adds": [5000, 0, 200, 1500, 0], "drops": [100, 0, 50, 3000, 2000]})
    out = df.select(trend_vote(pl.col("adds"), pl.col("drops"))).to_series().to_list()
    # heavy adds = agree, nothing / too little = no vote, heavier drops = disagree
    assert out == [True, None, None, False, False]


def test_not_trending_free_agent_gets_no_sleeper_vote():
    players = with_sources(league()).with_columns(sleeper_adds=pl.lit(0, dtype=pl.Int64))
    assert waiver_targets(players, team_id=1, slots=SLOTS)["sig_sleeper"].to_list() == [None]


def test_drop_candidate_confirmed_by_sources():
    d = drop_candidates(with_sources(league()), team_id=1, slots=SLOTS)
    p9 = d.filter(pl.col("player_name") == "P9").row(0, named=True)
    assert p9["confidence"] == "high"


def test_start_sit_expert_check_is_unknown_without_fantasypros():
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
    assert s["experts_agree"].null_count() == s.height


def test_trade_market_view_present():
    teams = pl.DataFrame({"team_id": [1, 2], "team_name": ["Me", "Them"]})
    t = trade_ideas(with_sources(league()), teams, team_id=1, slots=SLOTS)
    assert "market_view" in t.columns
    swap = t.filter((pl.col("give") == "P3") & (pl.col("get") == "P14"))
    assert swap["market_view"].to_list() == ["fair"]  # 7000 vs 7100 market value
    assert t.filter(pl.col("give") == "P4")["market_view"].null_count() > 0  # no FC data


def test_fantasypros_has_no_vote_when_a_player_is_unranked_because_of_a_bye():
    # my WR 9 is unranked this week; the FA WR 21 is ranked 30th
    df = with_sources(league()).with_columns(
        fp_ecr=pl.when(pl.col("espn_id") == 9).then(None).otherwise(pl.col("fp_ecr"))
    )
    playing = waiver_targets(df, team_id=1, slots=SLOTS, games=GAMES)
    vote = lambda w: w.filter(pl.col("player_name") == "P21")["sig_fantasypros"][0]  # noqa: E731
    assert vote(playing) is True  # unranked while playing = ranked below the FA
    on_bye = df.with_columns(
        nfl_team=pl.when(pl.col("espn_id") == 9).then(pl.lit("ZZZ")).otherwise("nfl_team")
    )
    assert vote(waiver_targets(on_bye, team_id=1, slots=SLOTS, games=GAMES)) is None
