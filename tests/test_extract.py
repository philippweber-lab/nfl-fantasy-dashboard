import polars as pl

from pipelines.extract_load import ESPN_SCHEMAS, conform


def test_empty_espn_response_still_has_all_columns():
    for name, schema in ESPN_SCHEMAS.items():
        df = conform(name, [])
        assert df.schema == pl.Schema(schema), name


def test_conform_drops_extra_columns_and_casts():
    raw = pl.DataFrame(
        {
            "team_id": [1],
            "week": [12],
            "espn_id": ["4429795"],
            "slot_position": ["RB"],
            "projected_points": [14],
            "player_name": ["not in contract"],
        }
    )
    df = conform("espn_box_players", raw)
    assert df.columns == list(ESPN_SCHEMAS["espn_box_players"])
    assert df["espn_id"].dtype == pl.Int64 and df["projected_points"].dtype == pl.Float64


def test_skipped_sources_still_create_every_table_dbt_reads():
    from pipelines.extract_sources import empty_sources

    tables = empty_sources()
    assert set(tables) == {"fp_ecr_weekly", "sleeper_trending", "fantasycalc_values"}
    assert all(df.is_empty() and df.width > 0 for df in tables.values())


def test_conform_turns_espn_api_empty_lists_into_nulls():
    # espn_api's json_parsing returns [] when ESPN leaves a field out (seen for free agents)
    row = {
        "espn_id": 1,
        "player_name": "A",
        "position": "WR",
        "pro_team": "KC",
        "injury_status": [],
        "projected_avg_points": 7.5,
        "percent_owned": {},
    }
    df = conform("espn_free_agents", [row])
    assert df["injury_status"][0] is None and df["percent_owned"][0] is None
    assert df["projected_avg_points"][0] == 7.5
