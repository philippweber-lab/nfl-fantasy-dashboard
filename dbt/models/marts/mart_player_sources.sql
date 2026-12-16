-- Second opinions per league player: FantasyPros expert consensus, Sleeper market activity,
-- FantasyCalc trade value. One row per espn_id; null where a source has no entry.
select
    p.espn_id,
    e.ecr                                                          as fp_ecr,
    e.pos_rank                                                     as fp_pos_rank,
    e.fp_proj,
    coalesce(t.sleeper_adds, 0)                                    as sleeper_adds,
    coalesce(t.sleeper_drops, 0)                                   as sleeper_drops,
    f.fc_value
from {{ ref('dim_league_player') }} p
left join {{ ref('stg_fp__ecr_weekly') }} e on p.fantasypros_id = e.fantasypros_id
left join {{ ref('stg_sleeper__trending') }} t on p.sleeper_id = t.sleeper_id
left join {{ ref('stg_fantasycalc__values') }} f on p.espn_id = f.espn_id
