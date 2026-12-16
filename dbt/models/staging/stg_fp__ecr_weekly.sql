-- FantasyPros weekly expert consensus: one row per player (each player is on one position page).
-- ecr = mean positional rank across experts; r2p_pts = points FantasyPros associates with that
-- rank, used as the expert weekly projection. RB/WR/TE pages are PPR-based.
-- Rankings older than `fp_max_age_days` describe a past week and are dropped.
select
    nullif(fantasypros_id, 'NA')                  as fantasypros_id,
    player_name,
    upper(page_pos)                               as position,
    try_cast(nullif(ecr, 'NA') as double)         as ecr,
    nullif(pos_rank, 'NA')                        as pos_rank,
    try_cast(nullif(r2p_pts, 'NA') as double)     as fp_proj,
    try_cast(scrape_date as date)                 as scrape_date
from {{ source('raw', 'fp_ecr_weekly') }}
where upper(page_pos) in ('QB', 'RB', 'WR', 'TE', 'K', 'DST')
  and nullif(fantasypros_id, 'NA') is not null
  and try_cast(scrape_date as date) >= current_date - {{ var('fp_max_age_days') }}
