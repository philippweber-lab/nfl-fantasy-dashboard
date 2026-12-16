-- Expected fantasy points (ffopportunity is PPR-based; std/half derived via expected receptions)
select
    player_id                                                         as gsis_id,
    season::int                                                       as season,
    week::int                                                         as week,
    total_fantasy_points_exp                                          as xfp_ppr,
    total_fantasy_points_exp - 0.5 * coalesce(receptions_exp, 0)      as xfp_half,
    total_fantasy_points_exp - coalesce(receptions_exp, 0)            as xfp_std
from {{ source('raw', 'nfl_ff_opportunity') }}
where player_id is not null
qualify row_number() over (partition by player_id, season, week order by total_fantasy_points_exp desc) = 1
