-- Actual and expected fantasy points per player and week, all three scoring formats
select
    coalesce(s.gsis_id, o.gsis_id)   as gsis_id,
    coalesce(s.season, o.season)     as season,
    coalesce(s.week, o.week)         as week,
    s.player_name,
    s.position,
    s.team,
    coalesce(s.targets, 0)           as targets,
    coalesce(s.carries, 0)           as carries,
    coalesce(s.points_std, 0)        as points_std,
    coalesce(s.points_half, 0)       as points_half,
    coalesce(s.points_ppr, 0)        as points_ppr,
    o.xfp_std,
    o.xfp_half,
    o.xfp_ppr
from {{ ref('stg_nfl__player_week') }} s
full outer join {{ ref('stg_nfl__opportunity') }} o
    on s.gsis_id = o.gsis_id and s.season = o.season and s.week = o.week
