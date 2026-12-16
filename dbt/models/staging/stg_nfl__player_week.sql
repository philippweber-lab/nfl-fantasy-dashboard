-- One row per player and regular-season week
select
    player_id                                    as gsis_id,
    player_display_name                          as player_name,
    position,
    team,
    season::int                                  as season,
    week::int                                    as week,
    coalesce(targets, 0)                         as targets,
    coalesce(carries, 0)                         as carries,
    fantasy_points                               as points_std,
    (fantasy_points + fantasy_points_ppr) / 2.0  as points_half,
    fantasy_points_ppr                           as points_ppr
from {{ source('raw', 'nfl_player_stats') }}
where player_id is not null
  and season_type = 'REG'
