select
    espn_id::bigint                          as espn_id,
    player_name,
    position,
    pro_team,
    upper(coalesce(injury_status, 'ACTIVE')) as injury_status,
    projected_avg_points::double             as espn_proj_avg,
    percent_owned::double                    as percent_owned
from {{ source('raw', 'espn_free_agents') }}
