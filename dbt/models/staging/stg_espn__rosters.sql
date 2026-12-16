select
    team_id::int                             as team_id,
    espn_id::bigint                          as espn_id,
    player_name,
    position,
    pro_team,
    lineup_slot,
    upper(coalesce(injury_status, 'ACTIVE')) as injury_status,
    projected_avg_points::double             as espn_proj_avg,
    percent_owned::double                    as percent_owned
from {{ source('raw', 'espn_rosters') }}
