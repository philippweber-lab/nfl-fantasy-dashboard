-- ESPN weekly projection per rostered player in the current matchup week
select
    team_id::int               as team_id,
    week::int                  as week,
    espn_id::bigint            as espn_id,
    slot_position,
    projected_points::double   as projected_points
from {{ source('raw', 'espn_box_players') }}
