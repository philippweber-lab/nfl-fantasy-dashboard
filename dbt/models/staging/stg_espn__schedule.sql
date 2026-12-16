select
    team_id::int      as team_id,
    week::int         as week,
    opponent_id::int  as opponent_id,
    score::double     as score,
    outcome
from {{ source('raw', 'espn_schedule') }}
