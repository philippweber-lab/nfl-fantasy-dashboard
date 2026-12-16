select
    team_id::int            as team_id,
    team_abbrev,
    team_name,
    wins::int               as wins,
    losses::int             as losses,
    coalesce(ties, 0)::int  as ties,
    points_for::double      as points_for,
    points_against::double  as points_against,
    standing::int           as standing
from {{ source('raw', 'espn_teams') }}
