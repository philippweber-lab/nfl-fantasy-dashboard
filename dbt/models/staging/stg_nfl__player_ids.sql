-- ESPN id <-> nflverse gsis_id (+ FantasyPros and Sleeper ids). Source encodes missing values as 'NA'.
with ids as (
    select
        nullif(cast(gsis_id as varchar), 'NA')                                  as gsis_id,
        try_cast(nullif(cast(espn_id as varchar), 'NA') as bigint)              as espn_id,
        nullif(cast(fantasypros_id as varchar), 'NA')                           as fantasypros_id,
        nullif(cast(sleeper_id as varchar), 'NA')                               as sleeper_id,
        name                                                                    as player_name,
        position,
        try_cast(db_season as int)                                              as db_season
    from {{ source('raw', 'nfl_ff_playerids') }}
)
select gsis_id, espn_id, fantasypros_id, sleeper_id, player_name, position
from ids
where espn_id is not null
qualify row_number() over (
    partition by espn_id
    order by (gsis_id is not null) desc, db_season desc nulls last, gsis_id  -- last key: same pick every run
) = 1
