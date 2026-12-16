-- FantasyCalc redraft trade values (market value derived from real trades)
select
    try_cast(espn_id as bigint)     as espn_id,
    player_name,
    position,
    value::int                      as fc_value
from {{ source('raw', 'fantasycalc_values') }}
where try_cast(espn_id as bigint) is not null
qualify row_number() over (partition by try_cast(espn_id as bigint) order by value desc) = 1
