-- Sleeper trending adds/drops, pivoted to one row per player
select
    sleeper_id,
    coalesce(sum("count") filter (where kind = 'add'), 0)::bigint   as sleeper_adds,
    coalesce(sum("count") filter (where kind = 'drop'), 0)::bigint  as sleeper_drops
from {{ source('raw', 'sleeper_trending') }}
where sleeper_id is not null
group by sleeper_id
