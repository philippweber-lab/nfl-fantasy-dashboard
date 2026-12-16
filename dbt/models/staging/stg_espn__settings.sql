-- Key/value settings pivoted to one row
select
    max(case when key = 'current_week' then try_cast(value as int) end)        as current_week,
    max(case when key = 'reg_season_count' then try_cast(value as int) end)    as reg_season_count,
    max(case when key = 'playoff_team_count' then try_cast(value as int) end)  as playoff_team_count,
    -- NFL weeks per playoff round (ESPN allows 2-week playoff matchups); missing/0 = 1
    coalesce(nullif(max(case when key = 'playoff_matchup_period_length'
        then try_cast(value as int) end), 0), 1)                               as playoff_weeks_per_round,
    max(case when key = 'position_slot_counts' then value end)                 as position_slot_counts,
    max(case when key = 'league_name' then value end)                          as league_name,
    -- espn = real league, mock = demo league (no live scores)
    coalesce(max(case when key = 'source' then value end), 'espn')             as source
from {{ source('raw', 'espn_settings') }}
