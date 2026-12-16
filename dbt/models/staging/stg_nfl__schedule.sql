-- One row per NFL team and regular-season week it plays (byes have no row);
-- played = the game has a final score
with games as (
    select season::int as season, week::int as week, home_team, away_team, gameday,
        result is not null as played
    from {{ source('raw', 'nfl_schedules') }}
    where game_type = 'REG'
)
select season, week, home_team as team, away_team as opponent, true as is_home, gameday, played
from games
union all
select season, week, away_team, home_team, false, gameday, played from games
