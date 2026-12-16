-- Season and recent-form metrics per league player in the configured scoring format.
-- "Recent" = the last `form_window` NFL weeks. Per-game values are divided by the number of
-- games the player's NFL team played in that window: a bye week is neutral, while a missed
-- game (injury, benching) counts as zero.
{% set s = var('scoring') %}
{% set n = var('form_window') %}

with season_weeks as (
    select *
    from {{ ref('fct_player_week') }}
    where season = (select max(season) from {{ ref('fct_player_week') }})
),

calendar as (
    select max(week) as last_week from season_weeks
),

team_games_recent as (
    select w.team, count(distinct w.week) as team_games_recent
    from season_weeks w cross join calendar c
    where w.team is not null and w.week > c.last_week - {{ n }}
    group by w.team
),

agg as (
    select
        w.gsis_id,
        arg_max(w.team, w.week)                                              as nfl_team,
        count(*)                                                             as games,
        avg(w.points_{{ s }})                                                as ppg,
        avg(w.xfp_{{ s }})                                                   as xfp_pg,
        sum(w.points_{{ s }}) filter (where w.week > c.last_week - {{ n }})  as pts_recent_sum,
        sum(w.xfp_{{ s }})    filter (where w.week > c.last_week - {{ n }})  as xfp_recent_sum,
        (sum(w.targets) filter (where w.week > c.last_week - {{ n }}))::int as targets_recent,
        (sum(w.carries) filter (where w.week > c.last_week - {{ n }}))::int as carries_recent,
        max(c.last_week)                                                     as last_nfl_week
    from season_weeks w
    cross join calendar c
    group by w.gsis_id
),

agg_per_game as (
    select
        a.*,
        coalesce(a.pts_recent_sum, 0) / nullif(coalesce(t.team_games_recent, {{ n }}), 0) as ppg_recent,
        coalesce(a.xfp_recent_sum, 0) / nullif(coalesce(t.team_games_recent, {{ n }}), 0) as xfp_recent
    from agg a
    left join team_games_recent t on a.nfl_team = t.team
)

select
    p.*,
    a.nfl_team,
    coalesce(a.games, 0)             as games,
    a.ppg,
    a.xfp_pg,
    coalesce(a.ppg_recent, 0)        as ppg_recent,
    coalesce(a.xfp_recent, 0)        as xfp_recent,
    coalesce(a.targets_recent, 0)    as targets_recent,
    coalesce(a.carries_recent, 0)    as carries_recent,
    a.last_nfl_week,
    '{{ s }}'                        as scoring
from {{ ref('dim_league_player') }} p
left join agg_per_game a using (gsis_id)
