-- Data quality: rostered QB/RB/WR/TE without a gsis_id get no nflverse stats and are
-- silently undervalued. Warn if more than 3 such players exist (rookies can lag in the crosswalk).
{{ config(severity='warn', warn_if='>3') }}

select espn_id, player_name, position, fantasy_team_name
from {{ ref('dim_league_player') }}
where status = 'rostered'
  and position in ('QB', 'RB', 'WR', 'TE')
  and gsis_id is null
