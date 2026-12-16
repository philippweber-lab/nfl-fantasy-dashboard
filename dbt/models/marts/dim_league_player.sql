-- Every player that matters for the league (rostered or available), mapped to nflverse
with espn_players as (
    select espn_id, player_name, position, pro_team, injury_status, espn_proj_avg,
           percent_owned, team_id as fantasy_team_id, lineup_slot, 'rostered' as status
    from {{ ref('stg_espn__rosters') }}
    union all
    select espn_id, player_name, position, pro_team, injury_status, espn_proj_avg,
           percent_owned, null, null, 'free_agent'
    from {{ ref('stg_espn__free_agents') }}
)
select
    p.espn_id,
    i.gsis_id,
    i.fantasypros_id,
    i.sleeper_id,
    p.player_name,
    p.position,
    p.pro_team,
    p.injury_status,
    p.espn_proj_avg,
    p.percent_owned,
    p.status,
    p.fantasy_team_id,
    p.lineup_slot,
    t.team_name as fantasy_team_name
from espn_players p
left join {{ ref('stg_nfl__player_ids') }} i using (espn_id)
left join {{ ref('stg_espn__teams') }} t on p.fantasy_team_id = t.team_id
qualify row_number() over (partition by p.espn_id order by (p.status = 'rostered') desc) = 1
