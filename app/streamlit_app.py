"""Fantasy Command Center - reads the gold Parquet exports (data/gold).

One exception: the live section (live.py) asks ESPN directly, because live points change by
the minute while the pipeline runs once a day.

Every team-specific gold table is precomputed for ALL teams of the league (column team_id),
so the team selector just filters: my own team, or any opponent as a scouting report.
"""

import os
from datetime import datetime
from pathlib import Path

import components as ui
import live
import plotly.graph_objects as go
import polars as pl
import streamlit as st

GOLD = Path(__file__).resolve().parents[1] / "data" / "gold"

# Diverging scale for the strength heatmap: red = need, neutral midpoint, blue = surplus
DIVERGING = [[0.0, "#C8102E"], [0.5, "#F0EFEC"], [1.0, "#1F5FBF"]]

# Detail tables: column whitelist in display order -> readable header
LABELS = {
    "player_name": "Player",
    "position": "Pos",
    "pro_team": "NFL team",
    "game": "Game",
    "fantasy_team_name": "Fantasy team",
    "status": "Status",
    "current_slot": "Slot now",
    "recommended_slot": "Best slot",
    "action": "Action",
    "week_proj": "Week proj",
    "value": "Value (pts/g)",
    "outlook_score": "Long-term score",
    "trajectory": "Trend vs last 3 wks",
    "ros_ppg": "ROS pts/g",
    "ros_points": "ROS pts",
    "ros_gain": "ROS gain (pts)",
    "replaces_ros_points": "Drop ROS pts",
    "upgrade": "Upgrade (pts/g)",
    "lineup_gain": "Lineup gain (pts/wk)",
    "replaces": "Drop",
    "replaces_value": "Drop value (pts/g)",
    "best_fa": "Best free agent",
    "best_fa_value": "FA value (pts/g)",
    "gain_if_swapped": "Gain (pts/g)",
    "confidence": "Confidence",
    "sources_agree": "Signals agree",
    "sources_total": "Signals",
    "partner": "Partner",
    "give": "You give",
    "give_value": "Give (pts/g)",
    "get": "You get",
    "get_value": "Get (pts/g)",
    "my_gain_ppg": "Your lineup (pts/wk)",
    "their_gain_ppg": "Their lineup (pts/wk)",
    "my_playoff_pct_before": "Playoff % now",
    "my_playoff_pct_after": "Playoff % after",
    "playoff_pct_delta": "Δ playoff %",
    "give_outlook": "Give long-term",
    "get_outlook": "Get long-term",
    "give_trajectory": "Give trend",
    "get_trajectory": "Get trend",
    "market_view": "Market (FantasyCalc)",
    "ppg": "Pts/g season",
    "ppg_recent": "Pts/g last 3",
    "xfp_recent": "xFP/g last 3",
    "trend": "Trend (pts/g)",
    "opportunity_trend": "Usage trend (xFP)",
    "luck": "Luck (pts − xFP)",
    "targets_recent": "Targets last 3",
    "carries_recent": "Carries last 3",
    "injury_status": "Injury",
    "percent_owned": "% rostered",
    "fp_proj": "FP proj",
    "fp_pos_rank": "FP rank",
    "experts_agree": "FP agrees",
    "sleeper_adds": "Sleeper adds/24h",
    "sleeper_drops": "Sleeper drops/24h",
    "fc_value": "FantasyCalc value",
}

st.set_page_config(page_title="Fantasy Command Center", page_icon="🏈", layout="wide")


@st.cache_data(ttl=3600)
def load(name: str) -> pl.DataFrame:
    path = GOLD / f"{name}.parquet"
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


def first_row(df: pl.DataFrame) -> dict | None:
    return df.row(0, named=True) if df.height else None


def table(df: pl.DataFrame) -> None:
    cols = [c for c in LABELS if c in df.columns]
    out = (
        df.select(cols)
        .with_columns(pl.col(pl.Float64).round(1))
        .rename({c: LABELS[c] for c in cols})
    )
    st.dataframe(out, hide_index=True, width="stretch")


st.html(ui.STYLES)

meta = first_row(load("meta"))
if meta is None:
    st.error("No data yet. Run the pipeline first (see README).")
    st.stop()

odds = load("playoff_odds")
standings = load("standings")
my_team_id = int(meta["my_team_id"])
week = int(meta["current_week"])
spots = int(meta.get("playoff_spots") or 4)
ros_weeks = (
    f"weeks {week + 1}–{meta['ros_last_week']}" if meta.get("ros_last_week") else "rest of season"
)

# ----------------------------------------------------------------------------- team selector
team_names = dict(standings.sort("team_name").select("team_id", "team_name").iter_rows())
team_ids = [my_team_id] + [t for t in team_names if t != my_team_id]
try:  # ?team=<id> makes a scouting view bookmarkable and shareable
    requested = int(st.query_params.get("team", my_team_id))
except ValueError:
    requested = my_team_id
if requested not in team_names:
    requested = my_team_id


def team_label(tid: int) -> str:
    return f"{team_names[tid]}  (my team)" if tid == my_team_id else team_names[tid]


# live scores need the real ESPN league (the demo league has no live games)
has_live = meta.get("source") == "espn" and meta.get("league_id") is not None
st.html(ui.nav(meta, ui.ago(meta["updated_at"]), live=has_live))
with st.container(key="teambar"):
    c_sel, c_hint = st.columns([1, 2])
    with c_sel:
        team_id = st.selectbox(
            "View team",
            team_ids,
            index=team_ids.index(requested),
            format_func=team_label,
            key="team",
        )
    with c_hint:
        if team_id != my_team_id:
            st.html(
                '<div class="fcc-teamhint">Scouting view: every recommendation below is from '
                f"{ui.esc(team_names[team_id])}'s perspective.</div>"
            )
if team_id == my_team_id:
    st.query_params.pop("team", None)
else:
    st.query_params["team"] = str(team_id)

is_mine = team_id == my_team_id
team_name = team_names[team_id]


def for_team(name: str) -> pl.DataFrame:
    df = load(name)
    return df.filter(pl.col("team_id") == team_id) if "team_id" in df.columns else df


matchup = first_row(for_team("matchup"))
start_sit = for_team("start_sit")
waivers = for_team("waiver_targets")
drops = for_team("drop_candidates")
trades = for_team("trade_ideas")
outlook = for_team("schedule_outlook")
record = first_row(odds.filter(pl.col("team_id") == team_id)) if odds.height else None
row = first_row(standings.filter(pl.col("team_id") == team_id))

# ----------------------------------------------------------------------------- header
team_sub = ""
if row:
    wl = f"{row['wins']}–{row['losses']}" + (f"–{row['ties']}" if row["ties"] else "")
    team_sub = (
        f"{wl} · {ui.ordinal(row['standing'])} of {len(team_names)} · "
        f"{row['points_for']:.0f} points for"
    )

kpis = []
if record:
    cut = "in a playoff spot" if record["standing"] <= spots else f"top {spots} make it"
    season_over = odds["games_left"].sum() == 0
    if season_over:  # seeds are final: no odds left to show
        made_it = record["playoff_pct"] > 0
        playoffs_kpi = (
            "Playoffs",
            f"Seed {record['standing']}" if made_it else "Out",
            "regular season is over" if made_it else f"finished {ui.ordinal(record['standing'])}",
            "",
            "bracket",
        )
    else:
        playoffs_kpi = (
            "Playoff odds",
            ui.pct_label(record["playoff_pct"], 0),
            f"{ui.ordinal(record['standing'])} place, {cut} · {record['games_left']} games left"
            f" · ~{record['proj_wins']:.1f} wins",
            "",
            "playoffs",
        )
    kpis += [
        playoffs_kpi,
        (
            "Title chance",
            ui.pct_label(record["champion_pct"], 0),
            f"reaches the final in {ui.pct_label(record['final_pct'], 0)}",
            "",
            "bracket",
        ),
    ]
gain = matchup["my_proj_optimized"] - matchup["my_proj_current"] if matchup else None
if matchup:
    n = len(ui.lineup_changes(start_sit))
    kpis.append(
        (
            "Lineup gain",
            f"{gain:+.1f} pts" if n else "Optimal",
            f"{n} change{'s' if n != 1 else ''} this week" if n else "no changes needed",
            "good" if n else "",
            "lineup",
        )
    )
if waivers.height:
    w = waivers.row(0, named=True)
    if w["lineup_gain"] > 0:
        value, cls = f"{w['lineup_gain']:+.1f} pts/wk", "good"
    elif w.get("ros_gain") is not None:
        value, cls = f"{w['ros_gain']:+.0f} ROS pts", ""
    else:
        value, cls = f"{w['upgrade']:+.1f} pts/g", ""
    kpis.append(
        (
            "Best waiver move",
            value,
            f"Add {w['player_name']}, drop {w['replaces']} · "
            f"{ui.horizon(w.get('outlook_score')).lower()}",
            cls,
            "waiver",
        )
    )

st.html(ui.hero(team_name, is_mine, team_sub, matchup, kpis, team_names[my_team_id]))


# ----------------------------------------------------------------------------- live
@st.cache_data(ttl=60, show_spinner=False)
def live_scores(league_id: int, season: int):
    """The only call to ESPN from the dashboard; shared by all viewers for 60 seconds."""
    return live.fetch_espn(
        league_id, season, os.environ.get("ESPN_S2") or None, os.environ.get("ESPN_SWID") or None
    )


@st.fragment(run_every=60)
def live_section() -> None:
    """Reruns on its own every minute, without reloading the rest of the page."""
    now = datetime.now()  # same clock as espn_api's kickoff times
    try:
        week, players = live_scores(int(meta["league_id"]), int(meta["season"]))
    except Exception:  # ESPN down or changed: the rest of the dashboard keeps working
        st.html(ui.live_card(None, None, now, "Live scores are unavailable right now."))
        return
    sigma = (matchup or {}).get("sigma") or live.FALLBACK_SIGMA
    st.html(ui.live_card(live.matchup(players, team_id, sigma, now), week, now))


if has_live:
    live_section()

# ----------------------------------------------------------------------------- team analysis
left, right = st.columns([1.6, 1], gap="large")
with left:
    st.html(ui.lineup(start_sit, week, gain))
    with st.expander("Lineup details"):
        table(start_sit)
with right:
    roster = {
        r["player_name"]: r
        for r in start_sit.select("player_name", "position", "pro_team", "game").to_dicts()
    }
    st.html(ui.waiver_moves(waivers, roster, ros_weeks))
    with st.expander(f"All {waivers.height} waiver targets"):
        conf = st.segmented_control(
            "Confidence",
            ["high", "medium", "low", "unconfirmed"],
            selection_mode="multi",
            default=["high", "medium"],
            key="conf",
        )
        table(waivers.filter(pl.col("confidence").is_in(conf or [])))
    with st.expander(f"All {drops.height} drop candidates"):
        table(drops)

# ----------------------------------------------------------------------------- trades & race
st.html(ui.trade_cards(trades, ros_weeks))
with st.expander(f"All {trades.height} trade ideas"):
    table(trades)

if odds.height:
    st.html(
        ui.standings_table(
            odds, team_id, spots, my_team_id, ui.schedule_strip(outlook, week, team_name)
        )
    )
    st.html(
        ui.playoff_card(
            load("playoff_bracket"),
            odds,
            load("playoff_rounds"),
            team_id,
            int(meta.get("reg_season_weeks") or 0),
        )
    )

# ----------------------------------------------------------------------------- league
strength = load("team_strength")
if strength.height:
    with st.container(key="strengthcard"):
        st.html(
            ui.card(
                "League · positional strength",
                "Starter points per week vs. league median · blue = surplus, red = need · "
                "good trade partners have the opposite colors",
                "",
                "league",
            )
        )
        pivot = strength.pivot(on="position", index="team_name", values="vs_median").sort(
            "team_name"
        )
        cols = [c for c in ("QB", "RB", "WR", "TE") if c in pivot.columns]
        z = pivot.select(cols).to_numpy()
        lim = float(abs(z).max()) or 1.0
        names = pivot["team_name"].to_list()
        ticks = [f"<b>▶ {n}</b>" if n == team_name else n for n in names]
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=cols,
                y=names,
                colorscale=DIVERGING,
                zmin=-lim,
                zmax=lim,
                text=z.round(1),
                texttemplate="%{text:+.1f}",
                xgap=2,
                ygap=2,
                hovertemplate="%{y} · %{x}: %{z:+.1f} pts/wk vs. median<extra></extra>",
                colorbar=dict(title="pts/wk"),
            )
        )
        fig.update_layout(
            height=36 * pivot.height + 60,
            margin=dict(l=16, r=16, t=10, b=10),
            font=dict(family="Inter, sans-serif"),
            paper_bgcolor="#fff",
            plot_bgcolor="#fff",
        )
        fig.update_yaxes(autorange="reversed", tickvals=names, ticktext=ticks)
        st.plotly_chart(fig, width="stretch", theme="streamlit")
with st.expander("All player values (model + sources)"):
    table(load("player_values"))

backtest, traj_check, coefs = (
    load("outlook_backtest"),
    load("outlook_trajectory_check"),
    load("outlook_model"),
)
with st.expander("How the long-term score works (backtest)"):
    st.markdown(
        "Rest-of-season points per game are predicted from expected points (xFP) and actual "
        "points, last 3 weeks and season to date, with one least-squares model per position. "
        f"Test: fitted on last season only, scored on {meta['season']} (out of sample). Error = "
        "mean absolute difference to the points actually scored in the next 4 weeks; lower is "
        "better. The live model is then fitted on all completed weeks."
    )
    if backtest.height:
        st.dataframe(
            backtest.rename(
                {
                    "position": "Position",
                    "n": "Test cases",
                    "mae_recent": "Error: last 3 weeks",
                    "mae_value": "Error: weekly value",
                    "mae_fit": "Error: long-term model",
                }
            ),
            hide_index=True,
        )
    if traj_check.height:
        st.caption(
            "Trend labels vs. what happened: median of next-4-weeks points / last-3-weeks points"
        )
        st.dataframe(
            traj_check.rename(
                {
                    "trajectory": "Trend",
                    "n": "Cases",
                    "predicted_ratio": "Predicted",
                    "actual_ratio": "Actual",
                }
            ),
            hide_index=True,
        )
    if coefs.height:
        st.caption("Model coefficients (pts/g per input pt/g)")
        st.dataframe(coefs.pivot(on="coef", index="position", values="value"), hide_index=True)

st.html(ui.footer(meta))
