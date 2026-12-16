"""HTML building blocks for the dashboard (rendered with st.html, styled by styles.css).

All text that comes from data goes through `esc()`. Player pictures are initials avatars;
swap `avatar()` for real headshots once image rights for public deployment are clarified.
Units shown to the user: "pts/g" = model value per game, "pts/wk" = change of the optimal
weekly lineup, "proj" = ESPN projection for this week.
"""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

STYLES = "<style>" + (Path(__file__).with_name("styles.css")).read_text() + "</style>"

# Streamlit sanitizes inline SVG in st.html, so the logo is pure CSS
FOOTBALL_ICON = '<span class="fcc-ball" aria-hidden="true"></span>'
HEALTHY = (None, "", "ACTIVE", "NORMAL")

TIP_PROJ = "ESPN's projected fantasy points for this week (model value if ESPN has none, 0 if out)"
TIP_FP = "FantasyPros expert consensus: projected points and positional rank for this week"
TIP_VALUE = (
    "Model value in fantasy points per game: expected points from usage (xFP) blended with "
    "actual points, recent weeks weighted higher. Bye weeks don't count."
)


# ----------------------------------------------------------------------------- primitives
def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def num(value, fmt: str = "{:.1f}", none: str = "–") -> str:
    if value is None:
        return none
    try:
        return fmt.format(value)
    except (TypeError, ValueError):
        return none


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def ago(updated_at: str, now: datetime | None = None) -> str:
    """'2026-11-22 11:57' (UTC) -> 'updated 3 h ago'."""
    try:
        then = datetime.strptime(updated_at, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return f"updated {updated_at}"
    minutes = int(((now or datetime.now(UTC)) - then).total_seconds() // 60)
    if minutes < 60:
        return f"updated {max(minutes, 0)} min ago"
    if minutes < 48 * 60:
        return f"updated {minutes // 60} h ago"
    return f"updated {minutes // 1440} days ago"


def pct_label(pct: float, decimals: int = 1) -> str:
    """Never show a rounded 0 % / 100 % for an outcome the simulation still sees as possible."""
    step = 0.5 * 10**-decimals
    if pct < step:
        return f"<{2 * step:g} %"
    if pct > 100 - step:
        return f">{100 - 2 * step:g} %"
    return f"{pct:.{decimals}f} %"


def initials(name: str | None) -> str:
    if not name:
        return "?"
    name = re.sub(r"\s+(Jr\.?|Sr\.?|II|III|IV)$", "", name.strip())
    parts = [p for p in re.split(r"[\s\-]+", name) if p]
    return "".join(p[0] for p in parts[:2]).upper()


def avatar(name: str | None, size: str = "md", style: str = "") -> str:
    st = f' style="{style}"' if style else ""
    return f'<div class="fcc-av {size}"{st} aria-hidden="true">{esc(initials(name))}</div>'


def pos_chip(pos: str | None) -> str:
    cls = pos if pos in ("QB", "RB", "WR", "TE") else "other"
    return f'<span class="fcc-pos {cls}">{esc(pos)}</span>'


def status_tags(game: str | None = None, injury: str | None = None) -> str:
    """Game ('vs ARI', '@ CHI') as text; BYE and injuries as red tags."""
    out = ""
    if game == "BYE":
        out += '<span class="fcc-tag">BYE</span>'
    elif game:
        out += f"<span>{esc(game)}</span>"
    if injury not in HEALTHY:
        out += f'<span class="fcc-tag">{esc(injury.replace("_", " ").title())}</span>'
    return out


def player_cell(name, pos, team, extra: str = "", size: str = "md") -> str:
    team_html = f"<span>{esc(team)}</span>" if team else ""
    return (
        f'<div class="fcc-player">{avatar(name, size)}<div class="txt">'
        f'<span class="nm" title="{esc(name)}">{esc(name)}</span>'
        f'<div class="mt">{pos_chip(pos)}{team_html}{extra}</div></div></div>'
    )


def compact(n) -> str:
    if n is None:
        return "–"
    return f"{n / 1000:.1f}k" if n >= 1000 else str(int(n))


def signal_chip(label: str, value_text: str, vote, none_text: str = "no data") -> str:
    """✓ source agrees, ✗ source disagrees, dashed = no vote (never color alone)."""
    if vote is None:
        return f'<span class="fcc-chip none">{esc(label)}: {esc(none_text)}</span>'
    mark, cls = ("✓", "agree") if vote else ("✗", "disagree")
    return f'<span class="fcc-chip {cls}">{mark} {esc(label)} {esc(value_text)}</span>'


def consensus_label(row: dict) -> str:
    conf = row.get("confidence") or "unconfirmed"
    agree, total = row.get("sources_agree"), row.get("sources_total")
    return (
        f'<span class="fcc-conf {esc(conf)}" title="Signals: our model + FantasyPros, Sleeper, '
        f"FantasyCalc (sources without a vote don't count)\">{agree} of {total} signals agree · "
        f"{esc(conf)} confidence</span>"
    )


TRAJECTORY_TEXT = {
    "rising": "role growing",
    "steady": "steady",
    "cooling": "cooling off",
    "spike": "recent spike",
}
TIP_OUTLOOK = (
    "Long-term score 0-100: projected rest-of-season points (byes included) ranked against "
    "all league players at the position. The projection is a fitted model, tested on this "
    "season with data it hadn't seen. Trend = projection vs. the last 3 weeks."
)


def horizon(score) -> str:
    """Is a player worth it for one week or for the rest of the season?"""
    if score is None:
        return "No long-term data"
    if score >= 60:
        return "Long-term"
    return "Situational" if score >= 35 else "Short-term"


def outlook_chip(score, trajectory) -> str:
    """'Long-term 73/100 · steady' - the word carries the meaning, color only supports it."""
    if score is None:
        return '<span class="fcc-out none">No long-term data</span>'
    label = horizon(score)
    cls = {"Long-term": "long", "Situational": "mid", "Short-term": "short"}[label]
    trend = f" · {TRAJECTORY_TEXT[trajectory]}" if trajectory in TRAJECTORY_TEXT else ""
    return (
        f'<span class="fcc-out {cls}" title="{esc(TIP_OUTLOOK)}">{label} {score}/100'
        f"{esc(trend)}</span>"
    )


def card(title: str, sub: str, body: str, anchor: str | None = None, right: str = "") -> str:
    aid = f' id="{anchor}"' if anchor else ""
    return (
        f'<section class="fcc-card"{aid}><div class="fcc-card-head"><div>'
        f"<h2>{esc(title)}</h2><div class='sub'>{esc(sub)}</div></div>{right}</div>{body}</section>"
    )


def head_cell(label: str, tip: str = "", cls: str = "") -> str:
    t = f' title="{esc(tip)}"' if tip else ""
    c = f' class="{cls}"' if cls else ""
    return f"<span{c}><span{t}>{esc(label)}</span></span>"


def pill(text: str, color: str) -> str:
    return f'<span class="fcc-pill" style="background:{color}">{esc(text)}</span>'


# ----------------------------------------------------------------------------- header
def nav(meta: dict, updated: str, live: bool = False) -> str:
    links = [
        *([("#live", "Live")] if live else []),
        ("#lineup", "Lineup"),
        ("#waiver", "Waiver"),
        ("#trades", "Trades"),
        ("#playoffs", "Standings"),
        ("#bracket", "Playoffs"),
        ("#league", "League"),
    ]
    items = "".join(f'<a href="{h}">{esc(t)}</a>' for h, t in links)
    return (
        f'<div class="fcc-bleed fcc-nav"><div class="fcc-wrap">'
        f'<a class="fcc-brand" href="#top">{FOOTBALL_ICON}<span>Fantasy Command Center</span></a>'
        f'<nav class="fcc-links" aria-label="Sections">{items}</nav>'
        f'<div class="fcc-navmeta"><span class="fcc-pill">{esc(meta["league_name"])} · '
        f"{esc(meta['season'])} · Week {esc(meta['current_week'])} · "
        f"{esc(str(meta['scoring']).upper())}</span>"
        f"<span>NFL stats through week {esc(meta['last_nfl_week'])} · {esc(updated)}</span>"
        "</div></div></div>"
    )


def matchup_box(m: dict, my_team_name: str, badge_bg: str) -> str:
    """This week's matchup: both lineups as set vs. both optimal, plus the win chance."""
    opp_you = " (you)" if m["opponent"] == my_team_name else ""
    win_opt, win_set = m.get("win_pct_optimized"), m.get("win_pct_as_set")
    changed = abs(m["my_proj_optimized"] - m["my_proj_current"]) >= 0.05
    if win_opt is None:
        win = ""
    else:
        detail = (
            f"if both teams start their best lineup · {num(win_set, '{:.0f}')} % with "
            "the lineups as set now"
            if changed
            else "your lineup is already optimal; assumes your opponent's is too"
        )
        win = (
            f'<div class="fcc-winbox"><div class="fcc-eyebrow">Win chance</div>'
            f'<div class="v">{num(win_opt, "{:.0f}")} %</div><div class="s">{esc(detail)}</div></div>'
        )
    badge = "color:#fff;box-shadow:none;border:0;background:"
    return (
        '<div class="fcc-matchup"><div class="fcc-mteams">'
        f'<span class="h" style="grid-column:span 2">Week {esc(m["week"])} matchup</span>'
        f'<span class="h fcc-r" title="Projected points with the lineup as currently set">As set</span>'
        f'<span class="h fcc-r" title="Projected points with the best possible lineup">Best</span>'
        f"{avatar(m['my_team'], 'md', badge + badge_bg)}"
        f'<span class="name">{esc(m["my_team"])}</span>'
        f'<span class="set">{num(m["my_proj_current"])}</span>'
        f'<span class="best">{num(m["my_proj_optimized"])}</span>'
        f"{avatar(m['opponent'], 'md', badge + '#34425E')}"
        f'<span class="name">{esc(m["opponent"])}{opp_you} '
        f'<span class="fcc-muted" style="color:#AEB9CC">{esc(m["opponent_record"])}</span></span>'
        f'<span class="set">{num(m["opponent_proj"])}</span>'
        f'<span class="best" style="color:#D5DCE8">{num(m.get("opponent_proj_optimized"))}</span>'
        f"</div>{win}</div>"
    )


def hero(
    team_name: str,
    is_mine: bool,
    team_sub: str,
    matchup: dict | None,
    kpis: list[tuple],
    my_team_name: str = "",
) -> str:
    """kpis: (label, value, sub, css class, anchor)"""
    eyebrow = "My team" if is_mine else "Scouting report"
    badge_bg = "var(--fcc-accent)" if is_mine else "#2F5FA8"
    m_html = (
        matchup_box(matchup, my_team_name, badge_bg) if matchup and matchup.get("opponent") else ""
    )
    kpi_html = "".join(
        f'<a class="fcc-kpi" href="#{a}"><span class="k">{esc(k)}</span>'
        f'<span class="v {cls}">{esc(v)}</span><span class="s">{esc(s)}</span></a>'
        for k, v, s, cls, a in kpis
    )
    return (
        f'<div class="fcc-bleed fcc-hero" id="top"><div class="fcc-wrap"><div class="fcc-hero-top">'
        f'<div class="fcc-team"><div class="fcc-team-badge" style="background:{badge_bg}" '
        f'aria-hidden="true">{esc(initials(team_name))}</div><div>'
        f'<div class="fcc-eyebrow">{eyebrow}</div><h1>{esc(team_name)}</h1>'
        f'<div class="fcc-team-sub">{esc(team_sub)}</div></div></div>{m_html}</div>'
        f'<div class="fcc-kpis">{kpi_html}</div></div></div>'
    )


# ----------------------------------------------------------------------------- lineup
def lineup_changes(start_sit: pl.DataFrame) -> list[tuple[dict, dict | None, float]]:
    """Pair every START with the SIT it replaces: same slot first, then the remaining ones
    (a chain move such as RB->FLEX). Gains add up to the total lineup gain."""
    starts = start_sit.filter(pl.col("action") == "START").to_dicts()
    sits = start_sit.filter(pl.col("action") == "SIT").to_dicts()
    pairs: list[tuple[dict, dict | None]] = []
    open_starts = []
    for s in starts:
        match = next((x for x in sits if x["current_slot"] == s["recommended_slot"]), None)
        if match:
            sits.remove(match)
            pairs.append((s, match))
        else:
            open_starts.append(s)
    for s in open_starts:
        pairs.append((s, sits.pop(0) if sits else None))
    return [(s, b, s["week_proj"] - (b["week_proj"] if b else 0.0)) for s, b in pairs]


def _why_sit(r: dict) -> str:
    if r.get("game") == "BYE":
        return " (bye)"
    if r.get("injury_status") not in HEALTHY:
        return f" ({r['injury_status'].replace('_', ' ').lower()})"
    return ""


def lineup(start_sit: pl.DataFrame, week: int, total: float | None = None) -> str:
    """total: lineup gain as shown in the matchup box (rounded team totals), so both agree."""
    changes = lineup_changes(start_sit)
    if total is None:
        total = sum(g for _, _, g in changes)
    head = (
        '<div class="fcc-grid fcc-lineup head"><span>Slot</span><span>Player</span>'
        + head_cell("Proj", TIP_PROJ, "fcc-r")
        + head_cell("FantasyPros", TIP_FP, "fcc-r fcc-hide-sm")
        + head_cell("Value", TIP_VALUE, "fcc-r fcc-hide-sm")
        + '<span class="fcc-r">Action</span></div>'
    )
    rows, bench_started = [], False
    for r in start_sit.iter_rows(named=True):
        slot = r["recommended_slot"]
        if slot == "BE" and not bench_started:
            rows.append('<div class="fcc-grid sep">Bench</div>')
            bench_started = True
        action = r["action"]
        cls = {"START": "start", "SIT": "sit"}.get(action, "")
        fp = "–"
        if r.get("fp_proj") is not None:
            fp = f'{num(r["fp_proj"])} <span class="fcc-muted fcc-small">{esc(r.get("fp_pos_rank"))}</span>'
            if r.get("experts_agree") is False:
                fp += (
                    '<span class="fcc-differ" title="FantasyPros would make the opposite '
                    'start/sit call for this player">experts differ</span>'
                )
        badge = f'<span class="fcc-badge {action}">{action}</span>' if action != "OK" else ""
        cell = player_cell(
            r["player_name"],
            r["position"],
            r["pro_team"],
            status_tags(r.get("game"), r.get("injury_status")),
            "md" if slot != "BE" else "sm",
        )
        rows.append(
            f'<div class="fcc-grid fcc-lineup {cls}"><span class="fcc-slot">{esc(slot)}</span>'
            f"{cell}"
            f'<span class="fcc-r fcc-b">{num(r["week_proj"])}</span>'
            f'<span class="fcc-r fcc-hide-sm">{fp}</span>'
            f'<span class="fcc-r fcc-muted fcc-hide-sm">{num(r["value"])}</span>'
            f'<span class="fcc-r">{badge}</span></div>'
        )
    summary = ""
    if changes:
        lines = []
        for s, b, g in changes:
            over = (
                f"over <b>{esc(b['player_name'])}</b>{esc(_why_sit(b))}"
                if b
                else f"in the empty {esc(s['recommended_slot'])} slot"
            )
            lines.append(
                f"<div>Start <b>{esc(s['player_name'])}</b> ({esc(s['position'])}) {over} "
                f'<span class="gain">{g:+.1f} pts</span></div>'
            )
        summary = f'<div class="fcc-changes">{"".join(lines)}</div>'
    n = len(changes)
    right = (
        pill(f"{total:+.1f} pts with {n} change{'s' if n != 1 else ''}", "#C8102E")
        if n
        else pill("Lineup is optimal", "#0B6B36")
    )
    legend = (
        '<div class="fcc-legend">Proj = ESPN projection this week<span class="fcc-hide-sm"> · '
        "FantasyPros = expert projection and rank · Value = model points per game (current "
        "form). Hover a column header for details</span>.</div>"
    )
    body = f'{summary}<div class="fcc-scroll">{head}{"".join(rows)}</div>{legend}'
    return card("Lineup", f"Week {week} · best lineup by ESPN's projection", body, "lineup", right)


# ----------------------------------------------------------------------------- waiver
def _fp_gap(r: dict, dropped: dict) -> str:
    """Why FantasyPros has no vote on an add/drop pair."""
    if r.get("same_position") is False:
        return "n/a (different position)"
    if "BYE" in (r.get("game"), dropped.get("game")):
        return "no weekly rank (bye)"
    return "no data"


def waiver_moves(waivers: pl.DataFrame, roster: dict[str, dict], weeks: str, limit: int = 4) -> str:
    """Add/drop pairs, one per dropped player; other free agents for the same spot are listed
    as alternatives. roster: player_name -> {position, pro_team, game} of the selected team.
    weeks: rest-of-season window, e.g. 'weeks 12-16'."""
    groups: dict[str, list[dict]] = {}
    for r in waivers.iter_rows(named=True):
        groups.setdefault(r["replaces"], []).append(r)
    items = []
    for drop_name, options in list(groups.items())[:limit]:
        r = options[0]
        d = roster.get(drop_name, {})
        owned = (
            f"<span>{num(r.get('percent_owned'), '{:.0f}')} % rostered</span>"
            if r.get("percent_owned") is not None
            else ""
        )
        if r["lineup_gain"] > 0:
            impact = (
                f'<span class="fcc-big">{r["lineup_gain"]:+.1f}</span>'
                '<span class="fcc-small fcc-muted" title="Change of your optimal weekly lineup">'
                "pts/wk in your lineup</span>"
            )
        elif r.get("ros_gain") is not None:
            impact = (
                f'<span class="fcc-big depth">{r["ros_gain"]:+.0f}</span>'
                f'<span class="fcc-small fcc-muted" title="Projected points over the rest of the '
                f'season, added player minus dropped player">rest-of-season pts<br>'
                f"({esc(weeks)})</span>"
            )
        else:
            impact = (
                f'<span class="fcc-big depth">{r["upgrade"]:+.1f}</span>'
                '<span class="fcc-small fcc-muted" title="Bench upgrade, value difference in '
                'points per game">pts/g bench depth</span>'
            )
        ros = ""
        if r["lineup_gain"] > 0 and r.get("ros_gain") is not None:
            ros = (
                f"<span>{r['ros_gain']:+.0f} rest-of-season pts vs {esc(drop_name)} "
                f"({esc(weeks)})</span>"
            )
        long_term = (
            f'<div class="fcc-chips">{outlook_chip(r.get("outlook_score"), r.get("trajectory"))}'
            f"{ros}</div>"
        )
        chips = "".join(
            [
                signal_chip(
                    "FantasyPros",
                    f"{r.get('fp_pos_rank') or '–'} vs {r.get('replaces_fp_pos_rank') or 'no rank'}",
                    r.get("sig_fantasypros"),
                    _fp_gap(r, d),
                ),
                signal_chip(
                    "Sleeper", f"{compact(r.get('sleeper_adds'))} adds/24h", r.get("sig_sleeper")
                ),
                signal_chip(
                    "FantasyCalc",
                    f"{compact(r.get('fc_value'))} vs {compact(r.get('replaces_fc_value'))}",
                    r.get("sig_fantasycalc"),
                ),
            ]
        )
        alts = ", ".join(
            f"{esc(o['player_name'])} ({o['ros_gain']:+.0f} rest-of-season pts)"
            if o.get("ros_gain") is not None
            else f"{esc(o['player_name'])} ({o['upgrade']:+.1f} pts/g)"
            for o in options[1:3]
        )
        alt_html = f'<div class="fcc-small fcc-muted">Also an option: {alts}</div>' if alts else ""
        add_meta = status_tags(r.get("game"), r.get("injury_status")) + owned
        items.append(
            '<div class="fcc-item"><div class="fcc-move">'
            '<span class="lbl add">Add</span>'
            f'<span class="who">{player_cell(r["player_name"], r["position"], r["pro_team"], add_meta)}</span>'
            f'<div class="fcc-impact"><div style="display:flex;flex-direction:column">{impact}</div></div>'
            '<span class="lbl drop">Drop</span>'
            f'<span class="drop-who fcc-small"><b>{esc(drop_name)}</b> · {esc(d.get("position", ""))} '
            f"{esc(d.get('pro_team', ''))} · value {num(r['replaces_value'])} → "
            f"{num(r['value'])} pts/g</span></div>"
            f"{long_term}"
            f'<div class="fcc-chips">{chips}{consensus_label(r)}</div>{alt_html}</div>'
        )
    body = (
        "".join(items) or '<div class="fcc-empty">No free agent beats this roster right now.</div>'
    )
    body += (
        '<div class="fcc-legend">Sorted by impact: this week\'s lineup first, then '
        "rest-of-season points. Long-term ≥ 60/100, situational 35–59, short-term below 35. "
        "✓ source agrees with the move · ✗ source disagrees · dashed = no vote (no data or "
        "player not trending). Players in this week's lineup are never dropped.</div>"
    )
    return card("Waiver moves", "Best add/drop pairs, cross-checked by 3 sources", body, "waiver")


# ----------------------------------------------------------------------------- trades
def _market(r: dict) -> str:
    view = r.get("market_view")
    if view is None:
        return "Trade market (FantasyCalc): no data"
    if view != "fair":
        view += f" ({r['market_delta']:+.0%} value)"
    return f"Trade market (FantasyCalc): <b>{esc(view)}</b>"


def _trade_long_term(r: dict, weeks: str) -> str:
    if r.get("ros_gain") is None:
        return ""
    give, get = r.get("give_outlook"), r.get("get_outlook")
    return (
        f'<div class="fcc-market">Long-term ({esc(weeks)}): <b>{r["ros_gain"]:+.0f} '
        f"rest-of-season pts</b> · {esc(r['give'])} {horizon(give).lower()} "
        f"{num(give, '{:.0f}')}/100 → {esc(r['get'])} {horizon(get).lower()} "
        f"{num(get, '{:.0f}')}/100</div>"
    )


def trade_cards(trades: pl.DataFrame, weeks: str, limit: int = 3) -> str:
    cards = []
    for i, r in enumerate(trades.head(limit).iter_rows(named=True), start=1):
        before, after = r.get("my_playoff_pct_before"), r.get("my_playoff_pct_after")
        odds = (
            f"{num(before)} → {num(after)} % ({r['playoff_pct_delta']:+.1f})"
            if before is not None
            else "–"
        )
        cards.append(
            f'<div class="fcc-trade"><div class="fcc-trade-head"><span>Trade with '
            f"{esc(r['partner'])}</span><span>#{i}</span></div><div class='fcc-trade-body'>"
            f'<div class="fcc-side"><span class="lbl give">You give</span>'
            f"{player_cell(r['give'], r['give_pos'], num(r['give_value']) + ' pts/g', '', 'sm')}</div>"
            f'<div class="fcc-side"><span class="lbl get">You get</span>'
            f"{player_cell(r['get'], r['get_pos'], num(r['get_value']) + ' pts/g', '', 'sm')}</div>"
            "</div>"
            '<div class="fcc-trade-foot">'
            f'<div><span class="k">Your lineup</span><span class="v" style="color:var(--fcc-good)">'
            f"{num(r['my_gain_ppg'], '{:+.1f}')} pts/wk</span></div>"
            f'<div><span class="k">Their lineup</span><span class="v">'
            f"{num(r['their_gain_ppg'], '{:+.1f}')} pts/wk</span></div>"
            f'<div><span class="k">Your playoff odds</span><span class="v nw">{odds}</span></div>'
            f"</div>{_trade_long_term(r, weeks)}"
            f'<div class="fcc-market">{_market(r)}</div></div>'
        )
    body = (
        f'<div class="fcc-trades">{"".join(cards)}</div>'
        if cards
        else '<div class="fcc-empty">No 1-for-1 trade improves both lineups right now.</div>'
    )
    return card(
        "Trade ideas",
        "1-for-1 swaps that improve both starting lineups · best for your playoff odds first",
        body,
        "trades",
    )


# ----------------------------------------------------------------------------- live
LIVE_SLOT_ORDER = ["QB", "RB", "WR", "TE", "RB/WR/TE", "OP", "D/ST", "K"]


def kickoff_label(kickoff: datetime | None, now: datetime) -> str:
    """Relative time, so it reads the same in every time zone: 'in 45 min', 'in 3 h'."""
    minutes = int((kickoff - now).total_seconds() // 60)
    if minutes < 60:
        return f"in {max(minutes, 1)} min"
    if minutes < 36 * 60:
        return f"in {round(minutes / 60)} h"
    return f"in {round(minutes / 1440)} days"


def _live_status(r: dict, now: datetime) -> str:
    status = r["status"]
    if status == "live":
        return '<span class="fcc-live-tag">LIVE</span>'
    if status == "final":
        return '<span class="fcc-muted fcc-small">Final</span>'
    if status == "bye":
        return '<span class="fcc-tag">BYE</span>'
    return f'<span class="fcc-muted fcc-small">{esc(kickoff_label(r["kickoff"], now))}</span>'


def _live_side(title: str, players: pl.DataFrame, now: datetime) -> str:
    order = {s: i for i, s in enumerate(LIVE_SLOT_ORDER)}
    starters = (
        players.filter(~pl.col("slot").is_in(["BE", "IR"]))
        .with_columns(_o=pl.col("slot").replace_strict(order, default=99, return_dtype=pl.Int64))
        .sort("_o")
    )
    rows = "".join(
        f'<div class="fcc-grid fcc-liverow"><span class="fcc-slot">'
        f"{esc('FLEX' if r['slot'] == 'RB/WR/TE' else r['slot'])}</span>"
        f"{player_cell(r['player_name'], r['position'], r['pro_team'], _live_status(r, now), 'sm')}"
        f'<span class="fcc-r"><span class="fcc-b">{num(r["points"])}</span>'
        f'<span class="fcc-muted fcc-small"> / {num(r["projected"])}</span></span></div>'
        for r in starters.iter_rows(named=True)
    )
    return f'<div class="fcc-liveside"><div class="fcc-grid sep">{esc(title)}</div>{rows}</div>'


def live_card(m: dict | None, week: int | None, now: datetime, error: str | None = None) -> str:
    """Live matchup of the current week: score, live projection, live win chance, starters."""
    sub = (
        f"Week {week} · live from ESPN · updates every minute · as of {now:%H:%M}"
        if week
        else "Live from ESPN"
    )
    if error:
        return card("Live", sub, f'<div class="fcc-empty">{esc(error)}</div>', "live")
    if m is None:
        return card("Live", sub, '<div class="fcc-empty">No matchup this week.</div>', "live")
    a, b = m["mine"], m["theirs"]
    games = f"{a['playing']} playing · {a['to_play']} yet to play"
    board = (
        '<div class="fcc-liveboard"><div class="fcc-livescores">'
        '<span class="h" style="grid-column:span 2">Score</span>'
        '<span class="h fcc-r" title="Points so far plus the projection still to be played">'
        "Live proj</span>"
        f'<span class="name">{esc(m["my_team"])}</span><span class="pts">{num(a["points"])}</span>'
        f'<span class="fcc-r fcc-muted">{num(a["live_proj"])}</span>'
        f'<span class="name">{esc(m["opponent"])}</span><span class="pts">{num(b["points"])}</span>'
        f'<span class="fcc-r fcc-muted">{num(b["live_proj"])}</span></div>'
        f'<div class="fcc-livewin"><div class="fcc-eyebrow">Win chance</div>'
        f'<div class="v">{pct_label(m["win_pct"], 0)}</div>'
        f'<div class="fcc-small fcc-muted">{esc(games)}</div></div></div>'
    )
    sides = (
        '<div class="fcc-livesides">'
        f"{_live_side(m['my_team'], m['my_players'], now)}"
        f"{_live_side(m['opponent'] or 'Opponent', m['their_players'], now)}</div>"
    )
    legend = (
        '<div class="fcc-legend">Points / ESPN projection. A running game counts as played in '
        "proportion to the time since kickoff (ESPN doesn't report the game clock).</div>"
    )
    return card("Live", sub, board + sides + legend, "live")


# ----------------------------------------------------------------------------- standings
def schedule_strip(outlook: pl.DataFrame, current_week: int, team_name: str) -> str:
    if outlook.is_empty():
        return ""
    games = []
    for g in outlook.sort("week").iter_rows(named=True):
        cls = "fav" if g["win_pct"] >= 50 else "dog"
        wk = f"Week {g['week']}" + (" · this week" if g["week"] == current_week else "")
        games.append(
            f'<div class="fcc-game {cls}"><span class="wk">{esc(wk)}</span>'
            f"<span>vs {esc(g['opponent'])} ({esc(g['opponent_record'])})</span>"
            f'<span class="pct">{g["win_pct"]:.0f} % win chance</span></div>'
        )
    return (
        f'<div class="fcc-grid sep">Remaining schedule · {esc(team_name)}</div>'
        f'<div class="fcc-sched">{"".join(games)}</div>'
    )


def standings_table(
    odds: pl.DataFrame,
    selected_id: int,
    playoff_spots: int,
    my_team_id: int,
    schedule_html: str = "",
) -> str:
    head = (
        '<div class="fcc-grid fcc-odds head"><span>#</span><span>Team</span><span>W–L</span>'
        + head_cell("PF", "Points for: total points scored so far", "fcc-r fcc-hide-sm")
        + head_cell(
            "Exp pts/wk",
            "Expected weekly score in the simulation: 50 % roster model, 50 % actual average",
            "fcc-r fcc-hide-sm",
        )
        + head_cell("Playoff odds", "Share of simulated seasons in which the team makes it")
        + head_cell("#1 seed", "Share of simulations finishing first", "fcc-r fcc-hide-sm")
        + "</div>"
    )
    rows = []
    for r in odds.sort("standing").iter_rows(named=True):
        cls = ["fcc-odds"]
        if r["team_id"] == selected_id:
            cls.append("mine")
        if r["standing"] == playoff_spots + 1:
            cls.append("cut")
        you = " (you)" if r["team_id"] == my_team_id else ""
        pct = r["playoff_pct"]
        # with no games left the outcome is certain, not a rounded simulation result
        label = ("In" if pct > 0 else "Out") if r["games_left"] == 0 else pct_label(pct)
        rows.append(
            f'<div class="fcc-grid {" ".join(cls)}"><span class="fcc-slot">{r["standing"]}</span>'
            f'<span class="tm">{esc(r["team_name"])}{you}</span><span>{r["wins"]}–{r["losses"]}</span>'
            f'<span class="fcc-r fcc-hide-sm">{num(r["points_for"], "{:.0f}")}</span>'
            f'<span class="fcc-r fcc-hide-sm">{num(r["exp_weekly_score"])}</span>'
            f'<div class="fcc-bar"><div class="track"><div class="fill" style="width:{pct:.1f}%"></div>'
            f'</div><span class="pct">{label}</span></div>'
            f'<span class="fcc-r fcc-muted fcc-hide-sm">{num(r["first_seed_pct"])} %</span></div>'
        )
    body = f'<div class="fcc-scroll">{head}{"".join(rows)}</div>{schedule_html}'
    sub = (
        f"Top {playoff_spots} make the playoffs (line = cut) · odds from simulating the rest "
        "of the season, ties broken by points for"
    )
    return card("Standings & playoff race", sub, body, "playoffs")


# ----------------------------------------------------------------------------- playoffs
def _bracket_row(game: dict, side: str, winner: str | None, selected_id: int) -> str:
    tid = game[f"team_{side}_id"]
    if tid is None:
        return f'<div class="fcc-bk-row tbd"><span class="sd"></span><span>{esc(game[f"label_{side}"])}</span><span></span></div>'
    cls = ["fcc-bk-row"]
    if tid == selected_id:
        cls.append("mine")
    if winner is not None:
        cls.append("won" if winner == side else "lost")
    if game["status"] == "final":
        right = num(game[f"score_{side}"])
    elif game["status"] == "upcoming" and game["win_pct_a"] is not None:
        pct = game["win_pct_a"] if side == "a" else 100 - game["win_pct_a"]
        right = f"{pct:.0f} %"
    else:
        right = ""
    return (
        f'<div class="{" ".join(cls)}"><span class="sd">{esc(game[f"seed_{side}"])}</span>'
        f'<span class="tm">{esc(game[f"team_{side}"])}</span><span class="rt">{right}</span></div>'
    )


def _bracket_game(game: dict, selected_id: int) -> str:
    winner = None
    if game["status"] == "final":
        a, b = game["score_a"] or 0, game["score_b"] or 0
        winner = "a" if a > b or (a == b and game["seed_a"] < game["seed_b"]) else "b"
    if game["status"] == "bye":
        team_side = "a" if game["team_a_id"] is not None else "b"
        return (
            '<div class="fcc-bk-game">'
            f"{_bracket_row(game, team_side, None, selected_id)}"
            '<div class="fcc-bk-row tbd"><span class="sd"></span><span>Bye</span><span></span></div></div>'
        )
    return (
        f'<div class="fcc-bk-game">{_bracket_row(game, "a", winner, selected_id)}'
        f"{_bracket_row(game, 'b', winner, selected_id)}</div>"
    )


def playoff_card(
    bracket: pl.DataFrame,
    odds: pl.DataFrame,
    rounds: pl.DataFrame,
    selected_id: int,
    reg_season_weeks: int,
) -> str:
    """Bracket (ESPN-style columns per round) + each team's chance to reach every round."""
    if bracket.is_empty():
        return ""
    seeds_final = bool(bracket["seeds_final"][0])
    cols = []
    for games in bracket.sort("round", "game").partition_by("round", maintain_order=True):
        when = games["weeks"][0]
        boxes = "".join(_bracket_game(g, selected_id) for g in games.iter_rows(named=True))
        cols.append(
            f'<div class="fcc-bk-col"><div class="fcc-bk-head">{esc(games["round_name"][0])}'
            f'<span>{esc(when)}</span></div><div class="fcc-bk-games">{boxes}</div></div>'
        )
    # champion column: the decided winner, or the three biggest title chances
    final = bracket.filter(pl.col("round") == bracket["round"].max()).row(0, named=True)
    if final["status"] == "final":
        a_won = (final["score_a"] or 0) > (final["score_b"] or 0)
        champ = final["team_a"] if a_won else final["team_b"]
        champ_html = (
            f'<div class="fcc-bk-champ"><span class="k">Champion</span><b>{esc(champ)}</b></div>'
        )
    else:
        favs = odds.filter(pl.col("champion_pct") > 0).sort("champion_pct", descending=True).head(3)
        items = "".join(
            f'<div class="fcc-bk-fav{" mine" if r["team_id"] == selected_id else ""}">'
            f"<span>{esc(r['team_name'])}</span><b>{pct_label(r['champion_pct'], 0)}</b></div>"
            for r in favs.iter_rows(named=True)
        )
        champ_html = f'<div class="fcc-bk-champ"><span class="k">Title chances</span>{items}</div>'
    cols.append(
        f'<div class="fcc-bk-col"><div class="fcc-bk-head">Champion<span>&nbsp;</span></div>'
        f'<div class="fcc-bk-games">{champ_html}</div></div>'
    )
    tree = f'<div class="fcc-scroll"><div class="fcc-bracket" style="grid-template-columns:repeat({len(cols)}, minmax(190px, 1fr))">{"".join(cols)}</div></div>'

    # path to the title: chance to reach each round after the first
    later = rounds.filter(pl.col("round") > 1).select("round", "round_name").unique().sort("round")
    names = list(later.iter_rows())
    table = (
        odds.select("team_id", "team_name", "standing", "playoff_pct", "bye_pct")
        .join(rounds.pivot(on="round", index="team_id", values="reach_pct"), on="team_id")
        .filter(pl.col("playoff_pct") > 0)
        .sort(str(names[-1][0]), descending=True)
    )
    has_bye = bool((table["bye_pct"] > 0).any())
    show_in = not seeds_final  # once the seeds are final, every team listed is in
    grid = (
        "grid-template-columns:28px minmax(110px, 1.6fr) "
        f"repeat({int(show_in) + int(has_bye) + len(names)}, minmax(56px, 1fr))"
    )
    head = (
        f'<div class="fcc-grid fcc-path head" style="{grid}"><span>#</span><span>Team</span>'
        + (head_cell("Playoffs", "Makes the playoffs", "fcc-r") if show_in else "")
        + (head_cell("Bye", "Skips the first round", "fcc-r") if has_bye else "")
        + "".join(
            head_cell("Title", "Wins the title", "fcc-r")
            if n == "Champion"
            else head_cell(n, f"Reaches the {n.lower()}", "fcc-r")
            for _, n in names
        )
        + "</div>"
    )
    rows = []
    for r in table.iter_rows(named=True):
        cells = [pct_label(r["playoff_pct"], 0)] if show_in else []
        if has_bye:
            cells.append(pct_label(r["bye_pct"], 0) if r["bye_pct"] else "–")
        cells += [pct_label(r[str(rnd)], 0) if r[str(rnd)] else "–" for rnd, _ in names]
        mine = " mine" if r["team_id"] == selected_id else ""
        rows.append(
            f'<div class="fcc-grid fcc-path{mine}" style="{grid}">'
            f'<span class="fcc-slot">{r["standing"]}</span><span class="tm">{esc(r["team_name"])}</span>'
            + "".join(f'<span class="fcc-r">{c}</span>' for c in cells)
            + "</div>"
        )
    path = (
        '<div class="fcc-grid sep">Path to the title</div>'
        f'<div class="fcc-scroll">{head}{"".join(rows)}</div>'
    )
    sub = (
        "Seeds are final"
        if seeds_final
        else f"Bracket if the regular season ended today (week {reg_season_weeks} is the last)"
    )
    sub += " · chances from simulating the rest of the season and every playoff game"
    legend = (
        '<div class="fcc-legend"># = seed (current standing). Percent next to a team = its '
        "chance to win that game; numbers in decided games are the final scores.</div>"
    )
    return card("Playoffs", sub, tree + path + legend, "bracket")


def footer(meta: dict) -> str:
    def status(name: str, players: int | None, extra: str = "") -> str:
        return f"{name}: {players} players{extra}" if players else f"{name}: no data this run"

    fp_date = f" (as of {meta['fp_date']})" if meta.get("fp_date") else ""
    sources = " · ".join(
        [
            status("FantasyPros", meta.get("fp_players"), fp_date),
            status("Sleeper trending", meta.get("sleeper_players")),
            status("FantasyCalc", meta.get("fc_players")),
        ]
    )
    return (
        f'<div class="fcc-foot"><span>Second opinions this run: {esc(sources)}</span>'
        f"<span>Last pipeline run {esc(meta['updated_at'])} UTC. Data: nflverse (nflreadpy) · "
        "ffverse / DynastyProcess · FantasyPros ECR via DynastyProcess · Sleeper trending · "
        "FantasyCalc · ESPN Fantasy (unofficial API). Recommendations are heuristics, not "
        "guarantees.</span></div>"
    )
