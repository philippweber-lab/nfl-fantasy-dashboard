"""Monte Carlo simulation of the remaining regular season and the playoffs -> playoff odds,
title odds and the bracket.

Weekly team score ~ Normal(mu, sigma)
    mu    current week: the team's optimal lineup projected by ESPN for that week (every team is
          assumed to set its best lineup)
          later weeks:  50 % optimal lineup value (player model) + 50 % actual average so far
    sigma pooled week-to-week spread WITHIN teams (min. 12 points); differences between teams
          are already in mu and must not inflate the noise
Standings: wins, tie-breaker points for (ESPN default).

Win probability of a single game: P(A > B) = Phi((mu_A - mu_B) / (sigma * sqrt(2))), the same
model the simulation draws from, so matchup odds and playoff odds are consistent.

Playoffs: the seeds of every simulated season are played through a fixed bracket (1 vs 4,
2 vs 3; with 6 teams seeds 1 and 2 have a bye), one draw per game from the same model. Games
that are already decided count as they happened.

Trades are evaluated with the same seed and number of runs (common random numbers): the only
difference to the base run is the trade's effect on the two teams' mu from next week on, so
"before" equals the playoff table exactly and the delta is not simulation noise.

    python -m pipelines.monte_carlo
"""

from __future__ import annotations

import logging
import math

import duckdb
import numpy as np
import polars as pl

from pipelines import config
from pipelines.recommend import write_gold

log = logging.getLogger(__name__)

MIN_SIGMA = 12.0


def pooled_sigma(played: pl.DataFrame) -> float:
    """Week-to-week spread of a team's score around its own mean, pooled over all teams."""
    residuals = played.select(pl.col("score") - pl.col("score").mean().over("team_id"))
    return max(float(residuals.to_series().std() or 0), MIN_SIGMA)


def season_mu(schedule: pl.DataFrame, strength: pl.DataFrame) -> dict[int, float]:
    """Expected weekly score for future weeks: 50 % player model + 50 % actual average."""
    played = schedule.filter(pl.col("outcome").is_in(["W", "L", "T"]))
    avg_score = dict(played.group_by("team_id").agg(pl.col("score").mean()).iter_rows())
    model = dict(strength.select("team_id", "lineup_value").iter_rows())
    return {t: 0.5 * v + 0.5 * avg_score[t] if t in avg_score else v for t, v in model.items()}


def win_pct(mu_a: float, mu_b: float, sigma: float) -> float:
    """P(A beats B) in percent when both scores are Normal(mu, sigma)."""
    z = (mu_a - mu_b) / (sigma * math.sqrt(2))
    return round(50 * (1 + math.erf(z / math.sqrt(2))), 1)


def _remaining(schedule: pl.DataFrame, reg_season_weeks: int) -> pl.DataFrame:
    return schedule.filter((pl.col("outcome") == "U") & (pl.col("week") <= reg_season_weeks))


def _season_runs(
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    strength: pl.DataFrame,
    reg_season_weeks: int,
    runs: int,
    week_mu: dict[int, dict[int, float]] | None = None,
    mu_shift: dict[int, float] | None = None,
    seed: int = 7,
) -> dict:
    """Simulate the rest of the regular season. Same seed -> same runs, so every function built
    on it (playoff odds, title odds, trade effects) sees the same simulated seasons."""
    rng = np.random.default_rng(seed)
    team_ids = teams["team_id"].to_list()
    idx = {t: i for i, t in enumerate(team_ids)}
    base = season_mu(schedule, strength)
    shift = mu_shift or {}
    mu = np.array([base.get(t, 0.0) + shift.get(t, 0.0) for t in team_ids])
    sigma = pooled_sigma(schedule.filter(pl.col("outcome").is_in(["W", "L", "T"])))

    wins = np.tile(teams["wins"].to_numpy() + 0.5 * teams["ties"].to_numpy(), (runs, 1)).astype(
        float
    )
    pf = np.tile(teams["points_for"].to_numpy(), (runs, 1)).astype(float)

    games = _remaining(schedule, reg_season_weeks).filter(pl.col("team_id") < pl.col("opponent_id"))
    games_left = np.zeros(len(team_ids), dtype=int)
    for week_games in games.partition_by("week", maintain_order=True):
        week = week_games["week"][0]
        mu_w = mu.copy()
        for t, m in (week_mu or {}).get(week, {}).items():
            mu_w[idx[t]] = m
        a = np.array([idx[t] for t in week_games["team_id"]])
        b = np.array([idx[t] for t in week_games["opponent_id"]])
        sa = rng.normal(mu_w[a], sigma, size=(runs, len(a)))
        sb = rng.normal(mu_w[b], sigma, size=(runs, len(b)))
        wins[:, a] += sa > sb
        wins[:, b] += sb > sa
        pf[:, a] += sa
        pf[:, b] += sb
        games_left[a] += 1
        games_left[b] += 1

    if games.is_empty() and teams["standing"].null_count() == 0:
        # regular season over: ESPN's own seeding (with its tie-breakers) is final
        ranks = np.tile(teams["standing"].to_numpy(), (runs, 1))
    else:
        # rank by wins, then points for (pf / 1e6 < 0.5 wins, so it only breaks ties)
        ranks = (-(wins + pf / 1e6)).argsort(axis=1).argsort(axis=1) + 1
    return {
        "rng": rng,
        "idx": idx,
        "mu": mu,
        "sigma": sigma,
        "wins": wins,
        "ranks": ranks,
        "games_left": games_left,
        "season_over": games.is_empty(),
    }


def simulate(
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    strength: pl.DataFrame,
    reg_season_weeks: int,
    playoff_teams: int,
    runs: int,
    week_mu: dict[int, dict[int, float]] | None = None,
    mu_shift: dict[int, float] | None = None,
    seed: int = 7,
) -> pl.DataFrame:
    """Playoff odds. week_mu: {week: {team_id: mu}} overrides the season mu for single weeks
    (current week). mu_shift: {team_id: delta} added to the season mu (trade effect)."""
    sim = _season_runs(teams, schedule, strength, reg_season_weeks, runs, week_mu, mu_shift, seed)
    ranks = sim["ranks"]
    return (
        teams.select("team_id", "team_name", "wins", "losses", "standing", "points_for")
        .with_columns(
            games_left=pl.Series(sim["games_left"]),
            exp_weekly_score=pl.Series(sim["mu"].round(1)),
            proj_wins=pl.Series(sim["wins"].mean(axis=0).round(2)),
            playoff_pct=pl.Series(((ranks <= playoff_teams).mean(axis=0) * 100).round(1)),
            first_seed_pct=pl.Series(((ranks == 1).mean(axis=0) * 100).round(1)),
        )
        .sort("standing")
    )


# ----------------------------------------------------------------------------- playoffs
def bracket_order(size: int) -> list[int]:
    """Seeds in bracket order, so that 1 meets 2 at the earliest in the final:
    4 -> [1, 4, 2, 3], 8 -> [1, 8, 4, 5, 2, 7, 3, 6]. Slots above the playoff count are byes."""
    order = [1]
    while len(order) < size:
        n = 2 * len(order)
        order = [s for x in order for s in (x, n + 1 - x)]
    return order


def round_name(rnd: int, rounds: int) -> str:
    left = rounds - rnd  # rounds still to come after this one
    return {0: "Final", 1: "Semifinals", 2: "Quarterfinals"}.get(left, f"Round {rnd}")


def playoff_results(schedule: pl.DataFrame, reg_season_weeks: int) -> dict:
    """{(period, team_id): (opponent_id, outcome, score)} for decided playoff-period games.
    ESPN numbers matchup periods, so playoff round r is period reg_season_weeks + r."""
    played = schedule.filter(
        (pl.col("week") > reg_season_weeks) & pl.col("outcome").is_in(["W", "L", "T"])
    )
    return {
        (r["week"], r["team_id"]): (r["opponent_id"], r["outcome"], r["score"])
        for r in played.iter_rows(named=True)
    }


def _a_beats_b(outcome: str, seed_a: int, seed_b: int) -> bool:
    """Decided game from A's view; a playoff tie goes to the higher (= lower number) seed."""
    return outcome == "W" or (outcome == "T" and seed_a < seed_b)


def simulate_playoffs(
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    strength: pl.DataFrame,
    reg_season_weeks: int,
    playoff_teams: int,
    runs: int,
    week_mu: dict[int, dict[int, float]] | None = None,
    weeks_per_round: int = 1,
    current_period: int | None = None,
    seed: int = 7,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Title odds: every simulated season (same runs as `simulate`) is played through the
    bracket. Decided playoff games are taken as they happened. A round of `weeks_per_round`
    weeks has mu * weeks and sigma * sqrt(weeks); the current week uses this week's
    projections (one-week rounds only, a two-week round is half played).

    Returns (per team: bye_pct, final_pct, champion_pct) and (per team and round: reach_pct).
    """
    sim = _season_runs(teams, schedule, strength, reg_season_weeks, runs, week_mu, seed=seed)
    rng, idx, mu, sigma = sim["rng"], sim["idx"], sim["mu"], sim["sigma"]
    n_teams, p = len(idx), min(playoff_teams, len(idx))
    size = 1 << (p - 1).bit_length()
    rounds = size.bit_length() - 1
    order = bracket_order(size)

    by_rank = sim["ranks"].argsort(axis=1)  # [run, rank - 1] -> team index
    cur = np.full((runs, size), -1)
    cur_seed = np.full((runs, size), size + 1)
    for slot, s in enumerate(order):
        if s <= p:
            cur[:, slot] = by_rank[:, s - 1]
            cur_seed[:, slot] = s

    results = playoff_results(schedule, reg_season_weeks)
    seed_now = dict(teams.select("team_id", "standing").iter_rows())  # decided games: real seeds
    reach = np.zeros((rounds + 1, n_teams))  # reach[r - 1]: plays in round r; reach[rounds]: title
    bye = np.zeros(n_teams)
    for rnd in range(1, rounds + 1):
        period = reg_season_weeks + rnd
        mu_r, sd_r = mu * weeks_per_round, sigma * math.sqrt(weeks_per_round)
        if period == current_period and weeks_per_round == 1:
            mu_r = mu_r.copy()
            for t, m in (week_mu or {}).get(period, {}).items():
                mu_r[idx[t]] = m
        a, b = cur[:, 0::2], cur[:, 1::2]
        sa_seed, sb_seed = cur_seed[:, 0::2], cur_seed[:, 1::2]
        playing = cur[cur >= 0]
        reach[rnd - 1] += np.bincount(playing, minlength=n_teams)
        if rnd == 1:
            bye += np.bincount(a[b < 0], minlength=n_teams) + np.bincount(
                b[a < 0], minlength=n_teams
            )
        a0, b0 = np.where(a < 0, 0, a), np.where(b < 0, 0, b)
        score_a = mu_r[a0] + sd_r * rng.standard_normal(a.shape)
        score_b = mu_r[b0] + sd_r * rng.standard_normal(b.shape)
        a_wins = score_a > score_b
        # decided games: the real result wins over the simulation
        opp_of = np.full(n_teams, -9)
        a_won = np.zeros(n_teams, dtype=bool)
        decided = np.zeros(n_teams, dtype=bool)
        for (per, tid), (opp, outcome, _) in results.items():
            if per == period and tid in idx and opp in idx:
                opp_of[idx[tid]] = idx[opp]
                decided[idx[tid]] = True
                a_won[idx[tid]] = _a_beats_b(outcome, seed_now[tid], seed_now[opp])
        known = (a >= 0) & (b >= 0) & decided[a0] & (opp_of[a0] == b)
        a_wins = np.where(known, a_won[a0], a_wins)
        a_wins = np.where(b < 0, True, np.where(a < 0, False, a_wins))
        cur = np.where(a_wins, a, b)
        cur_seed = np.where(a_wins, sa_seed, sb_seed)
    reach[rounds] += np.bincount(cur[cur >= 0], minlength=n_teams)

    pct = (reach / runs * 100).round(1)
    team_ids = teams["team_id"].to_list()
    per_team = pl.DataFrame(
        {
            "team_id": team_ids,
            "bye_pct": (bye / runs * 100).round(1),
            "final_pct": pct[rounds - 1],
            "champion_pct": pct[rounds],
        }
    )
    per_round = pl.DataFrame(
        [
            {
                "team_id": t,
                "round": rnd,
                "round_name": round_name(rnd, rounds) if rnd <= rounds else "Champion",
                "reach_pct": float(pct[rnd - 1][i]),
            }
            for rnd in range(1, rounds + 2)
            for i, t in enumerate(team_ids)
        ]
    )
    return per_team, per_round


def bracket_view(
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    strength: pl.DataFrame,
    reg_season_weeks: int,
    playoff_teams: int,
    season_over: bool,
    week_mu: dict[int, dict[int, float]] | None = None,
    weeks_per_round: int = 1,
    current_period: int | None = None,
) -> pl.DataFrame:
    """The bracket as it stands: seeds from ESPN's standings (final once the regular season is
    over, otherwise "if the season ended today"), decided games with their scores, the next
    games with win chances, later games as "winner of ...". One row per game."""
    mu = season_mu(schedule, strength)
    sigma = pooled_sigma(schedule.filter(pl.col("outcome").is_in(["W", "L", "T"])))
    names = dict(teams.select("team_id", "team_name").iter_rows())
    seeds = teams.sort("standing")["team_id"].to_list()
    p = min(playoff_teams, len(seeds))
    size = 1 << (p - 1).bit_length()
    rounds = size.bit_length() - 1
    results = playoff_results(schedule, reg_season_weeks)

    # an entry is ("team", team_id, seed), ("bye",) or ("tbd", label)
    entries = [("team", seeds[s - 1], s) if s <= p else ("bye",) for s in bracket_order(size)]
    rows = []
    for rnd in range(1, rounds + 1):
        period = reg_season_weeks + rnd
        first = reg_season_weeks + (rnd - 1) * weeks_per_round + 1
        last = first + weeks_per_round - 1
        weeks = f"Week {first}" if first == last else f"Weeks {first}–{last}"
        nxt = []
        for game, (x, y) in enumerate(zip(entries[0::2], entries[1::2], strict=True), start=1):
            row = {
                "round": rnd,
                "round_name": round_name(rnd, rounds),
                "game": game,
                "period": period,
                "weeks": weeks,
                "seeds_final": season_over,
                "team_a_id": None,
                "team_a": None,
                "seed_a": None,
                "label_a": None,
                "team_b_id": None,
                "team_b": None,
                "seed_b": None,
                "label_b": None,
                "score_a": None,
                "score_b": None,
                "win_pct_a": None,
                "status": "tbd",
            }
            for side, e in (("a", x), ("b", y)):
                if e[0] == "team":
                    row[f"team_{side}_id"], row[f"team_{side}"], row[f"seed_{side}"] = (
                        e[1],
                        names[e[1]],
                        e[2],
                    )
                else:
                    row[f"label_{side}"] = "Bye" if e[0] == "bye" else e[1]
            if "bye" in (x[0], y[0]):
                row["status"] = "bye"
                nxt.append(x if y[0] == "bye" else y)
            elif x[0] == "team" and y[0] == "team":
                done = results.get((period, x[1]))
                if done and done[0] == y[1]:
                    opp = results.get((period, y[1]))
                    row["score_a"], row["score_b"] = done[2], opp[2] if opp else None
                    row["status"] = "final"
                    nxt.append(x if _a_beats_b(done[1], x[2], y[2]) else y)
                else:
                    use_week = period == current_period and weeks_per_round == 1
                    wm = (week_mu or {}).get(period, {}) if use_week else {}
                    mu_a = wm.get(x[1], mu.get(x[1], 0.0) * weeks_per_round)
                    mu_b = wm.get(y[1], mu.get(y[1], 0.0) * weeks_per_round)
                    row["win_pct_a"] = win_pct(mu_a, mu_b, sigma * math.sqrt(weeks_per_round))
                    row["status"] = "upcoming"
                    nxt.append(("tbd", f"Winner #{x[2]} / #{y[2]}"))
            else:
                nxt.append(("tbd", f"Winner {round_name(rnd, rounds)} {game}"))
            rows.append(row)
        entries = nxt
    schema = {
        "round": pl.Int64,
        "round_name": pl.Utf8,
        "game": pl.Int64,
        "period": pl.Int64,
        "weeks": pl.Utf8,
        "seeds_final": pl.Boolean,
        "team_a_id": pl.Int64,
        "team_a": pl.Utf8,
        "seed_a": pl.Int64,
        "label_a": pl.Utf8,
        "team_b_id": pl.Int64,
        "team_b": pl.Utf8,
        "seed_b": pl.Int64,
        "label_b": pl.Utf8,
        "score_a": pl.Float64,
        "score_b": pl.Float64,
        "win_pct_a": pl.Float64,
        "status": pl.Utf8,
    }
    return pl.DataFrame(rows, schema=schema)


def schedule_outlook(
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    strength: pl.DataFrame,
    reg_season_weeks: int,
    week_mu: dict[int, dict[int, float]],
) -> pl.DataFrame:
    """Every remaining regular-season game of every team with its win probability."""
    mu = season_mu(schedule, strength)
    sigma = pooled_sigma(schedule.filter(pl.col("outcome").is_in(["W", "L", "T"])))
    names = dict(teams.select("team_id", "team_name").iter_rows())
    records = {r["team_id"]: f"{r['wins']}-{r['losses']}" for r in teams.iter_rows(named=True)}
    rows = []
    for g in _remaining(schedule, reg_season_weeks).sort("team_id", "week").iter_rows(named=True):
        if g["opponent_id"] is None:
            continue
        mw = week_mu.get(g["week"], {})
        rows.append(
            {
                "team_id": g["team_id"],
                "week": g["week"],
                "opponent": names[g["opponent_id"]],
                "opponent_record": records[g["opponent_id"]],
                "win_pct": win_pct(
                    mw.get(g["team_id"], mu[g["team_id"]]),
                    mw.get(g["opponent_id"], mu[g["opponent_id"]]),
                    sigma,
                ),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "team_id": pl.Int64,
            "week": pl.Int64,
            "opponent": pl.Utf8,
            "opponent_record": pl.Utf8,
            "win_pct": pl.Float64,
        },
    )


def matchup_odds(matchup: pl.DataFrame, schedule: pl.DataFrame) -> pl.DataFrame:
    """This week's win probability per team: both lineups as set, and both optimal. The
    opponent's projections come from the opponent's own row, computed the same way as ours."""
    sigma = pooled_sigma(schedule.filter(pl.col("outcome").is_in(["W", "L", "T"])))
    by_name = {r["my_team"]: r for r in matchup.iter_rows(named=True)}

    def odds(row: dict, key: str) -> float | None:
        opp = by_name.get(row["opponent"])
        return win_pct(row[key], opp[key], sigma) if opp else None

    def opp_value(key: str) -> pl.Series:
        return pl.Series(
            [
                by_name[r["opponent"]][key] if r["opponent"] in by_name else None
                for r in matchup.iter_rows(named=True)
            ],
            dtype=pl.Float64,
        )

    return matchup.with_columns(
        sigma=pl.lit(round(sigma, 2)),  # weekly score spread, reused for live win chances
        opponent_proj=opp_value("my_proj_current"),
        opponent_proj_optimized=opp_value("my_proj_optimized"),
        win_pct_as_set=pl.Series(
            [odds(r, "my_proj_current") for r in matchup.iter_rows(named=True)], dtype=pl.Float64
        ),
        win_pct_optimized=pl.Series(
            [odds(r, "my_proj_optimized") for r in matchup.iter_rows(named=True)],
            dtype=pl.Float64,
        ),
    )


def evaluate_trades(
    trades: pl.DataFrame,
    base_odds: pl.DataFrame,
    teams: pl.DataFrame,
    schedule: pl.DataFrame,
    strength: pl.DataFrame,
    **sim_kwargs,
) -> pl.DataFrame:
    """Playoff odds before/after each trade idea, from the proposing team's (team_id) view.

    A trade changes FUTURE strength, so its weekly gain shifts the season mu in full (the 50 %
    blend with past scores describes the current roster). The current week keeps its
    projection: lineups for it are already set when a trade goes through.
    """
    if trades.is_empty():
        return trades
    before = dict(base_odds.select("team_id", "playoff_pct").iter_rows())
    name_to_id = dict(teams.select("team_name", "team_id").iter_rows())
    after = []
    for t in trades.iter_rows(named=True):
        shift = {t["team_id"]: t["my_gain_ppg"], name_to_id[t["partner"]]: t["their_gain_ppg"]}
        res = simulate(teams, schedule, strength, mu_shift=shift, **sim_kwargs)
        after.append(res.filter(pl.col("team_id") == t["team_id"])["playoff_pct"][0])
    return (
        trades.with_columns(
            my_playoff_pct_before=pl.col("team_id").replace_strict(before, return_dtype=pl.Float64),
            my_playoff_pct_after=pl.Series(after, dtype=pl.Float64),
        )
        .with_columns(
            playoff_pct_delta=(
                pl.col("my_playoff_pct_after") - pl.col("my_playoff_pct_before")
            ).round(1)
        )
        .sort(["team_id", "playoff_pct_delta"], descending=[False, True])
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with duckdb.connect(str(config.DB_PATH)) as con:
        teams = con.sql("select * from staging.stg_espn__teams order by team_id").pl()
        schedule = con.sql("select * from staging.stg_espn__schedule").pl()
        strength = con.sql("select distinct team_id, lineup_value from gold.team_strength").pl()
        settings = con.sql("select * from staging.stg_espn__settings").pl().to_dicts()[0]
        trades = con.sql("select * from gold.trade_ideas").pl()
        matchup = con.sql("select * from gold.matchup").pl()

        reg_weeks = settings["reg_season_count"] or int(schedule["week"].max())
        per_round = settings["playoff_weeks_per_round"] or 1
        week = settings["current_week"]
        # ESPN numbers matchup periods; a playoff round can span several NFL weeks
        period = (
            week if week <= reg_weeks else reg_weeks + math.ceil((week - reg_weeks) / per_round)
        )
        week_mu = {
            settings["current_week"]: dict(
                matchup.select("team_id", "my_proj_optimized").iter_rows()
            )
        }
        sim = {
            "reg_season_weeks": reg_weeks,
            "playoff_teams": settings["playoff_team_count"] or 4,
            "runs": config.MONTE_CARLO_RUNS,
            "week_mu": week_mu,
        }
        odds = simulate(teams, schedule, strength, **sim)
        title, rounds = simulate_playoffs(
            teams, schedule, strength, weeks_per_round=per_round, current_period=period, **sim
        )
        bracket = bracket_view(
            teams,
            schedule,
            strength,
            reg_weeks,
            sim["playoff_teams"],
            season_over=_remaining(schedule, reg_weeks).is_empty(),
            week_mu=week_mu,
            weeks_per_round=per_round,
            current_period=period,
        )
        write_gold(
            con,
            {
                "playoff_odds": odds.join(title, on="team_id", how="left"),
                "playoff_rounds": rounds,
                "playoff_bracket": bracket,
                "trade_ideas": evaluate_trades(trades, odds, teams, schedule, strength, **sim),
                "schedule_outlook": schedule_outlook(teams, schedule, strength, reg_weeks, week_mu),
                "matchup": matchup_odds(matchup, schedule),
            },
        )


if __name__ == "__main__":
    main()
