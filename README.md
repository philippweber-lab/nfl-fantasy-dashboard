# NFL Fantasy Command Center

An end-to-end **ELT pipeline + dashboard** that combines real NFL data (nflverse) with my
ESPN fantasy football league and turns it into concrete, quantified decisions:
**start/sit, waiver pickups, drop candidates, trade ideas and playoff odds**.

Runs fully automated on GitHub Actions, stores everything in **DuckDB**, transforms with
**dbt**, and serves a **Streamlit** dashboard.

## Architecture

```mermaid
flowchart TD
    GA[GitHub Actions<br/>daily cron] --> NFL[nflreadpy<br/>stats, expected points, IDs, schedule]
    GA --> ESPN[espn_api<br/>rosters, free agents, matchups]
    GA --> SRC[Second opinions<br/>FantasyPros, Sleeper, FantasyCalc]
    NFL --> RAW[(raw<br/>DuckDB)]
    ESPN --> RAW
    SRC --> RAW
    RAW --> STG[(staging<br/>dbt views + tests)]
    STG --> MART[(marts<br/>dbt tables + tests)]
    MART --> PY[Python models<br/>value model, long-term model,<br/>lineup optimizer, trade search, Monte Carlo]
    PY --> GOLD[(gold<br/>DuckDB + Parquet)]
    GOLD --> APP[Streamlit dashboard]
    ESPN -. live scores, every minute .-> APP
```

| Layer | Where | What happens |
|---|---|---|
| **raw** | `pipelines/extract_load.py`, `pipelines/extract_sources.py` | Source data landed unchanged (+ `_loaded_at`); ESPN tables conformed to a fixed schema contract |
| **staging** | `dbt/models/staging` | Renaming, typing, deduplication, `NA` handling |
| **marts** | `dbt/models/marts` | ESPN ↔ nflverse ID mapping, player-week facts, recent form |
| **gold** | `pipelines/outlook.py`, `pipelines/recommend.py`, `pipelines/monte_carlo.py` | Long-term model, scoring logic and simulations |
| **app** | `app/streamlit_app.py`, `app/components.py`, `app/live.py` | Reads `data/gold/*.parquet`; only the live section asks ESPN directly |

The key join is ESPN `playerId` ↔ nflverse `gsis_id`, provided by the DynastyProcess ID
crosswalk (`nflreadpy.load_ff_playerids()`). A dbt data test warns when rostered players
can't be mapped.

## How the recommendations work

**Player value** (expected fantasy points per game, configurable scoring):

```
value = 0.6 · recent + 0.4 · season
recent/season = 0.6 · expected points (xFP) + 0.4 · actual points
```

Expected points come from [ffopportunity](https://ffopportunity.ffverse.com) and measure
*opportunity* (targets, carries, air yards, red-zone usage), which is more stable week to week
than actual points. "Recent" covers the last 3 NFL weeks; bye weeks are neutral, missed games
count as zero. Kickers, D/ST and unmapped rookies fall back to ESPN's projection.

| Output | Logic |
|---|---|
| **Start/Sit** | Optimal lineup (greedy, exact for QB/RB/WR/TE/FLEX) on ESPN's weekly projection; OUT/IR never started. Each player shows this week's game (`vs MIA`, `@ BUF`, `BYE`) from the nflverse schedule; the dashboard pairs every START with the SIT it replaces ("Start Kelce over Fannin (bye) +16.1 pts") |
| **Waiver** | Free agents worth more than the player they would replace: the weakest available player at the same position who doesn't start this week, or the weakest bench player if nobody at that position can be released. Numbers: `lineup_gain` (change of the optimal starting lineup per week; 0 = depth only), `ros_gain` (rest-of-season points, added minus dropped player) and `upgrade` (value difference). Sorted by impact: `lineup_gain`, then `ros_gain`; source confidence only breaks ties |
| **Drop** | Bench players (outside the value-optimal lineup) that the best free agent at their position beats. Players recommended to start this week are never suggested, so start/sit and drop advice cannot contradict each other |
| **Trades** | Brute-force search over all 1-for-1 swaps with every team; keeps only trades that improve **both** optimal lineups, ranked by the smaller of the two gains. Each idea also shows the rest-of-season points gained and both players' long-term scores |
| **Matchup** | Both teams' projection as set and optimized, plus the win chance for both cases |
| **Long-term score** | Is a player worth it for one week or for the rest of the season? Fitted and backtested model, see below |
| **Playoff odds** | Monte Carlo (10,000 runs) of the remaining regular season, see below |
| **Playoffs** | Bracket (seeds final or "if the season ended today"), decided games with scores, next games with win chances, and every team's chance to reach each round and win the title |
| **Live** | During games: score, points per starter, live projection and live win chance, straight from ESPN, see below |

### Long-term score (rest of season)

The weekly value is a hand-weighted average; it answers "who helps me now". The long-term
model (`pipelines/outlook.py`) answers "whose production lasts" and is **fitted and
backtested** instead:

```
ros_ppg = b0 + b1·xFP_recent + b2·points_recent + b3·xFP_season + b4·points_season
```

- Features as of week W: expected (xFP) and actual points, last 3 weeks per team game and
  season to date per game played. Target: actual points per team game in weeks W+1 … W+4
  (missed games count as zero, so injury risk is part of the target).
- One least-squares model per position. Backtest: fitted only on the previous season
  (`HISTORY_SEASONS`, loaded by the extract step) and scored on the current season, out of
  sample, against two baselines: last-3-weeks points ("hot hand") and the weekly value formula.
  The live model is then fitted on all completed weeks of both seasons.
- `ros_points` = `ros_ppg` × remaining games of the player's NFL team until the last fantasy
  week (byes excluded; default: regular season + playoff rounds).
- **Long-term score** 0–100 = percentile of `ros_points` among all league players at the
  position. ≥ 60 = long-term, 35–59 = situational, < 35 = short-term.
- **Trend** = `ros_ppg` / last-3-weeks points: rising (≥ 1.1), steady, cooling, spike (< 0.65).

At the time of writing the model beats both baselines overall (mean absolute error 3.9 vs. 4.5
pts/g for "hot hand" and 4.2 for the weekly value) and for RB, WR and TE, but not for QB. The
trend labels hold up: players flagged as a spike scored 45 % of their recent output over the
next 4 weeks (predicted 60 %). The dashboard shows the current backtest, the label check and
the coefficients under "How the long-term score works".

### Playoff simulation

Weekly team score ~ Normal(μ, σ):

- **μ** = 50 % value of the optimal lineup (player model) + 50 % actual average score so far
- **σ** = week-to-week spread of a team's score around its *own* mean, pooled over all teams
  (min. 12 points). The spread *between* teams is already in μ; counting it again in σ would
  pull every team's odds toward the middle.
- **Current week:** μ is each team's optimal lineup projected by ESPN for this week (every
  team is assumed to set its best lineup), because that projection knows byes and injuries.
- Standings by wins, tie-breaker points for.

**Win chance** of a single game uses the same model: P(A beats B) = Φ((μ_A − μ_B) / (σ·√2)).
The dashboard shows it for this week's matchup (lineups as set and both optimal) and for every
remaining game (`gold.schedule_outlook`), so matchup odds and playoff odds never contradict
each other.

Trade ideas are re-simulated with the same seed and number of runs (common random numbers).
The only difference to the base run is the trade's effect on both teams' μ, applied in full
from next week on because a trade changes *future* strength (this week's lineups are set). So "playoff odds before" equals the playoff table
exactly, and the before → after delta is the trade, not simulation noise.

Why the numbers differ from ESPN's: ESPN's method isn't documented; this model uses its own
player values, the blend above and the league's actual score spread. The playoff table shows
each team's expected weekly score, so the inputs behind every percentage are visible.

### Scouting any team

All team-specific gold tables (`start_sit`, `matchup`, `waiver_targets`, `drop_candidates`,
`trade_ideas`, `schedule_outlook`) are computed for **every team in the league** and carry a `team_id` column.
The dashboard's team selector only filters, so this week's opponent gets the same analysis as
my own team: their optimal lineup, which free agents they should target (and might take before
me), which trades would help them, and their playoff odds. Columns prefixed `my_` are from the
selected team's perspective. A scouting view is bookmarkable via `?team=<team_id>`.

### Cross-checking with independent sources

Every waiver, drop and trade recommendation is checked against three sources that know nothing
about the model. Each casts a vote: agrees, disagrees, or no data.

| Source | Signal | Waiver vote "agrees" if… | Join |
|---|---|---|---|
| FantasyPros ECR (weekly, via DynastyProcess) | expert consensus rank + projection | free agent ranks above the player he replaces | `fantasypros_id` |
| Sleeper trending | adds/drops across all Sleeper leagues (24 h) | ≥ 1,000 adds and more adds than drops (disagrees: ≥ 1,000 drops and more drops than adds; not trending = no vote) | `sleeper_id` |
| FantasyCalc | trade value from real trades | free agent's market value is higher | `espnId` |

The model counts as one vote, so `3/4 agree` = model + 2 of 3 sources. Confidence:
**high** (≥ 2 external votes, ≥ 2/3 agree), **medium** (≥ 1/2), **low**, **unconfirmed** (no
source has a vote). FantasyPros' weekly rankings leave out players on bye; a missing rank for
that reason is no vote rather than "ranked last". Start/sit gets a
second lineup from FantasyPros' weekly projection ("experts agree/differ"); trades get a
FantasyCalc market check: fair (within ±15 % of the higher value), favors you or favors them.

Every source is optional: if one fails, the pipeline loads an empty table, logs a warning and
the votes show "no data"; the dashboard footer lists which sources delivered data in the
current run. FantasyPros rankings older than 8 days are ignored (they describe a past week);
its RB/WR/TE pages are PPR-based. Sleeper asks for attribution when its trending data is used
(see the dashboard footer).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make pipeline          # extract → dbt build → outlook → recommend → monte carlo
make app               # streamlit run app/streamlit_app.py
```

No ESPN access or want to demo? `make demo` builds the same pipeline on a generated league
drafted from real nflverse players.

Individual steps:

```bash
uv run python -m pipelines.extract_load            # add --mock-espn for the demo league
uv run dbt build --project-dir dbt --profiles-dir dbt
uv run python -m pipelines.outlook                  # long-term model: fit + backtest
uv run python -m pipelines.recommend
uv run python -m pipelines.monte_carlo
uv run pytest                                       # unit tests
RUN_INTEGRATION=1 uv run pytest -m integration      # live ESPN contract test
```

## Configuration

All settings are environment variables (defaults in `pipelines/config.py`):

| Variable | Default | |
|---|---|---|
| `ESPN_LEAGUE_ID` | `436700` | |
| `NFL_SEASON` | current season | detected via nflreadpy; set only to rebuild a past season |
| `MY_TEAM_NAME` | `Show me your TDs` | or `MY_TEAM_ID` |
| `SCORING` | `ppr` | `ppr`, `half`, `std` (used by dbt and Python); must match the league's scoring |
| `ESPN_S2`, `ESPN_SWID` | – | only for private leagues (GitHub secrets for the pipeline, Streamlit secrets for live scores) |
| `SLEEPER_MIN_ADDS` | `1000` | adds (or drops) in 24 h that count as a Sleeper vote |
| `HISTORY_SEASONS` | `1` | previous seasons loaded as training data for the long-term model |
| `FANTASY_LAST_WEEK` | regular season + playoff rounds | end of the rest-of-season window |

`python -m pipelines.extract_load --skip-sources` runs without the second-opinion sources.

## Deployment

- **Pipeline:** `.github/workflows/pipeline.yml` runs daily (and on demand), installs the exact
  versions from `uv.lock`, executes tests and the full pipeline, and commits the refreshed
  `data/gold/*.parquet` (rebasing first if `main` moved during the run). The DuckDB file
  itself is rebuilt each run and not committed.
- **Dashboard:** [Streamlit Community Cloud](https://streamlit.io/cloud) → main file
  `app/streamlit_app.py` (dependencies from `app/requirements.txt`). It redeploys on every
  commit, so new data appears automatically.

### Playoffs and title odds

Every simulated season from the playoff simulation is played on through a fixed bracket
(`bracket_order`: 1 vs 4 and 2 vs 3; with 6 teams seeds 1 and 2 have a bye and meet the
winners of 4/5 and 3/6). Each playoff game is one draw from the same weekly model; a two-week
round (ESPN setting) uses `2·μ` and `√2·σ`. Once the regular season is over, ESPN's own seeds are
used, and decided playoff games count as they happened (a tie goes to the higher seed).
`gold.playoff_bracket` holds the bracket as it stands, `gold.playoff_rounds` each team's chance
to reach every round, `gold.playoff_odds` adds `bye_pct`, `final_pct` and `champion_pct`.

### Live scores

The pipeline runs once a day, live points change by the minute. So the live section
(`app/live.py`) is the one part of the dashboard that calls ESPN itself: once a minute at most,
cached for all viewers, rerunning on its own (`st.fragment`) without reloading the page. If ESPN
can't be reached, only this section shows a notice. It is hidden for the demo league.

- **Live projection** = points so far + the part of each starter's ESPN projection still to
  be played. ESPN's API doesn't report the game clock, so a running game counts as played in
  proportion to the time since kickoff.
- **Live win chance** uses the weekly model with each team's spread shrunk to the share of its
  projection still open: `sd = σ · √share_left`. At the first kickoff it equals the weekly win
  chance, when all games are final it is 0 or 100 %.
- Private leagues: set `ESPN_S2` and `ESPN_SWID` as Streamlit secrets.

## Data quality

dbt tests cover uniqueness and nulls on every key, referential integrity (rosters → teams),
accepted values (matchup outcomes, player status, ranking positions), unique player-week grain,
and a warning test for unmapped rostered players. ESPN data is conformed to a fixed schema at
load time, so an empty API response still yields the columns dbt expects.
`tests/test_espn_contract.py` checks every ESPN attribute the pipeline reads against the live
(unofficial) API: `RUN_INTEGRATION=1 uv run pytest -m integration`.

## Known limitations

- The scoring format is set manually (`SCORING`), not read from the ESPN league settings.
- FantasyCalc values are requested for 1-QB leagues (no superflex).
- The weekly value is a weighted average; only the long-term model is fitted. Neither adjusts
  for opponent defenses yet.
- The long-term model can't see depth-chart changes: a backup who only plays while the starter
  is injured looks durable until the starter returns. It is trained on one previous season and
  doesn't beat the simple baseline for QBs.
- FantasyPros votes use this week's ranking, while waiver and drop decisions are about the rest
  of the season.
- Win chances assume normally distributed scores with the same σ for every team.
- Live: progress of a running game is estimated from the time since kickoff, not the game clock.
- Trades are 1-for-1 only and judged by playoff odds; after the regular season (usually past
  the trade deadline anyway) they show no playoff effect.
- The bracket assumes ESPN's standard fixed bracket without reseeding.

## Roadmap

- [ ] Use the fitted long-term model for weekly values too, more training seasons
- [ ] FantasyPros rest-of-season rankings instead of weekly ones (if DynastyProcess has them)
- [ ] Matchup adjustment (defense vs. position) for player values
- [ ] 2-for-1 trades and playoff-weeks-weighted trade value
- [ ] Move gold exports to S3 and read them with DuckDB `httpfs`
- [ ] Incremental loads with history (snapshot rosters per week)

## Data sources

- [nflverse](https://github.com/nflverse) via [nflreadpy](https://github.com/nflverse/nflreadpy)
- [ffverse / ffopportunity](https://ffopportunity.ffverse.com) and the
  [DynastyProcess ID crosswalk](https://github.com/dynastyprocess/data)
- ESPN Fantasy via [espn-api](https://github.com/cwendt94/espn-api) (unofficial, may break)
- [FantasyPros](https://www.fantasypros.com) expert consensus rankings via DynastyProcess
- Trending data from [Sleeper](https://docs.sleeper.com)
- [FantasyCalc](https://fantasycalc.com) trade values (public endpoint, not officially documented)

Recommendations are heuristics, not guarantees.
