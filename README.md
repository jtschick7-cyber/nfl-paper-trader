# 🏈 NFL Paper Trader & Multi-Model Forecasting Pipeline

A free paper-trading pipeline that prices NFL point spreads against live sportsbook odds, records opening and closing lines, measures closing line value (CLV), and compares several models side by side in Google Sheets. Everything runs on GitHub Actions (free for a public repo), the Google Sheets API and the free tier of The Odds API.

---

## 📌 Models

One model places paper bets; the others are logged in shadow tabs and graded on the same games so they can be compared before any of them is promoted.

| Model | Features | Margin & probability | Tab |
| :--- | :--- | :--- | :--- |
| **v1 (live)** | Rolling points scored/allowed, margin, rest | Ridge margin → key-number cover probability (uncalibrated) | `Master_Bets` |
| **v2 (shadow)** | Elo ratings, rest differential, divisional flag | Ridge margin → key-number cover probability → logistic calibration | `V2_Shadow` |
| **v3 (shadow)** | v2 + `nflverse` pass/rush EPA, success rate, early-down EPA | Constrained ridge → **price-consistent market anchor** → key numbers | `V3_Shadow` |
| **v4 (shadow)** | v3 + point-in-time QB starter shocks and turnover-luck regression | Constrained ridge → **price-consistent market anchor** → key numbers (totals-conditioned σ) | `V4_Shadow` |

v3 and v4 are trained on 2012–2025 (`src/train_model_v3.py`, `src/train_model_v4.py`).

### Price-consistent market anchor for v3/v4 (`src/price_anchor.py`, R5)
The closing spread predicts margins better than any of the box-score models, so v3/v4 treat the market as the prior and move off it only as far as the model's disagreement has predicted ATS results out of sample. The prior is the line **and its price**:

`mu = m* + beta * (model_mu - m*)`, where `m*` is the mean margin at which the key-number engine's no-push home cover probability at the offered line equals the de-vigged market probability of the two prices.

With no model disagreement the model's probability is therefore the market's, and the edge against break-even is about minus half the vig at any line and price: a plus price alone can no longer make a pick. There is no logistic calibrator for v3/v4 (`calibrator = ("identity", None)`); `beta` is the shrinkage. `fit_calibrator` still runs on the walk-forward data as a diagnostic, and its slope and standard error are stored in the artifact (`calibrator_diagnostic_slope`, `calibrator_diagnostic_se`).

`beta` is the no-intercept OLS slope of `margin - m*` on `model_mu - m*` over walk-forward predictions, clipped to [0, 1]; sigma is the standard deviation of `margin - mu` on the same rows (m* depends on sigma, so the two are iterated). The alternative, disagreement measured against the line (variant B), fitted the 2014–2025 walk-forward backtest no better, so the artifacts use variant A (`anchor_variant`). The current artifacts have beta ≈ 0.02 (v3 0.021, standard error 0.070): v3 needs about 67 points of disagreement on a dead number at −110 before it clears 2%, and it passes on almost every game. That is the honest outcome: the models are not yet showing an edge the market misses.

Artifacts without an `anchor` field (v2, and v3/v4 before R5) use the old line anchor (`mu = -home_line + beta * (model_mu + home_line)` in `src/market_blend.py`) followed by their logistic calibrator; `src/decision.py` keeps that path unchanged for their rows.

### `no_edge` calibrator (`src/model_v2_core.py`)
v2's logistic calibrator is fit on out-of-sample cover outcomes. If its slope comes out zero or negative (raw probabilities carry no or inverted information), the model is flagged `no_edge` instead of being given a forced positive slope; every probability is then 0.5 and the model makes no picks. v3/v4 no longer apply a calibrator (see above); for them the same fit is only a stored diagnostic.

### Edge and staking
Edge is the calibrated cover probability minus the break-even probability of the price actually taken (vig included), so a positive edge means positive expected value. `Master_Bets.edge` is on that break-even scale only for rows written from 2026-11-02; older rows were written against the no-vig probability and are not recomputed. Picks need `MIN_EDGE_THRESHOLD` (2%); edges above `MAX_AUTO_EDGE` (10%) are sent to manual review rather than auto-bet. Key-number push weights (3, 7, 6, 10, …) are in `src/key_numbers.py`.

v1 bets flat stakes on at most `MAX_PICKS` (5) picks **per week**: each run may add only `MAX_PICKS` minus the picks already recorded for that week, highest edge first.

### Decision window (`src/decision_window.py`)
A game is decided only in the run where it is **decidable**: its week is the smallest week that still has a game kicking off after now, it kicks off within 7.5 days, and every current-season game that kicked off more than 5 hours ago has a final score. If a score is missing, the run captures nothing and picks nothing and a later run retries. Opening capture (on an Odds API response no more than 30 minutes old), v1 picks and the v2–v4 shadow evaluations all happen in that run. v1 picks a game only if its opening line was captured within `PICK_MAX_LINE_AGE_MINUTES` (90); an older line means the decision moment has passed. Each capture records `opening_book`, `opening_quote_at` and `decision_regime = in_week`; each pick records `pick_made_at`. Rest days count from each team's latest scheduled game, played or not. Rows with a blank `decision_regime` (and rows marked `lookahead`) were decided under the old timing, against openers up to ~10 days old, and are reported separately.

### 🛡️ Pre-bet safeguards (`src/injury_guard.py`)
- **Reverse line movement**: lines moving ≥ 1.5 points against the pick side are suppressed and flagged `RLM_ALERT` at close.
- **Model–market divergence**: a model margin more than 7 points from the line is treated as an unmodeled injury or weather shock and not auto-bet.

### Promoting a shadow model to live
A shadow model (v2, v3 or v4) replaces v1 only if all of these hold at a weekly checkpoint (after the Tuesday scorecard):
1. **Sample:** at least **40 graded bets with a recorded close**, across at least **6 different weeks**.
2. **Beats the close:** **Avg CLV Fair Prob ≥ +0.5%** over all those bets.
3. **Holds up week to week:** Avg CLV Fair Prob is positive in **at least 60% of the weeks** it bet.
4. **Beats v1:** its Avg CLV Fair Prob is at least **0.5 points higher than v1's** over the same weeks.
5. **Profit is reported but not required.** At 40 bets it's mostly noise.
6. **Timing:** if two models qualify, the one with the higher Avg CLV Fair Prob wins. The switch happens at the next Tuesday run, never mid-week, and the date and numbers get recorded here.

Only the scorecard's **in-week** block counts: v1 bets with `decision_regime = in_week`, and shadow rows logged from 2026-11-03 00:00 UTC for games decided in-week. Look-ahead v1 picks and older shadow rows are shown in a separate **Legacy (excluded from promotion)** block.

**Avg CLV Fair Prob** (price-aware) is the fair probability of the ticket at the close minus its fair probability when taken. The closing home line and its de-vigged price at the primary book fix the market's mean margin (`market_implied_mean` in `src/key_numbers.py`); the ticket's no-push cover probability under that mean is compared with the de-vigged probability of the price taken. It uses the single-book close (`closing_line`, `closing_odds`, `closing_away_odds`) because the consensus line has no price; a bet without closing prices falls back to the line-only number. The scorecard shows its standard error next to it.

**Avg CLV Win Prob** (line only) is the average change in cover probability between the line taken and the closing line, ignoring price; it is kept for comparison and is not used by any promotion condition. For condition 3, the scorecard's **Weekly Avg CLV Fair Prob** table shows each model's Avg CLV Fair Prob by week and its positive weeks (`Weeks +`); only weeks with at least one bet that has a recorded close count.

**How much 40 bets can tell you.** The per-bet CLV has a standard deviation of about 5.5 points, so the standard error of a 40-bet average is about 0.9 points: 40 bets cannot separate a true +0.5% from zero. Read conditions 2 and 4 together with the SE column; the thresholds themselves are the owner's call and have not been changed.

### Raw-lean tracking (evaluation only)
The shadow models almost never clear the 2% edge, so their bets say little. The **raw lean** can be graded on every game: `raw_lean_pts = raw_mu_home_margin - market_mu`, where `raw_mu_home_margin` is the model's margin before `blend_margin` (v2's ordinary margin) and `market_mu = -home_line`. Positive leans home; `raw_lean_side` is `HOME`, `AWAY`, or blank at exactly 0. It is never taken from `v*_best_side`, which follows price and line number and disagrees with the lean on most v3/v4 rows.

The scorecard's **Raw lean CLV** section (below the slate on `Model_Scorecard`) tickets the lean side at the row's opening line and price, on each model's first row per game with a recorded close, and grades it with Avg CLV Fair Prob (line-only where closing prices are missing; the fallback count is shown). Per model, for all leans and for |lean| ≥ 1.5 points: games, mean, SE, t, share positive, mean lean, and two baselines on the same games, **always home** (with the paired difference, its SE and t) and **always underdog** (pick'em skipped; since 2026-12-10 also the paired Lean − Dog difference, SE and t, appended as the last three columns). Models are not summed: their leans share features. A legacy block below does not count.

Below it, **V1 vs always-underdog** (descriptive, added 2026-12-10) sets v1's in-week picks beside the underdog ticket at the same line and opening prices: v1's Avg CLV Fair Prob, how many picks were the underdog, and the paired difference with SE and t, plus the always-underdog average over every in-week game with a close. Underdogs gained in-week in 2026, so a dog-heavy pick list beats the close partly for that reason alone.

> **Raw-lean test, registered 2026-11-13.** Primary: v3, all in-week leans, price-aware CLV. The lean carries information if, with at least 100 graded lean-games, the mean paired difference against the always-home baseline has t ≥ 2. Everything else in the raw-lean section (v2, v4, the ≥ 1.5-point cut, the always-underdog comparison) is descriptive and decides nothing. No change to β, the 2% threshold or the live model is made from this table during the 2026 season; a pass means the model earns a re-fit in the offseason.

Accepted by the owner as written on 2026-11-14. About 109 regular-season games remained when it was written, so this season can show an effect of roughly a point or more, not half a point. Over 2012–2025 the v3 raw lean covered 49.8% against the close (n = 2,974); what this measures is whether the lean predicts the move from the in-week open to the close.

---

## 📊 Google Sheet

1. **`Master_Bets`**: the live ledger. Opening lines, v1 picks, closing lines, scores, CLV and units.
2. **`V2_Shadow`**, **`V3_Shadow`**, **`V4_Shadow`**: shadow evaluations for each model.
3. **`Model_Scorecard`**: side-by-side record, units, ROI, CLV beat/tie/lose shares (each over all bets with a close, so they sum to 100%), average CLV in points, in win probability and price-aware (with its standard error), plus the active-slate head-to-head matrix. An in-week block (the promotion sample) comes first and a legacy block below it. Each model is graded on its **first** logged decision per game within each block. "Guard suppressed" counts only `SUPPRESS_DANGER` rows whose edge cleared `MIN_EDGE_THRESHOLD`; the loggers now record `PASS` below the threshold whatever the guard says.

Shadow tabs end with `artifact_id` (training span plus the first 8 hex characters of the `.pkl` sha256, e.g. `v3_2012-2025_1a2b3c4d`) and `decision_regime`, then (R3) `raw_mu_home_margin`, `raw_lean_pts`, `raw_lean_side`, written to 4 decimals. Rows logged before R3 were filled by `src/backfill_raw_leans.py`: v2 copies `mu_home_margin`; v3 and v4 invert the blend with the artifact's β; pre-fix v3 rows (`sigma` 13.2147) are skipped; v4 logged `mu` to 2 decimals (±0.12 pts), so its side is left blank where the logged deviation from the market is under 0.01. Loggers add missing header cells with `ensure_tab_headers` (`src/sheet_utils.py`), which appends to an existing header row but never rewrites it and stops if the row is not a prefix of the expected headers.

### Closing line and CLV columns (`Master_Bets`)
| Column | Meaning |
| :--- | :--- |
| `closing_line` | Home closing spread at the primary book (DraftKings, then FanDuel, then the next book in `BOOK_PRIORITY`) |
| `closing_odds` / `closing_away_odds` | Closing price on the home and away side at that book |
| `closing_consensus_line` | Median home closing spread across every book in the Odds API response |
| `closing_captured_at` | Timestamp of the market update that was captured |

The scorecard's CLV uses `closing_consensus_line` when present (one book's number is noisy) and falls back to `closing_line`. CLV is reported in points and as the change in cover probability using key-number push weights, so moving off 3 counts for more than moving between dead numbers. New columns are created by `src/ensure_away_odds_columns.py` during the Tuesday run.

`Master_Bets.clv_points` is written at close and settle time and is not recomputed; where it differs from the scorecard, the scorecard is authoritative.

---

## ⚙️ GitHub Actions workflows

| Workflow | When (UTC) | What |
| :--- | :--- | :--- |
| `tuesday_opening.yml` | Tue 15:17, 18:17, 23:17; Wed/Thu 18:17 | Schedule, then for the current decision week only (see **Decision window**): opening lines, v1 picks, v2–v4 shadow logs; scorecard. Later runs in the week only act if an earlier one stopped for missing results |
| `closing_line_monitor.yml` | Gameday cron (Wed–Mon) | **Self-pacing closing loop** (below), then scorecard if settled bets got a close |
| `props_capture.yml` | Worker, with the closing crons; backup Thu/Fri 16:47 | P1: self-pacing `player_receptions` open and close capture per game into `odds-data` `props/` (no Sheet access; `probe` input spends 1 credit) |
| `midweek_snapshots.yml` | Worker, with the weekday closing cron; backup Wed/Thu/Sat 17:47 | One extra game-odds snapshot (same request, about 2 credits) on Wed/Thu/Sat from 17:30, self-gated to one a day, into `odds-data` `snapshots/` for P2 (`notes/midweek-snapshots.md`; no Sheet access) |
| `nightly_results.yml` | Daily 05:17 | Catch up missed closes from cached snapshots, settle results, scorecard |
| `v2_shadow_logger.yml`, `v3_shadow_logger.yml` | Manual | Re-run the shadow loggers |
| `migrate_lookahead_openers.yml` | Manual, one-off | R1 migration: move look-ahead openers for a later week out of the opening columns (dry run unless `apply` is ticked) |
| `backfill_raw_leans.yml` | Manual, one-off | R3: fill the three raw-lean columns on existing shadow rows where blank (dry run unless `apply` is ticked) |
| `ci_tests.yml` | Push / PR to `main` | `pytest tests/` |

### On-time starts (`external_trigger/`)
GitHub's `schedule:` triggers start hours late and skip firings, so a Cloudflare Worker calls `workflow_dispatch` for the nightly, Tuesday and closing workflows at fixed UTC times. The GitHub crons stay as a backup; duplicate starts are safe. Setup and schedule: [`external_trigger/README.md`](external_trigger/README.md).

### Self-pacing closing loop (`src/closing_loop.py`)
GitHub drops most dense cron triggers on busy days, so the closing monitor does not rely on a fixed cadence. Whichever cron run fires first stays alive (up to `CLOSING_LOOP_MAX_MINUTES`, default 320) and sleeps until fixed leads before each kickoff (`CLOSING_WAKE_LEADS`, default 45 and 10 minutes), capturing then. `src/capture_closing.py` captures any missing close 240–2 minutes before kickoff and upgrades an early capture once inside the last hour, after inactives. Games missed entirely are recovered by the nightly run from pre-kickoff snapshots in the odds cache.

A capture is refused once the odds feed's own `commence_time` has passed, and the cache recovery ignores quotes taken after it, so a wrong kickoff in the Sheet cannot record an in-play line as the close.

### Kickoff times (`src/fetch_schedule.py`)
The first step of the Tuesday workflow (Tue/Wed/Thu runs) syncs `kickoff_time` for rows that are still `PENDING` or `OPEN_CAPTURED`. nflverse has the official time but can miss a moved game until after it is played, so the Odds API's free `/events` list overrides it when the two are more than 30 minutes apart. If the feed cannot be read, existing kickoff times are left as they are and the log shows a `WARNING`.

### Concurrency
Sheet writes address rows by position, so the short writers (Tuesday, nightly, v2/v3 loggers and the closing workflow's scorecard job) share the `sheet-writer` concurrency group and never overlap. The hours-long closing loop keeps its own group: GitHub keeps only one pending run per group and cancels it when a newer one queues, so a loop inside `sheet-writer` would let the next closing cron cancel a Tuesday or nightly run waiting behind it. Instead, before writing, the loop re-reads the `game_id` column and drops any update whose row no longer holds the game it read.

### Durable odds snapshots
Every Odds API fetch is saved as a timestamped snapshot in `data/odds_cache/snapshots/`, which lives only in the Actions cache (pruned to 72 hours, evicted after 7 idle days). The Tuesday and closing workflows run `scripts/push_odds_snapshots.sh`, which gzips new snapshots into the orphan **`odds-data`** branch under `snapshots/YYYY/MM/`. `props_capture.yml` archives player-prop snapshots the same way under `props/YYYY/MM/` (`scripts/push_prop_snapshots.sh`, read with `src/props/load_prop_archive.py`). `main` never carries them. To read them:

```bash
git fetch origin odds-data && git worktree add ../odds-data origin/odds-data
```

---

## 🛠️ Local development

Python 3.12 (dependencies are pinned in `requirements.txt`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/
```

Useful commands:

```bash
python -m src.build_features          # refresh EPA feature caches
python -m src.train_model_v4          # retrain v4 (constrained ridge + price-consistent anchor)
python -m src.backtest_production     # walk-forward backtest of the live shadow rule (v3; --model v4; --anchor line|price|all)
python -m src.backtest_epa --test-seasons 2024 2025   # older backtest; does not model the live rule
python -m src.compare_models          # rebuild the scorecard
```

Backtests are walk-forward with no lookahead. Small high-edge subsets from past backtests were too small to mean anything and are no longer quoted here.

`src/backtest_production.py` (R4) tests the rule the shadow loggers actually run. Both share `src/decision.py` (anchor and β, key-number probabilities, calibrator where the artifact has one, break-even edge). Each test season (2014–2025) gets its own ridge, β, σ and calibrator fitted on earlier seasons only, and every game is also re-run with zero model disagreement, so a pick that comes from the price or line number alone shows up. It uses nflverse closing lines and prices, so it tests the rule against the close, not the in-week opener. Its report and `data/backtest_production_<model>_<anchor>_*.csv` are the baseline any model or rule change must beat. `--anchor line` reruns the pre-R5 rule, `--anchor price --variant A|B` the price-consistent anchor (the default is the live rule), `--anchor all` all three. `src/backtest_epa.py` and `src/backtest_model.py` do not model the market blend or the break-even edge, so they do not test the production rule.

Judge a model change on both: the production backtest first, then the live scorecard's CLV, which needs far fewer bets than win rate to separate skill from noise.

---

## 🔒 Cost and secrets
- **Free**: The Odds API free tier (500 calls/month) with a 12-hour cache for openers and a short cache for closes; GitHub Actions minutes are free for public repos; Google Sheets API is free.
- **No secrets in code**: `GSHEET_CREDENTIALS`, `SPREADSHEET_ID` and `ODDS_API_KEY` come from GitHub Actions secrets.
- `nfl_data_py` is archived upstream in favour of `nflreadpy`; it is pinned at 0.3.2 (the last release that allows pandas 2) until a migration.
