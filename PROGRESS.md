# Progress

## Current state

- **Branch:** `claude/dec10-review` (owner merges). PRs #14–#39 are merged on `main`.
- **2026-12-10 review:** all scheduled runs 11-26 to 12-10 worked; weeks 12–13 settled, week 14 open (5 picks). `ballybet` posted props in all 28 week-13 files, so P1 runs with 10 posting books. Log entry below.
- **This PR:** two descriptive scorecard additions (Lean − Dog columns; a "V1 vs always-underdog" block, last on `Model_Scorecard`); prop grading voids a player with no row for the game who is on one of its teams this season (`void_inactive`); owner decision 6: Phase 3's final 2026 report also runs on `eval-2026-final`.
- **Next task:** none queued. After merge, read `Model_Scorecard` after the next Nightly Results run: the new block and columns should appear below the raw-lean tables. Then the owner's next roadmap item.
- **Weekly re-runs (descriptive, never stop early):** after `git fetch origin odds-data` and `python -m src.regular_season --fetch`: `src.topdown_replay` (Phase 3, 58 of 100 flagged offers, 30 of 40 games on 12-10), `src.topdown_v2` (P2, 13 of 80 offers, 8 of 35 games; inconclusive expected), `src.props.topdown_props` (P4, 55 of 150 offers, 24 of 30 games, z −0.50).
- **Calendar:** Jan 1–3 first January props_capture log shows the regular-season window; week 18 settle (~Jan 10–11): tag `eval-2026-final`, run the final Phase 3, P2 and P4 reports on it (`--season-settled` where the CLI has it), grade R3, retire v4 unless R3 favours it.
- **Off-season:** v3 retrain (`split_neutral_teams`), nflreadpy migration, Phase 4.
- **Owner decisions in force:** plan README decisions 1–6. v4 shadow-logs to season end; no historical prop odds bought; P2/P4/Phase 3 gates regular-season only.
- **Still to see live:** a SUPPRESS_DANGER row (|raw lean| >= 7 pts and an edge above the threshold); `Model v3 [<artifact_id>]` lines (only after a retrain).

## Task queue

| Task | Spec | Status |
|---|---|---|
| R1 decision timing | `notes/implementation-plan/R1-decision-timing.md` | done (PR #14), live check passed 11-24 |
| R2 scorecard hygiene | `notes/implementation-plan/R2-scorecard-hygiene.md` | done (PR #15), live check passed 11-24 |
| R3 raw-lean tracking | `notes/implementation-plan/R3-raw-lean-tracking.md` | done (PR #16), backfilled 11-14, live check passed 11-24 |
| R4 production backtest | `notes/implementation-plan/R4-production-backtest.md` | done (PR #17) |
| R5 price-consistent anchor | `notes/implementation-plan/R5-price-consistent-anchor.md` | done (PR #18), live check passed 11-24 |
| Audit Phase 1 safety fixes | owner's audit, Phase 1 row | done (PR #19), live check passed 11-24 |
| Audit Phase 2 feature study | `notes/phase2-feature-study.md` | done (PR #20) |
| Audit P0-7 v4 QB shock + v4 study | `notes/p0-7-v4-qb-study.md` | done (PR #21) |
| Audit Phase 3 market consensus | `notes/phase3-market-consensus.md` | offline replay done (PR #22), live tab held; weekly re-run; final 2026 report on `eval-2026-final` (decision 6) |
| P1 prop archive capture | `notes/implementation-plan/P1-props-capture.md` | built and merged 11-24 (PR #26); Worker redeployed, probe done (run 45488926007); first open/close 11-25 (GB @ LA); book swap 11-26 (PR #37); live check passed 12-02; `fanatics`→`ballybet` 12-02 |
| P2 top-down v2 (spreads + totals) | `notes/implementation-plan/P2-topdown-v2.md` | built 11-24 (`notes/p2-topdown-v2.md`); weekly re-run, gate pending |
| P3 totals kill test | `notes/implementation-plan/P3-totals-kill-test.md` | done 11-24: KILL (`notes/p3-totals-kill-test.md`); bottom-up totals closed |
| P4 prop scanner | `notes/implementation-plan/P4-prop-scanner.md` | built 11-24 (`notes/p4-prop-scanner.md`); weekly re-run, gate pending |
| Mid-week game-odds snapshots | owner answer to the P2 owner question (11-24); `notes/midweek-snapshots.md` | built and merged 11-24 (PR #33); Worker redeployed 11-24; first snapshot 11-25 17:30 UTC |
| P5 receptions model | `notes/implementation-plan/P5-receptions-model.md` | P5a done 11-24: Stage A **FAIL** on calibration (`notes/p5a-receptions-stage-a.md`); Step 5 closed, no P5b |

## Log

### 2026-12-10: two-week review; underdog baselines; inactive props void; Phase 3 final source

- Runs 11-26 to 12-10: 193, all succeeded except the 11-28 Nightly Results 404 (fixed by #38) and two Sunday 15:30 closing-loop dispatches (11-29, 12-06) cancelled in the queue by a newer run; every Dec 6 close landed at T-10 to T-11.
- Weeks 12–13 settled; v1 in-week 3-6-1, −3.18u, CLV beat 80%, Avg CLV Fair Prob +3.23% ± 1.31%. Week 14 opened 12-08 with 5 picks (4 underdogs). Credits: 417 left on 12-10, about 70 a week.
- `ballybet` posted `player_receptions` in all 28 week-13 opens and closes; only 38% of its prices match BetRivers exactly, so it adds a distinct quote.
- New descriptive scorecard numbers (live Sheet dump, 12-10): v3 all leans − always-dog −0.28% (t −0.27); v2 −0.64%, v4 +0.10%. v1 − always-dog on the same 10 games +0.79% ± 0.79% (9 of 10 picks were underdogs); always-dog alone +1.08% over 30 in-week games. The registered R3 test (v3 vs always-home) is unchanged.
- `src/props/player_stats.py`: a name with no row in the game but exactly one player of that name on one of its two teams in the season's snaps is VOID (`void_inactive`), per P4's "no snap-count row" rule. The 7 "unmatched" players (Tee Higgins twice, Keon Coleman, …) are now voids; only Zonovan Knight (`no_stats_row`) stays listed. Gate numbers unchanged (close_ev based).
- Owner decision 6 (plan README; Phase 3 note): Phase 3's final 2026 report runs with `--source eval-2026-final`; if it is short of 100 / 40, it stays open into 2027 under the same rules. `src/topdown_replay.py` already takes `--source`, so no code change.
- Not pursued: a "props unders" test. All US Unders close at −5.0% EV and flagged Unders at −3.7% (flagged Overs +0.6%), so the +17u on Unders is outcome noise, not a priced edge.
- Weekly re-runs on 12-10 (table above in Current state). Older 11-24/11-25 log entries moved unchanged to `notes/archive/PROGRESS-2026-11-24-to-11-25.md`.
- No workflow, frozen file, model, threshold, Sheet write or Odds API call.
- Tests: true iff `pytest tests/ -q` reports 1879 passed (7 new).

### 2026-12-02: Tue/Sun live checks; `fanatics`→`ballybet`

- All workflow runs 11-28 to 12-02 succeeded (one 11-29 15:30 closing-loop dispatch cancelled with no job; the neighbouring runs covered it). Nightly Results green every night since PR #38.
- Tue 12-01 opening: "Schedule provider returned 272 games", 14 week-13 games opened, 5 auto-picks, 2 suppressed (outlier), 4 manual-review edges. Credits reset: 493 remaining.
- Week 12 fully settled, DEN @ PIT included; v1 picks 1-3-1. Closes landed T-10.4 to T-12.2 min. First graded in-week rows: the IN-WEEK DECISIONS summary (v1 5 bets) and in-week RAW LEAN CLV (16 lean-games) filled on the 12-01 scorecard.
- P1 Sunday part: all 11 Sun/Mon prop closes at k-25. `espnbet` and `hardrockbet` posted in all 11; `fanatics` in none. Swapped `fanatics`→`ballybet` in `_DEFAULT_BOOKS` (in P4's frozen `US_TARGETS`, so no P4 change; still 10 books, same credits; no Worker redeploy).
- Weekly re-runs: Phase 3 43 flagged offers on 24 events; P2 evaluation sample still 0 of 80 offers (watch); P4 pending at 28 of 150 offers, 13 of 30 games, drift rule met; 5 players ungraded (unmatched / no stats row, listed, never guessed).
- Tests: true iff `pytest tests/ -q` reports 1872 passed.

### 2026-11-28: schedule source fix; Sat P1 live check

- Nightly Results run 46111441456 failed: `nfl.import_schedules` reads `http://www.habitatring.com/games.csv`, now HTTP 404. The same 46-column file at `raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv` is current: 168 finals, DEN @ PIT 5–27 included.
- New `src/nflverse_schedule.import_schedules` has the same contract as the old call and tries GitHub first, with the old mirror as fallback. It is used by `update_results`, `compare_models.load_final_scores` (which had silently returned no scores on failure), `audit_state`, `fetch_schedule` and `model_utils._load_sched` (which returned an empty schedule in CI without a cache).
- No workflow, frozen file, model, Sheet or Odds API touched.
- P1 live check, holiday and Friday part: GB @ LA, the 3 Thanksgiving games and DEN @ PIT each have 1 open (captured at target) and 1 close (25–30 min before kickoff). All 11 Sun/Mon games have Friday 21:00 opens. Every file cost 1 credit, the Friday run cost 11, and 338 credits remain. No empty `bookmakers` file.
- In the same check, `williamhill_us`, `betus` and `mybookieag` posted nothing in all 16 files (PR #37 unmerged). NE @ LAC's open has 5 books and no Pinnacle.
- Closing loop: the holiday closes landed at T-10.4 to T-12.2 min (pass band T-10 to T-17). The mid-week job skipped Friday correctly; the 11-27 17:30 snapshot is the closing loop's.
- P4 descriptive run: 0 ungraded players across 613 graded rows (no name mismatches). Gate pending at 7 offers on 4 games; `drift_ok` met.
- Still to check: the Sunday/Monday closes (P1 "after the first Sunday").
- Tests: true iff `pytest tests/ -q` reports 1871 passed (8 new).

### 2026-11-26: first prop open/close, first mid-week snapshot, prop book swap

- GB @ LA (kickoff 11-26 01:00 UTC): `props_open_…_20261125T210000Z` (captured by the 17:30 run after sleeping to its 21:00 target, k − 240 min) and `props_close_…_20261126T003500Z` (21:30 run, k − 25 min). 1 credit each; remaining 390 after the open, 385 after the close.
- Players per book, open / close: Pinnacle 15/15, DraftKings 15/15, FanDuel 15/15, Bovada 15/15, BetMGM 13/13, BetRivers 12/11 (Over only), BetOnline 15 at the open and **absent at the close**. `williamhill_us`, `betus`, `mybookieag`: none in the probe, the open or the close.
- Owner decision (a) applied: `_DEFAULT_BOOKS` in `src/props/capture_props.py` swaps `williamhill_us`→`espnbet`, `betus`→`fanatics`, `mybookieag`→`hardrockbet`. Still 10 books (one region of billing) with Pinnacle; credit cost unchanged. All three new books are in P4's frozen `US_TARGETS`, so no P4 rule changes; P4's offshore class now has only Bovada in the capture list. A new test pins the list and checks every book is in a P4 class.
- `PROPS_BOOKMAKERS` overrides still win. No workflow or Worker change, so no redeploy.
- Mid-week snapshot (first real run): Wed 11-25 17:30 wake wrote `odds_20261125T173058Z` (30 events, 2 credits, 393 → 391). The 21:30 wake found it and skipped; the backup cron's late run at 01:11 UTC Thu was before the window and called nothing.
- Worker: owner redeployed on 11-24 after #31–#34 (version `916d228c`).
- Tests: true iff `pytest tests/ -q` reports 1863 passed, 1 skipped.
