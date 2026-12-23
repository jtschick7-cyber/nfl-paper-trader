"""Kickoff sync: the odds feed overrides nflverse for moved games (2026 week 11 and 17 cases)."""

from datetime import timedelta

import pandas as pd
import pytest

import src.fetch_schedule as fs


def ts(s):
    return pd.Timestamp(s, tz="UTC")


NOW = ts("2026-12-29 15:18")


def _game(game_id, gameday, gametime, week=17):
    _, _, away, home = game_id.split("_")
    return {"game_id": game_id, "season": 2026, "week": week, "gameday": gameday,
            "gametime": gametime, "home_team": home, "away_team": away}


def _event(away, home, commence):
    return {"id": f"{away}-{home}", "away_team": away, "home_team": home, "commence_time": commence}


# The four week 17 games as nflverse and the feed listed them on 2026-12-23.
SCHED = pd.DataFrame([
    _game("2026_17_WAS_JAX", "2027-01-03", "13:00"),
    _game("2026_17_KC_LAC", "2027-01-03", "13:00"),
    _game("2026_17_DEN_NE", "2027-01-03", "13:00"),
    _game("2026_17_PHI_SF", "2027-01-03", "20:20"),
    _game("2026_17_NO_ATL", "2027-01-03", "13:00"),
])
EVENTS = [
    _event("Washington Commanders", "Jacksonville Jaguars", "2027-01-02T21:30:00Z"),
    _event("Kansas City Chiefs", "Los Angeles Chargers", "2027-01-03T01:00:00Z"),
    _event("Denver Broncos", "New England Patriots", "2027-01-04T01:20:00Z"),
    _event("Philadelphia Eagles", "San Francisco 49ers", "2027-01-03T21:05:00Z"),
    _event("New Orleans Saints", "Atlanta Falcons", "2027-01-03T18:00:00Z"),
]
NFLVERSE_KO = {
    "2026_17_WAS_JAX": "2027-01-03T18:00:00+00:00",
    "2026_17_KC_LAC": "2027-01-03T18:00:00+00:00",
    "2026_17_DEN_NE": "2027-01-03T18:00:00+00:00",
    "2026_17_PHI_SF": "2027-01-04T01:20:00+00:00",
    "2026_17_NO_ATL": "2027-01-03T18:00:00+00:00",
}


def _sheet(kickoffs=NFLVERSE_KO, status="PENDING"):
    return pd.DataFrame([{"game_id": g, "status": status, "kickoff_time": k} for g, k in kickoffs.items()])


def _changes(sheet_df, events, sched=SCHED, now=NOW):
    feed = None if events is None else fs.feed_kickoffs(events, now)
    updates, _ = fs.plan_schedule_sync(sched, sheet_df, feed)
    return {u["game_id"]: pd.Timestamp(u["kickoff_time"]) for u in updates}


@pytest.mark.parametrize("status", ["PENDING", "OPEN_CAPTURED"])
def test_week_17_moves_come_from_the_feed(status):
    assert _changes(_sheet(status=status), EVENTS) == {
        "2026_17_WAS_JAX": ts("2027-01-02 21:30"),
        "2026_17_KC_LAC": ts("2027-01-03 01:00"),
        "2026_17_DEN_NE": ts("2027-01-04 01:20"),
        "2026_17_PHI_SF": ts("2027-01-03 21:05"),
    }


def test_row_num_points_at_the_sheet_row():
    updates, _ = fs.plan_schedule_sync(SCHED, _sheet(), fs.feed_kickoffs(EVENTS, NOW))
    assert {u["game_id"]: u["row"] for u in updates}["2026_17_PHI_SF"] == 5   # header is row 1


def test_second_run_is_idempotent_and_never_reverts_to_nflverse():
    synced = dict(NFLVERSE_KO)
    synced.update({g: k.isoformat() for g, k in _changes(_sheet(), EVENTS).items()})
    assert _changes(_sheet(synced, "OPEN_CAPTURED"), EVENTS) == {}


def test_feed_down_changes_no_kickoff():
    # nflverse alone would put a corrected game back on its stale time
    synced = dict(NFLVERSE_KO, **{"2026_17_PHI_SF": "2027-01-03T21:05:00+00:00"})
    assert _changes(_sheet(synced, "OPEN_CAPTURED"), None) == {}


def test_game_the_feed_does_not_list_still_follows_nflverse():
    sched = pd.DataFrame([_game("2026_18_PIT_BAL", "2027-01-09", "16:30", week=18)])
    sheet = _sheet({"2026_18_PIT_BAL": "2027-01-10T18:00:00+00:00"})
    assert _changes(sheet, EVENTS, sched) == {"2026_18_PIT_BAL": ts("2027-01-09 21:30")}


def test_small_gap_keeps_the_nflverse_time():
    # NFL.com has PHI @ SF at 16:25 ET; the feed said 16:05
    sched = pd.DataFrame([_game("2026_17_PHI_SF", "2027-01-03", "16:25")])
    sheet = _sheet({"2026_17_PHI_SF": "2027-01-03T21:05:00+00:00"})
    assert _changes(sheet, EVENTS, sched) == {"2026_17_PHI_SF": ts("2027-01-03 21:25")}


@pytest.mark.parametrize("minutes,expected", [(30, "18:00"), (31, "18:31")])
def test_override_starts_above_thirty_minutes(minutes, expected):
    k = ts("2027-01-03 18:00")
    feed = {("NO", "ATL"): [k + timedelta(minutes=minutes)]}
    assert fs.choose_kickoff(k, feed.get(("NO", "ATL"), [])) == ts(f"2027-01-03 {expected}")


def test_division_rematch_is_not_mistaken_for_a_move():
    k = ts("2026-11-22 18:00")
    assert fs.choose_kickoff(k, [ts("2026-12-06 18:00")]) == k
    # with both meetings listed, the near one counts
    assert fs.choose_kickoff(k, [ts("2026-12-06 18:00"), ts("2026-11-22 21:25")]) == ts("2026-11-22 21:25")


def test_started_and_malformed_events_are_ignored():
    events = [
        _event("Pittsburgh Steelers", "Philadelphia Eagles", "2026-11-22T18:02:51Z"),   # in play
        {"away_team": "New Orleans Saints", "home_team": "Atlanta Falcons"},
        _event("New Orleans Saints", "Atlanta Falcons", "not a time"),
        None,
        _event("Jacksonville Jaguars", "New York Giants", "2026-11-22T21:25:00Z"),
    ]
    assert fs.feed_kickoffs(events, ts("2026-11-22 20:20")) == {("JAX", "NYG"): [ts("2026-11-22 21:25")]}


@pytest.mark.parametrize("status", ["CLOSE_CAPTURED", "RESULT_UPDATED", "SETTLED"])
def test_rows_past_the_opening_stage_are_not_touched(status):
    assert _changes(_sheet(status=status), EVENTS) == {}


def test_new_games_are_added_with_the_chosen_kickoff():
    _, new = fs.plan_schedule_sync(SCHED, pd.DataFrame(), fs.feed_kickoffs(EVENTS, NOW))
    by_id = {r["game_id"]: r for r in new}
    assert len(by_id) == 5
    assert pd.Timestamp(by_id["2026_17_WAS_JAX"]["kickoff_time"]) == ts("2027-01-02 21:30")
    assert by_id["2026_17_NO_ATL"]["status"] == "PENDING"
    # and still added, on nflverse times, when the feed is down
    _, new = fs.plan_schedule_sync(SCHED, pd.DataFrame(), None)
    assert {r["game_id"]: r["kickoff_time"] for r in new} == NFLVERSE_KO


def test_feed_failure_is_reported_without_the_api_key(monkeypatch, capsys):
    def boom(key):
        raise RuntimeError(f"500 for url: https://x/events?apiKey={key}")

    monkeypatch.setattr(fs, "ODDS_API_KEY", "sekret")
    monkeypatch.setattr(fs, "fetch_events_and_quota", boom)
    assert fs.load_feed_kickoffs(NOW) is None
    out = capsys.readouterr().out
    assert "WARNING" in out and "sekret" not in out


def test_empty_feed_or_missing_key_counts_as_down(monkeypatch):
    monkeypatch.setattr(fs, "ODDS_API_KEY", "k")
    monkeypatch.setattr(fs, "fetch_events_and_quota", lambda key: ([], 400))
    assert fs.load_feed_kickoffs(NOW) is None
    monkeypatch.setattr(fs, "ODDS_API_KEY", None)
    monkeypatch.setattr(fs, "fetch_events_and_quota", lambda key: pytest.fail("called without a key"))
    assert fs.load_feed_kickoffs(NOW) is None


def test_sync_schedule_writes_only_the_moved_kickoffs(monkeypatch):
    headers = ["game_id", "status", "kickoff_time"]
    written, appended = [], []

    class WS:
        def row_values(self, _):
            return headers

        def append_rows(self, rows, **_):
            appended.extend(rows)

    monkeypatch.setattr("src.model_utils._load_sched", lambda seasons: SCHED)
    monkeypatch.setattr(fs, "get_sheet_as_df", _sheet)
    monkeypatch.setattr(fs, "get_master_sheet", lambda: WS())
    monkeypatch.setattr(fs, "batch_update_cells", lambda ws, u: written.extend(u))
    monkeypatch.setattr(fs, "load_feed_kickoffs", lambda now: fs.feed_kickoffs(EVENTS, NOW))
    fs.sync_schedule()
    assert appended == []
    assert {(u["row"], u["col"]) for u in written} == {(2, 3), (3, 3), (4, 3), (5, 3)}
