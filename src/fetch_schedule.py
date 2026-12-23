"""Keeps Master_Bets' games and kickoff times current (first step of the Tuesday workflow).

Kickoff times come from two sources. nflverse games.csv has the official time but can miss a
moved game until after it is played (2026 week 11: PIT @ PHI and JAX @ NYG). The Odds API's free
/events list has the move days ahead, but can be a few minutes off. So the feed overrides nflverse
only when the two are more than FEED_OVERRIDE_MINUTES apart.
"""

from datetime import datetime, time as dtime

import pandas as pd
import pytz

from src.config import LOCAL_TZ, ODDS_API_KEY, SEASON
from src.midweek_snapshot import fetch_events_and_quota
from src.odds_utils import team_to_abbr
from src.sheet_utils import batch_update_cells, get_master_sheet, get_sheet_as_df

FEED_OVERRIDE_MINUTES = 30
# A feed event further than this from the nflverse kickoff is another meeting of the two teams.
MAX_FEED_SHIFT_DAYS = 5
SYNC_STATUSES = {"PENDING", "OPEN_CAPTURED"}


def kickoff_iso(game):
    """Build a true UTC kickoff timestamp from nflverse gameday + gametime (Eastern), DST-safe."""
    gameday = pd.to_datetime(game['gameday']).date()
    gt = game.get('gametime')
    if pd.notna(gt) and str(gt).strip():
        t = pd.to_datetime(str(gt).strip()).time()
    else:
        t = dtime(13, 0)  # fallback: 1:00 PM Eastern
    tz = pytz.timezone(LOCAL_TZ)
    dt_combined = datetime.combine(gameday, t)
    try:
        local = tz.localize(dt_combined, is_dst=None)
    except (pytz.AmbiguousTimeError, pytz.NonExistentTimeError):
        local = tz.localize(dt_combined, is_dst=False)
    return local.astimezone(pytz.utc).isoformat()


def feed_kickoffs(events, now_utc):
    """{(away, home): [kickoffs]} for the feed's games that have not started.

    Once a game starts the feed's commence_time becomes the actual start, so it is left out.
    """
    out = {}
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        kickoff = pd.to_datetime(ev.get("commence_time"), utc=True, errors="coerce")
        away, home = team_to_abbr(ev.get("away_team")), team_to_abbr(ev.get("home_team"))
        if pd.isna(kickoff) or kickoff <= now_utc or not away or not home:
            continue
        out.setdefault((away, home), []).append(kickoff)
    return out


def load_feed_kickoffs(now_utc):
    """feed_kickoffs() from the free /events call (0 credits), or None if the feed is unusable."""
    if not ODDS_API_KEY:
        print("WARNING: no ODDS_API_KEY, so kickoff times are left as they are this run.")
        return None
    try:
        events, _ = fetch_events_and_quota(ODDS_API_KEY)
    except Exception as exc:  # noqa: BLE001 - the schedule step must not stop the Tuesday run
        reason = str(exc).replace(ODDS_API_KEY, "***")
        print(f"WARNING: odds feed /events failed ({type(exc).__name__}: {reason}); "
              "kickoff times are left as they are this run.")
        return None
    feed = feed_kickoffs(events, now_utc)
    if not feed:
        print("WARNING: odds feed /events lists no upcoming game; kickoff times are left as they are this run.")
        return None
    return feed


def choose_kickoff(nflverse_kickoff, feed_times):
    """The feed's kickoff if it shows the game was moved, else nflverse's."""
    near = [k for k in feed_times if abs(k - nflverse_kickoff) <= pd.Timedelta(days=MAX_FEED_SHIFT_DAYS)]
    if not near:
        return nflverse_kickoff
    feed = min(near, key=lambda k: abs(k - nflverse_kickoff))
    moved = abs(feed - nflverse_kickoff) > pd.Timedelta(minutes=FEED_OVERRIDE_MINUTES)
    return feed if moved else nflverse_kickoff


def plan_schedule_sync(sched, sheet_df, feed):
    """(kickoff updates, new rows) for the Sheet. Pure.

    feed: feed_kickoffs(), or None when the feed could not be read. Existing kickoffs are then
    left alone, because nflverse alone could put a corrected game back on its old time.
    """
    existing = {}
    if not sheet_df.empty and 'game_id' in sheet_df.columns:
        for idx, r in sheet_df.iterrows():
            existing[str(r['game_id']).strip()] = {
                "row": idx + 2,  # Sheet row is 1-based, header is row 1
                "status": str(r.get("status", "")).strip().upper(),
                "kickoff_time": str(r.get("kickoff_time", "")).strip(),
            }

    updates, new_rows = [], []
    for _, game in sched.iterrows():
        game_id = str(game['game_id']).strip()
        away, home = str(game['away_team']).upper(), str(game['home_team']).upper()
        nflverse_ko = pd.to_datetime(kickoff_iso(game), utc=True)
        kickoff = choose_kickoff(nflverse_ko, (feed or {}).get((away, home), []))
        source = "nflverse" if kickoff == nflverse_ko else "odds feed"

        if game_id not in existing:
            new_rows.append({
                'season': int(game['season']),
                'week': int(game['week']),
                'game_id': game_id,
                'kickoff_time': kickoff.isoformat(),
                'home_team': home,
                'away_team': away,
                'status': 'PENDING',
            })
            continue

        info = existing[game_id]
        if feed is None or info["status"] not in SYNC_STATUSES:
            continue
        current = pd.to_datetime(info["kickoff_time"], utc=True, errors="coerce")
        if pd.notna(current) and abs((kickoff - current).total_seconds()) > 60:
            updates.append({
                "row": info["row"],
                "game_id": game_id,
                "old": info["kickoff_time"],
                "kickoff_time": kickoff.isoformat(),
                "source": source,
            })
    return updates, new_rows


def sync_schedule():
    print(f"Fetching NFL schedule for {SEASON}...")
    try:
        from src.model_utils import _load_sched
        sched = _load_sched([SEASON])
    except Exception:
        from src.nflverse_schedule import import_schedules
        sched = import_schedules([SEASON])
    print(f"Schedule provider returned {len(sched)} games for season {SEASON}.")

    sheet_df = get_sheet_as_df()
    ws = get_master_sheet()
    headers = ws.row_values(1)
    col = {h: i + 1 for i, h in enumerate(headers)}
    ko_col = col.get("kickoff_time")

    feed = load_feed_kickoffs(datetime.now(pytz.utc))
    updates, new_rows = plan_schedule_sync(sched, sheet_df, feed)

    if updates and ko_col:
        for u in updates:
            print(f"Flex schedule change detected for {u['game_id']}: {u['old']} -> {u['kickoff_time']} ({u['source']})")
        print(f"Applying {len(updates)} flex schedule kickoff updates...")
        batch_update_cells(ws, [{"row": u["row"], "col": ko_col, "value": u["kickoff_time"]} for u in updates])

    if new_rows:
        print(f"Adding {len(new_rows)} new games to sheet.")
        ws.append_rows([[r.get(h, '') for h in headers] for r in new_rows], value_input_option='USER_ENTERED')
    else:
        print("No new games to add.")


if __name__ == "__main__":
    sync_schedule()
