#!/usr/bin/env python3
"""Pull per-submission 2-player / 4-player game statistics for the
Kaggle "Orbit Wars" simulation competition leaderboard.

For each team in the top-N of the leaderboard the tool resolves the team's
two *active* submissions and, for every submission, walks all of its episodes
(games) in chronological order to produce:

  * how many 2-player and 4-player games it played (counts + percentages),
  * its rating trajectory (rating before the first game .. rating after the
    last game, plus the full per-game trajectory),
  * the exact order in which game modes were played, run-length encoded
    (e.g. "2p x3, 4p x2, 2p x3, 4p x1, 2p x10, 4p x7").

Two CSVs are written:

  submissions_summary.csv  one row per submission  (top-100 -> ~200 rows)
  games_long.csv           one row per (submission, game) with full detail
                           including the rating at that point in time.

No Kaggle account or API key is required: the script uses the same public
JSON endpoints the website itself calls, behind an anonymous session.

Usage:
    python3 tools/kaggle_orbit_leaderboard.py --top 10
    python3 tools/kaggle_orbit_leaderboard.py --top 100 --out out/
    python3 tools/kaggle_orbit_leaderboard.py --top 700 --out out/ --sleep 0.3

Everything is driven by --top, so the same command scales from 10 to 700.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.request
import urllib.error
import http.cookiejar
from collections import defaultdict
from datetime import datetime, timezone

KAGGLE = "https://www.kaggle.com"
API = KAGGLE + "/api/i/"
DEFAULT_SLUG = "orbit-wars"


# --------------------------------------------------------------------------- #
# HTTP client (anonymous session + XSRF, no credentials needed)
# --------------------------------------------------------------------------- #
class KaggleClient:
    def __init__(self, slug: str, sleep: float = 0.6, retries: int = 8):
        self.slug = slug
        self.sleep = sleep
        self.retries = retries
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar)
        )
        self.opener.addheaders = [
            ("User-Agent", "Mozilla/5.0 (orbit-leaderboard-stats)"),
            ("Accept", "application/json"),
        ]
        self.competition_id: int | None = None
        self._bootstrap()

    def _xsrf(self) -> str:
        for c in self.jar:
            if c.name == "XSRF-TOKEN":
                return c.value
        return ""

    def _bootstrap(self) -> None:
        """Establish an anonymous session and discover the numeric
        competition id (needed by the leaderboard endpoint)."""
        url = f"{KAGGLE}/competitions/{self.slug}/leaderboard"
        html = self._get(url)
        # the numeric competition id is embedded in the og:image url, e.g.
        #   https://kaggle.com/competitions/138420/images/header
        m = re.search(r"/competitions/(\d+)/images", html)
        if not m:
            raise RuntimeError(
                "could not auto-detect competition id from page; "
                "pass --competition-id explicitly"
            )
        self.competition_id = int(m.group(1))

    def _get(self, url: str) -> str:
        last = None
        for attempt in range(self.retries):
            try:
                with self.opener.open(url, timeout=60) as r:
                    return r.read().decode("utf-8", "replace")
            except (urllib.error.URLError, TimeoutError) as e:  # network only
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"GET {url} failed: {last}")

    def post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                API + path,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "x-xsrf-token": self._xsrf(),
                },
            )
            try:
                with self.opener.open(req, timeout=60) as r:
                    out = json.load(r)
                if self.sleep:
                    time.sleep(self.sleep)
                return out
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:200]
                # 429 (rate limit) and 5xx are transient -> back off and retry
                if e.code == 429 or e.code >= 500:
                    last = RuntimeError(f"{e.code}: {detail}")
                    retry_after = e.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait = float(retry_after)
                    else:
                        wait = min(60.0, max(self.sleep, 1.0) * (2 ** attempt))
                    wait += random.uniform(0, 0.5)  # jitter
                    print(f"    [rate-limit {e.code}] backing off {wait:.1f}s "
                          f"(attempt {attempt + 1}/{self.retries})", file=sys.stderr)
                    time.sleep(wait)
                    continue
                # other 4xx are deterministic - surface immediately
                raise RuntimeError(f"POST {path} -> {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"POST {path} failed: {last}")

    # -- typed wrappers ---------------------------------------------------- #
    def leaderboard(self) -> dict:
        return self.post(
            "competitions.LeaderboardService/GetLeaderboard",
            {"competitionId": self.competition_id},
        )

    def list_episodes(self, submission_id: int) -> dict:
        return self.post(
            "competitions.EpisodeService/ListEpisodes",
            {"submissionId": submission_id},
        )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_time(s: str) -> datetime:
    """Parse Kaggle ISO timestamps (variable fractional digits, trailing Z)."""
    s = s.replace("Z", "+00:00")
    m = re.match(r"(.*\.\d{6})\d*(\+\d\d:\d\d)$", s)  # trim >6 fractional digits
    if m:
        s = m.group(1) + m.group(2)
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return datetime.fromisoformat(s.split(".")[0] + "+00:00")


def rle(modes: list[str]) -> str:
    """Run-length encode a chronological list like
    ['2p','2p','2p','4p','4p'] -> '2p x3, 4p x2'."""
    if not modes:
        return ""
    parts, cur, n = [], modes[0], 1
    for m in modes[1:]:
        if m == cur:
            n += 1
        else:
            parts.append(f"{cur} x{n}")
            cur, n = m, 1
    parts.append(f"{cur} x{n}")
    return ", ".join(parts)


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


# --------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------- #
def collect(client: KaggleClient, top: int, cache_dir: str | None = None):
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    print(f"[+] competition id = {client.competition_id}", file=sys.stderr)
    lb = client.leaderboard()
    public = lb["publicLeaderboard"]
    team_name = {t["teamId"]: t.get("teamName", "") for t in lb.get("teams", [])}
    top_rows = public[:top]
    print(f"[+] leaderboard: {len(public)} teams, taking top {len(top_rows)}",
          file=sys.stderr)

    # episode cache keyed by submission id (avoid re-fetching)
    ep_cache: dict[int, list] = {}
    # teamId -> {submissionId: dateSubmitted}
    team_subs: dict[int, dict[int, str]] = defaultdict(dict)

    def fetch(sid: int) -> list:
        if sid not in ep_cache:
            res = None
            cf = os.path.join(cache_dir, f"{sid}.json") if cache_dir else None
            if cf and os.path.exists(cf):
                try:
                    res = json.load(open(cf))
                except (ValueError, OSError):
                    res = None
            if res is None:
                res = client.list_episodes(sid)
                if cf:
                    json.dump({"episodes": res.get("episodes", []),
                               "submissions": res.get("submissions", [])},
                              open(cf, "w"))
            ep_cache[sid] = res.get("episodes", [])
            # opportunistically learn submission dates + opponents' submissions
            for s in res.get("submissions", []):
                team_subs[s["teamId"]][s["id"]] = s.get("dateSubmitted", "")
            for ep in ep_cache[sid]:
                for a in ep.get("agents", []):
                    if "teamId" in a and "submissionId" in a:
                        team_subs[a["teamId"]].setdefault(a["submissionId"], "")
        return ep_cache[sid]

    # phase 1: pull each team's leaderboard submission (this also discovers
    # most teams' second active submission via opponent agent lists).
    for i, row in enumerate(top_rows, 1):
        fetch(row["submissionId"])
        if i % 10 == 0 or i == len(top_rows):
            print(f"    discovery {i}/{len(top_rows)} teams", file=sys.stderr)

    # phase 2: resolve each top team's two active submissions = the two most
    # recently submitted ones (ties broken by id). The leaderboard submission
    # is always among them; ensure it is kept.
    summary_rows, long_rows = [], []
    for row in top_rows:
        tid = row["teamId"]
        lb_sid = row["submissionId"]
        subs = team_subs.get(tid, {})
        subs.setdefault(lb_sid, "")
        active = sorted(subs.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
        active = [sid for sid, _ in active][:2]
        if lb_sid not in active:           # safety: never drop the lb submission
            active = ([lb_sid] + active)[:2]

        # summarize both, then order higher-rated submission first (slot 1)
        pairs = []
        for sid in active:
            episodes = fetch(sid)
            pairs.append(summarize(episodes, sid, row, sid == lb_sid, team_name))
        pairs.sort(key=lambda p: _rating_key(p[0]["end_rating"]), reverse=True)
        for slot, (s, longs) in enumerate(pairs, 1):
            s["submission_slot"] = slot
            for lr in longs:
                lr["submission_slot"] = slot
            summary_rows.append(s)
            long_rows.extend(longs)

    return summary_rows, long_rows


def _rating_key(v):
    return v if isinstance(v, (int, float)) else float("-inf")


def summarize(episodes, sid, lb_row, is_lb, team_name):
    """Build the summary row + per-game rows for one submission.

    submission_slot is assigned later by the caller (higher-rated first)."""
    tid = lb_row["teamId"]
    # keep only ranked games this submission actually played, ordered
    # chronologically. EPISODE_TYPE_VALIDATION is the one-off self-match
    # Kaggle runs to verify a new submission; it never affects the rating
    # and is not a real 2p/4p competitive game, so it is excluded.
    games = []
    for ep in episodes:
        if ep.get("type") != "EPISODE_TYPE_PUBLIC":
            continue
        agents = ep.get("agents", [])
        mine = next((a for a in agents if a.get("submissionId") == sid), None)
        if mine is None:
            continue
        games.append((parse_time(ep["createTime"]), ep, mine))
    games.sort(key=lambda g: g[0])

    modes, longs, ratings = [], [], []
    g2 = g4 = w2 = w4 = 0
    d2 = d4 = 0.0          # cumulative rating change attributable to each mode
    start_rating = end_rating = None
    prev = None            # running rating, used to attribute change per mode

    for idx, (t, ep, mine) in enumerate(games, 1):
        n = len(ep.get("agents", []))
        mode = "2p" if n == 2 else ("4p" if n == 4 else f"{n}p")
        modes.append(mode)
        reward = mine.get("reward", 0)
        init = mine.get("initialScore")
        upd = mine.get("updatedScore")
        if idx == 1:
            start_rating = init if init is not None else (upd if upd is not None else 600.0)
            prev = start_rating
        if init is not None:
            ratings.append(init)
        # carry the running rating forward across games with missing scores so
        # the per-mode change attribution telescopes exactly to end - seed.
        cur = upd if upd is not None else prev
        delta = (cur - prev) if (cur is not None and prev is not None) else 0.0
        prev = cur
        if upd is not None:
            end_rating = upd
            ratings.append(upd)
        if mode == "2p":
            g2 += 1
            d2 += delta
            w2 += 1 if reward and reward > 0 else 0
        elif mode == "4p":
            g4 += 1
            d4 += delta
            w4 += 1 if reward and reward > 0 else 0

        opponents = "; ".join(
            f"{team_name.get(a.get('teamId'), a.get('teamId'))}"
            f"({round(a['updatedScore'],1) if 'updatedScore' in a else '?'})"
            for a in ep.get("agents", [])
            if a.get("submissionId") != sid
        )
        longs.append({
            "rank": lb_row["rank"],
            "team_id": tid,
            "team_name": team_name.get(tid, ""),
            "submission_id": sid,
            "submission_slot": 0,            # filled in by caller
            "is_leaderboard_sub": "Y" if is_lb else "N",
            "game_index": idx,
            "episode_id": ep.get("id"),
            "create_time": t.isoformat(),
            "mode": mode,
            "num_players": n,
            "seat_index": mine.get("index", 0),
            "reward": reward,
            "result": "win" if (reward or 0) > 0 else ("loss" if (reward or 0) < 0 else "draw"),
            "rating_before": round(init, 2) if init is not None else "",
            "rating_after": round(upd, 2) if upd is not None else "",
            "rating_delta": round(upd - init, 2) if (init is not None and upd is not None) else "",
            "opponents": opponents,
        })

    total = g2 + g4
    seed = start_rating if start_rating is not None else 600.0
    # Mode-only rating estimate: the live rating evolves as seed + sum of every
    # game's rating change, so end_rating == seed + d2 + d4. Splitting that sum
    # by mode gives an estimate of where the rating would sit had the agent only
    # played 2p (or only 4p) games - same accounting as the real rating.
    est_2p = round(seed + d2, 2) if g2 else ""
    est_4p = round(seed + d4, 2) if g4 else ""
    summary = {
        "rank": lb_row["rank"],
        "team_id": tid,
        "team_name": team_name.get(tid, ""),
        "submission_id": sid,
        "submission_slot": 0,                    # filled in by caller (rated 1st)
        "is_leaderboard_sub": "Y" if is_lb else "N",
        "leaderboard_score": lb_row.get("displayScore", ""),
        "total_games": total,
        "games_2p": g2,
        "games_4p": g4,
        "pct_2p": pct(g2, total),
        "pct_4p": pct(g4, total),
        "wins_2p": w2,
        "wins_4p": w4,
        "winrate_2p": pct(w2, g2),
        "winrate_4p": pct(w4, g4),
        "start_rating": round(seed, 2),
        "end_rating": round(end_rating, 2) if end_rating is not None else "",
        "min_rating": round(min(ratings), 2) if ratings else "",
        "max_rating": round(max(ratings), 2) if ratings else "",  # = peak
        "est_rating_2p_only": est_2p,
        "est_rating_4p_only": est_4p,
        "first_game_utc": games[0][0].isoformat() if games else "",
        "last_game_utc": games[-1][0].isoformat() if games else "",
        "play_sequence_rle": rle(modes),
    }
    return summary, longs


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        print(f"[!] no rows for {path}", file=sys.stderr)
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[+] wrote {len(rows)} rows -> {path}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=10,
                    help="number of leaderboard teams to pull (default 10)")
    ap.add_argument("--slug", default=DEFAULT_SLUG, help="competition slug")
    ap.add_argument("--competition-id", type=int, default=None,
                    help="override numeric competition id (auto-detected otherwise)")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--sleep", type=float, default=0.6,
                    help="delay between API calls in seconds (be polite)")
    ap.add_argument("--cache", default=None,
                    help="dir to cache raw episode responses (resumable big "
                         "pulls); defaults to <out>/cache, use 'none' to disable")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.cache is None:
        cache_dir = os.path.join(args.out, "cache")
    elif args.cache.lower() == "none":
        cache_dir = None
    else:
        cache_dir = args.cache

    client = KaggleClient(args.slug, sleep=args.sleep)
    if args.competition_id:
        client.competition_id = args.competition_id

    summary, longs = collect(client, args.top, cache_dir=cache_dir)
    write_csv(os.path.join(args.out, "submissions_summary.csv"), summary)
    write_csv(os.path.join(args.out, "games_long.csv"), longs)


if __name__ == "__main__":
    main()
