# Orbit Wars leaderboard stats puller

`kaggle_orbit_leaderboard.py` pulls per-submission 2-player / 4-player game
statistics for the Kaggle **Orbit Wars** simulation competition leaderboard.

No Kaggle account or API key is needed — it uses the same public JSON
endpoints the competition website calls, behind an anonymous session.

## Quick start

```bash
python3 tools/kaggle_orbit_leaderboard.py --top 10            # try it
python3 tools/kaggle_orbit_leaderboard.py --top 100 --out out # the deliverable
python3 tools/kaggle_orbit_leaderboard.py --top 700 --out out # whole board
```

The only knob that matters for scale is `--top`. Use `--sleep` (seconds
between API calls, default `0.3`) if you hit rate limits — the tool already
retries `429`/`5xx` with exponential backoff, but a larger `--sleep` is
gentler for big pulls.

## What it produces

Each leaderboard team currently has **two active submissions** (Kaggle's
`submissionCount`). The tool resolves both (the two most recently submitted
agents; the public-leaderboard submission is always one of them) and walks
every ranked game each one played, in chronological order.

### `submissions_summary.csv` — one row per submission (top-100 → ~200 rows)

| column | meaning |
|---|---|
| `rank`, `team_id`, `team_name` | leaderboard team identity |
| `submission_id` | the agent/submission this row is about |
| `submission_slot` | `1` = most-recent active sub, `2` = the other |
| `is_leaderboard_sub` | `Y` if this is the team's public-leaderboard submission |
| `leaderboard_score` | the team's current displayed rating |
| `submission_slot` | `1` = higher-rated active submission, `2` = the other |
| `total_games`, `games_2p`, `games_4p` | ranked-game counts |
| `pct_2p`, `pct_4p` | share of 2p / 4p games |
| `wins_2p`, `wins_4p`, `winrate_2p`, `winrate_4p` | bonus win stats |
| `start_rating`, `end_rating` | rating before the first game (≈600 seed) → after the last |
| `min_rating`, `max_rating` | lowest / highest (peak) rating ever reached |
| `est_rating_2p_only`, `est_rating_4p_only` | estimated rating if the agent had played **only** 2p (resp. 4p) games — see below |
| `first_game_utc`, `last_game_utc` | time span |
| `play_sequence_rle` | the **order modes were played**, run-length encoded, e.g. `2p x3, 4p x2, 2p x3, 4p x1, 2p x10, 4p x7` |

**Mode-only rating estimate.** The live rating evolves as
`seed + Σ(per-game rating change)`, so `end_rating == seed + Δ2p + Δ4p`
where `Δ2p`/`Δ4p` are the running rating changes from 2p / 4p games. The
estimate splits exactly along that line: `est_rating_2p_only = seed + Δ2p`
and `est_rating_4p_only = seed + Δ4p`, so by construction
`est_rating_2p_only + est_rating_4p_only − seed == end_rating`. It uses the
same accounting as the real rating and isolates how much of the agent's
standing comes from each mode (e.g. an agent strong at 2p but weak at 4p
shows a high `est_rating_2p_only` and a low `est_rating_4p_only`).

The two submissions of a team are ordered **higher-rated first**
(`submission_slot = 1` is the one with the higher current `end_rating`);
`is_leaderboard_sub` flags which one Kaggle shows on the public board.

### `games_long.csv` — one row per (submission, game)

The fully-detailed view. One row per ranked game including
`mode` (2p/4p), `seat_index`, `reward`/`result`, `rating_before`,
`rating_after`, `rating_delta`, opponent team names+ratings, and
`create_time`. Use this when you need the rating *at each point in time*
rather than the compact RLE summary.

## How it works (data sources)

1. **Competition id** is scraped from the public competition page
   (`/competitions/<id>/images` in the `og:image` tag).
2. **Leaderboard** via `competitions.LeaderboardService/GetLeaderboard`
   (`{competitionId}`) → ranked teams, names, and each team's
   public-leaderboard submission id.
3. **Episodes** via `competitions.EpisodeService/ListEpisodes`
   (`{submissionId}`) → every game the submission played. Each episode's
   `agents` list has 2 entries for a 2-player game and 4 for a 4-player game,
   and each agent carries `initialScore` / `updatedScore` (rating before/after)
   plus the episode `createTime` for ordering.

Validation self-matches (`EPISODE_TYPE_VALIDATION`) are excluded; only ranked
`EPISODE_TYPE_PUBLIC` games are counted.
