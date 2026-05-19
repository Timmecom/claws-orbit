#!/usr/bin/env python3
"""Benchmark per-step wall-clock time for N packaged Kaggle submissions.

Usage:
    python bench_agent_timing.py <agent_a.tar.gz> [<agent_b.tar.gz> ...] [--n 10]

With 2 agents: runs N games between them.
With 3+ agents: runs N games for every pair (round-robin).

Logs wall-clock time for every agent call in every game, then prints:
  - Per-step detail for every game
  - Overall average excluding the first step per game (model load on step 0)
  - Match result table
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "test_agents_v2"))

import arena_core as _ac
import orbit_wars as py_orbit


def run_timed_game(
    competitors: list[Any],
    role_map: list[str],
    seed: int,
) -> dict[str, Any]:
    """Run one game; return per-step wall-clock timings (one entry per seat per step)."""
    players = len(competitors)
    state, env = _ac._initialize_game(players, seed)

    step_timings: list[list[float]] = []

    max_loops = 600
    for _ in range(max_loops):
        if any(item.status == "DONE" for item in state):
            break

        row: list[float] = []
        for seat, competitor in enumerate(competitors):
            obs = _ac.serialize_observation(state[seat].observation)
            obs["player"] = seat
            t0 = time.perf_counter()
            action = competitor.act(obs, game_seed=seed, turn=int(obs["step"]))
            row.append(time.perf_counter() - t0)
            state[seat].action = action
        step_timings.append(row)

        state = py_orbit.interpreter(state, env)
        env.done = any(item.status == "DONE" for item in state)
        if not env.done:
            for seat, item in enumerate(state):
                item.observation.player = seat
                item.observation.step = int(getattr(item.observation, "step", 0) or 0) + 1
                item.observation.turn = int(item.observation.step)
                item.observation.remainingOverageTime = 60.0
        if env.done:
            break

    final_obs = state[0].observation
    steps = int(getattr(final_obs, "step", 0))
    planets = [list(p) for p in getattr(final_obs, "planets", [])]
    fleets = [list(f) for f in getattr(final_obs, "fleets", [])]
    scores = []
    for player in range(players):
        ships = sum(float(p[5]) for p in planets if int(p[1]) == player)
        ships += sum(float(f[6]) for f in fleets if int(f[1]) == player)
        alive = (any(int(p[1]) == player for p in planets)
                 or any(int(f[1]) == player for f in fleets))
        scores.append({
            "player": player, "ships": ships, "alive": alive,
            "planets": sum(1 for p in planets if int(p[1]) == player),
        })
    winner_seats = _ac.compute_winner_seats(scores)

    return {
        "steps": steps,
        "winner_seats": winner_seats,
        "role_map": role_map,
        "step_timings": step_timings,
    }


def run_matchup(
    label_a: str, comp_a: Any,
    label_b: str, comp_b: Any,
    n_games: int,
    base_seed: int,
    skip: int,
) -> dict[str, Any]:
    """Run n_games between two competitors, alternating seats."""
    all_warm: dict[str, list[float]] = {label_a: [], label_b: []}
    wins: dict[str, int] = {label_a: 0, label_b: 0}
    ties = 0

    print(f"\n{'='*70}")
    print(f"MATCHUP: {label_a}  vs  {label_b}")
    print(f"{'='*70}")

    for game_idx in range(n_games):
        seed = base_seed + game_idx

        if game_idx % 2 == 0:
            roster = [comp_a, comp_b]
            role_map = ["A", "B"]
            seat_a, seat_b = 0, 1
        else:
            roster = [comp_b, comp_a]
            role_map = ["B", "A"]
            seat_a, seat_b = 1, 0

        result = run_timed_game(roster, role_map, seed)
        step_timings = result["step_timings"]
        steps = result["steps"]
        winner_seats = result["winner_seats"]

        col_a = [row[seat_a] for row in step_timings]
        col_b = [row[seat_b] for row in step_timings]
        warm_a = col_a[skip:]
        warm_b = col_b[skip:]
        all_warm[label_a].extend(warm_a)
        all_warm[label_b].extend(warm_b)

        avg_a_ms = mean(warm_a) * 1000 if warm_a else 0.0
        avg_b_ms = mean(warm_b) * 1000 if warm_b else 0.0

        if len(winner_seats) == 1:
            winner_role = role_map[winner_seats[0]]
            winner_lbl = label_a if winner_role == "A" else label_b
            wins[winner_lbl] += 1
            winner_str = winner_lbl
        else:
            ties += 1
            winner_str = "TIE"

        print(f"\nGame {game_idx+1}/{n_games}  seed={seed}  "
              f"seats=[0={roster[0].label}  1={roster[1].label}]")
        print(f"  winner={winner_str}  steps={steps}")
        print(f"  warm avg: {label_a}={avg_a_ms:.1f}ms  {label_b}={avg_b_ms:.1f}ms")
        print(f"  {'step':>4}  {'A (ms)':>10}  {'B (ms)':>10}  note")
        print(f"  {'-'*4}  {'-'*10}  {'-'*10}  ----")
        for step_idx, row in enumerate(step_timings):
            a_ms = row[seat_a] * 1000
            b_ms = row[seat_b] * 1000
            note = " <- excluded (model load)" if step_idx < skip else ""
            print(f"  {step_idx:>4}  {a_ms:>10.1f}  {b_ms:>10.1f}{note}")

    return {"wins": wins, "ties": ties, "warm": all_warm}


def print_timing_summary(label: str, times: list[float]) -> None:
    if times:
        avg = mean(times) * 1000
        sd = stdev(times) * 1000 if len(times) > 1 else 0.0
        mn = min(times) * 1000
        mx = max(times) * 1000
        print(f"  {label}:")
        print(f"    warm steps  : {len(times)}")
        print(f"    avg         : {avg:.1f}ms  ±{sd:.1f}ms")
        print(f"    min / max   : {mn:.1f}ms / {mx:.1f}ms")
    else:
        print(f"  {label}: no data")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark per-step timing for N packaged Kaggle agents (round-robin)"
    )
    parser.add_argument("agents", nargs="+", help="Agent tar.gz files")
    parser.add_argument("--n", type=int, default=10, help="Games per matchup (default 10)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-steps", type=int, default=1,
                        help="Steps per game excluded from averages (model load, default 1)")
    parser.add_argument("--policy-mode", choices=("deterministic", "stochastic"),
                        default="deterministic")
    args = parser.parse_args()

    skip = args.skip_steps
    policy_mode = args.policy_mode

    labels = [Path(p).stem for p in args.agents]
    print(f"Loading agents (policy_mode={policy_mode})...")
    competitors = []
    for lbl, path in zip(labels, args.agents):
        print(f"  {lbl}")
        competitors.append(_ac.resolve_competitor(path, policy_mode))

    pairs = list(itertools.combinations(range(len(competitors)), 2))
    total_games = len(pairs) * args.n
    print(f"\n{len(pairs)} matchup(s) × {args.n} games = {total_games} total | "
          f"skip_steps={skip} | alternating seats")

    # Per-label aggregate timing across all matchups
    all_times: dict[str, list[float]] = {lbl: [] for lbl in labels}
    # wins[i][j] = wins of agent i against agent j
    win_matrix: dict[tuple[int, int], int] = {}
    tie_counts: dict[tuple[int, int], int] = {}

    for i, j in pairs:
        result = run_matchup(
            labels[i], competitors[i],
            labels[j], competitors[j],
            n_games=args.n,
            base_seed=args.seed,
            skip=skip,
        )
        all_times[labels[i]].extend(result["warm"][labels[i]])
        all_times[labels[j]].extend(result["warm"][labels[j]])
        win_matrix[(i, j)] = result["wins"][labels[i]]
        win_matrix[(j, i)] = result["wins"][labels[j]]
        tie_counts[(i, j)] = result["ties"]

    # ---- Overall timing summary -------------------------------------------
    print(f"\n{'='*70}")
    print("OVERALL TIMING SUMMARY")
    print(f"(first {skip} step(s) per game excluded from averages)")
    print("=" * 70)
    for lbl in labels:
        print_timing_summary(lbl, all_times[lbl])

    # ---- Match results table -----------------------------------------------
    n = len(labels)
    col_w = max(len(lbl) for lbl in labels) + 2
    print(f"\n{'='*70}")
    print("MATCH RESULTS  (row = agent, col = opponent, cell = wins)")
    print("=" * 70)
    header = f"  {'':>{col_w}}" + "".join(f"{lbl:>{col_w}}" for lbl in labels) + f"  {'TOTAL':>7}"
    print(header)
    for i, lbl_i in enumerate(labels):
        total_wins = sum(win_matrix.get((i, j), 0) for j in range(n) if j != i)
        row = f"  {lbl_i:>{col_w}}"
        for j in range(n):
            if i == j:
                row += f"{'---':>{col_w}}"
            else:
                w = win_matrix.get((i, j), 0)
                row += f"{w:>{col_w}}"
        row += f"  {total_wins:>7}"
        print(row)

    for i, j in pairs:
        t = tie_counts.get((i, j), 0)
        if t:
            print(f"\n  Ties ({labels[i]} vs {labels[j]}): {t}")


if __name__ == "__main__":
    main()
