#!/usr/bin/env python3
"""Benchmark per-step wall-clock time for N packaged Kaggle submissions.

Usage (2-player round-robin):
    python bench_agent_timing.py <agent_a.tar.gz> [<agent_b.tar.gz> ...] [--n 10]

Usage (4-player 6-rotation tournament):
    python bench_agent_timing.py a.tar.gz b.tar.gz c.tar.gz d.tar.gz \\
        --four-player [--seeds 5]

2-player: runs N games between every pair (round-robin).
4-player: all 6 distinct seating arrangements of the 4 agents
          (agent[0] fixed at seat 0, all 3!=6 permutations of the rest),
          each run with --seeds distinct seeds → 6×seeds games total.

Logs wall-clock time for every agent call, then prints:
  - Per-step detail for every game
  - Overall timing summary per agent (warm steps, avg ± stdev, min/max)
  - Match result table (2-player: wins matrix; 4-player: placement table)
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


# ---------------------------------------------------------------------------
# Core game runner
# ---------------------------------------------------------------------------

def run_timed_game(
    competitors: list[Any],
    role_map: list[str],
    seed: int,
) -> dict[str, Any]:
    """Run one game; return per-step wall-clock timings and final scores."""
    players = len(competitors)
    state, env = _ac._initialize_game(players, seed)

    step_timings: list[list[float]] = []

    for _ in range(600):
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
    fleets  = [list(f) for f in getattr(final_obs, "fleets",  [])]

    scores = _ac.compute_player_scores(planets, fleets, players)
    winner_seats = _ac.compute_winner_seats(scores)

    # Full ranking by score_tuple descending (for placement tracking).
    ranked = sorted(scores, key=_ac.score_tuple, reverse=True)
    # Assign placement: ties get the same placement.
    placements: list[int] = [0] * players   # seat → 1-based rank
    rank = 1
    i = 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and _ac.score_tuple(ranked[j]) == _ac.score_tuple(ranked[i]):
            j += 1
        for k in range(i, j):
            placements[ranked[k]["player"]] = rank
        rank += (j - i)
        i = j

    return {
        "steps": steps,
        "winner_seats": winner_seats,
        "placements": placements,    # seat → 1-based rank (ties share rank)
        "role_map": role_map,
        "step_timings": step_timings,
        "scores": scores,
    }


# ---------------------------------------------------------------------------
# 2-player round-robin
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 4-player 6-rotation tournament
# ---------------------------------------------------------------------------

def run_four_player_tournament(
    labels: list[str],
    competitors: list[Any],
    n_seeds: int,
    base_seed: int,
    skip: int,
) -> dict[str, Any]:
    """Run 6 seating arrangements × n_seeds = 6*n_seeds games.

    Agent at index 0 is fixed at seat 0.  The other 3 agents occupy seats
    1,2,3 in all 3!=6 distinct orderings.  Each arrangement is repeated
    with n_seeds different game seeds.
    """
    assert len(labels) == 4, "Four-player mode requires exactly 4 agents."

    fixed   = 0   # index of agent fixed at seat 0
    rest    = [1, 2, 3]
    perms   = list(itertools.permutations(rest))   # 6 arrangements

    # Per-agent accumulators (indexed by agent index 0..3)
    all_warm: dict[str, list[float]] = {lbl: [] for lbl in labels}
    place_counts: dict[str, list[int]] = {lbl: [0, 0, 0, 0] for lbl in labels}  # [1st,2nd,3rd,4th]
    total_games = len(perms) * n_seeds

    print(f"\n{'='*70}")
    print(f"4-PLAYER TOURNAMENT  ({total_games} games: 6 arrangements × {n_seeds} seeds)")
    print(f"  Fixed at seat 0: {labels[fixed]}")
    print(f"  Rotating:        {', '.join(labels[i] for i in rest)}")
    print(f"{'='*70}")

    game_num = 0
    for perm_idx, perm in enumerate(perms):
        # Build seating: seat 0 = fixed agent, seats 1/2/3 = perm
        agent_indices = [fixed] + list(perm)
        roster = [competitors[i] for i in agent_indices]
        role_map = [labels[i] for i in agent_indices]

        for seed_offset in range(n_seeds):
            seed = base_seed + perm_idx * 1000 + seed_offset
            game_num += 1

            result = run_timed_game(roster, role_map, seed)
            step_timings = result["step_timings"]
            steps = result["steps"]
            placements = result["placements"]   # seat → 1-based rank

            # Accumulate timing per agent (seat → agent index)
            for seat, agent_idx in enumerate(agent_indices):
                col = [row[seat] for row in step_timings]
                warm = col[skip:]
                all_warm[labels[agent_idx]].extend(warm)

            # Accumulate placements (seat → agent label)
            for seat, agent_idx in enumerate(agent_indices):
                rank = placements[seat]          # 1-based
                place_counts[labels[agent_idx]][rank - 1] += 1

            # Per-game line
            seat_strs = "  ".join(f"{seat}={roster[seat].label}" for seat in range(4))
            place_strs = "  ".join(
                f"{roster[seat].label}={placements[seat]}st"
                for seat in range(4)
            )
            warm_per = []
            for seat, agent_idx in enumerate(agent_indices):
                col = [row[seat] for row in step_timings][skip:]
                avg_ms = mean(col) * 1000 if col else 0.0
                warm_per.append(f"{labels[agent_idx]}={avg_ms:.0f}ms")
            print(f"\nGame {game_num}/{total_games}  arr={perm_idx+1}/6  seed={seed}  steps={steps}")
            print(f"  seats: {seat_strs}")
            print(f"  places: {place_strs}")
            print(f"  avg timing: {' '.join(warm_per)}")

            if step_timings:
                print(f"  {'step':>4}  " + "  ".join(f"{lbl[:8]:>10}" for lbl in role_map) + "  note")
                print(f"  {'-'*4}  " + "  ".join(f"{'-'*10}" for _ in role_map) + "  ----")
                for step_idx, row in enumerate(step_timings):
                    note = " <- excl" if step_idx < skip else ""
                    vals = "  ".join(f"{row[seat]*1000:>10.1f}" for seat in range(4))
                    print(f"  {step_idx:>4}  {vals}{note}")

    return {"warm": all_warm, "place_counts": place_counts, "total_games": total_games}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def print_timing_summary(label: str, times: list[float]) -> None:
    if times:
        avg = mean(times) * 1000
        sd  = stdev(times) * 1000 if len(times) > 1 else 0.0
        mn  = min(times) * 1000
        mx  = max(times) * 1000
        print(f"  {label}:")
        print(f"    warm steps  : {len(times)}")
        print(f"    avg         : {avg:.1f}ms  ±{sd:.1f}ms")
        print(f"    min / max   : {mn:.1f}ms / {mx:.1f}ms")
    else:
        print(f"  {label}: no data")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark per-step timing for packaged Kaggle agents"
    )
    parser.add_argument("agents", nargs="+", help="Agent tar.gz files")
    parser.add_argument("--n",           type=int, default=10,
                        help="Games per 2-player matchup (default 10)")
    parser.add_argument("--seeds",       type=int, default=5,
                        help="Seeds per seating arrangement in 4-player mode (default 5)")
    parser.add_argument("--seed",        type=int, default=0)
    parser.add_argument("--skip-steps",  type=int, default=1,
                        help="Steps excluded from timing averages (model load, default 1)")
    parser.add_argument("--policy-mode", choices=("deterministic", "stochastic"),
                        default="deterministic")
    parser.add_argument("--four-player", action="store_true",
                        help="4-player 6-rotation tournament mode (requires exactly 4 agents)")
    args = parser.parse_args()

    skip = args.skip_steps

    if args.four_player and len(args.agents) != 4:
        parser.error("--four-player requires exactly 4 agent tar.gz paths")

    labels = [Path(p).stem for p in args.agents]
    print(f"Loading agents (policy_mode={args.policy_mode})...")
    competitors = []
    for lbl, path in zip(labels, args.agents):
        print(f"  {lbl}")
        competitors.append(_ac.resolve_competitor(path, args.policy_mode))

    if args.four_player:
        # -------------------------------------------------------------------
        # 4-player 6-rotation tournament
        # -------------------------------------------------------------------
        total = 6 * args.seeds
        print(f"\n6 seating arrangements × {args.seeds} seeds = {total} games  |  "
              f"skip_steps={skip}")

        result = run_four_player_tournament(
            labels, competitors,
            n_seeds=args.seeds,
            base_seed=args.seed,
            skip=skip,
        )

        # ---- Timing summary -----------------------------------------------
        print(f"\n{'='*70}")
        print("TIMING SUMMARY")
        print(f"(first {skip} step(s) per game excluded)")
        print("=" * 70)
        for lbl in labels:
            print_timing_summary(lbl, result["warm"][lbl])

        # ---- Placement table -----------------------------------------------
        place_counts = result["place_counts"]
        total_games  = result["total_games"]
        print(f"\n{'='*70}")
        print("PLACEMENT TABLE  (how many times each agent finished 1st/2nd/3rd/4th)")
        print("=" * 70)
        col_w = max(len(lbl) for lbl in labels) + 2
        print(f"  {'':>{col_w}}  {'1st':>6}  {'2nd':>6}  {'3rd':>6}  {'4th':>6}  {'avg rank':>9}")
        print(f"  {'-'*col_w}  {'------':>6}  {'------':>6}  {'------':>6}  {'------':>6}  {'--------':>9}")
        for lbl in labels:
            c = place_counts[lbl]
            total_rank = sum((r+1)*c[r] for r in range(4))
            avg_rank = total_rank / total_games if total_games else 0.0
            print(f"  {lbl:>{col_w}}  {c[0]:>6}  {c[1]:>6}  {c[2]:>6}  {c[3]:>6}  {avg_rank:>9.2f}")

    else:
        # -------------------------------------------------------------------
        # 2-player round-robin
        # -------------------------------------------------------------------
        pairs = list(itertools.combinations(range(len(competitors)), 2))
        total_games = len(pairs) * args.n
        print(f"\n{len(pairs)} matchup(s) × {args.n} games = {total_games} total | "
              f"skip_steps={skip} | alternating seats")

        all_times: dict[str, list[float]] = {lbl: [] for lbl in labels}
        win_matrix: dict[tuple[int, int], int] = {}
        tie_counts: dict[tuple[int, int], int] = {}

        for i, j in pairs:
            res = run_matchup(
                labels[i], competitors[i],
                labels[j], competitors[j],
                n_games=args.n,
                base_seed=args.seed,
                skip=skip,
            )
            all_times[labels[i]].extend(res["warm"][labels[i]])
            all_times[labels[j]].extend(res["warm"][labels[j]])
            win_matrix[(i, j)] = res["wins"][labels[i]]
            win_matrix[(j, i)] = res["wins"][labels[j]]
            tie_counts[(i, j)]  = res["ties"]

        print(f"\n{'='*70}")
        print("OVERALL TIMING SUMMARY")
        print(f"(first {skip} step(s) per game excluded)")
        print("=" * 70)
        for lbl in labels:
            print_timing_summary(lbl, all_times[lbl])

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
