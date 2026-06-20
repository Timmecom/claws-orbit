"""
Native Rust match runner for checkpoints, ONNX models, and rule-based agents.
"""
from __future__ import annotations

import argparse
import sys

from arena_core import (
    DEFAULT_REPLAY_DIR,
    POLICY_MODE_CHOICES,
    ROLE_LABELS,
    SEAT_SCHEDULE_CHOICES,
    policy_mode_to_deterministic,
    resolve_device,
    resolve_fill,
    resolve_policy_mode,
    resolve_players,
    run_series,
    summarize_free_for_all,
    summarize_head_to_head,
    wilson_lower_bound,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Head-to-head Orbit Wars match runner")
    parser.add_argument("agents", nargs="+", help="Competitor specs: rule-based key, .zip/.pt, or .onnx")
    parser.add_argument("--n", type=int, default=20, help="Number of games to play")
    parser.add_argument("--players", default="auto", choices=["auto", "2", "4"])
    parser.add_argument("--fill", choices=["random", "self"], default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--parallel-envs", type=int, default=64, help="Number of Rust envs to batch in parallel")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument(
        "--seat-schedule",
        choices=SEAT_SCHEDULE_CHOICES,
        default="cycle",
        help=(
            "4-player free-for-all seat ordering: cycle keeps the existing rotation; "
            "grouped fixes A to one seat, runs all six B/C/D arrangements on the same board seed, then advances seats."
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="Only print summary")
    parser.add_argument("--replay-every", type=int, default=0, help="Save a replay every N games")
    args = parser.parse_args()

    requested_players = args.players if args.players == "auto" else int(args.players)
    players = resolve_players(args.agents, requested_players)
    fill = resolve_fill(players, args.fill, args.agents, auto_from_players=args.players == "auto")
    policy_mode = resolve_policy_mode(args.agents, args.policy_mode)
    deterministic = policy_mode_to_deterministic(policy_mode)
    device = resolve_device(args.device)

    if players == 2 and len(args.agents) != 2:
        parser.error("2-player mode requires exactly 2 competitor specs.")
    if players == 4 and fill is None and len(args.agents) != 4:
        parser.error("4-player free-for-all requires exactly 4 competitor specs.")
    if players == 4 and fill is not None and len(args.agents) != 2:
        parser.error("4-player fill modes require exactly 2 primary competitor specs.")

    fill_label = fill if fill is not None else "none"
    print(
        f"Resolved evaluation config: players={players} fill={fill_label} "
        f"policy_mode={policy_mode} device={device} parallel_envs={args.parallel_envs} "
        f"seat_schedule={args.seat_schedule}"
    )

    results = run_series(
        agent_specs=args.agents,
        games=args.n,
        players=players,
        fill=fill,
        deterministic=deterministic,
        device=device,
        seed_base=args.seed,
        replay_dir=DEFAULT_REPLAY_DIR if args.replay_every > 0 else None,
        replay_every=args.replay_every,
        parallel_envs=args.parallel_envs,
        seat_schedule=args.seat_schedule,
    )

    if not args.quiet:
        for game_index, game in enumerate(results, start=1):
            seat_summary = " ".join(
                f"{role}={label}"
                for role, label in zip(game["role_map"], game["competitor_labels"], strict=False)
            )
            winner_summary = ",".join(game["winner_roles"])
            print(f"game {game_index:03d}/{args.n}  seats=[{seat_summary}]  winner={winner_summary}  steps={game['steps']}")
            if game["replay_path"]:
                print(f"  replay: {game['replay_path']}")

    print("\n" + "=" * 60)
    if players == 2 or fill is not None:
        wins_a, wins_b, ties = summarize_head_to_head(results)
        lower = wilson_lower_bound(wins_a, args.n) * 100.0
        print(f"A wins: {wins_a:3d}  ({wins_a / args.n * 100:.1f}%, 95% lower-bound {lower:.1f}%)")
        print(f"B wins: {wins_b:3d}  ({wins_b / args.n * 100:.1f}%)")
        print(f"Ties:   {ties:3d}")
        print("=" * 60)
        sys.exit(0 if wins_a >= wins_b else 1)

    wins, ties = summarize_free_for_all(results)
    for role in ROLE_LABELS:
        print(f"{role} wins: {wins[role]:3d}  ({wins[role] / args.n * 100:.1f}%)")
    print(f"Ties:   {ties:3d}")
    print("=" * 60)


if __name__ == "__main__":
    main()
