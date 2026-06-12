"""
Roll a competitor for a few episodes and report action legality metrics.
"""
from __future__ import annotations

import argparse

from arena_core import (
    POLICY_MODE_CHOICES,
    diagnostic_rollout,
    policy_mode_to_deterministic,
    resolve_device,
    resolve_fill,
    resolve_policy_mode,
    resolve_players,
    run_series,
    summarize_head_to_head,
)


def print_report(label: str, stats: dict[str, float], wins_a: int, wins_b: int, ties: int) -> None:
    print(label)
    for key, value in stats.items():
        print(f"  {key}: {value:.6f}")
    print(f"  head_to_head: A={wins_a} B={wins_b} T={ties}")


def probe_configuration(
    agent: str,
    opponent: str,
    episodes: int,
    players: int,
    policy_mode: str,
    device: str,
) -> tuple[dict[str, float], int, int, int]:
    deterministic = policy_mode_to_deterministic(policy_mode)
    fill = resolve_fill(players, None, [agent, opponent], auto_from_players=True)
    stats = diagnostic_rollout(
        agent_spec=agent,
        opponent_spec=opponent,
        episodes=episodes,
        players=players,
        deterministic=deterministic,
        device=device,
    )
    results = run_series(
        agent_specs=[agent, opponent],
        games=episodes,
        players=players,
        fill=fill,
        deterministic=deterministic,
        device=device,
        seed_base=0,
        parallel_envs=max(1, min(episodes, 64)),
    )
    wins_a, wins_b, ties = summarize_head_to_head(results)
    return stats, wins_a, wins_b, ties


def main() -> None:
    parser = argparse.ArgumentParser(description="Action legality diagnostics for checkpoints, ONNX, and rule-based agents")
    parser.add_argument("agent", help="Competitor spec: rule-based key, .zip/.pt, or .onnx")
    parser.add_argument("--opponent", default="random", help="Opponent spec for the rollout")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--players", default="auto", choices=["auto", "2", "4"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument("--probe-all", action="store_true", help="Probe 2p/4p x deterministic/stochastic for the same checkpoint")
    args = parser.parse_args()
    device = resolve_device(args.device)

    if args.probe_all:
        for players in (2, 4):
            for policy_mode in ("deterministic", "stochastic"):
                stats, wins_a, wins_b, ties = probe_configuration(
                    agent=args.agent,
                    opponent=args.opponent,
                    episodes=args.episodes,
                    players=players,
                    policy_mode=policy_mode,
                    device=device,
                )
                fill = resolve_fill(players, None, [args.agent, args.opponent], auto_from_players=True)
                print_report(
                    f"players={players} fill={fill or 'none'} policy_mode={policy_mode}",
                    stats,
                    wins_a,
                    wins_b,
                    ties,
                )
        return

    requested_players = args.players if args.players == "auto" else int(args.players)
    players = resolve_players([args.agent, args.opponent], requested_players)
    fill = resolve_fill(players, None, [args.agent, args.opponent], auto_from_players=True)
    policy_mode = resolve_policy_mode([args.agent, args.opponent], args.policy_mode)
    stats, wins_a, wins_b, ties = probe_configuration(
        agent=args.agent,
        opponent=args.opponent,
        episodes=args.episodes,
        players=players,
        policy_mode=policy_mode,
        device=device,
    )
    print_report(
        f"Resolved evaluation config: players={players} fill={fill or 'none'} policy_mode={policy_mode}",
        stats,
        wins_a,
        wins_b,
        ties,
    )


if __name__ == "__main__":
    main()
