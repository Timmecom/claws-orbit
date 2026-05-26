"""
Quick sanity check that a competitor can play a native Rust match.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arena_core import (
    POLICY_MODE_CHOICES,
    diagnostic_rollout,
    policy_mode_to_deterministic,
    resolve_fill,
    resolve_policy_mode,
    resolve_players,
    run_series,
    summarize_head_to_head,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test a competitor in the Rust-native arena")
    parser.add_argument("agent", help="Competitor spec: rule-based key, .zip/.pt, or .onnx")
    parser.add_argument("--opponent", default="random", help="Opponent spec for the smoke match")
    parser.add_argument("--players", default="auto", choices=["auto", "2", "4"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    args = parser.parse_args()

    requested_players = args.players if args.players == "auto" else int(args.players)
    players = resolve_players([args.agent, args.opponent], requested_players)
    fill = resolve_fill(players, None, [args.agent, args.opponent], auto_from_players=True)
    policy_mode = resolve_policy_mode([args.agent, args.opponent], args.policy_mode)
    deterministic = policy_mode_to_deterministic(policy_mode)

    print(f"Resolved evaluation config: players={players} fill={fill or 'none'} policy_mode={policy_mode}")

    results = run_series(
        agent_specs=[args.agent, args.opponent],
        games=1,
        players=players,
        fill=fill,
        deterministic=deterministic,
        device=args.device,
        seed_base=0,
    )
    wins_a, wins_b, ties = summarize_head_to_head(results)
    diag = diagnostic_rollout(
        agent_spec=args.agent,
        opponent_spec=args.opponent,
        episodes=1,
        players=players,
        deterministic=deterministic,
        device=args.device,
    )

    game = results[0]
    print(f"Completed native smoke match in {game['steps']} steps.")
    print(f"Winner roles: {', '.join(game['winner_roles'])}")
    print(f"Head-to-head summary: A={wins_a} B={wins_b} T={ties}")
    print("Legality diagnostics:")
    for key, value in diag.items():
        print(f"  {key}: {value:.4f}")

    if game["done"] is False:
        print("Match did not terminate cleanly.")
        sys.exit(1)


if __name__ == "__main__":
    main()
