"""
Run a native Rust match, save a replay, and optionally open the viewer.
"""
from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from arena_core import (
    DEFAULT_REPLAY_DIR,
    POLICY_MODE_CHOICES,
    policy_mode_to_deterministic,
    resolve_fill,
    resolve_policy_mode,
    resolve_players,
    run_series,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a native Rust Orbit Wars match")
    parser.add_argument("agents", nargs="+", help="2 specs for duel mode, or 4 for free-for-all")
    parser.add_argument("--players", default="auto", choices=["auto", "2", "4"])
    parser.add_argument("--fill", choices=["random", "self"], default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument(
        "--show-probs",
        action="store_true",
        help="Overlay NN and heuristic P(win) per seat in the saved viewer replay.",
    )
    parser.add_argument(
        "--show-rewards",
        action="store_true",
        help="Overlay reward margins and cumulative reward per seat in the saved viewer replay.",
    )
    parser.add_argument("--open", action="store_true", help="Open viewer.html after saving replay_data.js")
    args = parser.parse_args()

    requested_players = args.players if args.players == "auto" else int(args.players)
    players = resolve_players(args.agents, requested_players)
    fill = resolve_fill(players, args.fill, args.agents, auto_from_players=args.players == "auto")
    policy_mode = resolve_policy_mode(args.agents, args.policy_mode)
    deterministic = policy_mode_to_deterministic(policy_mode)

    if players == 2 and len(args.agents) != 2:
        parser.error("2-player watch mode requires exactly 2 competitor specs.")
    if players == 4 and fill is None and len(args.agents) != 4:
        parser.error("4-player free-for-all watch mode requires exactly 4 competitor specs.")
    if players == 4 and fill is not None and len(args.agents) != 2:
        parser.error("4-player fill watch mode requires exactly 2 primary competitor specs.")

    print(f"Resolved evaluation config: players={players} fill={fill or 'none'} policy_mode={policy_mode}")

    results = run_series(
        agent_specs=args.agents,
        games=1,
        players=players,
        fill=fill,
        deterministic=deterministic,
        device=args.device,
        seed_base=args.seed,
        replay_dir=DEFAULT_REPLAY_DIR,
        replay_every=1,
        show_probs=args.show_probs,
        show_rewards=args.show_rewards,
    )
    replay_path = results[0]["replay_path"]
    print(f"Replay saved to: {replay_path}")

    if args.open:
        viewer_path = Path(__file__).resolve().parent / "viewer.html"
        webbrowser.open(viewer_path.as_uri())


if __name__ == "__main__":
    main()
