from __future__ import annotations

import argparse
import sys
import webbrowser

try:
    from . import arena_core
    from .human_agent import make_human_callable
    from .human_server import start_http_server
    from .human_session import HumanGameSession
except ImportError:
    import arena_core
    from human_agent import make_human_callable
    from human_server import start_http_server
    from human_session import HumanGameSession


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a local human-in-the-loop Orbit Wars match.")
    parser.add_argument("--opponent", default="starter", help="Bot spec to play against.")
    parser.add_argument("--seat", choices=["A", "B"], default="A", help="Human seat.")
    parser.add_argument("--policy-mode", choices=arena_core.POLICY_MODE_CHOICES, default="deterministic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=0, help="Local HTTP port; 0 picks a free port.")
    parser.add_argument("--turn-timeout", type=float, default=600.0)
    parser.add_argument("--you-label", default="You")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser automatically.")
    parser.add_argument("--no-prompt-on-exit", action="store_true", help="Do not wait for Enter after the match.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict | None:
    args = parse_args(argv)
    human_seat = 0 if args.seat == "A" else 1
    opponent = arena_core.resolve_competitor(args.opponent, args.policy_mode)
    labels = [args.you_label, opponent.label] if human_seat == 0 else [opponent.label, args.you_label]
    role_map = ["A", "B"]
    session = HumanGameSession(my_seat=human_seat, role_map=role_map, competitor_labels=labels)
    server = start_http_server(session, host="127.0.0.1", port=args.port)
    host, port = server.server_address
    url = f"http://{host}:{port}/"
    print(f"Human UI: {url}")
    if not args.no_open:
        webbrowser.open(url)

    human_callable = make_human_callable(session, timeout_s=args.turn_timeout)
    human_competitor = arena_core.Competitor(
        spec="human",
        label=args.you_label,
        kind="human",
        agent=human_callable,
        metadata=None,
    )
    arena_core._COMPETITOR_CACHE[("human", args.policy_mode)] = human_competitor
    agent_specs = ["human", args.opponent] if human_seat == 0 else [args.opponent, "human"]

    try:
        results = arena_core.run_series(
            agent_specs=agent_specs,
            games=1,
            players=2,
            policy_mode=args.policy_mode,
            seed_base=args.seed,
            replay_dir=arena_core.DEFAULT_REPLAY_DIR,
            replay_every=1,
        )
        result = results[0]
        session.mark_done(result)
        print(f"Game over. Winner: {', '.join(result['winner_labels'])}. Replay: {result['replay_path']}")
        return result
    finally:
        if not args.no_prompt_on_exit:
            try:
                input("Press Enter to close the local human-play server...")
            except EOFError:
                pass
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main(sys.argv[1:])
