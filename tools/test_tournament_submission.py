#!/usr/bin/env python3
"""Integration smoke test for the producer-tournament submissions.

Loads a packaged tarball's main.agent directly (no torch needed) and plays a
full 2-player game against a baseline rule agent via the pure-Python
orbit_wars.interpreter, the same engine the arena uses. Verifies the game runs
to completion, every move is well-formed, and reports the winner. Also taps the
agent's internal controller to show how the champion evolves across steps.

Usage:
    python tools/test_tournament_submission.py submissions/producer_tournament_incremental.tar.gz
    python tools/test_tournament_submission.py submissions/producer_tournament_single_step.tar.gz --opponent producer_swarm
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python_version"))
sys.path.insert(0, str(REPO_ROOT / "test_agents_v2"))

import arena_core  # noqa: E402


def load_agent(tarball: Path):
    tmp = tempfile.mkdtemp(prefix="tournament_test_")
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(tmp, filter="data")
    main_path = Path(tmp) / "main.py"
    sys.path.insert(0, tmp)
    spec = importlib.util.spec_from_file_location("packaged_tournament_main", main_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tarball", type=Path)
    parser.add_argument("--opponent", default="producer",
                        help="Baseline rust rule agent for the non-tournament seats.")
    parser.add_argument("--players", type=int, default=2, choices=(2, 4),
                        help="Player count (default 2). 4 exercises the 6-seating tournament.")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    arena_core.install_kaggle_stub()
    module = load_agent(args.tarball)
    our_agent = module.agent
    controller = module._AGENT  # peek at champion evolution
    players = args.players
    # Our tournament agent sits at seat 0; baseline fills the rest.
    opps = {seat: arena_core.RustRuleAgentCallable(args.opponent) for seat in range(1, players)}

    import orbit_wars as py_orbit  # noqa: F401

    state, env = arena_core._initialize_game(players, args.seed)
    labels = ["tournament"] + [args.opponent] * (players - 1)
    roles = ["A", "B", "C", "D"][:players]
    champ_log = []
    t0 = time.time()
    max_loops = 600
    for _ in range(max_loops):
        if any(item.status == "DONE" for item in state):
            break
        for seat in range(players):
            obs = arena_core.serialize_observation(state[seat].observation)
            obs["player"] = seat
            if seat == 0:
                moves = our_agent(obs)
                champ_log.append((int(obs["step"]), controller._champion, controller._locked, len(moves)))
            else:
                moves = opps[seat](obs)
            for mv in moves:
                assert isinstance(mv, list) and len(mv) == 3, f"bad move {mv!r}"
                int(mv[0]); float(mv[1]); int(mv[2])
            state[seat].action = arena_core.normalize_moves(moves)
        state = py_orbit.interpreter(state, env)
        done = any(item.status == "DONE" for item in state)
        if not done:
            for seat, item in enumerate(state):
                item.observation.player = seat
                item.observation.step = int(getattr(item.observation, "step", 0) or 0) + 1
                item.observation.remainingOverageTime = 60.0
        if done:
            break

    elapsed = time.time() - t0
    final = arena_core.snapshot_state(state, roles, labels, players)
    winners = arena_core.compute_winner_seats(final["scores"])
    print(f"players           : {players}")
    print(f"opponent          : {args.opponent}")
    print(f"final step        : {final['step']}")
    print(f"scores            : {final['scores']}")
    print(f"winner seat(s)    : {winners}  -> {['tournament' if w==0 else args.opponent for w in winners]}")
    print(f"wall time         : {elapsed:.2f}s")
    print("champion evolution (step, champion, locked, n_moves):")
    last = None
    for step, champ, locked, n in champ_log[:12]:
        marker = "  <- changed" if champ != last else ""
        print(f"  step {step:>3}: {champ:<24} locked={locked} moves={n}{marker}")
        last = champ
    print(f"  ... final champion: {controller._champion} (locked={controller._locked})")


if __name__ == "__main__":
    main()
