"""Minimal stdin/stdout worker for Kaggle-style rule-based scripts.

Run as a child process by the main tournament. Reads length-prefixed
pickled obs dicts from stdin and writes length-prefixed `(ok, payload)`
pickled results to stdout, where:
  ok=True  → payload is the move list
  ok=False → payload is a "ExcType: message" error string

The whole point of this file is that it imports **nothing heavy** —
no torch, no orbit_env, no arena_core, no orbit_wars_rs. That keeps
each worker's RSS small (a few hundred MB instead of multi-GB with CUDA
libraries), so spawning 16 workers doesn't exhaust the Windows paging
file.

Protocol (binary, on each pipe direction):
    [4 bytes big-endian length N][N bytes pickle payload]
A length of 0 means "shut down".
"""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import struct
import sys
import types
from collections import namedtuple


def _install_kaggle_stub() -> None:
    name = "kaggle_environments.envs.orbit_wars.orbit_wars"
    if name in sys.modules:
        return
    accum: list[str] = []
    for part in name.split("."):
        accum.append(part)
        n = ".".join(accum)
        if n not in sys.modules:
            mod = types.ModuleType(n)
            mod.__path__ = []  # mark as package-like
            sys.modules[n] = mod
    leaf = sys.modules[name]
    leaf.Planet = namedtuple(
        "Planet",
        ["id", "owner", "x", "y", "radius", "ships", "production", "init_x", "init_y", "is_comet"],
    )
    leaf.Fleet = namedtuple(
        "Fleet",
        ["id", "owner", "x", "y", "angle", "from_planet_id", "ships"],
    )


def _read_exact(stream, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def _write_frame(stream, payload: bytes) -> None:
    stream.write(struct.pack(">I", len(payload)))
    stream.write(payload)
    stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True, help="Path to the Kaggle-style .py agent")
    parser.add_argument("--script-dir", default=None, help="Optional dir to add to sys.path before import")
    args = parser.parse_args()

    _install_kaggle_stub()

    if args.script_dir:
        if args.script_dir not in sys.path:
            sys.path.insert(0, args.script_dir)

    spec = importlib.util.spec_from_file_location("_kaggle_loaded_agent", args.script)
    if spec is None or spec.loader is None:
        print(f"_kaggle_worker: could not load {args.script}", file=sys.stderr)
        return 1
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agent_fn = getattr(mod, "agent", None)
    if not callable(agent_fn):
        print(f"_kaggle_worker: {args.script} has no top-level `agent`", file=sys.stderr)
        return 1

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        header = _read_exact(stdin, 4)
        if header is None:
            break  # parent closed → shut down
        size = struct.unpack(">I", header)[0]
        if size == 0:
            break  # explicit shutdown signal
        payload = _read_exact(stdin, size)
        if payload is None:
            break
        try:
            obs = pickle.loads(payload)
            moves = list(agent_fn(obs) or [])
            resp = pickle.dumps((True, moves), protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001
            resp = pickle.dumps(
                (False, f"{type(exc).__name__}: {exc}"),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        _write_frame(stdout, resp)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
