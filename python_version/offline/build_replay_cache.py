"""Prewarm the parsed-replay cache used by ``offline.extract_transitions``.

The cache stores the exact JSON replay object via pickle and invalidates entries
by source file mtime+size. It does not change labels; it only removes repeated
JSON parsing cost across benchmark/extraction runs.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from offline.extract_transitions import _load_replay


def main() -> None:
    ap = argparse.ArgumentParser(description="Build parsed replay cache.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--max-episodes", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
    by_file: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_file[row["file"]].append(row)
    files = sorted(by_file)
    if args.max_episodes:
        files = files[: args.max_episodes]

    os.makedirs(args.cache_dir, exist_ok=True)
    for idx, path in enumerate(files, 1):
        replay = _load_replay(path, args.cache_dir)
        steps = len(replay.get("steps") or [])
        print(f"[{idx}/{len(files)}] cached {os.path.basename(path)} steps={steps}")


if __name__ == "__main__":
    main()
