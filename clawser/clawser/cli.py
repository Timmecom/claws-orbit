from __future__ import annotations

import argparse
from pathlib import Path

from .board.similar_seeds import index_replays


def main() -> None:
    parser = argparse.ArgumentParser("clawser")
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index-boards")
    index.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.command == "index-boards":
        count = index_replays(args.paths or None)
        print(f"Indexed {count} replay boards.")

if __name__ == "__main__":
    main()
