"""自動で設置済みの全エージェントを総当たりさせて Elo ランキングを出すスクリプト.

`submissions/*.tar.gz`、`rule-agents/*.py`、`checkpoints_for_training/*.zip`、
ビルトイン (random/starter) を自動列挙して `test_agents_v2/tournament.py` に流す。
tournament 側のキャッシュが効くので、追加・再実行時は計算済みペアはスキップされる。

使い方:
    python score_all.py --dry-run                # 検出されるエージェント一覧だけ確認
    python score_all.py --n 2                    # 設定済み全部 (checkpoints 除外)、各ペア2試合
    python score_all.py --include-checkpoints    # .zip checkpoints も含める (Rust env 必要)
    python score_all.py --include "smoke7|v229"  # 名前で絞る (regex, OR 結合)
    python score_all.py --exclude "stoch"        # stochastic mode を除外
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_TOURNAMENT_DIR = _HERE / "test_agents_v2"

# default panel sources
_BUILTINS = ["random", "starter"]
_RULE_DIR = _HERE / "rule-agents"
_SUB_DIR = _HERE / "submissions"
_CKPT_DIR = _HERE / "checkpoints_for_training"
_SUB_SKIP = {"sample.tar.gz"}


def discover_agents(*, include_checkpoints: bool) -> list[str]:
    agents: list[str] = list(_BUILTINS)

    for p in sorted(_RULE_DIR.glob("*.py")):
        agents.append(str(p.relative_to(_HERE)))

    for p in sorted(_SUB_DIR.glob("*.tar.gz")):
        if p.name in _SUB_SKIP:
            continue
        agents.append(str(p.relative_to(_HERE)))

    if include_checkpoints:
        for p in sorted(_CKPT_DIR.glob("*.zip")):
            agents.append(str(p.relative_to(_HERE)))

    return agents


def apply_filters(agents: list[str], includes: list[str], excludes: list[str]) -> list[str]:
    if includes:
        pat = re.compile("|".join(includes))
        agents = [a for a in agents if pat.search(a)]
    if excludes:
        pat = re.compile("|".join(excludes))
        agents = [a for a in agents if not pat.search(a)]
    return agents


def estimate_seconds(n_agents: int, games_per_pair: int, sec_per_game: float = 30.0) -> float:
    pairings = n_agents * (n_agents - 1) // 2
    return pairings * games_per_pair * sec_per_game


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto round-robin over all installed agents.")
    parser.add_argument("--n", type=int, default=2, help="Games per pairing (default: 2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--include-checkpoints", action="store_true", help="Include .zip training checkpoints (needs Rust env)")
    parser.add_argument("--include", action="append", default=[], help="Regex include filter (can be repeated)")
    parser.add_argument("--exclude", action="append", default=[], help="Regex exclude filter (can be repeated)")
    parser.add_argument("--config-out", type=str, default=str(_TOURNAMENT_DIR / "tournament_all.json"))
    parser.add_argument("--dry-run", action="store_true", help="Print roster and ETA, then exit")
    parser.add_argument("--refresh-all", action="store_true", help="Ignore tournament cache and recompute every pairing")
    parser.add_argument("--policy-mode", choices=["deterministic", "stochastic"], default=None)
    parser.add_argument("--players", choices=["auto", "2", "4"], default="2")
    args = parser.parse_args()

    agents = discover_agents(include_checkpoints=args.include_checkpoints)
    agents = apply_filters(agents, args.include, args.exclude)

    if len(agents) < 2:
        print(f"Need at least 2 agents, found {len(agents)}", file=sys.stderr)
        return 1

    pairings = len(agents) * (len(agents) - 1) // 2
    eta = estimate_seconds(len(agents), args.n)
    print(f"Discovered {len(agents)} agents → {pairings} pairings × {args.n} games = {pairings * args.n} total games")
    print(f"ETA (rough, assumes ~30s/game, ignores cache): {fmt_duration(eta)}")
    print()
    for label in agents:
        print(f"  {label}")
    print()

    if args.dry_run:
        return 0

    config: dict = {
        "agents": agents,
        "n": args.n,
        "seed": args.seed,
        "players": args.players,
        "fill": None,
    }
    if args.policy_mode is not None:
        config["policy_mode"] = args.policy_mode

    config_path = Path(args.config_out)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Config written to: {config_path}")
    print()

    cmd = [sys.executable, str(_TOURNAMENT_DIR / "tournament.py"), "--config", str(config_path)]
    if args.refresh_all:
        cmd.append("--refresh-all")

    print("$ " + " ".join(cmd))
    print()
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
