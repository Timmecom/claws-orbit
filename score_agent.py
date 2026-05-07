"""仮のエージェント採点スクリプト.

固定パネル(random / starter / rule-agents/v2_value.py)に対して指定エージェントを
対戦させ、対戦相手ごとの難度で重み付けした 0-100 のコンポジットスコアを出す。

Usage:
    python score_agent.py <agent_spec> [--n 10] [--seed 0] [--out score.json]
                                       [--panel light|default]

agent_spec は test_agents_v2/run_match.py と同じ形式 (built-in key, .py, .tar.gz, .zip)。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "test_agents_v2"))

from arena_core import (  # type: ignore[import-not-found]  # noqa: E402
    POLICY_MODE_CHOICES,
    label_for_spec,
    resolve_fill,
    resolve_players,
    resolve_policy_mode,
    run_series,
    summarize_pairing_stats,
)


# (label, spec, weight) — weight is the difficulty multiplier in the composite.
_PANELS: dict[str, list[tuple[str, str, float]]] = {
    "light": [
        ("random", "random", 1.0),
        ("starter", "starter", 2.0),
    ],
    "default": [
        ("random", "random", 1.0),
        ("starter", "starter", 2.0),
        ("v2_value", str(_HERE / "rule-agents" / "v2_value.py"), 3.0),
    ],
}


def _score_vs(
    agent_spec: str,
    opponent_spec: str,
    *,
    games: int,
    seed: int,
    policy_mode: str,
) -> dict:
    players = resolve_players([agent_spec, opponent_spec], "auto")
    fill = resolve_fill(players, None, [agent_spec, opponent_spec], auto_from_players=True)
    results = run_series(
        agent_specs=[agent_spec, opponent_spec],
        games=games,
        players=players,
        fill=fill,
        policy_mode=policy_mode,
        seed_base=seed,
    )
    stats = summarize_pairing_stats(results)
    counted = max(int(stats["games"]), 1)
    win_rate = stats["wins_a"] / counted * 100.0
    return {
        "wins": int(stats["wins_a"]),
        "losses": int(stats["wins_b"]),
        "ties": int(stats["ties"]),
        "games": counted,
        "win_rate_pct": round(win_rate, 2),
        "avg_steps": round(float(stats["avg_steps"]), 1),
        "avg_ships_self": round(float(stats["avg_ships_a"]), 1),
        "avg_ships_opp": round(float(stats["avg_ships_b"]), 1),
        "survival_pct": round(float(stats["survival_a"]) * 100.0, 1),
        "players": players,
        "fill": fill,
    }


def _composite(rows: list[dict]) -> float:
    total_weight = sum(row["weight"] for row in rows)
    if total_weight <= 0:
        return 0.0
    weighted = sum(row["win_rate_pct"] * row["weight"] for row in rows)
    return round(weighted / total_weight, 2)


def _print_table(agent_label: str, rows: list[dict], composite: float) -> None:
    bar = "=" * 78
    print(bar)
    print(f"Scoring agent: {agent_label}")
    print(bar)
    print(f"{'opponent':<14} {'n':>3}  {'W-T-L':>9}  {'win%':>5}  {'steps':>6}  {'ships(s/o)':>13}  {'surv%':>5}  {'w':>3}")
    for row in rows:
        wtl = f"{row['wins']}-{row['ties']}-{row['losses']}"
        ships = f"{row['avg_ships_self']:.0f}/{row['avg_ships_opp']:.0f}"
        print(
            f"{row['label']:<14} {row['games']:>3}  {wtl:>9}  "
            f"{row['win_rate_pct']:5.1f}  {row['avg_steps']:6.1f}  "
            f"{ships:>13}  {row['survival_pct']:5.1f}  {row['weight']:>3.0f}"
        )
    print(bar)
    print(f"Composite score: {composite:.2f} / 100  (weighted by difficulty)")
    print(bar)


def main() -> int:
    parser = argparse.ArgumentParser(description="Provisional agent scorer.")
    parser.add_argument("agent", help="Agent spec: built-in key, .py, .tar.gz, or .zip")
    parser.add_argument("--n", type=int, default=10, help="Games per opponent (default: 10)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument("--panel", choices=sorted(_PANELS.keys()), default="default")
    parser.add_argument("--out", type=str, default=None, help="Path to write the JSON report")
    args = parser.parse_args()

    panel = _PANELS[args.panel]
    agent_label = label_for_spec(args.agent)

    rows: list[dict] = []
    for opp_label, opp_spec, weight in panel:
        policy_mode = resolve_policy_mode([args.agent, opp_spec], args.policy_mode)
        stats = _score_vs(
            args.agent,
            opp_spec,
            games=args.n,
            seed=args.seed,
            policy_mode=policy_mode,
        )
        rows.append({"label": opp_label, "spec": opp_spec, "weight": weight, "policy_mode": policy_mode, **stats})

    composite = _composite(rows)
    _print_table(agent_label, rows, composite)

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "agent": {"spec": args.agent, "label": agent_label},
        "panel": args.panel,
        "settings": {"n": args.n, "seed": args.seed},
        "composite_score": composite,
        "opponents": rows,
    }
    out_path = Path(args.out) if args.out else _HERE / f"score_{agent_label}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON written to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
