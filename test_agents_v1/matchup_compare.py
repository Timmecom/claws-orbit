"""
Compare every agent in one group against every opponent in another group.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Sequence

try:
    from arena_core import (
        POLICY_MODE_CHOICES,
        label_for_spec,
        policy_mode_to_deterministic,
        resolve_device,
        resolve_fill,
        resolve_policy_mode,
        resolve_players,
        run_series,
        summarize_head_to_head,
    )
except ModuleNotFoundError:
    from test_agents_v1.arena_core import (
        POLICY_MODE_CHOICES,
        label_for_spec,
        policy_mode_to_deterministic,
        resolve_device,
        resolve_fill,
        resolve_policy_mode,
        resolve_players,
        run_series,
        summarize_head_to_head,
    )


@dataclass(frozen=True)
class MatchupResult:
    agent: str
    opponent: str
    wins: int
    losses: int
    ties: int

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def confidence_label(self) -> str:
        decisive_games = self.wins + self.losses
        if decisive_games == 0:
            return "inconclusive/noise"

        smaller_side = min(self.wins, self.losses)
        cumulative = sum(
            math.comb(decisive_games, wins) for wins in range(smaller_side + 1)
        ) / (2 ** decisive_games)
        p_value = min(1.0, 2.0 * cumulative)
        if p_value >= 0.05:
            return "inconclusive/noise"
        return "statistically better" if self.wins > self.losses else "statistically worse"

    def cell(self) -> str:
        return f"{self.wins}-{self.losses}-{self.ties} ({self.win_rate:.0%})"


def run_comparison(
    agents: Sequence[str],
    opponents: Sequence[str],
    *,
    games: int,
    requested_players: int | str = "auto",
    requested_fill: str | None = None,
    policy_mode: str | None = None,
    device: str = "cpu",
    seed: int = 0,
    parallel_envs: int = 64,
) -> list[MatchupResult]:
    if games <= 0:
        raise ValueError("games must be greater than zero")
    if not agents or not opponents:
        raise ValueError("both agent groups must contain at least one competitor")

    all_specs = list(dict.fromkeys([*agents, *opponents]))
    resolved_policy_mode = resolve_policy_mode(all_specs, policy_mode)
    deterministic = policy_mode_to_deterministic(resolved_policy_mode)
    resolved_device = resolve_device(device)
    results: list[MatchupResult] = []
    total = len(agents) * len(opponents)
    competitor_cache = {}

    for matchup_index, (agent, opponent) in enumerate(
        ((agent, opponent) for agent in agents for opponent in opponents)
    ):
        pair = [agent, opponent]
        players = resolve_players(pair, requested_players)
        fill = resolve_fill(
            players,
            requested_fill,
            pair,
            auto_from_players=requested_players == "auto",
        )
        if players == 4 and fill is None:
            raise ValueError(
                "Pairwise comparison in 4-player mode requires --fill random or --fill self"
            )

        pair_results = run_series(
            agent_specs=pair,
            games=games,
            players=players,
            fill=fill,
            deterministic=deterministic,
            device=resolved_device,
            seed_base=seed + matchup_index * games,
            parallel_envs=parallel_envs,
            competitor_cache=competitor_cache,
        )
        wins, losses, ties = summarize_head_to_head(pair_results)
        result = MatchupResult(agent, opponent, wins, losses, ties)
        results.append(result)
        print(
            f"[{matchup_index + 1:>{len(str(total))}}/{total}] "
            f"{label_for_spec(agent)} vs {label_for_spec(opponent)}: "
            f"{result.cell()}  95% confidence: {result.confidence_label}",
            flush=True,
        )

    return results


def render_table(
    agents: Sequence[str],
    opponents: Sequence[str],
    results: Sequence[MatchupResult],
) -> str:
    by_pair = {(result.agent, result.opponent): result for result in results}
    headers = ["Agent", *(label_for_spec(spec) for spec in opponents)]
    rows = [
        [
            label_for_spec(agent),
            *(by_pair[(agent, opponent)].cell() for opponent in opponents),
        ]
        for agent in agents
    ]
    widths = [
        max(len(str(row[index])) for row in [headers, *rows])
        for index in range(len(headers))
    ]

    def format_row(row: Sequence[str]) -> str:
        return " | ".join(str(value).ljust(widths[index]) for index, value in enumerate(row))

    separator = "-+-".join("-" * width for width in widths)
    return "\n".join([format_row(headers), separator, *(format_row(row) for row in rows)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run every agent in one group against every opponent in another group."
    )
    parser.add_argument("--agents", nargs="+", required=True, help="Agents to compare (table rows)")
    parser.add_argument(
        "--opponents",
        nargs="+",
        required=True,
        help="Baseline opponents (table columns)",
    )
    parser.add_argument("--n", type=int, default=20, help="Games per matchup")
    parser.add_argument("--players", default="auto", choices=["auto", "2", "4"])
    parser.add_argument("--fill", choices=["random", "self"], default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--parallel-envs", type=int, default=64)
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    requested_players = args.players if args.players == "auto" else int(args.players)
    try:
        results = run_comparison(
            args.agents,
            args.opponents,
            games=args.n,
            requested_players=requested_players,
            requested_fill=args.fill,
            policy_mode=args.policy_mode,
            device=args.device,
            seed=args.seed,
            parallel_envs=args.parallel_envs,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print("\nResults (row-agent W-L-T and win rate)")
    print(render_table(args.agents, args.opponents, results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
