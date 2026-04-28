"""
Round-robin tournament runner with pairwise matrix and Elo-style ratings.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from arena_core import (
    POLICY_MODE_CHOICES,
    label_for_spec,
    policy_mode_to_deterministic,
    resolve_fill,
    resolve_policy_mode,
    resolve_players,
    run_series,
    summarize_pairing_stats,
    update_elo,
)


_PLAYERS_CHOICES = ["auto", "2", "4"]
_FILL_CHOICES = ["random", "self"]
_DEFAULTS = {
    "n": 10,
    "players": "auto",
    "fill": None,
    "seed": 0,
    "device": "cpu",
    "parallel_envs": 64,
    "policy_mode": None,
}
_CONFIG_KEYS = {"agents", *_DEFAULTS.keys()}


def _resolve_config_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_file():
        return p
    sibling = Path(__file__).resolve().parent / raw
    if sibling.is_file():
        return sibling
    raise FileNotFoundError(f"Config file not found: {raw}")


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a JSON object.")
    unknown = set(data.keys()) - _CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
    if "agents" in data and not (isinstance(data["agents"], list) and all(isinstance(a, str) for a in data["agents"])):
        raise ValueError(f"Config {path}: 'agents' must be a list of strings.")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-robin Orbit Wars tournament")
    parser.add_argument("agents", nargs="*", help="Competitor specs: rule-based key, .zip/.pt, or .onnx")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON config (resolved against cwd, then test_agents_v1/)")
    parser.add_argument("--n", type=int, default=None, help="Games per pairing")
    parser.add_argument("--players", default=None, choices=_PLAYERS_CHOICES)
    parser.add_argument("--fill", choices=_FILL_CHOICES, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--parallel-envs", type=int, default=None, help="Number of Rust envs to batch in parallel per pairing")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    args = parser.parse_args()

    config: dict = {}
    if args.config is not None:
        config = _load_config(_resolve_config_path(args.config))

    agents: list[str] = list(args.agents) if args.agents else list(config.get("agents", []))
    if len(agents) < 2:
        parser.error("Need at least two competitors (provide on CLI or via --config).")

    def pick(name: str):
        cli_val = getattr(args, name)
        if cli_val is not None:
            return cli_val
        if name in config:
            return config[name]
        return _DEFAULTS[name]

    n = pick("n")
    players_arg = pick("players")
    if players_arg not in _PLAYERS_CHOICES:
        parser.error(f"Invalid players value: {players_arg!r} (choose from {_PLAYERS_CHOICES})")
    fill_arg = pick("fill")
    if fill_arg is not None and fill_arg not in _FILL_CHOICES:
        parser.error(f"Invalid fill value: {fill_arg!r} (choose from {_FILL_CHOICES})")
    seed = pick("seed")
    device = pick("device")
    parallel_envs = pick("parallel_envs")
    policy_mode = pick("policy_mode")
    if policy_mode is not None and policy_mode not in POLICY_MODE_CHOICES:
        parser.error(f"Invalid policy_mode: {policy_mode!r} (choose from {list(POLICY_MODE_CHOICES)})")

    requested_players = players_arg if players_arg == "auto" else int(players_arg)
    players = resolve_players(agents, requested_players)
    fill = resolve_fill(players, fill_arg, agents, auto_from_players=players_arg == "auto")
    policy_mode = resolve_policy_mode(agents, policy_mode)
    deterministic = policy_mode_to_deterministic(policy_mode)

    if players == 4 and fill is None:
        parser.error("Tournament mode uses pairwise comparisons, so 4-player tournaments require --fill random or --fill self.")

    print(
        f"Resolved evaluation config: players={players} fill={fill or 'none'} "
        f"policy_mode={policy_mode} parallel_envs={parallel_envs}"
    )

    labels = [label_for_spec(agent) for agent in agents]
    wins_total = {label: 0 for label in labels}
    ties_total = {label: 0 for label in labels}
    games_total = {label: 0 for label in labels}
    steps_sum = {label: 0.0 for label in labels}
    ships_sum = {label: 0.0 for label in labels}
    planets_sum = {label: 0.0 for label in labels}
    alive_sum = {label: 0.0 for label in labels}
    ratings = {label: 1500.0 for label in labels}
    matrix: dict[tuple[int, int], tuple[int, int, int]] = {}

    # Use the SAME seed_base for every pairing so each pairing's game g runs on
    # the same starting map. Combined with the A/B seat alternation inside
    # build_roster, this isolates pairwise differences to policy strength
    # rather than RNG luck — the standard "shared seed pool" tournament design.
    for pair_index, (i, j) in enumerate(itertools.combinations(range(len(agents)), 2)):
        results = run_series(
            agent_specs=[agents[i], agents[j]],
            games=n,
            players=players,
            fill=fill,
            deterministic=deterministic,
            device=device,
            seed_base=seed,
            parallel_envs=parallel_envs,
        )
        stats = summarize_pairing_stats(results)
        wins_a = stats["wins_a"]
        wins_b = stats["wins_b"]
        ties = stats["ties"]
        counted = stats["games"]
        matrix[(i, j)] = (wins_a, wins_b, ties)
        matrix[(j, i)] = (wins_b, wins_a, ties)

        wins_total[labels[i]] += wins_a
        wins_total[labels[j]] += wins_b
        ties_total[labels[i]] += ties
        ties_total[labels[j]] += ties
        games_total[labels[i]] += counted
        games_total[labels[j]] += counted
        steps_sum[labels[i]] += stats["avg_steps"] * counted
        steps_sum[labels[j]] += stats["avg_steps"] * counted
        ships_sum[labels[i]] += stats["avg_ships_a"] * counted
        ships_sum[labels[j]] += stats["avg_ships_b"] * counted
        planets_sum[labels[i]] += stats["avg_planets_a"] * counted
        planets_sum[labels[j]] += stats["avg_planets_b"] * counted
        alive_sum[labels[i]] += stats["survival_a"] * counted
        alive_sum[labels[j]] += stats["survival_b"] * counted
        update_elo(ratings, labels[i], labels[j], wins_a, wins_b, ties)

        print(
            f"{labels[i]:<14} vs {labels[j]:<14} "
            f"-> {wins_a}-{wins_b} (ties {ties})  "
            f"avg_steps={stats['avg_steps']:5.1f}  "
            f"ships {stats['avg_ships_a']:5.1f}/{stats['avg_ships_b']:5.1f}  "
            f"planets {stats['avg_planets_a']:4.1f}/{stats['avg_planets_b']:4.1f}  "
            f"surv {stats['survival_a']*100:4.0f}%/{stats['survival_b']*100:4.0f}%"
        )

    print("\n" + "=" * 110)
    print("TOURNAMENT STANDINGS")
    print("=" * 110)
    print(
        f"{'#':>2}  {'agent':<20}  {'W-T-L':>9}  {'win%':>5}  {'elo':>7}  "
        f"{'avg_steps':>9}  {'avg_ships':>9}  {'avg_planets':>11}  {'surv%':>5}"
    )
    ranked = sorted(labels, key=lambda label: (-ratings[label], -wins_total[label], label))
    for place, label in enumerate(ranked, start=1):
        games = games_total[label]
        win_rate = wins_total[label] / games * 100.0 if games else 0.0
        losses = games - wins_total[label] - ties_total[label]
        avg_steps = steps_sum[label] / games if games else 0.0
        avg_ships = ships_sum[label] / games if games else 0.0
        avg_planets = planets_sum[label] / games if games else 0.0
        surv = alive_sum[label] / games * 100.0 if games else 0.0
        wtl = f"{wins_total[label]}-{ties_total[label]}-{losses}"
        print(
            f"{place:>2}  {label:<20}  {wtl:>9}  {win_rate:5.1f}  {ratings[label]:7.1f}  "
            f"{avg_steps:9.1f}  {avg_ships:9.1f}  {avg_planets:11.2f}  {surv:5.1f}"
        )

    print("\nPairwise matrix (row wins vs column):")
    header = " " * 14 + "".join(f"{label[:10]:>12}" for label in labels)
    print(header)
    for i, label in enumerate(labels):
        row = f"{label[:12]:<12}  "
        for j in range(len(labels)):
            if i == j:
                row += f"{'--':>12}"
            else:
                wins_a, wins_b, _ = matrix[(i, j)]
                row += f"{wins_a}-{wins_b:<8}".rjust(12)
        print(row)


if __name__ == "__main__":
    main()
