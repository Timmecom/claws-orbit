from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import math
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

orbit_wars_rs = ensure_orbit_wars_rs()
from orbit_env import (
    ACTION_CHANNELS,
    MAX_PLANETS,
    OBS_DIM,
    ONNXOpponent,
    RULE_BASED_OPPONENTS,
    SB3Opponent,
    action_legality_stats,
)


DEFAULT_REPLAY_DIR = Path(__file__).resolve().parent / "replays"
ROLE_LABELS = ("A", "B", "C", "D")
FOUR_PLAYER_SEAT_CYCLES = (
    (0, 1, 2, 3),  # ABCD
    (1, 2, 3, 0),  # BCDA
    (2, 3, 0, 1),  # CDAB
    (3, 0, 1, 2),  # DABC
    (0, 1, 3, 2),  # ABDC
    (0, 3, 1, 2),  # ADBC
)
LEARNED_SUFFIXES = {".zip", ".pt", ".onnx"}
POLICY_MODE_CHOICES = ("stochastic", "deterministic")


@dataclass
class Competitor:
    spec: str
    label: str
    kind: str
    actor: Any
    metadata: dict[str, Any] | None = None
    # If True, `actor` follows the structured-state protocol:
    #   actor(env, env_indices: list[int], seat: int) -> np.ndarray
    # of shape (len(env_indices), MAX_PLANETS, ACTION_CHANNELS). Used for
    # Kaggle-style rule-based scripts that need raw planet/fleet state, not
    # the flat encoded obs tensor.
    needs_structured_state: bool = False

    def act(self, obs_batch: np.ndarray) -> np.ndarray:
        obs_batch = np.asarray(obs_batch, dtype=np.float32).reshape(-1, OBS_DIM)
        batched = self.actor(obs_batch[:, None, :])
        return np.asarray(batched[:, 0], dtype=np.float32).reshape(-1, MAX_PLANETS, ACTION_CHANNELS)

    def act_structured(self, env: Any, env_indices: list[int], seat: int) -> np.ndarray:
        return np.asarray(
            self.actor(env, env_indices, seat), dtype=np.float32
        ).reshape(-1, MAX_PLANETS, ACTION_CHANNELS)


def label_for_spec(spec: str) -> str:
    if spec in RULE_BASED_OPPONENTS:
        return spec
    path = Path(spec)
    if path.suffix:
        return path.stem
    return spec


def is_learned_spec(spec: str) -> bool:
    return Path(spec).suffix.lower() in LEARNED_SUFFIXES


def checkpoint_metadata_path(spec: str) -> Path:
    path = Path(spec)
    return path.with_suffix(path.suffix + ".meta.json")


def load_competitor_metadata(spec: str) -> dict[str, Any] | None:
    if not is_learned_spec(spec):
        return None
    meta_path = checkpoint_metadata_path(spec)
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def recommended_policy_mode(spec: str) -> str:
    metadata = load_competitor_metadata(spec)
    if metadata is None or "recommended_policy_mode" not in metadata:
        raise ValueError(
            "Checkpoint metadata with recommended_policy_mode is required for "
            f"{spec!r}. Pass --policy-mode explicitly or add {checkpoint_metadata_path(spec)}."
        )
    mode = metadata["recommended_policy_mode"]
    if mode not in POLICY_MODE_CHOICES:
        raise ValueError(f"Unsupported recommended policy mode {mode!r} in {checkpoint_metadata_path(spec)}")
    return mode


def policy_mode_to_deterministic(policy_mode: str) -> bool:
    if policy_mode not in POLICY_MODE_CHOICES:
        raise ValueError(f"Unsupported policy mode: {policy_mode!r}")
    return policy_mode == "deterministic"


def resolve_policy_mode(agent_specs: list[str], policy_mode: str | None) -> str:
    if policy_mode is not None:
        if policy_mode not in POLICY_MODE_CHOICES:
            raise ValueError(f"Unsupported policy mode: {policy_mode!r}")
        return policy_mode

    learned_specs = [spec for spec in agent_specs if is_learned_spec(spec)]
    if not learned_specs:
        return "stochastic"

    modes = {recommended_policy_mode(spec) for spec in learned_specs}
    if len(modes) != 1:
        raise ValueError(
            "Learned competitors disagree on recommended_policy_mode. "
            f"Found {sorted(modes)} across: {', '.join(learned_specs)}. "
            "Pass --policy-mode explicitly."
        )
    return next(iter(modes))


def resolve_players(agent_specs: list[str], players: int | str) -> int:
    if isinstance(players, int):
        if players not in {2, 4}:
            raise ValueError(f"Unsupported player count: {players!r}")
        return players
    if players != "auto":
        raise ValueError(f"Unsupported player mode: {players!r}")

    learned_specs = [spec for spec in agent_specs if is_learned_spec(spec)]
    if not learned_specs:
        # No checkpoint metadata to consult — infer player count from how many
        # specs the user supplied. 2 specs ⇒ duel, 4 specs ⇒ free-for-all.
        # Anything else is ambiguous and must be made explicit via --players.
        if len(agent_specs) in (2, 4):
            return len(agent_specs)
        raise ValueError(
            f"Cannot auto-resolve player count from {len(agent_specs)} rule-based "
            "specs. Pass --players 2 or --players 4 explicitly."
        )

    missing: list[str] = []
    player_counts: set[int] = set()
    for spec in learned_specs:
        metadata = load_competitor_metadata(spec)
        if metadata is None or "num_players" not in metadata:
            missing.append(spec)
            continue
        count = int(metadata["num_players"])
        if count not in {2, 4}:
            raise ValueError(f"Checkpoint metadata for {spec!r} has invalid num_players={count!r}")
        player_counts.add(count)

    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(
            "Auto player resolution requires checkpoint metadata with num_players. "
            f"Missing metadata for: {missing_text}. Pass --players 2 or --players 4."
        )
    if len(player_counts) != 1:
        counts = ", ".join(str(count) for count in sorted(player_counts))
        raise ValueError(
            f"Auto player resolution found conflicting checkpoint metadata num_players values: {counts}. "
            "Pass an explicit --players setting."
        )
    return next(iter(player_counts))


def resolve_fill(players: int, fill: str | None, agent_specs: list[str], *, auto_from_players: bool = False) -> str | None:
    if fill is not None:
        return fill
    if players == 4 and len(agent_specs) == 2 and auto_from_players:
        return "random"
    return fill


def _load_python_agent(spec: str) -> tuple[Any, str, bool]:
    """Load a Python rule-based agent from a .py file.

    Returns ``(actor, kind, needs_structured_state)``.

    Priority of recognized entry points:
      1. ``act`` / ``opponent`` / ``OPPONENT`` — flat-tensor protocol:
         actor(obs[B, num_opps, OBS_DIM]) -> actions[B, num_opps,
         MAX_PLANETS, ACTION_CHANNELS]. Same contract as built-in
         RULE_BASED_OPPONENTS.
      2. ``agent`` (Kaggle convention) — single-obs structured protocol:
         agent(obs) -> [[source_id, angle, ships], ...]. Auto-wrapped
         through ``kaggle_script_adapter`` so the script runs unchanged.

    Whenever a .py agent is loaded, the ``kaggle_environments`` stub is
    installed in ``sys.modules`` first (idempotent) so Kaggle-style libs
    can ``from kaggle_environments... import Planet, Fleet`` without the
    real package.
    """
    try:
        from test_agents_v1.kaggle_script_adapter import install_kaggle_stub, wrap_kaggle_agent
    except ModuleNotFoundError:
        from kaggle_script_adapter import install_kaggle_stub, wrap_kaggle_agent

    install_kaggle_stub()

    path = Path(spec)
    if not path.is_file():
        # Allow paths relative to the repo root (the usual cwd for these tools).
        candidate = REPO_ROOT / spec
        if candidate.is_file():
            path = candidate
        else:
            raise FileNotFoundError(f"Python agent file not found: {spec!r}")
    path = path.resolve()

    module_name = f"_arena_pyagent_{path.stem}_{abs(hash(str(path))) & 0xFFFFFFFF:x}"
    loader_spec = importlib.util.spec_from_file_location(module_name, path)
    if loader_spec is None or loader_spec.loader is None:
        raise ImportError(f"Could not load Python agent from {path}")
    module = importlib.util.module_from_spec(loader_spec)
    sys.modules[module_name] = module
    loader_spec.loader.exec_module(module)

    for attr in ("act", "opponent", "OPPONENT"):
        actor = getattr(module, attr, None)
        if callable(actor):
            return actor, "python_script", False

    inner = getattr(module, "agent", None)
    if callable(inner):
        return wrap_kaggle_agent(inner, script_path=str(path)), "kaggle_script", True

    raise AttributeError(
        f"Python agent {path} must define a callable `act`, `opponent`, "
        "`OPPONENT`, or `agent` (Kaggle-style)."
    )


def resolve_competitor(spec: str, deterministic: bool = True, device: str = "cpu") -> Competitor:
    if spec in RULE_BASED_OPPONENTS:
        return Competitor(spec=spec, label=label_for_spec(spec), kind="rule_based", actor=RULE_BASED_OPPONENTS[spec])

    suffix = Path(spec).suffix.lower()
    metadata = load_competitor_metadata(spec)
    if suffix == ".onnx":
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind="onnx",
            actor=ONNXOpponent(spec, deterministic=deterministic),
            metadata=metadata,
        )
    if suffix in {".zip", ".pt"}:
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind="sb3",
            actor=SB3Opponent(spec, device=device, deterministic=deterministic),
            metadata=metadata,
        )
    if suffix == ".py":
        actor, kind, needs_structured = _load_python_agent(spec)
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind=kind,
            actor=actor,
            needs_structured_state=needs_structured,
        )
    if suffix == ".ipynb":
        raise ValueError(
            f"Notebook agents are not supported: {spec!r}. Export the policy to a .py file instead."
        )
    raise ValueError(
        f"Unknown competitor spec: {spec!r}. Use a built-in rule-based key "
        f"(one of {sorted(RULE_BASED_OPPONENTS)}), a .zip/.pt/.onnx checkpoint, or a .py file."
    )


def get_competitor(
    spec: str,
    cache: dict[tuple[str, bool, str], Competitor],
    deterministic: bool = True,
    device: str = "cpu",
) -> Competitor:
    key = (spec, deterministic, device)
    competitor = cache.get(key)
    if competitor is None:
        competitor = resolve_competitor(spec, deterministic=deterministic, device=device)
        cache[key] = competitor
    return competitor


def rotate_list(items: list[Any], shift: int) -> list[Any]:
    shift %= len(items)
    return items[shift:] + items[:shift]


def reorder_by_cycle(items: list[Any], cycle: tuple[int, ...]) -> list[Any]:
    return [items[index] for index in cycle]


def wilson_lower_bound(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return max(0.0, (center - spread) / denom)


def fit_regularized_elo_ratings(
    labels: list[str],
    pairings: list[dict[str, Any]],
    *,
    base_rating: float = 1500.0,
    regularization: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-8,
    damping: float = 1.0,
) -> dict[str, float]:
    """Fit order-independent Elo-like ratings from aggregate pair results.

    Uses a Bradley-Terry style logistic model with explicit L2 regularization
    on strengths so perfectly separated results remain finite.
    """
    ordered_labels = list(labels)
    if not ordered_labels:
        return {}

    if len(ordered_labels) == 1:
        return {ordered_labels[0]: float(base_rating)}

    idx = {label: i for i, label in enumerate(ordered_labels)}
    theta = np.zeros(len(ordered_labels), dtype=float)
    elo_to_theta = math.log(10.0) / 400.0
    theta_to_elo = 400.0 / math.log(10.0)
    lambda_reg = max(float(regularization), 1e-9)
    step_scale = min(max(float(damping), 1e-3), 1.0)

    for _ in range(max_iter):
        gradient = -lambda_reg * theta
        hessian = np.eye(len(ordered_labels), dtype=float) * lambda_reg

        for pairing in pairings:
            left = pairing["left_label"]
            right = pairing["right_label"]
            games = int(pairing["games"])
            if games <= 0:
                continue

            i = idx[left]
            j = idx[right]
            score_left = float(pairing["wins_left"]) + 0.5 * float(pairing["ties"])
            diff = theta[i] - theta[j]

            if diff >= 0.0:
                exp_neg = math.exp(-diff)
                p_left = 1.0 / (1.0 + exp_neg)
            else:
                exp_pos = math.exp(diff)
                p_left = exp_pos / (1.0 + exp_pos)

            residual = score_left - games * p_left
            curvature = max(games * p_left * (1.0 - p_left), 1e-12)

            gradient[i] += residual
            gradient[j] -= residual

            hessian[i, i] += curvature
            hessian[j, j] += curvature
            hessian[i, j] -= curvature
            hessian[j, i] -= curvature

        try:
            delta = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            delta = np.linalg.pinv(hessian) @ gradient

        delta -= delta.mean()
        theta += step_scale * delta
        theta -= theta.mean()

        if float(np.max(np.abs(delta))) < tol:
            break

    return {
        label: float(base_rating + value * theta_to_elo)
        for label, value in zip(ordered_labels, theta, strict=False)
    }


def update_elo(
    ratings: dict[str, float],
    label_a: str,
    label_b: str,
    wins_a: int,
    wins_b: int,
    ties: int,
    k: float = 32.0,
) -> None:
    """
    Incremental batched Elo / Bradley-Terry updater.

    This keeps cumulative H2H statistics internally, then performs Newton-style
    Elo updates against all H2H data seen so far. This avoids fake chronological
    ordering of games.

    Notes:
      - Mutates `ratings` in place.
      - Same external call shape as the old function.
      - `k` is now treated as a damping parameter:
            k = 32  -> full Newton step
            k = 16  -> half Newton step
            k = 8   -> quarter Newton step
        The final fixed point is the same; smaller values just converge slower.
    """

    total = wins_a + wins_b + ties
    if total <= 0:
        return

    if label_a not in ratings:
        ratings[label_a] = 1500.0
    if label_b not in ratings:
        ratings[label_b] = 1500.0

    # ---------------------------------------------------------------------
    # 1. Persistent cumulative sufficient statistics
    # ---------------------------------------------------------------------
    # pairs[(x, y)] = [total_games_between_x_y, score_for_x]
    # where x < y lexicographically and score means:
    #   win  = 1.0
    #   tie  = 0.5
    #   loss = 0.0
    if not hasattr(update_elo, "_pairs"):
        update_elo._pairs = {}

    pairs: dict[tuple[str, str], list[float]] = update_elo._pairs

    x, y = sorted((label_a, label_b))
    key = (x, y)

    if key not in pairs:
        pairs[key] = [0.0, 0.0]

    score_a = wins_a + 0.5 * ties
    score_b = wins_b + 0.5 * ties

    pairs[key][0] += total

    if label_a == x:
        pairs[key][1] += score_a
    else:
        pairs[key][1] += score_b

    # ---------------------------------------------------------------------
    # 2. Build player index
    # ---------------------------------------------------------------------
    labels = sorted(ratings.keys())
    idx = {label: i for i, label in enumerate(labels)}
    n_players = len(labels)

    if n_players <= 1:
        return

    # Elo <-> logistic theta scale.
    # p(i beats j) = sigmoid(theta_i - theta_j)
    elo_to_theta = math.log(10.0) / 400.0
    theta_to_elo = 400.0 / math.log(10.0)

    # Start Newton from current ratings.
    mean_rating = sum(ratings[label] for label in labels) / n_players
    theta = np.array(
        [(ratings[label] - mean_rating) * elo_to_theta for label in labels],
        dtype=float,
    )

    # Damping: keep old API parameter, but reinterpret it safely.
    damping = max(0.0, min(1.0, k / 32.0))

    # ---------------------------------------------------------------------
    # 3. Newton / natural-gradient refit over all cumulative H2H batches
    # ---------------------------------------------------------------------
    for _ in range(50):
        gradient = np.zeros(n_players, dtype=float)
        information = np.zeros((n_players, n_players), dtype=float)

        for (left, right), (games, score_left) in pairs.items():
            if games <= 0:
                continue

            i = idx[left]
            j = idx[right]

            diff = theta[i] - theta[j]

            # Stable sigmoid.
            if diff >= 0:
                exp_neg = math.exp(-diff)
                p_left = 1.0 / (1.0 + exp_neg)
            else:
                exp_pos = math.exp(diff)
                p_left = exp_pos / (1.0 + exp_pos)

            expected_left = games * p_left
            residual = score_left - expected_left

            gradient[i] += residual
            gradient[j] -= residual

            q = games * p_left * (1.0 - p_left)

            information[i, i] += q
            information[j, j] += q
            information[i, j] -= q
            information[j, i] -= q

        # Elo ratings are shift-invariant, so the information matrix is singular.
        # Use pseudoinverse to get the minimum-norm zero-sum correction.
        delta = np.linalg.pinv(information) @ gradient
        delta -= delta.mean()

        theta += damping * delta
        theta -= theta.mean()

        if float(np.max(np.abs(delta))) < 1e-10:
            break

    # ---------------------------------------------------------------------
    # 4. Convert back to Elo, anchored at average 1500
    # ---------------------------------------------------------------------
    for label, value in zip(labels, theta):
        ratings[label] = 1500.0 + float(value * theta_to_elo)


def summarize_pairing_stats(results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-pairing stats keyed by role A vs role B.

    Returns counts, average game length, and per-side average ships, planets,
    and survival rate. Games missing role A or B are skipped (mirrors
    summarize_head_to_head behaviour).
    """
    wins_a = wins_b = ties = 0
    steps_sum = 0
    ships_a_sum = ships_b_sum = 0.0
    planets_a_sum = planets_b_sum = 0.0
    alive_a = alive_b = 0
    counted = 0

    for game in results:
        scores_by_role: dict[str, list[dict[str, Any]]] = {}
        for score in game["scores"]:
            scores_by_role.setdefault(score["role"], []).append(score)
        a_scores = scores_by_role.get("A", [])
        b_scores = scores_by_role.get("B", [])
        if not a_scores or not b_scores:
            continue

        best_a_tuple = max(score_tuple(score) for score in a_scores)
        best_b_tuple = max(score_tuple(score) for score in b_scores)
        if best_a_tuple > best_b_tuple:
            wins_a += 1
        elif best_b_tuple > best_a_tuple:
            wins_b += 1
        else:
            ties += 1

        steps_sum += int(game.get("steps", 0))
        ships_a_sum += sum(float(s["ships"]) for s in a_scores)
        ships_b_sum += sum(float(s["ships"]) for s in b_scores)
        planets_a_sum += sum(int(s["planets"]) for s in a_scores)
        planets_b_sum += sum(int(s["planets"]) for s in b_scores)
        alive_a += 1 if any(s["alive"] for s in a_scores) else 0
        alive_b += 1 if any(s["alive"] for s in b_scores) else 0
        counted += 1

    games = max(counted, 1)
    return {
        "games": counted,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "avg_steps": steps_sum / games,
        "avg_ships_a": ships_a_sum / games,
        "avg_ships_b": ships_b_sum / games,
        "avg_planets_a": planets_a_sum / games,
        "avg_planets_b": planets_b_sum / games,
        "survival_a": alive_a / games,
        "survival_b": alive_b / games,
    }


def assemble_full_obs(result: dict[str, Any], num_players: int) -> np.ndarray:
    obs = np.asarray(result["obs"], dtype=np.float32)
    full = np.empty((obs.shape[0], num_players, OBS_DIM), dtype=np.float32)
    full[:, 0] = obs
    if num_players > 1:
        full[:, 1:] = np.asarray(result["opp_obs"], dtype=np.float32)
    return full


def compute_player_scores(planets: list[tuple], fleets: list[tuple], num_players: int) -> list[dict[str, Any]]:
    scores = []
    for player in range(num_players):
        ships = 0.0
        planets_owned = 0
        alive = False
        for planet in planets:
            if int(planet[1]) == player:
                ships += float(planet[5])
                planets_owned += 1
                alive = True
        for fleet in fleets:
            if int(fleet[1]) == player:
                ships += float(fleet[6])
                alive = True
        scores.append(
            {
                "player": player,
                "ships": round(ships, 3),
                "planets": planets_owned,
                "alive": alive,
            }
        )
    return scores


def score_tuple(score: dict[str, Any]) -> tuple[int, float, int]:
    return (1 if score["alive"] else 0, float(score["ships"]), int(score["planets"]))


def compute_winner_seats(scores: list[dict[str, Any]]) -> list[int]:
    alive_players = [s["player"] for s in scores if s["alive"]]
    if len(alive_players) == 1:
        return alive_players
    best = max(score_tuple(score) for score in scores)
    return [score["player"] for score in scores if score_tuple(score) == best]


def snapshot_env(env: Any, idx: int, num_players: int, role_map: list[str], competitor_labels: list[str]) -> dict[str, Any]:
    planets_raw = env.debug_get_planets(idx)
    fleets_raw = env.debug_get_fleets(idx)
    rewards = env.debug_rewards(idx)

    planets = [
        {
            "id": int(p[0]),
            "owner": int(p[1]),
            "x": float(p[2]),
            "y": float(p[3]),
            "radius": float(p[4]),
            "ships": float(p[5]),
            "production": float(p[6]),
            "init_x": float(p[7]),
            "init_y": float(p[8]),
            "is_comet": bool(p[9]),
        }
        for p in planets_raw
    ]
    fleets = [
        {
            "id": int(f[0]),
            "owner": int(f[1]),
            "x": float(f[2]),
            "y": float(f[3]),
            "angle": float(f[4]),
            "from_planet_id": int(f[5]),
            "ships": float(f[6]),
        }
        for f in fleets_raw
    ]
    scores = compute_player_scores(planets_raw, fleets_raw, num_players)
    for seat, score in enumerate(scores):
        score["role"] = role_map[seat]
        score["label"] = competitor_labels[seat]

    return {
        "step": int(env.debug_step_count(idx)),
        "done": bool(env.debug_done(idx)),
        "planets": planets,
        "fleets": fleets,
        "scores": scores,
        "rewards": [float(x) for x in rewards],
        "seatLabels": list(competitor_labels),
        "seatRoles": list(role_map),
    }


def build_roster(agent_specs: list[str], players: int, fill: str | None, game_index: int) -> tuple[list[str], list[str]]:
    if players == 2:
        if len(agent_specs) != 2:
            raise ValueError("2-player mode requires exactly 2 competitor specs.")
        if game_index % 2 == 1:
            return [agent_specs[1], agent_specs[0]], ["B", "A"]
        return list(agent_specs), ["A", "B"]

    if fill is None:
        if len(agent_specs) != 4:
            raise ValueError("4-player free-for-all mode requires exactly 4 competitor specs.")
        cycle = FOUR_PLAYER_SEAT_CYCLES[game_index % len(FOUR_PLAYER_SEAT_CYCLES)]
        return reorder_by_cycle(list(agent_specs), cycle), reorder_by_cycle(list(ROLE_LABELS), cycle)

    if len(agent_specs) != 2:
        raise ValueError("4-player fill modes require exactly 2 primary competitor specs.")

    if fill == "random":
        if game_index % 2 == 1:
            return [agent_specs[1], agent_specs[0], "random", "random"], ["B", "A", "R1", "R2"]
        return [agent_specs[0], agent_specs[1], "random", "random"], ["A", "B", "R1", "R2"]

    if fill == "self":
        roster = [agent_specs[0], agent_specs[1], agent_specs[0], agent_specs[1]]
        roles = ["A", "B", "A", "B"]
        return rotate_list(roster, game_index), rotate_list(roles, game_index)

    raise ValueError(f"Unsupported fill mode: {fill!r}")


def make_replay_payload(
    frames: list[dict[str, Any]],
    roster: list[Competitor],
    role_map: list[str],
    seed: int,
    winner_seats: list[int],
) -> dict[str, Any]:
    return {
        "config": {
            "boardSize": float(orbit_wars_rs.BOARD_SIZE),
            "sunX": float(orbit_wars_rs.CENTER),
            "sunY": float(orbit_wars_rs.CENTER),
            "sunRadius": float(orbit_wars_rs.SUN_RADIUS),
            "totalSteps": int(orbit_wars_rs.EPISODE_STEPS),
            "shipSpeed": float(orbit_wars_rs.SHIP_SPEED),
        },
        "frames": frames,
        "numPlayers": len(roster),
        "agentNames": [competitor.label for competitor in roster],
        "match": {
            "seed": seed,
            "winnerSeats": winner_seats,
            "winnerRoles": [role_map[seat] for seat in winner_seats],
            "winnerLabels": [roster[seat].label for seat in winner_seats],
            "roleMap": role_map,
            "specs": [competitor.spec for competitor in roster],
            "kinds": [competitor.kind for competitor in roster],
            "createdAt": datetime.now(UTC).isoformat(),
        },
    }


def save_replay(replay: dict[str, Any], replay_dir: Path, replay_name: str | None = None) -> Path:
    replay_dir.mkdir(parents=True, exist_ok=True)
    stem = replay_name or f"match_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    stem = stem.replace(" ", "_")
    replay_path = replay_dir / f"{stem}.json"
    replay_path.write_text(json.dumps(replay, indent=2), encoding="utf-8")

    latest_js = replay_dir.parent / "replay_data.js"
    latest_js.write_text(f"const REPLAY_DATA = {json.dumps(replay)};", encoding="utf-8")

    index_path = replay_dir / "index.json"
    index: list[dict[str, Any]] = []
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    index.append(
        {
            "file": replay_path.name,
            "createdAt": replay["match"]["createdAt"],
            "agentNames": replay["agentNames"],
            "winnerLabels": replay["match"]["winnerLabels"],
            "steps": len(replay["frames"]) - 1,
        }
    )
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return replay_path


def _run_game_chunk(
    game_specs: list[list[str]],
    role_maps: list[list[str]],
    deterministic: bool = True,
    device: str = "cpu",
    seed: int = 0,
    replay_dir: Path | None = None,
    replay_names: list[str | None] | None = None,
    competitor_cache: dict[tuple[str, bool, str], Competitor] | None = None,
) -> list[dict[str, Any]]:
    if not game_specs:
        return []

    num_envs = len(game_specs)
    num_players = len(game_specs[0])
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs,
        num_agents=num_players,
        seed=int(seed),
        auto_reset=False,
    )
    if competitor_cache is None:
        competitor_cache = {}
    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, num_players)

    # Fail loudly if the Rust env's obs width disagrees with the Python-side
    # constants imported from orbit_env / orbit_wars_rs. This is the single
    # check that keeps test_agents_v1 working through any Policy/obs schema
    # change: as long as the constants and the env agree, the rest of the
    # pipeline is shape-driven from those constants.
    expected_obs_shape = (num_envs, num_players, OBS_DIM)
    if full_obs.shape != expected_obs_shape:
        raise RuntimeError(
            f"Observation shape mismatch: env returned {full_obs.shape}, "
            f"expected {expected_obs_shape}. Rebuild the Rust extension "
            "(maturin develop) so OBS_DIM matches the Python constants."
        )

    tracked_envs = [idx for idx, name in enumerate(replay_names or []) if name is not None]
    replay_frames: dict[int, list[dict[str, Any]]] = {}
    for env_idx in tracked_envs:
        labels = [get_competitor(spec, competitor_cache, deterministic=deterministic, device=device).label for spec in game_specs[env_idx]]
        replay_frames[env_idx] = [snapshot_env(env, env_idx, num_players, role_maps[env_idx], labels)]

    done = np.zeros(num_envs, dtype=bool)
    while not done.all():
        actions = np.zeros((num_envs, num_players, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
        for seat in range(num_players):
            seat_specs = [specs[seat] for specs in game_specs]
            for spec in dict.fromkeys(seat_specs):
                env_indices = [i for i, seat_spec in enumerate(seat_specs) if seat_spec == spec]
                competitor = get_competitor(spec, competitor_cache, deterministic=deterministic, device=device)
                idx_arr = np.asarray(env_indices)
                if competitor.needs_structured_state:
                    actions[idx_arr, seat] = competitor.act_structured(env, env_indices, seat)
                else:
                    actions[idx_arr, seat] = competitor.act(full_obs[idx_arr, seat])

        result = env.step_compile(actions, 0)
        done = np.asarray(result["done"], dtype=bool)
        full_obs = assemble_full_obs(result, num_players)

        for env_idx in tracked_envs:
            labels = [get_competitor(spec, competitor_cache, deterministic=deterministic, device=device).label for spec in game_specs[env_idx]]
            replay_frames[env_idx].append(snapshot_env(env, env_idx, num_players, role_maps[env_idx], labels))

    results: list[dict[str, Any]] = []
    for env_idx, roster_specs in enumerate(game_specs):
        roster = [get_competitor(spec, competitor_cache, deterministic=deterministic, device=device) for spec in roster_specs]
        labels = [competitor.label for competitor in roster]
        final_frame = snapshot_env(env, env_idx, num_players, role_maps[env_idx], labels)
        scores = final_frame["scores"]
        winner_seats = compute_winner_seats(scores)
        winner_roles = [role_maps[env_idx][seat] for seat in winner_seats]
        winner_labels = [roster[seat].label for seat in winner_seats]

        replay_path = None
        replay_name = replay_names[env_idx] if replay_names is not None else None
        if replay_name is not None and replay_dir is not None:
            replay = make_replay_payload(replay_frames[env_idx], roster, role_maps[env_idx], seed + env_idx, winner_seats)
            replay_path = save_replay(replay, replay_dir, replay_name=replay_name)

        results.append(
            {
                "seed": seed + env_idx,
                "steps": final_frame["step"],
                "done": final_frame["done"],
                "role_map": role_maps[env_idx],
                "competitor_labels": labels,
                "competitor_specs": [competitor.spec for competitor in roster],
                "scores": scores,
                "winner_seats": winner_seats,
                "winner_roles": winner_roles,
                "winner_labels": winner_labels,
                "replay_path": str(replay_path) if replay_path is not None else None,
                "final_frame": final_frame,
            }
        )
    return results


def run_single_game(
    roster_specs: list[str],
    role_map: list[str],
    seed: int,
    deterministic: bool = True,
    device: str = "cpu",
    record_replay: bool = False,
    replay_dir: Path | None = None,
    replay_name: str | None = None,
) -> dict[str, Any]:
    replay_names = [replay_name if record_replay else None]
    return _run_game_chunk(
        game_specs=[roster_specs],
        role_maps=[role_map],
        deterministic=deterministic,
        device=device,
        seed=seed,
        replay_dir=replay_dir,
        replay_names=replay_names,
    )[0]


def run_series(
    agent_specs: list[str],
    games: int,
    players: int,
    fill: str | None = None,
    deterministic: bool = True,
    device: str = "cpu",
    seed_base: int = 0,
    replay_dir: Path | None = None,
    replay_every: int = 0,
    parallel_envs: int = 64,
    competitor_cache: dict[tuple[str, bool, str], Competitor] | None = None,
) -> list[dict[str, Any]]:
    if games <= 0:
        return []

    schedule = []
    for game_index in range(games):
        roster_specs, role_map = build_roster(agent_specs, players, fill, game_index)
        replay_name = None
        if replay_every > 0 and game_index % replay_every == 0:
            replay_name = f"match_{game_index:03d}_{'_'.join(role_map)}"
        schedule.append((game_index, roster_specs, role_map, replay_name))

    results: list[dict[str, Any] | None] = [None] * games
    batch_size = max(1, parallel_envs)
    for start in range(0, games, batch_size):
        chunk = schedule[start : start + batch_size]
        chunk_results = _run_game_chunk(
            game_specs=[item[1] for item in chunk],
            role_maps=[item[2] for item in chunk],
            deterministic=deterministic,
            device=device,
            seed=seed_base + start,
            replay_dir=replay_dir,
            replay_names=[item[3] for item in chunk],
            competitor_cache=competitor_cache,
        )
        for (game_index, _, _, _), result in zip(chunk, chunk_results, strict=False):
            results[game_index] = result

    return [result for result in results if result is not None]


def run_matchup_schedule(
    matchups: list[dict[str, Any]],
    games_per_matchup: int,
    players: int,
    fill: str | None = None,
    deterministic: bool = True,
    device: str = "cpu",
    replay_dir: Path | None = None,
    parallel_envs: int = 64,
    seed_base: int = 0,
    competitor_cache: dict[tuple[str, bool, str], Competitor] | None = None,
) -> list[dict[str, Any]]:
    """Run multiple independent matchups while preserving per-matchup grouping.

    Each item in ``matchups`` must provide:
      - ``agent_specs``: list[str]
    Optional fields:
      - ``matchup_id``: Any
      - ``replay_every``: int
      - ``seed_base``: int, recorded metadata only

    Returns one result per matchup with the raw game results grouped under
    ``results`` plus convenient summary metadata.
    """
    if games_per_matchup <= 0 or not matchups:
        return []

    expanded: list[tuple[int, int, int, list[str], list[str], str | None]] = []
    for matchup_index, matchup in enumerate(matchups):
        specs = list(matchup["agent_specs"])
        replay_every = int(matchup.get("replay_every", 0))
        for game_index in range(games_per_matchup):
            roster_specs, role_map = build_roster(specs, players, fill, game_index)
            replay_name = None
            if replay_every > 0 and game_index % replay_every == 0:
                replay_name = f"matchup_{matchup_index:03d}_game_{game_index:03d}_{'_'.join(role_map)}"
            global_game_index = len(expanded)
            expanded.append((matchup_index, game_index, global_game_index, roster_specs, role_map, replay_name))

    results_by_matchup: list[list[dict[str, Any]]] = [[] for _ in matchups]
    batch_size = max(1, parallel_envs)
    for start in range(0, len(expanded), batch_size):
        chunk = expanded[start : start + batch_size]
        chunk_results = _run_game_chunk(
            game_specs=[item[3] for item in chunk],
            role_maps=[item[4] for item in chunk],
            deterministic=deterministic,
            device=device,
            seed=seed_base + start,
            replay_dir=replay_dir,
            replay_names=[item[5] for item in chunk],
            competitor_cache=competitor_cache,
        )
        for (matchup_index, game_index, _, _, _, _), result in zip(chunk, chunk_results, strict=False):
            enriched = dict(result)
            enriched["game_index"] = game_index
            enriched["matchup_index"] = matchup_index
            results_by_matchup[matchup_index].append(enriched)

    grouped: list[dict[str, Any]] = []
    for matchup_index, matchup in enumerate(matchups):
        matchup_results = sorted(results_by_matchup[matchup_index], key=lambda item: int(item["game_index"]))
        first_seed = int(matchup_results[0]["seed"]) if matchup_results else int(seed_base)
        grouped.append(
            {
                "matchup_id": matchup.get("matchup_id", matchup_index),
                "matchup_index": matchup_index,
                "agent_specs": list(matchup["agent_specs"]),
                "seed_base": first_seed,
                "game_seeds": [int(item["seed"]) for item in matchup_results],
                "results": matchup_results,
            }
        )
    return grouped


def summarize_head_to_head(results: list[dict[str, Any]]) -> tuple[int, int, int]:
    wins_a = 0
    wins_b = 0
    ties = 0

    for game in results:
        scores_by_role: dict[str, list[dict[str, Any]]] = {}
        for score in game["scores"]:
            scores_by_role.setdefault(score["role"], []).append(score)

        a_scores = scores_by_role.get("A", [])
        b_scores = scores_by_role.get("B", [])
        if not a_scores or not b_scores:
            continue

        best_a = max(score_tuple(score) for score in a_scores)
        best_b = max(score_tuple(score) for score in b_scores)
        if best_a > best_b:
            wins_a += 1
        elif best_b > best_a:
            wins_b += 1
        else:
            ties += 1

    return wins_a, wins_b, ties


def summarize_free_for_all(results: list[dict[str, Any]]) -> tuple[dict[str, int], int]:
    wins = {role: 0 for role in ROLE_LABELS}
    ties = 0
    for game in results:
        winner_roles = list(dict.fromkeys(game["winner_roles"]))
        if len(winner_roles) == 4:
            ties += 1
            continue
        for role in winner_roles:
            if role in wins:
                wins[role] += 1
    return wins, ties


def diagnostic_rollout(
    agent_spec: str,
    opponent_spec: str = "random",
    episodes: int = 2,
    players: int = 2,
    deterministic: bool = True,
    device: str = "cpu",
    seed_base: int = 0,
) -> dict[str, float]:
    competitor_cache: dict[tuple[str, bool, str], Competitor] = {}
    agent = get_competitor(agent_spec, competitor_cache, deterministic=deterministic, device=device)
    opponents = [
        get_competitor(opponent_spec, competitor_cache, deterministic=deterministic, device=device)
        for _ in range(players - 1)
    ]

    stats: list[dict[str, float]] = []
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=episodes,
        num_agents=players,
        seed=int(seed_base),
        auto_reset=False,
    )
    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, players)
    done = np.zeros(episodes, dtype=bool)

    while not done.all():
        actions = np.zeros((episodes, players, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
        learner_action = agent.act(full_obs[:, 0])
        active_rows = ~done
        if active_rows.any():
            active_obs = full_obs[active_rows, 0]
            active_actions = learner_action[active_rows]
            stats.append(action_legality_stats(active_obs, active_actions))
        actions[:, 0] = learner_action
        for seat, competitor in enumerate(opponents, start=1):
            actions[:, seat] = competitor.act(full_obs[:, seat])

        result = env.step_compile(actions, 0)
        done = np.asarray(result["done"], dtype=bool)
        full_obs = assemble_full_obs(result, players)

    if not stats:
        return {
            "launch_rate": 0.0,
            "legal_launch_rate": 0.0,
            "self_target_rate": 0.0,
            "invalid_target_rate": 0.0,
            "compiled_launches_per_step": 0.0,
        }

    return {
        key: float(sum(step[key] for step in stats) / len(stats))
        for key in stats[0]
    }
