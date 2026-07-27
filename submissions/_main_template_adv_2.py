#!/usr/bin/env python3
"""Kaggle agent template for V3.2 timing probes.

Rust is required for observation reconstruction, action compilation, and
lookahead physics. There is intentionally no Python physics fallback.
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass


def _find_agent_dir():
    try:
        f = __file__
        if isinstance(f, str) and f and os.path.exists(f):
            return os.path.dirname(os.path.abspath(f))
    except NameError:
        pass
    if os.path.isfile("/kaggle_simulations/agent/policy.pth"):
        return "/kaggle_simulations/agent"
    for p in sys.path:
        if isinstance(p, str) and p and os.path.isfile(os.path.join(p, "policy.pth")):
            return os.path.abspath(p)
    for arg in sys.argv:
        if isinstance(arg, str) and arg.endswith("main.py"):
            d = os.path.dirname(os.path.abspath(arg))
            if os.path.isfile(os.path.join(d, "policy.pth")):
                return d
    return os.getcwd()


_AGENT_DIR = _find_agent_dir()
sys.path.insert(0, _AGENT_DIR)

MAX_PLANETS = {{MAX_PLANETS}}
OBS_DIM = {{OBS_DIM}}
ACTION_DIM = {{ACTION_DIM}}
PLANET_FEATS = {{PLANET_FEATS}}
GLOBAL_FEATS = {{GLOBAL_FEATS}}
MY_PLANET_BLOCK = {{MY_PLANET_BLOCK}}
ENEMY_PLANET_BLOCK = {{ENEMY_PLANET_BLOCK}}
PLAYER_FEATS = {{PLAYER_FEATS}}
QUADRANT_FEATS = {{QUADRANT_FEATS}}
BOARDSPEC_FEATS = {{BOARDSPEC_FEATS}}
EXPANSION_FEATS = {{EXPANSION_FEATS}}
MAX_EXPANSION_CANDIDATES = {{MAX_EXPANSION_CANDIDATES}}
PLAYER_BLOCK = 4 * PLAYER_FEATS
QUADRANT_BLOCK = 4 * QUADRANT_FEATS
BOARDSPEC_BLOCK = BOARDSPEC_FEATS
EXPANSION_BLOCK = MAX_EXPANSION_CANDIDATES * EXPANSION_FEATS
GLOBAL_FEATS_OFFSET = (
    MY_PLANET_BLOCK
    + ENEMY_PLANET_BLOCK
    + PLAYER_BLOCK
    + QUADRANT_BLOCK
    + BOARDSPEC_BLOCK
    + EXPANSION_BLOCK
)
TARGET_MASK_OFFSET = GLOBAL_FEATS_OFFSET + GLOBAL_FEATS
TARGET_INDEX_DIM = {{TARGET_INDEX_DIM}}
TARGET_MASK_BLOCK = MAX_PLANETS * TARGET_INDEX_DIM
LAUNCH_CHOICES = {{LAUNCH_CHOICES}}
SHIP_BUCKETS = {{SHIP_BUCKETS}}
ACTION_CHANNELS = {{ACTION_CHANNELS}}
ACTION_LOGITS_PER_PLANET = {{ACTION_LOGITS_PER_PLANET}}
V3_ACTION_LOGITS_PER_PLANET = {{V3_ACTION_LOGITS_PER_PLANET}}
V3_1_MODE = {{V3_1_MODE}}
POLICY_KWARGS = {{POLICY_KWARGS}}
CANDIDATE_POLICY_KWARGS = {{CANDIDATE_POLICY_KWARGS}}
CANDIDATE_POLICY_FILES = {{CANDIDATE_POLICY_FILES}}
HAS_POLICY_4P = {{HAS_POLICY_4P}}
POLICY_KWARGS_4P = {{POLICY_KWARGS_4P}}
POLICY_4P_FILENAME = {{POLICY_4P_FILENAME}}
CANDIDATE_POLICY_4P_KWARGS = {{CANDIDATE_POLICY_4P_KWARGS}}
CANDIDATE_POLICY_4P_FILES = {{CANDIDATE_POLICY_4P_FILES}}

NUM_CANDIDATES_2P = {{NUM_CANDIDATES_2P}}
NUM_CANDIDATES_4P = {{NUM_CANDIDATES_4P}}
NUM_ROLLOUTS = {{NUM_ROLLOUTS}}
ROLLOUT_HORIZON_2P = {{ROLLOUT_HORIZON_2P}}
ROLLOUT_HORIZON_4P = {{ROLLOUT_HORIZON_4P}}
ROLLOUT_TYPE = {{ROLLOUT_TYPE}}
MCTS_SEED = {{MCTS_SEED}}
OPPONENT_AGENT_2P = {{OPPONENT_AGENT_2P}}
OPPONENT_AGENT_4P = {{OPPONENT_AGENT_4P}}
ROLLOUT_AGENT_2P = {{ROLLOUT_AGENT_2P}}
ROLLOUT_AGENT_4P = {{ROLLOUT_AGENT_4P}}
ROLLOUT_AGGREGATE = {{ROLLOUT_AGGREGATE}}
USE_LEARNED_VALUE = {{USE_LEARNED_VALUE}}
IMMEDIATE_VALUE_WEIGHT_2P = {{IMMEDIATE_VALUE_WEIGHT_2P}}
IMMEDIATE_VALUE_WEIGHT_4P = {{IMMEDIATE_VALUE_WEIGHT_4P}}
CANDIDATE_RULE_AGENT_2P = {{CANDIDATE_RULE_AGENT_2P}}
CANDIDATE_RULE_AGENT_4P = {{CANDIDATE_RULE_AGENT_4P}}
# Comma-separated list consumed by the Rust candidate generator; each name
# contributes one ranked candidate (in list order) after the greedy move.
SELECTION_MARGIN_2P = {{SELECTION_MARGIN_2P}}
SELECTION_MARGIN_4P = {{SELECTION_MARGIN_4P}}
USE_MAXIMUM_SELECTION = {{USE_MAXIMUM_SELECTION}}
EVALUATOR_2P = {{EVALUATOR_2P}}
EVALUATOR_4P = {{EVALUATOR_4P}}
VALUE_POLICY_KWARGS = {{VALUE_POLICY_KWARGS}}
VALUE_STATE_FILENAME = {{VALUE_STATE_FILENAME}}
HEURISTIC_PROFILE_FILENAME = {{HEURISTIC_PROFILE_FILENAME}}

MASK_FILL_VALUE = -1.0e9

_model = None
_model_4p = None
_candidate_models = None
_candidate_models_4p = None
_value_model = None
_heuristic_profile = None
_torch = None
_load_attempted = False
_load_attempted_4p = False
_runtime_error_logged = False
_rust_mod = None
_rust_env = None
_rust_env_num_agents = None
_rust_import_attempted = False


def _build_policy(policy_kwargs, state_filename):
    global _torch
    import torch
    from gymnasium import spaces
    from envs.orbit_env import OrbitWarsTransformerPolicy

    torch.set_num_threads(1)
    _torch = torch

    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
    if V3_1_MODE:
        act_space = spaces.MultiDiscrete([LAUNCH_CHOICES, TARGET_INDEX_DIM] * MAX_PLANETS)
    else:
        act_space = spaces.MultiDiscrete(
            [LAUNCH_CHOICES, TARGET_INDEX_DIM, SHIP_BUCKETS] * MAX_PLANETS
        )

    def _lr(_):
        return 0.0

    policy = OrbitWarsTransformerPolicy(
        obs_space,
        act_space,
        lr_schedule=_lr,
        **policy_kwargs,
    )
    state_path = os.path.join(_AGENT_DIR, state_filename)
    state_dict = torch.load(state_path, map_location="cpu", weights_only=True)
    policy.load_state_dict(state_dict, strict=True)
    policy.eval()
    return policy


def _load_model():
    global _model, _load_attempted
    if _load_attempted:
        return _model
    _load_attempted = True
    try:
        _model = _build_policy(POLICY_KWARGS, "policy.pth")
        return _model
    except Exception as exc:
        print(f"[agent] FATAL load error: {exc!r}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        return None


def _load_model_4p():
    """Policy for 4-player games. Falls back to the 2p policy when no
    dedicated 4p checkpoint was bundled."""
    global _model_4p, _load_attempted_4p
    if not HAS_POLICY_4P:
        return _load_model()
    if _load_attempted_4p:
        return _model_4p
    _load_attempted_4p = True
    try:
        _model_4p = _build_policy(POLICY_KWARGS_4P, POLICY_4P_FILENAME)
        return _model_4p
    except Exception as exc:
        print(f"[agent] FATAL 4p load error: {exc!r}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        return None


def _load_candidate_models(num_agents):
    global _candidate_models, _candidate_models_4p
    if int(num_agents) == 4:
        if _candidate_models_4p is None:
            _candidate_models_4p = [
                _build_policy(kwargs, filename)
                for kwargs, filename in zip(CANDIDATE_POLICY_4P_KWARGS, CANDIDATE_POLICY_4P_FILES)
            ]
        return _candidate_models_4p
    if _candidate_models is None:
        _candidate_models = [
            _build_policy(kwargs, filename)
            for kwargs, filename in zip(CANDIDATE_POLICY_KWARGS, CANDIDATE_POLICY_FILES)
        ]
    return _candidate_models


def _load_value_model():
    global _value_model
    if _value_model is not None:
        return _value_model
    import torch
    from gymnasium import spaces
    from envs.orbit_env import OrbitWarsTransformerPolicyV3_2

    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
    action_space = spaces.Box(
        low=0.0,
        high=1.0,
        shape=(MAX_PLANETS * 2,),
        dtype=np.float32,
    )

    def _lr(_):
        return 0.0

    policy = OrbitWarsTransformerPolicyV3_2(
        obs_space,
        action_space,
        lr_schedule=_lr,
        **VALUE_POLICY_KWARGS,
    )
    state = torch.load(
        os.path.join(_AGENT_DIR, VALUE_STATE_FILENAME),
        map_location="cpu",
        weights_only=True,
    )
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    policy.load_state_dict(state, strict=True)
    policy.eval()
    _value_model = policy
    return _value_model


def _load_heuristic_profile():
    global _heuristic_profile
    if _heuristic_profile is not None:
        return _heuristic_profile
    import json

    with open(
        os.path.join(_AGENT_DIR, HEURISTIC_PROFILE_FILENAME),
        "r",
        encoding="utf-8",
    ) as fh:
        payload = json.load(fh)
    _heuristic_profile = (
        float(payload.get("intercept", 0.0)),
        {str(k): float(v) for k, v in payload.get("weights", {}).items()},
    )
    return _heuristic_profile


def _load_rust_runtime():
    global _rust_mod, _rust_import_attempted
    if _rust_import_attempted:
        return _rust_mod
    _rust_import_attempted = True
    try:
        import orbit_wars_rs

        if not hasattr(orbit_wars_rs, "VectorizedOrbitWarsV3"):
            raise RuntimeError("orbit_wars_rs lacks VectorizedOrbitWarsV3")
        _rust_mod = orbit_wars_rs
        return _rust_mod
    except Exception as exc:
        print(f"[agent] FATAL Rust import error: {exc!r}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise


def _obs_get(obs, name, default=None):
    if isinstance(obs, dict):
        return obs.get(name, default)
    return getattr(obs, name, default)


def _rust_state_from_obs(obs):
    planets = list(_obs_get(obs, "planets", []) or [])
    fleets = list(_obs_get(obs, "fleets", []) or [])
    initial_planets = list(_obs_get(obs, "initial_planets", []) or [])
    comets_data = list(_obs_get(obs, "comets", []) or [])
    comet_ids = {int(pid) for pid in (_obs_get(obs, "comet_planet_ids", []) or [])}

    init_lookup = {int(p[0]): (float(p[2]), float(p[3])) for p in initial_planets if len(p) >= 4}
    comet_init_by_id = {}
    comets = []
    for cg in comets_data:
        if isinstance(cg, dict):
            ids = [int(pid) for pid in (cg.get("planet_ids", []) or [])]
            paths_raw = cg.get("paths", []) or []
            path_index = int(cg.get("path_index", 0) or 0)
        else:
            ids = [int(pid) for pid in (cg[0] if len(cg) > 0 else [])]
            paths_raw = cg[1] if len(cg) > 1 else []
            path_index = int(cg[2] if len(cg) > 2 else 0)
        paths = []
        for path in paths_raw:
            converted = [(float(x), float(y)) for x, y in path]
            paths.append(converted)
        for i, pid in enumerate(ids):
            if i < len(paths) and paths[i]:
                comet_init_by_id[pid] = paths[i][0]
        comets.append((ids, paths, path_index))

    rust_planets = []
    max_pid = -1
    for p in planets:
        pid = int(p[0])
        max_pid = max(max_pid, pid)
        is_comet = pid in comet_ids
        init_x, init_y = init_lookup.get(pid, (float(p[2]), float(p[3])))
        if is_comet and pid in comet_init_by_id:
            init_x, init_y = comet_init_by_id[pid]
        rust_planets.append(
            (
                pid,
                int(p[1]),
                float(p[2]),
                float(p[3]),
                float(p[4]),
                float(p[5]),
                float(p[6]),
                float(init_x),
                float(init_y),
                bool(is_comet),
            )
        )

    rust_fleets = [
        (int(f[0]), int(f[1]), float(f[2]), float(f[3]), float(f[4]), int(f[5]), float(f[6]))
        for f in fleets
    ]
    step_count = int(_obs_get(obs, "step", _obs_get(obs, "step_count", 0)) or 0)
    angular_velocity = float(_obs_get(obs, "angular_velocity", 0.0) or 0.0)
    next_fleet_id = int(_obs_get(obs, "next_fleet_id", 0) or 0)
    if next_fleet_id <= 0 and rust_fleets:
        next_fleet_id = max(int(f[0]) for f in rust_fleets) + 1
    next_planet_id = int(_obs_get(obs, "next_planet_id", 0) or 0)
    if next_planet_id <= 0:
        next_planet_id = max_pid + 1
    return rust_planets, rust_fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id


_num_agents_latched = None


def _infer_num_agents(obs, player_id):
    """Decide whether this is a 2- or 4-player game.

    The seat count is fixed for an episode, but a naive owner-count heuristic
    misfires once seats 2/3 are eliminated in a 4p game (their planets vanish),
    which previously made a 4p seat build a 2-agent env and crash with
    `player_id out of range`. We instead:
      * treat `player_id >= 2` or any planet owned by seat >= 2 as a definitive
        4p signal (a 2p game never has either), and
      * latch to the max within an episode so eliminations can't downgrade us,
        resetting the latch at step 0 (a fresh episode).
    This guarantees `num_agents >= player_id + 1`.
    """
    global _num_agents_latched
    step = int(_obs_get(obs, "step", _obs_get(obs, "step_count", 0)) or 0)
    if step == 0:
        _num_agents_latched = None

    planets = list(_obs_get(obs, "planets", []) or [])
    owners = {int(p[1]) for p in planets if int(p[1]) >= 0}
    max_owner = max(owners) if owners else 0
    n = 4 if (int(player_id) >= 2 or max_owner >= 2) else 2

    if _num_agents_latched is None:
        _num_agents_latched = n
    else:
        _num_agents_latched = max(_num_agents_latched, n)
    return _num_agents_latched


def _build_obs_rust(obs, player_id, num_agents):
    global _rust_env, _rust_env_num_agents
    rust = _load_rust_runtime()
    if _rust_env is None or _rust_env_num_agents != num_agents:
        _rust_env = rust.VectorizedOrbitWarsV3(1, int(num_agents), 0, False)
        _rust_env_num_agents = int(num_agents)
    _rust_env.debug_set_state(0, *_rust_state_from_obs(obs))
    return np.asarray(_rust_env.debug_observation(0, int(player_id)), dtype=np.float32).reshape(OBS_DIM)


def _policy_logits_as_v3(model, obs_tensor):
    torch = _torch
    with torch.no_grad():
        features = model.extract_features(obs_tensor)
        latent_pi, _ = model.mlp_extractor(features)
        logits = model.action_net(latent_pi).float()
        if V3_1_MODE:
            from envs.orbit_env import apply_action_masks_torch_v3_1

            logits = apply_action_masks_torch_v3_1(logits, obs_tensor)
            v31 = logits.reshape(1, MAX_PLANETS, ACTION_LOGITS_PER_PLANET)
            out = torch.full(
                (1, MAX_PLANETS, V3_ACTION_LOGITS_PER_PLANET),
                MASK_FILL_VALUE,
                dtype=v31.dtype,
                device=v31.device,
            )
            out[:, :, 0] = v31[:, :, 0]
            out[:, :, 2] = v31[:, :, 1]
            out[:, :, 3 : 3 + TARGET_INDEX_DIM] = v31[:, :, 2 : 2 + TARGET_INDEX_DIM]
            out[:, :, 3 + TARGET_INDEX_DIM + SHIP_BUCKETS - 1] = 0.0
            logits = out.reshape(1, -1)
        else:
            from envs.orbit_env import apply_action_masks_torch_v3

            logits = apply_action_masks_torch_v3(logits, obs_tensor)
    return logits.detach().cpu().numpy().reshape(MAX_PLANETS, V3_ACTION_LOGITS_PER_PLANET)


def _greedy_action_from_logits(logits_np, target_mask):
    logits = np.asarray(logits_np, dtype=np.float32).reshape(MAX_PLANETS, V3_ACTION_LOGITS_PER_PLANET)
    target_mask = np.asarray(target_mask, dtype=np.float32).reshape(MAX_PLANETS, TARGET_INDEX_DIM)
    action = np.zeros((MAX_PLANETS, 3), dtype=np.float32)
    action[:, 0] = np.argmax(logits[:, :LAUNCH_CHOICES], axis=1).astype(np.float32)
    target_logits = logits[:, LAUNCH_CHOICES : LAUNCH_CHOICES + TARGET_INDEX_DIM].copy()
    target_logits[target_mask < 0.0] = MASK_FILL_VALUE
    action[:, 1] = np.argmax(target_logits, axis=1).astype(np.float32)
    bucket_start = LAUNCH_CHOICES + TARGET_INDEX_DIM
    bucket_end = bucket_start + SHIP_BUCKETS
    action[:, 2] = np.argmax(logits[:, bucket_start:bucket_end], axis=1).astype(np.float32)
    return action


def _initial_candidate_actions(primary_logits, candidate_models, obs_tensor, target_mask):
    actions = [_greedy_action_from_logits(primary_logits, target_mask)]
    for candidate_model in candidate_models:
        logits_np = _policy_logits_as_v3(candidate_model, obs_tensor)
        actions.append(_greedy_action_from_logits(logits_np, target_mask))
    return np.ascontiguousarray(np.stack(actions, axis=0), dtype=np.float32)


def _terminal_reward_to_prob(reward):
    reward = float(reward)
    if reward > 0.0:
        return 1.0
    if reward < 0.0:
        return 0.0
    return 0.5


def _sigmoid(value):
    value = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + np.exp(-value))


def _heuristic_probability(row):
    intercept, weights = _load_heuristic_profile()
    score = intercept
    for term in row.get("terms", []):
        score += weights.get(str(term.get("name")), 0.0) * float(term.get("value", 0.0))
    return float(_sigmoid(score))


def _select_sequentially(scores, selection_margin):
    values = np.asarray(scores, dtype=np.float32).reshape(-1)
    best_idx = 0
    best_score = float(values[0])
    for idx in range(1, values.size):
        score = float(values[idx])
        improvement = score - best_score
        if improvement > 0.0 and improvement >= selection_margin:
            best_idx = idx
            best_score = score
    return best_idx


def _select_max_after_first(scores, selection_margin):
    values = np.asarray(scores, dtype=np.float32).reshape(-1)
    if values.size <= 1:
        return 0
    baseline = float(values[0])
    best_later_idx = int(np.argmax(values[1:])) + 1
    improvement = float(values[best_later_idx]) - baseline
    if improvement > 0.0 and improvement >= selection_margin:
        return best_later_idx
    return 0


def _select_candidate(scores, selection_margin):
    if USE_MAXIMUM_SELECTION:
        return _select_max_after_first(scores, selection_margin)
    return _select_sequentially(scores, selection_margin)


def _aggregate_rollout_scores(scores):
    values = np.asarray(scores, dtype=np.float32)
    if values.ndim == 1:
        return values
    if ROLLOUT_AGGREGATE in {"mean", "avg", "average"}:
        return values.mean(axis=1)
    if ROLLOUT_AGGREGATE == "median":
        return np.median(values, axis=1).astype(np.float32)
    if ROLLOUT_AGGREGATE in {"max", "maximum"}:
        return values.max(axis=1)
    return values.min(axis=1)


def _runtime_search_config(num_agents):
    is_4p = int(num_agents) == 4
    rollout_agents = ROLLOUT_AGENT_4P if is_4p else ROLLOUT_AGENT_2P
    rule_agents = CANDIDATE_RULE_AGENT_4P if is_4p else CANDIDATE_RULE_AGENT_2P
    return {
        "num_candidates": NUM_CANDIDATES_4P if is_4p else NUM_CANDIDATES_2P,
        "rollout_horizon": ROLLOUT_HORIZON_4P if is_4p else ROLLOUT_HORIZON_2P,
        "opponent_agent": OPPONENT_AGENT_4P if is_4p else OPPONENT_AGENT_2P,
        "rollout_agent_arg": ",".join(rollout_agents),
        "candidate_rule_agent_arg": ",".join(rule_agents),
        "immediate_value_weight": IMMEDIATE_VALUE_WEIGHT_4P if is_4p else IMMEDIATE_VALUE_WEIGHT_2P,
        "selection_margin": SELECTION_MARGIN_4P if is_4p else SELECTION_MARGIN_2P,
        "evaluator": EVALUATOR_4P if is_4p else EVALUATOR_2P,
    }


def _value_search_action(model, player_id, logits_np, target_mask, initial_candidate_actions, search_config):
    evaluator = search_config["evaluator"]
    if evaluator not in {"policy", "nn", "heu"}:
        return None
    if evaluator == "policy" and not hasattr(model, "predict_win_proba"):
        return None
    if not hasattr(_rust_env, "v32_candidate_observations"):
        raise RuntimeError("orbit_wars_rs lacks v32_candidate_observations required for learned-value search")
    torch = _torch
    result = _rust_env.v32_candidate_observations(
        env_idx=0,
        player_id=player_id,
        logits=np.ascontiguousarray(logits_np, dtype=np.float32),
        target_mask=np.ascontiguousarray(target_mask, dtype=np.float32),
        num_candidates=int(search_config["num_candidates"]),
        rollout_horizon=int(search_config["rollout_horizon"]),
        rollout_type=ROLLOUT_TYPE,
        opponent_agent=search_config["opponent_agent"],
        seed=MCTS_SEED,
        candidate_rule_agent=search_config["candidate_rule_agent_arg"],
        rollout_agent=search_config["rollout_agent_arg"],
        rollout_aggregate=ROLLOUT_AGGREGATE,
        initial_candidate_actions=np.ascontiguousarray(initial_candidate_actions, dtype=np.float32),
    )
    immediate_obs = np.asarray(result["immediate_obs"], dtype=np.float32)
    rollout_obs = np.asarray(result["rollout_obs"], dtype=np.float32)
    k = immediate_obs.shape[0]
    rollout_count = int(result.get("rollout_count", max(1, rollout_obs.shape[0] // max(k, 1))))
    if evaluator == "policy":
        obs_batch = np.concatenate([immediate_obs, rollout_obs], axis=0)
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs_batch)
            values = model.predict_win_proba(obs_tensor).detach().cpu().numpy().reshape(-1)
        immediate_values = values[:k].copy()
        rollout_values = values[k:].copy().reshape(k, rollout_count)
    elif evaluator == "nn":
        value_model = _load_value_model()
        obs_batch = np.concatenate([immediate_obs, rollout_obs], axis=0)
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs_batch)
            values = value_model.predict_win_proba(obs_tensor).detach().cpu().numpy().reshape(-1)
        immediate_values = values[:k].copy()
        rollout_values = values[k:].copy().reshape(k, rollout_count)
    else:
        immediate_values = np.asarray(
            [_heuristic_probability(row) for row in result["immediate_eval"]],
            dtype=np.float32,
        )
        rollout_values = np.asarray(
            [_heuristic_probability(row) for row in result["rollout_eval"]],
            dtype=np.float32,
        ).reshape(k, rollout_count)

    immediate_terminal = np.asarray(result["immediate_terminal"], dtype=bool)
    rollout_terminal = np.asarray(result["rollout_terminal"], dtype=bool).reshape(k, rollout_count)
    immediate_rewards = np.asarray(result["immediate_rewards"], dtype=np.float32)
    rollout_rewards = np.asarray(result["rollout_rewards"], dtype=np.float32).reshape(k, rollout_count)
    for i in range(k):
        if immediate_terminal[i]:
            immediate_values[i] = _terminal_reward_to_prob(immediate_rewards[i])
        for j in range(rollout_count):
            if rollout_terminal[i, j]:
                rollout_values[i, j] = _terminal_reward_to_prob(rollout_rewards[i, j])

    w = float(search_config["immediate_value_weight"])
    scores_by_rollout = w * immediate_values[:, None] + (1.0 - w) * rollout_values
    scores = _aggregate_rollout_scores(scores_by_rollout)
    best_idx = _select_candidate(scores, float(search_config["selection_margin"]))
    return np.asarray(result["candidate_actions"], dtype=np.float32).reshape(k, MAX_PLANETS, 3)[best_idx]


def agent(obs):
    global _runtime_error_logged
    try:
        player_id = int(_obs_get(obs, "player", 0) or 0)
        num_agents = _infer_num_agents(obs, player_id)
        model = _load_model_4p() if num_agents == 4 else _load_model()
        if model is None:
            return []
        search_config = _runtime_search_config(num_agents)
        candidate_models = _load_candidate_models(num_agents)
        flat_obs = _build_obs_rust(obs, player_id, num_agents)

        torch = _torch
        with torch.no_grad():
            obs_tensor = torch.from_numpy(flat_obs).unsqueeze(0)

        logits_np = _policy_logits_as_v3(model, obs_tensor)
        target_mask = flat_obs[TARGET_MASK_OFFSET : TARGET_MASK_OFFSET + TARGET_MASK_BLOCK].reshape(
            MAX_PLANETS, TARGET_INDEX_DIM
        )
        initial_candidate_actions = _initial_candidate_actions(
            logits_np,
            candidate_models,
            obs_tensor,
            target_mask,
        )

        best_action = _value_search_action(
            model,
            player_id,
            logits_np,
            target_mask,
            initial_candidate_actions,
            search_config,
        )
        if best_action is None:
            result = _rust_env.mcts_step(
                env_idx=0,
                player_id=player_id,
                logits=np.ascontiguousarray(logits_np, dtype=np.float32),
                target_mask=np.ascontiguousarray(target_mask, dtype=np.float32),
                num_candidates=int(search_config["num_candidates"]),
                num_rollouts=NUM_ROLLOUTS,
                rollout_horizon=int(search_config["rollout_horizon"]),
                rollout_type=ROLLOUT_TYPE,
                opponent_agent=search_config["opponent_agent"],
                seed=MCTS_SEED,
                candidate_rule_agent=search_config["candidate_rule_agent_arg"],
                rollout_agent=search_config["rollout_agent_arg"],
                rollout_aggregate=ROLLOUT_AGGREGATE,
                initial_candidate_actions=np.ascontiguousarray(initial_candidate_actions, dtype=np.float32),
            )
            best_action = np.asarray(result["best_action"], dtype=np.float32).reshape(MAX_PLANETS, 3)
        return [
            [int(src), float(angle), int(ships)]
            for src, angle, ships in _rust_env.debug_compile_v3_action_row(
                0,
                int(player_id),
                np.ascontiguousarray(best_action, dtype=np.float32),
            )
        ]
    except Exception as exc:
        if not _runtime_error_logged:
            _runtime_error_logged = True
            print(f"[agent] runtime error in agent(): {exc!r}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
        return []
