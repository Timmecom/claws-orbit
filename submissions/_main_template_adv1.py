#!/usr/bin/env python3
"""Kaggle agent template with MCTS-style single-depth lookahead.

This template always requires the Rust backend (orbit_wars_rs) because the
MCTS lookahead and action compilation run entirely in Rust for performance.

Build-time placeholders are substituted by package_adv1.py.
"""
from __future__ import annotations

import math
import os
import sys
import traceback

import numpy as np

_AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _AGENT_DIR not in sys.path:
    sys.path.insert(0, _AGENT_DIR)

# ===========================================================================
# Constants — substituted by package_adv1.py at build time.
# ===========================================================================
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
LAUNCH_CHOICES = {{LAUNCH_CHOICES}}
SHIP_BUCKETS = {{SHIP_BUCKETS}}
TARGET_INDEX_DIM = {{TARGET_INDEX_DIM}}
ACTION_CHANNELS = {{ACTION_CHANNELS}}
ACTION_LOGITS_PER_PLANET = LAUNCH_CHOICES + TARGET_INDEX_DIM + SHIP_BUCKETS
TARGET_MASK_OFFSET = (MY_PLANET_BLOCK + ENEMY_PLANET_BLOCK + PLAYER_BLOCK
                      + QUADRANT_BLOCK + BOARDSPEC_BLOCK + EXPANSION_BLOCK
                      + GLOBAL_FEATS)
TARGET_MASK_BLOCK = MAX_PLANETS * TARGET_INDEX_DIM
BOARD_SIZE = {{BOARD_SIZE}}
CENTER = {{CENTER}}
SUN_RADIUS = {{SUN_RADIUS}}
ROTATION_RADIUS_LIMIT = {{ROTATION_RADIUS_LIMIT}}
EPISODE_STEPS = {{EPISODE_STEPS}}
SHIP_SPEED = {{SHIP_SPEED}}

# MCTS configuration
NUM_CANDIDATES = {{NUM_CANDIDATES}}
NUM_ROLLOUTS = {{NUM_ROLLOUTS}}
ROLLOUT_HORIZON = {{ROLLOUT_HORIZON}}
ROLLOUT_TYPE = {{ROLLOUT_TYPE}}
MCTS_SEED = {{MCTS_SEED}}
OPPONENT_AGENT = {{OPPONENT_AGENT}}

# ===========================================================================
# Lazy state
# ===========================================================================
_model = None
_torch = None
_load_attempted = False
_runtime_error_logged = False
_rust_mod = None
_rust_env = None
_rust_env_num_agents = None
_rust_import_attempted = False


def _load_model():
    global _model, _torch, _load_attempted
    if _load_attempted:
        return _model
    _load_attempted = True
    try:
        import torch
        from gymnasium import spaces
        from envs.orbit_env import OrbitWarsTransformerPolicy

        torch.set_num_threads(1)
        _torch = torch

        state_path = os.path.join(_AGENT_DIR, 'policy.pth')
        obs_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        act_space = spaces.MultiDiscrete(
            [LAUNCH_CHOICES, TARGET_INDEX_DIM, SHIP_BUCKETS] * MAX_PLANETS
        )

        def _lr(_):
            return 0.0

        policy = OrbitWarsTransformerPolicy(obs_space, act_space, lr_schedule=_lr)
        state_dict = torch.load(state_path, map_location='cpu', weights_only=True)
        policy.load_state_dict(state_dict, strict=True)
        policy.eval()
        _model = policy
        return _model
    except Exception as exc:
        print(f"[agent] FATAL load error: {exc!r}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        return None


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
        rust_planets.append((
            pid, int(p[1]), float(p[2]), float(p[3]), float(p[4]),
            float(p[5]), float(p[6]), float(init_x), float(init_y), bool(is_comet),
        ))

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


def _build_obs_rust(obs, player_id, num_agents):
    global _rust_env, _rust_env_num_agents
    rust = _load_rust_runtime()
    if _rust_env is None or _rust_env_num_agents != num_agents:
        _rust_env = rust.VectorizedOrbitWarsV3(1, int(num_agents), 0, False)
        _rust_env_num_agents = int(num_agents)
    _rust_env.debug_set_state(0, *_rust_state_from_obs(obs))
    flat = np.asarray(
        _rust_env.debug_observation(0, int(player_id)), dtype=np.float32
    ).reshape(OBS_DIM)
    return flat


def _infer_num_agents(obs):
    planets = list(_obs_get(obs, "planets", []) or [])
    owners = {int(p[1]) for p in planets if int(p[1]) >= 0}
    return max(len(owners), 2)


def _get_logits_and_mask(model, obs_tensor):
    """Extract raw masked logits from the policy, shaped (44, 96)."""
    torch = _torch
    with torch.no_grad():
        features = model.extract_features(obs_tensor)
        latent_pi, _ = model.mlp_extractor(features)
        logits = model.action_net(latent_pi).float()
        from envs.orbit_env import apply_action_masks_torch_v3
        logits = apply_action_masks_torch_v3(logits, obs_tensor)

    logits_np = logits.detach().cpu().numpy().reshape(
        MAX_PLANETS, ACTION_LOGITS_PER_PLANET
    )
    return logits_np


def agent(obs):
    global _runtime_error_logged
    try:
        model = _load_model()
        if model is None:
            return []
        if isinstance(obs, dict):
            player_id = int(obs.get("player", 0))
        else:
            player_id = int(getattr(obs, "player", 0))
        num_agents = _infer_num_agents(obs)

        flat_obs = _build_obs_rust(obs, player_id, num_agents)

        torch = _torch
        with torch.no_grad():
            obs_tensor = torch.from_numpy(flat_obs).unsqueeze(0)

        logits_np = _get_logits_and_mask(model, obs_tensor)

        target_mask = flat_obs[TARGET_MASK_OFFSET:TARGET_MASK_OFFSET + TARGET_MASK_BLOCK].reshape(
            MAX_PLANETS, TARGET_INDEX_DIM
        )

        result = _rust_env.mcts_step(
            env_idx=0,
            player_id=player_id,
            logits=logits_np.astype(np.float32),
            target_mask=target_mask.astype(np.float32),
            num_candidates=NUM_CANDIDATES,
            num_rollouts=NUM_ROLLOUTS,
            rollout_horizon=ROLLOUT_HORIZON,
            rollout_type=ROLLOUT_TYPE,
            opponent_agent=OPPONENT_AGENT,
            seed=MCTS_SEED,
        )

        best_action = np.asarray(result["best_action"], dtype=np.float32).reshape(
            MAX_PLANETS, ACTION_CHANNELS
        )
        moves = _rust_env.debug_compile_v3_action_row(0, player_id, best_action)
        return list(moves)

    except Exception as exc:
        if not _runtime_error_logged:
            _runtime_error_logged = True
            print(f"[agent] runtime error in agent(): {exc!r}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
        return []
