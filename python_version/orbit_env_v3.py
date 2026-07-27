from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import sys
from typing import Any, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) in sys.path:
    sys.path.remove(str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap
from gymnasium import spaces

import orbit_wars_rs
from sb4.common.distributions import Distribution
from sb4.common.policies import ActorCriticPolicy
from sb4.common.torch_layers import BaseFeaturesExtractor
from sb4.common.type_aliases import Schedule
from sb4.common.vec_env import VecEnv
from sb4.ppo import PPO
from state_set_curriculum import StateSetBuffer, StateStartRecord, priority_from_advantages
try:
    from orbit_env import OrbitWarsTransformerPolicy as OrbitWarsTransformerPolicyV2
except ImportError:
    import importlib.util

    orbit_env_path = THIS_DIR / "orbit_env.py"
    spec = importlib.util.spec_from_file_location("_orbit_env_v2_fallback", orbit_env_path)
    if spec is None or spec.loader is None:
        raise
    orbit_env_v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orbit_env_v2)
    OrbitWarsTransformerPolicyV2 = orbit_env_v2.OrbitWarsTransformerPolicy

try:
    from torch.amp import autocast
except ModuleNotFoundError:  # pragma: no cover - exercised via import fallback
    def autocast(*args, **kwargs):
        return nullcontext()

V3_OBS_DIM = int(orbit_wars_rs.V3_OBS_DIM)
V3_MAX_NORMAL_PLANETS = int(orbit_wars_rs.V3_MAX_NORMAL_PLANETS)
V3_PLANET_FEATS = int(orbit_wars_rs.V3_PLANET_FEATS)
V3_GLOBAL_FEATS = int(orbit_wars_rs.V3_GLOBAL_FEATS)
V3_LAUNCH_CHOICES = int(orbit_wars_rs.V3_LAUNCH_CHOICES)
V3_SHIP_BUCKETS = int(orbit_wars_rs.V3_SHIP_BUCKETS)
V3_TARGET_INDEX_DIM = int(orbit_wars_rs.V3_TARGET_INDEX_DIM)
V3_ACTION_CHANNELS = 3
V3_ACTION_DIM = int(orbit_wars_rs.V3_ACTION_DIM)
V3_ACTION_LOGITS_PER_PLANET = int(orbit_wars_rs.V3_ACTION_LOGITS_PER_PLANET)
V3_PLAYER_FEATS = int(orbit_wars_rs.V3_PLAYER_FEATS)
V3_QUADRANT_FEATS = int(orbit_wars_rs.V3_QUADRANT_FEATS)
V3_BOARDSPEC_FEATS = int(orbit_wars_rs.V3_BOARDSPEC_FEATS)
V3_EXPANSION_FEATS = int(orbit_wars_rs.V3_EXPANSION_FEATS)
V3_MAX_EXPANSION_CANDIDATES = int(orbit_wars_rs.V3_MAX_EXPANSION_CANDIDATES)
V3_TARGET_MASK_BLOCK = int(orbit_wars_rs.V3_TARGET_MASK_BLOCK)
V3_USE_START_AWARE_BOARD_SPEC = bool(orbit_wars_rs.V3_USE_START_AWARE_BOARD_SPEC)
V3_INVALID_PENALTY = float(orbit_wars_rs.V3_INVALID_PENALTY)
V3_REWARD_CLIP = float(orbit_wars_rs.V3_REWARD_CLIP)
BOARD_SIZE = float(orbit_wars_rs.BOARD_SIZE)
SUN_RADIUS = float(orbit_wars_rs.SUN_RADIUS)
SHIP_SPEED = float(orbit_wars_rs.SHIP_SPEED)

V2_OBS_DIM = int(orbit_wars_rs.OBS_DIM)
V2_MAX_PLANETS = int(orbit_wars_rs.MAX_PLANETS)
V2_ACTION_DIM = int(orbit_wars_rs.ACTION_DIM)
MASK_FILL_VALUE = -1e9

# --- V3.1 action-space constants (Python-only, no Rust counterpart) ---
V3_1_LAUNCH_CHOICES = 2
V3_1_ACTION_CHANNELS = 2
V3_1_ACTION_DIM = V3_MAX_NORMAL_PLANETS * V3_1_ACTION_CHANNELS
V3_1_ACTION_LOGITS_PER_PLANET = V3_1_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM
V4_0_EDGE_FEATS = 27

import os as _os
_USE_SPLIT_ACTIONS = _os.environ.get("OW_V3_SPLIT_ACTIONS", "1") == "1"
_FULL_INFOS = _os.environ.get("OW_FULL_INFOS", "0") == "1"
_RUST_SEATS = _os.environ.get("OW_V3_RUST_SEATS", "1") == "1"


def _zero_schedule(_: float) -> float:
    return 0.0


def _load_custom_objects(policy_class: type, learning_rate: float = 0.0) -> dict[str, Any]:
    return {
        "policy_class": policy_class,
        "n_steps": 1,
        "n_envs": 1,
        "learning_rate": learning_rate,
        "lr_schedule": _zero_schedule,
    }

_MY = V3_MAX_NORMAL_PLANETS * V3_PLANET_FEATS
_ENEMY = _MY
_PLAYERS = 4 * V3_PLAYER_FEATS
_QUADS = 4 * V3_QUADRANT_FEATS
_BOARD = V3_BOARDSPEC_FEATS
_EXP = V3_MAX_EXPANSION_CANDIDATES * V3_EXPANSION_FEATS
_TARGET_MASK_OFFSET = _MY + _ENEMY + _PLAYERS + _QUADS + _BOARD + _EXP + V3_GLOBAL_FEATS
_NON_CORE_OFFSET = _MY + _ENEMY


def zero_v3_non_core_obs_np(obs: np.ndarray) -> np.ndarray:
    arr = np.asarray(obs, dtype=np.float32).copy()
    flat = arr.reshape(-1, V3_OBS_DIM)
    mine = flat[:, :_MY].reshape(-1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
    enemy = flat[:, _MY:_MY + _ENEMY].reshape(-1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
    mine[:, :, 33:] = 0.0
    enemy[:, :, 33:] = 0.0
    flat[:, _NON_CORE_OFFSET:_TARGET_MASK_OFFSET] = 0.0
    return arr


def _maybe_autocast(device: torch.device):
    _ = device
    # PPO in this local SB4 fork uses a normal FP32 backward/optimizer step,
    # without GradScaler. Running the transformer policy under float16 autocast
    # can produce non-finite activations/gradients late in training and poison
    # the policy weights, which then surfaces as NaN categorical logits.
    if str(device.type) == "cuda":
        return autocast(device_type="cuda", dtype=torch.bfloat16)  # BF16 ON
    return nullcontext()


def _ensure_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    all_finite = torch.isfinite(tensor).all()
    if tensor.device.type == "cuda" and hasattr(torch, "_assert_async"):
        torch._assert_async(all_finite, f"Non-finite {name} in V3 policy.")
        return
    if bool(all_finite):
        return
    detached = tensor.detach()
    finite = detached[torch.isfinite(detached)]
    if finite.numel() > 0:
        detail = (
            f"min={finite.min().item():.4g}, max={finite.max().item():.4g}, "
            f"mean={finite.mean().item():.4g}"
        )
    else:
        detail = "all values are non-finite"
    raise FloatingPointError(f"Non-finite {name} in V3 policy ({detail}).")


def _blocks_torch(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = obs.reshape(-1, V3_OBS_DIM)
    mine = flat[:, :_MY].reshape(-1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
    enemy = flat[:, _MY:_MY + _ENEMY].reshape(-1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
    return mine, enemy


_USE_FAST_MASK = _os.environ.get("OW_V3_FAST_MASK", "1") == "1"
_EYE_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_eye_mask(device: torch.device) -> torch.Tensor:
    cached = _EYE_CACHE.get(device)
    if cached is not None:
        return cached
    eye = torch.eye(V3_MAX_NORMAL_PLANETS, dtype=torch.bool, device=device)[None, :, :]
    _EYE_CACHE[device] = eye
    return eye


def _v3_1_target_mask_from_obs(obs: torch.Tensor) -> torch.Tensor:
    flat = obs.reshape(-1, V3_OBS_DIM)
    mask = flat[:, _TARGET_MASK_OFFSET:_TARGET_MASK_OFFSET + V3_TARGET_MASK_BLOCK]
    return mask.reshape(-1, V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM) > 0.0


def _source_target_edge_features_v4_0(obs: torch.Tensor) -> torch.Tensor:
    flat = obs.reshape(-1, V3_OBS_DIM)
    mine = flat[:, :_MY].reshape(-1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
    enemy = flat[:, _MY:_MY + _ENEMY].reshape(-1, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS)
    target_planets = torch.cat([mine, enemy], dim=1)
    src = mine[:, :, None, :]
    tgt = target_planets[:, None, :, :]
    dtype = obs.dtype
    device = obs.device

    src_x = src[..., 7]
    src_y = src[..., 8]
    tgt_x = tgt[..., 7]
    tgt_y = tgt[..., 8]
    dx = tgt_x - src_x
    dy = tgt_y - src_y
    dist = torch.sqrt((dx * dx + dy * dy).clamp_min(1.0e-12))
    dist_norm = (dist / (2.0 ** 1.5)).clamp(0.0, 1.0)
    eta_norm = ((dist * (BOARD_SIZE * 0.5)) / max(SHIP_SPEED, 1.0) / 100.0).clamp(0.0, 1.0)

    seg_len_sq = (dx * dx + dy * dy).clamp_min(1.0e-12)
    t = (-(src_x * dx + src_y * dy) / seg_len_sq).clamp(0.0, 1.0)
    closest_x = src_x + t * dx
    closest_y = src_y + t * dy
    sun_radius_norm = SUN_RADIUS / (BOARD_SIZE * 0.5)
    crosses_sun = (closest_x * closest_x + closest_y * closest_y) < (sun_radius_norm * sun_radius_norm)

    source_ids = torch.arange(V3_MAX_NORMAL_PLANETS, device=device)
    target_ids = torch.arange(V3_TARGET_INDEX_DIM, device=device)
    same_own_slot = (
        (target_ids[None, :] < V3_MAX_NORMAL_PLANETS)
        & (source_ids[:, None] == target_ids[None, :])
    ).to(dtype)
    own_target = (target_ids < V3_MAX_NORMAL_PLANETS).to(dtype)
    enemy_target = 1.0 - own_target
    target_mask = _v3_1_target_mask_from_obs(obs).to(dtype)

    return torch.stack(
        [
            target_mask,
            (mine[:, :, 0] > 0).to(dtype)[:, :, None].expand(-1, -1, V3_TARGET_INDEX_DIM),
            (target_planets[:, :, 0] > 0).to(dtype)[:, None, :].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            own_target[None, None, :].expand(flat.shape[0], V3_MAX_NORMAL_PLANETS, -1),
            enemy_target[None, None, :].expand(flat.shape[0], V3_MAX_NORMAL_PLANETS, -1),
            same_own_slot[None, :, :].expand(flat.shape[0], -1, -1),
            src_x.expand(-1, -1, V3_TARGET_INDEX_DIM),
            src_y.expand(-1, -1, V3_TARGET_INDEX_DIM),
            tgt_x.expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt_y.expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            dx,
            dy,
            dist_norm,
            eta_norm,
            crosses_sun.to(dtype),
            src[..., 12].expand(-1, -1, V3_TARGET_INDEX_DIM),
            tgt[..., 12].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt[..., 12].expand(-1, V3_MAX_NORMAL_PLANETS, -1) - src[..., 12].expand(-1, -1, V3_TARGET_INDEX_DIM),
            src[..., 14].expand(-1, -1, V3_TARGET_INDEX_DIM),
            tgt[..., 14].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt[..., 14].expand(-1, V3_MAX_NORMAL_PLANETS, -1) - src[..., 14].expand(-1, -1, V3_TARGET_INDEX_DIM),
            tgt[..., 2].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt[..., 44].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt[..., 31].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt[..., 37].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            tgt[..., 41].expand(-1, V3_MAX_NORMAL_PLANETS, -1),
            src[..., 42].expand(-1, -1, V3_TARGET_INDEX_DIM),
        ],
        dim=-1,
    )


def _action_masks_torch_v3(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mine, enemy = _blocks_torch(obs)
    src_active = mine[:, :, 0] > 0
    all_active = torch.cat([mine[:, :, 0] > 0, enemy[:, :, 0] > 0], dim=1)
    target_valid = all_active[:, None, :].expand(-1, V3_MAX_NORMAL_PLANETS, -1).clone()
    eye = _get_eye_mask(obs.device)
    target_valid[:, :, :V3_MAX_NORMAL_PLANETS].masked_fill_(eye, False)
    can_launch = src_active & target_valid.any(dim=2)
    return can_launch, target_valid


def _apply_action_masks_torch_v3_fast(action_logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    batch = action_logits.shape[0]
    masked = action_logits.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET).clone()
    mine, enemy = _blocks_torch(obs)
    src_active = mine[:, :, 0] > 0
    all_active = torch.cat([src_active, enemy[:, :, 0] > 0], dim=1)
    target = masked[:, :, V3_LAUNCH_CHOICES:V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM]
    target.masked_fill_(~all_active[:, None, :], MASK_FILL_VALUE)
    diag = target[:, :, :V3_MAX_NORMAL_PLANETS]
    eye = _get_eye_mask(obs.device)
    diag.masked_fill_(eye, MASK_FILL_VALUE)
    num_active_targets = all_active.sum(dim=1)
    can_launch = src_active & ((num_active_targets[:, None] - src_active.long()) > 0)
    masked[:, :, 1].masked_fill_(~can_launch, MASK_FILL_VALUE)
    masked[:, :, 2].masked_fill_(~can_launch, MASK_FILL_VALUE)
    inactive = ~can_launch
    inactive_3d = inactive.unsqueeze(-1)
    target.masked_fill_(inactive_3d.expand_as(target), MASK_FILL_VALUE)
    target[:, :, 0].masked_fill_(inactive, 0.0)
    bucket = masked[:, :, V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM:]
    bucket.masked_fill_(inactive_3d.expand_as(bucket), MASK_FILL_VALUE)
    bucket[:, :, 0].masked_fill_(inactive, 0.0)
    return masked.reshape(batch, -1)


def apply_action_masks_torch_v3(action_logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    if _USE_FAST_MASK:
        return _apply_action_masks_torch_v3_fast(action_logits, obs)
    batch = action_logits.shape[0]
    masked = action_logits.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET).clone()
    can_launch, target_valid = _action_masks_torch_v3(obs)
    masked[:, :, 1].masked_fill_(~can_launch, MASK_FILL_VALUE)
    masked[:, :, 2].masked_fill_(~can_launch, MASK_FILL_VALUE)
    target = masked[:, :, V3_LAUNCH_CHOICES:V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM]
    target.masked_fill_(~target_valid, MASK_FILL_VALUE)
    inactive = ~can_launch
    inactive_3d = inactive.unsqueeze(-1)
    target.masked_fill_(inactive_3d.expand_as(target), MASK_FILL_VALUE)
    target[:, :, 0].masked_fill_(inactive, 0.0)
    bucket = masked[:, :, V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM:]
    bucket.masked_fill_(inactive_3d.expand_as(bucket), MASK_FILL_VALUE)
    bucket[:, :, 0].masked_fill_(inactive, 0.0)
    return masked.reshape(batch, -1)


def apply_action_masks_torch_v3_1(action_logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    batch = action_logits.shape[0]
    masked = action_logits.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET).clone()
    mine, enemy = _blocks_torch(obs)
    src_active = mine[:, :, 0] > 0
    all_active = torch.cat([src_active, enemy[:, :, 0] > 0], dim=1)
    target_valid = all_active[:, None, :] & _v3_1_target_mask_from_obs(obs)
    target = masked[:, :, V3_1_LAUNCH_CHOICES:V3_1_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM]
    target.masked_fill_(~target_valid, MASK_FILL_VALUE)
    diag = target[:, :, :V3_MAX_NORMAL_PLANETS]
    eye = _get_eye_mask(obs.device)
    diag.masked_fill_(eye, MASK_FILL_VALUE)
    target_valid[:, :, :V3_MAX_NORMAL_PLANETS].masked_fill_(eye, False)
    can_launch = src_active & target_valid.any(dim=2)
    masked[:, :, 1].masked_fill_(~can_launch, MASK_FILL_VALUE)
    inactive = ~can_launch
    inactive_3d = inactive.unsqueeze(-1)
    target.masked_fill_(inactive_3d.expand_as(target), MASK_FILL_VALUE)
    target[:, :, 0].masked_fill_(inactive, 0.0)
    return masked.reshape(batch, -1)


class OrbitWarsActionDistributionV3(Distribution):
    def proba_distribution_net(self, latent_dim: int):
        raise NotImplementedError("V3 uses a policy-specific per-planet action head.")

    def proba_distribution(self, action_logits: torch.Tensor):
        batch = action_logits.shape[0]
        logits = action_logits.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET)
        self.launch_logits = logits[:, :, :V3_LAUNCH_CHOICES]
        self.target_logits = logits[:, :, V3_LAUNCH_CHOICES:V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM]
        self.pct_logits = logits[:, :, V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM:]
        self.launch_dist = torch.distributions.Categorical(logits=self.launch_logits)
        self.target_dist = torch.distributions.Categorical(logits=self.target_logits)
        self.pct_dist = torch.distributions.Categorical(logits=self.pct_logits)
        active = torch.any(self.launch_logits[:, :, 1:] > -1e8, dim=2).detach()
        self._active_planet_mask = active.float()
        self._n_active_planets = self._active_planet_mask.sum(dim=1).clamp(min=1.0)
        return self

    def log_prob(self, actions: torch.Tensor):
        acts = actions.reshape(actions.shape[0], V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS).long()
        per_planet = (
            self.launch_dist.log_prob(acts[:, :, 0])
            + self.target_dist.log_prob(acts[:, :, 1])
            + self.pct_dist.log_prob(acts[:, :, 2])
        )
        return (per_planet * self._active_planet_mask).sum(dim=1) / self._n_active_planets

    def entropy(self):
        per_planet = (
            self.launch_dist.entropy()
            + self.target_dist.entropy()
            + self.pct_dist.entropy()
        )
        return (per_planet * self._active_planet_mask).sum(dim=1) / self._n_active_planets

    def sample(self):
        return torch.stack(
            [self.launch_dist.sample(), self.target_dist.sample(), self.pct_dist.sample()],
            dim=-1,
        ).reshape(-1, V3_ACTION_DIM).float()

    def mode(self):
        return torch.stack(
            [
                torch.argmax(self.launch_logits, dim=-1),
                torch.argmax(self.target_logits, dim=-1),
                torch.argmax(self.pct_logits, dim=-1),
            ],
            dim=-1,
        ).reshape(-1, V3_ACTION_DIM).float()

    def actions_from_params(self, action_logits, deterministic: bool = False):
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits):
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)


class OrbitWarsActionDistributionV3_1(Distribution):
    def proba_distribution_net(self, latent_dim: int):
        raise NotImplementedError("V3.1 uses a policy-specific per-planet action head.")

    def proba_distribution(self, action_logits: torch.Tensor):
        batch = action_logits.shape[0]
        logits = action_logits.reshape(batch, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
        self.launch_logits = logits[:, :, :V3_1_LAUNCH_CHOICES]
        self.target_logits = logits[:, :, V3_1_LAUNCH_CHOICES:V3_1_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM]
        self.launch_dist = torch.distributions.Categorical(logits=self.launch_logits)
        self.target_dist = torch.distributions.Categorical(logits=self.target_logits)
        active = torch.any(self.launch_logits[:, :, 1:] > -1e8, dim=2).detach()
        self._active_planet_mask = active.float()
        self._n_active_planets = self._active_planet_mask.sum(dim=1).clamp(min=1.0)
        return self

    def log_prob(self, actions: torch.Tensor):
        acts = actions.reshape(actions.shape[0], V3_MAX_NORMAL_PLANETS, V3_1_ACTION_CHANNELS).long()
        per_planet = (
            self.launch_dist.log_prob(acts[:, :, 0])
            + self.target_dist.log_prob(acts[:, :, 1])
        )
        return (per_planet * self._active_planet_mask).sum(dim=1) / self._n_active_planets

    def entropy(self):
        per_planet = (
            self.launch_dist.entropy()
            + self.target_dist.entropy()
        )
        return (per_planet * self._active_planet_mask).sum(dim=1) / self._n_active_planets

    def sample(self):
        return torch.stack(
            [self.launch_dist.sample(), self.target_dist.sample()],
            dim=-1,
        ).reshape(-1, V3_1_ACTION_DIM).float()

    def mode(self):
        return torch.stack(
            [
                torch.argmax(self.launch_logits, dim=-1),
                torch.argmax(self.target_logits, dim=-1),
            ],
            dim=-1,
        ).reshape(-1, V3_1_ACTION_DIM).float()

    def actions_from_params(self, action_logits, deterministic: bool = False):
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits):
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)


def v3_1_actions_to_v3(actions_v3_1: np.ndarray) -> np.ndarray:
    v31 = np.asarray(actions_v3_1, dtype=np.float32)
    orig_shape = v31.shape
    v31 = v31.reshape(-1, V3_MAX_NORMAL_PLANETS, 2)
    batch = v31.shape[0]
    v3 = np.zeros((batch, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    launch = v31[:, :, 0]
    v3[:, :, 0] = np.where(launch > 0.5, 2.0, 0.0)
    v3[:, :, 1] = v31[:, :, 1]
    v3[:, :, 2] = np.where(launch > 0.5, 4.0, 0.0)
    return v3.reshape(*orig_shape[:-1], 3)


def v3_1_actions_to_v3_torch(actions_v3_1: torch.Tensor) -> torch.Tensor:
    v31 = actions_v3_1.reshape(-1, V3_MAX_NORMAL_PLANETS, 2).float()
    launch = v31[:, :, 0]
    v3 = torch.empty(
        (v31.shape[0], V3_MAX_NORMAL_PLANETS, 3),
        dtype=torch.float32,
        device=v31.device,
    )
    v3[:, :, 0] = torch.where(launch > 0.5, 2.0, 0.0)
    v3[:, :, 1] = v31[:, :, 1]
    v3[:, :, 2] = torch.where(launch > 0.5, 4.0, 0.0)
    return v3


class RustOrbitWarsVecEnvV3(VecEnv):
    metadata = {"render_modes": []}

    def __init__(
        self,
        num_envs: int,
        num_players: int = 2,
        opponent_fn: Any = "rust_random",
        seed: int = 42,
        auto_reset: bool = True,
        learner_seat_mode: str = "fixed_0",
        minimal_infos: bool = False,
        v3_fast_math: bool = False,
        v3_1: bool = False,
        v3_core_only_obs: bool = False,
        episode_horizon_min: int | None = None,
        episode_horizon_max: int | None = None,
        episode_horizon_full_prob: float = 0.0,
        episode_horizon_seed: int | None = None,
        horizon_terminal_evaluator: str = "off",
        value_terminal_model: Any = None,
        value_terminal_device: Any = None,
    ):
        obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
        if v3_1:
            act_space = spaces.MultiDiscrete(
                [V3_1_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM] * V3_MAX_NORMAL_PLANETS
            )
        else:
            act_space = spaces.MultiDiscrete(
                [V3_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM, V3_SHIP_BUCKETS] * V3_MAX_NORMAL_PLANETS
            )
        self.render_mode = None
        super().__init__(num_envs, obs_space, act_space)
        self.num_players = num_players
        self.opponent_fn = opponent_fn
        self.auto_reset = bool(auto_reset)
        self.learner_seat_mode = str(learner_seat_mode)
        self.minimal_infos = bool(minimal_infos)
        self.v3_fast_math = bool(v3_fast_math)
        self._v3_1 = bool(v3_1)
        self.v3_core_only_obs = bool(v3_core_only_obs)
        if episode_horizon_min is None and episode_horizon_max is not None:
            episode_horizon_min = episode_horizon_max
        if episode_horizon_max is None and episode_horizon_min is not None:
            episode_horizon_max = episode_horizon_min
        if episode_horizon_min is not None:
            if not (1 <= episode_horizon_min <= episode_horizon_max <= 500):
                raise ValueError("episode horizons must satisfy 1 <= min <= max <= 500")
        if not (0.0 <= episode_horizon_full_prob <= 1.0):
            raise ValueError("episode_horizon_full_prob must be in [0, 1]")
        self._episode_horizon_min = episode_horizon_min
        self._episode_horizon_max = episode_horizon_max
        self._episode_horizon_full_prob = float(episode_horizon_full_prob)
        # Opener-agent training: at a horizon-truncated cutoff, attach a dense
        # terminal reward from a board evaluator (off by default). Modes:
        #   off          -> no terminal (pure truncation, value bootstrap)
        #   heu          -> calibrated heuristic board value (Rust, live board)
        #   nn           -> frozen win-value net P(win) on the cutoff obs
        #   mean/min/max -> combine heu & nn (balanced / pessimistic / optimistic)
        # All component values are rescaled to [-1, 1]; when active the cutoff is
        # treated as a genuine terminal (no bootstrap) so the learner directly
        # optimizes it. A no-op unless an episode horizon is configured.
        evaluator = str(horizon_terminal_evaluator).lower()
        valid_evaluators = ("off", "heu", "nn", "mean", "min", "max")
        if evaluator not in valid_evaluators:
            raise ValueError(
                f"horizon_terminal_evaluator must be one of {valid_evaluators}, "
                f"got {horizon_terminal_evaluator!r}"
            )
        self._horizon_terminal_evaluator = evaluator
        self._need_heu_terminal = evaluator in ("heu", "mean", "min", "max")
        self._need_nn_terminal = evaluator in ("nn", "mean", "min", "max")
        if self._need_nn_terminal and value_terminal_model is None:
            raise ValueError(
                f"horizon_terminal_evaluator={evaluator!r} requires a "
                "value_terminal_model (the frozen win-value net)"
            )
        self._value_terminal_model = value_terminal_model
        self._value_terminal_device = value_terminal_device
        self._episode_horizon_rng = np.random.default_rng(
            seed + 120 if episode_horizon_seed is None else episode_horizon_seed
        )
        self._episode_steps = np.zeros(num_envs, dtype=np.int64)
        self._episode_horizons = np.full(num_envs, 500, dtype=np.int64)
        if self.learner_seat_mode not in {"fixed_0", "random_0_1"}:
            raise ValueError("learner_seat_mode must be 'fixed_0' or 'random_0_1'")
        if self.learner_seat_mode == "random_0_1" and self.num_players != 4:
            raise ValueError("learner_seat_mode='random_0_1' requires 4-player envs")
        self.env = orbit_wars_rs.VectorizedOrbitWarsV3(
            num_envs,
            num_players,
            seed,
            self.auto_reset,
            self.v3_fast_math,
        )
        if self.v3_core_only_obs and hasattr(self.env, "set_v3_core_only_obs"):
            self.env.set_v3_core_only_obs(True)
        self._use_rust_seats = _RUST_SEATS
        if self._use_rust_seats:
            self.env.set_learner_seat_mode(self.learner_seat_mode)
        self._fixed_learner_indices = np.zeros((num_envs,), dtype=np.int64)
        self._learner_indices = self._fixed_learner_indices.copy()
        self._reset_learner_indices = self._fixed_learner_indices.copy()
        self._env_indices = np.arange(num_envs, dtype=np.int64)
        self._opponent_abs_seats = np.empty((num_envs, max(num_players - 1, 0)), dtype=np.int64)
        self._pending_actions: Optional[np.ndarray] = None
        self._prepared_opp_actions: Optional[np.ndarray] = None
        self._nn_buf = np.zeros((num_envs, num_players, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        self._opp_obs = None
        self._opp_obs_v2 = None
        self._ep_steps = np.zeros((num_envs,), dtype=np.int64)
        self._ep_invalid = np.zeros((num_envs,), dtype=np.int64)
        self._ep_noop = np.zeros((num_envs,), dtype=np.int64)
        self._ep_launches = np.zeros((num_envs,), dtype=np.int64)
        self._ep_captures = np.zeros((num_envs,), dtype=np.int64)
        self._ep_losses = np.zeros((num_envs,), dtype=np.int64)
        self._cached_needs_opp_obs = self._needs_opp_obs()
        self._cached_needs_v2 = self._needs_v2_opp_obs()
        self._cached_is_v2_opponent = isinstance(self.opponent_fn, V2AsV3Opponent)
        self._cached_is_rust_rule = isinstance(self.opponent_fn, RustRuleOpponent)
        self._cached_rule_agent_name = None
        if self._cached_is_rust_rule:
            self._cached_rule_agent_name = self.opponent_fn.name
        elif isinstance(self.opponent_fn, str) and self.opponent_fn.startswith("rust_rule:"):
            self._cached_rule_agent_name = self.opponent_fn.split(":", 1)[1]
        self._cached_uses_rust_rule_pool = bool(getattr(self.opponent_fn, "uses_rust_rule_pool", False))
        self._cached_uses_v2_obs_pool = bool(getattr(self.opponent_fn, "uses_v2_obs_pool", False))
        self._cached_rust_rule_names = list(getattr(self.opponent_fn, "rust_rule_names", []))
        self._cached_rust_rule_name = getattr(self.opponent_fn, "rust_rule_name", None)
        self._empty_infos = [{} for _ in range(num_envs)]
        self._state_curriculum_buffer: StateSetBuffer | None = None
        self._state_curriculum_config: dict[str, Any] = {}
        self._state_curriculum_rng = np.random.default_rng(seed + 9176)
        self._state_curriculum_start_snapshots: list[dict[str, Any]] | None = None
        self._state_curriculum_record_ids = np.full((num_envs,), -1, dtype=np.int64)
        self._state_curriculum_loaded_mask = np.zeros((num_envs,), dtype=bool)
        self._state_curriculum_last_diag: dict[str, Any] = {}
        self._update_opponent_seats()
        if hasattr(self.opponent_fn, "configure_rust_pool"):
            self.opponent_fn.configure_rust_pool(self.env)
        self._sample_episode_horizons(np.ones(num_envs, dtype=bool))

    def _sample_episode_horizons(self, mask: np.ndarray) -> None:
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            return
        if self._episode_horizon_min is None:
            self._episode_horizons[indices] = 500
            return
        sampled = self._episode_horizon_rng.integers(
            self._episode_horizon_min,
            self._episode_horizon_max + 1,
            size=indices.size,
        )
        if self._episode_horizon_full_prob > 0.0:
            full = self._episode_horizon_rng.random(indices.size) < self._episode_horizon_full_prob
            sampled[full] = 500
        self._episode_horizons[indices] = sampled

    def _horizon_terminal_values(self, forced_indices, full_obs):
        """Combined [-1, 1] terminal value for the forced (horizon-truncated)
        envs, per ``horizon_terminal_evaluator``. Heuristic is read from the
        live Rust board; NN is the frozen win-value net on the full cutoff obs
        (``full_obs`` is the un-zeroed observation so the value net sees the
        format it was trained on, even under v3_core_only_obs)."""
        components = []
        if self._need_heu_terminal:
            components.append(
                np.asarray(
                    self.env.heuristic_board_values(
                        forced_indices.tolist(),
                        np.ascontiguousarray(self._learner_indices, dtype=np.int64),
                    ),
                    dtype=np.float32,
                )
            )
        if self._need_nn_terminal:
            obs_forced = np.asarray(full_obs, dtype=np.float32)[forced_indices]
            with torch.no_grad():
                tensor = torch.as_tensor(obs_forced, device=self._value_terminal_device)
                proba = self._value_terminal_model.predict_win_proba(tensor)
                nn_pm1 = (2.0 * proba - 1.0).clamp(-1.0, 1.0)
                components.append(
                    nn_pm1.detach().cpu().numpy().astype(np.float32).reshape(-1)
                )
        mode = self._horizon_terminal_evaluator
        if mode in ("heu", "nn"):
            combined = components[0]
        elif mode == "mean":
            combined = 0.5 * (components[0] + components[1])
        elif mode == "min":  # pessimistic
            combined = np.minimum(components[0], components[1])
        else:  # "max" -> optimistic
            combined = np.maximum(components[0], components[1])
        return np.clip(combined, -1.0, 1.0).astype(np.float32)

    def _apply_episode_horizons(self, obs, rewards, dones, infos, value_obs=None):
        dones = np.asarray(dones, dtype=bool).copy()
        natural_done = dones.copy()
        self._episode_steps += 1
        forced = (~natural_done) & (self._episode_steps >= self._episode_horizons)
        if np.any(forced):
            forced_indices = np.flatnonzero(forced)
            terminal_obs = np.asarray(obs, dtype=np.float32)[forced_indices].copy()
            if self._horizon_terminal_evaluator != "off":
                # Evaluate each forced env's board BEFORE the reset below wipes
                # it, then add the combined [-1, 1] value as that step's
                # terminal reward.
                terminal_values = self._horizon_terminal_values(
                    forced_indices,
                    value_obs if value_obs is not None else obs,
                )
                rewards = np.asarray(rewards, dtype=np.float32).copy()
                rewards[forced_indices] += terminal_values
            reset_result = self.env.reset_indices_seated(
                forced_indices.tolist(),
                self._reset_learner_indices,
                self._cached_needs_v2,
            )
            obs = np.asarray(obs, dtype=np.float32).copy()
            reset_obs = self._learner_obs(reset_result["obs"])
            obs[forced_indices] = reset_obs[forced_indices]
            if self._cached_needs_opp_obs:
                self._opp_obs = np.asarray(reset_result["opp_obs"], dtype=np.float32)
            if self._cached_needs_v2:
                self._opp_obs_v2 = np.asarray(reset_result["opp_obs_v2"], dtype=np.float32)
            for row, i in enumerate(forced_indices):
                infos[i]["terminal_observation"] = terminal_obs[row]
                # When an evaluator is active the cutoff is a genuine terminal
                # (the evaluator value is the return), so it must NOT be flagged
                # as a time-limit truncation that would bootstrap the critic.
                active = self._horizon_terminal_evaluator != "off"
                infos[i]["TimeLimit.truncated"] = not active
                if active:
                    infos[i]["horizon_terminal"] = self._horizon_terminal_evaluator
                infos[i]["is_success"] = False
                infos[i]["invalid_action_rate"] = 0.0
                infos[i]["no_op_rate"] = 0.0
                infos[i]["launches_per_step"] = 0.0
                infos[i]["planet_captures"] = 0.0
                infos[i]["planet_losses"] = 0.0
                infos[i]["curriculum_start"] = bool(self._state_curriculum_loaded_mask[i])
                infos[i]["mode"] = "2p" if self.num_players == 2 else "4p"
                self._state_curriculum_loaded_mask[i] = False
            dones[forced_indices] = True
            self._learner_indices = self._learner_indices.copy()
            self._learner_indices[forced_indices] = self._reset_learner_indices[forced_indices]
            self._update_opponent_seats()
            self._notify_episode_end(forced)
        ended = natural_done | forced
        self._episode_steps[ended] = 0
        self._sample_episode_horizons(ended)
        return obs, rewards, dones, infos

    def _learner_obs(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if self.v3_core_only_obs:
            return zero_v3_non_core_obs_np(obs)
        return obs

    def _needs_opp_obs(self) -> bool:
        return self.num_players > 1 and self.opponent_fn not in (None, "rust_random", "noop")

    def _needs_v2_opp_obs(self) -> bool:
        return isinstance(self.opponent_fn, V2AsV3Opponent) or bool(
            getattr(self.opponent_fn, "uses_v2_obs_pool", False)
        )

    def _sample_learner_seats(self, num_envs: int) -> np.ndarray:
        if self.learner_seat_mode == "fixed_0":
            if num_envs == self.num_envs:
                return self._fixed_learner_indices
            return np.zeros((num_envs,), dtype=np.int64)
        return np.random.randint(0, 2, size=(num_envs,), dtype=np.int64)

    def _update_opponent_seats(self) -> None:
        for i, learner in enumerate(self._learner_indices):
            seats = [p for p in range(self.num_players) if p != int(learner)]
            self._opponent_abs_seats[i, : len(seats)] = seats

    def _finish_step_seats(self, dones: np.ndarray) -> None:
        if self.learner_seat_mode == "fixed_0":
            self._learner_indices = self._fixed_learner_indices
            return
        dones_bool = np.asarray(dones, dtype=bool)
        self._learner_indices = self._learner_indices.copy()
        self._learner_indices[dones_bool] = self._reset_learner_indices[dones_bool]
        if self._use_rust_seats:
            self.env.resample_done_seats(dones_bool)

    def reset(self):
        if self._use_rust_seats and self.learner_seat_mode != "fixed_0":
            all_done = np.ones(self.num_envs, dtype=bool)
            sampled = np.asarray(self.env.resample_done_seats(all_done), dtype=np.int64)
        else:
            sampled = self._sample_learner_seats(self.num_envs)
        self._learner_indices = sampled if self.learner_seat_mode != "fixed_0" else self._fixed_learner_indices
        if self.learner_seat_mode != "fixed_0":
            self._update_opponent_seats()
        result = self.env.reset_learners(self._learner_indices, self._cached_needs_v2)
        self._opp_obs = np.asarray(result["opp_obs"], dtype=np.float32) if self._cached_needs_opp_obs else None
        self._opp_obs_v2 = (
            np.asarray(result["opp_obs_v2"], dtype=np.float32)
            if self._cached_needs_v2
            else None
        )
        self._ep_steps.fill(0)
        self._ep_invalid.fill(0)
        self._ep_noop.fill(0)
        self._ep_launches.fill(0)
        self._ep_captures.fill(0)
        self._ep_losses.fill(0)
        self._episode_steps.fill(0)
        self._sample_episode_horizons(np.ones(self.num_envs, dtype=bool))
        return self._learner_obs(result["obs"])

    def configure_state_curriculum(
        self,
        *,
        enabled: bool,
        buffer_size: int = 50000,
        curriculum_frac: float = 0.10,
        warmup_steps: int = 1_000_000,
        priority_alpha: float = 0.60,
        priority_signal: str = "abs_gae_mean",
        min_step: int = 0,
        max_step: int | None = None,
        seed: int = 0,
        buffer: StateSetBuffer | None = None,
        load_path: str | None = None,
        save_path: str | None = None,
        sample_tags: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        _ = load_path, save_path
        if not enabled:
            self._state_curriculum_buffer = None
            self._state_curriculum_config = {"enabled": False}
            return
        self._state_curriculum_buffer = buffer or StateSetBuffer(
            buffer_size,
            alpha=priority_alpha,
            min_step=min_step,
            max_step=max_step,
            seed=seed,
        )
        self._state_curriculum_config = {
            "enabled": True,
            "buffer_size": int(buffer_size),
            "curriculum_frac": float(curriculum_frac),
            "warmup_steps": int(warmup_steps),
            "priority_alpha": float(priority_alpha),
            "priority_signal": str(priority_signal),
            "min_step": int(min_step),
            "max_step": None if max_step is None else int(max_step),
            "seed": int(seed),
            "sample_tags": tuple(str(tag) for tag in (sample_tags or ())),
        }
        self._state_curriculum_rng = np.random.default_rng(seed)

    def state_curriculum_config(self) -> dict[str, Any]:
        return dict(self._state_curriculum_config)

    def state_curriculum_diagnostics(self) -> dict[str, Any]:
        diag = dict(self._state_curriculum_last_diag)
        if self._state_curriculum_buffer is not None:
            diag.update(self._state_curriculum_buffer.diagnostics())
        return diag

    def save_state_curriculum(self, path: str | Path) -> None:
        if self._state_curriculum_buffer is None:
            return
        self._state_curriculum_buffer.save(path)

    def load_state_curriculum(self, path: str | Path) -> None:
        self._state_curriculum_buffer = StateSetBuffer.load(path)

    def maybe_apply_state_curriculum(self, num_timesteps: int = 0) -> dict[str, Any] | None:
        buffer = self._state_curriculum_buffer
        config = self._state_curriculum_config
        if buffer is None or not config.get("enabled", False):
            return None

        self._state_curriculum_record_ids.fill(-1)
        self._state_curriculum_loaded_mask.fill(False)
        loaded_count = 0
        rejected_count = 0
        sampled_records: list[StateStartRecord] = []

        warmup_active = int(num_timesteps) < int(config.get("warmup_steps", 0))
        frac = float(config.get("curriculum_frac", 0.0))
        sample_count = 0 if warmup_active else int(round(self.num_envs * frac))
        if sample_count > 0 and len(buffer) > 0:
            sampled_records = buffer.sample(
                sample_count,
                num_players=self.num_players,
                required_tags=config.get("sample_tags") or None,
            )
            if sampled_records:
                env_indices = self._state_curriculum_rng.choice(
                    self.num_envs,
                    size=len(sampled_records),
                    replace=False,
                ).astype(np.int64)
                snapshots = [record.snapshot for record in sampled_records]
                result = self.env.load_states(
                    env_indices.tolist(),
                    snapshots,
                    self._learner_indices,
                    self._cached_needs_v2,
                    True,
                )
                loaded = np.asarray(result["loaded_indices"], dtype=np.int64)
                loaded_set = set(int(i) for i in loaded.tolist())
                rejected = np.asarray(result["rejected_indices"], dtype=np.int64)
                rejected_count = int(rejected.size)
                loaded_count = int(loaded.size)
                self._state_curriculum_loaded_mask[loaded] = True
                for env_idx, record in zip(env_indices, sampled_records):
                    if int(env_idx) in loaded_set:
                        self._state_curriculum_record_ids[int(env_idx)] = int(record.record_id)
                self._opp_obs = np.asarray(result["opp_obs"], dtype=np.float32) if self._cached_needs_opp_obs else None
                self._opp_obs_v2 = (
                    np.asarray(result["opp_obs_v2"], dtype=np.float32)
                    if self._cached_needs_v2
                    else None
                )
                obs = self._learner_obs(result["obs"])
            else:
                obs = None
        else:
            obs = None

        snapshots_now = self.env.snapshot_states(list(range(self.num_envs)))
        for i, snapshot in enumerate(snapshots_now):
            snapshot["learner_seat"] = int(self._learner_indices[i])
        self._state_curriculum_start_snapshots = snapshots_now
        self._state_curriculum_last_diag = {
            "enabled": True,
            "warmup_active": bool(warmup_active),
            "requested_sample_count": int(sample_count),
            "sample_count": len(sampled_records),
            "loaded_count": loaded_count,
            "rejected_count": rejected_count,
            "curriculum_frac": frac,
        }
        payload: dict[str, Any] = {
            "episode_starts": self._state_curriculum_loaded_mask.copy(),
            "diagnostics": self.state_curriculum_diagnostics(),
        }
        if obs is not None:
            payload["obs"] = obs
        return payload

    def update_state_curriculum_after_rollout(
        self,
        advantages: np.ndarray,
        *,
        num_timesteps: int = 0,
        source_generation: int = 0,
    ) -> dict[str, Any] | None:
        buffer = self._state_curriculum_buffer
        config = self._state_curriculum_config
        starts = self._state_curriculum_start_snapshots
        if buffer is None or starts is None or not config.get("enabled", False):
            return None

        priorities = priority_from_advantages(
            np.asarray(advantages),
            str(config.get("priority_signal", "abs_gae_mean")),
        )
        sampled_ids = self._state_curriculum_record_ids
        valid_sampled = sampled_ids >= 0
        updated = buffer.update_priorities(sampled_ids[valid_sampled], priorities[valid_sampled])

        records = []
        for env_idx, snapshot in enumerate(starts):
            step_count = int(snapshot.get("step_count", 0))
            tags = ["curriculum_loaded" if self._state_curriculum_loaded_mask[env_idx] else "fresh_frontier"]
            if step_count < 150:
                tags.append("frontier")
            elif step_count < 350:
                tags.append("midgame")
            else:
                tags.append("endgame")
            if int(snapshot.get("fleet_count", 0)) > 0:
                tags.append("fleet_pressure")
            if int(snapshot.get("comet_count", 0)) > 0:
                tags.append("comet")
            records.append(
                StateStartRecord(
                    snapshot=snapshot,
                    priority=float(priorities[env_idx]),
                    source_step=int(num_timesteps),
                    source_generation=int(source_generation),
                    num_players=self.num_players,
                    learner_seat=int(self._learner_indices[env_idx]),
                    step_count=step_count,
                    tags=tuple(tags),
                )
            )
        inserted = buffer.insert(records)
        self._state_curriculum_last_diag = {
            **self._state_curriculum_last_diag,
            "inserted_count": int(inserted),
            "updated_count": int(updated),
            "priority_mean_last": float(np.mean(priorities)) if priorities.size else 0.0,
            "priority_max_last": float(np.max(priorities)) if priorities.size else 0.0,
        }
        return self.state_curriculum_diagnostics()

    def step_async(self, actions: np.ndarray) -> None:
        arr = np.asarray(actions, dtype=np.float32)
        if self._v3_1:
            arr = v3_1_actions_to_v3(arr.reshape(self.num_envs, V3_MAX_NORMAL_PLANETS, 2))
        else:
            arr = arr.reshape(self.num_envs, V3_MAX_NORMAL_PLANETS, 3)
        self._pending_actions = arr

    def set_prepared_opponent_actions(self, actions: np.ndarray) -> None:
        self._prepared_opp_actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        self._reset_learner_indices = self._sample_learner_seats(self.num_envs)

        rule_agent_name = self._cached_rule_agent_name
        if rule_agent_name is not None:
            result = self.env.step_compile_train_seated_with_rule_opponents(
                self._pending_actions,
                self._learner_indices,
                rule_agent_name,
                self._reset_learner_indices,
                False,
            )
            self._opp_obs = None
            obs = self._learner_obs(result["obs"])
            rewards = np.asarray(result["reward"], dtype=np.float32)
            dones = np.asarray(result["done"], dtype=bool)
            self._finish_step_seats(dones)
            infos = self._build_infos(obs, rewards, dones, result)
            self._notify_episode_end(dones)
            return self._apply_episode_horizons(
            obs, rewards, dones, infos, value_obs=result["obs"]
        )

        if self.num_players > 1 and self.opponent_fn in (None, "rust_random"):
            result = self.env.step_compile_train_seated_with_random_opponents(
                self._pending_actions,
                self._learner_indices,
                self._reset_learner_indices,
                False,
            )
            self._opp_obs = None
            self._opp_obs_v2 = None
            obs = self._learner_obs(result["obs"])
            rewards = np.asarray(result["reward"], dtype=np.float32)
            dones = np.asarray(result["done"], dtype=bool)
            self._finish_step_seats(dones)
            infos = self._build_infos(obs, rewards, dones, result)
            self._notify_episode_end(dones)
            return self._apply_episode_horizons(
            obs, rewards, dones, infos, value_obs=result["obs"]
        )
        
        if self.num_players > 1 and self.opponent_fn == "direct_noop":
            result = self.env.step_compile_train_seated_with_noop_opponents(
                self._pending_actions,
                self._learner_indices,
                self._reset_learner_indices,
                False,
            )
            self._opp_obs = None
            self._opp_obs_v2 = None
            obs = self._learner_obs(result["obs"])
            rewards = np.asarray(result["reward"], dtype=np.float32)
            dones = np.asarray(result["done"], dtype=bool)
            self._finish_step_seats(dones)
            infos = self._build_infos(obs, rewards, dones, result)
            self._notify_episode_end(dones)
            return self._apply_episode_horizons(
            obs, rewards, dones, infos, value_obs=result["obs"]
        )

        if self.num_players > 1:
            if self._prepared_opp_actions is not None:
                opp_actions = self._prepared_opp_actions
                self._prepared_opp_actions = None
            elif self.opponent_fn == "noop":
                opp_actions = np.zeros(
                    (self.num_envs, self.num_players - 1, V3_MAX_NORMAL_PLANETS, 3),
                    dtype=np.float32,
                )
            elif self._cached_is_v2_opponent:
                opp_actions = self.opponent_fn(self._opp_obs_v2)
            elif self._cached_uses_v2_obs_pool:
                opp_actions = self.opponent_fn(self._opp_obs, self._opp_obs_v2)
            else:
                opp_actions = self.opponent_fn(self._opp_obs)
            if self._cached_uses_rust_rule_pool:
                rust_mask = getattr(self.opponent_fn, "last_rust_rule_mask", None)
                rust_names = self._cached_rust_rule_names
                rust_name = self._cached_rust_rule_name
                rule_name_indices = getattr(self.opponent_fn, "last_rule_name_indices", None)
                if rust_mask is not None and np.asarray(rust_mask, dtype=bool).any():
                    need_v2 = self._cached_needs_v2
                    has_v2_format = rule_name_indices is not None and np.any(np.asarray(rule_name_indices) == -2)
                    if (len(rust_names) > 1 or has_v2_format) and rule_name_indices is not None:
                        result = self.env.step_compile_train_seated_with_multi_rule_opponents(
                            self._pending_actions,
                            opp_actions,
                            np.asarray(rule_name_indices, dtype=np.int32),
                            self._learner_indices,
                            rust_names if rust_names else [],
                            self._reset_learner_indices,
                            need_v2,
                        )
                    elif rust_name is not None:
                        result = self.env.step_compile_train_seated_with_mixed_rule_opponents(
                            self._pending_actions,
                            opp_actions,
                            np.asarray(rust_mask, dtype=bool),
                            self._learner_indices,
                            rust_name,
                            self._reset_learner_indices,
                            need_v2,
                        )
                    else:
                        result = None
                    if result is not None:
                        self._opp_obs = np.asarray(result["opp_obs"], dtype=np.float32)
                        self._opp_obs_v2 = (
                            np.asarray(result["opp_obs_v2"], dtype=np.float32)
                            if need_v2
                            else None
                        )
                        obs = self._learner_obs(result["obs"])
                        rewards = np.asarray(result["reward"], dtype=np.float32)
                        dones = np.asarray(result["done"], dtype=bool)
                        self._finish_step_seats(dones)
                        infos = self._build_infos(obs, rewards, dones, result)
                        self._notify_episode_end(dones)
                        return self._apply_episode_horizons(
            obs, rewards, dones, infos, value_obs=result["obs"]
        )
            if _USE_SPLIT_ACTIONS:
                need_v2 = self._cached_needs_v2
                result = self.env.step_compile_train_seated_split_actions(
                    self._pending_actions,
                    opp_actions,
                    self._learner_indices,
                    self._reset_learner_indices,
                    need_v2,
                )
                self._opp_obs = np.asarray(result["opp_obs"], dtype=np.float32)
                self._opp_obs_v2 = (
                    np.asarray(result["opp_obs_v2"], dtype=np.float32)
                    if need_v2
                    else None
                )
                obs = self._learner_obs(result["obs"])
                rewards = np.asarray(result["reward"], dtype=np.float32)
                dones = np.asarray(result["done"], dtype=bool)
                self._finish_step_seats(dones)
                infos = self._build_infos(obs, rewards, dones, result)
                self._notify_episode_end(dones)
                return self._apply_episode_horizons(
            obs, rewards, dones, infos, value_obs=result["obs"]
        )
            self._update_opponent_seats()
            self._nn_buf.fill(0.0)
            self._nn_buf[self._env_indices, self._learner_indices] = self._pending_actions
            self._nn_buf[self._env_indices[:, None], self._opponent_abs_seats] = opp_actions
        else:
            self._nn_buf.fill(0.0)
            self._nn_buf[self._env_indices, self._learner_indices] = self._pending_actions

        result = self.env.step_compile_train_seated(
            self._nn_buf,
            self._learner_indices,
            self._reset_learner_indices,
            self._cached_needs_v2,
        )
        self._opp_obs = np.asarray(result["opp_obs"], dtype=np.float32)
        self._opp_obs_v2 = (
            np.asarray(result["opp_obs_v2"], dtype=np.float32)
            if self._cached_needs_v2
            else None
        )
        obs = self._learner_obs(result["obs"])
        rewards = np.asarray(result["reward"], dtype=np.float32)
        dones = np.asarray(result["done"], dtype=bool)
        self._finish_step_seats(dones)
        infos = self._build_infos(obs, rewards, dones, result)
        self._notify_episode_end(dones)
        return self._apply_episode_horizons(
            obs, rewards, dones, infos, value_obs=result["obs"]
        )

    def _notify_episode_end(self, dones: np.ndarray) -> None:
        if self.num_players > 1 and hasattr(self.opponent_fn, "on_episode_end"):
            self.opponent_fn.on_episode_end(dones)

    def _build_infos(self, obs: np.ndarray, rewards: np.ndarray, dones: np.ndarray, result: Any):
        dones_bool = np.asarray(dones, dtype=bool)
        any_done = dones_bool.any()
        if self.minimal_infos:
            if not any_done:
                return list(self._empty_infos)
            infos = [{} for _ in range(self.num_envs)]
            try:
                terminal_obs = result["terminal_obs"]
            except KeyError:
                terminal_obs = None
            try:
                is_success = result["is_success"]
            except KeyError:
                is_success = None
            try:
                truncated = result["truncated"]
            except KeyError:
                truncated = None
            terminal_obs = self._learner_obs(terminal_obs) if terminal_obs is not None else obs
            is_success = np.asarray(is_success, dtype=bool) if is_success is not None else np.zeros_like(dones, dtype=bool)
            truncated = np.asarray(truncated, dtype=bool) if truncated is not None else np.zeros_like(dones, dtype=bool)
            try:
                done_indices = np.asarray(result["done_indices"], dtype=np.int64)
                try:
                    ep_metrics_raw = result["episode_metrics"]
                except KeyError:
                    ep_metrics_raw = None
                ep_metrics = np.asarray(ep_metrics_raw, dtype=np.float32) if ep_metrics_raw is not None and len(done_indices) > 0 else None
            except KeyError:
                done_indices = np.flatnonzero(dones_bool)
                try:
                    metrics = result["learner_metrics"]
                except KeyError:
                    metrics = None
                if metrics is not None:
                    ep_result = self.env.process_step_metrics(np.asarray(metrics, dtype=np.uint32), dones_bool)
                    done_indices = np.asarray(ep_result["done_indices"], dtype=np.int64)
                    try:
                        ep_metrics_raw = ep_result["episode_metrics"]
                    except KeyError:
                        ep_metrics_raw = None
                    ep_metrics = np.asarray(ep_metrics_raw, dtype=np.float32) if ep_metrics_raw is not None and len(done_indices) > 0 else None
                else:
                    ep_metrics = None
            for row, i in enumerate(done_indices):
                i = int(i)
                infos[i]["terminal_observation"] = terminal_obs[i].copy()
                infos[i]["is_success"] = bool(is_success[i])
                if bool(truncated[i]):
                    infos[i]["TimeLimit.truncated"] = True
                if ep_metrics is not None:
                    steps = max(int(ep_metrics[row, 0]), 1)
                    infos[i]["invalid_action_rate"] = float(ep_metrics[row, 1]) / steps
                    infos[i]["no_op_rate"] = float(ep_metrics[row, 2]) / steps
                    infos[i]["launches_per_step"] = float(ep_metrics[row, 3]) / steps
                    infos[i]["planet_captures"] = float(ep_metrics[row, 4])
                    infos[i]["planet_losses"] = float(ep_metrics[row, 5])
                else:
                    infos[i]["invalid_action_rate"] = 0.0
                    infos[i]["no_op_rate"] = 0.0
                    infos[i]["launches_per_step"] = 0.0
                    infos[i]["planet_captures"] = 0.0
                    infos[i]["planet_losses"] = 0.0
                infos[i]["curriculum_start"] = bool(self._state_curriculum_loaded_mask[i])
                infos[i]["mode"] = "2p" if self.num_players == 2 else "4p"
                self._state_curriculum_loaded_mask[i] = False
            return infos

        try:
            metrics = result["learner_metrics"]
        except KeyError:
            metrics = None
        infos = [{} for _ in range(self.num_envs)]
        if metrics is not None and any_done:
            metrics_arr = np.asarray(metrics, dtype=np.uint32)
            try:
                done_indices = np.asarray(result["done_indices"], dtype=np.int64)
                try:
                    ep_metrics_raw = result["episode_metrics"]
                except KeyError:
                    ep_metrics_raw = None
                ep_metrics = np.asarray(ep_metrics_raw, dtype=np.float32) if ep_metrics_raw is not None and len(done_indices) > 0 else None
            except KeyError:
                ep_result = self.env.process_step_metrics(metrics_arr, dones_bool)
                done_indices = np.asarray(ep_result["done_indices"], dtype=np.int64)
                try:
                    ep_metrics_raw = ep_result["episode_metrics"]
                except KeyError:
                    ep_metrics_raw = None
                ep_metrics = np.asarray(ep_metrics_raw, dtype=np.float32) if ep_metrics_raw is not None and len(done_indices) > 0 else None
            try:
                terminal_obs_raw = result["terminal_obs"]
            except KeyError:
                terminal_obs_raw = np.zeros_like(obs)
            try:
                truncated_raw = result["truncated"]
            except KeyError:
                truncated_raw = np.zeros_like(dones)
            try:
                is_success_raw = result["is_success"]
            except KeyError:
                is_success_raw = np.zeros_like(dones)
            terminal_obs = self._learner_obs(terminal_obs_raw)
            truncated = np.asarray(truncated_raw, dtype=bool)
            is_success = np.asarray(is_success_raw, dtype=bool)
            for row, i in enumerate(done_indices):
                i = int(i)
                infos[i]["terminal_observation"] = terminal_obs[i].copy()
                infos[i]["is_success"] = bool(is_success[i])
                if bool(truncated[i]):
                    infos[i]["TimeLimit.truncated"] = True
                if ep_metrics is not None:
                    steps = max(int(ep_metrics[row, 0]), 1)
                    infos[i]["invalid_action_rate"] = float(ep_metrics[row, 1]) / steps
                    infos[i]["no_op_rate"] = float(ep_metrics[row, 2]) / steps
                    infos[i]["launches_per_step"] = float(ep_metrics[row, 3]) / steps
                    infos[i]["planet_captures"] = float(ep_metrics[row, 4])
                    infos[i]["planet_losses"] = float(ep_metrics[row, 5])
                infos[i]["curriculum_start"] = bool(self._state_curriculum_loaded_mask[i])
                infos[i]["mode"] = "2p" if self.num_players == 2 else "4p"
                self._state_curriculum_loaded_mask[i] = False
        elif metrics is not None:
            try:
                result["done_indices"]
            except KeyError:
                metrics_arr = np.asarray(metrics, dtype=np.uint32)
                self.env.process_step_metrics(metrics_arr, dones_bool)
        return infos

    def close(self):
        self._pending_actions = None

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self, method_name)(*method_args, **method_kwargs)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


class EntityTransformerExtractorV3(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.0,
        use_reachability_summary: bool = False,
    ):
        super().__init__(observation_space, features_dim=V3_MAX_NORMAL_PLANETS * 2 * d_model + 5 * d_model)
        self.d_model = d_model
        self.use_reachability_summary = bool(use_reachability_summary)
        self.planet_proj = nn.Linear(V3_PLANET_FEATS, d_model)
        if self.use_reachability_summary:
            self.reachability_proj = nn.Linear(4, d_model)
        self.player_proj = nn.Linear(V3_PLAYER_FEATS, d_model)
        self.quadrant_proj = nn.Linear(V3_QUADRANT_FEATS, d_model)
        self.board_proj = nn.Linear(V3_BOARDSPEC_FEATS, d_model)
        self.expansion_proj = nn.Linear(V3_EXPANSION_FEATS, d_model)
        self.globals_proj = nn.Linear(V3_GLOBAL_FEATS, d_model)
        self.side_embed = nn.Embedding(2, d_model)
        self.token_type_embed = nn.Embedding(6, d_model)
        self.owner_relation_embed = nn.Embedding(5, d_model)
        self.player_relation_embed = nn.Embedding(4, d_model)
        self.quadrant_embed = nn.Embedding(4, d_model)
        self.economy_cluster_embed = nn.Embedding(4, d_model)
        self.orbit_cluster_embed = nn.Embedding(4, d_model)
        self.spatial_cluster_embed = nn.Embedding(4, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.cls_bias = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        flat = obs.reshape(b, V3_OBS_DIM)
        o = 0
        mine = flat[:, o:o + _MY].reshape(b, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS); o += _MY
        enemy = flat[:, o:o + _ENEMY].reshape(b, V3_MAX_NORMAL_PLANETS, V3_PLANET_FEATS); o += _ENEMY
        players = flat[:, o:o + _PLAYERS].reshape(b, 4, V3_PLAYER_FEATS); o += _PLAYERS
        quads = flat[:, o:o + _QUADS].reshape(b, 4, V3_QUADRANT_FEATS); o += _QUADS
        board = flat[:, o:o + _BOARD].reshape(b, 1, V3_BOARDSPEC_FEATS); o += _BOARD
        exp = flat[:, o:o + _EXP].reshape(b, V3_MAX_EXPANSION_CANDIDATES, V3_EXPANSION_FEATS); o += _EXP
        glob = flat[:, o:o + V3_GLOBAL_FEATS]; o += V3_GLOBAL_FEATS
        target_mask = flat[:, o:o + V3_TARGET_MASK_BLOCK].reshape(
            b, V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM
        )
        mine_t = self.planet_proj(mine) + self.side_embed.weight[0] + self.token_type_embed.weight[0]
        enemy_t = self.planet_proj(enemy) + self.side_embed.weight[1] + self.token_type_embed.weight[0]
        if self.use_reachability_summary:
            source_active = mine[:, :, 0] > 0
            own_active = mine[:, :, 0] > 0
            enemy_active_for_summary = enemy[:, :, 0] > 0
            valid = target_mask > 0.0
            own_valid = valid[:, :, :V3_MAX_NORMAL_PLANETS] & own_active[:, None, :]
            enemy_valid = valid[:, :, V3_MAX_NORMAL_PLANETS:] & enemy_active_for_summary[:, None, :]
            own_denom = own_active.sum(dim=1, keepdim=True).to(mine.dtype).clamp(min=1.0)
            enemy_denom = enemy_active_for_summary.sum(dim=1, keepdim=True).to(mine.dtype).clamp(min=1.0)
            any_denom = (own_denom + enemy_denom).clamp(min=1.0)
            own_count = own_valid.sum(dim=2).to(mine.dtype)
            enemy_count = enemy_valid.sum(dim=2).to(mine.dtype)
            reach = torch.stack(
                [
                    (own_count + enemy_count > 0).to(mine.dtype),
                    (own_count + enemy_count) / any_denom,
                    own_count / own_denom,
                    enemy_count / enemy_denom,
                ],
                dim=2,
            )
            reach = reach * source_active.unsqueeze(-1).to(reach.dtype)
            mine_t = mine_t + self.reachability_proj(reach)
        owner_m = torch.clamp(((mine[:, :, 44] + 1.0) * 2.0).round().long(), 0, 4)
        owner_e = torch.clamp(((enemy[:, :, 44] + 1.0) * 2.0).round().long(), 0, 4)
        mine_t = mine_t + self.owner_relation_embed(owner_m)
        enemy_t = enemy_t + self.owner_relation_embed(owner_e)
        player_ids = torch.arange(4, device=obs.device)
        player_t = self.player_proj(players) + self.player_relation_embed(player_ids)[None] + self.token_type_embed.weight[1]
        quad_ids = torch.arange(4, device=obs.device)
        quad_t = self.quadrant_proj(quads) + self.quadrant_embed(quad_ids)[None] + self.token_type_embed.weight[2]
        board_ids = torch.clamp(((board[:, 0, 0:3] + 1.0) * 1.5).round().long(), 0, 3)
        board_t = (
            self.board_proj(board)
            + self.economy_cluster_embed(board_ids[:, 0]).unsqueeze(1)
            + self.orbit_cluster_embed(board_ids[:, 1]).unsqueeze(1)
            + self.spatial_cluster_embed(board_ids[:, 2]).unsqueeze(1)
            + self.token_type_embed.weight[3]
        )
        exp_t = self.expansion_proj(exp) + self.token_type_embed.weight[4]
        cls = self.cls_bias + self.globals_proj(glob).unsqueeze(1)
        tokens = torch.cat([cls, mine_t, enemy_t, player_t, quad_t, board_t, exp_t], dim=1)
        planet_active = torch.cat([mine[:, :, 0] <= 0, enemy[:, :, 0] <= 0], dim=1)
        pad = torch.cat(
            [
                torch.zeros((b, 1), dtype=torch.bool, device=obs.device),
                planet_active,
                torch.zeros((b, 4 + 4 + 1), dtype=torch.bool, device=obs.device),
                exp[:, :, 0] <= 0,
            ],
            dim=1,
        )
        enc = self.transformer(tokens, src_key_padding_mask=pad)
        planet_tokens = enc[:, 1:1 + 2 * V3_MAX_NORMAL_PLANETS, :]
        mine_tokens = planet_tokens[:, :V3_MAX_NORMAL_PLANETS, :]
        enemy_tokens = planet_tokens[:, V3_MAX_NORMAL_PLANETS:, :]
        mine_active = mine[:, :, 0] > 0
        enemy_active = enemy[:, :, 0] > 0

        def masked_mean(token_values: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
            mask = active_mask.unsqueeze(-1).to(token_values.dtype)
            return (token_values * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        def masked_max(token_values: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
            any_active = active_mask.any(dim=1, keepdim=True)
            masked = token_values.masked_fill(~active_mask.unsqueeze(-1), -1.0e4)
            pooled = masked.max(dim=1).values
            return torch.where(any_active, pooled, torch.zeros_like(pooled))

        planet_out = planet_tokens.reshape(b, -1)
        cls_out = enc[:, 0, :]
        critic_out = torch.cat(
            [
                cls_out,
                masked_mean(mine_tokens, mine_active),
                masked_mean(enemy_tokens, enemy_active),
                masked_max(mine_tokens, mine_active),
                masked_max(enemy_tokens, enemy_active),
            ],
            dim=1,
        )
        return torch.cat([planet_out, critic_out], dim=1)


class _PerPlanetActionNetV3(nn.Module):
    def __init__(
        self,
        d_model: int,
        use_relation_target_keys: bool = False,
        use_source_conditioned_targets: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_relation_target_keys = bool(use_relation_target_keys)
        self.use_source_conditioned_targets = bool(use_source_conditioned_targets)
        self.launch_net = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, V3_LAUNCH_CHOICES))
        self.ship_pct_net = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, V3_SHIP_BUCKETS))
        if self.use_source_conditioned_targets:
            self.source_query_proj = nn.Linear(d_model, d_model)
            self.source_gate_proj = nn.Linear(d_model, d_model)
            if self.use_relation_target_keys:
                self.own_target_proj = nn.Linear(d_model, d_model)
                self.enemy_target_proj = nn.Linear(d_model, d_model)
            else:
                self.target_proj = nn.Linear(d_model, d_model)
        else:
            self.q_proj = nn.Linear(d_model, d_model)
        if self.use_relation_target_keys and not self.use_source_conditioned_targets:
            self.own_k_proj = nn.Linear(d_model, d_model)
            self.enemy_k_proj = nn.Linear(d_model, d_model)
        elif not self.use_source_conditioned_targets:
            self.k_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.reshape(x.shape[0], 2 * V3_MAX_NORMAL_PLANETS, self.d_model)
        mine = tokens[:, :V3_MAX_NORMAL_PLANETS]
        launch = self.launch_net(mine)
        ship = self.ship_pct_net(mine)
        if self.use_source_conditioned_targets:
            if self.use_relation_target_keys:
                target_repr = torch.cat(
                    [
                        self.own_target_proj(tokens[:, :V3_MAX_NORMAL_PLANETS]),
                        self.enemy_target_proj(tokens[:, V3_MAX_NORMAL_PLANETS:]),
                    ],
                    dim=1,
                )
            else:
                target_repr = self.target_proj(tokens)
            source_query = self.source_query_proj(mine) * torch.sigmoid(self.source_gate_proj(mine))
            target = torch.matmul(source_query, target_repr.transpose(1, 2)) / (self.d_model ** 0.5)
        elif self.use_relation_target_keys:
            target_keys = torch.cat(
                [
                    self.own_k_proj(tokens[:, :V3_MAX_NORMAL_PLANETS]),
                    self.enemy_k_proj(tokens[:, V3_MAX_NORMAL_PLANETS:]),
                ],
                dim=1,
            )
        else:
            target_keys = self.k_proj(tokens)
        if not self.use_source_conditioned_targets:
            target = torch.matmul(self.q_proj(mine), target_keys.transpose(1, 2)) / (self.d_model ** 0.5)
        return torch.cat([launch, target, ship], dim=-1).reshape(x.shape[0], -1)


class _PerPlanetActionNetV3_1(nn.Module):
    def __init__(
        self,
        d_model: int,
        use_relation_target_keys: bool = False,
        use_source_conditioned_targets: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_relation_target_keys = bool(use_relation_target_keys)
        self.use_source_conditioned_targets = bool(use_source_conditioned_targets)
        self.launch_net = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, V3_1_LAUNCH_CHOICES))
        if self.use_source_conditioned_targets:
            self.source_query_proj = nn.Linear(d_model, d_model)
            self.source_gate_proj = nn.Linear(d_model, d_model)
            if self.use_relation_target_keys:
                self.own_target_proj = nn.Linear(d_model, d_model)
                self.enemy_target_proj = nn.Linear(d_model, d_model)
            else:
                self.target_proj = nn.Linear(d_model, d_model)
        else:
            self.q_proj = nn.Linear(d_model, d_model)
        if self.use_relation_target_keys and not self.use_source_conditioned_targets:
            self.own_k_proj = nn.Linear(d_model, d_model)
            self.enemy_k_proj = nn.Linear(d_model, d_model)
        elif not self.use_source_conditioned_targets:
            self.k_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.reshape(x.shape[0], 2 * V3_MAX_NORMAL_PLANETS, self.d_model)
        mine = tokens[:, :V3_MAX_NORMAL_PLANETS]
        launch = self.launch_net(mine)
        if self.use_source_conditioned_targets:
            if self.use_relation_target_keys:
                target_repr = torch.cat(
                    [
                        self.own_target_proj(tokens[:, :V3_MAX_NORMAL_PLANETS]),
                        self.enemy_target_proj(tokens[:, V3_MAX_NORMAL_PLANETS:]),
                    ],
                    dim=1,
                )
            else:
                target_repr = self.target_proj(tokens)
            source_query = self.source_query_proj(mine) * torch.sigmoid(self.source_gate_proj(mine))
            target = torch.matmul(source_query, target_repr.transpose(1, 2)) / (self.d_model ** 0.5)
        elif self.use_relation_target_keys:
            target_keys = torch.cat(
                [
                    self.own_k_proj(tokens[:, :V3_MAX_NORMAL_PLANETS]),
                    self.enemy_k_proj(tokens[:, V3_MAX_NORMAL_PLANETS:]),
                ],
                dim=1,
            )
        else:
            target_keys = self.k_proj(tokens)
        if not self.use_source_conditioned_targets:
            target = torch.matmul(self.q_proj(mine), target_keys.transpose(1, 2)) / (self.d_model ** 0.5)
        return torch.cat([launch, target], dim=-1).reshape(x.shape[0], -1)


class _PerPlanetActionNetV4_0(_PerPlanetActionNetV3_1):
    def __init__(
        self,
        d_model: int,
        use_relation_target_keys: bool = False,
        use_source_conditioned_targets: bool = False,
        edge_hidden_dim: int | None = None,
    ):
        super().__init__(
            d_model,
            use_relation_target_keys=use_relation_target_keys,
            use_source_conditioned_targets=use_source_conditioned_targets,
        )
        hidden = int(edge_hidden_dim or max(32, d_model // 2))
        self.edge_net = nn.Sequential(
            nn.Linear(V4_0_EDGE_FEATS, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.edge_logit_scale = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.edge_net[-1].weight)
        nn.init.zeros_(self.edge_net[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = super().forward(x).reshape(
            x.shape[0],
            V3_MAX_NORMAL_PLANETS,
            V3_1_ACTION_LOGITS_PER_PLANET,
        )
        if edge_features is None:
            return logits.reshape(x.shape[0], -1)
        edge_bias = self.edge_net(edge_features).squeeze(-1)
        logits = logits.clone()
        logits[:, :, V3_1_LAUNCH_CHOICES:] = (
            logits[:, :, V3_1_LAUNCH_CHOICES:] + self.edge_logit_scale * edge_bias
        )
        return logits.reshape(x.shape[0], -1)


class _EntityMlpExtractorV3(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.latent_dim_pi = 2 * V3_MAX_NORMAL_PLANETS * d_model
        self.latent_dim_vf = 5 * d_model

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, :self.latent_dim_pi]

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, self.latent_dim_pi:]


class OrbitWarsTransformerPolicyV3(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Box,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.0,
        use_reachability_summary: bool = False,
        use_relation_target_keys: bool = False,
        use_source_conditioned_targets: bool = False,
        log_std_init: float = 0.0,
        log_std_min: float = -4.0,
        log_std_max: float = 0.0,
        **kwargs,
    ):
        self.d_model = d_model
        self.use_relation_target_keys = bool(use_relation_target_keys)
        self.use_source_conditioned_targets = bool(use_source_conditioned_targets)
        self.clip_action_net_separately = True
        self.clip_actor_features_with_action_net = True
        _ = (log_std_init, log_std_min, log_std_max)
        kwargs["features_extractor_class"] = EntityTransformerExtractorV3
        kwargs["features_extractor_kwargs"] = dict(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            use_reachability_summary=use_reachability_summary,
        )
        kwargs["net_arch"] = []
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = _EntityMlpExtractorV3(self.d_model)

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = _PerPlanetActionNetV3(
            self.d_model,
            use_relation_target_keys=self.use_relation_target_keys,
            use_source_conditioned_targets=self.use_source_conditioned_targets,
        )
        critic_dim = self.mlp_extractor.latent_dim_vf
        self.value_net = nn.Sequential(
            nn.Linear(critic_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.action_dist = OrbitWarsActionDistributionV3()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor, obs: Optional[torch.Tensor] = None):
        logits = self.action_net(latent_pi).float()
        if obs is not None:
            logits = apply_action_masks_torch_v3(logits, obs)
        _ensure_finite_tensor("action logits after masking", logits)
        return self.action_dist.proba_distribution(action_logits=logits)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)
            distribution = self._get_action_dist_from_latent(latent_pi, obs=obs)
            log_prob = distribution.log_prob(actions)
            values = self.value_net(latent_vf)
            entropy = distribution.entropy()
            _ensure_finite_tensor("value estimate", values)
            _ensure_finite_tensor("action log probability", log_prob)
            _ensure_finite_tensor("policy entropy", entropy)
        self._last_n_active_planets = distribution._n_active_planets.detach()
        return values.float(), log_prob.float(), entropy.float()

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)
            values = self.value_net(latent_vf)
            distribution = self._get_action_dist_from_latent(latent_pi, obs=obs)
            actions = distribution.get_actions(deterministic=deterministic)
            log_prob = distribution.log_prob(actions)
            _ensure_finite_tensor("value estimate", values)
            _ensure_finite_tensor("sampled action log probability", log_prob)
        return actions.float(), values.float(), log_prob.float()

    def predict_values(self, obs: torch.Tensor):
        with _maybe_autocast(self.device):
            values = super().predict_values(obs)
        return values.float()

    def get_distribution(self, obs: torch.Tensor):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, _ = self.mlp_extractor(features)
            return self._get_action_dist_from_latent(latent_pi, obs=obs)


class OrbitWarsTransformerPolicyV3_1(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Box,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.0,
        use_reachability_summary: bool = False,
        use_relation_target_keys: bool = False,
        use_source_conditioned_targets: bool = False,
        log_std_init: float = 0.0,
        log_std_min: float = -4.0,
        log_std_max: float = 0.0,
        **kwargs,
    ):
        self.d_model = d_model
        self.use_relation_target_keys = bool(use_relation_target_keys)
        self.use_source_conditioned_targets = bool(use_source_conditioned_targets)
        self.clip_action_net_separately = True
        self.clip_actor_features_with_action_net = True
        _ = (log_std_init, log_std_min, log_std_max)
        kwargs["features_extractor_class"] = EntityTransformerExtractorV3
        kwargs["features_extractor_kwargs"] = dict(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            use_reachability_summary=use_reachability_summary,
        )
        kwargs["net_arch"] = []
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = _EntityMlpExtractorV3(self.d_model)

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = _PerPlanetActionNetV3_1(
            self.d_model,
            use_relation_target_keys=self.use_relation_target_keys,
            use_source_conditioned_targets=self.use_source_conditioned_targets,
        )
        critic_dim = self.mlp_extractor.latent_dim_vf
        self.value_net = nn.Sequential(
            nn.Linear(critic_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.action_dist = OrbitWarsActionDistributionV3_1()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor, obs: Optional[torch.Tensor] = None):
        logits = self.action_net(latent_pi).float()
        if obs is not None:
            logits = apply_action_masks_torch_v3_1(logits, obs)
        _ensure_finite_tensor("action logits after masking", logits)
        return self.action_dist.proba_distribution(action_logits=logits)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)
            distribution = self._get_action_dist_from_latent(latent_pi, obs=obs)
            log_prob = distribution.log_prob(actions)
            values = self.value_net(latent_vf)
            entropy = distribution.entropy()
            _ensure_finite_tensor("value estimate", values)
            _ensure_finite_tensor("action log probability", log_prob)
            _ensure_finite_tensor("policy entropy", entropy)
        self._last_n_active_planets = distribution._n_active_planets.detach()
        return values.float(), log_prob.float(), entropy.float()

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)
            values = self.value_net(latent_vf)
            distribution = self._get_action_dist_from_latent(latent_pi, obs=obs)
            actions = distribution.get_actions(deterministic=deterministic)
            log_prob = distribution.log_prob(actions)
            _ensure_finite_tensor("value estimate", values)
            _ensure_finite_tensor("sampled action log probability", log_prob)
        return actions.float(), values.float(), log_prob.float()

    def predict_values(self, obs: torch.Tensor):
        with _maybe_autocast(self.device):
            values = super().predict_values(obs)
        return values.float()

    def get_distribution(self, obs: torch.Tensor):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, _ = self.mlp_extractor(features)
            return self._get_action_dist_from_latent(latent_pi, obs=obs)


class OrbitWarsTransformerPolicyV4_0(OrbitWarsTransformerPolicyV3_1):
    """V3.1 action space with explicit source-target edge features.

    V4.0 keeps the V3.1 observation/action contract and transformer trunk. The
    policy-head difference is that target logits receive an additive MLP bias
    computed from each source-target pair's normalized geometry, ownership,
    production/ship, route, and target-mask features.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        edge_hidden_dim: int | None = None,
        **kwargs,
    ):
        self.edge_hidden_dim = edge_hidden_dim
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = _PerPlanetActionNetV4_0(
            self.d_model,
            use_relation_target_keys=self.use_relation_target_keys,
            use_source_conditioned_targets=self.use_source_conditioned_targets,
            edge_hidden_dim=self.edge_hidden_dim,
        )
        critic_dim = self.mlp_extractor.latent_dim_vf
        self.value_net = nn.Sequential(
            nn.Linear(critic_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.action_dist = OrbitWarsActionDistributionV3_1()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor, obs: Optional[torch.Tensor] = None):
        edge_features = _source_target_edge_features_v4_0(obs) if obs is not None else None
        logits = self.action_net(latent_pi, edge_features=edge_features).float()
        if obs is not None:
            logits = apply_action_masks_torch_v3_1(logits, obs)
        _ensure_finite_tensor("action logits after masking", logits)
        return self.action_dist.proba_distribution(action_logits=logits)


class OrbitWarsTransformerPolicyV3_2(OrbitWarsTransformerPolicyV3_1):
    """V3.1-compatible actor-critic policy with an auxiliary win-value head.

    The PPO actor and critic paths are intentionally identical to V3.1. The
    extra head predicts an eventual win logit from the pooled critic features,
    so V3.2 checkpoints can be initialized from V3.1 with only
    ``win_value_net.*`` missing.
    """

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = _PerPlanetActionNetV3_1(
            self.d_model,
            use_relation_target_keys=self.use_relation_target_keys,
            use_source_conditioned_targets=self.use_source_conditioned_targets,
        )
        critic_dim = self.mlp_extractor.latent_dim_vf
        self.value_net = nn.Sequential(
            nn.Linear(critic_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.win_value_net = nn.Sequential(
            nn.Linear(critic_dim, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.action_dist = OrbitWarsActionDistributionV3_1()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def predict_win_logits(self, obs: torch.Tensor) -> torch.Tensor:
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            _, latent_vf = self.mlp_extractor(features)
            logits = self.win_value_net(latent_vf)
            _ensure_finite_tensor("win value logit", logits)
        return logits.float()

    def predict_win_proba(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.predict_win_logits(obs)).float()


class SB3OpponentV3:
    def __init__(self, model_path: str, device: str = "cuda", deterministic: bool = False):
        self.model_path = model_path
        self.device = device
        self.deterministic = deterministic
        self._model = None

    def _lazy_load(self):
        if self._model is not None:
            return
        custom_objects = _load_custom_objects(OrbitWarsTransformerPolicyV3)
        try:
            self._model = PPO.load(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
        except (RuntimeError, ValueError):
            from sb4.common.save_util import load_from_zip_file

            data, params, _ = load_from_zip_file(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
            if data is None or params is None or "policy" not in params:
                raise
            if "policy_kwargs" in data:
                data["policy_kwargs"].pop("device", None)
            self._model = PPO(
                policy=data["policy_class"],
                env=None,
                device=self.device,
                _init_setup_model=False,
            )
            self._model.__dict__.update(data)
            self._model._setup_model()
            self._model.policy.load_state_dict(params["policy"], strict=False)
        self._model.policy.eval()

    def predict_tensor(self, obs: np.ndarray) -> torch.Tensor:
        self._lazy_load()
        batch, num_opps, width = obs.shape
        flat = obs.reshape(batch * num_opps, width)
        with torch.inference_mode():
            t = torch.from_numpy(flat)
            if self.device != "cpu":
                t = t.to(self.device, non_blocking=True)
            dist = self._model.policy.get_distribution(t)
            actions = dist.mode() if self.deterministic else dist.sample()
        return actions.detach().reshape(batch * num_opps, V3_MAX_NORMAL_PLANETS, 3)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        actions = self.predict_tensor(obs)
        return actions.cpu().numpy().reshape(
            obs.shape[0], obs.shape[1], V3_MAX_NORMAL_PLANETS, 3
        ).astype(np.float32, copy=False)


def _maybe_load_bare_policy_state(model_path: str):
    """Return a bare ``policy.state_dict()`` if ``model_path`` is a raw
    ``torch.save`` of policy weights (e.g. a behavior-cloning checkpoint from
    ``train_bc_v31.py``), otherwise ``None``.

    SB3 model zips are not loadable by ``torch.load`` (their top-level archive is
    not a torch pickle), so they fall through to the regular zip-loading path.
    """
    try:
        obj = torch.load(model_path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
        return obj
    return None


def _read_checkpoint_meta(model_path: str) -> dict[str, Any]:
    meta_path = Path(str(model_path) + ".meta.json")
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def _build_v3_1_policy_from_state(
    state,
    model_path: str,
    device: str,
    policy_class: type = OrbitWarsTransformerPolicyV3_1,
):
    """Construct a V3.1-shaped policy from a bare state_dict + sidecar ``policy_kwargs``.

    Mirrors the warm-start path in ``train_v3_off_1.py --bc-init``: the BC
    checkpoint maps onto a freshly built V3.1-compatible policy.
    """
    meta = _read_checkpoint_meta(model_path)
    policy_kwargs = dict(meta.get("policy_kwargs") or {})
    policy_kwargs.pop("device", None)
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
    act_space = spaces.MultiDiscrete(
        [V3_1_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM] * V3_MAX_NORMAL_PLANETS
    )
    policy = policy_class(
        obs_space, act_space, lambda _step: 0.0, **policy_kwargs
    )
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if missing:
        print(f"  [bc-load] missing keys: {len(missing)} (e.g. {missing[:3]})")
    if unexpected:
        print(f"  [bc-load] unexpected keys: {len(unexpected)} (e.g. {unexpected[:3]})")
    policy.to(device)
    policy.eval()
    return SimpleNamespace(policy=policy)


class SB3OpponentV3_1:
    def __init__(self, model_path: str, device: str = "cuda", deterministic: bool = False):
        self.model_path = model_path
        self.device = device
        self.deterministic = deterministic
        self._model = None

    def _lazy_load(self):
        if self._model is not None:
            return
        bare_state = _maybe_load_bare_policy_state(self.model_path)
        if bare_state is not None:
            self._model = _build_v3_1_policy_from_state(
                bare_state, self.model_path, self.device
            )
            return
        custom_objects = _load_custom_objects(OrbitWarsTransformerPolicyV3_1)
        try:
            self._model = PPO.load(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
        except (RuntimeError, ValueError):
            from sb4.common.save_util import load_from_zip_file

            data, params, _ = load_from_zip_file(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
            if data is None or params is None or "policy" not in params:
                raise
            if "policy_kwargs" in data:
                data["policy_kwargs"].pop("device", None)
            self._model = PPO(
                policy=data["policy_class"],
                env=None,
                device=self.device,
                _init_setup_model=False,
            )
            self._model.__dict__.update(data)
            self._model._setup_model()
            self._model.policy.load_state_dict(params["policy"], strict=False)
        self._model.policy.eval()

    def predict_tensor(self, obs: np.ndarray) -> torch.Tensor:
        self._lazy_load()
        batch, num_opps, width = obs.shape
        flat = obs.reshape(batch * num_opps, width)
        with torch.inference_mode():
            t = torch.from_numpy(flat)
            if self.device != "cpu":
                t = t.to(self.device, non_blocking=True)
            dist = self._model.policy.get_distribution(t)
            actions = dist.mode() if self.deterministic else dist.sample()
        return v3_1_actions_to_v3_torch(actions.detach())

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        actions = self.predict_tensor(obs)
        return actions.cpu().numpy().reshape(
            obs.shape[0], obs.shape[1], V3_MAX_NORMAL_PLANETS, 3
        ).astype(np.float32, copy=False)


class _V3_1OpponentLogits(nn.Module):
    def __init__(self, policy: OrbitWarsTransformerPolicyV3_1):
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        with _maybe_autocast(obs.device):
            features = self.policy.extract_features(obs)
            latent_pi, _ = self.policy.mlp_extractor(features)
            if isinstance(self.policy.action_net, _PerPlanetActionNetV4_0):
                edge_features = _source_target_edge_features_v4_0(obs)
                logits = self.policy.action_net(latent_pi, edge_features=edge_features).float()
            else:
                logits = self.policy.action_net(latent_pi).float()
            return apply_action_masks_torch_v3_1(logits, obs)


class BatchedSB3OpponentV3_1:
    def __init__(self, opponents: list[SB3OpponentV3_1]):
        if len(opponents) < 2:
            raise ValueError("BatchedSB3OpponentV3_1 requires at least two opponents")
        for opponent in opponents:
            opponent._lazy_load()
        policies = [opponent._model.policy for opponent in opponents]
        if not all(isinstance(policy, OrbitWarsTransformerPolicyV3_1) for policy in policies):
            raise TypeError("All batched opponents must use a V3.1-compatible policy")
        signatures = [
            tuple((name, tuple(value.shape), value.dtype) for name, value in policy.state_dict().items())
            for policy in policies
        ]
        if any(signature != signatures[0] for signature in signatures[1:]):
            raise ValueError("Batched opponents must have identical policy state structure")
        devices = {str(opponent.device) for opponent in opponents}
        deterministic = {bool(opponent.deterministic) for opponent in opponents}
        if len(devices) != 1 or len(deterministic) != 1:
            raise ValueError("Batched opponents must share device and deterministic mode")

        modules = [_V3_1OpponentLogits(policy) for policy in policies]
        self.params, self.buffers = stack_module_state(modules)
        self.base = copy.deepcopy(modules[0]).to("meta")
        self.device = torch.device(opponents[0].device)
        self.deterministic = opponents[0].deterministic
        self._batched_forward = vmap(
            self._call_one,
            in_dims=(0, 0, 0),
            randomness="different",
        )

    def _call_one(self, params, buffers, obs: torch.Tensor) -> torch.Tensor:
        return functional_call(self.base, (params, buffers), (obs,))

    def predict_tensor_many(self, observations: list[np.ndarray]) -> list[torch.Tensor]:
        counts = [int(obs.shape[0] * obs.shape[1]) for obs in observations]
        max_count = max(counts)
        width = observations[0].shape[-1]
        padded = np.zeros((len(observations), max_count, width), dtype=np.float32)
        for idx, obs in enumerate(observations):
            padded[idx, : counts[idx]] = obs.reshape(counts[idx], width)

        with torch.inference_mode():
            obs_tensor = torch.from_numpy(padded).to(self.device, non_blocking=True)
            logits = self._batched_forward(self.params, self.buffers, obs_tensor)
            _ensure_finite_tensor("batched opponent action logits", logits)
            logits = logits.reshape(
                len(observations),
                max_count,
                V3_MAX_NORMAL_PLANETS,
                V3_1_ACTION_LOGITS_PER_PLANET,
            )
            launch_logits = logits[:, :, :, :V3_1_LAUNCH_CHOICES]
            target_logits = logits[:, :, :, V3_1_LAUNCH_CHOICES:]
            if self.deterministic:
                launch = launch_logits.argmax(dim=-1)
                target = target_logits.argmax(dim=-1)
            else:
                launch = torch.distributions.Categorical(logits=launch_logits).sample()
                target = torch.distributions.Categorical(logits=target_logits).sample()
            actions = torch.stack((launch, target), dim=-1).reshape(
                len(observations),
                max_count,
                V3_1_ACTION_DIM,
            )
            actions_v3 = v3_1_actions_to_v3_torch(actions).reshape(
                len(observations),
                max_count,
                V3_MAX_NORMAL_PLANETS,
                3,
            )
        return [actions_v3[idx, :count] for idx, count in enumerate(counts)]


class SB3OpponentV3_2(SB3OpponentV3_1):
    def _lazy_load(self):
        if self._model is not None:
            return
        custom_objects = _load_custom_objects(OrbitWarsTransformerPolicyV3_2)
        try:
            self._model = PPO.load(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
        except (RuntimeError, ValueError):
            from sb4.common.save_util import load_from_zip_file

            data, params, _ = load_from_zip_file(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
            if data is None or params is None or "policy" not in params:
                raise
            if "policy_kwargs" in data:
                data["policy_kwargs"].pop("device", None)
            self._model = PPO(
                policy=data["policy_class"],
                env=None,
                device=self.device,
                _init_setup_model=False,
            )
            self._model.__dict__.update(data)
            self._model._setup_model()
            self._model.policy.load_state_dict(params["policy"], strict=False)
        self._model.policy.eval()


class SB3OpponentV4_0(SB3OpponentV3_1):
    def _lazy_load(self):
        if self._model is not None:
            return
        bare_state = _maybe_load_bare_policy_state(self.model_path)
        if bare_state is not None:
            self._model = _build_v3_1_policy_from_state(
                bare_state,
                self.model_path,
                self.device,
                policy_class=OrbitWarsTransformerPolicyV4_0,
            )
            return
        custom_objects = _load_custom_objects(OrbitWarsTransformerPolicyV4_0)
        try:
            self._model = PPO.load(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
        except (RuntimeError, ValueError):
            from sb4.common.save_util import load_from_zip_file

            data, params, _ = load_from_zip_file(
                self.model_path,
                device=self.device,
                custom_objects=custom_objects,
            )
            if data is None or params is None or "policy" not in params:
                raise
            if "policy_kwargs" in data:
                data["policy_kwargs"].pop("device", None)
            self._model = PPO(
                policy=data["policy_class"],
                env=None,
                device=self.device,
                _init_setup_model=False,
            )
            self._model.__dict__.update(data)
            self._model._setup_model()
            self._model.policy.load_state_dict(params["policy"], strict=False)
        self._model.policy.eval()


class V2AsV3Opponent:
    def __init__(
        self,
        model_path_or_callable: Any,
        *,
        device: str = "cuda",
        use_autocast: bool = False,
    ):
        self.model_path_or_callable = model_path_or_callable
        # device/use_autocast are keyword-only with defaults so all existing
        # positional construction sites keep working unchanged.
        self.device = device
        self.use_autocast = use_autocast
        self._model = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        # Match SB3OpponentV3_1: load on an explicit device (SB3 falls back to
        # CPU automatically if CUDA is unavailable) and put the policy in eval.
        self._model = PPO.load(
            str(self.model_path_or_callable),
            device=self.device,
            custom_objects=_load_custom_objects(OrbitWarsTransformerPolicyV2),
        )
        self._model.policy.eval()

    def _predict_v2(self, flat_obs: np.ndarray) -> np.ndarray:
        # Lean inference path mirroring SB3OpponentV3_1: skip the heavyweight
        # model.predict() wrapper and call the policy distribution directly under
        # inference_mode. deterministic=True maps to dist.mode(). With
        # use_autocast=False this is numerically identical to the old fp32 path.
        self._lazy_load()
        model_device = next(self._model.policy.parameters()).device
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(flat_obs, dtype=np.float32))
            if model_device.type != "cpu":
                t = t.to(model_device, non_blocking=True)
            if self.use_autocast:
                with _maybe_autocast(model_device):
                    actions = self._model.policy.get_distribution(t).mode()
            else:
                actions = self._model.policy.get_distribution(t).mode()
        return actions.detach().cpu().numpy()

    def predict_v2_raw(self, obs_v2: np.ndarray) -> np.ndarray:
        if callable(self.model_path_or_callable):
            return np.asarray(self.model_path_or_callable(obs_v2), dtype=np.float32).reshape(obs_v2.shape[0], obs_v2.shape[1], V3_MAX_NORMAL_PLANETS, 3)
        flat = obs_v2.reshape(-1, V2_OBS_DIM)
        v2 = np.asarray(self._predict_v2(flat), dtype=np.float32).reshape(-1, V3_MAX_NORMAL_PLANETS, 3)
        return v2.reshape(obs_v2.shape[0], obs_v2.shape[1], V3_MAX_NORMAL_PLANETS, 3)

    def __call__(self, obs_v2: np.ndarray) -> np.ndarray:
        if callable(self.model_path_or_callable):
            v2 = np.asarray(self.model_path_or_callable(obs_v2), dtype=np.float32).reshape(-1, V2_MAX_PLANETS, 3)
        else:
            flat = obs_v2.reshape(-1, V2_OBS_DIM)
            v2 = np.asarray(self._predict_v2(flat), dtype=np.float32).reshape(-1, V2_MAX_PLANETS, 3)
        v3 = np.zeros((v2.shape[0], V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        v3[:, :, 0] = np.where(v2[:, :, 0] >= 0.5, 2.0, 0.0)
        v3[:, :, 1] = v2[:, :, 1]
        v3[:, :, 2] = np.clip(v2[:, :, 2] + 1.0, 1.0, 4.0)
        return v3.reshape(obs_v2.shape[0], obs_v2.shape[1], V3_MAX_NORMAL_PLANETS, 3)


class V3AsV2Opponent:
    def __init__(self, opponent: Any):
        self.opponent = opponent

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        v3_actions = np.asarray(self.opponent(obs), dtype=np.float32)
        v2 = np.zeros_like(v3_actions)
        launch = v3_actions[..., 0]
        bucket = np.clip(v3_actions[..., 2], 0, V3_SHIP_BUCKETS - 1).astype(np.int64)
        source_bucket = np.clip(bucket - 1, 0, 3)
        target_bucket = np.take(np.array([1, 2, 2, 3, 3], dtype=np.float32), bucket)
        v2[..., 0] = launch > 0
        v2[..., 1] = v3_actions[..., 1]
        v2[..., 2] = np.where(launch == 1, target_bucket, source_bucket)
        return v2


@dataclass
class RustRuleOpponent:
    name: str

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        raise RuntimeError("RustRuleOpponent must be passed directly to RustOrbitWarsVecEnvV3.")


OrbitWarsTransformerPolicy = OrbitWarsTransformerPolicyV3
RustOrbitWarsVecEnv = RustOrbitWarsVecEnvV3
