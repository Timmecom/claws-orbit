"""
python_version/orbit_env.py

Thin SB3/sb4 VecEnv bridge over the Rust `orbit_wars_rs` engine.

Important: this module is a training/inference bridge, not a drop-in copy of
Kaggle's structured observation contract. The Rust engine exposes a packed
float tensor for speed; Kaggle submissions and rule-script evaluation must go
through `test_agents_v1.kaggle_script_adapter._build_kaggle_obs` or the
generated `submissions/main.py` builder when they need the canonical dict
schema.

The hot path is a single call into Rust:

    result = env.step_compile(nn_actions, learner_idx)
    # result = { "obs", "opp_obs", "reward", "done" }

Rust does compile + step + per-seat normalized obs + ship/prod delta reward
Rayon-parallel and GIL-released. The only Python work per step is:
  1. Run the opponent policy on `opp_obs` (one batched forward pass).
  2. Stack learner + opponent actions into one `(B, num_agents, MAX_PLANETS, 3)`
     float32 buffer.
  3. Hand off to Rust.

There is NO per-env Python loop, no `_normalize_view`, no
`_compile_actions`, no `_extract_ships_prod` in the hot path any more.

Conventions
-----------
- Feature/entity constants mirror Rust: `MAX_PLANETS=44`, `PLANET_FEATS=33`,
  `GLOBAL_FEATS=25`, `TARGET_INDEX_DIM = 2 * MAX_PLANETS = 88`.
- Observation layout is `[my_planet_block | enemy_planet_block | globals]`,
  each planet block packed in ascending `planet.id` order, all values in
  `[-1, +1]`. Pad slots emit `active = -1`. Per-fleet block was removed —
  inbound friendly/enemy counts and local fleet density are baked into the
  per-planet features (idx 22..25).
- Action space is `MultiDiscrete([2, TARGET_INDEX_DIM, 4] * MAX_PLANETS)`:
    `[:, 0]` launch choice (`0=no-op`, `1=launch`)
    `[:, 1]` target planet index `0..TARGET_INDEX_DIM-1`. The first
             `n_mine` slots index into the my-planet block (mirroring obs
             packing), the rest into the enemy-planet block.
    `[:, 2]` discrete ship bucket (`25%, 50%, 75%, 100%`)
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any, Callable, Optional

import numpy as np


def _missing_dependency(name: str):
    raise ModuleNotFoundError(
        f"Optional dependency '{name}' is required for this training/inference path."
    )


try:
    import torch
    import torch.nn as nn
    from torch.amp import autocast
except ModuleNotFoundError:  # pragma: no cover - exercised via import fallback
    torch = None

    class _NNStub:
        class Module:
            pass

        @staticmethod
        def Parameter(*args, **kwargs):
            _missing_dependency("torch")

    nn = _NNStub()

    def autocast(*args, **kwargs):
        return nullcontext()


try:
    from gymnasium import spaces
except ModuleNotFoundError:  # pragma: no cover - exercised via import fallback
    class _SpacesStub:
        def __getattr__(self, _name):
            _missing_dependency("gymnasium")

    spaces = _SpacesStub()


try:
    from sb4.common.distributions import Distribution
    from sb4.common.policies import ActorCriticPolicy
    from sb4.common.torch_layers import BaseFeaturesExtractor
    from sb4.common.type_aliases import Schedule
    from sb4.common.vec_env import VecEnv
except ModuleNotFoundError:  # pragma: no cover - exercised via import fallback
    class Distribution:
        pass

    class ActorCriticPolicy:
        pass

    class BaseFeaturesExtractor:
        pass

    Schedule = Any

    class VecEnv:
        pass


def _torch_inference_mode():
    if torch is None:
        def decorator(fn):
            return fn
        return decorator
    return torch.inference_mode()

import orbit_wars_rs

# ---------------------------------------------------------------------------
# Constants (mirror Rust build)
# ---------------------------------------------------------------------------
MAX_PLANETS: int = orbit_wars_rs.MAX_PLANETS          # 44
MAX_ACTIONS: int = orbit_wars_rs.MAX_ACTIONS          # == MAX_PLANETS
OBS_DIM: int = orbit_wars_rs.OBS_DIM                  # 2929
ACTION_DIM: int = orbit_wars_rs.ACTION_DIM
LAUNCH_CHOICES: int = 2
SHIP_BUCKETS: int = 4
ACTION_CHANNELS: int = 3

PLANET_FEATS: int = orbit_wars_rs.PLANET_FEATS        # 33
GLOBAL_FEATS: int = orbit_wars_rs.GLOBAL_FEATS        # 25
TARGET_INDEX_DIM: int = orbit_wars_rs.TARGET_INDEX_DIM  # 88 = 2 * MAX_PLANETS
MY_PLANET_BLOCK: int = orbit_wars_rs.MY_PLANET_BLOCK    # 1452
ENEMY_PLANET_BLOCK: int = orbit_wars_rs.ENEMY_PLANET_BLOCK  # 1452

OBS_FEATURES: int = PLANET_FEATS

ACTION_LOGITS_PER_PLANET: int = LAUNCH_CHOICES + TARGET_INDEX_DIM + SHIP_BUCKETS
MASK_FILL_VALUE: float = -1e9

BOARD_SIZE: float = orbit_wars_rs.BOARD_SIZE
CENTER: float = orbit_wars_rs.CENTER

# Reward scaling kept around for legacy callers; the live reward signal coming
# out of step_compile is already terminal + potential-shaped + clipped to
# `REWARD_CLIP` (Rust side), so no additional scaling is applied.
REWARD_CLIP: float = float(orbit_wars_rs.REWARD_CLIP)

# Convenience block widths (mirror Rust slicing).
_MY_BLOCK = MY_PLANET_BLOCK            # MAX_PLANETS * PLANET_FEATS
_EN_BLOCK = ENEMY_PLANET_BLOCK         # MAX_PLANETS * PLANET_FEATS
_PLANET_BLOCK_END = _MY_BLOCK + _EN_BLOCK
# Legacy alias: many opponents below originally read a single planet block
# starting at obs offset 0. The new layout exposes mine and enemy planets
# separately, so anything that wants "all planets" should use _ALL_PLANET_SLOTS
# (= 2 * MAX_PLANETS) via the `_all_planets_*` helpers below.
_P_BLOCK = _MY_BLOCK                   # legacy alias for the my-planet slice
_ALL_PLANET_SLOTS = 2 * MAX_PLANETS    # 88


def _maybe_autocast(device: torch.device):
    if torch is None:
        return nullcontext()
    if str(device.type) == "cuda":
        return autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


# ---------------------------------------------------------------------------
# Observation slicing helpers
# ---------------------------------------------------------------------------
# Layout (per env): [my_block | enemy_block | globals]
# - my_block:    MAX_PLANETS slots × PLANET_FEATS, packed by planet.id ascending
#                across planets I own. Pad slots emit -1 in feature 0 (active).
# - enemy_block: same shape, packed by planet.id ascending across enemy + neutral
#                planets (anything I don't own).
# - globals:     GLOBAL_FEATS scalars, all in [-1, 1].
#
# Target logit `k` indexes the concatenation `[my_block; enemy_block]`, so
# k < n_mine → mine-block slot k, otherwise enemy-block slot (k - MAX_PLANETS).


def _planet_block_numpy(obs: np.ndarray) -> np.ndarray:
    """Mine-only block (legacy compatibility — many callers want my planets)."""
    flat = np.asarray(obs, dtype=np.float32).reshape(-1, OBS_DIM)
    return flat[:, :_MY_BLOCK].reshape(-1, MAX_PLANETS, PLANET_FEATS)


def _planet_block_torch(obs: torch.Tensor) -> torch.Tensor:
    return obs[:, :_MY_BLOCK].reshape(-1, MAX_PLANETS, PLANET_FEATS)


def _enemy_block_numpy(obs: np.ndarray) -> np.ndarray:
    flat = np.asarray(obs, dtype=np.float32).reshape(-1, OBS_DIM)
    return flat[:, _MY_BLOCK:_PLANET_BLOCK_END].reshape(-1, MAX_PLANETS, PLANET_FEATS)


def _enemy_block_torch(obs: torch.Tensor) -> torch.Tensor:
    return obs[:, _MY_BLOCK:_PLANET_BLOCK_END].reshape(-1, MAX_PLANETS, PLANET_FEATS)


def _all_planets_numpy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (planet_block_concat, is_mine_mask) of shape
    `((B, 80, PLANET_FEATS), (B, 80))`. The first 40 slots are mine."""
    flat = np.asarray(obs, dtype=np.float32).reshape(-1, OBS_DIM)
    block = flat[:, :_PLANET_BLOCK_END].reshape(-1, _ALL_PLANET_SLOTS, PLANET_FEATS)
    batch = block.shape[0]
    is_mine = np.zeros((batch, _ALL_PLANET_SLOTS), dtype=bool)
    is_mine[:, :MAX_PLANETS] = True
    return block, is_mine


def _all_planets_torch(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    block = obs[:, :_PLANET_BLOCK_END].reshape(-1, _ALL_PLANET_SLOTS, PLANET_FEATS)
    batch = block.shape[0]
    is_mine = torch.zeros((batch, _ALL_PLANET_SLOTS), dtype=torch.bool, device=obs.device)
    is_mine[:, :MAX_PLANETS] = True
    return block, is_mine


def _action_masks_numpy(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (can_launch, target_valid).

    - can_launch: (B, MAX_PLANETS) bool — for each my-planet source slot,
      whether it is occupied (active = +1) AND there is at least one valid
      target slot.
    - target_valid: (B, MAX_PLANETS, TARGET_INDEX_DIM) bool — whether
      target logit `k` is a legal target for source slot `s`. A target is
      legal if its slot is occupied and is not the same planet as the source.
    """
    block, _ = _all_planets_numpy(obs)
    batch = block.shape[0]
    target_active = block[:, :, 0] > 0.0   # (B, 80)
    src_active = target_active[:, :MAX_PLANETS]  # (B, 40)

    target_valid = np.broadcast_to(
        target_active[:, None, :], (batch, MAX_PLANETS, TARGET_INDEX_DIM)
    ).copy()
    # No self-targeting: source slot s in mine-block (which is target slot s
    # in the unified table) cannot target itself.
    diag = np.zeros((MAX_PLANETS, TARGET_INDEX_DIM), dtype=bool)
    diag[np.arange(MAX_PLANETS), np.arange(MAX_PLANETS)] = True
    target_valid &= ~diag[None, :, :]
    has_valid_target = target_valid.any(axis=-1)
    can_launch = src_active & has_valid_target
    return can_launch, target_valid


def _action_masks_torch(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    block, _ = _all_planets_torch(obs)
    batch = block.shape[0]
    target_active = block[:, :, 0] > 0.0
    src_active = target_active[:, :MAX_PLANETS]

    target_valid = target_active[:, None, :].expand(batch, MAX_PLANETS, TARGET_INDEX_DIM).clone()
    diag = torch.zeros((MAX_PLANETS, TARGET_INDEX_DIM), dtype=torch.bool, device=obs.device)
    diag[torch.arange(MAX_PLANETS, device=obs.device),
         torch.arange(MAX_PLANETS, device=obs.device)] = True
    target_valid &= ~diag.unsqueeze(0)
    has_valid_target = target_valid.any(dim=-1)
    can_launch = src_active & has_valid_target
    return can_launch, target_valid


def apply_action_masks_torch(action_logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    batch = action_logits.shape[0]
    masked = action_logits.reshape(batch, MAX_PLANETS, ACTION_LOGITS_PER_PLANET).clone()
    can_launch, target_valid = _action_masks_torch(obs)
    # Disable the "launch" option when this source slot has no valid action.
    masked[:, :, 1].masked_fill_(~can_launch, MASK_FILL_VALUE)
    target_slice = masked[:, :, LAUNCH_CHOICES:LAUNCH_CHOICES + TARGET_INDEX_DIM]
    target_slice.masked_fill_(~target_valid, MASK_FILL_VALUE)
    return masked.reshape(batch, -1)


def apply_action_masks_numpy(action_logits: np.ndarray, obs: np.ndarray) -> np.ndarray:
    flat_logits = np.asarray(action_logits, dtype=np.float32).reshape(
        -1, MAX_PLANETS * ACTION_LOGITS_PER_PLANET
    )
    batch = flat_logits.shape[0]
    masked = flat_logits.reshape(batch, MAX_PLANETS, ACTION_LOGITS_PER_PLANET).copy()
    can_launch, target_valid = _action_masks_numpy(obs)
    masked[:, :, 1] = np.where(can_launch, masked[:, :, 1], MASK_FILL_VALUE)
    target_logits = masked[:, :, LAUNCH_CHOICES:LAUNCH_CHOICES + TARGET_INDEX_DIM]
    target_logits[~target_valid] = MASK_FILL_VALUE
    return masked


def _sample_masked_indices(mask: np.ndarray) -> np.ndarray:
    scores = np.random.random(mask.shape).astype(np.float32)
    scores[~mask] = -1.0
    return np.argmax(scores, axis=-1)


def decode_action_logits_numpy(
    action_logits: np.ndarray,
    obs: np.ndarray,
    deterministic: bool = False,
) -> np.ndarray:
    masked = apply_action_masks_numpy(action_logits, obs)
    launch_logits = masked[:, :, :LAUNCH_CHOICES]
    target_logits = masked[:, :, LAUNCH_CHOICES:LAUNCH_CHOICES + TARGET_INDEX_DIM]
    ship_logits = masked[:, :, LAUNCH_CHOICES + TARGET_INDEX_DIM:]

    if deterministic:
        launch = np.argmax(launch_logits, axis=-1)[..., None]
        target = np.argmax(target_logits, axis=-1)[..., None]
        ship = np.argmax(ship_logits, axis=-1)[..., None]
    else:
        def sample(logits: np.ndarray) -> np.ndarray:
            u = np.random.uniform(1e-5, 1.0 - 1e-5, size=logits.shape).astype(np.float32)
            g = -np.log(-np.log(u))
            return np.argmax(logits + g, axis=-1)[..., None]

        launch = sample(launch_logits)
        target = sample(target_logits)
        ship = sample(ship_logits)

    return np.concatenate([launch, target, ship], axis=-1).astype(np.float32)


def action_legality_stats(obs: np.ndarray, actions: np.ndarray) -> dict[str, float]:
    flat_obs = np.asarray(obs, dtype=np.float32).reshape(-1, OBS_DIM)
    flat_actions = np.asarray(actions, dtype=np.float32).reshape(-1, MAX_PLANETS, ACTION_CHANNELS)
    can_launch, target_valid = _action_masks_numpy(flat_obs)

    launch = flat_actions[:, :, 0].astype(np.int64) == 1
    chosen_target = np.clip(flat_actions[:, :, 1].astype(np.int64), 0, TARGET_INDEX_DIM - 1)
    row_idx = np.arange(flat_actions.shape[0])[:, None]
    src_idx = np.arange(MAX_PLANETS)[None, :]
    chosen_target_valid = target_valid[row_idx, src_idx, chosen_target]

    launched_rows = int(launch.sum())
    total_rows = flat_actions.shape[0] * MAX_PLANETS
    compiled = launch & can_launch & chosen_target_valid

    return {
        "launch_rate": launched_rows / total_rows if total_rows else 0.0,
        "legal_launch_rate": float((launch & can_launch).sum() / launched_rows) if launched_rows else 0.0,
        # Self-targeting check: source slot s in mine-block aligns with
        # target slot s in the unified table by construction.
        "self_target_rate": float((launch & (chosen_target == src_idx)).sum() / launched_rows) if launched_rows else 0.0,
        "invalid_target_rate": float((launch & ~chosen_target_valid).sum() / launched_rows) if launched_rows else 0.0,
        "compiled_launches_per_step": float(compiled.sum(axis=1).mean()) if flat_actions.shape[0] else 0.0,
    }


# ===========================================================================
# VecEnv bridge  (all hot work lives in Rust)
# ===========================================================================
#
# The opponent contract is:
#
#     opponent_fn(opp_obs: (B, num_opps, OBS_DIM) float32)
#         -> (B, num_opps, MAX_PLANETS, 3) float32
#
# `opp_obs` is already normalized per-seat by Rust, so the opponent can feed
# it straight into a policy.
OpponentFn = Callable[[np.ndarray], np.ndarray]


class OpponentPool:
    """Weighted pool of frozen opponents sampled per episode.

    Each non-learner seat is assigned one pool member for the duration of an
    episode. Assignments are refreshed on reset and for done environments.
    """

    def __init__(self, entries: list[dict[str, Any]]):
        if not entries:
            raise ValueError("OpponentPool requires at least one entry")
        weights = np.asarray([float(e["weight"]) for e in entries], dtype=np.float64)
        if np.any(weights < 0):
            raise ValueError("OpponentPool weights must be non-negative")
        total = float(weights.sum())
        if total <= 0:
            raise ValueError("OpponentPool total weight must be > 0")
        self.entries = list(entries)
        self.probs = (weights / total).astype(np.float64)
        self._assignments: Optional[np.ndarray] = None
        self._closed = False

    def _sample_assignments(self, num_envs: int, num_opps: int) -> np.ndarray:
        return np.random.choice(len(self.entries), size=(num_envs, num_opps), p=self.probs).astype(np.int32)

    def reset_assignments(self, num_envs: int, num_opps: int) -> None:
        self._assignments = self._sample_assignments(num_envs, num_opps)

    def on_episode_end(self, done_mask: np.ndarray) -> None:
        if self._assignments is None:
            return
        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        if not done.any():
            return
        self._assignments[done] = self._sample_assignments(int(done.sum()), self._assignments.shape[1])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._closed:
            raise RuntimeError("OpponentPool was closed and cannot be used")
        batch, num_opps, _ = obs.shape
        if self._assignments is None or self._assignments.shape != (batch, num_opps):
            self.reset_assignments(batch, num_opps)

        out = np.empty((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
        flat_obs = obs.reshape(batch * num_opps, 1, OBS_DIM)
        flat_assign = self._assignments.reshape(batch * num_opps)
        flat_out = out.reshape(batch * num_opps, 1, MAX_PLANETS, ACTION_CHANNELS)

        for entry_idx, entry in enumerate(self.entries):
            idx = np.flatnonzero(flat_assign == entry_idx)
            if len(idx) == 0:
                continue
            flat_out[idx] = entry["opponent"](flat_obs[idx])

        return out

    def close(self) -> None:
        if self._closed:
            return
        for entry in self.entries:
            opponent = entry.get("opponent")
            close_fn = getattr(opponent, "close", None)
            if callable(close_fn):
                close_fn()
        self.entries.clear()
        self._assignments = None
        self._closed = True


class OrbitWarsActionDistribution(Distribution):
    def __init__(self):
        super().__init__()

    def proba_distribution_net(self, latent_dim: int):
        raise NotImplementedError("Custom distribution uses a policy-specific action head.")

    def proba_distribution(self, action_logits: torch.Tensor):
        batch = action_logits.shape[0]
        logits = action_logits.reshape(batch, MAX_PLANETS, ACTION_LOGITS_PER_PLANET)
        self.launch_logits = logits[:, :, :LAUNCH_CHOICES]
        self.target_logits = logits[:, :, LAUNCH_CHOICES:LAUNCH_CHOICES + TARGET_INDEX_DIM]
        self.pct_logits = logits[:, :, LAUNCH_CHOICES + TARGET_INDEX_DIM:]

        self.launch_dist = torch.distributions.Categorical(logits=self.launch_logits)
        self.target_dist = torch.distributions.Categorical(logits=self.target_logits)
        self.pct_dist = torch.distributions.Categorical(logits=self.pct_logits)
        return self

    def log_prob(self, actions: torch.Tensor):
        batch = actions.shape[0]
        acts = actions.reshape(batch, MAX_PLANETS, ACTION_CHANNELS)
        l_lp = self.launch_dist.log_prob(acts[:, :, 0])
        t_lp = self.target_dist.log_prob(acts[:, :, 1])
        p_lp = self.pct_dist.log_prob(acts[:, :, 2])
        return (l_lp + t_lp + p_lp).sum(dim=1)

    def entropy(self):
        return (self.launch_dist.entropy() + self.target_dist.entropy() + self.pct_dist.entropy()).sum(dim=1)

    def sample(self):
        l = self.launch_dist.sample()
        t = self.target_dist.sample()
        p = self.pct_dist.sample()
        return torch.stack([l, t, p], dim=-1).reshape(l.shape[0], ACTION_DIM).float()

    def mode(self):
        l = torch.argmax(self.launch_logits, dim=-1)
        t = torch.argmax(self.target_logits, dim=-1)
        p = torch.argmax(self.pct_logits, dim=-1)
        return torch.stack([l, t, p], dim=-1).reshape(l.shape[0], ACTION_DIM).float()

    def actions_from_params(self, action_logits, deterministic: bool = False):
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits):
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)


class RustOrbitWarsVecEnv(VecEnv):
    """SB3/sb4 VecEnv wrapping `orbit_wars_rs.VectorizedOrbitWars`.

    Learner seat defaults to player 0, but 4-player training can optionally
    randomize the learner between seats 0 and 1 on episode boundaries. Other
    seats (if any) are driven by `opponent_fn`; pass None for a 1-player
    environment.

    The entire per-step Python hot path is:
        1. opponent_fn(opp_obs)                 # 1 NN forward (if N>1)
        2. stack learner + opp actions          # 1 numpy assign
        3. env.step_compile(...)                # 1 Rust call, GIL-released
    """

    def __init__(
        self,
        num_envs: int,
        num_players: int = 2,
        opponent_fn: Optional[OpponentFn] = None,
        seed: int = 0,
        auto_reset: bool = True,
        learner_seat_mode: str = "fixed_0",
    ):
        self.num_players = int(num_players)
        self.opponent_fn = opponent_fn
        self.auto_reset = bool(auto_reset)
        self.learner_seat_mode = str(learner_seat_mode)
        if self.learner_seat_mode not in {"fixed_0", "random_0_1"}:
            raise ValueError(
                f"Unknown learner_seat_mode {self.learner_seat_mode!r}; "
                "expected 'fixed_0' or 'random_0_1'"
            )
        if self.learner_seat_mode == "random_0_1" and self.num_players != 4:
            raise ValueError("learner_seat_mode='random_0_1' is only supported for 4-player envs")
        self.env = orbit_wars_rs.VectorizedOrbitWars(
            num_envs=num_envs,
            num_agents=self.num_players,
            seed=int(seed),
            auto_reset=self.auto_reset,
        )

        # All obs values are normalized to [-1, 1] in Rust.
        obs_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        act_space = spaces.MultiDiscrete(
            [LAUNCH_CHOICES, TARGET_INDEX_DIM, SHIP_BUCKETS] * MAX_PLANETS
        )
        super().__init__(num_envs, obs_space, act_space)

        self._nn_buf = np.empty(
            (num_envs, self.num_players, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32
        )
        self._opp_obs: Optional[np.ndarray] = None
        self._pending_actions: Optional[np.ndarray] = None
        self._env_indices = np.arange(num_envs, dtype=np.int64)
        self._learner_indices = np.zeros((num_envs,), dtype=np.int64)
        self._reset_learner_indices = np.zeros((num_envs,), dtype=np.int64)
        self._opponent_abs_seats = self._build_opponent_abs_seats(self._learner_indices)
        # Per-episode accumulators for the new rollout metrics. Reset on done.
        self._ep_invalid = np.zeros((num_envs,), dtype=np.int64)
        self._ep_noop = np.zeros((num_envs,), dtype=np.int64)
        self._ep_launches = np.zeros((num_envs,), dtype=np.int64)
        self._ep_captures = np.zeros((num_envs,), dtype=np.int64)
        self._ep_losses = np.zeros((num_envs,), dtype=np.int64)
        self._ep_steps = np.zeros((num_envs,), dtype=np.int64)

    def _sample_learner_seats(self, num_envs: int) -> np.ndarray:
        if self.learner_seat_mode == "fixed_0":
            return np.zeros((num_envs,), dtype=np.int64)
        return np.random.randint(0, 2, size=(num_envs,), dtype=np.int64)

    def _build_opponent_abs_seats(self, learner_indices: np.ndarray) -> np.ndarray:
        all_seats = np.arange(self.num_players, dtype=np.int64)
        mask = all_seats[None, :] != learner_indices[:, None]
        return np.broadcast_to(all_seats, (learner_indices.shape[0], self.num_players))[mask].reshape(
            learner_indices.shape[0], self.num_players - 1
        )

    def _set_learner_indices(self, learner_indices: np.ndarray) -> None:
        learner_indices = np.asarray(learner_indices, dtype=np.int64).reshape(self.num_envs)
        self._learner_indices = learner_indices
        self._opponent_abs_seats = self._build_opponent_abs_seats(learner_indices)

    def reset(self) -> np.ndarray:
        self._set_learner_indices(self._sample_learner_seats(self.num_envs))
        self._reset_learner_indices = self._learner_indices.copy()
        self._ep_invalid.fill(0)
        self._ep_noop.fill(0)
        self._ep_launches.fill(0)
        self._ep_captures.fill(0)
        self._ep_losses.fill(0)
        self._ep_steps.fill(0)
        r = self.env.reset_learners(self._learner_indices)
        self._opp_obs = np.asarray(r["opp_obs"])
        if self.num_players > 1 and hasattr(self.opponent_fn, "reset_assignments"):
            self.opponent_fn.reset_assignments(self.num_envs, self.num_players - 1)
        return np.asarray(r["obs"])

    def step_async(self, actions: np.ndarray) -> None:
        a = np.asarray(actions, dtype=np.float32)
        if a.ndim == 2:
            a = a.reshape(self.num_envs, MAX_PLANETS, ACTION_CHANNELS)
        self._pending_actions = a

    def step_wait(self):
        self._nn_buf.fill(0.0)
        self._nn_buf[self._env_indices, self._learner_indices] = self._pending_actions
        need_opp_obs = self.num_players > 1 and self.opponent_fn not in (None, "rust_random")
        self._reset_learner_indices = self._sample_learner_seats(self.num_envs)

        if self.num_players > 1:
            if self.opponent_fn is None:
                pass
            elif self.opponent_fn == "rust_random":
                # Fast path: skip Python opp work entirely; Rust samples
                # uniformly-random legal actions for every non-learner seat
                # in parallel using per-env opp_rng. Output shape and
                # semantics match `random_opponent(self._opp_obs)`.
                self._nn_buf[self._env_indices[:, None], self._opponent_abs_seats] = np.asarray(
                    self.env.sample_random_opponent_actions_seated(self._learner_indices)
                )
            else:
                opp = self.opponent_fn(self._opp_obs)
                if opp.dtype != np.float32:
                    opp = opp.astype(np.float32, copy=False)
                self._nn_buf[self._env_indices[:, None], self._opponent_abs_seats] = opp

        result = self.env.step_compile_train_seated(
            self._nn_buf,
            self._learner_indices,
            self._reset_learner_indices,
            need_opp_obs,
        )

        obs = np.asarray(result["obs"])
        if need_opp_obs:
            self._opp_obs = np.asarray(result["opp_obs"])
        elif self._opp_obs is None and self.num_players > 1:
            self._opp_obs = np.empty((self.num_envs, self.num_players - 1, OBS_DIM), dtype=np.float32)
        # Rust now returns the full reward already: terminal +1/-1, plus dense
        # potential-shaping + invalid-action penalty, clipped to ±REWARD_CLIP.
        # We forward it as-is and let VecNormalize handle reward variance.
        rewards = np.asarray(result["reward"])
        dones = np.asarray(result["done"])

        wins = np.asarray(result.get("is_success", np.zeros_like(dones)))
        terminated = np.asarray(result.get("terminated", dones))

        # Accumulate per-step learner metrics for episode-level reporting.
        metrics = result.get("learner_metrics")
        if metrics is not None:
            metrics = np.asarray(metrics)
            self._ep_invalid += metrics[:, 0]
            self._ep_noop += metrics[:, 1]
            self._ep_launches += metrics[:, 2]
            self._ep_captures += metrics[:, 3]
            self._ep_losses += metrics[:, 4]
            self._ep_steps += 1

        if self.auto_reset and dones.any():
            updated = self._learner_indices.copy()
            updated[dones] = self._reset_learner_indices[dones]
            self._set_learner_indices(updated)

        if self.num_players > 1 and hasattr(self.opponent_fn, "on_episode_end"):
            self.opponent_fn.on_episode_end(dones)

        infos = [{} for _ in range(self.num_envs)]
        default_mode = "2p" if self.num_players == 2 else "4p"
        if dones.any():
            for i in np.flatnonzero(dones):
                infos[i]["terminal_observation"] = obs[i]
                infos[i]["is_success"] = bool(wins[i])
                if not terminated[i]:
                    infos[i]["TimeLimit.truncated"] = True
                steps = max(int(self._ep_steps[i]), 1)
                infos[i]["invalid_action_rate"] = float(self._ep_invalid[i]) / steps
                infos[i]["no_op_rate"] = float(self._ep_noop[i]) / steps
                infos[i]["launches_per_step"] = float(self._ep_launches[i]) / steps
                infos[i]["planet_captures"] = float(self._ep_captures[i])
                infos[i]["planet_losses"] = float(self._ep_losses[i])
                infos[i]["mode"] = default_mode
                self._ep_invalid[i] = 0
                self._ep_noop[i] = 0
                self._ep_launches[i] = 0
                self._ep_captures[i] = 0
                self._ep_losses[i] = 0
                self._ep_steps[i] = 0

        return obs, rewards, dones, infos

    def close(self) -> None:
        opponent_fn = self.opponent_fn
        close_fn = getattr(opponent_fn, "close", None)
        if callable(close_fn):
            close_fn()
        self.opponent_fn = None
        self._opp_obs = None
        self._pending_actions = None
        self._nn_buf = None
        self._opponent_abs_seats = None
        self._learner_indices = None
        self._reset_learner_indices = None
        self._env_indices = None
        close_env = getattr(self.env, "close", None)
        if callable(close_env):
            close_env()
        self.env = None

    def get_attr(self, attr_name, indices=None):
        n = self.num_envs if indices is None else len(list(indices))
        return [None] * n

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        n = self.num_envs if indices is None else len(list(indices))
        return [None] * n

    def env_is_wrapped(self, wrapper_class, indices=None):
        n = self.num_envs if indices is None else len(list(indices))
        return [False] * n

    def seed(self, seed=None):
        return [seed] * self.num_envs


# ===========================================================================
# Transformer policy — adapted to the Rust obs layout
# ===========================================================================
class _EntityEmbedding(nn.Module):
    """Single shared linear projection for both mine + enemy planet tokens,
    plus a side embedding (0=mine, 1=enemy) so the transformer can tell them
    apart. Per-fleet block was removed — fleet info is rolled into per-planet
    inbound counts and local-fleet density features inside Rust."""

    def __init__(self, d_model: int):
        super().__init__()
        self.planet_proj = nn.Linear(PLANET_FEATS, d_model)
        self.side_embed = nn.Embedding(2, d_model)
        side_ids = torch.zeros(_ALL_PLANET_SLOTS, dtype=torch.long)
        side_ids[MAX_PLANETS:] = 1
        self.register_buffer("side_ids", side_ids, persistent=False)

    def forward(self, mine: torch.Tensor, enemy: torch.Tensor) -> torch.Tensor:
        # mine: (B, 40, F), enemy: (B, 40, F)
        all_p = torch.cat([mine, enemy], dim=1)          # (B, 80, F)
        h = self.planet_proj(all_p)                       # (B, 80, d)
        return h + self.side_embed(self.side_ids)


class _PerPlanetActionNet(nn.Module):
    """Per-(my-planet) action head.

    The actor's input `x` is a concatenation of two token sets:

        [ mine_tokens  : MAX_PLANETS slots, d_model ]   (sources)
        [ enemy_tokens : MAX_PLANETS slots, d_model ]   (extra targets)

    So the input size is `(B, 2 * MAX_PLANETS * d_model)`. We emit
    `LAUNCH_CHOICES + TARGET_INDEX_DIM + SHIP_BUCKETS` logits per source slot,
    where the target attention scores are `q_mine @ k_all^T` of shape
    `(B, MAX_PLANETS, TARGET_INDEX_DIM)` — matching the unified target table.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

        self.launch_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, LAUNCH_CHOICES),
        )

        self.ship_pct_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, SHIP_BUCKETS),
        )

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        tokens = x.reshape(batch, _ALL_PLANET_SLOTS, self.d_model)
        mine = tokens[:, :MAX_PLANETS, :]              # (B, 40, d)
        # all-token keys cover the unified target table (mine first, enemies next)
        all_tokens = tokens                              # (B, 80, d)

        launch_logits = self.launch_net(mine)            # (B, 40, 2)
        ship_pct_logits = self.ship_pct_net(mine)        # (B, 40, 4)

        q = self.q_proj(mine)                            # (B, 40, d)
        k = self.k_proj(all_tokens)                      # (B, 80, d)
        target_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_model)  # (B, 40, 80)

        out = torch.cat([launch_logits, target_logits, ship_pct_logits], dim=2)
        return out.reshape(batch, -1)


class _EntityMlpExtractor(nn.Module):
    """Splits the extractor output into actor / critic halves.

    Layout produced by `EntityTransformerExtractor.forward`:
        [ all_planet_tokens (80 * d_model) | cls_token (d_model) ]

    The actor head consumes all 80 tokens (mine sources + enemy targets, so
    the per-source attention can attend across the full target table). The
    critic reads the CLS token only."""

    def __init__(self, d_model: int):
        super().__init__()
        self.latent_dim_pi = _ALL_PLANET_SLOTS * d_model    # 80 * d_model
        self.latent_dim_vf = d_model

    def forward(self, features: torch.Tensor):
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, :self.latent_dim_pi]

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, self.latent_dim_pi:]


class EntityTransformerExtractor(BaseFeaturesExtractor):
    """Two-block planet transformer.

    Tokens (in order, fed to the transformer encoder):

        [ CLS (1)  |  mine planet tokens (40)  |  enemy planet tokens (40) ]

    - The CLS token is initialised from `globals_proj(globals_)` plus a
      learned bias so the value head sees the per-step global summary.
    - Side information (mine vs enemy) is added as a per-token embedding.
    - Padding mask flags slots whose `active` feature is `<= 0` (i.e. -1 for
      pads). The CLS slot is never masked.

    Output (consumed by `_EntityMlpExtractor`):

        [ all 80 planet tokens flattened  |  CLS output (d_model) ]
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__(
            observation_space,
            features_dim=_ALL_PLANET_SLOTS * d_model + d_model,
        )
        self.d_model = d_model
        self.embedding = _EntityEmbedding(d_model)
        self.cls_bias = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.cls_bias, std=0.02)
        self.globals_proj = nn.Linear(GLOBAL_FEATS, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        batch = obs.shape[0]
        mine = obs[:, :_MY_BLOCK].reshape(batch, MAX_PLANETS, PLANET_FEATS)
        enemy = obs[:, _MY_BLOCK:_PLANET_BLOCK_END].reshape(batch, MAX_PLANETS, PLANET_FEATS)
        globals_ = obs[:, _PLANET_BLOCK_END:_PLANET_BLOCK_END + GLOBAL_FEATS]

        h = self.embedding(mine, enemy)                           # (B, 80, d)
        cls = self.cls_bias.expand(batch, -1, -1) + self.globals_proj(globals_).unsqueeze(1)
        h = torch.cat([cls, h], dim=1)                             # (B, 81, d)

        # active feature is +1 for occupied, -1 for pad slots — mask the pads.
        active = torch.cat([mine[..., 0], enemy[..., 0]], dim=1) > 0.0   # (B, 80)
        padding_mask = torch.cat(
            [torch.zeros((batch, 1), dtype=torch.bool, device=obs.device), ~active],
            dim=1,
        )

        encoded = self.transformer(h, src_key_padding_mask=padding_mask)
        cls_out = encoded[:, 0, :]
        planet_tokens = encoded[:, 1:1 + _ALL_PLANET_SLOTS, :]
        return torch.cat([planet_tokens.reshape(batch, -1), cls_out], dim=-1)


class OrbitWarsTransformerPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Box,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.0,
        log_std_init: float = 0.0,
        log_std_min: float = -4.0,
        log_std_max: float = 0.0,
        **kwargs,
    ):
        self.d_model = d_model
        self._log_std_min = log_std_min
        self._log_std_max = log_std_max
        kwargs["features_extractor_class"] = EntityTransformerExtractor
        kwargs["features_extractor_kwargs"] = dict(
            d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout
        )
        kwargs["net_arch"] = []
        kwargs["log_std_init"] = log_std_init
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = _EntityMlpExtractor(self.d_model)

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = _PerPlanetActionNet(self.d_model)
        self.value_net = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.action_dist = OrbitWarsActionDistribution()
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor, obs: Optional[torch.Tensor] = None):
        logits = self.action_net(latent_pi).float()
        if obs is not None:
            logits = apply_action_masks_torch(logits, obs)
        return self.action_dist.proba_distribution(action_logits=logits)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)
            distribution = self._get_action_dist_from_latent(latent_pi, obs=obs)
            log_prob = distribution.log_prob(actions)
            values = self.value_net(latent_vf)
            entropy = distribution.entropy()
        return values.float(), log_prob.float(), entropy.float()

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        with _maybe_autocast(self.device):
            features = self.extract_features(obs)
            latent_pi, latent_vf = self.mlp_extractor(features)
            values = self.value_net(latent_vf)
            distribution = self._get_action_dist_from_latent(latent_pi, obs=obs)
            actions = distribution.get_actions(deterministic=deterministic)
            log_prob = distribution.log_prob(actions)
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


# ===========================================================================
# Opponents — batched, numpy in / numpy out
# ===========================================================================
class SB3Opponent:
    """Loads a saved PPO checkpoint and serves batched opponent actions.

    Signature: `(obs: (B, num_opps, OBS_DIM) float32) -> (B, N, MAX_PLANETS, 3) float32`
    """

    def __init__(self, model_path: str, device: str = "cpu", deterministic: bool = False):
        self.model_path = str(model_path)
        self.device = device
        self.deterministic = bool(deterministic)
        self._model = None

    def _lazy_load(self):
        if self._model is None:
            from sb4 import PPO

            self._model = PPO.load(
                self.model_path,
                device=self.device,
                custom_objects={
                    "n_steps": 1,
                    "n_envs": 1,
                    "learning_rate": 0.0,
                    "policy_class": OrbitWarsTransformerPolicy,
                    "lr_schedule": lambda _: 0.0,
                },
            )
            self._model.policy.eval()

    @_torch_inference_mode()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if torch is None:
            _missing_dependency("torch")
        self._lazy_load()
        batch, num_opps, width = obs.shape
        flat = obs.reshape(batch * num_opps, width)
        t = torch.from_numpy(flat)
        if self.device != "cpu":
            t = t.to(self.device, non_blocking=True)

        dist = self._model.policy.get_distribution(t)
        acts = dist.mode() if self.deterministic else dist.sample()
        return acts.detach().cpu().numpy().reshape(batch, num_opps, MAX_PLANETS, ACTION_CHANNELS)

    def close(self) -> None:
        self._model = None


class ONNXOpponent:
    """ONNX policy serving batched opponent actions.

    Expects a model that maps `(B*N, OBS_DIM) float32` to
    `logits` shaped `(B*N, MAX_PLANETS * ACTION_LOGITS_PER_PLANET)`.
    """

    def __init__(self, model_path: str, deterministic: bool = False, intra_op_num_threads: int = 1):
        self.model_path = str(model_path)
        self.deterministic = bool(deterministic)
        self._session = None
        self._input_name: Optional[str] = None
        self._intra = int(intra_op_num_threads)

    def _lazy_load(self):
        if self._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._intra
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self._lazy_load()
        batch, num_opps, width = obs.shape
        flat = np.ascontiguousarray(obs.reshape(batch * num_opps, width), dtype=np.float32)
        logits = self._session.run(None, {self._input_name: flat})[0]
        actions = decode_action_logits_numpy(logits, flat, deterministic=self.deterministic)
        return actions.reshape(batch, num_opps, MAX_PLANETS, ACTION_CHANNELS)


# ---------------------------------------------------------------------------
# Simple rule-based opponents (stateless, vectorized)
# ---------------------------------------------------------------------------
def random_opponent(obs: np.ndarray) -> np.ndarray:
    """Random legal categorical actions for pointer-network format."""
    batch, num_opps, _ = obs.shape
    flat_obs = np.asarray(obs, dtype=np.float32).reshape(batch * num_opps, OBS_DIM)
    can_launch, target_valid = _action_masks_numpy(flat_obs)

    launch = ((np.random.random(can_launch.shape) < 0.5) & can_launch).astype(np.float32)
    # _sample_masked_indices wants the last dim to be the choice axis: target
    # logits are now TARGET_INDEX_DIM-wide.
    target = _sample_masked_indices(target_valid.reshape(-1, TARGET_INDEX_DIM)).reshape(
        batch * num_opps, MAX_PLANETS
    )
    ship_pct = np.random.randint(0, SHIP_BUCKETS, size=(batch * num_opps, MAX_PLANETS), dtype=np.int64)

    actions = np.zeros((batch * num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)
    actions[:, :, 0] = launch
    actions[:, :, 1] = target.astype(np.float32)
    actions[:, :, 2] = ship_pct.astype(np.float32)
    return actions.reshape(batch, num_opps, MAX_PLANETS, ACTION_CHANNELS)


def noop_opponent(obs: np.ndarray) -> np.ndarray:
    batch, num_opps, _ = obs.shape
    return np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

def noop_starter_terrible_opponent(obs: np.ndarray) -> np.ndarray:
    batch, num_opps, _ = obs.shape
    noop_acts = noop_opponent(obs)
    start_acts = starter_opponent(obs)
    mask = np.random.rand(batch, num_opps, 1, 1) < 0.01
    return np.where(mask, start_acts, noop_acts).astype(np.float32)


def _opponent_views(obs: np.ndarray):
    """Decompose opponent obs `(batch, num_opps, OBS_DIM)` into block views.

    Returns a dict with:
      - "all": (B, N, 80, F) concatenation of mine + enemy planet blocks
      - "active": (B, N, 80) bool — slot occupied (active feature > 0)
      - "is_mine": (B, N, 80) bool — first 40 slots are mine, rest are enemy
      - "x" (idx 7), "y" (idx 8), "radius" (idx 11), "ships" (idx 13),
        "is_comet" (idx 1), "is_neutral" (idx 2): per-slot views

    Note on coordinates: idx 7/8 are now `pos_*_rot` already in [-1, 1]
    relative to BOARD/2, NOT in [0, 1]. Old opponents used a "0.5 = center"
    convention; the new convention is "0 = center". Helpers below use
    `center_norm = 0.0` accordingly.
    """
    batch, num_opps, _ = obs.shape
    flat = obs.reshape(batch * num_opps, OBS_DIM)
    block, is_mine_2d = _all_planets_numpy(flat)             # (B*N, 80, F), (B*N, 80)
    block = block.reshape(batch, num_opps, _ALL_PLANET_SLOTS, PLANET_FEATS)
    is_mine = is_mine_2d.reshape(batch, num_opps, _ALL_PLANET_SLOTS)
    active = block[..., 0] > 0.0
    return {
        "all": block,
        "active": active,
        "is_mine": is_mine,
        "x": block[..., 7],
        "y": block[..., 8],
        "radius": block[..., 11],
        "ships": block[..., 13],
        "is_comet": block[..., 1] > 0.0,
        "is_neutral": block[..., 2] > 0.0,   # only meaningful in enemy block
    }


def _opponent_action_masks(obs: np.ndarray):
    """Per-(batch, opp) action masks shaped to the per-opp action layout.

    Returns:
      can_launch:  (B, N, MAX_PLANETS) bool — per source (mine) slot
      target_valid: (B, N, MAX_PLANETS, TARGET_INDEX_DIM) bool — per (src, target)
    """
    batch, num_opps, _ = obs.shape
    flat = obs.reshape(batch * num_opps, OBS_DIM)
    can_launch, target_valid = _action_masks_numpy(flat)
    return (
        can_launch.reshape(batch, num_opps, MAX_PLANETS),
        target_valid.reshape(batch, num_opps, MAX_PLANETS, TARGET_INDEX_DIM),
    )


# ---------------------------------------------------------------------------
# Diverse vectorized rule-based opponents
# Paste after _opponent_views() and _opponent_action_masks().
# ---------------------------------------------------------------------------

def _rb_t(x: np.ndarray) -> np.ndarray:
    """Expand target-only tensor (B, N, T) to per-source tensor (B, N, 1, T)."""
    return x[..., None, :]

def _rb_feat(planets: np.ndarray, idx: int, default: float = 0.0) -> np.ndarray:
    """Safe feature read for compatibility across 30/33-feature schemas."""
    if planets.shape[-1] > idx:
        return planets[..., idx]
    return np.full(planets.shape[:-1], default, dtype=np.float32)


def _rb_ship_norm(raw_ships: float) -> float:
    """Approx inverse of b(min(ships,1000)/1000): 2*x - 1."""
    return float(2.0 * (raw_ships / 1000.0) - 1.0)


def _rb_rand_ship_norm(lo: float, hi: float) -> float:
    return _rb_ship_norm(np.random.uniform(lo, hi))


def _rb_common(obs: np.ndarray):
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    v = _opponent_views(obs)
    can_launch, target_valid = _opponent_action_masks(obs)

    planets = v["all"][..., :TARGET_INDEX_DIM, :]
    active = v["active"][..., :TARGET_INDEX_DIM]
    is_mine = v["is_mine"][..., :TARGET_INDEX_DIM]

    neutral = active & (~is_mine) & (_rb_feat(planets, 2) > 0.0)
    non_mine = active & (~is_mine)
    enemy = non_mine & (~neutral)

    is_comet = _rb_feat(planets, 1) > 0.0
    is_rotating = _rb_feat(planets, 26) > 0.0
    static_like = non_mine & ((~is_rotating) | is_comet)

    x = _rb_feat(planets, 7)
    y = _rb_feat(planets, 8)
    src_x = x[..., :MAX_PLANETS][..., :, None]
    src_y = y[..., :MAX_PLANETS][..., :, None]
    tgt_x = x[..., None, :]
    tgt_y = y[..., None, :]
    dist_sq = (src_x - tgt_x) ** 2 + (src_y - tgt_y) ** 2

    return actions, v, planets, can_launch, target_valid, {
        "active": active,
        "non_mine": non_mine,
        "neutral": neutral,
        "enemy": enemy,
        "static_like": static_like,
        "dist_sq": dist_sq,
        "x": x,
        "y": y,
        "ships": _rb_feat(planets, 13),
        "log_ships": _rb_feat(planets, 14),
        "prod": _rb_feat(planets, 12),
        "prod_share": _rb_feat(planets, 16),
        "enemy_inbound": _rb_feat(planets, 23),
        "friendly_inbound": _rb_feat(planets, 22),
        "near_density": _rb_feat(planets, 24),
        "targetability": _rb_feat(planets, 31, default=0.0),
        "sun_cross": _rb_feat(planets, 32, default=-1.0),
    }


def _rb_finish_per_source(
    actions: np.ndarray,
    target_valid: np.ndarray,
    source_ok: np.ndarray,
    target_ok: np.ndarray,
    score: np.ndarray,
    bucket,
    maximize: bool = True,
) -> np.ndarray:
    """
    source_ok:    (B, N, S)
    target_ok:    (B, N, T)
    target_valid: (B, N, S, T)
    score:        (B, N, T) or (B, N, S, T)
    """
    if score.ndim == 3:
        score = score[..., None, :]

    expected = target_valid.shape
    if score.shape != expected and score.shape != (expected[0], expected[1], 1, expected[3]):
        raise ValueError(
            f"Bad score shape {score.shape}; expected {expected} or "
            f"{(expected[0], expected[1], 1, expected[3])}"
        )

    valid = (
        target_valid
        & source_ok[..., :, None]
        & target_ok[..., None, :]
        & np.isfinite(score)
    )

    if maximize:
        masked = np.where(valid, score, -np.inf)
        best_tgt = np.argmax(masked, axis=-1)
        best_score = np.take_along_axis(masked, best_tgt[..., None], axis=-1).squeeze(-1)
        has = np.isfinite(best_score)
    else:
        masked = np.where(valid, score, np.inf)
        best_tgt = np.argmin(masked, axis=-1)
        best_score = np.take_along_axis(masked, best_tgt[..., None], axis=-1).squeeze(-1)
        has = np.isfinite(best_score)

    actions[..., 0] = has.astype(np.float32)
    actions[..., 1] = best_tgt.astype(np.float32)

    if np.isscalar(bucket):
        actions[..., 2] = float(bucket)
    else:
        actions[..., 2] = bucket.astype(np.float32)

    actions[~has, 1] = 0.0
    actions[~has, 2] = 0.0
    return actions.astype(np.float32)

def _rb_finish_focus_target(
    actions: np.ndarray,
    target_valid: np.ndarray,
    source_ok: np.ndarray,
    target_ok: np.ndarray,
    target_score: np.ndarray,
    bucket,
) -> np.ndarray:
    """
    Pick one global target per (env, opponent), then let many sources hit it.
    """
    masked = np.where(target_ok & np.isfinite(target_score), target_score, -np.inf)
    best_tgt = np.argmax(masked, axis=-1)  # (B, N)
    best_score = np.take_along_axis(masked, best_tgt[..., None], axis=-1).squeeze(-1)
    target_exists = np.isfinite(best_score)

    tgt_idx = np.broadcast_to(best_tgt[..., None, None], (*source_ok.shape, 1))
    valid_for_src = np.take_along_axis(target_valid, tgt_idx, axis=-1).squeeze(-1)

    has = source_ok & valid_for_src & target_exists[..., None]

    actions[..., 0] = has.astype(np.float32)
    actions[..., 1] = best_tgt[..., None].astype(np.float32)

    if np.isscalar(bucket):
        actions[..., 2] = float(bucket)
    else:
        actions[..., 2] = bucket.astype(np.float32)

    actions[~has, 1] = 0.0
    actions[~has, 2] = 0.0
    return actions.astype(np.float32)


# 1) Starter-like: nearest good neutral/static expansion.
def greedy_neutral_starter_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(35, 75))

    target_ok = m["neutral"] & m["static_like"]

    score = (
        1.25 * _rb_t(m["prod"])
        - 0.75 * _rb_t(m["targetability"])
        - 0.30 * _rb_t(m["ships"])
        - 0.35 * m["dist_sq"]
        + np.random.normal(0.0, 0.03, size=m["dist_sq"].shape)
    )

    bucket = np.random.choice([2, 3], p=[0.35, 0.65])
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 2) Starter-like: high-production bias, less distance-sensitive.
def high_prod_starter_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(50, 130))

    target_ok = m["non_mine"] & (m["sun_cross"] <= 0.0)

    score = (
        1.80 * _rb_t(m["prod_share"])
        + 1.20 * _rb_t(m["prod"])
        - 0.40 * _rb_t(m["targetability"])
        - 0.15 * m["dist_sq"]
    )

    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, SHIP_BUCKETS - 1)


# 3) Starter-like but safer: partial sends, keeps reserves.
def safe_reserve_starter_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(90, 180))

    target_ok = m["neutral"] & m["static_like"] & (m["targetability"] <= np.random.uniform(-0.45, 0.35))

    score = (
        -0.70 * m["dist_sq"]
        + 0.90 * _rb_t(m["prod"])
        - 0.70 * _rb_t(m["targetability"])
    )

    bucket = np.random.choice([1, 2], p=[0.55, 0.45])  # 50% or 75%
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 4) Starter-like: many sources focus the same expansion target.
def multi_source_focus_starter_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(45, 110))

    target_ok = m["static_like"] & (m["neutral"] | (m["targetability"] < np.random.uniform(-0.35, 0.15)))

    target_score = (
        1.50 * m["prod"]
        - 0.85 * m["targetability"]
        - 0.20 * m["ships"]
    )

    return _rb_finish_focus_target(actions, target_valid, source_ok, target_ok, target_score, SHIP_BUCKETS - 1)


# 5) Anti-starter-like: reinforce owned planets under inbound pressure.
def anti_starter_defender_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(70, 180))

    # Targets are own planets with enemy inbound pressure.
    mine_target = m["active"][..., :MAX_PLANETS]
    pressured = m["enemy_inbound"][..., :MAX_PLANETS] >= np.random.uniform(-0.65, -0.10)
    target_ok = np.zeros_like(m["active"], dtype=bool)
    target_ok[..., :MAX_PLANETS] = mine_target & pressured

    score = (
        1.60 * _rb_t(m["enemy_inbound"])
        - 0.35 * _rb_t(m["ships"])
        - 0.30 * m["dist_sq"]
    )

    bucket = np.random.choice([0, 1, 2], p=[0.45, 0.40, 0.15])
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 6) Anti-starter-like: skip neutrals and hit enemy-owned planets.
def anti_neutral_rusher_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(45, 120))

    target_ok = m["enemy"]

    score = (
        1.10 * _rb_t(m["prod"])
        + 0.70 * _rb_t(m["enemy_inbound"])
        - 0.40 * _rb_t(m["targetability"])
        - 0.45 * m["dist_sq"]
    )

    bucket = np.random.choice([2, 3], p=[0.25, 0.75])
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 7) Anti-starter-like: weak/medium source bait, small buckets.
def trap_weak_source_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    lo = _rb_rand_ship_norm(25, 45)
    hi = _rb_rand_ship_norm(90, 160)
    source_ok = can_launch & (src_ships >= lo) & (src_ships <= hi)

    target_ok = m["non_mine"]

    score = (
        -0.90 * m["dist_sq"]
        + 0.35 * _rb_t(m["prod"])
        - 0.25 * _rb_t(m["targetability"])
    )

    bucket = np.random.choice([0, 1], p=[0.75, 0.25])
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 8) Starter-agnostic: control the center.
def center_controller_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(40, 140))

    target_ok = m["non_mine"]

    dist_to_center = m["x"] ** 2 + m["y"] ** 2

    score = (
        -1.20 * _rb_t(dist_to_center)
        -0.20 * m["dist_sq"]
        +0.55 * _rb_t(m["prod"])
        -0.25 * _rb_t(m["targetability"])
    )

    bucket = np.random.choice([1, 2, 3], p=[0.25, 0.35, 0.40])
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 9) Starter-agnostic: edge raider / long-path harassment.
def edge_raider_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(35, 130))

    target_ok = m["non_mine"]

    dist_to_center = m["x"] ** 2 + m["y"] ** 2

    score = (
        1.30 * _rb_t(dist_to_center)
        +0.45 * _rb_t(m["prod"])
        -0.15 * _rb_t(m["targetability"])
        -0.05 * m["dist_sq"]
    )

    bucket = np.random.choice([0, 1, 3], p=[0.45, 0.25, 0.30])
    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


# 10) Starter-agnostic: changes style based on global advantage.
def pressure_balancer_opponent(obs: np.ndarray) -> np.ndarray:
    actions, _, _, can_launch, target_valid, m = _rb_common(obs)

    batch, num_opps, _ = obs.shape
    flat = np.asarray(obs, dtype=np.float32).reshape(batch, num_opps, -1)

    # Works with current constants; avoids hardcoded 2400/2904.
    global_start = TARGET_INDEX_DIM * PLANET_FEATS
    globals_ = flat[..., global_start:global_start + GLOBAL_FEATS]

    ship_margin = globals_[..., 11] if globals_.shape[-1] > 11 else 0.0
    prod_share = globals_[..., 9] if globals_.shape[-1] > 9 else 0.0

    ahead = (ship_margin > np.random.uniform(0.05, 0.25)) | (prod_share > np.random.uniform(0.15, 0.35))
    behind = ship_margin < np.random.uniform(-0.35, -0.10)

    src_ships = m["ships"][..., :MAX_PLANETS]
    source_ok = can_launch & (src_ships >= _rb_rand_ship_norm(40, 150))

    target_ok = np.where(
        ahead[..., None],
        m["enemy"],
        np.where(behind[..., None], m["neutral"] & m["static_like"], m["non_mine"]),
    )

    score_attack = (
        1.10 * _rb_t(m["prod"])
        +0.65 * _rb_t(m["enemy_inbound"])
        -0.35 * _rb_t(m["targetability"])
        -0.35 * m["dist_sq"]
    )

    score_expand = (
        1.25 * _rb_t(m["prod"])
        -0.85 * _rb_t(m["targetability"])
        -0.55 * m["dist_sq"]
    )

    score_mixed = (
        0.75 * _rb_t(m["prod"])
        -0.35 * _rb_t(m["targetability"])
        -0.35 * m["dist_sq"]
        +np.random.normal(0.0, 0.05, size=m["dist_sq"].shape)
    )

    score = np.where(
        ahead[..., None, None],
        score_attack,
        np.where(behind[..., None, None], score_expand, score_mixed),
    )

    bucket = np.where(
        ahead[..., None],
        SHIP_BUCKETS - 1,
        np.where(behind[..., None], 1, np.random.randint(0, SHIP_BUCKETS, size=src_ships.shape)),
    )

    return _rb_finish_per_source(actions, target_valid, source_ok, target_ok, score, bucket)


def starter_opponent(obs: np.ndarray) -> np.ndarray:
    """Send 100% from owned planets with >=40 ships to the nearest static target."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    v = _opponent_views(obs)
    _, target_valid = _opponent_action_masks(obs)

    active = v["active"]
    is_mine = v["is_mine"]
    x_norm = v["x"]                   # (B, N, 80) in [-1, 1] (CENTER → 0)
    y_norm = v["y"]
    radius_norm = v["radius"]
    ships_norm = v["ships"]
    is_comet = v["is_comet"]

    # Source slots are mine-block (first MAX_PLANETS entries of the unified table).
    src_active = active[:, :, :MAX_PLANETS]
    src_ships = ships_norm[:, :, :MAX_PLANETS]
    # ships_norm is `b(min(ships,1000)/1000) = 2*ships/1000 - 1`. ≥40 ships
    # means ships_norm ≥ 2*0.04 - 1 = -0.92.
    SHIPS_GE_40_NORM = -0.92
    my_launchable = src_active & (src_ships >= SHIPS_GE_40_NORM)

    # Target slots: any active planet with no orbit (rotating == false) — the
    # original heuristic looked for "static" planets. With the new schema
    # is_rotating sits at idx 26 (b{} mapped: rotating=+1, static=-1). Comets
    # also count as static targets here, matching the legacy intent.
    is_rotating = v["all"][..., 26] > 0.0
    static_target = active & (~is_mine) & (~is_rotating | is_comet)

    # Vectorized over (B, N): build (B, N, MAX_PLANETS, TARGET_INDEX_DIM)
    # squared-distance tensor, mask invalid (src,tgt) pairs to +inf, argmin.
    # No per-env Python loop. Targets are slots in the *unified* 80-wide
    # table; the source axis is the 40-wide mine block.
    my_x = x_norm[..., :MAX_PLANETS][..., :, None]            # (B, N, 40, 1)
    my_y_b = y_norm[..., :MAX_PLANETS][..., :, None]
    tgt_x = x_norm[..., None, :]                              # (B, N, 1, 80)
    tgt_y_b = y_norm[..., None, :]
    dist_sq = (my_x - tgt_x) ** 2 + (my_y_b - tgt_y_b) ** 2   # (B, N, 40, 80)

    # Combine the three constraints into one bool tensor:
    #   target_valid (per (src,tgt) legality from Rust mask shape)
    #   static_target (broadcast over src axis)
    #   my_launchable (broadcast over tgt axis)
    valid = (
        target_valid                                           # (B, N, 40, 80)
        & static_target[..., None, :]                          # broadcast tgt → (B, N, 1, 80)
        & my_launchable[..., :, None]                          # broadcast src → (B, N, 40, 1)
    )
    dist_sq = np.where(valid, dist_sq, np.inf)
    best_tgt = np.argmin(dist_sq, axis=-1)                     # (B, N, 40)
    best_dist = np.take_along_axis(dist_sq, best_tgt[..., None], axis=-1).squeeze(-1)
    src_has_target = best_dist < np.inf                        # (B, N, 40)

    actions[..., 0] = src_has_target.astype(np.float32)
    actions[..., 1] = best_tgt.astype(np.float32)
    actions[..., 2] = float(SHIP_BUCKETS - 1)
    # Force ship_pct/target to zero where we don't launch (cosmetic; the
    # Rust compiler ignores them when launch=0, but keep the action shape
    # tidy and identical to the loop version).
    actions[~src_has_target, 1] = 0.0
    actions[~src_has_target, 2] = 0.0
    return actions

def starter_opponent_20(obs: np.ndarray) -> np.ndarray:
    """Send 100% from owned planets with >=20 ships to the nearest static target."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    v = _opponent_views(obs)
    _, target_valid = _opponent_action_masks(obs)

    active = v["active"]
    is_mine = v["is_mine"]
    x_norm = v["x"]                   # (B, N, 80) in [-1, 1] (CENTER → 0)
    y_norm = v["y"]
    radius_norm = v["radius"]
    ships_norm = v["ships"]
    is_comet = v["is_comet"]

    # Source slots are mine-block (first MAX_PLANETS entries of the unified table).
    src_active = active[:, :, :MAX_PLANETS]
    src_ships = ships_norm[:, :, :MAX_PLANETS]
    # ships_norm is `b(min(ships,1000)/1000) = 2*ships/1000 - 1`. ≥20 ships
    # means ships_norm ≥ 2*0.02 - 1 = -0.96.
    SHIPS_GE_20_NORM = -0.96
    my_launchable = src_active & (src_ships >= SHIPS_GE_20_NORM)

    # Target slots: any active planet with no orbit (rotating == false) — the
    # original heuristic looked for "static" planets. With the new schema
    # is_rotating sits at idx 26 (b{} mapped: rotating=+1, static=-1). Comets
    # also count as static targets here, matching the legacy intent.
    is_rotating = v["all"][..., 26] > 0.0
    static_target = active & (~is_mine) & (~is_rotating | is_comet)

    # Vectorized over (B, N): build (B, N, MAX_PLANETS, TARGET_INDEX_DIM)
    # squared-distance tensor, mask invalid (src,tgt) pairs to +inf, argmin.
    # No per-env Python loop. Targets are slots in the *unified* 80-wide
    # table; the source axis is the 40-wide mine block.
    my_x = x_norm[..., :MAX_PLANETS][..., :, None]            # (B, N, 40, 1)
    my_y_b = y_norm[..., :MAX_PLANETS][..., :, None]
    tgt_x = x_norm[..., None, :]                              # (B, N, 1, 80)
    tgt_y_b = y_norm[..., None, :]
    dist_sq = (my_x - tgt_x) ** 2 + (my_y_b - tgt_y_b) ** 2   # (B, N, 40, 80)

    # Combine the three constraints into one bool tensor:
    #   target_valid (per (src,tgt) legality from Rust mask shape)
    #   static_target (broadcast over src axis)
    #   my_launchable (broadcast over tgt axis)
    valid = (
        target_valid                                           # (B, N, 40, 80)
        & static_target[..., None, :]                          # broadcast tgt → (B, N, 1, 80)
        & my_launchable[..., :, None]                          # broadcast src → (B, N, 40, 1)
    )
    dist_sq = np.where(valid, dist_sq, np.inf)
    best_tgt = np.argmin(dist_sq, axis=-1)                     # (B, N, 40)
    best_dist = np.take_along_axis(dist_sq, best_tgt[..., None], axis=-1).squeeze(-1)
    src_has_target = best_dist < np.inf                        # (B, N, 40)

    actions[..., 0] = src_has_target.astype(np.float32)
    actions[..., 1] = best_tgt.astype(np.float32)
    actions[..., 2] = float(SHIP_BUCKETS - 1)
    # Force ship_pct/target to zero where we don't launch (cosmetic; the
    # Rust compiler ignores them when launch=0, but keep the action shape
    # tidy and identical to the loop version).
    actions[~src_has_target, 1] = 0.0
    actions[~src_has_target, 2] = 0.0
    return actions

def rand_starter_opponent(obs: np.ndarray) -> np.ndarray:
    batch, num_opps, _ = obs.shape
    rand_acts = random_opponent(obs)
    start_acts = starter_opponent(obs)
    mask = np.random.rand(batch, num_opps, 1, 1) < 0.5
    return np.where(mask, start_acts, rand_acts).astype(np.float32)


def rand_starter_better_opponent(obs: np.ndarray) -> np.ndarray:
    batch, num_opps, _ = obs.shape
    rand_acts = random_opponent(obs)
    start_acts = starter_opponent(obs)
    mask = np.random.rand(batch, num_opps, 1, 1) < 0.8
    return np.where(mask, start_acts, rand_acts).astype(np.float32)


### TERRIBLES
# ---------------------------------------------------------------------------
# Terrible rule-based opponents
# ---------------------------------------------------------------------------

SHIP_BUCKET_FRACS = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float32)
SHIP_NORM_DENOM: float = 1000.0  # Maps b{}-normalized ships back to raw counts.


def _terrible_planets(obs: np.ndarray) -> np.ndarray:
    """Unified `[mine | enemy]` planet block, shape `(B, N, 80, PLANET_FEATS)`.

    Source action slots cover only the first MAX_PLANETS entries (mine);
    target slots cover the full 80-wide table.
    """
    batch, num_opps, _ = obs.shape
    flat = obs.reshape(batch * num_opps, OBS_DIM)
    block, _ = _all_planets_numpy(flat)
    return block.reshape(batch, num_opps, _ALL_PLANET_SLOTS, PLANET_FEATS)


def _terrible_masks(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-(batch, opp) action masks shaped to the per-opp action layout.

    Returns `can_launch` (B, N, 40) — mine-block source slots — and
    `target_valid` (B, N, 40, 80) — target valid for each (source, target).
    """
    batch, num_opps, _ = obs.shape
    flat_obs = np.asarray(obs, dtype=np.float32).reshape(batch * num_opps, OBS_DIM)
    can_launch, target_valid = _action_masks_numpy(flat_obs)
    return (
        can_launch.reshape(batch, num_opps, MAX_PLANETS),
        target_valid.reshape(batch, num_opps, MAX_PLANETS, TARGET_INDEX_DIM),
    )


def _terrible_basic_masks(planets: np.ndarray):
    """Returns `(active, is_mine, non_mine)` over the full 80-slot table.

    `is_mine` is implicit by slot position (first MAX_PLANETS are mine), so
    this no longer reads a per-feature flag.
    """
    active = planets[..., 0] > 0.0
    is_mine = np.zeros(active.shape, dtype=bool)
    is_mine[..., :MAX_PLANETS] = True
    non_mine = active & (~is_mine)
    return active, is_mine, non_mine


def _static_neutral_like_mask(planets: np.ndarray) -> np.ndarray:
    """Active non-mine planets that are static or comets.

    The new schema exposes `is_rotating` directly at idx 26 (b{}-normalised:
    rotating = +1, static = -1). Comets (idx 1 = +1) also count, matching the
    legacy "uncaptured rocks at the edge" intent.
    """
    active, is_mine, _ = _terrible_basic_masks(planets)
    is_rotating = planets[..., 26] > 0.0
    is_comet = planets[..., 1] > 0.0
    return active & (~is_mine) & (~is_rotating | is_comet)


def _enemy_like_mask(planets: np.ndarray) -> np.ndarray:
    """Active enemy-controlled planets — explicitly NOT neutral.

    `is_neutral` (idx 2 = +1 for unowned) is meaningful only inside the enemy
    block. Together with the implicit slot-based `is_mine` it gives a clean
    enemy-vs-neutral split without falling back to geometric heuristics.
    """
    active, is_mine, non_mine = _terrible_basic_masks(planets)
    is_neutral = planets[..., 2] > 0.0
    return non_mine & (~is_neutral)


def _nearest_candidate_actions(
    planets: np.ndarray,
    can_launch: np.ndarray,
    target_valid: np.ndarray,
    candidate_mask: np.ndarray,
    bucket: int,
) -> np.ndarray:
    """Vectorized nearest-target policy for enemy-block target classes."""
    batch, num_opps, _, _ = planets.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    x_norm = planets[..., 7]
    y_norm = planets[..., 8]
    src_x = x_norm[..., :MAX_PLANETS][..., :, None]
    src_y = y_norm[..., :MAX_PLANETS][..., :, None]
    tgt_x = x_norm[..., None, :]
    tgt_y = y_norm[..., None, :]
    dist_sq = (src_x - tgt_x) ** 2 + (src_y - tgt_y) ** 2
    valid = target_valid & candidate_mask[..., None, :] & can_launch[..., :, None]
    dist_sq = np.where(valid, dist_sq, np.inf)
    best_tgt = np.argmin(dist_sq, axis=-1)
    best_dist = np.take_along_axis(dist_sq, best_tgt[..., None], axis=-1).squeeze(-1)
    src_has_target = best_dist < np.inf

    actions[..., 0] = src_has_target.astype(np.float32)
    actions[..., 1] = best_tgt.astype(np.float32)
    actions[..., 2] = float(bucket)
    actions[~src_has_target, 1] = 0.0
    actions[~src_has_target, 2] = 0.0
    return actions


def _ship_count_estimate(ships_norm: float) -> int:
    """Inverse of `b(min(ships,1000)/1000) = 2*ships/1000 - 1`."""
    raw = (float(ships_norm) + 1.0) * 0.5 * SHIP_NORM_DENOM
    return int(np.floor(max(0.0, raw) + 1e-6))


def _sent_count_estimate(source_ships_norm: float, bucket: int) -> int:
    ships = _ship_count_estimate(source_ships_norm)
    if ships <= 0:
        return 0
    bucket = int(np.clip(bucket, 0, SHIP_BUCKETS - 1))
    return int(np.floor(ships * float(SHIP_BUCKET_FRACS[bucket])))


def _bucket_for_exact_sent_count(source_ships_norm: float, desired_count: int):
    """
    Returns a bucket only if one of [25%, 50%, 75%, 100%] is estimated to send
    exactly desired_count ships. Otherwise returns None.

    This is important for opener_opponent: we should not pretend the action
    space can emit raw ship counts.
    """
    desired_count = int(desired_count)
    if desired_count <= 0:
        return None

    for bucket in range(SHIP_BUCKETS):
        if _sent_count_estimate(source_ships_norm, bucket) == desired_count:
            return int(bucket)

    return None


def _set_terrible_action(
    actions: np.ndarray,
    b: int,
    n: int,
    source_idx: int,
    target_idx: int,
    bucket: int,
) -> None:
    actions[b, n, source_idx, 0] = 1.0
    actions[b, n, source_idx, 1] = float(target_idx)
    actions[b, n, source_idx, 2] = float(bucket)


def _nearest_idx(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    b: int,
    n: int,
    source_idx: int,
    target_idx: np.ndarray,
) -> int:
    sx = x_norm[b, n, source_idx]
    sy = y_norm[b, n, source_idx]
    dist_sq = (x_norm[b, n, target_idx] - sx) ** 2 + (y_norm[b, n, target_idx] - sy) ** 2
    return int(target_idx[np.argmin(dist_sq)])


def _farthest_idx(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    b: int,
    n: int,
    source_idx: int,
    target_idx: np.ndarray,
) -> int:
    sx = x_norm[b, n, source_idx]
    sy = y_norm[b, n, source_idx]
    dist_sq = (x_norm[b, n, target_idx] - sx) ** 2 + (y_norm[b, n, target_idx] - sy) ** 2
    return int(target_idx[np.argmax(dist_sq)])


def strongest_enemy_suicide_opponent(obs: np.ndarray) -> np.ndarray:
    """Full-send every launchable owned planet into the strongest enemy-like planet."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    enemy_like = _enemy_like_mask(planets)
    ships_norm = planets[..., 13]
    enemy_scores = np.where(enemy_like, ships_norm, -np.inf)
    strongest_enemy = np.argmax(enemy_scores, axis=-1)
    has_enemy = enemy_like.any(axis=-1)

    for b in range(batch):
        for n in range(num_opps):
            if not has_enemy[b, n]:
                continue
            target_idx = int(strongest_enemy[b, n])
            launch_mask = can_launch[b, n] & target_valid[b, n, :, target_idx]
            if not launch_mask.any():
                continue
            actions[b, n, launch_mask, 0] = 1.0
            actions[b, n, launch_mask, 1] = float(target_idx)
            actions[b, n, launch_mask, 2] = float(SHIP_BUCKETS - 1)

    return actions


def weakest_source_opponent(obs: np.ndarray) -> np.ndarray:
    """Only the weakest launchable owned planet attacks, usually wasting pressure."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    _, _, non_mine = _terrible_basic_masks(planets)

    x_norm = planets[..., 7]
    y_norm = planets[..., 8]
    ships_norm = planets[..., 13]

    for b in range(batch):
        for n in range(num_opps):
            sources = np.flatnonzero(can_launch[b, n])
            if len(sources) == 0:
                continue

            source_idx = int(sources[np.argmin(ships_norm[b, n, sources])])
            targets = np.flatnonzero(non_mine[b, n] & target_valid[b, n, source_idx])

            if len(targets) == 0:
                continue

            target_idx = _nearest_idx(x_norm, y_norm, b, n, source_idx, targets)
            _set_terrible_action(actions, b, n, source_idx, target_idx, SHIP_BUCKETS - 1)

    return actions


def farthest_target_opponent(obs: np.ndarray) -> np.ndarray:
    """Every launchable owned planet attacks the farthest legal non-mine target."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    _, _, non_mine = _terrible_basic_masks(planets)

    x_norm = planets[..., 7]
    y_norm = planets[..., 8]

    for b in range(batch):
        for n in range(num_opps):
            sources = np.flatnonzero(can_launch[b, n])

            for source_idx in sources:
                targets = np.flatnonzero(non_mine[b, n] & target_valid[b, n, source_idx])
                if len(targets) == 0:
                    continue

                target_idx = _farthest_idx(x_norm, y_norm, b, n, int(source_idx), targets)
                _set_terrible_action(
                    actions, b, n, int(source_idx), target_idx, SHIP_BUCKETS - 1
                )

    return actions


def center_obsessed_opponent(obs: np.ndarray) -> np.ndarray:
    """Every launchable owned planet attacks the non-mine target closest to center."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    _, _, non_mine = _terrible_basic_masks(planets)
    x_norm = planets[..., 7]
    y_norm = planets[..., 8]
    target_score = np.where(non_mine, x_norm**2 + y_norm**2, np.inf)
    best_target = np.argmin(target_score, axis=-1)
    has_target = non_mine.any(axis=-1)

    for b in range(batch):
        for n in range(num_opps):
            if not has_target[b, n]:
                continue
            target_idx = int(best_target[b, n])
            launch_mask = can_launch[b, n] & target_valid[b, n, :, target_idx]
            if not launch_mask.any():
                continue
            actions[b, n, launch_mask, 0] = 1.0
            actions[b, n, launch_mask, 1] = float(target_idx)

    return actions


def edge_obsessed_opponent(obs: np.ndarray) -> np.ndarray:
    """Every launchable owned planet attacks the non-mine target farthest from center."""
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    _, _, non_mine = _terrible_basic_masks(planets)

    x_norm = planets[..., 7]
    y_norm = planets[..., 8]
    center = 0.0

    for b in range(batch):
        for n in range(num_opps):
            sources = np.flatnonzero(can_launch[b, n])

            for source_idx in sources:
                targets = np.flatnonzero(non_mine[b, n] & target_valid[b, n, source_idx])
                if len(targets) == 0:
                    continue

                dist_to_center = (
                    (x_norm[b, n, targets] - center) ** 2
                    + (y_norm[b, n, targets] - center) ** 2
                )
                target_idx = int(targets[np.argmax(dist_to_center)])
                _set_terrible_action(actions, b, n, int(source_idx), target_idx, 0)

    return actions


class DelayedStarterOpponent:
    """
    Stateful delayed starter.

    The uploaded file does not expose a documented step feature in obs, so this
    tracks calls internally. RustOrbitWarsVecEnv.reset() will call
    reset_assignments() on direct opponent_fn objects, and step_wait() will call
    on_episode_end() when available.
    """

    def __init__(self, prob: float, start_step: int):
        self.prob = float(prob)
        self.start_step = int(start_step)
        self._steps: Optional[np.ndarray] = None

    def reset_assignments(self, num_envs: int, num_opps: int) -> None:
        self._steps = np.zeros((num_envs, num_opps), dtype=np.int32)

    def on_episode_end(self, done_mask: np.ndarray) -> None:
        if self._steps is None:
            return

        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        if done.any() and len(done) == self._steps.shape[0]:
            self._steps[done, :] = 0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        batch, num_opps, _ = obs.shape

        if self._steps is None or self._steps.shape != (batch, num_opps):
            self.reset_assignments(batch, num_opps)

        noop_acts = noop_opponent(obs)
        start_acts = starter_opponent(obs)

        eligible = self._steps >= self.start_step
        use_starter = (
            eligible[:, :, None, None]
            & (np.random.rand(batch, num_opps, 1, 1) < self.prob)
        )

        self._steps += 1

        return np.where(use_starter, start_acts, noop_acts).astype(np.float32)


delayed_starter_5pct_step200_opponent = DelayedStarterOpponent(prob=0.05, start_step=200)
delayed_starter_20pct_step300_opponent = DelayedStarterOpponent(prob=0.20, start_step=300)
delayed_starter_50pct_step400_opponent = DelayedStarterOpponent(prob=0.50, start_step=400)


def one_ship_neutral_opponent(obs: np.ndarray) -> np.ndarray:
    """
    Minimum-bucket attack to neutral-like planets.

    Important: the action space cannot represent literal one-ship sends.
    Bucket 0 means 25%, so this is the closest available legal action.
    """
    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    neutral_like = _static_neutral_like_mask(planets)
    return _nearest_candidate_actions(planets, can_launch, target_valid, neutral_like, 0)


def one_ship_enemy_opponent(obs: np.ndarray) -> np.ndarray:
    """
    Minimum-bucket attack to enemy-like planets.

    Important: the action space cannot represent literal one-ship sends.
    Bucket 0 means 25%, so this is the closest available legal action.
    """
    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    enemy_like = _enemy_like_mask(planets)
    return _nearest_candidate_actions(planets, can_launch, target_valid, enemy_like, 0)


def one_more_planet_shuttle_opponent(obs: np.ndarray) -> np.ndarray:
    """
    Tries to get exactly one more planet, then wastes movement between owned planets.

    Behavior:
    - 0 owned planets: no-op
    - 1 owned planet: full-send at nearest neutral-like planet
    - 2 owned planets: minimum-bucket shuttle from stronger owned planet to weaker owned planet
    - 3+ owned planets: no-op

    I treat your "if it has three ships" as "if it has three planets", because
    that matches "one more planet" and "from one to the other".
    """
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    active, is_mine, _ = _terrible_basic_masks(planets)
    neutral_like = _static_neutral_like_mask(planets)

    x_norm = planets[..., 7]
    y_norm = planets[..., 8]
    ships_norm = planets[..., 13]

    for b in range(batch):
        for n in range(num_opps):
            # All slots in the unified table are mine for the first
            # MAX_PLANETS entries; "owned" = active mine slots.
            mine_active = active[b, n, :MAX_PLANETS]
            owned = np.flatnonzero(mine_active)

            if len(owned) == 0:
                continue

            if len(owned) >= 3:
                continue

            launchable_owned = np.flatnonzero(can_launch[b, n])
            if len(launchable_owned) == 0:
                continue

            if len(owned) == 1:
                source_idx = int(launchable_owned[np.argmax(ships_norm[b, n, launchable_owned])])
                targets = np.flatnonzero(neutral_like[b, n] & target_valid[b, n, source_idx])

                if len(targets) == 0:
                    continue

                target_idx = _nearest_idx(x_norm, y_norm, b, n, source_idx, targets)
                _set_terrible_action(actions, b, n, source_idx, target_idx, SHIP_BUCKETS - 1)
                continue

            # Exactly 2 owned planets: shuttle from stronger to weaker.
            # Owned indices live in the mine block (0..39), so they are valid
            # target logits as-is in the unified target table.
            source_idx = int(launchable_owned[np.argmax(ships_norm[b, n, launchable_owned])])
            owned_targets = np.array(
                [
                    idx
                    for idx in owned
                    if idx != source_idx and target_valid[b, n, source_idx, idx]
                ],
                dtype=np.int64,
            )

            if len(owned_targets) == 0:
                continue

            target_idx = int(owned_targets[np.argmin(ships_norm[b, n, owned_targets])])
            _set_terrible_action(actions, b, n, source_idx, target_idx, 0)

    return actions


def opener_opponent(obs: np.ndarray) -> np.ndarray:
    """
    Sends X-1 ships to a neutral-like planet when the discrete bucket can
    represent X-1 exactly.

    Because the action space only supports 25/50/75/100%, this opponent no-ops
    when no bucket is estimated to equal X-1. That is safer than accidentally
    sending enough to claim.
    """
    batch, num_opps, _ = obs.shape
    actions = np.zeros((batch, num_opps, MAX_PLANETS, ACTION_CHANNELS), dtype=np.float32)

    planets = _terrible_planets(obs)
    can_launch, target_valid = _terrible_masks(obs)
    neutral_like = _static_neutral_like_mask(planets)

    x_norm = planets[..., 7]
    y_norm = planets[..., 8]
    ships_norm = planets[..., 13]

    for b in range(batch):
        for n in range(num_opps):
            sources = np.flatnonzero(can_launch[b, n])
            if len(sources) == 0:
                continue

            best = None

            for source_idx in sources:
                targets = np.flatnonzero(neutral_like[b, n] & target_valid[b, n, source_idx])
                if len(targets) == 0:
                    continue

                for target_idx in targets:
                    target_ships = _ship_count_estimate(ships_norm[b, n, target_idx])
                    desired = target_ships - 1

                    bucket = _bucket_for_exact_sent_count(ships_norm[b, n, source_idx], desired)
                    if bucket is None:
                        continue

                    dist_sq = (
                        (x_norm[b, n, source_idx] - x_norm[b, n, target_idx]) ** 2
                        + (y_norm[b, n, source_idx] - y_norm[b, n, target_idx]) ** 2
                    )

                    candidate = (dist_sq, int(source_idx), int(target_idx), int(bucket))
                    if best is None or candidate[0] < best[0]:
                        best = candidate

            if best is None:
                continue

            _, source_idx, target_idx, bucket = best
            _set_terrible_action(actions, b, n, source_idx, target_idx, bucket)

    return actions


TERRIBLE_RULE_BASED_OPPONENTS = {
    "strongest_enemy_suicide": strongest_enemy_suicide_opponent,
    "weakest_source": weakest_source_opponent,
    "farthest_target": farthest_target_opponent,
    "center_obsessed": center_obsessed_opponent,
    "edge_obsessed": edge_obsessed_opponent,
    "delayed_starter_5pct_step200": delayed_starter_5pct_step200_opponent,
    "delayed_starter_20pct_step300": delayed_starter_20pct_step300_opponent,
    "delayed_starter_50pct_step400": delayed_starter_50pct_step400_opponent,
    "one_ship_neutral": one_ship_neutral_opponent,
    "one_ship_enemy": one_ship_enemy_opponent,
    "one_more_planet_shuttle": one_more_planet_shuttle_opponent,
    "opener": opener_opponent,
}

RULE_BASED_OPPONENTS = {
    "random": random_opponent,
    "rand_starter": rand_starter_opponent,
    "rand_starter_better": rand_starter_better_opponent,
    "starter": starter_opponent,
    "starter_20": starter_opponent_20,
    "noop": noop_opponent,
    "noop_terrible": noop_starter_terrible_opponent
}

DIVERSE_RULE_BASED_OPPONENTS = {
    "greedy_neutral_starter": greedy_neutral_starter_opponent,
    "high_prod_starter": high_prod_starter_opponent,
    "safe_reserve_starter": safe_reserve_starter_opponent,
    "multi_source_focus_starter": multi_source_focus_starter_opponent,
    "anti_starter_defender": anti_starter_defender_opponent,
    "anti_neutral_rusher": anti_neutral_rusher_opponent,
    "trap_weak_source": trap_weak_source_opponent,
    "center_controller": center_controller_opponent,
    "edge_raider": edge_raider_opponent,
    "pressure_balancer": pressure_balancer_opponent,
}

RULE_BASED_OPPONENTS.update(TERRIBLE_RULE_BASED_OPPONENTS)
RULE_BASED_OPPONENTS.update(DIVERSE_RULE_BASED_OPPONENTS)


def resolve_opponent(spec):
    """Accept a callable, a rule-based key, or a `.zip` / `.pt` / `.onnx` path."""
    if spec is None or callable(spec):
        return spec
    if isinstance(spec, str):
        if spec in RULE_BASED_OPPONENTS:
            return RULE_BASED_OPPONENTS[spec]
        if spec.endswith(".onnx"):
            return ONNXOpponent(spec)
        if spec.endswith(".zip") or spec.endswith(".pt"):
            return SB3Opponent(spec)
    raise ValueError(f"Unknown opponent spec: {spec!r}")
