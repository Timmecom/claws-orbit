"""MixedNumPlayersVecEnv — a VecEnv that hosts a 2p sub-env and a 4p sub-env.

The Rust `VectorizedOrbitWars` fixes `num_agents` at construction, so we cannot
mix 2p and 4p episodes inside a single Rust batch. This wrapper splits a
logical batch of `num_envs` envs into two contiguous slices (2p first, then 4p)
sized in proportion to `p_2p`, and forwards step/reset to each sub-env. Every
info dict is tagged with `mode` ("2p" or "4p") so downstream callbacks can
bucket episode stats per mode.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) in sys.path:
    sys.path.remove(str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR))
module = sys.modules.get("orbit_env")
if module is not None and str(THIS_DIR) not in (getattr(module, "__file__", "") or ""):
    del sys.modules["orbit_env"]

from sb4.common.vec_env import VecEnv

from orbit_env import RustOrbitWarsVecEnv


SubEnvBuilder = Callable[[int, int, int], RustOrbitWarsVecEnv]
"""(num_players, n_envs, seed) -> RustOrbitWarsVecEnv."""


class MixedNumPlayersVecEnv(VecEnv):
    def __init__(
        self,
        *,
        num_envs: int,
        p_2p: float,
        seed: int,
        build_subenv: SubEnvBuilder,
    ):
        if not (0.0 < p_2p < 1.0):
            raise ValueError(f"p_2p must be in (0, 1), got {p_2p}")
        n_2p = int(round(num_envs * p_2p))
        n_2p = max(1, min(num_envs - 1, n_2p))
        n_4p = num_envs - n_2p
        self._n_2p = n_2p
        self._n_4p = n_4p
        self.p_2p = float(p_2p)

        self._env_2p = build_subenv(2, n_2p, seed)
        self._env_4p = build_subenv(4, n_4p, seed + 100_003)

        super().__init__(num_envs, self._env_2p.observation_space, self._env_2p.action_space)

        self._pending_actions: Optional[np.ndarray] = None

    @property
    def opponent_fns(self):
        return (self._env_2p.opponent_fn, self._env_4p.opponent_fn)

    @property
    def sub_envs(self):
        return (self._env_2p, self._env_4p)

    def reset(self):
        o2 = np.asarray(self._env_2p.reset())
        o4 = np.asarray(self._env_4p.reset())
        return np.concatenate([o2, o4], axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions)

    def step_wait(self):
        a = self._pending_actions
        a2, a4 = a[: self._n_2p], a[self._n_2p :]
        self._env_2p.step_async(a2)
        o2, r2, d2, i2 = self._env_2p.step_wait()
        self._env_4p.step_async(a4)
        o4, r4, d4, i4 = self._env_4p.step_wait()

        for info in i2:
            info["mode"] = "2p"
        for info in i4:
            info["mode"] = "4p"

        obs = np.concatenate([np.asarray(o2), np.asarray(o4)], axis=0)
        rewards = np.concatenate([np.asarray(r2), np.asarray(r4)], axis=0)
        dones = np.concatenate([np.asarray(d2), np.asarray(d4)], axis=0)
        infos = list(i2) + list(i4)
        return obs, rewards, dones, infos

    def close(self) -> None:
        self._env_2p.close()
        self._env_4p.close()

    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [seed] * self.num_envs
