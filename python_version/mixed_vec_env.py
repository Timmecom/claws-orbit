"""MixedNumPlayersVecEnv — a VecEnv that hosts a 2p sub-env and a 4p sub-env.

The Rust `VectorizedOrbitWars` fixes `num_agents` at construction, so we cannot
mix 2p and 4p episodes inside a single Rust batch. This wrapper splits a
logical batch of `num_envs` envs into two contiguous slices (2p first, then 4p)
sized in proportion to `p_2p`, and forwards step/reset to each sub-env. Every
info dict is tagged with `mode` ("2p" or "4p") so downstream callbacks can
bucket episode stats per mode.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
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
        self._step_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="orbit-rust-step")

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
        opp2 = self._env_2p.opponent_fn
        opp4 = self._env_4p.opponent_fn
        predict_many = getattr(opp2, "predict_many", None)
        prepared_opponents = False
        if callable(predict_many) and isinstance(opp4, type(opp2)):
            prepared = predict_many(
                [
                    (opp2, self._env_2p._opp_obs, self._env_2p._opp_obs_v2),
                    (opp4, self._env_4p._opp_obs, self._env_4p._opp_obs_v2),
                ]
            )
            self._env_2p.set_prepared_opponent_actions(prepared[0])
            self._env_4p.set_prepared_opponent_actions(prepared[1])
            prepared_opponents = True
        self._env_2p.step_async(a2)
        self._env_4p.step_async(a4)
        if prepared_opponents:
            future2 = self._step_executor.submit(self._env_2p.step_wait)
            future4 = self._step_executor.submit(self._env_4p.step_wait)
            o2, r2, d2, i2 = future2.result()
            o4, r4, d4, i4 = future4.result()
        else:
            o2, r2, d2, i2 = self._env_2p.step_wait()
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
        self._step_executor.shutdown(wait=True)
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

    def configure_state_curriculum(self, **kwargs) -> None:
        self._env_2p.configure_state_curriculum(**kwargs)
        cfg4 = dict(kwargs)
        if "seed" in cfg4:
            cfg4["seed"] = int(cfg4["seed"]) + 100_003
        self._env_4p.configure_state_curriculum(**cfg4)

    def state_curriculum_config(self):
        return {
            "mixed": True,
            "p_2p": self.p_2p,
            "env_2p": self._env_2p.state_curriculum_config(),
            "env_4p": self._env_4p.state_curriculum_config(),
        }

    def state_curriculum_diagnostics(self):
        d2 = self._env_2p.state_curriculum_diagnostics()
        d4 = self._env_4p.state_curriculum_diagnostics()
        merged = {"mixed": True}
        for key, value in d2.items():
            if isinstance(value, (int, float, bool, np.integer, np.floating)):
                merged[f"2p_{key}"] = value
        for key, value in d4.items():
            if isinstance(value, (int, float, bool, np.integer, np.floating)):
                merged[f"4p_{key}"] = value
        return merged

    def save_state_curriculum(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mixed": True,
            "p_2p": self.p_2p,
            "env_2p": self._env_2p._state_curriculum_buffer,
            "env_4p": self._env_4p._state_curriculum_buffer,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load_state_curriculum(self, path: str | Path) -> None:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        if not isinstance(payload, dict) or not payload.get("mixed"):
            raise TypeError(f"{path} did not contain a mixed state curriculum buffer")
        self._env_2p._state_curriculum_buffer = payload["env_2p"]
        self._env_4p._state_curriculum_buffer = payload["env_4p"]

    def maybe_apply_state_curriculum(self, num_timesteps: int = 0):
        r2 = self._env_2p.maybe_apply_state_curriculum(num_timesteps=num_timesteps)
        r4 = self._env_4p.maybe_apply_state_curriculum(num_timesteps=num_timesteps)
        if r2 is None and r4 is None:
            return None
        out = {"diagnostics": self.state_curriculum_diagnostics()}
        if r2 is not None and r4 is not None and "obs" in r2 and "obs" in r4:
            out["obs"] = np.concatenate([np.asarray(r2["obs"]), np.asarray(r4["obs"])], axis=0)
        starts2 = np.asarray((r2 or {}).get("episode_starts", np.zeros(self._n_2p, dtype=bool)), dtype=bool)
        starts4 = np.asarray((r4 or {}).get("episode_starts", np.zeros(self._n_4p, dtype=bool)), dtype=bool)
        out["episode_starts"] = np.concatenate([starts2, starts4], axis=0)
        return out

    def update_state_curriculum_after_rollout(self, advantages, *, num_timesteps: int = 0, source_generation: int = 0):
        adv = np.asarray(advantages)
        self._env_2p.update_state_curriculum_after_rollout(
            adv[:, : self._n_2p],
            num_timesteps=num_timesteps,
            source_generation=source_generation,
        )
        self._env_4p.update_state_curriculum_after_rollout(
            adv[:, self._n_2p :],
            num_timesteps=num_timesteps,
            source_generation=source_generation,
        )
        return self.state_curriculum_diagnostics()
