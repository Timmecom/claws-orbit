"""
train_self_play_aut.py — Phase-based self-play curriculum over the Rust env.

CPU runs the rollouts (thousands of envs, Rayon-parallel inside Rust).
Opponent checkpoint inference is configurable: by default it follows the
learner device, so CUDA learner + CUDA opponents + CPU rollout is used on
CUDA machines. CUDA runs PPO training.

This version:
  - Uses the vendored `sb4` (frozen stable_baselines3 subset under
    python_version/sb4/).
  - Uses `RustOrbitWarsVecEnv` directly — no SubprocVecEnv, no multiprocessing.
  - Adjusts `n_steps` automatically for the large env count.
"""
from __future__ import annotations

import argparse
import gc
import json
import hashlib
import math
import os
import random
from pathlib import Path
import sys
from typing import Any

# --------------------------------------------------------------------------
# Single-process Python-thread hygiene. Must be set before torch import.
# --------------------------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

if sys.platform == "win32":
    try:
        import psutil
        psutil.Process(os.getpid()).nice(psutil.HIGH_PRIORITY_CLASS)
    except Exception:
        pass

import torch
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

from sb4 import PPO
from sb4.common.callbacks import CallbackList, CheckpointCallback
from sb4.common.vec_env import VecMonitor, VecNormalize

from orbit_env import (
    OpponentPool,
    OrbitWarsTransformerPolicy,
    RustOrbitWarsVecEnv,
    SB3Opponent,
    resolve_opponent,
)
from mixed_vec_env import MixedNumPlayersVecEnv
from mode_logging_callback import ModeLoggingCallback


# Default reward-shaping coefficient (matches Rust SHAPING_SCALE). Phases may
# override per-phase via the `beta` key.
DEFAULT_BETA = 0.20

# Episode info-dict keys that VecMonitor should hoist into info["episode"]
# so the ModeLoggingCallback can bucket them per 2p/4p episode.
EPISODE_INFO_KEYS = (
    "mode",
    "is_success",
    "invalid_action_rate",
    "no_op_rate",
    "launches_per_step",
    "planet_captures",
    "planet_losses",
)


def iter_rust_envs(vec_env):
    """Yield each underlying `orbit_wars_rs.VectorizedOrbitWars` reachable from
    a wrapped vec env (VecNormalize → VecMonitor → MixedNumPlayersVecEnv or
    RustOrbitWarsVecEnv)."""
    raw = vec_env
    while hasattr(raw, "venv"):
        raw = raw.venv
    if isinstance(raw, MixedNumPlayersVecEnv):
        for sub in raw.sub_envs:
            yield sub.env
    elif isinstance(raw, RustOrbitWarsVecEnv):
        yield raw.env
    else:
        inner = getattr(raw, "env", None)
        if inner is not None:
            yield inner


def apply_phase_beta(vec_env, beta: float) -> None:
    for rust_env in iter_rust_envs(vec_env):
        rust_env.set_shaping_scale(float(beta))


# ==========================================================================
# Curriculum
# ==========================================================================
"""
PHASES = [
    {
        "name": "Phase 1a — Noop",
        "gen_count": 2,                                                      # 0 - 1
        "opponents": [
            "noop","noop_terrible","farthest_target","anti_starter_defender",
            "one_more_planet_shuttle","weakest_source","edge_obsessed",
            "safe_reserve_starter","center_obsessed","greedy_neutral_starter",
            "strongest_enemy_suicide","one_ship_enemy","opener"
            ],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.01,
        "target_kl": 0.02,
        "mix_opponents_per_episode": True,
        "learner_seat_mode": "random_0_1",
    },
    {
        "name": "Phase 1b — Noop",
        "gen_count": 3,                                                      # 2 - 4
        "opponents": [
            "noop","noop_terrible","farthest_target","anti_starter_defender",
            "one_more_planet_shuttle","weakest_source","edge_obsessed",
            "safe_reserve_starter","center_obsessed","greedy_neutral_starter",
            "strongest_enemy_suicide","one_ship_enemy","opener",
            "one_ship_neutral","random","multi_source_focus_starter",
            "delayed_starter_20pct_step300","anti_neutral_rusher",
            ],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.009,
        "target_kl": 0.02,
        "mix_opponents_per_episode": True,
        "learner_seat_mode": "random_0_1",
    },
    {
        "name": "Phase 1c — Noop",
        "gen_count": 6,                                                      # 5 - 10
        "opponents": [
            "noop","noop_terrible","farthest_target","anti_starter_defender",
            "one_more_planet_shuttle","weakest_source","edge_obsessed",
            "safe_reserve_starter","center_obsessed","greedy_neutral_starter",
            "strongest_enemy_suicide","one_ship_enemy","opener",
            "delayed_starter_20pct_step300","anti_neutral_rusher",
            "edge_raider","rand_starter","rand_starter_better",
            "starter","starter_20","center_controller",
            ],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.008,
        "target_kl": 0.018,
        "mix_opponents_per_episode": True,
        "learner_seat_mode": "random_0_1",
    },
        {
        "name": "Phase 1d — Noop",
        "gen_count": 8,                                                      # 11 - 18
        "opponents": [
            "noop","noop_terrible","farthest_target","anti_starter_defender",
            "one_more_planet_shuttle","weakest_source","edge_obsessed",
            "safe_reserve_starter","center_obsessed","greedy_neutral_starter",
            "strongest_enemy_suicide","one_ship_enemy","opener",
            "delayed_starter_20pct_step300","anti_neutral_rusher",
            "edge_raider","rand_starter","rand_starter_better",
            "starter","starter_20","center_controller",
            "high_prod_starter","trap_weak_source","pressure_balancer"
            ],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.007,
        "target_kl": 0.01,
        "mix_opponents_per_episode": True,
        "learner_seat_mode": "random_0_1",
    },
    # {
    #     "name": "Phase 2 — Noop +",
    #     "gen_count": 2,                                                      # 0 - 1
    #     "opponents": [
    #         "noop","noop_terrible","farthest_target","anti_starter_defender",
    #         "one_more_planet_shuttle","weakest_source","edge_obsessed",
    #         "safe_reserve_starter","center_obsessed","greedy_neutral_starter",
    #         "strongest_enemy_suicide","one_ship_enemy","opener", # New folks incoming
    #         "one_ship_neutral","random","multi_source_focus_starter",
    #         "delayed_starter_20pct_step300","anti_neutral_rusher",
    #         "edge_raider","rand_starter","rand_starter_better",
    #         "starter","starter_20","center_controller",
    #         "high_prod_starter","trap_weak_source","pressure_balancer"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    #     "mix_opponents_per_episode": True,
    #     "learner_seat_mode": "random_0_1",
    # },
    #     {
    #     "name": "Phase 3 — Noop ++",
    #     "gen_count": 5,                                                      # 0 - 1
    #     "opponents": [
    #         "one_ship_neutral","random","multi_source_focus_starter",
    #         "delayed_starter_20pct_step300","anti_neutral_rusher",
    #         "edge_raider","rand_starter","rand_starter_better",
    #         "starter","starter_20","center_controller",
    #         "high_prod_starter","trap_weak_source","pressure_balancer"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    #     "mix_opponents_per_episode": True,
    #     "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 2 — League of Fools",
    #     "gen_count": 20,                                                      # 2 - 11, 14 - 25 ##, 26 - 37, 38 - 49
    #     "opponents": [
    #         "noop", "noop_terrible", "center_obsessed", 
    #         "one_more_planet_shuttle", "one_ship_enemy", "center_obsessed", 
    #         "strongest_enemy_suicide", "delayed_starter_5pct_step200", 
    #         "starter", "starter"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "Phase 3 — League of Second-class Degenerates",
    #     "gen_count": 18, # 25 - 44
    #     "opponents": [
    #         "starter","one_ship_enemy", "rand_starter", "rand_starter_better", "weakest_source",
    #         "one_ship_neutral", "strongest_enemy_suicide",
    #         "farthest_target", "opener", "starter"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "Phase 4 — Starter Crusher",
    #     "gen_count": 6,   # 45 - 52
    #     "opponents": ["starter","starter","strongest_enemy_suicide"],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.015,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "Phase 5 — Starter Crusher + Others",
    #     "gen_count": 12,   # 45 - 52
    #     "opponents": ["starter","center_obsessed","starter","one_ship_neutral"],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
    {
        "name": "Phase 3a — Division 2 - 2p",
        "gen_count": 12,    # 19 - 30
        "opponents": [
            {
                "type": "self_pool",
                "latest_weight": -0.,

                "recent_k": 8,
                "recent_weight": -0.,

                "rule_agents": ["starter","starter_20","center_controller",
            "high_prod_starter","trap_weak_source","pressure_balancer"],
                "rule_weight": 0.3,

                "best_model_path": "rl/checkpoints/training_stage_1/smoke4__0.zip",
                "best_weight": -0.,

                "promoted_models": [
                    "rl/checkpoints/training_stage_1/smoke2_11.zip",
                    "rl/checkpoints/training_stage_1/smoke3__13.zip",
                    "rl/checkpoints/training_stage_1/smoke3__14.zip",
                    "rl/checkpoints/training_stage_1/smoke4__0.zip",
                    "rl/checkpoints/training_stage_1/smoke4__7.zip",
                    "rl/checkpoints/training_stage_1/smoke5__11.zip",
                    "rl/checkpoints/training_stage_1/smoke5__12.zip"
                    ],
                "promoted_weight": 0.7,
            }
        ],
        "num_players": 2,
        "log_std_init": None,
        "ent_coef": 0.007,
        "target_kl": 0.01,
    },
    {
        "name": "Phase 3b — Division 2 - 4p",
        "gen_count": 12,    # 31 - 42
        "opponents": [
            {
                "type": "self_pool",
                "latest_weight": -0.,

                "recent_k": 8,
                "recent_weight": -0.,

                "rule_agents": ["starter","starter_20","center_controller",
            "high_prod_starter","trap_weak_source","pressure_balancer"],
                "rule_weight": 0.25,

                "best_model_path": "rl/checkpoints/training_stage_1/smoke4__0.zip",
                "best_weight": -0.,

                "promoted_models": [
                    "rl/checkpoints/training_stage_1/smoke2_11.zip",
                    "rl/checkpoints/training_stage_1/smoke3__13.zip",
                    "rl/checkpoints/training_stage_1/smoke3__14.zip",
                    "rl/checkpoints/training_stage_1/smoke4__0.zip",
                    "rl/checkpoints/training_stage_1/smoke4__7.zip",
                    "rl/checkpoints/training_stage_1/smoke5__11.zip",
                    "rl/checkpoints/training_stage_1/smoke5__12.zip"
                    ],
                "promoted_weight": 0.75,
            }
        ],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.007,
        "target_kl": 0.01,
    },

]
"""

OPPS = [
    # "rl/checkpoints/training_stage_1/smoke2_11.zip",
    # "rl/checkpoints/training_stage_1/smoke3__13.zip",
    # "rl/checkpoints/training_stage_1/smoke3__14.zip",
    # "rl/checkpoints/training_stage_1/smoke4__0.zip",
    # "rl/checkpoints/training_stage_1/smoke4__7.zip",
    # "rl/checkpoints/training_stage_1/smoke5__11.zip",
    # "rl/checkpoints/training_stage_1/smoke5__12.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v212.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v218.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v219.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v220.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v221.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v222.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v224.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v225.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v226.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v227.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v228.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v229.zip",
    # "experiments/run_v2_2026-05-01/checkpoints/run_v24.zip",
    # "rl/checkpoints/training_stage_1/smoke6__2.zip",
    # "rl/checkpoints/training_stage_1/smoke5__30.zip",
    # "rl/checkpoints/training_stage_1/smoke5__28.zip",
    # "rl/checkpoints/training_stage_1/smoke5__39.zip",
    # "rl/checkpoints/training_stage_1/smoke5__40.zip",
    # "rl/checkpoints/training_stage_1/smoke5__42.zip",

    # "rl/checkpoints/training_stage_1/smoke7__0.zip",
    # "rl/checkpoints/training_stage_1/smoke7__1.zip",
    # "rl/checkpoints/training_stage_1/smoke7__10.zip",
    # "rl/checkpoints/training_stage_1/smoke7__11.zip",
    # "rl/checkpoints/training_stage_1/smoke7__12.zip",
    # "rl/checkpoints/training_stage_1/smoke7__13.zip",
    # "rl/checkpoints/training_stage_1/smoke7__14.zip",#
    # "rl/checkpoints/training_stage_1/smoke7__15.zip",#
    "rl/checkpoints/training_stage_1/smoke7__16.zip",
    # "rl/checkpoints/training_stage_1/smoke7__17.zip",#
    "rl/checkpoints/training_stage_1/smoke7__18.zip",
    # "rl/checkpoints/training_stage_1/smoke7__19.zip",
    # "rl/checkpoints/training_stage_1/smoke7__2.zip",
    # "rl/checkpoints/training_stage_1/smoke7__20.zip",
    # "rl/checkpoints/training_stage_1/smoke7__21.zip",#
    # "rl/checkpoints/training_stage_1/smoke7__3.zip",
    # "rl/checkpoints/training_stage_1/smoke7__4.zip",
    # "rl/checkpoints/training_stage_1/smoke7__5.zip",
    # "rl/checkpoints/training_stage_1/smoke7__6.zip",
    # "rl/checkpoints/training_stage_1/smoke7__7.zip",
    # "rl/checkpoints/training_stage_1/smoke7__8.zip",
    # "rl/checkpoints/training_stage_1/smoke7__9.zip",#
    "rl/checkpoints/training_stage_1/smoke9__13.zip",
    "rl/checkpoints/training_stage_1/smoke9__16.zip",
    "rl/checkpoints/training_stage_1/smoke9__18.zip",
    "rl/checkpoints/training_stage_1/smoke9__13.zip",
    "rl/checkpoints/training_stage_1/smoke9__16.zip",
    "rl/checkpoints/training_stage_1/smoke9__27.zip",
]

# Filter out OPPS entries whose checkpoint file is missing on this machine,
# then auto-extend with locally-available .zip checkpoints so we don't end up
# with zero RL opponents when the upstream OPPS list points at unavailable
# files (e.g. smoke9__13.zip on a host that hasn't trained smoke9 yet).
import glob as _glob

_orig_opps_count = len(OPPS)
OPPS = [p for p in OPPS if Path(p).is_file()]
_dropped_opps = _orig_opps_count - len(OPPS)
if _dropped_opps:
    print(f"[opps-filter] dropped {_dropped_opps}/{_orig_opps_count} missing checkpoint paths "
          f"(kept {len(OPPS)})")

if not OPPS:
    _local_pools = [
        "rl/checkpoints/training_stage_1/smoke*.zip",
        "experiments/run_v2_2026-05-01/checkpoints/run_v*.zip",
    ]
    found: list[str] = []
    for pat in _local_pools:
        for p in sorted(_glob.glob(pat)):
            # Skip our own resume checkpoints to avoid self-promotion loops.
            if "_resumeckpt_" in p:
                continue
            found.append(p)
    if found:
        OPPS = found
        print(f"[opps-autofill] no checkpoints from upstream OPPS exist locally; "
              f"falling back to {len(OPPS)} discovered checkpoints in "
              f"rl/checkpoints/training_stage_1 + experiments/")


PHASES = [
    {
        "name": "Grinding",
        "gen_count": 1,    # 19 - 30
        "opponents": [
            {
                "type": "self_pool",
                "latest_weight": -0.,

                "recent_k": 8,
                "recent_weight": -0.,

                "rule_agents": ["starter_20","center_controller",
            "high_prod_starter","trap_weak_source","pressure_balancer"],
                "rule_weight": 0.15,

                "best_model_path": "rl/checkpoints/training_stage_1/smoke4__0.zip",
                "best_weight": -0.,

                "promoted_models": OPPS,
                "promoted_weight": 0.8,
            }
        ],
        "num_players": 4,
        "p_2p": 0.58,
        "beta": 0.03,
        "log_std_init": None,
        "ent_coef": 0.005,
        "target_kl": 0.005,
    },
    # {
    #     "name": "Phase 3b — Division 2 - 4p",
    #     "gen_count": 1,    # 31 - 42
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.,

    #             "recent_k": 8,
    #             "recent_weight": -0.,

    #             "rule_agents": ["starter","starter_20","center_controller",
    #         "high_prod_starter","trap_weak_source","pressure_balancer"],
    #             "rule_weight": 0.15,

    #             "best_model_path": "rl/checkpoints/training_stage_1/smoke4__0.zip",
    #             "best_weight": -0.,

    #             "promoted_models": OPPS,
    #             "promoted_weight": 0.85,
    #         }
    #     ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.005,
    #     "target_kl": 0.01,
    # },
]*96

STEPS_PER_GEN = 2_000_000
SELF_PLAY_FALLBACK = "random"

TRANSFORMER_KWARGS = dict(
    d_model=64,
    nhead=4,
    num_layers=2,
    dropout=0.0,
    log_std_min=-4.0,
    log_std_max=0.0,
)


# ==========================================================================
# Helpers
# ==========================================================================
def checkpoint_metadata_path(model_path: str) -> Path:
    path = Path(model_path)
    return path.with_suffix(path.suffix + ".meta.json")


def write_checkpoint_metadata(model_path: str, metadata: dict) -> None:
    meta_path = checkpoint_metadata_path(model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def read_checkpoint_metadata(model_path: str) -> dict[str, Any] | None:
    meta_path = checkpoint_metadata_path(model_path)
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None


class MetadataCheckpointCallback(CheckpointCallback):
    def __init__(self, metadata_factory, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metadata_factory = metadata_factory

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = self._checkpoint_path(extension="zip")
            self.model.save(model_path)
            write_checkpoint_metadata(model_path, self.metadata_factory(self.num_timesteps, "periodic"))
            if self.verbose >= 2:
                print(f"Saving model checkpoint to {model_path}")
        return True


def summarize_opponent_spec(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        spec_type = spec.get("type", "dict")
        if spec_type == "self_pool":
            return f"self_pool[k={spec.get('recent_k', 0)}]"
        return spec_type
    return repr(spec)


def summarize_opponent_specs(specs: list[Any]) -> str:
    labels = [summarize_opponent_spec(spec) for spec in specs]
    return "pool[" + ", ".join(labels) + "]"


def build_gen_schedule(phases):
    schedule = []
    for phase_idx, phase in enumerate(phases):
        opps = phase["opponents"]
        std_val = phase.get("log_std_init")
        ent_coef = phase.get("ent_coef", 0.0)
        target_kl = phase.get("target_kl", None)
        num_players = phase.get("num_players", 2)
        if num_players not in (2, 4, "both"):
            raise ValueError(
                f"num_players must be 2, 4, or 'both' in phase {phase['name']!r}, got {num_players!r}"
            )
        p_2p = phase.get("p_2p")
        if num_players == "both":
            if p_2p is None:
                raise ValueError(
                    f"phase {phase['name']!r} sets num_players='both' but is missing p_2p"
                )
            p_2p = float(p_2p)
            if not (0.0 < p_2p < 1.0):
                raise ValueError(
                    f"p_2p must be in (0, 1) in phase {phase['name']!r}, got {p_2p}"
                )
        beta = float(phase.get("beta", DEFAULT_BETA))
        mix_opponents_per_episode = bool(phase.get("mix_opponents_per_episode", False))
        learner_seat_mode = str(phase.get("learner_seat_mode", "fixed_0"))
        if learner_seat_mode not in {"fixed_0", "random_0_1"}:
            raise ValueError(
                f"Unknown learner_seat_mode {learner_seat_mode!r} in phase {phase['name']!r}"
            )
        if learner_seat_mode == "random_0_1" and num_players == 2:
            raise ValueError(
                f"learner_seat_mode='random_0_1' is not valid for num_players=2 in phase {phase['name']!r}"
            )
        for local_gen in range(phase["gen_count"]):
            if mix_opponents_per_episode:
                opponent_spec = None
                opponent_specs = list(opps)
                opponent_label = summarize_opponent_specs(opponent_specs)
                opponent_mode = "mixed_phase_pool"
            else:
                opponent_spec = opps[local_gen % len(opps)]
                opponent_specs = [opponent_spec]
                opponent_label = summarize_opponent_spec(opponent_spec)
                if isinstance(opponent_spec, dict) and opponent_spec.get("type") == "self_pool":
                    opponent_mode = "self_pool"
                else:
                    opponent_mode = "fixed"
            schedule.append({
                "phase_idx": phase_idx,
                "phase_name": phase["name"],
                "opponent_spec": opponent_spec,
                "opponent_specs": opponent_specs,
                "opponent_label": opponent_label,
                "opponent_mode": opponent_mode,
                "num_players": num_players,
                "p_2p": p_2p,
                "beta": beta,
                "mix_opponents_per_episode": mix_opponents_per_episode,
                "learner_seat_mode": learner_seat_mode,
                "apply_std_init": (local_gen == 0 and std_val is not None),
                "log_std_init": std_val,
                "ent_coef": ent_coef,
                "target_kl": target_kl,
            })
    return schedule


def apply_std_override(model, std_value: float):
    with torch.no_grad():
        model.policy.log_std.fill_(math.log(std_value))
    if model.policy.optimizer is not None:
        for group in model.policy.optimizer.param_groups:
            for p in group["params"]:
                if p is model.policy.log_std:
                    state = model.policy.optimizer.state[p]
                    if state:
                        state["exp_avg"].zero_()
                        state["exp_avg_sq"].zero_()
    print(f"  [std override] std forced to {std_value:.4f}  (log_std = {math.log(std_value):.4f})")


def canonical_spec_key(spec: Any) -> str:
    if isinstance(spec, str):
        if spec.endswith((".zip", ".pt", ".onnx")):
            return str(Path(spec).resolve())
        return f"rule:{spec}"
    return json.dumps(spec, sort_keys=True)


def pool_member_key(spec: Any, deterministic: bool = False) -> str:
    return f"{canonical_spec_key(spec)}|det={int(bool(deterministic))}"


def collect_prior_checkpoints(save_dir: str, run_name: str, before_generation: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    save_path = Path(save_dir)
    if not save_path.is_dir():
        return records

    for meta_path in save_path.glob("*.zip.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        model_path = meta_path.with_suffix("").with_suffix("")
        if not model_path.is_file():
            continue
        if meta.get("run_name") != run_name:
            continue
        generation = int(meta.get("generation", -1))
        if generation >= before_generation:
            continue

        total_timesteps = int(meta.get("total_timesteps", 0))
        kind = str(meta.get("checkpoint_kind", "unknown"))
        records.append({
            "path": str(model_path.resolve()),
            "generation": generation,
            "total_timesteps": total_timesteps,
            "kind": kind,
        })

    records.sort(key=lambda r: (r["generation"], r["total_timesteps"], 1 if r["kind"] == "final" else 0), reverse=True)
    return records


def add_pool_member(
    pool_members: dict[str, dict[str, Any]],
    spec: Any,
    raw_weight: float,
    source: str,
    *,
    deterministic: bool = False,
):
    if raw_weight <= 0:
        return
    key = pool_member_key(spec, deterministic=deterministic)
    entry = pool_members.get(key)
    if entry is None:
        pool_members[key] = {
            "spec": spec,
            "label": summarize_opponent_spec(spec),
            "raw_weight": float(raw_weight),
            "sources": [source],
            "deterministic": bool(deterministic),
        }
    else:
        entry["raw_weight"] += float(raw_weight)
        entry["sources"].append(source)


def _materialize_pool_entries(pool_members: dict[str, dict[str, Any]], *, device: torch.device) -> list[dict[str, Any]]:
    entries = []
    total = sum(member["raw_weight"] for member in pool_members.values())
    checkpoint_labels: list[str] = []
    for member in pool_members.values():
        spec = member["spec"]
        deterministic = bool(member.get("deterministic", False))
        if isinstance(spec, str) and spec.endswith((".zip", ".pt")):
            opponent = SB3Opponent(spec, device=device, deterministic=deterministic)
            checkpoint_labels.append(member["label"])
        else:
            opponent = resolve_opponent(spec)
        entries.append({
            "label": member["label"],
            "opponent": opponent,
            "weight": member["raw_weight"] / total,
            "sources": member["sources"],
            "deterministic": deterministic,
        })
    print(f"  [self-pool] RL checkpoint opponents on {device}: {len(checkpoint_labels)}")
    for label in checkpoint_labels:
        print(f"    * {label}")
    return entries


def _log_pool_entries(header: str, entries: list[dict[str, Any]]) -> None:
    print(header)
    for entry in sorted(entries, key=lambda e: e["weight"], reverse=True):
        source_str = ",".join(entry["sources"])
        suffix = " deterministic" if entry.get("deterministic") else ""
        print(
            f"    - {entry['label']:<45} weight={entry['weight']:.3f}  "
            f"from={source_str}{suffix}"
        )


def log_cuda_memory(stage: str, *, device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    allocated_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    reserved_gb = torch.cuda.memory_reserved(device) / (1024 ** 3)
    print(
        f"  [cuda mem] {stage}: allocated={allocated_gb:.2f} GiB  "
        f"reserved={reserved_gb:.2f} GiB"
    )


def cleanup_generation_resources(
    env: Any | None,
    opponent_fn: Any | None,
    *,
    device: torch.device,
    generation: int,
) -> None:
    if env is not None:
        env.close()
    
    if opponent_fn is not None:
        close_fn = getattr(opponent_fn, "close", None)
        if callable(close_fn):
            close_fn()
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_cuda_memory(f"gen {generation} after cleanup", device=device)



def _stable_generation_seed(base_seed: int, generation: int, source_prefix: str) -> int:
    payload = f"{base_seed}:{generation}:{source_prefix}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def sample_promoted_models_for_generation(
    promoted_models: list[Any],
    *,
    promoted_sample_k: int,
    promoted_sample_seed: int,
    current_generation: int,
    source_prefix: str,
) -> list[Any]:
    """Sample a stable random subset of promoted checkpoint opponents per generation.

    promoted_sample_k <= 0 means keep the full promoted model list.
    The total promoted weight is preserved; only the number of active promoted
    checkpoint models changes. This avoids many tiny CUDA batches when OPPS is large.
    """
    models = list(promoted_models)
    if promoted_sample_k <= 0 or len(models) <= promoted_sample_k:
        return models
    rng = random.Random(_stable_generation_seed(promoted_sample_seed, current_generation, source_prefix))
    return rng.sample(models, promoted_sample_k)


def collect_self_pool_members(
    pool_members: dict[str, dict[str, Any]],
    *,
    pool_spec: dict[str, Any],
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    raw_weight: float = 1.0,
    source_prefix: str = "self_pool",
    promoted_sample_k: int = 0,
    promoted_sample_seed: int = 0,
) -> None:
    if raw_weight <= 0:
        return

    latest_weight = float(pool_spec.get("latest_weight", 0.0))
    best_model_path = pool_spec.get("best_model_path")
    best_weight = float(pool_spec.get("best_weight", 0.0))
    promoted_models = list(pool_spec.get("promoted_models", []))
    promoted_weight = float(pool_spec.get("promoted_weight", 0.0))
    rule_agents = list(pool_spec.get("rule_agents", []))
    rule_weight = float(pool_spec.get("rule_weight", 0.0))
    recent_k = int(pool_spec.get("recent_k", 0) or 0)
    recent_weight = float(pool_spec.get("recent_weight", 0.0))
    deterministic = bool(pool_spec.get("deterministic", False))

    if latest_model_path is not None and latest_weight > 0:
        add_pool_member(
            pool_members,
            str(Path(latest_model_path).resolve()),
            raw_weight * latest_weight,
            f"{source_prefix}:latest",
            deterministic=deterministic,
        )

    if best_model_path and best_weight > 0:
        add_pool_member(
            pool_members,
            str(Path(best_model_path).resolve()),
            raw_weight * best_weight,
            f"{source_prefix}:best",
            deterministic=deterministic,
        )

    if promoted_models and promoted_weight > 0:
        selected_promoted_models = sample_promoted_models_for_generation(
            promoted_models,
            promoted_sample_k=promoted_sample_k,
            promoted_sample_seed=promoted_sample_seed,
            current_generation=current_generation,
            source_prefix=source_prefix,
        )
        if not selected_promoted_models:
            raise ValueError("promoted_models was non-empty but sampling produced an empty list")
        if len(selected_promoted_models) != len(promoted_models):
            print(
                f"  [self-pool] promoted sample for {source_prefix}: "
                f"{len(selected_promoted_models)}/{len(promoted_models)} "
                f"models (gen={current_generation}, seed={promoted_sample_seed})"
            )
        each = raw_weight * promoted_weight / len(selected_promoted_models)
        promoted_source = f"{source_prefix}:promoted[{len(selected_promoted_models)}/{len(promoted_models)}]"
        for spec in selected_promoted_models:
            normalized_spec = (
                str(Path(spec).resolve())
                if isinstance(spec, str) and spec.endswith((".zip", ".pt", ".onnx"))
                else spec
            )
            add_pool_member(
                pool_members,
                normalized_spec,
                each,
                promoted_source,
                deterministic=deterministic,
            )

    if rule_agents and rule_weight > 0:
        each = raw_weight * rule_weight / len(rule_agents)
        for spec in rule_agents:
            add_pool_member(
                pool_members,
                spec,
                each,
                f"{source_prefix}:rule",
                deterministic=deterministic,
            )

    if recent_k > 0 and recent_weight > 0:
        prior = collect_prior_checkpoints(
            save_dir=save_dir,
            run_name=run_name,
            before_generation=current_generation,
        )
        existing = set(pool_members.keys())
        chosen_specs: list[str] = []
        for record in prior:
            key = pool_member_key(record["path"], deterministic=deterministic)
            if key in existing:
                continue
            chosen_specs.append(record["path"])
            existing.add(key)
            if len(chosen_specs) >= recent_k:
                break
        if chosen_specs:
            each = raw_weight * recent_weight / len(chosen_specs)
            for spec in chosen_specs:
                add_pool_member(
                    pool_members,
                    spec,
                    each,
                    f"{source_prefix}:recent",
                    deterministic=deterministic,
                )


def build_self_pool_from_spec(
    *,
    pool_spec: dict[str, Any],
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    device: torch.device,
    promoted_sample_k: int = 0,
    promoted_sample_seed: int = 0,
):
    pool_members: dict[str, dict[str, Any]] = {}
    collect_self_pool_members(
        pool_members,
        pool_spec=pool_spec,
        latest_model_path=latest_model_path,
        current_generation=current_generation,
        save_dir=save_dir,
        run_name=run_name,
        promoted_sample_k=promoted_sample_k,
        promoted_sample_seed=promoted_sample_seed,
    )

    if not pool_members:
        fallback_spec = str(Path(latest_model_path).resolve()) if latest_model_path else SELF_PLAY_FALLBACK
        print(f"  [self-pool] no valid members — falling back to {fallback_spec!r}")
        return resolve_opponent(fallback_spec)

    print(f"  [self-pool] materializing {len(pool_members)} unique members for generation {current_generation}")
    for member in pool_members.values():
        print(f"    candidate: {member['label']}  sources={','.join(member['sources'])}")
    entries = _materialize_pool_entries(pool_members, device=device)
    _log_pool_entries("  [self-pool] members:", entries)
    return OpponentPool(entries)


def build_phase_opponent_pool(
    *,
    opponent_specs: list[Any],
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    device: torch.device,
    promoted_sample_k: int = 0,
    promoted_sample_seed: int = 0,
):
    pool_members: dict[str, dict[str, Any]] = {}
    for idx, spec in enumerate(opponent_specs):
        source_prefix = f"phase[{idx}]"
        if spec == "self":
            resolved_spec = str(Path(latest_model_path).resolve()) if latest_model_path else SELF_PLAY_FALLBACK
            add_pool_member(pool_members, resolved_spec, 1.0, source_prefix)
        elif isinstance(spec, dict):
            spec_type = spec.get("type")
            if spec_type != "self_pool":
                raise ValueError(f"Unknown opponent dict spec type in mixed phase: {spec_type!r}")
            collect_self_pool_members(
                pool_members,
                pool_spec=spec,
                latest_model_path=latest_model_path,
                current_generation=current_generation,
                save_dir=save_dir,
                run_name=run_name,
                raw_weight=1.0,
                source_prefix=source_prefix,
                promoted_sample_k=promoted_sample_k,
                promoted_sample_seed=promoted_sample_seed,
            )
        else:
            add_pool_member(pool_members, spec, 1.0, source_prefix)

    if not pool_members:
        raise ValueError("Mixed-opponent phase produced an empty opponent pool")

    print(f"  [phase-opponent-pool] materializing {len(pool_members)} unique members for generation {current_generation}")
    for member in pool_members.values():
        print(f"    candidate: {member['label']}  sources={','.join(member['sources'])}")
    entries = _materialize_pool_entries(pool_members, device=device)
    _log_pool_entries("  [phase-opponent-pool] members:", entries)
    return OpponentPool(entries)


def resolve_gen_opponent(
    opponent_spec: Any,
    *,
    opponent_specs: list[Any] | None,
    mix_opponents_per_episode: bool,
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    device: torch.device,
    promoted_sample_k: int = 0,
    promoted_sample_seed: int = 0,
):
    """Returns a callable opponent_fn for RustOrbitWarsVecEnv."""
    if mix_opponents_per_episode:
        return build_phase_opponent_pool(
            opponent_specs=list(opponent_specs or []),
            latest_model_path=latest_model_path,
            current_generation=current_generation,
            save_dir=save_dir,
            run_name=run_name,
            device=device,
            promoted_sample_k=promoted_sample_k,
            promoted_sample_seed=promoted_sample_seed,
        )

    if opponent_spec == "self":
        if latest_model_path is None:
            print(f"  [self-play] no checkpoint yet — falling back to {SELF_PLAY_FALLBACK!r}")
            return resolve_opponent(SELF_PLAY_FALLBACK)
        print(f"  [self-play] opponent ← {latest_model_path}")
        return SB3Opponent(latest_model_path, device=device)

    if isinstance(opponent_spec, dict):
        spec_type = opponent_spec.get("type")
        if spec_type == "self_pool":
            return build_self_pool_from_spec(
                pool_spec=opponent_spec,
                latest_model_path=latest_model_path,
                current_generation=current_generation,
                save_dir=save_dir,
                run_name=run_name,
                device=device,
                promoted_sample_k=promoted_sample_k,
                promoted_sample_seed=promoted_sample_seed,
            )
        raise ValueError(f"Unknown opponent dict spec type: {spec_type!r}")

    return resolve_opponent(opponent_spec)


def build_checkpoint_metadata(
    *,
    run_name: str,
    generation: int,
    phase_index: int,
    phase_name: str,
    opponent_tag: str,
    opponent_mode: str,
    learner_seat_mode: str,
    num_players: int,
    total_timesteps: int,
    checkpoint_kind: str,
) -> dict:
    return {
        "run_name": run_name,
        "generation": int(generation),
        "phase_index": int(phase_index),
        "phase_name": str(phase_name),
        "opponent_tag": str(opponent_tag),
        "opponent_mode": str(opponent_mode),
        "learner_seat_mode": str(learner_seat_mode),
        "num_players": num_players if isinstance(num_players, str) else int(num_players),
        "total_timesteps": int(total_timesteps),
        "checkpoint_kind": str(checkpoint_kind),
        "recommended_policy_mode": "stochastic",
        "source": "python_version/train_self_play_aut.py",
    }




def resolve_torch_device(device_name: str, *, learner_device: torch.device) -> torch.device:
    name = str(device_name).strip().lower()
    if name in {"auto", "learner", "same"}:
        return learner_device
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"  [device] requested opponent device {device_name!r} but CUDA is unavailable; using CPU")
        return torch.device("cpu")
    return torch.device(device_name)

# ==========================================================================
# Main
# ==========================================================================
def main():
    gen_schedule = build_gen_schedule(PHASES)
    total_gens = len(gen_schedule)

    parser = argparse.ArgumentParser(
        description="Self-play curriculum over Rust OrbitWars (transformer policy)."
    )
    parser.add_argument("--run-name", type=str, default="self_play__")
    parser.add_argument("--total-timesteps", type=int, default=STEPS_PER_GEN)
    parser.add_argument("--num-envs", type=int, default=128,
                        help="Parallel Rust envs. Rollouts run on CPU via Rayon.")
    parser.add_argument("--num-players", type=int, default=2,
                        help="Agents per env (2 or 4).")
    parser.add_argument("--load-model", type=str, default=None)
    parser.add_argument("--start-gen", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=0,
                        help="PPO n_steps. 0 = auto (target ~65k transitions).")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--checkpoints-per-gen", type=int, default=10)
    parser.add_argument("--save-dir", type=str, default="rl/checkpoints/training_stage_1")
    parser.add_argument("--log-dir", type=str, default="rl/tensorboard")
    parser.add_argument("--opponent-device", type=str, default="auto",
                        help="Device for checkpoint opponents: auto/learner/same, cpu, cuda, cuda:0. Default auto = learner device.")
    parser.add_argument("--promoted-sample-k", type=int, default=8,
                        help="Randomly sample this many promoted checkpoint models per generation. 0 = use all promoted models.")
    parser.add_argument("--promoted-sample-seed", type=int, default=1337,
                        help="Base seed for deterministic per-generation promoted checkpoint sampling.")
    args = parser.parse_args()

    if args.start_gen >= total_gens:
        raise ValueError(f"--start-gen {args.start_gen} >= total generations {total_gens}")
    if args.checkpoints_per_gen <= 0:
        raise ValueError("--checkpoints-per-gen must be >= 1")
    if args.promoted_sample_k < 0:
        raise ValueError("--promoted-sample-k must be >= 0; use 0 to keep all promoted models")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opponent_device = resolve_torch_device(args.opponent_device, learner_device=device)
    auto_n_steps = max(500, 65536 // max(args.num_envs, 1)) if args.n_steps <= 0 else args.n_steps
    # auto_n_steps = 300

    print("=" * 68)
    print(f"  PyTorch device : {device.type.upper()}")
    if device.type == "cuda":
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
    print(f"  Envs           : {args.num_envs}  (default num_players={args.num_players}, overriden per phase)")
    print(f"  Rollout device : CPU (Rayon inside Rust + opponent on {opponent_device.type.upper()})")
    print(f"  n_steps        : {auto_n_steps}  (rollout = {args.num_envs * auto_n_steps:,} transitions)")
    print(f"  batch_size     : {args.batch_size}")
    print(f"  promoted sample: k={args.promoted_sample_k}  seed={args.promoted_sample_seed}  (0 = all)")
    print(f"  total_timesteps: {args.total_timesteps:,}")
    print(f"  checkpoints/gen: {args.checkpoints_per_gen}")
    print(f"  total gens     : {total_gens}  (start={args.start_gen})")
    print("=" * 68)
    print("  Generation schedule:")
    for g, s in enumerate(gen_schedule):
        mark = "  <--" if g == args.start_gen else ""
        print(f"    gen {g:>3}  |  {s['phase_name']:<28}  "
              f"opp={s['opponent_label']!r:<22}  mode={s['opponent_mode']:<16}  "
              f"seat={s['learner_seat_mode']:<10}  p={s['num_players']}  "
              f"ent={s['ent_coef']}  kl={s['target_kl']}{mark}")
    print("=" * 68)

    os.makedirs(args.save_dir, exist_ok=True)
    log_dir = os.path.join(args.log_dir, args.run_name)

    latest_model_path = None
    if args.load_model:
        latest_model_path = args.load_model
        if not os.path.isfile(latest_model_path):
            raise FileNotFoundError(f"--load-model missing: {latest_model_path}")
    elif args.start_gen > 0:
        latest_model_path = os.path.join(args.save_dir, f"{args.run_name}{args.start_gen - 1}.zip")
        if not os.path.isfile(latest_model_path):
            raise FileNotFoundError(f"resume checkpoint missing: {latest_model_path}")

    model = None

    env = None
    opponent_fn = None
    for gen in range(args.start_gen, total_gens):
        sched = gen_schedule[gen]

        print("\n" + "=" * 68)
        print(f"  GEN {gen:>3}  |  {sched['phase_name']}")
        print(f"  Opponent    : {sched['opponent_label']!r}")
        print(f"  Opp Mode    : {sched['opponent_mode']}")
        print(f"  Learner Seat: {sched['learner_seat_mode']}")
        print(f"  Num Players : {sched['num_players']}")
        print(f"  ent_coef    : {sched['ent_coef']}")
        print(f"  target_kl   : {sched['target_kl']}")
        print(f"{'=' * 68}")

        log_cuda_memory(f"gen {gen} before pool build", device=device)
        seed_base = gen * args.num_envs * 100

        if sched["num_players"] == "both":
            # Build a fresh opponent_fn for each sub-env (2p and 4p) since
            # opponent pools embed per-env assignment state.
            def _make_subenv(num_players: int, n_envs: int, seed: int):
                opp_fn = resolve_gen_opponent(
                    sched["opponent_spec"],
                    opponent_specs=sched["opponent_specs"],
                    mix_opponents_per_episode=sched["mix_opponents_per_episode"],
                    latest_model_path=latest_model_path,
                    current_generation=gen,
                    save_dir=args.save_dir,
                    run_name=args.run_name,
                    device=opponent_device,
                    promoted_sample_k=args.promoted_sample_k,
                    promoted_sample_seed=args.promoted_sample_seed,
                )
                # 2p sub-env can only use fixed_0 seat mode.
                seat_mode = "fixed_0" if num_players == 2 else sched["learner_seat_mode"]
                return RustOrbitWarsVecEnv(
                    num_envs=n_envs,
                    num_players=num_players,
                    opponent_fn=opp_fn,
                    seed=seed,
                    auto_reset=True,
                    learner_seat_mode=seat_mode,
                )

            vec = MixedNumPlayersVecEnv(
                num_envs=args.num_envs,
                p_2p=sched["p_2p"],
                seed=seed_base,
                build_subenv=_make_subenv,
            )
            # Sub-env opponent_fns are owned (and closed) by each
            # RustOrbitWarsVecEnv → MixedNumPlayersVecEnv.close() chain.
            opponent_fn = None
        else:
            opponent_fn = resolve_gen_opponent(
                sched["opponent_spec"],
                opponent_specs=sched["opponent_specs"],
                mix_opponents_per_episode=sched["mix_opponents_per_episode"],
                latest_model_path=latest_model_path,
                current_generation=gen,
                save_dir=args.save_dir,
                run_name=args.run_name,
                device=opponent_device,
                promoted_sample_k=args.promoted_sample_k,
                promoted_sample_seed=args.promoted_sample_seed,
            )
            vec = RustOrbitWarsVecEnv(
                num_envs=args.num_envs,
                num_players=sched["num_players"],
                opponent_fn=opponent_fn,
                seed=seed_base,
                auto_reset=True,
                learner_seat_mode=sched["learner_seat_mode"],
            )
        log_cuda_memory(f"gen {gen} after pool build", device=device)

        env = VecMonitor(vec, info_keywords=EPISODE_INFO_KEYS)
        # Obs is already in [-1, 1] (Rust normalizes); only standardise the
        # reward variance. `gamma` here MUST match the PPO discount used
        # below so the running return discount is consistent.
        env = VecNormalize(
            env,
            norm_obs=False,
            norm_reward=True,
            clip_reward=10.0,
            gamma=0.995,
        )

        # Apply per-phase reward-shaping coefficient before any rollout starts.
        apply_phase_beta(env, sched["beta"])
        print(f"  [phase] shaping beta = {sched['beta']:.4f}")

        if model is None:
            phase_std = sched["log_std_init"]
            log_std_init = math.log(phase_std) if phase_std is not None else 0.0
            ppo_kwargs = dict(
                policy=OrbitWarsTransformerPolicy,
                env=env,
                device=device,
                verbose=1,
                tensorboard_log=log_dir,
                learning_rate=args.learning_rate,
                n_steps=auto_n_steps,
                batch_size=args.batch_size,
                n_epochs=3,
                gamma=0.995,
                gae_lambda=0.95,
                clip_range=0.15,
                clip_range_vf=None,
                normalize_advantage=True,
                ent_coef=sched["ent_coef"],
                policy_kwargs={**TRANSFORMER_KWARGS},
            )
            if sched["target_kl"] is not None:
                ppo_kwargs["target_kl"] = sched["target_kl"]
            if latest_model_path is not None:
                # Warm-start: build fresh PPO with current env, then transfer
                # only the policy weights from the saved checkpoint. This lets
                # us load a ckpt that was trained with a different num_envs.
                print(f"  [load model] Initializing from {latest_model_path}")
                fresh_model = PPO(**ppo_kwargs)
                old_model = PPO.load(
                    latest_model_path,
                    env=None,
                    device=torch.device("cpu"),
                    custom_objects={
                        "learning_rate": args.learning_rate,
                        "n_steps": 1,
                        "n_envs": 1,
                    },
                )
                fresh_model.policy.load_state_dict(old_model.policy.state_dict())
                del old_model
                gc.collect()
                model = fresh_model
            else:
                model = PPO(**ppo_kwargs)
            # model = PPO(**ppo_kwargs)
        else:
            model.set_env(env)
            model.ent_coef = sched["ent_coef"]
            model.target_kl = sched["target_kl"]

            if sched["apply_std_init"]:
                apply_std_override(model, sched["log_std_init"])

        metadata_factory = lambda num_timesteps, checkpoint_kind, sched=sched, gen=gen: build_checkpoint_metadata(
            run_name=args.run_name,
            generation=gen,
            phase_index=sched["phase_idx"],
            phase_name=sched["phase_name"],
            opponent_tag=sched["opponent_label"],
            opponent_mode=sched["opponent_mode"],
            learner_seat_mode=sched["learner_seat_mode"],
            num_players=sched["num_players"],
            total_timesteps=num_timesteps,
            checkpoint_kind=checkpoint_kind,
        )
        checkpoint_cb = MetadataCheckpointCallback(
            save_freq=max(args.total_timesteps // (args.num_envs * args.checkpoints_per_gen), 1),
            save_path=args.save_dir,
            name_prefix=f"{args.run_name}ckpt_gen{gen}",
            metadata_factory=metadata_factory,
        )
        # ModeLoggingCallback works for pure 2p / pure 4p (one bucket only) or
        # mixed phases. Use schedule p_2p when mixed, otherwise the indicator
        # value (1.0 for 2p phases, 0.0 for 4p) so the per-mode bucket lines
        # up with mixed_score = win_rate.
        if sched["num_players"] == "both":
            cb_p_2p = float(sched["p_2p"])
        elif sched["num_players"] == 2:
            cb_p_2p = 1.0
        else:
            cb_p_2p = 0.0
        mode_cb = ModeLoggingCallback(p_2p=cb_p_2p)
        callback = CallbackList([checkpoint_cb, mode_cb])

        tb_tag = (f"gen{gen}_{sched['phase_name']}"
                  .replace(" ", "_").replace("—", "-"))
        print(f"  Training for {args.total_timesteps:,} steps  (TB tag: {tb_tag})")
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callback,
            progress_bar=True,
            tb_log_name=tb_tag,
            reset_num_timesteps=True,
        )
        log_cuda_memory(f"gen {gen} after learn", device=device)

        latest_model_path = os.path.join(args.save_dir, f"{args.run_name}{gen}.zip")
        model.save(latest_model_path)
        write_checkpoint_metadata(latest_model_path, metadata_factory(args.total_timesteps, "final"))
        print(f"  Saved gen {gen} -> {latest_model_path}")

        cleanup_generation_resources(
            env,
            opponent_fn,
            device=device,
            generation=gen,
        )
        env = None
        opponent_fn = None


    print("\n  All generations complete.")


if __name__ == "__main__":
    main()
