"""
train_v3.py - Phase-based V3 self-play curriculum over the Rust V3 env.

This mirrors the normal training scripts instead of being a smoke harness:
generation schedules, metadata checkpoints, resume/load, VecMonitor,
VecNormalize, phase hyperparameters, V2 checkpoint bridging, V3 checkpoints,
and Rust rule opponents.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) in sys.path:
    sys.path.remove(str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR))
for module_name, module in list(sys.modules.items()):
    if module_name == "sb4" or module_name.startswith("sb4.") or module_name == "orbit_env":
        module_file = getattr(module, "__file__", "") or ""
        if str(THIS_DIR) not in module_file:
            del sys.modules[module_name]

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

import numpy as np
import torch

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

from sb4 import PPO
from sb4.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from sb4.common.vec_env import VecMonitor, VecNormalize

from mixed_vec_env import MixedNumPlayersVecEnv
from mode_logging_callback import ModeLoggingCallback
from orbit_env import RULE_BASED_OPPONENTS as V2_RULE_BASED_OPPONENTS
from orbit_env_v3 import (
    OrbitWarsTransformerPolicyV3,
    OrbitWarsTransformerPolicyV3_1,
    OrbitWarsTransformerPolicyV3_2,
    RustOrbitWarsVecEnvV3,
    RustRuleOpponent,
    SB3OpponentV3,
    SB3OpponentV3_1,
    SB3OpponentV3_2,
    V2AsV3Opponent,
    _load_custom_objects,
    _FULL_INFOS,
)

V3_1 = True
V3_2 = True

ActivePolicyClass = (
    OrbitWarsTransformerPolicyV3_2
    if V3_2
    else (OrbitWarsTransformerPolicyV3_1 if V3_1 else OrbitWarsTransformerPolicyV3)
)

EPISODE_INFO_KEYS = (
    "mode",
    "is_success",
    "invalid_action_rate",
    "no_op_rate",
    "launches_per_step",
    "planet_captures",
    "planet_losses",
)

STEPS_PER_GEN = 5_000_000
SELF_PLAY_FALLBACK = "rust_random"
DEFAULT_BETA = 0.05

TRANSFORMER_KWARGS = dict(
    d_model=128,
    nhead=4,
    num_layers=2,
    dropout=0.0,
)

V2_OPPS = [
    "rl/checkpoints/training_stage_1/smoke5__39.zip",
    "rl/checkpoints/training_stage_1/smoke5__12.zip",
    "rl/checkpoints/training_stage_1/smoke4__2.zip",
]
V2_RULE_NAMES = tuple(sorted(V2_RULE_BASED_OPPONENTS.keys()))

BOOTSTRAP_OPPS = [
            # # Existing Rust rule agents
            "rust_rule:pressure",
            "rust_rule:greedy_expand",
            "rust_rule:bleed_basic",
            "rust_rule:bleed_03b",
            # "rust_rule:bleed_03h",
            # "direct_noop",
            # # V2-ported rule agents
            # "rust_rule:noop",
            # "rust_rule:noop_terrible",
            "rust_rule:random",
            "rust_rule:starter",
            "rust_rule:starter_20",
            "rust_rule:rand_starter",
            # "rust_rule:rand_starter_better",
            # "rust_rule:farthest_target",
            # "rust_rule:weakest_source",
            # "rust_rule:strongest_enemy_suicide",
            "rust_rule:center_obsessed",
            "rust_rule:edge_obsessed",
            # "rust_rule:one_ship_neutral",
            # "rust_rule:one_ship_enemy",
            # "rust_rule:one_more_planet_shuttle",
            "rust_rule:opener",
            "rust_rule:greedy_neutral_starter",
            "rust_rule:high_prod_starter",
            # "rust_rule:safe_reserve_starter",
            # "rust_rule:multi_source_focus_starter",
            # "rust_rule:anti_starter_defender",
            # "rust_rule:anti_neutral_rusher",
            "rust_rule:trap_weak_source",
            "rust_rule:center_controller",
            "rust_rule:edge_raider",
            "rust_rule:pressure_balancer",
            ]

PHASES: list[dict[str, Any]] = [
    {
        "name": "Grinding Phase I",
        "gen_count": 2, # 0-1
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_1.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_2.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_3.zip",
                ],
                "promoted_weight": 0.65,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": 2,
        "p_2p": 0.45,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase II",
        "gen_count": 3, # 2-4
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_2.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_4.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_6.zip",
                ],
                "promoted_weight": 0.5,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.15,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": 2,
        "p_2p": 0.45,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase III",
        "gen_count": 4, # 5-8
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_3.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_6.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_9.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_51.zip"
                ],
                "promoted_weight": 0.5,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.15,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": "both",
        "p_2p": 0.55,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase IV",
        "gen_count": 4, # 9-12
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_3.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_6.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_52.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_54.zip"
                ],
                "promoted_weight": 0.5,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.15,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": "both",
        "p_2p": 0.55,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase V",
        "gen_count": 4, # 13-16
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_4.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_8.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_53.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_56.zip"
                ],
                "promoted_weight": 0.5,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.15,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": "both",
        "p_2p": 0.55,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase VI",
        "gen_count": 4, # 17-20
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_5.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_10.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_54.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_58.zip"
                ],
                "promoted_weight": 0.5,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.15,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": "both",
        "p_2p": 0.55,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase VI",
        "gen_count": 4, # 21-24
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_5.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_10.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_55.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_510.zip"
                ],
                "promoted_weight": 0.5,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.15,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": "both",
        "p_2p": 0.45,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    {
        "name": "Grinding Phase VII",
        "gen_count": 6, # 25-30
        "opponents": [
            {
                "type": "self_pool",
                # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
                "v2_models": V2_OPPS,
                "v2_weight": 0.30,
                "promoted_models": [
                    "/rl/checkpoints/v3/stoke_testing_2_6.zip",
                    "/rl/checkpoints/v3/stoke_testing_2_12.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_56.zip",
                    "/rl/checkpoints/v3_2/v32_stoke_testing_2_512.zip"
                ],
                "promoted_weight": 0.55,
                "rust_rules": BOOTSTRAP_OPPS,
                "rust_rule_weight": 0.1,
                "latest_weight": 0.05,
                "recent_k": 0,
                "recent_weight": 0.0,
            }
        ],
        "num_players": "both",
        "p_2p": 0.45,
        "log_std_init": None,
        "beta": 0.0,
        "ent_coef": 0.001,
        "mix_opponents_per_episode": True,
        "target_kl": 0.02#0.007,
    },
    # {
    #     "name": "Testing Phase",
    #     "gen_count": 1, #0-12
    #     "opponents": BOOTSTRAP_OPPS,
    #     "num_players": 2,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase II",
    #     "gen_count": 2, #13-14
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         # "rust_random",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         "direct_noop"
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.8,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase III",
    #     "gen_count": 4, #15-18
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         # "rust_random",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         "direct_noop"
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.65,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase IV",
    #     "gen_count": 1,# 19
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_4.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_6.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_7.zip",
    #             ],
    #             "promoted_weight": 1.0
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.8,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase IV",
    #     "gen_count": 2,# 20-21
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_4.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_12.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_10.zip",
    #             ],
    #             "promoted_weight": 1.0
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.8,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase IV",
    #     "gen_count": 4,# 22-25
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_12.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_14.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_19.zip",
    #             ],
    #             "promoted_weight": 1.0
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.8,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase V",
    #     "gen_count": 1,# 26
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_14.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_19.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_22.zip",
    #             ],
    #             "promoted_weight": 1.0
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.8,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase V",
    #     "gen_count": 2,# 27-28
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.2,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_12.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_14.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_19.zip",
    #             ],
    #             "promoted_weight": 0.8
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.65,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase V",
    #     "gen_count": 2,# 29-30
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.2,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_12.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_14.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_19.zip",
    #             ],
    #             "promoted_weight": 0.8
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.55,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "Testing Phase V", # Handled by A100
    #     "gen_count": 15, # 31-45
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.4,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.1,
    #             "promoted_models": [
    #                 # f"{CKPT_DIR}/stoke_testing_2_19.zip",
    #                 # f"{CKPT_DIR}/stoke_testing_2_25.zip",
    #                 # f"{CKPT_DIR}/stoke_testing_2_30.zip",
    #             ],
    #             "promoted_weight": 0.9,
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.45,
    #     "log_std_init": None,
    #     "beta": 0.05,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": 0.01,
    # },
    # {
    #     "name": "Bootstrapping Phase I",
    #     "gen_count": 2, # 46-47
    #     "opponents": BOOTSTRAP_OPPS,
    #     "num_players": "both",
    #     "p_2p": 0.85,
    #     "beta": 0.02,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": 0.005,
    # },
    # {
    #     "name": "Bootstrapping Phase II",
    #     "gen_count": 3, # 48-50
    #     "opponents": BOOTSTRAP_OPPS,
    #     "num_players": "both",
    #     "p_2p": 0.35,
    #     "beta": 0.02,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": 0.005,
    # },
    # {
    #     "name": "Bootstrapping Phase III", 
    #     "gen_count": 5, # 51-55
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.05,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": BOOTSTRAP_OPPS,
    #             "rust_rule_weight": 0.75,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_10.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_20.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_30.zip",
    #             ],
    #             "promoted_weight": 0.2,
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.45,
    #     "log_std_init": None,
    #     "beta": 0.0,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": 0.007,
    # },
    # {
    #     "name": "Grinding Phase",
    #     "gen_count": 5,
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             # 30% V2 agents, 65% promoted V3.1, 5% self (latest).
    #             "v2_models": V2_OPPS,
    #             "v2_weight": 0.30,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke_testing_2_10.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_20.zip",
    #                 "/rl/checkpoints/v3/stoke_testing_2_30.zip",
    #             ],
    #             "promoted_weight": 0.65,
    #             "latest_weight": 0.05,
    #             "recent_k": 0,
    #             "recent_weight": 0.0,
    #         }
    #     ],
    #     "num_players": 2,
    #     "p_2p": 0.45,
    #     "log_std_init": None,
    #     "beta": 0.0,
    #     "ent_coef": 0.001,
    #     "mix_opponents_per_episode": True,
    #     "target_kl": 0.007,
    # },
    # {
    #     "name": "Phase 1 — Direct Noop",
    #     "gen_count": 7,#0-6
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_random",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         "direct_noop"
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.001,
    #     "target_kl": None,#0.02,
    # },
    # {
    #     "name": "V1 self pool",
    #     "gen_count": 2,# 7-8
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #             ],
    #             "promoted_weight": -0.88
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.001,
    #     "target_kl": None,
    # },
    # {
    #     "name": "V1.1 self pool",
    #     "gen_count": 2,# 9-10
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #             ],
    #             "promoted_weight": -0.88
    #         }
    #     ],
    #     "num_players": "both",
    #     "p_2p": 0.80,
    #     "log_std_init": None,
    #     "ent_coef": 0.001,
    #     "target_kl": None,
    # },
    # {
    #     "name": "Phase 2 — Grinding 2",
    #     "gen_count": 8,#11-18
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_random",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         "direct_noop",
    #         "direct_noop"
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.001,
    #     "target_kl": 0.008,#0.02,
    # },
    # {
    #     "name": "Phase 2 — Grinding 1",
    #     "gen_count": 2,#4-5
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.008,
    #     "target_kl": 0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 3 — Direct Noop II",
    #     "gen_count": 1,#6
    #     "opponents": [
    #         "direct_noop"
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2a",
    #     "gen_count": 2,#7-8
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.008,
    #     "target_kl": 0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2b",
    #     "gen_count": 4,#9-12
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.008,
    #     "target_kl": 0.05,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 4 — Direct Noop III",
    #     "gen_count": 1,#13
    #     "opponents": [
    #         "direct_noop"
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2c",
    #     "gen_count": 4,#14-17
    #     "single_gen_run": True,
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         # "rust_rule:bleed_03h",
    #         ],
    #     "num_players": "both",
    #     "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": None,#0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2c2",
    #     "gen_count": 4,#18-21
    #     "single_gen_run": True,
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         ],
    #     "num_players": 2,#"both",
    #     # "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": None,#0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2c3",
    #     "gen_count": 4,#22-25
    #     "single_gen_run": True,
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         ],
    #     "num_players": 2,#"both",
    #     # "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": None,#0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2c2",
    #     "gen_count": 0,#18-21
    #     "single_gen_run": True,
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         ],
    #     "num_players": 2,#"both",
    #     # "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.001,
    #     "target_kl": None,#0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 3 — Direct Noop",
    #     "gen_count": 4,#8-11
    #     "opponents": [
    #         "direct_noop"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": None,#0.2,
    #     # "mix_opponents_per_episode": True,
    #     # "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 4 — Rust Random",
    #     "gen_count": 10,#12-21
    #     "opponents": [
    #         "rust_random"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.4,#0.2,
    #     # "mix_opponents_per_episode": True,
    #     # "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 5 — Direct Noop",
    #     "gen_count": 4,#22-25
    #     "opponents": [
    #         "direct_noop"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.4,
    #     # "mix_opponents_per_episode": True,
    #     # "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 6 — Rust Random",
    #     "gen_count": 7,#26-32
    #     "opponents": [
    #         "rust_random"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.4,#0.2,
    #     # "mix_opponents_per_episode": True,
    #     # "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 7 — Rust Random + Noop",
    #     "gen_count": 9,#33-41
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "direct_noop",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         "rust_random",
    #     ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.2,#0.2,
    #     # Rotates one opponent type per generation. Direct mixed Rust-rule pools
    #     # currently support one Rust rule name at a time.
    #     # "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 8 — League to climb with",
    #     "gen_count": 20,#42-61
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         # "direct_noop",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         # "rust_rule:bleed_03h",
    #         # "rust_random",
    #     ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.2,#0.2,
    #     # Rotates one opponent type per generation. Direct mixed Rust-rule pools
    #     # currently support one Rust rule name at a time.
    #     # "learner_seat_mode": "random_0_1",
    # },
    # {
    #     "name": "Phase 9 — League to climb with",
    #     "gen_count": 8,#62-69
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         # "direct_noop",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         # "rust_rule:bleed_03h",
    #         # "rust_random",
    #     ],
    #     "num_players": 2,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.05,#0.2,
    # },
    # {
    #     "name": "Phase 10 — League to climb with",
    #     "gen_count": 8,#70-77
    #     "opponents": [
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         # "direct_noop",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         # "rust_rule:bleed_03h",
    #         # "rust_random",
    #     ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.01,#0.2,
    # },
    # # {
    # #     "name": "V3 bootstrap - rust rules",
    # #     "gen_count": 2,
    # #     "opponents": [
    # #         {"type": "rust_rule", "name": "bleed_03h"},
    # #     ],
    # #     "num_players": 2,
    # #     "learner_seat_mode": "fixed_0",
    # #     "log_std_init": None,
    # #     "ent_coef": 0.01,
    # #     "target_kl": 0.02,
    # # },
    # # {
    # #     "name": "V3 bridge - v2 promoted",
    # #     "gen_count": 2,
    # #     "opponents": [
    # #         {
    # #             "type": "self_pool",
    # #             "v2_models": V2_OPPS,
    # #             "v2_weight": 0.65,
    # #             "rust_rules": ["bleed_03h"],
    # #             "rust_rule_weight": 0.35,
    # #             "latest_weight": 0.0,
    # #             "recent_k": 0,
    # #             "recent_weight": 0.0,
    # #         }
    # #     ],
    # #     "num_players": 2,
    # #     "learner_seat_mode": "fixed_0",
    # #     "log_std_init": None,
    # #     "ent_coef": 0.008,
    # #     "target_kl": 0.015,
    # # },
    # {
    #     "name": "V1 self pool",
    #     "gen_count": 10,# 78 - 83
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.8,
    #             "recent_k": 0,
    #             "recent_weight": -0.2,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": -0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 # "/rl/checkpoints/v3/stroke1__18.zip",
    #                 # "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__21.zip"
    #             ],
    #             "promoted_weight": -0.88
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.06,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "V3.2 self pool",
    #     "gen_count": 2, # 84 - 85
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 "/rl/checkpoints/v3/stroke1__18.zip",
    #                 "/rl/checkpoints/v3/stroke1__56.zip",
    #                 "/rl/checkpoints/v3/stroke1__21.zip"
    #             ],
    #             "promoted_weight": 0.88
    #         }
    #     ],
    #     "num_players": 4,
    #     "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.06,
    #     "target_kl": 0.01,
    # },


    # {
    #     "name": "V4 self pool",
    #     "gen_count": 6, # 86 - 91
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.02,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 # "/rl/checkpoints/v3/stroke1__18.zip",
    #                 # "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__21.zip"
    #             ],
    #             "promoted_weight": 0.88
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.06,
    #     "target_kl": 0.01,
    # },
    # {
    #     "name": "V4.2 self pool",
    #     "gen_count": 2, # 92 - 95
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.05,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 "/rl/checkpoints/v3/stroke1__18.zip",
    #                 "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__86.zip"
    #             ],
    #             "promoted_weight": 0.85,
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.06,
    #     "target_kl": 0.01,
    # },
    # {
    #     "name": "Phase 4 — Grinding 2c2",
    #     "gen_count": 4,#18-21
    #     "single_gen_run": True,
    #     "opponents": [
    #         "direct_noop",
    #         "rust_rule:pressure",
    #         "rust_rule:greedy_expand",
    #         "rust_rule:bleed_basic",
    #         "rust_rule:bleed_03b",
    #         "rust_rule:bleed_03h",
    #         ],
    #     "num_players": 2,#"both",
    #     # "p_2p": 0.54,
    #     "log_std_init": None,
    #     "ent_coef": 0.001,
    #     "target_kl": None,#0.02,
    #     "mix_opponents_per_episode": True,
    # },
    # {
    #     "name": "Phase 5 - self pool",
    #     "gen_count": 4, # 96 - 99
    #     "single_gen_run": True,
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03b"],
    #             "rust_rule_weight": 0.05,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stoke0__13.zip",
    #                 "/rl/checkpoints/v3/stoke0__21.zip",
    #                 "/rl/checkpoints/v3/stoke0__22.zip",
    #                 "/rl/checkpoints/v3/stroke1__99.zip"
    #             ],
    #             "promoted_weight": 0.64,
    #             "v2_models": [
    #                 "/rl/checkpoints/training_stage_1/smoke2_10.zip"
    #             ],
    #             "v2_weight": 0.21
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.006,
    #     "target_kl": None,#0.01,
    # },
    # {
    #     "name": "V4.2 self pool",
    #     "gen_count": 4, # 92 - 95
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.08,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 "/rl/checkpoints/v3/stroke1__18.zip",
    #                 "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__86.zip"
    #             ],
    #             "promoted_weight": 0.92,
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.15,
    #     "target_kl": 0.02,
    # },
    # {
    #     "name": "V4.2 self pool",
    #     "gen_count": 4, # 92 - 95
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": -0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.08,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 "/rl/checkpoints/v3/stroke1__18.zip",
    #                 "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__86.zip"
    #             ],
    #             "promoted_weight": 0.92,
    #         }
    #     ],
    #     "num_players": 4,
    #     # "learner_seat_mode": "random_0_1",
    #     # "p_2p": 0.55,
    #     "log_std_init": None,
    #     "ent_coef": 0.15,
    #     "target_kl": 0.02,
    # },




    
    # {
    #     "name": "V4.3 self pool",
    #     "gen_count": 6, # 100 - 105
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.05,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 "/rl/checkpoints/v3/stroke1__18.zip",
    #                 "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__86.zip"
    #             ],
    #             "promoted_weight": 0.54,
    #             "v2_models": [
    #                 "/rl/checkpoints/training_stage_1/smoke2_10.zip"
    #             ],
    #             "v2_weight": 0.31
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.06,
    #     "target_kl": 0.01,
    # },
    # {
    #     "name": "V4.5 self pool",
    #     "gen_count": 12, # 106 - 117
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,
    #             "recent_k": 0,
    #             "recent_weight": -0.1,
    #             "rust_rules": ["bleed_03h"],
    #             "rust_rule_weight": 0.05,
    #             "promoted_models": [
    #                 "/rl/checkpoints/v3/stroke1__77.zip",
    #                 "/rl/checkpoints/v3/stroke1__18.zip",
    #                 "/rl/checkpoints/v3/stroke1__56.zip",
    #                 # "/rl/checkpoints/v3/stroke1__86.zip"
    #             ],
    #             "promoted_weight": 0.54,
    #             "v2_models": [
    #                 "/rl/checkpoints/training_stage_1/smoke2_10.zip"
    #             ],
    #             "v2_weight": 0.31
    #         }
    #     ],
    #     "num_players": 2,
    #     # "learner_seat_mode": "random_0_1",
    #     "log_std_init": None,
    #     "ent_coef": 0.1,
    #     "target_kl": 0.02,
    # },
]

PHASES.extend([
    {
        "name": "V4.2 self pool",
        "gen_count": 2, # 92 - 95
        "opponents": [
            {
                "type": "self_pool",
                "latest_weight": -0.1,
                "recent_k": 0,
                "recent_weight": -0.1,
                "rust_rules": ["bleed_03h"],
                "rust_rule_weight": 0.2,
                "promoted_models": [
                    "/rl/checkpoints/v3/stroke1__99.zip",
                    "/rl/checkpoints/v3/stroke1__18.zip",
                    "/rl/checkpoints/v3/stroke1__56.zip",
                    # "/rl/checkpoints/v3/stroke1__86.zip"
                ],
                "promoted_weight": 0.8,
            }
        ],
        "num_players": 2,
        # "learner_seat_mode": "random_0_1",
        "log_std_init": None,
        "ent_coef": 0.1,
        "target_kl": 0.2,
    },
    {
        "name": "V4.2 self pool",
        "gen_count": 1, # 92 - 95
        "opponents": [
            {
                "type": "self_pool",
                "latest_weight": -0.1,
                "recent_k": 0,
                "recent_weight": -0.1,
                "rust_rules": ["bleed_03h"],
                "rust_rule_weight": 0.2,
                "promoted_models": [
                    "/rl/checkpoints/v3/stroke1__99.zip",
                    "/rl/checkpoints/v3/stroke1__18.zip",
                    "/rl/checkpoints/v3/stroke1__56.zip",
                    # "/rl/checkpoints/v3/stroke1__86.zip"
                ],
                "promoted_weight": 0.8,
            }
        ],
        "num_players": 4,
        # "learner_seat_mode": "random_0_1",
        # "p_2p": 0.55,
        "log_std_init": None,
        "ent_coef": 0.1,
        "target_kl": 0.2,
    },
]*0)


def checkpoint_metadata_path(model_path: str) -> Path:
    path = Path(model_path)
    return path.with_suffix(path.suffix + ".meta.json")


def write_checkpoint_metadata(model_path: str, metadata: dict) -> None:
    checkpoint_metadata_path(model_path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def read_checkpoint_metadata(model_path: str) -> dict[str, Any] | None:
    meta_path = checkpoint_metadata_path(model_path)
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to read checkpoint metadata for {model_path!r}: {exc}") from exc


def resolve_repo_path_spec(spec: Any) -> Any:
    if not isinstance(spec, str):
        return spec
    text = spec.strip()
    if not text:
        return spec
    path = Path(text)
    if path.is_file():
        return str(path)
    repo_relative = text.replace("\\", "/").lstrip("/")
    candidate = (THIS_DIR.parent / repo_relative).resolve()
    if candidate.is_file() or text.startswith(("/", "\\")):
        return str(candidate)
    return spec


def checkpoint_opponent_class(model_path: str, *, space_version: str | None = None):
    if space_version is None:
        metadata = read_checkpoint_metadata(model_path)
        space_version = metadata.get("space_version") if metadata else None
    if space_version is None:
        space_version = "v3.2" if V3_2 else ("v3.1" if V3_1 else "v3")
    normalized = str(space_version).strip().lower()
    if normalized in ("v3.2", "v3_2", "3.2"):
        return SB3OpponentV3_2
    if normalized in ("v3.1", "v3_1", "3.1"):
        return SB3OpponentV3_1
    if normalized in ("v3", "3"):
        return SB3OpponentV3
    raise ValueError(f"Unsupported checkpoint space_version {space_version!r} for {model_path!r}")


def checkpoint_policy_class(model_path: str, *, space_version: str | None = None):
    if space_version is None:
        metadata = read_checkpoint_metadata(model_path)
        space_version = metadata.get("space_version") if metadata else None
    if space_version is None:
        space_version = "v3.2" if V3_2 else ("v3.1" if V3_1 else "v3")
    normalized = str(space_version).strip().lower()
    if normalized in ("v3.2", "v3_2", "3.2"):
        return OrbitWarsTransformerPolicyV3_2
    if normalized in ("v3.1", "v3_1", "3.1"):
        return OrbitWarsTransformerPolicyV3_1
    if normalized in ("v3", "3"):
        return OrbitWarsTransformerPolicyV3
    raise ValueError(f"Unsupported checkpoint space_version {space_version!r} for {model_path!r}")


def checkpoint_opponent(model_path: str, *, deterministic: bool = False, space_version: str | None = None):
    resolved = resolve_repo_path_spec(model_path)
    cls = checkpoint_opponent_class(str(resolved), space_version=space_version)
    return cls(str(resolved), deterministic=deterministic)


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


class VirtualGenCheckpointCallback(CheckpointCallback):
    """Saves periodic checkpoints and emits virtual-gen boundary checkpoints.

    For a merged phase with N virtual gens and T total timesteps, at each
    T/N boundary the current model is saved as ``{run_name}{vgen}.zip``
    with proper metadata — matching the naming that non-merged gens produce.
    """

    def __init__(
        self,
        *,
        save_freq: int,
        save_path: str,
        name_prefix: str,
        run_name: str,
        virtual_gen_ids: list[int],
        steps_per_virtual_gen: int,
        metadata_factory_for_gen,
        vecnormalize_env=None,
        save_vecnormalize: bool = False,
    ):
        super().__init__(
            save_freq=save_freq,
            save_path=save_path,
            name_prefix=name_prefix,
            verbose=0,
        )
        self.run_name = run_name
        self.virtual_gen_ids = list(virtual_gen_ids)
        self.steps_per_virtual_gen = steps_per_virtual_gen
        self.metadata_factory_for_gen = metadata_factory_for_gen
        self.vecnormalize_env = vecnormalize_env
        self._save_vecnormalize = save_vecnormalize
        self._next_vgen_idx = 0
        self._next_vgen_boundary = steps_per_virtual_gen

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = self._checkpoint_path(extension="zip")
            self.model.save(model_path)
            vgen = self.virtual_gen_ids[min(self._next_vgen_idx, len(self.virtual_gen_ids) - 1)]
            meta_fn = self.metadata_factory_for_gen(vgen)
            write_checkpoint_metadata(model_path, meta_fn(self.num_timesteps, "periodic"))

        while (
            self._next_vgen_idx < len(self.virtual_gen_ids)
            and self.num_timesteps >= self._next_vgen_boundary
        ):
            vgen = self.virtual_gen_ids[self._next_vgen_idx]
            gen_path = os.path.join(self.save_path, f"{self.run_name}{vgen}.zip")
            self.model.save(gen_path)
            meta_fn = self.metadata_factory_for_gen(vgen)
            write_checkpoint_metadata(gen_path, meta_fn(self.num_timesteps, "virtual_gen_boundary"))
            print(f"  [single_gen_run] Virtual gen {vgen} checkpoint -> {gen_path}")
            if self._save_vecnormalize and self.vecnormalize_env is not None:
                vn_path = vecnormalize_path(self.save_path, self.run_name, vgen)
                self.vecnormalize_env.save(vn_path)
            self._next_vgen_idx += 1
            self._next_vgen_boundary = (self._next_vgen_idx + 1) * self.steps_per_virtual_gen

        return True


class WinValueReplayBuffer:
    """Compact ring buffer for V3.2 auxiliary win-probability samples."""

    def __init__(self, capacity: int, *, obs_dtype=np.float16):
        if capacity <= 0:
            raise ValueError("WinValueReplayBuffer capacity must be > 0")
        self.capacity = int(capacity)
        self.obs_dtype = obs_dtype
        self._obs: list[np.ndarray] = []
        self._targets: list[float] = []
        self._num_players: list[int] = []
        self._steps: list[int] = []
        self._winner_players: list[int] = []
        self._viewer_players: list[int] = []
        self._next_idx = 0
        self.total_added = 0

    def __len__(self) -> int:
        return len(self._obs)

    @property
    def positive_rate(self) -> float:
        if not self._targets:
            return 0.0
        return float(np.mean(np.asarray(self._targets, dtype=np.float32) > 0.5))

    @property
    def two_player_rate(self) -> float:
        if not self._num_players:
            return 0.0
        return float(np.mean(np.asarray(self._num_players, dtype=np.int16) == 2))

    @property
    def mean_step(self) -> float:
        if not self._steps:
            return 0.0
        return float(np.mean(np.asarray(self._steps, dtype=np.float32)))

    def add_episode(
        self,
        observations: list[np.ndarray],
        target: float,
        *,
        num_players: int,
        start_step: int = 0,
        winner_player: int = -1,
        viewer_player: int = 0,
    ) -> None:
        target_f = float(np.clip(target, 0.0, 1.0))
        num_players_i = int(num_players)
        winner_i = int(winner_player)
        viewer_i = int(viewer_player)
        for offset, obs in enumerate(observations):
            obs_arr = np.asarray(obs, dtype=self.obs_dtype).copy()
            if len(self._obs) < self.capacity:
                self._obs.append(obs_arr)
                self._targets.append(target_f)
                self._num_players.append(num_players_i)
                self._steps.append(int(start_step + offset))
                self._winner_players.append(winner_i)
                self._viewer_players.append(viewer_i)
            else:
                idx = self._next_idx
                self._obs[idx] = obs_arr
                self._targets[idx] = target_f
                self._num_players[idx] = num_players_i
                self._steps[idx] = int(start_step + offset)
                self._winner_players[idx] = winner_i
                self._viewer_players[idx] = viewer_i
                self._next_idx = (self._next_idx + 1) % self.capacity
            self.total_added += 1

    def sample(self, batch_size: int, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
        if not self._obs:
            raise ValueError("Cannot sample from an empty WinValueReplayBuffer")
        rng = rng or np.random.default_rng()
        size = min(int(batch_size), len(self._obs))
        indices = rng.choice(len(self._obs), size=size, replace=len(self._obs) < size)
        obs = np.stack([self._obs[int(i)] for i in indices]).astype(np.float32, copy=False)
        targets = np.asarray([self._targets[int(i)] for i in indices], dtype=np.float32).reshape(-1, 1)
        return obs, targets


class WinValueEpisodeCollectorCallback(BaseCallback):
    """Collect terminal smoothed win/loss labels for V3.2 auxiliary training."""

    def __init__(
        self,
        replay: WinValueReplayBuffer,
        *,
        label_smoothing: float = 0.05,
        default_num_players: int = 4,
        train_updates_per_rollout: int = 0,
        train_batch_size: int = 4096,
        train_learning_rate: float = 3e-4,
        min_buffer_size: int = 4096,
        freeze_trunk: bool = True,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        if not (0.0 <= label_smoothing < 0.5):
            raise ValueError("label_smoothing must be in [0, 0.5)")
        self.replay = replay
        self.label_smoothing = float(label_smoothing)
        self.default_num_players = int(default_num_players)
        self.train_updates_per_rollout = int(train_updates_per_rollout)
        self.train_batch_size = int(train_batch_size)
        self.train_learning_rate = float(train_learning_rate)
        self.min_buffer_size = int(min_buffer_size)
        self.freeze_trunk = bool(freeze_trunk)
        self._episodes: list[list[np.ndarray]] = []
        self.completed_episodes = 0

    def _init_callback(self) -> None:
        env = self.model.get_env()
        n_envs = int(getattr(env, "num_envs", 1))
        self._episodes = [[] for _ in range(n_envs)]

    def _target_from_info(self, reward: float, info: dict[str, Any]) -> float:
        if "is_success" in info:
            won = bool(info["is_success"])
        else:
            won = float(reward) > 0.0
        return 1.0 - self.label_smoothing if won else self.label_smoothing

    def _num_players_from_info(self, info: dict[str, Any]) -> int:
        mode = str(info.get("mode", "")).lower()
        if mode.startswith("2"):
            return 2
        if mode.startswith("4"):
            return 4
        return self.default_num_players

    def _on_step(self) -> bool:
        algo = self.locals.get("self")
        if algo is None or getattr(algo, "_last_obs", None) is None:
            return True
        obs = np.asarray(algo._last_obs)
        dones = np.asarray(self.locals.get("dones", []), dtype=bool).reshape(-1)
        rewards = np.asarray(self.locals.get("rewards", np.zeros_like(dones, dtype=np.float32)), dtype=np.float32).reshape(-1)
        infos = list(self.locals.get("infos", [{} for _ in range(len(dones))]))
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        if len(self._episodes) != obs.shape[0]:
            self._episodes = [[] for _ in range(obs.shape[0])]

        for i in range(obs.shape[0]):
            self._episodes[i].append(obs[i].copy())
            if i < len(dones) and bool(dones[i]):
                info = infos[i] if i < len(infos) and isinstance(infos[i], dict) else {}
                target = self._target_from_info(float(rewards[i]) if i < len(rewards) else 0.0, info)
                num_players = self._num_players_from_info(info)
                winner_player = 0 if target > 0.5 else -1
                self.replay.add_episode(
                    self._episodes[i],
                    target,
                    num_players=num_players,
                    winner_player=winner_player,
                    viewer_player=0,
                )
                self._episodes[i] = []
                self.completed_episodes += 1
        return True

    def _on_rollout_end(self) -> None:
        metrics = train_win_value_head(
            self.model,
            self.replay,
            updates=self.train_updates_per_rollout,
            batch_size=self.train_batch_size,
            learning_rate=self.train_learning_rate,
            min_buffer_size=self.min_buffer_size,
            freeze_trunk=self.freeze_trunk,
        )
        self.logger.record("win_value/buffer_size", len(self.replay))
        self.logger.record("win_value/positive_rate", self.replay.positive_rate)
        self.logger.record("win_value/two_player_rate", self.replay.two_player_rate)
        self.logger.record("win_value/mean_step", self.replay.mean_step)
        self.logger.record("win_value/completed_episodes", self.completed_episodes)
        if metrics and self.verbose:
            print(
                "  [win_value] "
                f"loss={metrics['loss']:.4f} buffer={int(metrics['buffer_size'])} "
                f"pos={metrics['positive_rate']:.3f} pred={metrics['pred_mean']:.3f}"
            )


def train_win_value_head(
    model: PPO,
    replay: WinValueReplayBuffer,
    *,
    updates: int,
    batch_size: int,
    learning_rate: float,
    min_buffer_size: int,
    freeze_trunk: bool = True,
) -> dict[str, float]:
    policy = model.policy
    if updates <= 0 or len(replay) < min_buffer_size or not hasattr(policy, "predict_win_logits"):
        return {}

    old_requires_grad = {name: param.requires_grad for name, param in policy.named_parameters()}
    if freeze_trunk:
        for name, param in policy.named_parameters():
            param.requires_grad_(name.startswith("win_value_net."))

    params = [param for param in policy.parameters() if param.requires_grad]
    if not params:
        for name, param in policy.named_parameters():
            param.requires_grad_(old_requires_grad[name])
        return {}

    optimizer = torch.optim.Adam(params, lr=float(learning_rate))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng()
    losses: list[float] = []
    pred_means: list[float] = []
    pred_stds: list[float] = []
    briers: list[float] = []
    eces: list[float] = []
    policy.train()

    for _ in range(int(updates)):
        obs_np, target_np = replay.sample(batch_size, rng)
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=model.device)
        targets = torch.as_tensor(target_np, dtype=torch.float32, device=model.device)
        logits = policy.predict_win_logits(obs)
        loss = loss_fn(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        with torch.no_grad():
            probs = torch.sigmoid(logits.detach()).float().cpu().numpy().reshape(-1)
            hard_targets = (target_np.reshape(-1) > 0.5).astype(np.float32)
        losses.append(float(loss.detach().cpu().item()))
        pred_means.append(float(np.mean(probs)))
        pred_stds.append(float(np.std(probs)))
        briers.append(float(np.mean((probs - hard_targets) ** 2)))
        eces.append(_binary_expected_calibration_error(probs, hard_targets))

    for name, param in policy.named_parameters():
        param.requires_grad_(old_requires_grad[name])

    metrics = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "pred_mean": float(np.mean(pred_means)) if pred_means else 0.0,
        "pred_std": float(np.mean(pred_stds)) if pred_stds else 0.0,
        "brier": float(np.mean(briers)) if briers else 0.0,
        "ece": float(np.mean(eces)) if eces else 0.0,
        "buffer_size": float(len(replay)),
        "positive_rate": replay.positive_rate,
        "two_player_rate": replay.two_player_rate,
        "mean_step": replay.mean_step,
    }
    model.logger.record("win_value/loss", metrics["loss"])
    model.logger.record("win_value/pred_mean", metrics["pred_mean"])
    model.logger.record("win_value/pred_std", metrics["pred_std"])
    model.logger.record("win_value/brier", metrics["brier"])
    model.logger.record("win_value/ece", metrics["ece"])
    model.logger.record("win_value/two_player_rate", metrics["two_player_rate"])
    model.logger.record("win_value/mean_step", metrics["mean_step"])
    model.logger.record("win_value/aux_updates", int(updates))
    return metrics


def _binary_expected_calibration_error(probs: np.ndarray, targets: np.ndarray, *, bins: int = 10) -> float:
    if probs.size == 0:
        return 0.0
    clipped = np.clip(probs.astype(np.float32, copy=False), 0.0, 1.0)
    hard = targets.astype(np.float32, copy=False)
    edges = np.linspace(0.0, 1.0, int(bins) + 1, dtype=np.float32)
    total = float(clipped.size)
    ece = 0.0
    for b in range(int(bins)):
        lo = edges[b]
        hi = edges[b + 1]
        if b == int(bins) - 1:
            mask = (clipped >= lo) & (clipped <= hi)
        else:
            mask = (clipped >= lo) & (clipped < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(np.mean(clipped[mask]))
        accuracy = float(np.mean(hard[mask]))
        ece += (count / total) * abs(confidence - accuracy)
    return float(ece)


class OpponentPoolV3:
    uses_rust_rule_pool = True

    def __init__(self, entries: list[dict[str, Any]]):
        if not entries:
            raise ValueError("OpponentPoolV3 requires at least one entry")
        weights = np.asarray([float(e["weight"]) for e in entries], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0:
            raise ValueError("OpponentPoolV3 total weight must be > 0")
        self.entries = entries
        self.probs = weights / total
        self.uses_v2_obs_pool = any(e.get("obs_version") == "v2" for e in entries)
        self._assignments: np.ndarray | None = None
        rule_name_set: list[str] = []
        rule_name_map: dict[str, int] = {}
        self._entry_rule_index: list[int] = []
        for e in entries:
            if e.get("obs_version") == "rust_rule" and isinstance(e.get("opponent"), RustRuleOpponent):
                name = e["opponent"].name
                if name not in rule_name_map:
                    rule_name_map[name] = len(rule_name_set)
                    rule_name_set.append(name)
                self._entry_rule_index.append(rule_name_map[name])
            else:
                self._entry_rule_index.append(-1)
        self.rust_rule_names: list[str] = rule_name_set
        self.rust_rule_name = rule_name_set[0] if len(rule_name_set) == 1 else None
        self.last_rust_rule_mask: np.ndarray | None = None
        self.last_rule_name_indices: np.ndarray | None = None
        self._rust_pool_env = None

    def configure_rust_pool(self, env) -> None:
        pool_spec = []
        for idx, e in enumerate(self.entries):
            obs_ver = e.get("obs_version", "v3")
            if obs_ver == "rust_rule":
                kind = "rust_rule"
                rule_idx = self._entry_rule_index[idx]
            elif obs_ver == "v2":
                kind = "v2_checkpoint"
                rule_idx = -1
            else:
                kind = "v3_checkpoint"
                rule_idx = -1
            pool_spec.append((kind, float(e["weight"]), rule_idx, idx))
        env.configure_opponent_pool(pool_spec, self.rust_rule_names)
        self._rust_pool_env = env

    def reset_assignments(self, num_envs: int, num_opps: int) -> None:
        if self._rust_pool_env is not None:
            return
        self._assignments = np.random.choice(len(self.entries), size=(num_envs, num_opps), p=self.probs).astype(np.int32)

    def on_episode_end(self, done_mask: np.ndarray) -> None:
        if self._rust_pool_env is not None:
            done = np.asarray(done_mask, dtype=bool).reshape(-1)
            if done.any():
                self._rust_pool_env.resample_done_pool_assignments(done)
            return
        if self._assignments is None:
            return
        done = np.asarray(done_mask, dtype=bool).reshape(-1)
        if done.any():
            self._assignments[done] = np.random.choice(
                len(self.entries), size=(int(done.sum()), self._assignments.shape[1]), p=self.probs
            )

    def __call__(self, obs: np.ndarray, obs_v2: np.ndarray | None = None) -> np.ndarray:
        if self.uses_v2_obs_pool and obs_v2 is None:
            raise RuntimeError("OpponentPoolV3 requires V2 obs but obs_v2 is None")
        batch, num_opps, _ = obs.shape

        # Use Rust pool for assignments if configured
        if self._rust_pool_env is not None:
            pool_state = self._rust_pool_env.get_pool_assignments_and_rule_indices()
            assignments = np.asarray(pool_state["assignments"], dtype=np.int32)
            rule_name_indices = np.asarray(pool_state["rule_name_indices"], dtype=np.int32)
        else:
            if self._assignments is None or self._assignments.shape != (batch, num_opps):
                self.reset_assignments(batch, num_opps)
            assignments = self._assignments
            rule_name_indices = np.full((batch, num_opps), -1, dtype=np.int32)

        out = np.empty((batch, num_opps, 44, 3), dtype=np.float32)
        rust_mask = np.zeros((batch, num_opps), dtype=bool)
        flat_assign = assignments.reshape(batch * num_opps)
        flat_out = out.reshape(batch * num_opps, 1, 44, 3)
        flat_rust_mask = rust_mask.reshape(batch * num_opps)
        flat_rule_idx = rule_name_indices.reshape(batch * num_opps)
        flat_obs = obs.reshape(batch * num_opps, 1, obs.shape[-1])
        flat_obs_v2 = None
        if obs_v2 is not None:
            flat_obs_v2 = obs_v2.reshape(batch * num_opps, 1, obs_v2.shape[-1])
        for idx, entry in enumerate(self.entries):
            where = np.flatnonzero(flat_assign == idx)
            if len(where) == 0:
                continue
            if entry.get("obs_version") == "v2":
                if flat_obs_v2 is None:
                    raise RuntimeError("OpponentPoolV3 entry requires V2 opponent observations, but none were provided.")
                opp = entry["opponent"]
                if hasattr(opp, "predict_v2_raw") and self.uses_rust_rule_pool:
                    flat_out[where] = opp.predict_v2_raw(flat_obs_v2[where])
                    flat_rust_mask[where] = True
                    flat_rule_idx[where] = -2
                else:
                    flat_out[where] = opp(flat_obs_v2[where])
            elif entry.get("obs_version") == "rust_rule":
                flat_out[where] = 0.0
                flat_rust_mask[where] = True
                if self._rust_pool_env is None:
                    flat_rule_idx[where] = self._entry_rule_index[idx]
            else:
                flat_out[where] = entry["opponent"](flat_obs[where])
        self.last_rust_rule_mask = rust_mask
        self.last_rule_name_indices = rule_name_indices
        return out

    def close(self) -> None:
        for entry in self.entries:
            close_fn = getattr(entry.get("opponent"), "close", None)
            if callable(close_fn):
                close_fn()
        self.entries.clear()
        self._assignments = None


def iter_rust_envs(vec_env):
    raw = vec_env
    while hasattr(raw, "venv"):
        raw = raw.venv
    if isinstance(raw, MixedNumPlayersVecEnv):
        for sub in raw.sub_envs:
            yield sub.env
    elif isinstance(raw, RustOrbitWarsVecEnvV3):
        yield raw.env
    else:
        inner = getattr(raw, "env", None)
        if inner is not None:
            yield inner


def apply_phase_beta(vec_env, beta: float) -> None:
    for rust_env in iter_rust_envs(vec_env):
        if hasattr(rust_env, "set_shaping_scale"):
            rust_env.set_shaping_scale(float(beta))


def apply_std_override(model, std_value: float) -> None:
    if std_value is None or not hasattr(model.policy, "log_std"):
        return
    with torch.no_grad():
        model.policy.log_std.fill_(math.log(float(std_value)))
    optimizer = getattr(model.policy, "optimizer", None)
    if optimizer is not None:
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param is model.policy.log_std:
                    state = optimizer.state[param]
                    if state:
                        state["exp_avg"].zero_()
                        state["exp_avg_sq"].zero_()
    print(f"  [std override] std forced to {float(std_value):.4f}")


def resolve_torch_device(device_name: str, *, learner_device: torch.device) -> torch.device:
    name = str(device_name).strip().lower()
    if name in {"auto", "learner", "same"}:
        return learner_device
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"  [device] requested opponent device {device_name!r} but CUDA is unavailable; using CPU")
        return torch.device("cpu")
    return torch.device(device_name)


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
    models = list(promoted_models)
    if promoted_sample_k <= 0 or len(models) <= promoted_sample_k:
        return models
    rng = random.Random(_stable_generation_seed(promoted_sample_seed, current_generation, source_prefix))
    return rng.sample(models, promoted_sample_k)


def summarize_opponent_spec(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        typ = spec.get("type", "dict")
        if typ == "self_pool":
            return f"v3_self_pool[k={spec.get('recent_k', 0)}]"
        if typ == "rust_rule":
            return f"rust_rule:{spec.get('name', 'bleed_03h')}"
        return typ
    return repr(spec)

def summarize_opponent_specs(specs: list[Any]) -> str:
    return "pool[" + ", ".join(summarize_opponent_spec(spec) for spec in specs) + "]"


# def build_gen_schedule(phases: list[dict[str, Any]]) -> list[dict[str, Any]]:
#     schedule = []
#     for phase_idx, phase in enumerate(phases):
#         opponents = phase["opponents"]
#         for local_gen in range(phase["gen_count"]):
#             opponent_spec = opponents[local_gen % len(opponents)]
#             schedule.append(
#                 {
#                     "phase_idx": phase_idx,
#                     "phase_name": phase["name"],
#                     "opponent_spec": opponent_spec,
#                     "opponent_label": summarize_opponent_spec(opponent_spec),
#                     "opponent_mode": opponent_spec.get("type", "fixed") if isinstance(opponent_spec, dict) else "fixed",
#                     "num_players": phase.get("num_players", 2),
#                     "learner_seat_mode": phase.get("learner_seat_mode", "fixed_0"),
#                     "ent_coef": phase.get("ent_coef", 0.0),
#                     "target_kl": phase.get("target_kl"),
#                 }
#             )
#     return schedule

def build_gen_schedule(phases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    schedule = []
    gen_cursor = 0
    for phase_idx, phase in enumerate(phases):
        opponents = phase["opponents"]
        std_val = phase.get("log_std_init")
        ent_coef = phase.get("ent_coef", 0.0)
        target_kl = phase.get("target_kl")
        num_players = phase.get("num_players", 2)
        if num_players not in (2, 4, "both"):
            raise ValueError(
                f"num_players must be 2, 4, or 'both' in phase {phase['name']!r}, got {num_players!r}"
            )
        p_2p = phase.get("p_2p")
        if num_players == "both":
            if p_2p is None:
                raise ValueError(f"phase {phase['name']!r} sets num_players='both' but is missing p_2p")
            p_2p = float(p_2p)
            if not (0.0 < p_2p < 1.0):
                raise ValueError(f"p_2p must be in (0, 1) in phase {phase['name']!r}, got {p_2p}")
        beta = float(phase.get("beta", DEFAULT_BETA))
        mix_opponents_per_episode = bool(phase.get("mix_opponents_per_episode", False))
        learner_seat_mode = str(phase.get("learner_seat_mode", "fixed_0"))
        if learner_seat_mode not in {"fixed_0", "random_0_1"}:
            raise ValueError(f"Unknown learner_seat_mode {learner_seat_mode!r} in phase {phase['name']!r}")
        if learner_seat_mode == "random_0_1" and num_players == 2:
            raise ValueError(f"learner_seat_mode='random_0_1' is not valid for num_players=2 in phase {phase['name']!r}")

        single_gen_run = bool(phase.get("single_gen_run", False))
        gen_count = phase["gen_count"]

        if single_gen_run and gen_count > 0:
            if mix_opponents_per_episode:
                opponent_spec = None
                opponent_specs = list(opponents)
                opponent_label = summarize_opponent_specs(opponent_specs)
                opponent_mode = "mixed_phase_pool"
            else:
                opponent_spec = opponents[0]
                opponent_specs = [opponent_spec]
                opponent_label = summarize_opponent_spec(opponent_spec)
                opponent_mode = (
                    opponent_spec.get("type", "fixed")
                    if isinstance(opponent_spec, dict)
                    else "fixed"
                )

            virtual_gen_ids = list(range(gen_cursor, gen_cursor + gen_count))
            schedule.append(
                {
                    "phase_idx": phase_idx,
                    "phase_name": phase["name"],
                    "opponent_spec": opponent_spec,
                    "opponent_specs": opponent_specs,
                    "opponent_label": opponent_label,
                    "opponent_mode": opponent_mode,
                    "mix_opponents_per_episode": mix_opponents_per_episode,
                    "num_players": num_players,
                    "p_2p": p_2p,
                    "beta": beta,
                    "learner_seat_mode": learner_seat_mode,
                    "apply_std_init": (std_val is not None),
                    "log_std_init": std_val,
                    "ent_coef": ent_coef,
                    "target_kl": target_kl,
                    "single_gen_run": True,
                    "merged_gen_count": gen_count,
                    "virtual_gen_ids": virtual_gen_ids,
                }
            )
            gen_cursor += gen_count
        else:
            for local_gen in range(gen_count):
                if mix_opponents_per_episode:
                    opponent_spec = None
                    opponent_specs = list(opponents)
                    opponent_label = summarize_opponent_specs(opponent_specs)
                    opponent_mode = "mixed_phase_pool"
                else:
                    opponent_spec = opponents[local_gen % len(opponents)]
                    opponent_specs = [opponent_spec]
                    opponent_label = summarize_opponent_spec(opponent_spec)
                    opponent_mode = (
                        opponent_spec.get("type", "fixed")
                        if isinstance(opponent_spec, dict)
                        else "fixed"
                    )

                schedule.append(
                    {
                        "phase_idx": phase_idx,
                        "phase_name": phase["name"],
                        "opponent_spec": opponent_spec,
                        "opponent_specs": opponent_specs,
                        "opponent_label": opponent_label,
                        "opponent_mode": opponent_mode,
                        "mix_opponents_per_episode": mix_opponents_per_episode,
                        "num_players": num_players,
                        "p_2p": p_2p,
                        "beta": beta,
                        "learner_seat_mode": learner_seat_mode,
                        "apply_std_init": (local_gen == 0 and std_val is not None),
                        "log_std_init": std_val,
                        "ent_coef": ent_coef,
                        "target_kl": target_kl,
                        "single_gen_run": False,
                        "merged_gen_count": 1,
                        "virtual_gen_ids": [gen_cursor],
                    }
                )
                gen_cursor += 1
    return schedule


def collect_prior_checkpoints(save_dir: str, run_name: str, before_generation: int) -> list[str]:
    records = []
    for meta_path in Path(save_dir).glob("*.zip.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        model_path = meta_path.with_suffix("").with_suffix("")
        if not model_path.is_file() or meta.get("run_name") != run_name:
            continue
        generation = int(meta.get("generation", -1))
        if generation < before_generation:
            records.append((generation, int(meta.get("total_timesteps", 0)), str(model_path.resolve())))
    records.sort(reverse=True)
    return [r[2] for r in records]


def resolve_single_opponent(spec: Any, *, device: torch.device):
    if spec in (None, "rust_random"):
        return "rust_random"
    if spec == "noop":
        return "noop"
    if spec == "direct_noop":
        return "direct_noop"
    if isinstance(spec, RustRuleOpponent):
        return spec
    if isinstance(spec, str):
        if spec.startswith("rust_rule:"):
            return RustRuleOpponent(spec.split(":", 1)[1])
        if spec in V2_RULE_BASED_OPPONENTS:
            return V2AsV3Opponent(V2_RULE_BASED_OPPONENTS[spec])
        if spec.endswith(".zip"):
            return checkpoint_opponent(spec, deterministic=False)
        raise ValueError(f"Unknown V3 opponent spec: {spec!r}")
    if isinstance(spec, dict):
        typ = spec.get("type")
        if typ == "rust_rule":
            return RustRuleOpponent(spec.get("name", "bleed_03h"))
        if typ == "v2_checkpoint":
            return V2AsV3Opponent(resolve_repo_path_spec(spec["path"]))
        if typ == "v2_rule":
            name = spec["name"]
            if name not in V2_RULE_BASED_OPPONENTS:
                raise ValueError(f"Unknown V2 rule opponent: {name!r}")
            return V2AsV3Opponent(V2_RULE_BASED_OPPONENTS[name])
        if typ == "v3_checkpoint":
            return checkpoint_opponent(
                spec["path"],
                deterministic=bool(spec.get("deterministic", False)),
                space_version=spec.get("space_version"),
            )
    raise ValueError(f"Unknown V3 opponent spec: {spec!r}")

class DirectNoopV3Opponent:
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        batch, num_opps, _ = obs.shape
        return np.zeros((batch, num_opps, 44, 3), dtype=np.float32)


def _log_pool_entries_v3(header: str, entries: list[dict[str, Any]]) -> None:
    total = sum(float(entry["weight"]) for entry in entries)
    print(header)
    if total <= 0:
        print("    (no positive-weight entries)")
        return
    for entry in sorted(entries, key=lambda e: float(e["weight"]), reverse=True):
        source = entry.get("source")
        source_str = f"  from={source}" if source else ""
        deterministic = " deterministic" if entry.get("deterministic") else ""
        obs_version = entry.get("obs_version", "v3")
        weight = float(entry["weight"]) / total
        print(
            f"    - {entry['label']:<55} weight={weight:.3f}  "
            f"obs={obs_version}{source_str}{deterministic}"
        )


def _log_checkpoint_opponents_v3(entries: list[dict[str, Any]], *, device: torch.device, header: str) -> None:
    checkpoint_labels = [
        entry["label"]
        for entry in entries
        if isinstance(entry.get("opponent"), (SB3OpponentV3, SB3OpponentV3_1))
    ]
    print(f"  [{header}] V3 checkpoint opponents on {device}: {len(checkpoint_labels)}")
    for label in checkpoint_labels:
        print(f"    * {label}")


def build_phase_opponent_pool_v3(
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
    entries: list[dict[str, Any]] = []

    def add_entry(
        label: str,
        opponent: Any,
        weight: float = 1.0,
        obs_version: str | None = None,
        *,
        source: str | None = None,
        deterministic: bool = False,
    ):
        entry = {
            "label": label,
            "opponent": opponent,
            "weight": float(weight),
        }
        if obs_version is not None:
            entry["obs_version"] = obs_version
        if source is not None:
            entry["source"] = source
        if deterministic:
            entry["deterministic"] = True
        entries.append(entry)

    for idx, spec in enumerate(opponent_specs):
        source = f"phase[{idx}]"
        # Latest self checkpoint.
        if spec == "self":
            if latest_model_path:
                add_entry("self:latest", checkpoint_opponent(latest_model_path), 1.0, source=source)
            else:
                # Important: rust_random is not callable inside OpponentPoolV3.
                # Use direct noop fallback inside a mixed Python pool.
                add_entry("fallback:direct_noop", DirectNoopV3Opponent(), 1.0, source=source)
            continue

        # Direct noop can be represented as a Python callable.
        if spec in ("noop", "direct_noop"):
            add_entry(str(spec), DirectNoopV3Opponent(), 1.0, source=source)
            continue

        # A top-level "rust_random" works when passed directly to RustOrbitWarsVecEnvV3,
        # but it is not callable inside OpponentPoolV3.
        if spec == "rust_random":
            raise ValueError(
                "Cannot use 'rust_random' inside mix_opponents_per_episode yet. "
                "Use direct_noop, a checkpoint, V2 rule/checkpoint, or one rust_rule instead."
            )

        # String specs.
        if isinstance(spec, str):
            if spec.startswith("rust_rule:"):
                name = spec.split(":", 1)[1]
                add_entry(f"rust_rule:{name}", RustRuleOpponent(name), 1.0, obs_version="rust_rule", source=source)
                continue

            if spec in V2_RULE_BASED_OPPONENTS:
                add_entry(
                    f"v2_rule:{spec}",
                    V2AsV3Opponent(V2_RULE_BASED_OPPONENTS[spec]),
                    1.0,
                    obs_version="v2",
                    source=source,
                )
                continue

            if spec.endswith(".zip"):
                # Plain .zip string means V3 checkpoint, matching resolve_single_opponent().
                add_entry(f"v3:{spec}", checkpoint_opponent(spec, deterministic=False), 1.0, source=source)
                continue

            raise ValueError(f"Unknown mixed V3 opponent spec: {spec!r}")

        # Dict specs.
        if isinstance(spec, dict):
            typ = spec.get("type")

            if typ == "rust_rule":
                name = spec.get("name", "bleed_03h")
                add_entry(f"rust_rule:{name}", RustRuleOpponent(name), 1.0, obs_version="rust_rule", source=source)
                continue

            if typ == "v2_checkpoint":
                add_entry(
                    f"v2:{spec['path']}",
                    V2AsV3Opponent(resolve_repo_path_spec(spec["path"])),
                    float(spec.get("weight", 1.0)),
                    obs_version="v2",
                    source=source,
                )
                continue

            if typ == "v2_rule":
                name = spec["name"]
                if name not in V2_RULE_BASED_OPPONENTS:
                    raise ValueError(f"Unknown V2 rule opponent: {name!r}")
                add_entry(
                    f"v2_rule:{name}",
                    V2AsV3Opponent(V2_RULE_BASED_OPPONENTS[name]),
                    float(spec.get("weight", 1.0)),
                    obs_version="v2",
                    source=source,
                )
                continue

            if typ == "v3_checkpoint":
                deterministic = bool(spec.get("deterministic", False))
                add_entry(
                    f"v3:{spec['path']}",
                    checkpoint_opponent(
                        spec["path"],
                        deterministic=deterministic,
                        space_version=spec.get("space_version"),
                    ),
                    float(spec.get("weight", 1.0)),
                    source=source,
                    deterministic=deterministic,
                )
                continue

            if typ == "self_pool":
                deterministic = bool(spec.get("deterministic", False))
                latest_weight = float(spec.get("latest_weight", 0.0))
                if latest_model_path and latest_weight > 0:
                    add_entry(
                        "self_pool:latest",
                        checkpoint_opponent(latest_model_path, deterministic=deterministic),
                        latest_weight,
                        source=f"{source}:self_pool:latest",
                        deterministic=deterministic,
                    )

                best_model_path = spec.get("best_model_path")
                best_weight = float(spec.get("best_weight", 0.0))
                if best_model_path and best_weight > 0:
                    add_entry(
                        f"self_pool:best:{best_model_path}",
                        checkpoint_opponent(str(best_model_path), deterministic=deterministic),
                        best_weight,
                        source=f"{source}:self_pool:best",
                        deterministic=deterministic,
                    )

                promoted_models = list(spec.get("promoted_models", []))
                promoted_weight = float(spec.get("promoted_weight", 0.0))
                if promoted_models and promoted_weight > 0:
                    selected = sample_promoted_models_for_generation(
                        promoted_models,
                        promoted_sample_k=promoted_sample_k,
                        promoted_sample_seed=promoted_sample_seed,
                        current_generation=current_generation,
                        source_prefix="phase:self_pool:promoted",
                    )
                    if len(selected) != len(promoted_models):
                        print(
                            f"  [self-pool-v3] promoted sample: {len(selected)}/{len(promoted_models)} "
                            f"models (gen={current_generation}, seed={promoted_sample_seed})"
                        )
                    each = promoted_weight / len(selected)
                    for path in selected:
                        add_entry(
                            f"self_pool:promoted:{path}",
                            checkpoint_opponent(str(path), deterministic=deterministic),
                            each,
                            source=f"{source}:self_pool:promoted[{len(selected)}/{len(promoted_models)}]",
                            deterministic=deterministic,
                        )

                recent = collect_prior_checkpoints(save_dir, run_name, current_generation)
                recent_k = int(spec.get("recent_k", 0) or 0)
                recent_weight = float(spec.get("recent_weight", 0.0))
                if recent and recent_k > 0 and recent_weight > 0:
                    chosen = recent[:recent_k]
                    each = recent_weight / len(chosen)
                    for path in chosen:
                        add_entry(
                            f"self_pool:recent:{path}",
                            checkpoint_opponent(path, deterministic=deterministic),
                            each,
                            source=f"{source}:self_pool:recent",
                            deterministic=deterministic,
                        )

                v2_models = list(spec.get("v2_models", []))
                v2_weight = float(spec.get("v2_weight", 0.0))
                if v2_models and v2_weight > 0:
                    each = v2_weight / len(v2_models)
                    for path in v2_models:
                        add_entry(
                            f"self_pool:v2:{path}",
                            V2AsV3Opponent(resolve_repo_path_spec(path)),
                            each,
                            obs_version="v2",
                            source=f"{source}:self_pool:v2",
                        )

                v2_rules = list(spec.get("v2_rules", []))
                rule_agents = list(spec.get("rule_agents", []))
                if rule_agents and not v2_rules:
                    v2_rules = rule_agents
                v2_rule_weight = float(spec.get("v2_rule_weight", 0.0))
                if v2_rule_weight <= 0:
                    v2_rule_weight = float(spec.get("rule_weight", 0.0))
                if v2_rules and v2_rule_weight > 0:
                    each = v2_rule_weight / len(v2_rules)
                    for name in v2_rules:
                        if name not in V2_RULE_BASED_OPPONENTS:
                            raise ValueError(f"Unknown V2 rule opponent in self_pool: {name!r}")
                        add_entry(
                            f"self_pool:v2_rule:{name}",
                            V2AsV3Opponent(V2_RULE_BASED_OPPONENTS[name]),
                            each,
                            obs_version="v2",
                            source=f"{source}:self_pool:v2_rule",
                        )

                rust_rules = list(spec.get("rust_rules", []))
                rust_rule_weight = float(spec.get("rust_rule_weight", 0.0))
                if rust_rules and rust_rule_weight > 0:
                    each = rust_rule_weight / len(rust_rules)
                    for rr_name in rust_rules:
                        # Strip "rust_rule:" prefix if present (e.g. from BOOTSTRAP_OPPS)
                        bare_name = rr_name.split(":", 1)[1] if rr_name.startswith("rust_rule:") else rr_name
                        add_entry(
                            f"self_pool:rust_rule:{bare_name}",
                            RustRuleOpponent(bare_name),
                            each,
                            obs_version="rust_rule",
                            source=f"{source}:self_pool:rust_rule",
                        )

                continue

            raise ValueError(f"Unknown mixed V3 opponent dict type: {typ!r}")

        raise ValueError(f"Unknown mixed V3 opponent spec: {spec!r}")

    if not entries:
        raise ValueError("Mixed V3 opponent phase produced an empty opponent pool")

    print(f"  [phase-opponent-pool-v3] materializing {len(entries)} entries for generation {current_generation}")
    for entry in entries:
        print(f"    candidate: {entry['label']}  source={entry.get('source', 'phase')}")
    _log_checkpoint_opponents_v3(entries, device=device, header="phase-opponent-pool-v3")
    _log_pool_entries_v3("  [phase-opponent-pool-v3] members:", entries)

    pool = OpponentPoolV3(entries)
    print(f"  [phase-opponent-pool-v3] needs_v2_obs={pool.uses_v2_obs_pool}")
    return pool

def resolve_gen_opponent(
    opponent_spec: Any,
    *,
    opponent_specs: list[Any] | None = None,
    mix_opponents_per_episode: bool = False,
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    device: torch.device,
    promoted_sample_k: int = 0,
    promoted_sample_seed: int = 0,
):
    if mix_opponents_per_episode:
        return build_phase_opponent_pool_v3(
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
        return checkpoint_opponent(latest_model_path, deterministic=False) if latest_model_path else "rust_random"
    if isinstance(opponent_spec, dict) and opponent_spec.get("type") == "self_pool":
        entries = []
        deterministic = bool(opponent_spec.get("deterministic", False))
        latest_weight = float(opponent_spec.get("latest_weight", 0.0))
        if latest_model_path and latest_weight > 0:
            entries.append({
                "label": f"latest:{latest_model_path}",
                "opponent": checkpoint_opponent(latest_model_path, deterministic=deterministic),
                "weight": latest_weight,
                "source": "self_pool:latest",
                "deterministic": deterministic,
            })
        best_model_path = opponent_spec.get("best_model_path")
        best_weight = float(opponent_spec.get("best_weight", 0.0))
        if best_model_path and best_weight > 0:
            entries.append({
                "label": f"best:{best_model_path}",
                "opponent": checkpoint_opponent(str(best_model_path), deterministic=deterministic),
                "weight": best_weight,
                "source": "self_pool:best",
                "deterministic": deterministic,
            })
        promoted_models = list(opponent_spec.get("promoted_models", []))
        promoted_weight = float(opponent_spec.get("promoted_weight", 0.0))
        if promoted_models and promoted_weight > 0:
            selected = sample_promoted_models_for_generation(
                promoted_models,
                promoted_sample_k=promoted_sample_k,
                promoted_sample_seed=promoted_sample_seed,
                current_generation=current_generation,
                source_prefix="self_pool:promoted",
            )
            if len(selected) != len(promoted_models):
                print(
                    f"  [self-pool-v3] promoted sample: {len(selected)}/{len(promoted_models)} "
                    f"models (gen={current_generation}, seed={promoted_sample_seed})"
                )
            for path in selected:
                entries.append({
                    "label": f"promoted:{path}",
                    "opponent": checkpoint_opponent(str(path), deterministic=deterministic),
                    "weight": promoted_weight / len(selected),
                    "source": f"self_pool:promoted[{len(selected)}/{len(promoted_models)}]",
                    "deterministic": deterministic,
                })
        recent = collect_prior_checkpoints(save_dir, run_name, current_generation)
        recent_k = int(opponent_spec.get("recent_k", 0) or 0)
        recent_weight = float(opponent_spec.get("recent_weight", 0.0))
        if recent and recent_k > 0 and recent_weight > 0:
            chosen = recent[:recent_k]
            for path in chosen:
                entries.append({
                    "label": f"recent:{path}",
                    "opponent": checkpoint_opponent(path, deterministic=deterministic),
                    "weight": recent_weight / len(chosen),
                    "source": "self_pool:recent",
                    "deterministic": deterministic,
                })
        v2_models = list(opponent_spec.get("v2_models", []))
        v2_weight = float(opponent_spec.get("v2_weight", 0.0))
        if v2_models and v2_weight > 0:
            for path in v2_models:
                entries.append({
                    "label": f"v2:{path}",
                    "opponent": V2AsV3Opponent(resolve_repo_path_spec(path)),
                    "weight": v2_weight / len(v2_models),
                    "obs_version": "v2",
                    "source": "self_pool:v2",
                })
        v2_rules = list(opponent_spec.get("v2_rules", []))
        rule_agents = list(opponent_spec.get("rule_agents", []))
        if rule_agents and not v2_rules:
            v2_rules = rule_agents
        v2_rule_weight = float(opponent_spec.get("v2_rule_weight", 0.0))
        if v2_rule_weight <= 0:
            v2_rule_weight = float(opponent_spec.get("rule_weight", 0.0))
        if v2_rules and v2_rule_weight > 0:
            for name in v2_rules:
                if name not in V2_RULE_BASED_OPPONENTS:
                    raise ValueError(f"Unknown V2 rule opponent in self_pool: {name!r}")
                entries.append({
                    "label": f"v2_rule:{name}",
                    "opponent": V2AsV3Opponent(V2_RULE_BASED_OPPONENTS[name]),
                    "weight": v2_rule_weight / len(v2_rules),
                    "obs_version": "v2",
                    "source": "self_pool:v2_rule",
                })
        rules = list(opponent_spec.get("rust_rules", []))
        rule_weight = float(opponent_spec.get("rust_rule_weight", 0.0))
        if rules and rule_weight > 0:
            if len(rules) != 1:
                raise ValueError("Direct Rust rule opponent phases currently support exactly one rule agent.")
            if entries:
                entries.append({
                    "label": f"rust_rule:{rules[0]}",
                    "opponent": RustRuleOpponent(rules[0]),
                    "weight": rule_weight,
                    "obs_version": "rust_rule",
                    "source": "self_pool:rust_rule",
                })
            else:
                print(f"  [self-pool-v3] direct Rust rule only: {rules[0]} weight=1.000 obs=rust_rule")
                return RustRuleOpponent(rules[0])
        if not entries:
            print("  [self-pool-v3] no valid members; falling back to 'rust_random'")
            return "rust_random"
        print(f"  [self-pool-v3] materializing {len(entries)} entries for generation {current_generation}")
        for entry in entries:
            print(f"    candidate: {entry['label']}  source={entry.get('source', 'self_pool')}")
        _log_checkpoint_opponents_v3(entries, device=device, header="self-pool-v3")
        _log_pool_entries_v3("  [self-pool-v3] members:", entries)
        return OpponentPoolV3(entries)
    return resolve_single_opponent(opponent_spec, device=device)


def vecnormalize_path(save_dir: str, run_name: str, generation: int) -> str:
    return os.path.join(save_dir, f"{run_name}{generation}.vecnormalize.pkl")


def log_cuda_memory(stage: str, *, device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        print(
            f"  [cuda mem] {stage}: allocated={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB "
            f"reserved={torch.cuda.memory_reserved(device)/(1024**3):.2f} GiB"
        )


def cleanup_generation_resources(env: Any | None, opponent_fn: Any | None, *, device: torch.device, generation: int) -> None:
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


def build_checkpoint_metadata(
    *,
    run_name: str,
    generation: int,
    phase_index: int,
    phase_name: str,
    opponent_tag: str,
    opponent_mode: str,
    learner_seat_mode: str,
    num_players: int | str,
    total_timesteps: int,
    checkpoint_kind: str,
    obs_mode: str = "full",
    win_value_label_smoothing: float = 0.05,
    win_value_freeze_trunk: bool = True,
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
        "source": "python_version/train_v3.py",
        "space_version": "v3.2" if V3_2 else ("v3.1" if V3_1 else "v3"),
        "base_space_version": "v3.1" if V3_2 else None,
        "has_win_value_head": bool(V3_2),
        "win_value_target": "binary_win_label_smoothed" if V3_2 else None,
        "win_value_label_smoothing": float(win_value_label_smoothing) if V3_2 else None,
        "win_value_trunk_training": "frozen" if (V3_2 and win_value_freeze_trunk) else ("joint" if V3_2 else None),
        "obs_mode": str(obs_mode),
    }


def main() -> None:
    gen_schedule = build_gen_schedule(PHASES)
    parser = argparse.ArgumentParser(description="V3 self-play curriculum over Rust OrbitWars.")
    parser.add_argument("--run-name", type=str, default="v3__")
    parser.add_argument("--total-timesteps", type=int, default=STEPS_PER_GEN)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--load-model", type=str, default=None)
    parser.add_argument("--start-gen", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=TRANSFORMER_KWARGS["d_model"])
    parser.add_argument("--nhead", type=int, default=TRANSFORMER_KWARGS["nhead"])
    parser.add_argument("--num-layers", type=int, default=TRANSFORMER_KWARGS["num_layers"])
    parser.add_argument("--dropout", type=float, default=TRANSFORMER_KWARGS["dropout"])
    parser.add_argument(
        "--use-reachability-summary",
        action="store_true",
        help="Inject per-source V3/V3.1 target-mask reachability summaries into planet token embeddings.",
    )
    parser.add_argument(
        "--use-relation-target-keys",
        action="store_true",
        help="Use separate own-target and enemy-target key projections in the V3/V3.1 target head.",
    )
    parser.add_argument(
        "--use-source-conditioned-targets",
        action="store_true",
        help="Score each V3/V3.1 target from an explicit source-target pair representation.",
    )
    parser.add_argument(
        "--v3-core-only-obs",
        action="store_true",
        help="Zero V3-only observation features while preserving V2-core planet features and V3/V3.1 target masks.",
    )
    parser.add_argument("--n-epochs", type=int, default=2)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument(
        "--shaping-beta-override",
        type=float,
        default=None,
        help="Override the active phase shaping beta for an isolated experiment without editing PHASES.",
    )
    parser.add_argument(
        "--ent-coef-override",
        type=float,
        default=None,
        help="Override the active phase entropy coefficient for an isolated experiment without editing PHASES.",
    )
    parser.add_argument("--checkpoints-per-gen", type=int, default=5)
    parser.add_argument("--save-dir", type=str, default="rl/checkpoints/v3")
    parser.add_argument("--log-dir", type=str, default="rl/tensorboard")
    parser.add_argument("--opponent-device", type=str, default="auto")
    parser.add_argument("--promoted-sample-k", type=int, default=4,
                        help="Randomly sample this many promoted checkpoint models per generation. 0 = use all promoted models.")
    parser.add_argument("--promoted-sample-seed", type=int, default=1337,
                        help="Base seed for deterministic per-generation promoted checkpoint sampling.")
    parser.add_argument(
        "--reuse-vecnormalize",
        action="store_true",
        help="Load/save VecNormalize reward stats across ALL generations unconditionally.",
    )
    parser.add_argument(
        "--reuse-vecnormalize-within-phase",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse VecNormalize within the same phase, fresh on phase transitions. Default: True.",
    )
    parser.add_argument(
        "--normalize-reward",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize rewards with VecNormalize. Default: False (exp071 profile).",
    )
    parser.add_argument(
        "--fresh-optimizer-per-gen",
        action="store_true",
        help="Rebuild PPO each generation and carry only policy weights, dropping optimizer momentum/state.",
    )
    parser.add_argument(
        "--enable-win-value",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable V3.2 auxiliary smoothed win-probability target collection and head training. Default: True.",
    )
    parser.add_argument("--win-value-lr", type=float, default=3e-4)
    parser.add_argument("--win-value-batch-size", type=int, default=4096)
    parser.add_argument("--win-value-updates", type=int, default=4)
    parser.add_argument("--win-value-buffer-size", type=int, default=262_144)
    parser.add_argument("--win-value-min-buffer-size", type=int, default=4096)
    parser.add_argument("--win-value-label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--freeze-trunk-for-win-value",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train only win_value_net during auxiliary updates. Default: True.",
    )
    args = parser.parse_args()

    total_virtual_gens = sum(s["merged_gen_count"] for s in gen_schedule)
    if args.start_gen >= total_virtual_gens:
        raise ValueError(f"--start-gen {args.start_gen} >= total virtual generations {total_virtual_gens}")
    if args.checkpoints_per_gen <= 0:
        raise ValueError("--checkpoints-per-gen must be >= 1")
    if args.promoted_sample_k < 0:
        raise ValueError("--promoted-sample-k must be >= 0; use 0 to keep all promoted models")
    if args.shaping_beta_override is not None and not (0.0 <= args.shaping_beta_override <= 1.0):
        raise ValueError("--shaping-beta-override must be in [0, 1]")
    if args.ent_coef_override is not None and args.ent_coef_override < 0.0:
        raise ValueError("--ent-coef-override must be >= 0")
    if args.win_value_updates < 0:
        raise ValueError("--win-value-updates must be >= 0")
    if args.win_value_batch_size <= 0:
        raise ValueError("--win-value-batch-size must be > 0")
    if args.win_value_buffer_size <= 0:
        raise ValueError("--win-value-buffer-size must be > 0")
    if args.win_value_min_buffer_size < 0:
        raise ValueError("--win-value-min-buffer-size must be >= 0")
    if not (0.0 <= args.win_value_label_smoothing < 0.5):
        raise ValueError("--win-value-label-smoothing must be in [0, 0.5)")
    if args.win_value_lr <= 0.0:
        raise ValueError("--win-value-lr must be > 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opponent_device = resolve_torch_device(args.opponent_device, learner_device=device)
    auto_n_steps = max(500, 65536 // max(args.num_envs, 1)) if args.n_steps <= 0 else args.n_steps
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    log_dir = os.path.join(args.log_dir, args.run_name)

    print("=" * 68)
    print(f"  V3 trainer     : python_version/train_v3.py")
    print(f"  PyTorch device : {device.type.upper()}")
    if device.type == "cuda":
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
    print(f"  Envs           : {args.num_envs}")
    print(f"  n_steps        : {auto_n_steps}  (rollout = {args.num_envs * auto_n_steps:,})")
    print(f"  batch_size     : {args.batch_size}")
    print(
        f"  transformer    : d_model={args.d_model} nhead={args.nhead} "
        f"layers={args.num_layers} dropout={args.dropout} "
        f"reach_summary={args.use_reachability_summary} "
        f"relation_keys={args.use_relation_target_keys} "
        f"source_conditioned_targets={args.use_source_conditioned_targets} "
        f"obs_mode={'v2_core_only' if args.v3_core_only_obs else 'full'}"
    )
    print(f"  PPO update     : n_epochs={args.n_epochs} clip_range={args.clip_range} vf_coef={args.vf_coef}")
    print(f"  promoted sample: k={args.promoted_sample_k}  seed={args.promoted_sample_seed}  (0 = all)")
    print(f"  total_timesteps: {args.total_timesteps:,}")
    print(f"  checkpoints/gen: {args.checkpoints_per_gen}")
    if args.reuse_vecnormalize:
        _rew_mode = "reuse always"
    elif args.reuse_vecnormalize_within_phase:
        _rew_mode = "reuse within phase, fresh on phase transition"
    else:
        _rew_mode = "fresh per generation"
    print(f"  reward stats   : {_rew_mode}; norm_reward={args.normalize_reward}")
    if args.shaping_beta_override is not None:
        print(f"  beta override  : {args.shaping_beta_override:.4f}")
    if args.ent_coef_override is not None:
        print(f"  ent override   : {args.ent_coef_override:.6f}")
    print(f"  optimizer      : {'fresh per generation' if args.fresh_optimizer_per_gen else 'carry across generations'}")
    print(
        "  win value      : "
        f"{'on' if (V3_2 and args.enable_win_value) else 'off'} "
        f"updates={args.win_value_updates}/rollout bs={args.win_value_batch_size} "
        f"lr={args.win_value_lr:g} smooth={args.win_value_label_smoothing:g} "
        f"freeze_trunk={args.freeze_trunk_for_win_value}"
    )
    print(f"  total vgens    : {total_virtual_gens}  (schedule entries={len(gen_schedule)}, start={args.start_gen})")
    print("=" * 68)
    for si, sched in enumerate(gen_schedule):
        vgens = sched["virtual_gen_ids"]
        if sched["single_gen_run"]:
            gen_label = f"vgen {vgens[0]:>3}-{vgens[-1]:>3}"
        else:
            gen_label = f"vgen {vgens[0]:>3}    "
        mark = "  <--" if args.start_gen in vgens else ""
        print(
            f"    {gen_label} | {sched['phase_name']:<28} "
            f"opp={sched['opponent_label']!r:<24} mode={sched['opponent_mode']:<10} "
            f"seat={sched['learner_seat_mode']:<10} p={sched['num_players']} "
            f"ent={sched['ent_coef']} kl={sched['target_kl']}"
            f"{'  MERGED' if sched['single_gen_run'] else ''}{mark}"
        )
    print("=" * 68)

    # Map --start-gen (virtual gen number) to schedule index
    start_sched_idx = 0
    for si, sched in enumerate(gen_schedule):
        if args.start_gen in sched["virtual_gen_ids"]:
            start_sched_idx = si
            break

    latest_model_path = args.load_model
    if latest_model_path and not os.path.isfile(latest_model_path):
        raise FileNotFoundError(f"--load-model missing: {latest_model_path}")
    if latest_model_path is None and args.start_gen > 0:
        latest_model_path = os.path.join(args.save_dir, f"{args.run_name}{args.start_gen - 1}.zip")
        if not os.path.isfile(latest_model_path):
            raise FileNotFoundError(f"resume checkpoint missing: {latest_model_path}")

    model = None
    env = None
    opponent_fn = None
    win_value_replay = (
        WinValueReplayBuffer(args.win_value_buffer_size)
        if V3_2 and args.enable_win_value
        else None
    )
    for si in range(start_sched_idx, len(gen_schedule)):
        sched = gen_schedule[si]
        vgens = sched["virtual_gen_ids"]
        gen = vgens[0]
        last_vgen = vgens[-1]
        merged = sched["single_gen_run"]
        merged_n = sched["merged_gen_count"]

        print("\n" + "=" * 68)
        if merged:
            print(f"  MERGED GEN {gen:>3}-{last_vgen:>3} | {sched['phase_name']}  (single_gen_run, {merged_n} virtual gens)")
        else:
            print(f"  GEN {gen:>3} | {sched['phase_name']}")
        print(f"  Opponent    : {sched['opponent_label']!r}")
        print(f"  Num Players : {sched['num_players']}")
        if sched["num_players"] == "both":
            print(f"  p_2p        : {sched['p_2p']:.3f}")
        print(f"  Learner Seat: {sched['learner_seat_mode']}")
        effective_beta = (
            float(args.shaping_beta_override)
            if args.shaping_beta_override is not None
            else float(sched["beta"])
        )
        print(f"  beta        : {effective_beta:.4f}" + ("  (override)" if args.shaping_beta_override is not None else ""))
        ent_coef = args.ent_coef_override if args.ent_coef_override is not None else sched["ent_coef"]
        print(f"  ent_coef    : {ent_coef}" + ("  (override)" if args.ent_coef_override is not None else ""))
        print(f"  target_kl   : {sched['target_kl']}")
        print("=" * 68)

        effective_timesteps = args.total_timesteps * merged_n

        log_cuda_memory(f"gen {gen} before pool build", device=device)
        seed_base = gen * args.num_envs * 100
        if sched["num_players"] == "both":
            def _make_subenv(num_players: int, n_envs: int, seed: int):
                opp_fn = resolve_gen_opponent(
                    sched["opponent_spec"],
                    opponent_specs=sched.get("opponent_specs"),
                    mix_opponents_per_episode=sched.get("mix_opponents_per_episode", False),
                    latest_model_path=latest_model_path,
                    current_generation=gen,
                    save_dir=args.save_dir,
                    run_name=args.run_name,
                    device=opponent_device,
                    promoted_sample_k=args.promoted_sample_k,
                    promoted_sample_seed=args.promoted_sample_seed,
                )
                seat_mode = "fixed_0" if num_players == 2 else sched["learner_seat_mode"]
                return RustOrbitWarsVecEnvV3(
                    num_envs=n_envs,
                    num_players=num_players,
                    opponent_fn=opp_fn,
                    seed=seed,
                    auto_reset=True,
                    learner_seat_mode=seat_mode,
                    minimal_infos=not _FULL_INFOS,
                    v3_1=V3_1,
                    v3_core_only_obs=args.v3_core_only_obs,
                )

            vec = MixedNumPlayersVecEnv(
                num_envs=args.num_envs,
                p_2p=sched["p_2p"],
                seed=seed_base,
                build_subenv=_make_subenv,
            )
            opponent_fn = None
        else:
            opponent_fn = resolve_gen_opponent(
                sched["opponent_spec"],
                opponent_specs=sched.get("opponent_specs"),
                mix_opponents_per_episode=sched.get("mix_opponents_per_episode", False),
                latest_model_path=latest_model_path,
                current_generation=gen,
                save_dir=args.save_dir,
                run_name=args.run_name,
                device=opponent_device,
                promoted_sample_k=args.promoted_sample_k,
                promoted_sample_seed=args.promoted_sample_seed,
            )
            vec = RustOrbitWarsVecEnvV3(
                num_envs=args.num_envs,
                num_players=sched["num_players"],
                opponent_fn=opponent_fn,
                seed=seed_base,
                auto_reset=True,
                learner_seat_mode=sched["learner_seat_mode"],
                minimal_infos=not _FULL_INFOS,
                v3_1=V3_1,
                v3_core_only_obs=args.v3_core_only_obs,
            )
        log_cuda_memory(f"gen {gen} after pool build", device=device)
        env = VecMonitor(vec, info_keywords=EPISODE_INFO_KEYS)
        prior_vgen = gen - 1
        prior_vecnorm = vecnormalize_path(args.save_dir, args.run_name, prior_vgen)
        same_phase = (
            si > 0
            and gen_schedule[si - 1]["phase_idx"] == sched["phase_idx"]
        )
        should_reuse = (
            args.reuse_vecnormalize
            or (args.reuse_vecnormalize_within_phase and same_phase)
        )
        if should_reuse and gen > 0 and os.path.isfile(prior_vecnorm):
            env = VecNormalize.load(prior_vecnorm, env)
            env.training = True
            reuse_reason = "same phase" if not args.reuse_vecnormalize else "global reuse"
            print(f"  [vecnormalize] Loaded reward stats from {prior_vecnorm} ({reuse_reason})")
        else:
            env = VecNormalize(env, norm_obs=False, norm_reward=args.normalize_reward, clip_reward=10.0, gamma=0.9975)
            if gen == 0:
                reason = "first generation"
            elif not should_reuse:
                reason = "phase transition" if not same_phase else "reuse disabled"
            else:
                reason = "no prior stats found"
            print(f"  [vecnormalize] Fresh reward stats ({reason})")
        effective_beta = (
            float(args.shaping_beta_override)
            if args.shaping_beta_override is not None
            else float(sched["beta"])
        )
        apply_phase_beta(env, effective_beta)
        if args.shaping_beta_override is not None:
            print(f"  [phase] shaping beta = {effective_beta:.4f} (override; phase beta {sched['beta']:.4f})")
        else:
            print(f"  [phase] shaping beta = {effective_beta:.4f}")

        ppo_kwargs = dict(
            policy=ActivePolicyClass,
            env=env,
            device=device,
            verbose=1,
            tensorboard_log=log_dir,
            learning_rate=args.learning_rate,
            n_steps=auto_n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.9975,
            gae_lambda=0.95,
            clip_range=args.clip_range,
            clip_range_vf=None,
            normalize_advantage=True,
            vf_coef=args.vf_coef,
            ent_coef=ent_coef,
            policy_kwargs=dict(
                d_model=args.d_model,
                nhead=args.nhead,
                num_layers=args.num_layers,
                dropout=args.dropout,
                use_reachability_summary=args.use_reachability_summary,
                use_relation_target_keys=args.use_relation_target_keys,
                use_source_conditioned_targets=args.use_source_conditioned_targets,
            ),
        )
        if sched["target_kl"] is not None:
            ppo_kwargs["target_kl"] = sched["target_kl"]

        if model is None:
            if latest_model_path:
                print(f"  [load model] Initializing V3 policy from {latest_model_path}")
                model = PPO(**ppo_kwargs)
                prior_policy_class = checkpoint_policy_class(latest_model_path)
                old = PPO.load(
                    latest_model_path,
                    env=None,
                    device=device,
                    custom_objects=_load_custom_objects(prior_policy_class, args.learning_rate),
                )
                load_result = model.policy.load_state_dict(old.policy.state_dict(), strict=False)
                allowed_missing = {
                    "win_value_net.0.weight",
                    "win_value_net.0.bias",
                    "win_value_net.2.weight",
                    "win_value_net.2.bias",
                } if ActivePolicyClass is OrbitWarsTransformerPolicyV3_2 else set()
                unexpected = set(load_result.unexpected_keys)
                missing = set(load_result.missing_keys)
                if unexpected or not missing.issubset(allowed_missing):
                    raise RuntimeError(
                        "Incompatible checkpoint migration into active V3 policy: "
                        f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                    )
                if missing:
                    print(f"  [load model] Initialized new V3.2 keys: {sorted(missing)}")
                del old
                gc.collect()
            else:
                model = PPO(**ppo_kwargs)
        else:
            if args.fresh_optimizer_per_gen:
                print("  [optimizer] Fresh optimizer for this generation; carrying policy weights only")
                prior_policy_state = {
                    key: value.detach().clone()
                    for key, value in model.policy.state_dict().items()
                }
                del model
                gc.collect()
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model = PPO(**ppo_kwargs)
                model.policy.load_state_dict(prior_policy_state)
                del prior_policy_state
                gc.collect()
            else:
                model.set_env(env)
                model.ent_coef = sched["ent_coef"]
                model.target_kl = sched["target_kl"]
                if sched["apply_std_init"]:
                    apply_std_override(model, sched["log_std_init"])

        # Build callbacks
        if sched["num_players"] == "both":
            cb_p_2p = float(sched["p_2p"])
        elif sched["num_players"] == 2:
            cb_p_2p = 1.0
        else:
            cb_p_2p = 0.0
        mode_cb = ModeLoggingCallback(p_2p=cb_p_2p)

        save_vn = args.reuse_vecnormalize or args.reuse_vecnormalize_within_phase

        if merged:
            def _meta_factory_for_vgen(vgen, sched=sched):
                def _factory(num_timesteps, checkpoint_kind):
                    return build_checkpoint_metadata(
                        run_name=args.run_name,
                        generation=vgen,
                        phase_index=sched["phase_idx"],
                        phase_name=sched["phase_name"],
                        opponent_tag=sched["opponent_label"],
                        opponent_mode=sched["opponent_mode"],
                        learner_seat_mode=sched["learner_seat_mode"],
                        num_players=sched["num_players"],
                        total_timesteps=num_timesteps,
                        checkpoint_kind=checkpoint_kind,
                        obs_mode="v2_core_only" if args.v3_core_only_obs else "full",
                        win_value_label_smoothing=args.win_value_label_smoothing,
                        win_value_freeze_trunk=args.freeze_trunk_for_win_value,
                    )
                return _factory

            total_ckpts = args.checkpoints_per_gen * merged_n
            checkpoint_cb = VirtualGenCheckpointCallback(
                save_freq=max(effective_timesteps // (args.num_envs * total_ckpts), 1),
                save_path=args.save_dir,
                name_prefix=f"{args.run_name}ckpt_merged_gen{gen}_{last_vgen}",
                run_name=args.run_name,
                virtual_gen_ids=vgens,
                steps_per_virtual_gen=args.total_timesteps,
                metadata_factory_for_gen=_meta_factory_for_vgen,
                vecnormalize_env=env if save_vn else None,
                save_vecnormalize=save_vn,
            )
        else:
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
                obs_mode="v2_core_only" if args.v3_core_only_obs else "full",
                win_value_label_smoothing=args.win_value_label_smoothing,
                win_value_freeze_trunk=args.freeze_trunk_for_win_value,
            )
            checkpoint_cb = MetadataCheckpointCallback(
                save_freq=max(args.total_timesteps // (args.num_envs * args.checkpoints_per_gen), 1),
                save_path=args.save_dir,
                name_prefix=f"{args.run_name}ckpt_gen{gen}",
                metadata_factory=metadata_factory,
            )

        callbacks = [checkpoint_cb, mode_cb]
        if win_value_replay is not None:
            default_num_players = 2 if sched["num_players"] == 2 else 4
            callbacks.append(
                WinValueEpisodeCollectorCallback(
                    win_value_replay,
                    label_smoothing=args.win_value_label_smoothing,
                    default_num_players=default_num_players,
                    train_updates_per_rollout=args.win_value_updates,
                    train_batch_size=args.win_value_batch_size,
                    train_learning_rate=args.win_value_lr,
                    min_buffer_size=args.win_value_min_buffer_size,
                    freeze_trunk=args.freeze_trunk_for_win_value,
                )
            )
        callback = CallbackList(callbacks)

        tb_tag = f"gen{gen}_{sched['phase_name']}".replace(" ", "_").replace("-", "_")
        if merged:
            tb_tag = f"gen{gen}_to_{last_vgen}_{sched['phase_name']}".replace(" ", "_").replace("-", "_")
        print(f"  Training for {effective_timesteps:,} steps (TB tag: {tb_tag})")
        model.learn(
            total_timesteps=effective_timesteps,
            callback=callback,
            progress_bar=True,
            tb_log_name=tb_tag,
            reset_num_timesteps=True,
        )

        # Final save — use the last virtual gen id
        if win_value_replay is not None:
            metrics = train_win_value_head(
                model,
                win_value_replay,
                updates=args.win_value_updates,
                batch_size=args.win_value_batch_size,
                learning_rate=args.win_value_lr,
                min_buffer_size=args.win_value_min_buffer_size,
                freeze_trunk=args.freeze_trunk_for_win_value,
            )
            if metrics:
                print(
                    "  [win_value final] "
                    f"loss={metrics['loss']:.4f} buffer={int(metrics['buffer_size'])} "
                    f"pos={metrics['positive_rate']:.3f} pred={metrics['pred_mean']:.3f}"
                )

        latest_model_path = os.path.join(args.save_dir, f"{args.run_name}{last_vgen}.zip")
        model.save(latest_model_path)
        if save_vn:
            env.save(vecnormalize_path(args.save_dir, args.run_name, last_vgen))
        if merged:
            final_meta_fn = _meta_factory_for_vgen(last_vgen)
            write_checkpoint_metadata(latest_model_path, final_meta_fn(effective_timesteps, "final"))
        else:
            write_checkpoint_metadata(latest_model_path, metadata_factory(args.total_timesteps, "final"))
        print(f"  Saved gen {last_vgen} -> {latest_model_path}")

        cleanup_generation_resources(env, opponent_fn, device=device, generation=last_vgen)
        env = None
        opponent_fn = None

    print("\n  All V3 generations complete.")


if __name__ == "__main__":
    main()
