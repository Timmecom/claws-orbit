"""Offline RL pipeline for Orbit Wars: Kaggle replays -> V3.1 BC dataset.

Stages
------
1. build_manifest.py     -- index a replay corpus into a flat manifest.
2. extract_transitions.py -- decode replays into V3.1 (obs, action-label, mask) shards.
3. (train_bc_v31.py)      -- behavioral cloning on the shards (lives in python_version/).
4. (train_v3_off_1.py)    -- load BC weights, continue with self-play PPO.

The hard part lives in ``replay_codec.py``: converting a recorded Kaggle move
``[from_planet_id, angle, num_ships]`` into the policy's seat-canonical
``(launch, target_index)`` label, deriving every label *through the Rust engine*
so labels match exactly what the policy would emit. Anything the V3.1 action
space cannot represent (partial fleets, ambiguous targets) is masked, never
guessed.
"""

from .replay_codec import (  # noqa: F401
    ReplayDecoder,
    SeatLabels,
    StepState,
    decode_state_from_obs,
)
