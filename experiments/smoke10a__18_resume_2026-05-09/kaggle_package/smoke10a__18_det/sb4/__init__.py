"""Minimal sb4 package for inference (bundled by submissions/package.py).

The training-time top-level imports (`PPO`, `HerReplayBuffer`,
`get_system_info`) pull in `sb4.common.utils` → `sb4.common.logger` →
`matplotlib` / `tensorboard` / `pandas` — every one of those has a
compiled extension built against NumPy 1.x. Kaggle's sandbox ships
NumPy 2.x, so any of those imports fatally fails during the runner's
import phase and the agent is killed before its first turn.

We don't need any of those at inference. The bundled
`envs.orbit_env` only consumes:

    sb4.common.distributions
    sb4.common.policies
    sb4.common.torch_layers
    sb4.common.type_aliases

— each loaded via fully-qualified `from sb4.common.X import Y` paths
that don't reach back through this `__init__`.
"""

__all__ = []
