import os

# from sb4.a2c import A2C
from sb4.common.utils import get_system_info
# from sb4.ddpg import DDPG
# from sb4.dqn import DQN
from sb4.her.her_replay_buffer import HerReplayBuffer
from sb4.ppo import PPO
# from sb4.sac import SAC
# from sb4.td3 import TD3

# Read version from file
version_file = os.path.join(os.path.dirname(__file__), "version.txt")
with open(version_file) as file_handler:
    __version__ = file_handler.read().strip()


def HER(*args, **kwargs):
    raise ImportError(
        "Since Stable Baselines 2.1.0, `HER` is now a replay buffer class `HerReplayBuffer`.\n "
        "Please check the documentation for more information: https://stable-baselines3.readthedocs.io/"
    )


__all__ = [
    # "A2C",
    # "DDPG",
    # "DQN",
    "PPO",
    # "SAC",
    # "TD3",
    "HerReplayBuffer",
    "get_system_info",
]
