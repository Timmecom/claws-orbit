"""Minimal stub for gymnasium to satisfy stable-baselines.
This stub implements the minimal API expected by sb4 for loading models.
"""
from . import spaces
from .spaces import Space, Box, Discrete, MultiDiscrete, MultiBinary, Dict

# Base Environment class
class Env:
    metadata = {}
    def __init__(self, *args, **kwargs):
        pass
    # Allow generics subscription (Env[ObsType, ActType])
    def __class_getitem__(cls, item):
        return cls

# Base Wrapper class
class Wrapper(Env):
    def __init__(self, env=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.env = env
    def __class_getitem__(cls, item):
        return cls

# Observation, Action, Reward wrappers
class ObservationWrapper(Wrapper):
    def __class_getitem__(cls, item):
        return cls

class ActionWrapper(Wrapper):
    def __class_getitem__(cls, item):
        return cls

class RewardWrapper(Wrapper):
    def __class_getitem__(cls, item):
        return cls

# Provide top-level alias for Space class (sb4 expects gymnasium.Space)
Space = Space

# Expose spaces and classes
__all__ = [
    'spaces', 'Space', 'Box', 'Discrete', 'MultiDiscrete', 'MultiBinary', 'Dict',
    'Env', 'Wrapper', 'ObservationWrapper', 'ActionWrapper', 'RewardWrapper'
]
