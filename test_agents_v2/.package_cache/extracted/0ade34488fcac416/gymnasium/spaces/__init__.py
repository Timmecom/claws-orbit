import numpy as np

class Space:
    def sample(self):
        raise NotImplementedError

class Box(Space):
    def __init__(self, low, high, shape=None, dtype=float):
        self.low = np.array(low, dtype=dtype)
        self.high = np.array(high, dtype=dtype)
        if shape is None:
            self.shape = self.low.shape
        else:
            self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
    def sample(self):
        return np.random.uniform(low=self.low, high=self.high, size=self.shape).astype(self.dtype)

class Discrete(Space):
    def __init__(self, n):
        self.n = n
        self.shape = (1,)
        self.dtype = np.int64
    def sample(self):
        return np.random.randint(self.n)

class MultiDiscrete(Space):
    def __init__(self, nvec):
        self.nvec = np.array(nvec)
        self.shape = self.nvec.shape
        self.dtype = np.int64
    def sample(self):
        return np.array([np.random.randint(n) for n in self.nvec], dtype=self.dtype)

class MultiBinary(Space):
    def __init__(self, n):
        if isinstance(n, int):
            self.shape = (n,)
        else:
            self.shape = tuple(n)
        self.dtype = np.int8
    def sample(self):
        return np.random.randint(0, 2, size=self.shape, dtype=self.dtype)

class Dict(Space):
    def __init__(self, spaces_dict):
        self.spaces = spaces_dict
    def sample(self):
        return {k: space.sample() for k, space in self.spaces.items()}

# utils submodule
class utils:
    @staticmethod
    def flatdim(space):
        if isinstance(space, Box):
            return int(np.prod(space.shape))
        elif isinstance(space, Discrete):
            return 1
        elif isinstance(space, MultiDiscrete):
            return int(len(space.nvec))
        elif isinstance(space, MultiBinary):
            return int(np.prod(space.shape))
        elif isinstance(space, Dict):
            return sum(utils.flatdim(s) for s in space.spaces.values())
        else:
            raise NotImplementedError
