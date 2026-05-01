"""Pure-Python Orbit Wars evaluation harness."""

__all__ = ["human_play_main"]


def __getattr__(name: str):
    if name == "human_play_main":
        from .human_play import main

        return main
    raise AttributeError(name)
