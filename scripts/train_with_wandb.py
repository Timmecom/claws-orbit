"""Wrapper that runs train_self_play_a100.py with W&B auto-sync of TensorBoard logs.

Does not modify the training script — just calls `wandb.init(sync_tensorboard=True)`
before executing it via runpy.
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

import wandb

REPO_ROOT = Path("/home/st6324034/orbit/claws-orbit")
TRAIN_SCRIPT = REPO_ROOT / "python_version" / "train_self_play_a100.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wandb-entity", default="orbit2026kaggle-japan-today")
    parser.add_argument("--wandb-project", default="orbit-wars-rl")
    parser.add_argument("--wandb-run-name", default=None)
    args, train_args = parser.parse_known_args()
    while train_args and train_args[0] == "--":
        train_args = train_args[1:]

    config: dict[str, str | int | float] = {}
    it = iter(train_args)
    for token in it:
        if token.startswith("--"):
            key = token.removeprefix("--")
            try:
                value = next(it)
            except StopIteration:
                value = "true"
            config[key] = value

    wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=args.wandb_run_name,
        config=config,
        sync_tensorboard=True,
    )

    sys.argv = [str(TRAIN_SCRIPT)] + train_args
    sys.path.insert(0, str(TRAIN_SCRIPT.parent))
    try:
        runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
