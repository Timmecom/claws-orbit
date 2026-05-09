"""Convert a Kaggle-format `_det` agent (policy.pth state_dict) into an
SB3 PPO `.zip` checkpoint that train_self_play_aut_updated.py can load
via --load-model.

The policy uses OrbitWarsTransformerPolicy with the same architecture
that the training script defines in TRANSFORMER_KWARGS. We:

  1. Build a tiny RustOrbitWarsVecEnv (num_envs=2) just to satisfy PPO's
     observation/action spaces.
  2. Construct a PPO with OrbitWarsTransformerPolicy.
  3. Load the .pth state_dict into ppo.policy with strict=True.
  4. Call ppo.save() → produces a .zip that train_self_play_aut_updated.py
     can resume from.

Usage:
    python3 convert_det_to_zip.py \
        --in-pth  ../smoke10a__18_det/policy.pth \
        --out-zip ../checkpoints_for_training/smoke10a__18.zip
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Single-process thread hygiene (must precede torch import).
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import torch  # noqa: E402

from sb4 import PPO  # noqa: E402

from orbit_env import (  # noqa: E402
    OrbitWarsTransformerPolicy,
    RustOrbitWarsVecEnv,
)


TRANSFORMER_KWARGS = dict(
    d_model=64,
    nhead=4,
    num_layers=2,
    dropout=0.0,
    log_std_min=-4.0,
    log_std_max=0.0,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-pth", type=Path, required=True)
    p.add_argument("--out-zip", type=Path, required=True)
    p.add_argument("--num-players", type=int, default=2)
    p.add_argument("--device", type=str, default="cpu",
                   help="Construction device. Loaded zip can be moved to GPU later.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.in_pth.is_file():
        raise SystemExit(f"input not found: {args.in_pth}")
    args.out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Minimal env to satisfy SB3 space requirements.
    env = RustOrbitWarsVecEnv(num_envs=2, num_players=args.num_players)

    ppo = PPO(
        OrbitWarsTransformerPolicy,
        env,
        verbose=0,
        device=args.device,
        policy_kwargs=dict(**TRANSFORMER_KWARGS),
        n_steps=64,
        batch_size=64,
        learning_rate=1e-4,
    )

    state = torch.load(args.in_pth, map_location=args.device, weights_only=False)
    if not isinstance(state, dict):
        raise SystemExit(
            f"expected an OrderedDict / state_dict in {args.in_pth}, got {type(state)}"
        )

    missing, unexpected = ppo.policy.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] missing keys: {len(missing)}  e.g. {missing[:3]}")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)}  e.g. {unexpected[:3]}")

    ppo.save(args.out_zip)
    size = args.out_zip.stat().st_size
    print(f"[done] {args.out_zip}  ({size:,} bytes)")
    print(f"[done] missing={len(missing)}  unexpected={len(unexpected)}")


if __name__ == "__main__":
    main()
