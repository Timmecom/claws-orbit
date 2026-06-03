"""Stage 4: behavioral cloning of the V3.1 transformer policy on replay shards.

Trains ``OrbitWarsTransformerPolicyV3_1`` with a masked per-planet
cross-entropy loss, so the resulting ``state_dict`` drops straight into a PPO
model built with the same ``policy_kwargs`` (see ``train_v3_off_1.py
--bc-init``).

Loss (per planet-slot, only where ``slot_mask == 1``):
    launch CE  over {no-launch, launch}
    target CE  over the 88 target slots, only where launch_label == 1
    (+ optional value MSE to the terminal seat reward, to warm-start the critic)

Train/val split is by ``episode_id`` modulo, so no episode leaks across the
split regardless of how shards were filled.

Usage::

    python train_bc_v31.py \
        --shards "../archive/offline/shards/shard_*.npz" \
        --out    ../checkpoints_for_training/bc_v31.pt \
        --epochs 20 --batch-size 1024
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

from orbit_env_v3 import (
    OrbitWarsTransformerPolicyV3_1,
    V3_MAX_NORMAL_PLANETS,
    V3_OBS_DIM,
    V3_TARGET_INDEX_DIM,
    V3_1_LAUNCH_CHOICES,
)


def build_policy(policy_kwargs: dict, lr: float, device: torch.device):
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
    act_space = spaces.MultiDiscrete(
        [V3_1_LAUNCH_CHOICES, V3_TARGET_INDEX_DIM] * V3_MAX_NORMAL_PLANETS
    )
    policy = OrbitWarsTransformerPolicyV3_1(
        obs_space, act_space, lambda _progress: lr, **policy_kwargs
    )
    return policy.to(device)


def _forward(policy, obs):
    """Single forward -> (launch_logits, target_logits, values)."""
    features = policy.extract_features(obs)
    latent_pi, latent_vf = policy.mlp_extractor(features)
    dist = policy._get_action_dist_from_latent(latent_pi, obs=obs)
    values = policy.value_net(latent_vf).squeeze(-1)
    return dist.launch_logits, dist.target_logits, values


def iter_batches(shards, batch_size, device, val_mod, want_val, shuffle, seed=0):
    """Stream mini-batches from shards, routing episodes to train or val by
    ``episode_id % 10``. Loads one shard at a time (scales to large corpora)."""
    rng = np.random.default_rng(seed)
    order = list(range(len(shards)))
    if shuffle:
        rng.shuffle(order)
    for si in order:
        data = np.load(shards[si])
        ep = data["episode_id"]
        is_val = (np.abs(ep) % 10) < val_mod
        sel = is_val if want_val else ~is_val
        idx = np.nonzero(sel)[0]
        if idx.size == 0:
            continue
        if shuffle:
            rng.shuffle(idx)
        obs = data["obs"]
        launch = data["launch_label"]
        target = data["target_label"]
        mask = data["slot_mask"]
        tmask = data["target_mask"]
        reward = data["reward"]
        for start in range(0, idx.size, batch_size):
            b = idx[start:start + batch_size]
            yield (
                torch.as_tensor(obs[b].astype(np.float32), device=device),
                torch.as_tensor(launch[b].astype(np.int64), device=device),
                torch.as_tensor(target[b].astype(np.int64), device=device),
                torch.as_tensor(mask[b].astype(np.bool_), device=device),
                torch.as_tensor(tmask[b].astype(np.bool_), device=device),
                torch.as_tensor(reward[b].astype(np.float32), device=device),
            )


def compute_losses(policy, obs, launch, target, mask, tmask, reward, value_coef):
    launch_logits, target_logits, values = _forward(policy, obs)
    b = obs.shape[0]
    P = V3_MAX_NORMAL_PLANETS

    ll = launch_logits.reshape(b * P, V3_1_LAUNCH_CHOICES)
    launch_t = launch.reshape(b * P)
    mask_f = mask.reshape(b * P)
    sel = mask_f
    n_sup = int(sel.sum().item())
    if n_sup > 0:
        launch_loss = F.cross_entropy(ll[sel], launch_t[sel])
        with torch.no_grad():
            launch_acc = (ll[sel].argmax(-1) == launch_t[sel]).float().mean()
    else:
        launch_loss = obs.new_zeros(())
        launch_acc = obs.new_zeros(())

    tl = target_logits.reshape(b * P, V3_TARGET_INDEX_DIM)
    target_t = target.reshape(b * P)
    # supervise the target only where it is known with certainty (target_mask)
    tsel = tmask.reshape(b * P)
    n_pos = int(tsel.sum().item())
    if n_pos > 0:
        target_loss = F.cross_entropy(tl[tsel], target_t[tsel])
        with torch.no_grad():
            target_acc = (tl[tsel].argmax(-1) == target_t[tsel]).float().mean()
    else:
        target_loss = obs.new_zeros(())
        target_acc = obs.new_zeros(())

    value_loss = obs.new_zeros(())
    if value_coef > 0:
        value_loss = F.mse_loss(values, reward)

    total = launch_loss + target_loss + value_coef * value_loss
    return total, {
        "launch_loss": float(launch_loss.detach()),
        "target_loss": float(target_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "launch_acc": float(launch_acc),
        "target_acc": float(target_acc),
        "n_sup": n_sup,
        "n_pos": n_pos,
    }


def run_epoch(policy, shards, args, device, train: bool, optimizer=None, seed=0):
    policy.train(train)
    agg = {"launch_loss": 0.0, "target_loss": 0.0, "value_loss": 0.0,
           "launch_acc": 0.0, "target_acc": 0.0}
    n_batches = 0
    n_sup_tot = 0
    n_pos_tot = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for obs, launch, target, mask, tmask, reward in iter_batches(
            shards, args.batch_size, device,
            val_mod=args.val_mod, want_val=not train, shuffle=train, seed=seed,
        ):
            total, logs = compute_losses(
                policy, obs, launch, target, mask, tmask, reward, args.value_coef
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                optimizer.step()
            for k in agg:
                agg[k] += logs[k]
            n_batches += 1
            n_sup_tot += logs["n_sup"]
            n_pos_tot += logs["n_pos"]
    if n_batches:
        for k in agg:
            agg[k] /= n_batches
    agg["n_sup"] = n_sup_tot
    agg["n_pos"] = n_pos_tot
    agg["n_batches"] = n_batches
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description="V3.1 behavioral cloning.")
    ap.add_argument("--shards", required=True, help="Glob for shard_*.npz.")
    ap.add_argument("--out", required=True, help="Output .pt (policy state_dict).")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--value-coef", type=float, default=0.5,
                    help="Weight on value MSE to terminal reward (critic warm-start). 0 to disable.")
    ap.add_argument("--val-mod", type=int, default=1,
                    help="Episodes with (episode_id %% 10) < val_mod go to validation.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # policy architecture (MUST match train_v3_off_1 / train_v3_4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--use-reachability-summary", action="store_true")
    ap.add_argument("--use-relation-target-keys", action="store_true")
    ap.add_argument("--use-source-conditioned-targets", action="store_true")
    ap.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases.")
    ap.add_argument("--wandb-project", default="orbit-offline-rl")
    ap.add_argument("--wandb-name", default=None, help="W&B run name (default: out basename).")
    args = ap.parse_args()

    shards = sorted(glob.glob(args.shards))
    if not shards:
        raise SystemExit(f"No shards matched: {args.shards}")
    device = torch.device(args.device)

    policy_kwargs = dict(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_reachability_summary=args.use_reachability_summary,
        use_relation_target_keys=args.use_relation_target_keys,
        use_source_conditioned_targets=args.use_source_conditioned_targets,
    )
    print(f"shards: {len(shards)}  device: {device}")
    print(f"policy_kwargs: {policy_kwargs}")

    use_wandb = bool(args.wandb)
    if use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or os.path.basename(args.out),
            config={**vars(args), "stage": "bc_v31", "n_shards": len(shards)},
        )

    policy = build_policy(policy_kwargs, args.lr, device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"policy params: {n_params:,}")
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_val = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        tr = run_epoch(policy, shards, args, device, train=True, optimizer=optimizer, seed=epoch)
        va = run_epoch(policy, shards, args, device, train=False, seed=epoch)
        dt = time.time() - t0
        print(
            f"epoch {epoch:3d}  "
            f"train[L {tr['launch_loss']:.3f} T {tr['target_loss']:.3f} "
            f"Lacc {tr['launch_acc']:.3f} Tacc {tr['target_acc']:.3f}]  "
            f"val[L {va['launch_loss']:.3f} T {va['target_loss']:.3f} "
            f"Lacc {va['launch_acc']:.3f} Tacc {va['target_acc']:.3f}]  "
            f"({dt:.1f}s, {tr['n_batches']}tr/{va['n_batches']}val batches)"
        )
        val_total = va["launch_loss"] + va["target_loss"]
        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "train/launch_loss": tr["launch_loss"], "train/target_loss": tr["target_loss"],
                "train/launch_acc": tr["launch_acc"], "train/target_acc": tr["target_acc"],
                "val/launch_loss": va["launch_loss"], "val/target_loss": va["target_loss"],
                "val/launch_acc": va["launch_acc"], "val/target_acc": va["target_acc"],
                "val/total_loss": val_total, "epoch_sec": dt,
            })
        if va["n_batches"] > 0 and val_total < best_val:
            best_val = val_total
            torch.save(policy.state_dict(), args.out)
            with open(args.out + ".meta.json", "w", encoding="utf-8") as fh:
                json.dump(
                    {"policy_kwargs": policy_kwargs, "epoch": epoch,
                     "val_launch_loss": va["launch_loss"],
                     "val_target_loss": va["target_loss"],
                     "v3_1": True},
                    fh, indent=2,
                )
            print(f"  saved best -> {args.out}")

    # always save final too
    torch.save(policy.state_dict(), args.out + ".final.pt")
    print(f"done. best val total loss = {best_val:.4f}")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
