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


def _to_gpu_batch(np_batch, device):
    """numpy batch -> GPU tensors (cast on GPU, bit-identical to CPU astype)."""
    obs, launch, target, mask, tmask, reward = np_batch
    return (
        torch.as_tensor(obs, device=device).float(),
        torch.as_tensor(launch, device=device).long(),
        torch.as_tensor(target, device=device).long(),
        torch.as_tensor(mask, device=device).bool(),
        torch.as_tensor(tmask, device=device).bool(),
        torch.as_tensor(reward, device=device).float(),
    )


def iter_batches(shards, batch_size, device, val_mod, want_val, shuffle, seed=0,
                 n_workers=None, prefetch=None, winners_only=False, max_step=500,
                 num_players="both"):
    """Stream mini-batches from shards, routing episodes to train/val by
    ``episode_id % 10``. Loads one shard at a time (scales to large corpora).

    When ``winners_only`` is set, rows whose terminal seat ``reward <= 0`` are
    dropped before batching, so only the *winning* seat's demonstrations are
    cloned. In a 4-player game this keeps just the winner's seat -- the three
    opponents still appear inside that seat's observation (the winner's view of
    the board), but their moves are never used as imitation targets.

    ``max_step`` caps how far into a game we clone: only transitions whose
    (0-indexed pre-action) ``step < max_step`` are kept, so ``max_step=250``
    trains on steps 0..249. The default 500 keeps every step (games run to ~499).

    ``num_players`` can be ``"both"``, ``"2"``, or ``"4"``. Mode-specific
    filtering requires shards extracted with ``num_agents`` metadata.

    The per-batch CPU prep (fancy-index of the float16 rows) is parallelized
    across ``n_workers`` threads and prefetched, but batches are YIELDED IN THE
    EXACT SAME ORDER as the single-thread path — the rng / shuffle sequence is
    consumed identically in the main thread, and the GPU casts happen in the main
    thread in order — so training is bit-for-bit unchanged. This is purely a
    throughput optimization (keeps the otherwise-idle CPU cores feeding the GPU).
    Worker threads touch numpy only (CUDA stays single-threaded in the consumer).
    """
    import collections
    import concurrent.futures as _cf

    if n_workers is None:
        n_workers = int(os.environ.get("BC_LOADER_WORKERS", "16"))
    if prefetch is None:
        prefetch = int(os.environ.get("BC_PREFETCH", str(max(2 * n_workers, 8))))

    rng = np.random.default_rng(seed)
    order = list(range(len(shards)))
    if shuffle:
        rng.shuffle(order)

    def _plan():
        # Deterministic generator of (arrays, batch_index_array). rng is consumed
        # here in the SAME order as the original single-thread loop.
        for si in order:
            data = np.load(shards[si])
            ep = data["episode_id"]
            is_val = (np.abs(ep) % 10) < val_mod
            sel = is_val if want_val else ~is_val
            if winners_only:
                sel = sel & (data["reward"] > 0)
            if max_step is not None:
                sel = sel & (data["step"] < max_step)
            if num_players != "both":
                if "num_agents" not in data.files:
                    raise ValueError(
                        f"{shards[si]} has no num_agents array; re-extract shards "
                        "with offline.extract_transitions before using "
                        f"--num-players {num_players}."
                    )
                sel = sel & (data["num_agents"] == int(num_players))
            idx = np.nonzero(sel)[0]
            if idx.size == 0:
                continue
            if shuffle:
                rng.shuffle(idx)
            arrs = (data["obs"], data["launch_label"], data["target_label"],
                    data["slot_mask"], data["target_mask"], data["reward"])
            for start in range(0, idx.size, batch_size):
                yield arrs, idx[start:start + batch_size]

    def _prep(item):
        # CPU-only fancy-index (numpy memcpy releases the GIL -> threads scale).
        arrs, b = item
        return tuple(a[b] for a in arrs)

    if n_workers <= 0:
        for item in _plan():
            yield _to_gpu_batch(_prep(item), device)
        return

    it = _plan()
    with _cf.ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = collections.deque()
        for _ in range(prefetch):
            try:
                futures.append(ex.submit(_prep, next(it)))
            except StopIteration:
                break
        while futures:
            np_batch = futures.popleft().result()   # consumed strictly in order
            try:
                futures.append(ex.submit(_prep, next(it)))
            except StopIteration:
                pass
            yield _to_gpu_batch(np_batch, device)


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


def run_epoch(policy, shards, args, device, train: bool, optimizer=None, seed=0,
              log_cb=None):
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
            winners_only=args.winners_only, max_step=args.max_step,
            num_players=args.num_players,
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
            if train and log_cb is not None:
                log_cb(n_batches, logs)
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
    ap.add_argument("--winners-only", action="store_true",
                    help="Clone only winning seats (drop rows where reward <= 0). "
                         "Mirrors offline.extract_transitions --winners-only so it "
                         "works on already-extracted winners+losers shards without "
                         "re-extracting. Implies the value head sees a constant +1 "
                         "label, so --value-coef is forced to 0 (warn).")
    ap.add_argument("--num-players", choices=("both", "2", "4"), default="both",
                    help="Clone a specific player-count mode from shards that "
                         "include num_agents metadata. Default 'both' keeps all "
                         "2-player and 4-player rows.")
    ap.add_argument("--max-step", type=int, default=500,
                    help="Cap the per-game step used for training: keep only "
                         "transitions with step < MAX_STEP (0-indexed pre-action "
                         "step). E.g. 250 trains on steps 0..249. Default 500 "
                         "keeps every step (games run to ~499).")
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
    ap.add_argument("--wandb-log-every", type=int, default=200,
                    help="Log intra-epoch train metrics to W&B every N batches (0 disables).")
    args = ap.parse_args()

    shards = sorted(glob.glob(args.shards))
    if not shards:
        raise SystemExit(f"No shards matched: {args.shards}")
    device = torch.device(args.device)

    if args.max_step < 500:
        print(f"max-step: training on steps 0..{args.max_step - 1} only (step < {args.max_step}).")
    if args.num_players != "both":
        print(f"num-players: cloning only {args.num_players}-player rows.")
    if args.winners_only:
        print("winners-only: cloning only seats with reward > 0 (losers dropped).")
        if args.value_coef > 0:
            # Every kept row has reward == +1, so the value MSE would just drag
            # the critic to a constant 1 (no signal, and bad for the PPO warm
            # start). Disable it; use train_win_value_v32.py for P(win|state).
            print(f"  value-coef {args.value_coef} -> 0 (constant +1 label under winners-only)")
            args.value_coef = 0.0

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

    # Intra-epoch (per-batch) train logging so the W&B curves update continuously
    # during each epoch instead of only at the epoch boundary. Val stays per-epoch
    # (it needs a full validation pass). gstep is a global batch counter.
    gstep = [0]

    def _train_log_cb(_nb, logs):
        gstep[0] += 1
        if args.wandb_log_every > 0 and (gstep[0] % args.wandb_log_every == 0):
            wandb.log({
                "train_step/launch_loss": logs["launch_loss"],
                "train_step/target_loss": logs["target_loss"],
                "train_step/launch_acc": logs["launch_acc"],
                "train_step/target_acc": logs["target_acc"],
                "batch": gstep[0],
            })

    for epoch in range(args.epochs):
        t0 = time.time()
        tr = run_epoch(policy, shards, args, device, train=True, optimizer=optimizer, seed=epoch,
                       log_cb=(_train_log_cb if use_wandb else None))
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
                     "winners_only": bool(args.winners_only),
                     "num_players": args.num_players,
                     "max_step": int(args.max_step),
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
