"""Offline V3.2 win-probability training from replay-derived shards.

This is the value-model counterpart to ``train_bc_v31.py``. It reuses the
exact V3.2 policy shape from ``orbit_env_v3`` and trains the auxiliary
``win_value_net`` to predict ``P(win | state)`` from the terminal seat outcome
stored in offline extraction shards.

Typical local smoke run::

    python train_win_value_v32.py \
        --shards "../archive/offline/shards/shard_*.npz" \
        --out "../checkpoints_for_training/win_value_v32.pt" \
        --init "../checkpoints_for_training/bc_B_20e_3e4.pt" \
        --epochs 5 --batch-size 2048 --train-scope head

The output is a bare policy ``state_dict`` compatible with
``OrbitWarsTransformerPolicyV3_2``. A ``.meta.json`` sidecar records the
architecture, initialization source, split, and calibration metrics.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

from orbit_env_v3 import (
    OrbitWarsTransformerPolicyV3_2,
    V3_1_ACTION_DIM,
    V3_OBS_DIM,
    _load_custom_objects,
)


def build_policy(policy_kwargs: dict[str, Any], lr: float, device: torch.device) -> OrbitWarsTransformerPolicyV3_2:
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(V3_OBS_DIM,), dtype=np.float32)
    action_space = spaces.Box(low=0.0, high=1.0, shape=(V3_1_ACTION_DIM,), dtype=np.float32)
    policy = OrbitWarsTransformerPolicyV3_2(
        obs_space,
        action_space,
        lambda _progress: lr,
        **policy_kwargs,
    )
    return policy.to(device)


def _state_dict_from_checkpoint(path: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Load either a bare .pt policy state_dict or an SB4/PPO .zip policy."""
    suffix = Path(path).suffix.lower()
    if suffix == ".zip":
        from sb4.common.save_util import load_from_zip_file

        _data, params, _pytorch_vars = load_from_zip_file(
            path,
            device=device,
            custom_objects=_load_custom_objects(OrbitWarsTransformerPolicyV3_2),
        )
        if params is None or "policy" not in params:
            raise ValueError(f"Checkpoint has no policy state_dict: {path}")
        return params["policy"]

    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint payload: {path}")
    return state


def load_initial_weights(
    policy: OrbitWarsTransformerPolicyV3_2,
    init_path: str | None,
    *,
    device: torch.device,
    strict: bool = False,
) -> dict[str, list[str]]:
    if not init_path:
        return {"missing": [], "unexpected": []}
    state = _state_dict_from_checkpoint(init_path, device)
    result = policy.load_state_dict(state, strict=strict)
    return {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}


def set_trainable_scope(policy: torch.nn.Module, scope: str) -> list[str]:
    """Freeze/unfreeze parameters for a named value-training scope."""
    scope = scope.lower()
    trainable_prefixes: tuple[str, ...]
    if scope == "head":
        trainable_prefixes = ("win_value_net.",)
    elif scope == "critic":
        trainable_prefixes = ("win_value_net.", "features_extractor.", "mlp_extractor.")
    elif scope == "all":
        trainable_prefixes = ("",)
    else:
        raise ValueError(f"Unknown train scope: {scope}")

    names: list[str] = []
    for name, param in policy.named_parameters():
        enabled = any(name.startswith(prefix) for prefix in trainable_prefixes)
        param.requires_grad_(enabled)
        if enabled:
            names.append(name)
    return names


def smoothed_win_targets(rewards: np.ndarray, label_smoothing: float) -> np.ndarray:
    if not (0.0 <= float(label_smoothing) < 0.5):
        raise ValueError("label_smoothing must be in [0, 0.5)")
    hard = (np.asarray(rewards, dtype=np.float32) > 0.0).astype(np.float32)
    if label_smoothing == 0.0:
        return hard.reshape(-1, 1)
    lo = float(label_smoothing)
    hi = 1.0 - lo
    return np.where(hard > 0.5, hi, lo).astype(np.float32).reshape(-1, 1)


def _binary_expected_calibration_error(probs: np.ndarray, targets: np.ndarray, *, bins: int = 10) -> float:
    if probs.size == 0:
        return 0.0
    clipped = np.clip(probs.astype(np.float32, copy=False), 0.0, 1.0)
    hard = targets.astype(np.float32, copy=False)
    edges = np.linspace(0.0, 1.0, int(bins) + 1, dtype=np.float32)
    total = float(clipped.size)
    ece = 0.0
    for b in range(int(bins)):
        lo = edges[b]
        hi = edges[b + 1]
        if b == int(bins) - 1:
            mask = (clipped >= lo) & (clipped <= hi)
        else:
            mask = (clipped >= lo) & (clipped < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(np.mean(clipped[mask]))
        accuracy = float(np.mean(hard[mask]))
        ece += (count / total) * abs(confidence - accuracy)
    return float(ece)


def _binary_auc(probs: np.ndarray, targets: np.ndarray) -> float:
    hard = targets.astype(np.int8, copy=False)
    n_pos = int(hard.sum())
    n_neg = int(hard.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(probs, kind="mergesort")
    sorted_probs = probs[order]
    ranks = np.empty_like(sorted_probs, dtype=np.float64)
    start = 0
    while start < sorted_probs.size:
        end = start + 1
        while end < sorted_probs.size and sorted_probs[end] == sorted_probs[start]:
            end += 1
        ranks[start:end] = 0.5 * (start + 1 + end)
        start = end
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    pos_rank_sum = float(ranks[inv][hard == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _loss_weights(hard_targets: np.ndarray, balance_outcome: bool) -> np.ndarray:
    weights = np.ones_like(hard_targets, dtype=np.float32)
    if not balance_outcome or hard_targets.size == 0:
        return weights.reshape(-1, 1)
    pos = hard_targets > 0.5
    n_pos = int(pos.sum())
    n_neg = int(hard_targets.size - n_pos)
    if n_pos > 0:
        weights[pos] *= hard_targets.size / (2.0 * n_pos)
    if n_neg > 0:
        weights[~pos] *= hard_targets.size / (2.0 * n_neg)
    return weights.astype(np.float32).reshape(-1, 1)


def scan_dataset(shards: Iterable[str], val_mod: int) -> dict[str, float]:
    stats = {
        "rows": 0,
        "train_rows": 0,
        "val_rows": 0,
        "positive_rows": 0,
        "train_positive_rows": 0,
        "val_positive_rows": 0,
        "min_step": math.inf,
        "max_step": -math.inf,
    }
    for shard in shards:
        with np.load(shard) as data:
            reward = np.asarray(data["reward"], dtype=np.float32)
            ep = np.asarray(data["episode_id"], dtype=np.int64)
            step = np.asarray(data["step"], dtype=np.int32) if "step" in data else np.zeros_like(ep)
            is_val = (np.abs(ep) % 10) < int(val_mod)
            pos = reward > 0.0
            stats["rows"] += int(reward.size)
            stats["train_rows"] += int((~is_val).sum())
            stats["val_rows"] += int(is_val.sum())
            stats["positive_rows"] += int(pos.sum())
            stats["train_positive_rows"] += int((pos & ~is_val).sum())
            stats["val_positive_rows"] += int((pos & is_val).sum())
            if step.size:
                stats["min_step"] = min(stats["min_step"], int(step.min()))
                stats["max_step"] = max(stats["max_step"], int(step.max()))
    if stats["min_step"] == math.inf:
        stats["min_step"] = 0
        stats["max_step"] = 0
    for key in list(stats):
        stats[key] = float(stats[key])
    return stats


def iter_batches(
    shards: list[str],
    batch_size: int,
    device: torch.device,
    *,
    val_mod: int,
    want_val: bool,
    shuffle: bool,
    label_smoothing: float,
    balance_outcome: bool,
    seed: int,
    max_rows: int = 0,
):
    rng = np.random.default_rng(seed)
    order = list(range(len(shards)))
    if shuffle:
        rng.shuffle(order)
    yielded = 0
    for si in order:
        with np.load(shards[si]) as data:
            ep = np.asarray(data["episode_id"], dtype=np.int64)
            is_val = (np.abs(ep) % 10) < int(val_mod)
            sel = is_val if want_val else ~is_val
            idx = np.nonzero(sel)[0]
            if idx.size == 0:
                continue
            if shuffle:
                rng.shuffle(idx)
            obs = data["obs"]
            reward = np.asarray(data["reward"], dtype=np.float32)
            for start in range(0, idx.size, int(batch_size)):
                b = idx[start:start + int(batch_size)]
                if max_rows > 0:
                    remaining = int(max_rows) - yielded
                    if remaining <= 0:
                        return
                    b = b[:remaining]
                targets_np = smoothed_win_targets(reward[b], label_smoothing)
                hard_np = (reward[b] > 0.0).astype(np.float32)
                weights_np = _loss_weights(hard_np, balance_outcome)
                yielded += int(b.size)
                yield (
                    torch.as_tensor(obs[b].astype(np.float32), device=device),
                    torch.as_tensor(targets_np, device=device),
                    torch.as_tensor(weights_np, device=device),
                    hard_np,
                )


def run_epoch(
    policy: OrbitWarsTransformerPolicyV3_2,
    shards: list[str],
    args,
    device: torch.device,
    *,
    train: bool,
    optimizer: torch.optim.Optimizer | None = None,
    seed: int = 0,
) -> dict[str, float]:
    policy.train(train)
    losses: list[float] = []
    all_probs: list[np.ndarray] = []
    all_hard: list[np.ndarray] = []
    ctx = torch.enable_grad() if train else torch.no_grad()
    max_rows = int(args.max_train_rows if train else args.max_val_rows)
    with ctx:
        for obs, targets, weights, hard_np in iter_batches(
            shards,
            args.batch_size,
            device,
            val_mod=args.val_mod,
            want_val=not train,
            shuffle=train,
            label_smoothing=args.label_smoothing,
            balance_outcome=args.balance_outcome,
            seed=seed,
            max_rows=max_rows,
        ):
            logits = policy.predict_win_logits(obs)
            loss_per = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            loss = (loss_per * weights).mean()
            if train:
                if optimizer is None:
                    raise ValueError("optimizer is required for training")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in policy.parameters() if p.requires_grad],
                        args.max_grad_norm,
                    )
                optimizer.step()
            with torch.no_grad():
                probs = torch.sigmoid(logits.detach()).float().cpu().numpy().reshape(-1)
            losses.append(float(loss.detach().cpu().item()))
            all_probs.append(probs)
            all_hard.append(hard_np.reshape(-1))

    if not losses:
        return {
            "loss": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "auc": float("nan"),
            "acc": 0.0,
            "pred_mean": 0.0,
            "pred_std": 0.0,
            "positive_rate": 0.0,
            "n_rows": 0.0,
            "n_batches": 0.0,
        }
    probs_np = np.concatenate(all_probs).astype(np.float32)
    hard_np = np.concatenate(all_hard).astype(np.float32)
    return {
        "loss": float(np.mean(losses)),
        "brier": float(np.mean((probs_np - hard_np) ** 2)),
        "ece": _binary_expected_calibration_error(probs_np, hard_np, bins=args.ece_bins),
        "auc": _binary_auc(probs_np, hard_np),
        "acc": float(np.mean((probs_np >= 0.5) == (hard_np > 0.5))),
        "pred_mean": float(np.mean(probs_np)),
        "pred_std": float(np.std(probs_np)),
        "positive_rate": float(np.mean(hard_np > 0.5)),
        "n_rows": float(hard_np.size),
        "n_batches": float(len(losses)),
    }


def _jsonable_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, value in metrics.items():
        vf = float(value)
        out[key] = None if math.isnan(vf) else vf
    return out


def save_policy_checkpoint(
    policy: OrbitWarsTransformerPolicyV3_2,
    out_path: str,
    *,
    meta: dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(policy.state_dict(), out_path)
    with open(out_path + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline V3.2 P(win | state) trainer.")
    ap.add_argument("--shards", required=True, help="Glob for offline shard_*.npz files.")
    ap.add_argument("--out", required=True, help="Output bare V3.2 policy state_dict .pt.")
    ap.add_argument("--init", default=None, help="Optional .pt or .zip policy/PPO checkpoint to initialize from.")
    ap.add_argument("--init-strict", action="store_true", help="Require exact init state_dict match.")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--early-stop-patience", type=int, default=0,
                    help="Stop after this many epochs without val-loss improvement. 0 disables.")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.0,
                    help="Minimum val-loss drop counted as an early-stop improvement.")
    ap.add_argument("--train-scope", choices=("head", "critic", "all"), default="head")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--balance-outcome", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--val-mod", type=int, default=1, help="Episode ids with abs(id) %% 10 < val_mod are validation.")
    ap.add_argument("--ece-bins", type=int, default=10)
    ap.add_argument("--max-train-rows", type=int, default=0, help="Debug cap; 0 means all train rows.")
    ap.add_argument("--max-val-rows", type=int, default=0, help="Debug cap; 0 means all validation rows.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--nhead", type=int, default=4)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--use-reachability-summary", action="store_true")
    ap.add_argument("--use-relation-target-keys", action="store_true")
    ap.add_argument("--use-source-conditioned-targets", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="orbit-offline-rl")
    ap.add_argument("--wandb-name", default=None)
    args = ap.parse_args()

    shards = sorted(glob.glob(args.shards))
    if not shards:
        raise SystemExit(f"No shards matched: {args.shards}")
    if not (0 <= args.val_mod <= 9):
        raise SystemExit("--val-mod must be in [0, 9]")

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
    stats = scan_dataset(shards, args.val_mod)
    print(f"shards: {len(shards)}  rows={int(stats['rows']):,}  device={device}")
    print(
        "split: "
        f"train={int(stats['train_rows']):,} pos={int(stats['train_positive_rows']):,}  "
        f"val={int(stats['val_rows']):,} pos={int(stats['val_positive_rows']):,}"
    )
    print(f"policy_kwargs: {policy_kwargs}")

    policy = build_policy(policy_kwargs, args.lr, device)
    init_result = load_initial_weights(policy, args.init, device=device, strict=args.init_strict)
    if args.init:
        print(
            f"init: {args.init}  missing={len(init_result['missing'])} "
            f"unexpected={len(init_result['unexpected'])}"
        )
        if init_result["missing"]:
            print(f"  missing sample: {init_result['missing'][:6]}")
        if init_result["unexpected"]:
            print(f"  unexpected sample: {init_result['unexpected'][:6]}")

    trainable_names = set_trainable_scope(policy, args.train_scope)
    print(f"train_scope: {args.train_scope}  trainable_params={len(trainable_names)}")
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    use_wandb = bool(args.wandb)
    if use_wandb:
        import wandb

        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or os.path.basename(args.out),
            config={**vars(args), "stage": "win_value_v32", "n_shards": len(shards), **stats},
        )

    best_val = float("inf")
    best_meta: dict[str, Any] | None = None
    epochs_without_improvement = 0
    for epoch in range(int(args.epochs)):
        t0 = time.time()
        tr = run_epoch(policy, shards, args, device, train=True, optimizer=optimizer, seed=epoch)
        va = run_epoch(policy, shards, args, device, train=False, seed=epoch)
        dt = time.time() - t0
        print(
            f"epoch {epoch:3d}  "
            f"train loss={tr['loss']:.4f} brier={tr['brier']:.4f} ece={tr['ece']:.4f} "
            f"pred={tr['pred_mean']:.3f}+/-{tr['pred_std']:.3f}  "
            f"val loss={va['loss']:.4f} brier={va['brier']:.4f} ece={va['ece']:.4f} "
            f"auc={va['auc']:.3f} acc={va['acc']:.3f} "
            f"({dt:.1f}s, {int(tr['n_batches'])}tr/{int(va['n_batches'])}val)"
        )
        if use_wandb:
            payload = {"epoch": epoch, "epoch_sec": dt}
            payload.update({f"train/{k}": v for k, v in tr.items()})
            payload.update({f"val/{k}": v for k, v in va.items()})
            wandb.log(payload)
        improved = (
            va["n_rows"] > 0
            and va["loss"] < (best_val - float(args.early_stop_min_delta))
        )
        if improved:
            best_val = va["loss"]
            epochs_without_improvement = 0
            best_meta = {
                "stage": "win_value_v32",
                "space_version": "v3.2",
                "policy_kwargs": policy_kwargs,
                "init": args.init,
                "init_result": init_result,
                "train_scope": args.train_scope,
                "trainable_param_names": trainable_names,
                "label_smoothing": args.label_smoothing,
                "balance_outcome": args.balance_outcome,
                "val_mod": args.val_mod,
                "epoch": epoch,
                "dataset": stats,
                "train_metrics": _jsonable_metrics(tr),
                "val_metrics": _jsonable_metrics(va),
            }
            save_policy_checkpoint(policy, args.out, meta=best_meta)
            print(f"  saved best -> {args.out}")
        elif va["n_rows"] > 0:
            epochs_without_improvement += 1
            if args.early_stop_patience > 0:
                print(
                    f"  early-stop patience: {epochs_without_improvement}/"
                    f"{args.early_stop_patience}"
                )
                if epochs_without_improvement >= args.early_stop_patience:
                    print(
                        "  early stopping: validation loss has not improved "
                        f"by at least {args.early_stop_min_delta:g} for "
                        f"{args.early_stop_patience} epochs"
                    )
                    break

    final_meta = {
        "stage": "win_value_v32",
        "space_version": "v3.2",
        "policy_kwargs": policy_kwargs,
        "init": args.init,
        "init_result": init_result,
        "train_scope": args.train_scope,
        "trainable_param_names": trainable_names,
        "label_smoothing": args.label_smoothing,
        "balance_outcome": args.balance_outcome,
        "val_mod": args.val_mod,
        "dataset": stats,
        "best_val_loss": None if math.isinf(best_val) else best_val,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "epochs_without_improvement": epochs_without_improvement,
        "best": best_meta,
    }
    save_policy_checkpoint(policy, args.out + ".final.pt", meta=final_meta)
    print(f"done. best val loss = {best_val:.4f}")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
