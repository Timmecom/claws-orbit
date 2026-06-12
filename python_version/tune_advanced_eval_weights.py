"""Tune advanced heuristic-eval weights from extracted feature shards.

This consumes shards produced by ``offline.extract_advanced_eval_features`` and
fits a small logistic model over the raw heuristic term values. It is
intentionally numpy-only so it can run wherever the replay tooling runs.

The target is strict win/loss: ``y == 1`` only for the manifest winner, and
``0`` for every other seat. There is no second-place or third-place reward.

This script is ready for the tuning pass, but do not run it on the full archive
until explicitly approved.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np


EPS = 1.0e-7


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    term_names: list[str]
    shards: list[str]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    pos = int(y.sum())
    neg = int(len(y) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    pos_rank_sum = float(ranks[y > 0.5].sum())
    return (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def _iter_shards(patterns: Iterable[str]) -> list[str]:
    out: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            out.extend(matches)
        elif os.path.exists(pattern):
            out.append(pattern)
    return sorted(dict.fromkeys(out))


def load_dataset(patterns: list[str], *, max_rows: int = 0, val_mod: int = 10) -> tuple[Dataset, np.ndarray]:
    shards = _iter_shards(patterns)
    if not shards:
        raise SystemExit(f"No shards matched: {patterns}")

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    eps: list[np.ndarray] = []
    names: list[str] | None = None
    remaining = int(max_rows)
    for shard in shards:
        with np.load(shard, allow_pickle=False) as data:
            shard_names = [str(x) for x in data["term_names"].tolist()]
            if names is None:
                names = shard_names
            elif names != shard_names:
                raise ValueError(f"term schema mismatch in {shard}")
            x = np.asarray(data["x"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.float32)
            episode_id = np.asarray(data["episode_id"], dtype=np.int64)
            if remaining > 0 and len(x) > remaining:
                x = x[:remaining]
                y = y[:remaining]
                episode_id = episode_id[:remaining]
            xs.append(x)
            ys.append(y)
            eps.append(episode_id)
            if remaining > 0:
                remaining -= len(x)
                if remaining <= 0:
                    break
    assert names is not None
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    episode_id = np.concatenate(eps, axis=0)
    val_mask = (np.abs(episode_id) % int(val_mod)) == 0
    if not np.any(val_mask) or np.all(val_mask):
        rng = np.random.default_rng(12345)
        val_mask = rng.random(len(y)) < 0.1
    return Dataset(x=x, y=y, term_names=names, shards=shards), val_mask


def standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train_x.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1.0e-6, 1.0, std).astype(np.float32)
    return ((all_x - mean) / std).astype(np.float32), mean, std


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    l2: float,
    seed: int,
    early_stopping_patience: int,
) -> tuple[np.ndarray, float, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    _n, d = x.shape
    w = np.zeros(d, dtype=np.float32)
    b = float(np.clip(math.log((float(y[train_mask].mean()) + EPS) / (1.0 - float(y[train_mask].mean()) + EPS)), -10.0, 10.0))
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_b = 0.0
    v_b = 0.0
    train_idx = np.flatnonzero(train_mask)
    best_w = w.copy()
    best_b = b
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    beta1 = 0.9
    beta2 = 0.999
    t = 0
    for epoch in range(1, int(epochs) + 1):
        rng.shuffle(train_idx)
        for start in range(0, len(train_idx), int(batch_size)):
            idx = train_idx[start:start + int(batch_size)]
            xb = x[idx]
            yb = y[idx]
            p = _sigmoid(xb @ w + b).astype(np.float32)
            err = p - yb
            grad_w = (xb.T @ err) / max(1, len(idx)) + float(l2) * w
            grad_b = float(err.mean())
            t += 1
            m_w = beta1 * m_w + (1.0 - beta1) * grad_w
            v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
            mw_hat = m_w / (1.0 - beta1 ** t)
            vw_hat = v_w / (1.0 - beta2 ** t)
            mb_hat = m_b / (1.0 - beta1 ** t)
            vb_hat = v_b / (1.0 - beta2 ** t)
            w -= float(lr) * mw_hat / (np.sqrt(vw_hat) + 1.0e-8)
            b -= float(lr) * mb_hat / (math.sqrt(vb_hat) + 1.0e-8)
        train_pred = _sigmoid(x[train_mask] @ w + b)
        val_pred = _sigmoid(x[val_mask] @ w + b)
        train_loss = _log_loss(y[train_mask], train_pred)
        val_loss = _log_loss(y[val_mask], val_pred)
        row = {
            "epoch": int(epoch),
            "train_log_loss": train_loss,
            "val_log_loss": val_loss,
            "train_brier": _brier(y[train_mask], train_pred),
            "val_brier": _brier(y[val_mask], val_pred),
            "train_auc": _auc(y[train_mask], train_pred),
            "val_auc": _auc(y[val_mask], val_pred),
        }
        history.append(row)
        improved = val_loss < best_val - 1.0e-6
        if improved:
            best_val = val_loss
            best_epoch = epoch
            best_w = w.copy()
            best_b = b
            stale = 0
        else:
            stale += 1
        print(
            f"epoch {epoch:4d} train_logloss={train_loss:.6f} "
            f"val_logloss={val_loss:.6f} best_epoch={best_epoch}"
        )
        if early_stopping_patience > 0 and stale >= early_stopping_patience:
            print(f"early stopping at epoch {epoch}; best_epoch={best_epoch} best_val_logloss={best_val:.6f}")
            break
    return best_w, best_b, history


def metrics(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, mask: np.ndarray) -> dict[str, float]:
    p = _sigmoid(x[mask] @ w + b)
    yy = y[mask]
    return {
        "rows": int(mask.sum()),
        "positives": int(yy.sum()),
        "win_rate": float(yy.mean()) if len(yy) else float("nan"),
        "log_loss": _log_loss(yy, p),
        "brier": _brier(yy, p),
        "auc": _auc(yy, p),
        "mean_pred": float(p.mean()) if len(p) else float("nan"),
    }


def write_plots(history: list[dict[str, float]], out_path: str) -> None:
    if not out_path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        with open(out_path + ".plot_error.txt", "w", encoding="utf-8") as fh:
            fh.write(f"matplotlib unavailable: {exc}\n")
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [h["train_log_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_log_loss"] for h in history], label="val")
    axes[0].set_title("Log Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(epochs, [h["train_brier"] for h in history], label="train")
    axes[1].plot(epochs, [h["val_brier"] for h in history], label="val")
    axes[1].set_title("Brier")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[2].plot(epochs, [h["train_auc"] for h in history], label="train")
    axes[2].plot(epochs, [h["val_auc"] for h in history], label="val")
    axes[2].set_title("AUC")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune advanced eval logistic weights from feature shards.")
    ap.add_argument("--features", nargs="+", default=["../archive/bowwow_fresh/advanced_eval_features/advanced_eval_*.npz"])
    ap.add_argument("--out", default="../archive/bowwow_fresh/advanced_eval_weights.json")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--l2", type=float, default=1.0e-4)
    ap.add_argument("--val-mod", type=int, default=10)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--early-stopping-patience", type=int, default=15)
    ap.add_argument("--plot-out", default="",
                    help="Optional PNG path for train/validation curves.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Only inspect shards and split; do not fit or write weights.")
    args = ap.parse_args()

    dataset, val_mask = load_dataset(args.features, max_rows=args.max_rows, val_mod=args.val_mod)
    train_mask = ~val_mask
    print(
        f"loaded rows={len(dataset.y):,} terms={len(dataset.term_names)} "
        f"train={int(train_mask.sum()):,} val={int(val_mask.sum()):,} "
        f"win_rate={float(dataset.y.mean()):.4f}"
    )
    if args.dry_run:
        print("dry-run only; no tuning performed")
        return

    x_std, mean, std = standardize(dataset.x[train_mask], dataset.x)
    w_std, b, history = fit_logistic(
        x_std,
        dataset.y,
        train_mask,
        val_mask,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        l2=args.l2,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
    )
    train_metrics = metrics(x_std, dataset.y, w_std, b, train_mask)
    val_metrics = metrics(x_std, dataset.y, w_std, b, val_mask)
    write_plots(history, args.plot_out)

    # Convert standardized weights back to raw term-value space for Rust config.
    raw_weights = (w_std / std).astype(np.float64)
    raw_intercept = float(b - np.sum((mean / std) * w_std))
    payload = {
        "schema": "advanced_eval_weight_profile_v1",
        "target": "strict_manifest_winner_only",
        "features": dataset.term_names,
        "intercept": raw_intercept,
        "weights": {name: float(weight) for name, weight in zip(dataset.term_names, raw_weights)},
        "standardized": {
            "intercept": float(b),
            "weights": {name: float(weight) for name, weight in zip(dataset.term_names, w_std)},
            "mean": {name: float(value) for name, value in zip(dataset.term_names, mean)},
            "std": {name: float(value) for name, value in zip(dataset.term_names, std)},
        },
        "metrics": {"train": train_metrics, "val": val_metrics},
        "history": history,
        "best_epoch": min(history, key=lambda h: h["val_log_loss"])["epoch"] if history else 0,
        "config": vars(args),
        "source_shards": dataset.shards,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps({"train": train_metrics, "val": val_metrics, "out": args.out}, indent=2))


if __name__ == "__main__":
    main()
