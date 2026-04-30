"""Plot training metrics from TensorBoard event files into a timestamped PNG.

Reads events from --log-dir (default: /home/st6324034/orbit/claws-orbit/tb_logs)
and writes a multi-panel chart into --out-dir (default: training_charts/) using
a filename of the form `training_progress_YYYY-MM-DD_HH-MM-SS.png`. A symlink
`latest.png` in the same directory always points at the most recent chart.

Run during training to refresh the chart on demand.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PANELS: list[tuple[str, str, str]] = [
    ("rollout/ep_rew_mean", "Episode reward (mean)", "reward"),
    ("rollout/success_rate", "Win rate vs opponent", "rate"),
    ("rollout/ep_len_mean", "Episode length (turns)", "turns"),
    ("train/value_loss", "Value loss", "loss"),
    ("train/policy_gradient_loss", "Policy gradient loss", "loss"),
    ("train/entropy_loss", "Entropy loss (lower = sharper)", "loss"),
    ("train/explained_variance", "Explained variance (target → 1.0)", "frac"),
    ("train/approx_kl", "Approx KL (target ≤ target_kl)", "kl"),
    ("time/fps", "Throughput (env-steps/sec)", "fps"),
]


def collect_runs(log_dir: Path) -> list[tuple[str, EventAccumulator]]:
    runs: list[tuple[str, EventAccumulator]] = []
    for run_path in sorted(log_dir.rglob("events.out.tfevents.*")):
        rel = run_path.parent.relative_to(log_dir)
        ea = EventAccumulator(str(run_path.parent), size_guidance={"scalars": 0})
        ea.Reload()
        runs.append((str(rel), ea))
    return runs


def gen_index_from_run_name(name: str) -> int:
    token = name.split("/")[-1]
    if not token.startswith("gen"):
        return 0
    leading: list[str] = []
    for ch in token[3:]:
        if ch.isdigit():
            leading.append(ch)
        else:
            break
    return int("".join(leading)) if leading else 0


def plot(log_dir: Path, out_dir: Path, run_filter: str | None = None) -> None:
    runs = collect_runs(log_dir)
    if run_filter:
        runs = [(n, ea) for n, ea in runs if run_filter in n]
    if not runs:
        print(f"No event files under {log_dir}")
        return

    runs.sort(key=lambda t: gen_index_from_run_name(t[0]))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"training_progress_{timestamp}.png"

    fig, axes = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)
    axes_flat = axes.flatten()

    series_by_tag: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for name, ea in runs:
        gen = gen_index_from_run_name(name)
        for tag, _, _ in PANELS:
            if tag in ea.Tags().get("scalars", []):
                vals = ea.Scalars(tag)
                if vals:
                    series_by_tag[tag].append((gen, vals[-1].value))

    for ax, (tag, title, ylabel) in zip(axes_flat, PANELS):
        pts = series_by_tag.get(tag, [])
        if not pts:
            ax.set_title(f"{title} (no data)")
            ax.set_axis_off()
            continue
        pts.sort()
        xs = [g for g, _ in pts]
        ys = [v for _, v in pts]
        ax.plot(xs, ys, marker="o", linewidth=1.6)
        ax.set_title(title)
        ax.set_xlabel("Generation")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

    completed = max((gen_index_from_run_name(n) for n, _ in runs), default=-1) + 1
    fig.suptitle(
        f"Orbit Wars — claws-orbit training progress\n"
        f"gens completed: {completed}    captured: {timestamp}",
        fontsize=13,
        weight="bold",
    )

    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    latest = out_dir / "latest.png"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out_path.name)

    print(f"Saved → {out_path}")
    print(f"Symlink → {latest} -> {out_path.name}")
    print(f"runs: {len(runs)}  gens: {completed}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("/home/st6324034/orbit/claws-orbit/tb_logs"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/st6324034/orbit/claws-orbit/training_charts"),
    )
    parser.add_argument("--run-filter", type=str, default=None)
    args = parser.parse_args()

    plot(args.log_dir, args.out_dir, args.run_filter)


if __name__ == "__main__":
    main()
