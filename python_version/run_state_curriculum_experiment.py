from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) in sys.path:
    sys.path.remove(str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

from sb4 import PPO
from orbit_env_v3 import OrbitWarsTransformerPolicyV3_1, RustOrbitWarsVecEnvV3


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MetricsCallback:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def __call__(self, _locals: dict[str, Any], _globals: dict[str, Any]) -> bool:
        infos = _locals.get("infos") or []
        for info in infos:
            if info:
                row = {
                    "is_success": float(info.get("is_success", 0.0)),
                    "invalid_action_rate": float(info.get("invalid_action_rate", 0.0)),
                    "no_op_rate": float(info.get("no_op_rate", 0.0)),
                    "launches_per_step": float(info.get("launches_per_step", 0.0)),
                    "planet_captures": float(info.get("planet_captures", 0.0)),
                    "planet_losses": float(info.get("planet_losses", 0.0)),
                    "curriculum_start": float(info.get("curriculum_start", 0.0)),
                    "mode": str(info.get("mode", "unknown")),
                }
                self.rows.append(row)
        return True

    def summary(self) -> dict[str, Any]:
        return _summarize_rows(self.rows)


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row]
    return float(np.mean(vals)) if vals else 0.0


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"episodes": len(rows)}
    for key in (
        "is_success",
        "invalid_action_rate",
        "no_op_rate",
        "launches_per_step",
        "planet_captures",
        "planet_losses",
        "curriculum_start",
    ):
        out[key] = _mean(rows, key)
    by_mode = {}
    for mode in ("2p", "4p"):
        mode_rows = [row for row in rows if row.get("mode") == mode]
        by_mode[mode] = {"episodes": len(mode_rows), "win_rate": _mean(mode_rows, "is_success")}
    out["by_mode"] = by_mode
    return out


def _make_env(
    *,
    num_envs: int,
    num_players: int,
    seed: int,
    opponent: str,
    minimal_infos: bool = False,
) -> RustOrbitWarsVecEnvV3:
    return RustOrbitWarsVecEnvV3(
        num_envs=num_envs,
        num_players=num_players,
        opponent_fn=opponent,
        seed=seed,
        auto_reset=True,
        v3_1=True,
        minimal_infos=minimal_infos,
    )


def train_one(
    *,
    label: str,
    args: argparse.Namespace,
    curriculum: bool,
) -> tuple[PPO, dict[str, Any]]:
    _set_seed(args.seed)
    env = _make_env(
        num_envs=args.num_envs,
        num_players=args.train_players,
        seed=args.seed,
        opponent=args.opponent,
        minimal_infos=False,
    )
    curriculum_config = {
        "enabled": curriculum,
        "buffer_size": args.state_buffer_size,
        "curriculum_frac": args.state_curriculum_frac,
        "warmup_steps": args.state_curriculum_warmup_steps,
        "priority_alpha": args.state_priority_alpha,
        "priority_signal": args.state_priority_signal,
        "min_step": args.state_min_step,
        "max_step": args.state_max_step,
        "seed": args.seed + (1000 if curriculum else 0),
        "sample_tags": tuple(tag for tag in args.state_sample_tags.split(",") if tag),
    }
    if curriculum:
        env.configure_state_curriculum(**curriculum_config)
        if args.state_buffer_load_path:
            env.load_state_curriculum(args.state_buffer_load_path)

    model = PPO(
        policy=OrbitWarsTransformerPolicyV3_1,
        env=env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        gamma=1.0,
        gae_lambda=0.95,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        clip_range=args.clip_range,
        target_kl=None,
        device=args.device,
        verbose=0,
        policy_kwargs=dict(
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=0.0,
        ),
    )
    metrics_cb = MetricsCallback()
    start = time.perf_counter()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=metrics_cb,
        progress_bar=False,
        reset_num_timesteps=True,
    )
    elapsed = time.perf_counter() - start
    diag = env.state_curriculum_diagnostics() if curriculum else {}
    train_summary = {
        "label": label,
        "curriculum": curriculum,
        "elapsed_sec": elapsed,
        "total_timesteps": args.total_timesteps,
        "episodes": metrics_cb.summary(),
        "curriculum_config": curriculum_config,
        "curriculum_diagnostics": diag,
    }
    env.close()
    return model, train_summary


def evaluate_fresh(
    model: PPO,
    *,
    args: argparse.Namespace,
    num_players: int,
    seed: int,
    opponent: str,
) -> dict[str, Any]:
    env = _make_env(
        num_envs=args.eval_envs,
        num_players=num_players,
        seed=seed,
        opponent=opponent,
        minimal_infos=False,
    )
    obs = env.reset()
    rows: list[dict[str, Any]] = []
    episode_start = np.ones((args.eval_envs,), dtype=bool)
    for _ in range(args.eval_max_steps):
        actions, _ = model.predict(obs, episode_start=episode_start, deterministic=args.eval_deterministic)
        obs, _rewards, dones, infos = env.step(actions)
        episode_start = np.asarray(dones, dtype=bool)
        for info in infos:
            if info:
                rows.append(
                    {
                        "is_success": float(info.get("is_success", 0.0)),
                        "invalid_action_rate": float(info.get("invalid_action_rate", 0.0)),
                        "no_op_rate": float(info.get("no_op_rate", 0.0)),
                        "launches_per_step": float(info.get("launches_per_step", 0.0)),
                        "planet_captures": float(info.get("planet_captures", 0.0)),
                        "planet_losses": float(info.get("planet_losses", 0.0)),
                        "curriculum_start": float(info.get("curriculum_start", 0.0)),
                        "mode": str(info.get("mode", f"{num_players}p")),
                    }
                )
        if len(rows) >= args.eval_episodes:
            break
    env.close()
    rows = rows[: args.eval_episodes]
    summary = _summarize_rows(rows)
    summary["num_players"] = num_players
    summary["fresh_start_only"] = True
    summary["opponent"] = opponent
    summary["seed"] = seed
    summary["deterministic"] = bool(args.eval_deterministic)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline vs state-set curriculum research run.")
    parser.add_argument("--out-dir", type=Path, default=Path("../experiments/state_curriculum/latest"))
    parser.add_argument("--seed", type=int, default=20260605)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--train-players", type=int, choices=(2, 4), default=2)
    parser.add_argument("--opponent", default="rust_random")
    parser.add_argument("--total-timesteps", type=int, default=32768)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--state-buffer-size", type=int, default=50_000)
    parser.add_argument("--state-curriculum-frac", type=float, default=0.10)
    parser.add_argument("--state-curriculum-warmup-steps", type=int, default=1024)
    parser.add_argument("--state-priority-alpha", type=float, default=0.60)
    parser.add_argument("--state-priority-signal", default="abs_gae_mean", choices=("abs_gae_mean", "abs_gae_max"))
    parser.add_argument("--state-min-step", type=int, default=0)
    parser.add_argument("--state-max-step", type=int, default=None)
    parser.add_argument("--state-sample-tags", default="")
    parser.add_argument("--state-buffer-load-path", type=Path, default=None)
    parser.add_argument("--curriculum-only", action="store_true")
    parser.add_argument("--curriculum-label", default="curriculum")
    parser.add_argument("--compare-report", type=Path, default=None)
    parser.add_argument("--eval-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=64)
    parser.add_argument("--eval-max-steps", type=int, default=1200)
    parser.add_argument("--eval-deterministic", action="store_true")
    parser.add_argument("--save-models", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": vars(args) | {"out_dir": str(args.out_dir)},
        "commands": {
            "baseline": "train_one(curriculum=False) inside run_state_curriculum_experiment.py",
            "curriculum": "train_one(curriculum=True) inside run_state_curriculum_experiment.py",
            "fresh_eval": "evaluate_fresh(... num_players=2/4)",
        },
    }

    trained: list[tuple[str, PPO]] = []
    train_report: dict[str, Any] = {}
    if not args.curriculum_only:
        baseline_model, baseline_train = train_one(label="baseline", args=args, curriculum=False)
        trained.append(("baseline", baseline_model))
        train_report["baseline"] = baseline_train
    curriculum_model, curriculum_train = train_one(label=args.curriculum_label, args=args, curriculum=True)
    trained.append((args.curriculum_label, curriculum_model))
    train_report[args.curriculum_label] = curriculum_train
    report["train"] = train_report

    evals = {}
    for label, model in trained:
        evals[label] = {
            "2p": evaluate_fresh(model, args=args, num_players=2, seed=args.seed + 10_000, opponent=args.opponent),
            "4p": evaluate_fresh(model, args=args, num_players=4, seed=args.seed + 20_000, opponent=args.opponent),
        }
    report["fresh_eval"] = evals

    if "baseline" in evals:
        b2 = evals["baseline"]["2p"]["is_success"]
        b4 = evals["baseline"]["4p"]["is_success"]
        c2 = evals[args.curriculum_label]["2p"]["is_success"]
        c4 = evals[args.curriculum_label]["4p"]["is_success"]
        report["comparison"] = {
            "2p_win_rate_delta": c2 - b2,
            "4p_win_rate_delta": c4 - b4,
            "mixed_equal_weight_delta": ((c2 + c4) / 2.0) - ((b2 + b4) / 2.0),
            "decision": "continue" if ((c2 + c4) >= (b2 + b4)) else "tune_or_reject_at_this_budget",
        }
    elif args.compare_report:
        baseline_report = json.loads(Path(args.compare_report).read_text(encoding="utf-8"))
        base_eval = baseline_report["fresh_eval"]["baseline"]
        b2 = float(base_eval["2p"]["is_success"])
        b4 = float(base_eval["4p"]["is_success"])
        c2 = evals[args.curriculum_label]["2p"]["is_success"]
        c4 = evals[args.curriculum_label]["4p"]["is_success"]
        report["comparison"] = {
            "baseline_report": str(args.compare_report),
            "2p_win_rate_delta": c2 - b2,
            "4p_win_rate_delta": c4 - b4,
            "mixed_equal_weight_delta": ((c2 + c4) / 2.0) - ((b2 + b4) / 2.0),
            "decision": "continue" if ((c2 + c4) >= (b2 + b4)) else "tune_or_reject_at_this_budget",
        }
    else:
        report["comparison"] = {"decision": "single_arm_no_baseline"}

    if args.save_models:
        for label, model in trained:
            model.save(str(args.out_dir / f"{label}.zip"))

    report_path = args.out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["comparison"], indent=2))
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
