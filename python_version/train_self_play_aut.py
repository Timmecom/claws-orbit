"""
train_self_play_aut.py — Phase-based self-play curriculum over the Rust env.

CPU runs the rollouts (thousands of envs, Rayon-parallel inside Rust;
opponent inference is a single batched PyTorch forward on CPU to avoid
thrashing the learner GPU). CUDA runs PPO training.

This version:
  - Uses the vendored `sb4` (frozen stable_baselines3 subset under
    python_version/sb4/).
  - Uses `RustOrbitWarsVecEnv` directly — no SubprocVecEnv, no multiprocessing.
  - Adjusts `n_steps` automatically for the large env count.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

# --------------------------------------------------------------------------
# Single-process Python-thread hygiene. Must be set before torch import.
# --------------------------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

if sys.platform == "win32":
    try:
        import psutil
        psutil.Process(os.getpid()).nice(psutil.HIGH_PRIORITY_CLASS)
    except Exception:
        pass

import torch
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

from sb4 import PPO
from sb4.common.callbacks import CheckpointCallback
from sb4.common.vec_env import VecMonitor, VecNormalize

from orbit_env import (
    OpponentPool,
    OrbitWarsTransformerPolicy,
    RustOrbitWarsVecEnv,
    SB3Opponent,
    resolve_opponent,
)


# ==========================================================================
# Curriculum
# ==========================================================================
PHASES = [
    {
        "name": "Phase 1 — Noop",
        "gen_count": 2,                                                      # 0 - 1
        "opponents": ["noop"],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.01,
        "target_kl": 0.02,
    },
    {
        "name": "Phase 2 — League of Fools",
        "gen_count": 20,                                                      # 2 - 11, 14 - 25 ##, 26 - 37, 38 - 49
        "opponents": [
            "noop", "noop_terrible", "center_obsessed", 
            "one_more_planet_shuttle", "one_ship_enemy", "center_obsessed", 
            "strongest_enemy_suicide", "delayed_starter_5pct_step200", 
            "starter", "starter"
            ],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.01,
        "target_kl": 0.02,
    },
    # {
    #     "name": "Phase 3 — League of Second-class Degenerates",
    #     "gen_count": 18, # 25 - 44
    #     "opponents": [
    #         "starter","one_ship_enemy", "rand_starter", "rand_starter_better", "weakest_source",
    #         "one_ship_neutral", "strongest_enemy_suicide",
    #         "farthest_target", "opener", "starter"
    #         ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
    {
        "name": "Phase 4 — Starter Crusher",
        "gen_count": 6,   # 45 - 52
        "opponents": ["starter","starter","strongest_enemy_suicide"],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.015,
        "target_kl": 0.02,
    },
    {
        "name": "Phase 5 — Starter Crusher + Others",
        "gen_count": 12,   # 45 - 52
        "opponents": ["starter","center_obsessed","starter","one_ship_neutral"],
        "num_players": 4,
        "log_std_init": None,
        "ent_coef": 0.01,
        "target_kl": 0.02,
    },
    # {
    #     "name": "Phase 3 — Division 2",
    #     "gen_count": 40,    # 53 - 92
    #     "opponents": [
    #         {
    #             "type": "self_pool",
    #             "latest_weight": 0.1,

    #             "recent_k": 8,
    #             "recent_weight": 0.46,

    #             "rule_agents": ["noop", "starter"],
    #             "rule_weight": 0.05,

    #             "best_model_path": "rl/checkpoints/training_stage_1/smoke2_11.zip",
    #             "best_weight": 0.12,

    #             "promoted_models": [
    #                 "rl/checkpoints/training_stage_1/smoke2_6.zip",
    #                 "rl/checkpoints/training_stage_1/smoke2_9.zip",
    #                 "rl/checkpoints/training_stage_1/smoke2_10.zip",
    #                 "rl/checkpoints/training_stage_1/smoke2_11.zip"
    #                 ],
    #             "promoted_weight": 0.5,
    #         }
    #     ],
    #     "num_players": 4,
    #     "log_std_init": None,
    #     "ent_coef": 0.01,
    #     "target_kl": 0.02,
    # },
]

STEPS_PER_GEN = 2_000_000
SELF_PLAY_FALLBACK = "random"

TRANSFORMER_KWARGS = dict(
    d_model=64,
    nhead=4,
    num_layers=2,
    dropout=0.0,
    log_std_min=-4.0,
    log_std_max=0.0,
)


# ==========================================================================
# Helpers
# ==========================================================================
def checkpoint_metadata_path(model_path: str) -> Path:
    path = Path(model_path)
    return path.with_suffix(path.suffix + ".meta.json")


def write_checkpoint_metadata(model_path: str, metadata: dict) -> None:
    meta_path = checkpoint_metadata_path(model_path)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def read_checkpoint_metadata(model_path: str) -> dict[str, Any] | None:
    meta_path = checkpoint_metadata_path(model_path)
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None


class MetadataCheckpointCallback(CheckpointCallback):
    def __init__(self, metadata_factory, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metadata_factory = metadata_factory

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = self._checkpoint_path(extension="zip")
            self.model.save(model_path)
            write_checkpoint_metadata(model_path, self.metadata_factory(self.num_timesteps, "periodic"))
            if self.verbose >= 2:
                print(f"Saving model checkpoint to {model_path}")
        return True


def summarize_opponent_spec(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        spec_type = spec.get("type", "dict")
        if spec_type == "self_pool":
            return f"self_pool[k={spec.get('recent_k', 0)}]"
        return spec_type
    return repr(spec)


def build_gen_schedule(phases):
    schedule = []
    for phase_idx, phase in enumerate(phases):
        opps = phase["opponents"]
        std_val = phase.get("log_std_init")
        ent_coef = phase.get("ent_coef", 0.0)
        target_kl = phase.get("target_kl", None)
        num_players = phase.get("num_players", 2)
        for local_gen in range(phase["gen_count"]):
            opponent_spec = opps[local_gen % len(opps)]
            schedule.append({
                "phase_idx": phase_idx,
                "phase_name": phase["name"],
                "opponent_spec": opponent_spec,
                "opponent_label": summarize_opponent_spec(opponent_spec),
                "num_players": num_players,
                "apply_std_init": (local_gen == 0 and std_val is not None),
                "log_std_init": std_val,
                "ent_coef": ent_coef,
                "target_kl": target_kl,
            })
    return schedule


def apply_std_override(model, std_value: float):
    with torch.no_grad():
        model.policy.log_std.fill_(math.log(std_value))
    if model.policy.optimizer is not None:
        for group in model.policy.optimizer.param_groups:
            for p in group["params"]:
                if p is model.policy.log_std:
                    state = model.policy.optimizer.state[p]
                    if state:
                        state["exp_avg"].zero_()
                        state["exp_avg_sq"].zero_()
    print(f"  [std override] std forced to {std_value:.4f}  (log_std = {math.log(std_value):.4f})")


def canonical_spec_key(spec: Any) -> str:
    if isinstance(spec, str):
        if spec.endswith((".zip", ".pt", ".onnx")):
            return str(Path(spec).resolve())
        return f"rule:{spec}"
    return json.dumps(spec, sort_keys=True)


def collect_prior_checkpoints(save_dir: str, run_name: str, before_generation: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    save_path = Path(save_dir)
    if not save_path.is_dir():
        return records

    for meta_path in save_path.glob("*.zip.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        model_path = meta_path.with_suffix("").with_suffix("")
        if not model_path.is_file():
            continue
        if meta.get("run_name") != run_name:
            continue
        generation = int(meta.get("generation", -1))
        if generation >= before_generation:
            continue

        total_timesteps = int(meta.get("total_timesteps", 0))
        kind = str(meta.get("checkpoint_kind", "unknown"))
        records.append({
            "path": str(model_path.resolve()),
            "generation": generation,
            "total_timesteps": total_timesteps,
            "kind": kind,
        })

    records.sort(key=lambda r: (r["generation"], r["total_timesteps"], 1 if r["kind"] == "final" else 0), reverse=True)
    return records


def add_pool_member(pool_members: dict[str, dict[str, Any]], spec: Any, raw_weight: float, source: str):
    if raw_weight <= 0:
        return
    key = canonical_spec_key(spec)
    entry = pool_members.get(key)
    if entry is None:
        pool_members[key] = {
            "spec": spec,
            "label": summarize_opponent_spec(spec),
            "raw_weight": float(raw_weight),
            "sources": [source],
        }
    else:
        entry["raw_weight"] += float(raw_weight)
        entry["sources"].append(source)


def build_self_pool_from_spec(
    *,
    pool_spec: dict[str, Any],
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    device: torch.device,
):
    pool_members: dict[str, dict[str, Any]] = {}

    latest_weight = float(pool_spec.get("latest_weight", 0.0))
    best_model_path = pool_spec.get("best_model_path")
    best_weight = float(pool_spec.get("best_weight", 0.0))
    promoted_models = list(pool_spec.get("promoted_models", []))
    promoted_weight = float(pool_spec.get("promoted_weight", 0.0))
    rule_agents = list(pool_spec.get("rule_agents", []))
    rule_weight = float(pool_spec.get("rule_weight", 0.0))
    recent_k = int(pool_spec.get("recent_k", 0) or 0)
    recent_weight = float(pool_spec.get("recent_weight", 0.0))
    deterministic = bool(pool_spec.get("deterministic", False))

    if latest_model_path is not None and latest_weight > 0:
        add_pool_member(pool_members, str(Path(latest_model_path).resolve()), latest_weight, "latest")

    if best_model_path and best_weight > 0:
        add_pool_member(pool_members, str(Path(best_model_path).resolve()), best_weight, "best")

    if promoted_models and promoted_weight > 0:
        each = promoted_weight / len(promoted_models)
        for spec in promoted_models:
            normalized_spec = str(Path(spec).resolve()) if isinstance(spec, str) and spec.endswith((".zip", ".pt", ".onnx")) else spec
            add_pool_member(pool_members, normalized_spec, each, "promoted")

    if rule_agents and rule_weight > 0:
        each = rule_weight / len(rule_agents)
        for spec in rule_agents:
            add_pool_member(pool_members, spec, each, "rule")

    if recent_k > 0 and recent_weight > 0:
        prior = collect_prior_checkpoints(save_dir=save_dir, run_name=run_name, before_generation=current_generation)
        existing = set(pool_members.keys())
        chosen_specs: list[str] = []
        for record in prior:
            key = canonical_spec_key(record["path"])
            if key in existing:
                continue
            chosen_specs.append(record["path"])
            existing.add(key)
            if len(chosen_specs) >= recent_k:
                break
        if chosen_specs:
            each = recent_weight / len(chosen_specs)
            for spec in chosen_specs:
                add_pool_member(pool_members, spec, each, "recent")

    if not pool_members:
        fallback_spec = str(Path(latest_model_path).resolve()) if latest_model_path else SELF_PLAY_FALLBACK
        print(f"  [self-pool] no valid members — falling back to {fallback_spec!r}")
        return resolve_opponent(fallback_spec)

    entries = []
    total = sum(member["raw_weight"] for member in pool_members.values())
    for member in pool_members.values():
        spec = member["spec"]
        if isinstance(spec, str) and spec.endswith((".zip", ".pt")):
            opponent = SB3Opponent(spec, device=device, deterministic=deterministic) # Updated this
        else:
            opponent = resolve_opponent(spec)
        entries.append({
            "label": member["label"],
            "opponent": opponent,
            "weight": member["raw_weight"] / total,
            "sources": member["sources"],
        })

    print("  [self-pool] members:")
    for entry in sorted(entries, key=lambda e: e["weight"], reverse=True):
        source_str = ",".join(entry["sources"])
        print(f"    - {entry['label']:<45} weight={entry['weight']:.3f}  from={source_str}")

    return OpponentPool(entries)


def resolve_gen_opponent(
    opponent_spec: Any,
    *,
    latest_model_path: str | None,
    current_generation: int,
    save_dir: str,
    run_name: str,
    device: torch.device,
):
    """Returns a callable opponent_fn for RustOrbitWarsVecEnv."""
    if opponent_spec == "self":
        if latest_model_path is None:
            print(f"  [self-play] no checkpoint yet — falling back to {SELF_PLAY_FALLBACK!r}")
            return resolve_opponent(SELF_PLAY_FALLBACK)
        print(f"  [self-play] opponent ← {latest_model_path}")
        return SB3Opponent(latest_model_path, device=device)

    if isinstance(opponent_spec, dict):
        spec_type = opponent_spec.get("type")
        if spec_type == "self_pool":
            return build_self_pool_from_spec(
                pool_spec=opponent_spec,
                latest_model_path=latest_model_path,
                current_generation=current_generation,
                save_dir=save_dir,
                run_name=run_name,
                device=device,
            )
        raise ValueError(f"Unknown opponent dict spec type: {spec_type!r}")

    return resolve_opponent(opponent_spec)


def build_checkpoint_metadata(
    *,
    run_name: str,
    generation: int,
    phase_index: int,
    phase_name: str,
    opponent_tag: str,
    num_players: int,
    total_timesteps: int,
    checkpoint_kind: str,
) -> dict:
    return {
        "run_name": run_name,
        "generation": int(generation),
        "phase_index": int(phase_index),
        "phase_name": str(phase_name),
        "opponent_tag": str(opponent_tag),
        "num_players": int(num_players),
        "total_timesteps": int(total_timesteps),
        "checkpoint_kind": str(checkpoint_kind),
        "recommended_policy_mode": "stochastic",
        "source": "python_version/train_self_play_aut.py",
    }


# ==========================================================================
# Main
# ==========================================================================
def main():
    gen_schedule = build_gen_schedule(PHASES)
    total_gens = len(gen_schedule)

    parser = argparse.ArgumentParser(
        description="Self-play curriculum over Rust OrbitWars (transformer policy)."
    )
    parser.add_argument("--run-name", type=str, default="self_play__")
    parser.add_argument("--total-timesteps", type=int, default=STEPS_PER_GEN)
    parser.add_argument("--num-envs", type=int, default=128,
                        help="Parallel Rust envs. Rollouts run on CPU via Rayon.")
    parser.add_argument("--num-players", type=int, default=2,
                        help="Agents per env (2 or 4).")
    parser.add_argument("--load-model", type=str, default=None)
    parser.add_argument("--start-gen", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=0,
                        help="PPO n_steps. 0 = auto (target ~65k transitions).")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoints-per-gen", type=int, default=10)
    parser.add_argument("--save-dir", type=str, default="rl/checkpoints/training_stage_1")
    parser.add_argument("--log-dir", type=str, default="rl/tensorboard")
    args = parser.parse_args()

    if args.start_gen >= total_gens:
        raise ValueError(f"--start-gen {args.start_gen} >= total generations {total_gens}")
    if args.checkpoints_per_gen <= 0:
        raise ValueError("--checkpoints-per-gen must be >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    auto_n_steps = max(500, 65536 // max(args.num_envs, 1)) if args.n_steps <= 0 else args.n_steps

    print("=" * 68)
    print(f"  PyTorch device : {device.type.upper()}")
    if device.type == "cuda":
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
    print(f"  Envs           : {args.num_envs}  (default num_players={args.num_players}, overriden per phase)")
    print(f"  Rollout device : CPU (Rayon inside Rust + opponent on CPU)")
    print(f"  n_steps        : {auto_n_steps}  (rollout = {args.num_envs * auto_n_steps:,} transitions)")
    print(f"  batch_size     : {args.batch_size}")
    print(f"  total_timesteps: {args.total_timesteps:,}")
    print(f"  checkpoints/gen: {args.checkpoints_per_gen}")
    print(f"  total gens     : {total_gens}  (start={args.start_gen})")
    print("=" * 68)
    print("  Generation schedule:")
    for g, s in enumerate(gen_schedule):
        mark = "  <--" if g == args.start_gen else ""
        print(f"    gen {g:>3}  |  {s['phase_name']:<28}  "
              f"opp={s['opponent_label']!r:<22}  p={s['num_players']}  ent={s['ent_coef']}  kl={s['target_kl']}{mark}")
    print("=" * 68)

    os.makedirs(args.save_dir, exist_ok=True)
    log_dir = os.path.join(args.log_dir, args.run_name)

    latest_model_path = None
    if args.load_model:
        latest_model_path = args.load_model
        if not os.path.isfile(latest_model_path):
            raise FileNotFoundError(f"--load-model missing: {latest_model_path}")
    elif args.start_gen > 0:
        latest_model_path = os.path.join(args.save_dir, f"{args.run_name}{args.start_gen - 1}.zip")
        if not os.path.isfile(latest_model_path):
            raise FileNotFoundError(f"resume checkpoint missing: {latest_model_path}")

    model = None
    if latest_model_path is not None:
        print(f"  [load model] Initializing from {latest_model_path}")
        model = PPO.load(
            latest_model_path,
            env=None,
            device=device,
            custom_objects={"learning_rate": args.learning_rate},
        )

    for gen in range(args.start_gen, total_gens):
        sched = gen_schedule[gen]

        print("\n" + "=" * 68)
        print(f"  GEN {gen:>3}  |  {sched['phase_name']}")
        print(f"  Opponent    : {sched['opponent_label']!r}")
        print(f"  Num Players : {sched['num_players']}")
        print(f"  ent_coef    : {sched['ent_coef']}")
        print(f"  target_kl   : {sched['target_kl']}")
        print(f"{'=' * 68}")

        opponent_fn = resolve_gen_opponent(
            sched["opponent_spec"],
            latest_model_path=latest_model_path,
            current_generation=gen,
            save_dir=args.save_dir,
            run_name=args.run_name,
            device=device,
        )

        seed_base = gen * args.num_envs * 100
        vec = RustOrbitWarsVecEnv(
            num_envs=args.num_envs,
            num_players=sched["num_players"],
            opponent_fn=opponent_fn,
            seed=seed_base,
            auto_reset=True,
        )
        env = VecMonitor(vec)
        # Obs is already in [-1, 1] (Rust normalizes); only standardise the
        # reward variance. `gamma` here MUST match the PPO discount used
        # below so the running return discount is consistent.
        env = VecNormalize(
            env,
            norm_obs=False,
            norm_reward=True,
            clip_reward=10.0,
            gamma=0.995,
        )

        if model is None:
            phase_std = sched["log_std_init"]
            log_std_init = math.log(phase_std) if phase_std is not None else 0.0
            ppo_kwargs = dict(
                policy=OrbitWarsTransformerPolicy,
                env=env,
                device=device,
                verbose=1,
                tensorboard_log=log_dir,
                learning_rate=args.learning_rate,
                n_steps=auto_n_steps,
                batch_size=args.batch_size,
                n_epochs=5,
                gamma=0.995,
                gae_lambda=0.95,
                clip_range=0.15,
                clip_range_vf=None,
                normalize_advantage=True,
                ent_coef=sched["ent_coef"],
                policy_kwargs={**TRANSFORMER_KWARGS},
            )
            if sched["target_kl"] is not None:
                ppo_kwargs["target_kl"] = sched["target_kl"]
            model = PPO(**ppo_kwargs)
        else:
            model.set_env(env)
            model.ent_coef = sched["ent_coef"]
            model.target_kl = sched["target_kl"]

            if sched["apply_std_init"]:
                apply_std_override(model, sched["log_std_init"])

        metadata_factory = lambda num_timesteps, checkpoint_kind, sched=sched, gen=gen: build_checkpoint_metadata(
            run_name=args.run_name,
            generation=gen,
            phase_index=sched["phase_idx"],
            phase_name=sched["phase_name"],
            opponent_tag=sched["opponent_label"],
            num_players=sched["num_players"],
            total_timesteps=num_timesteps,
            checkpoint_kind=checkpoint_kind,
        )
        checkpoint_cb = MetadataCheckpointCallback(
            save_freq=max(args.total_timesteps // (args.num_envs * args.checkpoints_per_gen), 1),
            save_path=args.save_dir,
            name_prefix=f"{args.run_name}ckpt_gen{gen}",
            metadata_factory=metadata_factory,
        )

        tb_tag = (f"gen{gen}_{sched['phase_name']}"
                  .replace(" ", "_").replace("—", "-"))
        print(f"  Training for {args.total_timesteps:,} steps  (TB tag: {tb_tag})")
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=checkpoint_cb,
            progress_bar=True,
            tb_log_name=tb_tag,
            reset_num_timesteps=True,
        )

        latest_model_path = os.path.join(args.save_dir, f"{args.run_name}{gen}.zip")
        model.save(latest_model_path)
        write_checkpoint_metadata(latest_model_path, metadata_factory(args.total_timesteps, "final"))
        print(f"  Saved gen {gen} -> {latest_model_path}")

        env.close()


    print("\n  All generations complete.")


if __name__ == "__main__":
    main()
