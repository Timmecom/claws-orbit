#!/usr/bin/env python3
"""Build Kaggle packages for V3.2 timing probes.

This follows package_v3.py's Rust-backed packaging style, but swaps in a
lookahead main.py. Runtime Rust is mandatory: no Python physics fallback is
generated.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

try:
    import package as v2pkg
    import package_v3 as v3pkg
except ModuleNotFoundError:
    from submissions import package as v2pkg
    from submissions import package_v3 as v3pkg

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

_MAIN_TEMPLATE_FILENAME = "_main_template_adv_2.py"


def _render_main_adv_2(
    *,
    is_v3_1: bool,
    policy_kwargs: dict,
    num_candidates: int,
    num_rollouts: int,
    rollout_horizon: int,
    rollout_type: int,
    mcts_seed: int,
    opponent_agent: str,
    use_learned_value: bool,
    immediate_value_weight: float,
) -> str:
    path = Path(__file__).resolve().parent / _MAIN_TEMPLATE_FILENAME
    if not path.exists():
        raise SystemExit(f"V3.2 main.py template not found at {path}")
    consts = v3pkg.capture_constants()
    rendered = path.read_text(encoding="utf-8")

    max_planets = int(consts["V3_MAX_NORMAL_PLANETS"])
    if is_v3_1:
        action_dim = max_planets * 2
        action_channels = 2
        launch_choices = 2
        action_logits_per_planet = 2 + int(consts["V3_TARGET_INDEX_DIM"])
    else:
        action_dim = int(consts["V3_ACTION_DIM"])
        action_channels = 3
        launch_choices = int(consts["V3_LAUNCH_CHOICES"])
        action_logits_per_planet = int(consts["V3_ACTION_LOGITS_PER_PLANET"])

    replacements = {
        "MAX_PLANETS": max_planets,
        "OBS_DIM": int(consts["V3_OBS_DIM"]),
        "ACTION_DIM": action_dim,
        "PLANET_FEATS": int(consts["V3_PLANET_FEATS"]),
        "GLOBAL_FEATS": int(consts["V3_GLOBAL_FEATS"]),
        "MY_PLANET_BLOCK": int(consts["V3_MY_PLANET_BLOCK"]),
        "ENEMY_PLANET_BLOCK": int(consts["V3_ENEMY_PLANET_BLOCK"]),
        "PLAYER_FEATS": int(consts["V3_PLAYER_FEATS"]),
        "QUADRANT_FEATS": int(consts["V3_QUADRANT_FEATS"]),
        "BOARDSPEC_FEATS": int(consts["V3_BOARDSPEC_FEATS"]),
        "EXPANSION_FEATS": int(consts["V3_EXPANSION_FEATS"]),
        "MAX_EXPANSION_CANDIDATES": int(consts["V3_MAX_EXPANSION_CANDIDATES"]),
        "LAUNCH_CHOICES": launch_choices,
        "SHIP_BUCKETS": int(consts["V3_SHIP_BUCKETS"]),
        "TARGET_INDEX_DIM": int(consts["V3_TARGET_INDEX_DIM"]),
        "ACTION_CHANNELS": action_channels,
        "ACTION_LOGITS_PER_PLANET": action_logits_per_planet,
        "V3_ACTION_LOGITS_PER_PLANET": int(consts["V3_ACTION_LOGITS_PER_PLANET"]),
        "V3_1_MODE": is_v3_1,
        "POLICY_KWARGS": policy_kwargs or {},
        "NUM_CANDIDATES": num_candidates,
        "NUM_ROLLOUTS": num_rollouts,
        "ROLLOUT_HORIZON": rollout_horizon,
        "ROLLOUT_TYPE": rollout_type,
        "MCTS_SEED": mcts_seed,
        "OPPONENT_AGENT": opponent_agent,
        "USE_LEARNED_VALUE": use_learned_value,
        "IMMEDIATE_VALUE_WEIGHT": immediate_value_weight,
    }
    for name, value in replacements.items():
        rendered = rendered.replace(f"{{{{{name}}}}}", repr(value))
    unresolved = sorted(set(re.findall(r"{{([A-Z0-9_]+)}}", rendered)))
    if unresolved:
        raise SystemExit(f"V3.2 main.py template has unresolved placeholders: {unresolved}")
    return rendered


def _scenario_tag(args: argparse.Namespace, is_v3_1: bool) -> str:
    version = "v3_1" if is_v3_1 else "v3"
    value_tag = "_value" if getattr(args, "use_learned_value", False) else ""
    return (
        f"adv2_k{args.num_candidates}"
        f"_x{args.num_rollouts}"
        f"_h{args.rollout_horizon}"
        f"_{args.opponent_agent}"
        f"{value_tag}"
        f"_{version}"
    )


def main() -> None:
    repo = REPO_ROOT
    parser = argparse.ArgumentParser(description="Package a V3/V3.1 checkpoint with Rust-only V3.2 lookahead.")
    parser.add_argument("checkpoint_zip", type=Path, help="Path to the V3/V3.1 .zip checkpoint.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output tar.gz path.")
    parser.add_argument("--keep-build", action="store_true")
    parser.add_argument("--no-sanity", action="store_true")
    parser.add_argument("--orbit-env-src", type=Path, default=repo / "python_version" / "orbit_env_v3.py")
    parser.add_argument("--sb4-src", type=Path, default=repo / "submissions" / "sb4")
    parser.add_argument("--sample-tar", type=Path, default=repo / "submissions" / "sample.tar.gz")
    parser.add_argument("--orbit-wars-rs-wheel", type=Path, action="append", default=None)
    parser.add_argument("--orbit-wars-rs-src", type=Path, default=None)
    parser.add_argument("--bundle-installed-orbit-wars-rs", action="store_true")
    parser.add_argument("--allow-non-linux-orbit-wars-rs", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--num-candidates", type=int, default=5)
    parser.add_argument("--num-rollouts", type=int, default=1)
    parser.add_argument("--rollout-horizon", type=int, default=50)
    parser.add_argument("--rollout-type", type=int, default=0)
    parser.add_argument("--mcts-seed", type=int, default=42)
    parser.add_argument("--opponent-agent", type=str, default="bleed_03h")
    parser.add_argument("--use-learned-value", action="store_true")
    parser.add_argument("--immediate-value-weight", type=float, default=0.35)
    args = parser.parse_args()

    ckpt = args.checkpoint_zip.resolve()
    if not ckpt.exists():
        raise SystemExit(f"checkpoint_zip not found: {ckpt}")
    for p in (args.orbit_env_src, args.sb4_src, args.sample_tar):
        if not p.exists():
            raise SystemExit(f"required input missing: {p}")
    rust_sources = [
        args.orbit_wars_rs_src is not None,
        bool(args.orbit_wars_rs_wheel),
        bool(args.bundle_installed_orbit_wars_rs),
    ]
    if sum(rust_sources) != 1:
        raise SystemExit(
            "V3.2 packages require exactly one Rust source: --orbit-wars-rs-wheel, "
            "--orbit-wars-rs-src, or --bundle-installed-orbit-wars-rs."
        )

    consts = v3pkg.capture_constants()
    meta = v3pkg._read_meta(ckpt)
    policy_kwargs = v3pkg._extract_policy_kwargs(v3pkg._read_checkpoint_data(ckpt))
    space_version = str(meta.get("space_version") or "v3.1").lower()
    is_v3_2 = space_version in {"v3.2", "v3_2", "3.2"}
    is_v3_1 = space_version in {"v3.1", "v3_1", "3.1"} or is_v3_2
    if args.use_learned_value and not is_v3_2:
        raise SystemExit("--use-learned-value requires a checkpoint with metadata space_version='v3.2'")
    tag = _scenario_tag(args, is_v3_1)
    if is_v3_2:
        tag = tag.replace("_v3_1", "_v3_2")
    out_path = args.output.resolve() if args.output else (repo / "submissions" / f"{ckpt.stem}_{tag}.tar.gz").resolve()

    print(f"[package_adv_2] checkpoint       = {ckpt}")
    print(f"[package_adv_2] output           = {out_path}")
    print(f"[package_adv_2] space_version    = {'v3.2' if is_v3_2 else ('v3.1' if is_v3_1 else 'v3')}")
    print(f"[package_adv_2] constants        = obs:{consts['V3_OBS_DIM']} planets:{consts['V3_MAX_NORMAL_PLANETS']}")
    print(f"[package_adv_2] candidates       = {args.num_candidates}")
    print(f"[package_adv_2] rollouts         = {args.num_rollouts}")
    print(f"[package_adv_2] horizon          = {args.rollout_horizon}")
    print(f"[package_adv_2] opponent_agent   = {args.opponent_agent}")
    print(f"[package_adv_2] learned_value    = {args.use_learned_value}")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_adv2_"))
    try:
        pol_size = v2pkg._extract_policy(ckpt, stage / "policy.pth")
        print(f"[package_adv_2] extracted policy.pth ({pol_size:,} bytes)")

        envs_dir = stage / "envs"
        envs_dir.mkdir()
        (envs_dir / "__init__.py").write_text("", encoding="utf-8")
        src_text = args.orbit_env_src.read_text(encoding="utf-8")
        bundled = v3pkg.transform_orbit_env_v3(src_text, consts, is_v3_1=is_v3_1)
        if is_v3_2:
            bundled = bundled.replace(
                "OrbitWarsTransformerPolicy = OrbitWarsTransformerPolicyV3_1",
                "OrbitWarsTransformerPolicy = OrbitWarsTransformerPolicyV3_2",
            )
        (envs_dir / "orbit_env.py").write_text(bundled, encoding="utf-8")
        print(f"[package_adv_2] generated envs/orbit_env.py ({len(bundled):,} chars)")

        sb4_files = v2pkg._copy_sb4(args.sb4_src, stage / "sb4")
        print(f"[package_adv_2] copied sb4/ ({sb4_files} files)")

        gym_files = v2pkg._extract_gymnasium(args.sample_tar, stage)
        print(f"[package_adv_2] extracted gymnasium/ ({gym_files} files)")

        if args.orbit_wars_rs_wheel:
            for wheel in args.orbit_wars_rs_wheel:
                rust_files = v3pkg._merge_orbit_wars_rs_from_wheel(wheel.resolve(), stage)
                print(f"[package_adv_2] bundled orbit_wars_rs/ from Linux wheel {wheel.name} ({rust_files} files total)")
        else:
            rust_pkg_src = args.orbit_wars_rs_src
            if rust_pkg_src is None and args.bundle_installed_orbit_wars_rs:
                rust_pkg_src = v3pkg._installed_orbit_wars_rs_dir()
                if rust_pkg_src is None:
                    raise SystemExit("orbit_wars_rs is not importable, cannot bundle installed package")
            rust_files = v3pkg._copy_orbit_wars_rs(
                rust_pkg_src.resolve(),
                stage,
                require_linux=not args.allow_non_linux_orbit_wars_rs,
            )
            print(f"[package_adv_2] bundled orbit_wars_rs/ ({rust_files} files)")

        main_src = _render_main_adv_2(
            is_v3_1=is_v3_1,
            policy_kwargs=policy_kwargs,
            num_candidates=args.num_candidates,
            num_rollouts=args.num_rollouts,
            rollout_horizon=args.rollout_horizon,
            rollout_type=args.rollout_type,
            mcts_seed=args.mcts_seed,
            opponent_agent=args.opponent_agent,
            use_learned_value=args.use_learned_value,
            immediate_value_weight=args.immediate_value_weight,
        )
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package_adv_2] generated main.py ({len(main_src):,} chars)")

        if not args.no_sanity:
            v2pkg._import_sanity_check(stage)
            print("[package_adv_2] sanity import OK")
        else:
            print("[package_adv_2] sanity import SKIPPED (--no-sanity)")

        n_members, size = v2pkg._make_tar(stage, out_path)
        print(f"[package_adv_2] wrote {out_path}")
        print(f"[package_adv_2]   size    = {size:,} bytes")
        print(f"[package_adv_2]   members = {n_members}")

        with tarfile.open(out_path, "r:gz") as tf:
            top = {m.name.split("/")[1] for m in tf.getmembers() if m.name.startswith("./") and len(m.name.split("/")) > 1}
        expected = {"main.py", "policy.pth", "envs", "gymnasium", "sb4", "orbit_wars_rs"}
        missing = expected - top
        if missing:
            raise SystemExit(f"tarball is missing expected entries: {missing}")
        print(f"[package_adv_2] tarball top-level: {sorted(top)}")
        print("[package_adv_2] OK")
    finally:
        if args.keep_build:
            print(f"[package_adv_2] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
