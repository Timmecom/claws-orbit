#!/usr/bin/env python3
"""Build a Kaggle-ready tar.gz with MCTS-style lookahead.

This packager extends package_v3.py's Rust-backed approach but uses the
_main_template_adv1.py template which runs MCTS lookahead in Rust at
inference time. It always requires bundled orbit_wars_rs.

Usage:
    python submissions/package_adv1.py rl/checkpoints/v3/stroke1__101.zip \\
        --num-candidates 5 --num-rollouts 20 --rollout-horizon 100
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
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

_MAIN_TEMPLATE_FILENAME = "_main_template_adv1.py"


def _render_main_adv1(
    *,
    num_candidates: int,
    num_rollouts: int,
    rollout_horizon: int,
    rollout_type: int,
    mcts_seed: int,
    opponent_agent: str,
) -> str:
    path = Path(__file__).resolve().parent / _MAIN_TEMPLATE_FILENAME
    if not path.exists():
        raise SystemExit(f"MCTS main.py template not found at {path}")
    consts = v3pkg.capture_constants()
    rendered = path.read_text(encoding="utf-8")

    max_planets = int(consts["V3_MAX_NORMAL_PLANETS"])
    replacements = {
        "MAX_PLANETS": max_planets,
        "OBS_DIM": int(consts["V3_OBS_DIM"]),
        "ACTION_DIM": int(consts["V3_ACTION_DIM"]),
        "PLANET_FEATS": int(consts["V3_PLANET_FEATS"]),
        "GLOBAL_FEATS": int(consts["V3_GLOBAL_FEATS"]),
        "MY_PLANET_BLOCK": int(consts["V3_MY_PLANET_BLOCK"]),
        "ENEMY_PLANET_BLOCK": int(consts["V3_ENEMY_PLANET_BLOCK"]),
        "PLAYER_FEATS": int(consts["V3_PLAYER_FEATS"]),
        "QUADRANT_FEATS": int(consts["V3_QUADRANT_FEATS"]),
        "BOARDSPEC_FEATS": int(consts["V3_BOARDSPEC_FEATS"]),
        "EXPANSION_FEATS": int(consts["V3_EXPANSION_FEATS"]),
        "MAX_EXPANSION_CANDIDATES": int(consts["V3_MAX_EXPANSION_CANDIDATES"]),
        "BOARD_SIZE": float(consts["BOARD_SIZE"]),
        "CENTER": float(consts["CENTER"]),
        "SUN_RADIUS": float(consts["SUN_RADIUS"]),
        "ROTATION_RADIUS_LIMIT": float(consts["ROTATION_RADIUS_LIMIT"]),
        "EPISODE_STEPS": int(consts["EPISODE_STEPS"]),
        "SHIP_SPEED": float(consts["SHIP_SPEED"]),
        "LAUNCH_CHOICES": int(consts["V3_LAUNCH_CHOICES"]),
        "SHIP_BUCKETS": int(consts["V3_SHIP_BUCKETS"]),
        "TARGET_INDEX_DIM": int(consts["V3_TARGET_INDEX_DIM"]),
        "ACTION_CHANNELS": 3,
        "NUM_CANDIDATES": num_candidates,
        "NUM_ROLLOUTS": num_rollouts,
        "ROLLOUT_HORIZON": rollout_horizon,
        "ROLLOUT_TYPE": rollout_type,
        "MCTS_SEED": mcts_seed,
        "OPPONENT_AGENT": opponent_agent,
    }
    for name, value in replacements.items():
        rendered = rendered.replace(f"{{{{{name}}}}}", repr(value))

    unresolved = sorted(set(re.findall(r"{{([A-Z0-9_]+)}}", rendered)))
    if unresolved:
        raise SystemExit(f"MCTS main.py template has unresolved placeholders: {unresolved}")
    return rendered


def main() -> None:
    repo = REPO_ROOT
    parser = argparse.ArgumentParser(description="Package a V3 checkpoint with MCTS lookahead.")
    parser.add_argument("checkpoint_zip", type=Path, help="Path to the V3 .zip checkpoint.")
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

    # MCTS args
    parser.add_argument("--num-candidates", type=int, default=5, help="K: number of candidate actions (default 5)")
    parser.add_argument("--num-rollouts", type=int, default=20, help="X: rollouts per candidate (default 20)")
    parser.add_argument("--rollout-horizon", type=int, default=100, help="Max steps per rollout, 0=terminal (default 100)")
    parser.add_argument("--rollout-type", type=int, default=0, choices=[0, 1], help="0=50%% random, 1=80%% active (default 0)")
    parser.add_argument("--mcts-seed", type=int, default=42, help="MCTS RNG seed (default 42)")
    parser.add_argument("--opponent-agent", type=str, default="bleed_advanced", help="Rule agent for opponents (default bleed_advanced)")

    args = parser.parse_args()

    ckpt = args.checkpoint_zip.resolve()
    if not ckpt.exists():
        raise SystemExit(f"checkpoint_zip not found: {ckpt}")
    for p in (args.orbit_env_src, args.sb4_src, args.sample_tar):
        if not p.exists():
            raise SystemExit(f"required input missing: {p}")

    consts = v3pkg.capture_constants()
    meta = v3pkg._read_meta(ckpt)
    is_v3_1 = meta.get("space_version") == "v3.1"
    if is_v3_1:
        raise SystemExit("MCTS packager currently supports V3 mode only (not V3.1)")

    tag = f"mcts_k{args.num_candidates}_x{args.num_rollouts}_h{args.rollout_horizon}"
    out_path = (
        args.output.resolve() if args.output
        else (repo / "submissions" / f"{ckpt.stem}_{tag}_v3.tar.gz").resolve()
    )

    print(f"[package_adv1] checkpoint       = {ckpt}")
    print(f"[package_adv1] output           = {out_path}")
    print(f"[package_adv1] num_candidates   = {args.num_candidates}")
    print(f"[package_adv1] num_rollouts     = {args.num_rollouts}")
    print(f"[package_adv1] rollout_horizon  = {args.rollout_horizon}")
    print(f"[package_adv1] rollout_type     = {args.rollout_type}")
    print(f"[package_adv1] opponent_agent   = {args.opponent_agent}")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_adv1_"))
    try:
        pol_size = v2pkg._extract_policy(ckpt, stage / "policy.pth")
        print(f"[package_adv1] extracted policy.pth ({pol_size:,} bytes)")

        envs_dir = stage / "envs"
        envs_dir.mkdir()
        (envs_dir / "__init__.py").write_text("", encoding="utf-8")
        src_text = args.orbit_env_src.read_text(encoding="utf-8")
        bundled = v3pkg.transform_orbit_env_v3(src_text, consts, is_v3_1=False)
        (envs_dir / "orbit_env.py").write_text(bundled, encoding="utf-8")
        print(f"[package_adv1] generated envs/orbit_env.py ({len(bundled):,} chars)")

        sb4_files = v2pkg._copy_sb4(args.sb4_src, stage / "sb4")
        print(f"[package_adv1] copied sb4/ ({sb4_files} files)")

        gym_files = v2pkg._extract_gymnasium(args.sample_tar, stage)
        print(f"[package_adv1] extracted gymnasium/ ({gym_files} files)")

        # Bundle Rust
        rust_bundled = False
        if args.orbit_wars_rs_wheel:
            for wheel in args.orbit_wars_rs_wheel:
                rust_files = v3pkg._merge_orbit_wars_rs_from_wheel(wheel.resolve(), stage)
                print(f"[package_adv1] bundled orbit_wars_rs/ from wheel {wheel.name} ({rust_files} files)")
            rust_bundled = True
        else:
            rust_pkg_src = args.orbit_wars_rs_src
            if rust_pkg_src is None and args.bundle_installed_orbit_wars_rs:
                rust_pkg_src = v3pkg._installed_orbit_wars_rs_dir()
                if rust_pkg_src is None:
                    raise SystemExit("orbit_wars_rs not importable, cannot bundle")
            if rust_pkg_src is not None:
                rust_files = v3pkg._copy_orbit_wars_rs(
                    rust_pkg_src.resolve(), stage,
                    require_linux=not args.allow_non_linux_orbit_wars_rs,
                )
                print(f"[package_adv1] bundled orbit_wars_rs/ ({rust_files} files)")
                rust_bundled = True

        if not rust_bundled:
            raise SystemExit("MCTS packager requires bundled orbit_wars_rs (use --orbit-wars-rs-wheel, --orbit-wars-rs-src, or --bundle-installed-orbit-wars-rs)")

        main_src = _render_main_adv1(
            num_candidates=args.num_candidates,
            num_rollouts=args.num_rollouts,
            rollout_horizon=args.rollout_horizon,
            rollout_type=args.rollout_type,
            mcts_seed=args.mcts_seed,
            opponent_agent=args.opponent_agent,
        )
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package_adv1] generated main.py ({len(main_src):,} chars)")

        if not args.no_sanity:
            v2pkg._import_sanity_check(stage)
            print("[package_adv1] sanity import OK")

        n_members, size = v2pkg._make_tar(stage, out_path)
        print(f"[package_adv1] wrote {out_path}")
        print(f"[package_adv1]   size    = {size:,} bytes")
        print(f"[package_adv1]   members = {n_members}")
        print("[package_adv1] OK")
    finally:
        if args.keep_build:
            print(f"[package_adv1] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
