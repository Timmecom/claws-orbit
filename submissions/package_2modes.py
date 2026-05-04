#!/usr/bin/env python3
"""Build a Kaggle-ready tar.gz that lazily loads separate 2p/4p checkpoints."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

try:
    from .package import (
        REPO_ROOT,
        _copy_sb4,
        _extract_gymnasium,
        _extract_policy,
        _import_sanity_check,
        _make_tar,
        _read_meta,
        capture_constants,
        resolve_policy_mode,
        transform_orbit_env,
    )
except ImportError:
    from package import (  # type: ignore
        REPO_ROOT,
        _copy_sb4,
        _extract_gymnasium,
        _extract_policy,
        _import_sanity_check,
        _make_tar,
        _read_meta,
        capture_constants,
        resolve_policy_mode,
        transform_orbit_env,
    )


_MAIN_TEMPLATE_FILENAME = "_main_template_2_models.py"


def _read_main_template() -> str:
    here = Path(__file__).resolve().parent
    p = here / _MAIN_TEMPLATE_FILENAME
    if not p.exists():
        raise SystemExit(
            f"main.py template not found at {p}. The packager and the "
            f"template ship together — re-pull submissions/."
        )
    return p.read_text(encoding="utf-8")


def _render_main(consts: dict, deterministic: bool) -> str:
    tpl = _read_main_template()
    parts = []
    for name in (
        "MAX_PLANETS", "MAX_ACTIONS", "OBS_DIM", "ACTION_DIM",
        "PLANET_FEATS", "GLOBAL_FEATS", "MY_PLANET_BLOCK", "ENEMY_PLANET_BLOCK",
        "BOARD_SIZE", "CENTER", "SUN_RADIUS", "ROTATION_RADIUS_LIMIT",
        "EPISODE_STEPS", "SHIP_SPEED", "REWARD_CLIP",
    ):
        parts.append(f"{name} = {consts[name]!r}")
    parts.append(f"COMET_SPAWN_STEPS = {tuple(consts['COMET_SPAWN_STEPS'])!r}")
    parts.append("NEAR_RADIUS = 10.0")
    parts.append("MID_RADIUS = 25.0")
    parts.append("INBOUND_HORIZON = 120")
    constants_block = "\n".join(parts)

    return (
        tpl
        .replace("# {{CONSTANTS_BLOCK}}", constants_block)
        .replace("{{DETERMINISTIC}}", "True" if deterministic else "False")
    )


def _verify_packaged_agent_runtime_2modes(tarball: Path) -> None:
    """Extract the built tarball in a fresh subprocess and prove 2p/4p routing."""
    code = r"""
import importlib.util
import sys
import tarfile
import tempfile
from pathlib import Path


def _simple_obs(num_players):
    if num_players == 2:
        planets = [
            [0, 0, 10.0, 10.0, 3.0, 100.0, 1.0],
            [1, 1, 90.0, 90.0, 3.0, 100.0, 1.0],
        ]
    else:
        planets = [
            [0, 0, 10.0, 10.0, 3.0, 100.0, 1.0],
            [1, 1, 10.0, 90.0, 3.0, 100.0, 1.0],
            [2, 2, 90.0, 10.0, 3.0, 100.0, 1.0],
            [3, 3, 90.0, 90.0, 3.0, 100.0, 1.0],
        ]
    return {
        "player": 0,
        "step": 0,
        "turn": 0,
        "angular_velocity": 0.0,
        "remainingOverageTime": 60.0,
        "planets": planets,
        "fleets": [],
        "initial_planets": [list(p) for p in planets],
        "comets": [],
        "comet_planet_ids": [],
    }


def _assert_moves(moves):
    if not isinstance(moves, list):
        raise SystemExit(f"agent() must return list, got {type(moves).__name__}")
    for idx, move in enumerate(moves):
        if not isinstance(move, list) or len(move) != 3:
            raise SystemExit(f"move {idx} has invalid shape: {move!r}")
        int(move[0])
        float(move[1])
        int(move[2])


tarball = Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="kaggle_pkg_verify_2m_") as tmp:
    stage = Path(tmp)
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(stage, filter="data")
    main_path = stage / "main.py"
    if not main_path.exists():
        nested = list(stage.glob("*/main.py"))
        if len(nested) != 1:
            raise SystemExit(f"no main.py found after extracting {tarball}")
        main_path = nested[0]
        stage = main_path.parent

    spec = importlib.util.spec_from_file_location("packaged_main_verify_2m", main_path)
    if spec is None or spec.loader is None:
        raise SystemExit("failed to create import spec for packaged main.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(stage))
    try:
        spec.loader.exec_module(module)

        moves_2_first = module.agent(_simple_obs(2))
        _assert_moves(moves_2_first)
        if module._load_attempted != {2: True, 4: False}:
            raise SystemExit(f"unexpected load state after 2p call: {module._load_attempted!r}")
        first_model_2 = id(module._models[2])
        if module._models[4] is not None:
            raise SystemExit("4p model should not be loaded during 2p verification")

        moves_2_second = module.agent(_simple_obs(2))
        _assert_moves(moves_2_second)
        if id(module._models[2]) != first_model_2:
            raise SystemExit("2p model was reloaded instead of reused")

        moves_4_first = module.agent(_simple_obs(4))
        _assert_moves(moves_4_first)
        if module._load_attempted != {2: True, 4: True}:
            raise SystemExit(f"unexpected load state after 4p call: {module._load_attempted!r}")
        first_model_4 = id(module._models[4])
        if module._models[4] is None:
            raise SystemExit("4p model did not load during 4p verification")

        moves_4_second = module.agent(_simple_obs(4))
        _assert_moves(moves_4_second)
        if id(module._models[4]) != first_model_4:
            raise SystemExit("4p model was reloaded instead of reused")
    finally:
        sys.path.pop(0)

print("RUNTIME 2MODES OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code, str(tarball)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise SystemExit(
            "Packaged tarball failed 2-mode runtime verification in a clean subprocess:\n"
            f"  exit code: {res.returncode}\n"
            f"  --- stdout ---\n{res.stdout}\n"
            f"  --- stderr ---\n{res.stderr}"
        )


def main() -> None:
    repo = REPO_ROOT

    parser = argparse.ArgumentParser(
        description="Package separate 2p and 4p checkpoints into one Kaggle tar.gz.",
    )
    parser.add_argument("checkpoint_2p_zip", type=Path,
                        help="Path to the SB3 .zip checkpoint for 2-player games.")
    parser.add_argument("checkpoint_4p_zip", type=Path,
                        help="Path to the SB3 .zip checkpoint for 4-player games.")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output tar.gz path "
                             "(default: submissions/<2p>__<4p>_<mode>.tar.gz)")
    parser.add_argument("--keep-build", action="store_true",
                        help="Keep the staging directory for inspection.")
    parser.add_argument("--no-sanity", action="store_true",
                        help="Skip the in-subprocess import sanity check.")
    parser.add_argument("--policy-mode", choices=("deterministic", "stochastic"),
                        default=None,
                        help="Shared policy sampling mode for both checkpoints. "
                             "If omitted, the 2p checkpoint sidecar must provide "
                             "`recommended_policy_mode`.")
    parser.add_argument("--orbit-env-src", type=Path,
                        default=repo / "python_version" / "orbit_env.py",
                        help="Source of the policy class definitions.")
    parser.add_argument("--sb4-src", type=Path,
                        default=repo / "submissions" / "sb4",
                        help="Source of the bundled sb4 directory.")
    parser.add_argument("--sample-tar", type=Path,
                        default=repo / "submissions" / "sample.tar.gz",
                        help="Source of the bundled gymnasium stub.")
    args = parser.parse_args()

    ckpt_2p = args.checkpoint_2p_zip.resolve()
    ckpt_4p = args.checkpoint_4p_zip.resolve()
    for ckpt in (ckpt_2p, ckpt_4p):
        if not ckpt.exists():
            raise SystemExit(f"checkpoint_zip not found: {ckpt}")

    for p in (args.orbit_env_src, args.sb4_src, args.sample_tar):
        if not p.exists():
            raise SystemExit(f"required input missing: {p}")

    consts = capture_constants()

    meta_2p = _read_meta(ckpt_2p)
    meta_4p = _read_meta(ckpt_4p)
    deterministic, mode_source = resolve_policy_mode(args.policy_mode, meta_2p)
    if args.policy_mode is None:
        deterministic_4p, mode_source_4p = resolve_policy_mode(None, meta_4p)
        if deterministic_4p != deterministic:
            raise SystemExit(
                "Checkpoint metadata disagrees on shared policy mode:\n"
                f"  2p -> {mode_source}\n"
                f"  4p -> {mode_source_4p}"
            )

    if args.output is not None:
        out_path = args.output.resolve()
    else:
        suffix = "_det" if deterministic else "_stoch"
        out_path = (
            repo / "submissions" / f"{ckpt_2p.stem}__{ckpt_4p.stem}{suffix}.tar.gz"
        ).resolve()

    print(f"[package_2modes] checkpoint_2p = {ckpt_2p}")
    print(f"[package_2modes] checkpoint_4p = {ckpt_4p}")
    print(f"[package_2modes] output        = {out_path}")
    print(f"[package_2modes] constants captured: MAX_PLANETS={consts['MAX_PLANETS']} "
          f"OBS_DIM={consts['OBS_DIM']} PLANET_FEATS={consts['PLANET_FEATS']} "
          f"GLOBAL_FEATS={consts['GLOBAL_FEATS']}")
    print(f"[package_2modes] deterministic = {deterministic} (from {mode_source})")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_2m_"))
    try:
        pol_2p_size = _extract_policy(ckpt_2p, stage / "policy_2p.pth")
        pol_4p_size = _extract_policy(ckpt_4p, stage / "policy_4p.pth")
        print(f"[package_2modes] extracted policy_2p.pth ({pol_2p_size:,} bytes)")
        print(f"[package_2modes] extracted policy_4p.pth ({pol_4p_size:,} bytes)")

        envs_dir = stage / "envs"
        envs_dir.mkdir()
        (envs_dir / "__init__.py").write_text("", encoding="utf-8")
        with open(args.orbit_env_src, "r", encoding="utf-8") as f:
            src_text = f.read()
        bundled = transform_orbit_env(src_text, consts)
        (envs_dir / "orbit_env.py").write_text(bundled, encoding="utf-8")
        print(f"[package_2modes] generated envs/orbit_env.py "
              f"({len(bundled):,} chars from {len(src_text):,})")

        sb4_files = _copy_sb4(args.sb4_src, stage / "sb4")
        print(f"[package_2modes] copied sb4/ ({sb4_files} files)")

        gym_files = _extract_gymnasium(args.sample_tar, stage)
        print(f"[package_2modes] extracted gymnasium/ ({gym_files} files)")

        main_src = _render_main(consts, deterministic)
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package_2modes] generated main.py ({len(main_src):,} chars)")

        if not args.no_sanity:
            _import_sanity_check(stage)
            print("[package_2modes] sanity import OK")
        else:
            print("[package_2modes] sanity import SKIPPED (--no-sanity)")

        n_members, size = _make_tar(stage, out_path)
        print(f"[package_2modes] wrote {out_path}")
        print(f"[package_2modes]   size    = {size:,} bytes")
        print(f"[package_2modes]   members = {n_members}")

        with tarfile.open(out_path, "r:gz") as tf:
            top = set()
            for m in tf.getmembers():
                parts = m.name.split("/")
                if len(parts) >= 2 and parts[0] == ".":
                    top.add(parts[1])
                elif len(parts) >= 1:
                    top.add(parts[0])
            top.discard("")
            top.discard(".")
        expected = {"main.py", "policy_2p.pth", "policy_4p.pth", "envs", "gymnasium", "sb4"}
        missing = expected - top
        extra = top - expected
        if missing:
            raise SystemExit(f"tarball is missing expected entries: {missing}")
        if extra:
            print(f"[package_2modes] note: extra top-level entries: {extra}")
        print(f"[package_2modes] tarball top-level: {sorted(top)}")
        _verify_packaged_agent_runtime_2modes(out_path)
        print("[package_2modes] runtime verify OK")
        print("[package_2modes] OK")
    finally:
        if args.keep_build:
            print(f"[package_2modes] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
