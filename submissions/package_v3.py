#!/usr/bin/env python3
"""Build a Kaggle-ready tar.gz from a V3 SB4/SB3 checkpoint.

This is the V3 sibling of submissions/package.py. It intentionally reuses the
native V2 packager's staging, sb4/gymnasium bundling, tar, and runtime-verify
helpers, while swapping in:

  - python_version/orbit_env_v3.py for the policy class definitions
  - V3 observation/action constants captured from orbit_wars_rs
  - a policy alias so the generated main.py can keep importing
    envs.orbit_env.OrbitWarsTransformerPolicy

Usage:
    python submissions/package_v3.py rl/checkpoints/v3/stroke1__101.zip
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

try:
    import package as v2pkg
except ModuleNotFoundError:
    from submissions import package as v2pkg

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

POLICY_MODE_CHOICES = ("stochastic", "deterministic")

V3_SCALAR_CONSTS = (
    "V3_OBS_DIM",
    "V3_MAX_NORMAL_PLANETS",
    "V3_PLANET_FEATS",
    "V3_GLOBAL_FEATS",
    "V3_LAUNCH_CHOICES",
    "V3_SHIP_BUCKETS",
    "V3_TARGET_INDEX_DIM",
    "V3_ACTION_DIM",
    "V3_ACTION_LOGITS_PER_PLANET",
    "V3_PLAYER_FEATS",
    "V3_QUADRANT_FEATS",
    "V3_BOARDSPEC_FEATS",
    "V3_EXPANSION_FEATS",
    "V3_MAX_EXPANSION_CANDIDATES",
    "V3_INVALID_PENALTY",
    "V3_REWARD_CLIP",
    "V3_USE_START_AWARE_BOARD_SPEC",
    "V3_MY_PLANET_BLOCK",
    "V3_ENEMY_PLANET_BLOCK",
    "V3_TARGET_MASK_BLOCK",
    "BOARD_SIZE",
    "CENTER",
    "SUN_RADIUS",
    "ROTATION_RADIUS_LIMIT",
    "EPISODE_STEPS",
    "SHIP_SPEED",
)
RUST_LIST_CONSTS = ("COMET_SPAWN_STEPS",)

_STRIP_NAMES = frozenset(
    {
        "RustOrbitWarsVecEnvV3",
        "RustRuleOpponent",
        "SB3OpponentV3",
        "SB3OpponentV3_1",
        "SB3OpponentV3_2",
        "RustOrbitWarsVecEnv",
        "V2AsV3Opponent",
        "_v3_to_v2_actions",
        "apply_action_masks_numpy_v3",
        "_action_masks_numpy_v3",
    }
)
_STRIP_FROM_IMPORTS = frozenset({"VecEnv", "PPO"})
_MAIN_TEMPLATE_FILENAME = "_main_template_v3.py"
_NATIVE_EXT_SUFFIXES = (".so", ".pyd", ".dll", ".dylib")
_LINUX_WHEEL_TAGS = ("manylinux", "musllinux", "linux")


def capture_constants() -> dict:
    try:
        orbit_wars_rs = ensure_orbit_wars_rs()
    except ModuleNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    out: dict = {}
    for name in V3_SCALAR_CONSTS:
        if not hasattr(orbit_wars_rs, name):
            raise SystemExit(f"orbit_wars_rs is missing V3 attribute {name!r}")
        out[name] = getattr(orbit_wars_rs, name)
    for name in RUST_LIST_CONSTS:
        out[name] = list(getattr(orbit_wars_rs, name))

    # Compatibility names consumed by submissions/_main_template.py. The V3
    # model receives the V3-shaped obs/action tensors; the template's native
    # feature builder fills the shared leading V2-style fields and leaves the
    # richer V3-only feature tail at zero when it cannot be reconstructed from
    # Kaggle's public observation.
    out.update(
        {
            "MAX_PLANETS": int(out["V3_MAX_NORMAL_PLANETS"]),
            "MAX_ACTIONS": int(out["V3_MAX_NORMAL_PLANETS"]),
            "OBS_DIM": int(out["V3_OBS_DIM"]),
            "ACTION_DIM": int(out["V3_ACTION_DIM"]),
            "PLANET_FEATS": int(out["V3_PLANET_FEATS"]),
            "GLOBAL_FEATS": int(out["V3_GLOBAL_FEATS"]),
            "MY_PLANET_BLOCK": int(out["V3_MY_PLANET_BLOCK"]),
            "ENEMY_PLANET_BLOCK": int(out["V3_ENEMY_PLANET_BLOCK"]),
            "REWARD_CLIP": float(out["V3_REWARD_CLIP"]),
        }
    )
    return out


def _is_stripped_def(node: ast.AST) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in _STRIP_NAMES


def _contains_orbit_env_v2_fallback(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.ImportFrom) and child.module == "orbit_env":
            return True
        if isinstance(child, ast.Constant) and child.value == "orbit_env.py":
            return True
    return False


def transform_orbit_env_v3(src: str, consts: dict, is_v3_1: bool = False) -> str:
    tree = ast.parse(src)
    new_body: list[ast.stmt] = []
    for node in tree.body:
        if _is_stripped_def(node):
            continue
        if isinstance(node, ast.Try) and _contains_orbit_env_v2_fallback(node):
            continue
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(name in _STRIP_NAMES for name in names):
                continue
        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in _STRIP_NAMES:
                continue
        if isinstance(node, ast.Import):
            keep = [a for a in node.names if a.name != "orbit_wars_rs"]
            if not keep:
                continue
            node.names = keep
        if isinstance(node, ast.ImportFrom):
            if node.module in {"orbit_env", "state_set_curriculum"}:
                continue
            keep = [a for a in node.names if a.name not in _STRIP_FROM_IMPORTS]
            if not keep:
                continue
            node.names = keep
        new_body.append(node)

    tree.body = new_body
    transformed = ast.unparse(tree)

    def _lookup(name: str) -> str:
        if name not in consts:
            raise SystemExit(f"Bundled orbit_env_v3.py references orbit_wars_rs.{name}, but it was not captured.")
        return repr(consts[name])

    transformed = re.sub(r"orbit_wars_rs\.(\w+)", lambda m: _lookup(m.group(1)), transformed)
    if re.search(r"(?<!['\"])orbit_wars_rs\b", transformed):
        raise SystemExit("Bundled V3 env still has code references to orbit_wars_rs")

    if is_v3_1:
        transformed += "\n\nOrbitWarsTransformerPolicy = OrbitWarsTransformerPolicyV3_1\n"
    else:
        transformed += "\n\nOrbitWarsTransformerPolicy = OrbitWarsTransformerPolicyV3\n"
    return (
        "# Auto-generated by submissions/package_v3.py.\n"
        "# Source: python_version/orbit_env_v3.py with Rust/training-only deps stripped.\n\n"
        + transformed
        + "\n"
    )


def _render_main_v3(
    deterministic: bool,
    require_rust_obs: bool,
    is_v3_1: bool = False,
    policy_kwargs: dict | None = None,
) -> str:
    path = Path(__file__).resolve().parent / _MAIN_TEMPLATE_FILENAME
    if not path.exists():
        raise SystemExit(f"V3 main.py template not found at {path}")
    consts = capture_constants()
    rendered = path.read_text(encoding="utf-8").replace(
        "{{DETERMINISTIC}}", "True" if deterministic else "False"
    ).replace("{{REQUIRE_RUST_OBS}}", "True" if require_rust_obs else "False")
    max_planets = int(consts["V3_MAX_NORMAL_PLANETS"])
    if is_v3_1:
        action_dim = max_planets * 2
        action_channels = 2
        launch_choices = 2
    else:
        action_dim = int(consts["V3_ACTION_DIM"])
        action_channels = 3
        launch_choices = int(consts["V3_LAUNCH_CHOICES"])
    replacements = {
        "MAX_PLANETS": max_planets,
        "MAX_ACTIONS": max_planets,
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
        "BOARD_SIZE": float(consts["BOARD_SIZE"]),
        "CENTER": float(consts["CENTER"]),
        "SUN_RADIUS": float(consts["SUN_RADIUS"]),
        "ROTATION_RADIUS_LIMIT": float(consts["ROTATION_RADIUS_LIMIT"]),
        "EPISODE_STEPS": int(consts["EPISODE_STEPS"]),
        "SHIP_SPEED": float(consts["SHIP_SPEED"]),
        "REWARD_CLIP": float(consts["V3_REWARD_CLIP"]),
        "COMET_SPAWN_STEPS": tuple(consts["COMET_SPAWN_STEPS"]),
        "LAUNCH_CHOICES": launch_choices,
        "SHIP_BUCKETS": int(consts["V3_SHIP_BUCKETS"]),
        "TARGET_INDEX_DIM": int(consts["V3_TARGET_INDEX_DIM"]),
        "ACTION_CHANNELS": action_channels,
        "V3_1_MODE": is_v3_1,
        "POLICY_KWARGS": policy_kwargs or {},
    }
    for name, value in replacements.items():
        rendered = rendered.replace(f"{{{{{name}}}}}", repr(value))
    unresolved = sorted(set(re.findall(r"{{([A-Z0-9_]+)}}", rendered)))
    if unresolved:
        raise SystemExit(f"V3 main.py template has unresolved placeholders: {unresolved}")
    return rendered


def _read_meta(zip_path: Path) -> dict:
    sidecar = zip_path.with_suffix(zip_path.suffix + ".meta.json")
    if not sidecar.exists():
        return {}
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_checkpoint_data(zip_path: Path) -> dict:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return json.loads(zf.read("data"))
    except Exception:
        return {}


def _extract_policy_kwargs(ckpt_data: dict) -> dict:
    raw = ckpt_data.get("policy_kwargs")
    if not isinstance(raw, dict):
        return {}
    allowed = {
        "d_model",
        "nhead",
        "num_layers",
        "dropout",
        "use_reachability_summary",
        "use_relation_target_keys",
        "use_source_conditioned_targets",
    }
    return {key: raw[key] for key in allowed if key in raw}


def _native_extension_files(pkg_dir: Path) -> list[Path]:
    out: list[Path] = []
    for p in pkg_dir.rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        if p.suffix.lower() in _NATIVE_EXT_SUFFIXES or ".so." in name:
            out.append(p)
    return out


def _linux_payload_error(source: str, native_files: list[Path]) -> str:
    found = ", ".join(p.name for p in native_files) if native_files else "no native extension"
    return (
        f"{source} is not a Linux orbit_wars_rs payload ({found}). Kaggle runs Linux, "
        "so the archive must bundle orbit_wars_rs built as a Linux .so. Build/provide a "
        "Linux wheel, for example with Docker/WSL using `maturin build --release "
        "--compatibility manylinux2014`, then pass it via --orbit-wars-rs-wheel."
    )


def _validate_orbit_wars_rs_package_dir(src: Path, *, require_linux: bool, source: str) -> None:
    if not src.is_dir():
        raise SystemExit(f"{source} must point at an importable orbit_wars_rs package directory: {src}")
    if src.name != "orbit_wars_rs" or not (src / "__init__.py").exists():
        raise SystemExit(f"{source} is not an orbit_wars_rs Python package directory: {src}")

    native_files = _native_extension_files(src)
    if not native_files:
        raise SystemExit(f"{source} has no orbit_wars_rs native extension: {src}")
    if require_linux:
        has_linux_so = any(p.name.lower().endswith(".so") or ".so." in p.name.lower() for p in native_files)
        has_non_linux_native = any(p.suffix.lower() in {".pyd", ".dll", ".dylib"} for p in native_files)
        if has_non_linux_native or not has_linux_so:
            raise SystemExit(_linux_payload_error(source, native_files))


def _wheel_looks_linux(wheel: Path) -> bool:
    name = wheel.name.lower()
    return wheel.suffix == ".whl" and any(tag in name for tag in _LINUX_WHEEL_TAGS) and "win" not in name and "macosx" not in name


def _safe_wheel_members(zf: zipfile.ZipFile) -> list[str]:
    members: list[str] = []
    for name in zf.namelist():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"Unsafe path in wheel: {name!r}")
        parts = name.split("/")
        if parts[0] != "orbit_wars_rs":
            continue
        if "__pycache__" in parts or name.endswith((".pyc", ".pyo", ".pdb")):
            continue
        members.append(name)
    return members


def _copy_orbit_wars_rs(src: Path, stage: Path, *, require_linux: bool = True) -> int:
    if src.is_file():
        raise SystemExit(
            "--orbit-wars-rs-src must point at an importable orbit_wars_rs package directory "
            "containing __init__.py and the native extension for the target runtime."
        )
    _validate_orbit_wars_rs_package_dir(src, require_linux=require_linux, source="--orbit-wars-rs-src")
    dest = stage / "orbit_wars_rs"
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.pdb"))
    return sum(1 for p in dest.rglob("*") if p.is_file())


def _copy_orbit_wars_rs_from_wheel(wheel: Path, stage: Path) -> int:
    if not wheel.exists():
        raise SystemExit(f"--orbit-wars-rs-wheel not found: {wheel}")
    if not _wheel_looks_linux(wheel):
        raise SystemExit(
            f"--orbit-wars-rs-wheel must be a Linux wheel for Kaggle, got: {wheel.name}. "
            "Use a manylinux/musllinux/linux x86_64 wheel, not a Windows or macOS wheel."
        )
    with zipfile.ZipFile(wheel) as zf:
        members = _safe_wheel_members(zf)
        if not members:
            raise SystemExit(f"--orbit-wars-rs-wheel does not contain orbit_wars_rs/: {wheel}")
        zf.extractall(stage, members)
    pkg_dir = stage / "orbit_wars_rs"
    _validate_orbit_wars_rs_package_dir(pkg_dir, require_linux=True, source="--orbit-wars-rs-wheel")
    return sum(1 for p in pkg_dir.rglob("*") if p.is_file())


def _merge_orbit_wars_rs_from_wheel(wheel: Path, stage: Path) -> int:
    if not wheel.exists():
        raise SystemExit(f"--orbit-wars-rs-wheel not found: {wheel}")
    if not _wheel_looks_linux(wheel):
        raise SystemExit(
            f"--orbit-wars-rs-wheel must be a Linux wheel for Kaggle, got: {wheel.name}. "
            "Use Linux x86_64 wheels, not Windows or macOS wheels."
        )
    dest = stage / "orbit_wars_rs"
    with zipfile.ZipFile(wheel) as zf:
        members = _safe_wheel_members(zf)
        if not members:
            raise SystemExit(f"--orbit-wars-rs-wheel does not contain orbit_wars_rs/: {wheel}")
        for name in members:
            rel = Path(*Path(name).parts[1:])
            if rel.name == "__init__.py" and (dest / "__init__.py").exists():
                continue
            out_path = dest / rel
            if name.endswith("/"):
                out_path.mkdir(parents=True, exist_ok=True)
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, out_path.open("wb") as out:
                shutil.copyfileobj(src, out)
    _validate_orbit_wars_rs_package_dir(dest, require_linux=True, source="--orbit-wars-rs-wheel")
    return sum(1 for p in dest.rglob("*") if p.is_file())


def _installed_orbit_wars_rs_dir() -> Path | None:
    spec = importlib.util.find_spec("orbit_wars_rs")
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).resolve().parent


def resolve_policy_mode(policy_mode: str | None, meta: dict) -> tuple[bool, str]:
    if policy_mode is not None:
        return policy_mode == "deterministic", f"--policy-mode={policy_mode}"
    mode = (meta.get("recommended_policy_mode") or "").strip().lower()
    if mode not in POLICY_MODE_CHOICES:
        raise SystemExit(
            "Checkpoint metadata is missing/has unsupported `recommended_policy_mode`; "
            "pass --policy-mode deterministic or --policy-mode stochastic."
        )
    return mode == "deterministic", f"meta.recommended_policy_mode={mode!r}"


def main() -> None:
    repo = REPO_ROOT
    parser = argparse.ArgumentParser(description="Package a V3 checkpoint into a Kaggle-ready tar.gz.")
    parser.add_argument("checkpoint_zip", type=Path, help="Path to the V3 .zip checkpoint.")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output tar.gz path.")
    parser.add_argument("--keep-build", action="store_true", help="Keep the staging directory for inspection.")
    parser.add_argument("--no-sanity", action="store_true", help="Skip import/runtime sanity checks.")
    parser.add_argument("--policy-mode", choices=POLICY_MODE_CHOICES, default=None)
    parser.add_argument("--orbit-env-src", type=Path, default=repo / "python_version" / "orbit_env_v3.py")
    parser.add_argument("--sb4-src", type=Path, default=repo / "submissions" / "sb4")
    parser.add_argument("--sample-tar", type=Path, default=repo / "submissions" / "sample.tar.gz")
    parser.add_argument(
        "--orbit-wars-rs-src",
        type=Path,
        default=None,
        help=(
            "Optional orbit_wars_rs package directory to bundle. It must contain "
            "a Linux native extension built for Kaggle; when present, main.py "
            "uses Rust debug_observation for exact V3 observations."
        ),
    )
    parser.add_argument(
        "--orbit-wars-rs-wheel",
        type=Path,
        action="append",
        default=None,
        help=(
            "Optional Linux orbit_wars_rs wheel to extract into the Kaggle package. "
            "May be passed multiple times to bundle several Python ABI builds."
        ),
    )
    parser.add_argument(
        "--bundle-installed-orbit-wars-rs",
        action="store_true",
        help=(
            "Bundle the orbit_wars_rs package importable by this Python interpreter. "
            "Rejected unless it contains a Linux .so; use --allow-non-linux-orbit-wars-rs "
            "only for local smoke tests."
        ),
    )
    parser.add_argument(
        "--allow-non-linux-orbit-wars-rs",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--allow-python-obs-fallback",
        action="store_true",
        help=(
            "Allow falling back to the slow Python V3 observation builder if Rust cannot be imported. "
            "By default, V3 packages with bundled Rust fail loudly instead."
        ),
    )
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
    if sum(rust_sources) > 1:
        raise SystemExit(
            "Choose only one Rust bundle source: --orbit-wars-rs-wheel, "
            "--orbit-wars-rs-src, or --bundle-installed-orbit-wars-rs."
        )

    consts = capture_constants()
    meta = _read_meta(ckpt)
    policy_kwargs = _extract_policy_kwargs(_read_checkpoint_data(ckpt))
    is_v3_1 = meta.get("space_version") == "v3.1"
    deterministic, mode_source = resolve_policy_mode(args.policy_mode, meta)
    version_tag = "v3_1" if is_v3_1 else "v3"
    out_path = args.output.resolve() if args.output else (repo / "submissions" / f"{ckpt.stem}{'_det' if deterministic else '_stoch'}_{version_tag}.tar.gz").resolve()

    print(f"[package_v3] checkpoint = {ckpt}")
    print(f"[package_v3] output     = {out_path}")
    print(
        "[package_v3] constants captured: "
        f"V3_MAX_NORMAL_PLANETS={consts['V3_MAX_NORMAL_PLANETS']} "
        f"V3_OBS_DIM={consts['V3_OBS_DIM']} "
        f"V3_PLANET_FEATS={consts['V3_PLANET_FEATS']} "
        f"V3_GLOBAL_FEATS={consts['V3_GLOBAL_FEATS']}"
    )
    if is_v3_1:
        print(f"[package_v3] V3.1 MODE — binary launch, no ship bucket")
    print(f"[package_v3] deterministic = {deterministic} (from {mode_source})")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_v3_"))
    try:
        pol_size = v2pkg._extract_policy(ckpt, stage / "policy.pth")
        print(f"[package_v3] extracted policy.pth ({pol_size:,} bytes)")

        envs_dir = stage / "envs"
        envs_dir.mkdir()
        (envs_dir / "__init__.py").write_text("", encoding="utf-8")
        src_text = args.orbit_env_src.read_text(encoding="utf-8")
        bundled = transform_orbit_env_v3(src_text, consts, is_v3_1=is_v3_1)
        (envs_dir / "orbit_env.py").write_text(bundled, encoding="utf-8")
        print(f"[package_v3] generated envs/orbit_env.py ({len(bundled):,} chars from {len(src_text):,})")

        sb4_files = v2pkg._copy_sb4(args.sb4_src, stage / "sb4")
        print(f"[package_v3] copied sb4/ ({sb4_files} files)")

        gym_files = v2pkg._extract_gymnasium(args.sample_tar, stage)
        print(f"[package_v3] extracted gymnasium/ ({gym_files} files)")

        rust_bundled = False
        if args.orbit_wars_rs_wheel:
            for wheel in args.orbit_wars_rs_wheel:
                rust_files = _merge_orbit_wars_rs_from_wheel(wheel.resolve(), stage)
                print(f"[package_v3] bundled orbit_wars_rs/ from Linux wheel {wheel.name} ({rust_files} files total)")
            rust_bundled = True
        else:
            rust_pkg_src = args.orbit_wars_rs_src
            if rust_pkg_src is None and args.bundle_installed_orbit_wars_rs:
                rust_pkg_src = _installed_orbit_wars_rs_dir()
                if rust_pkg_src is None:
                    raise SystemExit("orbit_wars_rs is not importable, cannot bundle installed package")
            if rust_pkg_src is not None:
                rust_files = _copy_orbit_wars_rs(
                    rust_pkg_src.resolve(),
                    stage,
                    require_linux=not args.allow_non_linux_orbit_wars_rs,
                )
                if args.allow_non_linux_orbit_wars_rs:
                    print("[package_v3] WARNING: bundled non-Linux orbit_wars_rs for local smoke testing only")
                print(f"[package_v3] bundled orbit_wars_rs/ ({rust_files} files)")
                rust_bundled = True

        main_src = _render_main_v3(
            deterministic,
            require_rust_obs=rust_bundled and not args.allow_python_obs_fallback,
            is_v3_1=is_v3_1,
            policy_kwargs=policy_kwargs,
        )
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package_v3] generated main.py ({len(main_src):,} chars)")

        if not args.no_sanity:
            v2pkg._import_sanity_check(stage)
            print("[package_v3] sanity import OK")
        else:
            print("[package_v3] sanity import SKIPPED (--no-sanity)")

        n_members, size = v2pkg._make_tar(stage, out_path)
        print(f"[package_v3] wrote {out_path}")
        print(f"[package_v3]   size    = {size:,} bytes")
        print(f"[package_v3]   members = {n_members}")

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
        expected = {"main.py", "policy.pth", "envs", "gymnasium", "sb4"}
        missing = expected - top
        if missing:
            raise SystemExit(f"tarball is missing expected entries: {missing}")
        print(f"[package_v3] tarball top-level: {sorted(top)}")

        if not args.no_sanity:
            v2pkg._verify_packaged_agent_runtime(out_path)
            print("[package_v3] runtime verify OK")
        print("[package_v3] OK")
    finally:
        if args.keep_build:
            print(f"[package_v3] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
