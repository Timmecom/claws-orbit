#!/usr/bin/env python3
"""submissions/packager_rust_rule.py — Bundle a Rust rule-based agent into a
Kaggle-ready tar.gz.

Unlike submissions/packager_neutral_capture.py (which bundles a learned SB3
policy + the pure-Python env), this packager wraps one of the native Rust rule
agents from src/rule_agents/ (producer, producer_blitz, pressure, bleed_*, …).
The whole compiled `orbit_wars_rs` extension is bundled so the agent runs with
zero Python re-implementation — `main.py` rebuilds engine state from the Kaggle
observation and calls `rule_agent_actions(<name>, …)`, exactly like
test_agents_v2/arena_core.py::RustRuleAgentCallable.

Usage:
    python submissions/packager_rust_rule.py producer
    # → submissions/producer_rust_rule.tar.gz

    python submissions/packager_rust_rule.py producer_blitz -o submissions/blitz.tar.gz

Output tarball layout (member names prefixed `./` for parity with
sample.tar.gz):

    ./main.py
    ./orbit_wars_rs/__init__.py
    ./orbit_wars_rs/orbit_wars_rs.<abi>.pyd     (or .so on Linux)

NOTE: the bundled native extension is platform/ABI specific (it matches the
interpreter that built it locally). A bundle made on win_amd64/cp313 only runs
on a matching Kaggle image. Rebuild on the target platform if Kaggle rejects it.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

_MAIN_TEMPLATE_FILENAME = "_main_template_rust_rule.py"
_IGNORE_PATTERNS = ("__pycache__", "*.pyc", "*.pyo", "*.pdb")

# Kaggle's competition image runs Linux / CPython 3.11 on x86_64. The bundled
# native extension MUST match that, NOT the local Windows/cp313 build — a
# win_amd64 .pyd fails on Kaggle with "No module named 'orbit_wars_rs.orbit_wars_rs'".
KAGGLE_PY_TAG = "cp311"


def _newest_src_mtime() -> float:
    srcs = list((REPO_ROOT / "src").glob("*.rs")) + [REPO_ROOT / "Cargo.toml"]
    return max(p.stat().st_mtime for p in srcs if p.exists())


def _stage_extension_from_wheel(stage_pkg: Path, py_tag: str) -> str:
    """Extract orbit_wars_rs/ from the newest matching manylinux x86_64 wheel in
    target/wheels into stage_pkg. Returns the bundled extension filename.

    This is the Kaggle path: the wheel carries the Linux .so Kaggle needs."""
    wheels_dir = REPO_ROOT / "target" / "wheels"
    pattern = f"orbit_wars_rs-*-{py_tag}-{py_tag}-manylinux*_x86_64*.whl"
    wheels = sorted(wheels_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise SystemExit(
            f"No Linux wheel ({py_tag} manylinux x86_64) found in {wheels_dir}.\n"
            f"Kaggle runs Linux/CPython {py_tag[2:]}, so bundling the local Windows\n"
            f".pyd fails there with ModuleNotFoundError. Build a manylinux wheel, e.g.\n"
            f"  WSL/Linux:  maturin build --release --interpreter python3.{py_tag[3:]}\n"
            f"  Docker:     docker run --rm -v \"{REPO_ROOT}:/io\" ghcr.io/pyo3/maturin "
            f"build --release\n"
            f"then re-run this packager."
        )
    wheel = wheels[-1]
    if wheel.stat().st_mtime < _newest_src_mtime():
        print(
            "[package] WARNING: the Linux wheel is OLDER than src/*.rs — the bundled\n"
            "[package]          build may miss your latest agent changes. Rebuild the\n"
            "[package]          manylinux wheel before submitting."
        )
    stage_root = stage_pkg.parent
    ext_name: str | None = None
    with zipfile.ZipFile(wheel) as zf:
        for n in zf.namelist():
            if not n.startswith("orbit_wars_rs/") or n.endswith("/"):
                continue
            if "__pycache__" in n or n.endswith((".pyc", ".pyo", ".pdb")):
                continue
            dest = stage_root / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            if n.endswith((".so", ".pyd")):
                ext_name = Path(n).name
    if ext_name is None:
        raise SystemExit(f"{wheel.name} contains no orbit_wars_rs extension (.so/.pyd).")
    print(f"[package] source wheel = {wheel.name}")
    return ext_name


def _stage_extension_local(stage_pkg: Path) -> str:
    """Copy the locally-installed orbit_wars_rs package (this platform's build)
    into stage_pkg. Use only for on-host testing, NOT Kaggle submission."""
    from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

    module = ensure_orbit_wars_rs()
    module_file = getattr(module, "__file__", None)
    if not module_file:
        raise SystemExit("orbit_wars_rs has no __file__; install via maturin develop.")
    pkg_dir = Path(module_file).resolve().parent
    binaries = list(pkg_dir.glob("orbit_wars_rs*.pyd")) + list(
        pkg_dir.glob("orbit_wars_rs*.so")
    )
    if not binaries:
        raise SystemExit(
            f"No compiled orbit_wars_rs extension in {pkg_dir}. "
            "Build it with `maturin develop --release`."
        )
    shutil.copytree(pkg_dir, stage_pkg, ignore=shutil.ignore_patterns(*_IGNORE_PATTERNS))
    return binaries[0].name


def _ext_importable_locally(ext_name: str) -> bool:
    """True if a freshly-built extension named `ext_name` could be imported by
    THIS interpreter (matches platform + ABI). A Linux .so is not importable on
    a Windows host, so we can't runtime-verify a Kaggle bundle here."""
    return any(ext_name.endswith(suf) for suf in importlib.machinery.EXTENSION_SUFFIXES)


def _read_main_template() -> str:
    p = Path(__file__).resolve().parent / _MAIN_TEMPLATE_FILENAME
    if not p.exists():
        raise SystemExit(
            f"main.py template not found at {p}. The packager and the template "
            f"ship together — re-pull submissions/."
        )
    return p.read_text(encoding="utf-8")


def _render_main(agent_name: str) -> str:
    return _read_main_template().replace("{{AGENT_NAME}}", agent_name)


def _copy_extension(pkg_dir: Path, dest: Path) -> int:
    shutil.copytree(
        pkg_dir, dest, ignore=shutil.ignore_patterns(*_IGNORE_PATTERNS)
    )
    return sum(1 for _ in dest.rglob("*") if _.is_file())


def _make_tar(stage: Path, out_path: Path) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        name = ti.name.replace("\\", "/")
        parts = name.split("/")
        if "__pycache__" in parts:
            return None
        if name.endswith((".pyc", ".pyo", ".pdb")):
            return None
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        # Preserve the native extension's real build mtime. The bootstrap
        # staleness guard (orbit_wars_rs_bootstrap.ensure_orbit_wars_rs)
        # compares the loaded binary's mtime against src/*.rs; zeroing it
        # would make the bundled .pyd look perpetually stale once it becomes
        # the process-wide orbit_wars_rs. Non-native files can be zeroed for
        # reproducibility.
        if not name.endswith((".pyd", ".so")):
            ti.mtime = 0
        return ti

    with tarfile.open(out_path, "w:gz") as tf:
        tf.add(str(stage), arcname=".", recursive=True, filter=_filter)

    with tarfile.open(out_path, "r:gz") as tf:
        members = tf.getmembers()
    return len(members), out_path.stat().st_size


def _verify_packaged_agent_runtime(tarball: Path) -> None:
    """Extract the tarball in a clean subprocess and prove `main.agent` imports,
    loads the native extension, and returns Kaggle-format moves."""
    code = r"""
import importlib.util
import sys
import tarfile
import tempfile
from pathlib import Path

tarball = Path(sys.argv[1])
# ignore_cleanup_errors: on Windows the loaded .pyd stays locked until the
# process exits, so the temp-dir teardown can't unlink it. The agent already
# ran by then; the leftover dir is harmless and the OS reaps it.
with tempfile.TemporaryDirectory(prefix="rust_rule_verify_", ignore_cleanup_errors=True) as tmp:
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

    spec = importlib.util.spec_from_file_location("packaged_main_verify", main_path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(stage))
    try:
        spec.loader.exec_module(module)
        obs = {
            "player": 0,
            "step": 0,
            "turn": 0,
            "angular_velocity": 0.0,
            "remainingOverageTime": 60.0,
            "planets": [
                [0, 0, 10.0, 10.0, 3.0, 100.0, 1.0],
                [1, 1, 90.0, 90.0, 3.0, 100.0, 1.0],
            ],
            "fleets": [],
            "initial_planets": [
                [0, 0, 10.0, 10.0, 3.0, 100.0, 1.0],
                [1, 1, 90.0, 90.0, 3.0, 100.0, 1.0],
            ],
            "comets": [],
            "comet_planet_ids": [],
        }
        moves = module.agent(obs)
    finally:
        sys.path.pop(0)

    if not isinstance(moves, list):
        raise SystemExit(f"agent() must return list, got {type(moves).__name__}")
    for idx, move in enumerate(moves):
        if not isinstance(move, list) or len(move) != 3:
            raise SystemExit(f"move {idx} has invalid shape: {move!r}")
        int(move[0]); float(move[1]); int(move[2])
print(f"RUNTIME OK ({len(moves)} moves on opening frame)")
"""
    res = subprocess.run(
        [sys.executable, "-c", code, str(tarball)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise SystemExit(
            "Packaged tarball failed runtime verification in a clean subprocess:\n"
            f"  exit code: {res.returncode}\n"
            f"  --- stdout ---\n{res.stdout}\n"
            f"  --- stderr ---\n{res.stderr}"
        )
    print(f"[package] {res.stdout.strip()}")


def _verify_structural(tarball: Path, ext_name: str, require_linux: bool) -> None:
    """Cross-platform verify (when the bundled .so can't be imported on this
    host): compile main.py for syntax, and confirm the package layout + that the
    extension targets the right platform."""
    members: dict[str, int] = {}
    with tarfile.open(tarball, "r:gz") as tf:
        for m in tf.getmembers():
            members[m.name.lstrip("./")] = m.size
        main_member = tf.getmember("./main.py") if "./main.py" in {m.name for m in tf.getmembers()} else tf.getmember("main.py")
        main_src = tf.extractfile(main_member).read().decode("utf-8")
    # Syntax check (no exec — the native import would fail off-platform).
    compile(main_src, "main.py", "exec")
    if "orbit_wars_rs/__init__.py" not in members:
        raise SystemExit("bundle missing orbit_wars_rs/__init__.py")
    ext_member = f"orbit_wars_rs/{ext_name}"
    if ext_member not in members or members[ext_member] <= 0:
        raise SystemExit(f"bundle missing/empty extension {ext_member}")
    if require_linux and "linux" not in ext_name:
        raise SystemExit(
            f"Kaggle bundle must carry a Linux extension, but bundled {ext_name!r}. "
            "Did you accidentally build with --target local?"
        )
    print(
        f"[package] STRUCTURAL OK (syntax + layout; bundled ext = {ext_name}).\n"
        f"[package]   runtime import not testable on this host - verify on Kaggle "
        f"or a Linux/CPython {KAGGLE_PY_TAG[2:]} box."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bundle a Rust rule-based agent into a Kaggle-ready tar.gz."
    )
    parser.add_argument(
        "agent_name",
        nargs="?",
        default="producer",
        help="Rust rule agent key (see src/rule_agents/mod.rs). Default: producer.",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output tar.gz path (default: submissions/<name>_rust_rule.tar.gz)",
    )
    parser.add_argument("--keep-build", action="store_true",
                        help="Keep the staging directory for inspection.")
    parser.add_argument("--no-verify", action="store_true",
                        help="Skip verification.")
    parser.add_argument(
        "--target", choices=("kaggle", "local"), default="kaggle",
        help="kaggle (default): bundle the Linux/cp311 extension from the "
             "manylinux wheel in target/wheels (for submission). local: bundle "
             "this host's installed extension (for on-host testing only).",
    )
    parser.add_argument(
        "--py-tag", default=KAGGLE_PY_TAG,
        help=f"CPython tag for the Kaggle wheel (default {KAGGLE_PY_TAG}).",
    )
    args = parser.parse_args()

    out_path = (
        args.output.resolve()
        if args.output is not None
        else (REPO_ROOT / "submissions" / f"{args.agent_name}_rust_rule.tar.gz").resolve()
    )

    print(f"[package] agent      = {args.agent_name}")
    print(f"[package] target     = {args.target}")
    print(f"[package] output     = {out_path}")

    stage = Path(tempfile.mkdtemp(prefix="rust_rule_pkg_"))
    try:
        # 1. orbit_wars_rs/ native package (platform-correct for the target)
        if args.target == "kaggle":
            ext_name = _stage_extension_from_wheel(stage / "orbit_wars_rs", args.py_tag)
        else:
            ext_name = _stage_extension_local(stage / "orbit_wars_rs")
        print(f"[package] bundled orbit_wars_rs/ (ext = {ext_name})")

        # 2. main.py
        main_src = _render_main(args.agent_name)
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package] generated main.py ({len(main_src):,} chars)")

        # 3. tar
        n_members, size = _make_tar(stage, out_path)
        print(f"[package] wrote {out_path}")
        print(f"[package]   size    = {size:,} bytes")
        print(f"[package]   members = {n_members}")

        # 4. shape check
        with tarfile.open(out_path, "r:gz") as tf:
            top = set()
            for m in tf.getmembers():
                parts = m.name.split("/")
                if len(parts) >= 2 and parts[0] == ".":
                    top.add(parts[1])
                elif parts:
                    top.add(parts[0])
            top.discard("")
            top.discard(".")
        expected = {"main.py", "orbit_wars_rs"}
        missing = expected - top
        if missing:
            raise SystemExit(f"tarball is missing expected entries: {missing}")
        print(f"[package] tarball top-level: {sorted(top)}")

        # 5. verify — runtime import if the bundled ext matches this host,
        #    else cross-platform structural + syntax check.
        if args.no_verify:
            print("[package] verify SKIPPED (--no-verify)")
        elif _ext_importable_locally(ext_name):
            _verify_packaged_agent_runtime(out_path)
        else:
            _verify_structural(out_path, ext_name, require_linux=(args.target == "kaggle"))
        print("[package] OK")
    finally:
        if args.keep_build:
            print(f"[package] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
