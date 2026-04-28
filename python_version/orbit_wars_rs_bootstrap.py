from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _compatible_wheels() -> list[Path]:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    root = _repo_root() / "target"
    wheels: list[Path] = []
    for wheel_dir in root.glob("wheels*"):
        wheels.extend(sorted(wheel_dir.glob(f"orbit_wars_rs-*-{py_tag}-*.whl")))
    return wheels


def _native_source_mtime() -> float:
    root = _repo_root()
    candidates = [root / "Cargo.toml"]
    candidates.extend((root / "src").glob("*.rs"))
    return max(path.stat().st_mtime for path in candidates if path.exists())


def _installed_binary_path(module) -> Path | None:
    module_file = Path(getattr(module, "__file__", ""))
    if not module_file.exists():
        return None
    if module_file.suffix == ".pyd":
        return module_file
    package_dir = module_file.parent
    binaries = sorted(package_dir.glob("orbit_wars_rs*.pyd"))
    return binaries[0] if binaries else None


def _install_wheel(wheel: Path, first_exc: Exception | None = None):
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        str(wheel),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise ModuleNotFoundError(
            "orbit_wars_rs install from the local wheel failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        ) from first_exc
    importlib.invalidate_caches()
    return importlib.import_module("orbit_wars_rs")


def ensure_orbit_wars_rs():
    try:
        module = importlib.import_module("orbit_wars_rs")
    except ModuleNotFoundError as first_exc:
        wheels = _compatible_wheels()
        if not wheels:
            raise ModuleNotFoundError(
                "orbit_wars_rs is not importable and no compatible local wheel was found "
                f"under {_repo_root() / 'target'} for Python {sys.version_info.major}.{sys.version_info.minor}."
            ) from first_exc
        return _install_wheel(wheels[-1], first_exc=first_exc)

    binary = _installed_binary_path(module)
    if binary is None:
        return module

    source_mtime = _native_source_mtime()
    binary_mtime = binary.stat().st_mtime
    if binary_mtime + 1.0 >= source_mtime:
        return module

    wheels = _compatible_wheels()
    newer_wheels = [wheel for wheel in wheels if wheel.stat().st_mtime + 1.0 >= source_mtime]
    if newer_wheels:
        return _install_wheel(newer_wheels[-1])

    raise RuntimeError(
        "orbit_wars_rs is stale: the installed native extension is older than the Rust sources.\n"
        f"Installed binary: {binary}\n"
        "Rebuild it with `maturin develop --release` "
        "(or set `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` first on Python 3.13)."
    )
