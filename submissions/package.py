#!/usr/bin/env python3
"""submissions/package.py — Build a Kaggle-ready tar.gz from an SB3 checkpoint.

Usage:
    python submissions/package.py rl/checkpoints/training_stage_1/smoke16_17.zip
    # → submissions/smoke16_17.tar.gz

The output tarball mirrors the structure of submissions/sample.tar.gz:

    ./main.py
    ./policy.pth
    ./envs/__init__.py
    ./envs/orbit_env.py
    ./gymnasium/...        (copied verbatim from sample.tar.gz)
    ./sb4/...              (copied from python_version/sb4/)

The agent inside main.py is generated freshly — it is wired to the **current**
architecture (MAX_PLANETS=44 / PLANET_FEATS=33 / GLOBAL_FEATS=25 / MultiDiscrete
actions). The bundled envs/orbit_env.py is produced by AST-transforming
python_version/orbit_env.py (stripping Rust-extension dependencies and bake-
ing every `orbit_wars_rs.<NAME>` reference as a literal). That way, tweaking
the policy architecture in python_version/orbit_env.py automatically flows
through into future submissions without editing this script.

NumPy 1.x ABI workaround (GUIDE2.md Trap 7) is NOT applied here. If a Kaggle
run shows a numpy ABI error, add the bundled-numpy step manually.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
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

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

# ---------------------------------------------------------------------------
# Hardcoded constants we don't expose from PyO3.
# ---------------------------------------------------------------------------
NEAR_RADIUS = 10.0
MID_RADIUS = 25.0
INBOUND_HORIZON = 120
POLICY_MODE_CHOICES = ("stochastic", "deterministic")

# Compiled Rust extension for Kaggle's Python 3.11 / Linux x86_64 environment.
_SO_NAME = "orbit_wars_rs.cpython-311-x86_64-linux-gnu.so"


def _find_orbit_wars_so() -> Path | None:
    """Locate the compiled orbit_wars_rs .so for Python 3.11 / Linux x86_64."""
    so_name = _SO_NAME
    # 1. Check inside the installed orbit_wars_rs package directory
    try:
        import orbit_wars_rs as _m
        pkg_dir = Path(_m.__file__).parent
        p = pkg_dir / so_name
        if p.exists():
            return p
    except Exception:
        pass
    # 2. Scan sys.path entries directly
    for sp in sys.path:
        p = Path(sp) / so_name
        if p.exists():
            return p
    # 3. maturin build output
    for p in (REPO_ROOT / "target").rglob(so_name):
        return p
    return None

# Constants captured from `orbit_wars_rs` at packaging time. Substituted into
# the bundled envs/orbit_env.py and into the generated main.py.
RUST_SCALAR_CONSTS = (
    "MAX_PLANETS", "MAX_ACTIONS", "OBS_DIM", "ACTION_DIM",
    "PLANET_FEATS", "GLOBAL_FEATS", "TARGET_INDEX_DIM",
    "MY_PLANET_BLOCK", "ENEMY_PLANET_BLOCK",
    "BOARD_SIZE", "CENTER", "REWARD_CLIP",
    "SUN_RADIUS", "ROTATION_RADIUS_LIMIT",
    "EPISODE_STEPS", "SHIP_SPEED",
)
RUST_LIST_CONSTS = ("COMET_SPAWN_STEPS",)


def capture_constants() -> dict:
    """Read constants from the locally-built orbit_wars_rs extension."""
    try:
        orbit_wars_rs = ensure_orbit_wars_rs()
    except ModuleNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    out: dict = {}
    for name in RUST_SCALAR_CONSTS:
        if not hasattr(orbit_wars_rs, name):
            raise SystemExit(
                f"orbit_wars_rs is missing attribute {name!r}. "
                f"Either expose it in src/lib.rs or remove it from "
                f"RUST_SCALAR_CONSTS in submissions/package.py."
            )
        out[name] = getattr(orbit_wars_rs, name)
    for name in RUST_LIST_CONSTS:
        out[name] = list(getattr(orbit_wars_rs, name))
    return out


# ---------------------------------------------------------------------------
# envs/orbit_env.py transform
# ---------------------------------------------------------------------------

# Names to strip from python_version/orbit_env.py when bundling for inference.
# These either depend on the Rust extension, pull heavy training-only deps,
# or are rule-based opponents we don't need at inference time. Anything we
# leave behind that references a stripped symbol becomes a NameError on
# import — caught by the post-staging `_import_sanity_check`.
_STRIP_NAMES = frozenset({
    # VecEnv bridge (uses orbit_wars_rs)
    "RustOrbitWarsVecEnv",
    # Opponent infrastructure
    "OpponentPool", "SB3Opponent", "ONNXOpponent",
    # Rule-based opponents (training-only)
    "random_opponent", "noop_opponent", "noop_starter_terrible_opponent",
    "starter_opponent", "rand_starter_opponent", "rand_starter_better_opponent",
    "strongest_enemy_suicide_opponent", "weakest_source_opponent",
    "farthest_target_opponent", "center_obsessed_opponent",
    "edge_obsessed_opponent",
    "delayed_starter_5pct_step200_opponent",
    "delayed_starter_20pct_step300_opponent",
    "delayed_starter_50pct_step400_opponent",
    "one_ship_neutral_opponent", "one_ship_enemy_opponent",
    "one_more_planet_shuttle_opponent", "opener_opponent",
    # Helpers used only by stripped opponents
    "_terrible_planets", "_terrible_masks", "_enemy_like_mask",
    "_static_neutral_like_mask",
    "_opponent_views", "_opponent_action_masks",
    "_set_terrible_action", "_nearest_idx", "_farthest_idx",
    "_ship_count_estimate", "_sent_count_estimate",
    "_bucket_for_exact_sent_count",
    "resolve_opponent",
    # Module-level data structures (registries of stripped opponents)
    "RULE_BASED_OPPONENTS", "TERRIBLE_RULE_BASED_OPPONENTS",
    # Action/legality stats
    "action_legality_stats", "_sample_masked_indices",
    "decode_action_logits_numpy",
    # NumPy obs slicing helpers (not needed for the inference path)
    "apply_action_masks_numpy", "_action_masks_numpy", "_all_planets_numpy",
    "_planet_block_numpy", "_enemy_block_numpy",
})

# Top-level imports that should be dropped (their target classes are stripped).
_STRIP_FROM_IMPORTS = frozenset({"VecEnv"})


def _is_attr_chain(node: ast.AST, root_name: str) -> bool:
    """Return True if `node` is a Name node referring to `root_name` or any
    Attribute access whose root Name is `root_name`."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name) and node.id == root_name


def transform_orbit_env(src: str, consts: dict) -> str:
    """Strip Rust dependencies and rule-based-opponent bloat from
    python_version/orbit_env.py and bake `orbit_wars_rs.<NAME>` references
    as literals.

    Returns the transformed source as a string."""
    tree = ast.parse(src)

    new_body: list[ast.stmt] = []
    for node in tree.body:
        # Drop function/class defs in the strip list.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in _STRIP_NAMES:
                continue

        # Drop module-level assignments to stripped names.
        if isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(n in _STRIP_NAMES for n in target_names):
                continue
        if isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in _STRIP_NAMES:
                continue

        # Drop top-level expression statements that call methods on stripped
        # registries (e.g., `RULE_BASED_OPPONENTS.update(...)`).
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute):
                if _is_attr_chain(call.func.value, ""):
                    pass
                base = call.func.value
                while isinstance(base, ast.Attribute):
                    base = base.value
                if isinstance(base, ast.Name) and base.id in _STRIP_NAMES:
                    continue

        # Drop `import orbit_wars_rs` (replaced by literal substitution below).
        if isinstance(node, ast.Import):
            keep = [a for a in node.names if a.name != "orbit_wars_rs"]
            if not keep:
                continue
            node.names = keep

        # Drop `from X import VecEnv` etc.
        if isinstance(node, ast.ImportFrom):
            keep = [a for a in node.names if a.name not in _STRIP_FROM_IMPORTS]
            if not keep:
                continue
            node.names = keep

        new_body.append(node)

    tree.body = new_body
    transformed = ast.unparse(tree)

    # Substitute orbit_wars_rs.<NAME> with literal values. Lists like
    # COMET_SPAWN_STEPS are baked as Python list literals; scalars as repr().
    def _lookup(name: str) -> str:
        if name not in consts:
            raise SystemExit(
                f"Bundled orbit_env.py references orbit_wars_rs.{name} but "
                f"the packager doesn't capture that attribute. Add it to "
                f"RUST_SCALAR_CONSTS or RUST_LIST_CONSTS in "
                f"submissions/package.py."
            )
        return repr(consts[name])

    transformed = re.sub(
        r"orbit_wars_rs\.(\w+)",
        lambda m: _lookup(m.group(1)),
        transformed,
    )

    # Sanity: any *code* reference to orbit_wars_rs is a bug. Docstring /
    # comment mentions are fine. We flag attribute access (`orbit_wars_rs.X`)
    # and import statements specifically; bare textual mentions inside
    # strings are skipped.
    bad_attr = re.search(r"\borbit_wars_rs\s*\.", transformed)
    bad_imp = re.search(r"\bimport\s+orbit_wars_rs\b", transformed)
    if bad_attr or bad_imp:
        offenders = []
        for line in transformed.splitlines():
            if re.search(r"\borbit_wars_rs\s*\.", line) or \
               re.search(r"\bimport\s+orbit_wars_rs\b", line):
                offenders.append(line)
                if len(offenders) >= 5:
                    break
        raise SystemExit(
            "Bundled orbit_env.py still has CODE references to "
            "orbit_wars_rs after transform. Offending lines:\n"
            + "\n".join(offenders)
        )

    # Banner.
    banner = (
        "# AUTO-GENERATED by submissions/package.py — do not edit by hand.\n"
        "# Source: python_version/orbit_env.py (with Rust deps stripped and\n"
        "# orbit_wars_rs.* references baked as literals).\n\n"
    )
    return banner + transformed


# ---------------------------------------------------------------------------
# main.py template
# ---------------------------------------------------------------------------
# This is rendered at packaging time with constants substituted in.
# Loaded from a separate file so it doesn't bloat package.py and so editors
# can syntax-highlight it correctly.

_MAIN_TEMPLATE_FILENAME = "_main_template.py"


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
    """Build the main.py source by substituting constants into the template."""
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
    parts.append(f"NEAR_RADIUS = {NEAR_RADIUS!r}")
    parts.append(f"MID_RADIUS = {MID_RADIUS!r}")
    parts.append(f"INBOUND_HORIZON = {INBOUND_HORIZON!r}")
    constants_block = "\n".join(parts)

    return (
        tpl
        .replace("# {{CONSTANTS_BLOCK}}", constants_block)
        .replace("{{DETERMINISTIC}}", "True" if deterministic else "False")
    )


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def _read_meta(zip_path: Path) -> dict:
    sidecar = zip_path.with_suffix(zip_path.suffix + ".meta.json")
    if not sidecar.exists():
        return {}
    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _is_deterministic(meta: dict) -> bool:
    mode = (meta.get("recommended_policy_mode") or "").strip().lower()
    return mode == "deterministic"


def resolve_policy_mode(policy_mode: str | None, meta: dict) -> tuple[bool, str]:
    if policy_mode is not None:
        if policy_mode not in POLICY_MODE_CHOICES:
            raise SystemExit(
                f"Unsupported --policy-mode {policy_mode!r}. "
                f"Choose one of {POLICY_MODE_CHOICES}."
            )
        return policy_mode == "deterministic", f"--policy-mode={policy_mode}"

    mode = (meta.get("recommended_policy_mode") or "").strip().lower()
    if not mode:
        raise SystemExit(
            "Checkpoint metadata is missing `recommended_policy_mode`.\n"
            "Pass --policy-mode deterministic or --policy-mode stochastic explicitly, "
            "or add the sidecar metadata file."
        )
    if mode not in POLICY_MODE_CHOICES:
        raise SystemExit(
            f"Unsupported recommended_policy_mode {mode!r} in checkpoint metadata. "
            f"Choose one of {POLICY_MODE_CHOICES}."
        )
    return mode == "deterministic", f"meta.recommended_policy_mode={mode!r}"


def _extract_policy(zip_path: Path, dest: Path) -> int:
    """Extract the `policy.pth` member from an SB3 zip checkpoint."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if "policy.pth" not in names:
            raise SystemExit(
                f"{zip_path}: SB3 zip is missing 'policy.pth'. "
                f"Members: {names}"
            )
        info = zf.getinfo("policy.pth")
        with zf.open(info) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)
        return info.file_size


_MINIMAL_SB4_INIT = '''\
"""Minimal sb4 package for inference (bundled by submissions/package.py).

The training-time top-level imports (`PPO`, `HerReplayBuffer`,
`get_system_info`) pull in `sb4.common.utils` → `sb4.common.logger` →
`matplotlib` / `tensorboard` / `pandas` — every one of those has a
compiled extension built against NumPy 1.x. Kaggle's sandbox ships
NumPy 2.x, so any of those imports fatally fails during the runner's
import phase and the agent is killed before its first turn.

We don't need any of those at inference. The bundled
`envs.orbit_env` only consumes:

    sb4.common.distributions
    sb4.common.policies
    sb4.common.torch_layers
    sb4.common.type_aliases

— each loaded via fully-qualified `from sb4.common.X import Y` paths
that don't reach back through this `__init__`.
"""

__all__ = []
'''


def _patch_sb4_for_inference(sb4_dir: Path) -> None:
    """Neutralise the NumPy-1.x-ABI tripwires in the bundled sb4 tree.

    Specifically:

      - Replace `sb4/__init__.py` with a minimal stub (skips the
        `from sb4.common.utils import get_system_info` chain that triggers
        tensorboard → matplotlib loading).

      - Patch `sb4/common/utils.py`:
          • Broaden the SummaryWriter `except ImportError:` to `except
            Exception:` so a NumPy ABI ValueError doesn't propagate.
          • Move `from sb4.common.logger import Logger, configure` inside
            the function that uses it (`configure_logger`) — only matters
            for training, never reached at inference.

      - Patch `sb4/common/logger.py`:
          • Prepend `from __future__ import annotations` so the
            `matplotlib.figure.Figure` parameter annotation becomes a
            forward-ref string and doesn't require the module at class
            body evaluation.
          • Wrap `import matplotlib.figure` and `import pandas` in
            `try/except Exception` so the module still imports when those
            extensions are broken.
          • Broaden the SummaryWriter `except ImportError:` similarly.

    Idempotent: running twice on the same tree is a no-op (we substitute
    by exact match against the source-shipped lines, so the second run
    finds nothing to replace).
    """
    init_py = sb4_dir / "__init__.py"
    if init_py.exists():
        init_py.write_text(_MINIMAL_SB4_INIT, encoding="utf-8")

    utils_py = sb4_dir / "common" / "utils.py"
    if utils_py.exists():
        text = utils_py.read_text(encoding="utf-8")
        # Without `from __future__ import annotations` the `-> Logger:`
        # return-type annotation on configure_logger evaluates `Logger` at
        # function-definition time. We deferred the Logger import below, so
        # convert all annotations to forward-ref strings.
        if not text.startswith("from __future__ import annotations"):
            text = "from __future__ import annotations\n\n" + text
        old_block = (
            "# Check if tensorboard is available for pytorch\n"
            "try:\n"
            "    from torch.utils.tensorboard import SummaryWriter\n"
            "except ImportError:\n"
            "    SummaryWriter = None  # type: ignore[misc, assignment]\n"
        )
        new_block = (
            "# Check if tensorboard is available for pytorch.\n"
            "# NOTE: broadened from `except ImportError` to `except Exception`\n"
            "# by submissions/package.py so a NumPy-1.x-ABI ValueError raised\n"
            "# deep in tensorboard's import chain doesn't crash inference.\n"
            "try:\n"
            "    from torch.utils.tensorboard import SummaryWriter\n"
            "except Exception:\n"
            "    SummaryWriter = None  # type: ignore[misc, assignment]\n"
        )
        if old_block in text:
            text = text.replace(old_block, new_block)
        # Also defer the `from sb4.common.logger import ...` import so
        # `import sb4.common.utils` doesn't transitively load matplotlib.
        old_import = "from sb4.common.logger import Logger, configure\n"
        new_import = (
            "# Deferred by submissions/package.py: importing sb4.common.logger\n"
            "# at module top pulls in matplotlib/pandas, both of which have\n"
            "# NumPy-1.x-built C extensions that crash on Kaggle's NumPy 2.x.\n"
            "# Inference never calls configure_logger, so the deferral is safe.\n"
            "def _lazy_logger_imports():\n"
            "    from sb4.common.logger import Logger, configure  # noqa: F401\n"
            "    return Logger, configure\n"
        )
        if old_import in text:
            text = text.replace(old_import, new_import)
            # Patch any references within the file: `Logger(` and `configure(`
            # are only called inside `configure_logger`. Inject the lazy load
            # there.
            text = text.replace(
                "def configure_logger(",
                "def configure_logger(",
            )
            # Inject the imports at the start of configure_logger's body.
            text = re.sub(
                r"(def configure_logger\([^)]*\)[^:]*:\n)",
                r"\1    Logger, configure = _lazy_logger_imports()\n",
                text,
                count=1,
            )
        utils_py.write_text(text, encoding="utf-8")

    logger_py = sb4_dir / "common" / "logger.py"
    if logger_py.exists():
        text = logger_py.read_text(encoding="utf-8")
        if not text.startswith("from __future__ import annotations"):
            text = "from __future__ import annotations\n\n" + text

        old_mpl = "import matplotlib.figure\n"
        new_mpl = (
            "try:\n"
            "    import matplotlib.figure\n"
            "except Exception:\n"
            "    matplotlib = None  # type: ignore[assignment]\n"
        )
        if old_mpl in text:
            text = text.replace(old_mpl, new_mpl, 1)

        old_pd = "import pandas\n"
        new_pd = (
            "try:\n"
            "    import pandas\n"
            "except Exception:\n"
            "    pandas = None  # type: ignore[assignment]\n"
        )
        if old_pd in text:
            text = text.replace(old_pd, new_pd, 1)

        old_tb = (
            "try:\n"
            "    from torch.utils.tensorboard import SummaryWriter\n"
            "    from torch.utils.tensorboard.summary import hparams\n"
            "except ImportError:\n"
            "    SummaryWriter = None  # type: ignore[misc, assignment]\n"
        )
        new_tb = (
            "# NOTE: broadened to `except Exception` by submissions/package.py.\n"
            "try:\n"
            "    from torch.utils.tensorboard import SummaryWriter\n"
            "    from torch.utils.tensorboard.summary import hparams\n"
            "except Exception:\n"
            "    SummaryWriter = None  # type: ignore[misc, assignment]\n"
        )
        if old_tb in text:
            text = text.replace(old_tb, new_tb)

        logger_py.write_text(text, encoding="utf-8")


def _copy_sb4(src: Path, dest: Path) -> int:
    """Copy the python_version/sb4 tree, dropping bytecode artefacts, then
    patch the bundled tree to neutralise NumPy-1.x ABI tripwires that
    fatally fail on Kaggle (matplotlib, pandas, tensorboard imports)."""
    shutil.copytree(
        src, dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    # _patch_sb4_for_inference(dest) FIXED
    return sum(1 for _ in dest.rglob("*") if _.is_file())


def _extract_gymnasium(sample_tar: Path, stage: Path) -> int:
    """Extract the `gymnasium/` subtree from sample.tar.gz into `stage/`."""
    with tarfile.open(sample_tar, "r:gz") as tf:
        members = [
            m for m in tf.getmembers()
            if m.name.startswith("./gymnasium/") or m.name == "./gymnasium"
            or m.name.startswith("gymnasium/") or m.name == "gymnasium"
        ]
        if not members:
            raise SystemExit(f"{sample_tar} contains no gymnasium/ tree")
        # tarfile.extractall will recreate the relative paths under stage/.
        # The members start with './' — extractall handles that.
        # Pass filter='data' to silence the 3.14 deprecation warning and
        # ensure no surprising metadata is preserved from the source tar.
        tf.extractall(stage, members=members, filter="data")
    # After extraction, the dir lands at stage/gymnasium (./gymnasium folds
    # into the stage root automatically).
    return sum(1 for _ in (stage / "gymnasium").rglob("*") if _.is_file())


def _import_sanity_check(stage: Path) -> None:
    """Spawn a fresh subprocess and import the bundled envs.orbit_env. Catches
    NameErrors from over-aggressive stripping before we tar the result."""
    code = (
        "import sys; sys.path.insert(0, '.'); "
        "import importlib; "
        "m = importlib.import_module('envs.orbit_env'); "
        "assert hasattr(m, 'OrbitWarsTransformerPolicy'), "
        "  'OrbitWarsTransformerPolicy missing'; "
        "print('SANITY OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(stage),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise SystemExit(
            "Bundled envs/orbit_env.py failed to import in a clean "
            "subprocess:\n"
            f"  exit code: {res.returncode}\n"
            f"  --- stdout ---\n{res.stdout}\n"
            f"  --- stderr ---\n{res.stderr}"
        )


def _make_tar(stage: Path, out_path: Path) -> tuple[int, int]:
    """Tar `stage/` into `out_path` with member names prefixed `./` for
    parity with sample.tar.gz. Returns (num_members, file_size)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        # Drop bytecode artefacts left behind by the sanity-import subprocess
        # (or by anything that touched the staging dir).
        name = ti.name.replace("\\", "/")
        parts = name.split("/")
        if "__pycache__" in parts:
            return None
        if name.endswith(".pyc") or name.endswith(".pyo"):
            return None
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 0
        return ti

    with tarfile.open(out_path, "w:gz") as tf:
        # Add the staging directory as `./` (matches sample.tar.gz layout).
        tf.add(str(stage), arcname=".", recursive=True, filter=_filter)

    with tarfile.open(out_path, "r:gz") as tf:
        members = tf.getmembers()
    return len(members), out_path.stat().st_size


def _verify_packaged_agent_runtime(tarball: Path) -> None:
    """Extract the built tarball in a fresh subprocess and prove `main.agent`
    imports, loads weights, and returns Kaggle-format moves."""
    code = r"""
import importlib.util
import sys
import tarfile
import tempfile
from pathlib import Path

tarball = Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="kaggle_pkg_verify_") as tmp:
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
    if spec is None or spec.loader is None:
        raise SystemExit("failed to create import spec for packaged main.py")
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
        int(move[0])
        float(move[1])
        int(move[2])
print("RUNTIME OK")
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    repo = REPO_ROOT

    parser = argparse.ArgumentParser(
        description="Package an SB3 checkpoint into a Kaggle-ready tar.gz.",
    )
    parser.add_argument("checkpoint_zip", type=Path,
                        help="Path to the SB3 .zip checkpoint.")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output tar.gz path "
                             "(default: submissions/<stem>.tar.gz)")
    parser.add_argument("--keep-build", action="store_true",
                        help="Keep the staging directory for inspection.")
    parser.add_argument("--no-sanity", action="store_true",
                        help="Skip the in-subprocess import sanity check.")
    parser.add_argument("--policy-mode", choices=("deterministic", "stochastic"),
                        default=None,
                        help="Override the policy sampling mode at inference. "
                             "If omitted, the checkpoint sidecar must provide "
                             "`recommended_policy_mode`.")
    parser.add_argument("--orbit-env-src", type=Path,
                        default=repo / "python_version" / "orbit_env.py",
                        help="Source of the policy class definitions.")
    parser.add_argument("--sb4-src", type=Path,
                        default=repo / "submissions" / "sb4", # FIXED
                        help="Source of the bundled sb4 directory.")
    parser.add_argument("--sample-tar", type=Path,
                        default=repo / "submissions" / "sample.tar.gz",
                        help="Source of the bundled gymnasium stub.")
    args = parser.parse_args()

    ckpt = args.checkpoint_zip.resolve()
    if not ckpt.exists():
        raise SystemExit(f"checkpoint_zip not found: {ckpt}")

    for p in (args.orbit_env_src, args.sb4_src, args.sample_tar):
        if not p.exists():
            raise SystemExit(f"required input missing: {p}")

    consts = capture_constants()

    meta = _read_meta(ckpt)
    deterministic, mode_source = resolve_policy_mode(args.policy_mode, meta)

    # Filename suffix encodes the policy mode so det/stoch builds of the
    # same checkpoint don't clobber each other.
    if args.output is not None:
        out_path = args.output.resolve()
    else:
        suffix = "_det" if deterministic else "_stoch"
        out_path = (repo / "submissions" / f"{ckpt.stem}{suffix}.tar.gz").resolve()

    print(f"[package] checkpoint = {ckpt}")
    print(f"[package] output     = {out_path}")
    print(f"[package] constants captured: MAX_PLANETS={consts['MAX_PLANETS']} "
          f"OBS_DIM={consts['OBS_DIM']} PLANET_FEATS={consts['PLANET_FEATS']} "
          f"GLOBAL_FEATS={consts['GLOBAL_FEATS']}")
    print(f"[package] deterministic = {deterministic} (from {mode_source})")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_"))
    try:
        # 1. policy.pth
        pol_size = _extract_policy(ckpt, stage / "policy.pth")
        print(f"[package] extracted policy.pth ({pol_size:,} bytes)")

        # 2. envs/__init__.py + envs/orbit_env.py
        envs_dir = stage / "envs"
        envs_dir.mkdir()
        (envs_dir / "__init__.py").write_text("", encoding="utf-8")
        with open(args.orbit_env_src, "r", encoding="utf-8") as f:
            src_text = f.read()
        bundled = transform_orbit_env(src_text, consts)
        (envs_dir / "orbit_env.py").write_text(bundled, encoding="utf-8")
        print(f"[package] generated envs/orbit_env.py "
              f"({len(bundled):,} chars from {len(src_text):,})")

        # 3. sb4/
        sb4_files = _copy_sb4(args.sb4_src, stage / "sb4")
        print(f"[package] copied sb4/ ({sb4_files} files)")

        # 4. gymnasium/
        gym_files = _extract_gymnasium(args.sample_tar, stage)
        print(f"[package] extracted gymnasium/ ({gym_files} files)")

        # 5. main.py
        main_src = _render_main(consts, deterministic)
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package] generated main.py ({len(main_src):,} chars)")

        # 5b. Bundle orbit_wars_rs .so for Rust-accelerated physics
        so_path = _find_orbit_wars_so()
        if so_path is None:
            raise SystemExit(
                f"Cannot find {_SO_NAME}. "
                f"Run `maturin build --release` or `maturin develop` first."
            )
        shutil.copy2(so_path, stage / so_path.name)
        print(f"[package] bundled {so_path.name} ({so_path.stat().st_size:,} bytes)")

        # 6. sanity import (catches AST-stripping mistakes before we tar)
        if not args.no_sanity:
            _import_sanity_check(stage)
            print("[package] sanity import OK")
        else:
            print("[package] sanity import SKIPPED (--no-sanity)")

        # 7. tar
        n_members, size = _make_tar(stage, out_path)
        print(f"[package] wrote {out_path}")
        print(f"[package]   size    = {size:,} bytes")
        print(f"[package]   members = {n_members}")

        # 8. verify shape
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
        expected = {"main.py", "policy.pth", "envs", "gymnasium", "sb4", _SO_NAME}
        missing = expected - top
        extra = top - expected
        if missing:
            raise SystemExit(f"tarball is missing expected entries: {missing}")
        if extra:
            print(f"[package] note: extra top-level entries: {extra}")
        print(f"[package] tarball top-level: {sorted(top)}")
        _verify_packaged_agent_runtime(out_path)
        print("[package] runtime verify OK")
        print(f"[package] OK")

    finally:
        if args.keep_build:
            print(f"[package] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
