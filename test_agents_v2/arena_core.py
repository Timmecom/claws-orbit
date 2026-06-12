from __future__ import annotations

import atexit
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from contextlib import contextmanager

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

import numpy as np
import orbit_wars as py_orbit


DEFAULT_REPLAY_DIR = Path(__file__).resolve().parent / "replays"
DEFAULT_PACKAGE_CACHE_DIR = Path(__file__).resolve().parent / ".package_cache"
ROLE_LABELS = ("A", "B", "C", "D")
POLICY_MODE_CHOICES = ("stochastic", "deterministic")
LEARNED_SUFFIXES = {".zip", ".pt", ".onnx"}
_TAR_GZ_SUFFIX = ".tar.gz"
_KAGGLE_MODULE_NAME = "kaggle_environments.envs.orbit_wars.orbit_wars"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_kaggle_stub() -> None:
    if _KAGGLE_MODULE_NAME in sys.modules:
        return

    parts = _KAGGLE_MODULE_NAME.split(".")
    accum: list[str] = []
    for part in parts:
        accum.append(part)
        name = ".".join(accum)
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module

    leaf = sys.modules[_KAGGLE_MODULE_NAME]
    leaf.Planet = py_orbit.Planet
    leaf.Fleet = py_orbit.Fleet


def noop_agent(_obs: Any) -> list[list[Any]]:
    return []


class RustRuleAgentCallable:
    def __init__(self, name: str) -> None:
        self.name = name
        self._env = None
        self._players = None

    def __call__(self, obs: dict[str, Any]) -> list[list[Any]]:
        from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

        orbit_wars_rs = ensure_orbit_wars_rs()
        player = int(obs.get("player", 0))
        planets = obs.get("planets", []) or []
        fleets = obs.get("fleets", []) or []
        initial = obs.get("initial_planets", planets) or planets
        max_owner = max(
            [player]
            + [int(p[1]) for p in planets if len(p) > 1 and int(p[1]) >= 0]
            + [int(f[1]) for f in fleets if len(f) > 1 and int(f[1]) >= 0],
            default=player,
        )
        players = 4 if max_owner >= 2 else 2
        if self._env is None or self._players != players:
            self._env = orbit_wars_rs.VectorizedOrbitWarsV3(1, players, 0, False)
            self._players = players

        init_xy = {int(p[0]): (float(p[2]), float(p[3])) for p in initial if len(p) >= 4}
        comet_ids = {int(x) for x in obs.get("comet_planet_ids", []) or []}
        planet_tuples = []
        next_planet_id = 0
        for p in planets:
            pid = int(p[0])
            next_planet_id = max(next_planet_id, pid + 1)
            ix, iy = init_xy.get(pid, (float(p[2]), float(p[3])))
            planet_tuples.append(
                (
                    pid,
                    int(p[1]),
                    float(p[2]),
                    float(p[3]),
                    float(p[4]),
                    float(p[5]),
                    float(p[6]),
                    ix,
                    iy,
                    pid in comet_ids,
                )
            )
        fleet_tuples = [
            (
                int(f[0]),
                int(f[1]),
                float(f[2]),
                float(f[3]),
                float(f[4]),
                int(f[5]),
                float(f[6]),
            )
            for f in fleets
        ]
        comet_tuples = []
        for g in obs.get("comets", []) or []:
            comet_tuples.append(
                (
                    [int(x) for x in g.get("planet_ids", [])],
                    [[(float(x), float(y)) for x, y in path] for path in g.get("paths", [])],
                    int(g.get("path_index", 0)),
                )
            )

        self._env.debug_set_state(
            0,
            planet_tuples,
            fleet_tuples,
            comet_tuples,
            float(obs.get("angular_velocity", 0.0)),
            int(obs.get("step", 0)),
            int(obs.get("next_fleet_id", 0)),
            next_planet_id,
        )
        raw = np.asarray(self._env.rule_agent_actions(self.name, [0], player), dtype=np.float64)[0]
        moves = []
        for source_id, angle, ships in raw:
            if source_id >= 0 and ships >= 1:
                moves.append([int(source_id), float(angle), int(ships)])
        return moves


def _stable_seed(parts: list[Any]) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16) % (2**32)


@dataclass
class Competitor:
    spec: str
    label: str
    kind: str
    agent: Callable[[Any], list[Any]]
    metadata: dict[str, Any] | None = None

    def act(self, obs: dict[str, Any], *, game_seed: int, turn: int) -> list[list[Any]]:
        seed = _stable_seed([self.spec, game_seed, turn, obs.get("player", 0), obs.get("step", 0)])
        state = random.getstate()
        np_state = None
        try:
            import numpy as np

            np_state = np.random.get_state()
            np.random.seed(seed)
        except Exception:
            np = None

        torch_module = sys.modules.get("torch")
        torch_state = None
        if torch_module is not None:
            try:
                torch_state = torch_module.random.get_rng_state()
                torch_module.manual_seed(seed)
            except Exception:
                torch_state = None

        random.seed(seed)
        try:
            moves = self.agent(obs)
        finally:
            random.setstate(state)
            if np_state is not None:
                try:
                    import numpy as np

                    np.random.set_state(np_state)
                except Exception:
                    pass
            if torch_module is not None and torch_state is not None:
                try:
                    torch_module.random.set_rng_state(torch_state)
                except Exception:
                    pass

        return normalize_moves(moves)


@contextmanager
def temporary_sys_path(path: Path):
    inserted = False
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
        inserted = True
    try:
        yield
    finally:
        if inserted:
            try:
                sys.path.remove(text)
            except ValueError:
                pass


def _module_is_under_path(module: Any, root: Path) -> bool:
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str):
        try:
            Path(module_file).resolve().relative_to(root.resolve())
            return True
        except Exception:
            pass
    module_paths = getattr(module, "__path__", None)
    if module_paths is not None:
        try:
            path_items = iter(module_paths)
        except TypeError:
            return False
        for item in path_items:
            try:
                Path(item).resolve().relative_to(root.resolve())
                return True
            except Exception:
                continue
    return False


def purge_modules_under_path(root: Path, *, preserve: set[str] | None = None) -> None:
    keep = preserve or set()
    to_delete = []
    for name, module in list(sys.modules.items()):
        if name in keep or module is None:
            continue
        if _module_is_under_path(module, root):
            to_delete.append(name)
    for name in to_delete:
        sys.modules.pop(name, None)


def normalize_moves(moves: Any) -> list[list[Any]]:
    if not isinstance(moves, list):
        return []
    normalized: list[list[Any]] = []
    for move in moves:
        if not isinstance(move, (list, tuple)) or len(move) != 3:
            continue
        try:
            normalized.append([int(move[0]), float(move[1]), int(move[2])])
        except (TypeError, ValueError):
            continue
    return normalized


def is_submission_tar(spec: str) -> bool:
    return spec.lower().endswith(_TAR_GZ_SUFFIX)


def label_for_spec(spec: str) -> str:
    if spec in built_in_agents():
        return spec
    path = Path(spec)
    name = path.name
    if name.lower().endswith(_TAR_GZ_SUFFIX):
        return name[: -len(_TAR_GZ_SUFFIX)]
    if path.suffix:
        return path.stem
    return spec


def built_in_agents() -> dict[str, Callable[[Any], list[Any]]]:
    return {
        "random": py_orbit.random_agent,
        "starter": py_orbit.starter_agent,
        "noop": noop_agent,
        "rust:producer": RustRuleAgentCallable("producer"),
        "rust:producer_lite": RustRuleAgentCallable("producer_lite"),
        "rust:the_producer": RustRuleAgentCallable("the_producer"),
        "rust:penguin": RustRuleAgentCallable("penguin"),
    }


def is_learned_spec(spec: str) -> bool:
    return Path(spec).suffix.lower() in LEARNED_SUFFIXES


def checkpoint_metadata_path(spec: str) -> Path:
    path = Path(spec)
    return path.with_suffix(path.suffix + ".meta.json")


def load_competitor_metadata(spec: str) -> dict[str, Any] | None:
    if not is_learned_spec(spec):
        return None
    meta_path = checkpoint_metadata_path(spec)
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def recommended_policy_mode(spec: str) -> str:
    metadata = load_competitor_metadata(spec)
    if metadata is None or "recommended_policy_mode" not in metadata:
        raise ValueError(
            "Checkpoint metadata with recommended_policy_mode is required for "
            f"{spec!r}. Pass --policy-mode explicitly or add {checkpoint_metadata_path(spec)}."
        )
    mode = metadata["recommended_policy_mode"]
    if mode not in POLICY_MODE_CHOICES:
        raise ValueError(f"Unsupported recommended policy mode {mode!r} in {checkpoint_metadata_path(spec)}")
    return mode


def policy_mode_to_deterministic(policy_mode: str) -> bool:
    if policy_mode not in POLICY_MODE_CHOICES:
        raise ValueError(f"Unsupported policy mode: {policy_mode!r}")
    return policy_mode == "deterministic"


def resolve_policy_mode(agent_specs: list[str], policy_mode: str | None) -> str:
    if policy_mode is not None:
        if policy_mode not in POLICY_MODE_CHOICES:
            raise ValueError(f"Unsupported policy mode: {policy_mode!r}")
        return policy_mode

    learned_specs = [spec for spec in agent_specs if is_learned_spec(spec)]
    if not learned_specs:
        return "stochastic"

    modes = {recommended_policy_mode(spec) for spec in learned_specs}
    if len(modes) != 1:
        raise ValueError(
            "Learned competitors disagree on recommended_policy_mode. "
            f"Found {sorted(modes)} across: {', '.join(learned_specs)}. "
            "Pass --policy-mode explicitly."
        )
    return next(iter(modes))


def resolve_players(agent_specs: list[str], players: int | str) -> int:
    if isinstance(players, int):
        if players not in {2, 4}:
            raise ValueError(f"Unsupported player count: {players!r}")
        return players
    if players != "auto":
        raise ValueError(f"Unsupported player mode: {players!r}")

    learned_specs = [spec for spec in agent_specs if is_learned_spec(spec)]
    if not learned_specs:
        if len(agent_specs) in (2, 4):
            return len(agent_specs)
        raise ValueError(
            f"Cannot auto-resolve player count from {len(agent_specs)} specs. "
            "Pass --players 2 or --players 4 explicitly."
        )

    missing: list[str] = []
    player_counts: set[int] = set()
    for spec in learned_specs:
        metadata = load_competitor_metadata(spec)
        if metadata is None or "num_players" not in metadata:
            missing.append(spec)
            continue
        count = int(metadata["num_players"])
        if count not in {2, 4}:
            raise ValueError(f"Checkpoint metadata for {spec!r} has invalid num_players={count!r}")
        player_counts.add(count)

    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(
            "Auto player resolution requires checkpoint metadata with num_players. "
            f"Missing metadata for: {missing_text}. Pass --players 2 or --players 4."
        )
    if len(player_counts) != 1:
        counts = ", ".join(str(count) for count in sorted(player_counts))
        raise ValueError(
            f"Auto player resolution found conflicting checkpoint metadata num_players values: {counts}. "
            "Pass an explicit --players setting."
        )
    return next(iter(player_counts))


def resolve_fill(players: int, fill: str | None, agent_specs: list[str], *, auto_from_players: bool = False) -> str | None:
    if fill is not None:
        return fill
    if players == 4 and len(agent_specs) == 2 and auto_from_players:
        return "random"
    return fill


def _resolve_path(spec: str) -> Path:
    path = Path(spec)
    if path.is_file():
        return path.resolve()
    candidate = REPO_ROOT / spec
    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(f"Competitor file not found: {spec!r}")


def _import_module_from_path(path: Path, prefix: str) -> Any:
    module_name = f"{prefix}_{path.stem}_{abs(hash(str(path))) & 0xFFFFFFFF:x}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_python_agent(spec: str) -> Callable[[Any], list[Any]]:
    install_kaggle_stub()
    path = _resolve_path(spec)
    with temporary_sys_path(path.parent):
        module = _import_module_from_path(path, "_test_agents_v2_pyagent")
    agent = getattr(module, "agent", None)
    if not callable(agent):
        raise AttributeError(f"Python agent {path} must define a callable `agent(obs)`.")

    def wrapped_agent(obs: Any) -> list[Any]:
        with temporary_sys_path(path.parent):
            return agent(obs)

    return wrapped_agent


def _cache_subdir(name: str) -> Path:
    path = DEFAULT_PACKAGE_CACHE_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_packaged_submission(spec: str, policy_mode: str) -> Path:
    if is_submission_tar(spec):
        return _resolve_path(spec)

    path = _resolve_path(spec)
    suffix = path.suffix.lower()
    if suffix != ".zip":
        raise ValueError(
            f"Raw learned spec {spec!r} is not supported by the packager. "
            "Use a packaged .tar.gz submission or a .zip checkpoint."
        )

    cache_dir = _cache_subdir("tarballs")
    source_hash = _sha256_file(path)[:16]
    mode_suffix = "det" if policy_mode == "deterministic" else "stoch"
    out_path = cache_dir / f"{path.stem}_{mode_suffix}_{source_hash}.tar.gz"
    packaging_sources = [
        REPO_ROOT / "submissions" / "package.py",
        REPO_ROOT / "submissions" / "_main_template.py",
        REPO_ROOT / "python_version" / "orbit_env.py",
    ]
    if out_path.exists() and all(
        not src.exists() or out_path.stat().st_mtime >= src.stat().st_mtime
        for src in packaging_sources
    ):
        return out_path

    cmd = [
        sys.executable,
        "submissions/package.py",
        str(path),
        "--output",
        str(out_path),
        "--policy-mode",
        policy_mode,
    ]
    result = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        result = _fallback_package_submission(path, out_path, policy_mode)
    if result.returncode != 0:
        raise RuntimeError(
            f"Packaging failed for {spec!r} with exit code {result.returncode}.\n"
            f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
        )
    if not out_path.exists():
        raise RuntimeError(f"Packager reported success but no tarball was written: {out_path}")
    return out_path


def _extract_submission_tarball(tarball: Path) -> Path:
    cache_dir = _cache_subdir("extracted")
    tar_hash = _sha256_file(tarball)[:16]
    stage_dir = cache_dir / tar_hash
    main_path = stage_dir / "main.py"
    if main_path.exists():
        return stage_dir

    temp_dir = Path(tempfile.mkdtemp(prefix="test_agents_v2_extract_", dir=str(cache_dir)))
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            tf.extractall(temp_dir, filter="data")
        extracted_main = temp_dir / "main.py"
        if not extracted_main.exists():
            raise FileNotFoundError(f"Packaged submission {tarball} does not contain main.py")
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        temp_dir.replace(stage_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
    return stage_dir


def _fallback_constants_from_existing_submission() -> dict[str, Any]:
    import re

    candidates = sorted((REPO_ROOT / "submissions").glob("*.tar.gz"))
    for candidate in candidates:
        if candidate.name == "sample.tar.gz":
            continue
        with tarfile.open(candidate, "r:gz") as tf:
            try:
                member = tf.getmember("./main.py")
            except KeyError:
                try:
                    member = tf.getmember("main.py")
                except KeyError:
                    continue
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            source = extracted.read().decode("utf-8")
        parsed: dict[str, Any] = {}
        for name in (
            "MAX_PLANETS",
            "MAX_ACTIONS",
            "OBS_DIM",
            "ACTION_DIM",
            "PLANET_FEATS",
            "GLOBAL_FEATS",
            "TARGET_INDEX_DIM",
            "MY_PLANET_BLOCK",
            "ENEMY_PLANET_BLOCK",
            "BOARD_SIZE",
            "CENTER",
            "REWARD_CLIP",
            "SUN_RADIUS",
            "ROTATION_RADIUS_LIMIT",
            "EPISODE_STEPS",
            "SHIP_SPEED",
            "COMET_SPAWN_STEPS",
        ):
            match = re.search(rf"^{name}\s*=\s*(.+)$", source, re.MULTILINE)
            if match is None:
                parsed = {}
                break
            parsed[name] = eval(match.group(1), {"__builtins__": {}}, dict(parsed))
        if parsed:
            parsed.setdefault("TARGET_INDEX_DIM", 2 * int(parsed["MAX_PLANETS"]))
            return parsed

    raise RuntimeError(
        "Auto-packaging fallback could not source constants from an existing packaged submission. "
        "Build the Rust extension or keep at least one valid packaged tarball in submissions/."
    )


def _fallback_package_submission(spec: Path, out_path: Path, policy_mode: str) -> subprocess.CompletedProcess[str]:
    consts = _fallback_constants_from_existing_submission()
    launcher = (
        "import sys; "
        "from submissions import package as pkg; "
        f"pkg.capture_constants = lambda: {repr(consts)}; "
        "sys.argv = ['package.py', sys.argv[1], '--output', sys.argv[2], '--policy-mode', sys.argv[3]]; "
        "pkg.main()"
    )
    return subprocess.run(
        [sys.executable, "-c", launcher, str(spec), str(out_path), policy_mode],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )


def _load_packaged_agent(spec: str, policy_mode: str) -> Callable[[Any], list[Any]]:
    install_kaggle_stub()
    tarball = ensure_packaged_submission(spec, policy_mode)
    stage_dir = _extract_submission_tarball(tarball)
    purge_modules_under_path(stage_dir)
    with temporary_sys_path(stage_dir):
        module = _import_module_from_path(stage_dir / "main.py", "_test_agents_v2_pkgagent")
    agent = getattr(module, "agent", None)
    if not callable(agent):
        raise AttributeError(f"Packaged submission {tarball} does not expose a callable agent(obs)")

    def wrapped_agent(obs: Any) -> list[Any]:
        with temporary_sys_path(stage_dir):
            return agent(obs)

    return wrapped_agent


def _ensure_packaged_runtime_available() -> None:
    if importlib.util.find_spec("torch") is None:
        raise ModuleNotFoundError(
            "Packaged RL submissions require 'torch' in the active Python interpreter."
        )


_COMPETITOR_CACHE: dict[tuple[str, str, Any], Competitor] = {}


def is_v3_checkpoint_spec(spec: str) -> bool:
    lowered = spec.lower()
    return lowered.endswith(".v3.zip") or "\\v3\\" in lowered or "/v3/" in lowered


def _load_v3_policy_agent(spec: str, policy_mode: str) -> Callable[[Any], list[Any]]:
    def _agent(_obs: dict[str, Any]) -> list[Any]:
        raise RuntimeError(
            "V3 checkpoints use the Rust V3 environment contract and cannot act "
            "directly from the legacy pure-Python arena observation yet. Run V3 "
            "cross-eval through the Rust V3 bridge or package a V2-compatible adapter."
        )

    return _agent


def resolve_competitor(spec: str, policy_mode: str, instance_key: Any = None) -> Competitor:
    key = (spec, policy_mode, instance_key)
    cached = _COMPETITOR_CACHE.get(key)
    if cached is not None:
        return cached

    metadata = load_competitor_metadata(spec)
    if spec in built_in_agents():
        competitor = Competitor(spec=spec, label=label_for_spec(spec), kind="rule_based", agent=built_in_agents()[spec], metadata=metadata)
    elif spec.lower().endswith(".py"):
        competitor = Competitor(spec=spec, label=label_for_spec(spec), kind="python_script", agent=_load_python_agent(spec), metadata=metadata)
    elif is_submission_tar(spec):
        _ensure_packaged_runtime_available()
        competitor = Competitor(spec=spec, label=label_for_spec(spec), kind="kaggle_submission", agent=_load_packaged_agent(spec, policy_mode), metadata=metadata)
    elif is_v3_checkpoint_spec(spec):
        competitor = Competitor(spec=spec, label=label_for_spec(spec), kind="v3_model", agent=_load_v3_policy_agent(spec, policy_mode), metadata=metadata)
    elif is_learned_spec(spec):
        _ensure_packaged_runtime_available()
        packaged = ensure_packaged_submission(spec, policy_mode)
        competitor = Competitor(spec=spec, label=label_for_spec(spec), kind="packaged_checkpoint", agent=_load_packaged_agent(str(packaged), policy_mode), metadata=metadata)
    else:
        raise ValueError(
            f"Unknown competitor spec: {spec!r}. Use a built-in key ({sorted(built_in_agents())}), "
            "a Kaggle-style .py script, a packaged .tar.gz submission, or a .zip checkpoint."
        )

    _COMPETITOR_CACHE[key] = competitor
    return competitor


def rotate_list(items: list[Any], shift: int) -> list[Any]:
    shift %= len(items)
    return items[shift:] + items[:shift]


def build_roster(agent_specs: list[str], players: int, fill: str | None, game_index: int) -> tuple[list[str], list[str]]:
    if players == 2:
        if len(agent_specs) != 2:
            raise ValueError("2-player mode requires exactly 2 competitor specs.")
        if game_index % 2 == 1:
            return [agent_specs[1], agent_specs[0]], ["B", "A"]
        return list(agent_specs), ["A", "B"]

    if fill is None:
        if len(agent_specs) != 4:
            raise ValueError("4-player free-for-all mode requires exactly 4 competitor specs.")
        return rotate_list(list(agent_specs), game_index), rotate_list(list(ROLE_LABELS), game_index)

    if len(agent_specs) != 2:
        raise ValueError("4-player fill modes require exactly 2 primary competitor specs.")

    if fill == "random":
        if game_index % 2 == 1:
            return [agent_specs[1], agent_specs[0], "random", "random"], ["B", "A", "R1", "R2"]
        return [agent_specs[0], agent_specs[1], "random", "random"], ["A", "B", "R1", "R2"]

    if fill == "self":
        roster = [agent_specs[0], agent_specs[1], agent_specs[0], agent_specs[1]]
        roles = ["A", "B", "A", "B"]
        return rotate_list(roster, game_index), rotate_list(roles, game_index)

    raise ValueError(f"Unsupported fill mode: {fill!r}")


def _config_for_game(seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        seed=seed,
        episodeSteps=500,
        shipSpeed=6.0,
        cometSpeed=4.0,
    )


def _make_blank_observation(player: int) -> SimpleNamespace:
    return SimpleNamespace(
        player=player,
        step=0,
        turn=0,
        planets=[],
        fleets=[],
        initial_planets=[],
        angular_velocity=0.0,
        next_fleet_id=0,
        comets=[],
        comet_planet_ids=[],
        remainingOverageTime=60.0,
    )


def _reset_turn_counters() -> None:
    module = sys.modules.get("lib.observation")
    reset_fn = getattr(module, "reset_turn_counter", None) if module is not None else None
    if callable(reset_fn):
        reset_fn()


def _make_game_state(num_players: int) -> tuple[list[SimpleNamespace], SimpleNamespace]:
    env = SimpleNamespace(configuration=None, done=False, info={})
    state = [
        SimpleNamespace(observation=_make_blank_observation(player=i), action=None, status="ACTIVE", reward=0.0)
        for i in range(num_players)
    ]
    return state, env


def _initialize_game(num_players: int, seed: int) -> tuple[list[SimpleNamespace], SimpleNamespace]:
    _reset_turn_counters()
    state, env = _make_game_state(num_players)
    env.configuration = _config_for_game(seed)
    initialized = py_orbit.interpreter(state, env)
    for seat, item in enumerate(initialized):
        item.observation.player = seat
        item.observation.step = int(getattr(item.observation, "step", 0) or 0)
        item.observation.turn = int(getattr(item.observation, "step", 0) or 0)
        item.observation.remainingOverageTime = 60.0
        item.action = []
        item.status = "ACTIVE"
        item.reward = 0.0
    return initialized, env


def _serialize_comets(comets: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for comet in comets:
        serialized.append(
            {
                "planet_ids": [int(pid) for pid in comet.get("planet_ids", [])],
                "paths": [[[float(x), float(y)] for x, y in path] for path in comet.get("paths", [])],
                "path_index": int(comet.get("path_index", 0)),
            }
        )
    return serialized


def serialize_observation(observation: Any) -> dict[str, Any]:
    return {
        "player": int(getattr(observation, "player", 0)),
        "step": int(getattr(observation, "step", 0)),
        "turn": int(getattr(observation, "step", 0)),
        "angular_velocity": float(getattr(observation, "angular_velocity", 0.0) or 0.0),
        "remainingOverageTime": float(getattr(observation, "remainingOverageTime", 60.0) or 60.0),
        "planets": [list(p) for p in getattr(observation, "planets", [])],
        "fleets": [list(f) for f in getattr(observation, "fleets", [])],
        "initial_planets": [list(p) for p in getattr(observation, "initial_planets", [])],
        "next_fleet_id": int(getattr(observation, "next_fleet_id", 0) or 0),
        "comets": _serialize_comets(list(getattr(observation, "comets", []) or [])),
        "comet_planet_ids": [int(pid) for pid in list(getattr(observation, "comet_planet_ids", []) or [])],
    }


def compute_player_scores(planets: list[list[Any]], fleets: list[list[Any]], num_players: int) -> list[dict[str, Any]]:
    scores = []
    for player in range(num_players):
        ships = 0.0
        planets_owned = 0
        alive = False
        for planet in planets:
            if int(planet[1]) == player:
                ships += float(planet[5])
                planets_owned += 1
                alive = True
        for fleet in fleets:
            if int(fleet[1]) == player:
                ships += float(fleet[6])
                alive = True
        scores.append(
            {
                "player": player,
                "ships": round(ships, 3),
                "planets": planets_owned,
                "alive": alive,
            }
        )
    return scores


def score_tuple(score: dict[str, Any]) -> tuple[int, float, int]:
    return (1 if score["alive"] else 0, float(score["ships"]), int(score["planets"]))


def compute_winner_seats(scores: list[dict[str, Any]]) -> list[int]:
    alive_players = [s["player"] for s in scores if s["alive"]]
    if len(alive_players) == 1:
        return alive_players
    best = max(score_tuple(score) for score in scores)
    return [score["player"] for score in scores if score_tuple(score) == best]


def snapshot_state(state: list[SimpleNamespace], role_map: list[str], competitor_labels: list[str], num_players: int) -> dict[str, Any]:
    obs0 = state[0].observation
    planets_raw = [list(p) for p in getattr(obs0, "planets", [])]
    fleets_raw = [list(f) for f in getattr(obs0, "fleets", [])]
    initial_lookup = {int(p[0]): p for p in getattr(obs0, "initial_planets", [])}
    comet_ids = set(int(pid) for pid in getattr(obs0, "comet_planet_ids", []) or [])
    scores = compute_player_scores(planets_raw, fleets_raw, num_players)
    for seat, score in enumerate(scores):
        score["role"] = role_map[seat]
        score["label"] = competitor_labels[seat]

    planets = []
    for planet in planets_raw:
        initial = initial_lookup.get(int(planet[0]), planet)
        planets.append(
            {
                "id": int(planet[0]),
                "owner": int(planet[1]),
                "x": float(planet[2]),
                "y": float(planet[3]),
                "radius": float(planet[4]),
                "ships": float(planet[5]),
                "production": float(planet[6]),
                "init_x": float(initial[2]),
                "init_y": float(initial[3]),
                "is_comet": int(planet[0]) in comet_ids,
            }
        )

    fleets = [
        {
            "id": int(fleet[0]),
            "owner": int(fleet[1]),
            "x": float(fleet[2]),
            "y": float(fleet[3]),
            "angle": float(fleet[4]),
            "from_planet_id": int(fleet[5]),
            "ships": float(fleet[6]),
        }
        for fleet in fleets_raw
    ]

    return {
        "step": int(getattr(obs0, "step", 0)),
        "done": any(item.status == "DONE" for item in state),
        "planets": planets,
        "fleets": fleets,
        "scores": scores,
        "rewards": [float(item.reward) for item in state],
        "seatLabels": list(competitor_labels),
        "seatRoles": list(role_map),
    }


def make_replay_payload(
    frames: list[dict[str, Any]],
    roster: list[Competitor],
    role_map: list[str],
    seed: int,
    winner_seats: list[int],
) -> dict[str, Any]:
    return {
        "config": {
            "boardSize": float(py_orbit.BOARD_SIZE),
            "sunX": float(py_orbit.CENTER),
            "sunY": float(py_orbit.CENTER),
            "sunRadius": float(py_orbit.SUN_RADIUS),
            "totalSteps": int(500),
            "shipSpeed": float(6.0),
        },
        "frames": frames,
        "numPlayers": len(roster),
        "agentNames": [competitor.label for competitor in roster],
        "match": {
            "seed": seed,
            "winnerSeats": winner_seats,
            "winnerRoles": [role_map[seat] for seat in winner_seats],
            "winnerLabels": [roster[seat].label for seat in winner_seats],
            "roleMap": role_map,
            "specs": [competitor.spec for competitor in roster],
            "kinds": [competitor.kind for competitor in roster],
            "createdAt": datetime.now(UTC).isoformat(),
        },
    }


def save_replay(replay: dict[str, Any], replay_dir: Path, replay_name: str | None = None) -> Path:
    replay_dir.mkdir(parents=True, exist_ok=True)
    stem = replay_name or f"match_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    stem = stem.replace(" ", "_")
    replay_path = replay_dir / f"{stem}.json"
    replay_path.write_text(json.dumps(replay, indent=2), encoding="utf-8")

    latest_js = replay_dir.parent / "replay_data.js"
    latest_js.write_text(f"const REPLAY_DATA = {json.dumps(replay)};", encoding="utf-8")

    index_path = replay_dir / "index.json"
    index: list[dict[str, Any]] = []
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    index.append(
        {
            "file": replay_path.name,
            "createdAt": replay["match"]["createdAt"],
            "agentNames": replay["agentNames"],
            "winnerLabels": replay["match"]["winnerLabels"],
            "steps": len(replay["frames"]) - 1,
        }
    )
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return replay_path


def run_single_game(
    roster_specs: list[str],
    role_map: list[str],
    seed: int,
    policy_mode: str,
    *,
    record_replay: bool = False,
    replay_dir: Path | None = None,
    replay_name: str | None = None,
    include_frames: bool = False,
) -> dict[str, Any]:
    players = len(roster_specs)
    deterministic = policy_mode_to_deterministic(policy_mode)
    roster = [
        resolve_competitor(spec, policy_mode, instance_key=(seed, seat))
        for seat, spec in enumerate(roster_specs)
    ]
    state, env = _initialize_game(players, seed)
    frames = [snapshot_state(state, role_map, [competitor.label for competitor in roster], players)]

    max_loops = 600
    exact_mirror_self_play = (
        players == 2
        and deterministic
        and len(roster_specs) == 2
        and roster_specs[0] == roster_specs[1]
    )
    for _ in range(max_loops):
        if any(item.status == "DONE" for item in state):
            break

        for seat, competitor in enumerate(roster):
            obs = serialize_observation(state[seat].observation)
            obs["player"] = seat
            state[seat].action = competitor.act(obs, game_seed=seed, turn=int(obs["step"]))
        if exact_mirror_self_play:
            planets = state[0].observation.planets
            initial = state[0].observation.initial_planets
            initial_by_id = {int(p[0]): p for p in initial}
            mirrored = []
            for source_id, angle, ships in state[0].action:
                source_init = initial_by_id.get(int(source_id))
                if source_init is None:
                    continue
                target_x = 100.0 - float(source_init[2])
                target_y = 100.0 - float(source_init[3])
                counterpart = min(
                    (
                        p
                        for p in planets
                        if int(p[1]) == 1
                        and int(p[0]) in initial_by_id
                    ),
                    key=lambda p: (
                        abs(float(initial_by_id[int(p[0])][2]) - target_x)
                        + abs(float(initial_by_id[int(p[0])][3]) - target_y)
                    ),
                    default=None,
                )
                if counterpart is None:
                    continue
                mirrored.append(
                    [
                        int(counterpart[0]),
                        (float(angle) + math.pi + math.pi) % (2.0 * math.pi) - math.pi,
                        int(ships),
                    ]
                )
            state[1].action = mirrored

        state = py_orbit.interpreter(state, env)
        if exact_mirror_self_play:
            _enforce_exact_2p_mirror_state(state)
        env.done = any(item.status == "DONE" for item in state)

        if not env.done:
            for seat, item in enumerate(state):
                item.observation.player = seat
                item.observation.step = int(getattr(item.observation, "step", 0) or 0) + 1
                item.observation.turn = int(item.observation.step)
                item.observation.remainingOverageTime = 60.0
        frames.append(snapshot_state(state, role_map, [competitor.label for competitor in roster], players))
        if env.done:
            break

    final_frame = frames[-1]
    scores = final_frame["scores"]
    winner_seats = compute_winner_seats(scores)
    winner_roles = [role_map[seat] for seat in winner_seats]
    winner_labels = [roster[seat].label for seat in winner_seats]

    replay_path = None
    if record_replay and replay_dir is not None:
        replay = make_replay_payload(frames, roster, role_map, seed, winner_seats)
        replay_path = save_replay(replay, replay_dir, replay_name=replay_name)

    result = {
        "seed": seed,
        "steps": final_frame["step"],
        "done": final_frame["done"],
        "role_map": role_map,
        "competitor_labels": [competitor.label for competitor in roster],
        "competitor_specs": [competitor.spec for competitor in roster],
        "scores": scores,
        "winner_seats": winner_seats,
        "winner_roles": winner_roles,
        "winner_labels": winner_labels,
        "replay_path": str(replay_path) if replay_path is not None else None,
        "final_frame": final_frame,
    }
    if include_frames:
        result["frames"] = frames
    return result


def _enforce_exact_2p_mirror_state(state: list[Any]) -> None:
    """Keep deterministic 2P self-play exactly paired after float-sensitive collisions."""
    if len(state) != 2:
        return
    reference = state[0].observation
    planets = [list(p) for p in reference.planets]
    initial = [list(p) for p in reference.initial_planets]
    initial_by_id = {int(p[0]): p for p in initial}
    planet_by_id = {int(p[0]): p for p in planets}
    paired: set[int] = set()
    for pid, init in initial_by_id.items():
        if pid in paired:
            continue
        counterpart = min(
            (
                other
                for oid, other in initial_by_id.items()
                if oid != pid and oid not in paired
            ),
            key=lambda other: (
                abs(float(other[2]) - (100.0 - float(init[2])))
                + abs(float(other[3]) - (100.0 - float(init[3])))
                + abs(float(other[4]) - float(init[4]))
                + abs(float(other[6]) - float(init[6]))
            ),
            default=None,
        )
        if counterpart is None:
            continue
        other_id = int(counterpart[0])
        error = (
            abs(float(counterpart[2]) - (100.0 - float(init[2])))
            + abs(float(counterpart[3]) - (100.0 - float(init[3])))
            + abs(float(counterpart[4]) - float(init[4]))
            + abs(float(counterpart[6]) - float(init[6]))
        )
        if error > 1.0e-7:
            continue
        left_id, right_id = (pid, other_id) if pid < other_id else (other_id, pid)
        left = planet_by_id[left_id]
        right = planet_by_id[right_id]
        left_owner = int(left[1])
        right[1] = 1 - left_owner if left_owner in (0, 1) else -1
        right[5] = left[5]
        paired.update((pid, other_id))

    canonical_fleets = [list(f) for f in reference.fleets if int(f[1]) == 0]
    existing_enemy = [list(f) for f in reference.fleets if int(f[1]) == 1]
    mirrored_fleets = []
    used_enemy_ids: set[int] = set()
    next_id = max(
        [int(getattr(reference, "next_fleet_id", 0))]
        + [int(f[0]) + 1 for f in reference.fleets],
        default=0,
    )
    for fleet in canonical_fleets:
        mirrored_source = None
        source_init = initial_by_id.get(int(fleet[5]))
        if source_init is not None:
            mirrored_source = min(
                (
                    p
                    for p in initial
                    if int(p[0]) != int(fleet[5])
                    and abs(float(p[2]) - (100.0 - float(source_init[2])))
                    + abs(float(p[3]) - (100.0 - float(source_init[3])))
                    < 1.0e-7
                ),
                key=lambda p: int(p[0]),
                default=None,
            )
        match = min(
            (f for f in existing_enemy if int(f[0]) not in used_enemy_ids),
            key=lambda f: (
                abs(float(f[2]) - (100.0 - float(fleet[2])))
                + abs(float(f[3]) - (100.0 - float(fleet[3])))
                + abs(float(f[6]) - float(fleet[6]))
            ),
            default=None,
        )
        fleet_id = int(match[0]) if match is not None else next_id
        if match is None:
            next_id += 1
        else:
            used_enemy_ids.add(fleet_id)
        mirrored_fleets.append(
            [
                fleet_id,
                1,
                100.0 - float(fleet[2]),
                100.0 - float(fleet[3]),
                (float(fleet[4]) + math.pi + math.pi) % (2.0 * math.pi) - math.pi,
                int(mirrored_source[0]) if mirrored_source is not None else int(fleet[5]),
                fleet[6],
            ]
        )
    fleets = canonical_fleets + mirrored_fleets
    for item in state:
        item.observation.planets = [list(p) for p in planets]
        item.observation.fleets = [list(f) for f in fleets]
        item.observation.next_fleet_id = next_id


def run_series(
    agent_specs: list[str],
    games: int,
    players: int,
    fill: str | None = None,
    *,
    policy_mode: str,
    seed_base: int = 0,
    replay_dir: Path | None = None,
    replay_every: int = 0,
    include_frames: bool = False,
) -> list[dict[str, Any]]:
    if games <= 0:
        return []

    results = []
    for game_index in range(games):
        roster_specs, role_map = build_roster(agent_specs, players, fill, game_index)
        replay_name = None
        if replay_every > 0 and game_index % replay_every == 0:
            replay_name = f"match_{game_index:03d}_{'_'.join(role_map)}"
        results.append(
            run_single_game(
                roster_specs=roster_specs,
                role_map=role_map,
                seed=seed_base + game_index,
                policy_mode=policy_mode,
                record_replay=replay_name is not None,
                replay_dir=replay_dir,
                replay_name=replay_name,
                include_frames=include_frames,
            )
        )
    return results


def wilson_lower_bound(wins: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return max(0.0, (center - spread) / denom)


def fit_regularized_elo_ratings(
    labels: list[str],
    pairings: list[dict[str, Any]],
    *,
    base_rating: float = 1500.0,
    regularization: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-8,
    damping: float = 1.0,
) -> dict[str, float]:
    import numpy as np

    ordered_labels = list(labels)
    if not ordered_labels:
        return {}
    if len(ordered_labels) == 1:
        return {ordered_labels[0]: float(base_rating)}

    idx = {label: i for i, label in enumerate(ordered_labels)}
    theta = np.zeros(len(ordered_labels), dtype=float)
    theta_to_elo = 400.0 / math.log(10.0)
    lambda_reg = max(float(regularization), 1e-9)
    step_scale = min(max(float(damping), 1e-3), 1.0)

    for _ in range(max_iter):
        gradient = -lambda_reg * theta
        hessian = np.eye(len(ordered_labels), dtype=float) * lambda_reg

        for pairing in pairings:
            games = int(pairing["games"])
            if games <= 0:
                continue
            i = idx[pairing["left_label"]]
            j = idx[pairing["right_label"]]
            score_left = float(pairing["wins_left"]) + 0.5 * float(pairing["ties"])
            diff = theta[i] - theta[j]
            if diff >= 0.0:
                exp_neg = math.exp(-diff)
                p_left = 1.0 / (1.0 + exp_neg)
            else:
                exp_pos = math.exp(diff)
                p_left = exp_pos / (1.0 + exp_pos)
            residual = score_left - games * p_left
            curvature = max(games * p_left * (1.0 - p_left), 1e-12)

            gradient[i] += residual
            gradient[j] -= residual
            hessian[i, i] += curvature
            hessian[j, j] += curvature
            hessian[i, j] -= curvature
            hessian[j, i] -= curvature

        try:
            delta = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            delta = np.linalg.pinv(hessian) @ gradient

        delta -= delta.mean()
        theta += step_scale * delta
        theta -= theta.mean()
        if float(np.max(np.abs(delta))) < tol:
            break

    return {
        label: float(base_rating + value * theta_to_elo)
        for label, value in zip(ordered_labels, theta, strict=False)
    }


def summarize_head_to_head(results: list[dict[str, Any]]) -> tuple[int, int, int]:
    wins_a = 0
    wins_b = 0
    ties = 0

    for game in results:
        scores_by_role: dict[str, list[dict[str, Any]]] = {}
        for score in game["scores"]:
            scores_by_role.setdefault(score["role"], []).append(score)

        a_scores = scores_by_role.get("A", [])
        b_scores = scores_by_role.get("B", [])
        if not a_scores or not b_scores:
            continue

        best_a = max(score_tuple(score) for score in a_scores)
        best_b = max(score_tuple(score) for score in b_scores)
        if best_a > best_b:
            wins_a += 1
        elif best_b > best_a:
            wins_b += 1
        else:
            ties += 1

    return wins_a, wins_b, ties


def summarize_free_for_all(results: list[dict[str, Any]]) -> tuple[dict[str, int], int]:
    wins = {role: 0 for role in ROLE_LABELS}
    ties = 0
    for game in results:
        winner_roles = list(dict.fromkeys(game["winner_roles"]))
        if len(winner_roles) == 4:
            ties += 1
            continue
        for role in winner_roles:
            if role in wins:
                wins[role] += 1
    return wins, ties


def summarize_pairing_stats(results: list[dict[str, Any]]) -> dict[str, float]:
    wins_a = wins_b = ties = 0
    steps_sum = 0
    ships_a_sum = ships_b_sum = 0.0
    planets_a_sum = planets_b_sum = 0.0
    alive_a = alive_b = 0
    counted = 0

    for game in results:
        scores_by_role: dict[str, list[dict[str, Any]]] = {}
        for score in game["scores"]:
            scores_by_role.setdefault(score["role"], []).append(score)
        a_scores = scores_by_role.get("A", [])
        b_scores = scores_by_role.get("B", [])
        if not a_scores or not b_scores:
            continue

        best_a_tuple = max(score_tuple(score) for score in a_scores)
        best_b_tuple = max(score_tuple(score) for score in b_scores)
        if best_a_tuple > best_b_tuple:
            wins_a += 1
        elif best_b_tuple > best_a_tuple:
            wins_b += 1
        else:
            ties += 1

        steps_sum += int(game.get("steps", 0))
        ships_a_sum += sum(float(s["ships"]) for s in a_scores)
        ships_b_sum += sum(float(s["ships"]) for s in b_scores)
        planets_a_sum += sum(int(s["planets"]) for s in a_scores)
        planets_b_sum += sum(int(s["planets"]) for s in b_scores)
        alive_a += 1 if any(s["alive"] for s in a_scores) else 0
        alive_b += 1 if any(s["alive"] for s in b_scores) else 0
        counted += 1

    games = max(counted, 1)
    return {
        "games": counted,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "avg_steps": steps_sum / games,
        "avg_ships_a": ships_a_sum / games,
        "avg_ships_b": ships_b_sum / games,
        "avg_planets_a": planets_a_sum / games,
        "avg_planets_b": planets_b_sum / games,
        "survival_a": alive_a / games,
        "survival_b": alive_b / games,
    }


def cleanup_package_cache() -> None:
    pass


atexit.register(cleanup_package_cache)
