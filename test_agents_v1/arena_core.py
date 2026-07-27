from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
import time
import warnings
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs

import math
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

orbit_wars_rs = ensure_orbit_wars_rs()
from orbit_env import (
    ACTION_CHANNELS,
    MAX_PLANETS,
    OBS_DIM,
    ONNXOpponent,
    RULE_BASED_OPPONENTS,
    SB3Opponent,
    action_legality_stats,
)

V2_DIMS = {"obs_dim": OBS_DIM, "max_planets": MAX_PLANETS, "action_channels": ACTION_CHANNELS}
V3_OBS_DIM = int(getattr(orbit_wars_rs, "V3_OBS_DIM", OBS_DIM))
V3_MAX_NORMAL_PLANETS = int(getattr(orbit_wars_rs, "V3_MAX_NORMAL_PLANETS", MAX_PLANETS))
V3_ACTION_CHANNELS = int(getattr(orbit_wars_rs, "V3_ACTION_CHANNELS", ACTION_CHANNELS))
V3_DIMS = {
    "obs_dim": V3_OBS_DIM,
    "max_planets": V3_MAX_NORMAL_PLANETS,
    "action_channels": V3_ACTION_CHANNELS,
}
V3_1_DIMS = {
    "obs_dim": V3_OBS_DIM,
    "max_planets": V3_MAX_NORMAL_PLANETS,
    "action_channels": 2,
}


DEFAULT_REPLAY_DIR = Path(__file__).resolve().parent / "replays"
ROLE_LABELS = ("A", "B", "C", "D")
FOUR_PLAYER_SEAT_CYCLES = (
    (0, 1, 2, 3),  # ABCD
    (1, 2, 3, 0),  # BCDA
    (2, 3, 0, 1),  # CDAB
    (3, 0, 1, 2),  # DABC
    (0, 1, 3, 2),  # ABDC
    (0, 3, 2, 1),  # ADCB
)
FOUR_PLAYER_GROUPED_OPPONENT_PERMUTATIONS = tuple(itertools.permutations((1, 2, 3)))
LEARNED_SUFFIXES = {".zip", ".pt", ".onnx"}
POLICY_MODE_CHOICES = ("stochastic", "deterministic")
SEAT_SCHEDULE_CHOICES = ("cycle", "grouped")
V32_SEARCH_PREFIX = "v32search:"
DEFAULT_WIN_VALUE_PATH = REPO_ROOT / "checkpoints_for_training" / "win_value_v32_bowwow_fresh_lr3e5_es.pt"
DEFAULT_ADVANCED_EVAL_WEIGHTS_PATH = REPO_ROOT / "archive" / "bowwow_fresh" / "advanced_eval_weights_es.json"


def _resolve_file_spec(spec: str) -> Path:
    path = Path(spec)
    if path.is_file():
        return path
    candidate = REPO_ROOT / spec
    if candidate.is_file():
        return candidate
    return path


def is_v32_search_spec(spec: str) -> bool:
    return str(spec).startswith(V32_SEARCH_PREFIX)


def _split_pair_value(raw_value: Any, *, name: str, allow_comma: bool = True) -> tuple[str, str]:
    text = str(raw_value).strip()
    if "|" in text:
        parts = text.split("|")
    elif ";" in text:
        parts = text.split(";")
    elif allow_comma and "," in text:
        parts = text.split(",")
    else:
        parts = [text]
    parts = [part.strip() for part in parts]
    if len(parts) == 1:
        return parts[0], parts[0]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValueError(f"v32search {name} accepts one value for both modes or two values: 2P then 4P")


def _pair_query_value(raw_value: Any, *, name: str, cast: Callable[[str], Any], allow_comma: bool = True) -> tuple[Any, Any]:
    left, right = _split_pair_value(raw_value, name=name, allow_comma=allow_comma)
    return cast(left), cast(right)


def _query_bool(raw_value: Any, *, default: bool = False) -> bool:
    if raw_value is None:
        return default
    return str(raw_value).strip().lower() in {"1", "true", "yes", "on"}


def _split_agent_csv(value: str) -> list[str]:
    return [name.strip() for name in str(value).split(",") if name.strip()]


def _pair_query_agent_lists(raw_value: Any, *, name: str) -> tuple[list[str], list[str]]:
    left, right = _split_pair_value(raw_value, name=name, allow_comma=False)
    return _split_agent_csv(left), _split_agent_csv(right)


def _join_agent_pair(agent_pair: tuple[list[str], list[str]]) -> tuple[str, str]:
    return ",".join(agent_pair[0]), ",".join(agent_pair[1])


def _tag_pair_value(values: tuple[Any, Any]) -> str:
    left, right = values
    if left == right:
        return f"{left:g}" if isinstance(left, float) else str(left)
    if isinstance(left, float) or isinstance(right, float):
        return f"{float(left):g}-{float(right):g}"
    return f"{left}-{right}"


def parse_v32_search_spec(spec: str) -> tuple[str, dict[str, Any]]:
    if not is_v32_search_spec(spec):
        raise ValueError(f"Not a V3.2 search spec: {spec!r}")
    body = spec[len(V32_SEARCH_PREFIX):]
    path_part, _, query = body.partition("?")
    if not path_part:
        raise ValueError("v32search spec requires a checkpoint path")
    raw = {key: values[-1] for key, values in parse_qs(query, keep_blank_values=False).items()}
    policy_paths = [
        name.strip()
        for name in str(
            raw.get("policies", raw.get("policy_paths", raw.get("rl_policies", raw.get("rl", ""))))
        ).split(",")
        if name.strip()
    ]
    rule_agent_pair = _pair_query_agent_lists(
        raw.get("rule", raw.get("candidate_rule", raw.get("rule_candidate", ""))),
        name="rule",
    )
    raw_k = raw.get("k", raw.get("num_candidates"))
    required_k_pair = (
        1 + len(policy_paths) + len(rule_agent_pair[0]),
        1 + len(policy_paths) + len(rule_agent_pair[1]),
    )
    if raw_k is None:
        k_pair = required_k_pair
    else:
        k_pair = _pair_query_value(raw_k, name="k", cast=int)
    horizon_pair = _pair_query_value(raw.get("h", raw.get("rollout_horizon", 50)), name="h", cast=int)
    weight_pair = _pair_query_value(raw.get("w", raw.get("immediate_weight", 0.35)), name="w", cast=float)
    opponent_pair = _pair_query_value(
        raw.get("opp", raw.get("opponent", "bleed_03h")),
        name="opp",
        cast=str,
    )
    rollout_agent_pair = _pair_query_agent_lists(
        raw.get("rollout_agents", raw.get("rollout_agent", "")),
        name="rollout_agents",
    )
    margin_pair = _pair_query_value(
        raw.get("margin", raw.get("selection_margin", 0.0)),
        name="margin",
        cast=float,
    )
    evaluator_pair = tuple(
        str(value).lower()
        for value in _pair_query_value(raw.get("eval", raw.get("evaluator", "policy")), name="eval", cast=str)
    )
    rule_pair_joined = _join_agent_pair(rule_agent_pair)
    rollout_pair_joined = _join_agent_pair(rollout_agent_pair)
    params = {
        "k": k_pair[0],
        "k_pair": k_pair,
        "h": horizon_pair[0],
        "h_pair": horizon_pair,
        "w": weight_pair[0],
        "w_pair": weight_pair,
        "opp": opponent_pair[0],
        "opp_pair": opponent_pair,
        "rollout_agents": rollout_pair_joined[0],
        "rollout_agents_pair": rollout_pair_joined,
        "rollout_agg": str(raw.get("rollout_agg", raw.get("rollout_aggregate", "min"))).lower(),
        "rollout_type": int(raw.get("rollout_type", 0)),
        "seed": int(raw.get("seed", 42)),
        "rule": rule_pair_joined[0],
        "rule_pair": rule_pair_joined,
        "policies": policy_paths,
        "margin": margin_pair[0],
        "margin_pair": margin_pair,
        "eval": evaluator_pair[0],
        "eval_pair": evaluator_pair,
        "value_path": str(raw.get("value_path", raw.get("win_value", DEFAULT_WIN_VALUE_PATH))),
        "heu_path": str(raw.get("heu_path", raw.get("heuristic", DEFAULT_ADVANCED_EVAL_WEIGHTS_PATH))),
        "dedup": _query_bool(raw.get("dedup", raw.get("dedup_candidates"))),
        "use_maximum": _query_bool(
            raw.get("use_maximum", raw.get("use_max", raw.get("max_after_first")))
        ),
    }
    if any(k <= 0 for k in params["k_pair"]):
        raise ValueError("v32search k must be > 0")
    if any(k < required for k, required in zip(params["k_pair"], required_k_pair, strict=True)):
        raise ValueError(
            f"v32search k is smaller than fixed RL/rule candidates; required 2P/4P = {required_k_pair}"
        )
    if any(h < 0 for h in params["h_pair"]):
        raise ValueError("v32search h must be >= 0")
    if any(evaluator not in {"policy", "nn", "heu"} for evaluator in params["eval_pair"]):
        raise ValueError("v32search eval must be one of: policy, nn, heu")
    if params["rollout_agg"] not in {"min", "mean", "median", "max"}:
        raise ValueError("v32search rollout_agg must be one of: min, mean, median, max")
    if max(len(rollout_agent_pair[0]), len(rollout_agent_pair[1])) > 3:
        raise ValueError("v32search rollout_agents supports at most 3 agents")
    if any(margin < 0.0 for margin in params["margin_pair"]):
        raise ValueError("v32search margin must be >= 0")
    params["w_pair"] = tuple(min(max(float(weight), 0.0), 1.0) for weight in params["w_pair"])
    params["w"] = params["w_pair"][0]
    return path_part, params


def unwrap_competitor_spec(spec: str) -> str:
    if is_v32_search_spec(spec):
        return parse_v32_search_spec(spec)[0]
    return spec


def detect_space_version(spec: str) -> str:
    spec = unwrap_competitor_spec(spec)
    return _detect_space_version_cached(str(spec))


@lru_cache(maxsize=512)
def _detect_space_version_cached(spec: str) -> str:
    metadata = load_competitor_metadata(spec)
    if metadata is not None and "space_version" in metadata:
        version = str(metadata["space_version"]).lower()
        if version in {"v2", "v3", "v3.1", "v3.2"}:
            return version
    # Bare BC state_dicts (train_bc_v31.py) carry no space_version but flag the
    # action space via v3_1/v3_2 booleans; honor those before falling back to
    # key-shape probing, which cannot tell v3 from v3.1.
    if metadata is not None:
        if metadata.get("v3_2"):
            return "v3.2"
        if metadata.get("v3_1"):
            return "v3.1"

    suffix = Path(spec).suffix.lower()
    if suffix == ".zip":
        probed = _detect_sb3_zip_space_version(spec)
        if probed is not None:
            return probed
    if suffix == ".pt":
        probed = _detect_torch_state_space_version(spec)
        if probed is not None:
            return probed
    return "v2"


def _detect_sb3_zip_space_version(spec: str) -> str | None:
    path = _resolve_file_spec(spec)
    if not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            data = json.loads(archive.read("data").decode("utf-8"))
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None

    blob = json.dumps(data.get("policy_class", ""), sort_keys=True)
    policy_kwargs = json.dumps(data.get("policy_kwargs", ""), sort_keys=True)
    if "orbit_env_v3" in blob or "OrbitWarsTransformerPolicyV3" in blob:
        return "v3"
    if "orbit_env_v3" in policy_kwargs or "OrbitWarsTransformerPolicyV3" in policy_kwargs:
        return "v3"
    if "orbit_env" in blob or "OrbitWarsTransformerPolicy" in blob:
        return "v2"
    return None


def _detect_torch_state_space_version(spec: str) -> str | None:
    path = _resolve_file_spec(spec)
    if not path.is_file():
        return None
    try:
        import torch

        state = torch.load(path, map_location="cpu")
    except Exception:
        return None

    if isinstance(state, dict):
        if "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        keys = {str(key) for key in state.keys()}
        if any("expansion" in key or "boardspec" in key for key in keys):
            return "v3"
        if any("features_extractor.expansion_proj" in key for key in keys):
            return "v3"
    return None


@dataclass
class Competitor:
    spec: str
    label: str
    kind: str
    actor: Any
    metadata: dict[str, Any] | None = None
    needs_structured_state: bool = False
    space_version: str = "v2"

    @property
    def _dims(self) -> dict[str, int]:
        return V3_DIMS if self.space_version in ("v3", "v3.1", "v3.2") else V2_DIMS

    def act(self, obs_batch: np.ndarray) -> np.ndarray:
        d = self._dims
        obs_batch = np.asarray(obs_batch, dtype=np.float32).reshape(-1, d["obs_dim"])
        if (
            self.space_version in ("v3", "v3.1", "v3.2")
            and self.metadata is not None
            and self.metadata.get("obs_mode") == "v2_core_only"
        ):
            from orbit_env_v3 import zero_v3_non_core_obs_np

            obs_batch = zero_v3_non_core_obs_np(obs_batch)
        batched = self.actor(obs_batch[:, None, :])
        return np.asarray(batched[:, 0], dtype=np.float32).reshape(
            -1, d["max_planets"], d["action_channels"]
        )

    def act_structured(self, env: Any, env_indices: list[int], seat: int, num_players: int | None = None) -> np.ndarray:
        d = self._dims
        return np.asarray(
            self.actor(env, env_indices, seat, num_players), dtype=np.float32
        ).reshape(-1, d["max_planets"], d["action_channels"])


@dataclass
class ActionGroup:
    spec: str
    competitor: Competitor
    env_indices: np.ndarray
    seats: np.ndarray
    needs_structured_state: bool


class V31PolicyEnsembleRunner:
    def __init__(self, groups: list[ActionGroup]):
        self.groups = groups
        self.labels = [group.competitor.label for group in groups]
        self._ready = False
        self._disabled_reason: str | None = None

    @staticmethod
    def is_candidate(group: ActionGroup) -> bool:
        actor = group.competitor.actor
        return (
            not group.needs_structured_state
            and group.competitor.space_version == "v3.1"
            and bool(getattr(actor, "deterministic", False))
            and hasattr(actor, "_lazy_load")
        )

    def _lazy_init(self) -> bool:
        if self._ready:
            return True
        if self._disabled_reason is not None:
            return False
        try:
            import torch
            from torch.func import functional_call, stack_module_state, vmap
            from orbit_env_v3 import (
                V3_1_ACTION_LOGITS_PER_PLANET,
                V3_MAX_NORMAL_PLANETS,
                _maybe_autocast,
                apply_action_masks_torch_v3_1,
                v3_1_actions_to_v3,
            )

            policies = []
            for group in self.groups:
                actor = group.competitor.actor
                actor._lazy_load()
                policies.append(actor._model.policy)
            first_type = type(policies[0])
            if any(type(policy) is not first_type for policy in policies):
                self._disabled_reason = "mixed V3.1 policy classes"
                return False
            params, buffers = stack_module_state(policies)
            base = policies[0]

            def substate(state: dict[str, Any], prefix: str) -> dict[str, Any]:
                n = len(prefix) + 1
                return {key[n:]: value for key, value in state.items() if key.startswith(prefix + ".")}

            feature_params = substate(params, "features_extractor")
            feature_buffers = substate(buffers, "features_extractor")
            action_params = substate(params, "action_net")
            action_buffers = substate(buffers, "action_net")

            def forward_one(fp, fb, ap, ab, obs_one):
                with _maybe_autocast(base.device):
                    features = functional_call(base.features_extractor, (fp, fb), (obs_one,))
                    latent_pi = base.mlp_extractor.forward_actor(features)
                    logits = functional_call(base.action_net, (ap, ab), (latent_pi,)).float()
                    logits = apply_action_masks_torch_v3_1(logits, obs_one)
                shaped = logits.reshape(
                    obs_one.shape[0],
                    V3_MAX_NORMAL_PLANETS,
                    V3_1_ACTION_LOGITS_PER_PLANET,
                )
                launch = shaped[:, :, :2].argmax(dim=-1)
                target = shaped[:, :, 2:].argmax(dim=-1)
                return torch.stack([launch, target], dim=-1).reshape(obs_one.shape[0], -1).float()

            self._torch = torch
            if hasattr(torch.backends, "mha") and hasattr(torch.backends.mha, "set_fastpath_enabled"):
                torch.backends.mha.set_fastpath_enabled(False)
            self._vmap_forward = vmap(forward_one)
            self._v3_1_actions_to_v3 = v3_1_actions_to_v3
            self._feature_params = feature_params
            self._feature_buffers = feature_buffers
            self._action_params = action_params
            self._action_buffers = action_buffers
            self._device = str(next(base.parameters()).device)
            self._ready = True
            return True
        except Exception as exc:
            self._disabled_reason = f"{type(exc).__name__}: {exc}"
            return False

    def act(self, obs_batches: list[np.ndarray]) -> list[np.ndarray] | None:
        if len(obs_batches) != len(self.groups) or len(obs_batches) < 2:
            return None
        if not self._lazy_init():
            return None
        lengths = [int(batch.shape[0]) for batch in obs_batches]
        if not lengths or max(lengths) == 0:
            return [np.zeros((0, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32) for _ in obs_batches]
        max_len = max(lengths)
        width = int(obs_batches[0].shape[1])
        padded = np.zeros((len(obs_batches), max_len, width), dtype=np.float32)
        for i, batch in enumerate(obs_batches):
            padded[i, : lengths[i]] = np.asarray(batch, dtype=np.float32)
        torch = self._torch
        with torch.inference_mode():
            obs_t = torch.from_numpy(padded)
            if self._device != "cpu":
                obs_t = obs_t.to(self._device, non_blocking=True)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*performance drop.*aten::_transformer_encoder_layer_fwd.*",
                    category=UserWarning,
                )
                raw = self._vmap_forward(
                    self._feature_params,
                    self._feature_buffers,
                    self._action_params,
                    self._action_buffers,
                    obs_t,
                )
        raw_np = raw.detach().cpu().numpy().reshape(
            len(obs_batches), max_len, V3_MAX_NORMAL_PLANETS, 2
        ).astype(np.float32)
        actions_out = [
            self._v3_1_actions_to_v3(raw_np[i, : lengths[i]])
            for i in range(len(obs_batches))
        ]
        if os.environ.get("OW_V31_ENSEMBLE_PARITY"):
            for group, obs_batch, ens_actions in zip(self.groups, obs_batches, actions_out, strict=False):
                seq_actions = group.competitor.actor(obs_batch[:, None, :])[:, 0]
                if not np.array_equal(seq_actions, ens_actions):
                    raise RuntimeError(
                        f"V3.1 ensemble parity mismatch for {group.competitor.label}: "
                        f"max_abs={float(np.max(np.abs(seq_actions - ens_actions)))}"
                    )
        return actions_out


def label_for_spec(spec: str) -> str:
    if is_v32_search_spec(spec):
        path, params = parse_v32_search_spec(spec)
        rule_tag = _tag_pair_value(params["rule_pair"])
        rule_suffix = f"_rule-{rule_tag}" if rule_tag else ""
        policy_suffix = ""
        if params.get("policies"):
            policy_suffix = "_pol-" + ",".join(Path(p).stem for p in params["policies"])
        rollout_tag = _tag_pair_value(params["rollout_agents_pair"])
        rollout_suffix = f"_roll-{rollout_tag}" if rollout_tag else ""
        agg_suffix = f"_agg-{params['rollout_agg']}" if params.get("rollout_agg") != "min" else ""
        margin_suffix = (
            f"_margin-{_tag_pair_value(params['margin_pair'])}"
            if any(margin > 0.0 for margin in params["margin_pair"])
            else ""
        )
        dedup_suffix = "_dedup" if params.get("dedup") else ""
        maximum_suffix = "_maxafterfirst" if params.get("use_maximum") else ""
        eval_tag = _tag_pair_value(params["eval_pair"])
        horizon_tag = _tag_pair_value(params["h_pair"])
        k_tag = _tag_pair_value(params["k_pair"])
        return (
            f"{Path(path).stem}_v32search_{eval_tag}_k{k_tag}_h{horizon_tag}"
            f"{policy_suffix}{rule_suffix}{rollout_suffix}{agg_suffix}{margin_suffix}{dedup_suffix}{maximum_suffix}"
        )
    if spec.startswith("rust_rule:"):
        return spec.split(":", 1)[1]
    if spec in RULE_BASED_OPPONENTS:
        return spec
    path = Path(spec)
    if path.suffix:
        return path.stem
    return spec


def is_learned_spec(spec: str) -> bool:
    if is_v32_search_spec(spec):
        return True
    return Path(spec).suffix.lower() in LEARNED_SUFFIXES


def checkpoint_metadata_path(spec: str) -> Path:
    spec = unwrap_competitor_spec(spec)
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
        # No checkpoint metadata to consult — infer player count from how many
        # specs the user supplied. 2 specs ⇒ duel, 4 specs ⇒ free-for-all.
        # Anything else is ambiguous and must be made explicit via --players.
        if len(agent_specs) in (2, 4):
            return len(agent_specs)
        raise ValueError(
            f"Cannot auto-resolve player count from {len(agent_specs)} rule-based "
            "specs. Pass --players 2 or --players 4 explicitly."
        )

    missing: list[str] = []
    player_counts: set[int] = set()
    flexible_count = 0
    for spec in learned_specs:
        metadata = load_competitor_metadata(spec)
        if metadata is None or "num_players" not in metadata:
            missing.append(spec)
            continue
        raw_count = metadata["num_players"]
        if isinstance(raw_count, str) and raw_count.strip().lower() == "both":
            flexible_count += 1
            continue
        try:
            count = int(raw_count)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Checkpoint metadata for {spec!r} has invalid num_players={raw_count!r}"
            ) from exc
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
        if not player_counts and flexible_count:
            if len(agent_specs) in (2, 4):
                return len(agent_specs)
            raise ValueError(
                "Checkpoints support both 2-player and 4-player modes, but the "
                f"{len(agent_specs)} supplied specs are ambiguous. Pass --players 2 or --players 4."
            )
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


def resolve_device(device: str) -> str:
    name = str(device).strip().lower()
    if name not in {"auto", "detect"}:
        return str(device)
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_python_agent(spec: str) -> tuple[Any, str, bool]:
    """Load a Python rule-based agent from a .py file.

    Returns ``(actor, kind, needs_structured_state)``.

    Priority of recognized entry points:
      1. ``act`` / ``opponent`` / ``OPPONENT`` — flat-tensor protocol:
         actor(obs[B, num_opps, OBS_DIM]) -> actions[B, num_opps,
         MAX_PLANETS, ACTION_CHANNELS]. Same contract as built-in
         RULE_BASED_OPPONENTS.
      2. ``agent`` (Kaggle convention) — single-obs structured protocol:
         agent(obs) -> [[source_id, angle, ships], ...]. Auto-wrapped
         through ``kaggle_script_adapter`` so the script runs unchanged.

    Whenever a .py agent is loaded, the ``kaggle_environments`` stub is
    installed in ``sys.modules`` first (idempotent) so Kaggle-style libs
    can ``from kaggle_environments... import Planet, Fleet`` without the
    real package.
    """
    try:
        from test_agents_v1.kaggle_script_adapter import install_kaggle_stub, wrap_kaggle_agent
    except ModuleNotFoundError:
        from kaggle_script_adapter import install_kaggle_stub, wrap_kaggle_agent

    install_kaggle_stub()

    path = Path(spec)
    if not path.is_file():
        # Allow paths relative to the repo root (the usual cwd for these tools).
        candidate = REPO_ROOT / spec
        if candidate.is_file():
            path = candidate
        else:
            raise FileNotFoundError(f"Python agent file not found: {spec!r}")
    path = path.resolve()

    module_name = f"_arena_pyagent_{path.stem}_{abs(hash(str(path))) & 0xFFFFFFFF:x}"
    loader_spec = importlib.util.spec_from_file_location(module_name, path)
    if loader_spec is None or loader_spec.loader is None:
        raise ImportError(f"Could not load Python agent from {path}")
    module = importlib.util.module_from_spec(loader_spec)
    sys.modules[module_name] = module
    loader_spec.loader.exec_module(module)

    for attr in ("act", "opponent", "OPPONENT"):
        actor = getattr(module, attr, None)
        if callable(actor):
            return actor, "python_script", False

    inner = getattr(module, "agent", None)
    if callable(inner):
        return wrap_kaggle_agent(inner, script_path=str(path)), "kaggle_script", True

    raise AttributeError(
        f"Python agent {path} must define a callable `act`, `opponent`, "
        "`OPPONENT`, or `agent` (Kaggle-style)."
    )


class _RustRuleActor:
    """Actor that emits zero actions; actual moves are handled by the Rust env."""
    def __init__(self, name: str):
        self.name = name
        self.rust_rule_name = name

    def __call__(self, obs_batch: np.ndarray) -> np.ndarray:
        n = obs_batch.shape[0]
        return np.zeros((n, 1, V3_DIMS["max_planets"] * V3_DIMS["action_channels"]), dtype=np.float32)


class V32SearchActor:
    """Structured-state actor that applies V3.2 single-ply Rust search."""

    def __init__(
        self,
        model_path: str,
        *,
        policy_paths: Sequence[str] | None = None,
        num_candidates: int = 5,
        num_candidate_pair: tuple[int, int] | None = None,
        rollout_horizon: int = 50,
        rollout_horizons: tuple[int, int] | None = None,
        immediate_weight: float = 0.35,
        immediate_weights: tuple[float, float] | None = None,
        opponent_agent: str = "bleed_03h",
        opponent_agents: tuple[str, str] | None = None,
        rollout_type: int = 0,
        seed: int = 42,
        candidate_rule_agent: str = "",
        candidate_rule_agents: tuple[str, str] | None = None,
        rollout_agents: str = "",
        rollout_agent_pairs: tuple[str, str] | None = None,
        rollout_aggregate: str = "min",
        selection_margin: float = 0.0,
        selection_margins: tuple[float, float] | None = None,
        evaluator: str = "policy",
        evaluators: tuple[str, str] | None = None,
        value_path: str | None = None,
        heuristic_path: str | None = None,
        dedup_candidates: bool = False,
        use_maximum: bool = False,
        deterministic: bool = True,
        device: str = "cpu",
        metadata: dict[str, Any] | None = None,
    ):
        self.model_path = model_path
        self.policy_paths = [str(path) for path in (policy_paths or [])]
        self.num_candidate_pair = tuple(int(v) for v in (num_candidate_pair or (num_candidates, num_candidates)))
        self.num_candidates = int(self.num_candidate_pair[0])
        self.rollout_horizons = tuple(int(v) for v in (rollout_horizons or (rollout_horizon, rollout_horizon)))
        self.rollout_horizon = int(self.rollout_horizons[0])
        self.immediate_weights = tuple(float(v) for v in (immediate_weights or (immediate_weight, immediate_weight)))
        self.immediate_weight = float(self.immediate_weights[0])
        self.opponent_agents = tuple(str(v) for v in (opponent_agents or (opponent_agent, opponent_agent)))
        self.opponent_agent = str(self.opponent_agents[0])
        self.rollout_type = int(rollout_type)
        self.seed = int(seed)
        self.candidate_rule_agents = tuple(str(v) for v in (candidate_rule_agents or (candidate_rule_agent, candidate_rule_agent)))
        self.candidate_rule_agent = str(self.candidate_rule_agents[0])
        self.rollout_agent_pairs = tuple(str(v) for v in (rollout_agent_pairs or (rollout_agents, rollout_agents)))
        self.rollout_agents = str(self.rollout_agent_pairs[0])
        self.rollout_aggregate = str(rollout_aggregate or "min").lower()
        self.selection_margins = tuple(float(v) for v in (selection_margins or (selection_margin, selection_margin)))
        self.selection_margin = float(self.selection_margins[0])
        self.dedup_candidates = bool(dedup_candidates)
        self.use_maximum = bool(use_maximum)
        self.evaluators = tuple(str(v).lower() for v in (evaluators or (evaluator, evaluator)))
        self.evaluator = str(self.evaluators[0])
        self.value_path = str(value_path or DEFAULT_WIN_VALUE_PATH)
        self.heuristic_path = str(heuristic_path or DEFAULT_ADVANCED_EVAL_WEIGHTS_PATH)
        self.deterministic = bool(deterministic)
        self.device = device
        self.metadata = metadata or {}
        self._opponent = None
        self._opponents = []
        self._policy = None
        self._policies: list[Any] = []
        self._policy_metadata: list[dict[str, Any]] = []
        self._torch = None

    def _search_config(self, num_agents: int | None) -> dict[str, Any]:
        idx = 1 if int(num_agents or 2) == 4 else 0
        return {
            "num_candidates": self.num_candidate_pair[idx],
            "rollout_horizon": self.rollout_horizons[idx],
            "immediate_weight": self.immediate_weights[idx],
            "opponent_agent": self.opponent_agents[idx],
            "candidate_rule_agent": self.candidate_rule_agents[idx],
            "rollout_agents": self.rollout_agent_pairs[idx],
            "selection_margin": self.selection_margins[idx],
            "use_maximum": self.use_maximum,
            "evaluator": self.evaluators[idx],
        }

    def _lazy_load(self) -> None:
        if self._policies:
            return
        from orbit_env_v3 import SB3OpponentV3_1, SB3OpponentV3_2

        import torch

        self._torch = torch
        paths = [self.model_path, *self.policy_paths]
        metadata_by_path = [self.metadata]
        metadata_by_path.extend(load_competitor_metadata(path) or {} for path in self.policy_paths)
        for path, metadata in zip(paths, metadata_by_path, strict=True):
            version = str(metadata.get("space_version", "")).lower()
            opponent_cls = SB3OpponentV3_1 if version == "v3.1" else SB3OpponentV3_2
            opponent = opponent_cls(
                path,
                device=self.device,
                deterministic=self.deterministic,
            )
            opponent._lazy_load()
            policy = opponent._model.policy
            policy.eval()
            self._opponents.append(opponent)
            self._policies.append(policy)
            self._policy_metadata.append(metadata)
        self._opponent = self._opponents[0]
        self._policy = self._policies[0]

    @staticmethod
    def _terminal_reward_to_prob(reward: float) -> float:
        if float(reward) > 0.0:
            return 1.0
        if float(reward) < 0.0:
            return 0.0
        return 0.5

    @staticmethod
    def _select_sequentially(scores: np.ndarray, margin: float) -> int:
        values = np.asarray(scores, dtype=np.float32).reshape(-1)
        if values.size == 0:
            raise ValueError("Cannot select from an empty candidate score list")
        best_idx = 0
        best_score = float(values[0])
        for idx in range(1, values.size):
            score = float(values[idx])
            improvement = score - best_score
            if improvement > 0.0 and improvement >= margin:
                best_idx = idx
                best_score = score
        return best_idx

    @staticmethod
    def _select_max_after_first(scores: np.ndarray, margin: float) -> int:
        values = np.asarray(scores, dtype=np.float32).reshape(-1)
        if values.size == 0:
            raise ValueError("Cannot select from an empty candidate score list")
        if values.size == 1:
            return 0
        baseline = float(values[0])
        best_later_offset = int(np.argmax(values[1:]))
        best_later_idx = best_later_offset + 1
        improvement = float(values[best_later_idx]) - baseline
        if improvement > 0.0 and improvement >= margin:
            return best_later_idx
        return 0

    @classmethod
    def _select_candidate(cls, scores: np.ndarray, margin: float, *, use_maximum: bool = False) -> int:
        if use_maximum:
            return cls._select_max_after_first(scores, margin)
        return cls._select_sequentially(scores, margin)

    @staticmethod
    def _aggregate_rollout_scores(scores: np.ndarray, aggregate: str) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float32)
        if values.ndim == 1:
            return values
        if aggregate in {"mean", "avg", "average"}:
            return values.mean(axis=1)
        if aggregate == "median":
            return np.median(values, axis=1).astype(np.float32)
        if aggregate in {"max", "maximum"}:
            return values.max(axis=1)
        return values.min(axis=1)

    def _policy_logits_as_v3(
        self,
        obs_batch: np.ndarray,
        *,
        policy: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> np.ndarray:
        from orbit_env_v3 import (
            MASK_FILL_VALUE,
            V3_1_ACTION_LOGITS_PER_PLANET,
            V3_ACTION_LOGITS_PER_PLANET,
            V3_MAX_NORMAL_PLANETS,
            V3_SHIP_BUCKETS,
            V3_TARGET_INDEX_DIM,
            apply_action_masks_torch_v3,
            apply_action_masks_torch_v3_1,
            zero_v3_non_core_obs_np,
        )

        obs_np = np.asarray(obs_batch, dtype=np.float32)
        metadata = metadata if metadata is not None else self.metadata
        version = str(metadata.get("space_version", "")).lower()
        if metadata.get("obs_mode") == "v2_core_only":
            obs_np = zero_v3_non_core_obs_np(obs_np)
        torch = self._torch
        policy = policy if policy is not None else self._policy
        with torch.inference_mode():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=policy.device)
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            logits = policy.action_net(latent_pi).float()
            if version == "v3.1":
                logits = apply_action_masks_torch_v3_1(logits, obs_t)
            else:
                logits = apply_action_masks_torch_v3(logits, obs_t)
                return logits.reshape(
                    -1,
                    V3_MAX_NORMAL_PLANETS,
                    V3_ACTION_LOGITS_PER_PLANET,
                ).detach().cpu().numpy().astype(np.float32, copy=False)
            v31 = logits.reshape(-1, V3_MAX_NORMAL_PLANETS, V3_1_ACTION_LOGITS_PER_PLANET)
            out = torch.full(
                (v31.shape[0], V3_MAX_NORMAL_PLANETS, V3_ACTION_LOGITS_PER_PLANET),
                MASK_FILL_VALUE,
                dtype=v31.dtype,
                device=v31.device,
            )
            out[:, :, 0] = v31[:, :, 0]
            out[:, :, 2] = v31[:, :, 1]
            out[:, :, 3:3 + V3_TARGET_INDEX_DIM] = v31[:, :, 2:2 + V3_TARGET_INDEX_DIM]
            out[:, :, 3 + V3_TARGET_INDEX_DIM + V3_SHIP_BUCKETS - 1] = 0.0
        return out.detach().cpu().numpy().astype(np.float32, copy=False)

    def _all_policy_logits_as_v3(self, obs_batch: np.ndarray) -> list[np.ndarray]:
        return [
            self._policy_logits_as_v3(obs_batch, policy=policy, metadata=metadata)
            for policy, metadata in zip(self._policies, self._policy_metadata, strict=True)
        ]

    @staticmethod
    def _greedy_actions_from_v3_logits(logits_batch: np.ndarray, target_masks: np.ndarray) -> np.ndarray:
        from orbit_env_v3 import (
            MASK_FILL_VALUE,
            V3_ACTION_CHANNELS,
            V3_ACTION_LOGITS_PER_PLANET,
            V3_LAUNCH_CHOICES,
            V3_MAX_NORMAL_PLANETS,
            V3_SHIP_BUCKETS,
            V3_TARGET_INDEX_DIM,
        )

        logits = np.asarray(logits_batch, dtype=np.float32).reshape(
            -1,
            V3_MAX_NORMAL_PLANETS,
            V3_ACTION_LOGITS_PER_PLANET,
        )
        masks = np.asarray(target_masks, dtype=np.float32).reshape(
            logits.shape[0],
            V3_MAX_NORMAL_PLANETS,
            V3_TARGET_INDEX_DIM,
        )
        actions = np.zeros((logits.shape[0], V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)
        actions[:, :, 0] = np.argmax(logits[:, :, :V3_LAUNCH_CHOICES], axis=-1).astype(np.float32)

        target_logits = logits[:, :, V3_LAUNCH_CHOICES:V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM].copy()
        target_logits[masks < 0.0] = MASK_FILL_VALUE
        actions[:, :, 1] = np.argmax(target_logits, axis=-1).astype(np.float32)

        bucket_start = V3_LAUNCH_CHOICES + V3_TARGET_INDEX_DIM
        bucket_end = bucket_start + V3_SHIP_BUCKETS
        actions[:, :, 2] = np.argmax(logits[:, :, bucket_start:bucket_end], axis=-1).astype(np.float32)
        return actions

    def _initial_policy_candidates(self, logits_batches: list[np.ndarray], target_masks: np.ndarray) -> np.ndarray:
        actions = [
            self._greedy_actions_from_v3_logits(logits_batch, target_masks)
            for logits_batch in logits_batches
        ]
        if not actions:
            return np.zeros((len(target_masks), 0, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)
        return np.stack(actions, axis=1).astype(np.float32, copy=False)

    def _score_value_batch(self, value_batch: np.ndarray, evaluator: str) -> np.ndarray:
        if evaluator == "policy":
            if not hasattr(self._policy, "predict_win_proba"):
                raise RuntimeError(
                    "v32search eval=policy requires a checkpoint policy with predict_win_proba; "
                    "use eval=nn with a trained win-value checkpoint for V3.1 policies."
                )
            torch = self._torch
            with torch.inference_mode():
                obs_t = torch.as_tensor(value_batch, dtype=torch.float32, device=self._policy.device)
                return self._policy.predict_win_proba(obs_t).detach().cpu().numpy().reshape(-1)

        if evaluator == "nn":
            policy = _load_watch_win_value_policy(self.value_path)
            torch = self._torch
            with torch.inference_mode():
                obs_t = torch.as_tensor(value_batch, dtype=torch.float32, device=policy.device)
                return policy.predict_win_proba(obs_t).detach().cpu().numpy().reshape(-1)

        raise RuntimeError(f"_score_value_batch called for unsupported evaluator {evaluator!r}")

    def _score_heuristic_rows(self, rows: Sequence[dict[str, Any]]) -> np.ndarray:
        intercept, weights = _load_watch_advanced_eval_weights(self.heuristic_path)
        return np.asarray(
            [_advanced_eval_prob_from_row(row, intercept, weights) for row in rows],
            dtype=np.float32,
        )

    def __call__(self, env: Any, env_indices: list[int], seat: int, num_agents: int | None = None) -> np.ndarray:
        self._lazy_load()
        search_config = self._search_config(num_agents)
        evaluator = str(search_config["evaluator"])
        if not hasattr(env, "v32_candidate_observations"):
            raise RuntimeError("Rust extension lacks v32_candidate_observations; rebuild with maturin develop --release")
        from orbit_env_v3 import (
            V3_OBS_DIM,
            V3_TARGET_INDEX_DIM,
            V3_TARGET_MASK_BLOCK,
            _TARGET_MASK_OFFSET,
        )

        if not env_indices:
            return np.zeros((0, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)

        obs_batch = np.stack(
            [np.asarray(env.debug_observation(int(env_idx), int(seat)), dtype=np.float32).reshape(V3_OBS_DIM)
             for env_idx in env_indices],
            axis=0,
        )
        logits_batches = self._all_policy_logits_as_v3(obs_batch)
        logits_batch = logits_batches[0]
        target_masks = obs_batch[
            :,
            _TARGET_MASK_OFFSET:_TARGET_MASK_OFFSET + V3_TARGET_MASK_BLOCK,
        ].reshape(len(env_indices), V3_MAX_NORMAL_PLANETS, V3_TARGET_INDEX_DIM)
        initial_candidates = self._initial_policy_candidates(logits_batches, target_masks)

        if hasattr(env, "v32_candidate_observations_batch"):
            # One Rust call for all envs: the search (candidate rollouts and
            # evals) is parallelised across envs with rayon instead of looping
            # env-by-env under the GIL.
            payloads = env.v32_candidate_observations_batch(
                [int(env_idx) for env_idx in env_indices],
                int(seat),
                np.ascontiguousarray(logits_batch, dtype=np.float32),
                np.ascontiguousarray(target_masks, dtype=np.float32),
                num_candidates=int(search_config["num_candidates"]),
                rollout_horizon=int(search_config["rollout_horizon"]),
                rollout_type=self.rollout_type,
                opponent_agent=str(search_config["opponent_agent"]),
                seed=self.seed,
                candidate_rule_agent=str(search_config["candidate_rule_agent"]),
                dedup_candidates=self.dedup_candidates,
                rollout_agent=str(search_config["rollout_agents"]),
                rollout_aggregate=self.rollout_aggregate,
                initial_candidate_actions=np.ascontiguousarray(initial_candidates, dtype=np.float32),
            )
        else:
            if self.dedup_candidates:
                raise RuntimeError(
                    "v32search dedup=1 requires a Rust extension with "
                    "v32_candidate_observations_batch; rebuild with maturin develop --release"
                )
            payloads = [
                env.v32_candidate_observations(
                    int(env_idx),
                    int(seat),
                    np.ascontiguousarray(logits_batch[local_i], dtype=np.float32),
                    np.ascontiguousarray(target_masks[local_i], dtype=np.float32),
                    num_candidates=int(search_config["num_candidates"]),
                    rollout_horizon=int(search_config["rollout_horizon"]),
                    rollout_type=self.rollout_type,
                    opponent_agent=str(search_config["opponent_agent"]),
                    seed=self.seed + int(env_idx),
                    candidate_rule_agent=str(search_config["candidate_rule_agent"]),
                    rollout_agent=str(search_config["rollout_agents"]),
                    rollout_aggregate=self.rollout_aggregate,
                    initial_candidate_actions=np.ascontiguousarray(initial_candidates[local_i], dtype=np.float32),
                )
                for local_i, env_idx in enumerate(env_indices)
            ]

        candidate_payloads = []
        value_rows = []
        spans = []
        cursor = 0
        for payload in payloads:
            immediate_obs = np.asarray(payload["immediate_obs"], dtype=np.float32)
            rollout_obs = np.asarray(payload["rollout_obs"], dtype=np.float32)
            k = int(immediate_obs.shape[0])
            rollout_count = int(payload.get("rollout_count", max(1, rollout_obs.shape[0] // max(k, 1))))
            candidate_payloads.append(payload)
            value_rows.append(immediate_obs)
            value_rows.append(rollout_obs)
            spans.append((cursor, k, rollout_count))
            cursor += k + k * rollout_count

        value_batch = np.concatenate(value_rows, axis=0) if value_rows else np.zeros((0, V3_OBS_DIM), dtype=np.float32)
        if evaluator in {"policy", "nn"}:
            probs = self._score_value_batch(value_batch, evaluator)
        else:
            probs = None

        out = np.zeros((len(env_indices), V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)
        for local_i, (payload, (start, k, rollout_count)) in enumerate(zip(candidate_payloads, spans, strict=False)):
            if evaluator in {"policy", "nn"}:
                immediate_values = probs[start:start + k].copy()
                rollout_values = probs[start + k:start + k + k * rollout_count].copy().reshape(k, rollout_count)
            else:
                immediate_values = self._score_heuristic_rows(list(payload["immediate_eval"]))
                rollout_values = self._score_heuristic_rows(list(payload["rollout_eval"])).reshape(k, rollout_count)
            immediate_terminal = np.asarray(payload["immediate_terminal"], dtype=bool)
            rollout_terminal = np.asarray(payload["rollout_terminal"], dtype=bool).reshape(k, rollout_count)
            immediate_rewards = np.asarray(payload["immediate_rewards"], dtype=np.float32)
            rollout_rewards = np.asarray(payload["rollout_rewards"], dtype=np.float32).reshape(k, rollout_count)
            for j in range(k):
                if immediate_terminal[j]:
                    immediate_values[j] = self._terminal_reward_to_prob(float(immediate_rewards[j]))
                for rollout_idx in range(rollout_count):
                    if rollout_terminal[j, rollout_idx]:
                        rollout_values[j, rollout_idx] = self._terminal_reward_to_prob(
                            float(rollout_rewards[j, rollout_idx])
                        )
            if int(search_config["rollout_horizon"]) == 0:
                scores = immediate_values
            else:
                w = float(search_config["immediate_weight"])
                scores_by_rollout = w * immediate_values[:, None] + (1.0 - w) * rollout_values
                scores = self._aggregate_rollout_scores(scores_by_rollout, self.rollout_aggregate)
            best_idx = self._select_candidate(
                scores,
                float(search_config["selection_margin"]),
                use_maximum=bool(search_config["use_maximum"]),
            )
            actions = np.asarray(payload["candidate_actions"], dtype=np.float32).reshape(k, V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS)
            out[local_i] = actions[best_idx]
        return out


def resolve_competitor(spec: str, deterministic: bool = True, device: str = "cpu") -> Competitor:
    if is_v32_search_spec(spec):
        model_path, params = parse_v32_search_spec(spec)
        metadata = load_competitor_metadata(model_path)
        space_version = str((metadata or {}).get("space_version", "")).lower()
        if space_version not in {"v3.1", "v3.2"}:
            raise ValueError(f"v32search requires a V3.1/V3.2 checkpoint with metadata: {spec!r}")
        for policy_path in params["policies"]:
            policy_metadata = load_competitor_metadata(policy_path)
            policy_space_version = str((policy_metadata or {}).get("space_version", "")).lower()
            if policy_space_version not in {"v3.1", "v3.2"}:
                raise ValueError(f"v32search policies require V3.1/V3.2 checkpoint metadata: {policy_path!r}")
        actor = V32SearchActor(
            model_path,
            policy_paths=params["policies"],
            num_candidates=params["k"],
            num_candidate_pair=params["k_pair"],
            rollout_horizon=params["h"],
            rollout_horizons=params["h_pair"],
            immediate_weight=params["w"],
            immediate_weights=params["w_pair"],
            opponent_agent=params["opp"],
            opponent_agents=params["opp_pair"],
            rollout_type=params["rollout_type"],
            seed=params["seed"],
            candidate_rule_agent=params["rule"],
            candidate_rule_agents=params["rule_pair"],
            rollout_agents=params["rollout_agents"],
            rollout_agent_pairs=params["rollout_agents_pair"],
            rollout_aggregate=params["rollout_agg"],
            selection_margin=params["margin"],
            selection_margins=params["margin_pair"],
            use_maximum=params["use_maximum"],
            evaluator=params["eval"],
            evaluators=params["eval_pair"],
            value_path=params["value_path"],
            heuristic_path=params["heu_path"],
            dedup_candidates=params["dedup"],
            deterministic=deterministic,
            device=device,
            metadata=metadata,
        )
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind="v32_search",
            actor=actor,
            metadata=metadata,
            needs_structured_state=True,
            space_version=space_version,
        )

    if spec in RULE_BASED_OPPONENTS:
        return Competitor(spec=spec, label=label_for_spec(spec), kind="rule_based", actor=RULE_BASED_OPPONENTS[spec])

    if spec.startswith("rust_rule:"):
        name = spec.split(":", 1)[1]
        return Competitor(
            spec=spec,
            label=name,
            kind="rust_rule",
            actor=_RustRuleActor(name),
            space_version="v3",
        )

    suffix = Path(spec).suffix.lower()
    metadata = load_competitor_metadata(spec)
    if suffix == ".onnx":
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind="onnx",
            actor=ONNXOpponent(spec, deterministic=deterministic),
            metadata=metadata,
        )
    if suffix in {".zip", ".pt"}:
        sv = detect_space_version(spec)
        if sv == "v3.2":
            from orbit_env_v3 import SB3OpponentV3_2

            actor = SB3OpponentV3_2(spec, device=device, deterministic=deterministic)
        elif sv == "v3.1":
            from orbit_env_v3 import SB3OpponentV3_1

            actor = SB3OpponentV3_1(spec, device=device, deterministic=deterministic)
        elif sv == "v3":
            from orbit_env_v3 import SB3OpponentV3

            actor = SB3OpponentV3(spec, device=device, deterministic=deterministic)
        else:
            actor = SB3Opponent(spec, device=device, deterministic=deterministic)
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind="sb3",
            actor=actor,
            metadata=metadata,
            space_version=sv,
        )
    if suffix == ".py":
        actor, kind, needs_structured = _load_python_agent(spec)
        return Competitor(
            spec=spec,
            label=label_for_spec(spec),
            kind=kind,
            actor=actor,
            needs_structured_state=needs_structured,
        )
    if suffix == ".ipynb":
        raise ValueError(
            f"Notebook agents are not supported: {spec!r}. Export the policy to a .py file instead."
        )
    raise ValueError(
        f"Unknown competitor spec: {spec!r}. Use a built-in rule-based key "
        f"(one of {sorted(RULE_BASED_OPPONENTS)}), a rust_rule:<name> spec, "
        f"a .zip/.pt/.onnx checkpoint, or a .py file."
    )


def get_competitor(
    spec: str,
    cache: dict[tuple[str, bool, str], Competitor],
    deterministic: bool = True,
    device: str = "cpu",
) -> Competitor:
    device = resolve_device(device)
    key = (spec, deterministic, device)
    competitor = cache.get(key)
    if competitor is None:
        competitor = resolve_competitor(spec, deterministic=deterministic, device=device)
        cache[key] = competitor
    return competitor


def _build_action_groups(
    game_specs: list[list[str]],
    competitors_by_spec: dict[str, Competitor],
    env_indices: Sequence[int] | None = None,
) -> list[ActionGroup]:
    grouped: dict[tuple[str, int | None], list[tuple[int, int]]] = {}
    if env_indices is None:
        env_indices = range(len(game_specs))
    for env_idx, specs in zip(env_indices, game_specs, strict=False):
        for seat, spec in enumerate(specs):
            competitor = competitors_by_spec[spec]
            # Structured adapters receive a single seat argument, so keep those
            # groups seat-specific. Tensor policies can batch across seats.
            key = (spec, seat if competitor.needs_structured_state else None)
            grouped.setdefault(key, []).append((env_idx, seat))

    action_groups: list[ActionGroup] = []
    for (spec, _seat_key), coords in grouped.items():
        env_indices = np.fromiter((env_idx for env_idx, _ in coords), dtype=np.int64, count=len(coords))
        seats = np.fromiter((seat for _, seat in coords), dtype=np.int64, count=len(coords))
        competitor = competitors_by_spec[spec]
        action_groups.append(
            ActionGroup(
                spec=spec,
                competitor=competitor,
                env_indices=env_indices,
                seats=seats,
                needs_structured_state=competitor.needs_structured_state,
            )
        )
    return action_groups


def rotate_list(items: list[Any], shift: int) -> list[Any]:
    shift %= len(items)
    return items[shift:] + items[:shift]


def reorder_by_cycle(items: list[Any], cycle: tuple[int, ...]) -> list[Any]:
    return [items[index] for index in cycle]


def build_fixed_role_seat_roster(
    agent_specs: list[str],
    role_seat: int,
    arrangement_index: int,
) -> tuple[list[str], list[str]]:
    """Return a 4p roster with role A fixed to one physical seat."""
    if len(agent_specs) != 4:
        raise ValueError("Fixed-seat 4-player free-for-all mode requires exactly 4 competitor specs.")
    if not 0 <= role_seat < 4:
        raise ValueError(f"Unsupported 4-player seat: {role_seat!r}")

    permutation = FOUR_PLAYER_GROUPED_OPPONENT_PERMUTATIONS[
        arrangement_index % len(FOUR_PLAYER_GROUPED_OPPONENT_PERMUTATIONS)
    ]
    cycle: list[int | None] = [None] * 4
    cycle[role_seat] = 0
    open_seats = [seat for seat in range(4) if seat != role_seat]
    for seat, role_index in zip(open_seats, permutation, strict=False):
        cycle[seat] = role_index

    resolved_cycle = tuple(int(index) for index in cycle if index is not None)
    return reorder_by_cycle(list(agent_specs), resolved_cycle), reorder_by_cycle(list(ROLE_LABELS), resolved_cycle)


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
    """Fit order-independent Elo-like ratings from aggregate pair results.

    Uses a Bradley-Terry style logistic model with explicit L2 regularization
    on strengths so perfectly separated results remain finite.
    """
    ordered_labels = list(labels)
    if not ordered_labels:
        return {}

    if len(ordered_labels) == 1:
        return {ordered_labels[0]: float(base_rating)}

    idx = {label: i for i, label in enumerate(ordered_labels)}
    theta = np.zeros(len(ordered_labels), dtype=float)
    elo_to_theta = math.log(10.0) / 400.0
    theta_to_elo = 400.0 / math.log(10.0)
    lambda_reg = max(float(regularization), 1e-9)
    step_scale = min(max(float(damping), 1e-3), 1.0)

    for _ in range(max_iter):
        gradient = -lambda_reg * theta
        hessian = np.eye(len(ordered_labels), dtype=float) * lambda_reg

        for pairing in pairings:
            left = pairing["left_label"]
            right = pairing["right_label"]
            games = int(pairing["games"])
            if games <= 0:
                continue

            i = idx[left]
            j = idx[right]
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


def update_elo(
    ratings: dict[str, float],
    label_a: str,
    label_b: str,
    wins_a: int,
    wins_b: int,
    ties: int,
    k: float = 32.0,
) -> None:
    """
    Incremental batched Elo / Bradley-Terry updater.

    This keeps cumulative H2H statistics internally, then performs Newton-style
    Elo updates against all H2H data seen so far. This avoids fake chronological
    ordering of games.

    Notes:
      - Mutates `ratings` in place.
      - Same external call shape as the old function.
      - `k` is now treated as a damping parameter:
            k = 32  -> full Newton step
            k = 16  -> half Newton step
            k = 8   -> quarter Newton step
        The final fixed point is the same; smaller values just converge slower.
    """

    total = wins_a + wins_b + ties
    if total <= 0:
        return

    if label_a not in ratings:
        ratings[label_a] = 1500.0
    if label_b not in ratings:
        ratings[label_b] = 1500.0

    # ---------------------------------------------------------------------
    # 1. Persistent cumulative sufficient statistics
    # ---------------------------------------------------------------------
    # pairs[(x, y)] = [total_games_between_x_y, score_for_x]
    # where x < y lexicographically and score means:
    #   win  = 1.0
    #   tie  = 0.5
    #   loss = 0.0
    if not hasattr(update_elo, "_pairs"):
        update_elo._pairs = {}

    pairs: dict[tuple[str, str], list[float]] = update_elo._pairs

    x, y = sorted((label_a, label_b))
    key = (x, y)

    if key not in pairs:
        pairs[key] = [0.0, 0.0]

    score_a = wins_a + 0.5 * ties
    score_b = wins_b + 0.5 * ties

    pairs[key][0] += total

    if label_a == x:
        pairs[key][1] += score_a
    else:
        pairs[key][1] += score_b

    # ---------------------------------------------------------------------
    # 2. Build player index
    # ---------------------------------------------------------------------
    labels = sorted(ratings.keys())
    idx = {label: i for i, label in enumerate(labels)}
    n_players = len(labels)

    if n_players <= 1:
        return

    # Elo <-> logistic theta scale.
    # p(i beats j) = sigmoid(theta_i - theta_j)
    elo_to_theta = math.log(10.0) / 400.0
    theta_to_elo = 400.0 / math.log(10.0)

    # Start Newton from current ratings.
    mean_rating = sum(ratings[label] for label in labels) / n_players
    theta = np.array(
        [(ratings[label] - mean_rating) * elo_to_theta for label in labels],
        dtype=float,
    )

    # Damping: keep old API parameter, but reinterpret it safely.
    damping = max(0.0, min(1.0, k / 32.0))

    # ---------------------------------------------------------------------
    # 3. Newton / natural-gradient refit over all cumulative H2H batches
    # ---------------------------------------------------------------------
    for _ in range(50):
        gradient = np.zeros(n_players, dtype=float)
        information = np.zeros((n_players, n_players), dtype=float)

        for (left, right), (games, score_left) in pairs.items():
            if games <= 0:
                continue

            i = idx[left]
            j = idx[right]

            diff = theta[i] - theta[j]

            # Stable sigmoid.
            if diff >= 0:
                exp_neg = math.exp(-diff)
                p_left = 1.0 / (1.0 + exp_neg)
            else:
                exp_pos = math.exp(diff)
                p_left = exp_pos / (1.0 + exp_pos)

            expected_left = games * p_left
            residual = score_left - expected_left

            gradient[i] += residual
            gradient[j] -= residual

            q = games * p_left * (1.0 - p_left)

            information[i, i] += q
            information[j, j] += q
            information[i, j] -= q
            information[j, i] -= q

        # Elo ratings are shift-invariant, so the information matrix is singular.
        # Use pseudoinverse to get the minimum-norm zero-sum correction.
        delta = np.linalg.pinv(information) @ gradient
        delta -= delta.mean()

        theta += damping * delta
        theta -= theta.mean()

        if float(np.max(np.abs(delta))) < 1e-10:
            break

    # ---------------------------------------------------------------------
    # 4. Convert back to Elo, anchored at average 1500
    # ---------------------------------------------------------------------
    for label, value in zip(labels, theta):
        ratings[label] = 1500.0 + float(value * theta_to_elo)


def summarize_pairing_stats(results: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-pairing stats keyed by role A vs role B.

    Returns counts, average game length, and per-side average ships, planets,
    and survival rate. Games missing role A or B are skipped (mirrors
    summarize_head_to_head behaviour).
    """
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


def assemble_full_obs(result: dict[str, Any], num_players: int, obs_dim: int | None = None) -> np.ndarray:
    obs = np.asarray(result["obs"], dtype=np.float32)
    if obs_dim is None:
        obs_dim = obs.shape[-1]
    full = np.empty((obs.shape[0], num_players, obs_dim), dtype=np.float32)
    full[:, 0] = obs
    if num_players > 1:
        full[:, 1:] = np.asarray(result["opp_obs"], dtype=np.float32)
    return full


def assemble_debug_obs(env: Any, num_envs: int, num_players: int, obs_dim: int, method_name: str) -> np.ndarray:
    if method_name == "debug_observation_v2" and hasattr(env, "debug_observations_v2"):
        full = np.asarray(env.debug_observations_v2(), dtype=np.float32)
        return full.reshape(num_envs, num_players, obs_dim)

    method = getattr(env, method_name)
    full = np.empty((num_envs, num_players, obs_dim), dtype=np.float32)
    for env_idx in range(num_envs):
        for seat in range(num_players):
            full[env_idx, seat] = np.asarray(method(env_idx, seat), dtype=np.float32).reshape(obs_dim)
    return full


def v2_actions_to_v3(actions: np.ndarray) -> np.ndarray:
    v2 = np.asarray(actions, dtype=np.float32).reshape(-1, MAX_PLANETS, ACTION_CHANNELS)
    v3 = np.zeros((v2.shape[0], V3_MAX_NORMAL_PLANETS, V3_ACTION_CHANNELS), dtype=np.float32)
    cols = min(v2.shape[1], V3_MAX_NORMAL_PLANETS)
    v3[:, :cols, 0] = np.where(v2[:, :cols, 0] >= 0.5, 2.0, 0.0)
    v3[:, :cols, 1] = v2[:, :cols, 1]
    v3[:, :cols, 2] = np.clip(v2[:, :cols, 2] + 1.0, 1.0, 4.0)
    return v3


def compute_player_scores(planets: list[tuple], fleets: list[tuple], num_players: int) -> list[dict[str, Any]]:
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


def _sigmoid_scalar(value: float) -> float:
    clipped = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + math.exp(-clipped))


@lru_cache(maxsize=4)
def _load_watch_advanced_eval_weights(path_text: str) -> tuple[float, dict[str, float]]:
    path = _resolve_file_spec(path_text)
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return (
        float(payload.get("intercept", 0.0)),
        {str(key): float(value) for key, value in payload.get("weights", {}).items()},
    )


def _advanced_eval_prob_from_row(row: dict[str, Any], intercept: float, weights: dict[str, float]) -> float:
    score = float(intercept)
    for term in row.get("terms", []):
        score += weights.get(str(term.get("name")), 0.0) * float(term.get("value", 0.0))
    return float(_sigmoid_scalar(score))


@lru_cache(maxsize=2)
def _load_watch_win_value_policy(path_text: str):
    import torch
    from train_win_value_v32 import build_policy, load_initial_weights

    path = _resolve_file_spec(path_text)
    device = torch.device("cpu")
    policy = build_policy(
        {
            "d_model": 128,
            "nhead": 4,
            "num_layers": 2,
            "dropout": 0.0,
            "use_reachability_summary": False,
            "use_relation_target_keys": False,
            "use_source_conditioned_targets": False,
        },
        0.0,
        device,
    )
    load_initial_weights(policy, str(path), device=device, strict=True)
    policy.eval()
    return policy


def _watch_probability_rows(env: Any, idx: int, num_players: int) -> list[dict[str, float]] | None:
    if not hasattr(env, "debug_observation") or not hasattr(env, "debug_advanced_eval_all"):
        return None

    import torch

    win_value_path = os.environ.get("OW_WATCH_WIN_VALUE_PATH", str(DEFAULT_WIN_VALUE_PATH))
    advanced_weights_path = os.environ.get("OW_WATCH_ADVANCED_EVAL_WEIGHTS", str(DEFAULT_ADVANCED_EVAL_WEIGHTS_PATH))
    policy = _load_watch_win_value_policy(win_value_path)
    intercept, weights = _load_watch_advanced_eval_weights(advanced_weights_path)

    obs = np.stack(
        [
            np.asarray(env.debug_observation(int(idx), int(seat)), dtype=np.float32).reshape(V3_OBS_DIM)
            for seat in range(num_players)
        ],
        axis=0,
    )
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=policy.device)
        nn_probs = policy.predict_win_proba(obs_t).detach().cpu().numpy().reshape(-1)

    heuristic_probs = [float("nan")] * num_players
    for row in env.debug_advanced_eval_all(int(idx)):
        seat = int(row.get("player", -1))
        if 0 <= seat < num_players:
            heuristic_probs[seat] = _advanced_eval_prob_from_row(row, intercept, weights)

    return [
        {
            "nn": round(float(nn_probs[seat]), 3),
            "heu": round(float(heuristic_probs[seat]), 3),
        }
        for seat in range(num_players)
    ]


def snapshot_env(
    env: Any,
    idx: int,
    num_players: int,
    role_map: list[str],
    competitor_labels: list[str],
    show_probs: bool = False,
    show_rewards: bool = False,
) -> dict[str, Any]:
    planets_raw = env.debug_get_planets(idx)
    fleets_raw = env.debug_get_fleets(idx)
    rewards = env.debug_rewards(idx)
    reward_breakdown = None
    if show_rewards and hasattr(env, "debug_reward_breakdown"):
        reward_breakdown = env.debug_reward_breakdown(idx)

    planets = [
        {
            "id": int(p[0]),
            "owner": int(p[1]),
            "x": float(p[2]),
            "y": float(p[3]),
            "radius": float(p[4]),
            "ships": float(p[5]),
            "production": float(p[6]),
            "init_x": float(p[7]),
            "init_y": float(p[8]),
            "is_comet": bool(p[9]),
        }
        for p in planets_raw
    ]
    fleets = [
        {
            "id": int(f[0]),
            "owner": int(f[1]),
            "x": float(f[2]),
            "y": float(f[3]),
            "angle": float(f[4]),
            "from_planet_id": int(f[5]),
            "ships": float(f[6]),
        }
        for f in fleets_raw
    ]
    scores = compute_player_scores(planets_raw, fleets_raw, num_players)
    prob_rows = _watch_probability_rows(env, idx, num_players) if show_probs else None
    for seat, score in enumerate(scores):
        score["role"] = role_map[seat]
        score["label"] = competitor_labels[seat]
        if prob_rows is not None:
            score["probs"] = prob_rows[seat]

    frame = {
        "step": int(env.debug_step_count(idx)),
        "done": bool(env.debug_done(idx)),
        "planets": planets,
        "fleets": fleets,
        "scores": scores,
        "rewards": [float(x) for x in rewards],
        "seatLabels": list(competitor_labels),
        "seatRoles": list(role_map),
    }
    if reward_breakdown is not None:
        frame["rewardBreakdown"] = reward_breakdown
    return frame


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
        cycle = FOUR_PLAYER_SEAT_CYCLES[game_index % len(FOUR_PLAYER_SEAT_CYCLES)]
        return reorder_by_cycle(list(agent_specs), cycle), reorder_by_cycle(list(ROLE_LABELS), cycle)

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


def build_series_schedule(
    agent_specs: list[str],
    games: int,
    players: int,
    fill: str | None = None,
    replay_every: int = 0,
    seed_base: int = 0,
    seat_schedule: str = "cycle",
) -> list[tuple[int, list[str], list[str], str | None, int]]:
    if games <= 0:
        return []
    if seat_schedule not in SEAT_SCHEDULE_CHOICES:
        raise ValueError(f"Unsupported seat schedule: {seat_schedule!r}")
    if seat_schedule == "grouped" and not (players == 4 and fill is None):
        raise ValueError("--seat-schedule grouped is only supported for explicit 4-player free-for-all matches.")

    schedule = []
    arrangements_per_seat = len(FOUR_PLAYER_GROUPED_OPPONENT_PERMUTATIONS)
    seats_per_board = 4
    games_per_board = arrangements_per_seat * seats_per_board
    for game_index in range(games):
        if seat_schedule == "grouped":
            role_seat = (game_index // arrangements_per_seat) % seats_per_board
            arrangement_index = game_index % arrangements_per_seat
            board_offset = game_index // games_per_board
            roster_specs, role_map = build_fixed_role_seat_roster(
                agent_specs,
                role_seat=role_seat,
                arrangement_index=arrangement_index,
            )
            game_seed = seed_base + board_offset
        else:
            roster_specs, role_map = build_roster(agent_specs, players, fill, game_index)
            game_seed = seed_base + game_index

        replay_name = None
        if replay_every > 0 and game_index % replay_every == 0:
            replay_name = f"match_{game_index:03d}_{'_'.join(role_map)}"
        schedule.append((game_index, roster_specs, role_map, replay_name, game_seed))

    return schedule


def _rust_rule_seat_signature(roster_specs: list[str]) -> tuple[tuple[int, str], ...]:
    return tuple(
        (seat, spec.split(":", 1)[1])
        for seat, spec in enumerate(roster_specs)
        if spec.startswith("rust_rule:")
    )


def _split_rust_rule_compatible_runs(
    items: list[Any],
    specs_getter: Callable[[Any], list[str]],
) -> list[list[Any]]:
    if len(items) <= 1:
        return [items]

    signatures = [_rust_rule_seat_signature(specs_getter(item)) for item in items]
    if len(set(signatures)) <= 1:
        return [items]

    grouped: dict[tuple[tuple[int, str], ...], list[Any]] = {}
    for item, signature in zip(items, signatures, strict=False):
        grouped.setdefault(signature, []).append(item)
    return list(grouped.values())


def make_replay_payload(
    frames: list[dict[str, Any]],
    roster: list[Competitor],
    role_map: list[str],
    seed: int,
    winner_seats: list[int],
) -> dict[str, Any]:
    if any(frame.get("rewardBreakdown") for frame in frames):
        cumulative_rewards = [0.0] * len(roster)
        for frame in frames:
            rows_by_player = {
                int(row.get("player", -1)): row
                for row in (frame.get("rewardBreakdown") or [])
                if isinstance(row, dict)
            }
            frame_rewards = frame.get("rewards") or []
            for seat in range(len(roster)):
                reward = float(frame_rewards[seat]) if seat < len(frame_rewards) else 0.0
                cumulative_rewards[seat] += reward
                row = rows_by_player.get(seat)
                if row is not None:
                    row["cumulativeReward"] = cumulative_rewards[seat]

    return {
        "config": {
            "boardSize": float(orbit_wars_rs.BOARD_SIZE),
            "sunX": float(orbit_wars_rs.CENTER),
            "sunY": float(orbit_wars_rs.CENTER),
            "sunRadius": float(orbit_wars_rs.SUN_RADIUS),
            "totalSteps": int(orbit_wars_rs.EPISODE_STEPS),
            "shipSpeed": float(orbit_wars_rs.SHIP_SPEED),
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


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp_path.write_text(text, encoding="utf-8")
    last_error: OSError | None = None
    for attempt in range(8):
        try:
            temp_path.replace(path)
            return
        except OSError as exc:
            last_error = exc
            time.sleep(0.05 * (attempt + 1))
    try:
        temp_path.unlink(missing_ok=True)
    finally:
        if last_error is not None:
            raise last_error


def save_replay(replay: dict[str, Any], replay_dir: Path, replay_name: str | None = None) -> Path:
    replay_dir.mkdir(parents=True, exist_ok=True)
    stem = replay_name or f"match_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    stem = stem.replace(" ", "_")
    replay_path = replay_dir / f"{stem}.json"
    _write_text_atomic(replay_path, json.dumps(replay, indent=2))

    latest_js = replay_dir.parent / "replay_data.js"
    _write_text_atomic(latest_js, f"const REPLAY_DATA = {json.dumps(replay)};")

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
    _write_text_atomic(index_path, json.dumps(index, indent=2))
    return replay_path


def _run_game_chunk(
    game_specs: list[list[str]],
    role_maps: list[list[str]],
    deterministic: bool = True,
    device: str = "cpu",
    seed: int = 0,
    replay_dir: Path | None = None,
    replay_names: list[str | None] | None = None,
    competitor_cache: dict[tuple[str, bool, str], Competitor] | None = None,
    active_only_actions: bool = False,
    env_indices: Sequence[int] | None = None,
    show_probs: bool = False,
    show_rewards: bool = False,
) -> list[dict[str, Any]]:
    if not game_specs:
        return []

    logical_envs = len(game_specs)
    num_players = len(game_specs[0])
    if competitor_cache is None:
        competitor_cache = {}
    if env_indices is None:
        env_indices_arr = np.arange(logical_envs, dtype=np.int64)
    else:
        if len(env_indices) != logical_envs:
            raise ValueError("env_indices length must match game_specs length")
        env_indices_arr = np.asarray(env_indices, dtype=np.int64)
        if bool((env_indices_arr < 0).any()):
            raise ValueError("env_indices must be non-negative")
        if len(set(int(i) for i in env_indices_arr)) != logical_envs:
            raise ValueError("env_indices must not contain duplicates")
    num_envs = int(env_indices_arr.max()) + 1 if logical_envs else 0

    indexed_specs = list(enumerate(game_specs))
    compatible_runs = _split_rust_rule_compatible_runs(indexed_specs, lambda item: item[1])
    if len(compatible_runs) > 1:
        results: list[dict[str, Any] | None] = [None] * logical_envs
        for run in compatible_runs:
            run_indices = [int(idx) for idx, _ in run]
            run_replay_names = (
                [replay_names[idx] for idx in run_indices]
                if replay_names is not None
                else None
            )
            run_results = _run_game_chunk(
                game_specs=[game_specs[idx] for idx in run_indices],
                role_maps=[role_maps[idx] for idx in run_indices],
                deterministic=deterministic,
                device=device,
                seed=seed,
                replay_dir=replay_dir,
                replay_names=run_replay_names,
                competitor_cache=competitor_cache,
                active_only_actions=active_only_actions,
                env_indices=[int(env_indices_arr[idx]) for idx in run_indices],
                show_probs=show_probs,
                show_rewards=show_rewards,
            )
            for idx, result in zip(run_indices, run_results, strict=False):
                results[idx] = result
        return [result for result in results if result is not None]

    all_specs = {spec for specs in game_specs for spec in specs}
    has_rust_rules = any(s.startswith("rust_rule:") for s in all_specs)
    versions = {detect_space_version(s) if is_learned_spec(s) else "v2" for s in all_specs}
    use_v3 = "v3" in versions or "v3.1" in versions or "v3.2" in versions or has_rust_rules

    if use_v3:
        dims = V3_DIMS
        env = orbit_wars_rs.VectorizedOrbitWarsV3(
            num_envs=num_envs,
            num_agents=num_players,
            seed=int(seed),
            auto_reset=False,
        )
    else:
        dims = V2_DIMS
        env = orbit_wars_rs.VectorizedOrbitWars(
            num_envs=num_envs,
            num_agents=num_players,
            seed=int(seed),
            auto_reset=False,
        )

    cur_obs_dim = dims["obs_dim"]
    cur_max_planets = dims["max_planets"]
    cur_action_channels = dims["action_channels"]

    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, num_players, cur_obs_dim)
    full_obs_v2 = None
    competitors_by_spec = {
        spec: get_competitor(spec, competitor_cache, deterministic=deterministic, device=device)
        for spec in all_specs
    }
    rust_rule_seats: dict[int, str] | None = None
    if has_rust_rules:
        rr: dict[int, str] = {}
        for seat, spec in enumerate(game_specs[0]):
            c = competitors_by_spec.get(spec)
            if c is not None and c.kind == "rust_rule":
                rr[seat] = c.actor.rust_rule_name
        if rr:
            rust_rule_seats = rr

    action_groups = _build_action_groups(game_specs, competitors_by_spec, env_indices_arr)
    ensemble_enabled = os.environ.get("OW_V31_ENSEMBLE", "0") in {"1", "true", "True"}
    v31_ensemble_groups = [
        group for group in action_groups if ensemble_enabled and V31PolicyEnsembleRunner.is_candidate(group)
    ]
    v31_ensemble_runner = (
        V31PolicyEnsembleRunner(v31_ensemble_groups)
        if len(v31_ensemble_groups) >= 2
        else None
    )
    v31_ensemble_group_ids = {id(group) for group in v31_ensemble_groups} if v31_ensemble_runner is not None else set()
    needs_v3_obs = np.zeros((num_envs, num_players), dtype=bool)
    needs_v2_obs = np.zeros((num_envs, num_players), dtype=bool)
    for group in action_groups:
        competitor = group.competitor
        for env_idx, seat in zip(group.env_indices, group.seats, strict=False):
            if competitor.needs_structured_state:
                continue
            if use_v3 and competitor.space_version == "v2":
                needs_v2_obs[env_idx, seat] = True
            else:
                needs_v3_obs[env_idx, seat] = True
    if use_v3 and bool(needs_v2_obs.any()):
        if not hasattr(env, "debug_observation_v2"):
            raise RuntimeError("The loaded Rust V3 extension lacks debug_observation_v2; rebuild it with maturin develop.")
        full_obs_v2 = assemble_debug_obs(env, num_envs, num_players, OBS_DIM, "debug_observation_v2")

    expected_obs_shape = (num_envs, num_players, cur_obs_dim)
    if full_obs.shape != expected_obs_shape:
        raise RuntimeError(
            f"Observation shape mismatch: env returned {full_obs.shape}, "
            f"expected {expected_obs_shape}. Rebuild the Rust extension "
            "(maturin develop) so OBS_DIM matches the Python constants."
        )

    tracked_envs = [idx for idx, name in enumerate(replay_names or []) if name is not None]
    replay_frames: dict[int, list[dict[str, Any]]] = {}
    for logical_idx in tracked_envs:
        env_idx = int(env_indices_arr[logical_idx])
        labels = [get_competitor(spec, competitor_cache, deterministic=deterministic, device=device).label for spec in game_specs[logical_idx]]
        replay_frames[logical_idx] = [
            snapshot_env(
                env,
                env_idx,
                num_players,
                role_maps[logical_idx],
                labels,
                show_probs=show_probs,
                show_rewards=show_rewards,
            )
        ]

    done = np.zeros(num_envs, dtype=bool)
    _prof_act = 0.0
    _prof_step = 0.0
    _prof_obs = 0.0
    _prof_act_group = 0.0
    _prof_act_policy = 0.0
    _prof_act_convert = 0.0
    _prof_act_assign = 0.0
    _prof_act_structured = 0.0
    _prof_act_ensemble = 0.0
    _prof_act_skipped_rows = 0
    _prof_rust: dict[str, float] = {}
    _prof_policy: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "rows": 0,
            "time": 0.0,
            "min_batch": None,
            "max_batch": 0,
            "space": "",
        }
    )
    _prof_iters = 0
    while not bool(done[env_indices_arr].all()):
        active_indices = env_indices_arr[~done[env_indices_arr]]
        if active_only_actions and use_v3 and hasattr(env, "step_compile_eval_active"):
            active_positions = {int(env_idx): pos for pos, env_idx in enumerate(active_indices)}
            actions = np.zeros((len(active_indices), num_players, cur_max_planets, cur_action_channels), dtype=np.float32)
        else:
            active_positions = None
            actions = np.zeros((num_envs, num_players, cur_max_planets, cur_action_channels), dtype=np.float32)
        _t0 = time.perf_counter()
        ensemble_records: list[tuple[ActionGroup, np.ndarray, np.ndarray, np.ndarray]] = []
        if v31_ensemble_runner is not None:
            for group in v31_ensemble_groups:
                _tg0 = time.perf_counter()
                active_mask = ~done[group.env_indices] if active_only_actions else None
                if active_mask is not None:
                    if not bool(active_mask.any()):
                        _prof_act_group += time.perf_counter() - _tg0
                        _prof_act_skipped_rows += len(group.env_indices)
                        continue
                    idx_arr = group.env_indices[active_mask]
                    seat_arr = group.seats[active_mask]
                    _prof_act_skipped_rows += int((~active_mask).sum())
                else:
                    idx_arr = group.env_indices
                    seat_arr = group.seats
                obs_batch = full_obs[idx_arr, seat_arr]
                ensemble_records.append((group, idx_arr, seat_arr, obs_batch))
                _prof_act_group += time.perf_counter() - _tg0
            if len(ensemble_records) >= 2:
                _tp0 = time.perf_counter()
                ensemble_actions = v31_ensemble_runner.act([record[3] for record in ensemble_records])
                ensemble_dt = time.perf_counter() - _tp0
                if ensemble_actions is not None:
                    _prof_act_policy += ensemble_dt
                    _prof_act_ensemble += ensemble_dt
                    if os.environ.get("PROFILE_POLICY_CALLS"):
                        prof = _prof_policy["__v3.1_ensemble__"]
                        rows = sum(len(record[1]) for record in ensemble_records)
                        prof["calls"] += 1
                        prof["rows"] += rows
                        prof["time"] += ensemble_dt
                        batch = rows
                        prof["min_batch"] = batch if prof["min_batch"] is None else min(prof["min_batch"], batch)
                        prof["max_batch"] = max(prof["max_batch"], batch)
                        prof["space"] = "v3.1"
                    for (group, idx_arr, seat_arr, _obs_batch), seat_actions in zip(
                        ensemble_records, ensemble_actions, strict=False
                    ):
                        _ta0 = time.perf_counter()
                        if active_positions is None:
                            actions[idx_arr, seat_arr] = seat_actions
                        else:
                            pos_arr = np.asarray([active_positions[int(i)] for i in idx_arr], dtype=np.int64)
                            actions[pos_arr, seat_arr] = seat_actions
                        _prof_act_assign += time.perf_counter() - _ta0
                    ensemble_records = []

        for group in action_groups:
            if id(group) in v31_ensemble_group_ids and not ensemble_records:
                continue
            _tg0 = time.perf_counter()
            active_mask = ~done[group.env_indices] if active_only_actions else None
            if active_mask is not None:
                if not bool(active_mask.any()):
                    _prof_act_group += time.perf_counter() - _tg0
                    _prof_act_skipped_rows += len(group.env_indices)
                    continue
                idx_arr = group.env_indices[active_mask]
                seat_arr = group.seats[active_mask]
                _prof_act_skipped_rows += int((~active_mask).sum())
            else:
                idx_arr = group.env_indices
                seat_arr = group.seats
            competitor = group.competitor
            _prof_act_group += time.perf_counter() - _tg0

            if group.needs_structured_state:
                if active_mask is None:
                    # Structured actors (e.g. V3.2 search) are expensive per
                    # env, so never run them for finished games. Done envs
                    # keep zero actions, which is safe: env.step() is a no-op
                    # once an env is done.
                    live_mask = ~done[idx_arr]
                    if not bool(live_mask.all()):
                        _prof_act_skipped_rows += int((~live_mask).sum())
                        idx_arr = idx_arr[live_mask]
                        seat_arr = seat_arr[live_mask]
                    if idx_arr.size == 0:
                        continue
                if not np.all(seat_arr == seat_arr[0]):
                    raise RuntimeError("Structured action groups must be seat-specific")
                env_indices = [int(i) for i in idx_arr]
                seat = int(seat_arr[0])
                _ts0 = time.perf_counter()
                seat_actions = competitor.act_structured(env, env_indices, seat, num_players)
                _prof_act_structured += time.perf_counter() - _ts0
            else:
                obs_source = full_obs
                if use_v3 and competitor.space_version == "v2":
                    obs_source = full_obs_v2
                _tp0 = time.perf_counter()
                seat_actions = competitor.act(obs_source[idx_arr, seat_arr])
                policy_dt = time.perf_counter() - _tp0
                _prof_act_policy += policy_dt
                if os.environ.get("PROFILE_POLICY_CALLS"):
                    label = competitor.label
                    prof = _prof_policy[label]
                    batch = len(idx_arr)
                    prof["calls"] += 1
                    prof["rows"] += batch
                    prof["time"] += policy_dt
                    prof["min_batch"] = batch if prof["min_batch"] is None else min(prof["min_batch"], batch)
                    prof["max_batch"] = max(prof["max_batch"], batch)
                    prof["space"] = competitor.space_version
            if use_v3 and competitor.space_version == "v2":
                _tc0 = time.perf_counter()
                seat_actions = v2_actions_to_v3(seat_actions)
                _prof_act_convert += time.perf_counter() - _tc0
            _ta0 = time.perf_counter()
            if active_positions is None:
                actions[idx_arr, seat_arr] = seat_actions
            else:
                pos_arr = np.asarray([active_positions[int(i)] for i in idx_arr], dtype=np.int64)
                actions[pos_arr, seat_arr] = seat_actions
            _prof_act_assign += time.perf_counter() - _ta0
        _t1 = time.perf_counter()
        _prof_act += _t1 - _t0

        if active_only_actions and use_v3 and hasattr(env, "step_compile_eval_active"):
            result = env.step_compile_eval_active(
                actions,
                active_indices.astype(np.int64, copy=False),
                return_v2_obs=full_obs_v2 is not None,
                v3_obs_mask=needs_v3_obs[active_indices],
                v2_obs_mask=needs_v2_obs[active_indices] if full_obs_v2 is not None else None,
                rust_rule_agents=rust_rule_seats,
            )
        elif use_v3:
            result = env.step_compile(actions, 0, rust_rule_agents=rust_rule_seats)
        else:
            result = env.step_compile(actions, 0)
        _t2 = time.perf_counter()
        _prof_step += _t2 - _t1
        for key in ("profile_cache", "profile_compile", "profile_physics", "profile_obs"):
            if key in result:
                _prof_rust[key] = _prof_rust.get(key, 0.0) + float(result[key])

        step_done = np.asarray(result["done"], dtype=bool)
        if active_only_actions and use_v3 and "obs" in result and np.asarray(result["obs"]).ndim == 3:
            done[active_indices] = step_done
            full_obs[active_indices] = np.asarray(result["obs"], dtype=np.float32)
            if full_obs_v2 is not None and "obs_v2" in result:
                full_obs_v2[active_indices] = np.asarray(result["obs_v2"], dtype=np.float32)
        else:
            done = step_done
            full_obs = assemble_full_obs(result, num_players, cur_obs_dim)
            if use_v3 and full_obs_v2 is not None:
                full_obs_v2 = assemble_debug_obs(env, num_envs, num_players, OBS_DIM, "debug_observation_v2")
        _prof_obs += time.perf_counter() - _t2
        _prof_iters += 1

        for logical_idx in tracked_envs:
            env_idx = int(env_indices_arr[logical_idx])
            labels = [get_competitor(spec, competitor_cache, deterministic=deterministic, device=device).label for spec in game_specs[logical_idx]]
            replay_frames[logical_idx].append(
                snapshot_env(
                    env,
                    env_idx,
                    num_players,
                    role_maps[logical_idx],
                    labels,
                    show_probs=show_probs,
                    show_rewards=show_rewards,
                )
            )

    if os.environ.get("PROFILE_GAME_CHUNK"):
        _prof_total = _prof_act + _prof_step + _prof_obs
        _prof_act_other = max(
            0.0,
            _prof_act
            - _prof_act_group
            - _prof_act_policy
            - _prof_act_convert
            - _prof_act_assign
            - _prof_act_structured,
        )
        print(
            f"[profile] envs={num_envs} steps={_prof_iters} | "
            f"act={_prof_act:.2f}s ({100*_prof_act/_prof_total:.0f}%) "
            f"env_step={_prof_step:.2f}s ({100*_prof_step/_prof_total:.0f}%) "
            f"obs={_prof_obs:.2f}s ({100*_prof_obs/_prof_total:.0f}%) "
            f"total={_prof_total:.2f}s"
        )
        print(
            f"[profile.act] group={_prof_act_group:.2f}s "
            f"policy={_prof_act_policy:.2f}s "
            f"convert={_prof_act_convert:.2f}s "
            f"assign={_prof_act_assign:.2f}s "
            f"structured={_prof_act_structured:.2f}s "
            f"ensemble={_prof_act_ensemble:.2f}s "
            f"other={_prof_act_other:.2f}s "
            f"skipped_rows={_prof_act_skipped_rows}"
        )
        if _prof_rust:
            print(
                "[profile.env_step.rust_cpu] "
                + " ".join(
                    f"{key.removeprefix('profile_')}={value:.2f}s"
                    for key, value in sorted(_prof_rust.items())
                )
            )
        if os.environ.get("PROFILE_POLICY_CALLS") and _prof_policy:
            print("[profile.policy] top_by_time")
            for label, prof in sorted(_prof_policy.items(), key=lambda item: item[1]["time"], reverse=True)[:20]:
                calls = int(prof["calls"])
                rows = int(prof["rows"])
                total = float(prof["time"])
                avg_ms = 1000.0 * total / calls if calls else 0.0
                avg_batch = rows / calls if calls else 0.0
                print(
                    f"[profile.policy] label={label} space={prof['space']} "
                    f"time={total:.2f}s calls={calls} rows={rows} "
                    f"avg_ms={avg_ms:.2f} avg_batch={avg_batch:.1f} "
                    f"min_batch={prof['min_batch']} max_batch={prof['max_batch']}"
                )

    results: list[dict[str, Any]] = []
    for logical_idx, roster_specs in enumerate(game_specs):
        env_idx = int(env_indices_arr[logical_idx])
        roster = [get_competitor(spec, competitor_cache, deterministic=deterministic, device=device) for spec in roster_specs]
        labels = [competitor.label for competitor in roster]
        final_frame = snapshot_env(
            env,
            env_idx,
            num_players,
            role_maps[logical_idx],
            labels,
            show_probs=show_probs,
            show_rewards=show_rewards,
        )
        scores = final_frame["scores"]
        winner_seats = compute_winner_seats(scores)
        winner_roles = [role_maps[logical_idx][seat] for seat in winner_seats]
        winner_labels = [roster[seat].label for seat in winner_seats]

        replay_path = None
        replay_name = replay_names[logical_idx] if replay_names is not None else None
        if replay_name is not None and replay_dir is not None:
            replay = make_replay_payload(replay_frames[logical_idx], roster, role_maps[logical_idx], seed + env_idx, winner_seats)
            replay_path = save_replay(replay, replay_dir, replay_name=replay_name)

        results.append(
            {
                "seed": seed + env_idx,
                "steps": final_frame["step"],
                "done": final_frame["done"],
                "role_map": role_maps[logical_idx],
                "competitor_labels": labels,
                "competitor_specs": [competitor.spec for competitor in roster],
                "scores": scores,
                "winner_seats": winner_seats,
                "winner_roles": winner_roles,
                "winner_labels": winner_labels,
                "replay_path": str(replay_path) if replay_path is not None else None,
                "final_frame": final_frame,
            }
        )
    return results


def run_single_game(
    roster_specs: list[str],
    role_map: list[str],
    seed: int,
    deterministic: bool = True,
    device: str = "cpu",
    record_replay: bool = False,
    replay_dir: Path | None = None,
    replay_name: str | None = None,
    show_probs: bool = False,
    show_rewards: bool = False,
) -> dict[str, Any]:
    replay_names = [replay_name if record_replay else None]
    return _run_game_chunk(
        game_specs=[roster_specs],
        role_maps=[role_map],
        deterministic=deterministic,
        device=device,
        seed=seed,
        replay_dir=replay_dir,
        replay_names=replay_names,
        show_probs=show_probs,
        show_rewards=show_rewards,
    )[0]


def run_series(
    agent_specs: list[str],
    games: int,
    players: int,
    fill: str | None = None,
    deterministic: bool = True,
    policy_mode: str | None = None,
    device: str = "cpu",
    seed_base: int = 0,
    replay_dir: Path | None = None,
    replay_every: int = 0,
    parallel_envs: int = 64,
    competitor_cache: dict[tuple[str, bool, str], Competitor] | None = None,
    show_probs: bool = False,
    show_rewards: bool = False,
    seat_schedule: str = "cycle",
) -> list[dict[str, Any]]:
    if games <= 0:
        return []
    if policy_mode is not None:
        deterministic = policy_mode_to_deterministic(policy_mode)

    schedule = build_series_schedule(
        agent_specs=agent_specs,
        games=games,
        players=players,
        fill=fill,
        replay_every=replay_every,
        seed_base=seed_base,
        seat_schedule=seat_schedule,
    )

    results: list[dict[str, Any] | None] = [None] * games
    batch_size = max(1, parallel_envs)
    pending = list(schedule)
    while pending:
        chunk = []
        used_seeds: set[int] = set()
        remaining = []
        for item in pending:
            game_seed = int(item[4])
            if len(chunk) < batch_size and game_seed not in used_seeds:
                chunk.append(item)
                used_seeds.add(game_seed)
            else:
                remaining.append(item)

        chunk_seed = min(int(item[4]) for item in chunk)
        env_indices = [int(item[4]) - chunk_seed for item in chunk]
        chunk_results = _run_game_chunk(
            game_specs=[item[1] for item in chunk],
            role_maps=[item[2] for item in chunk],
            deterministic=deterministic,
            device=device,
            seed=chunk_seed,
            replay_dir=replay_dir,
            replay_names=[item[3] for item in chunk],
            competitor_cache=competitor_cache,
            env_indices=env_indices,
            show_probs=show_probs,
            show_rewards=show_rewards,
        )
        for (game_index, _, _, _, _), result in zip(chunk, chunk_results, strict=False):
            results[game_index] = result
        pending = remaining

    return [result for result in results if result is not None]


def run_matchup_schedule(
    matchups: list[dict[str, Any]],
    games_per_matchup: int,
    players: int,
    fill: str | None = None,
    deterministic: bool = True,
    device: str = "cpu",
    replay_dir: Path | None = None,
    parallel_envs: int = 64,
    seed_base: int = 0,
    competitor_cache: dict[tuple[str, bool, str], Competitor] | None = None,
    active_only_actions: bool = False,
) -> list[dict[str, Any]]:
    """Run multiple independent matchups while preserving per-matchup grouping.

    Each item in ``matchups`` must provide:
      - ``agent_specs``: list[str]
    Optional fields:
      - ``matchup_id``: Any
      - ``replay_every``: int
      - ``seed_base``: int, recorded metadata only

    Returns one result per matchup with the raw game results grouped under
    ``results`` plus convenient summary metadata.
    """
    if games_per_matchup <= 0 or not matchups:
        return []

    expanded: list[tuple[int, int, int, list[str], list[str], str | None]] = []
    for matchup_index, matchup in enumerate(matchups):
        specs = list(matchup["agent_specs"])
        replay_every = int(matchup.get("replay_every", 0))
        for game_index in range(games_per_matchup):
            roster_specs, role_map = build_roster(specs, players, fill, game_index)
            replay_name = None
            if replay_every > 0 and game_index % replay_every == 0:
                replay_name = f"matchup_{matchup_index:03d}_game_{game_index:03d}_{'_'.join(role_map)}"
            global_game_index = len(expanded)
            expanded.append((matchup_index, game_index, global_game_index, roster_specs, role_map, replay_name))

    results_by_matchup: list[list[dict[str, Any]]] = [[] for _ in matchups]
    batch_size = max(1, parallel_envs)
    for start in range(0, len(expanded), batch_size):
        chunk = expanded[start : start + batch_size]
        chunk_kwargs: dict[str, Any] = {}
        if active_only_actions:
            chunk_kwargs["active_only_actions"] = True
        chunk_results = _run_game_chunk(
            game_specs=[item[3] for item in chunk],
            role_maps=[item[4] for item in chunk],
            deterministic=deterministic,
            device=device,
            seed=seed_base + start,
            replay_dir=replay_dir,
            replay_names=[item[5] for item in chunk],
            competitor_cache=competitor_cache,
            **chunk_kwargs,
        )
        for (matchup_index, game_index, _, _, _, _), result in zip(chunk, chunk_results, strict=False):
            enriched = dict(result)
            enriched["game_index"] = game_index
            enriched["matchup_index"] = matchup_index
            results_by_matchup[matchup_index].append(enriched)

    grouped: list[dict[str, Any]] = []
    for matchup_index, matchup in enumerate(matchups):
        matchup_results = sorted(results_by_matchup[matchup_index], key=lambda item: int(item["game_index"]))
        first_seed = int(matchup_results[0]["seed"]) if matchup_results else int(seed_base)
        grouped.append(
            {
                "matchup_id": matchup.get("matchup_id", matchup_index),
                "matchup_index": matchup_index,
                "agent_specs": list(matchup["agent_specs"]),
                "seed_base": first_seed,
                "game_seeds": [int(item["seed"]) for item in matchup_results],
                "results": matchup_results,
            }
        )
    return grouped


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


def diagnostic_rollout(
    agent_spec: str,
    opponent_spec: str = "random",
    episodes: int = 2,
    players: int = 2,
    deterministic: bool = True,
    device: str = "cpu",
    seed_base: int = 0,
) -> dict[str, float]:
    competitor_cache: dict[tuple[str, bool, str], Competitor] = {}
    agent = get_competitor(agent_spec, competitor_cache, deterministic=deterministic, device=device)
    opponents = [
        get_competitor(opponent_spec, competitor_cache, deterministic=deterministic, device=device)
        for _ in range(players - 1)
    ]

    stats: list[dict[str, float]] = []
    use_v3 = agent.space_version in ("v3", "v3.1")
    if use_v3:
        dims = V3_DIMS
        env = orbit_wars_rs.VectorizedOrbitWarsV3(
            num_envs=episodes, num_agents=players, seed=int(seed_base), auto_reset=False,
        )
    else:
        dims = V2_DIMS
        env = orbit_wars_rs.VectorizedOrbitWars(
            num_envs=episodes, num_agents=players, seed=int(seed_base), auto_reset=False,
        )
    cur_obs_dim = dims["obs_dim"]
    cur_max_planets = dims["max_planets"]
    cur_action_channels = dims["action_channels"]

    result = env.reset_learner(0)
    full_obs = assemble_full_obs(result, players, cur_obs_dim)
    full_obs_v2 = None
    if use_v3 and any(opponent.space_version == "v2" for opponent in opponents):
        if not hasattr(env, "debug_observation_v2"):
            raise RuntimeError("The loaded Rust V3 extension lacks debug_observation_v2; rebuild it with maturin develop.")
        full_obs_v2 = assemble_debug_obs(env, episodes, players, OBS_DIM, "debug_observation_v2")
    done = np.zeros(episodes, dtype=bool)

    while not done.all():
        actions = np.zeros((episodes, players, cur_max_planets, cur_action_channels), dtype=np.float32)
        learner_action = agent.act(full_obs[:, 0])
        active_rows = ~done
        if active_rows.any() and not use_v3:
            active_obs = full_obs[active_rows, 0]
            active_actions = learner_action[active_rows]
            stats.append(action_legality_stats(active_obs, active_actions))
        actions[:, 0] = learner_action
        for seat, competitor in enumerate(opponents, start=1):
            if use_v3 and competitor.space_version == "v2":
                actions[:, seat] = v2_actions_to_v3(competitor.act(full_obs_v2[:, seat]))
            else:
                actions[:, seat] = competitor.act(full_obs[:, seat])

        result = env.step_compile(actions, 0)
        done = np.asarray(result["done"], dtype=bool)
        full_obs = assemble_full_obs(result, players, cur_obs_dim)
        if use_v3 and full_obs_v2 is not None:
            full_obs_v2 = assemble_debug_obs(env, episodes, players, OBS_DIM, "debug_observation_v2")

    if not stats:
        return {
            "launch_rate": 0.0,
            "legal_launch_rate": 0.0,
            "self_target_rate": 0.0,
            "invalid_target_rate": 0.0,
            "compiled_launches_per_step": 0.0,
        }

    return {
        key: float(sum(step[key] for step in stats) / len(stats))
        for key in stats[0]
    }
