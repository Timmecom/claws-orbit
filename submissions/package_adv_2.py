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
    candidate_policy_kwargs: list[dict],
    candidate_policy_filenames: list[str],
    num_candidates: tuple[int, int],
    num_rollouts: int,
    rollout_horizons: tuple[int, int],
    rollout_type: int,
    mcts_seed: int,
    opponent_agents: tuple[str, str],
    rollout_agent_pairs: tuple[list, list],
    rollout_aggregate: str,
    use_learned_value: bool,
    immediate_value_weights: tuple[float, float],
    candidate_rule_agent_pairs: tuple[list, list],
    selection_margins: tuple[float, float],
    use_maximum_selection: bool,
    evaluators: tuple[str, str],
    value_policy_kwargs: dict,
    value_state_filename: str,
    heuristic_profile_filename: str,
    has_policy_4p: bool,
    policy_4p_kwargs: dict,
    policy_4p_filename: str,
    candidate_policy_4p_kwargs: list[dict],
    candidate_policy_4p_filenames: list[str],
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
        "CANDIDATE_POLICY_KWARGS": list(candidate_policy_kwargs),
        "CANDIDATE_POLICY_FILES": list(candidate_policy_filenames),
        "NUM_CANDIDATES_2P": int(num_candidates[0]),
        "NUM_CANDIDATES_4P": int(num_candidates[1]),
        "NUM_ROLLOUTS": num_rollouts,
        "ROLLOUT_HORIZON_2P": int(rollout_horizons[0]),
        "ROLLOUT_HORIZON_4P": int(rollout_horizons[1]),
        "ROLLOUT_TYPE": rollout_type,
        "MCTS_SEED": mcts_seed,
        "OPPONENT_AGENT_2P": opponent_agents[0],
        "OPPONENT_AGENT_4P": opponent_agents[1],
        "ROLLOUT_AGENT_2P": list(rollout_agent_pairs[0]),
        "ROLLOUT_AGENT_4P": list(rollout_agent_pairs[1]),
        "ROLLOUT_AGGREGATE": rollout_aggregate,
        "USE_LEARNED_VALUE": use_learned_value,
        "IMMEDIATE_VALUE_WEIGHT_2P": float(immediate_value_weights[0]),
        "IMMEDIATE_VALUE_WEIGHT_4P": float(immediate_value_weights[1]),
        "CANDIDATE_RULE_AGENT_2P": list(candidate_rule_agent_pairs[0]),
        "CANDIDATE_RULE_AGENT_4P": list(candidate_rule_agent_pairs[1]),
        "SELECTION_MARGIN_2P": float(selection_margins[0]),
        "SELECTION_MARGIN_4P": float(selection_margins[1]),
        "USE_MAXIMUM_SELECTION": bool(use_maximum_selection),
        "EVALUATOR_2P": evaluators[0],
        "EVALUATOR_4P": evaluators[1],
        "VALUE_POLICY_KWARGS": value_policy_kwargs,
        "VALUE_STATE_FILENAME": value_state_filename,
        "HEURISTIC_PROFILE_FILENAME": heuristic_profile_filename,
        "HAS_POLICY_4P": has_policy_4p,
        "POLICY_KWARGS_4P": policy_4p_kwargs or {},
        "POLICY_4P_FILENAME": policy_4p_filename,
        "CANDIDATE_POLICY_4P_KWARGS": list(candidate_policy_4p_kwargs),
        "CANDIDATE_POLICY_4P_FILES": list(candidate_policy_4p_filenames),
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
    horizon_tag = _tag_pair(args.rollout_horizons)
    opponent_tag = _tag_pair(args.opponent_agents)
    return (
        f"adv2_k{_tag_pair(args.num_candidates)}"
        f"_x{args.num_rollouts}"
        f"_h{horizon_tag}"
        f"_{opponent_tag}"
        f"{value_tag}"
        f"_{version}"
    )


def _pair_arg(values: list, *, name: str) -> tuple:
    if len(values) == 1:
        return (values[0], values[0])
    if len(values) == 2:
        return (values[0], values[1])
    raise SystemExit(f"{name} accepts one value for both modes or two values: 2P then 4P")


def _tag_pair(values: tuple) -> str:
    left, right = values
    if left == right:
        return f"{left:g}" if isinstance(left, float) else str(left)
    if isinstance(left, float) or isinstance(right, float):
        return f"{float(left):g}-{float(right):g}"
    return f"{left}-{right}"


def _split_agent_list(value: str) -> list[str]:
    return [name.strip() for name in str(value).split(",") if name.strip()]


def _pair_agent_lists(values: list[str] | None, *, name: str, default_pair: tuple[list[str], list[str]]) -> tuple[list[str], list[str]]:
    if not values:
        return default_pair
    left, right = _pair_arg(values, name=name)
    return (_split_agent_list(left), _split_agent_list(right))


def _space_flags(path: Path) -> tuple[str, bool, bool]:
    meta = v3pkg._read_meta(path)
    space_version = str(meta.get("space_version") or "v3.1").lower()
    is_v3_2 = space_version in {"v3.2", "v3_2", "3.2"}
    is_v3_1 = space_version in {"v3.1", "v3_1", "3.1"} or is_v3_2
    return space_version, is_v3_1, is_v3_2


def _validate_same_space(path: Path, *, expected: tuple[bool, bool], expected_label: str, option: str) -> None:
    if not path.exists():
        raise SystemExit(f"{option} checkpoint not found: {path}")
    space_version, is_v3_1, is_v3_2 = _space_flags(path)
    if (is_v3_1, is_v3_2) != expected:
        raise SystemExit(
            f"{option} space_version ({space_version!r}) does not match the primary "
            f"checkpoint space_version ({expected_label!r}). The obs/action constants "
            "are baked in globally, so all policy checkpoints must use the same space."
        )


def _newest_rust_source_mtime() -> float:
    roots = [REPO_ROOT / "src", REPO_ROOT / "Cargo.toml", REPO_ROOT / "Cargo.lock"]
    newest = 0.0
    for root in roots:
        if root.is_file():
            newest = max(newest, root.stat().st_mtime)
        elif root.is_dir():
            for path in root.rglob("*.rs"):
                if path.is_file():
                    newest = max(newest, path.stat().st_mtime)
    return newest


def _validate_feature_wheel_freshness(wheel: Path, *, needs_initial_candidates: bool) -> None:
    if not needs_initial_candidates:
        return
    newest = _newest_rust_source_mtime()
    if wheel.stat().st_mtime >= newest:
        return
    raise SystemExit(
        f"--candidate-policy requires an orbit_wars_rs wheel built after the "
        f"initial_candidate_actions Rust/PyO3 changes, but {wheel.name} is older "
        "than the current Rust sources. Rebuild the Linux/cp311 manylinux wheel, "
        "then rerun package_adv_2.py with the fresh --orbit-wars-rs-wheel."
    )


def main() -> None:
    repo = REPO_ROOT
    parser = argparse.ArgumentParser(description="Package a V3/V3.1 checkpoint with Rust-only V3.2 lookahead.")
    parser.add_argument("checkpoint_zip", type=Path, help="Path to the V3/V3.1 .zip checkpoint.")
    parser.add_argument(
        "--policy-4p",
        type=Path,
        default=None,
        help="Optional separate checkpoint .zip used only for 4-player games. If "
        "omitted, the primary checkpoint is used for both 2p and 4p. Must share the "
        "primary checkpoint's space_version.",
    )
    parser.add_argument(
        "--candidate-policy",
        type=Path,
        action="append",
        default=None,
        metavar="CHECKPOINT",
        help="Extra 2-player RL checkpoint used as an ordered first-action candidate "
        "after the primary checkpoint. Repeatable; order is preserved.",
    )
    parser.add_argument(
        "--candidate-policy-4p",
        type=Path,
        action="append",
        default=None,
        metavar="CHECKPOINT",
        help="Extra 4-player RL checkpoint used as an ordered first-action candidate "
        "after --policy-4p. Repeatable; order is preserved.",
    )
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
    parser.add_argument(
        "--num-candidates",
        type=int,
        nargs="+",
        default=None,
        metavar="K",
        help="Candidate count. Omit to derive per mode, pass one value for both modes, or two values: 2P then 4P.",
    )
    parser.add_argument("--num-rollouts", type=int, default=1)
    parser.add_argument(
        "--rollout-horizon",
        type=int,
        nargs="+",
        default=[50],
        metavar="N",
        help="Rollout horizon. Pass one value for both 2P/4P, or two values: 2P then 4P.",
    )
    parser.add_argument("--rollout-type", type=int, default=0)
    parser.add_argument("--mcts-seed", type=int, default=42)
    parser.add_argument(
        "--opponent-agent",
        type=str,
        nargs="+",
        default=["bleed_03h"],
        metavar="AGENT",
        help="Opponent/OpenNet agent. Pass one value for both 2P/4P, or two values: 2P then 4P.",
    )
    parser.add_argument(
        "--rollout-agent",
        "--rollout-rule",
        dest="rollout_agent",
        nargs="+",
        default=None,
        metavar="AGENT",
        help="Rule agent(s) used for future rollout simulation. Pass one comma-separated "
        "list for both modes, or two values: 2P then 4P.",
    )
    parser.add_argument(
        "--rollout-agents",
        type=str,
        nargs="+",
        default=None,
        help="Comma-separated rollout-agent list. Pass one value for both modes, or two values: 2P then 4P.",
    )
    parser.add_argument(
        "--rollout-aggregate",
        "--rollout-agg",
        choices=("min", "mean", "median", "max"),
        default="min",
        help="How to combine multiple rollout-system scores before applying --margin.",
    )
    parser.add_argument("--use-learned-value", action="store_true")
    parser.add_argument(
        "--immediate-value-weight",
        type=float,
        nargs="+",
        default=[0.35],
        metavar="W",
        help="Immediate value blend weight. Pass one value for both 2P/4P, or two values: 2P then 4P.",
    )
    parser.add_argument(
        "--candidate-rule-agent",
        "--rule",
        dest="candidate_rule_agent",
        nargs="+",
        default=None,
        metavar="AGENT",
        help="Rule agent injected as a ranked candidate after RL policy candidates. "
        "Pass one comma-separated list for both modes, or two values: 2P then 4P. "
        "Each rule/root candidate consumes one of --num-candidates.",
    )
    parser.add_argument(
        "--selection-margin",
        "--margin",
        type=float,
        nargs="+",
        default=[0.0],
        metavar="M",
        help="Sequential selection margin. Pass one value for both 2P/4P, or two values: 2P then 4P.",
    )
    parser.add_argument(
        "--use-maximum-selection",
        "--use-maximum",
        "--use-max",
        action="store_true",
        help="Compare candidate 0 against the best later candidate, instead of applying margin sequentially.",
    )
    parser.add_argument(
        "--evaluator",
        choices=("policy", "nn", "heu"),
        nargs="+",
        default=["policy"],
        metavar="MODE",
        help="Evaluator. Pass one value for both 2P/4P, or two values: 2P then 4P.",
    )
    parser.add_argument(
        "--value-checkpoint",
        type=Path,
        default=repo / "checkpoints_for_training" / "win_value_v32_bowwow_fresh_lr3e5_es.pt",
    )
    parser.add_argument(
        "--heuristic-profile",
        type=Path,
        default=repo / "archive" / "bowwow_fresh" / "advanced_eval_weights_es.json",
    )
    args = parser.parse_args()
    args.rollout_horizons = _pair_arg(args.rollout_horizon, name="--rollout-horizon")
    args.immediate_value_weights = _pair_arg(args.immediate_value_weight, name="--immediate-value-weight")
    args.selection_margins = _pair_arg(args.selection_margin, name="--selection-margin/--margin")
    args.evaluators = _pair_arg(args.evaluator, name="--evaluator")
    args.opponent_agents = _pair_arg(args.opponent_agent, name="--opponent-agent")

    rule_agent_pairs = _pair_agent_lists(
        args.candidate_rule_agent,
        name="--candidate-rule-agent/--rule",
        default_pair=([], []),
    )
    candidate_policies = [p.resolve() for p in (args.candidate_policy or [])]
    candidate_policies_4p_raw = [p.resolve() for p in (args.candidate_policy_4p or [])]
    required_candidates = (
        1 + len(candidate_policies) + len(rule_agent_pairs[0]),
        1 + len(candidate_policies_4p_raw) + len(rule_agent_pairs[1]),
    )
    if args.num_candidates is None:
        args.num_candidates = required_candidates
    else:
        args.num_candidates = _pair_arg(args.num_candidates, name="--num-candidates")
    if any(k <= 0 for k in args.num_candidates):
        raise SystemExit("--num-candidates must be > 0")
    if any(k < required for k, required in zip(args.num_candidates, required_candidates, strict=True)):
        raise SystemExit(
            "--num-candidates is smaller than the fixed RL/rule candidates for at least one mode: "
            f"required 2P/4P = {required_candidates}, got {args.num_candidates}"
        )
    rollout_values = args.rollout_agents if args.rollout_agents is not None else args.rollout_agent
    rollout_agent_pairs = _pair_agent_lists(
        rollout_values,
        name="--rollout-agent/--rollout-agents",
        default_pair=([args.opponent_agents[0]], [args.opponent_agents[1]]),
    )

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
    policy_kwargs = v3pkg._extract_policy_kwargs(v3pkg._read_checkpoint_data(ckpt))
    space_version, is_v3_1, is_v3_2 = _space_flags(ckpt)
    if args.use_learned_value and not is_v3_2:
        raise SystemExit("--use-learned-value requires a checkpoint with metadata space_version='v3.2'")
    if any(margin < 0.0 for margin in args.selection_margins):
        raise SystemExit("--selection-margin must be >= 0")
    if max(len(rollout_agent_pairs[0]), len(rollout_agent_pairs[1])) > 3:
        raise SystemExit("--rollout-agent/--rollout-agents supports at most 3 agents")

    expected_space = (is_v3_1, is_v3_2)
    candidate_policy_kwargs: list[dict] = []
    for path in candidate_policies:
        _validate_same_space(path, expected=expected_space, expected_label=space_version, option="--candidate-policy")
        candidate_policy_kwargs.append(v3pkg._extract_policy_kwargs(v3pkg._read_checkpoint_data(path)))

    policy_4p = None
    policy_4p_kwargs: dict = {}
    if args.policy_4p is not None:
        policy_4p = args.policy_4p.resolve()
        if not policy_4p.exists():
            raise SystemExit(f"--policy-4p checkpoint not found: {policy_4p}")
        _validate_same_space(policy_4p, expected=expected_space, expected_label=space_version, option="--policy-4p")
        policy_4p_kwargs = v3pkg._extract_policy_kwargs(v3pkg._read_checkpoint_data(policy_4p))

    candidate_policies_4p: list[Path] = []
    candidate_policy_4p_kwargs: list[dict] = []
    for candidate_4p in candidate_policies_4p_raw:
        _validate_same_space(
            candidate_4p,
            expected=expected_space,
            expected_label=space_version,
            option="--candidate-policy-4p",
        )
        candidate_policies_4p.append(candidate_4p)
        candidate_policy_4p_kwargs.append(v3pkg._extract_policy_kwargs(v3pkg._read_checkpoint_data(candidate_4p)))

    value_meta = {}
    if "nn" in args.evaluators:
        if not args.value_checkpoint.exists():
            raise SystemExit(f"value checkpoint not found: {args.value_checkpoint}")
        value_meta_path = args.value_checkpoint.with_suffix(args.value_checkpoint.suffix + ".meta.json")
        if not value_meta_path.exists():
            raise SystemExit(f"value checkpoint metadata not found: {value_meta_path}")
        value_meta = json.loads(value_meta_path.read_text(encoding="utf-8"))
    if "heu" in args.evaluators and not args.heuristic_profile.exists():
        raise SystemExit(f"heuristic profile not found: {args.heuristic_profile}")
    tag = _scenario_tag(args, is_v3_1)
    if is_v3_2:
        tag = tag.replace("_v3_1", "_v3_2")
    out_path = args.output.resolve() if args.output else (repo / "submissions" / f"{ckpt.stem}_{tag}.tar.gz").resolve()

    print(f"[package_adv_2] checkpoint       = {ckpt}")
    print(f"[package_adv_2] policy_4p        = {policy_4p or 'none (2p policy used for 4p)'}")
    print(f"[package_adv_2] output           = {out_path}")
    print(f"[package_adv_2] space_version    = {'v3.2' if is_v3_2 else ('v3.1' if is_v3_1 else 'v3')}")
    print(f"[package_adv_2] constants        = obs:{consts['V3_OBS_DIM']} planets:{consts['V3_MAX_NORMAL_PLANETS']}")
    print(f"[package_adv_2] candidates       = {args.num_candidates}")
    print(f"[package_adv_2] rollouts         = {args.num_rollouts}")
    print(f"[package_adv_2] horizon          = {args.rollout_horizons}")
    print(f"[package_adv_2] opponent_agent   = {args.opponent_agents}")
    print(f"[package_adv_2] rollout_agents   = {rollout_agent_pairs}")
    print(f"[package_adv_2] rollout_agg      = {args.rollout_aggregate}")
    print(f"[package_adv_2] learned_value    = {args.use_learned_value}")
    print(f"[package_adv_2] evaluator        = {args.evaluators}")
    print(f"[package_adv_2] candidate_policies = {candidate_policies or 'none'}")
    print(f"[package_adv_2] candidate_4p      = {candidate_policies_4p or 'none'}")
    print(f"[package_adv_2] candidate_rules  = {rule_agent_pairs if any(rule_agent_pairs) else 'none'}")
    print(f"[package_adv_2] margin           = {args.selection_margins}")
    print(f"[package_adv_2] use_maximum      = {args.use_maximum_selection}")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_adv2_"))
    try:
        pol_size = v2pkg._extract_policy(ckpt, stage / "policy.pth")
        print(f"[package_adv_2] extracted policy.pth ({pol_size:,} bytes)")
        policy_4p_filename = "policy_4p.pth"
        if policy_4p is not None:
            p4_size = v2pkg._extract_policy(policy_4p, stage / policy_4p_filename)
            print(f"[package_adv_2] extracted {policy_4p_filename} ({p4_size:,} bytes)")
        candidate_policy_filenames: list[str] = []
        for idx, candidate_policy in enumerate(candidate_policies):
            filename = f"candidate_policy_{idx}.pth"
            size = v2pkg._extract_policy(candidate_policy, stage / filename)
            candidate_policy_filenames.append(filename)
            print(f"[package_adv_2] extracted {filename} ({size:,} bytes)")
        candidate_policy_4p_filenames: list[str] = []
        for idx, candidate_4p in enumerate(candidate_policies_4p):
            filename = f"candidate_policy_4p_{idx}.pth"
            size = v2pkg._extract_policy(candidate_4p, stage / filename)
            candidate_policy_4p_filenames.append(filename)
            print(f"[package_adv_2] extracted {filename} ({size:,} bytes)")
        value_state_filename = "win_value.pt"
        heuristic_profile_filename = "heuristic_profile.json"
        if "nn" in args.evaluators:
            shutil.copy2(args.value_checkpoint, stage / value_state_filename)
            print(f"[package_adv_2] bundled {value_state_filename}")
        if "heu" in args.evaluators:
            shutil.copy2(args.heuristic_profile, stage / heuristic_profile_filename)
            print(f"[package_adv_2] bundled {heuristic_profile_filename}")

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
                wheel = wheel.resolve()
                _validate_feature_wheel_freshness(
                    wheel,
                    needs_initial_candidates=bool(candidate_policies or candidate_policies_4p),
                )
                rust_files = v3pkg._merge_orbit_wars_rs_from_wheel(wheel, stage)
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
            candidate_policy_kwargs=candidate_policy_kwargs,
            candidate_policy_filenames=candidate_policy_filenames,
            num_candidates=args.num_candidates,
            num_rollouts=args.num_rollouts,
            rollout_horizons=args.rollout_horizons,
            rollout_type=args.rollout_type,
            mcts_seed=args.mcts_seed,
            opponent_agents=args.opponent_agents,
            rollout_agent_pairs=rollout_agent_pairs,
            rollout_aggregate=args.rollout_aggregate,
            use_learned_value=args.use_learned_value,
            immediate_value_weights=args.immediate_value_weights,
            candidate_rule_agent_pairs=rule_agent_pairs,
            selection_margins=args.selection_margins,
            use_maximum_selection=args.use_maximum_selection,
            evaluators=args.evaluators,
            value_policy_kwargs=value_meta.get("policy_kwargs", {}),
            value_state_filename=value_state_filename,
            heuristic_profile_filename=heuristic_profile_filename,
            has_policy_4p=policy_4p is not None,
            policy_4p_kwargs=policy_4p_kwargs,
            policy_4p_filename=policy_4p_filename,
            candidate_policy_4p_kwargs=candidate_policy_4p_kwargs,
            candidate_policy_4p_filenames=candidate_policy_4p_filenames,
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
        if policy_4p is not None:
            expected.add(policy_4p_filename)
        expected.update(candidate_policy_filenames)
        expected.update(candidate_policy_4p_filenames)
        if "nn" in args.evaluators:
            expected.add(value_state_filename)
        if "heu" in args.evaluators:
            expected.add(heuristic_profile_filename)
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
