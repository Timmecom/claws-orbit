#!/usr/bin/env python3
"""Build Kaggle packages for V3.2 timing probes with 2p/4p routing.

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

_MAIN_TEMPLATE_FILENAME = "_main_template_adv_3.py"


def _render_main_adv_3(
    *,
    is_v3_1: bool,
    policy_kwargs: dict,
    num_candidates_2p: int,
    num_candidates_4p: int,
    num_rollouts: int,
    rollout_horizon_2p: int,
    rollout_horizon_4p: int,
    rollout_type: int,
    mcts_seed: int,
    opponent_agent_2p: str,
    opponent_agent_4p: str,
    rollout_agents: list,
    rollout_aggregate: str,
    use_learned_value: bool,
    immediate_value_weight_2p: float,
    immediate_value_weight_4p: float,
    candidate_rule_agents_2p: list,
    candidate_rule_agents_4p: list,
    selection_margin_2p: float,
    selection_margin_4p: float,
    evaluator_2p: str,
    evaluator_4p: str,
    value_policy_kwargs: dict,
    value_state_filename: str,
    heuristic_profile_filename_2p: str,
    heuristic_profile_filename_4p: str,
    has_policy_4p: bool,
    policy_4p_kwargs: dict,
    policy_4p_filename: str,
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
        "NUM_CANDIDATES_2P": num_candidates_2p,
        "NUM_CANDIDATES_4P": num_candidates_4p,
        "NUM_ROLLOUTS": num_rollouts,
        "ROLLOUT_HORIZON_2P": rollout_horizon_2p,
        "ROLLOUT_HORIZON_4P": rollout_horizon_4p,
        "ROLLOUT_TYPE": rollout_type,
        "MCTS_SEED": mcts_seed,
        "OPPONENT_AGENT_2P": opponent_agent_2p,
        "OPPONENT_AGENT_4P": opponent_agent_4p,
        "ROLLOUT_AGENT": list(rollout_agents),
        "ROLLOUT_AGGREGATE": rollout_aggregate,
        "USE_LEARNED_VALUE": use_learned_value,
        "IMMEDIATE_VALUE_WEIGHT_2P": immediate_value_weight_2p,
        "IMMEDIATE_VALUE_WEIGHT_4P": immediate_value_weight_4p,
        "CANDIDATE_RULE_AGENT_2P": list(candidate_rule_agents_2p),
        "CANDIDATE_RULE_AGENT_4P": list(candidate_rule_agents_4p),
        "SELECTION_MARGIN_2P": selection_margin_2p,
        "SELECTION_MARGIN_4P": selection_margin_4p,
        "EVALUATOR_2P": evaluator_2p,
        "EVALUATOR_4P": evaluator_4p,
        "VALUE_POLICY_KWARGS": value_policy_kwargs,
        "VALUE_STATE_FILENAME": value_state_filename,
        "HEURISTIC_PROFILE_FILENAME_2P": heuristic_profile_filename_2p,
        "HEURISTIC_PROFILE_FILENAME_4P": heuristic_profile_filename_4p,
        "HAS_POLICY_4P": has_policy_4p,
        "POLICY_KWARGS_4P": policy_4p_kwargs or {},
        "POLICY_4P_FILENAME": policy_4p_filename,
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
        f"adv3_k{'-'.join(str(v) for v in args.num_candidates)}"
        f"_x{args.num_rollouts}"
        f"_h{'-'.join(str(v) for v in args.rollout_horizon)}"
        f"_{'-'.join(args.opponent_agent)}"
        f"{value_tag}"
        f"_{version}"
    )


def _one_or_two(values: list, name: str) -> tuple:
    if len(values) == 1:
        return values[0], values[0]
    if len(values) == 2:
        return values[0], values[1]
    raise SystemExit(f"{name} accepts one value shared by 2p/4p, or two values: 2p then 4p")


def _split_rule_pairs(values: list[list[str]] | None) -> tuple[list[str], list[str]]:
    rules_2p: list[str] = []
    rules_4p: list[str] = []
    for pair in values or []:
        if len(pair) == 1:
            rules_2p.append(pair[0])
            rules_4p.append(pair[0])
        elif len(pair) == 2:
            rules_2p.append(pair[0])
            rules_4p.append(pair[1])
        else:
            raise SystemExit("--rule accepts one shared agent or two agents: 2p then 4p")
    return rules_2p, rules_4p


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
    parser.add_argument("--num-candidates", type=int, nargs="+", default=[5])
    parser.add_argument("--num-rollouts", type=int, default=1)
    parser.add_argument("--rollout-horizon", type=int, nargs="+", default=[50])
    parser.add_argument("--rollout-type", type=int, default=0)
    parser.add_argument("--mcts-seed", type=int, default=42)
    parser.add_argument("--opponent-agent", type=str, nargs="+", default=["bleed_03h"])
    parser.add_argument(
        "--rollout-agent",
        "--rollout-rule",
        dest="rollout_agent",
        action="append",
        default=None,
        metavar="AGENT",
        help="Rule agent used for future rollout simulation. Repeat up to 3 times; "
        "candidate scores are aggregated after all rollout systems are evaluated.",
    )
    parser.add_argument(
        "--rollout-agents",
        type=str,
        default=None,
        help="Comma-separated equivalent of repeating --rollout-agent.",
    )
    parser.add_argument(
        "--rollout-aggregate",
        "--rollout-agg",
        choices=("min", "mean", "median", "max"),
        default="min",
        help="How to combine multiple rollout-system scores before applying --margin.",
    )
    parser.add_argument("--use-learned-value", action="store_true")
    parser.add_argument("--immediate-value-weight", type=float, nargs="+", default=[0.35])
    parser.add_argument(
        "--candidate-rule-agent",
        "--rule",
        dest="candidate_rule_agent",
        action="append",
        nargs="+",
        default=None,
        metavar="AGENT",
        help="Rule agent injected as a ranked candidate right after the greedy move. "
        "Repeatable; one value is shared by 2p/4p, two values are 2p then 4p "
        "(e.g. --rule producer producer_conservative --rule penguin penguin_4p).",
    )
    parser.add_argument("--selection-margin", "--margin", type=float, nargs="+", default=[0.0])
    parser.add_argument("--evaluator", choices=("policy", "nn", "heu"), nargs="+", default=["policy"])
    parser.add_argument(
        "--value-checkpoint",
        type=Path,
        default=repo / "checkpoints_for_training" / "win_value_v32_bowwow_fresh_lr3e5_es.pt",
    )
    parser.add_argument(
        "--heuristic-profile",
        type=Path,
        nargs="+",
        default=[repo / "archive" / "bowwow_fresh" / "advanced_eval_weights_es.json"],
    )
    args = parser.parse_args()

    num_candidates_2p, num_candidates_4p = _one_or_two(args.num_candidates, "--num-candidates")
    rollout_horizon_2p, rollout_horizon_4p = _one_or_two(args.rollout_horizon, "--rollout-horizon")
    immediate_weight_2p, immediate_weight_4p = _one_or_two(args.immediate_value_weight, "--immediate-value-weight")
    opponent_agent_2p, opponent_agent_4p = _one_or_two(args.opponent_agent, "--opponent-agent")
    margin_2p, margin_4p = _one_or_two(args.selection_margin, "--margin")
    evaluator_2p, evaluator_4p = _one_or_two(args.evaluator, "--evaluator")
    heuristic_profile_2p, heuristic_profile_4p = _one_or_two(args.heuristic_profile, "--heuristic-profile")
    rule_agents_2p, rule_agents_4p = _split_rule_pairs(args.candidate_rule_agent)

    rollout_agents = []
    if args.rollout_agents:
        rollout_agents.extend(name.strip() for name in args.rollout_agents.split(","))
    rollout_agents.extend(name for name in (args.rollout_agent or []) if name)
    rollout_agents = [name for name in rollout_agents if name]
    if not rollout_agents:
        rollout_agents = [args.opponent_agent]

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
    if margin_2p < 0.0 or margin_4p < 0.0:
        raise SystemExit("--selection-margin must be >= 0")
    if len(rollout_agents) > 3:
        raise SystemExit("--rollout-agent/--rollout-agents supports at most 3 agents")

    policy_4p = None
    policy_4p_kwargs: dict = {}
    if args.policy_4p is not None:
        policy_4p = args.policy_4p.resolve()
        if not policy_4p.exists():
            raise SystemExit(f"--policy-4p checkpoint not found: {policy_4p}")
        meta_4p = v3pkg._read_meta(policy_4p)
        sv_4p = str(meta_4p.get("space_version") or "v3.1").lower()
        is_v3_2_4p = sv_4p in {"v3.2", "v3_2", "3.2"}
        is_v3_1_4p = sv_4p in {"v3.1", "v3_1", "3.1"} or is_v3_2_4p
        if (is_v3_1_4p, is_v3_2_4p) != (is_v3_1, is_v3_2):
            raise SystemExit(
                f"--policy-4p space_version ({sv_4p!r}) does not match the primary "
                f"checkpoint space_version ({space_version!r}). The obs/action "
                f"constants are baked in globally, so both checkpoints must use the "
                f"same space."
            )
        policy_4p_kwargs = v3pkg._extract_policy_kwargs(v3pkg._read_checkpoint_data(policy_4p))

    value_meta = {}
    if "nn" in {evaluator_2p, evaluator_4p}:
        if not args.value_checkpoint.exists():
            raise SystemExit(f"value checkpoint not found: {args.value_checkpoint}")
        value_meta_path = args.value_checkpoint.with_suffix(args.value_checkpoint.suffix + ".meta.json")
        if not value_meta_path.exists():
            raise SystemExit(f"value checkpoint metadata not found: {value_meta_path}")
        value_meta = json.loads(value_meta_path.read_text(encoding="utf-8"))
    for profile in {heuristic_profile_2p, heuristic_profile_4p}:
        if "heu" in {evaluator_2p, evaluator_4p} and not profile.exists():
            raise SystemExit(f"heuristic profile not found: {profile}")
    tag = _scenario_tag(args, is_v3_1)
    if is_v3_2:
        tag = tag.replace("_v3_1", "_v3_2")
    out_path = args.output.resolve() if args.output else (repo / "submissions" / f"{ckpt.stem}_{tag}.tar.gz").resolve()

    print(f"[package_adv_3] checkpoint       = {ckpt}")
    print(f"[package_adv_3] policy_4p        = {policy_4p or 'none (2p policy used for 4p)'}")
    print(f"[package_adv_3] output           = {out_path}")
    print(f"[package_adv_3] space_version    = {'v3.2' if is_v3_2 else ('v3.1' if is_v3_1 else 'v3')}")
    print(f"[package_adv_3] constants        = obs:{consts['V3_OBS_DIM']} planets:{consts['V3_MAX_NORMAL_PLANETS']}")
    print(f"[package_adv_3] candidates       = 2p:{num_candidates_2p} 4p:{num_candidates_4p}")
    print(f"[package_adv_3] rollouts         = {args.num_rollouts}")
    print(f"[package_adv_3] horizon          = 2p:{rollout_horizon_2p} 4p:{rollout_horizon_4p}")
    print(f"[package_adv_3] opponent_agent   = 2p:{opponent_agent_2p} 4p:{opponent_agent_4p}")
    print(f"[package_adv_3] rollout_agents   = {rollout_agents}")
    print(f"[package_adv_3] rollout_agg      = {args.rollout_aggregate}")
    print(f"[package_adv_3] learned_value    = {args.use_learned_value}")
    print(f"[package_adv_3] evaluator        = 2p:{evaluator_2p} 4p:{evaluator_4p}")
    print(f"[package_adv_3] heuristic        = 2p:{heuristic_profile_2p} 4p:{heuristic_profile_4p}")
    print(f"[package_adv_3] candidate_rules  = 2p:{rule_agents_2p or 'none'} 4p:{rule_agents_4p or 'none'}")
    print(f"[package_adv_3] margin           = 2p:{margin_2p} 4p:{margin_4p}")

    stage = Path(tempfile.mkdtemp(prefix="kaggle_pkg_adv2_"))
    try:
        pol_size = v2pkg._extract_policy(ckpt, stage / "policy.pth")
        print(f"[package_adv_3] extracted policy.pth ({pol_size:,} bytes)")
        policy_4p_filename = "policy_4p.pth"
        if policy_4p is not None:
            p4_size = v2pkg._extract_policy(policy_4p, stage / policy_4p_filename)
            print(f"[package_adv_3] extracted {policy_4p_filename} ({p4_size:,} bytes)")
        value_state_filename = "win_value.pt"
        heuristic_profile_2p_filename = "heuristic_profile_2p.json"
        heuristic_profile_4p_filename = "heuristic_profile_4p.json"
        if "nn" in {evaluator_2p, evaluator_4p}:
            shutil.copy2(args.value_checkpoint, stage / value_state_filename)
            print(f"[package_adv_3] bundled {value_state_filename}")
        if "heu" in {evaluator_2p, evaluator_4p}:
            shutil.copy2(heuristic_profile_2p, stage / heuristic_profile_2p_filename)
            shutil.copy2(heuristic_profile_4p, stage / heuristic_profile_4p_filename)
            print(f"[package_adv_3] bundled heuristic profiles")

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
        print(f"[package_adv_3] generated envs/orbit_env.py ({len(bundled):,} chars)")

        sb4_files = v2pkg._copy_sb4(args.sb4_src, stage / "sb4")
        print(f"[package_adv_3] copied sb4/ ({sb4_files} files)")

        gym_files = v2pkg._extract_gymnasium(args.sample_tar, stage)
        print(f"[package_adv_3] extracted gymnasium/ ({gym_files} files)")

        if args.orbit_wars_rs_wheel:
            for wheel in args.orbit_wars_rs_wheel:
                rust_files = v3pkg._merge_orbit_wars_rs_from_wheel(wheel.resolve(), stage)
                print(f"[package_adv_3] bundled orbit_wars_rs/ from Linux wheel {wheel.name} ({rust_files} files total)")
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
            print(f"[package_adv_3] bundled orbit_wars_rs/ ({rust_files} files)")

        main_src = _render_main_adv_3(
            is_v3_1=is_v3_1,
            policy_kwargs=policy_kwargs,
            num_candidates_2p=num_candidates_2p,
            num_candidates_4p=num_candidates_4p,
            num_rollouts=args.num_rollouts,
            rollout_horizon_2p=rollout_horizon_2p,
            rollout_horizon_4p=rollout_horizon_4p,
            rollout_type=args.rollout_type,
            mcts_seed=args.mcts_seed,
            opponent_agent_2p=opponent_agent_2p,
            opponent_agent_4p=opponent_agent_4p,
            rollout_agents=rollout_agents,
            rollout_aggregate=args.rollout_aggregate,
            use_learned_value=args.use_learned_value,
            immediate_value_weight_2p=immediate_weight_2p,
            immediate_value_weight_4p=immediate_weight_4p,
            candidate_rule_agents_2p=rule_agents_2p,
            candidate_rule_agents_4p=rule_agents_4p,
            selection_margin_2p=margin_2p,
            selection_margin_4p=margin_4p,
            evaluator_2p=evaluator_2p,
            evaluator_4p=evaluator_4p,
            value_policy_kwargs=value_meta.get("policy_kwargs", {}),
            value_state_filename=value_state_filename,
            heuristic_profile_filename_2p=heuristic_profile_2p_filename,
            heuristic_profile_filename_4p=heuristic_profile_4p_filename,
            has_policy_4p=policy_4p is not None,
            policy_4p_kwargs=policy_4p_kwargs,
            policy_4p_filename=policy_4p_filename,
        )
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package_adv_3] generated main.py ({len(main_src):,} chars)")

        if not args.no_sanity:
            v2pkg._import_sanity_check(stage)
            print("[package_adv_3] sanity import OK")
        else:
            print("[package_adv_3] sanity import SKIPPED (--no-sanity)")

        n_members, size = v2pkg._make_tar(stage, out_path)
        print(f"[package_adv_3] wrote {out_path}")
        print(f"[package_adv_3]   size    = {size:,} bytes")
        print(f"[package_adv_3]   members = {n_members}")

        with tarfile.open(out_path, "r:gz") as tf:
            top = {m.name.split("/")[1] for m in tf.getmembers() if m.name.startswith("./") and len(m.name.split("/")) > 1}
        expected = {"main.py", "policy.pth", "envs", "gymnasium", "sb4", "orbit_wars_rs"}
        if policy_4p is not None:
            expected.add(policy_4p_filename)
        if "nn" in {evaluator_2p, evaluator_4p}:
            expected.add(value_state_filename)
        if "heu" in {evaluator_2p, evaluator_4p}:
            expected.add(heuristic_profile_2p_filename)
            expected.add(heuristic_profile_4p_filename)
        missing = expected - top
        if missing:
            raise SystemExit(f"tarball is missing expected entries: {missing}")
        print(f"[package_adv_3] tarball top-level: {sorted(top)}")
        print("[package_adv_3] OK")
    finally:
        if args.keep_build:
            print(f"[package_adv_3] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
