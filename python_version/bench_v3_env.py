"""
bench_v3_env.py -- V3 environment and wrapper throughput probes.

Examples:
    python python_version/bench_v3_env.py native
    python python_version/bench_v3_env.py native_v2
    python python_version/bench_v3_env.py rust_random_fused
    python python_version/bench_v3_env.py vecenv --opponent rust_random
    python python_version/bench_v3_env.py components
    python python_version/bench_v3_env.py profile vecenv
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import statistics
import subprocess
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

orbit_wars_rs = ensure_orbit_wars_rs()
missing = [
    name
    for name in ("VectorizedOrbitWarsV3", "V3_OBS_DIM", "V3_ACTION_DIM")
    if not hasattr(orbit_wars_rs, name)
]
if missing:
    raise RuntimeError(
        "Imported orbit_wars_rs does not expose V3 symbols "
        f"{missing}. Rebuild/install with `.venv\\Scripts\\python.exe -m maturin develop --release`."
    )

import numpy as np

from orbit_env_v3 import RustOrbitWarsVecEnvV3, RustRuleOpponent, V3_MAX_NORMAL_PLANETS


SEED = 42
V3_RULE_AGENTS = (
    "greedy_expand",
    "pressure",
    "bleed_basic",
    "bleed_mid",
    "bleed_03b",
    "bleed_advanced",
    "bleed_03h",
)
V3_RULE_MATRIX = ("noop", "rust_random", *V3_RULE_AGENTS)
RESULTS_DIR = ROOT / "bench_results" / "v3"
RESULTS_JSONL = RESULTS_DIR / "bench_v3_env_history.jsonl"
COMPONENT_KEYS = (
    "compute_v3_step_caches_ns",
    "cache_base_ns",
    "cache_partition_ns",
    "cache_aggregate_ns",
    "cache_centroid_ns",
    "cache_feature_matrix_ns",
    "cache_threat_cache_ns",
    "cache_global_threat_ns",
    "cache_pair_pressure_ns",
    "cache_quadrant_summary_ns",
    "cache_expansion_ns",
    "compute_v3_step_caches_no_expansions_ns",
    "compute_v3_step_caches_for_player_ns",
    "compute_v3_expansions_all_est_ns",
    "compute_v3_expansions_one_est_ns",
    "write_v3_observation_ns",
    "write_v3_observation_v2_backed_ns",
    "compile_v3_action_row_ns",
    "fill_random_v3_opp_actions_ns",
    "env_step_noop_ns",
)
STATE_KEYS = (
    "fleet_count",
    "planet_count",
    "comet_count",
    "active_player_count",
    "avg_owned_planets",
    "step_count",
    "expansion_candidate_count",
)
MATH_COUNTER_KEYS = (
    "math_sqrt_calls_est",
    "math_ln_calls_est",
    "math_powf_calls_est",
    "math_atan2_calls_est",
    "math_sincos_calls_est",
    "planet_pair_scans_est",
    "fleet_scans_est",
    "expansion_route_solves",
    "expansion_sort_comparisons",
)


def git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--short"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return commit, dirty
    except Exception:
        return "unknown", True


def parse_value(raw: str) -> object:
    if raw in {"True", "False"}:
        return raw == "True"
    try:
        if any(ch in raw for ch in ".eE"):
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def parse_bench_line(line: str) -> dict[str, object]:
    parts = [part.strip() for part in line.strip().split(",") if part.strip()]
    if not parts:
        return {}
    label = parts[0]
    start = 1
    if len(parts) > 1 and "=" not in parts[1]:
        label = f"{parts[0]}[{parts[1]}]"
        start = 2
    row: dict[str, object] = {"label": label}
    if "[" in label and label.endswith("]"):
        row["group"] = label.split("[", 1)[0]
        row["name"] = label.split("[", 1)[1][:-1]
    else:
        row["group"] = label
    for part in parts[start:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        row[key] = parse_value(value)
    return row


def append_history(lines: list[str], command: str, run_label: str, validity: str, notes: str) -> int:
    commit, dirty = git_state()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    count = 0
    with RESULTS_JSONL.open("a", encoding="utf-8") as fh:
        for line in lines:
            row = parse_bench_line(line)
            if not row:
                continue
            row.update(
                {
                    "timestamp": ts,
                    "command": command,
                    "run_label": run_label,
                    "git_commit": commit,
                    "git_dirty": dirty,
                    "validity": validity,
                    "notes": notes,
                }
            )
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count


def run_and_maybe_record(
    fn: Callable[[], None],
    *,
    record: bool,
    command: str,
    run_label: str,
    validity: str,
    notes: str,
) -> None:
    if not record:
        fn()
        return
    stream = io.StringIO()
    with redirect_stdout(stream):
        fn()
    text = stream.getvalue()
    print(text, end="")
    rows = append_history(text.splitlines(), command, run_label, validity, notes)
    print(f"history,rows={rows},path={RESULTS_JSONL}")


def print_history_report(limit: int = 12) -> None:
    if not RESULTS_JSONL.exists():
        print(f"history_report,path={RESULTS_JSONL},rows=0")
        return
    rows: list[dict[str, object]] = []
    with RESULTS_JSONL.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "fps" in row or "per_iter_us" in row:
                rows.append(row)
    print(f"history_report,path={RESULTS_JSONL},rows={len(rows)}")
    if not rows:
        return
    latest_by_label: dict[str, dict[str, object]] = {}
    first_by_label: dict[str, dict[str, object]] = {}
    for row in rows:
        label = str(row.get("label", row.get("group", "?")))
        if "envs" in row or "players" in row:
            label = f"{label}|envs={row.get('envs', '?')}|players={row.get('players', '?')}"
        first_by_label.setdefault(label, row)
        latest_by_label[label] = row
    for label in sorted(latest_by_label)[-limit:]:
        first = first_by_label[label]
        latest = latest_by_label[label]
        metric = "fps" if "fps" in latest else "per_iter_us"
        first_v = float(first.get(metric, 0.0) or 0.0)
        latest_v = float(latest.get(metric, 0.0) or 0.0)
        if metric == "fps":
            delta = ((latest_v / first_v) - 1.0) * 100.0 if first_v > 0 else 0.0
            print(f"history_delta,{label},{metric}_first={first_v:.3f},{metric}_latest={latest_v:.3f},delta_pct={delta:.1f}")
        else:
            delta = (1.0 - latest_v / first_v) * 100.0 if first_v > 0 else 0.0
            print(f"history_delta,{label},{metric}_first={first_v:.3f},{metric}_latest={latest_v:.3f},faster_pct={delta:.1f}")


def fmt(label: str, *, num_envs: int, steps: int, players: int, seconds: float, extra: str = "") -> str:
    suffix = f",{extra}" if extra else ""
    return (
        f"{label},envs={num_envs},steps={steps},players={players},"
        f"fps={num_envs * steps / seconds:.0f},batch_ms={seconds * 1000.0 / steps:.3f}{suffix}"
    )


def stats_extra(result: object | None, total_steps: int) -> str:
    if not result or not hasattr(result, "get"):
        return ""
    fields = []
    for key in (
        "actions_per_step",
        "fleets_avg",
        "fleets_max",
        "owned_planets_avg",
        "done_rate",
        "reset_count",
        "step_count_avg",
    ):
        if key in result:
            value = result[key]
            if isinstance(value, float):
                fields.append(f"{key}={value:.3f}")
            else:
                fields.append(f"{key}={value}")
    if "generated_actions" in result:
        fields.append(f"generated_actions_total={int(result['generated_actions']) * total_steps}")
    return ",".join(fields)


def timed_repeats(fn: Callable[[], object | None], repeats: int) -> tuple[float, float, float, object | None]:
    samples: list[float] = []
    last: object | None = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), min(samples), max(samples), last


def fmt_repeats(
    label: str,
    *,
    num_envs: int,
    steps: int,
    players: int,
    median_seconds: float,
    min_seconds: float,
    max_seconds: float,
    extra: str = "",
) -> str:
    suffix = f",{extra}" if extra else ""
    return (
        f"{label},envs={num_envs},steps={steps},players={players},"
        f"fps={num_envs * steps / median_seconds:.0f},"
        f"batch_ms={median_seconds * 1000.0 / steps:.3f},"
        f"median_ms={median_seconds * 1000.0:.3f},"
        f"min_ms={min_seconds * 1000.0:.3f},max_ms={max_seconds * 1000.0:.3f}{suffix}"
    )


def learner_rows(num_envs: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((num_envs,), dtype=np.int64),
        np.zeros((num_envs,), dtype=np.int64),
    )


def bench_native(num_envs: int, steps: int, players: int, return_v2: bool) -> None:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, True)
    actions = np.zeros((num_envs, players, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    learners, resets = learner_rows(num_envs)
    env.reset_learners(learners, return_v2)
    for _ in range(5):
        env.step_compile_train_seated(actions, learners, resets, return_v2)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step_compile_train_seated(actions, learners, resets, return_v2)
    dt = time.perf_counter() - t0
    label = "native_v2" if return_v2 else "native"
    print(fmt(label, num_envs=num_envs, steps=steps, players=players, seconds=dt))


def bench_random_sample(num_envs: int, steps: int, players: int) -> None:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, True)
    learners, _ = learner_rows(num_envs)
    env.reset_learners(learners, False)
    for _ in range(5):
        env.sample_random_opponent_actions_seated(learners)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.sample_random_opponent_actions_seated(learners)
    dt = time.perf_counter() - t0
    print(fmt("random_sample", num_envs=num_envs, steps=steps, players=players, seconds=dt))


def bench_direct_noop(num_envs: int, steps: int, players: int, return_opp_obs: bool, repeats: int, auto_reset: bool = True, label: str = "direct_noop") -> None:
    def run_once() -> object:
        env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, auto_reset)
        actions = np.zeros((num_envs, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        learners, resets = learner_rows(num_envs)
        env.reset_learners(learners, False)
        for _ in range(5):
            env.step_compile_train_seated_with_noop_opponents(actions, learners, resets, return_opp_obs)
        result = None
        for _ in range(steps):
            result = env.step_compile_train_seated_with_noop_opponents(actions, learners, resets, return_opp_obs)
        return result

    median_s, min_s, max_s, result = timed_repeats(run_once, repeats)
    extra = ",".join(filter(None, [f"return_opp_obs={return_opp_obs}", stats_extra(result, steps)]))
    print(fmt_repeats(label, num_envs=num_envs, steps=steps, players=players, median_seconds=median_s, min_seconds=min_s, max_seconds=max_s, extra=extra))


def bench_rust_random_fused(num_envs: int, steps: int, players: int, return_opp_obs: bool, repeats: int = 1, auto_reset: bool = True) -> None:
    def run_once() -> object:
        env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, auto_reset)
        actions = np.zeros((num_envs, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        learners, resets = learner_rows(num_envs)
        env.reset_learners(learners, False)
        for _ in range(5):
            env.step_compile_train_seated_with_random_opponents(actions, learners, resets, return_opp_obs)
        result = None
        for _ in range(steps):
            result = env.step_compile_train_seated_with_random_opponents(actions, learners, resets, return_opp_obs)
        return result

    median_s, min_s, max_s, result = timed_repeats(run_once, repeats)
    extra = ",".join(filter(None, [f"return_opp_obs={return_opp_obs}", stats_extra(result, steps)]))
    print(fmt_repeats("rust_random_fused", num_envs=num_envs, steps=steps, players=players, median_seconds=median_s, min_seconds=min_s, max_seconds=max_s, extra=extra))


def bench_rust_random_fused_legacy(num_envs: int, steps: int, players: int, return_opp_obs: bool) -> None:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, True)
    actions = np.zeros((num_envs, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    learners, resets = learner_rows(num_envs)
    env.reset_learners(learners, False)
    for _ in range(5):
        env.step_compile_train_seated_with_random_opponents(actions, learners, resets, return_opp_obs)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step_compile_train_seated_with_random_opponents(actions, learners, resets, return_opp_obs)
    dt = time.perf_counter() - t0
    print(fmt("rust_random_fused", num_envs=num_envs, steps=steps, players=players, seconds=dt, extra=f"return_opp_obs={return_opp_obs}"))


def bench_rule(num_envs: int, steps: int, players: int, rule: str, return_opp_obs: bool, repeats: int = 1, auto_reset: bool = True) -> None:
    def run_once() -> object:
        env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, auto_reset)
        actions = np.zeros((num_envs, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        learners, resets = learner_rows(num_envs)
        env.reset_learners(learners, False)
        for _ in range(5):
            env.step_compile_train_seated_with_rule_opponents(actions, learners, rule, resets, return_opp_obs)
        result = None
        for _ in range(steps):
            result = env.step_compile_train_seated_with_rule_opponents(actions, learners, rule, resets, return_opp_obs)
        return result

    median_s, min_s, max_s, result = timed_repeats(run_once, repeats)
    extra = ",".join(filter(None, [f"return_opp_obs={return_opp_obs}", stats_extra(result, steps)]))
    print(fmt_repeats(f"rule_live[{rule}]", num_envs=num_envs, steps=steps, players=players, median_seconds=median_s, min_seconds=min_s, max_seconds=max_s, extra=extra))


def bench_vecenv(num_envs: int, steps: int, players: int, opponent: str, minimal_infos: bool) -> None:
    if opponent.startswith("rust_rule:"):
        opponent_fn = RustRuleOpponent(opponent.split(":", 1)[1])
    else:
        opponent_fn = opponent
    vec = RustOrbitWarsVecEnvV3(
        num_envs,
        players,
        opponent_fn=opponent_fn,
        seed=SEED,
        auto_reset=True,
        minimal_infos=minimal_infos,
    )
    actions = np.zeros((num_envs, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
    vec.reset()
    for _ in range(5):
        vec.step_async(actions)
        vec.step_wait()
    t0 = time.perf_counter()
    for _ in range(steps):
        vec.step_async(actions)
        vec.step_wait()
    dt = time.perf_counter() - t0
    print(fmt(f"vecenv[{opponent}]", num_envs=num_envs, steps=steps, players=players, seconds=dt, extra=f"minimal_infos={minimal_infos}"))


def component_result(num_envs: int, steps: int, players: int, *, live: bool, warmup_steps: int) -> dict[str, object]:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, True)
    if live:
        actions = np.zeros((num_envs, V3_MAX_NORMAL_PLANETS, 3), dtype=np.float32)
        learners, resets = learner_rows(num_envs)
        env.reset_learners(learners, False)
        for _ in range(warmup_steps):
            env.step_compile_train_seated_with_random_opponents(actions, learners, resets, False)
    else:
        env.reset_learners(np.zeros((num_envs,), dtype=np.int64), False)
    return env.debug_bench_v3_components(steps, 0, 0)


def print_component_result(prefix: str, result: dict[str, object], *, warmup_steps: int | None = None) -> None:
    iters = int(result["iters"])
    extra = f",warmup_steps={warmup_steps}" if warmup_steps is not None else ""
    for key in COMPONENT_KEYS:
        if key not in result:
            continue
        ns = int(result[key])
        print(f"{prefix},{key[:-3]},iters={iters},total_ms={ns / 1e6:.3f},per_iter_us={ns / iters / 1000.0:.3f}{extra}")
    counters = ",".join(f"{key}={result[key]}" for key in STATE_KEYS if key in result)
    print(f"state{'_live' if prefix == 'component_live' else ''},{counters}{extra}")
    math_counters = ",".join(f"{key}={result[key]}" for key in MATH_COUNTER_KEYS if key in result)
    print(f"math_counters{'_live' if prefix == 'component_live' else ''},{math_counters}{extra}")


def bench_components(num_envs: int, steps: int, players: int) -> None:
    result = component_result(num_envs, steps, players, live=False, warmup_steps=0)
    print_component_result("component", result)


def bench_components_live(num_envs: int, steps: int, players: int, warmup_steps: int) -> None:
    result = component_result(num_envs, steps, players, live=True, warmup_steps=warmup_steps)
    print_component_result("component_live", result, warmup_steps=warmup_steps)


def bench_components_median(
    num_envs: int,
    steps: int,
    players: int,
    repeats: int,
    *,
    live: bool,
    warmup_steps: int,
) -> None:
    rows: dict[str, list[float]] = {key: [] for key in COMPONENT_KEYS}
    last_result: dict[str, object] | None = None
    for repeat_index in range(repeats):
        result = component_result(num_envs, steps, players, live=live, warmup_steps=warmup_steps)
        last_result = result
        iters = int(result["iters"])
        prefix = "component_live_repeat" if live else "component_repeat"
        for key in COMPONENT_KEYS:
            if key not in result:
                continue
            per_iter_us = int(result[key]) / iters / 1000.0
            rows[key].append(per_iter_us)
            print(
                f"{prefix},{key[:-3]},repeat_index={repeat_index + 1},repeat_count={repeats},"
                f"iters={iters},per_iter_us={per_iter_us:.3f}"
            )
    prefix = "component_live_median" if live else "component_median"
    for key, values in rows.items():
        if not values:
            continue
        med = statistics.median(values)
        mn = min(values)
        mx = max(values)
        stdev = statistics.stdev(values) if len(values) > 1 else 0.0
        print(
            f"{prefix},{key[:-3]},repeat_count={repeats},iters={steps},"
            f"per_iter_us={med:.3f},median={med:.3f},min={mn:.3f},max={mx:.3f},stdev={stdev:.3f}"
        )
    if last_result is not None:
        state_prefix = "state_live_median" if live else "state_median"
        counters = ",".join(f"{key}={last_result[key]}" for key in STATE_KEYS if key in last_result)
        warmup = f",warmup_steps={warmup_steps}" if live else ""
        print(f"{state_prefix},repeat_count={repeats}{warmup},{counters}")



def bench_rule_isolated(num_envs: int, steps: int, players: int, rule: str) -> None:
    env = orbit_wars_rs.VectorizedOrbitWarsV3(num_envs, players, SEED, True)
    learners, _ = learner_rows(num_envs)
    env.reset_learners(learners, False)
    total_ns = 0
    total_actions = 0
    for env_idx in range(num_envs):
        for player_id in range(players):
            result = env.debug_bench_v3_rule_agent(rule, steps, env_idx, player_id)
            total_ns += int(result["rule_agent_act_ns"])
            total_actions += int(result["total_actions"])
    seconds = total_ns / 1e9
    calls = num_envs * players * steps
    print(
        f"rule_isolated[{rule}],envs={num_envs},steps={steps},players={players},"
        f"calls={calls},calls_per_s={calls / seconds:.0f},per_call_us={seconds * 1e6 / calls:.3f},"
        f"avg_actions={total_actions / max(calls, 1):.3f}"
    )


def bench_rules_isolated_fixed_state(num_envs: int, steps: int, players: int) -> None:
    for rule in V3_RULE_AGENTS:
        bench_rule_isolated(num_envs, steps, players, rule)


def bench_rules_fused_fixed_actions(num_envs: int, steps: int, players: int, return_opp_obs: bool, repeats: int, auto_reset: bool) -> None:
    # Same direct Rust stepping machinery for every row, with all opponent buffers empty.
    # This is intentionally rule-independent: it isolates physics/reward/obs cost from rule decisions.
    for name in V3_RULE_MATRIX:
        bench_direct_noop(num_envs, steps, players, return_opp_obs, repeats, auto_reset, label=f"fixed_actions[{name}]")


def bench_rules_fused_live(num_envs: int, steps: int, players: int, return_opp_obs: bool, repeats: int, auto_reset: bool) -> None:
    for name in V3_RULE_MATRIX:
        if name == "noop":
            bench_direct_noop(num_envs, steps, players, return_opp_obs, repeats, auto_reset)
        elif name == "rust_random":
            bench_rust_random_fused(num_envs, steps, players, return_opp_obs, repeats, auto_reset)
        else:
            bench_rule(num_envs, steps, players, name, return_opp_obs, repeats, auto_reset)


def bench_vecenv_matrix(num_envs: int, steps: int, players: int, minimal_infos: bool) -> None:
    for opponent in ("noop", "rust_random", "rust_rule:greedy_expand", "rust_rule:pressure", "rust_rule:bleed_03h"):
        bench_vecenv(num_envs, steps, players, opponent, minimal_infos)


def bench_rules_matrix(
    num_envs: int,
    steps: int,
    players: int,
    minimal_infos: bool,
    return_opp_obs: bool,
    measurement: str,
    repeats: int,
    auto_reset: bool,
) -> None:
    if measurement == "decision":
        bench_rules_isolated_fixed_state(num_envs, max(1, steps), players)
    elif measurement == "fixed_actions":
        bench_rules_fused_fixed_actions(num_envs, steps, players, return_opp_obs, repeats, auto_reset)
    elif measurement == "live":
        bench_rules_fused_live(num_envs, steps, players, return_opp_obs, repeats, auto_reset)
    elif measurement == "vecenv":
        bench_vecenv_matrix(num_envs, steps, players, minimal_infos)
    else:
        raise SystemExit(f"Unknown measurement {measurement!r}")


def bench_rules_sweep(num_envs: int, steps: int, minimal_infos: bool, return_opp_obs: bool, measurement: str, repeats: int, auto_reset: bool) -> None:
    for players in (2, 4):
        bench_rules_matrix(num_envs, steps, players, minimal_infos, return_opp_obs, measurement, repeats, auto_reset)
    for n in (64, 128, 256, 512):
        bench_rules_matrix(n, max(16, steps // 4), 4, minimal_infos, return_opp_obs, measurement, repeats, auto_reset)


def bench_canonical_suite() -> None:
    bench_components(128, 256, 4)
    bench_components_live(128, 128, 4, 64)
    bench_direct_noop(128, 512, 4, False, 5, True)
    bench_rust_random_fused(128, 512, 4, False, 5, True)
    bench_rules_fused_live(64, 128, 4, False, 3, True)


def profile(fn: Callable[[], None]) -> None:
    prof = cProfile.Profile()
    prof.enable()
    fn()
    prof.disable()
    stream = io.StringIO()
    pstats.Stats(prof, stream=stream).sort_stats("cumulative").print_stats(40)
    print(stream.getvalue())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark V3 Orbit Wars env paths")
    parser.add_argument("mode", nargs="?", default="vecenv")
    parser.add_argument("target", nargs="?", default="vecenv")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--opponent", type=str, default="rust_random")
    parser.add_argument("--rule", type=str, default="greedy_expand")
    parser.add_argument("--minimal-infos", action="store_true")
    parser.add_argument("--return-opp-obs", action="store_true")
    parser.add_argument("--auto-reset", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--same-seed-per-rule", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--measurement", choices=("decision", "fixed_actions", "live", "vecenv"), default="live")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--live-warmup-steps", type=int, default=64)
    parser.add_argument("--record", action="store_true", help="append parsed benchmark rows to bench_results/v3 JSONL history")
    parser.add_argument("--run-label", type=str, default="manual", help="label stored with --record benchmark rows")
    parser.add_argument("--validity", choices=("clean", "noisy", "unknown"), default="unknown", help="benchmark validity metadata for --record rows")
    parser.add_argument("--notes", type=str, default="", help="free-form benchmark note stored with --record rows")
    parser.add_argument("--history-limit", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    modes: dict[str, Callable[[], None]] = {
        "native": lambda: bench_native(args.num_envs, args.steps, args.players, False),
        "native_v2": lambda: bench_native(args.num_envs, args.steps, args.players, True),
        "random_sample": lambda: bench_random_sample(args.num_envs, args.steps, args.players),
        "direct_noop": lambda: bench_direct_noop(args.num_envs, args.steps, args.players, args.return_opp_obs, args.repeats, args.auto_reset),
        "rust_random_fused": lambda: bench_rust_random_fused(args.num_envs, args.steps, args.players, args.return_opp_obs, args.repeats, args.auto_reset),
        "rule": lambda: bench_rule(args.num_envs, args.steps, args.players, args.rule, args.return_opp_obs, args.repeats, args.auto_reset),
        "vecenv": lambda: bench_vecenv(args.num_envs, args.steps, args.players, args.opponent, args.minimal_infos),
        "components": lambda: bench_components(args.num_envs, args.steps, args.players),
        "components_live": lambda: bench_components_live(args.num_envs, args.steps, args.players, args.live_warmup_steps),
        "components_median": lambda: bench_components_median(args.num_envs, args.steps, args.players, args.repeats, live=False, warmup_steps=0),
        "components_live_median": lambda: bench_components_median(args.num_envs, args.steps, args.players, args.repeats, live=True, warmup_steps=args.live_warmup_steps),
        "rule_isolated": lambda: bench_rule_isolated(args.num_envs, args.steps, args.players, args.rule),
        "rules_isolated_fixed_state": lambda: bench_rules_isolated_fixed_state(args.num_envs, args.steps, args.players),
        "rules_fused_fixed_actions": lambda: bench_rules_fused_fixed_actions(args.num_envs, args.steps, args.players, args.return_opp_obs, args.repeats, args.auto_reset),
        "rules_fused_live": lambda: bench_rules_fused_live(args.num_envs, args.steps, args.players, args.return_opp_obs, args.repeats, args.auto_reset),
        "vecenv_matrix": lambda: bench_vecenv_matrix(args.num_envs, args.steps, args.players, args.minimal_infos),
        "rules": lambda: bench_rules_matrix(args.num_envs, args.steps, args.players, args.minimal_infos, args.return_opp_obs, args.measurement, args.repeats, args.auto_reset),
        "rules_matrix": lambda: bench_rules_matrix(args.num_envs, args.steps, args.players, args.minimal_infos, args.return_opp_obs, args.measurement, args.repeats, args.auto_reset),
        "rules_sweep": lambda: bench_rules_sweep(args.num_envs, args.steps, args.minimal_infos, args.return_opp_obs, args.measurement, args.repeats, args.auto_reset),
        "canonical_suite": bench_canonical_suite,
        "history_report": lambda: print_history_report(args.history_limit),
        "sweep_envs": lambda: [
            bench_vecenv(n, max(25, args.steps // 4), args.players, args.opponent, args.minimal_infos)
            for n in (32, 64, 128, 256, 512, 1024)
        ],
        "sweep_players": lambda: [
            bench_vecenv(args.num_envs, args.steps, players, args.opponent, args.minimal_infos)
            for players in (2, 4)
        ],
    }
    if args.mode == "profile":
        fn = modes.get(args.target)
        if fn is None:
            raise SystemExit(f"Unknown profile target {args.target!r}")
        profile(fn)
        return 0
    fn = modes.get(args.mode)
    if fn is None:
        raise SystemExit(f"Unknown mode {args.mode!r}; choose one of {', '.join(sorted(modes))}")
    command = " ".join(sys.argv)
    run_and_maybe_record(
        fn,
        record=args.record,
        command=command,
        run_label=args.run_label,
        validity=args.validity,
        notes=args.notes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
