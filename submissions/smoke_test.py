"""submissions/smoke_test.py — Mimic Kaggle as closely as possible.

The single most important thing this script does is **prevent warm starts**.
Kaggle spawns a fresh container with a cold page cache for every game; if
your local smoke test re-uses an already-warm Python process you cannot
trust the timing it reports (GUIDE2.md Trap 2).

To guarantee a cold path, this script does two things:

  1. The actual `env.run([agent, ...])` call happens in a *fresh subprocess*
     spawned with `subprocess.run`. Module-level state (cached imports,
     mtimes, etc.) is not shared with the parent.

  2. By default the script accepts either a `main.py` path or a `.tar.gz`
     submission. When given a `.tar.gz`, it extracts to a freshly-created
     temp directory each run, so even Python `__pycache__` files don't
     carry over between invocations of the same submission.

Logging is deliberately verbose: each phase (extract, import, first-step,
remaining steps, terminal) is timed separately, and on failure the runner
log is dumped fully so you can spot the per-step status that flipped to
TIMEOUT / ERROR / INVALID.

Usage:
    python submissions/smoke_test.py submissions/smoke16_17_stoch.tar.gz
    python submissions/smoke_test.py submissions/smoke16_17_stoch.tar.gz --opponent random
    python submissions/smoke_test.py path/to/main.py --num-runs 3 --render
    python submissions/smoke_test.py submissions/smoke16_17_stoch.tar.gz \\
        --opponent random --num-runs 2 --render
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Subprocess worker — invoked by the parent via `python -m ... __cold_run`.
# Lives in this same file so we don't ship a second module.
# ---------------------------------------------------------------------------

_COLD_RUN_MARKER = "--__cold_run__"


def _cold_run_worker():
    """Run a single Kaggle game inside a fresh process and emit a JSON
    summary on stdout. The parent reads the summary via subprocess.run.

    Doing this in a subprocess is the *only* reliable way to mimic Kaggle's
    cold-cache import phase. Any module-level cost the agent pays (torch
    import, model load, transformer warm-up) is paid here, fresh, every
    time.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--__cold_run__", action="store_true")
    parser.add_argument("--agent", required=True)
    parser.add_argument("--opponents", required=True,
                        help="JSON list of opponent specs (paths or names).")
    parser.add_argument("--render-out", default=None)
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--agent-timeout", type=float, default=60.0,
                        help="Per-game overage budget. The competition "
                             "default is 60s; kaggle_environments' local "
                             "default is 2s, which masks real-Kaggle "
                             "first-turn timing.")
    parser.add_argument("--act-timeout", type=float, default=1.0)
    args = parser.parse_args()
    opponents = json.loads(args.opponents)

    # Suppress kaggle_environments' chatty import banner.
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        from kaggle_environments import make

    report: dict = {
        "agent": args.agent,
        "opponents": opponents,
        "agent_timeout": args.agent_timeout,
        "act_timeout": args.act_timeout,
        "phases": {},
        "ok": False,
    }

    t = time.perf_counter()
    # Override the local agentTimeout / actTimeout to match the actual
    # competition (per submissions/GUIDE2.md). The defaults in
    # kaggle_environments' orbit_wars.json (2s overage) are unrealistically
    # tight and produce false TIMEOUTs.
    config = {
        "actTimeout": args.act_timeout,
        "agentTimeout": args.agent_timeout,
    }
    env = make("orbit_wars", configuration=config, debug=True)

    # The actual per-agent overage budget lives in the observation schema
    # at `observation.remainingOverageTime` (default 2s in orbit_wars.json
    # but 60s in the live competition). Mutate the spec and bust the
    # cached state-schema attrs so reset() picks up the new default.
    try:
        env.specification["observation"]["remainingOverageTime"]["default"] = \
            float(args.agent_timeout)
        for attr in [a for a in vars(env) if "state_schema" in a]:
            delattr(env, attr)
    except Exception as exc:
        print(f"[smoke worker] warning: could not patch "
              f"remainingOverageTime default: {exc!r}", flush=True)

    report["phases"]["env_make"] = time.perf_counter() - t
    report["effective_config"] = {
        "actTimeout": getattr(env.configuration, "actTimeout", None),
        "agentTimeout": getattr(env.configuration, "agentTimeout", None),
        "episodeSteps": getattr(env.configuration, "episodeSteps", None),
        "remainingOverageTime_default":
            env.specification["observation"]["remainingOverageTime"]["default"],
    }

    # Time the first turn separately by hooking into the env's `run` —
    # kaggle_environments doesn't expose a per-turn callback cleanly, so
    # we measure `env.run` end-to-end and then read per-turn times from
    # the resulting log.
    line_up = [args.agent] + opponents
    t = time.perf_counter()
    try:
        env.run(line_up)
        crashed = False
        crash_msg = ""
    except Exception as exc:
        crashed = True
        crash_msg = f"{type(exc).__name__}: {exc}"
    report["phases"]["env_run"] = time.perf_counter() - t
    report["crashed"] = crashed
    report["crash_msg"] = crash_msg
    report["line_up"] = line_up

    # Per-step status / action / reward summary.
    steps = env.steps
    report["num_steps"] = len(steps)
    n_seats = len(line_up)
    if steps:
        final = steps[-1]
        report["final_status"] = [s.status for s in final]
        report["final_reward"] = [s.reward for s in final]

    # Find the first non-ACTIVE status of our agent (slot 0). Also count
    # how many launches our agent emitted across the whole game — a real
    # passing test should see >0 (a sticky-failed agent silently returns []
    # every turn and looks fine to the runner).
    bad_step = None
    our_total_launches = 0
    our_active_steps = 0
    per_seat_total_launches = [0] * n_seats
    for i, step in enumerate(steps):
        if not step:
            continue
        st0 = step[0].status
        if st0 not in ("ACTIVE", "DONE") and bad_step is None:
            bad_step = (i, st0)
        for seat in range(n_seats):
            try:
                acts = step[seat].action or []
            except Exception:
                acts = []
            if isinstance(acts, list):
                per_seat_total_launches[seat] += len(acts)
        try:
            acts0 = step[0].action or []
        except Exception:
            acts0 = []
        if isinstance(acts0, list):
            our_total_launches += len(acts0)
            if acts0:
                our_active_steps += 1
    report["first_bad_step"] = bad_step
    report["our_total_launches"] = our_total_launches
    report["our_active_steps"] = our_active_steps
    report["per_seat_total_launches"] = per_seat_total_launches

    # First-turn duration, if recorded by the runner.
    # kaggle_environments stores observations / actions per step but not
    # always wall-clock timing, so this is best-effort.
    try:
        first = steps[1] if len(steps) > 1 else None
        if first is not None:
            report["first_turn_action"] = first[0].action
            report["first_turn_status"] = first[0].status
    except Exception:
        pass

    # Optional HTML render (only if asked).
    if args.render_out:
        try:
            html = env.render(mode="html")
            with open(args.render_out, "w", encoding="utf-8") as f:
                f.write(html)
            report["render_path"] = args.render_out
        except Exception as exc:
            report["render_error"] = repr(exc)

    # Pass criteria: no crash, no bad step for our agent, the game ran past
    # step 1, AND our agent actually emitted at least one launch over the
    # whole game (otherwise sticky-failure is silently passing).
    report["ok"] = (
        not crashed
        and bad_step is None
        and len(steps) > 1
        and our_total_launches > 0
    )

    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    sys.exit(0)


# ---------------------------------------------------------------------------
# Parent — extract, drive subprocess, summarise.
# ---------------------------------------------------------------------------

def _extract_tarball_to_temp(tarball: Path) -> Path:
    """Extract `tarball` into a fresh temp dir. Returns the dir."""
    out = Path(tempfile.mkdtemp(prefix="smoketest_"))
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(out, filter="data")
    main_py = out / "main.py"
    if not main_py.exists():
        # Some tarballs nest under a single top-level dir.
        candidates = list(out.glob("*/main.py"))
        if len(candidates) == 1:
            return candidates[0].parent
        raise SystemExit(
            f"{tarball}: no main.py found after extraction "
            f"(extracted to {out})"
        )
    return out


def _resolve_agent_path(arg: str) -> tuple[Path, Path | None]:
    """Return (agent_main_py, temp_dir_to_clean) for a CLI arg.

    Accepts either a path to main.py or a path to a .tar.gz."""
    p = Path(arg).resolve()
    if p.is_file() and p.suffix in (".gz", ".tgz"):
        extracted = _extract_tarball_to_temp(p)
        return extracted / "main.py", extracted
    if p.is_file() and p.name == "main.py":
        return p, None
    if p.is_dir() and (p / "main.py").exists():
        return p / "main.py", None
    raise SystemExit(
        f"{p} is not a recognised agent path (need main.py or .tar.gz)"
    )


def _drop_caches_hint() -> None:
    """Print the exact one-liner for evicting torch from page cache, since
    we can't sudo from here. On Linux only."""
    if sys.platform != "linux":
        return
    print(
        "[smoke] hint: to evict torch from the page cache before each run "
        "(closer to Kaggle's cold path), run:\n"
        "        sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'\n"
        "        # or:  vmtouch -e $(python3 -c "
        "'import torch, os; print(os.path.dirname(torch.__file__))')",
        file=sys.stderr,
    )


def _print_status(label: str, value, indent=2):
    print(f"{' ' * indent}{label:24s} {value}")


def _print_report(report: dict, run_idx: int) -> None:
    print()
    print(f"=== run {run_idx} report ===")
    _print_status("agent",       report["agent"])
    _print_status("opponents",   report.get("opponents"))
    cfg = report.get("effective_config", {})
    _print_status("config",      f"actTimeout={cfg.get('actTimeout')} "
                                 f"agentTimeout={cfg.get('agentTimeout')} "
                                 f"episodeSteps={cfg.get('episodeSteps')}")
    _print_status("env.make",    f"{report['phases'].get('env_make', float('nan')):.3f}s")
    _print_status("env.run",     f"{report['phases'].get('env_run', float('nan')):.3f}s")
    _print_status("num_steps",   report.get("num_steps"))
    _print_status("final_status",report.get("final_status"))
    _print_status("final_reward",report.get("final_reward"))
    _print_status("first_turn_status", report.get("first_turn_status"))
    _print_status("our_active_steps", report.get("our_active_steps"))
    _print_status("our_total_launches", report.get("our_total_launches"))
    _print_status("per_seat_launches", report.get("per_seat_total_launches"))
    if report.get("crashed"):
        _print_status("crashed", report.get("crash_msg"))
    bad = report.get("first_bad_step")
    if bad is not None:
        i, st = bad
        _print_status("first_bad_step", f"step {i}: status={st}")
    if "render_path" in report:
        _print_status("render", report["render_path"])
    print(f"  ok = {report.get('ok')}")
    print()


def _run_single(agent_main: Path, opponents: list[str], render_out: Path | None,
                run_idx: int, total_runs: int,
                act_timeout: float, agent_timeout: float) -> dict:
    """Spawn a fresh subprocess, run a game, parse the JSON report."""
    print(f"--- run {run_idx}/{total_runs} ---")
    print(f"  agent           = {agent_main}")
    print(f"  opponents ({len(opponents)})  = {opponents}")
    print(f"  actTimeout      = {act_timeout}s")
    print(f"  agentTimeout    = {agent_timeout}s")

    with tempfile.NamedTemporaryFile(
        prefix="smoke_report_", suffix=".json", delete=False, mode="w"
    ) as f:
        report_path = Path(f.name)

    cmd = [
        sys.executable,
        "-u",  # unbuffered output (parity with what GUIDE2 advises)
        __file__,
        _COLD_RUN_MARKER,
        "--agent", str(agent_main),
        "--opponents", json.dumps(opponents),
        "--act-timeout", str(act_timeout),
        "--agent-timeout", str(agent_timeout),
        "--report-out", str(report_path),
    ]
    if render_out is not None:
        cmd += ["--render-out", str(render_out)]

    # Constrain to a single CPU on Linux to mirror the Kaggle worker —
    # taskset is the right tool but it's not portable. On Windows we just
    # rely on torch.set_num_threads(1) inside the agent.
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    try:
        # Inherit stdout/stderr so any print(..., flush=True) from the
        # agent's _load_model() error path lands in this terminal.
        res = subprocess.run(cmd, env=env, check=False)
    except KeyboardInterrupt:
        print("\n[smoke] interrupted")
        raise
    wall = time.perf_counter() - t0
    print(f"  wall      = {wall:.3f}s (subprocess exit={res.returncode})")

    if res.returncode != 0:
        print(f"[smoke] subprocess exited non-zero ({res.returncode})")
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as exc:
        print(f"[smoke] could not read report file {report_path}: {exc!r}")
        report = {"ok": False, "error": "no report"}
    finally:
        try:
            report_path.unlink()
        except Exception:
            pass

    return report


def main() -> None:
    if _COLD_RUN_MARKER in sys.argv:
        _cold_run_worker()
        return

    repo = Path(__file__).resolve().parent.parent
    default_opponents = [
        str(repo / "rule-agents" / "v2_value.py"),
        str(repo / "rule-agents" / "lb-001.py"),
        "random",
    ]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent",
                        help="Path to main.py OR a .tar.gz submission.")
    parser.add_argument("-O", "--opponent", action="append", default=None,
                        dest="opponents",
                        help="Opponent for the smoke game. Pass multiple "
                             "times to add more opponents. Each opponent is "
                             "either a path (rule-agents/v2_value.py, "
                             "another submission's main.py, another .tar.gz) "
                             "or a kaggle_environments built-in name "
                             "('random'). Default: a 4-player game with "
                             "rule-agents/v2_value.py + rule-agents/lb-001.py "
                             "+ random — exercises the agent against TWO "
                             "DIFFERENT prebuilt rule-based agents.")
    parser.add_argument("--num-players", type=int, choices=(2, 4),
                        default=None,
                        help="Force the player count. Defaults to 2 if a "
                             "single opponent is given, 4 otherwise.")
    parser.add_argument("--num-runs", type=int, default=1,
                        help="Run N independent games (each in a fresh "
                             "subprocess). Use --num-runs >=2 to spot warm-"
                             "start regressions: every run after the first "
                             "should NOT be faster than the first.")
    parser.add_argument("--act-timeout", type=float, default=1.0,
                        help="Per-turn budget (default 1.0s, matches the "
                             "competition).")
    parser.add_argument("--agent-timeout", type=float, default=60.0,
                        help="Per-game overage bank (default 60s, matches "
                             "the competition per GUIDE2.md). The "
                             "kaggle_environments local default is 2s, "
                             "which over-reports TIMEOUT.")
    parser.add_argument("--render", action="store_true",
                        help="Save an HTML render after each run.")
    parser.add_argument("--render-dir", default=".",
                        help="Where to put HTML renders (default cwd).")
    parser.add_argument("--keep-extracted", action="store_true",
                        help="Don't delete the extracted tar.gz tempdir "
                             "after the run.")
    args = parser.parse_args()

    # Resolve opponents.
    opponents: list[str] = list(args.opponents) if args.opponents else list(default_opponents)
    # Adjust to the requested player count, or auto-pick.
    if args.num_players is not None:
        target_n_opps = args.num_players - 1
        if len(opponents) > target_n_opps:
            opponents = opponents[:target_n_opps]
        elif len(opponents) < target_n_opps:
            # Pad with `random`.
            opponents += ["random"] * (target_n_opps - len(opponents))
    else:
        # Auto: 1 opp → 2-player; otherwise round to 4-player.
        if len(opponents) == 1:
            pass
        elif len(opponents) == 3:
            pass
        else:
            # Coerce to 4-player (need exactly 3 opponents).
            opponents = (opponents + ["random", "random", "random"])[:3]

    _drop_caches_hint()

    # Each run gets a freshly extracted tarball (so __pycache__ doesn't
    # carry over between runs of the same submission).
    reports: list[dict] = []
    extracted_dirs: list[Path] = []
    try:
        for i in range(1, args.num_runs + 1):
            agent_main, extracted = _resolve_agent_path(args.agent)
            if extracted is not None:
                extracted_dirs.append(extracted)

            render_out = None
            if args.render:
                render_dir = Path(args.render_dir).resolve()
                render_dir.mkdir(parents=True, exist_ok=True)
                render_out = render_dir / f"smoke_run_{i}.html"

            r = _run_single(agent_main, opponents, render_out,
                            run_idx=i, total_runs=args.num_runs,
                            act_timeout=args.act_timeout,
                            agent_timeout=args.agent_timeout)
            _print_report(r, i)
            reports.append(r)
    finally:
        if not args.keep_extracted:
            import shutil
            for d in extracted_dirs:
                shutil.rmtree(d, ignore_errors=True)

    # ---- Summary -----------------------------------------------------------
    print("=" * 50)
    print(f"SUMMARY ({len(reports)} runs)")
    n_ok = sum(1 for r in reports if r.get("ok"))
    print(f"  passing: {n_ok}/{len(reports)}")
    durations = [r.get("phases", {}).get("env_run", 0.0) for r in reports]
    if durations:
        print(f"  durations (env.run): "
              f"first={durations[0]:.3f}s "
              f"others={[f'{d:.3f}' for d in durations[1:]]}")
        if len(durations) >= 2 and durations[1] < 0.5 * durations[0]:
            print("  WARNING: run 2 was much faster than run 1 — that "
                  "suggests warm caching is leaking across runs. Kaggle "
                  "starts cold every time, so this can mask a real "
                  "cold-path TIMEOUT.")
    if n_ok != len(reports):
        sys.exit(1)


if __name__ == "__main__":
    main()
