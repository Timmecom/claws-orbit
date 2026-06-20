"""Thin wrapper that launches the 4BC A100 Orbit Wars training script under
wandb, streaming its stdout/stderr while logging key metrics to a wandb run.

Usage:
    python scripts/train_with_wandb.py \
        --wandb-run-name <name> \
        [--wandb-project <project>] \
        [--wandb-tags tag1 tag2] \
        -- \
        <args for the inner training script>

Everything after the bare `--` is forwarded verbatim to the training script.

This wrapper does NOT modify the training script's logic. It only:
  1. Starts a wandb run with the supplied name/project/tags.
  2. Streams the child process's stdout/stderr, parsing sb3-style key-value
     lines (e.g. `|    ep_rew_mean     | -0.5    |`) into wandb metrics.
  3. Forwards every line to the calling shell so the existing tee/redirect
     workflows still work.

The inner training script is `train_v3_4_bc_a100.py`, a cleaned clone of the
4BC curriculum prepared for the A100 host.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "python_version" / "train_v3_4_bc_a100.py"

# Match sb3 key=value rows like "|    ep_rew_mean     | -0.5     |"
# Key starts with [\w] not [A-Za-z_] so digit-prefixed keys like 2p/win_rate are captured.
KV_PATTERN = re.compile(r"\|\s*([\w][\w/]*)\s*\|\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*\|")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="wandb wrapper around train_v3_4_bc_a100.py",
        allow_abbrev=False,
    )
    parser.add_argument("--wandb-project", type=str, default="orbit-rl",
                        help="W&B project name (default: orbit-rl)")
    parser.add_argument("--wandb-run-name", type=str, required=True,
                        help="W&B run display name (also passed as --run-name to inner)")
    parser.add_argument("--wandb-tags", type=str, nargs="*", default=None,
                        help="Optional wandb tags")
    parser.add_argument("--wandb-notes", type=str, default=None)
    # Everything after `--` is the inner script's args
    parser.add_argument("inner_args", nargs="*",
                        help="Args to forward to train_v3_4_bc_a100.py (after `--`)")
    args = parser.parse_args()

    if not TRAIN_SCRIPT.exists():
        print(f"[wandb-wrap] FATAL: TRAIN_SCRIPT not found: {TRAIN_SCRIPT}", file=sys.stderr)
        return 2

    import wandb  # late import so the env is set up first

    cfg = {
        "train_script": str(TRAIN_SCRIPT),
        "inner_args": args.inner_args,
        "host": os.uname().nodename,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    wandb_run = wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        tags=args.wandb_tags,
        notes=args.wandb_notes,
        config=cfg,
    )
    print(f"[wandb-wrap] run url: {wandb_run.url}", flush=True)
    print(f"[wandb-wrap] train_script: {TRAIN_SCRIPT}", flush=True)

    # Build the child command. Always supply --run-name even if user already did
    # (we let the user's explicit --run-name win because it's later in the list).
    cmd = [sys.executable, "-u", str(TRAIN_SCRIPT), "--run-name", args.wandb_run_name, *args.inner_args]
    print(f"[wandb-wrap] exec: {' '.join(cmd)}", flush=True)

    # Buffer the latest values then flush per parsed batch (so we get one
    # wandb.log call per training iteration rather than per line).
    pending: dict[str, float] = {}
    step_counter = 0
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,  # line-buffered
    )
    try:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            sys.stdout.write(line)
            sys.stdout.flush()
            for m in KV_PATTERN.finditer(line):
                key = m.group(1)
                try:
                    pending[key] = float(m.group(2))
                except ValueError:
                    continue
            # Heuristic: a row of "----" delimits sb3 logger sections; flush on these.
            if "-----------" in line and pending:
                if "total_timesteps" in pending:
                    step_counter = int(pending["total_timesteps"])
                wandb.log(pending, step=step_counter)
                pending = {}
    except KeyboardInterrupt:
        proc.terminate()
        raise
    finally:
        proc.wait()
        if pending:
            wandb.log(pending, step=step_counter)
        wandb_run.finish()
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
