"""Re-prove accuracy on a fully-completed compile run + quantify throughput.

- runs compile and obs extraction on the SAME episodes to completion, diffs the
  shard arrays (must be byte-identical),
- times obs/1 and obs/N workers on the full manifest and reports episodes/sec,
  game-steps/sec, and (step,seat)-inversions/sec.
"""
from __future__ import annotations
import argparse, glob, json, os, shutil, subprocess, sys, time
import numpy as np

KEYS = ["launch_label", "target_label", "slot_mask", "target_mask",
        "reward", "done", "episode_id", "seat", "step", "obs"]
PYEXE = sys.executable


def manifest_counts(path, cap=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    eps = {}
    for r in rows:
        eps.setdefault(r["episode_id"], r)
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode_id"], []).append(r)
    items = sorted(by_ep.items())
    if cap:
        items = items[:cap]
    n_ep = len(items)
    game_steps = sum(it[0]["n_steps"] - 1 for _, it in items)
    step_seats = sum((it[0]["n_steps"] - 1) * len(it) for _, it in items)
    return n_ep, game_steps, step_seats


def run(manifest, out_dir, validity, workers, cap):
    shutil.rmtree(out_dir, ignore_errors=True)
    t = time.perf_counter()
    subprocess.run(
        [PYEXE, "-m", "offline.extract_transitions",
         "--manifest", manifest, "--out-dir", out_dir,
         "--validity", validity, "--workers", str(workers),
         "--max-episodes", str(cap)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return time.perf_counter() - t


def load(d):
    out = {k: [] for k in KEYS}
    for f in sorted(glob.glob(f"{d}/*.npz")):
        z = np.load(f)
        for k in KEYS:
            out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def order(a):
    return np.lexsort((a["step"], a["seat"], a["episode_id"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tmp", default="../archive/offline/_bench")
    ap.add_argument("--diff-episodes", type=int, default=10,
                    help="episodes for the compile-vs-obs accuracy diff")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    print("=== ACCURACY: compile (complete) vs obs, identical episodes ===")
    n_ep, gs, ss = manifest_counts(args.manifest, args.diff_episodes)
    print(f"diff set: {n_ep} episodes, {gs} game-steps, {ss} step-seats")
    cdir, odir = args.tmp + "_c", args.tmp + "_o"
    tc = run(args.manifest, cdir, "compile", 1, args.diff_episodes)
    to = run(args.manifest, odir, "obs", 1, args.diff_episodes)
    A, B = load(cdir), load(odir)
    ia, ib = order(A), order(B)
    ok = A["launch_label"].shape[0] == B["launch_label"].shape[0]
    details = []
    for k in KEYS:
        eq = ok and np.array_equal(A[k][ia], B[k][ib])
        details.append(f"{k}={'ok' if eq else 'DIFF'}")
        ok = ok and eq
    print(f"compile completed in {tc:.1f}s, obs in {to:.1f}s")
    print(f"rows: {A['launch_label'].shape[0]} vs {B['launch_label'].shape[0]}")
    print("  " + "  ".join(details))
    print("  ACCURACY: " + ("BYTE-IDENTICAL [OK]" if ok else "MISMATCH [FAIL]"))
    shutil.rmtree(cdir, ignore_errors=True)
    shutil.rmtree(odir, ignore_errors=True)

    print("\n=== THROUGHPUT (obs path, full manifest) ===")
    n_ep, gs, ss = manifest_counts(args.manifest, 0)
    print(f"full set: {n_ep} episodes, {gs} game-steps, {ss} step-seats")
    for w in (1, args.workers):
        d = f"{args.tmp}_w{w}"
        dt = run(args.manifest, d, "obs", w, 0)
        print(f"  workers={w}: {dt:.2f}s  ->  "
              f"{n_ep/dt:.2f} episodes/s | {gs/dt:.0f} game-steps/s | "
              f"{ss/dt:.0f} step-seats/s")
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
