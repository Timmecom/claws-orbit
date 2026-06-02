"""Isolated microbenchmark: fleet indexes vs trace_launched_fleet.

Times ONLY the trajectory resolution (no debug_observation / no engine), and
asserts indexed methods return identical destinations for every launch.
"""
from __future__ import annotations
import argparse, json, time
from collections import defaultdict
import numpy as np
from offline.replay_codec import FleetIndex, RustFleetIndex, trace_launched_fleet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    byf = defaultdict(list)
    for r in rows:
        byf[r["file"]].append(r)

    episodes = []  # (steps, launches[list of (row, from_id, angle, ships)])
    n_launches = 0
    for fp in byf:
        steps = json.load(open(fp, encoding="utf-8")).get("steps") or []
        launches = []
        for i in range(1, len(steps)):
            for seat in range(len(steps[i])):
                for m in (steps[i][seat].get("action") or []):
                    if m and len(m) >= 3:
                        launches.append((i, int(m[0]), float(m[1]), float(m[2])))
        episodes.append((steps, launches))
        n_launches += len(launches)
    print(f"episodes={len(episodes)} launches={n_launches} repeat={args.repeat}")

    # correctness: identical destinations
    mism_py = 0
    mism_rust = 0
    for steps, launches in episodes:
        fx = FleetIndex(steps)
        rx = RustFleetIndex(steps) if RustFleetIndex is not None else None
        for (r, fid, ang, sh) in launches:
            a = fx.dest(r, fid, ang, sh)
            b = trace_launched_fleet(steps, r, fid, ang, sh)
            if a != b:
                mism_py += 1
            if rx is not None and rx.dest(r, fid, ang, sh) != b:
                mism_rust += 1
    print(f"destination mismatches (python index vs scan): {mism_py}")
    if RustFleetIndex is not None:
        print(f"destination mismatches (rust index vs scan):   {mism_rust}")

    # timing: scan (per-launch re-scan)
    t = time.perf_counter()
    for _ in range(args.repeat):
        for steps, launches in episodes:
            for (r, fid, ang, sh) in launches:
                trace_launched_fleet(steps, r, fid, ang, sh)
    t_scan = (time.perf_counter() - t) / args.repeat

    # timing: Python index (one build per episode + fast dest lookups)
    t = time.perf_counter()
    for _ in range(args.repeat):
        for steps, launches in episodes:
            fx = FleetIndex(steps)
            for (r, fid, ang, sh) in launches:
                fx.dest(r, fid, ang, sh)
    t_index = (time.perf_counter() - t) / args.repeat

    # timing: Python index build alone vs dest alone (amortization view)
    t = time.perf_counter()
    for _ in range(args.repeat):
        idxs = [FleetIndex(steps) for steps, _ in episodes]
    t_build = (time.perf_counter() - t) / args.repeat
    t = time.perf_counter()
    for _ in range(args.repeat):
        for (steps, launches), fx in zip(episodes, idxs):
            for (r, fid, ang, sh) in launches:
                fx.dest(r, fid, ang, sh)
    t_dest = (time.perf_counter() - t) / args.repeat

    print(f"\nscan         total: {t_scan*1000:8.1f} ms  ({t_scan/n_launches*1e6:6.1f} us/launch)")
    print(f"python index total: {t_index*1000:8.1f} ms  ({t_index/n_launches*1e6:6.1f} us/launch)")
    print(f"  of which build:   {t_build*1000:6.1f} ms   dest-only: {t_dest*1000:6.1f} ms "
          f"({t_dest/n_launches*1e6:.2f} us/launch)")
    if RustFleetIndex is not None:
        t = time.perf_counter()
        for _ in range(args.repeat):
            for steps, launches in episodes:
                rx = RustFleetIndex(steps)
                for (r, fid, ang, sh) in launches:
                    rx.dest(r, fid, ang, sh)
        t_rust = (time.perf_counter() - t) / args.repeat
        t = time.perf_counter()
        for _ in range(args.repeat):
            ridxs = [RustFleetIndex(steps) for steps, _ in episodes]
        t_rbuild = (time.perf_counter() - t) / args.repeat
        t = time.perf_counter()
        for _ in range(args.repeat):
            for (steps, launches), rx in zip(episodes, ridxs):
                for (r, fid, ang, sh) in launches:
                    rx.dest(r, fid, ang, sh)
        t_rdest = (time.perf_counter() - t) / args.repeat
        print(f"rust index   total: {t_rust*1000:8.1f} ms  ({t_rust/n_launches*1e6:6.1f} us/launch)")
        print(f"  of which build:   {t_rbuild*1000:6.1f} ms   dest-only: {t_rdest*1000:6.1f} ms "
              f"({t_rdest/n_launches*1e6:.2f} us/launch)")
        print(f"speedup (scan/rust total): {t_scan/t_rust:.1f}x")
    print(f"\nspeedup (scan/python-index total): {t_scan/t_index:.1f}x")
    print(f"speedup (scan / python dest-only): {t_scan/max(t_dest,1e-9):.1f}x  "
          f"(index build amortizes across all launches in an episode)")


if __name__ == "__main__":
    main()
