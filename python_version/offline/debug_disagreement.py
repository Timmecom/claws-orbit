"""Decisive check: when trajectory and angle disagree on the target, which is
right? For each disagreement, measure the distance from the fleet's ACTUAL
arrival position to (a) the trajectory-picked planet and (b) the angle-picked
planet, and confirm the picked planet changed owner/ships at arrival.
"""
from __future__ import annotations
import argparse, json, math
from collections import defaultdict, Counter

import numpy as np
from offline.replay_codec import (
    ReplayDecoder, decode_state_from_obs, trace_launched_fleet,
    _global_obs, _angle_diff, MAX_PLANETS, TARGET_INDEX_DIM,
)
from orbit_contract import seat_ordered_planet_indices
BOARD = 100.0


def planet_pos(obs, pid):
    for p in obs.get("planets") or []:
        if int(p[0]) == pid:
            return float(p[2]), float(p[3]), int(p[1]), float(p[5])
    return None


def fleet_arrival(steps, launch_row, from_id, angle, ships):
    """Return (arrival_row, last_pos) for the launched fleet, or None."""
    prev = {int(f[0]) for f in (_global_obs(steps[launch_row-1]).get("fleets") or [])}
    cur = _global_obs(steps[launch_row]).get("fleets") or []
    cands = [f for f in cur if int(f[5]) == from_id and int(f[0]) not in prev
             and abs(float(f[6])-ships) <= 1.0 and _angle_diff(float(f[4]), angle) <= 0.05]
    if len(cands) != 1:
        return None
    fid = int(cands[0][0]); traj = []
    for j in range(launch_row, len(steps)):
        fl = next((f for f in (_global_obs(steps[j]).get("fleets") or []) if int(f[0]) == fid), None)
        if fl is None:
            if not traj:
                return None
            last = traj[-1]
            pred = (2*last[0]-traj[-2][0], 2*last[1]-traj[-2][1]) if len(traj) >= 2 else last
            return j, pred
        traj.append((float(fl[2]), float(fl[3])))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--max-show", type=int, default=15)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    decoders = {}

    def dec(na):
        if na not in decoders:
            decoders[na] = ReplayDecoder(na)
        return decoders[na]

    traj_closer = angle_closer = tie = 0
    traj_changed = angle_changed = 0
    shown = 0
    dist_traj_all, dist_angle_all = [], []

    for fpath, frows in by_file.items():
        na = int(frows[0]["num_agents"]); d = dec(na)
        steps = (json.load(open(fpath, encoding="utf-8")).get("steps")) or []
        seats = [int(r["seat"]) for r in frows]
        for i in range(1, len(steps)):
            gp = _global_obs(steps[i-1])
            if not gp.get("planets"):
                continue
            st = decode_state_from_obs(gp, prior_num_agents=na); st.num_agents = na
            try:
                d.load_state(st)
            except Exception:
                continue
            for seat in seats:
                if seat >= len(steps[i]):
                    continue
                moves = steps[i][seat].get("action") or []
                if not moves:
                    continue
                mine_idx, enemy_idx = seat_ordered_planet_indices(
                    st.planet_rows, st.initial_planet_rows, seat, na, BOARD)
                pid_to_ti = {}
                for k, idx in enumerate(mine_idx[:MAX_PLANETS]):
                    pid_to_ti[int(st.planet_rows[idx][0])] = k
                for k, idx in enumerate(enemy_idx[:MAX_PLANETS]):
                    pid_to_ti[int(st.planet_rows[idx][0])] = MAX_PLANETS + k
                ti_to_pid = {v: k for k, v in pid_to_ti.items()}
                table = d._build_angle_table(seat)
                fc = Counter(int(m[0]) for m in moves if m and len(m) >= 3)
                for mv in moves:
                    if not mv or len(mv) < 3:
                        continue
                    fid_p, ang, shp = int(mv[0]), float(mv[1]), float(mv[2])
                    if fc[fid_p] > 1 or fid_p not in table:
                        continue
                    sl = table[fid_p]
                    # angle best
                    bt, bd = -1, math.inf
                    for t, e in enumerate(sl):
                        if e is None:
                            continue
                        dd = _angle_diff(e[0], ang)
                        if dd < bd:
                            bd, bt = dd, t
                    if bt < 0 or bd > 0.05:
                        continue  # only confident angle hits
                    dest = trace_launched_fleet(steps, i, fid_p, ang, shp)
                    if dest is None:
                        continue
                    traj_t = pid_to_ti.get(dest)
                    if traj_t is None or sl[traj_t] is None or traj_t == bt:
                        continue
                    # DISAGREEMENT. Where did the fleet actually arrive?
                    arr = fleet_arrival(steps, i, fid_p, ang, shp)
                    if arr is None:
                        continue
                    arr_row, pred = arr
                    arr_obs = _global_obs(steps[arr_row])
                    pre_obs = _global_obs(steps[arr_row-1])
                    angle_pid = ti_to_pid.get(bt)
                    tp = planet_pos(arr_obs, dest)
                    ap_ = planet_pos(arr_obs, angle_pid) if angle_pid is not None else None
                    if not tp or not ap_:
                        continue
                    dt = math.hypot(tp[0]-pred[0], tp[1]-pred[1])
                    da = math.hypot(ap_[0]-pred[0], ap_[1]-pred[1])
                    dist_traj_all.append(dt); dist_angle_all.append(da)
                    if dt < da - 0.5:
                        traj_closer += 1
                    elif da < dt - 0.5:
                        angle_closer += 1
                    else:
                        tie += 1
                    # did each planet change at arrival (owner or ships)?
                    def changed(pid):
                        a = planet_pos(arr_obs, pid); b = planet_pos(pre_obs, pid)
                        return a and b and (a[2] != b[2] or abs(a[3]-b[3]) > 0.5)
                    if changed(dest):
                        traj_changed += 1
                    if changed(angle_pid):
                        angle_changed += 1
                    if shown < args.max_show:
                        shown += 1
                        print(f"ep@step{i} seat{seat} src={fid_p} ang={ang:.3f} ships={shp:.0f} "
                              f"arr_row={arr_row}")
                        print(f"   traj dest={dest} dist_to_arrival={dt:.2f} changed={changed(dest)}")
                        print(f"   angle pick={angle_pid} (bd={bd:.4f}) dist_to_arrival={da:.2f} "
                              f"changed={changed(angle_pid)}")

    print("\n=== disagreement adjudication ===")
    n = traj_closer + angle_closer + tie
    print(f"total disagreements adjudicated: {n}")
    print(f"  trajectory planet closer to actual arrival: {traj_closer} ({100*traj_closer/max(n,1):.1f}%)")
    print(f"  angle planet closer:                        {angle_closer} ({100*angle_closer/max(n,1):.1f}%)")
    print(f"  tie:                                        {tie}")
    print(f"  trajectory planet changed at arrival: {traj_changed}/{n}")
    print(f"  angle planet changed at arrival:      {angle_changed}/{n}")
    if dist_traj_all:
        print(f"  median dist to arrival: traj={np.median(dist_traj_all):.2f} "
              f"angle={np.median(dist_angle_all):.2f}")


if __name__ == "__main__":
    main()
