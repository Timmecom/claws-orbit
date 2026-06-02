"""Verify obs-derived V3.1 validity == engine-compile validity.

If these match everywhere, the 88 compiles in _build_angle_table can be replaced
by reading the target-mask block already present in the observation.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
import numpy as np
import orbit_wars_rs as R
from offline.replay_codec import (
    ReplayDecoder, decode_state_from_obs, _global_obs, obs_validity,
)
from orbit_contract import seat_ordered_planet_indices

MAXP = R.V3_MAX_NORMAL_PLANETS
TIDX = R.V3_TARGET_INDEX_DIM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    decoders = {}

    n_steps = launch_mismatch = valid_mismatch = 0
    for fpath, frows in by_file.items():
        na = int(frows[0]["num_agents"])
        d = decoders.setdefault(na, ReplayDecoder(na))
        steps = json.load(open(fpath, encoding="utf-8")).get("steps") or []
        seats = [int(r["seat"]) for r in frows]
        for i in range(1, len(steps)):
            gp = _global_obs(steps[i - 1])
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
                obs = d.observation(seat)
                can_o, valid_o = obs_validity(obs)
                # engine table
                table = d._build_angle_table(seat)
                mine_idx, _ = seat_ordered_planet_indices(
                    st.planet_rows, st.initial_planet_rows, seat, na, 100.0)
                slot_to_pid = {s: int(st.planet_rows[idx][0])
                               for s, idx in enumerate(mine_idx[:MAXP])}
                can_e = np.zeros(MAXP, bool)
                valid_e = np.zeros((MAXP, TIDX), bool)
                for s, pid in slot_to_pid.items():
                    sl = table.get(pid)
                    if sl is None:
                        continue
                    can_e[s] = True
                    for t, e in enumerate(sl):
                        if e is not None:
                            valid_e[s, t] = True
                n_steps += 1
                launch_mismatch += int((can_o != can_e).sum())
                valid_mismatch += int((valid_o != valid_e).sum())

    print(f"(step,seat) compared: {n_steps}")
    print(f"can_launch slot mismatches:   {launch_mismatch}  (of {n_steps*MAXP})")
    print(f"target-validity cell mismatches: {valid_mismatch}  (of {n_steps*MAXP*TIDX})")
    print("MATCH" if launch_mismatch == 0 and valid_mismatch == 0
          else "MISMATCH -- do NOT swap to obs-mask without investigating")


if __name__ == "__main__":
    main()
