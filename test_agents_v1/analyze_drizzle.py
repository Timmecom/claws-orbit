"""
Quantify "ship drizzling" (dribbling out many tiny fleets instead of massing
ships) for a 4-player matchup, across a range of seeds.

Default matchup mirrors the user's watch.py invocation:
    A = stoke_testing_2_20.zip   (older learned baseline)
    B = bleed_03b                (rust rule)
    C = bleed_03b                (rust rule)
    D = stoke_testing_3_16.zip   (suspected drizzler)

Launch detection: fleet ids are globally monotonic and never reused, so a
fleet id present in frame t but not t-1 is exactly one launch event. The
fleet's `ships` at first appearance is the launch size; `owner` is the
launcher; `from_planet_id` the source planet.

Usage:
    python analyze_drizzle.py [--seeds 0-9] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from arena_core import _run_game_chunk, DEFAULT_REPLAY_DIR  # noqa: E402

ROLES = ["A", "B", "C", "D"]
TINY = 2  # launches with ships <= TINY are "drizzle" launches


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def extract_launches(frames: list[dict]) -> dict:
    """Return per-player launch events and per-frame in-flight fleet counts."""
    prev_ids: set[int] = set()
    prev_planet_ships: dict[int, float] = {}
    launches = {p: [] for p in range(4)}  # list of dicts: step, ships, source_frac
    inflight = {p: [] for p in range(4)}  # per-frame count of fleets owned
    steps = []
    for f in frames:
        step = int(f["step"])
        steps.append(step)
        cur = {int(fl["id"]): fl for fl in f["fleets"]}
        # in-flight counts
        cnt = {p: 0 for p in range(4)}
        for fl in f["fleets"]:
            o = int(fl["owner"])
            if 0 <= o < 4:
                cnt[o] += 1
        for p in range(4):
            inflight[p].append(cnt[p])
        # new launches
        for fid in set(cur) - prev_ids:
            fl = cur[fid]
            owner = int(fl["owner"])
            if not (0 <= owner < 4):
                continue
            ships = float(fl["ships"])
            src = int(fl["from_planet_id"])
            avail = prev_planet_ships.get(src, ships)
            frac = ships / avail if avail > 0 else 1.0
            launches[owner].append(
                {"step": step, "ships": ships, "source_frac": min(frac, 1.0)}
            )
        prev_ids = set(cur)
        prev_planet_ships = {int(p["id"]): float(p["ships"]) for p in f["planets"]}
    return {"launches": launches, "inflight": inflight, "steps": steps}


def phase_stats(events: list[dict], total_steps: int) -> dict:
    """Split launches into early/mid/late thirds of the game's duration."""
    if total_steps <= 0:
        total_steps = 1
    thirds = {"early": [], "mid": [], "late": []}
    for e in events:
        frac = e["step"] / total_steps
        bucket = "early" if frac < 1 / 3 else ("mid" if frac < 2 / 3 else "late")
        thirds[bucket].append(e["ships"])
    out = {}
    for name, sizes in thirds.items():
        arr = np.array(sizes) if sizes else np.array([])
        out[name] = {
            "n": int(arr.size),
            "mean_size": float(arr.mean()) if arr.size else 0.0,
            "median_size": float(np.median(arr)) if arr.size else 0.0,
            "tiny_frac": float((arr <= TINY).mean()) if arr.size else 0.0,
        }
    return out


def drizzle_onset(events: list[dict], window: int = 8) -> int | None:
    """First step after which a rolling window of launches has median size <=TINY
    and that condition persists for the rest of the recorded launches."""
    if len(events) < window:
        return None
    sizes = [e["ships"] for e in events]
    steps = [e["step"] for e in events]
    onset = None
    for i in range(len(events) - window + 1):
        win = sizes[i : i + window]
        if np.median(win) <= TINY:
            if onset is None:
                onset = steps[i]
        else:
            onset = None  # reset: must persist to the end
    return onset


def player_metrics(events: list[dict], inflight: list[int], total_steps: int) -> dict:
    sizes = np.array([e["ships"] for e in events]) if events else np.array([])
    fracs = np.array([e["source_frac"] for e in events]) if events else np.array([])
    inflight_arr = np.array(inflight) if inflight else np.array([0])
    return {
        "n_launches": int(sizes.size),
        "total_ships_launched": float(sizes.sum()),
        "mean_size": float(sizes.mean()) if sizes.size else 0.0,
        "median_size": float(np.median(sizes)) if sizes.size else 0.0,
        "max_size": float(sizes.max()) if sizes.size else 0.0,
        "tiny_frac": float((sizes <= TINY).mean()) if sizes.size else 0.0,
        "one_ship_frac": float((sizes <= 1).mean()) if sizes.size else 0.0,
        "mean_source_frac": float(fracs.mean()) if fracs.size else 0.0,
        "launches_per_step": float(sizes.size / max(total_steps, 1)),
        "mean_inflight": float(inflight_arr.mean()),
        "max_inflight": int(inflight_arr.max()),
        "phases": phase_stats(events, total_steps),
        "onset_step": drizzle_onset(events),
    }


def placement(scores: list[dict]) -> dict:
    """Rank players by (alive, ships, planets); return per-player rank (1=best)."""
    def key(s):
        return (1 if s["alive"] else 0, float(s["ships"]), int(s["planets"]))

    ordered = sorted(scores, key=key, reverse=True)
    rank = {}
    for r, s in enumerate(ordered, start=1):
        rank[int(s["player"])] = r
    return rank


def analyze_replay(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    frames = d["frames"]
    total_steps = int(frames[-1]["step"])
    info = extract_launches(frames)
    final = frames[-1]["scores"]
    ranks = placement(final)
    winner_seats = set(d["match"]["winnerSeats"])
    per_player = {}
    for p in range(4):
        m = player_metrics(info["launches"][p], info["inflight"][p], total_steps)
        sc = next(s for s in final if int(s["player"]) == p)
        m.update(
            {
                "label": d["agentNames"][p],
                "role": ROLES[p],
                "final_ships": float(sc["ships"]),
                "final_planets": int(sc["planets"]),
                "alive": bool(sc["alive"]),
                "rank": ranks[p],
                "won": p in winner_seats,
            }
        )
        per_player[p] = m
    return {
        "seed": d["match"]["seed"],
        "total_steps": total_steps,
        "winner_labels": d["match"]["winnerLabels"],
        "players": per_player,
    }


def run_matchup(specs: list[str], seeds: list[int], replay_dir: Path, deterministic: bool = True) -> list[Path]:
    """Run all seeds in a single vectorized chunk (env_idx i -> seed seeds[0]+i),
    so seeds must be contiguous starting at seeds[0]; we just run len(seeds) envs
    from a base and pick the ones requested."""
    base = min(seeds)
    n = max(seeds) - base + 1
    game_specs = [list(specs) for _ in range(n)]
    role_maps = [list(ROLES) for _ in range(n)]
    names = [f"drizzle_seed{base + i}" for i in range(n)]
    _run_game_chunk(
        game_specs=game_specs,
        role_maps=role_maps,
        deterministic=deterministic,
        device="cpu",
        seed=base,
        replay_dir=replay_dir,
        replay_names=names,
    )
    return [replay_dir / f"drizzle_seed{s}.json" for s in seeds]


def fmt_pct(x: float) -> str:
    return f"{100 * x:4.0f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument(
        "--specs",
        nargs=4,
        default=[
            "./rl/checkpoints/v3/stoke_testing_2_20.zip",
            "rust_rule:bleed_03b",
            "rust_rule:bleed_03b",
            "./rl/checkpoints/v3/stoke_testing_3_16.zip",
        ],
    )
    ap.add_argument("--focus", type=int, default=3, help="seat index to focus on (default D=3)")
    ap.add_argument("--out", default=str(HERE / "drizzle_report.json"))
    ap.add_argument("--mode", choices=["deterministic", "stochastic"], default="deterministic")
    args = ap.parse_args()

    seeds = parse_seeds(args.seeds)
    paths = run_matchup(args.specs, seeds, DEFAULT_REPLAY_DIR, deterministic=(args.mode == "deterministic"))
    reports = [analyze_replay(p) for p in paths]

    focus = args.focus
    focus_label = reports[0]["players"][focus]["label"]
    print(f"\n=== Drizzle analysis: focus seat {ROLES[focus]} = {focus_label} ===")
    print(f"Matchup: " + " | ".join(f"{ROLES[i]}={reports[0]['players'][i]['label']}" for i in range(4)))
    print(f"TINY threshold = {TINY} ships\n")

    # Per-seed focus table
    hdr = (
        f"{'seed':>4} {'steps':>5} {'rank':>4} {'won':>3} {'alive':>5} "
        f"{'fShips':>7} {'fPlan':>5} {'nLau':>5} {'med':>4} {'mean':>6} "
        f"{'tiny%':>5} {'1sh%':>5} {'srcF%':>5} {'mInfl':>5} {'onset':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    agg = {m: [] for m in ["rank", "won", "n_launches", "median_size", "mean_size",
                            "tiny_frac", "one_ship_frac", "mean_source_frac",
                            "mean_inflight", "final_ships"]}
    onsets = []
    for rep in reports:
        m = rep["players"][focus]
        print(
            f"{rep['seed']:>4} {rep['total_steps']:>5} {m['rank']:>4} "
            f"{'Y' if m['won'] else '.':>3} {'Y' if m['alive'] else '.':>5} "
            f"{m['final_ships']:>7.0f} {m['final_planets']:>5} {m['n_launches']:>5} "
            f"{m['median_size']:>4.0f} {m['mean_size']:>6.1f} "
            f"{fmt_pct(m['tiny_frac']):>5} {fmt_pct(m['one_ship_frac']):>5} "
            f"{fmt_pct(m['mean_source_frac']):>5} {m['mean_inflight']:>5.1f} "
            f"{(m['onset_step'] if m['onset_step'] is not None else '-'):>5}"
        )
        for k in agg:
            agg[k].append(m[k] if k != "won" else (1 if m["won"] else 0))
        if m["onset_step"] is not None:
            onsets.append(m["onset_step"])

    print("-" * len(hdr))
    print(f"{'MEAN':>4} {'':>5} {np.mean(agg['rank']):>4.1f} "
          f"{np.mean(agg['won']):>3.1f} {'':>5} {np.mean(agg['final_ships']):>7.0f} "
          f"{'':>5} {np.mean(agg['n_launches']):>5.0f} {np.mean(agg['median_size']):>4.1f} "
          f"{np.mean(agg['mean_size']):>6.1f} {fmt_pct(np.mean(agg['tiny_frac'])):>5} "
          f"{fmt_pct(np.mean(agg['one_ship_frac'])):>5} {fmt_pct(np.mean(agg['mean_source_frac'])):>5} "
          f"{np.mean(agg['mean_inflight']):>5.1f}")

    # Phase breakdown for focus (shows the "onset")
    print(f"\n--- {focus_label} launch-size by game phase (mean over seeds) ---")
    print(f"{'phase':>6} {'n':>6} {'mean_sz':>8} {'med_sz':>7} {'tiny%':>6}")
    for ph in ["early", "mid", "late"]:
        ns = [rep["players"][focus]["phases"][ph]["n"] for rep in reports]
        means = [rep["players"][focus]["phases"][ph]["mean_size"] for rep in reports]
        meds = [rep["players"][focus]["phases"][ph]["median_size"] for rep in reports]
        tinys = [rep["players"][focus]["phases"][ph]["tiny_frac"] for rep in reports]
        print(f"{ph:>6} {np.mean(ns):>6.1f} {np.mean(means):>8.1f} "
              f"{np.mean(meds):>7.1f} {fmt_pct(np.mean(tinys)):>6}")
    if onsets:
        print(f"\nDrizzle onset step (median over {len(onsets)}/{len(reports)} seeds with onset): "
              f"{int(np.median(onsets))}  (range {min(onsets)}-{max(onsets)})")
    else:
        print("\nNo sustained drizzle onset detected.")

    # Cross-player comparison (mean over seeds)
    print(f"\n--- Cross-seat comparison (mean over {len(reports)} seeds) ---")
    cmp_hdr = (f"{'seat':>4} {'label':>20} {'rank':>4} {'win%':>5} {'nLau':>5} "
               f"{'med':>4} {'mean':>6} {'tiny%':>5} {'mInfl':>5}")
    print(cmp_hdr)
    print("-" * len(cmp_hdr))
    for p in range(4):
        ranks = [rep["players"][p]["rank"] for rep in reports]
        wins = [1 if rep["players"][p]["won"] else 0 for rep in reports]
        nl = [rep["players"][p]["n_launches"] for rep in reports]
        med = [rep["players"][p]["median_size"] for rep in reports]
        mean = [rep["players"][p]["mean_size"] for rep in reports]
        tiny = [rep["players"][p]["tiny_frac"] for rep in reports]
        infl = [rep["players"][p]["mean_inflight"] for rep in reports]
        print(f"{ROLES[p]:>4} {reports[0]['players'][p]['label']:>20} "
              f"{np.mean(ranks):>4.1f} {fmt_pct(np.mean(wins)):>5} {np.mean(nl):>5.0f} "
              f"{np.mean(med):>4.1f} {np.mean(mean):>6.1f} {fmt_pct(np.mean(tiny)):>5} "
              f"{np.mean(infl):>5.1f}")

    Path(args.out).write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nFull per-seed report written to {args.out}")


if __name__ == "__main__":
    main()
