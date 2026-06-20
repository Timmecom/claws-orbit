"""Download + selective extraction of the Kaggle Orbit Wars episode dataset.

The full zip is ~1.4 GB and ~3500 episodes; we only need a small local subset to
develop the pipeline (the owner scales up on their own server later). We pick the
top-scoring games per agent count from the bundled ``manifest.csv`` (already
sorted best-first), so we train on competent ("top player") play.

Usage:
    python -m outlook.outlook.data.fetch --zip <path> --per-mode 25
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

from ..config import DATASET_SLUG

ROOT = Path(__file__).resolve().parents[3]   # repo root
RAW_DIR = ROOT / "outlook" / "data" / "raw"
EPISODES_DIR = ROOT / "outlook" / "data" / "episodes"
ZIP_PATH = RAW_DIR / "episodes.zip"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET_SLUG}"


def download(dest: Path = ZIP_PATH) -> Path:
    """Download the dataset zip (public, no auth token needed)."""
    import urllib.request as u
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = u.Request(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0"})
    print(f"downloading {DOWNLOAD_URL} -> {dest}")
    u.urlretrieve(req.full_url, dest)
    return dest


def select_top(zf: zipfile.ZipFile, counts: dict[int, int]) -> dict[int, list[str]]:
    """Return {agent_count: [episode_id, ...]} of the top games per mode.

    ``counts`` maps agent_count -> how many top games to take (0 to skip).
    manifest.csv columns: episode_id,create_time,avg_score,min_score,sum_score,
    agent_count,size_bytes  (already sorted best-first by avg_score).
    """
    rows = list(csv.DictReader(io.StringIO(zf.read("manifest.csv").decode())))
    rows.sort(key=lambda r: float(r["avg_score"]), reverse=True)
    chosen: dict[int, list[str]] = {n: [] for n in counts}
    for r in rows:
        n = int(r["agent_count"])
        if n in chosen and len(chosen[n]) < counts[n]:
            chosen[n].append(r["episode_id"])
    return chosen


def extract(zip_path: Path = ZIP_PATH, counts: dict[int, int] | None = None) -> dict[int, list[Path]]:
    """Extract the top games per mode into episodes/2p and /4p.

    ``counts`` maps agent_count -> number of games (0 skips that mode).
    """
    counts = counts or {2: 25, 4: 25}
    out: dict[int, list[Path]] = {n: [] for n in counts}
    with zipfile.ZipFile(zip_path) as zf:
        chosen = select_top(zf, counts)
        for n, ids in chosen.items():
            if not ids:
                continue
            sub = EPISODES_DIR / f"{n}p"
            sub.mkdir(parents=True, exist_ok=True)
            for eid in ids:
                data = zf.read(f"{eid}.json")
                dest = sub / f"episode-{eid}.json"
                dest.write_bytes(data)
                out[n].append(dest)
        # keep the manifest alongside the subset for reference
        (EPISODES_DIR / "manifest.csv").write_bytes(zf.read("manifest.csv"))
    for n, paths in out.items():
        if paths:
            print(f"  {n}p: extracted {len(paths)} episodes -> {EPISODES_DIR / f'{n}p'}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ZIP_PATH))
    ap.add_argument("--per-mode", type=int, default=None,
                    help="take this many top games of BOTH 2p and 4p")
    ap.add_argument("--p4", type=int, default=None, help="number of top 4p games")
    ap.add_argument("--p2", type=int, default=None, help="number of top 2p games")
    ap.add_argument("--download", action="store_true", help="download the zip first")
    args = ap.parse_args()
    if args.download:
        download(Path(args.zip))
    if args.per_mode is not None:
        counts = {2: args.per_mode, 4: args.per_mode}
    else:
        counts = {2: args.p2 or 0, 4: args.p4 or 0}
    extract(Path(args.zip), counts)
