#!/usr/bin/env python3
"""submissions/packager_tournament.py — Bundle the king-of-the-hill producer
tournament agent into Kaggle-ready tar.gz submissions.

This wraps the same native `orbit_wars_rs` extension as packager_rust_rule.py,
but instead of a single fixed rule agent it ships the look-ahead controller in
_main_template_tournament.py plus the offline producer ranking
(submissions/producer_ranking.json, produced by rank_producers.py).

Two scheduling flags, exactly as requested:

    # incremental: one full-game look-ahead contest per early step (cheap per
    # turn, stays inside the ~1s free budget), champion locked once challengers
    # are exhausted.
    python submissions/packager_tournament.py --mode incremental
        -> submissions/producer_tournament_incremental.tar.gz

    # single_step: run the WHOLE tournament on the first turn, then play the
    # locked champion every step (heavier turn 0, immediate strongest mover).
    python submissions/packager_tournament.py --mode single_step
        -> submissions/producer_tournament_single_step.tar.gz

    # both (default): emit both tarballs.
    python submissions/packager_tournament.py

Output tarball layout (member names prefixed `./` for parity with sample.tar.gz):

    ./main.py
    ./orbit_wars_rs/__init__.py
    ./orbit_wars_rs/orbit_wars_rs.<abi>.so

The bundled native extension is platform/ABI specific. Kaggle runs Linux /
CPython 3.11 on x86_64, so the default `--target kaggle` pulls the matching
manylinux wheel from target/wheels (build it with
`maturin build --release --interpreter python3.11`). `--target local` bundles
this host's installed extension instead (use only when this host already IS the
Kaggle target, e.g. a Linux/cp311/x86_64 box).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

# Reuse the proven staging / tar / verification helpers from the rust-rule
# packager so the two bundlers stay byte-for-byte consistent.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import packager_rust_rule as rrp  # noqa: E402

_MAIN_TEMPLATE_FILENAME = "_main_template_tournament.py"
_RANKING_FILENAME = "producer_ranking.json"
MODES = ("incremental", "single_step")
DEFAULT_FINISHER_CHALLENGERS = ["penguin"]
DEFAULT_MIN_OVERAGE_RESERVE = 0.5


def _load_ranking(path: Path) -> tuple[list[str], list[str]]:
    """Return (ranking_2p, top4_4p) from the combined ranking file."""
    if not path.exists():
        raise SystemExit(
            f"Ranking file not found: {path}\n"
            f"Generate it first with:\n"
            f"  python submissions/rank_producers.py --games 10 --players 2\n"
            f"  python submissions/rank_producers.py --games 5  --players 4"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    ranking = data.get("ranking")
    if not isinstance(ranking, list) or not ranking:
        raise SystemExit(f"{path} has no usable 2p 'ranking' list.")
    top4 = data.get("top4_4p")
    if not isinstance(top4, list) or len(top4) != 4:
        # Fall back to the 4p section, else the first four of the 2p ranking.
        p4 = (data.get("by_players") or {}).get("4") or {}
        top4 = p4.get("top4") if isinstance(p4.get("top4"), list) else None
        if not (isinstance(top4, list) and len(top4) == 4):
            print(
                "[package] WARNING: no 4p top4 in ranking file; falling back to "
                "the first four of the 2p ranking for 4-player games. Run "
                "`rank_producers.py --players 4` for a proper 4p set."
            )
            top4 = list(ranking)[:4]
    return [str(v) for v in ranking], [str(v) for v in top4]


def _read_template() -> str:
    p = Path(__file__).resolve().parent / _MAIN_TEMPLATE_FILENAME
    if not p.exists():
        raise SystemExit(f"main.py template not found at {p}.")
    return p.read_text(encoding="utf-8")


def _render_main(
    ranking: list[str],
    top4: list[str],
    mode: str,
    finisher_challengers: list[str],
    min_overage_reserve: float,
    log_selection: bool,
) -> str:
    src = _read_template()
    src = src.replace("{{RANKING}}", repr(ranking))
    src = src.replace("{{TOP4_4P}}", repr(top4))
    src = src.replace("{{MODE}}", mode)
    src = src.replace("{{FINISHER_CHALLENGERS}}", repr(list(finisher_challengers)))
    src = src.replace("{{MIN_OVERAGE_RESERVE}}", repr(float(min_overage_reserve)))
    src = src.replace("{{LOG_SELECTION}}", repr(bool(log_selection)))
    # Guard against an unfilled placeholder slipping through.
    if "{{" in src:
        leftover = src[src.index("{{"): src.index("{{") + 40]
        raise SystemExit(f"Unfilled template placeholder near: {leftover!r}")
    return src


def _package_one(
    mode: str,
    ranking: list[str],
    top4: list[str],
    out_path: Path,
    target: str,
    py_tag: str,
    finisher_challengers: list[str],
    min_overage_reserve: float,
    log_selection: bool,
    no_verify: bool,
    keep_build: bool,
) -> None:
    print(f"[package] mode       = {mode}")
    print(f"[package] target     = {target}")
    print(f"[package] ranking 2p = {ranking}")
    print(f"[package] top4 4p    = {top4}")
    print(f"[package] finishers  = {finisher_challengers}")
    print(f"[package] output     = {out_path}")

    stage = Path(tempfile.mkdtemp(prefix="tournament_pkg_"))
    try:
        # 1. native orbit_wars_rs/ package (platform-correct for the target).
        if target == "kaggle":
            ext_name = rrp._stage_extension_from_wheel(stage / "orbit_wars_rs", py_tag)
        else:
            ext_name = rrp._stage_extension_local(stage / "orbit_wars_rs")
        print(f"[package] bundled orbit_wars_rs/ (ext = {ext_name})")

        # 2. main.py (rendered from the template with the baked-in ranking/mode).
        main_src = _render_main(
            ranking, top4, mode, finisher_challengers, min_overage_reserve, log_selection
        )
        (stage / "main.py").write_text(main_src, encoding="utf-8")
        print(f"[package] generated main.py ({len(main_src):,} chars)")

        # 3. tar it up.
        n_members, size = rrp._make_tar(stage, out_path)
        print(f"[package] wrote {out_path}  ({size:,} bytes, {n_members} members)")

        # 4. shape check.
        expected = {"main.py", "orbit_wars_rs"}
        import tarfile

        with tarfile.open(out_path, "r:gz") as tf:
            top = set()
            for m in tf.getmembers():
                parts = m.name.split("/")
                if len(parts) >= 2 and parts[0] == ".":
                    top.add(parts[1])
                elif parts:
                    top.add(parts[0])
            top.discard("")
            top.discard(".")
        missing = expected - top
        if missing:
            raise SystemExit(f"tarball missing expected entries: {missing}")
        print(f"[package] tarball top-level: {sorted(top)}")

        # 5. verify (runtime import if the ext matches this host, else structural).
        if no_verify:
            print("[package] verify SKIPPED (--no-verify)")
        elif rrp._ext_importable_locally(ext_name):
            rrp._verify_packaged_agent_runtime(out_path)
        else:
            rrp._verify_structural(out_path, ext_name, require_linux=(target == "kaggle"))
        print(f"[package] OK ({mode})\n")
    finally:
        if keep_build:
            print(f"[package] staging dir kept at: {stage}")
        else:
            shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bundle the king-of-the-hill producer tournament agent."
    )
    parser.add_argument(
        "--mode", choices=(*MODES, "both"), default="both",
        help="Scheduling mode to package. 'both' (default) emits both tarballs.",
    )
    parser.add_argument(
        "--ranking", type=Path,
        default=REPO_ROOT / "submissions" / _RANKING_FILENAME,
        help="Producer ranking JSON from rank_producers.py.",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output tar.gz (only valid with a single --mode, not 'both').",
    )
    parser.add_argument(
        "--target", choices=("kaggle", "local"), default="kaggle",
        help="kaggle (default): bundle the Linux/cp311 manylinux wheel from "
             "target/wheels. local: bundle this host's installed extension.",
    )
    parser.add_argument("--py-tag", default=rrp.KAGGLE_PY_TAG,
                        help=f"CPython tag for the Kaggle wheel (default {rrp.KAGGLE_PY_TAG}).")
    parser.add_argument("--finisher", nargs="*", default=DEFAULT_FINISHER_CHALLENGERS,
                        help="Challengers appended after the producers (penguin last).")
    parser.add_argument("--min-overage-reserve", type=float, default=DEFAULT_MIN_OVERAGE_RESERVE,
                        help="Overage seconds to keep in reserve before a contest.")
    parser.add_argument("--no-log", action="store_true",
                        help="Disable the stderr selection log baked into the agent.")
    parser.add_argument("--no-verify", action="store_true", help="Skip verification.")
    parser.add_argument("--keep-build", action="store_true",
                        help="Keep the staging directory for inspection.")
    args = parser.parse_args()

    ranking, top4 = _load_ranking(args.ranking)

    modes = list(MODES) if args.mode == "both" else [args.mode]
    if args.output is not None and len(modes) != 1:
        raise SystemExit("--output is only valid with a single --mode (not 'both').")

    for mode in modes:
        out_path = (
            args.output.resolve()
            if args.output is not None
            else (REPO_ROOT / "submissions" / f"producer_tournament_{mode}.tar.gz").resolve()
        )
        _package_one(
            mode=mode,
            ranking=ranking,
            top4=top4,
            out_path=out_path,
            target=args.target,
            py_tag=args.py_tag,
            finisher_challengers=args.finisher,
            min_overage_reserve=args.min_overage_reserve,
            log_selection=not args.no_log,
            no_verify=args.no_verify,
            keep_build=args.keep_build,
        )


if __name__ == "__main__":
    main()
