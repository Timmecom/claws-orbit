from __future__ import annotations

from pathlib import Path

from submissions.package import _verify_packaged_agent_runtime


def test_existing_submission_tarballs_import_and_run_in_isolation() -> None:
    submissions_dir = Path(__file__).resolve().parents[1] / "submissions"
    tarballs = sorted(p for p in submissions_dir.glob("*.tar.gz") if p.name != "sample.tar.gz")
    assert tarballs, "expected at least one packaged submission tarball"
    for tarball in tarballs:
        _verify_packaged_agent_runtime(tarball)
