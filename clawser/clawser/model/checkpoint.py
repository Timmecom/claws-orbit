from __future__ import annotations

from pathlib import Path

from clawser.clawser.config import CHECKPOINT_ROOTS, REPO_ROOT


def list_checkpoints() -> list[dict]:
    rows = []
    for root in CHECKPOINT_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.zip")):
            stat = path.stat()
            rows.append(
                {
                    "name": path.stem,
                    "path": str(path),
                    "relative_path": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
                    "size_bytes": stat.st_size,
                    "modified": stat.st_mtime,
                }
            )
    return rows


def resolve_checkpoint(path_or_name: str) -> Path:
    candidate = Path(path_or_name)
    if candidate.exists():
        return candidate
    for item in list_checkpoints():
        if path_or_name in {item["name"], item["path"], item["relative_path"]}:
            return Path(item["path"])
    raise FileNotFoundError(path_or_name)

