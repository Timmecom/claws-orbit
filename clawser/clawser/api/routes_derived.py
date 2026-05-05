from __future__ import annotations

from fastapi import APIRouter, HTTPException

from clawser.clawser.derived import compute_metrics
from clawser.clawser.replay.store import STORE

router = APIRouter(prefix="/api/derived", tags=["derived"])


@router.get("/{replay_id}")
def derived(replay_id: str):
    try:
        return {"metrics": compute_metrics(STORE.get(replay_id))}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

