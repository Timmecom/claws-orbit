from __future__ import annotations

from fastapi import APIRouter, HTTPException

from clawser.clawser.replay.store import STORE
from clawser.clawser.trends.series import build_series

router = APIRouter(prefix="/api/trends", tags=["trends"])


@router.get("/{replay_id}")
def trends(replay_id: str):
    try:
        return build_series(STORE.get(replay_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

