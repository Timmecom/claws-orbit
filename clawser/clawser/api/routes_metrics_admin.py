from __future__ import annotations

from fastapi import APIRouter, HTTPException

from clawser.clawser.derived import list_metrics, set_metric_enabled

router = APIRouter(prefix="/api/derived/admin", tags=["metrics-admin"])


@router.get("")
def metrics():
    return {"metrics": list_metrics()}


@router.post("")
def update_metric(payload: dict):
    try:
        return {"metric": set_metric_enabled(str(payload["name"]), bool(payload["enabled"]))}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

