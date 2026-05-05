from __future__ import annotations

from fastapi import APIRouter, HTTPException

from clawser.clawser.model.checkpoint import list_checkpoints
from clawser.clawser.model.inference import evaluate_checkpoint
from clawser.clawser.replay.store import STORE

router = APIRouter(prefix="/api/model", tags=["model"])


@router.get("/checkpoints")
def checkpoints():
    return {"checkpoints": list_checkpoints()}


@router.post("/run")
def run_model(payload: dict):
    try:
        replay = STORE.get(str(payload["replay_id"]))
        return evaluate_checkpoint(
            replay,
            int(payload.get("step", 0)),
            payload.get("checkpoint"),
            int(payload.get("player", 0)),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

