from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

from clawser.clawser.replay.store import STORE
from clawser.clawser.summarizer.builder import build_summary
from clawser.clawser.summarizer.exporter import export_summary
from clawser.clawser.summarizer.registry import SECTIONS

router = APIRouter(prefix="/api/summary", tags=["summary"])


@router.get("/sections")
def sections():
    return {"sections": [spec.__dict__ for spec in SECTIONS.values()]}


@router.post("/{replay_id}")
def summary(replay_id: str, payload: dict):
    try:
        text = build_summary(STORE.get(replay_id), payload.get("sections"), payload.get("checkpoint"), int(payload.get("player", 0)), payload.get("step"))
        return PlainTextResponse(text)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/{replay_id}/download")
def download(replay_id: str, payload: dict):
    try:
        path = export_summary(STORE.get(replay_id), payload.get("sections"), payload.get("fmt", "md"), payload.get("checkpoint"), int(payload.get("player", 0)), payload.get("step"))
        return FileResponse(path, filename=path.name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

