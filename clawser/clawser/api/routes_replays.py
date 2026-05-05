from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from clawser.clawser.replay.loader import load_path, load_replay_file
from clawser.clawser.replay.store import STORE
from clawser.clawser.trends.events import key_events

router = APIRouter(prefix="/api", tags=["replays"])


@router.get("/replays")
def list_replays():
    return {"replays": STORE.list()}


@router.post("/replays/load-path")
def load_from_path(payload: dict):
    path = Path(payload.get("path", ""))
    try:
        replays = STORE.add_many(load_path(path))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"replays": [r.summary() for r in replays]}


@router.post("/replays/upload")
async def upload_replay(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as fh:
        shutil.copyfileobj(file.file, fh)
        temp = Path(fh.name)
    try:
        replay = STORE.add(load_replay_file(temp))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"replay": replay.summary()}


@router.get("/replay/{replay_id}")
def replay_meta(replay_id: str):
    try:
        return STORE.get(replay_id).summary()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/replay/{replay_id}/step/{step_index}")
def replay_step(replay_id: str, step_index: int):
    try:
        replay = STORE.get(replay_id)
        return replay.step_at(step_index).as_dict()
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/replay/{replay_id}/events")
def replay_events(replay_id: str):
    try:
        return {"events": key_events(STORE.get(replay_id))}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

