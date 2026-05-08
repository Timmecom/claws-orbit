from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from clawser.clawser.board.info import board_info
from clawser.clawser.board.similar_seeds import build_index_with_timing, index_status, search_similar
from clawser.clawser.replay.loader import load_replay_file
from clawser.clawser.replay.store import STORE

router = APIRouter(prefix="/api/board", tags=["board"])


@router.get("/index/status")
def board_index_status():
    return index_status()


@router.post("/index/build")
def board_index_build():
    return build_index_with_timing()


@router.get("/{replay_id}")
def get_board(replay_id: str):
    try:
        return board_info(STORE.get(replay_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/{replay_id}/similar")
def similar(replay_id: str, top_k: int = 5):
    try:
        return {"results": search_similar(STORE.get(replay_id), top_k)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/load-similar")
def load_similar(payload: dict):
    path = Path(payload.get("path", ""))
    try:
        replay = STORE.add(load_replay_file(path))
        return {"replay": replay.summary()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
