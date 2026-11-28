"""Annotation Studio endpoints: review cases, suggestions, undoable edits."""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from app.dependencies import annotation_store, dataset_registry
from app.routers.camera_review import service as review_service
from app.services.camera_review import ReviewConflict
from app.services.studio import StudioService
from app.services.studio_pipeline import PipelineService

router = APIRouter(prefix='/studio', tags=['studio'])
service = StudioService(annotation_store, dataset_registry, review_service, os.getenv('WORKER_URL', 'http://localhost:8010'))
pipeline = PipelineService(service)


class EditRequest(BaseModel):
    kind: str = 'edit'
    label: str = ''
    labels: dict[str, str] | None = None
    note: str = ''
    decision: str | None = None
    issue_ids: list[str] = Field(default_factory=list)
    case_ids: list[str] = Field(default_factory=list)
    resolve_tracks: list[str] = Field(default_factory=list)
    changes: list[dict[str, Any]] = Field(default_factory=list)
    track_ops: list[dict[str, Any]] = Field(default_factory=list)
    interpolate: list[dict[str, Any]] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    box: dict[str, Any]


class StaticSpanRequest(BaseModel):
    w: list[float] = Field(min_length=3, max_length=3)
    q: list[float] = Field(min_length=4, max_length=4)
    size: dict[str, float]


class PipelineRequest(BaseModel):
    settings: dict[str, Any] = Field(default_factory=dict)
    fresh: bool = False


class DetectRequest(BaseModel):
    model_profile_id: str
    score_threshold: float = Field(default=0.3, ge=0, le=1)


def call(sid, fn, *args, **kwargs):
    try:
        dataset_registry.get(sid)
        return fn(sid, *args, **kwargs)
    except ReviewConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except (KeyError, FileNotFoundError, IndexError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get('/{sid}/session')
def session(sid: str):
    return call(sid, service.session)


@router.get('/{sid}/overview')
def overview(sid: str):
    return call(sid, service.overview)


@router.get('/{sid}/poses')
def poses(sid: str):
    return Response(call(sid, service.poses_bytes), media_type='application/octet-stream')


@router.get('/{sid}/cases')
def cases(sid: str, status: str = 'pending', source: str = 'all', search: str = ''):
    return call(sid, service.cases, status, source, search)


@router.get('/{sid}/frames/{index}/boxes')
def frame_boxes(sid: str, index: int):
    return call(sid, service.frame_boxes, index)


@router.get('/{sid}/frames/{index}/issues')
def frame_issues(sid: str, index: int):
    return call(sid, service.frame_issues, index)


@router.get('/{sid}/frames/{index}/instances')
def instances(sid: str, index: int):
    return call(sid, service.instances, index)


@router.get('/{sid}/frames/{index}/instances.png')
def instances_png(sid: str, index: int):
    return Response(call(sid, service.instances_png, index), media_type='image/png', headers={'Cache-Control': 'max-age=3600'})


@router.post('/{sid}/frames/{index}/evaluate')
def evaluate(sid: str, index: int, payload: EvaluateRequest):
    return call(sid, service.evaluate, index, payload.box)


@router.post('/{sid}/frames/{index}/detect')
async def detect(sid: str, index: int, payload: DetectRequest):
    try:
        dataset_registry.get(sid)
        return await service.detect(sid, index, payload.model_profile_id, payload.score_threshold)
    except (KeyError, IndexError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get('/{sid}/tracks')
def tracks(sid: str, search: str = '', limit: int = 2000):
    return call(sid, service.tracks, search, limit)


@router.get('/{sid}/objects')
def objects(sid: str):
    return call(sid, service.objects)


@router.get('/{sid}/tracks/{track_id}/pin')
def pin(sid: str, track_id: str):
    return call(sid, service.pin, track_id)


@router.post('/{sid}/static/plan')
def static_plan(sid: str):
    """Read-only preview: how many static tracks get pinned and how many frames they are filled into."""
    return call(sid, service.static_plan)


@router.post('/{sid}/static/apply')
def static_apply(sid: str):
    return call(sid, service.static_apply)


@router.get('/{sid}/pipeline')
def pipeline_status(sid: str):
    return call(sid, pipeline.status)


@router.put('/{sid}/pipeline/settings')
def pipeline_settings(sid: str, payload: PipelineRequest):
    return call(sid, pipeline.save_settings, payload.settings)


@router.post('/{sid}/pipeline/detect')
def pipeline_detect(sid: str, payload: PipelineRequest):
    """Run every enabled model on every frame (fresh: a new detection run, else continue the latest)."""
    return call(sid, pipeline.start_detection, payload.settings, payload.fresh)


@router.post('/{sid}/pipeline/preview')
def pipeline_preview(sid: str, payload: PipelineRequest):
    """Read-only: boxes per class that pass the filter."""
    return call(sid, pipeline.preview, payload.settings)


@router.post('/{sid}/pipeline/track')
def pipeline_track(sid: str, payload: PipelineRequest):
    """Filter and link the latest detections into a staged layer (not shown until published)."""
    return call(sid, pipeline.start_tracking, payload.settings)


@router.post('/{sid}/pipeline/publish')
def pipeline_publish(sid: str):
    """Back up the current layers and Studio history, then make the staged tracking result the active layer."""
    return call(sid, pipeline.start_publish)


@router.post('/{sid}/pipeline/cancel')
def pipeline_cancel(sid: str):
    return call(sid, pipeline.cancel)


@router.get('/{sid}/tracklist.csv')
def tracklist_export(sid: str):
    """Every saved box of the active annotations as one scene CSV (see studio_tracklist.py for the columns)."""
    name, text = call(sid, pipeline.export_csv)
    return Response(text, media_type='text/csv; charset=utf-8', headers={'Content-Disposition': f'attachment; filename="{name}"'})


@router.post('/{sid}/tracklist')
async def tracklist_import(sid: str, request: Request, name: str = ''):
    """Make a scene CSV (request body) the active annotations; the current ones are backed up first."""
    try:
        text = (await request.body()).decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise HTTPException(400, 'CSV must be UTF-8') from exc
    return call(sid, pipeline.start_import, text, name)


@router.get('/{sid}/tracks/{track_id}')
def track(sid: str, track_id: str):
    return call(sid, service.track, track_id)


@router.post('/{sid}/tracks/{track_id}/static-span')
def static_span(sid: str, track_id: str, payload: StaticSpanRequest):
    """Read-only: frames a static object pinned at (w, q) would be filled into."""
    return call(sid, service.static_span, track_id, payload.w, payload.q, payload.size)


@router.get('/{sid}/issues/{issue_id}')
def issue(sid: str, issue_id: str):
    return call(sid, service.issue, issue_id)


@router.get('/{sid}/issues/{issue_id}/suggestion')
def suggestion(sid: str, issue_id: str):
    return call(sid, service.suggest, issue_id)


@router.post('/{sid}/edits')
def edit(sid: str, payload: EditRequest):
    return call(sid, service.edit, payload.model_dump())


@router.get('/{sid}/history')
def history(sid: str, limit: int = 200):
    return call(sid, service.history, limit)


@router.get('/{sid}/history/{action_id}')
def action(sid: str, action_id: str):
    return call(sid, service.action, action_id)


@router.post('/{sid}/history/{action_id}/undo')
def undo(sid: str, action_id: str):
    return call(sid, service.undo, action_id)


@router.post('/{sid}/history/{action_id}/redo')
def redo(sid: str, action_id: str):
    return call(sid, service.redo, action_id)


# ------------------------------------------------------------- window sync
# Studio windows on any port (3400, 3401, ...) join this relay; every message is passed
# to the other windows unchanged (state patches, snapshots, frame readiness).
peers: dict[WebSocket, str] = {}
relay_loop: asyncio.AbstractEventLoop | None = None


async def relay(source: WebSocket | None, text: str) -> None:
    for peer in list(peers):
        if peer is source:
            continue
        try:
            await peer.send_text(text)
        except Exception:  # noqa: BLE001 - a closed window simply leaves
            peers.pop(peer, None)


@router.websocket('/sync')
async def sync(websocket: WebSocket, client: str = '', name: str = ''):
    global relay_loop
    await websocket.accept()
    peers[websocket] = client; relay_loop = asyncio.get_running_loop()
    try:
        while True:
            await relay(websocket, await websocket.receive_text())
    except WebSocketDisconnect:
        pass
    finally:
        peers.pop(websocket, None)
        if client:
            await relay(None, json.dumps({'t': 'bye', 'from': client}))


def announce(message: dict) -> None:
    """Tell every Studio window about a server-side change (callable from worker threads)."""
    if relay_loop is not None and peers:
        asyncio.run_coroutine_threadsafe(relay(None, json.dumps(message)), relay_loop)


# A published tracking result replaces the active layer: every window starts over on it.
pipeline.on_publish = lambda sid, run: announce({'t': 'published', 'from': 'server', 'sid': sid, 'run': run})
