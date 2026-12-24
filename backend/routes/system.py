from __future__ import annotations

import asyncio
import hmac
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend import __version__
from backend.hardware import probe_hardware
from backend.models import StatsResponse
from backend.services import catalog_backup

SESSION_TOKEN_HEADER = "X-Lumina-Token"
SESSION_COOKIE_NAME = "lumina_session"
_CROSS_SITE_TAURI_ORIGINS = frozenset(
    {
        "http://tauri.localhost",
        "https://tauri.localhost",
        "tauri://localhost",
        "http://localhost:5173",
    }
)

router = APIRouter(tags=["system"])


def _token_matches(provided: Optional[str], expected: str) -> bool:
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class PatchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FaceSettings(PatchModel):
    model_name: Literal["buffalo_s", "buffalo_l"] | None = None
    det_thresh: float | None = Field(None, ge=0, le=1)
    dbscan_eps: float | None = Field(None, gt=0, le=2)
    dbscan_min_samples: int | None = Field(None, ge=1)


class SceneSettings(PatchModel):
    batch_size_gpu: int | None = Field(None, ge=1, le=256)
    zero_shot_threshold: float | None = Field(None, ge=0, le=1)
    hdbscan_min_cluster_size: int | None = Field(None, ge=2)


class LocationSettings(PatchModel):
    dbscan_eps_km: float | None = Field(None, gt=0)
    trip_gap_hours: float | None = Field(None, gt=0)


class SettingsPatch(PatchModel):
    watcher_enabled: bool | None = None
    prefer_gpu: bool | None = None
    faces: FaceSettings | None = None
    scenes: SceneSettings | None = None
    locations: LocationSettings | None = None


def _model_locked(state: Any) -> bool:
    # Changing models on an indexed catalog would replace face IDs and break manual edits.
    return bool(state.worker.active_job_id or state.db.get_conn().execute(
        "SELECT EXISTS(SELECT 1 FROM folders) OR EXISTS(SELECT 1 FROM photos)"
    ).fetchone()[0])


def _serialize_settings(config: Any, state: Any) -> Dict[str, Any]:
    root = state.worker.models_dir / "insightface" / "models"
    return {
        "face_model_options": {
            "locked": _model_locked(state),
            "installed": [name for name in ("buffalo_s", "buffalo_l")
                          if any((root / name).glob("*.onnx"))],
        },
        "watcher_enabled": bool(config.ingestion.watcher_enabled),
        "prefer_gpu": bool(config.hardware.prefer_gpu),
        "faces": {
            "model_name": config.faces.model_name,
            "det_thresh": config.faces.det_thresh,
            "dbscan_eps": config.faces.dbscan_eps,
            "dbscan_min_samples": config.faces.dbscan_min_samples,
        },
        "scenes": {
            "batch_size_gpu": config.scenes.batch_size_gpu,
            "zero_shot_threshold": config.scenes.zero_shot_threshold,
            "hdbscan_min_cluster_size": config.scenes.hdbscan_min_cluster_size,
        },
        "locations": {
            "dbscan_eps_km": config.locations.dbscan_eps_km,
            "trip_gap_hours": config.locations.trip_gap_hours,
        },
    }


@router.post("/api/auth/session")
def create_session(request: Request) -> JSONResponse:
    expected_token = request.app.state.expected_token
    session_cookie_value = request.app.state.session_cookie_value
    if expected_token is not None and not _token_matches(
        request.headers.get(SESSION_TOKEN_HEADER), expected_token
    ):
        return JSONResponse({"detail": "Authentication required"}, status_code=401)
    resp = JSONResponse({"authenticated": True}, headers={"Cache-Control": "no-store"})
    if expected_token is not None:
        origin = request.headers.get("origin")
        is_cross_site = bool(origin and origin in _CROSS_SITE_TAURI_ORIGINS)
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=session_cookie_value,
            httponly=True,
            samesite="none" if is_cross_site else "strict",
            secure=is_cross_site,
            path="/",
        )
    return resp


@router.get("/api/backups")
def backup_status(request: Request) -> Dict[str, Any]:
    data_dir = Path(request.app.state.data_dir)
    try:
        copies = catalog_backup.snapshots(data_dir)
    except (OSError, ValueError):
        raise HTTPException(503, "Cannot read catalog backups")
    return {
        "count": len(copies),
        "latest": copies[0].name if copies else None,
        "latest_ms": int(copies[0].stat().st_mtime * 1000) if copies else None,
        "warning": request.app.state.get_backup_warning(),
    }


@router.post("/api/backups")
def backup_now(request: Request) -> Dict[str, Any]:
    if request.app.state.save_snapshot("manual") is None:
        raise HTTPException(503, request.app.state.get_backup_warning())
    return backup_status(request)


@router.get("/health")
def health(request: Request) -> Dict[str, Any]:
    hw_status = request.app.state.get_hw_status()
    pending = request.app.state.pending_hw
    config = request.app.state.config
    worker = request.app.state.worker
    return {
        "status": "ok",
        "version": __version__,
        "db_ready": True,
        "hardware_pending": hw_status is pending,
        "gpu_available": hw_status.cuda_available and config.hardware.prefer_gpu,
        "device_name": hw_status.device_name or "CPU",
        "active_job": worker.active_job_id,
        "hardware": hw_status.to_dict(),
    }


@router.get("/api/stats", response_model=StatsResponse)
def get_stats(request: Request) -> StatsResponse:
    return StatsResponse(**request.app.state.db.get_stats())


def build_progress_stream(
    request: Request,
    broadcaster: Any,
    stopping: asyncio.Event,
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    q = broadcaster.subscribe(loop)

    async def event_generator():
        last_ping = loop.time()
        try:
            while not stopping.is_set():
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=1.0)
                    yield f"data: {event.model_dump_json()}\n\n"
                except asyncio.TimeoutError:
                    if loop.time() - last_ping < 15:
                        continue
                    last_ping = loop.time()
                    yield ": keep-alive\n\n"
        finally:
            broadcaster.unsubscribe(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/settings")
def get_settings(request: Request) -> Dict[str, Any]:
    with request.app.state.settings_lock:
        return _serialize_settings(request.app.state.config, request.app.state)


@router.patch("/api/settings")
def patch_settings(payload: SettingsPatch, request: Request) -> Dict[str, Any]:
    config = request.app.state.config
    cfg_path = Path(request.app.state.cfg_path)
    db = request.app.state.db
    worker = request.app.state.worker
    with request.app.state.settings_lock:
        candidate = config.model_copy(deep=True)
        if payload.watcher_enabled is not None:
            candidate.ingestion.watcher_enabled = payload.watcher_enabled
        if payload.prefer_gpu is not None:
            candidate.hardware.prefer_gpu = payload.prefer_gpu
        for group in ("faces", "scenes", "locations"):
            patch = getattr(payload, group)
            if patch is not None:
                for key, value in patch.model_dump(exclude_none=True).items():
                    setattr(getattr(candidate, group), key, value)

        if candidate.faces.model_name != config.faces.model_name:
            if _model_locked(request.app.state):
                raise HTTPException(409, "Choose the face model in an empty catalog before adding folders.")
            from backend.pipelines.face_adapter import inspect_face_model_dir

            pack = worker.models_dir / "insightface" / "models" / candidate.faces.model_name
            if not inspect_face_model_dir(pack).usable:
                raise HTTPException(422, "The selected local face model is missing or invalid.")

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=cfg_path.parent, delete=False
            ) as fh:
                temp_path = Path(fh.name)
                yaml.safe_dump(candidate.model_dump(), fh, sort_keys=False)
            os.replace(temp_path, cfg_path)
        except OSError as exc:
            raise HTTPException(500, "Could not save settings") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        watcher_changed = config.ingestion.watcher_enabled != candidate.ingestion.watcher_enabled
        face_detect_changed = (
            config.faces.model_name != candidate.faces.model_name
            or list(config.faces.det_size) != list(candidate.faces.det_size)
            or float(config.faces.det_thresh) != float(candidate.faces.det_thresh)
            or int(config.faces.min_face_size_px) != int(candidate.faces.min_face_size_px)
        )
        scene_model_changed = (
            config.scenes.model_name != candidate.scenes.model_name
            or config.scenes.pretrained != candidate.scenes.pretrained
        )
        if config.hardware.prefer_gpu != candidate.hardware.prefer_gpu:
            new_hw = probe_hardware(prefer_gpu=candidate.hardware.prefer_gpu)
            request.app.state.set_hw_status(new_hw)
            request.app.state.hardware = new_hw.to_dict()
        for group in ("hardware", "ingestion", "faces", "scenes", "locations"):
            setattr(config, group, getattr(candidate, group))
        if face_detect_changed or scene_model_changed:
            with db.write_tx() as tx:
                if face_detect_changed:
                    tx.execute("UPDATE photos SET faces_processed = 0 WHERE faces_processed = 1")
                if scene_model_changed:
                    tx.execute("UPDATE photos SET clip_embedding = NULL")
        if watcher_changed:
            worker.sync_watcher()
        suggestion_cache = getattr(request.app.state, "suggestion_cache", None)
        if suggestion_cache is not None:
            suggestion_cache.invalidate()
        return _serialize_settings(config, request.app.state)


@router.get("/api/cache/stats")
def get_cache_stats(request: Request) -> Dict[str, Any]:
    return request.app.state.cache_store.get_stats()


@router.post("/api/cache/rebuild")
def rebuild_caches(
    request: Request,
    refresh_media: bool = Query(default=False),
) -> Dict[str, Any]:
    cache_store = request.app.state.cache_store
    db = request.app.state.db
    worker = request.app.state.worker
    cache_store.clear_all()
    stats = cache_store.get_stats()
    with db.write_tx() as tx:
        tx.execute("DELETE FROM stack_snapshot")
        tx.execute("DELETE FROM stack_pair_evidence")
        if refresh_media:
            tx.execute("UPDATE photos SET faces_processed = 0, clip_embedding = NULL")
    suggestion_cache = getattr(request.app.state, "suggestion_cache", None)
    if suggestion_cache is not None:
        suggestion_cache.invalidate()
    job_id = (
        worker.enqueue_scan()
        if refresh_media
        else worker.enqueue_recluster_if_idle()
    )
    return {
        "cleared": True,
        "manual_decisions_preserved": True,
        "job_id": job_id,
        "stats": stats,
    }


@router.post("/api/jobs/recluster")
def trigger_recluster(request: Request) -> Dict[str, Any]:
    job_id = request.app.state.worker.enqueue_recluster_if_idle()
    if job_id is None:
        raise HTTPException(status_code=409, detail="A background job is already running")
    return {"job_id": job_id, "status": "queued", "queued": True}


@router.post("/api/shutdown")
async def shutdown(request: Request) -> Dict[str, str]:
    request.app.state.stopping.set()
    shutdown_cb = request.app.state.shutdown_cb
    if shutdown_cb is not None:
        shutdown_cb()
    return {"status": "shutting_down"}
