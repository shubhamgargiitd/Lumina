from __future__ import annotations

import asyncio
import io
import logging
import mimetypes
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import yaml
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from backend import __version__
from backend.config import AppConfig
from backend.db import Database
from backend.photo_filters import LibraryFilters
from backend.hardware import HardwareStatus, probe_hardware
from backend.routes.library import router as library_router
from backend.routes.people import router as people_router
from backend.routes.search import router as search_router
from backend.routes.stacks import router as stacks_router
from backend.services.cache_store import PersistentCacheStore
from backend.services import catalog_backup
from backend.models import (
    CategoriesResponse,
    CategoryScoreOut,
    CategorySummaryOut,
    FaceDetectionOut,
    FolderCreateRequest,
    FolderCreateResponse,
    FolderListResponse,
    FolderOut,
    JobAcceptedResponse,
    PeopleListResponse,
    PersonClusterOut,
    PhotoDetail,
    PhotoListResponse,
    PhotoSummary,
    RenameRequest,
    ScanJobRequest,
    SceneClusterOut,
    StatsResponse,
    TripClusterOut,
    TripsListResponse,
    UndoAssignmentInfoOut,
    UndoMergeInfoOut,
)
from backend.services.identity_suggestions import SuggestionCache
from backend.services.people_ops import get_or_create_face_crop, get_people_overview
from backend.worker import BackgroundWorker, ProgressBroadcaster

logger = logging.getLogger(__name__)

BROWSER_UNSUPPORTED_EXTS = {".heic", ".heif", ".tif", ".tiff"}


def _contained_file(root: Path, candidate: Path) -> Path | None:
    try:
        path = candidate.resolve(strict=True)
        if path.is_relative_to(root) and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    return None


class PatchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FaceSettings(PatchModel):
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


def create_app(
    config: AppConfig,
    data_dir: Path,
    shutdown_cb: Optional[Callable[[], None]] = None,
    config_path: Optional[Path] = None,
    defer_probe: bool = False,
) -> FastAPI:
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = config_path or (data_dir / "config.yaml")
    catalog = data_dir / "gallery.db"
    backup_warning = None

    def save_snapshot(kind: str):
        nonlocal backup_warning
        try:
            path = catalog_backup.create(data_dir, kind)
            backup_warning = None
            logger.info("Verified catalog snapshot", extra={"catalog_event": "backup"})
            return path
        except Exception:
            backup_warning = "Backup failed. Check free space and catalog permissions."
            logger.exception("Catalog backup failed", extra={"catalog_event": "backup_failed"})
            return None

    # Database.__init__ runs migrations, so protect the previous schema first.
    if catalog.is_file() and catalog.stat().st_size:
        save_snapshot("auto")
    db = Database(catalog)
    broadcaster = ProgressBroadcaster()
    worker = BackgroundWorker(db, data_dir, config, broadcaster)
    pending = HardwareStatus(False, "Detecting hardware", "Pending", [])
    hw_status = pending if defer_probe else probe_hardware(prefer_gpu=config.hardware.prefer_gpu)
    settings_lock = threading.Lock()
    stopping = asyncio.Event()

    def detect_hardware():
        nonlocal hw_status
        try:
            detected = probe_hardware(prefer_gpu=config.hardware.prefer_gpu)
        except Exception:
            logger.exception("Hardware detection failed")
            detected = HardwareStatus(False, None, "CPUExecutionProvider", [], "Hardware probe failed")
        with settings_lock:
            if hw_status is pending:
                app.state.hardware = detected.to_dict()
                hw_status = detected

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = db
        app.state.worker = worker
        app.state.broadcaster = broadcaster
        app.state.data_dir = data_dir
        app.state.clip_model_cache = {}
        app.state.suggestion_cache = SuggestionCache()
        app.state.config = config
        app.state.hardware = hw_status.to_dict()
        if hw_status is pending:
            threading.Thread(target=detect_hardware, name="hardware-probe", daemon=True).start()
        async def daily():
            while True:
                await asyncio.sleep(86400)
                await asyncio.to_thread(save_snapshot, "auto")

        worker.start()
        timer = asyncio.create_task(daily())
        try:
            yield
        finally:
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)
            if worker.stop():
                db.close()
                await asyncio.to_thread(save_snapshot, "auto")

    app = FastAPI(
        title="Local Photo Gallery API",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def check_browser_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in config.server.cors_origins:
            return JSONResponse({"detail": "Untrusted origin"}, status_code=403)
        return await call_next(request)

    @app.get("/api/backups")
    def backup_status():
        try:
            copies = catalog_backup.snapshots(data_dir)
        except (OSError, ValueError):
            raise HTTPException(503, "Cannot read catalog backups")
        return {
            "count": len(copies),
            "latest": copies[0].name if copies else None,
            "latest_ms": int(copies[0].stat().st_mtime * 1000) if copies else None,
            "warning": backup_warning,
        }

    @app.post("/api/backups")
    def backup_now():
        if save_snapshot("manual") is None:
            raise HTTPException(503, backup_warning)
        return backup_status()

    @app.get("/health")
    def health() -> Dict[str, Any]:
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

    @app.get("/api/stats", response_model=StatsResponse)
    def get_stats() -> StatsResponse:
        return StatsResponse(**db.get_stats())

    @app.get("/api/folders", response_model=FolderListResponse)
    def list_folders() -> FolderListResponse:
        rows = db.list_folders()
        return FolderListResponse(items=[FolderOut(**r) for r in rows])

    @app.post("/api/folders", response_model=FolderCreateResponse)
    def add_folder(payload: FolderCreateRequest) -> FolderCreateResponse:
        folder_path = Path(payload.path)
        if not folder_path.exists() or not folder_path.is_dir():
            raise HTTPException(
                status_code=400, detail=f"Directory does not exist: {payload.path}"
            )
        folder = db.add_or_get_folder(str(folder_path))
        worker.sync_watcher()
        job_id = (
            worker.enqueue_scan(folder_id=int(folder["id"]))
            if payload.trigger_scan
            else None
        )
        return FolderCreateResponse(folder=FolderOut(**folder), job_id=job_id)

    @app.post("/api/folders/{folder_id}/rescan", response_model=JobAcceptedResponse)
    def rescan_folder(folder_id: int) -> JobAcceptedResponse:
        if db.get_folder(folder_id) is None:
            raise HTTPException(status_code=404, detail="Folder not found")
        job_id = worker.enqueue_scan(folder_id=folder_id)
        return JobAcceptedResponse(job_id=job_id)

    @app.delete("/api/folders/{folder_id}")
    def delete_folder(folder_id: int) -> Dict[str, bool]:
        deleted, orphan_thumbs, orphan_avatars = db.delete_folder(folder_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Folder not found")
        worker.sync_watcher()
        thumbs_root = data_dir / "thumbnails"
        avatars_root = data_dir / "avatars"
        for root, paths in ((thumbs_root, orphan_thumbs), (avatars_root, orphan_avatars)):
            for rel in paths:
                cached = _contained_file(root, root / rel)
                if cached and cached.suffix.lower() == ".webp":
                    try:
                        cached.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("Could not remove cached image %s: %s", cached, exc)
        return {"deleted": True}

    @app.post("/api/jobs/scan", response_model=JobAcceptedResponse)
    def trigger_scan(payload: ScanJobRequest) -> JobAcceptedResponse:
        if payload.folder_id is not None and db.get_folder(payload.folder_id) is None:
            raise HTTPException(status_code=404, detail="Folder not found")
        job_id = worker.enqueue_scan(
            folder_id=payload.folder_id,
            recluster_only=payload.recluster_only,
        )
        return JobAcceptedResponse(job_id=job_id)

    @app.patch("/api/stacks/{stack_id}")
    def edit_stack(
        stack_id: str,
        cover: Optional[int] = None,
        expanded: Optional[bool] = None,
        reset_cover: bool = False,
    ):
        from backend.stacks import photo_key
        import json as _json

        with db.write_tx() as conn:
            member_rows = conn.execute(
                "SELECT m.photo_id, p.file_path, p.sha256 FROM stack_members m JOIN photos p ON p.id=m.photo_id "
                "WHERE m.stack_id=? AND m.digest=p.sha256 ORDER BY m.photo_id ASC",
                (stack_id,),
            ).fetchall()
            ids = {int(r["photo_id"]) for r in member_rows}
            if len(ids) < 2 or (cover is not None and not reset_cover and cover not in ids):
                raise HTTPException(409, "Stack changed. Refresh the gallery.")
            key_by_id = {int(r["photo_id"]): photo_key(str(r["file_path"]), str(r["sha256"])) for r in member_rows}
            member_keys_json = _json.dumps(sorted(key_by_id.values()))
            cover_key = key_by_id.get(int(cover)) if (cover is not None and not reset_cover) else None
            conn.execute("INSERT OR IGNORE INTO stack_preferences(stack_id) VALUES (?)", (stack_id,))
            if reset_cover:
                conn.execute(
                    "UPDATE stack_preferences SET cover=NULL, cover_photo_key=NULL, "
                    "expanded=COALESCE(?,expanded), member_keys_json=? WHERE stack_id=?",
                    (expanded, member_keys_json, stack_id),
                )
            else:
                conn.execute(
                    "UPDATE stack_preferences SET cover=COALESCE(?,cover), "
                    "expanded=COALESCE(?,expanded), "
                    "cover_photo_key=COALESCE(?,cover_photo_key), "
                    "member_keys_json=? WHERE stack_id=?",
                    (cover, expanded, cover_key, member_keys_json, stack_id),
                )
        return {"ok": True}

    @app.get("/api/photos", response_model=PhotoListResponse)
    def list_photos(
        library: LibraryFilters = Depends(),
        date_from: str | None = None,
        date_to: str | None = None,
        grouped: bool = False,
        stacks_only: bool = False,
        stack_id: Optional[str] = None,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
        folder_id: Optional[int] = Query(default=None),
        person_id: Optional[int] = Query(default=None),
        trip_id: Optional[int] = Query(default=None),
        category: Optional[str] = Query(default=None),
        scene_cluster_id: Optional[int] = Query(default=None),
        search: Optional[str] = Query(default=None),
        sort: str = Query(default="date_desc", pattern="^(date_desc|date_asc)$"),
    ) -> PhotoListResponse:
        rows, total, stack_count = db.query_photo_page(
            library=library, date_from=date_from, date_to=date_to,
            grouped=grouped,
            stacks_only=stacks_only,
            stack_id=stack_id,
            offset=offset,
            limit=limit,
            folder_id=folder_id,
            person_id=person_id,
            trip_id=trip_id,
            category=category,
            scene_cluster_id=scene_cluster_id,
            search=search,
            sort=sort,
        )
        items = [
            PhotoSummary(
                **r,
                thumbnail_url=f"/api/media/thumb/{r['id']}",
            )
            for r in rows
        ]
        return PhotoListResponse(items=items, total=total, stack_count=stack_count, offset=offset, limit=limit)

    @app.get("/api/photos/{photo_id}", response_model=PhotoDetail)
    def get_photo_detail(photo_id: int) -> PhotoDetail:
        detail = db.get_photo_detail(photo_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Photo not found")
        return PhotoDetail(
            favorite=bool(detail["favorite"]),
            id=detail["id"],
            folder_id=detail["folder_id"],
            folder_path=detail["folder_path"],
            file_path=detail["file_path"],
            file_name=detail["file_name"],
            file_size=detail["file_size"],
            sha256=detail["sha256"],
            width=detail["width"],
            height=detail["height"],
            taken_at=detail["taken_at"],
            effective_at=detail["effective_at"],
            camera_make=detail["camera_make"],
            camera_model=detail["camera_model"],
            lens_model=detail["lens_model"],
            exif=detail["exif"],
            gps_lat=detail["gps_lat"],
            gps_lon=detail["gps_lon"],
            trip_cluster_id=detail["trip_cluster_id"],
            trip_name=detail["trip_name"],
            scene_cluster_id=detail["scene_cluster_id"],
            scene_theme_label=detail["scene_theme_label"],
            scene_category=detail["scene_category"],
            scene_category_score=detail["scene_category_score"],
            categories=[CategoryScoreOut(**c) for c in detail["categories"]],
            faces=[FaceDetectionOut(**f) for f in detail["faces"]],
            thumbnail_url=f"/api/media/thumb/{photo_id}",
            full_url=f"/api/media/full/{photo_id}",
        )

    @app.get("/api/people", response_model=PeopleListResponse)
    def list_people() -> PeopleListResponse:
        overview = get_people_overview(db)
        items = [
            PersonClusterOut(
                id=r["id"],
                name=r["name"],
                is_user_named=bool(r["is_user_named"]),
                avatar_url=f"/api/media/avatar/{r['id']}" if r.get("avatar_path") else None,
                face_count=r["face_count"],
                photo_count=r["photo_count"],
                sample_face_urls=r.get("sample_face_urls", []),
            )
            for r in overview["items"]
        ]
        latest = overview.get("latest_merge")
        latest_assign = overview.get("latest_assignment")
        return PeopleListResponse(
            items=items,
            unassigned_faces=overview["unassigned_faces"],
            membership_version=overview["membership_version"],
            can_undo_merge=overview["can_undo_merge"],
            latest_merge=UndoMergeInfoOut(**latest) if latest else None,
            can_undo_assignment=overview.get("can_undo_assignment", False),
            latest_assignment=UndoAssignmentInfoOut(**latest_assign) if latest_assign else None,
            unresolved_decisions=overview["unresolved_decisions"],
        )

    app.include_router(library_router)
    app.include_router(people_router)
    app.include_router(search_router)
    app.include_router(stacks_router)

    @app.get("/api/trips", response_model=TripsListResponse)
    def list_trips() -> TripsListResponse:
        rows = db.list_trips()
        items = [
            TripClusterOut(
                id=r["id"],
                name=r["name"],
                is_user_named=bool(r["is_user_named"]),
                place_name=r["place_name"],
                admin1=r["admin1"],
                country_code=r["country_code"],
                center_lat=r["center_lat"],
                center_lon=r["center_lon"],
                start_at=r["start_at"],
                end_at=r["end_at"],
                photo_count=r["photo_count"],
                cover_photo_id=r["cover_photo_id"],
                cover_thumbnail_url=(
                    f"/api/media/thumb/{r['cover_photo_id']}"
                    if r.get("cover_photo_id")
                    else None
                ),
            )
            for r in rows
        ]
        return TripsListResponse(items=items)

    @app.patch("/api/trips/{trip_id}", response_model=TripClusterOut)
    def rename_trip(trip_id: int, payload: RenameRequest) -> TripClusterOut:
        updated = db.rename_trip(trip_id, payload.name)
        if updated is None:
            raise HTTPException(status_code=404, detail="Trip cluster not found")
        return TripClusterOut(
            id=updated["id"],
            name=updated["name"],
            is_user_named=bool(updated["is_user_named"]),
            place_name=updated["place_name"],
            admin1=updated["admin1"],
            country_code=updated["country_code"],
            center_lat=updated["center_lat"],
            center_lon=updated["center_lon"],
            start_at=updated["start_at"],
            end_at=updated["end_at"],
            photo_count=updated["photo_count"],
            cover_photo_id=updated["cover_photo_id"],
            cover_thumbnail_url=(
                f"/api/media/thumb/{updated['cover_photo_id']}"
                if updated.get("cover_photo_id")
                else None
            ),
        )

    @app.get("/api/categories", response_model=CategoriesResponse)
    def list_categories() -> CategoriesResponse:
        zero_shot_rows, theme_rows = db.list_categories()
        zero_shot = [
            CategorySummaryOut(
                name=r["name"],
                photo_count=r["photo_count"],
                cover_photo_id=r["cover_photo_id"],
                cover_thumbnail_url=(
                    f"/api/media/thumb/{r['cover_photo_id']}"
                    if r.get("cover_photo_id")
                    else None
                ),
            )
            for r in zero_shot_rows
        ]
        themes = [
            SceneClusterOut(
                id=r["id"],
                label=r["label"],
                source=r["source"],
                photo_count=r["photo_count"],
                cover_photo_id=r["cover_photo_id"],
                cover_thumbnail_url=(
                    f"/api/media/thumb/{r['cover_photo_id']}"
                    if r.get("cover_photo_id")
                    else None
                ),
            )
            for r in theme_rows
        ]
        return CategoriesResponse(zero_shot=zero_shot, themes=themes)

    @app.get("/api/media/thumb/{photo_id}")
    def get_thumbnail(photo_id: int) -> FileResponse:
        media = db.get_photo_media_paths(photo_id)
        if media is None or not media.get("thumbnail_path"):
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        root = data_dir / "thumbnails"
        thumb_path = _contained_file(root, root / media["thumbnail_path"])
        if thumb_path is None:
            raise HTTPException(status_code=404, detail="Thumbnail file missing")
        return FileResponse(
            thumb_path,
            media_type="image/webp",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/media/avatar/{person_id}")
    def get_avatar(person_id: int) -> FileResponse:
        avatar_rel = db.get_person_avatar_path(person_id)
        if not avatar_rel:
            raise HTTPException(status_code=404, detail="Avatar not found")
        root = data_dir / "avatars"
        avatar_path = _contained_file(root, root / avatar_rel)
        if avatar_path is None:
            raise HTTPException(status_code=404, detail="Avatar file missing")
        return FileResponse(
            avatar_path,
            media_type="image/webp",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/media/face/{face_id}")
    def get_face_crop(face_id: int) -> FileResponse:
        crop_path = get_or_create_face_crop(db, data_dir, face_id)
        if crop_path is None:
            raise HTTPException(status_code=404, detail="Face crop not found")
        root = data_dir / "face_crops"
        contained = _contained_file(root, crop_path)
        if contained is None:
            raise HTTPException(status_code=404, detail="Face crop missing")
        return FileResponse(
            contained,
            media_type="image/webp",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/media/full/{photo_id}")
    def get_full_photo(photo_id: int):
        media = db.get_photo_media_paths(photo_id)
        if media is None:
            raise HTTPException(status_code=404, detail="Photo not found")
        file_path = _contained_file(Path(media["folder_path"]), Path(media["file_path"]))
        if file_path is None:
            raise HTTPException(status_code=404, detail="Photo file missing on disk")

        if file_path.suffix.lower() in BROWSER_UNSUPPORTED_EXTS:
            try:
                with Image.open(file_path) as raw_img:
                    img = ImageOps.exif_transpose(raw_img)
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=92)
                    buf.seek(0)
                return StreamingResponse(
                    buf,
                    media_type="image/jpeg",
                    headers={"Cache-Control": "no-cache"},
                )
            except Exception as exc:
                raise HTTPException(status_code=422, detail="Photo could not be decoded") from exc

        mime, _ = mimetypes.guess_type(str(file_path))
        return FileResponse(
            file_path,
            media_type=mime or "application/octet-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/events/progress")
    async def progress_stream(request: Request) -> StreamingResponse:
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

    def _serialize_settings() -> Dict[str, Any]:
        return {
            "watcher_enabled": bool(config.ingestion.watcher_enabled),
            "prefer_gpu": bool(config.hardware.prefer_gpu),
            "faces": {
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

    @app.get("/api/settings")
    def get_settings() -> Dict[str, Any]:
        with settings_lock:
            return _serialize_settings()

    @app.patch("/api/settings")
    def patch_settings(payload: SettingsPatch) -> Dict[str, Any]:
        nonlocal hw_status
        with settings_lock:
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

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cfg_path.parent,
                                                 delete=False) as fh:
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
                hw_status = probe_hardware(prefer_gpu=candidate.hardware.prefer_gpu)
                app.state.hardware = hw_status.to_dict()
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
            suggestion_cache = getattr(app.state, "suggestion_cache", None)
            if suggestion_cache is not None:
                suggestion_cache.invalidate()
            return _serialize_settings()

    @app.get("/api/cache/stats")
    def get_cache_stats() -> Dict[str, Any]:
        store = PersistentCacheStore(data_dir)
        try:
            return store.get_stats()
        finally:
            store.close()

    @app.post("/api/cache/rebuild")
    def rebuild_caches(refresh_media: bool = Query(default=False)) -> Dict[str, Any]:
        store = PersistentCacheStore(data_dir)
        try:
            store.clear_all()
            stats = store.get_stats()
        finally:
            store.close()
        with db.write_tx() as tx:
            tx.execute("DELETE FROM stack_snapshot")
            tx.execute("DELETE FROM stack_pair_evidence")
            if refresh_media:
                tx.execute("UPDATE photos SET faces_processed = 0, clip_embedding = NULL")
        suggestion_cache = getattr(app.state, "suggestion_cache", None)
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

    @app.post("/api/jobs/recluster")
    def trigger_recluster() -> Dict[str, Any]:
        job_id = worker.enqueue_recluster_if_idle()
        if job_id is None:
            raise HTTPException(status_code=409, detail="A background job is already running")
        return {"job_id": job_id, "status": "queued", "queued": True}

    @app.post("/api/shutdown")
    async def shutdown() -> Dict[str, str]:
        stopping.set()
        if shutdown_cb is not None:
            shutdown_cb()
        return {"status": "shutting_down"}

    return app
