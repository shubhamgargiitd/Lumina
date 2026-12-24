from __future__ import annotations

import asyncio
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend import __version__
from backend.config import AppConfig
from backend.db import Database
from backend.hardware import HardwareStatus, probe_hardware
from backend.pipelines.search import evict_idle_text_encoder, unload_text_encoder
from backend.routes.folders import router as folders_router
from backend.routes.library import router as library_router
from backend.routes.media import (
    BROWSER_UNSUPPORTED_EXTS,
    PREVIEW_CACHE_MAX_BYTES,
    PREVIEW_CACHE_MAX_FILES,
    _contained_file,
    _immutable_cache_headers,
    _prune_preview_cache,
    _stat_version_token,
    router as media_router,
)
from backend.routes.people import router as people_router
from backend.routes.photos import router as photos_router
from backend.routes.search import router as search_router
from backend.routes.stacks import router as stacks_router
from backend.routes.system import (
    SESSION_COOKIE_NAME,
    SESSION_TOKEN_HEADER,
    FaceSettings,
    LocationSettings,
    PatchModel,
    SceneSettings,
    SettingsPatch,
    _token_matches,
    build_progress_stream,
    router as system_router,
)
from backend.services import catalog_backup
from backend.services.cache_store import PersistentCacheStore
from backend.services.identity_suggestions import SuggestionCache
from backend.worker import BackgroundWorker, ProgressBroadcaster

logger = logging.getLogger(__name__)

CLIP_IDLE_CHECK_INTERVAL_SEC = 60.0

__all__ = [
    "BROWSER_UNSUPPORTED_EXTS",
    "CLIP_IDLE_CHECK_INTERVAL_SEC",
    "PREVIEW_CACHE_MAX_BYTES",
    "PREVIEW_CACHE_MAX_FILES",
    "SESSION_COOKIE_NAME",
    "SESSION_TOKEN_HEADER",
    "FaceSettings",
    "LocationSettings",
    "PatchModel",
    "SceneSettings",
    "SettingsPatch",
    "_contained_file",
    "_immutable_cache_headers",
    "_prune_preview_cache",
    "_stat_version_token",
    "_token_matches",
    "create_app",
]


def create_app(
    config: AppConfig,
    data_dir: Path,
    shutdown_cb: Optional[Callable[[], None]] = None,
    config_path: Optional[Path] = None,
    defer_probe: bool = False,
    session_token: Optional[str] = None,
) -> FastAPI:
    raw_token = session_token if session_token is not None else os.environ.get("LUMINA_SESSION_TOKEN")
    expected_token: Optional[str] = raw_token.strip() if raw_token and raw_token.strip() else None
    session_cookie_value = secrets.token_hex(32)
    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = config_path or (data_dir / "config.yaml")
    catalog = data_dir / "gallery.db"
    backup_warning: Optional[str] = None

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
    # Restored snapshots contain face provenance but do not include config.yaml.
    if not cfg_path.exists():
        model = db.get_conn().execute(
            "SELECT DISTINCT COALESCE(embedding_model, 'buffalo_s') FROM faces LIMIT 2"
        ).fetchall()
        if len(model) == 1 and model[0][0] == "buffalo_l":
            config.faces.model_name = "buffalo_l"
    cache_store = PersistentCacheStore(data_dir)
    broadcaster = ProgressBroadcaster()
    clip_model_cache: Dict[str, Any] = {}
    preview_cache_dir = data_dir / "preview_cache"
    preview_cache_lock = threading.Lock()

    def _unload_clip_cache() -> None:
        unload_text_encoder(getattr(app.state, "clip_model_cache", clip_model_cache))

    worker = BackgroundWorker(
        db,
        data_dir,
        config,
        broadcaster,
        cache_store=cache_store,
        on_job_start=_unload_clip_cache,
    )
    pending = HardwareStatus(False, "Detecting hardware", "Pending", [])
    hw_status = pending if defer_probe else probe_hardware(prefer_gpu=config.hardware.prefer_gpu)
    settings_lock = threading.Lock()
    stopping = asyncio.Event()

    def get_hw_status() -> HardwareStatus:
        return hw_status

    def set_hw_status(status: HardwareStatus) -> None:
        nonlocal hw_status
        hw_status = status

    def detect_hardware() -> None:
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
        app.state.cache_store = cache_store
        app.state.worker = worker
        app.state.broadcaster = broadcaster
        app.state.data_dir = data_dir
        app.state.clip_model_cache = clip_model_cache
        app.state.suggestion_cache = SuggestionCache()
        app.state.config = config
        app.state.hardware = hw_status.to_dict()
        if hw_status is pending:
            threading.Thread(target=detect_hardware, name="hardware-probe", daemon=True).start()

        async def daily():
            while True:
                await asyncio.sleep(86400)
                await asyncio.to_thread(save_snapshot, "auto")

        async def clip_idle_reaper():
            while True:
                await asyncio.sleep(CLIP_IDLE_CHECK_INTERVAL_SEC)
                await asyncio.to_thread(
                    evict_idle_text_encoder,
                    getattr(app.state, "clip_model_cache", clip_model_cache),
                )

        worker.start()
        timer = asyncio.create_task(daily())
        clip_reaper = asyncio.create_task(clip_idle_reaper())
        try:
            yield
        finally:
            timer.cancel()
            clip_reaper.cancel()
            await asyncio.gather(timer, clip_reaper, return_exceptions=True)
            stopped = worker.stop()
            _unload_clip_cache()
            if stopped:
                db.close()
                cache_store.close()
                await asyncio.to_thread(save_snapshot, "auto")
            else:
                cache_store.close()

    app = FastAPI(
        title="Local Photo Gallery API",
        version=__version__,
        lifespan=lifespan,
    )

    app.state.db = db
    app.state.cache_store = cache_store
    app.state.worker = worker
    app.state.broadcaster = broadcaster
    app.state.data_dir = data_dir
    app.state.cfg_path = cfg_path
    app.state.clip_model_cache = clip_model_cache
    app.state.suggestion_cache = SuggestionCache()
    app.state.config = config
    app.state.hardware = hw_status.to_dict()
    app.state.settings_lock = settings_lock
    app.state.stopping = stopping
    app.state.preview_cache_dir = preview_cache_dir
    app.state.preview_cache_lock = preview_cache_lock
    app.state.expected_token = expected_token
    app.state.session_cookie_value = session_cookie_value
    app.state.save_snapshot = save_snapshot
    app.state.get_backup_warning = lambda: backup_warning
    app.state.get_hw_status = get_hw_status
    app.state.set_hw_status = set_hw_status
    app.state.pending_hw = pending
    app.state.shutdown_cb = shutdown_cb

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
        if request.method != "OPTIONS" and expected_token is not None:
            path = request.url.path
            if path not in ("/health", "/api/auth/session"):
                header_ok = _token_matches(
                    request.headers.get(SESSION_TOKEN_HEADER), expected_token
                )
                if not header_ok:
                    allow_cookie = request.method in ("GET", "HEAD") and (
                        path == "/events/progress" or path.startswith("/api/media/")
                    )
                    cookie_ok = allow_cookie and _token_matches(
                        request.cookies.get(SESSION_COOKIE_NAME), session_cookie_value
                    )
                    if not cookie_ok:
                        return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    @app.get("/events/progress")
    async def progress_stream(request: Request) -> StreamingResponse:
        return build_progress_stream(request, broadcaster, stopping)

    app.include_router(system_router)
    app.include_router(folders_router)
    app.include_router(photos_router)
    app.include_router(media_router)
    app.include_router(library_router)
    app.include_router(people_router)
    app.include_router(search_router)
    app.include_router(stacks_router)

    return app
