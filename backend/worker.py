from __future__ import annotations

import asyncio
from contextlib import nullcontext
import inspect
import logging
import os
import queue
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from backend.config import AppConfig
from backend.db import Database
from backend.ingest import FolderOfflineError, IngestSummary, ingest_folder
from backend.models import ProgressEvent, ProgressStats
from backend.pipelines.face_adapter import OfflineModelError
from backend.pipelines.faces import run_face_pipeline
from backend.pipelines.locations import run_location_pipeline
from backend.pipelines.scenes import run_scene_pipeline
from backend.services.cache_store import PersistentCacheStore
from backend.services.job_recovery import JobRecoveryStore, PersistedScanJob, stage_should_run
from backend.watcher import FolderWatcher

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _supports_kwarg(fn: object, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class ProgressBroadcaster:
    """Thread-safe SSE progress hub bridging the sync background worker to async FastAPI clients."""

    def __init__(self, min_interval_sec: float = 0.08) -> None:
        self._lock = threading.Lock()
        self._min_interval_sec = min_interval_sec
        self._last_emit_ts = 0.0
        self._subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[ProgressEvent]]] = []
        self._latest = ProgressEvent(
            job_id=None,
            state="idle",
            stage="idle",
            message="Ready",
            current=0,
            total=0,
            percent=0.0,
            stats=ProgressStats(),
            timestamp=_utc_now(),
        )

    def current(self) -> ProgressEvent:
        with self._lock:
            return self._latest

    def subscribe(
        self, loop: asyncio.AbstractEventLoop
    ) -> asyncio.Queue[ProgressEvent]:
        q: asyncio.Queue[ProgressEvent] = asyncio.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append((loop, q))
            latest = self._latest
        q.put_nowait(latest)
        return q

    def unsubscribe(self, q: asyncio.Queue[ProgressEvent]) -> None:
        with self._lock:
            self._subscribers = [
                (lp, sub_q) for (lp, sub_q) in self._subscribers if sub_q is not q
            ]

    def publish(self, event: ProgressEvent, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            stage_changed = (
                event.stage != self._latest.stage or event.state != self._latest.state
            )
            if not force and not stage_changed and (now - self._last_emit_ts) < self._min_interval_sec:
                return
            self._latest = event
            self._last_emit_ts = now
            subs = list(self._subscribers)

        for loop, q in subs:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._enqueue_drop_oldest, q, event)
            except RuntimeError:
                pass

    @staticmethod
    def _enqueue_drop_oldest(
        q: asyncio.Queue[ProgressEvent], event: ProgressEvent
    ) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


@dataclass
class ScanJob:
    job_id: str
    folder_id: Optional[int] = None
    recluster_only: bool = False
    verify_hashes: bool = False
    resume_stage: str = "queued"
    completed_folder_ids: Tuple[int, ...] = ()
    grouping_failed: bool = False


class BackgroundWorker:
    """Single-worker queue running folder ingestion and ML clustering stages off the API event loop."""

    def __init__(
        self,
        db: Database,
        data_dir: Path,
        config: AppConfig,
        broadcaster: ProgressBroadcaster,
        models_dir: Optional[Path] = None,
        cache_store: Optional[PersistentCacheStore] = None,
        on_job_start: Optional[Callable[[], None]] = None,
    ) -> None:
        self.db = db
        self.data_dir = data_dir
        env_models = os.environ.get("GALLERY_MODELS_DIR")
        self.models_dir = models_dir or (Path(env_models) if env_models else data_dir / "models")
        self.config = config
        self.broadcaster = broadcaster
        self.cache_store = cache_store
        self._on_job_start = on_job_start
        self._queue: queue.Queue[Optional[ScanJob]] = queue.Queue()
        self._stop_event = threading.Event()
        self._active_lock = threading.RLock()
        self._active_job_id: Optional[str] = None
        self._watcher_pending = False
        self._queued_job_ids: List[str] = []
        self._queued_jobs: Dict[str, ScanJob] = {}
        self._job_store = JobRecoveryStore(db)
        self._job_store.ensure_schema()
        self._thread = threading.Thread(
            target=self._run_loop, name="gallery-worker", daemon=True
        )
        self._watcher = FolderWatcher(
            extensions=config.ingestion.supported_extensions,
            on_change=self._on_watcher_change,
        )

    def _folder_exists(self, folder_id: int) -> bool:
        get_folder = getattr(self.db, "get_folder", None)
        if not callable(get_folder):
            return True
        try:
            return get_folder(int(folder_id)) is not None
        except sqlite3.OperationalError:
            return True

    @staticmethod
    def _job_from_persisted(persisted: PersistedScanJob) -> ScanJob:
        return ScanJob(
            job_id=persisted.job_id,
            folder_id=persisted.folder_id,
            recluster_only=persisted.recluster_only,
            verify_hashes=persisted.verify_hashes,
            resume_stage=persisted.stage,
            completed_folder_ids=persisted.completed_folder_ids,
            grouping_failed=persisted.grouping_failed,
        )

    def _on_watcher_change(self) -> None:
        with self._active_lock:
            if self._stop_event.is_set():
                return
            if self._queued_job_ids or self._active_job_id:
                self._watcher_pending = True
                return
            self.enqueue_scan()

    def enqueue_recluster_if_idle(self) -> Optional[str]:
        with self._active_lock:
            if (
                self._stop_event.is_set()
                or self._active_job_id
                or self._queued_job_ids
                or self._job_store.has_unfinished_jobs()
            ):
                return None
            return self.enqueue_scan(recluster_only=True)

    def sync_watcher(self) -> None:
        if self._stop_event.is_set():
            self._watcher.stop()
            return
        if self.config.ingestion.watcher_enabled:
            folders = [Path(f["path"]) for f in self.db.list_folders()]
            self._watcher.start(folders)
        else:
            self._watcher.stop()

    def start(self) -> None:
        announce_job_id: Optional[str] = None
        with self._active_lock:
            if self._stop_event.is_set():
                return
            exclude_ids = list(self._queued_job_ids)
            if self._active_job_id is not None:
                exclude_ids.append(self._active_job_id)
            recovered = self._job_store.recover_pending_jobs(
                is_folder_present=self._folder_exists,
                exclude_job_ids=exclude_ids,
            )
            should_announce = self._active_job_id is None and not self._queued_job_ids
            for persisted in recovered:
                job = self._job_from_persisted(persisted)
                self._queued_job_ids.append(job.job_id)
                self._queued_jobs[job.job_id] = job
                self._queue.put(job)
            if recovered and should_announce:
                announce_job_id = recovered[0].job_id
            if announce_job_id is not None:
                self._emit(
                    announce_job_id,
                    state="running",
                    stage="scanning",
                    message="Resuming interrupted indexing job...",
                    current=0,
                    total=1,
                    stats=ProgressStats(),
                    force=True,
                )
            if not self._thread.is_alive():
                self._thread.start()
        self.sync_watcher()

    def stop(self, timeout: float = 5.0) -> bool:
        self._watcher.stop()
        self._stop_event.set()
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    @property
    def active_job_id(self) -> Optional[str]:
        with self._active_lock:
            if self._active_job_id is not None:
                return self._active_job_id
            return self._queued_job_ids[0] if self._queued_job_ids else None

    def enqueue_scan(
        self,
        folder_id: Optional[int] = None,
        recluster_only: bool = False,
        verify_hashes: bool = False,
    ) -> str:
        should_announce = False
        job_id: str
        with self._active_lock:
            for qid in self._queued_job_ids:
                existing = self._queued_jobs.get(qid)
                if (
                    existing is not None
                    and existing.resume_stage == "queued"
                    and existing.folder_id == folder_id
                    and existing.recluster_only == recluster_only
                    and existing.verify_hashes == verify_hashes
                ):
                    return existing.job_id

            persisted = self._job_store.find_queued_job(
                folder_id=folder_id, recluster_only=recluster_only, verify_hashes=verify_hashes
            )
            if persisted is not None and persisted.job_id != self._active_job_id:
                job = self._job_from_persisted(persisted)
                job_id = job.job_id
                self._queued_job_ids.append(job_id)
                self._queued_jobs[job_id] = job
                if not self._stop_event.is_set():
                    should_announce = (
                        self._active_job_id is None and len(self._queued_job_ids) == 1
                    )
                    self._queue.put(job)
            else:
                job_id = f"job_{uuid.uuid4().hex[:10]}"
                self._job_store.create_job(
                    job_id, folder_id=folder_id, recluster_only=recluster_only, verify_hashes=verify_hashes
                )
                job = ScanJob(
                    job_id=job_id,
                    folder_id=folder_id,
                    recluster_only=recluster_only,
                    verify_hashes=verify_hashes,
                )
                self._queued_job_ids.append(job_id)
                self._queued_jobs[job_id] = job
                if not self._stop_event.is_set():
                    should_announce = (
                        self._active_job_id is None and len(self._queued_job_ids) == 1
                    )
                    self._queue.put(job)

        if should_announce:
            self._emit(
                job_id,
                state="running",
                stage="scanning",
                message="Queued full SHA-256 verification" if verify_hashes else "Queued indexing job...",
                current=0,
                total=1,
                stats=ProgressStats(),
                force=True,
            )
        return job_id

    def _emit(
        self,
        job_id: str,
        state: str,
        stage: str,
        message: str,
        current: int,
        total: int,
        stats: ProgressStats,
        force: bool = False,
    ) -> None:
        percent = (current / float(total) * 100.0) if total > 0 else 0.0
        self.broadcaster.publish(
            ProgressEvent(
                job_id=job_id,
                state=state,
                stage=stage,
                message=message,
                current=current,
                total=total,
                percent=round(min(100.0, max(0.0, percent)), 1),
                stats=stats,
                timestamp=_utc_now(),
            ),
            force=force,
        )

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                self._queue.task_done()
                break

            if self._stop_event.is_set():
                self._queue.task_done()
                break

            with self._active_lock:
                self._active_job_id = job.job_id
                if job.job_id in self._queued_job_ids:
                    self._queued_job_ids.remove(job.job_id)
                self._queued_jobs.pop(job.job_id, None)

            try:
                self._job_store.mark_running(job.job_id)
                result = self._execute_job(job)
                if self._stop_event.is_set():
                    self._job_store.mark_interrupted(job.job_id)
                elif result not in ("completed", "cancelled", "failed"):
                    self._job_store.mark_completed(job.job_id)
            except InterruptedError as exc:
                if self._stop_event.is_set():
                    self._job_store.mark_interrupted(job.job_id)
                else:
                    logger.error(
                        "Background job %s failed (%s)", job.job_id, type(exc).__name__
                    )
                    self._job_store.mark_failed(job.job_id, type(exc).__name__)
                    self._emit(
                        job.job_id,
                        state="error",
                        stage="error",
                        message=f"Indexing error: {type(exc).__name__}",
                        current=0,
                        total=0,
                        stats=ProgressStats(),
                        force=True,
                    )
            except Exception as exc:
                logger.error(
                    "Background job %s failed (%s)", job.job_id, type(exc).__name__
                )
                self._job_store.mark_failed(job.job_id, type(exc).__name__)
                self._emit(
                    job.job_id,
                    state="error",
                    stage="error",
                    message=f"Indexing error: {type(exc).__name__}",
                    current=0,
                    total=0,
                    stats=ProgressStats(),
                    force=True,
                )
            finally:
                with self._active_lock:
                    self._active_job_id = None
                    rescan = (
                        self._watcher_pending
                        and not self._queued_job_ids
                        and not self._stop_event.is_set()
                    )
                    if rescan:
                        self._watcher_pending = False
                if rescan and not self._stop_event.is_set():
                    self.enqueue_scan()
                self._queue.task_done()

    def _execute_job(self, job: ScanJob) -> Optional[str]:
        if self._stop_event.is_set():
            return None

        if self._on_job_start is not None:
            try:
                self._on_job_start()
            except Exception as exc:
                logger.warning("Job start callback failed (%s)", type(exc).__name__)

        stats = ProgressStats()
        changed_hashes = 0
        offline_folder_count = 0
        target_folder: Optional[dict] = None
        if job.folder_id is not None and callable(getattr(self.db, "get_folder", None)):
            try:
                target_folder = self.db.get_folder(int(job.folder_id))
            except sqlite3.OperationalError:
                target_folder = None
            if target_folder is None:
                self._job_store.mark_cancelled(job.job_id, error_code="folder_removed")
                self._emit(
                    job.job_id,
                    state="complete",
                    stage="complete",
                    message="Skipped removed folder",
                    current=1,
                    total=1,
                    stats=stats,
                    force=True,
                )
                return "cancelled"

        self.models_dir.mkdir(parents=True, exist_ok=True)
        resume_stage = job.resume_stage or "queued"
        completed_folders = set(job.completed_folder_ids)
        grouping_failed = bool(job.grouping_failed)
        note = " · Grouping failed" if grouping_failed else ""

        if not job.recluster_only and stage_should_run(resume_stage, "ingesting"):
            self._job_store.update_stage(job.job_id, "ingesting")
            if job.folder_id is not None:
                folders = [target_folder] if target_folder is not None else []
            else:
                folders = self.db.list_folders()

            remaining_folders = [
                f for f in folders if int(f["id"]) not in completed_folders
            ]
            self._emit(
                job.job_id,
                state="running",
                stage="scanning",
                message="Scanning selected folders...",
                current=len(folders) - len(remaining_folders),
                total=len(folders),
                stats=stats,
                force=True,
            )

            for folder in remaining_folders:
                if self._stop_event.is_set():
                    return None
                folder_id = int(folder["id"])
                if not self._folder_exists(folder_id):
                    if job.folder_id is not None:
                        self._job_store.mark_cancelled(
                            job.job_id, error_code="folder_removed"
                        )
                        self._emit(
                            job.job_id,
                            state="complete",
                            stage="complete",
                            message="Skipped removed folder",
                            current=1,
                            total=1,
                            stats=stats,
                            force=True,
                        )
                        return "cancelled"
                    continue

                def on_ingest_progress(
                    cur: int, tot: int, msg: str, summary: IngestSummary
                ) -> None:
                    if self._stop_event.is_set():
                        raise InterruptedError("Gallery closing")
                    cur_stats = ProgressStats(
                        new_photos=stats.new_photos + summary.new_photos,
                        skipped_photos=stats.skipped_photos + summary.skipped_photos,
                        removed_photos=stats.removed_photos + summary.removed_photos,
                        errors=stats.errors + summary.errors,
                        faces_detected=stats.faces_detected,
                    )
                    self._emit(
                        job.job_id,
                        state="running",
                        stage="ingesting",
                        message=f"SHA-256 | {msg}" if job.verify_hashes else msg,
                        current=cur,
                        total=max(tot, 1),
                        stats=cur_stats,
                    )

                try:
                    ingest_kwargs: Dict[str, object] = {"progress_cb": on_ingest_progress}
                    if _supports_kwarg(ingest_folder, "stop_event"):
                        ingest_kwargs["stop_event"] = self._stop_event
                    if job.verify_hashes and _supports_kwarg(ingest_folder, "verify_hashes"):
                        ingest_kwargs["verify_hashes"] = True
                    summary = ingest_folder(
                        self.db,
                        folder,
                        self.data_dir,
                        self.config.ingestion,
                        **ingest_kwargs,  # type: ignore[arg-type]
                    )
                    stats.new_photos += summary.new_photos
                    stats.skipped_photos += summary.skipped_photos
                    stats.removed_photos += summary.removed_photos
                    stats.errors += summary.errors
                    changed_hashes += summary.changed_hashes
                    completed_folders.add(folder_id)
                    self._job_store.mark_folder_completed(job.job_id, folder_id)
                except FolderOfflineError as exc:
                    logger.warning(
                        "Keeping indexed photos for offline folder_id=%s (%s)",
                        folder_id,
                        type(exc).__name__,
                    )
                    offline_folder_count += 1
                    stats.errors += 1

            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "grouping")

        if self._stop_event.is_set():
            return None

        if stage_should_run(resume_stage, "grouping"):
            self._job_store.update_stage(job.job_id, "grouping")
            from backend.stacks import rebuild

            def on_grouping(message: str) -> None:
                if self._stop_event.is_set():
                    raise InterruptedError("Gallery closing")
                counts = message.rsplit(" ", 1)[-1].split("/")
                cur, total = (
                    map(int, counts)
                    if len(counts) == 2 and all(part.isdigit() for part in counts)
                    else (0, 0)
                )
                self._emit(
                    job.job_id,
                    "running",
                    "grouping",
                    message,
                    cur,
                    total,
                    stats,
                    force=True,
                )

            on_grouping("Looking for similar photos")
            try:
                rebuild_kwargs: Dict[str, object] = {}
                if self.cache_store is not None and _supports_kwarg(rebuild, "cache_store"):
                    rebuild_kwargs["cache_store"] = self.cache_store
                grouping_section = getattr(self.db, "grouping_section", None)
                grouping_ctx = grouping_section() if callable(grouping_section) else nullcontext()
                with grouping_ctx:
                    ok = rebuild(
                        self.db,
                        self.data_dir,
                        self.config.hardware.prefer_gpu,
                        on_grouping,
                        **rebuild_kwargs,  # type: ignore[arg-type]
                    )
                if not ok:
                    note = " · Exact copies only (grouping models missing)"
            except InterruptedError:
                if self._stop_event.is_set():
                    return None
                raise
            except Exception as exc:
                logger.error(
                    "Photo grouping failed for job %s (%s)",
                    job.job_id,
                    type(exc).__name__,
                )
                grouping_failed = True
                self._job_store.set_grouping_failed(job.job_id, True)
                note = f" · Grouping failed: {type(exc).__name__}"
                stats.errors += 1

            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "faces")

        if stage_should_run(resume_stage, "faces"):
            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "faces")
            self._emit(
                job.job_id,
                state="running",
                stage="faces",
                message="Detecting and grouping faces...",
                current=0,
                total=1,
                stats=stats,
                force=True,
            )

            def on_face_progress(
                cur: int, tot: int, msg: str, detected_now: int
            ) -> None:
                if self._stop_event.is_set():
                    raise InterruptedError("Gallery closing")
                cur_stats = stats.model_copy(update={"faces_detected": detected_now})
                self._emit(
                    job.job_id,
                    state="running",
                    stage="faces",
                    message=msg,
                    current=cur,
                    total=max(tot, 1),
                    stats=cur_stats,
                )

            try:
                face_kwargs: Dict[str, object] = {"progress_cb": on_face_progress}
                if self.cache_store is not None and _supports_kwarg(
                    run_face_pipeline, "cache_store"
                ):
                    face_kwargs["cache_store"] = self.cache_store
                face_res = run_face_pipeline(
                    self.db,
                    self.data_dir,
                    self.models_dir,
                    self.config.faces,
                    self.config.hardware,
                    **face_kwargs,  # type: ignore[arg-type]
                )
            except OfflineModelError:
                # An absent optional pack leaves photos pending for a later rescan.
                # Report broken or partially installed packs instead of hiding them.
                if (self.models_dir / "insightface" / "models" / self.config.faces.model_name).exists():
                    raise
                face_res = {"faces_detected": 0}
                note += " · People skipped (face model not installed)"
                logger.info("Skipping People because the optional face model is not installed")
            except InterruptedError:
                if self._stop_event.is_set():
                    return None
                raise
            stats.faces_detected = face_res.get("faces_detected", 0)

            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "locations")

        if stage_should_run(resume_stage, "locations"):
            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "locations")
            self._emit(
                job.job_id,
                state="running",
                stage="locations",
                message="Clustering locations and trips...",
                current=0,
                total=1,
                stats=stats,
                force=True,
            )
            run_location_pipeline(self.db, self.config.locations)

            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "scenes")

        if stage_should_run(resume_stage, "scenes"):
            if self._stop_event.is_set():
                return None
            self._job_store.update_stage(job.job_id, "scenes")
            self._emit(
                job.job_id,
                state="running",
                stage="scenes",
                message="Categorizing scenes and visual themes...",
                current=0,
                total=1,
                stats=stats,
                force=True,
            )

            def on_scene_progress(cur: int, tot: int, msg: str) -> None:
                if self._stop_event.is_set():
                    raise InterruptedError("Gallery closing")
                self._emit(
                    job.job_id,
                    state="running",
                    stage="scenes",
                    message=msg,
                    current=cur,
                    total=max(tot, 1),
                    stats=stats,
                )

            try:
                scene_kwargs: Dict[str, object] = {"progress_cb": on_scene_progress}
                if self.cache_store is not None and _supports_kwarg(
                    run_scene_pipeline, "cache_store"
                ):
                    scene_kwargs["cache_store"] = self.cache_store
                run_scene_pipeline(
                    self.db,
                    self.data_dir,
                    self.models_dir,
                    self.config.scenes,
                    self.config.hardware,
                    **scene_kwargs,  # type: ignore[arg-type]
                )
            except InterruptedError:
                if self._stop_event.is_set():
                    return None
                raise

            if self._stop_event.is_set():
                return None

        if offline_folder_count:
            note += f" · {offline_folder_count} offline folder(s) kept intact"

        if grouping_failed:
            self._job_store.mark_failed(job.job_id, "grouping_failed")
        else:
            self._job_store.mark_completed(job.job_id)

        self._emit(
            job.job_id,
            state="error" if grouping_failed else "complete",
            stage="error" if grouping_failed else "complete",
            message=(
                f"SHA-256 check: {changed_hashes} changed, {stats.skipped_photos} unchanged, "
                f"{stats.removed_photos} removed, {stats.errors} errors"
                if job.verify_hashes and stage_should_run(resume_stage, "ingesting") and not job.completed_folder_ids
                else f"Done — {stats.new_photos} added, {stats.skipped_photos} unchanged"
            )
            + note,
            current=1,
            total=1,
            stats=stats,
            force=True,
        )
        return "failed" if grouping_failed else "completed"
