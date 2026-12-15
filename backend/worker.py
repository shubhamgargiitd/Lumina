from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.config import AppConfig
from backend.db import Database
from backend.ingest import FolderOfflineError, IngestSummary, ingest_folder
from backend.models import ProgressEvent, ProgressStats
from backend.pipelines.faces import run_face_pipeline
from backend.pipelines.locations import run_location_pipeline
from backend.pipelines.scenes import run_scene_pipeline
from backend.watcher import FolderWatcher

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


class BackgroundWorker:
    """Single-worker queue running folder ingestion and ML clustering stages off the API event loop."""

    def __init__(
        self,
        db: Database,
        data_dir: Path,
        config: AppConfig,
        broadcaster: ProgressBroadcaster,
        models_dir: Optional[Path] = None,
    ) -> None:
        self.db = db
        self.data_dir = data_dir
        env_models = os.environ.get("GALLERY_MODELS_DIR")
        self.models_dir = models_dir or (Path(env_models) if env_models else data_dir / "models")
        self.config = config
        self.broadcaster = broadcaster
        self._queue: queue.Queue[Optional[ScanJob]] = queue.Queue()
        self._stop_event = threading.Event()
        self._active_lock = threading.RLock()
        self._active_job_id: Optional[str] = None
        self._watcher_pending = False
        self._queued_job_ids: List[str] = []
        self._thread = threading.Thread(
            target=self._run_loop, name="gallery-worker", daemon=True
        )
        self._watcher = FolderWatcher(
            extensions=config.ingestion.supported_extensions,
            on_change=self._on_watcher_change,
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
            if self._active_job_id or self._queued_job_ids:
                return None
            return self.enqueue_scan(recluster_only=True)

    def sync_watcher(self) -> None:
        if self.config.ingestion.watcher_enabled:
            folders = [Path(f["path"]) for f in self.db.list_folders()]
            self._watcher.start(folders)
        else:
            self._watcher.stop()

    def start(self) -> None:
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
        self, folder_id: Optional[int] = None, recluster_only: bool = False
    ) -> str:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        with self._active_lock:
            self._queued_job_ids.append(job_id)
            should_announce = self._active_job_id is None and len(self._queued_job_ids) == 1
        if should_announce:
            self._emit(
                job_id,
                state="running",
                stage="scanning",
                message="Queued indexing job...",
                current=0,
                total=1,
                stats=ProgressStats(),
                force=True,
            )
        self._queue.put(
            ScanJob(job_id=job_id, folder_id=folder_id, recluster_only=recluster_only)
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
                break

            with self._active_lock:
                self._active_job_id = job.job_id
                if job.job_id in self._queued_job_ids:
                    self._queued_job_ids.remove(job.job_id)

            try:
                self._execute_job(job)
            except Exception as exc:
                logger.exception("Background job %s failed", job.job_id)
                self._emit(
                    job.job_id,
                    state="error",
                    stage="error",
                    message=f"Indexing error: {exc}",
                    current=0,
                    total=0,
                    stats=ProgressStats(),
                    force=True,
                )
            finally:
                with self._active_lock:
                    self._active_job_id = None
                    rescan = self._watcher_pending and not self._queued_job_ids
                    if rescan:
                        self._watcher_pending = False
                if rescan and not self._stop_event.is_set():
                    self.enqueue_scan()
                self._queue.task_done()

    def _execute_job(self, job: ScanJob) -> None:
        stats = ProgressStats()
        offline_folders: List[str] = []
        self.models_dir.mkdir(parents=True, exist_ok=True)

        if not job.recluster_only:
            folders = (
                [f for f in [self.db.get_folder(job.folder_id)] if f is not None]
                if job.folder_id is not None
                else self.db.list_folders()
            )
            self._emit(
                job.job_id,
                state="running",
                stage="scanning",
                message="Scanning selected folders...",
                current=0,
                total=len(folders),
                stats=stats,
                force=True,
            )

            for folder in folders:
                if self._stop_event.is_set():
                    return

                def on_ingest_progress(
                    cur: int, tot: int, msg: str, summary: IngestSummary
                ) -> None:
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
                        message=msg,
                        current=cur,
                        total=max(tot, 1),
                        stats=cur_stats,
                    )

                try:
                    summary = ingest_folder(
                        self.db,
                        folder,
                        self.data_dir,
                        self.config.ingestion,
                        progress_cb=on_ingest_progress,
                    )
                    stats.new_photos += summary.new_photos
                    stats.skipped_photos += summary.skipped_photos
                    stats.removed_photos += summary.removed_photos
                    stats.errors += summary.errors
                except FolderOfflineError as exc:
                    logger.warning("Keeping indexed photos for offline folder %s: %s", folder["path"], exc)
                    offline_folders.append(str(folder["path"]))
                    stats.errors += 1

        if self._stop_event.is_set():
            return

        from backend.stacks import rebuild

        def on_grouping(message: str) -> None:
            if self._stop_event.is_set():
                raise InterruptedError("Gallery closing")
            counts = message.rsplit(" ", 1)[-1].split("/")
            cur, total = map(int, counts) if len(counts) == 2 and all(
                part.isdigit() for part in counts) else (0, 0)
            self._emit(job.job_id, "running", "grouping", message, cur, total, stats, force=True)

        on_grouping("Looking for similar photos")
        note = ""
        grouping_failed = False
        try:
            if not rebuild(self.db, self.data_dir, self.config.hardware.prefer_gpu, on_grouping):
                note = " · Exact copies only (grouping models missing)"
        except InterruptedError:
            return
        except Exception as exc:
            logger.exception("Photo grouping failed")
            grouping_failed = True
            note = f" · Grouping failed: {exc}"
            stats.errors += 1
        if self._stop_event.is_set():
            return

        # 1. Faces pipeline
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

        def on_face_progress(cur: int, tot: int, msg: str, detected_now: int) -> None:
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

        face_res = run_face_pipeline(
            self.db,
            self.data_dir,
            self.models_dir,
            self.config.faces,
            self.config.hardware,
            progress_cb=on_face_progress,
        )
        stats.faces_detected = face_res.get("faces_detected", 0)

        if self._stop_event.is_set():
            return

        # 2. Locations & trips pipeline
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
            return

        # 3. Scenes & categories pipeline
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
            self._emit(
                job.job_id,
                state="running",
                stage="scenes",
                message=msg,
                current=cur,
                total=max(tot, 1),
                stats=stats,
            )

        run_scene_pipeline(
            self.db,
            self.data_dir,
            self.models_dir,
            self.config.scenes,
            self.config.hardware,
            progress_cb=on_scene_progress,
        )

        if offline_folders:
            note += f" · {len(offline_folders)} offline folder(s) kept intact"

        self._emit(
            job.job_id,
            state="error" if grouping_failed else "complete",
            stage="error" if grouping_failed else "complete",
            message=(
                f"Done — {stats.new_photos} added, {stats.skipped_photos} unchanged"
            ) + note,
            current=1,
            total=1,
            stats=stats,
            force=True,
        )
