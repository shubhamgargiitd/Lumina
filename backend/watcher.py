from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Set

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

logger = logging.getLogger(__name__)


class _DebouncedPhotoHandler(FileSystemEventHandler):
    def __init__(
        self,
        extensions: Set[str],
        on_change: Callable[[], None],
        debounce_seconds: float = 2.0,
    ) -> None:
        super().__init__()
        self._extensions = extensions
        self._on_change = on_change
        self._debounce_seconds = debounce_seconds
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None

    def _is_supported(self, path_str: str) -> bool:
        if not path_str:
            return False
        return Path(path_str).suffix.lower() in self._extensions

    def _schedule(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._debounce_seconds, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self) -> None:
        try:
            self._on_change()
        except Exception as exc:
            logger.warning("Watcher callback failed: %s", exc)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._is_supported(event.src_path):
            self._schedule()

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._is_supported(event.src_path):
            self._schedule()

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._is_supported(event.src_path):
            self._schedule()

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory and (
            self._is_supported(event.src_path)
            or self._is_supported(getattr(event, "dest_path", ""))
        ):
            self._schedule()

    def cancel(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None


class FolderWatcher:
    """Watches registered photo folders for changes and triggers incremental indexing."""

    def __init__(
        self,
        extensions: Iterable[str],
        on_change: Callable[[], None],
        debounce_seconds: float = 2.0,
    ) -> None:
        self._extensions = {ext.lower() for ext in extensions}
        self._on_change = on_change
        self._debounce_seconds = debounce_seconds
        self._lock = threading.Lock()
        self._observer: Optional[Observer] = None
        self._handler: Optional[_DebouncedPhotoHandler] = None
        self._watched_paths: List[Path] = []
        self._running = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def watched_paths(self) -> List[Path]:
        with self._lock:
            return list(self._watched_paths)

    def start(self, paths: Iterable[Path]) -> None:
        with self._lock:
            self._stop_locked()
            valid_paths = [Path(p) for p in paths if Path(p).is_dir()]
            self._watched_paths = valid_paths
            if not valid_paths:
                self._running = False
                return

            handler = _DebouncedPhotoHandler(
                extensions=self._extensions,
                on_change=self._on_change,
                debounce_seconds=self._debounce_seconds,
            )
            observer = Observer()
            for folder in valid_paths:
                observer.schedule(handler, str(folder), recursive=True)
            observer.daemon = True
            observer.start()
            self._handler = handler
            self._observer = observer
            self._running = True
            logger.info("FolderWatcher started for %d folder(s)", len(valid_paths))

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if self._handler is not None:
            self._handler.cancel()
            self._handler = None
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=3.0)
            except Exception as exc:
                logger.debug("FolderWatcher stop error: %s", exc)
            self._observer = None
        self._running = False
