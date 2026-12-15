from __future__ import annotations

import threading
import time

from backend.watcher import FolderWatcher


def test_folder_watcher_detects_new_image(tmp_path):
    watch_dir = tmp_path / "photos"
    watch_dir.mkdir()

    triggered = threading.Event()

    def on_change():
        triggered.set()

    watcher = FolderWatcher(
        extensions=[".jpg", ".png"],
        on_change=on_change,
        debounce_seconds=0.15,
    )
    watcher.start([watch_dir])
    try:
        assert watcher.is_running is True
        (watch_dir / "sample.jpg").write_bytes(b"fake-jpg")
        assert triggered.wait(timeout=3.0) is True
    finally:
        watcher.stop()
        assert watcher.is_running is False


def test_folder_watcher_ignores_unsupported_extensions(tmp_path):
    watch_dir = tmp_path / "photos"
    watch_dir.mkdir()

    triggered = threading.Event()
    watcher = FolderWatcher(
        extensions=[".jpg"],
        on_change=triggered.set,
        debounce_seconds=0.15,
    )
    watcher.start([watch_dir])
    try:
        (watch_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
        time.sleep(0.35)
        assert triggered.is_set() is False
    finally:
        watcher.stop()
