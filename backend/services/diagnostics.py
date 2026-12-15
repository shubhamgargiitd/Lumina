"""Bounded local event log. Never serialize application messages, paths or tracebacks."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import time


class EventFormatter(logging.Formatter):
    converter = time.gmtime

    def format(self, record):
        source = record.name if record.name.startswith("backend.") else "server"
        error = record.exc_info[0].__name__ if record.exc_info and record.exc_info[0] else "-"
        event = getattr(record, "catalog_event", "")
        if event not in {"ready", "shutdown", "backup", "backup_failed", "startup_failed"}:
            event = "diagnostic"
        return f"{self.formatTime(record, '%Y-%m-%dT%H:%M:%SZ')} {record.levelname} {source} {event} {error}"


def install(data: Path):
    data.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(data / "diagnostics.log", maxBytes=512 * 1024,
                                  backupCount=2, encoding="utf-8")
    handler.setFormatter(EventFormatter())
    handler.addFilter(lambda r: r.levelno >= logging.WARNING or hasattr(r, "catalog_event"))
    logging.getLogger("backend").addHandler(handler)
    return handler
