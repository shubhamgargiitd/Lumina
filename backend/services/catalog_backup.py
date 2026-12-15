"""WAL-aware catalog snapshots. Recovery never overwrites an existing catalog."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import threading
import time

LOCK = threading.Lock()
NAME = re.compile(r"(auto|manual|baseline)-(\d{8}T\d{12}Z)-([0-9a-f]{64})\.sqlite")
KEEP = 7


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _readonly(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)


def _check(conn):
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"photos", "folders"} <= tables:
        raise ValueError("Not a Lumina catalog")
    if conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Catalog integrity check failed")
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Catalog has broken references")


def _copy(source: Path, destination: Path):
    deadline = time.monotonic() + 120

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise TimeoutError("Catalog backup timed out")

    with closing(_readonly(source)) as src, closing(sqlite3.connect(destination)) as dst:
        src.backup(dst, pages=256, progress=progress)
        # A single self-contained file can be moved without WAL sidecars.
        dst.execute("PRAGMA journal_mode=DELETE")
        _check(dst)


def snapshots(data: Path):
    directory = data / "backups"
    if directory.is_symlink() or directory.is_junction():
        raise ValueError("Backup directory cannot be a link")
    if not directory.exists():
        return []
    return sorted(
        (p for p in directory.iterdir() if NAME.fullmatch(p.name) and p.is_file() and not p.is_symlink()),
        key=lambda p: p.name.split("-")[1], reverse=True,
    )


def create(data: Path, kind="manual") -> Path:
    if kind not in ("auto", "manual", "baseline"):
        raise ValueError("Unknown backup type")
    with LOCK:
        prior = snapshots(data)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = data / "backups"
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            tmp = Path(scratch) / "snapshot.sqlite"
            _copy(data / "gallery.db", tmp)
            digest = _hash(tmp)
            if kind == "auto":
                last = next((p for p in prior if p.name.startswith("auto-")), None)
                if last and last.stem.endswith(digest) and _hash(last) == digest:
                    return last
            final = directory / f"{kind}-{stamp}-{digest}.sqlite"
            tmp.rename(final)
        if kind == "auto":
            old = [p for p in prior if p.name.startswith("auto-")]
            for path in old[KEEP - 1:]:
                path.unlink(missing_ok=True)
        return final


def restore(snapshot: Path, destination: Path) -> Path:
    """Recover into a new directory. A failed verification leaves the original alone."""
    match = NAME.fullmatch(snapshot.name)
    if not match or snapshot.is_symlink() or _hash(snapshot) != match[3]:
        raise ValueError("Backup filename or SHA-256 is invalid")
    destination.mkdir(exist_ok=False)
    target = destination / "gallery.db"
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        tmp = Path(scratch) / "recovered.sqlite"
        # Copy exactly the verified bytes, ignoring any unrelated sidecars.
        with snapshot.open("rb") as src, tmp.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if _hash(tmp) != match[3]:
            raise ValueError("Backup changed during recovery")
        with closing(_readonly(tmp)) as db:
            _check(db)
            has_jobs = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scan_jobs'").fetchone()
        # A restored catalog must not replay work against the owner's original folders.
        if has_jobs:
            with closing(sqlite3.connect(tmp)) as db, db:
                db.execute("UPDATE scan_jobs SET status='cancelled' WHERE status IN ('running','queued')")
                _check(db)
        tmp.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    backup = commands.add_parser("create")
    backup.add_argument("data", type=Path)
    recovery = commands.add_parser("restore")
    recovery.add_argument("snapshot", type=Path)
    recovery.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(create(args.data) if args.command == "create" else restore(args.snapshot, args.destination))
