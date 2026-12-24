"""Persistent scan job intent and crash/restart recovery for BackgroundWorker (V2.6)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import sqlite3
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

JOB_STAGES: Tuple[str, ...] = (
    "queued",
    "ingesting",
    "grouping",
    "faces",
    "locations",
    "scenes",
    "complete",
)
STAGE_RANK: Dict[str, int] = {name: idx for idx, name in enumerate(JOB_STAGES)}
ACTIVE_STATUSES: Tuple[str, ...] = ("queued", "running")
TERMINAL_STATUSES: Tuple[str, ...] = ("completed", "failed", "cancelled")

_JOB_COLUMNS: Tuple[str, ...] = (
    "job_id",
    "folder_id",
    "recluster_only",
    "verify_hashes",
    "status",
    "stage",
    "completed_folders_json",
    "grouping_failed",
    "attempt_count",
    "error_code",
    "created_at",
    "updated_at",
    "started_at",
    "finished_at",
)
_SELECT_JOB_SQL = f"SELECT {', '.join(_JOB_COLUMNS)} FROM scan_jobs"

_SCHEMA_STATEMENTS: Tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS scan_jobs (
        job_id                 TEXT PRIMARY KEY,
        folder_id              INTEGER,
        recluster_only         INTEGER NOT NULL DEFAULT 0,
        verify_hashes          INTEGER NOT NULL DEFAULT 0,
        status                 TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
        stage                  TEXT NOT NULL DEFAULT 'queued',
        completed_folders_json TEXT NOT NULL DEFAULT '[]',
        grouping_failed        INTEGER NOT NULL DEFAULT 0,
        attempt_count          INTEGER NOT NULL DEFAULT 0,
        error_code             TEXT,
        created_at             TEXT NOT NULL,
        updated_at             TEXT NOT NULL,
        started_at             TEXT,
        finished_at            TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_scan_jobs_status_created
        ON scan_jobs(status, created_at ASC)
    """,
)

_COLUMN_MIGRATIONS: Dict[str, str] = {
    "verify_hashes": "INTEGER NOT NULL DEFAULT 0",
    "completed_folders_json": "TEXT NOT NULL DEFAULT '[]'",
    "grouping_failed": "INTEGER NOT NULL DEFAULT 0",
    "attempt_count": "INTEGER NOT NULL DEFAULT 0",
    "error_code": "TEXT",
    "started_at": "TEXT",
    "finished_at": "TEXT",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_mock(obj: Any) -> bool:
    return getattr(type(obj), "__module__", "").startswith("unittest.mock")


def stage_should_run(resume_stage: str, target_stage: str) -> bool:
    """Return True if a job resuming at `resume_stage` must execute `target_stage`."""
    return STAGE_RANK.get(resume_stage, 0) <= STAGE_RANK.get(target_stage, 0)


@dataclass(frozen=True)
class PersistedScanJob:
    """Snapshot of a persisted scan job row."""

    job_id: str
    folder_id: Optional[int]
    recluster_only: bool
    status: str
    stage: str
    verify_hashes: bool = False
    completed_folder_ids: Tuple[int, ...] = ()
    grouping_failed: bool = False
    attempt_count: int = 0
    error_code: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None


def _parse_completed_folders(raw: Any) -> Tuple[int, ...]:
    if not raw:
        return ()
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(parsed, list):
            return ()
        seen: List[int] = []
        for item in parsed:
            fid = int(item)
            if fid not in seen:
                seen.append(fid)
        return tuple(seen)
    except (TypeError, ValueError):
        return ()


def _row_to_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return row
    if isinstance(row, (tuple, list)):
        return dict(zip(_JOB_COLUMNS, row))
    if hasattr(row, "keys"):
        return {k: row[k] for k in row.keys()}
    raise TypeError(f"Unsupported DB row type: {type(row).__name__}")


def _row_to_job(row: Any) -> PersistedScanJob:
    data = _row_to_dict(row)
    raw_folder_id = data.get("folder_id")
    return PersistedScanJob(
        job_id=str(data["job_id"]),
        folder_id=int(raw_folder_id) if raw_folder_id is not None else None,
        recluster_only=bool(int(data.get("recluster_only") or 0)),
        verify_hashes=bool(data.get("verify_hashes", 0)),
        status=str(data["status"]),
        stage=str(data.get("stage") or "queued"),
        completed_folder_ids=_parse_completed_folders(data.get("completed_folders_json")),
        grouping_failed=bool(int(data.get("grouping_failed") or 0)),
        attempt_count=int(data.get("attempt_count") or 0),
        error_code=str(data["error_code"]) if data.get("error_code") is not None else None,
        created_at=str(data.get("created_at") or ""),
        updated_at=str(data.get("updated_at") or ""),
        started_at=str(data["started_at"]) if data.get("started_at") is not None else None,
        finished_at=str(data["finished_at"]) if data.get("finished_at") is not None else None,
    )


class JobRecoveryStore:
    """Persists scan job intent, stage checkpoints, and restart recovery state in SQLite.

    Degrades cleanly to a no-op if `db` is a non-SQLite or mock test double without
    SQLite transaction/connection support.
    """

    def __init__(self, db: Any) -> None:
        self.db = db
        self._fallback_lock = threading.RLock()
        self._schema_ready = False

    def is_supported(self) -> bool:
        """Return True if `db` exposes a real SQLite-compatible connection interface."""
        if self.db is None or _is_mock(self.db):
            return False
        if isinstance(self.db, sqlite3.Connection):
            return True
        if callable(getattr(self.db, "write_tx", None)):
            return True
        if callable(getattr(self.db, "get_conn", None)):
            conn = self.db.get_conn()
            return conn is not None and not _is_mock(conn) and callable(getattr(conn, "execute", None))
        return False

    @contextmanager
    def _write_tx(self) -> Iterator[Optional[Any]]:
        if not self.is_supported():
            yield None
            return

        if isinstance(self.db, sqlite3.Connection):
            with self._fallback_lock:
                in_tx = bool(self.db.in_transaction)
                try:
                    if not in_tx:
                        self.db.execute("BEGIN IMMEDIATE")
                    yield self.db
                    if not in_tx:
                        self.db.commit()
                except Exception:
                    if not in_tx and self.db.in_transaction:
                        self.db.rollback()
                    raise
            return

        write_tx = getattr(self.db, "write_tx", None)
        if callable(write_tx):
            with write_tx() as conn:
                if conn is None or _is_mock(conn) or not callable(getattr(conn, "execute", None)):
                    yield None
                    return
                yield conn
            return

        get_conn = getattr(self.db, "get_conn", None)
        if callable(get_conn):
            with self._fallback_lock:
                conn = get_conn()
                if conn is None or _is_mock(conn) or not callable(getattr(conn, "execute", None)):
                    yield None
                    return
                in_tx = bool(getattr(conn, "in_transaction", False))
                try:
                    yield conn
                    if not in_tx and callable(getattr(conn, "commit", None)):
                        conn.commit()
                except Exception:
                    if not in_tx and callable(getattr(conn, "rollback", None)):
                        conn.rollback()
                    raise
            return

        yield None

    def _read_conn(self) -> Optional[Any]:
        if not self.is_supported():
            return None
        if isinstance(self.db, sqlite3.Connection):
            return self.db
        get_conn = getattr(self.db, "get_conn", None)
        if callable(get_conn):
            conn = get_conn()
            if conn is not None and not _is_mock(conn) and callable(getattr(conn, "execute", None)):
                return conn
        return None

    def ensure_schema(self) -> bool:
        """Create and migrate the `scan_jobs` table idempotently."""
        with self._write_tx() as conn:
            if conn is None:
                return False
            self._ensure_schema_on_conn(conn)
            self._schema_ready = True
            return True

    def _ensure_schema_on_conn(self, conn: Any) -> None:
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        existing_rows = conn.execute("PRAGMA table_info(scan_jobs)").fetchall()
        if existing_rows:
            existing_cols = set()
            for row in existing_rows:
                if isinstance(row, (tuple, list)):
                    if len(row) > 1:
                        existing_cols.add(str(row[1]))
                elif isinstance(row, dict) or hasattr(row, "keys"):
                    existing_cols.add(str(row["name"]))
            for col_name, col_def in _COLUMN_MIGRATIONS.items():
                if existing_cols and col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE scan_jobs ADD COLUMN {col_name} {col_def}")

    def _ensure_ready_conn(self, conn: Any) -> None:
        if not self._schema_ready:
            self._ensure_schema_on_conn(conn)
            self._schema_ready = True

    def create_job(
        self,
        job_id: str,
        folder_id: Optional[int] = None,
        recluster_only: bool = False,
        verify_hashes: bool = False,
    ) -> PersistedScanJob:
        """Persist a newly queued scan job intent."""
        now = _utc_now_iso()
        recluster_int = 1 if recluster_only else 0
        with self._write_tx() as conn:
            if conn is not None:
                self._ensure_ready_conn(conn)
                conn.execute(
                    """
                    INSERT INTO scan_jobs (
                        job_id, folder_id, recluster_only, verify_hashes, status, stage,
                        completed_folders_json, grouping_failed, attempt_count,
                        error_code, created_at, updated_at, started_at, finished_at
                    ) VALUES (?, ?, ?, ?, 'queued', 'queued', '[]', 0, 0, NULL, ?, ?, NULL, NULL)
                    """,
                    (job_id, folder_id, recluster_int, int(verify_hashes), now, now),
                )
        return PersistedScanJob(
            job_id=job_id,
            folder_id=folder_id,
            recluster_only=recluster_only,
            verify_hashes=verify_hashes,
            status="queued",
            stage="queued",
            created_at=now,
            updated_at=now,
        )

    def find_queued_job(
        self,
        folder_id: Optional[int] = None,
        recluster_only: bool = False,
        verify_hashes: bool = False,
    ) -> Optional[PersistedScanJob]:
        """Only a fresh intent can cover a new scan of the entire folder."""
        row = self._fetch_one(
            f"{_SELECT_JOB_SQL} WHERE status = 'queued' AND folder_id IS ? AND recluster_only = ? AND verify_hashes = ? "
            "AND stage = 'queued' "
            "ORDER BY created_at ASC, rowid ASC LIMIT 1",
            (folder_id, int(recluster_only), int(verify_hashes)),
        )
        return _row_to_job(row) if row is not None else None

    def has_unfinished_jobs(self) -> bool:
        """Return True if any queued or running job is persisted in the catalog."""
        row = self._fetch_one(
            "SELECT 1 FROM scan_jobs WHERE status IN ('queued', 'running') LIMIT 1"
        )
        return row is not None

    def get_job(self, job_id: str) -> Optional[PersistedScanJob]:
        """Fetch a persisted scan job by ID."""
        row = self._fetch_one(
            f"{_SELECT_JOB_SQL} WHERE job_id = ?",
            (job_id,),
        )
        return _row_to_job(row) if row is not None else None

    def list_jobs(self, statuses: Optional[Sequence[str]] = None) -> List[PersistedScanJob]:
        """List persisted scan jobs ordered chronologically."""
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            rows = self._fetch_all(
                f"{_SELECT_JOB_SQL} WHERE status IN ({placeholders}) ORDER BY created_at ASC, rowid ASC",
                tuple(statuses),
            )
        else:
            rows = self._fetch_all(
                f"{_SELECT_JOB_SQL} ORDER BY created_at ASC, rowid ASC"
            )
        return [_row_to_job(r) for r in rows]

    def _fetch_one(self, sql: str, params: Tuple[Any, ...] = ()) -> Optional[Any]:
        conn = self._read_conn()
        if conn is not None:
            try:
                return conn.execute(sql, params).fetchone()
            except sqlite3.OperationalError:
                return None
        with self._write_tx() as tx_conn:
            if tx_conn is None:
                return None
            try:
                return tx_conn.execute(sql, params).fetchone()
            except sqlite3.OperationalError:
                return None

    def _fetch_all(self, sql: str, params: Tuple[Any, ...] = ()) -> List[Any]:
        conn = self._read_conn()
        if conn is not None:
            try:
                return list(conn.execute(sql, params).fetchall())
            except sqlite3.OperationalError:
                return []
        with self._write_tx() as tx_conn:
            if tx_conn is None:
                return []
            try:
                return list(tx_conn.execute(sql, params).fetchall())
            except sqlite3.OperationalError:
                return []

    def mark_running(self, job_id: str) -> None:
        """Transition a queued/recovered job to `running` and increment `attempt_count`."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET status = 'running',
                    attempt_count = attempt_count + 1,
                    started_at = COALESCE(started_at, ?),
                    updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (now, now, job_id),
            )

    def update_stage(self, job_id: str, stage: str) -> None:
        """Persist the current incremental stage checkpoint for an active job."""
        if stage not in STAGE_RANK:
            raise ValueError(f"Unknown job stage: {stage}")
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET stage = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (stage, now, job_id),
            )

    def mark_folder_completed(self, job_id: str, folder_id: int) -> None:
        """Record a folder ID as completed within the current job's ingest stage."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            row = conn.execute(
                "SELECT completed_folders_json FROM scan_jobs WHERE job_id = ? AND status IN ('queued', 'running')",
                (job_id,),
            ).fetchone()
            if row is None:
                return
            raw = row[0] if isinstance(row, (tuple, list)) else row["completed_folders_json"]
            completed = list(_parse_completed_folders(raw))
            fid = int(folder_id)
            if fid not in completed:
                completed.append(fid)
            conn.execute(
                """
                UPDATE scan_jobs
                SET completed_folders_json = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (json.dumps(completed), now, job_id),
            )

    def set_grouping_failed(self, job_id: str, failed: bool = True) -> None:
        """Persist whether grouping encountered a recoverable stage error."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET grouping_failed = ?, updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (1 if failed else 0, now, job_id),
            )

    def mark_interrupted(self, job_id: str) -> None:
        """Return an interrupted running job back to `queued` while preserving its checkpoint."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET status = 'queued', updated_at = ?
                WHERE job_id = ? AND status = 'running'
                """,
                (now, job_id),
            )

    def mark_completed(self, job_id: str) -> None:
        """Mark an active/queued job as terminally `completed`."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET status = 'completed',
                    stage = 'complete',
                    finished_at = ?,
                    updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (now, now, job_id),
            )

    def mark_failed(self, job_id: str, error_code: str = "error") -> None:
        """Mark an active/queued job as terminally `failed` so it will not rerun."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET status = 'failed',
                    error_code = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (str(error_code)[:64], now, now, job_id),
            )

    def mark_cancelled(self, job_id: str, error_code: str = "cancelled") -> None:
        """Mark an active/queued job as terminally `cancelled`."""
        now = _utc_now_iso()
        with self._write_tx() as conn:
            if conn is None:
                return
            self._ensure_ready_conn(conn)
            conn.execute(
                """
                UPDATE scan_jobs
                SET status = 'cancelled',
                    error_code = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE job_id = ? AND status IN ('queued', 'running')
                """,
                (str(error_code)[:64], now, now, job_id),
            )

    def recover_pending_jobs(
        self,
        *,
        is_folder_present: Optional[Callable[[int], bool]] = None,
        exclude_job_ids: Sequence[str] = (),
    ) -> List[PersistedScanJob]:
        """Recover unfinished (`queued`/`running`) jobs safely after restart.

        - Never re-enqueues `completed`, `failed`, or `cancelled` jobs.
        - Cancels jobs targeting folders that have been removed from the catalog.
        - Deduplicates redundant queued/pre-ingest intents.
        - Resets interrupted `running` jobs back to `queued` while preserving stage checkpoints.
        """
        excluded = set(exclude_job_ids)
        now = _utc_now_iso()
        recovered: List[PersistedScanJob] = []

        with self._write_tx() as conn:
            if conn is None:
                return []
            self._ensure_ready_conn(conn)
            rows = conn.execute(
                f"{_SELECT_JOB_SQL} WHERE status IN ('queued', 'running') "
                "ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
            jobs = [_row_to_job(r) for r in rows]

            seen_preingest_intents: set[Tuple[Optional[int], bool, bool]] = set()

            for job in jobs:
                intent = (job.folder_id, job.recluster_only, job.verify_hashes)
                pre_ingest = job.stage in ("queued", "ingesting") and not job.completed_folder_ids

                if job.job_id in excluded:
                    if pre_ingest:
                        seen_preingest_intents.add(intent)
                    continue

                if (
                    job.folder_id is not None
                    and is_folder_present is not None
                    and not is_folder_present(job.folder_id)
                ):
                    conn.execute(
                        """
                        UPDATE scan_jobs
                        SET status = 'cancelled', error_code = 'folder_removed',
                            finished_at = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (now, now, job.job_id),
                    )
                    logger.info(
                        "Cancelled pending scan job %s for removed folder_id=%s",
                        job.job_id,
                        job.folder_id,
                    )
                    continue

                # A checkpoint at faces or later cannot discover photos added
                # after ingestion. Keep a pending full scan behind that job.
                is_duplicate = pre_ingest and intent in seen_preingest_intents
                if is_duplicate:
                    conn.execute(
                        """
                        UPDATE scan_jobs
                        SET status = 'cancelled', error_code = 'deduplicated',
                            finished_at = ?, updated_at = ?
                        WHERE job_id = ?
                        """,
                        (now, now, job.job_id),
                    )
                    logger.info("Deduplicated pending scan job %s", job.job_id)
                    continue

                if job.status == "running":
                    conn.execute(
                        """
                        UPDATE scan_jobs
                        SET status = 'queued', updated_at = ?
                        WHERE job_id = ?
                        """,
                        (now, job.job_id),
                    )
                    job = PersistedScanJob(
                        job_id=job.job_id,
                        folder_id=job.folder_id,
                        recluster_only=job.recluster_only,
                        verify_hashes=job.verify_hashes,
                        status="queued",
                        stage=job.stage,
                        completed_folder_ids=job.completed_folder_ids,
                        grouping_failed=job.grouping_failed,
                        attempt_count=job.attempt_count,
                        error_code=job.error_code,
                        created_at=job.created_at,
                        updated_at=now,
                        started_at=job.started_at,
                        finished_at=job.finished_at,
                    )

                if pre_ingest:
                    seen_preingest_intents.add(intent)
                recovered.append(job)

        if recovered:
            logger.info("Recovered %d pending scan job(s) from catalog", len(recovered))
        return recovered
