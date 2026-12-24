"""Persistent SHA-256 content-addressed caches for grouping features, pair geometry, faces, and CLIP.

Design invariants:
- Never uses unsafe object serialization (JSON + explicit typed float32/uint8 blobs).
- Keys shared pixel caches by SHA-256 + model/preprocessing/algorithm/settings fingerprints.
- Keeps per-path metadata and capture-time decisions separate from pixel caches.
- Bounds disk usage via indexed LRU eviction and self-heals on cache corruption without touching gallery.db.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = 1
DEFAULT_MAX_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB
DEFAULT_TOUCH_INTERVAL_SEC = 3600.0
EVICTION_BATCH_LIMIT = 256

_CACHE_TABLES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("grouping_features_cache", ("sha256", "feature_version")),
    ("grouping_geometry_cache", ("sha_lo", "sha_hi", "geom_version")),
    ("media_face_cache", ("sha256", "model_fingerprint", "preproc_version", "settings_hash")),
    ("media_clip_cache", ("sha256", "model_name", "pretrained", "settings_hash")),
)

CACHE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS grouping_features_cache (
    sha256          TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    dino_blob       BLOB NOT NULL,
    siglip_blob     BLOB NOT NULL,
    hashes_json     TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    last_used_at    REAL NOT NULL,
    PRIMARY KEY (sha256, feature_version)
);
CREATE INDEX IF NOT EXISTS idx_grouping_features_lru
    ON grouping_features_cache(last_used_at);
CREATE TABLE IF NOT EXISTS grouping_geometry_cache (
    sha_lo        TEXT NOT NULL,
    sha_hi        TEXT NOT NULL,
    geom_version  TEXT NOT NULL,
    geometry_json TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    last_used_at  REAL NOT NULL,
    PRIMARY KEY (sha_lo, sha_hi, geom_version)
);
CREATE INDEX IF NOT EXISTS idx_grouping_geometry_lru
    ON grouping_geometry_cache(last_used_at);
CREATE TABLE IF NOT EXISTS media_face_cache (
    sha256            TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL,
    preproc_version   TEXT NOT NULL,
    settings_hash     TEXT NOT NULL,
    faces_json        TEXT NOT NULL,
    embeddings_blob   BLOB NOT NULL,
    embedding_dim     INTEGER NOT NULL,
    size_bytes        INTEGER NOT NULL,
    last_used_at      REAL NOT NULL,
    PRIMARY KEY (sha256, model_fingerprint, preproc_version, settings_hash)
);
CREATE INDEX IF NOT EXISTS idx_media_face_lru
    ON media_face_cache(last_used_at);
CREATE TABLE IF NOT EXISTS media_clip_cache (
    sha256         TEXT NOT NULL,
    model_name     TEXT NOT NULL,
    pretrained     TEXT NOT NULL,
    settings_hash  TEXT NOT NULL,
    embedding_blob BLOB NOT NULL,
    size_bytes     INTEGER NOT NULL,
    last_used_at   REAL NOT NULL,
    PRIMARY KEY (sha256, model_name, pretrained, settings_hash)
);
CREATE INDEX IF NOT EXISTS idx_media_clip_lru
    ON media_clip_cache(last_used_at);
"""


class PersistentCacheStore:
    """Thread-safe persistent SHA-256 cache store backed by SQLite WAL."""

    def __init__(
        self,
        data_dir: Path,
        *,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        touch_interval_sec: float = DEFAULT_TOUCH_INTERVAL_SEC,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "cache.db"
        self.max_cache_bytes = max(1024 * 64, int(max_cache_bytes))
        self.touch_interval_sec = max(0.0, float(touch_interval_sec))
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        self._tracked_bytes: Optional[int] = None
        self._batch_depth = 0
        self._batch_flush_every = 64
        self._pending_writes = 0
        self.corruption_recoveries = 0
        self._ensure_open()

    def _open_conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=15.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            for stmt in CACHE_SCHEMA_SQL.split(";"):
                if stmt.strip():
                    conn.execute(stmt)
            conn.execute(
                "INSERT OR IGNORE INTO cache_meta(key, value) VALUES ('schema_version', ?)",
                (str(CACHE_SCHEMA_VERSION),),
            )
            conn.commit()
            return conn
        except Exception:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            raise

    def _quarantine_and_reset(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None
        self._tracked_bytes = None
        self._pending_writes = 0
        ts = int(time.time())
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self.db_path) + suffix)
            if p.exists():
                try:
                    p.replace(Path(f"{p}.corrupt.{ts}"))
                except OSError:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
        self.corruption_recoveries += 1
        self._conn = self._open_conn()
        self._tracked_bytes = 0

    def _ensure_open(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        try:
            self._conn = self._open_conn()
            check = self._conn.execute("PRAGMA quick_check").fetchone()
            if not check or str(check[0]).lower() != "ok":
                raise sqlite3.DatabaseError("Cache quick_check failed")
        except sqlite3.DatabaseError as exc:
            logger.warning("Corrupt persistent cache detected (%s); recreating cleanly.", exc)
            self._quarantine_and_reset()
        assert self._conn is not None
        return self._conn

    def _compute_total_bytes_locked(self, conn: sqlite3.Connection) -> int:
        total = 0
        for tbl, _ in _CACHE_TABLES:
            row = conn.execute(f"SELECT COALESCE(SUM(size_bytes), 0) AS s FROM {tbl}").fetchone()
            total += int(row["s"])
        self._tracked_bytes = total
        return total

    def _ensure_tracked_bytes_locked(self, conn: sqlite3.Connection) -> int:
        if self._tracked_bytes is None:
            return self._compute_total_bytes_locked(conn)
        return self._tracked_bytes

    def _record_size_delta_locked(self, conn: sqlite3.Connection, delta: int) -> None:
        total = self._ensure_tracked_bytes_locked(conn)
        self._tracked_bytes = max(0, total + delta)

    def _flush_locked(self, conn: Optional[sqlite3.Connection] = None) -> None:
        target_conn = conn or self._conn
        if target_conn is None:
            self._pending_writes = 0
            return
        if self._pending_writes > 0 or target_conn.in_transaction:
            target_conn.commit()
            self._pending_writes = 0
        if self._tracked_bytes is not None and self._tracked_bytes > self.max_cache_bytes:
            self._enforce_budget_locked(target_conn)

    def _after_write_locked(self, conn: sqlite3.Connection) -> None:
        self._pending_writes += 1
        if self._batch_depth == 0:
            conn.commit()
            self._pending_writes = 0
            if self._tracked_bytes is not None and self._tracked_bytes > self.max_cache_bytes:
                self._enforce_budget_locked(conn)
        elif self._pending_writes >= self._batch_flush_every:
            self._flush_locked(conn)

    def _touch_if_stale_locked(
        self,
        conn: sqlite3.Connection,
        sql: str,
        key_params: Tuple[Any, ...],
        stored_ts: Any,
    ) -> None:
        now = time.time()
        if (now - float(stored_ts or 0.0)) < self.touch_interval_sec:
            return
        conn.execute(sql, (now, *key_params))
        self._pending_writes += 1
        if self._batch_depth == 0:
            conn.commit()
            self._pending_writes = 0
        elif self._pending_writes >= self._batch_flush_every:
            self._flush_locked(conn)

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    @contextmanager
    def batch(self, flush_every: int = 64) -> Iterator[None]:
        """Defer SQLite commits and LRU budget checks across multi-item pipeline stages."""
        with self._lock:
            prev_flush = self._batch_flush_every
            self._batch_depth += 1
            self._batch_flush_every = max(1, int(flush_every))
        try:
            yield
        finally:
            with self._lock:
                self._batch_depth = max(0, self._batch_depth - 1)
                self._batch_flush_every = prev_flush
                if self._batch_depth == 0:
                    try:
                        self._flush_locked()
                    except sqlite3.DatabaseError:
                        self._quarantine_and_reset()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._flush_locked(self._conn)
                except sqlite3.Error:
                    pass
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None
            self._tracked_bytes = None
            self._pending_writes = 0

    def clear_all(self) -> None:
        with self._lock:
            conn = self._ensure_open()
            for tbl, _ in _CACHE_TABLES:
                conn.execute(f"DELETE FROM {tbl}")
            conn.commit()
            self._tracked_bytes = 0
            self._pending_writes = 0

    def _enforce_budget_locked(self, conn: sqlite3.Connection) -> None:
        total = self._compute_total_bytes_locked(conn)
        if total <= self.max_cache_bytes:
            return

        # Evict oldest entries in bounded indexed SQL rounds until within 85% of budget
        target = int(self.max_cache_bytes * 0.85)
        while total > target:
            candidates: List[Tuple[float, str, Tuple[str, ...], Tuple[Any, ...], int]] = []
            saturated_max_ts: List[float] = []
            for tbl, pk_cols in _CACHE_TABLES:
                cols_sql = ", ".join(pk_cols)
                rows = conn.execute(
                    f"SELECT {cols_sql}, size_bytes, last_used_at FROM {tbl} "
                    f"ORDER BY last_used_at ASC LIMIT ?",
                    (EVICTION_BATCH_LIMIT,),
                ).fetchall()
                if not rows:
                    continue
                if len(rows) == EVICTION_BATCH_LIMIT:
                    saturated_max_ts.append(float(rows[-1]["last_used_at"]))
                for r in rows:
                    candidates.append(
                        (
                            float(r["last_used_at"]),
                            tbl,
                            pk_cols,
                            tuple(r[c] for c in pk_cols),
                            int(r["size_bytes"]),
                        )
                    )
            if not candidates:
                break

            candidates.sort(key=lambda item: item[0])
            cutoff_ts = min(saturated_max_ts) if saturated_max_ts else None
            deletes_by_table: Dict[str, Tuple[Tuple[str, ...], List[Tuple[Any, ...]]]] = {}
            evicted_any = False

            for ts, tbl, pk_cols, pk_vals, sz in candidates:
                if total <= target:
                    break
                if cutoff_ts is not None and ts > cutoff_ts and evicted_any:
                    break
                if tbl not in deletes_by_table:
                    deletes_by_table[tbl] = (pk_cols, [])
                deletes_by_table[tbl][1].append(pk_vals)
                total = max(0, total - sz)
                evicted_any = True

            if not evicted_any:
                break

            for tbl, (pk_cols, pk_rows) in deletes_by_table.items():
                where_sql = " AND ".join(f"{c} = ?" for c in pk_cols)
                conn.executemany(f"DELETE FROM {tbl} WHERE {where_sql}", pk_rows)
            conn.commit()

        self._tracked_bytes = total

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            conn = self._ensure_open()
            self._flush_locked(conn)
            counts = {}
            total_bytes = 0
            for tbl, _ in _CACHE_TABLES:
                r = conn.execute(
                    f"SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS sz FROM {tbl}"
                ).fetchone()
                counts[tbl] = int(r["cnt"])
                total_bytes += int(r["sz"])
            self._tracked_bytes = total_bytes
            disk_bytes = sum(
                Path(str(self.db_path) + suf).stat().st_size
                for suf in ("", "-wal", "-shm")
                if Path(str(self.db_path) + suf).exists()
            )
            return {
                "cache_db_path": str(self.db_path),
                "schema_version": CACHE_SCHEMA_VERSION,
                "max_cache_bytes": self.max_cache_bytes,
                "tracked_payload_bytes": total_bytes,
                "disk_bytes": int(disk_bytes),
                "entries": counts,
                "corruption_recoveries": self.corruption_recoveries,
            }

    # ------------------------------------------------------------------
    # Grouping Features (DINOv2 + SigLIP + pHashes)
    # ------------------------------------------------------------------
    def get_grouping_features(self, sha256: str, feature_version: str) -> Optional[Any]:
        from lumina_grouping.features import Features

        with self._lock:
            try:
                conn = self._ensure_open()
                row = conn.execute(
                    """
                    SELECT dino_blob, siglip_blob, hashes_json, last_used_at
                    FROM grouping_features_cache
                    WHERE sha256 = ? AND feature_version = ?
                    """,
                    (sha256, feature_version),
                ).fetchone()
                if row is None:
                    return None
                dino = np.frombuffer(bytes(row["dino_blob"]), dtype=np.float32).copy()
                siglip = np.frombuffer(bytes(row["siglip_blob"]), dtype=np.float32).copy()
                hashes = tuple(int(h) for h in json.loads(row["hashes_json"]))
                if (
                    dino.size == 0
                    or siglip.size == 0
                    or not np.all(np.isfinite(dino))
                    or not np.all(np.isfinite(siglip))
                    or len(hashes) != 4
                ):
                    raise ValueError("Corrupt cached feature payload")
                self._touch_if_stale_locked(
                    conn,
                    "UPDATE grouping_features_cache SET last_used_at = ? WHERE sha256 = ? AND feature_version = ?",
                    (sha256, feature_version),
                    row["last_used_at"],
                )
                return Features(dino=dino, siglip=siglip, phashes=hashes)
            except (sqlite3.DatabaseError, ValueError, TypeError, json.JSONDecodeError):
                try:
                    conn = self._ensure_open()
                    conn.execute(
                        "DELETE FROM grouping_features_cache WHERE sha256 = ? AND feature_version = ?",
                        (sha256, feature_version),
                    )
                    conn.commit()
                    self._tracked_bytes = None
                    self._pending_writes = 0
                except sqlite3.DatabaseError:
                    self._quarantine_and_reset()
                return None

    def put_grouping_features(
        self, sha256: str, feature_version: str, feat: Any
    ) -> None:
        dino_bytes = np.asarray(feat.dino, dtype=np.float32).reshape(-1).tobytes()
        sig_bytes = np.asarray(feat.siglip, dtype=np.float32).reshape(-1).tobytes()
        hashes_json = json.dumps([int(h) for h in feat.phashes])
        sz = len(dino_bytes) + len(sig_bytes) + len(hashes_json)
        with self._lock:
            conn = self._ensure_open()
            prev = conn.execute(
                "SELECT size_bytes FROM grouping_features_cache WHERE sha256 = ? AND feature_version = ?",
                (sha256, feature_version),
            ).fetchone()
            old_sz = int(prev["size_bytes"]) if prev is not None else 0
            conn.execute(
                """
                INSERT INTO grouping_features_cache(
                    sha256, feature_version, dino_blob, siglip_blob, hashes_json, size_bytes, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256, feature_version) DO UPDATE SET
                    dino_blob = excluded.dino_blob,
                    siglip_blob = excluded.siglip_blob,
                    hashes_json = excluded.hashes_json,
                    size_bytes = excluded.size_bytes,
                    last_used_at = excluded.last_used_at
                """,
                (sha256, feature_version, dino_bytes, sig_bytes, hashes_json, sz, time.time()),
            )
            self._record_size_delta_locked(conn, sz - old_sz)
            self._after_write_locked(conn)

    # ------------------------------------------------------------------
    # Grouping Pair Geometry (content-only SIFT + photometry)
    # ------------------------------------------------------------------
    def get_grouping_geometry(self, sha_a: str, sha_b: str, geom_version: str) -> Optional[Any]:
        from lumina_grouping.geometry import Geometry
        from lumina_grouping.photometry import PixelFit

        lo, hi = sorted((sha_a, sha_b))
        with self._lock:
            try:
                conn = self._ensure_open()
                row = conn.execute(
                    """
                    SELECT geometry_json, last_used_at FROM grouping_geometry_cache
                    WHERE sha_lo = ? AND sha_hi = ? AND geom_version = ?
                    """,
                    (lo, hi, geom_version),
                ).fetchone()
                if row is None:
                    return None
                data = json.loads(row["geometry_json"])
                pix = PixelFit(**data["pixels"])
                geom = Geometry(
                    tentative=int(data["tentative"]),
                    inliers=int(data["inliers"]),
                    coverage=float(data["coverage"]),
                    median_error=data["median_error"],
                    detail_cosine=data["detail_cosine"],
                    changed_fraction=data["changed_fraction"],
                    grid_drift=data["grid_drift"],
                    pixels=pix,
                )
                self._touch_if_stale_locked(
                    conn,
                    "UPDATE grouping_geometry_cache SET last_used_at = ? WHERE sha_lo = ? AND sha_hi = ? AND geom_version = ?",
                    (lo, hi, geom_version),
                    row["last_used_at"],
                )
                return geom
            except (sqlite3.DatabaseError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                try:
                    conn = self._ensure_open()
                    conn.execute(
                        "DELETE FROM grouping_geometry_cache WHERE sha_lo = ? AND sha_hi = ? AND geom_version = ?",
                        (lo, hi, geom_version),
                    )
                    conn.commit()
                    self._tracked_bytes = None
                    self._pending_writes = 0
                except sqlite3.DatabaseError:
                    self._quarantine_and_reset()
                return None

    def put_grouping_geometry(
        self, sha_a: str, sha_b: str, geom_version: str, geom: Any
    ) -> None:
        lo, hi = sorted((sha_a, sha_b))
        payload = json.dumps(
            {
                "tentative": int(geom.tentative),
                "inliers": int(geom.inliers),
                "coverage": float(geom.coverage),
                "median_error": geom.median_error,
                "detail_cosine": geom.detail_cosine,
                "changed_fraction": geom.changed_fraction,
                "grid_drift": geom.grid_drift,
                "pixels": {
                    "pixel_mae": geom.pixels.pixel_mae,
                    "colour_delta": geom.pixels.colour_delta,
                    "colour_residual": geom.pixels.colour_residual,
                    "jpeg_residual": geom.pixels.jpeg_residual,
                },
            },
            sort_keys=True,
        )
        sz = len(payload)
        with self._lock:
            conn = self._ensure_open()
            prev = conn.execute(
                "SELECT size_bytes FROM grouping_geometry_cache WHERE sha_lo = ? AND sha_hi = ? AND geom_version = ?",
                (lo, hi, geom_version),
            ).fetchone()
            old_sz = int(prev["size_bytes"]) if prev is not None else 0
            conn.execute(
                """
                INSERT INTO grouping_geometry_cache(
                    sha_lo, sha_hi, geom_version, geometry_json, size_bytes, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha_lo, sha_hi, geom_version) DO UPDATE SET
                    geometry_json = excluded.geometry_json,
                    size_bytes = excluded.size_bytes,
                    last_used_at = excluded.last_used_at
                """,
                (lo, hi, geom_version, payload, sz, time.time()),
            )
            self._record_size_delta_locked(conn, sz - old_sz)
            self._after_write_locked(conn)

    # ------------------------------------------------------------------
    # Face Detection + Embeddings + Eye-State Cache
    # ------------------------------------------------------------------
    def get_faces(
        self,
        sha256: str,
        model_fingerprint: str,
        preproc_version: str,
        settings_hash: str,
    ) -> Optional[List[Dict[str, Any]]]:
        with self._lock:
            try:
                conn = self._ensure_open()
                row = conn.execute(
                    """
                    SELECT faces_json, embeddings_blob, embedding_dim, last_used_at
                    FROM media_face_cache
                    WHERE sha256 = ? AND model_fingerprint = ? AND preproc_version = ? AND settings_hash = ?
                    """,
                    (sha256, model_fingerprint, preproc_version, settings_hash),
                ).fetchone()
                if row is None:
                    return None
                meta_list = json.loads(row["faces_json"])
                dim = int(row["embedding_dim"])
                raw_blob = bytes(row["embeddings_blob"])
                if not meta_list:
                    self._touch_if_stale_locked(
                        conn,
                        "UPDATE media_face_cache SET last_used_at = ? WHERE sha256 = ? AND model_fingerprint = ? AND preproc_version = ? AND settings_hash = ?",
                        (sha256, model_fingerprint, preproc_version, settings_hash),
                        row["last_used_at"],
                    )
                    return []
                if dim <= 0 or len(raw_blob) != len(meta_list) * dim * 4:
                    raise ValueError("Corrupt cached face embedding shape")
                mat = np.frombuffer(raw_blob, dtype=np.float32).reshape(len(meta_list), dim)
                if not np.all(np.isfinite(mat)):
                    raise ValueError("Nonfinite cached face embedding")
                out: List[Dict[str, Any]] = []
                for idx, m in enumerate(meta_list):
                    out.append(
                        {
                            "bbox_x1": float(m["bbox_x1"]),
                            "bbox_y1": float(m["bbox_y1"]),
                            "bbox_x2": float(m["bbox_x2"]),
                            "bbox_y2": float(m["bbox_y2"]),
                            "det_score": float(m["det_score"]),
                            "embedding": mat[idx].tobytes(),
                            "embedding_model": m.get("embedding_model"),
                            "embedding_fingerprint": model_fingerprint,
                            "preprocessing_version": preproc_version,
                            "embedding_dim": dim,
                            "eye_state": m.get("eye_state", "unknown"),
                            "eye_openness": m.get("eye_openness"),
                            "face_sharpness": m.get("face_sharpness"),
                        }
                    )
                self._touch_if_stale_locked(
                    conn,
                    "UPDATE media_face_cache SET last_used_at = ? WHERE sha256 = ? AND model_fingerprint = ? AND preproc_version = ? AND settings_hash = ?",
                    (sha256, model_fingerprint, preproc_version, settings_hash),
                    row["last_used_at"],
                )
                return out
            except (sqlite3.DatabaseError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                try:
                    conn = self._ensure_open()
                    conn.execute(
                        "DELETE FROM media_face_cache WHERE sha256 = ? AND model_fingerprint = ? AND preproc_version = ? AND settings_hash = ?",
                        (sha256, model_fingerprint, preproc_version, settings_hash),
                    )
                    conn.commit()
                    self._tracked_bytes = None
                    self._pending_writes = 0
                except sqlite3.DatabaseError:
                    self._quarantine_and_reset()
                return None

    def put_faces(
        self,
        sha256: str,
        model_fingerprint: str,
        preproc_version: str,
        settings_hash: str,
        face_rows: Sequence[Dict[str, Any]],
    ) -> None:
        meta_list: List[Dict[str, Any]] = []
        vecs: List[np.ndarray] = []
        dim = 0
        for f in face_rows:
            v = np.frombuffer(bytes(f["embedding"]), dtype=np.float32).copy()
            if dim == 0:
                dim = int(v.shape[0])
            vecs.append(v)
            meta_list.append(
                {
                    "bbox_x1": float(f["bbox_x1"]),
                    "bbox_y1": float(f["bbox_y1"]),
                    "bbox_x2": float(f["bbox_x2"]),
                    "bbox_y2": float(f["bbox_y2"]),
                    "det_score": float(f["det_score"]),
                    "embedding_model": f.get("embedding_model"),
                    "eye_state": f.get("eye_state", "unknown"),
                    "eye_openness": f.get("eye_openness"),
                    "face_sharpness": f.get("face_sharpness"),
                }
            )
        faces_json = json.dumps(meta_list)
        emb_blob = np.vstack(vecs).astype(np.float32, copy=False).tobytes() if vecs else b""
        sz = len(faces_json) + len(emb_blob)
        with self._lock:
            conn = self._ensure_open()
            prev = conn.execute(
                """
                SELECT size_bytes FROM media_face_cache
                WHERE sha256 = ? AND model_fingerprint = ? AND preproc_version = ? AND settings_hash = ?
                """,
                (sha256, model_fingerprint, preproc_version, settings_hash),
            ).fetchone()
            old_sz = int(prev["size_bytes"]) if prev is not None else 0
            conn.execute(
                """
                INSERT INTO media_face_cache(
                    sha256, model_fingerprint, preproc_version, settings_hash,
                    faces_json, embeddings_blob, embedding_dim, size_bytes, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256, model_fingerprint, preproc_version, settings_hash) DO UPDATE SET
                    faces_json = excluded.faces_json,
                    embeddings_blob = excluded.embeddings_blob,
                    embedding_dim = excluded.embedding_dim,
                    size_bytes = excluded.size_bytes,
                    last_used_at = excluded.last_used_at
                """,
                (
                    sha256,
                    model_fingerprint,
                    preproc_version,
                    settings_hash,
                    faces_json,
                    emb_blob,
                    dim,
                    sz,
                    time.time(),
                ),
            )
            self._record_size_delta_locked(conn, sz - old_sz)
            self._after_write_locked(conn)

    # ------------------------------------------------------------------
    # CLIP Scene Embedding Cache
    # ------------------------------------------------------------------
    def get_clip_embedding(
        self, sha256: str, model_name: str, pretrained: str, settings_hash: str
    ) -> Optional[bytes]:
        with self._lock:
            try:
                conn = self._ensure_open()
                row = conn.execute(
                    """
                    SELECT embedding_blob, last_used_at FROM media_clip_cache
                    WHERE sha256 = ? AND model_name = ? AND pretrained = ? AND settings_hash = ?
                    """,
                    (sha256, model_name, pretrained, settings_hash),
                ).fetchone()
                if row is None:
                    return None
                raw = bytes(row["embedding_blob"])
                vec = np.frombuffer(raw, dtype=np.float32)
                if vec.size == 0 or not np.all(np.isfinite(vec)):
                    raise ValueError("Corrupt cached CLIP vector")
                self._touch_if_stale_locked(
                    conn,
                    "UPDATE media_clip_cache SET last_used_at = ? WHERE sha256 = ? AND model_name = ? AND pretrained = ? AND settings_hash = ?",
                    (sha256, model_name, pretrained, settings_hash),
                    row["last_used_at"],
                )
                return raw
            except (sqlite3.DatabaseError, ValueError, TypeError):
                try:
                    conn = self._ensure_open()
                    conn.execute(
                        "DELETE FROM media_clip_cache WHERE sha256 = ? AND model_name = ? AND pretrained = ? AND settings_hash = ?",
                        (sha256, model_name, pretrained, settings_hash),
                    )
                    conn.commit()
                    self._tracked_bytes = None
                    self._pending_writes = 0
                except sqlite3.DatabaseError:
                    self._quarantine_and_reset()
                return None

    def put_clip_embedding(
        self, sha256: str, model_name: str, pretrained: str, settings_hash: str, blob: bytes
    ) -> None:
        raw = bytes(blob)
        sz = len(raw)
        with self._lock:
            conn = self._ensure_open()
            prev = conn.execute(
                """
                SELECT size_bytes FROM media_clip_cache
                WHERE sha256 = ? AND model_name = ? AND pretrained = ? AND settings_hash = ?
                """,
                (sha256, model_name, pretrained, settings_hash),
            ).fetchone()
            old_sz = int(prev["size_bytes"]) if prev is not None else 0
            conn.execute(
                """
                INSERT INTO media_clip_cache(
                    sha256, model_name, pretrained, settings_hash, embedding_blob, size_bytes, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256, model_name, pretrained, settings_hash) DO UPDATE SET
                    embedding_blob = excluded.embedding_blob,
                    size_bytes = excluded.size_bytes,
                    last_used_at = excluded.last_used_at
                """,
                (sha256, model_name, pretrained, settings_hash, raw, sz, time.time()),
            )
            self._record_size_delta_locked(conn, sz - old_sz)
            self._after_write_locked(conn)
