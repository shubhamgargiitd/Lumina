from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from backend.photo_filters import LibraryFilters, fts_match_expr, photo_predicates


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def vector_to_blob(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS folders (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT NOT NULL UNIQUE,
    added_at        TEXT NOT NULL,
    last_scanned_at TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    photo_count     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS person_clusters (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    name                    TEXT NOT NULL,
    is_user_named           INTEGER NOT NULL DEFAULT 0,
    avatar_path             TEXT,
    representative_face_id  INTEGER,
    centroid_embedding      BLOB,
    face_count              INTEGER NOT NULL DEFAULT 0,
    photo_count             INTEGER NOT NULL DEFAULT 0,
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trip_clusters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    is_user_named   INTEGER NOT NULL DEFAULT 0,
    place_name      TEXT,
    admin1          TEXT,
    country_code    TEXT,
    center_lat      REAL NOT NULL,
    center_lon      REAL NOT NULL,
    start_at        TEXT,
    end_at          TEXT,
    photo_count     INTEGER NOT NULL DEFAULT 0,
    cover_photo_id  INTEGER
);

CREATE TABLE IF NOT EXISTS scene_clusters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    label           TEXT NOT NULL,
    source          TEXT NOT NULL DEFAULT 'hdbscan',
    photo_count     INTEGER NOT NULL DEFAULT 0,
    cover_photo_id  INTEGER
);

CREATE TABLE IF NOT EXISTS photos (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    folder_id            INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    file_path            TEXT NOT NULL UNIQUE,
    file_name            TEXT NOT NULL,
    file_size            INTEGER NOT NULL,
    mtime_ns             INTEGER NOT NULL,
    sha256               TEXT NOT NULL,
    width                INTEGER,
    height               INTEGER,
    taken_at             TEXT,
    captured_iso         TEXT,
    effective_at         TEXT NOT NULL,
    camera_make          TEXT,
    camera_model         TEXT,
    lens_model           TEXT,
    exif_json            TEXT,
    gps_lat              REAL,
    gps_lon              REAL,
    thumbnail_path       TEXT,
    clip_embedding       BLOB,
    trip_cluster_id      INTEGER REFERENCES trip_clusters(id) ON DELETE SET NULL,
    scene_cluster_id     INTEGER REFERENCES scene_clusters(id) ON DELETE SET NULL,
    scene_category       TEXT,
    scene_category_score REAL,
    faces_processed      INTEGER NOT NULL DEFAULT 0,
    clip_processed       INTEGER NOT NULL DEFAULT 0,
    favorite             INTEGER NOT NULL DEFAULT 0 CHECK(favorite IN (0, 1)),
    ingest_status        TEXT NOT NULL DEFAULT 'indexed',
    error_message        TEXT,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_favorite_date ON photos(effective_at, id) WHERE favorite=1;
CREATE TABLE IF NOT EXISTS albums (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name      TEXT NOT NULL,
    name_key  TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS album_photos (
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    PRIMARY KEY (album_id, photo_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_album_photos_photo ON album_photos(photo_id);

CREATE TABLE IF NOT EXISTS faces (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id              INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    bbox_x1               REAL NOT NULL,
    bbox_y1               REAL NOT NULL,
    bbox_x2               REAL NOT NULL,
    bbox_y2               REAL NOT NULL,
    det_score             REAL NOT NULL,
    embedding             BLOB NOT NULL,
    embedding_model       TEXT,
    embedding_fingerprint TEXT,
    preprocessing_version TEXT DEFAULT 'orig_v1',
    embedding_dim         INTEGER,
    eye_state             TEXT DEFAULT 'unknown',
    eye_openness          REAL,
    face_sharpness        REAL,
    person_cluster_id     INTEGER REFERENCES person_clusters(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS face_embeddings_alt (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    face_id               INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    model_name            TEXT NOT NULL,
    model_fingerprint     TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    embedding_dim         INTEGER NOT NULL,
    embedding             BLOB NOT NULL,
    created_at            TEXT NOT NULL,
    UNIQUE(face_id, model_fingerprint, preprocessing_version)
);
CREATE INDEX IF NOT EXISTS idx_face_emb_alt_face ON face_embeddings_alt(face_id);

CREATE TABLE IF NOT EXISTS photo_categories (
    photo_id        INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    category_name   TEXT NOT NULL,
    score           REAL NOT NULL,
    PRIMARY KEY (photo_id, category_name)
);

CREATE TABLE IF NOT EXISTS person_overrides (
    person_id                   INTEGER PRIMARY KEY,
    anchor_face_id              INTEGER,
    custom_name                 TEXT,
    merged_into_person_id       INTEGER,
    merged_into_anchor_face_id  INTEGER,
    custom_avatar_face_id       INTEGER,
    custom_avatar_path          TEXT,
    migrated_to_identity_id     TEXT,
    updated_at                  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS face_overrides (
    face_id             INTEGER PRIMARY KEY,
    assigned_person_id  INTEGER,
    removed             INTEGER NOT NULL DEFAULT 0,
    updated_at          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS people_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS identity_groups (
    id                       TEXT PRIMARY KEY,
    custom_name              TEXT,
    preferred_name           TEXT,
    custom_avatar_face_id    INTEGER,
    preferred_avatar_face_id INTEGER,
    custom_avatar_path       TEXT,
    needs_review             INTEGER NOT NULL DEFAULT 0,
    review_reason            TEXT,
    last_resolved_pid        INTEGER,
    manual_edit_seq          INTEGER NOT NULL DEFAULT 0,
    last_manual_edit_reason  TEXT,
    created_at               TEXT NOT NULL,
    updated_at               TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS identity_anchors (
    face_id     INTEGER PRIMARY KEY REFERENCES faces(id) ON DELETE CASCADE,
    identity_id TEXT NOT NULL REFERENCES identity_groups(id) ON DELETE CASCADE,
    is_primary  INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_identity_anchors_ident ON identity_anchors(identity_id);
CREATE TABLE IF NOT EXISTS person_pair_rejections (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    identity_a     TEXT NOT NULL,
    identity_b     TEXT NOT NULL,
    anchor_face_a  INTEGER,
    anchor_face_b  INTEGER,
    reason         TEXT,
    created_at     TEXT NOT NULL,
    UNIQUE(identity_a, identity_b)
);
CREATE TABLE IF NOT EXISTS person_suggestion_dismissals (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    source_person_id    INTEGER NOT NULL,
    candidate_person_id INTEGER NOT NULL,
    membership_version  INTEGER NOT NULL,
    created_at          TEXT NOT NULL,
    UNIQUE(source_person_id, candidate_person_id)
);
CREATE TABLE IF NOT EXISTS merge_history (
    id                         INTEGER PRIMARY KEY AUTOINCREMENT,
    target_identity_id         TEXT NOT NULL,
    target_person_id           INTEGER NOT NULL,
    membership_version_before  INTEGER NOT NULL,
    membership_version_after   INTEGER NOT NULL,
    snapshot_json              TEXT NOT NULL,
    created_at                 TEXT NOT NULL,
    undone_at                  TEXT
);
CREATE TABLE IF NOT EXISTS face_identity_rejections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    face_id     INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    identity_id TEXT NOT NULL,
    reason      TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE(face_id, identity_id)
);
CREATE INDEX IF NOT EXISTS idx_face_ident_rej_ident ON face_identity_rejections(identity_id);
CREATE TABLE IF NOT EXISTS face_recovery_dismissals (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    face_id            INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    identity_id        TEXT NOT NULL,
    membership_version INTEGER NOT NULL,
    created_at         TEXT NOT NULL,
    UNIQUE(face_id, identity_id)
);
CREATE INDEX IF NOT EXISTS idx_face_rec_dismiss_ident ON face_recovery_dismissals(identity_id);
CREATE TABLE IF NOT EXISTS face_assignment_history (
    id                         INTEGER PRIMARY KEY AUTOINCREMENT,
    target_identity_id         TEXT NOT NULL,
    target_person_id           INTEGER NOT NULL,
    membership_version_before  INTEGER NOT NULL,
    membership_version_after   INTEGER NOT NULL,
    snapshot_json              TEXT NOT NULL,
    created_at                 TEXT NOT NULL,
    undone_at                  TEXT
);

CREATE INDEX IF NOT EXISTS idx_photos_sha256 ON photos(sha256);
CREATE TABLE IF NOT EXISTS stack_members (
    photo_id   INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    digest     TEXT NOT NULL,
    stack_id   TEXT NOT NULL,
    kind       TEXT NOT NULL,
    score      REAL NOT NULL,
    reason     TEXT,
    is_cover   INTEGER NOT NULL DEFAULT 0,
    stack_size INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_stack ON stack_members(stack_id);
CREATE INDEX IF NOT EXISTS idx_stack_members_cover
    ON stack_members(stack_id, stack_size)
    WHERE is_cover = 1;
CREATE TABLE IF NOT EXISTS stack_dirty (
    stack_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS stack_preferences (
    stack_id TEXT PRIMARY KEY, cover INTEGER, expanded INTEGER NOT NULL DEFAULT 0,
    cover_photo_key TEXT, member_keys_json TEXT
);
CREATE TABLE IF NOT EXISTS stack_snapshot (signature TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS scene_snapshot (
    signature    TEXT PRIMARY KEY,
    themes_count INTEGER NOT NULL DEFAULT 0,
    categorized  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS stack_overrides (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    sequence         INTEGER NOT NULL,
    action           TEXT NOT NULL CHECK(action IN ('split_pair', 'remove_outlier', 'merge_groups')),
    member_keys_json TEXT NOT NULL,
    member_ids_json  TEXT NOT NULL,
    group_type       TEXT,
    cover_photo_key  TEXT,
    reason           TEXT,
    created_at       TEXT NOT NULL,
    undone_at        TEXT
);
CREATE TABLE IF NOT EXISTS stack_review_suggestions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    left_photo_id  INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    right_photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    left_key       TEXT NOT NULL,
    right_key      TEXT NOT NULL,
    group_type     TEXT NOT NULL,
    confidence     REAL NOT NULL,
    reason         TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending',
    created_at     TEXT NOT NULL,
    UNIQUE(left_key, right_key)
);
CREATE TABLE IF NOT EXISTS stack_pair_evidence (
    library_signature TEXT NOT NULL,
    left_key          TEXT NOT NULL,
    right_key         TEXT NOT NULL,
    evidence_json     TEXT NOT NULL,
    PRIMARY KEY(library_signature, left_key, right_key)
);
CREATE TABLE IF NOT EXISTS photo_quality_scores (
    photo_id          INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    digest            TEXT NOT NULL,
    scorer_version    TEXT NOT NULL,
    total_score       REAL NOT NULL,
    sharpness         REAL NOT NULL,
    subject_detail    REAL,
    exposure_score    REAL NOT NULL,
    resolution_score  REAL NOT NULL,
    noise_penalty     REAL NOT NULL,
    eye_bonus         REAL NOT NULL DEFAULT 0.0,
    face_count        INTEGER NOT NULL DEFAULT 0,
    eyes_open_count   INTEGER NOT NULL DEFAULT 0,
    eyes_closed_count INTEGER NOT NULL DEFAULT 0,
    reasons_json      TEXT NOT NULL,
    computed_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder_id);
CREATE INDEX IF NOT EXISTS idx_photos_effective_at ON photos(effective_at DESC);
CREATE INDEX IF NOT EXISTS idx_indexed_date ON photos(effective_at DESC, id DESC) WHERE ingest_status='indexed';
CREATE INDEX IF NOT EXISTS idx_photos_trip ON photos(trip_cluster_id);
CREATE INDEX IF NOT EXISTS idx_photos_scene_cluster ON photos(scene_cluster_id);
CREATE INDEX IF NOT EXISTS idx_photos_scene_cat ON photos(scene_category);
CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_cluster_id);
CREATE INDEX IF NOT EXISTS idx_photo_cat_name ON photo_categories(category_name, score DESC);
"""

FTS_TABLE_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS photos_fts USING fts5(
    file_name,
    camera_make,
    camera_model,
    lens_model,
    scene_category,
    tokenize='trigram case_sensitive 0'
)
"""

FTS_BACKFILL_SQL = """
INSERT INTO photos_fts(
    rowid, file_name, camera_make, camera_model, lens_model, scene_category
)
SELECT
    id,
    replace(replace(COALESCE(file_name, ''), 'ß', 'ss'), 'ẞ', 'ss'),
    replace(replace(COALESCE(camera_make, ''), 'ß', 'ss'), 'ẞ', 'ss'),
    replace(replace(COALESCE(camera_model, ''), 'ß', 'ss'), 'ẞ', 'ss'),
    replace(replace(COALESCE(lens_model, ''), 'ß', 'ss'), 'ẞ', 'ss'),
    replace(replace(COALESCE(scene_category, ''), 'ß', 'ss'), 'ẞ', 'ss')
FROM photos
"""

# Kept separate from SCHEMA_SQL because trigger bodies contain semicolons.
TRIGGERS_SQL: Tuple[str, ...] = (
    """
    CREATE TRIGGER IF NOT EXISTS tr_stack_members_ai
    AFTER INSERT ON stack_members
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (NEW.stack_id);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_stack_members_ad
    AFTER DELETE ON stack_members
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (OLD.stack_id);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_stack_members_au
    AFTER UPDATE OF stack_id, digest, score ON stack_members
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (OLD.stack_id);
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (NEW.stack_id);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_stack_prefs_ai
    AFTER INSERT ON stack_preferences
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (NEW.stack_id);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_stack_prefs_au
    AFTER UPDATE OF cover ON stack_preferences
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (NEW.stack_id);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_stack_prefs_ad
    AFTER DELETE ON stack_preferences
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id) VALUES (OLD.stack_id);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_photos_bd_stack
    BEFORE DELETE ON photos
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id)
        SELECT stack_id FROM stack_members WHERE photo_id = OLD.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_photos_au_stack
    AFTER UPDATE OF sha256, ingest_status ON photos
    WHEN OLD.sha256 IS NOT NEW.sha256 OR OLD.ingest_status IS NOT NEW.ingest_status
    BEGIN
        INSERT OR IGNORE INTO stack_dirty(stack_id)
        SELECT stack_id FROM stack_members WHERE photo_id = NEW.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_photos_fts_ai
    AFTER INSERT ON photos
    BEGIN
        DELETE FROM photos_fts WHERE rowid = NEW.id;
        INSERT INTO photos_fts(
            rowid, file_name, camera_make, camera_model, lens_model, scene_category
        ) VALUES (
            NEW.id,
            replace(replace(COALESCE(NEW.file_name, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.camera_make, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.camera_model, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.lens_model, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.scene_category, ''), 'ß', 'ss'), 'ẞ', 'ss')
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_photos_fts_ad
    AFTER DELETE ON photos
    BEGIN
        DELETE FROM photos_fts WHERE rowid = OLD.id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS tr_photos_fts_au
    AFTER UPDATE OF file_name, camera_make, camera_model, lens_model, scene_category ON photos
    BEGIN
        DELETE FROM photos_fts WHERE rowid = OLD.id;
        INSERT INTO photos_fts(
            rowid, file_name, camera_make, camera_model, lens_model, scene_category
        ) VALUES (
            NEW.id,
            replace(replace(COALESCE(NEW.file_name, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.camera_make, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.camera_model, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.lens_model, ''), 'ß', 'ss'), 'ẞ', 'ss'),
            replace(replace(COALESCE(NEW.scene_category, ''), 'ß', 'ss'), 'ẞ', 'ss')
        );
    END
    """,
)


def _has_photo_filters(
    *,
    folder_id: Optional[int],
    person_id: Optional[int],
    trip_id: Optional[int],
    category: Optional[str],
    scene_cluster_id: Optional[int],
    search: Optional[str],
    date_from: Optional[str],
    date_to: Optional[str],
    library: Optional[LibraryFilters],
) -> bool:
    if any(v is not None for v in (folder_id, person_id, trip_id, scene_cluster_id)):
        return True
    if any(v and v.strip() for v in (category, search, date_from, date_to)):
        return True
    if library is not None and (
        library.album_id is not None
        or library.favorite
        or library.unfiled
        or library.orientation is not None
        or library.has_gps is not None
        or library.has_faces is not None
        or (library.filename and library.filename.strip())
        or (library.camera and library.camera.strip())
    ):
        return True
    return False


class Database:
    """SQLite database wrapper with WAL mode, thread-local connections, and write serialization."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._connections: List[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._clustering_lock = threading.Lock()
        self._clustering_depth = 0
        self._grouping_lock = threading.Lock()
        self._grouping_depth = 0
        self.init_schema()

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.create_function("casefold", 1, str.casefold, deterministic=True)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        with self._conn_lock:
            self._connections.append(conn)
        return conn

    def get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._create_connection()
            self._local.conn = conn
        return conn

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self.get_conn()
        if conn.in_transaction:
            # Nested writes on this thread participate in the outer atomic operation.
            yield conn
            return
        with self._write_lock:
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    SCHEMA_VERSION = 4

    def _reconcile_legacy_columns_and_schema(self, conn: sqlite3.Connection) -> bool:
        """Idempotently repair missing tables/columns/indexes even if user_version is already set."""
        legacy_migrations = {
            "photos": {
                "favorite": "INTEGER NOT NULL DEFAULT 0 CHECK(favorite IN (0, 1))",
                "captured_iso": "TEXT",
                "camera_make": "TEXT", "camera_model": "TEXT",
                "lens_model": "TEXT", "exif_json": "TEXT", "clip_embedding": "BLOB",
                "scene_cluster_id": "INTEGER REFERENCES scene_clusters(id) ON DELETE SET NULL",
                "trip_cluster_id": "INTEGER REFERENCES trip_clusters(id) ON DELETE SET NULL",
                "scene_category": "TEXT", "scene_category_score": "REAL",
                "faces_processed": "INTEGER NOT NULL DEFAULT 0",
                "clip_processed": "INTEGER NOT NULL DEFAULT 0",
            },
            "person_overrides": {
                "anchor_face_id": "INTEGER", "merged_into_anchor_face_id": "INTEGER",
                "custom_avatar_face_id": "INTEGER", "custom_avatar_path": "TEXT",
                "migrated_to_identity_id": "TEXT",
            },
            "faces": {
                "embedding_model": "TEXT",
                "embedding_fingerprint": "TEXT",
                "preprocessing_version": "TEXT DEFAULT 'orig_v1'",
                "embedding_dim": "INTEGER",
                "eye_state": "TEXT DEFAULT 'unknown'",
                "eye_openness": "REAL",
                "face_sharpness": "REAL",
            },
            "stack_members": {
                "reason": "TEXT",
                "is_cover": "INTEGER NOT NULL DEFAULT 0",
                "stack_size": "INTEGER NOT NULL DEFAULT 1",
            },
            "stack_preferences": {
                "cover_photo_key": "TEXT",
                "member_keys_json": "TEXT",
            },
        }
        # Add columns before creating indexes that reference them on older/repaired galleries.
        for table, columns in legacy_migrations.items():
            existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            if not existing:
                continue
            for name, definition in columns.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        for statement in SCHEMA_SQL.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.execute(
            "INSERT OR IGNORE INTO people_state (key, value) VALUES ('membership_version', '1')"
        )
        fts_missing = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='photos_fts'"
            ).fetchone()
            is None
        )
        conn.execute(FTS_TABLE_SQL)
        for trigger_sql in TRIGGERS_SQL:
            conn.execute(trigger_sql)
        return fts_missing

    def init_schema(self) -> None:
        with self.write_tx() as conn:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            fts_created = self._reconcile_legacy_columns_and_schema(conn)
            if version < 1:
                conn.execute("PRAGMA user_version = 1")

            if version < 2:
                photo_cols = {row["name"] for row in conn.execute("PRAGMA table_info(photos)")}
                if photo_cols and "captured_iso" not in photo_cols:
                    conn.execute("ALTER TABLE photos ADD COLUMN captured_iso TEXT")
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_faces_person_sample
                        ON faces(person_cluster_id, det_score DESC, id ASC, photo_id)
                        WHERE person_cluster_id IS NOT NULL
                    """
                )
                conn.execute("PRAGMA user_version = 2")
            else:
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_faces_person_sample
                        ON faces(person_cluster_id, det_score DESC, id ASC, photo_id)
                        WHERE person_cluster_id IS NOT NULL
                    """
                )

            if version < 3 or fts_created:
                conn.execute("DELETE FROM photos_fts")
                conn.execute(FTS_BACKFILL_SQL)
                self._refresh_stack_covers_conn(conn)
                conn.execute("PRAGMA user_version = 3")

            if version < 4:
                conn.execute("DROP TABLE IF EXISTS photo_hashes")
                conn.execute("PRAGMA user_version = 4")

    def _refresh_stack_covers_conn(
        self,
        conn: sqlite3.Connection,
        stack_ids: Optional[Sequence[str]] = None,
    ) -> None:
        if stack_ids is not None:
            unique_ids = list(dict.fromkeys(str(s) for s in stack_ids if s))
            if not unique_ids:
                return
            for start in range(0, len(unique_ids), 500):
                chunk = unique_ids[start : start + 500]
                ph = ",".join("?" for _ in chunk)
                conn.execute(
                    f"UPDATE stack_members SET is_cover = 0, stack_size = 0 WHERE stack_id IN ({ph})",
                    chunk,
                )
                conn.execute(
                    f"""
                    WITH ranked AS (
                        SELECT m.photo_id,
                               COUNT(*) OVER w AS sz,
                               ROW_NUMBER() OVER w AS rn
                        FROM stack_members m
                        JOIN photos p ON p.id = m.photo_id AND m.digest = p.sha256
                        LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                        WHERE p.ingest_status = 'indexed' AND m.stack_id IN ({ph})
                        WINDOW w AS (
                            PARTITION BY m.stack_id
                            ORDER BY (m.photo_id IS s.cover) DESC, m.score DESC, m.photo_id ASC
                            ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                        )
                    )
                    UPDATE stack_members
                    SET is_cover = CASE WHEN ranked.rn = 1 THEN 1 ELSE 0 END,
                        stack_size = ranked.sz
                    FROM ranked
                    WHERE stack_members.photo_id = ranked.photo_id
                    """,
                    chunk,
                )
                conn.execute(f"DELETE FROM stack_dirty WHERE stack_id IN ({ph})", chunk)
            return

        conn.execute("UPDATE stack_members SET is_cover = 0, stack_size = 0")
        conn.execute(
            """
            WITH ranked AS (
                SELECT m.photo_id,
                       COUNT(*) OVER w AS sz,
                       ROW_NUMBER() OVER w AS rn
                FROM stack_members m
                JOIN photos p ON p.id = m.photo_id AND m.digest = p.sha256
                LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                WHERE p.ingest_status = 'indexed'
                WINDOW w AS (
                    PARTITION BY m.stack_id
                    ORDER BY (m.photo_id IS s.cover) DESC, m.score DESC, m.photo_id ASC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                )
            )
            UPDATE stack_members
            SET is_cover = CASE WHEN ranked.rn = 1 THEN 1 ELSE 0 END,
                stack_size = ranked.sz
            FROM ranked
            WHERE stack_members.photo_id = ranked.photo_id
            """
        )
        conn.execute("DELETE FROM stack_dirty")

    def refresh_stack_covers(
        self,
        conn: Optional[sqlite3.Connection] = None,
        stack_ids: Optional[Sequence[str]] = None,
    ) -> None:
        """Recompute materialized is_cover and stack_size columns on stack_members."""
        if conn is not None:
            self._refresh_stack_covers_conn(conn, stack_ids=stack_ids)
            return
        with self.write_tx() as tx:
            self._refresh_stack_covers_conn(tx, stack_ids=stack_ids)

    def _ensure_stack_covers_fresh(self, conn: sqlite3.Connection) -> None:
        dirty_rows = conn.execute("SELECT stack_id FROM stack_dirty").fetchall()
        if not dirty_rows:
            return
        if conn.in_transaction:
            self._refresh_stack_covers_conn(
                conn, stack_ids=[str(r["stack_id"]) for r in dirty_rows]
            )
            return
        with self.write_tx() as tx:
            still_dirty = [
                str(r["stack_id"])
                for r in tx.execute("SELECT stack_id FROM stack_dirty").fetchall()
            ]
            if still_dirty:
                self._refresh_stack_covers_conn(tx, stack_ids=still_dirty)

    @contextmanager
    def clustering_section(self) -> Iterator[None]:
        with self._clustering_lock:
            self._clustering_depth += 1
        try:
            yield
        finally:
            with self._clustering_lock:
                self._clustering_depth = max(0, self._clustering_depth - 1)

    def is_clustering_active(self) -> bool:
        with self._clustering_lock:
            return self._clustering_depth > 0

    @contextmanager
    def grouping_section(self) -> Iterator[None]:
        with self._grouping_lock:
            self._grouping_depth += 1
        try:
            yield
        finally:
            with self._grouping_lock:
                self._grouping_depth = max(0, self._grouping_depth - 1)

    def is_grouping_active(self) -> bool:
        with self._grouping_lock:
            return self._grouping_depth > 0

    def get_membership_version(self, conn: Optional[sqlite3.Connection] = None) -> int:
        c = conn or self.get_conn()
        row = c.execute(
            "SELECT value FROM people_state WHERE key = 'membership_version'"
        ).fetchone()
        return int(row["value"]) if row else 1

    def bump_membership_version(self, conn: sqlite3.Connection) -> int:
        current = self.get_membership_version(conn)
        nxt = current + 1
        conn.execute(
            """
            INSERT INTO people_state (key, value) VALUES ('membership_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(nxt),),
        )
        return nxt

    def close(self) -> None:
        with self._write_lock:
            with self._conn_lock:
                for idx, conn in enumerate(self._connections):
                    try:
                        if idx == 0:
                            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                        conn.close()
                    except sqlite3.Error:
                        pass
                self._connections.clear()
                self._local = threading.local()

    # ------------------------------------------------------------------
    # Folders
    # ------------------------------------------------------------------
    def add_or_get_folder(self, path: str) -> Dict[str, Any]:
        norm_path = str(Path(path).resolve())
        now = utc_now_iso()
        with self.write_tx() as conn:
            row = conn.execute("SELECT * FROM folders WHERE path = ?", (norm_path,)).fetchone()
            if row is not None:
                return dict(row)
            cur = conn.execute(
                "INSERT INTO folders (path, added_at, status, photo_count) VALUES (?, ?, 'pending', 0)",
                (norm_path, now),
            )
            row = conn.execute("SELECT * FROM folders WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def list_folders(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            "SELECT * FROM folders ORDER BY added_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_folder(self, folder_id: int) -> Optional[Dict[str, Any]]:
        row = self.get_conn().execute(
            "SELECT * FROM folders WHERE id = ?", (folder_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def set_folder_status(
        self, folder_id: int, status: str, scanned_at: Optional[str] = None
    ) -> None:
        with self.write_tx() as conn:
            conn.execute(
                """
                UPDATE folders
                SET status = ?,
                    last_scanned_at = COALESCE(?, last_scanned_at),
                    photo_count = (
                        SELECT COUNT(*) FROM photos
                        WHERE folder_id = ? AND ingest_status = 'indexed'
                    )
                WHERE id = ?
                """,
                (status, scanned_at, folder_id, folder_id),
            )

    def delete_folder(self, folder_id: int) -> Tuple[bool, List[str], List[str]]:
        """Deletes folder and returns (deleted, orphan_thumbs, orphan_avatars)."""
        with self.write_tx() as conn:
            existing = conn.execute("SELECT id FROM folders WHERE id = ?", (folder_id,)).fetchone()
            if existing is None:
                return False, [], []

            thumbs_before = {
                r["thumbnail_path"]
                for r in conn.execute(
                    "SELECT DISTINCT thumbnail_path FROM photos WHERE folder_id = ? AND thumbnail_path IS NOT NULL",
                    (folder_id,),
                ).fetchall()
            }
            conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))

            still_used_thumbs = {
                r["thumbnail_path"]
                for r in conn.execute(
                    "SELECT DISTINCT thumbnail_path FROM photos WHERE thumbnail_path IS NOT NULL"
                ).fetchall()
            }
            orphan_thumbs = sorted(thumbs_before - still_used_thumbs)

            # Prune empty clusters and refresh remaining cluster counts
            orphan_avatars = [
                r["avatar_path"]
                for r in conn.execute(
                    """
                    SELECT avatar_path FROM person_clusters
                    WHERE avatar_path IS NOT NULL
                      AND id NOT IN (SELECT DISTINCT person_cluster_id FROM faces WHERE person_cluster_id IS NOT NULL)
                    """
                ).fetchall()
            ]
            conn.execute(
                """
                DELETE FROM person_clusters
                WHERE id NOT IN (SELECT DISTINCT person_cluster_id FROM faces WHERE person_cluster_id IS NOT NULL)
                """
            )
            conn.execute(
                """
                UPDATE person_clusters
                SET face_count = (SELECT COUNT(*) FROM faces WHERE person_cluster_id = person_clusters.id),
                    photo_count = (SELECT COUNT(DISTINCT photo_id) FROM faces WHERE person_cluster_id = person_clusters.id)
                """
            )
            self.bump_membership_version(conn)
            conn.execute(
                """
                DELETE FROM trip_clusters
                WHERE id NOT IN (SELECT DISTINCT trip_cluster_id FROM photos WHERE trip_cluster_id IS NOT NULL)
                """
            )
            conn.execute(
                """
                UPDATE trip_clusters
                SET photo_count = (SELECT COUNT(*) FROM photos WHERE trip_cluster_id = trip_clusters.id),
                    cover_photo_id = (
                        SELECT id FROM photos
                        WHERE trip_cluster_id = trip_clusters.id AND ingest_status = 'indexed'
                        ORDER BY effective_at ASC LIMIT 1
                    )
                """
            )
            conn.execute(
                """
                DELETE FROM scene_clusters
                WHERE id NOT IN (SELECT DISTINCT scene_cluster_id FROM photos WHERE scene_cluster_id IS NOT NULL)
                """
            )
            conn.execute(
                """
                UPDATE scene_clusters
                SET photo_count = (SELECT COUNT(*) FROM photos WHERE scene_cluster_id = scene_clusters.id),
                    cover_photo_id = (
                        SELECT id FROM photos
                        WHERE scene_cluster_id = scene_clusters.id AND ingest_status = 'indexed'
                        ORDER BY effective_at DESC LIMIT 1
                    )
                """
            )
            return True, orphan_thumbs, orphan_avatars

    # ------------------------------------------------------------------
    # Photos & Ingestion
    # ------------------------------------------------------------------
    def get_folder_photo_index(self, folder_id: int) -> Dict[str, Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, file_path, sha256, file_size, mtime_ns, thumbnail_path, ingest_status
            FROM photos
            WHERE folder_id = ?
            """,
            (folder_id,),
        ).fetchall()
        return {r["file_path"]: dict(r) for r in rows}

    def find_reusable_photo_by_sha256(self, sha256: str) -> Optional[Dict[str, Any]]:
        row = self.get_conn().execute(
            """
            SELECT id, width, height, taken_at, captured_iso, effective_at, camera_make, camera_model,
                   lens_model, exif_json, gps_lat, gps_lon, thumbnail_path,
                   clip_embedding, clip_processed
            FROM photos
            WHERE sha256 = ? AND ingest_status = 'indexed' AND thumbnail_path IS NOT NULL
            LIMIT 1
            """,
            (sha256,),
        ).fetchone()
        return dict(row) if row is not None else None

    def upsert_photo(self, record: Dict[str, Any]) -> int:
        return self.upsert_photos_batch([record])[0]

    def upsert_photos_batch(self, records: List[Dict[str, Any]]) -> List[int]:
        if not records:
            return []
        now = utc_now_iso()
        with self.write_tx() as conn:
            file_paths = [r["file_path"] for r in records]
            placeholders = ",".join("?" for _ in file_paths)
            existing_rows = conn.execute(
                f"SELECT id, file_path, sha256 FROM photos WHERE file_path IN ({placeholders})",
                file_paths,
            ).fetchall()
            id_map: Dict[str, int] = {
                r["file_path"]: int(r["id"]) for r in existing_rows
            }

            existing_sha = {row["file_path"]: row["sha256"] for row in existing_rows}
            to_insert: List[Dict[str, Any]] = []
            to_update: List[Dict[str, Any]] = []
            for r in records:
                if existing_sha.get(r["file_path"]) == r["sha256"] and r["ingest_status"] == "indexed":
                    conn.execute(
                        "UPDATE photos SET thumbnail_path=?, mtime_ns=?, folder_id=? WHERE id=? AND ingest_status='indexed'",
                        (r["thumbnail_path"], r["mtime_ns"], r["folder_id"], id_map[r["file_path"]]),
                    )
                    if conn.execute("SELECT changes()").fetchone()[0]:
                        continue
                if r["file_path"] in id_map:
                    to_update.append(r)
                else:
                    to_insert.append(r)

            if to_update:
                update_ids = [(id_map[r["file_path"]],) for r in to_update]
                conn.executemany("DELETE FROM faces WHERE photo_id = ?", update_ids)
                conn.executemany(
                    "DELETE FROM photo_categories WHERE photo_id = ?", update_ids
                )
                conn.executemany(
                    """
                    UPDATE photos SET
                        folder_id = :folder_id,
                        file_name = :file_name,
                        file_size = :file_size,
                        mtime_ns = :mtime_ns,
                        sha256 = :sha256,
                        width = :width,
                        height = :height,
                        taken_at = :taken_at,
                        captured_iso = :captured_iso,
                        effective_at = :effective_at,
                        camera_make = :camera_make,
                        camera_model = :camera_model,
                        lens_model = :lens_model,
                        exif_json = :exif_json,
                        gps_lat = :gps_lat,
                        gps_lon = :gps_lon,
                        thumbnail_path = :thumbnail_path,
                        clip_embedding = :clip_embedding,
                        trip_cluster_id = NULL,
                        scene_cluster_id = NULL,
                        scene_category = NULL,
                        scene_category_score = NULL,
                        faces_processed = :faces_processed,
                        clip_processed = :clip_processed,
                        ingest_status = :ingest_status,
                        error_message = :error_message,
                        updated_at = :updated_at
                    WHERE id = :id
                    """,
                    [
                        {**r, "captured_iso": r.get("captured_iso"), "id": id_map[r["file_path"]], "updated_at": now}
                        for r in to_update
                    ],
                )

            if to_insert:
                conn.executemany(
                    """
                    INSERT INTO photos (
                        folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                        width, height, taken_at, captured_iso, effective_at,
                        camera_make, camera_model, lens_model, exif_json,
                        gps_lat, gps_lon, thumbnail_path, clip_embedding,
                        faces_processed, clip_processed, ingest_status, error_message,
                        created_at, updated_at
                    ) VALUES (
                        :folder_id, :file_path, :file_name, :file_size, :mtime_ns, :sha256,
                        :width, :height, :taken_at, :captured_iso, :effective_at,
                        :camera_make, :camera_model, :lens_model, :exif_json,
                        :gps_lat, :gps_lon, :thumbnail_path, :clip_embedding,
                        :faces_processed, :clip_processed, :ingest_status, :error_message,
                        :created_at, :updated_at
                    )
                    """,
                    [{**r, "captured_iso": r.get("captured_iso"), "created_at": now, "updated_at": now} for r in to_insert],
                )
                insert_paths = [r["file_path"] for r in to_insert]
                ins_placeholders = ",".join("?" for _ in insert_paths)
                inserted_rows = conn.execute(
                    f"SELECT id, file_path FROM photos WHERE file_path IN ({ins_placeholders})",
                    insert_paths,
                ).fetchall()
                for row in inserted_rows:
                    id_map[row["file_path"]] = int(row["id"])

            return [id_map[r["file_path"]] for r in records]

    def remove_missing_photos_in_folder(
        self, folder_id: int, present_paths: Sequence[str]
    ) -> int:
        present_set = set(present_paths)
        with self.write_tx() as conn:
            rows = conn.execute(
                "SELECT id, file_path FROM photos WHERE folder_id = ?", (folder_id,)
            ).fetchall()
            missing_ids = [int(r["id"]) for r in rows if r["file_path"] not in present_set]
            if not missing_ids:
                return 0
            conn.executemany("DELETE FROM photos WHERE id = ?", ((pid,) for pid in missing_ids))
            return len(missing_ids)

    # ------------------------------------------------------------------
    # Faces & People
    # ------------------------------------------------------------------
    def get_pending_face_photos(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, file_path, sha256, width, height
            FROM photos
            WHERE ingest_status = 'indexed' AND faces_processed = 0
            ORDER BY id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def save_photo_faces(self, photo_id: int, face_rows: List[Dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.execute("DELETE FROM faces WHERE photo_id = ?", (photo_id,))
            if face_rows:
                conn.executemany(
                    """
                    INSERT INTO faces (
                        photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        det_score, embedding, person_cluster_id, embedding_model,
                        embedding_fingerprint, preprocessing_version, embedding_dim,
                        eye_state, eye_openness, face_sharpness
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            photo_id,
                            f["bbox_x1"],
                            f["bbox_y1"],
                            f["bbox_x2"],
                            f["bbox_y2"],
                            f["det_score"],
                            f["embedding"],
                            f.get("embedding_model"),
                            f.get("embedding_fingerprint"),
                            f.get("preprocessing_version", "orig_v1"),
                            f.get("embedding_dim"),
                            f.get("eye_state", "unknown"),
                            f.get("eye_openness"),
                            f.get("face_sharpness"),
                        )
                        for f in face_rows
                    ],
                )
            conn.execute(
                "UPDATE photos SET faces_processed = 1, updated_at = ? WHERE id = ?",
                (now, photo_id),
            )

    def save_photo_faces_batch(
        self, items: List[Tuple[int, List[Dict[str, Any]]]]
    ) -> None:
        if not items:
            return
        now = utc_now_iso()
        with self.write_tx() as conn:
            photo_id_params = [(photo_id,) for photo_id, _ in items]
            conn.executemany("DELETE FROM faces WHERE photo_id = ?", photo_id_params)
            face_tuples = [
                (
                    photo_id,
                    f["bbox_x1"],
                    f["bbox_y1"],
                    f["bbox_x2"],
                    f["bbox_y2"],
                    f["det_score"],
                    f["embedding"],
                    f.get("embedding_model"),
                    f.get("embedding_fingerprint"),
                    f.get("preprocessing_version", "orig_v1"),
                    f.get("embedding_dim"),
                    f.get("eye_state", "unknown"),
                    f.get("eye_openness"),
                    f.get("face_sharpness"),
                )
                for photo_id, face_rows in items
                for f in face_rows
            ]
            if face_tuples:
                conn.executemany(
                    """
                    INSERT INTO faces (
                        photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        det_score, embedding, person_cluster_id, embedding_model,
                        embedding_fingerprint, preprocessing_version, embedding_dim,
                        eye_state, eye_openness, face_sharpness
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    face_tuples,
                )
            conn.executemany(
                "UPDATE photos SET faces_processed = 1, updated_at = ? WHERE id = ?",
                [(now, photo_id) for photo_id, _ in items],
            )

    def get_all_faces_for_clustering(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT f.id, f.photo_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
                   f.det_score, f.embedding, f.embedding_model,
                   f.embedding_fingerprint, f.preprocessing_version, f.embedding_dim,
                   p.file_path, p.width, p.height
            FROM faces f
            JOIN photos p ON p.id = f.photo_id
            WHERE p.ingest_status = 'indexed'
            ORDER BY f.id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_named_person_centroids(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, name, centroid_embedding
            FROM person_clusters
            WHERE is_user_named = 1 AND centroid_embedding IS NOT NULL
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def replace_person_clusters(
        self,
        clusters: List[Dict[str, Any]],
        face_assignments: List[Tuple[Optional[int], int]],
    ) -> Dict[int, int]:
        """Rebuilds person_clusters and updates faces.person_cluster_id.
        Returns mapping from temporary cluster index -> inserted DB person_cluster.id.
        """
        now = utc_now_iso()
        temp_to_db_id: Dict[int, int] = {}
        with self.write_tx() as conn:
            conn.execute("UPDATE faces SET person_cluster_id = NULL")
            conn.execute("DELETE FROM person_clusters")

            for cluster in clusters:
                cur = conn.execute(
                    """
                    INSERT INTO person_clusters (
                        name, is_user_named, avatar_path, representative_face_id,
                        centroid_embedding, face_count, photo_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cluster["name"],
                        1 if cluster.get("is_user_named") else 0,
                        cluster.get("avatar_path"),
                        cluster.get("representative_face_id"),
                        cluster.get("centroid_embedding"),
                        cluster["face_count"],
                        cluster["photo_count"],
                        now,
                        now,
                    ),
                )
                temp_to_db_id[cluster["temp_id"]] = int(cur.lastrowid)

            updates = [
                (temp_to_db_id[temp_id] if temp_id is not None else None, face_id)
                for temp_id, face_id in face_assignments
            ]
            if updates:
                conn.executemany(
                    "UPDATE faces SET person_cluster_id = ? WHERE id = ?", updates
                )

            # Update avatar_path cleanly with finalized DB id if generated per DB id
            for temp_id, db_id in temp_to_db_id.items():
                avatar_rel = clusters[temp_id].get("avatar_path")
                if avatar_rel:
                    conn.execute(
                        "UPDATE person_clusters SET avatar_path = ? WHERE id = ?",
                        (avatar_rel, db_id),
                    )
            conn.execute("DELETE FROM person_suggestion_dismissals")
            self.bump_membership_version(conn)
        return temp_to_db_id

    def rename_person(self, person_id: int, name: str) -> Optional[Dict[str, Any]]:
        from backend.services.people_ops import rename_person

        return rename_person(self, person_id, name)

    def list_people(self) -> Tuple[List[Dict[str, Any]], int]:
        conn = self.get_conn()
        rows = conn.execute(
            """
            SELECT id, name, is_user_named, avatar_path, face_count, photo_count
            FROM person_clusters
            ORDER BY photo_count DESC, face_count DESC, id ASC
            """
        ).fetchall()
        unassigned = conn.execute(
            "SELECT COUNT(*) AS cnt FROM faces WHERE person_cluster_id IS NULL"
        ).fetchone()["cnt"]
        return [dict(r) for r in rows], int(unassigned)

    # ------------------------------------------------------------------
    # Locations & Trips
    # ------------------------------------------------------------------
    def get_photos_with_gps(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, gps_lat, gps_lon, effective_at, taken_at
            FROM photos
            WHERE ingest_status = 'indexed' AND gps_lat IS NOT NULL AND gps_lon IS NOT NULL
            ORDER BY effective_at ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_named_trip_photo_sets(self) -> List[Tuple[str, set]]:
        conn = self.get_conn()
        trips = conn.execute(
            "SELECT id, name FROM trip_clusters WHERE is_user_named = 1"
        ).fetchall()
        result: List[Tuple[str, set]] = []
        for t in trips:
            pids = {
                int(r["id"])
                for r in conn.execute(
                    "SELECT id FROM photos WHERE trip_cluster_id = ?", (t["id"],)
                ).fetchall()
            }
            if pids:
                result.append((t["name"], pids))
        return result

    def replace_trip_clusters(
        self,
        trips: List[Dict[str, Any]],
        photo_assignments: List[Tuple[int, List[int]]],
    ) -> None:
        with self.write_tx() as conn:
            conn.execute("UPDATE photos SET trip_cluster_id = NULL")
            conn.execute("DELETE FROM trip_clusters")
            for idx, trip in enumerate(trips):
                cur = conn.execute(
                    """
                    INSERT INTO trip_clusters (
                        name, is_user_named, place_name, admin1, country_code,
                        center_lat, center_lon, start_at, end_at, photo_count, cover_photo_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trip["name"],
                        1 if trip.get("is_user_named") else 0,
                        trip.get("place_name"),
                        trip.get("admin1"),
                        trip.get("country_code"),
                        trip["center_lat"],
                        trip["center_lon"],
                        trip.get("start_at"),
                        trip.get("end_at"),
                        trip["photo_count"],
                        trip.get("cover_photo_id"),
                    ),
                )
                trip_id = int(cur.lastrowid)
                _, photo_ids = photo_assignments[idx]
                if photo_ids:
                    placeholders = ",".join("?" for _ in photo_ids)
                    conn.execute(
                        f"UPDATE photos SET trip_cluster_id = ? WHERE id IN ({placeholders})",
                        [trip_id, *photo_ids],
                    )

    def rename_trip(self, trip_id: int, name: str) -> Optional[Dict[str, Any]]:
        with self.write_tx() as conn:
            cur = conn.execute(
                "UPDATE trip_clusters SET name = ?, is_user_named = 1 WHERE id = ?",
                (name.strip(), trip_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM trip_clusters WHERE id = ?", (trip_id,)
            ).fetchone()
            return dict(row) if row is not None else None

    def list_trips(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, name, is_user_named, place_name, admin1, country_code,
                   center_lat, center_lon, start_at, end_at, photo_count, cover_photo_id
            FROM trip_clusters
            ORDER BY COALESCE(start_at, '') DESC, photo_count DESC, id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Scenes & CLIP
    # ------------------------------------------------------------------
    def get_pending_clip_photos(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, file_path, sha256, thumbnail_path
            FROM photos
            WHERE ingest_status = 'indexed' AND (clip_processed = 0 OR clip_embedding IS NULL)
            ORDER BY id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def save_clip_embeddings(self, items: List[Tuple[int, bytes]]) -> None:
        now = utc_now_iso()
        with self.write_tx() as conn:
            conn.executemany(
                """
                UPDATE photos
                SET clip_embedding = ?, clip_processed = 1, updated_at = ?
                WHERE id = ?
                """,
                [(blob, now, pid) for pid, blob in items],
            )

    def get_all_clip_embeddings(self) -> List[Dict[str, Any]]:
        rows = self.get_conn().execute(
            """
            SELECT id, clip_embedding, effective_at
            FROM photos
            WHERE ingest_status = 'indexed' AND clip_embedding IS NOT NULL
            ORDER BY id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_clip_embedding_signature(self) -> Tuple[int, str]:
        """Stream indexed CLIP embeddings into a SHA-256 digest without buffering the full matrix."""
        hasher = hashlib.sha256()
        count = 0
        cursor = self.get_conn().execute(
            """
            SELECT id, sha256, clip_embedding
            FROM photos
            WHERE ingest_status = 'indexed' AND clip_embedding IS NOT NULL
            ORDER BY id ASC
            """
        )
        while batch := cursor.fetchmany(512):
            for row in batch:
                blob = bytes(row["clip_embedding"])
                sha = str(row["sha256"] or "").encode("utf-8")
                hasher.update(
                    f"{int(row['id'])}:{len(sha)}:{len(blob)}:".encode("ascii")
                )
                hasher.update(sha)
                hasher.update(blob)
                count += 1
        return count, hasher.hexdigest()

    def get_scene_snapshot(self) -> Optional[Dict[str, Any]]:
        """Return the saved scene clustering snapshot if persisted tables still match its counts."""
        conn = self.get_conn()
        row = conn.execute(
            "SELECT signature, themes_count, categorized FROM scene_snapshot LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        stored_themes = int(row["themes_count"])
        stored_categorized = int(row["categorized"])
        actual_themes = int(conn.execute("SELECT COUNT(*) FROM scene_clusters").fetchone()[0])
        actual_categorized = int(
            conn.execute(
                "SELECT COUNT(*) FROM photos WHERE ingest_status = 'indexed' AND scene_category IS NOT NULL"
            ).fetchone()[0]
        )
        if actual_themes != stored_themes or actual_categorized != stored_categorized:
            return None
        if stored_categorized > 0:
            has_cat = conn.execute("SELECT 1 FROM photo_categories LIMIT 1").fetchone()
            if has_cat is None:
                return None
        return {
            "signature": str(row["signature"]),
            "themes_count": stored_themes,
            "categorized": stored_categorized,
        }

    def replace_scene_assignments(
        self,
        theme_clusters: List[Dict[str, Any]],
        theme_photo_assignments: List[Tuple[int, List[int]]],
        photo_primary_category: List[Tuple[Optional[str], Optional[float], int]],
        photo_category_rows: List[Tuple[int, str, float]],
        *,
        snapshot: Optional[Tuple[str, int, int]] = None,
    ) -> None:
        with self.write_tx() as conn:
            conn.execute(
                "UPDATE photos SET scene_cluster_id = NULL, scene_category = NULL, scene_category_score = NULL"
            )
            conn.execute("DELETE FROM scene_clusters")
            conn.execute("DELETE FROM photo_categories")
            conn.execute("DELETE FROM scene_snapshot")

            for idx, cluster in enumerate(theme_clusters):
                cur = conn.execute(
                    """
                    INSERT INTO scene_clusters (label, source, photo_count, cover_photo_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        cluster["label"],
                        cluster.get("source", "hdbscan"),
                        cluster["photo_count"],
                        cluster.get("cover_photo_id"),
                    ),
                )
                cluster_id = int(cur.lastrowid)
                _, pids = theme_photo_assignments[idx]
                if pids:
                    placeholders = ",".join("?" for _ in pids)
                    conn.execute(
                        f"UPDATE photos SET scene_cluster_id = ? WHERE id IN ({placeholders})",
                        [cluster_id, *pids],
                    )

            if photo_primary_category:
                conn.executemany(
                    "UPDATE photos SET scene_category = ?, scene_category_score = ? WHERE id = ?",
                    photo_primary_category,
                )

            if photo_category_rows:
                conn.executemany(
                    "INSERT INTO photo_categories (photo_id, category_name, score) VALUES (?, ?, ?)",
                    photo_category_rows,
                )

            if snapshot is not None:
                sig, themes_count, categorized = snapshot
                conn.execute(
                    "INSERT INTO scene_snapshot (signature, themes_count, categorized) VALUES (?, ?, ?)",
                    (str(sig), int(themes_count), int(categorized)),
                )

    def list_categories(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        conn = self.get_conn()
        zero_shot_rows = conn.execute(
            """
            SELECT pc.category_name AS name,
                   COUNT(*) AS photo_count,
                   (
                       SELECT p2.id
                       FROM photo_categories pc2
                       JOIN photos p2 ON p2.id = pc2.photo_id
                       WHERE pc2.category_name = pc.category_name AND p2.ingest_status = 'indexed'
                       ORDER BY pc2.score DESC, p2.effective_at DESC
                       LIMIT 1
                   ) AS cover_photo_id
            FROM photo_categories pc
            JOIN photos p ON p.id = pc.photo_id
            WHERE p.ingest_status = 'indexed'
            GROUP BY pc.category_name
            ORDER BY photo_count DESC, pc.category_name ASC
            """
        ).fetchall()

        theme_rows = conn.execute(
            """
            SELECT id, label, source, photo_count, cover_photo_id
            FROM scene_clusters
            ORDER BY photo_count DESC, id ASC
            """
        ).fetchall()
        return [dict(r) for r in zero_shot_rows], [dict(r) for r in theme_rows]

    # ------------------------------------------------------------------
    # Querying Photos, Detail, Media Lookup, Stats
    # ------------------------------------------------------------------
    def query_photos(self, *args: Any, **kwargs: Any) -> Tuple[List[Dict[str, Any]], int]:
        rows, total, _ = self.query_photo_page(*args, **kwargs)
        return rows, total

    def query_photo_page(
        self,
        offset: int = 0,
        limit: int = 100,
        folder_id: Optional[int] = None,
        person_id: Optional[int] = None,
        trip_id: Optional[int] = None,
        category: Optional[str] = None,
        scene_cluster_id: Optional[int] = None,
        search: Optional[str] = None,
        sort: str = "date_desc",
        grouped: bool = False,
        stacks_only: bool = False,
        stack_id: Optional[str] = None,
        date_from: str | None = None,
        date_to: str | None = None,
        library: LibraryFilters | None = None,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        where_clauses, params = photo_predicates(
            person_id=person_id, trip_id=trip_id, category=category, scene_cluster_id=scene_cluster_id,
            folder_id=folder_id, date_from=date_from, date_to=date_to, library=library,
        )
        if search and search.strip():
            clean_search = search.strip()
            if "%" not in clean_search and "_" not in clean_search:
                fts_expr = fts_match_expr(("file_name", "scene_category"), clean_search)
                if fts_expr is not None:
                    where_clauses.append(
                        "p.id IN (SELECT rowid FROM photos_fts WHERE photos_fts MATCH ?)"
                    )
                    params.append(fts_expr)
            like = f"%{clean_search}%"
            where_clauses.append(
                "(p.file_name LIKE ? OR COALESCE(p.scene_category, '') LIKE ?)"
            )
            params.extend([like, like])

        if stack_id:
            where_clauses.append("m.stack_id = ?")
            params.append(stack_id)
        where_sql = " AND ".join(where_clauses)
        order_sql = (
            "p.effective_at ASC, p.id ASC"
            if sort == "date_asc"
            else "p.effective_at DESC, p.id DESC"
        )

        conn = self.get_conn()
        columns = """p.id, p.folder_id, p.file_name, p.width, p.height, p.taken_at,
                     p.effective_at, p.gps_lat, p.gps_lon, p.trip_cluster_id,
                     p.scene_cluster_id, p.scene_category, p.favorite"""
        if not (grouped or stack_id or stacks_only):
            rows = conn.execute(f"""
                SELECT {columns} FROM photos p WHERE {where_sql}
                ORDER BY {order_sql} LIMIT ? OFFSET ?
            """, [*params, limit, offset]).fetchall()
            if not rows and offset == 0 and limit > 0:
                return [], 0, 0
            total = conn.execute(f"SELECT COUNT(*) FROM photos p WHERE {where_sql}", params).fetchone()[0]
            return [dict(r) for r in rows], total, 0

        # Fast indexed path using materialized stack_members.(is_cover, stack_size)
        # when browsing default unfiltered grouped or stacks_only views.
        if not stack_id and not _has_photo_filters(
            folder_id=folder_id,
            person_id=person_id,
            trip_id=trip_id,
            category=category,
            scene_cluster_id=scene_cluster_id,
            search=search,
            date_from=date_from,
            date_to=date_to,
            library=library,
        ):
            self._ensure_stack_covers_fresh(conn)
            if stacks_only:
                rows = conn.execute(
                    f"""
                    SELECT {columns},
                           m.stack_id,
                           m.stack_size,
                           0 AS expanded,
                           m.kind AS stack_kind,
                           m.reason AS stack_reason
                    FROM stack_members m
                    JOIN photos p ON p.id = m.photo_id AND m.digest = p.sha256
                    LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                    WHERE p.ingest_status = 'indexed'
                      AND m.is_cover = 1
                      AND m.stack_size > 1
                      AND COALESCE(s.expanded, 0) = 0
                    ORDER BY {order_sql}
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
                if not rows and offset == 0 and limit > 0:
                    return [], 0, 0
                stack_count = int(
                    conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM stack_members m
                        LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                        WHERE m.is_cover = 1
                          AND m.stack_size > 1
                          AND COALESCE(s.expanded, 0) = 0
                        """
                    ).fetchone()[0]
                )
                return [dict(r) for r in rows], stack_count, stack_count

            rows = conn.execute(
                f"""
                SELECT {columns},
                       CASE WHEN m.digest = p.sha256 THEN m.stack_id ELSE NULL END AS stack_id,
                       CASE WHEN m.digest = p.sha256 THEN m.stack_size ELSE 1 END AS stack_size,
                       CASE WHEN m.digest = p.sha256 THEN COALESCE(s.expanded, 0) ELSE 0 END AS expanded,
                       CASE WHEN m.digest = p.sha256 THEN m.kind ELSE NULL END AS stack_kind,
                       CASE WHEN m.digest = p.sha256 THEN m.reason ELSE NULL END AS stack_reason
                FROM photos p
                LEFT JOIN stack_members m ON m.photo_id = p.id
                LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                WHERE p.ingest_status = 'indexed'
                  AND (
                      m.photo_id IS NULL
                      OR m.digest != p.sha256
                      OR m.is_cover = 1
                      OR COALESCE(s.expanded, 0) = 1
                  )
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            if not rows and offset == 0 and limit > 0:
                return [], 0, 0
            total_indexed = int(
                conn.execute("SELECT COUNT(*) FROM photos WHERE ingest_status = 'indexed'").fetchone()[0]
            )
            stack_count, hidden_count = conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(m.stack_size - 1), 0)
                FROM stack_members m
                LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                WHERE m.is_cover = 1
                  AND m.stack_size > 1
                  AND COALESCE(s.expanded, 0) = 0
                """
            ).fetchone()
            return (
                [dict(r) for r in rows],
                max(0, total_indexed - int(hidden_count)),
                int(stack_count),
            )

        # Rank only matching stacked members; unstacked photos bypass window sorting.
        # A saved cover outside the current filter must never hide a hit.
        stacked = f"""
            SELECT p.id, p.effective_at, m.stack_id, COALESCE(s.expanded,0) AS expanded,
                   COUNT(*) OVER w AS stack_size, FIRST_VALUE(p.id) OVER w AS winner
                   {", (p.id IS s.cover) AS chosen, m.score" if stack_id else ""}
            FROM stack_members m
            JOIN photos p ON p.id=m.photo_id AND m.digest=p.sha256
            LEFT JOIN stack_preferences s ON s.stack_id=m.stack_id
            WHERE {where_sql}
            WINDOW w AS (
                PARTITION BY m.stack_id
                ORDER BY (p.id IS s.cover) DESC, m.score DESC, p.id
                ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
            )
        """
        if stack_id:
            visible_sql = stacked
            order_sql = "p.chosen DESC, p.score DESC, p.id"
            count_stacks = "0"
            query_params = [*params, limit, offset]
            count_params = params
        elif stacks_only:
            visible_sql = f"SELECT * FROM ({stacked}) WHERE stack_size>1 AND winner=id AND expanded=0"
            count_stacks = "COUNT(*) OVER ()"
            query_params = [*params, limit, offset]
            count_params = params
        else:
            visible_sql = f"""
                SELECT id, effective_at, stack_id, expanded, stack_size, winner
                FROM ({stacked}) WHERE winner=id OR expanded=1
                UNION ALL
                SELECT p.id, p.effective_at, NULL AS stack_id, 0 AS expanded, 1 AS stack_size, p.id AS winner
                FROM photos p
                WHERE {where_sql}
                  AND NOT EXISTS (SELECT 1 FROM stack_members m WHERE m.photo_id=p.id AND m.digest=p.sha256)
            """
            count_stacks = "SUM(stack_size>1 AND expanded=0) OVER ()"
            query_params = [*params, *params, limit, offset]
            count_params = [*params, *params]

        rows = conn.execute(f"""
            WITH visible AS ({visible_sql}), page AS (
                SELECT p.*, COUNT(*) OVER () AS page_total, {count_stacks} AS stack_count
                FROM visible p
                ORDER BY {order_sql} LIMIT ? OFFSET ?
            )
            SELECT {columns}, page.stack_id, page.stack_size, page.expanded,
                   m.kind AS stack_kind, m.reason AS stack_reason, page.page_total, page.stack_count
            FROM page JOIN photos p ON p.id=page.id
            LEFT JOIN stack_members m ON m.photo_id=page.id AND m.stack_id=page.stack_id
            ORDER BY {order_sql.replace("p.", "page.")}
        """, query_params).fetchall()
        if rows:
            items = [dict(r) for r in rows]
            for item in items:
                del item["page_total"], item["stack_count"]
            return items, rows[0]["page_total"], rows[0]["stack_count"]
        if offset == 0 and limit > 0:
            return [], 0, 0
        # Out-of-range pages have no row carrying the window totals.
        total, count = conn.execute(f"""
            SELECT COUNT(*), COALESCE(SUM(stack_size>1 AND expanded=0), 0)
            FROM ({visible_sql})
        """, count_params).fetchone()
        return [], total, 0 if stack_id else count

    def get_photo_detail(self, photo_id: int) -> Optional[Dict[str, Any]]:
        conn = self.get_conn()
        row = conn.execute(
            """
            SELECT p.*, fld.path AS folder_path,
                   tc.name AS trip_name,
                   sc.label AS scene_theme_label
            FROM photos p
            JOIN folders fld ON fld.id = p.folder_id
            LEFT JOIN trip_clusters tc ON tc.id = p.trip_cluster_id
            LEFT JOIN scene_clusters sc ON sc.id = p.scene_cluster_id
            WHERE p.id = ?
            """,
            (photo_id,),
        ).fetchone()
        if row is None:
            return None

        photo = dict(row)
        photo["exif"] = json.loads(photo["exif_json"]) if photo.get("exif_json") else {}

        faces = conn.execute(
            """
            SELECT f.id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2, f.det_score,
                   f.person_cluster_id, pc.name AS person_name
            FROM faces f
            LEFT JOIN person_clusters pc ON pc.id = f.person_cluster_id
            WHERE f.photo_id = ?
            ORDER BY f.det_score DESC
            """,
            (photo_id,),
        ).fetchall()
        photo["faces"] = [dict(r) for r in faces]

        cats = conn.execute(
            """
            SELECT category_name, score
            FROM photo_categories
            WHERE photo_id = ?
            ORDER BY score DESC
            """,
            (photo_id,),
        ).fetchall()
        photo["categories"] = [dict(r) for r in cats]
        return photo

    def get_photo_media_paths(self, photo_id: int) -> Optional[Dict[str, Any]]:
        row = self.get_conn().execute(
            """SELECT p.id, p.sha256, p.file_path, p.thumbnail_path, f.path AS folder_path
               FROM photos p JOIN folders f ON f.id = p.folder_id
               WHERE p.id = ? AND p.ingest_status = 'indexed'""", (photo_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_person_avatar_path(self, person_id: int) -> Optional[str]:
        row = self.get_conn().execute(
            "SELECT avatar_path FROM person_clusters WHERE id = ?", (person_id,)
        ).fetchone()
        return row["avatar_path"] if row is not None else None

    def get_stats(self) -> Dict[str, int]:
        conn = self.get_conn()
        return {
            "total_photos": int(
                conn.execute("SELECT COUNT(*) FROM photos WHERE ingest_status = 'indexed'").fetchone()[0]
            ),
            "total_folders": int(conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0]),
            "total_people": int(conn.execute("SELECT COUNT(*) FROM person_clusters").fetchone()[0]),
            "total_trips": int(conn.execute("SELECT COUNT(*) FROM trip_clusters").fetchone()[0]),
            "total_categories": int(
                conn.execute("SELECT COUNT(DISTINCT category_name) FROM photo_categories").fetchone()[0]
            ),
            "total_themes": int(conn.execute("SELECT COUNT(*) FROM scene_clusters").fetchone()[0]),
        }
