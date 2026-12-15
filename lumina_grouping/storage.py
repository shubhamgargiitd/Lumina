"""Dedicated SQLite output. Replace predictions in one transaction, retain the override log."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, fields
from pathlib import Path

from .catalog import Photo
from .cluster import Group, Override
from .rules import NEAR, STACK, Evidence

APP_ID = 0x4C554D47  # LUMG
VERSION = 2
SCHEMA = f"""
BEGIN IMMEDIATE;
PRAGMA application_id={APP_ID};
PRAGMA user_version={VERSION};
CREATE TABLE run(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE photos(
    id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL,
    captured TEXT, trip TEXT, error TEXT
);
CREATE TABLE groups(
    group_id TEXT PRIMARY KEY,
    group_type TEXT NOT NULL CHECK(group_type IN ('exact','near_duplicate','similar_stack')),
    member_ids TEXT NOT NULL CHECK(json_array_length(member_ids)>=2),
    status TEXT NOT NULL CHECK(status IN ('auto_grouped','needs_review')),
    confidence REAL, origin TEXT NOT NULL CHECK(origin IN ('algorithm','user'))
);
CREATE VIEW group_members AS
    SELECT g.group_id, m.value AS photo_id FROM groups g, json_each(g.member_ids) m;
CREATE TABLE pair_evidence(
    left_id TEXT REFERENCES photos(id), right_id TEXT REFERENCES photos(id),
    sha256_match INTEGER NOT NULL, dino_cosine REAL, siglip_cosine REAL, phash_distance INTEGER,
    time_delta_sec REAL, same_day INTEGER, trip_conflict INTEGER NOT NULL,
    tentative_count INTEGER NOT NULL, inlier_match_count INTEGER NOT NULL,
    coverage REAL, median_error REAL, detail_cosine REAL, changed_fraction REAL, grid_drift REAL,
    predicted_type TEXT, decision TEXT NOT NULL, match_type TEXT, confidence REAL NOT NULL,
    reason TEXT NOT NULL,
    pixel_mae REAL, colour_delta REAL, colour_residual REAL, jpeg_residual REAL,
    PRIMARY KEY(left_id, right_id), CHECK(left_id < right_id)
);
CREATE VIEW group_evidence AS
    SELECT g.group_id, g.group_type, g.status, g.origin,
           CASE WHEN g.origin='user' THEN 'manual merge'
                WHEN g.status='needs_review' AND e.decision='auto_grouped'
                THEN 'missing or conflicting evidence elsewhere in the group'
                ELSE e.reason END AS resolution, e.*
    FROM groups g, json_each(g.member_ids) a, json_each(g.member_ids) b
    JOIN pair_evidence e ON e.left_id=a.value AND e.right_id=b.value;
CREATE TABLE user_overrides(
    sequence INTEGER PRIMARY KEY,
    action TEXT NOT NULL CHECK(action IN ('split_pair','merge_groups')),
    member_ids TEXT NOT NULL CHECK(json_array_length(member_ids)>=2),
    group_type TEXT,
    CHECK((action='split_pair' AND json_array_length(member_ids)=2 AND group_type IS NULL)
       OR (action='merge_groups' AND group_type IS NOT NULL
           AND group_type IN ('near_duplicate','similar_stack')))
);
COMMIT;
"""


def validate_output(path: Path, root: Path | None = None, *, existing: bool = False) -> None:
    if path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError("Choose a dedicated .db, .sqlite or .sqlite3 file")
    target = path.resolve()
    if root is not None and target.is_relative_to(root.resolve()):
        raise ValueError("The database must be outside the photo tree")
    for suffix in ("", "-wal", "-shm", "-journal"):
        file = Path(str(path) + suffix)
        if file.is_symlink() or (file.exists() and (not file.is_file() or file.stat().st_nlink != 1)):
            raise ValueError(f"Unsafe output file: {file}")
        if suffix and not path.exists() and file.exists():
            raise ValueError(f"Unrelated SQLite sidecar: {file}")
    if path.exists():
        with path.open("rb") as f:
            header = f.read(72)
        if not header.startswith(b"SQLite format 3\0") or int.from_bytes(header[68:72], "big") != APP_ID:
            raise ValueError(f"Refusing to overwrite a non-grouping database: {path}")
    elif existing:
        raise FileNotFoundError(path)


@contextmanager
def database(path: Path, root: Path | None = None) -> Iterator[sqlite3.Connection]:
    validate_output(path, root, existing=root is None)
    fresh = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        if fresh:
            conn.executescript(SCHEMA)
        if conn.execute("PRAGMA application_id").fetchone()[0] != APP_ID or conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0] not in (1, VERSION):
            raise ValueError("Unknown grouping schema")
        conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = conn.execute("SELECT value FROM run WHERE key='library'").fetchone()
            if root and saved and Path(saved[0]) != root.resolve():
                raise ValueError("Database belongs to another library")
            if conn.execute("PRAGMA user_version").fetchone()[0] == 1:
                # Preserve existing predictions and all overrides until the new
                # analysis has completed. Prior runs have no pixel measurements.
                for name in ("pixel_mae", "colour_delta", "colour_residual", "jpeg_residual"):
                    conn.execute(f"ALTER TABLE pair_evidence ADD COLUMN {name} REAL")
                conn.execute(f"PRAGMA user_version={VERSION}")
            yield conn
    finally:
        conn.close()


def overrides(conn: sqlite3.Connection) -> list[Override]:
    rows = conn.execute("SELECT action, member_ids, group_type FROM user_overrides ORDER BY sequence")
    return [Override(action, tuple(json.loads(members)), kind) for action, members, kind in rows]


def record(path: Path, action: str, targets: list[str], kind: str | None = None) -> None:
    """Expand current group IDs now so future regrouping cannot change what was requested."""
    with database(path) as conn:
        ids = []
        for token in targets:
            photo = conn.execute("SELECT id FROM photos WHERE id=? OR path=?", (token, token)).fetchall()
            group = conn.execute("SELECT member_ids FROM groups WHERE group_id=?", (token,)).fetchone()
            if len(photo) + bool(group) != 1:
                raise ValueError(f"Unknown or ambiguous target: {token}")
            if group:
                if action != "merge_groups":
                    raise ValueError("split_pair expects two individual photo IDs or paths")
                ids.extend(json.loads(group[0]))
            else:
                ids.append(photo[0][0])
        if action == "merge_groups":
            ids = sorted(set(ids))
            if kind not in (NEAR, STACK) or len(ids) < 2 or len(targets) < 2:
                raise ValueError("Choose at least two photos or groups and a non-binary type")
        elif action != "split_pair" or kind is not None or len(ids) != 2 or ids[0] == ids[1]:
            raise ValueError("Expected two distinct photos for split_pair")
        conn.execute(
            "INSERT INTO user_overrides(action,member_ids,group_type) VALUES(?,?,?)",
            (action, json.dumps(ids), kind),
        )


def publish(
    conn: sqlite3.Connection,
    photos: list[Photo],
    groups: list[Group],
    evidence: Iterable[Evidence],
    metadata: dict[str, str],
) -> None:
    for table in ("run", "pair_evidence", "groups", "photos"):
        conn.execute(f"DELETE FROM {table}")
    conn.executemany("INSERT INTO run VALUES(?,?)", sorted(metadata.items()))
    conn.executemany(
        "INSERT INTO photos VALUES(?,?,?,?,?,?)",
        (
            (p.id, p.path, p.sha256, p.captured.isoformat() if p.captured else None, p.trip, p.error)
            for p in photos
        ),
    )
    conn.executemany(
        "INSERT INTO groups VALUES(?,?,?,?,?,?)",
        (
            (g.group_id, g.group_type, json.dumps(g.member_ids), g.status, g.confidence, g.origin)
            for g in groups
        ),
    )
    names = [f.name for f in fields(Evidence)]
    columns = ",".join(names)
    params = ",".join(":" + name for name in names)
    conn.executemany(
        f"INSERT INTO pair_evidence({columns}) VALUES({params})", (asdict(e) for e in evidence)
    )
