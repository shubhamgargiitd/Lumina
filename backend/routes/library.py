"""Photo organization lives in the catalog. No operation here writes media files."""
from __future__ import annotations

import sqlite3
import unicodedata
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

router = APIRouter(prefix="/api")
PhotoId = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
AlbumId = Annotated[int, Path(gt=0, le=2**63 - 1)]
MAX_SELECTION = 5000


class AlbumName(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str

    @field_validator("name")
    @classmethod
    def normalize(cls, value: str) -> str:
        name = unicodedata.normalize("NFC", value.strip())
        if not 1 <= len(name) <= 80 or any(unicodedata.category(c) == "Cc" for c in name):
            raise ValueError("Use 1 to 80 characters on one line.")
        return name


class CreateAlbum(AlbumName):
    photo_ids: list[PhotoId] = Field(default_factory=list, max_length=MAX_SELECTION)


class MembershipChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    photo_ids: list[PhotoId] = Field(min_length=1, max_length=MAX_SELECTION)
    present: StrictBool


def _require_album(conn: sqlite3.Connection, album_id: int) -> None:
    if not conn.execute("SELECT 1 FROM albums WHERE id=?", (album_id,)).fetchone():
        raise HTTPException(404, "Album no longer exists.")


def _change_membership(
    conn: sqlite3.Connection, photo_ids: list[int], present: bool, album_id: int | None = None
) -> list[int]:
    """Validate and apply in one write transaction. Undo touches only the changed IDs."""
    unique = list(dict.fromkeys(photo_ids))
    changed = []
    for start in range(0, len(unique), 500):
        ids = unique[start:start + 500]
        placeholders = ",".join("?" for _ in ids)
        if album_id is None:
            member = "favorite"
            args = ids
        else:
            member = "EXISTS(SELECT 1 FROM album_photos WHERE album_id=? AND photo_id=p.id)"
            args = [album_id, *ids]
        states = dict(conn.execute(
            f"SELECT p.id, {member} FROM photos p WHERE p.ingest_status='indexed' "
            f"AND p.id IN ({placeholders})", args,
        ))
        if len(states) != len(ids):
            raise HTTPException(409, "Some photos are no longer available. Refresh and select them again.")
        changed.extend(pid for pid in ids if bool(states[pid]) != present)

    if album_id is None:
        conn.executemany("UPDATE photos SET favorite=? WHERE id=?", ((present, i) for i in changed))
    else:
        sql = ("INSERT INTO album_photos(album_id, photo_id) VALUES (?, ?)" if present else
               "DELETE FROM album_photos WHERE album_id=? AND photo_id=?")
        conn.executemany(sql, ((album_id, i) for i in changed))
    return changed


@router.get("/library")
def library(request: Request):
    conn = request.app.state.db.get_conn()
    albums = conn.execute("""
        SELECT a.id, a.name, COUNT(p.id) AS photo_count, MAX(p.id) AS cover_photo_id
        FROM albums a LEFT JOIN album_photos m ON a.id=m.album_id
        LEFT JOIN photos p ON p.id=m.photo_id AND p.ingest_status='indexed'
        GROUP BY a.id ORDER BY a.name_key, a.id
    """)
    favorites = conn.execute(
        "SELECT COUNT(*) FROM photos WHERE favorite=1 AND ingest_status='indexed'"
    ).fetchone()[0]
    return {"albums": [dict(a) for a in albums], "favorite_count": favorites}


def _check_name(conn: sqlite3.Connection, name: str, current_id: int = 0) -> str:
    key = name.casefold()
    if conn.execute("SELECT 1 FROM albums WHERE name_key=? AND id<>?", (key, current_id)).fetchone():
        raise HTTPException(409, "You already have an album with that name.")
    return key


@router.post("/albums", status_code=201)
def create_album(request: Request, payload: CreateAlbum):
    with request.app.state.db.write_tx() as conn:
        key = _check_name(conn, payload.name)
        album_id = conn.execute(
            "INSERT INTO albums(name, name_key) VALUES (?, ?)", (payload.name, key)
        ).lastrowid
        changed = _change_membership(conn, payload.photo_ids, True, album_id)
    return {"album_id": album_id, "changed_ids": changed}


@router.patch("/albums/{album_id}")
def rename_album(request: Request, album_id: AlbumId, payload: AlbumName):
    with request.app.state.db.write_tx() as conn:
        _require_album(conn, album_id)
        key = _check_name(conn, payload.name, album_id)
        conn.execute("UPDATE albums SET name=?, name_key=? WHERE id=?", (payload.name, key, album_id))
    return {"album_id": album_id}


@router.delete("/albums/{album_id}")
def delete_album(request: Request, album_id: AlbumId):
    with request.app.state.db.write_tx() as conn:
        _require_album(conn, album_id)
        conn.execute("DELETE FROM albums WHERE id=?", (album_id,))
    return {"album_id": album_id}


@router.put("/albums/{album_id}/photos")
def change_album(request: Request, album_id: AlbumId, payload: MembershipChange):
    with request.app.state.db.write_tx() as conn:
        _require_album(conn, album_id)
        changed = _change_membership(conn, payload.photo_ids, payload.present, album_id)
    return {"changed_ids": changed}


@router.put("/favorites")
def change_favorites(request: Request, payload: MembershipChange):
    with request.app.state.db.write_tx() as conn:
        changed = _change_membership(conn, payload.photo_ids, payload.present)
    return {"changed_ids": changed}
