"""Shared SQL predicates for gallery browsing, text search and image similarity."""
from __future__ import annotations

from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field


def _normalize_fts_text(text: str) -> str:
    return text.replace("ß", "ss").replace("ẞ", "ss")


def _quote_fts_phrase(text: str) -> str:
    return '"' + _normalize_fts_text(text).replace('"', '""') + '"'


def fts_match_expr(
    columns: Sequence[str],
    query: str,
    *,
    split_tokens: bool = False,
) -> str | None:
    """Build a safe FTS5 trigram MATCH expression, or None when below 3 characters."""
    clean = _normalize_fts_text(query.strip())
    if not clean:
        return None
    col_spec = columns[0] if len(columns) == 1 else "{" + " ".join(columns) + "}"
    if split_tokens:
        tokens = [tok for tok in clean.split() if len(tok) >= 3]
        if not tokens:
            return None
        return " AND ".join(f"{col_spec} : {_quote_fts_phrase(tok)}" for tok in tokens)
    if len(clean) < 3:
        return None
    return f"{col_spec} : {_quote_fts_phrase(clean)}"


class LibraryFilters(BaseModel):
    album_id: int | None = Field(None, ge=1, le=2**63 - 1)
    favorite: bool = False
    unfiled: bool = False
    orientation: Literal["portrait", "landscape", "square"] | None = None
    has_gps: bool | None = None
    has_faces: bool | None = None
    filename: str | None = Field(None, max_length=512)
    camera: str | None = Field(None, max_length=128)


def photo_predicates(
    *,
    person_id: int | None = None,
    trip_id: int | None = None,
    category: str | None = None,
    scene_cluster_id: int | None = None,
    folder_id: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    library: LibraryFilters | None = None,
) -> tuple[list[str], list[Any]]:
    where = ["p.ingest_status = 'indexed'"]
    params: list[Any] = []
    if person_id is not None:
        where.append("EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id AND f.person_cluster_id=?)")
        params.append(person_id)
    for column, value in (("trip_cluster_id", trip_id), ("scene_cluster_id", scene_cluster_id),
                          ("folder_id", folder_id)):
        if value is not None:
            where.append(f"p.{column}=?")
            params.append(value)
    if category and category.strip():
        where.append("(p.scene_category=? OR EXISTS (SELECT 1 FROM photo_categories pc "
                     "WHERE pc.photo_id=p.id AND pc.category_name=?))")
        params.extend([category.strip(), category.strip()])
    if date_from and date_from.strip():
        where.append("p.effective_at >= ?")
        params.append(date_from.strip())
    if date_to and date_to.strip():
        end = date_to.strip()
        where.append("p.effective_at <= ?")
        params.append(end + "T23:59:59.999999" if len(end) == 10 else end)
    if library is not None:
        if library.album_id is not None:
            where.append("p.id IN (SELECT photo_id FROM album_photos WHERE album_id=?)")
            params.append(library.album_id)
        if library.unfiled:
            where.append("NOT EXISTS (SELECT 1 FROM album_photos WHERE photo_id=p.id)")
        if library.favorite:
            where.append("p.favorite=1")
        if library.orientation:
            sign = {"portrait": "<", "landscape": ">", "square": "="}[library.orientation]
            where.append(f"p.width>0 AND p.height>0 AND p.width {sign} p.height")
        if library.has_gps is not None:
            where.append(("" if library.has_gps else "NOT ") +
                         "(p.gps_lat IS NOT NULL AND p.gps_lon IS NOT NULL)")
        if library.has_faces is not None:
            where.append(("" if library.has_faces else "NOT ") +
                         "EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id)")
        if library.filename and library.filename.strip():
            raw_fn = library.filename.strip()
            fts_expr = fts_match_expr(("file_name",), raw_fn)
            if fts_expr is not None:
                where.append("p.id IN (SELECT rowid FROM photos_fts WHERE photos_fts MATCH ?)")
                params.append(fts_expr)
            # Treat percent and underscore literally, even for camera names like IMG_1001.
            where.append("instr(casefold(p.file_name), ?) > 0")
            params.append(raw_fn.casefold())
        if library.camera and library.camera.strip():
            raw_cam = library.camera.strip()
            fts_expr = fts_match_expr(
                ("camera_make", "camera_model", "lens_model"), raw_cam, split_tokens=True
            )
            if fts_expr is not None:
                where.append("p.id IN (SELECT rowid FROM photos_fts WHERE photos_fts MATCH ?)")
                params.append(fts_expr)
            where.append(
                "instr(casefold(COALESCE(p.camera_make, '') || ' ' || COALESCE(p.camera_model, '') "
                "|| ' ' || COALESCE(p.lens_model, '')), ?) > 0"
            )
            params.append(raw_cam.casefold())
    return where, params
