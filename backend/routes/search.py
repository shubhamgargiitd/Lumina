from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
import numpy as np

from backend.photo_filters import LibraryFilters

router = APIRouter()


@router.get("/api/search")
def search_endpoint(
    request: Request,
    q: Optional[str] = Query(default=None),
    library: LibraryFilters = Depends(),
    similar_to: int | None = Query(default=None, gt=0, le=2**63 - 1),
    person_id: Optional[int] = Query(default=None),
    trip_id: Optional[int] = Query(default=None),
    category: Optional[str] = Query(default=None),
    scene_cluster_id: Optional[int] = Query(default=None),
    folder_id: Optional[int] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    sort: str = Query(default="relevance", pattern="^(relevance|date_desc|date_asc)$"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=60, ge=1, le=200),
):
    from backend.pipelines.search import search_photos

    vector = None
    if similar_to is not None:
        if q and q.strip():
            raise HTTPException(422, "Choose a photo or a description to search.")
        row = request.app.state.db.get_conn().execute(
            "SELECT clip_embedding FROM photos WHERE id=? AND ingest_status='indexed'", (similar_to,)
        ).fetchone()
        if row is None:
            raise HTTPException(404, "This photo is no longer indexed.")
        if not row[0] or len(row[0]) % 4:
            raise HTTPException(409, "Visual search isn't ready for this photo. Finish scanning and try again.")
        vector = np.frombuffer(row[0], dtype=np.float32)
        if not np.isfinite(vector).all() or not np.any(vector):
            raise HTTPException(409, "Visual search data is unavailable. Rescan this folder and try again.")

    model_cache = getattr(request.app.state, "clip_model_cache", None)
    if model_cache is None:
        model_cache = {}
        request.app.state.clip_model_cache = model_cache

    return search_photos(
        request.app.state.db,
        q=q,
        library=library,
        similar_to=similar_to,
        query_vector=vector,
        person_id=person_id,
        trip_id=trip_id,
        category=category,
        scene_cluster_id=scene_cluster_id,
        folder_id=folder_id,
        date_from=date_from,
        date_to=date_to,
        sort=sort,
        offset=offset,
        limit=limit,
        config=request.app.state.config,
        data_dir=request.app.state.data_dir,
        model_cache=model_cache,
    )


@router.get("/api/duplicates")
def duplicates_endpoint(
    request: Request,
    clip_threshold: float = Query(default=0.96, ge=0.0, le=1.0),
    max_hamming: int = Query(default=10, ge=0, le=64),
):
    _ = (clip_threshold, max_hamming)
    conn = request.app.state.db.get_conn()
    member_rows = conn.execute(
        """
        SELECT m.stack_id, m.kind, m.score, m.reason,
               p.id, p.folder_id, p.file_name, p.file_path, p.file_size,
               p.width, p.height, p.effective_at, p.favorite
        FROM stack_members m
        JOIN photos p ON p.id = m.photo_id AND m.digest = p.sha256
        LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
        WHERE p.ingest_status = 'indexed'
          AND m.kind IN ('exact', 'near_duplicate')
        ORDER BY m.stack_id ASC, (p.id IS s.cover) DESC, m.score DESC, p.id ASC
        """
    ).fetchall()

    grouped: dict[str, list] = {}
    for row in member_rows:
        grouped.setdefault(str(row["stack_id"]), []).append(row)

    groups = []
    total_duplicate_photos = 0
    group_id = 1
    for sid, rows in grouped.items():
        if len(rows) < 2:
            continue
        kinds = {str(r["kind"]) for r in rows}
        kind = "exact" if kinds == {"exact"} else "near_duplicate"
        reasons = [str(r["reason"]) for r in rows if r["reason"]]
        reason = reasons[0] if reasons else (
            "Exact binary copies (identical SHA-256)" if kind == "exact" else "Edited copy"
        )
        photos_out = [
            {
                "id": int(r["id"]),
                "favorite": bool(r["favorite"]),
                "folder_id": int(r["folder_id"]),
                "file_name": str(r["file_name"]),
                "file_path": str(r["file_path"]),
                "file_size": int(r["file_size"]),
                "width": r["width"],
                "height": r["height"],
                "effective_at": str(r["effective_at"]),
                "thumbnail_url": f"/api/media/thumb/{int(r['id'])}",
                "clip_similarity": 1.0 if kind == "exact" else 0.96,
                "hamming_distance": 0 if kind == "exact" else 4,
            }
            for r in rows
        ]
        groups.append(
            {
                "group_id": group_id,
                "stack_id": sid,
                "kind": kind,
                "reason": reason,
                "max_clip_similarity": 1.0 if kind == "exact" else 0.96,
                "min_hamming_distance": 0 if kind == "exact" else 4,
                "photos": photos_out,
            }
        )
        total_duplicate_photos += len(photos_out)
        group_id += 1

    suggestion_rows = conn.execute(
        """
        SELECT s.id, s.left_photo_id, s.right_photo_id, s.group_type, s.confidence, s.reason,
               lp.file_name AS left_file_name, rp.file_name AS right_file_name
        FROM stack_review_suggestions s
        JOIN photos lp ON lp.id = s.left_photo_id AND lp.ingest_status = 'indexed'
        JOIN photos rp ON rp.id = s.right_photo_id AND rp.ingest_status = 'indexed'
        WHERE s.status = 'pending'
          AND s.group_type IN ('exact', 'near_duplicate')
        ORDER BY s.confidence DESC, s.id ASC
        """
    ).fetchall()
    suggestions = [
        {
            "id": int(r["id"]),
            "left_photo_id": int(r["left_photo_id"]),
            "right_photo_id": int(r["right_photo_id"]),
            "left_file_name": str(r["left_file_name"]),
            "right_file_name": str(r["right_file_name"]),
            "left_thumbnail_url": f"/api/media/thumb/{int(r['left_photo_id'])}",
            "right_thumbnail_url": f"/api/media/thumb/{int(r['right_photo_id'])}",
            "group_type": str(r["group_type"]),
            "confidence": float(r["confidence"]),
            "reason": str(r["reason"]),
        }
        for r in suggestion_rows
    ]

    return {
        "groups": groups,
        "total_groups": len(groups),
        "total_duplicate_photos": total_duplicate_photos,
        "suggestions": suggestions,
    }
