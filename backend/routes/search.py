from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
import numpy as np

from backend.photo_filters import LibraryFilters

from backend.pipelines.dedup import find_duplicate_groups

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
    return find_duplicate_groups(
        request.app.state.db,
        request.app.state.data_dir,
        clip_threshold=clip_threshold,
        max_hamming=max_hamming,
    )
