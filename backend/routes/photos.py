from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from backend.models import (
    CategoriesResponse,
    CategoryScoreOut,
    CategorySummaryOut,
    FaceDetectionOut,
    PhotoDetail,
    PhotoListResponse,
    PhotoSummary,
    RenameRequest,
    SceneClusterOut,
    TripClusterOut,
    TripsListResponse,
)
from backend.photo_filters import LibraryFilters

router = APIRouter(tags=["photos"])


@router.get("/api/photos", response_model=PhotoListResponse)
def list_photos(
    request: Request,
    library: LibraryFilters = Depends(),
    date_from: str | None = None,
    date_to: str | None = None,
    grouped: bool = False,
    stacks_only: bool = False,
    stack_id: Optional[str] = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    folder_id: Optional[int] = Query(default=None),
    person_id: Optional[int] = Query(default=None),
    trip_id: Optional[int] = Query(default=None),
    category: Optional[str] = Query(default=None),
    scene_cluster_id: Optional[int] = Query(default=None),
    search: Optional[str] = Query(default=None),
    sort: str = Query(default="date_desc", pattern="^(date_desc|date_asc)$"),
) -> PhotoListResponse:
    db = request.app.state.db
    rows, total, stack_count = db.query_photo_page(
        library=library,
        date_from=date_from,
        date_to=date_to,
        grouped=grouped,
        stacks_only=stacks_only,
        stack_id=stack_id,
        offset=offset,
        limit=limit,
        folder_id=folder_id,
        person_id=person_id,
        trip_id=trip_id,
        category=category,
        scene_cluster_id=scene_cluster_id,
        search=search,
        sort=sort,
    )
    items = [
        PhotoSummary(
            **r,
            thumbnail_url=f"/api/media/thumb/{r['id']}",
        )
        for r in rows
    ]
    return PhotoListResponse(
        items=items, total=total, stack_count=stack_count, offset=offset, limit=limit
    )


@router.get("/api/photos/{photo_id}", response_model=PhotoDetail)
def get_photo_detail(photo_id: int, request: Request) -> PhotoDetail:
    detail = request.app.state.db.get_photo_detail(photo_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Photo not found")
    return PhotoDetail(
        favorite=bool(detail["favorite"]),
        id=detail["id"],
        folder_id=detail["folder_id"],
        folder_path=detail["folder_path"],
        file_path=detail["file_path"],
        file_name=detail["file_name"],
        file_size=detail["file_size"],
        sha256=detail["sha256"],
        width=detail["width"],
        height=detail["height"],
        taken_at=detail["taken_at"],
        effective_at=detail["effective_at"],
        camera_make=detail["camera_make"],
        camera_model=detail["camera_model"],
        lens_model=detail["lens_model"],
        exif=detail["exif"],
        gps_lat=detail["gps_lat"],
        gps_lon=detail["gps_lon"],
        trip_cluster_id=detail["trip_cluster_id"],
        trip_name=detail["trip_name"],
        scene_cluster_id=detail["scene_cluster_id"],
        scene_theme_label=detail["scene_theme_label"],
        scene_category=detail["scene_category"],
        scene_category_score=detail["scene_category_score"],
        categories=[CategoryScoreOut(**c) for c in detail["categories"]],
        faces=[FaceDetectionOut(**f) for f in detail["faces"]],
        thumbnail_url=f"/api/media/thumb/{photo_id}",
        full_url=f"/api/media/full/{photo_id}",
    )


@router.get("/api/trips", response_model=TripsListResponse)
def list_trips(request: Request) -> TripsListResponse:
    rows = request.app.state.db.list_trips()
    items = [
        TripClusterOut(
            id=r["id"],
            name=r["name"],
            is_user_named=bool(r["is_user_named"]),
            place_name=r["place_name"],
            admin1=r["admin1"],
            country_code=r["country_code"],
            center_lat=r["center_lat"],
            center_lon=r["center_lon"],
            start_at=r["start_at"],
            end_at=r["end_at"],
            photo_count=r["photo_count"],
            cover_photo_id=r["cover_photo_id"],
            cover_thumbnail_url=(
                f"/api/media/thumb/{r['cover_photo_id']}"
                if r.get("cover_photo_id")
                else None
            ),
        )
        for r in rows
    ]
    return TripsListResponse(items=items)


@router.patch("/api/trips/{trip_id}", response_model=TripClusterOut)
def rename_trip(trip_id: int, payload: RenameRequest, request: Request) -> TripClusterOut:
    updated = request.app.state.db.rename_trip(trip_id, payload.name)
    if updated is None:
        raise HTTPException(status_code=404, detail="Trip cluster not found")
    return TripClusterOut(
        id=updated["id"],
        name=updated["name"],
        is_user_named=bool(updated["is_user_named"]),
        place_name=updated["place_name"],
        admin1=updated["admin1"],
        country_code=updated["country_code"],
        center_lat=updated["center_lat"],
        center_lon=updated["center_lon"],
        start_at=updated["start_at"],
        end_at=updated["end_at"],
        photo_count=updated["photo_count"],
        cover_photo_id=updated["cover_photo_id"],
        cover_thumbnail_url=(
            f"/api/media/thumb/{updated['cover_photo_id']}"
            if updated.get("cover_photo_id")
            else None
        ),
    )


@router.get("/api/categories", response_model=CategoriesResponse)
def list_categories(request: Request) -> CategoriesResponse:
    zero_shot_rows, theme_rows = request.app.state.db.list_categories()
    zero_shot = [
        CategorySummaryOut(
            name=r["name"],
            photo_count=r["photo_count"],
            cover_photo_id=r["cover_photo_id"],
            cover_thumbnail_url=(
                f"/api/media/thumb/{r['cover_photo_id']}"
                if r.get("cover_photo_id")
                else None
            ),
        )
        for r in zero_shot_rows
    ]
    themes = [
        SceneClusterOut(
            id=r["id"],
            label=r["label"],
            source=r["source"],
            photo_count=r["photo_count"],
            cover_photo_id=r["cover_photo_id"],
            cover_thumbnail_url=(
                f"/api/media/thumb/{r['cover_photo_id']}"
                if r.get("cover_photo_id")
                else None
            ),
        )
        for r in theme_rows
    ]
    return CategoriesResponse(zero_shot=zero_shot, themes=themes)
