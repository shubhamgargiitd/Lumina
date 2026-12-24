from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend import __version__


class ProgressStats(BaseModel):
    new_photos: int = 0
    skipped_photos: int = 0
    removed_photos: int = 0
    errors: int = 0
    faces_detected: int = 0


class ProgressEvent(BaseModel):
    job_id: Optional[str] = None
    state: str = "idle"  # idle | running | complete | error
    stage: str = "idle"  # idle | scanning | ingesting | grouping | faces | locations | scenes | complete | error
    message: str = "Ready"
    current: int = 0
    total: int = 0
    percent: float = 0.0
    stats: ProgressStats = Field(default_factory=ProgressStats)
    timestamp: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = __version__
    db_ready: bool = True
    gpu_available: bool = False
    device_name: str = "CPU"
    active_job: Optional[str] = None


class StatsResponse(BaseModel):
    total_photos: int
    total_folders: int
    total_people: int
    total_trips: int
    total_categories: int
    total_themes: int


class FolderCreateRequest(BaseModel):
    path: str
    trigger_scan: bool = True


class FolderOut(BaseModel):
    id: int
    path: str
    added_at: str
    last_scanned_at: Optional[str] = None
    status: str
    photo_count: int


class FolderListResponse(BaseModel):
    items: List[FolderOut]


class ScanJobRequest(BaseModel):
    folder_id: Optional[int] = None
    recluster_only: bool = False
    verify_hashes: bool = False


class JobAcceptedResponse(BaseModel):
    job_id: str
    queued: bool = True


class FolderCreateResponse(BaseModel):
    folder: FolderOut
    job_id: Optional[str] = None


class PhotoSummary(BaseModel):
    favorite: bool = False
    stack_id: Optional[str] = None
    stack_kind: Optional[str] = None
    stack_reason: Optional[str] = None
    stack_size: int = 1
    expanded: bool = False
    id: int
    folder_id: int
    file_name: str
    width: Optional[int] = None
    height: Optional[int] = None
    taken_at: Optional[str] = None
    effective_at: str
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    trip_cluster_id: Optional[int] = None
    scene_cluster_id: Optional[int] = None
    scene_category: Optional[str] = None
    thumbnail_url: str


class PhotoListResponse(BaseModel):
    items: List[PhotoSummary]
    total: int
    stack_count: int = 0
    offset: int
    limit: int


class FaceDetectionOut(BaseModel):
    id: int
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    det_score: float
    person_cluster_id: Optional[int] = None
    person_name: Optional[str] = None


class CategoryScoreOut(BaseModel):
    category_name: str
    score: float


class PhotoDetail(BaseModel):
    favorite: bool = False
    id: int
    folder_id: int
    folder_path: str
    file_path: str
    file_name: str
    file_size: int
    sha256: str
    width: Optional[int] = None
    height: Optional[int] = None
    taken_at: Optional[str] = None
    effective_at: str
    camera_make: Optional[str] = None
    camera_model: Optional[str] = None
    lens_model: Optional[str] = None
    exif: Dict[str, Any] = Field(default_factory=dict)
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    trip_cluster_id: Optional[int] = None
    trip_name: Optional[str] = None
    scene_cluster_id: Optional[int] = None
    scene_theme_label: Optional[str] = None
    scene_category: Optional[str] = None
    scene_category_score: Optional[float] = None
    categories: List[CategoryScoreOut] = Field(default_factory=list)
    faces: List[FaceDetectionOut] = Field(default_factory=list)
    thumbnail_url: str
    full_url: str


class PersonClusterOut(BaseModel):
    id: int
    name: str
    is_user_named: bool
    avatar_url: Optional[str] = None
    face_count: int
    photo_count: int
    sample_face_urls: List[str] = Field(default_factory=list)


class UndoMergeInfoOut(BaseModel):
    merge_id: int
    target_name: str
    source_count: int
    created_at: str


class UndoAssignmentInfoOut(BaseModel):
    assignment_id: int
    target_name: str
    assigned_count: int
    created_at: str


class PeopleListResponse(BaseModel):
    items: List[PersonClusterOut]
    unassigned_faces: int
    membership_version: int = 1
    can_undo_merge: bool = False
    latest_merge: Optional[UndoMergeInfoOut] = None
    can_undo_assignment: bool = False
    latest_assignment: Optional[UndoAssignmentInfoOut] = None
    unresolved_decisions: int = 0


class RenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class TripClusterOut(BaseModel):
    id: int
    name: str
    is_user_named: bool
    place_name: Optional[str] = None
    admin1: Optional[str] = None
    country_code: Optional[str] = None
    center_lat: float
    center_lon: float
    start_at: Optional[str] = None
    end_at: Optional[str] = None
    photo_count: int
    cover_photo_id: Optional[int] = None
    cover_thumbnail_url: Optional[str] = None


class TripsListResponse(BaseModel):
    items: List[TripClusterOut]


class CategorySummaryOut(BaseModel):
    name: str
    photo_count: int
    cover_photo_id: Optional[int] = None
    cover_thumbnail_url: Optional[str] = None


class SceneClusterOut(BaseModel):
    id: int
    label: str
    source: str
    photo_count: int
    cover_photo_id: Optional[int] = None
    cover_thumbnail_url: Optional[str] = None


class CategoriesResponse(BaseModel):
    zero_shot: List[CategorySummaryOut]
    themes: List[SceneClusterOut]
