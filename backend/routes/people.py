from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel, Field

from backend.models import (
    PeopleListResponse,
    PersonClusterOut,
    UndoAssignmentInfoOut,
    UndoMergeInfoOut,
)
from backend.services.face_recovery import (
    assign_unassigned_faces,
    delete_face_rejection,
    dismiss_unassigned_face,
    list_face_rejections,
    list_unassigned_faces,
    preview_face_assignment,
    reject_unassigned_face,
    restore_dismissed_unassigned_faces,
    undo_last_face_assignment,
)
from backend.services.identity_suggestions import (
    DEFAULT_MODEL_NAME, SuggestionCache, get_profile_suggestions, get_review_pairs,
)
from backend.services.people_ops import (
    PeopleError,
    batch_merge_people,
    delete_pair_rejection,
    dismiss_person_suggestion,
    get_people_overview,
    list_pair_rejections,
    list_person_faces,
    merge_people,
    preview_batch_merge,
    reject_person_pair,
    remove_face_from_person,
    rename_person,
    restore_dismissed_suggestions,
    set_person_avatar,
    undo_last_merge,
)

router = APIRouter(prefix="/api/people", tags=["people"])


class RenamePersonRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class MergePeopleRequest(BaseModel):
    source_id: int
    target_id: int


class BatchMergePreviewRequest(BaseModel):
    target_id: int
    source_ids: List[int] = Field(..., min_length=1)
    expected_version: Optional[int] = None


class BatchMergeRequest(BaseModel):
    target_id: int
    source_ids: List[int] = Field(..., min_length=1)
    expected_version: Optional[int] = None
    confirm_cooccurrence: bool = False
    confirm_rejected: bool = False


class UndoMergeRequest(BaseModel):
    expected_version: Optional[int] = None


class SetAvatarRequest(BaseModel):
    face_id: int


class MergeSampleFaceOut(BaseModel):
    id: int
    photo_id: int
    det_score: float
    face_url: str
    thumbnail_url: Optional[str] = None


class MergeProfileSummaryOut(BaseModel):
    id: int
    name: str
    is_user_named: bool
    avatar_url: Optional[str] = None
    face_count: int
    photo_count: int
    sample_faces: List[MergeSampleFaceOut] = Field(default_factory=list)


class CoOccurringPhotoOut(BaseModel):
    photo_id: int
    file_name: str
    profile_names: List[str] = Field(default_factory=list)


class BatchMergePreviewResponse(BaseModel):
    target: MergeProfileSummaryOut
    sources: List[MergeProfileSummaryOut]
    distinct_photo_count: int
    total_face_count: int
    membership_version: int
    co_occurring_photo_count: int = 0
    co_occurring_photos: List[CoOccurringPhotoOut] = Field(default_factory=list)
    rejected_pair_count: int = 0
    requires_extra_confirmation: bool = False


class BatchMergeResponse(PersonClusterOut):
    membership_version: int
    merge_id: int
    merged_sources_count: int


class UndoMergeResponse(BaseModel):
    status: str
    undone_merge_id: int
    restored_count: int
    restored_profiles: List[PersonClusterOut]
    membership_version: int
    can_undo_merge: bool


class PersonFaceOut(BaseModel):
    id: int
    photo_id: int
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    det_score: float
    face_url: Optional[str] = None
    thumbnail_url: Optional[str] = None


class PersonFacesResponse(BaseModel):
    person_id: int
    faces: List[PersonFaceOut]


class MatchCandidateOut(BaseModel):
    person_id: int
    name: str
    is_user_named: bool
    avatar_url: Optional[str] = None
    face_count: int
    photo_count: int
    similarity: float
    peak_similarity: float
    support_photos: int
    reason: str
    target_sample_faces: List[MergeSampleFaceOut] = Field(default_factory=list)
    candidate_sample_faces: List[MergeSampleFaceOut] = Field(default_factory=list)


class ReviewPairOut(BaseModel):
    target_id: int
    candidate_id: int
    target_face: str
    candidate_face: str


class ReviewPairsResponse(BaseModel):
    membership_version: int
    items: List[ReviewPairOut]


class PersonSuggestionsResponse(BaseModel):
    person_id: int
    person_name: str
    membership_version: int
    model_name: str
    candidates: List[MatchCandidateOut] = Field(default_factory=list)
    dismissed_count: int = 0
    latency_ms: float = 0.0
    cache_memory_bytes: int = 0


class RejectSuggestionRequest(BaseModel):
    candidate_id: int
    expected_version: Optional[int] = None
    reason: Optional[str] = Field(default=None, max_length=200)


class RejectSuggestionResponse(BaseModel):
    status: str
    rejection_id: int
    person_id: int
    candidate_id: int
    membership_version: int


class DismissSuggestionRequest(BaseModel):
    candidate_id: int
    expected_version: Optional[int] = None


class DismissSuggestionResponse(BaseModel):
    status: str
    person_id: int
    candidate_id: int
    membership_version: int


class RestoreDismissedResponse(BaseModel):
    status: str
    person_id: int
    restored_count: int


class PairRejectionOut(BaseModel):
    id: int
    person_a_id: Optional[int] = None
    person_a_name: str
    person_a_avatar_url: Optional[str] = None
    person_b_id: Optional[int] = None
    person_b_name: str
    person_b_avatar_url: Optional[str] = None
    reason: Optional[str] = None
    created_at: str


class RejectionsListResponse(BaseModel):
    items: List[PairRejectionOut] = Field(default_factory=list)


class DeleteRejectionResponse(BaseModel):
    status: str
    rejection_id: int
    membership_version: int


class UnassignedFaceCandidateOut(BaseModel):
    face_id: int
    photo_id: int
    file_name: str
    taken_at: Optional[str] = None
    effective_at: str
    width: Optional[int] = None
    height: Optional[int] = None
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    det_score: float
    face_url: str
    thumbnail_url: Optional[str] = None
    full_url: str
    was_explicitly_removed: bool = False
    same_photo_as_target: bool = False
    is_rejected: bool = False
    is_dismissed: bool = False
    disabled_reason: Optional[str] = None
    similarity: Optional[float] = None
    peak_similarity: Optional[float] = None
    support_photos: int = 0
    competing_margin: Optional[float] = None
    uncertainty_note: Optional[str] = None
    reason: Optional[str] = None
    embedding_status: str = "verified"


class LatestAssignmentOut(BaseModel):
    assignment_id: int
    target_name: str
    assigned_count: int
    created_at: str


class UnassignedFacesResponse(BaseModel):
    membership_version: int
    target: Optional[MergeProfileSummaryOut] = None
    mode: str
    scoring_mode: str
    model_name: str
    ranking_available: bool
    ranking_unavailable_reason: Optional[str] = None
    total: int
    total_unassigned: int
    offset: int
    limit: int
    abstained_count: int = 0
    rejected_count: int = 0
    dismissed_count: int = 0
    can_undo_assignment: bool = False
    latest_assignment: Optional[LatestAssignmentOut] = None
    latency_ms: float = 0.0
    items: List[UnassignedFaceCandidateOut] = Field(default_factory=list)


class FaceAssignmentPreviewRequest(BaseModel):
    target_id: int
    face_ids: List[int] = Field(..., min_length=1)
    expected_version: Optional[int] = None


class SelectedFacePreviewOut(BaseModel):
    face_id: int
    photo_id: int
    file_name: str
    face_url: str
    thumbnail_url: Optional[str] = None


class FaceAssignmentPreviewResponse(BaseModel):
    target: MergeProfileSummaryOut
    selected_faces: List[SelectedFacePreviewOut]
    current_photo_count: int
    new_distinct_photo_count: int
    added_photo_count: int
    selected_face_count: int
    membership_version: int


class FaceAssignmentRequest(BaseModel):
    target_id: int
    face_ids: List[int] = Field(..., min_length=1)
    expected_version: Optional[int] = None
    allow_removed_restore: bool = False


class FaceAssignmentResponse(PersonClusterOut):
    membership_version: int
    assignment_id: int
    assigned_count: int


class UndoFaceAssignmentRequest(BaseModel):
    expected_version: Optional[int] = None


class UndoFaceAssignmentResponse(BaseModel):
    status: str
    undone_assignment_id: int
    unassigned_count: int
    target_person: Optional[PersonClusterOut] = None
    membership_version: int
    can_undo_assignment: bool


class RejectUnassignedFaceRequest(BaseModel):
    face_id: int
    expected_version: Optional[int] = None
    reason: Optional[str] = Field(default=None, max_length=200)


class RejectUnassignedFaceResponse(BaseModel):
    status: str
    rejection_id: int
    person_id: int
    face_id: int
    membership_version: int


class DismissUnassignedFaceRequest(BaseModel):
    face_id: int
    expected_version: Optional[int] = None


class DismissUnassignedFaceResponse(BaseModel):
    status: str
    person_id: int
    face_id: int
    membership_version: int


class FaceRejectionOut(BaseModel):
    id: int
    face_id: int
    photo_id: int
    file_name: str
    face_url: str
    thumbnail_url: Optional[str] = None
    reason: Optional[str] = None
    created_at: str


class FaceRejectionsListResponse(BaseModel):
    items: List[FaceRejectionOut] = Field(default_factory=list)


class DeleteFaceRejectionResponse(BaseModel):
    status: str
    rejection_id: int
    person_id: int
    membership_version: int


def _to_person_out(row: Dict[str, Any]) -> PersonClusterOut:
    return PersonClusterOut(
        id=row["id"],
        name=row["name"],
        is_user_named=bool(row["is_user_named"]),
        avatar_url=f"/api/media/avatar/{row['id']}" if row.get("avatar_path") else None,
        face_count=row["face_count"],
        photo_count=row["photo_count"],
        sample_face_urls=row.get("sample_face_urls", []),
    )


def _raise_people_http(exc: PeopleError) -> None:
    if exc.details:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"message": exc.detail, "code": exc.code, **exc.details},
        ) from exc
    raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("", response_model=PeopleListResponse)
def list_people(request: Request) -> PeopleListResponse:
    overview = get_people_overview(request.app.state.db)
    items = [
        PersonClusterOut(
            id=r["id"],
            name=r["name"],
            is_user_named=bool(r["is_user_named"]),
            avatar_url=f"/api/media/avatar/{r['id']}" if r.get("avatar_path") else None,
            face_count=r["face_count"],
            photo_count=r["photo_count"],
            sample_face_urls=r.get("sample_face_urls", []),
        )
        for r in overview["items"]
    ]
    latest = overview.get("latest_merge")
    latest_assign = overview.get("latest_assignment")
    return PeopleListResponse(
        items=items,
        unassigned_faces=overview["unassigned_faces"],
        membership_version=overview["membership_version"],
        can_undo_merge=overview["can_undo_merge"],
        latest_merge=UndoMergeInfoOut(**latest) if latest else None,
        can_undo_assignment=overview.get("can_undo_assignment", False),
        latest_assignment=UndoAssignmentInfoOut(**latest_assign) if latest_assign else None,
        unresolved_decisions=overview["unresolved_decisions"],
    )


@router.get("/review-pairs", response_model=ReviewPairsResponse)
def review_pairs(request: Request, minimum: int = 5) -> ReviewPairsResponse:
    state = request.app.state
    result = get_review_pairs(
        state.db, state.suggestion_cache, state.config.faces.model_name, max(1, minimum)
    )
    return ReviewPairsResponse(**result)


@router.get("/rejections", response_model=RejectionsListResponse)
def get_pair_rejections(request: Request) -> RejectionsListResponse:
    db = request.app.state.db
    items = [PairRejectionOut(**r) for r in list_pair_rejections(db)]
    return RejectionsListResponse(items=items)


@router.delete("/rejections/{rejection_id}", response_model=DeleteRejectionResponse)
def remove_pair_rejection(rejection_id: int, request: Request) -> DeleteRejectionResponse:
    db = request.app.state.db
    try:
        res = delete_pair_rejection(db, rejection_id)
    except PeopleError as exc:
        _raise_people_http(exc)
    return DeleteRejectionResponse(**res)


@router.get("/unassigned-faces", response_model=UnassignedFacesResponse)
def get_unassigned_faces(
    request: Request,
    target_person_id: Optional[int] = None,
    mode: str = "ranked",
    scoring_mode: str = "centroid",
    offset: int = 0,
    limit: int = 10,
    include_dismissed: bool = False,
    include_rejected: bool = False,
    include_removed: bool = False,
) -> UnassignedFacesResponse:
    db = request.app.state.db
    cfg = getattr(request.app.state, "config", None)
    model_name = cfg.faces.model_name if cfg is not None else DEFAULT_MODEL_NAME
    cache = getattr(request.app.state, "suggestion_cache", None)
    try:
        res = list_unassigned_faces(
            db,
            target_person_id=target_person_id,
            mode=mode,
            scoring_mode=scoring_mode,
            model_name=model_name,
            offset=offset,
            limit=limit,
            include_dismissed=include_dismissed,
            include_rejected=include_rejected,
            include_removed=include_removed,
            cache=cache,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return UnassignedFacesResponse(**res)


@router.post("/unassigned-faces/preview", response_model=FaceAssignmentPreviewResponse)
def post_preview_face_assignment(
    payload: FaceAssignmentPreviewRequest, request: Request
) -> FaceAssignmentPreviewResponse:
    db = request.app.state.db
    try:
        res = preview_face_assignment(
            db,
            payload.target_id,
            payload.face_ids,
            expected_version=payload.expected_version,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return FaceAssignmentPreviewResponse(**res)


@router.post("/unassigned-faces/assign", response_model=FaceAssignmentResponse)
def post_assign_unassigned_faces(
    payload: FaceAssignmentRequest, request: Request
) -> FaceAssignmentResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cache = getattr(request.app.state, "suggestion_cache", None)
    try:
        assigned = assign_unassigned_faces(
            db,
            data_dir,
            payload.target_id,
            payload.face_ids,
            expected_version=payload.expected_version,
            allow_removed_restore=payload.allow_removed_restore,
            cache=cache,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return FaceAssignmentResponse(
        id=assigned["id"],
        name=assigned["name"],
        is_user_named=bool(assigned["is_user_named"]),
        avatar_url=f"/api/media/avatar/{assigned['id']}" if assigned.get("avatar_path") else None,
        face_count=assigned["face_count"],
        photo_count=assigned["photo_count"],
        sample_face_urls=[],
        membership_version=assigned["membership_version"],
        assignment_id=assigned["assignment_id"],
        assigned_count=assigned["assigned_count"],
    )


@router.post("/unassigned-faces/undo", response_model=UndoFaceAssignmentResponse)
def post_undo_face_assignment(
    request: Request,
    payload: UndoFaceAssignmentRequest = Body(default_factory=UndoFaceAssignmentRequest),
) -> UndoFaceAssignmentResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cache = getattr(request.app.state, "suggestion_cache", None)
    try:
        res = undo_last_face_assignment(
            db,
            data_dir,
            expected_version=payload.expected_version,
            cache=cache,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return UndoFaceAssignmentResponse(
        status=res["status"],
        undone_assignment_id=res["undone_assignment_id"],
        unassigned_count=res["unassigned_count"],
        target_person=_to_person_out(res["target_person"]) if res.get("target_person") else None,
        membership_version=res["membership_version"],
        can_undo_assignment=res["can_undo_assignment"],
    )


@router.post("/{person_id}/missing-faces/reject", response_model=RejectUnassignedFaceResponse)
def post_reject_missing_face(
    person_id: int, payload: RejectUnassignedFaceRequest, request: Request
) -> RejectUnassignedFaceResponse:
    db = request.app.state.db
    cache = getattr(request.app.state, "suggestion_cache", None)
    try:
        res = reject_unassigned_face(
            db,
            person_id,
            payload.face_id,
            expected_version=payload.expected_version,
            reason=payload.reason,
            cache=cache,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return RejectUnassignedFaceResponse(**res)


@router.post("/{person_id}/missing-faces/dismiss", response_model=DismissUnassignedFaceResponse)
def post_dismiss_missing_face(
    person_id: int, payload: DismissUnassignedFaceRequest, request: Request
) -> DismissUnassignedFaceResponse:
    db = request.app.state.db
    try:
        res = dismiss_unassigned_face(
            db,
            person_id,
            payload.face_id,
            expected_version=payload.expected_version,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return DismissUnassignedFaceResponse(**res)


@router.post("/{person_id}/missing-faces/restore-dismissed", response_model=RestoreDismissedResponse)
def post_restore_dismissed_missing_faces(
    person_id: int, request: Request
) -> RestoreDismissedResponse:
    db = request.app.state.db
    try:
        res = restore_dismissed_unassigned_faces(db, person_id)
    except PeopleError as exc:
        _raise_people_http(exc)
    return RestoreDismissedResponse(**res)


@router.get("/{person_id}/missing-faces/rejections", response_model=FaceRejectionsListResponse)
def get_missing_face_rejections(
    person_id: int, request: Request
) -> FaceRejectionsListResponse:
    db = request.app.state.db
    try:
        items = [FaceRejectionOut(**r) for r in list_face_rejections(db, person_id)]
    except PeopleError as exc:
        _raise_people_http(exc)
    return FaceRejectionsListResponse(items=items)


@router.delete(
    "/{person_id}/missing-faces/rejections/{rejection_id}",
    response_model=DeleteFaceRejectionResponse,
)
def remove_missing_face_rejection(
    person_id: int, rejection_id: int, request: Request
) -> DeleteFaceRejectionResponse:
    db = request.app.state.db
    cache = getattr(request.app.state, "suggestion_cache", None)
    try:
        res = delete_face_rejection(db, person_id, rejection_id, cache=cache)
    except PeopleError as exc:
        _raise_people_http(exc)
    return DeleteFaceRejectionResponse(**res)


@router.get("/{person_id}/suggestions", response_model=PersonSuggestionsResponse)
def get_person_suggestions(
    person_id: int,
    request: Request,
    limit: int = 5,
    include_dismissed: bool = False,
) -> PersonSuggestionsResponse:
    db = request.app.state.db
    cfg = getattr(request.app.state, "config", None)
    model_name = cfg.faces.model_name if cfg is not None else DEFAULT_MODEL_NAME
    cache = getattr(request.app.state, "suggestion_cache", None)
    if cache is None:
        cache = SuggestionCache()
        request.app.state.suggestion_cache = cache
    res = get_profile_suggestions(
        db,
        person_id,
        model_name=model_name,
        limit=max(1, min(20, limit)),
        include_dismissed=include_dismissed,
        cache=cache,
    )
    if res is None:
        raise HTTPException(status_code=404, detail="Person cluster not found")
    return PersonSuggestionsResponse(**res)


@router.post("/{person_id}/suggestions/reject", response_model=RejectSuggestionResponse)
def post_reject_suggestion(
    person_id: int, payload: RejectSuggestionRequest, request: Request
) -> RejectSuggestionResponse:
    db = request.app.state.db
    try:
        res = reject_person_pair(
            db,
            person_id,
            payload.candidate_id,
            expected_version=payload.expected_version,
            reason=payload.reason,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return RejectSuggestionResponse(**res)


@router.post("/{person_id}/suggestions/dismiss", response_model=DismissSuggestionResponse)
def post_dismiss_suggestion(
    person_id: int, payload: DismissSuggestionRequest, request: Request
) -> DismissSuggestionResponse:
    db = request.app.state.db
    try:
        res = dismiss_person_suggestion(
            db,
            person_id,
            payload.candidate_id,
            expected_version=payload.expected_version,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return DismissSuggestionResponse(**res)


@router.post("/{person_id}/suggestions/restore-dismissed", response_model=RestoreDismissedResponse)
def post_restore_dismissed(person_id: int, request: Request) -> RestoreDismissedResponse:
    db = request.app.state.db
    try:
        res = restore_dismissed_suggestions(db, person_id)
    except PeopleError as exc:
        _raise_people_http(exc)
    return RestoreDismissedResponse(**res)


@router.patch("/{person_id}", response_model=PersonClusterOut)
def patch_person(
    person_id: int, payload: RenamePersonRequest, request: Request
) -> PersonClusterOut:
    db = request.app.state.db
    try:
        updated = rename_person(db, person_id, payload.name)
    except PeopleError as exc:
        _raise_people_http(exc)
    if updated is None:
        raise HTTPException(status_code=404, detail="Person cluster not found")
    return _to_person_out(updated)


@router.post("/merge", response_model=PersonClusterOut)
def post_merge_people(
    payload: MergePeopleRequest, request: Request
) -> PersonClusterOut:
    db = request.app.state.db
    try:
        merged = merge_people(db, payload.source_id, payload.target_id)
    except PeopleError as exc:
        _raise_people_http(exc)
    if merged is None:
        raise HTTPException(
            status_code=404, detail="Source or target person cluster not found"
        )
    return _to_person_out(merged)


@router.post("/merge/preview", response_model=BatchMergePreviewResponse)
def post_preview_batch_merge(
    payload: BatchMergePreviewRequest, request: Request
) -> BatchMergePreviewResponse:
    db = request.app.state.db
    try:
        preview = preview_batch_merge(
            db,
            payload.target_id,
            payload.source_ids,
            expected_version=payload.expected_version,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return BatchMergePreviewResponse(**preview)


@router.post("/merge/batch", response_model=BatchMergeResponse)
def post_batch_merge_people(
    payload: BatchMergeRequest, request: Request
) -> BatchMergeResponse:
    db = request.app.state.db
    try:
        merged = batch_merge_people(
            db,
            payload.target_id,
            payload.source_ids,
            expected_version=payload.expected_version,
            confirm_cooccurrence=payload.confirm_cooccurrence,
            confirm_rejected=payload.confirm_rejected,
        )
    except PeopleError as exc:
        _raise_people_http(exc)
    return BatchMergeResponse(
        id=merged["id"],
        name=merged["name"],
        is_user_named=bool(merged["is_user_named"]),
        avatar_url=f"/api/media/avatar/{merged['id']}" if merged.get("avatar_path") else None,
        face_count=merged["face_count"],
        photo_count=merged["photo_count"],
        sample_face_urls=[],
        membership_version=merged["membership_version"],
        merge_id=merged["merge_id"],
        merged_sources_count=merged["merged_sources_count"],
    )


@router.post("/merge/undo", response_model=UndoMergeResponse)
def post_undo_last_merge(
    request: Request,
    payload: UndoMergeRequest = Body(default_factory=UndoMergeRequest),
) -> UndoMergeResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    expected_version = payload.expected_version
    try:
        result = undo_last_merge(db, data_dir, expected_version=expected_version)
    except PeopleError as exc:
        _raise_people_http(exc)
    return UndoMergeResponse(
        status=result["status"],
        undone_merge_id=result["undone_merge_id"],
        restored_count=result["restored_count"],
        restored_profiles=[_to_person_out(p) for p in result["restored_profiles"]],
        membership_version=result["membership_version"],
        can_undo_merge=result["can_undo_merge"],
    )


@router.delete("/{person_id}/faces/{face_id}")
def delete_person_face(
    person_id: int, face_id: int, request: Request
) -> Dict[str, Any]:
    db = request.app.state.db
    try:
        removed = remove_face_from_person(db, person_id, face_id)
    except PeopleError as exc:
        _raise_people_http(exc)
    if not removed:
        raise HTTPException(
            status_code=404, detail="Face not found in the specified person cluster"
        )
    return {"status": "ok", "person_id": person_id, "face_id": face_id}


@router.put("/{person_id}/avatar", response_model=PersonClusterOut)
def put_person_avatar(
    person_id: int, payload: SetAvatarRequest, request: Request
) -> PersonClusterOut:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    try:
        updated = set_person_avatar(db, data_dir, person_id, payload.face_id)
    except PeopleError as exc:
        _raise_people_http(exc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(
            status_code=404, detail="Person cluster or face not found"
        )
    return _to_person_out(updated)


@router.get("/{person_id}/faces", response_model=PersonFacesResponse)
def get_person_faces(person_id: int, request: Request) -> PersonFacesResponse:
    db = request.app.state.db
    faces = list_person_faces(db, person_id)
    if faces is None:
        raise HTTPException(status_code=404, detail="Person cluster not found")
    items = [
        PersonFaceOut(
            id=f["id"],
            photo_id=f["photo_id"],
            bbox_x1=f["bbox_x1"],
            bbox_y1=f["bbox_y1"],
            bbox_x2=f["bbox_x2"],
            bbox_y2=f["bbox_y2"],
            det_score=f["det_score"],
            face_url=f"/api/media/face/{f['id']}",
            thumbnail_url=(
                f"/api/media/thumb/{f['photo_id']}"
                if f.get("thumbnail_path")
                else None
            ),
        )
        for f in faces
    ]
    return PersonFacesResponse(person_id=person_id, faces=items)
