from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.services.cover_scoring import compare_stack_covers
from backend.services.stack_ops import (
    StackOpsError,
    get_stack_details,
    list_stack_review_suggestions,
    merge_photos_into_stack,
    remove_stack_outlier,
    resolve_stack_review_suggestion,
    split_wrong_stack,
    undo_last_stack_correction,
)

router = APIRouter(prefix="/api/stacks", tags=["stacks"])


class StackMemberOut(BaseModel):
    photo_id: int
    file_name: str
    effective_at: str
    score: float
    thumbnail_url: str
    is_cover: bool


class StackDetailsResponse(BaseModel):
    stack_id: str
    kind: str
    reason: str
    cover_photo_id: int
    expanded: bool
    can_undo_correction: bool
    members: List[StackMemberOut]


class RemoveOutlierRequest(BaseModel):
    photo_id: int


class MergeStackRequest(BaseModel):
    photo_ids: List[int] = Field(..., min_length=2)
    group_type: str = "similar_stack"
    cover_photo_id: Optional[int] = None


class StackActionResponse(BaseModel):
    status: str
    can_undo_correction: bool
    stack_id: Optional[str] = None
    removed_photo_id: Optional[int] = None
    split_stack_id: Optional[str] = None
    member_count: Optional[int] = None
    undone_sequence: Optional[int] = None
    suggestion_id: Optional[int] = None


class StackReviewSuggestionOut(BaseModel):
    id: int
    left_photo_id: int
    right_photo_id: int
    left_file_name: str
    right_file_name: str
    left_thumbnail_url: str
    right_thumbnail_url: str
    group_type: str
    confidence: float
    reason: str


class StackReviewListResponse(BaseModel):
    can_undo_correction: bool = False
    items: List[StackReviewSuggestionOut] = Field(default_factory=list)


class ResolveStackSuggestionRequest(BaseModel):
    action: str = Field(..., pattern="^(accept|dismiss|reject)$")


class CoverCandidateScoreOut(BaseModel):
    photo_id: int
    file_name: str
    thumbnail_url: str
    scorer_version: str
    total_score: float
    sharpness: float
    subject_detail: Optional[float] = None
    exposure_score: float
    resolution_score: float
    noise_penalty: float
    eye_bonus: float
    face_count: int
    eyes_open_count: int
    eyes_closed_count: int
    reasons: List[str] = Field(default_factory=list)
    is_recommended_cover: bool = False
    is_pinned_cover: bool = False


class StackCoversCompareResponse(BaseModel):
    stack_id: str
    scorer_version: str
    has_manual_override: bool
    recommended_photo_id: Optional[int] = None
    pinned_photo_id: Optional[int] = None
    items: List[CoverCandidateScoreOut] = Field(default_factory=list)


def _raise_stack_http(exc: StackOpsError) -> None:
    raise HTTPException(
        status_code=exc.status_code,
        detail={"message": exc.detail, "code": exc.code},
    ) from exc


@router.get("/suggestions", response_model=StackReviewListResponse)
def get_stack_suggestions(request: Request) -> StackReviewListResponse:
    db = request.app.state.db
    res = list_stack_review_suggestions(db)
    return StackReviewListResponse(**res)


@router.post("/suggestions/{suggestion_id}/resolve", response_model=StackActionResponse)
def post_resolve_stack_suggestion(
    suggestion_id: int, payload: ResolveStackSuggestionRequest, request: Request
) -> StackActionResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cfg = getattr(request.app.state, "config", None)
    prefer_gpu = bool(cfg.hardware.prefer_gpu) if cfg is not None else False
    try:
        res = resolve_stack_review_suggestion(
            db, data_dir, suggestion_id, payload.action, prefer_gpu=prefer_gpu
        )
    except StackOpsError as exc:
        _raise_stack_http(exc)
    return StackActionResponse(**res)


@router.post("/merge", response_model=StackActionResponse)
def post_merge_stack(payload: MergeStackRequest, request: Request) -> StackActionResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cfg = getattr(request.app.state, "config", None)
    prefer_gpu = bool(cfg.hardware.prefer_gpu) if cfg is not None else False
    try:
        res = merge_photos_into_stack(
            db,
            data_dir,
            payload.photo_ids,
            group_type=payload.group_type,
            cover_photo_id=payload.cover_photo_id,
            prefer_gpu=prefer_gpu,
        )
    except StackOpsError as exc:
        _raise_stack_http(exc)
    return StackActionResponse(**res)


@router.post("/undo", response_model=StackActionResponse)
def post_undo_stack_correction(request: Request) -> StackActionResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cfg = getattr(request.app.state, "config", None)
    prefer_gpu = bool(cfg.hardware.prefer_gpu) if cfg is not None else False
    try:
        res = undo_last_stack_correction(db, data_dir, prefer_gpu=prefer_gpu)
    except StackOpsError as exc:
        _raise_stack_http(exc)
    return StackActionResponse(**res)


@router.get("/{stack_id}/covers", response_model=StackCoversCompareResponse)
def get_stack_covers(stack_id: str, request: Request) -> StackCoversCompareResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    res = compare_stack_covers(db, data_dir, stack_id)
    if not res["items"]:
        raise HTTPException(status_code=404, detail="Stack not found")
    return StackCoversCompareResponse(**res)


@router.get("/{stack_id}", response_model=StackDetailsResponse)
def get_stack(stack_id: str, request: Request) -> StackDetailsResponse:
    db = request.app.state.db
    try:
        res = get_stack_details(db, stack_id)
    except StackOpsError as exc:
        _raise_stack_http(exc)
    return StackDetailsResponse(**res)


@router.post("/{stack_id}/remove-outlier", response_model=StackActionResponse)
def post_remove_stack_outlier(
    stack_id: str, payload: RemoveOutlierRequest, request: Request
) -> StackActionResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cfg = getattr(request.app.state, "config", None)
    prefer_gpu = bool(cfg.hardware.prefer_gpu) if cfg is not None else False
    try:
        res = remove_stack_outlier(
            db, data_dir, stack_id, payload.photo_id, prefer_gpu=prefer_gpu
        )
    except StackOpsError as exc:
        _raise_stack_http(exc)
    return StackActionResponse(**res)


@router.post("/{stack_id}/split", response_model=StackActionResponse)
def post_split_stack(stack_id: str, request: Request) -> StackActionResponse:
    db = request.app.state.db
    data_dir = Path(request.app.state.data_dir)
    cfg = getattr(request.app.state, "config", None)
    prefer_gpu = bool(cfg.hardware.prefer_gpu) if cfg is not None else False
    try:
        res = split_wrong_stack(db, data_dir, stack_id, prefer_gpu=prefer_gpu)
    except StackOpsError as exc:
        _raise_stack_http(exc)
    return StackActionResponse(**res)
