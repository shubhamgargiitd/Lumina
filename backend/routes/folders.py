from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, HTTPException, Query, Request

from backend.models import (
    FolderCreateRequest,
    FolderCreateResponse,
    FolderListResponse,
    FolderOut,
    JobAcceptedResponse,
    ScanJobRequest,
)
from backend.routes.media import _contained_file

logger = logging.getLogger(__name__)

router = APIRouter(tags=["folders"])


@router.get("/api/folders", response_model=FolderListResponse)
def list_folders(request: Request) -> FolderListResponse:
    rows = request.app.state.db.list_folders()
    return FolderListResponse(items=[FolderOut(**r) for r in rows])


@router.post("/api/folders", response_model=FolderCreateResponse)
def add_folder(payload: FolderCreateRequest, request: Request) -> FolderCreateResponse:
    folder_path = Path(payload.path)
    if not folder_path.exists() or not folder_path.is_dir():
        raise HTTPException(
            status_code=400, detail=f"Directory does not exist: {payload.path}"
        )
    db = request.app.state.db
    worker = request.app.state.worker
    with request.app.state.settings_lock:
        folder = db.add_or_get_folder(str(folder_path))
    worker.sync_watcher()
    job_id = (
        worker.enqueue_scan(folder_id=int(folder["id"]))
        if payload.trigger_scan
        else None
    )
    return FolderCreateResponse(folder=FolderOut(**folder), job_id=job_id)


@router.post("/api/folders/{folder_id}/rescan", response_model=JobAcceptedResponse)
def rescan_folder(
    folder_id: int,
    request: Request,
    verify_hashes: bool = Query(default=False),
) -> JobAcceptedResponse:
    db = request.app.state.db
    worker = request.app.state.worker
    if db.get_folder(folder_id) is None:
        raise HTTPException(status_code=404, detail="Folder not found")
    job_id = worker.enqueue_scan(folder_id=folder_id, verify_hashes=verify_hashes)
    return JobAcceptedResponse(job_id=job_id)


@router.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: int, request: Request) -> Dict[str, bool]:
    db = request.app.state.db
    worker = request.app.state.worker
    data_dir = Path(request.app.state.data_dir)
    deleted, orphan_thumbs, orphan_avatars = db.delete_folder(folder_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Folder not found")
    worker.sync_watcher()
    thumbs_root = data_dir / "thumbnails"
    avatars_root = data_dir / "avatars"
    for root, paths in ((thumbs_root, orphan_thumbs), (avatars_root, orphan_avatars)):
        for rel in paths:
            cached = _contained_file(root, root / rel)
            if cached and cached.suffix.lower() == ".webp":
                try:
                    cached.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove cached image %s: %s", cached, exc)
    return {"deleted": True}


@router.post("/api/jobs/scan", response_model=JobAcceptedResponse)
def trigger_scan(payload: ScanJobRequest, request: Request) -> JobAcceptedResponse:
    db = request.app.state.db
    worker = request.app.state.worker
    if payload.folder_id is not None and db.get_folder(payload.folder_id) is None:
        raise HTTPException(status_code=404, detail="Folder not found")
    job_id = worker.enqueue_scan(
        folder_id=payload.folder_id,
        recluster_only=payload.recluster_only,
        verify_hashes=payload.verify_hashes,
    )
    return JobAcceptedResponse(job_id=job_id)
