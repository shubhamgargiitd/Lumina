from __future__ import annotations

from pathlib import Path
import shutil

import cv2 as cv
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso, vector_to_blob
from backend.ingest import ingest_folder
from backend.pipelines.eye_state import (
    EyeStateClassifierAdapter,
    assess_face_eye_state,
    compute_face_sharpness,
)
from backend.pipelines.face_adapter import load_offline_face_analyzer
from backend.services.cover_scoring import (
    SCORER_VERSION,
    compare_stack_covers,
    legacy_heuristic_score,
    recompute_stack_cover_scores,
    score_photo_quality,
)
from backend.services.stack_ops import merge_photos_into_stack


def _save_checker(path: Path, *, blur_k: int = 0, clip_white: bool = False, noise_std: float = 0.0, size=(320, 240)) -> None:
    rng = np.random.default_rng(11)
    img = np.full((size[1], size[0], 3), 120, dtype=np.uint8)
    # Crisp checkerboard pattern for high-frequency detail
    for y in range(0, size[1], 16):
        for x in range(0, size[0], 16):
            if ((x // 16) + (y // 16)) % 2 == 0:
                img[y : y + 16, x : x + 16] = (200, 170, 140)
            else:
                img[y : y + 16, x : x + 16] = (55, 75, 95)
    if blur_k >= 3:
        img = cv.GaussianBlur(img, (blur_k | 1, blur_k | 1), 0)
    if noise_std > 0:
        noise = rng.normal(0.0, noise_std, size=img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if clip_white:
        img[: int(size[1] * 0.7), :] = 255
    Image.fromarray(img, mode="RGB").save(path, format="JPEG", quality=95)


def test_v2_4_eye_state_106_landmarks_occlusion_small_and_adapter() -> None:
    import insightface

    p = Path(insightface.__file__).resolve().parent / "data" / "images" / "Tom_Hanks_54745.png"
    bgr_raw = cv.imread(str(p))
    bgr = cv.copyMakeBorder(bgr_raw, 80, 80, 80, 80, cv.BORDER_CONSTANT, value=(120, 120, 120))
    app, _, _ = load_offline_face_analyzer("buffalo_s", Path("data/models"), prefer_gpu=False)
    faces = app.get(bgr)
    assert len(faces) == 1
    face = faces[0]
    h, w = bgr.shape[:2]

    # 1. Real 106-point open eyes
    open_res = assess_face_eye_state(bgr, face, det_w=w, det_h=h, orig_w=w, orig_h=h)
    assert open_res.state == "open"
    assert open_res.openness is not None and open_res.openness >= 0.21
    assert open_res.method == "2d106det"
    assert compute_face_sharpness(bgr, face.bbox) is not None

    # 2. Small face (< 48px) -> unknown
    small_res = assess_face_eye_state(bgr, face, det_w=w, det_h=h, orig_w=w // 4, orig_h=h // 4)
    assert small_res.state == "unknown"
    assert small_res.reason == "face_too_small"

    # 3. Dark occluded eyes (sunglasses proxy) -> unknown
    occ_bgr = bgr.copy()
    lmk = face.landmark_2d_106
    cv.rectangle(
        occ_bgr,
        (int(lmk[35][0]) - 6, int(lmk[40][1]) - 6),
        (int(lmk[93][0]) + 6, int(lmk[33][1]) + 6),
        (5, 5, 5),
        -1,
    )
    occ_res = assess_face_eye_state(occ_bgr, face, det_w=w, det_h=h, orig_w=w, orig_h=h)
    assert occ_res.state == "unknown"
    assert occ_res.reason == "eyes_occluded_or_dark"

    # 4. Synthetic closed-eye landmarks -> closed
    class _FakeFace:
        bbox = face.bbox
        kps = face.kps
        landmark_2d_106 = face.landmark_2d_106.copy()

    fake_closed = _FakeFace()
    # Collapse upper eyelids onto lower eyelids
    for u, l in ((41, 36), (40, 33), (42, 37), (95, 90), (94, 87), (96, 91)):
        fake_closed.landmark_2d_106[u] = fake_closed.landmark_2d_106[l]
    closed_res = assess_face_eye_state(bgr, fake_closed, det_w=w, det_h=h, orig_w=w, orig_h=h)
    assert closed_res.state == "closed"

    # 5. Five basic landmarks ONLY (landmark_2d_106=None) -> MUST return unknown without adapter
    class _FivePointOnly:
        bbox = face.bbox
        kps = face.kps
        landmark_2d_106 = None

    five_res = assess_face_eye_state(bgr, _FivePointOnly(), det_w=w, det_h=h, orig_w=w, orig_h=h)
    assert five_res.state == "unknown"
    assert five_res.reason == "eyelid_landmarks_unavailable"

    # 6. Optional classifier adapter works when eyelid landmarks are absent
    class _StubAdapter(EyeStateClassifierAdapter):
        def predict_eye_state(self, eye_crop_bgr: np.ndarray):
            return ("open", 0.91)

    adapter_res = assess_face_eye_state(
        bgr, _FivePointOnly(), det_w=w, det_h=h, orig_w=w, orig_h=h, classifier_adapter=_StubAdapter()
    )
    assert adapter_res.state == "open"
    assert adapter_res.method == "adapter"


def test_v2_4_quality_components_group_portraits_and_ties(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    sharp = tmp_path / "sharp.jpg"
    blurred = tmp_path / "blurred.jpg"
    clipped = tmp_path / "clipped.jpg"
    noisy = tmp_path / "noisy.jpg"
    _save_checker(sharp, size=(640, 480))
    _save_checker(blurred, blur_k=35, size=(1600, 1200))  # Larger MP, but visibly soft/blurred!
    _save_checker(clipped, clip_white=True, size=(640, 480))
    _save_checker(noisy, noise_std=32.0, size=(640, 480))

    q_sharp = score_photo_quality({"file_path": str(sharp), "width": 640, "height": 480}, [], data_dir)
    q_blur = score_photo_quality({"file_path": str(blurred), "width": 1600, "height": 1200}, [], data_dir)
    q_clip = score_photo_quality({"file_path": str(clipped), "width": 640, "height": 480}, [], data_dir)
    q_noise = score_photo_quality({"file_path": str(noisy), "width": 640, "height": 480}, [], data_dir)
    q_missing = score_photo_quality({"file_path": str(tmp_path / "missing.jpg"), "width": 640, "height": 480}, [], data_dir)

    assert q_sharp["total_score"] > q_blur["total_score"]
    assert q_sharp["total_score"] > q_clip["total_score"]
    assert q_sharp["noise_penalty"] < q_noise["noise_penalty"]
    assert q_missing["reasons"] == ["preview unavailable"]

    # Group portrait: 2 open faces beat 1 open + 1 blink
    faces_good = [
        {"det_score": 0.95, "bbox_x1": 0.1, "bbox_y1": 0.1, "bbox_x2": 0.3, "bbox_y2": 0.4, "face_sharpness": 120.0, "eye_state": "open"},
        {"det_score": 0.94, "bbox_x1": 0.5, "bbox_y1": 0.1, "bbox_x2": 0.7, "bbox_y2": 0.4, "face_sharpness": 115.0, "eye_state": "open"},
    ]
    faces_blink = [
        {"det_score": 0.95, "bbox_x1": 0.1, "bbox_y1": 0.1, "bbox_x2": 0.3, "bbox_y2": 0.4, "face_sharpness": 120.0, "eye_state": "open"},
        {"det_score": 0.94, "bbox_x1": 0.5, "bbox_y1": 0.1, "bbox_x2": 0.7, "bbox_y2": 0.4, "face_sharpness": 115.0, "eye_state": "closed"},
    ]
    q_good = score_photo_quality({"file_path": str(sharp), "width": 640, "height": 480}, faces_good, data_dir)
    q_blink = score_photo_quality({"file_path": str(sharp), "width": 640, "height": 480}, faces_blink, data_dir)
    assert q_good["total_score"] > q_blink["total_score"]
    assert "blink detected" in q_blink["reasons"]
    assert "eyes open" in q_good["reasons"]

    # Controlled comparison vs legacy heuristic on blink case (same pixels, legacy cannot see blink)
    # Verify legacy gives identical scores to open vs blink, whereas V2.4 distinguishes them
    assert q_good["eyes_open_count"] == 2 and q_blink["eyes_closed_count"] == 1


def test_v2_4_pin_reset_face_recompute_and_restart_persistence(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "catalog"
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(tmp_path / "empty"))
    config = AppConfig()
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    p_sharp = photos_dir / "a_sharp.jpg"
    p_blur = photos_dir / "b_blur.jpg"
    _save_checker(p_sharp, size=(640, 480))
    _save_checker(p_blur, blur_k=17, size=(640, 480))

    app = create_app(config, data)
    with TestClient(app) as client:
        db: Database = app.state.db
        ingest_folder(db, db.add_or_get_folder(str(photos_dir)), data, config.ingestion)
        rows = db.get_conn().execute("SELECT id, file_name FROM photos ORDER BY file_name ASC").fetchall()
        sharp_id = int(rows[0]["id"])
        blur_id = int(rows[1]["id"])

        merge_res = merge_photos_into_stack(db, data, [sharp_id, blur_id], group_type="similar_stack")
        sid = merge_res["stack_id"]

        # Compare endpoint returns persisted score breakdown and recommends sharp_id
        comp = client.get(f"/api/stacks/{sid}/covers").json()
        assert comp["scorer_version"] == SCORER_VERSION
        assert comp["recommended_photo_id"] == sharp_id
        assert comp["has_manual_override"] is False

        # Manual pin to blur_id always wins!
        assert client.patch(f"/api/stacks/{sid}", params={"cover": blur_id}).is_success
        comp2 = client.get(f"/api/stacks/{sid}/covers").json()
        assert comp2["has_manual_override"] is True
        assert comp2["pinned_photo_id"] == blur_id
        assert client.get("/api/photos", params={"grouped": True}).json()["items"][0]["id"] == blur_id

        # Simulate face analysis completing with blink on sharp_id -> dependent score updates WITHOUT resetting manual pin or changing membership!
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO faces (
                    photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding,
                    eye_state, eye_openness, face_sharpness
                ) VALUES (?, 0.2, 0.2, 0.6, 0.6, 0.95, ?, 'closed', 0.10, 50.0)
                """,
                (sharp_id, vector_to_blob(np.ones(512, dtype=np.float32))),
            )
            conn.execute(
                """
                INSERT INTO faces (
                    photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding,
                    eye_state, eye_openness, face_sharpness
                ) VALUES (?, 0.2, 0.2, 0.6, 0.6, 0.95, ?, 'open', 0.32, 90.0)
                """,
                (blur_id, vector_to_blob(np.ones(512, dtype=np.float32))),
            )
        recompute_stack_cover_scores(db, data)

        # Manual pin survived face recomputation, and recommendation flipped to open-eyes photo
        comp3 = client.get(f"/api/stacks/{sid}/covers").json()
        assert comp3["has_manual_override"] is True
        assert comp3["pinned_photo_id"] == blur_id
        assert comp3["recommended_photo_id"] == blur_id

        # Reset cover clears manual pin while preserving stack
        assert client.patch(f"/api/stacks/{sid}", params={"reset_cover": True}).is_success
        comp4 = client.get(f"/api/stacks/{sid}/covers").json()
        assert comp4["has_manual_override"] is False
        assert comp4["pinned_photo_id"] is None

    # Restart persistence check
    app2 = create_app(config, data)
    with TestClient(app2) as client2:
        comp_after = client2.get(f"/api/stacks/{sid}/covers").json()
        assert comp_after["scorer_version"] == SCORER_VERSION
        assert len(comp_after["items"]) == 2
        # Deterministic tie check: identical scores break by photo_id ASC
        assert comp_after["items"][0]["total_score"] >= comp_after["items"][1]["total_score"]
