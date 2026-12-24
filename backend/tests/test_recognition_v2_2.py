from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso, vector_to_blob
from backend.pipelines.face_adapter import (
    OfflineModelError,
    import_local_face_model,
    inspect_face_model_dir,
    inventory_face_models,
    load_offline_face_analyzer,
    preprocess_for_recognition,
)
from backend.pipelines.faces import run_face_pipeline
from backend.services.identity_suggestions import select_profile_exemplars
from backend.services.recognition_benchmark import run_benchmark_suite


def _models_dir() -> Path:
    return Path("data/models").resolve()


def test_v2_2_inventory_and_strict_offline_guard(tmp_path: Path) -> None:
    inv = inventory_face_models(_models_dir())
    assert "buffalo_s" in inv["installed_usable_models"]
    assert inv["packs"]["buffalo_s"]["usable"] is True
    assert inv["packs"]["buffalo_s"]["embedding_dim"] == 512
    empty = inventory_face_models(tmp_path / "empty_models")
    assert empty["packs"]["buffalo_l"]["usable"] is False
    assert empty["packs"]["buffalo_l"]["provenance"] == "absent"

    # Must fail fast offline without downloading anything
    with pytest.raises(OfflineModelError):
        load_offline_face_analyzer("buffalo_l", tmp_path / "empty_models", prefer_gpu=False)


def test_v2_2_offline_model_import_validation_and_zipslip(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    # 1. Missing source
    with pytest.raises(OfflineModelError):
        import_local_face_model(tmp_path / "missing.zip", models_dir)

    # 2. Incomplete pack (missing recognition model)
    incomplete = tmp_path / "incomplete_pack"
    incomplete.mkdir()
    src_det = _models_dir() / "insightface" / "models" / "buffalo_s" / "det_500m.onnx"
    shutil.copy2(src_det, incomplete / "det_500m.onnx")
    with pytest.raises(OfflineModelError):
        import_local_face_model(incomplete, models_dir, model_name="bad_pack")

    # 3. Corrupt onnx file
    corrupt = tmp_path / "corrupt_pack"
    corrupt.mkdir()
    (corrupt / "det_500m.onnx").write_bytes(b"not an onnx protobuf")
    (corrupt / "w600k_mbf.onnx").write_bytes(b"corrupt")
    with pytest.raises(OfflineModelError):
        import_local_face_model(corrupt, models_dir, model_name="corrupt_pack")

    # 4. ZipSlip path traversal protection
    bad_zip = tmp_path / "zipslip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.onnx", b"bad")
    with pytest.raises(OfflineModelError, match="Unsafe zip member"):
        import_local_face_model(bad_zip, models_dir, model_name="evil")

    # 5. Valid zip import with nested folder
    good_zip = tmp_path / "custom_local.zip"
    src_rec = _models_dir() / "insightface" / "models" / "buffalo_s" / "w600k_mbf.onnx"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.write(src_det, arcname="custom_local/det_500m.onnx")
        zf.write(src_rec, arcname="custom_local/w600k_mbf.onnx")
    info = import_local_face_model(good_zip, models_dir, model_name="custom_local")
    assert info.usable is True
    assert info.embedding_dim == 512
    assert "detection" in info.roles_present
    assert "recognition" in info.roles_present

    # Refuse overwriting baseline buffalo_s accidentally
    with pytest.raises(OfflineModelError):
        import_local_face_model(good_zip, models_dir, model_name="buffalo_s")


def test_v2_2_preprocessing_and_embedding_space_isolation(tmp_path: Path) -> None:
    # Conservative preprocessing does not mutate input array
    dark = np.full((64, 64, 3), 24, dtype=np.uint8)
    orig = preprocess_for_recognition(dark, "orig_v1")
    assert np.array_equal(orig, dark)
    enhanced = preprocess_for_recognition(dark, "clahe_luma_v1")
    assert enhanced.shape == dark.shape
    assert float(enhanced.mean()) > float(dark.mean())

    # Embedding space isolation in SQLite clustering and exemplar selection
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir()
    db = Database(data_dir / "gallery.db")
    now = utc_now_iso()
    rng = np.random.default_rng(5)
    v_base = rng.standard_normal(512).astype(np.float32)
    v_base /= np.linalg.norm(v_base)

    with db.write_tx() as conn:
        fid = int(
            conn.execute(
                "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'idle')",
                (str(photos_dir), now),
            ).lastrowid
        )
        face_ids: list[int] = []
        for idx, (model_name, preproc, dim) in enumerate(
            [
                ("buffalo_s", "orig_v1", 512),
                ("buffalo_s", "orig_v1", 512),
                ("buffalo_s", "clahe_luma_v1", 512),
                ("buffalo_l", "orig_v1", 512),
                ("alt_dim", "orig_v1", 256),
            ]
        ):
            p = photos_dir / f"p_{idx}.jpg"
            p.write_bytes(b"stub")
            pid = int(
                conn.execute(
                    """
                    INSERT INTO photos (
                        folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                        width, height, effective_at, faces_processed, ingest_status, created_at, updated_at
                    ) VALUES (?, ?, ?, 4, 1, ?, 64, 64, ?, 1, 'indexed', ?, ?)
                    """,
                    (fid, str(p), p.name, f"sha_{idx}", now, now, now),
                ).lastrowid
            )
            vec = v_base[:dim].copy()
            vec /= np.linalg.norm(vec)
            face_id = int(
                conn.execute(
                    """
                    INSERT INTO faces (
                        photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding,
                        embedding_model, embedding_fingerprint, preprocessing_version, embedding_dim
                    ) VALUES (?, 0.1, 0.1, 0.5, 0.5, 0.9, ?, ?, ?, ?, ?)
                    """,
                    (pid, vector_to_blob(vec), model_name, f"{model_name}:fp", preproc, dim),
                ).lastrowid
            )
            face_ids.append(face_id)

        # Store isolated experimental embedding in face_embeddings_alt without touching faces.embedding
        conn.execute(
            """
            INSERT INTO face_embeddings_alt (
                face_id, model_name, model_fingerprint, preprocessing_version, embedding_dim, embedding, created_at
            ) VALUES (?, 'buffalo_s', 'buffalo_s:test', 'clahe_luma_v1', 512, ?, ?)
            """,
            (face_ids[0], vector_to_blob(v_base), now),
        )

    cfg = AppConfig()
    res = run_face_pipeline(db, data_dir, _models_dir(), cfg.faces, cfg.hardware)
    assert res["people_clusters"] == 1  # Only the 2 (buffalo_s, orig_v1, 512) faces clustered together!

    rows = db.get_conn().execute("SELECT id, person_cluster_id FROM faces ORDER BY id ASC").fetchall()
    assert rows[0]["person_cluster_id"] is not None
    assert rows[0]["person_cluster_id"] == rows[1]["person_cluster_id"]
    assert rows[2]["person_cluster_id"] is None  # clahe_luma_v1 isolated
    assert rows[3]["person_cluster_id"] is None  # buffalo_l isolated
    assert rows[4]["person_cluster_id"] is None  # 256-d isolated

    # select_profile_exemplars also isolates spaces
    all_rows = db.get_conn().execute(
        "SELECT f.*, p.thumbnail_path FROM faces f JOIN photos p ON p.id = f.photo_id"
    ).fetchall()
    ex_mat, _, ex_dim = select_profile_exemplars(
        all_rows, model_name="buffalo_s", preprocessing_version="orig_v1"
    )
    assert ex_mat.shape == (2, 512)
    assert ex_dim == 512
    # A standalone snapshot lacks config.yaml. Recover a single known model
    # from its face records so future scans never mix the two spaces.
    with db.write_tx() as conn:
        conn.execute("UPDATE faces SET embedding_model='buffalo_l'")
    db.close()
    with TestClient(create_app(AppConfig(), data_dir, defer_probe=True)) as client:
        assert client.get("/api/settings").json()["faces"]["model_name"] == "buffalo_l"


def test_v2_2_real_package_benchmark_suite() -> None:
    report = run_benchmark_suite(_models_dir(), split_filter="holdout", prefer_gpu=False)
    assert report["source_kind"] == "package_fixture_stress_test"
    expected = {"buffalo_s"}
    if report["inventory"]["packs"]["buffalo_l"]["usable"]:
        expected.add("buffalo_l")
    else:
        assert "buffalo_l" in report["pending_models"]
    assert {c["model_name"] for c in report["comparisons"]} == expected
    assert len(report["comparisons"]) == 3 * len(expected)
    for comp in report["comparisons"]:
        assert comp["examples_evaluated"] == 42
        assert comp["top1_retrieval"]["denominator"] > 0
        assert comp["top1_retrieval"]["numerator"] <= comp["top5_retrieval"]["numerator"]
        assert comp["stage_errors"]["embedding_failures"] == 0
        assert comp["embedding_dim"] == 512
        assert "stage_errors" in comp
        assert "by_condition" in comp
        assert comp["inference_time_ms"] > 0
