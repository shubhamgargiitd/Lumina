from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Dict, List, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso, vector_to_blob
from backend.pipelines.faces import run_face_pipeline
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
from backend.services.face_recovery_eval import evaluate_recovery, load_label_rows
from backend.services.identity_diagnostics import ReadOnlyDatabase, diagnose_profile_misses
from backend.services.identity_suggestions import get_profile_suggestions
from backend.services.people_ops import (
    PeopleConflictError,
    apply_face_overrides,
    batch_merge_people,
    remove_face_from_person,
    rename_person,
    undo_last_merge,
)


def _unit(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return (vec / n).astype(np.float32) if n > 0 else vec.astype(np.float32)


def _ortho_basis(seed: int, dim: int = 512, count: int = 4) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    basis: List[np.ndarray] = []
    for _ in range(count):
        v = rng.standard_normal(dim).astype(np.float32)
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        basis.append(_unit(v))
    return basis


def _add_photo_and_face(
    conn: sqlite3.Connection,
    folder_id: int,
    photos_dir: Path,
    name: str,
    vec: np.ndarray | bytes,
    person_id: int | None,
    *,
    det_score: float = 0.95,
    embedding_model: str | None = "buffalo_s",
    taken_at: str | None = None,
    photo_id: int | None = None,
) -> Tuple[int, int]:
    now = utc_now_iso()
    eff = taken_at or now
    if photo_id is None:
        p_path = photos_dir / name
        Image.new("RGB", (64, 64), color=(100, 120, 140)).save(p_path)
        photo_id = int(
            conn.execute(
                """
                INSERT INTO photos (
                    folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                    width, height, taken_at, effective_at, faces_processed,
                    ingest_status, created_at, updated_at
                ) VALUES (?, ?, ?, 128, 1, ?, 64, 64, ?, ?, 1, 'indexed', ?, ?)
                """,
                (folder_id, str(p_path), name, f"sha_{name}", taken_at, eff, now, now),
            ).lastrowid
        )
    blob = vec if isinstance(vec, bytes) else vector_to_blob(vec)
    face_id = int(
        conn.execute(
            """
            INSERT INTO faces (
                photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                det_score, embedding, person_cluster_id, embedding_model
            ) VALUES (?, 0.15, 0.15, 0.55, 0.55, ?, ?, ?, ?)
            """,
            (photo_id, det_score, blob, person_id, embedding_model),
        ).lastrowid
    )
    return photo_id, face_id


def test_v2_1_m1_diagnostics_read_only_exclusions_and_disjoint_counts(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "gallery.db")
    basis = _ortho_basis(42, count=5)
    b0, b1, b2, b3, b4 = basis
    now = utc_now_iso()

    with db.write_tx() as conn:
        folder_id = int(
            conn.execute(
                "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'idle')",
                (str(photos_dir), now),
            ).lastrowid
        )

        def mk_cluster(label: str) -> int:
            return int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES (?, 0, 0, 0, ?, ?)",
                    (label, now, now),
                ).lastrowid
            )

        p_query = mk_cluster("Query")
        p_weak_2 = mk_cluster("Weak Two-Photo Fragment")
        p_singleton = mk_cluster("Singleton Profile")
        p_lookalike = mk_cluster("Lookalike")
        p_rival = mk_cluster("Strong Rival")
        p_rejected = mk_cluster("Rejected Match")
        p_two_app_match = mk_cluster("Two-Appearance Match")
        p_stranger1 = mk_cluster("Stranger 1")
        p_stranger2 = mk_cluster("Stranger 2")

        # Query has two appearances: b0 (4 photos) and b1 (2 photos)
        for i in range(4):
            _add_photo_and_face(conn, folder_id, photos_dir, f"q_a_{i}.jpg", b0, p_query)
        for i in range(2):
            _add_photo_and_face(conn, folder_id, photos_dir, f"q_b_{i}.jpg", _unit(0.30 * b0 + 0.95 * b1), p_query)

        # Weak two-photo fragment: low combined similarity (< 0.44)
        weak_v = _unit(0.32 * b0 + 0.94 * b2)
        _add_photo_and_face(conn, folder_id, photos_dir, "w1.jpg", weak_v, p_weak_2)
        _add_photo_and_face(conn, folder_id, photos_dir, "w2.jpg", weak_v, p_weak_2)

        # Singleton profile (1 face -> insufficient_examples)
        _add_photo_and_face(conn, folder_id, photos_dir, "s1.jpg", b0, p_singleton)

        # Lookalike vs Strong Rival: lookalike matches query (0.66), clears bg_margin, but matches Strong Rival strongly (>0.86)
        look_v = _unit(0.66 * b0 + 0.75 * b3)
        rival_v = _unit(0.20 * b0 + 0.98 * b3)
        for i in range(2):
            _add_photo_and_face(conn, folder_id, photos_dir, f"look_{i}.jpg", look_v, p_lookalike)
        for i in range(3):
            _add_photo_and_face(conn, folder_id, photos_dir, f"riv_{i}.jpg", rival_v, p_rival)

        # Rejected match (high similarity, but durably rejected)
        for i in range(2):
            _add_photo_and_face(conn, folder_id, photos_dir, f"rej_{i}.jpg", b0, p_rejected)

        # Two-appearance match (resembles Query's second appearance b1!)
        match_v = _unit(0.30 * b0 + 0.95 * b1)
        for i in range(2):
            _add_photo_and_face(conn, folder_id, photos_dir, f"m2_{i}.jpg", match_v, p_two_app_match)

        # Orthogonal strangers so background median reflects real library noise
        for i in range(2):
            _add_photo_and_face(conn, folder_id, photos_dir, f"st1_{i}.jpg", b4, p_stranger1)
            _add_photo_and_face(conn, folder_id, photos_dir, f"st2_{i}.jpg", -b4, p_stranger2)

        # Unassigned detections covering every disjoint category
        # 1. Eligible verified
        _add_photo_and_face(conn, folder_id, photos_dir, "u_ver.jpg", b0, None, embedding_model="buffalo_s")
        # 2. Eligible legacy NULL model
        _add_photo_and_face(conn, folder_id, photos_dir, "u_leg.jpg", b0, None, embedding_model=None)
        # 3. Invalid zero vector
        _add_photo_and_face(conn, folder_id, photos_dir, "u_inv.jpg", np.zeros(512, dtype=np.float32).tobytes(), None)
        # 4. Incompatible model
        _add_photo_and_face(conn, folder_id, photos_dir, "u_inc.jpg", b4, None, embedding_model="other_model")
        # 5. Same-photo conflict with Query
        q_pid, _ = _add_photo_and_face(conn, folder_id, photos_dir, "u_samephoto.jpg", b0, p_query)
        _add_photo_and_face(conn, folder_id, photos_dir, "u_samephoto.jpg", b4, None, photo_id=q_pid)
        # 6. Explicitly removed face
        _, rem_fid = _add_photo_and_face(conn, folder_id, photos_dir, "u_rem.jpg", b0, p_query)

        # Update counts
        for pid in (p_query, p_weak_2, p_singleton, p_lookalike, p_rival, p_rejected, p_two_app_match, p_stranger1, p_stranger2):
            conn.execute(
                """
                UPDATE person_clusters
                SET face_count = (SELECT COUNT(*) FROM faces WHERE person_cluster_id = ?),
                    photo_count = (SELECT COUNT(DISTINCT photo_id) FROM faces WHERE person_cluster_id = ?)
                WHERE id = ?
                """,
                (pid, pid, pid),
            )

    remove_face_from_person(db, p_query, rem_fid)
    from backend.services.people_ops import reject_person_pair
    reject_person_pair(db, p_query, p_rejected, reason="different people")

    before_sugg = get_profile_suggestions(db, p_query)
    assert before_sugg is not None
    assert [c["person_id"] for c in before_sugg["candidates"]] == [p_two_app_match]

    db.close()

    # Open strictly read-only
    ro_db = ReadOnlyDatabase(data_dir / "gallery.db")
    try:
        with pytest.raises(PermissionError):
            with ro_db.write_tx():
                pass

        report = diagnose_profile_misses(
            ro_db,
            p_query,
            expected_ids=[p_weak_2, p_singleton, p_lookalike, p_rejected, p_two_app_match],
        )
        by_cid = {item["candidate_id"]: item for item in report["expected_candidates"]}
        assert by_cid[p_weak_2]["first_exclusion"] in (
            "combined_score_threshold",
            "peak_similarity_below_threshold",
            "consistency_or_support_failure",
        )
        assert by_cid[p_singleton]["first_exclusion"] == "insufficient_examples"
        assert by_cid[p_lookalike]["first_exclusion"] == "rival_suppression"
        assert by_cid[p_rejected]["first_exclusion"] == "prior_rejection"
        assert by_cid[p_two_app_match]["first_exclusion"] == "surfaced"
        # Verify both directions present
        assert by_cid[p_two_app_match]["reverse_candidate_to_query"] is not None
        assert by_cid[p_weak_2]["reverse_candidate_to_query"] is not None

        dc = report["detection_counts"]
        part = dc["disjoint_assignment_partition"]
        assert (
            part["assigned"] + part["explicitly_removed"] + part["unassigned_non_removed"]
            == dc["total_indexed_detections"]
        )
        ub = dc["unassigned_disjoint_breakdown"]
        assert (
            ub["invalid_vector"]
            + ub["incompatible_model_or_dim"]
            + ub["excluded_same_photo_conflict"]
            + ub["excluded_prior_rejection"]
            + ub["excluded_temporary_dismissal"]
            + ub["eligible_verified_model"]
            + ub["eligible_legacy_unknown_model"]
            == part["unassigned_non_removed"]
        )
        assert ub["eligible_verified_model"] == 1
        assert ub["eligible_legacy_unknown_model"] == 1
        assert ub["invalid_vector"] == 1
        assert ub["incompatible_model_or_dim"] == 1
        assert ub["excluded_same_photo_conflict"] == 1
        assert part["explicitly_removed"] == 1
    finally:
        ro_db.close()

    # Confirm diagnostics caused zero changes to V2 suggestions
    db2 = Database(data_dir / "gallery.db")
    after_sugg = get_profile_suggestions(db2, p_query)
    assert after_sugg["candidates"] == before_sugg["candidates"]
    db2.close()


def test_v2_1_m2_gate_assign_recluster_twice_undo_and_conflicts(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(AppConfig(), data_dir)

    b0, b1, b2 = _ortho_basis(77, count=3)

    with TestClient(app) as client:
        db: Database = app.state.db
        now = utc_now_iso()
        with db.write_tx() as conn:
            folder_id = int(
                conn.execute(
                    "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'idle')",
                    (str(photos_dir), now),
                ).lastrowid
            )
            p_target = int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('Target Alice', 1, 0, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )
            p_other = int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('Other Bob', 1, 0, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )

            _, t_f1 = _add_photo_and_face(conn, folder_id, photos_dir, "t1.jpg", b0, p_target)
            _, t_f2 = _add_photo_and_face(conn, folder_id, photos_dir, "t2.jpg", b0, p_target)
            _, o_f1 = _add_photo_and_face(conn, folder_id, photos_dir, "o1.jpg", b2, p_other)
            _, o_f2 = _add_photo_and_face(conn, folder_id, photos_dir, "o2.jpg", b2, p_other)

            # Two unassigned faces from different photos matching second appearance / target
            _, u_f1 = _add_photo_and_face(conn, folder_id, photos_dir, "u1.jpg", b1, None)
            _, u_f2 = _add_photo_and_face(conn, folder_id, photos_dir, "u2.jpg", b0, None)
            # Two unassigned faces in the SAME photo (must block selecting both!)
            same_pid, u_same1 = _add_photo_and_face(conn, folder_id, photos_dir, "same2.jpg", b0, None)
            _, u_same2 = _add_photo_and_face(conn, folder_id, photos_dir, "same2.jpg", b2, None, photo_id=same_pid)
            # Unassigned face in a photo that already has Target Alice
            t_same_pid, _ = _add_photo_and_face(conn, folder_id, photos_dir, "tsame.jpg", b0, p_target)
            _, u_conflict_target = _add_photo_and_face(conn, folder_id, photos_dir, "tsame.jpg", b2, None, photo_id=t_same_pid)
            # Unassigned face with invalid embedding (must still appear in Browse all!)
            _, u_no_emb = _add_photo_and_face(conn, folder_id, photos_dir, "noemb.jpg", b"\x00\x00\x00\x00", None)

            for pid in (p_target, p_other):
                conn.execute(
                    """
                    UPDATE person_clusters
                    SET face_count = (SELECT COUNT(*) FROM faces WHERE person_cluster_id = ?),
                        photo_count = (SELECT COUNT(DISTINCT photo_id) FROM faces WHERE person_cluster_id = ?)
                    WHERE id = ?
                    """,
                    (pid, pid, pid),
                )

        # 1. Browse all works even with invalid embedding present; same-photo target flagged
        browse_res = client.get(f"/api/people/unassigned-faces?target_person_id={p_target}&mode=all&limit=50")
        assert browse_res.status_code == 200
        browse_data = browse_res.json()
        by_fid = {item["face_id"]: item for item in browse_data["items"]}
        assert u_no_emb in by_fid
        assert by_fid[u_no_emb]["embedding_status"] == "unavailable"
        assert by_fid[u_conflict_target]["same_photo_as_target"] is True
        assert by_fid[u_f1]["same_photo_as_target"] is False

        # 2. Guard against selecting two faces from same photo, or face on photo already containing target
        r_dup_photo = client.post(
            "/api/people/unassigned-faces/assign",
            json={"target_id": p_target, "face_ids": [u_same1, u_same2]},
        )
        assert r_dup_photo.status_code == 409
        r_target_photo = client.post(
            "/api/people/unassigned-faces/assign",
            json={"target_id": p_target, "face_ids": [u_conflict_target]},
        )
        assert r_target_photo.status_code == 409

        # 3. Stale version rejection
        ver = browse_data["membership_version"]
        r_stale = client.post(
            "/api/people/unassigned-faces/assign",
            json={"target_id": p_target, "face_ids": [u_f1], "expected_version": ver - 1},
        )
        assert r_stale.status_code == 409

        # 4. Clustering race guard
        with db.clustering_section():
            r_race = client.post(
                "/api/people/unassigned-faces/assign",
                json={"target_id": p_target, "face_ids": [u_f1], "expected_version": ver},
            )
            assert r_race.status_code == 409

        # 5. Forced mid-transaction failure rolls back completely
        def boom(_conn):
            raise RuntimeError("injected mid-tx failure")

        with pytest.raises(RuntimeError):
            assign_unassigned_faces(
                db, data_dir, p_target, [u_f1, u_f2], expected_version=ver, _mid_tx_hook=boom
            )
        assert db.get_conn().execute("SELECT person_cluster_id FROM faces WHERE id = ?", (u_f1,)).fetchone()[0] is None

        # 6. Reject u_same1 for Target Alice -> hidden for Alice, still visible for Other Bob, then restore
        rej_res = client.post(
            f"/api/people/{p_target}/missing-faces/reject",
            json={"face_id": u_same1, "reason": "wrong person"},
        )
        assert rej_res.status_code == 200
        alice_ranked = client.get(f"/api/people/unassigned-faces?target_person_id={p_target}&mode=ranked").json()
        assert all(it["face_id"] != u_same1 for it in alice_ranked["items"])
        bob_all = client.get(f"/api/people/unassigned-faces?target_person_id={p_other}&mode=all&limit=50").json()
        assert any(it["face_id"] == u_same1 for it in bob_all["items"])
        rej_list = client.get(f"/api/people/{p_target}/missing-faces/rejections").json()["items"]
        assert len(rej_list) == 1
        del_rej = client.delete(f"/api/people/{p_target}/missing-faces/rejections/{rej_list[0]['id']}")
        assert del_rej.status_code == 200

        # 7. Dismiss & restore dismissed
        dis_res = client.post(f"/api/people/{p_target}/missing-faces/dismiss", json={"face_id": u_f2})
        assert dis_res.status_code == 200
        alice_after_dis = client.get(f"/api/people/unassigned-faces?target_person_id={p_target}&mode=ranked").json()
        assert all(it["face_id"] != u_f2 for it in alice_after_dis["items"])
        assert alice_after_dis["dismissed_count"] == 1
        rest_dis = client.post(f"/api/people/{p_target}/missing-faces/restore-dismissed")
        assert rest_dis.status_code == 200

        # 8. Preview & confirm assignment of two faces from different photos
        cur_ver = client.get("/api/people").json()["membership_version"]
        prev_res = client.post(
            "/api/people/unassigned-faces/preview",
            json={"target_id": p_target, "face_ids": [u_f1, u_f2], "expected_version": cur_ver},
        )
        assert prev_res.status_code == 200
        prev_data = prev_res.json()
        assert prev_data["current_photo_count"] == 3
        assert prev_data["new_distinct_photo_count"] == 5
        assert prev_data["added_photo_count"] == 2

        assign_res = client.post(
            "/api/people/unassigned-faces/assign",
            json={"target_id": p_target, "face_ids": [u_f1, u_f2], "expected_version": cur_ver},
        )
        assert assign_res.status_code == 200
        assert assign_res.json()["photo_count"] == 5

        # Unrelated subsequent edit on Other Bob (must survive undo!)
        rename_person(db, p_other, "Renamed Bob")

    # 9. Restart & recluster twice with shuffled cluster IDs and DBSCAN noise
    # Delete original anchor t_f1 to verify surviving anchor + assigned faces survive!
    with db.write_tx() as conn:
        conn.execute("DELETE FROM faces WHERE id = ?", (t_f1,))
        # Shuffled recluster #1: put u_f1, u_f2 as DBSCAN noise (None), assign t_f2 to high cluster ID 99
        db.replace_person_clusters(
            [
                {
                    "temp_id": 0,
                    "name": "Person 99",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": o_f1,
                    "centroid_embedding": vector_to_blob(b2),
                    "face_count": 2,
                    "photo_count": 2,
                },
                {
                    "temp_id": 1,
                    "name": "Person 100",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": t_f2,
                    "centroid_embedding": vector_to_blob(b0),
                    "face_count": 2,
                    "photo_count": 2,
                },
            ],
            [(0, o_f1), (0, o_f2), (1, t_f2), (1, t_same_pid + 1), (None, u_f1), (None, u_f2)],
        )
        apply_face_overrides(db, data_dir)

        # Shuffled recluster #2: reverse order + everything noise
        db.replace_person_clusters(
            [
                {
                    "temp_id": 0,
                    "name": "Person 55",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": o_f1,
                    "centroid_embedding": vector_to_blob(b2),
                    "face_count": 2,
                    "photo_count": 2,
                },
            ],
            [(0, o_f1), (0, o_f2), (None, t_f2), (None, u_f1), (None, u_f2)],
        )
        apply_face_overrides(db, data_dir)

    app2 = create_app(AppConfig(), data_dir)
    with TestClient(app2) as client2:
        ppl = client2.get("/api/people").json()
        assert ppl["can_undo_assignment"] is True
        alice = next(p for p in ppl["items"] if p["name"] == "Target Alice")
        bob = next(p for p in ppl["items"] if p["name"] == "Renamed Bob")
        assert alice["photo_count"] == 4  # t2, tsame, u1, u2 (t1 was deleted)
        assert bob["photo_count"] == 2

        # 10. Undo assignment restores original memberships while preserving Renamed Bob!
        undo_res = client2.post(
            "/api/people/unassigned-faces/undo",
            json={"expected_version": ppl["membership_version"]},
        )
        assert undo_res.status_code == 200
        undo_data = undo_res.json()
        assert undo_data["unassigned_count"] == 2
        assert undo_data["target_person"]["photo_count"] == 2
        ppl_after = client2.get("/api/people").json()
        assert ppl_after["can_undo_assignment"] is False
        assert any(p["name"] == "Renamed Bob" for p in ppl_after["items"])

        # 11. Test interaction with later profile merge & merge undo
        alice_id = next(p["id"] for p in ppl_after["items"] if p["name"] == "Target Alice")
        bob_id = next(p["id"] for p in ppl_after["items"] if p["name"] == "Renamed Bob")
        # Assign u_f1 to Alice, then merge Bob into Alice -> undo assignment must refuse safely until merge is undone!
        a2 = client2.post(
            "/api/people/unassigned-faces/assign",
            json={"target_id": alice_id, "face_ids": [u_f1]},
        )
        assert a2.status_code == 200
        m2 = client2.post(
            "/api/people/merge/batch",
            json={"target_id": alice_id, "source_ids": [bob_id]},
        )
        assert m2.status_code == 200
        u_conflict = client2.post("/api/people/unassigned-faces/undo", json={})
        assert u_conflict.status_code == 409

        # Undo merge -> restores Bob & Alice; now undo assignment succeeds cleanly!
        um = client2.post("/api/people/merge/undo", json={})
        assert um.status_code == 200
        u_ok = client2.post("/api/people/unassigned-faces/undo", json={})
        assert u_ok.status_code == 200


def test_v2_1_m3_ranking_and_offline_eval(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "gallery.db")
    b0, b1, b2 = _ortho_basis(91, count=3)
    now = utc_now_iso()

    with db.write_tx() as conn:
        folder_id = int(
            conn.execute(
                "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'idle')",
                (str(photos_dir), now),
            ).lastrowid
        )
        p_target = int(
            conn.execute(
                "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('MultiApp', 1, 0, 0, ?, ?)",
                (now, now),
            ).lastrowid
        )
        p_other = int(
            conn.execute(
                "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('Other', 1, 0, 0, ?, ?)",
                (now, now),
            ).lastrowid
        )

        # 20 photos of b0 + 2 photos of b1 (second appearance) in p_target
        for i in range(20):
            _add_photo_and_face(
                conn, folder_id, photos_dir, f"t0_{i}.jpg", b0, p_target,
                taken_at=f"2026-01-01T10:{i:02d}:00+00:00",
            )
        app2_vec = _unit(0.25 * b0 + 0.968 * b1)
        for i in range(2):
            _add_photo_and_face(
                conn, folder_id, photos_dir, f"t1_{i}.jpg", app2_vec, p_target,
                taken_at=f"2026-01-05T14:0{i}:00+00:00",
            )
        for i in range(3):
            _add_photo_and_face(conn, folder_id, photos_dir, f"oth_{i}.jpg", b2, p_other)

        # Unassigned positive matching appearance 2 (b1) on a separate day
        _, u_pos = _add_photo_and_face(
            conn, folder_id, photos_dir, "u_pos.jpg", app2_vec, None,
            taken_at="2026-01-10T12:00:00+00:00",
        )
        # Unassigned hard negative matching Other (b2)
        _, u_neg = _add_photo_and_face(
            conn, folder_id, photos_dir, "u_neg.jpg", b2, None,
            taken_at="2026-01-11T12:00:00+00:00",
        )
        # Unassigned unsure face
        _, u_unsure = _add_photo_and_face(
            conn, folder_id, photos_dir, "u_unsure.jpg", _unit(0.40 * b0 + 0.91 * b2), None,
            taken_at="2026-01-12T12:00:00+00:00",
        )

        for pid in (p_target, p_other):
            conn.execute(
                """
                UPDATE person_clusters
                SET face_count = (SELECT COUNT(*) FROM faces WHERE person_cluster_id = ?),
                    photo_count = (SELECT COUNT(DISTINCT photo_id) FROM faces WHERE person_cluster_id = ?)
                WHERE id = ?
                """,
                (pid, pid, pid),
            )

    # Multi-exemplar catches appearance 2 even when centroid is diluted by 20:2 ratio!
    cent = list_unassigned_faces(db, target_person_id=p_target, mode="ranked", scoring_mode="centroid")
    mult = list_unassigned_faces(db, target_person_id=p_target, mode="ranked", scoring_mode="multi_exemplar")
    assert any(it["face_id"] == u_pos for it in mult["items"])
    assert all(it["face_id"] != u_neg for it in mult["items"])
    assert len(mult["items"]) <= 10
    # Centroid score on u_pos is diluted below multi_exemplar peak
    mult_pos = next(it for it in mult["items"] if it["face_id"] == u_pos)
    assert mult_pos["peak_similarity"] > 0.95
    assert all(it["face_id"] != u_pos for it in cent["items"])  # centroid diluted to ~0.33 < 0.36

    # Deterministic repeat ranking
    mult2 = list_unassigned_faces(db, target_person_id=p_target, mode="ranked", scoring_mode="multi_exemplar")
    assert [it["face_id"] for it in mult["items"]] == [it["face_id"] for it in mult2["items"]]

    # Offline evaluation CLI CSV round-trip
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(
        "\n".join(
            [
                "task,query_id,candidate_id,label,split",
                f"unassigned,{p_target},{u_pos},same,holdout",
                f"unassigned,{p_target},{u_neg},different,holdout",
                f"unassigned,{p_target},{u_unsure},unsure,holdout",
            ]
        ),
        encoding="utf-8",
    )
    db.close()

    ro_db = ReadOnlyDatabase(data_dir / "gallery.db")
    try:
        rows = load_label_rows(labels_csv)
        ev = evaluate_recovery(ro_db, rows, split_filter="holdout")
        t2 = ev["task2_unassigned_faces"]
        assert t2["multi_exemplar"]["known_positives_retrieved_top10"]["numerator"] == 1
        assert t2["multi_exemplar"]["known_positives_retrieved_top10"]["denominator"] == 1
        assert t2["multi_exemplar"]["reviewed_top10_wrong"] == 0
        assert t2["centroid"]["known_positives_retrieved_top10"]["numerator"] == 0
    finally:
        ro_db.close()
