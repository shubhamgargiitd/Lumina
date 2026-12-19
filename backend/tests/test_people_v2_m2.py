from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso, vector_to_blob
from backend.services.identity_suggestions import (
    get_profile_suggestions,
    score_centroid_baseline,
)
from backend.services.people_ops import apply_face_overrides


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


def _ortho_pair(seed: int, dim: int = 512) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = _unit(rng.standard_normal(dim).astype(np.float32))
    b = rng.standard_normal(dim).astype(np.float32)
    b = _unit(b - float(np.dot(b, a)) * a)
    return a, b


def _seed_photo_and_face(
    conn,
    folder_id: int,
    photos_dir: Path,
    name: str,
    vec: np.ndarray | bytes,
    person_id: int | None,
    *,
    det_score: float = 0.95,
    bbox: tuple[float, float, float, float] = (0.2, 0.2, 0.6, 0.6),
    embedding_model: str | None = "buffalo_s",
    photo_id: int | None = None,
) -> tuple[int, int]:
    now = utc_now_iso()
    if photo_id is None:
        p_path = photos_dir / name
        Image.new("RGB", (80, 80), color=(90, 120, 150)).save(p_path)
        photo_id = int(
            conn.execute(
                """
                INSERT INTO photos (
                    folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                    width, height, effective_at, faces_processed, ingest_status, created_at, updated_at
                ) VALUES (?, ?, ?, 100, 1, ?, 80, 80, ?, 1, 'indexed', ?, ?)
                """,
                (folder_id, str(p_path), name, f"sha_{name}", now, now, now),
            ).lastrowid
        )
    blob = vec if isinstance(vec, bytes) else vector_to_blob(vec)
    face_id = int(
        conn.execute(
            """
            INSERT INTO faces (
                photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id, embedding_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (photo_id, bbox[0], bbox[1], bbox[2], bbox[3], det_score, blob, person_id, embedding_model),
        ).lastrowid
    )
    return photo_id, face_id


def test_m2_gate_two_appearances_lookalike_cooccurrence_rejection_and_ignore(tmp_path: Path) -> None:
    """Milestone 2 gate:
    - Confirmed profile with two different appearances (e.g. burst of appearance 1 + merged appearance 2)
      can surface an unseen new profile resembling appearance 2 (even where a centroid baseline is drowned out).
    - Unrelated lookalike (isolated/low support), co-occurring person, and rejected pair remain suppressed.
    - All suggestions can be dismissed/ignored without changing assignments, and rejections are reversible.
    """
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(AppConfig(), data_dir)

    app_v1, app_v2 = _ortho_pair(11)
    # Build second appearance at ~0.35 cosine to app_v1 (so a 25-vs-2 centroid stays strongly dominated by app_v1!)
    appearance_1 = app_v1
    appearance_2 = _unit(0.35 * app_v1 + 0.9367 * app_v2)
    rng = np.random.default_rng(123)
    stranger_vec, extra_ortho = _ortho_pair(99)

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

            def make_cluster(label: str) -> int:
                return int(
                    conn.execute(
                        "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES (?, 0, 0, 0, ?, ?)",
                        (label, now, now),
                    ).lastrowid
                )

            p_main = make_cluster("Main Profile")
            p_second_app = make_cluster("Second Appearance")
            p_unseen_match = make_cluster("Unseen Second-Appearance Match")
            p_isolated_lookalike = make_cluster("Isolated Lookalike")
            p_cooccur = make_cluster("Co-occurring Person")
            p_to_reject = make_cluster("Rejected Pair")

            # Main profile: 25 burst photos of appearance 1
            for i in range(25):
                v = _unit(appearance_1 + rng.normal(scale=0.015, size=512).astype(np.float32))
                _seed_photo_and_face(conn, folder_id, photos_dir, f"main_{i}.jpg", v, p_main)

            # Second appearance cluster: 2 photos of appearance 2 (user confirms merging into Main!)
            for i in range(2):
                v = _unit(appearance_2 + rng.normal(scale=0.015, size=512).astype(np.float32))
                _seed_photo_and_face(conn, folder_id, photos_dir, f"app2_{i}.jpg", v, p_second_app)

            # Unseen new profile resembling appearance 2 (cosine ~0.62 to appearance 2, ~0.22 to appearance 1!)
            for i in range(2):
                v = _unit(0.62 * appearance_2 + 0.78 * _unit(rng.normal(size=512).astype(np.float32)))
                # Wait: make it reproducible and truly ~0.62 to appearance_2
                noise = _unit(rng.standard_normal(512).astype(np.float32))
                noise = _unit(noise - float(np.dot(noise, appearance_2)) * appearance_2 - float(np.dot(noise, appearance_1)) * appearance_1)
                v = _unit(0.64 * appearance_2 + 0.768 * noise)
                _seed_photo_and_face(conn, folder_id, photos_dir, f"unseen_{i}.jpg", v, p_unseen_match)

            # Isolated lookalike: 1 face at 0.55 to appearance_1, 2 faces completely orthogonal
            _seed_photo_and_face(
                conn,
                folder_id,
                photos_dir,
                "look_0.jpg",
                _unit(0.55 * appearance_1 + 0.835 * extra_ortho),
                p_isolated_lookalike,
            )
            for i in range(2):
                _seed_photo_and_face(
                    conn,
                    folder_id,
                    photos_dir,
                    f"look_other_{i}.jpg",
                    _unit(rng.standard_normal(512).astype(np.float32)),
                    p_isolated_lookalike,
                )

            # Co-occurring person: shares a photo with p_main AND has matching embedding (e.g. twin / reflection)
            shared_pid, _ = _seed_photo_and_face(
                conn, folder_id, photos_dir, "shared_frame.jpg", appearance_1, p_main, bbox=(0.1, 0.1, 0.4, 0.4)
            )
            _seed_photo_and_face(
                conn,
                folder_id,
                photos_dir,
                "shared_frame.jpg",
                _unit(0.85 * appearance_1 + 0.52 * extra_ortho),
                p_cooccur,
                bbox=(0.5, 0.1, 0.9, 0.4),
                photo_id=shared_pid,
            )
            _seed_photo_and_face(
                conn,
                folder_id,
                photos_dir,
                "cooccur_2.jpg",
                _unit(0.85 * appearance_1 + 0.52 * extra_ortho),
                p_cooccur,
            )

            # Rejected pair: strong match that user will mark "Different people"
            for i in range(2):
                v = _unit(0.75 * appearance_1 + 0.66 * stranger_vec)
                _seed_photo_and_face(conn, folder_id, photos_dir, f"rej_{i}.jpg", v, p_to_reject)

            # Recompute counts for seeded clusters
            from backend.services.people_ops import _recompute_cluster_counts

            for cid in (p_main, p_second_app, p_unseen_match, p_isolated_lookalike, p_cooccur, p_to_reject):
                _recompute_cluster_counts(conn, cid)

        # Before confirming second appearance, confirm merging p_second_app into p_main
        ppl = client.get("/api/people").json()
        v = ppl["membership_version"]
        assert client.post(
            "/api/people/merge/batch",
            json={"target_id": p_main, "source_ids": [p_second_app], "expected_version": v},
        ).status_code == 200

        # Check centroid baseline vs multi-example scorer on unseen appearance-2 match!
        baseline_scores = score_centroid_baseline(db, p_main)
        unseen_baseline = next(x for x in baseline_scores if x["person_id"] == p_unseen_match)

        sug_res = client.get(f"/api/people/{p_main}/suggestions").json()
        cand_ids = [c["person_id"] for c in sug_res["candidates"]]

        # Unseen second-appearance match IS surfaced! (And centroid similarity was weak due to 26 vs 2 dilution)
        assert p_unseen_match in cand_ids
        assert unseen_baseline["similarity"] < 0.35
        unseen_cand = next(c for c in sug_res["candidates"] if c["person_id"] == p_unseen_match)
        assert unseen_cand["similarity"] > 0.50
        assert len(unseen_cand["candidate_sample_faces"]) >= 2
        assert len(unseen_cand["target_sample_faces"]) >= 2
        assert unseen_cand["reason"]

        # Co-occurring person and isolated lookalike are suppressed!
        assert p_cooccur not in cand_ids
        assert p_isolated_lookalike not in cand_ids

        # Rejected pair initially suggested, then "Different people" suppresses it durably (even across recluster!)
        assert p_to_reject in cand_ids
        def automatic_pairs(minimum=5):
            response = client.get("/api/people/review-pairs", params={"minimum": minimum})
            assert response.status_code == 200
            payload = response.json()
            assert payload["membership_version"] == db.get_membership_version()
            items = payload["items"]
            assert len({frozenset((x["target_id"], x["candidate_id"])) for x in items}) == len(items)
            assert all(x["target_face"] and x["candidate_face"] for x in items)
            return [(x["target_id"], x["candidate_id"]) for x in items]

        pairs = automatic_pairs()
        assert (p_main, p_unseen_match) in pairs
        assert (p_main, p_to_reject) in pairs
        assert (p_main, p_cooccur) not in pairs
        assert (p_main, p_isolated_lookalike) not in pairs
        assert automatic_pairs(100) == []
        rej_resp = client.post(
            f"/api/people/{p_main}/suggestions/reject",
            json={"candidate_id": p_to_reject, "expected_version": sug_res["membership_version"]},
        )
        assert rej_resp.status_code == 200
        rej_id = rej_resp.json()["rejection_id"]
        assert (p_main, p_to_reject) not in automatic_pairs()

        sug_after_rej = client.get(f"/api/people/{p_main}/suggestions").json()
        assert p_to_reject not in [c["person_id"] for c in sug_after_rej["candidates"]]

        # Verify rejection list + reversibility + temporary "Later" dismissal
        rej_list = client.get("/api/people/rejections").json()["items"]
        assert any(r["id"] == rej_id for r in rej_list)

        # Temporary "Later" hides p_unseen_match without creating a rejection or changing assignments
        dismiss_resp = client.post(
            f"/api/people/{p_main}/suggestions/dismiss",
            json={"candidate_id": p_unseen_match, "expected_version": sug_after_rej["membership_version"]},
        )
        assert dismiss_resp.status_code == 200
        assert (p_main, p_unseen_match) not in automatic_pairs()
        sug_after_later = client.get(f"/api/people/{p_main}/suggestions").json()
        assert p_unseen_match not in [c["person_id"] for c in sug_after_later["candidates"]]
        assert len(client.get("/api/people/rejections").json()["items"]) == 1  # "Later" is separate from rejection!

        # Verify no assignments changed from suggestions or dismissals
        ppl_now = client.get("/api/people").json()
        assert len(ppl_now["items"]) == 5

        # Reverse the durable rejection -> p_to_reject can be suggested again
        assert client.delete(f"/api/people/rejections/{rej_id}").status_code == 200
        assert (p_main, p_to_reject) in automatic_pairs()
        sug_restored = client.get(f"/api/people/{p_main}/suggestions").json()
        assert p_to_reject in [c["person_id"] for c in sug_restored["candidates"]]


def test_m2_invalid_vectors_mixed_models_determinism_and_cache_invalidation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(AppConfig(), data_dir)

    base_a, ortho = _ortho_pair(41)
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
            p1 = int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('P1', 0, 0, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )
            p2 = int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('P2', 0, 0, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )
            p_wrong_model = int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('OtherModel', 0, 0, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )
            p_wrong_dim = int(
                conn.execute(
                    "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES ('WrongDim', 0, 0, 0, ?, ?)",
                    (now, now),
                ).lastrowid
            )

            # P1 has valid faces + one NaN face + one zero vector face (both must be ignored safely!)
            _seed_photo_and_face(conn, folder_id, photos_dir, "p1_0.jpg", base_a, p1)
            _seed_photo_and_face(conn, folder_id, photos_dir, "p1_1.jpg", _unit(0.95 * base_a + 0.31 * ortho), p1)
            nan_vec = np.full(512, np.nan, dtype=np.float32).tobytes()
            zero_vec = np.zeros(512, dtype=np.float32).tobytes()
            _seed_photo_and_face(conn, folder_id, photos_dir, "p1_nan.jpg", nan_vec, p1)
            _seed_photo_and_face(conn, folder_id, photos_dir, "p1_zero.jpg", zero_vec, p1)

            # P2 valid match (also has a legacy NULL embedding_model face)
            _seed_photo_and_face(conn, folder_id, photos_dir, "p2_0.jpg", _unit(0.70 * base_a + 0.71 * ortho), p2)
            _seed_photo_and_face(
                conn,
                folder_id,
                photos_dir,
                "p2_1.jpg",
                _unit(0.72 * base_a + 0.69 * ortho),
                p2,
                embedding_model=None,
            )

            # Different model version -> must NEVER be mixed or suggested!
            _seed_photo_and_face(
                conn, folder_id, photos_dir, "wm_0.jpg", base_a, p_wrong_model, embedding_model="buffalo_l"
            )
            _seed_photo_and_face(
                conn, folder_id, photos_dir, "wm_1.jpg", base_a, p_wrong_model, embedding_model="buffalo_l"
            )

            # Incompatible dimension (128-D) -> must NEVER crash or be suggested!
            v128 = _unit(np.ones(128, dtype=np.float32)).tobytes()
            _seed_photo_and_face(conn, folder_id, photos_dir, "wd_0.jpg", v128, p_wrong_dim)
            _seed_photo_and_face(conn, folder_id, photos_dir, "wd_1.jpg", v128, p_wrong_dim)

            from backend.services.people_ops import _recompute_cluster_counts

            for cid in (p1, p2, p_wrong_model, p_wrong_dim):
                _recompute_cluster_counts(conn, cid)

        # Deterministic repeated ranking on identical data
        r1 = client.get(f"/api/people/{p1}/suggestions").json()
        r2 = client.get(f"/api/people/{p1}/suggestions").json()
        assert [c["person_id"] for c in r1["candidates"]] == [p2]
        assert [c["person_id"] for c in r2["candidates"]] == [p2]
        assert r1["candidates"][0]["similarity"] == r2["candidates"][0]["similarity"]

        # Cache invalidates when removing a face
        faces_p2 = client.get(f"/api/people/{p2}/faces").json()["faces"]
        assert client.delete(f"/api/people/{p2}/faces/{faces_p2[0]['id']}").status_code == 200
        # Only 1 face left in p2 (below 2-photo support) -> suggestion disappears after invalidation!
        r3 = client.get(f"/api/people/{p1}/suggestions").json()
        assert r3["candidates"] == []


def test_m2_rival_suppression_no_transitivity_rejected_merge_undo_and_recluster(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(AppConfig(), data_dir)

    base_a, ortho_1 = _ortho_pair(71)
    _, ortho_2 = _ortho_pair(72)
    # Make ortho_2 orthogonal to base_a and ortho_1
    ortho_2 = _unit(ortho_2 - float(np.dot(ortho_2, base_a)) * base_a - float(np.dot(ortho_2, ortho_1)) * ortho_1)
    rival_vec = _unit(0.15 * base_a + 0.98 * ortho_2)
    rng = np.random.default_rng(77)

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

            def make_cluster(name: str) -> int:
                return int(
                    conn.execute(
                        "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES (?, 0, 0, 0, ?, ?)",
                        (name, now, now),
                    ).lastrowid
                )

            p_a = make_cluster("A")
            p_b = make_cluster("B")
            p_rival = make_cluster("Rival")
            p_transitive_c = make_cluster("Transitive C")
            p_bridge_b = make_cluster("Bridge B")

            # A: base_a
            a_faces: List[int] = []
            for i in range(3):
                _, fid = _seed_photo_and_face(
                    conn, folder_id, photos_dir, f"a_{i}.jpg", _unit(base_a + rng.normal(scale=0.01, size=512).astype(np.float32)), p_a
                )
                a_faces.append(fid)

            # B: slightly similar to A (~0.47) but MUCH closer to Rival (~0.78)
            b_vec = _unit(0.47 * base_a + 0.78 * rival_vec + 0.41 * ortho_1)
            b_faces: List[int] = []
            for i in range(2):
                _, fid = _seed_photo_and_face(
                    conn, folder_id, photos_dir, f"b_{i}.jpg", _unit(b_vec + rng.normal(scale=0.008, size=512).astype(np.float32)), p_b
                )
                b_faces.append(fid)

            # Rival: matches B strongly (~0.78+), orthogonal to A (~0.15)
            for i in range(3):
                _seed_photo_and_face(
                    conn, folder_id, photos_dir, f"riv_{i}.jpg", _unit(rival_vec + rng.normal(scale=0.008, size=512).astype(np.float32)), p_rival
                )

            # Bridge B: matches A (~0.68) and matches Transitive C (~0.55), while A <-> C cosine is only ~0.10!
            _, ortho_3 = _ortho_pair(73)
            ortho_3 = _unit(
                ortho_3
                - float(np.dot(ortho_3, base_a)) * base_a
                - float(np.dot(ortho_3, ortho_1)) * ortho_1
                - float(np.dot(ortho_3, ortho_2)) * ortho_2
            )
            bridge_vec = _unit(0.68 * base_a + 0.49 * ortho_1 + 0.545 * ortho_3)
            c_vec = _unit(0.10 * base_a + 0.995 * ortho_1)
            for i in range(2):
                _seed_photo_and_face(conn, folder_id, photos_dir, f"br_{i}.jpg", bridge_vec, p_bridge_b)
                _seed_photo_and_face(conn, folder_id, photos_dir, f"tc_{i}.jpg", c_vec, p_transitive_c)

            from backend.services.people_ops import _recompute_cluster_counts

            for cid in (p_a, p_b, p_rival, p_bridge_b, p_transitive_c):
                _recompute_cluster_counts(conn, cid)

        sug_a = client.get(f"/api/people/{p_a}/suggestions").json()
        cand_ids_a = [c["person_id"] for c in sug_a["candidates"]]
        # Rival suppresses B for A; Transitive C is NOT suggested for A; Bridge B IS suggested for A
        assert p_b not in cand_ids_a
        assert p_transitive_c not in cand_ids_a
        assert p_bridge_b in cand_ids_a

        # Check no raw embeddings leak anywhere in JSON
        assert "embedding" not in str(sug_a).lower()

        # Reject (p_a, p_bridge_b) -> survives recluster AND prevents silent merge even if DBSCAN combines them!
        rej = client.post(
            f"/api/people/{p_a}/suggestions/reject",
            json={"candidate_id": p_bridge_b, "expected_version": sug_a["membership_version"]},
        )
        assert rej.status_code == 200

        # Simulate DBSCAN accidentally clustering A and Bridge B into the SAME cluster on recluster
        bridge_faces = [
            f["id"] for f in client.get(f"/api/people/{p_bridge_b}/faces").json()["faces"]
        ]
        db.replace_person_clusters(
            [
                {
                    "temp_id": 0,
                    "name": "Combined",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": a_faces[0],
                    "centroid_embedding": vector_to_blob(base_a),
                    "face_count": len(a_faces) + len(bridge_faces),
                    "photo_count": len(a_faces) + len(bridge_faces),
                }
            ],
            [(0, fid) for fid in a_faces + bridge_faces],
        )
        apply_face_overrides(db, data_dir)

        # Must remain two separate profiles, and still NOT suggest each other!
        ppl_after = client.get("/api/people").json()
        assert len(ppl_after["items"]) == 2
        id_a_now = next(p["id"] for p in ppl_after["items"] if p["photo_count"] == 3)
        id_br_now = next(p["id"] for p in ppl_after["items"] if p["photo_count"] == 2)
        assert id_br_now not in [c["person_id"] for c in client.get(f"/api/people/{id_a_now}/suggestions").json()["candidates"]]

        # Manual merge of rejected pair requires confirm_rejected=True; and Undo restores rejection!
        prev = client.post(
            "/api/people/merge/preview",
            json={"target_id": id_a_now, "source_ids": [id_br_now], "expected_version": ppl_after["membership_version"]},
        ).json()
        assert prev["rejected_pair_count"] == 1
        assert prev["requires_extra_confirmation"] is True
        assert client.post(
            "/api/people/merge/batch",
            json={"target_id": id_a_now, "source_ids": [id_br_now], "expected_version": ppl_after["membership_version"]},
        ).status_code == 409

        ok = client.post(
            "/api/people/merge/batch",
            json={
                "target_id": id_a_now,
                "source_ids": [id_br_now],
                "expected_version": ppl_after["membership_version"],
                "confirm_rejected": True,
            },
        )
        assert ok.status_code == 200
        assert client.get("/api/people/rejections").json()["items"] == []

        assert client.post(
            "/api/people/merge/undo",
            json={"expected_version": ok.json()["membership_version"]},
        ).status_code == 200
        assert len(client.get("/api/people/rejections").json()["items"]) == 1


def test_m2_latency_and_memory_benchmark(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(AppConfig(), data_dir)
    rng = np.random.default_rng(55)

    with TestClient(app) as client:
        db: Database = app.state.db
        now = utc_now_iso()
        pids: List[int] = []
        with db.write_tx() as conn:
            folder_id = int(
                conn.execute(
                    "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'idle')",
                    (str(photos_dir), now),
                ).lastrowid
            )
            for idx in range(25):
                cid = int(
                    conn.execute(
                        "INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at) VALUES (?, 0, 0, 0, ?, ?)",
                        (f"Bench {idx}", now, now),
                    ).lastrowid
                )
                pids.append(cid)
                base_v = _unit(rng.standard_normal(512).astype(np.float32))
                for f_i in range(8):
                    v = _unit(base_v + rng.normal(scale=0.02, size=512).astype(np.float32))
                    _seed_photo_and_face(conn, folder_id, photos_dir, f"b_{idx}_{f_i}.jpg", v, cid)
                from backend.services.people_ops import _recompute_cluster_counts

                _recompute_cluster_counts(conn, cid)

        cold = client.get(f"/api/people/{pids[0]}/suggestions").json()
        warm = client.get(f"/api/people/{pids[0]}/suggestions").json()
        assert cold["cache_memory_bytes"] > 0
        assert warm["latency_ms"] <= cold["latency_ms"] + 5.0
        # 25 profiles x <= 8 exemplars x 512 float32 = <= 410 KB (never an N*N face matrix)
        assert cold["cache_memory_bytes"] < 1_000_000
