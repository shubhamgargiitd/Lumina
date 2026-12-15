from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso, vector_to_blob
from backend.pipelines.faces import run_face_pipeline
from backend.routes.people import router as people_router
from backend.services.people_ops import apply_face_overrides


def _make_unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _create_five_profile_fixture(
    tmp_path: Path,
    *,
    counts: Tuple[int, ...] = (87, 3, 3, 2, 2),
    unrelated_count: int = 4,
    overlapping_photo: bool = False,
) -> Tuple[TestClient, Database, Path, Dict[str, object]]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "gallery.db")
    db.init_schema()

    photos_dir = tmp_path / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now_iso()

    total_target_photos = sum(counts)
    base_vec = _make_unit_vec(101)
    unrelated_vec = _make_unit_vec(202)
    rng = np.random.default_rng(7)

    cluster_ids: List[int] = []
    cluster_face_ids: Dict[int, List[int]] = {}
    cluster_photo_ids: Dict[int, List[int]] = {}

    with db.write_tx() as conn:
        folder_id = conn.execute(
            "INSERT INTO folders (path, added_at, status) VALUES (?, ?, 'idle')",
            (str(photos_dir), now),
        ).lastrowid

        # Create 5 fragmented clusters matching (87, 3, 3, 2, 2) = 97 photos + 1 unrelated cluster
        photo_idx = 0
        created_photo_ids: List[int] = []
        for g_idx, cnt in enumerate(counts):
            cid = conn.execute(
                """
                INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at)
                VALUES (?, 0, ?, ?, ?, ?)
                """,
                (f"Profile {g_idx + 1}", cnt, cnt, now, now),
            ).lastrowid
            cluster_ids.append(int(cid))
            cluster_face_ids[int(cid)] = []
            cluster_photo_ids[int(cid)] = []

            for k in range(cnt):
                if overlapping_photo and g_idx == 1 and k == 0:
                    # Reuse the first photo ID of group 0 so the union is smaller than the sum
                    pid = created_photo_ids[0]
                else:
                    p_path = photos_dir / f"img_{photo_idx:03d}.jpg"
                    Image.new("RGB", (64, 64), color=(120 + (photo_idx % 80), 90, 80)).save(p_path)
                    pid = conn.execute(
                        """
                        INSERT INTO photos (
                            folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                            width, height, effective_at, faces_processed, ingest_status, created_at, updated_at
                        ) VALUES (?, ?, ?, 100, 1, ?, 64, 64, ?, 1, 'indexed', ?, ?)
                        """,
                        (folder_id, str(p_path), p_path.name, f"sha_{photo_idx}", now, now, now),
                    ).lastrowid
                    created_photo_ids.append(int(pid))
                    photo_idx += 1

                vec = base_vec + rng.normal(scale=0.015, size=512).astype(np.float32)
                fid = conn.execute(
                    """
                    INSERT INTO faces (photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id)
                    VALUES (?, 0.1, 0.1, 0.5, 0.5, ?, ?, ?)
                    """,
                    (pid, 0.95 - 0.001 * k, vector_to_blob(vec), cid),
                ).lastrowid
                cluster_face_ids[int(cid)].append(int(fid))
                cluster_photo_ids[int(cid)].append(int(pid))

            conn.execute(
                "UPDATE person_clusters SET representative_face_id = ?, face_count = ?, photo_count = ? WHERE id = ?",
                (
                    cluster_face_ids[int(cid)][0],
                    len(cluster_face_ids[int(cid)]),
                    len(set(cluster_photo_ids[int(cid)])),
                    cid,
                ),
            )

        # Unrelated profile
        unrel_cid = conn.execute(
            """
            INSERT INTO person_clusters (name, is_user_named, face_count, photo_count, created_at, updated_at)
            VALUES ('Unrelated Friend', 1, ?, ?, ?, ?)
            """,
            (unrelated_count, unrelated_count, now, now),
        ).lastrowid
        unrel_faces: List[int] = []
        for k in range(unrelated_count):
            p_path = photos_dir / f"unrel_{k:03d}.jpg"
            Image.new("RGB", (64, 64), color=(20, 80, 180)).save(p_path)
            pid = conn.execute(
                """
                INSERT INTO photos (
                    folder_id, file_path, file_name, file_size, mtime_ns, sha256,
                    width, height, effective_at, faces_processed, ingest_status, created_at, updated_at
                ) VALUES (?, ?, ?, 100, 1, ?, 64, 64, ?, 1, 'indexed', ?, ?)
                """,
                (folder_id, str(p_path), p_path.name, f"unrel_sha_{k}", now, now, now),
            ).lastrowid
            vec = unrelated_vec + rng.normal(scale=0.01, size=512).astype(np.float32)
            fid = conn.execute(
                """
                INSERT INTO faces (photo_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, embedding, person_cluster_id)
                VALUES (?, 0.2, 0.2, 0.6, 0.6, 0.96, ?, ?)
                """,
                (pid, vector_to_blob(vec), unrel_cid),
            ).lastrowid
            unrel_faces.append(int(fid))
        conn.execute(
            "UPDATE person_clusters SET representative_face_id = ? WHERE id = ?",
            (unrel_faces[0], unrel_cid),
        )

    from backend.services.people_ops import rename_person

    rename_person(db, int(unrel_cid), "Unrelated Friend")
    db.close()
    full_app = create_app(AppConfig(), data_dir)
    client = TestClient(full_app)
    return client, full_app, data_dir, {
        "cluster_ids": cluster_ids,
        "cluster_face_ids": cluster_face_ids,
        "cluster_photo_ids": cluster_photo_ids,
        "unrelated_cid": int(unrel_cid),
        "unrelated_faces": unrel_faces,
        "total_target_photos": total_target_photos,
    }


def test_m1_five_profile_batch_merge_recluster_shuffle_and_undo(tmp_path: Path) -> None:
    client, full_app, data_dir, meta = _create_five_profile_fixture(tmp_path)
    cluster_ids: List[int] = meta["cluster_ids"]  # type: ignore[assignment]
    cluster_face_ids: Dict[int, List[int]] = meta["cluster_face_ids"]  # type: ignore[assignment]
    unrelated_cid: int = meta["unrelated_cid"]  # type: ignore[assignment]
    unrelated_faces: List[int] = meta["unrelated_faces"]  # type: ignore[assignment]

    target_id = cluster_ids[0]
    source_ids = cluster_ids[1:]

    with client:
        # 1. Fetch people + version
        ppl = client.get("/api/people").json()
        assert len(ppl["items"]) == 6
        version = ppl["membership_version"]

        # 2. Preview shows distinct union (97) and sample faces
        prev = client.post(
            "/api/people/merge/preview",
            json={"target_id": target_id, "source_ids": source_ids, "expected_version": version},
        )
        assert prev.status_code == 200
        prev_body = prev.json()
        assert prev_body["distinct_photo_count"] == 97
        assert prev_body["target"]["id"] == target_id
        assert len(prev_body["sources"]) == 4

        # 3. Single batch merge yields one 97-photo profile
        merged = client.post(
            "/api/people/merge/batch",
            json={
                "target_id": target_id,
                "source_ids": source_ids,
                "expected_version": version,
                "confirm_cooccurrence": True,
            },
        )
        assert merged.status_code == 200
        m_body = merged.json()
        assert m_body["photo_count"] == 97
        assert m_body["face_count"] == 97

    # 4. Simulate close, reopen, and recluster twice with shuffled cluster IDs
    for shuffle_round in range(2):
        reopened_app = create_app_helper(data_dir)
        with TestClient(reopened_app) as r_client:
            r_db: Database = reopened_app.state.db
            # Insert dummy offset clusters + reversed fragment clusters to shuffle AUTOINCREMENT IDs
            dummy_clusters = [
                {
                    "temp_id": idx,
                    "name": f"Shuffled {idx}",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": None,
                    "centroid_embedding": vector_to_blob(_make_unit_vec(900 + idx)),
                    "face_count": 0,
                    "photo_count": 0,
                }
                for idx in range(5 + shuffle_round * 7)
            ]
            # Put unrelated first, then fragments in reversed order so IDs shift completely
            clusters = []
            assignments = []
            temp_id = 0
            for d in dummy_clusters:
                d["temp_id"] = temp_id
                clusters.append(d)
                temp_id += 1
            clusters.append(
                {
                    "temp_id": temp_id,
                    "name": "Person X",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": unrelated_faces[0],
                    "centroid_embedding": vector_to_blob(_make_unit_vec(202)),
                    "face_count": len(unrelated_faces),
                    "photo_count": len(unrelated_faces),
                }
            )
            for fid in unrelated_faces:
                assignments.append((temp_id, fid))
            temp_id += 1

            for orig_cid in reversed(cluster_ids):
                fids = cluster_face_ids[orig_cid]
                clusters.append(
                    {
                        "temp_id": temp_id,
                        "name": f"Fragment {temp_id}",
                        "is_user_named": False,
                        "avatar_path": None,
                        "representative_face_id": fids[0],
                        "centroid_embedding": vector_to_blob(_make_unit_vec(101)),
                        "face_count": len(fids),
                        "photo_count": len(fids),
                    }
                )
                for fid in fids:
                    assignments.append((temp_id, fid))
                temp_id += 1

            r_db.replace_person_clusters(clusters, assignments)
            apply_face_overrides(r_db, data_dir)

            ppl_after = r_client.get("/api/people").json()
            items_after = ppl_after["items"]
            assert len(items_after) == 2
            merged_person = next(p for p in items_after if p["photo_count"] == 97)
            unrel_person = next(p for p in items_after if p["photo_count"] == 4)
            assert merged_person["face_count"] == 97
            assert unrel_person["name"] == "Unrelated Friend"

    # 5. Reopen once more and Undo -> restores original 5 memberships without affecting unrelated profile
    final_app = create_app_helper(data_dir)
    with TestClient(final_app) as f_client:
        ppl_before_undo = f_client.get("/api/people").json()
        assert ppl_before_undo["can_undo_merge"] is True
        undo_res = f_client.post(
            "/api/people/merge/undo",
            json={"expected_version": ppl_before_undo["membership_version"]},
        )
        assert undo_res.status_code == 200
        ppl_undone = f_client.get("/api/people").json()
        assert len(ppl_undone["items"]) == 6
        counts_sorted = sorted(p["photo_count"] for p in ppl_undone["items"])
        assert counts_sorted == [2, 2, 3, 3, 4, 87]
        unrel_after = next(p for p in ppl_undone["items"] if p["name"] == "Unrelated Friend")
        assert unrel_after["photo_count"] == 4


def create_app_helper(data_dir: Path):
    from backend.api import create_app

    return create_app(AppConfig(), data_dir)


def test_m1_overlapping_photos_union_and_validation_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, full_app, data_dir, meta = _create_five_profile_fixture(
        tmp_path, counts=(3, 2), overlapping_photo=True
    )
    c1, c2 = meta["cluster_ids"]  # type: ignore[misc]
    with client:
        ppl = client.get("/api/people").json()
        version = ppl["membership_version"]

        # Duplicate source ID rejected
        assert (
            client.post(
                "/api/people/merge/batch",
                json={"target_id": c1, "source_ids": [c2, c2], "expected_version": version},
            ).status_code
            == 400
        )
        # Target in source_ids rejected
        assert (
            client.post(
                "/api/people/merge/batch",
                json={"target_id": c1, "source_ids": [c1], "expected_version": version},
            ).status_code
            == 400
        )
        # Stale version rejected with 409
        assert (
            client.post(
                "/api/people/merge/batch",
                json={"target_id": c1, "source_ids": [c2], "expected_version": version + 99},
            ).status_code
            == 409
        )

        # Preview computes distinct union: 3 + 2 with 1 shared photo = 4 distinct photos!
        prev = client.post(
            "/api/people/merge/preview",
            json={"target_id": c1, "source_ids": [c2], "expected_version": version},
        ).json()
        assert prev["distinct_photo_count"] == 4
        assert prev["co_occurring_photo_count"] == 1

        # Inject a midway failure during batch merge -> entire write rolls back cleanly
        from backend.services import people_ops

        def boom(*args, **kwargs):
            raise RuntimeError("injected midway failure")

        monkeypatch.setattr(people_ops, "_record_merge_history", boom)
        with pytest.raises(RuntimeError, match="injected midway failure"):
            client.post(
                "/api/people/merge/batch",
                json={
                    "target_id": c1,
                    "source_ids": [c2],
                    "expected_version": version,
                    "confirm_cooccurrence": True,
                },
            )
        monkeypatch.undo()

        # Verify rollback kept both profiles intact
        ppl_after_fail = client.get("/api/people").json()
        assert len(ppl_after_fail["items"]) == 3
        assert ppl_after_fail["membership_version"] == version

        # Without confirm_cooccurrence, batch merge rejects co-occurring profiles with 409
        conflict_resp = client.post(
            "/api/people/merge/batch",
            json={"target_id": c1, "source_ids": [c2], "expected_version": version},
        )
        assert conflict_resp.status_code == 409

        # Confirmed merge produces 4 distinct photos & 5 faces
        ok_resp = client.post(
            "/api/people/merge/batch",
            json={
                "target_id": c1,
                "source_ids": [c2],
                "expected_version": version,
                "confirm_cooccurrence": True,
            },
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["photo_count"] == 4
        assert ok_resp.json()["face_count"] == 5


def test_m1_missing_anchor_never_attaches_to_recycled_id(tmp_path: Path) -> None:
    client, full_app, data_dir, meta = _create_five_profile_fixture(tmp_path, counts=(2, 2))
    c1, c2 = meta["cluster_ids"]  # type: ignore[misc]
    c1_faces = meta["cluster_face_ids"][c1]  # type: ignore[index]
    c2_faces = meta["cluster_face_ids"][c2]  # type: ignore[index]

    with client:
        db: Database = full_app.state.db
        # Rename c1 -> "Missing Anchor Person"
        assert client.patch(f"/api/people/{c1}", json={"name": "Missing Anchor Person"}).status_code == 200

        # Delete ALL photos/faces of c1 so its anchors vanish completely
        with db.write_tx() as conn:
            conn.execute(
                f"DELETE FROM faces WHERE id IN ({','.join('?' for _ in c1_faces)})",
                c1_faces,
            )
            conn.execute("DELETE FROM person_clusters WHERE id = ?", (c1,))

        # Recluster so unnamed c2_faces receives recycled ID == c1
        with db.write_tx() as conn:
            conn.execute("UPDATE faces SET person_cluster_id = NULL")
            conn.execute("DELETE FROM person_clusters")
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO person_clusters (id, name, is_user_named, representative_face_id, face_count, photo_count, created_at, updated_at)
                VALUES (?, 'Person Recycled', 0, ?, ?, ?, ?, ?)
                """,
                (c1, c2_faces[0], len(c2_faces), len(c2_faces), now, now),
            )
            conn.execute(
                "UPDATE faces SET person_cluster_id = ? WHERE id IN ({})".format(",".join("?" for _ in c2_faces)),
                [c1, *c2_faces],
            )

        apply_face_overrides(db, data_dir)

        row = db.get_conn().execute("SELECT name, is_user_named FROM person_clusters WHERE id = ?", (c1,)).fetchone()
        assert row["name"] == "Person Recycled"
        assert row["is_user_named"] == 0
        ppl = client.get("/api/people").json()
        assert ppl["unresolved_decisions"] >= 1


def test_m1_undo_conflict_and_unrelated_edits_and_clustering_race(tmp_path: Path) -> None:
    client, full_app, data_dir, meta = _create_five_profile_fixture(tmp_path, counts=(4, 2))
    c1, c2 = meta["cluster_ids"]  # type: ignore[misc]
    unrel_cid: int = meta["unrelated_cid"]  # type: ignore[assignment]
    unrel_faces: List[int] = meta["unrelated_faces"]  # type: ignore[assignment]

    with client:
        db: Database = full_app.state.db
        ppl = client.get("/api/people").json()
        v1 = ppl["membership_version"]

        # Merge c2 into c1
        m_resp = client.post(
            "/api/people/merge/batch",
            json={"target_id": c1, "source_ids": [c2], "expected_version": v1},
        )
        assert m_resp.status_code == 200
        v2 = m_resp.json()["membership_version"]

        # Edit an UNRELATED profile (rename + remove one face) -> must NOT block undo, and must survive undo!
        assert client.patch(f"/api/people/{unrel_cid}", json={"name": "Edited Unrelated"}).status_code == 200
        assert client.delete(f"/api/people/{unrel_cid}/faces/{unrel_faces[0]}").status_code == 200

        # Active clustering section rejects conflicting mutations with 409 without deadlocking
        with db.clustering_section():
            race_resp = client.post(
                "/api/people/merge/undo",
                json={"expected_version": client.get("/api/people").json()["membership_version"]},
            )
            assert race_resp.status_code == 409

        # Now undo with latest version -> restores c1 and c2 while keeping Edited Unrelated intact
        cur_ppl = client.get("/api/people").json()
        assert cur_ppl["can_undo_merge"] is True
        undo_ok = client.post(
            "/api/people/merge/undo",
            json={"expected_version": cur_ppl["membership_version"]},
        )
        assert undo_ok.status_code == 200

        after_undo = client.get("/api/people").json()
        assert after_undo["can_undo_merge"] is False
        unrel_now = next(p for p in after_undo["items"] if p["id"] == unrel_cid)
        assert unrel_now["name"] == "Edited Unrelated"
        assert unrel_now["face_count"] == len(unrel_faces) - 1
        assert sorted(p["photo_count"] for p in after_undo["items"]) == [2, 3, 4]

        # Re-merge, then make a conflicting manual edit on the merged profile -> Undo must refuse cleanly
        m2 = client.post(
            "/api/people/merge/batch",
            json={
                "target_id": c1,
                "source_ids": [c2],
                "expected_version": after_undo["membership_version"],
            },
        )
        assert m2.status_code == 200
        assert client.patch(f"/api/people/{c1}", json={"name": "Renamed After Merge"}).status_code == 200
        v_conflict = client.get("/api/people").json()["membership_version"]

        undo_blocked = client.post("/api/people/merge/undo", json={"expected_version": v_conflict})
        assert undo_blocked.status_code == 409
        assert "modified after the merge" in undo_blocked.json()["detail"]

        # Verify data remained completely intact
        final_ppl = client.get("/api/people").json()
        merged_now = next(p for p in final_ppl["items"] if p["id"] == c1)
        assert merged_now["name"] == "Renamed After Merge"
        assert merged_now["photo_count"] == 6


def test_m1_partial_deleted_anchors_preserved_removals_and_face_crop(tmp_path: Path) -> None:
    client, full_app, data_dir, meta = _create_five_profile_fixture(tmp_path, counts=(4, 3))
    c1, c2 = meta["cluster_ids"]  # type: ignore[misc]
    c1_faces: List[int] = meta["cluster_face_ids"][c1]  # type: ignore[index]
    c2_faces: List[int] = meta["cluster_face_ids"][c2]  # type: ignore[index]

    with client:
        db: Database = full_app.state.db
        # Remove one face from c2 before merging
        removed_fid = c2_faces[-1]
        assert client.delete(f"/api/people/{c2}/faces/{removed_fid}").status_code == 200

        # Face crop endpoint works on valid face and 404s on missing face
        crop_res = client.get(f"/api/media/face/{c1_faces[0]}")
        assert crop_res.status_code == 200
        assert crop_res.headers["content-type"] == "image/webp"
        assert client.get("/api/media/face/999999").status_code == 404

        # Rename c1, set custom avatar on c1_faces[1], then merge c2 -> c1
        assert client.patch(f"/api/people/{c1}", json={"name": "Persistent Person"}).status_code == 200
        assert client.put(f"/api/people/{c1}/avatar", json={"face_id": c1_faces[1]}).status_code == 200
        v = client.get("/api/people").json()["membership_version"]
        merged = client.post(
            "/api/people/merge/batch",
            json={"target_id": c1, "source_ids": [c2], "expected_version": v},
        )
        assert merged.status_code == 200
        assert merged.json()["face_count"] == 6  # 4 + 2 (1 was removed)

        # Delete the FIRST anchor photo of c1 (simulating file deleted on disk)
        deleted_fid = c1_faces[0]
        with db.write_tx() as conn:
            conn.execute("DELETE FROM faces WHERE id = ?", (deleted_fid,))

        # Recluster splitting surviving faces into two clusters + DBSCAN noise + putting removed_fid back!
        surviving_c1 = [fid for fid in c1_faces[1:]]
        surviving_c2 = [fid for fid in c2_faces[:-1]]
        db.replace_person_clusters(
            [
                {
                    "temp_id": 0,
                    "name": "Person 1",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": surviving_c1[0],
                    "centroid_embedding": vector_to_blob(_make_unit_vec(101)),
                    "face_count": 2,
                    "photo_count": 2,
                },
                {
                    "temp_id": 1,
                    "name": "Person 2",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": surviving_c2[0],
                    "centroid_embedding": vector_to_blob(_make_unit_vec(101)),
                    "face_count": 3,
                    "photo_count": 3,
                },
            ],
            [
                (0, surviving_c1[0]),
                (0, surviving_c1[1]),
                (None, surviving_c1[2]),  # DBSCAN noise!
                (1, surviving_c2[0]),
                (1, surviving_c2[1]),
                (1, removed_fid),  # DBSCAN tried to re-attach the removed face!
            ],
        )
        apply_face_overrides(db, data_dir)

        ppl = client.get("/api/people").json()
        merged_after = next(p for p in ppl["items"] if p["name"] == "Persistent Person")
        assert merged_after["face_count"] == 5  # 3 surviving c1 + 2 surviving c2
        assert ppl["unassigned_faces"] >= 1
        assert db.get_conn().execute(
            "SELECT person_cluster_id FROM faces WHERE id = ?", (removed_fid,)
        ).fetchone()[0] is None
