from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api import create_app
from backend.config import AppConfig
from backend.db import utc_now_iso
from backend.ingest import compute_sha256, ingest_folder
from backend.services.stack_feedback import append_stack_feedback, replay_stack_feedback
from backend.stacks import photo_key, rebuild


def _save_textured(path: Path, *, seed: int = 1, color: tuple[int, int, int] = (40, 90, 140), exif_dt: str | None = None) -> None:
    img = Image.new("RGB", (240, 180), color=color)
    draw = ImageDraw.Draw(img)
    for idx in range(18):
        x = (idx * 29 + seed * 11) % 210
        y = (idx * 23 + seed * 7) % 150
        draw.rectangle([x, y, x + 22, y + 18], fill=((color[0] + idx * 17) % 255, (color[1] + idx * 31) % 255, (color[2] + idx * 13) % 255))
    if exif_dt:
        exif = Image.Exif()
        exif[36867] = exif_dt
        img.save(path, format="JPEG", exif=exif, quality=92)
    else:
        img.save(path, format="JPEG", quality=92)


def test_v2_3_stack_corrections_undo_cover_preservation_and_gallery_completeness(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "catalog"
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(tmp_path / "empty_weights"))
    config = AppConfig()

    f1 = tmp_path / "folder_a"
    f2 = tmp_path / "folder_b"
    f1.mkdir()
    f2.mkdir()

    # Create 3 exact copies across 2 folders + 3 distinct photos
    p1 = f1 / "copy1.jpg"
    _save_textured(p1, seed=1, exif_dt="2026:01:10 10:00:00")
    p2 = f1 / "copy2.jpg"
    shutil.copyfile(p1, p2)
    p3 = f2 / "copy3.jpg"
    shutil.copyfile(p1, p3)
    p4 = f1 / "solo_a.jpg"
    _save_textured(p4, seed=20, color=(150, 60, 40), exif_dt="2026:01:11 10:00:00")
    p5 = f2 / "solo_b.jpg"
    _save_textured(p5, seed=35, color=(60, 150, 80), exif_dt="2026:01:12 10:00:00")
    orig_hashes = {str(p): compute_sha256(p) for p in (p1, p2, p3, p4, p5)}

    app = create_app(config, data)
    with TestClient(app) as client:
        db = app.state.db
        for folder in (f1, f2):
            ingest_folder(db, db.add_or_get_folder(str(folder)), data, config.ingestion)
        rebuild(db, data, False, lambda _m: None)

        # Verify explanation present on grouped stack
        grouped_res = client.get("/api/photos", params={"grouped": True, "limit": 100}).json()
        assert grouped_res["total"] == 3  # 1 exact stack of 3 + 2 solos
        exact_stack = next(item for item in grouped_res["items"] if item["stack_size"] == 3)
        assert exact_stack["stack_reason"]
        sid = exact_stack["stack_id"]

        details = client.get(f"/api/stacks/{sid}").json()
        assert len(details["members"]) == 3
        member_ids = [m["photo_id"] for m in details["members"]]

        # Pin cover to copy2.jpg
        copy2_id = next(m["photo_id"] for m in details["members"] if m["file_name"] == "copy2.jpg")
        copy3_id = next(m["photo_id"] for m in details["members"] if m["file_name"] == "copy3.jpg")
        assert client.patch(f"/api/stacks/{sid}", params={"cover": copy2_id}).is_success

        # Remove outlier copy3.jpg -> remaining 2-photo stack must preserve pinned cover copy2.jpg!
        rem_res = client.post(f"/api/stacks/{sid}/remove-outlier", json={"photo_id": copy3_id})
        assert rem_res.status_code == 200
        assert rem_res.json()["can_undo_correction"] is True

        grouped_after_rem = client.get("/api/photos", params={"grouped": True, "limit": 100}).json()
        assert grouped_after_rem["total"] == 4  # stack of 2 + copy3 + solo_a + solo_b
        new_stack = next(item for item in grouped_after_rem["items"] if item["stack_size"] == 2)
        assert new_stack["id"] == copy2_id  # Pinned cover survived membership change!
        new_sid = new_stack["stack_id"]

        # Add an unrelated photo and rescan -> constraints and pinned cover survive!
        p6 = f1 / "unrelated_new.jpg"
        _save_textured(p6, seed=99, color=(200, 180, 30), exif_dt="2026:01:15 10:00:00")
        orig_hashes[str(p6)] = compute_sha256(p6)
        ingest_folder(db, db.get_folder(1), data, config.ingestion)
        rebuild(db, data, False, lambda _m: None)
        grouped_after_add = client.get("/api/photos", params={"grouped": True, "limit": 100}).json()
        assert grouped_after_add["total"] == 5
        surv_stack = next(item for item in grouped_after_add["items"] if item["stack_size"] == 2)
        assert surv_stack["id"] == copy2_id

        # Manually combine solo_a and solo_b into a stack
        all_flat = client.get("/api/photos", params={"grouped": False, "limit": 100}).json()["items"]
        solo_a_id = next(p["id"] for p in all_flat if p["file_name"] == "solo_a.jpg")
        solo_b_id = next(p["id"] for p in all_flat if p["file_name"] == "solo_b.jpg")
        merge_res = client.post(
            "/api/stacks/merge",
            json={"photo_ids": [solo_a_id, solo_b_id], "group_type": "similar_stack", "cover_photo_id": solo_b_id},
        )
        assert merge_res.status_code == 200
        merged_sid = merge_res.json()["stack_id"]
        merged_details = client.get(f"/api/stacks/{merged_sid}").json()
        assert merged_details["cover_photo_id"] == solo_b_id
        assert "Manually combined" in merged_details["reason"]

        # Split that stack, then undo split, then undo merge!
        split_res = client.post(f"/api/stacks/{merged_sid}/split")
        assert split_res.status_code == 200
        assert client.get("/api/photos", params={"grouped": True, "limit": 100}).json()["total"] == 5

        undo_split = client.post("/api/stacks/undo")
        assert undo_split.status_code == 200
        assert client.get("/api/photos", params={"grouped": True, "limit": 100}).json()["total"] == 4

        undo_merge = client.post("/api/stacks/undo")
        assert undo_merge.status_code == 200
        assert client.get("/api/photos", params={"grouped": True, "limit": 100}).json()["total"] == 5

        # Gallery completeness: expanding all stacks accounts for every original once across pagination and filters
        # Expand all active stacks
        for item in client.get("/api/photos", params={"grouped": True, "limit": 100}).json()["items"]:
            if item.get("stack_id") and (item.get("stack_size") or 1) > 1:
                assert client.patch(f"/api/stacks/{item['stack_id']}", params={"expanded": True}).is_success

        # Paginate with limit=2 across expanded grouped view AND flat view
        seen_grouped_ids: list[int] = []
        for offset in range(0, 6, 2):
            page = client.get("/api/photos", params={"grouped": True, "limit": 2, "offset": offset}).json()
            assert page["total"] == 6
            seen_grouped_ids.extend(p["id"] for p in page["items"])
        seen_flat_ids = [p["id"] for p in client.get("/api/photos", params={"grouped": False, "limit": 100}).json()["items"]]
        assert sorted(seen_grouped_ids) == sorted(seen_flat_ids)
        assert len(seen_grouped_ids) == len(set(seen_grouped_ids)) == 6

        # Folder filter completeness
        f1_grouped = client.get("/api/photos", params={"grouped": True, "folder_id": 1, "limit": 100}).json()["items"]
        f1_flat = client.get("/api/photos", params={"grouped": False, "folder_id": 1, "limit": 100}).json()["items"]
        assert sorted(p["id"] for p in f1_grouped) == sorted(p["id"] for p in f1_flat)

        # Verify local feedback capture & replay
        fb_path = tmp_path / "feedback.jsonl"
        k_solo_a = photo_key(str(p4.resolve()), orig_hashes[str(p4)])
        k_solo_b = photo_key(str(p5.resolve()), orig_hashes[str(p5)])
        k_copy1 = photo_key(str(p1.resolve()), orig_hashes[str(p1)])
        k_copy2 = photo_key(str(p2.resolve()), orig_hashes[str(p2)])
        k_copy3 = photo_key(str(p3.resolve()), orig_hashes[str(p3)])
        append_stack_feedback(fb_path, {"type": "correct_group", "photo_keys": [k_copy1, k_copy2]})
        append_stack_feedback(fb_path, {"type": "false_merge", "photo_keys": [k_copy1, k_copy3]})
        append_stack_feedback(fb_path, {"type": "preferred_cover", "photo_keys": [k_copy1, k_copy2], "cover_key": k_copy2})
        append_stack_feedback(fb_path, {"type": "missed_pair", "photo_keys": [k_solo_a, k_solo_b]})
        replay = replay_stack_feedback(db, fb_path)
        assert replay["correct_groups_intact"] == {"numerator": 1, "denominator": 1}
        assert replay["false_merges_separated"] == {"numerator": 1, "denominator": 1}
        assert replay["preferred_covers_matched"] == {"numerator": 1, "denominator": 1}
        assert replay["missed_pairs_grouped"] == {"numerator": 0, "denominator": 1}

    # Verify original file checksums untouched
    for p_str, expected_sha in orig_hashes.items():
        assert compute_sha256(Path(p_str)) == expected_sha


def test_v2_3_uncertain_review_suggestions_stay_outside_collapsed_groups(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "catalog"
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(tmp_path / "empty_weights"))
    config = AppConfig()
    f1 = tmp_path / "photos"
    f1.mkdir()
    pa = f1 / "a.jpg"
    pb = f1 / "b.jpg"
    _save_textured(pa, seed=1)
    _save_textured(pb, seed=2)

    app = create_app(config, data)
    with TestClient(app) as client:
        db = app.state.db
        ingest_folder(db, db.add_or_get_folder(str(f1)), data, config.ingestion)
        rows = db.get_conn().execute("SELECT id, file_path, sha256 FROM photos ORDER BY id").fetchall()
        ka = photo_key(rows[0]["file_path"], rows[0]["sha256"])
        kb = photo_key(rows[1]["file_path"], rows[1]["sha256"])
        lk, rk = sorted((ka, kb))
        lpid = int(rows[0]["id"]) if ka == lk else int(rows[1]["id"])
        rpid = int(rows[1]["id"]) if ka == lk else int(rows[0]["id"])
        # Inject one uncertain REVIEW suggestion directly into stack_review_suggestions & stack_pair_evidence
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO stack_review_suggestions (
                    left_photo_id, right_photo_id, left_key, right_key,
                    group_type, confidence, reason, status, created_at
                ) VALUES (?, ?, ?, ?, 'similar_stack', 0.81, 'Possible burst missing second cue', 'pending', ?)
                """,
                (lpid, rpid, lk, rk, utc_now_iso()),
            )
            conn.execute(
                """
                INSERT INTO stack_pair_evidence (library_signature, left_key, right_key, evidence_json)
                VALUES ('stub', ?, ?, '{}')
                """,
                (lk, rk),
            )

        # Uncertain suggestion stays outside collapsed groups!
        assert client.get("/api/photos", params={"grouped": True}).json()["total"] == 2
        sugg = client.get("/api/stacks/suggestions").json()
        assert len(sugg["items"]) == 1
        sug_id = sugg["items"][0]["id"]

        # Dismiss keeps it outside collapsed groups
        assert client.post(f"/api/stacks/suggestions/{sug_id}/resolve", json={"action": "dismiss"}).is_success
        assert client.get("/api/stacks/suggestions").json()["items"] == []
        assert client.get("/api/photos", params={"grouped": True}).json()["total"] == 2
