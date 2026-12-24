from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.api import create_app
from backend.config import AppConfig
from backend.db import Database, utc_now_iso
from backend.ingest import ingest_folder
from backend.photo_filters import LibraryFilters, fts_match_expr, photo_predicates
from backend.services import catalog_backup
from backend.services.cover_scoring import recompute_stack_cover_scores
from backend.services.stack_ops import merge_photos_into_stack
from backend.stacks import rebuild
from backend.tests.test_db_batch import _make_photo_record


def _seed_photo(
    db: Database,
    folder_id: int,
    file_path: str,
    file_name: str,
    sha256: str,
    *,
    effective_at: str,
    camera_make: str | None = None,
    camera_model: str | None = None,
    lens_model: str | None = None,
    scene_category: str | None = None,
) -> int:
    rec = _make_photo_record(folder_id, file_path, file_name, sha256)
    rec.update(
        effective_at=effective_at,
        camera_make=camera_make,
        camera_model=camera_model,
        lens_model=lens_model,
        scene_category=scene_category,
    )
    pid = db.upsert_photo(rec)
    if scene_category is not None:
        with db.write_tx() as conn:
            conn.execute("UPDATE photos SET scene_category = ? WHERE id = ?", (scene_category, pid))
    return pid


def test_materialized_stack_covers_sync_and_raw_sql_dirty_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("GALLERY_GROUPING_WEIGHTS", str(tmp_path / "empty_weights"))
    cfg = AppConfig()
    cfg.ingestion.watcher_enabled = False
    app = create_app(cfg, data_dir=data_dir, config_path=tmp_path / "config.yaml")

    with TestClient(app) as client:
        db: Database = app.state.db
        f1 = db.add_or_get_folder(str(tmp_path / "f1"))["id"]
        f2 = db.add_or_get_folder(str(tmp_path / "f2"))["id"]

        p1 = _seed_photo(db, f1, str(tmp_path / "f1/p1.jpg"), "p1.jpg", "sha1", effective_at="2026-01-01T10:00:00")
        p2 = _seed_photo(db, f1, str(tmp_path / "f1/p2.jpg"), "p2.jpg", "sha2", effective_at="2026-01-02T10:00:00")
        p3 = _seed_photo(db, f2, str(tmp_path / "f2/p3.jpg"), "p3.jpg", "sha3", effective_at="2026-01-03T10:00:00")
        p4 = _seed_photo(db, f1, str(tmp_path / "f1/solo.jpg"), "solo.jpg", "sha4", effective_at="2026-01-04T10:00:00")

        # Raw SQL insert marks stack_dirty; next grouped query reconciles materialized columns.
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO stack_members(photo_id, digest, stack_id, kind, score, reason)
                VALUES (?, 'sha1', 'S1', 'similar_stack', 1.0, 'seed'),
                       (?, 'sha2', 'S1', 'similar_stack', 5.0, 'seed'),
                       (?, 'sha3', 'S1', 'similar_stack', 2.0, 'seed')
                """,
                (p1, p2, p3),
            )
            dirty = conn.execute("SELECT stack_id FROM stack_dirty").fetchall()
            assert [r["stack_id"] for r in dirty] == ["S1"]

        res = client.get("/api/photos", params={"grouped": True}).json()
        assert res["total"] == 2
        assert res["stack_count"] == 1
        assert [(it["id"], it["stack_size"]) for it in res["items"]] == [(p4, 1), (p2, 3)]

        def _mat_state() -> dict[int, tuple[int, int]]:
            rows = db.get_conn().execute(
                "SELECT photo_id, is_cover, stack_size FROM stack_members ORDER BY photo_id"
            ).fetchall()
            return {int(r["photo_id"]): (int(r["is_cover"]), int(r["stack_size"])) for r in rows}

        assert db.get_conn().execute("SELECT COUNT(*) FROM stack_dirty").fetchone()[0] == 0
        assert _mat_state() == {p1: (0, 3), p2: (1, 3), p3: (0, 3)}

        # PATCH /api/stacks/{id} immediately updates materialized columns with empty stack_dirty.
        assert client.patch("/api/stacks/S1", params={"cover": p3}).status_code == 200
        assert db.get_conn().execute("SELECT COUNT(*) FROM stack_dirty").fetchone()[0] == 0
        assert _mat_state() == {p1: (0, 3), p2: (0, 3), p3: (1, 3)}

        # Filtered grouped view still computes scoped winner/size (p3 is outside f1).
        f1_res = client.get("/api/photos", params={"grouped": True, "folder_id": f1}).json()
        assert f1_res["total"] == 2
        assert f1_res["stack_count"] == 1
        assert [(it["id"], it["stack_size"]) for it in f1_res["items"]] == [(p4, 1), (p2, 2)]

        # Unfiltered stacks_only uses materialized cover directly.
        only_res = client.get("/api/photos", params={"stacks_only": True}).json()
        assert only_res["total"] == 1
        assert only_res["stack_count"] == 1
        assert [(it["id"], it["stack_size"]) for it in only_res["items"]] == [(p3, 3)]

        # Expanding hides stack from stacks_only and shows all members in grouped view.
        assert client.patch("/api/stacks/S1", params={"expanded": True}).status_code == 200
        assert client.get("/api/photos", params={"stacks_only": True}).json()["total"] == 0
        exp_res = client.get("/api/photos", params={"grouped": True}).json()
        assert exp_res["total"] == 4
        assert exp_res["stack_count"] == 0
        assert client.patch("/api/stacks/S1", params={"expanded": False}).status_code == 200

        # Raw SQL digest mismatch invalidates p3 (pinned cover); p2 wins on next read.
        with db.write_tx() as conn:
            conn.execute("UPDATE photos SET sha256 = 'sha3_new' WHERE id = ?", (p3,))
        after_sha = client.get("/api/photos", params={"grouped": True}).json()
        assert after_sha["total"] == 3
        assert after_sha["stack_count"] == 1
        assert [(it["id"], it["stack_size"]) for it in after_sha["items"]] == [(p4, 1), (p3, 1), (p2, 2)]
        assert _mat_state() == {p1: (0, 2), p2: (1, 2), p3: (0, 0)}

        # Raw SQL DELETE FROM photos fires BEFORE DELETE trigger even under ON DELETE CASCADE.
        with db.write_tx() as conn:
            conn.execute("DELETE FROM photos WHERE id = ?", (p2,))
        after_del = client.get("/api/photos", params={"grouped": True}).json()
        assert after_del["total"] == 3
        assert after_del["stack_count"] == 0
        assert _mat_state() == {p1: (1, 1), p3: (0, 0)}

        # Reset cover and verify merge_photos_into_stack + cover_scoring keep stack_dirty empty.
        img_a = tmp_path / "f1/merge_a.jpg"
        img_b = tmp_path / "f1/merge_b.jpg"
        img_a.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (10, 80, 160)).save(img_a, format="JPEG")
        Image.new("RGB", (64, 64), (200, 40, 20)).save(img_b, format="JPEG")
        assert ingest_folder(db, db.get_folder(f1), data_dir, cfg.ingestion).new_photos >= 2
        row_a = db.get_conn().execute("SELECT id FROM photos WHERE file_name = 'merge_a.jpg'").fetchone()
        row_b = db.get_conn().execute("SELECT id FROM photos WHERE file_name = 'merge_b.jpg'").fetchone()
        pid_a, pid_b = int(row_a["id"]), int(row_b["id"])
        rebuild(db, data_dir, False, lambda _m: None)
        merged = merge_photos_into_stack(
            db, data_dir, [pid_a, pid_b], group_type="similar_stack", cover_photo_id=pid_b
        )
        sid = str(merged["stack_id"])
        assert db.get_conn().execute("SELECT COUNT(*) FROM stack_dirty").fetchone()[0] == 0
        merged_rows = {
            int(r["photo_id"]): (int(r["is_cover"]), int(r["stack_size"]))
            for r in db.get_conn().execute(
                "SELECT photo_id, is_cover, stack_size FROM stack_members WHERE stack_id = ?",
                (sid,),
            ).fetchall()
        }
        assert merged_rows == {pid_a: (0, 2), pid_b: (1, 2)}

        recompute_stack_cover_scores(db, data_dir, photo_ids=[pid_a, pid_b])
        assert db.get_conn().execute("SELECT COUNT(*) FROM stack_dirty").fetchone()[0] == 0


def test_query_planner_uses_materialized_covers_and_fts5(tmp_path: Path) -> None:
    db = Database(tmp_path / "plan.db")
    try:
        conn = db.get_conn()
        grouped_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT p.id
                FROM photos p
                LEFT JOIN stack_members m ON m.photo_id = p.id
                LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                WHERE p.ingest_status = 'indexed'
                  AND (m.photo_id IS NULL OR m.digest != p.sha256 OR m.is_cover = 1 OR COALESCE(s.expanded, 0) = 1)
                ORDER BY p.effective_at DESC, p.id DESC
                LIMIT 100 OFFSET 0
                """
            ).fetchall()
        )
        assert "idx_indexed_date" in grouped_plan
        assert "TEMP B-TREE" not in grouped_plan.upper()

        stacks_count_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT COUNT(*), COALESCE(SUM(m.stack_size - 1), 0)
                FROM stack_members m
                LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                WHERE m.is_cover = 1
                  AND m.stack_size > 1
                  AND COALESCE(s.expanded, 0) = 0
                """
            ).fetchall()
        )
        assert "idx_stack_members_cover" in stacks_count_plan

        stacks_only_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT p.id
                FROM stack_members m
                JOIN photos p ON p.id = m.photo_id AND m.digest = p.sha256
                LEFT JOIN stack_preferences s ON s.stack_id = m.stack_id
                WHERE p.ingest_status = 'indexed'
                  AND m.is_cover = 1
                  AND m.stack_size > 1
                  AND COALESCE(s.expanded, 0) = 0
                ORDER BY p.effective_at DESC, p.id DESC
                LIMIT 100 OFFSET 0
                """
            ).fetchall()
        )
        assert "idx_indexed_date" in stacks_only_plan or "idx_stack_members_cover" in stacks_only_plan
        assert "TEMP B-TREE" not in stacks_only_plan.upper()

        clauses, params = photo_predicates(
            library=LibraryFilters(filename="sunset", camera="sony a7iv")
        )
        fts_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT p.id FROM photos p WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()
        )
        assert "photos_fts" in fts_plan
    finally:
        db.close()


def test_photos_fts_triggers_special_chars_and_search(tmp_path: Path) -> None:
    db = Database(tmp_path / "fts.db")
    try:
        fid = db.add_or_get_folder(str(tmp_path / "photos"))["id"]
        p1 = _seed_photo(
            db, fid, str(tmp_path / "1.jpg"), "IMG_1%.jpg", "s1",
            effective_at="2026-01-01T10:00:00",
            camera_make="Sony", camera_model="A7 IV", lens_model="FE 35mm",
            scene_category="Street",
        )
        p2 = _seed_photo(
            db, fid, str(tmp_path / "2.jpg"), "Straße.jpg", "s2",
            effective_at="2026-01-02T10:00:00",
            camera_make="Apple", camera_model="iPhone 15_Pro", lens_model="Main",
            scene_category="Architecture",
        )
        p3 = _seed_photo(
            db, fid, str(tmp_path / "3.jpg"), 'Quote"test-(1):ok.jpg', "s3",
            effective_at="2026-01-03T10:00:00",
            camera_make="Canon", camera_model="EOS R6", lens_model="RF 50mm",
            scene_category="Sunset",
        )
        p4 = _seed_photo(
            db, fid, str(tmp_path / "4.jpg"), "Café_morning.jpg", "s4",
            effective_at="2026-01-04T10:00:00",
            camera_make="Nikon", camera_model="Z6 II", lens_model="24-70mm",
            scene_category="Food",
        )

        # Literal %, _, sharp-s (ß / STRASSE), accented Unicode, and punctuation/quotes
        def _fn_ids(q: str) -> list[int]:
            rows, _ = db.query_photos(library=LibraryFilters(filename=q))
            return [int(r["id"]) for r in rows]

        def _cam_ids(q: str) -> list[int]:
            rows, _ = db.query_photos(library=LibraryFilters(camera=q))
            return [int(r["id"]) for r in rows]

        def _search_ids(q: str) -> list[int]:
            rows, _ = db.query_photos(search=q)
            return [int(r["id"]) for r in rows]

        assert _fn_ids("_1%") == [p1]
        assert _fn_ids("STRASSE") == [p2]
        assert _fn_ids("straße") == [p2]
        assert _fn_ids('quote"test-(1):') == [p3]
        assert _fn_ids("CAFÉ") == [p4]
        assert _fn_ids("fé") == [p4]  # < 3 chars fallback
        assert _fn_ids("1%") == [p1]  # < 3 chars literal fallback

        assert _cam_ids("sony a7") == [p1]  # cross-column with short 2nd token
        assert _cam_ids("a7 iv") == [p1]    # both tokens < 3 chars fallback
        assert _cam_ids("15_pro") == [p2]
        assert _cam_ids("24-70") == [p4]

        assert _search_ids("sunset") == [p3]
        assert _search_ids("street") == [p1]
        assert _search_ids("IMG_1%") == [p1]  # LIKE wildcard path skips FTS prefilter safely
        assert _search_ids("   ") == [p4, p3, p2, p1]

        # Helper edge cases
        assert fts_match_expr(("file_name",), "ab") is None
        assert fts_match_expr(("file_name",), "   ") is None
        assert fts_match_expr(("file_name",), 'a"b') == 'file_name : "a""b"'
        assert (
            fts_match_expr(("camera_make", "camera_model"), "sony a7iv", split_tokens=True)
            == '{camera_make camera_model} : "sony" AND {camera_make camera_model} : "a7iv"'
        )

        # Trigger sync on UPDATE and DELETE
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE photos SET file_name = 'Renamed_Mountain.jpg', scene_category = 'Alpine' WHERE id = ?",
                (p1,),
            )
        assert _fn_ids("_1%") == []
        assert _fn_ids("mountain") == [p1]
        assert _search_ids("alpine") == [p1]

        with db.write_tx() as conn:
            conn.execute("DELETE FROM photos WHERE id = ?", (p1,))
        assert _fn_ids("mountain") == []
        assert _search_ids("alpine") == []
        assert (
            db.get_conn().execute("SELECT COUNT(*) FROM photos_fts WHERE rowid = ?", (p1,)).fetchone()[0]
            == 0
        )
    finally:
        db.close()


def test_upgrade_v2_to_v3_backfills_fts_and_stack_covers_and_backups_pass(tmp_path: Path) -> None:
    db_path = tmp_path / "gallery.db"
    now = utc_now_iso()
    # Create a real DB, then strip v3 artifacts and reset user_version to 2 to simulate upgrade.
    db = Database(db_path)
    fid = db.add_or_get_folder(str(tmp_path / "photos"))["id"]
    p1 = _seed_photo(
        db, fid, str(tmp_path / "photos/a.jpg"), "Straße_alpha.jpg", "sha_a",
        effective_at="2026-02-01T00:00:00", camera_make="Sony", camera_model="A7C", scene_category="City",
    )
    p2 = _seed_photo(
        db, fid, str(tmp_path / "photos/b.jpg"), "beta.jpg", "sha_b",
        effective_at="2026-02-02T00:00:00", camera_make="Sony", camera_model="A7C", scene_category="City",
    )
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO stack_members(photo_id, digest, stack_id, kind, score) VALUES (?, 'sha_a', 'ST', 'exact', 1.0), (?, 'sha_b', 'ST', 'exact', 9.0)",
            (p1, p2),
        )
    db.close()

    with closing(sqlite3.connect(str(db_path))) as raw:
        for trig in (
            "tr_stack_members_ai", "tr_stack_members_ad", "tr_stack_members_au",
            "tr_stack_prefs_ai", "tr_stack_prefs_au", "tr_stack_prefs_ad",
            "tr_photos_bd_stack", "tr_photos_au_stack",
            "tr_photos_fts_ai", "tr_photos_fts_ad", "tr_photos_fts_au",
        ):
            raw.execute(f"DROP TRIGGER IF EXISTS {trig}")
        raw.execute("DROP TABLE IF EXISTS photos_fts")
        raw.execute("DROP TABLE IF EXISTS stack_dirty")
        raw.execute("DROP INDEX IF EXISTS idx_stack_members_cover")
        raw.execute("ALTER TABLE stack_members DROP COLUMN is_cover")
        raw.execute("ALTER TABLE stack_members DROP COLUMN stack_size")
        raw.execute("PRAGMA user_version = 2")
        raw.commit()

    upgraded = Database(db_path)
    try:
        conn = upgraded.get_conn()
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == Database.SCHEMA_VERSION == 4
        assert conn.execute("SELECT COUNT(*) FROM photos_fts").fetchone()[0] == 2
        assert upgraded.query_photos(library=LibraryFilters(filename="STRASSE"))[1] == 1
        assert upgraded.query_photos(search="city")[1] == 2

        rows = {
            int(r["photo_id"]): (int(r["is_cover"]), int(r["stack_size"]))
            for r in conn.execute("SELECT photo_id, is_cover, stack_size FROM stack_members").fetchall()
        }
        assert rows == {p1: (0, 2), p2: (1, 2)}
        grouped, total, stack_count = upgraded.query_photo_page(grouped=True)
        assert total == 1 and stack_count == 1 and [r["id"] for r in grouped] == [p2]
    finally:
        upgraded.close()

    # Verify backup & restore integrity with FTS5 virtual table and triggers present.
    snap = catalog_backup.create(tmp_path, "manual")
    restored_path = catalog_backup.restore(snap, tmp_path / "restored")
    restored_db = Database(restored_path)
    try:
        assert [tuple(r) for r in restored_db.get_conn().execute("PRAGMA integrity_check").fetchall()] == [("ok",)]
        assert restored_db.get_conn().execute("PRAGMA foreign_key_check").fetchall() == []
        assert restored_db.query_photos(library=LibraryFilters(filename="STRASSE"))[1] == 1
        assert restored_db.query_photo_page(stacks_only=True)[1] == 1
    finally:
        restored_db.close()
