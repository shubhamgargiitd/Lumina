"""Time metadata paging only, on a new synthetic gallery. Run as a module."""
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from backend.db import Database


def benchmark():
    with TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "gallery.db")
        try:
            folder = db.add_or_get_folder(tmp)["id"]
            with db.write_tx() as conn:
                conn.execute("""
                    WITH RECURSIVE n(i) AS (
                        SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<100000
                    )
                    INSERT INTO photos (folder_id, file_path, file_name, file_size,
                        mtime_ns, sha256, effective_at, created_at, updated_at)
                    SELECT ?, 'test/'||i, i||'.jpg', 1, 0, printf('%064x',i),
                        datetime(1700000000+i,'unixepoch'), '', '' FROM n
                """, (folder,))
                conn.execute("""
                    INSERT INTO stack_members(photo_id,digest,stack_id,kind,score)
                    SELECT id,sha256,'stack-'||((id-1)/3),'similar_stack',id%3
                    FROM photos WHERE id<=60000
                """)
            for mode, expected, options in [
                ("individual", 100000, {}),
                ("grouped", 60000, {"grouped": True}),
                ("stacks", 20000, {"stacks_only": True}),
            ]:
                times = []
                for _ in range(3):
                    start = perf_counter()
                    rows, total, stack_count = db.query_photo_page(limit=120, **options)
                    times.append(1000 * (perf_counter() - start))
                    assert total == expected and len(rows) == 120
                    assert stack_count == (20000 if options else 0)
                    assert len({row["id"] for row in rows}) == 120
                print(f"{mode}: {total} tiles, median first page {median(times):.1f} ms")
        finally:
            db.close()


if __name__ == "__main__":
    benchmark()
