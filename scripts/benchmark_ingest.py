"""Measure real file indexing, quick rescans and full verification in a disposable catalog."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, time

from PIL import Image, ImageDraw

from backend.config import IngestionConfig
from backend.db import Database
from backend.ingest import ingest_folder


def resident_bytes() -> int:
    if sys.platform == "win32":
        import ctypes as c

        class Counters(c.Structure):
            _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32),
                        ("peak", c.c_size_t), ("working_set", c.c_size_t),
                        ("remaining", c.c_size_t * 6)]

        counters = Counters()
        counters.size = c.sizeof(counters)
        if not c.windll.psapi.GetProcessMemoryInfo(
            c.c_void_p(-1), c.byref(counters), counters.size
        ):
            raise c.WinError()
        return counters.working_set
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def benchmark(count: int) -> list[dict]:
    if count < 1:
        raise ValueError("count must be positive")
    with TemporaryDirectory(prefix="lumina-ingest-") as tmp:
        root = Path(tmp)
        photos = root / "photos"
        photos.mkdir()
        # Give every file a distinct visible label and an old timestamp so even
        # small runs exercise the unchanged-file path outside the race window.
        stamp = time() - 60
        for index in range(count):
            path = photos / f"{index:06}.jpg"
            image = Image.new("RGB", (640, 480), (32, 64 + index % 160, 96))
            ImageDraw.Draw(image).text((40, 60), str(index), fill="white", font_size=42)
            image.save(path, quality=85)
            os.utime(path, (stamp, stamp))

        db = Database(root / "gallery.db")
        try:
            folder = db.add_or_get_folder(str(photos))
            results = []
            for mode in ("initial", "quick", "verify"):
                stop = Event()
                peak = resident_bytes()

                def sample():
                    nonlocal peak
                    while not stop.wait(0.025):
                        peak = max(peak, resident_bytes())

                monitor = Thread(target=sample)
                monitor.start()
                start = perf_counter()
                try:
                    stats = ingest_folder(db, folder, root, IngestionConfig(),
                                          verify_hashes=mode == "verify")
                    elapsed = perf_counter() - start
                finally:
                    stop.set()
                    monitor.join()
                peak = max(peak, resident_bytes())
                expected = stats.new_photos if mode == "initial" else stats.skipped_photos
                if stats.errors or stats.removed_photos or expected != count or stats.total_files != count:
                    raise RuntimeError(f"{mode} failed: {stats}")
                results.append(dict(mode=mode, files=count, seconds=round(elapsed, 3),
                                    files_per_second=round(count / elapsed, 1),
                                    peak_rss_mib=round(peak / 2**20, 1)))
            return results
        finally:
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=15000)
    print(json.dumps(benchmark(parser.parse_args().count), indent=2))
