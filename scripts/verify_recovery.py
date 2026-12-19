r"""Isolated V2.6/V2.9 interrupted-scan recovery and populated backup/restore verifier.

Run from the repository root with the workspace backend Python:
    backend\\.venv\\Scripts\\python.exe -m scripts.verify_recovery
"""

from __future__ import annotations

import argparse
from contextlib import closing
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import queue
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from importlib.util import find_spec
from scripts.verify_startup import process_tree, surviving_processes
from PIL import Image, ImageDraw
from PIL.TiffImagePlugin import IFDRational


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = REPO_ROOT / "data" / "models"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "data" / "grouping" / "weights"
DEFAULT_CONFIG_PATH = REPO_ROOT / "backend" / "config.yaml"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _deg_to_dms_rational(deg: float) -> Tuple[IFDRational, IFDRational, IFDRational]:
    d = int(abs(deg))
    rem = (abs(deg) - d) * 60.0
    m = int(rem)
    s = int(round((rem - m) * 60.0 * 100.0))
    return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(s, 100))


def _write_synthetic_jpeg(
    path: Path,
    *,
    pattern: str,
    taken_dt: datetime,
    gps: Optional[Tuple[float, float]] = None,
    size: Tuple[int, int] = (640, 480),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (24, 28, 40))
    draw = ImageDraw.Draw(img)
    if pattern == "beach":
        draw.rectangle([0, 0, size[0], size[1] // 2], fill=(120, 190, 245))
        draw.rectangle([0, size[1] // 2, size[0], int(size[1] * 0.72)], fill=(25, 110, 175))
        draw.rectangle([0, int(size[1] * 0.72), size[0], size[1]], fill=(228, 205, 155))
        draw.ellipse([size[0] - 120, 30, size[0] - 40, 110], fill=(255, 230, 120))
    elif pattern == "mountain":
        draw.rectangle([0, 0, size[0], size[1]], fill=(160, 205, 235))
        draw.polygon([(40, size[1]), (220, 140), (420, size[1])], fill=(70, 95, 80))
        draw.polygon([(220, size[1]), (440, 110), (620, size[1])], fill=(55, 80, 65))
    elif pattern == "city":
        draw.rectangle([0, 0, size[0], size[1]], fill=(25, 30, 52))
        for bx in range(30, size[0] - 60, 95):
            draw.rectangle([bx, 120, bx + 70, size[1]], fill=(85, 95, 115))
            for wy in range(145, size[1] - 30, 35):
                draw.rectangle([bx + 12, wy, bx + 28, wy + 18], fill=(245, 215, 110))
                draw.rectangle([bx + 42, wy, bx + 58, wy + 18], fill=(245, 215, 110))
    else:
        draw.rectangle([40, 40, size[0] - 40, size[1] - 40], fill=(190, 190, 205))

    exif = Image.Exif()
    exif[0x010F] = "LuminaTest"
    exif[0x0110] = "SyntheticCam"
    exif[0x9003] = taken_dt.strftime("%Y:%m:%d %H:%M:%S")
    exif[0x9004] = taken_dt.strftime("%Y:%m:%d %H:%M:%S")
    if gps is not None:
        lat, lon = gps
        exif[0x8825] = {
            1: "N" if lat >= 0 else "S",
            2: _deg_to_dms_rational(lat),
            3: "E" if lon >= 0 else "W",
            4: _deg_to_dms_rational(lon),
        }
    img.save(path, format="JPEG", quality=92, exif=exif.tobytes())


def _create_fixtures(fixtures_root: Path) -> Dict[str, str]:
    folder_a = fixtures_root / "folder_a"
    folder_b = fixtures_root / "folder_b"
    folder_a.mkdir(parents=True, exist_ok=True)
    folder_b.mkdir(parents=True, exist_ok=True)

    insight_imgs = Path(find_spec("insightface").origin).parent / "data" / "images"
    t1_src = insight_imgs / "t1.jpg"
    assert t1_src.is_file(), f"Missing InsightFace fixture: {t1_src}"

    base = datetime(2025, 6, 1, 10, 0, 0, tzinfo=timezone.utc)

    # Folder A (4 files): full group photo + 2 synthetic EXIF/GPS scenes + 1 city scene
    shutil.copyfile(t1_src, folder_a / "group_t1.jpg")
    with Image.open(t1_src) as t1_raw:
        t1_rgb = t1_raw.convert("RGB")
        tw, th = t1_rgb.size
        t1_rgb.crop((0, 0, int(tw * 0.6), th)).save(folder_a / "group_t1_left.jpg", format="JPEG", quality=92)
    _write_synthetic_jpeg(
        folder_a / "beach_miami_1.jpg",
        pattern="beach",
        taken_dt=base,
        gps=(25.7617, -80.1918),
    )
    _write_synthetic_jpeg(
        folder_a / "alps_mountain_1.jpg",
        pattern="mountain",
        taken_dt=base + timedelta(days=4),
        gps=(46.5775, 7.9052),
    )

    # Folder B (4 files): right crop of t1.jpg (so faces cluster across folders) + beach pair (exact copy) + city
    with Image.open(t1_src) as t1_raw:
        t1_rgb = t1_raw.convert("RGB")
        tw, th = t1_rgb.size
        t1_rgb.crop((int(tw * 0.35), 0, tw, th)).save(folder_b / "group_t1_right.jpg", format="JPEG", quality=92)

    _write_synthetic_jpeg(
        folder_b / "beach_miami_2.jpg",
        pattern="beach",
        taken_dt=base + timedelta(hours=1),
        gps=(25.7619, -80.1915),
    )
    shutil.copyfile(folder_b / "beach_miami_2.jpg", folder_b / "beach_miami_2_copy.jpg")
    _write_synthetic_jpeg(
        folder_b / "city_night_1.jpg",
        pattern="city",
        taken_dt=base + timedelta(days=9),
        gps=None,
    )

    hashes: Dict[str, str] = {}
    for folder in (folder_a, folder_b):
        for p in sorted(folder.iterdir()):
            if p.is_file():
                hashes[str(p.resolve())] = _sha256_file(p)
    assert len(hashes) == 8
    return hashes


def _verify_fixture_hashes(expected: Dict[str, str]) -> None:
    for path_str, digest in expected.items():
        p = Path(path_str)
        assert p.is_file(), f"Original fixture missing: {p}"
        actual = _sha256_file(p)
        assert actual == digest, f"Fixture hash changed for {p}: {actual} != {digest}"


def _snapshot_tree(root: Path) -> Dict[str, Tuple[int, int]]:
    if not root.exists():
        return {}
    snap: Dict[str, Tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[str(p.relative_to(root))] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


def _terminate_pid_win32(pid: int) -> None:
    if sys.platform != "win32":
        os.kill(pid, 9)
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(1, False, pid)
    if handle:
        try:
            kernel.TerminateProcess(wintypes.HANDLE(handle), 1)
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))


class PrivateBackend:
    """Manages a single isolated backend.main subprocess and its owned descendants."""

    def __init__(self, data_dir: Path, config_path: Path, log_path: Path) -> None:
        self.data_dir = data_dir
        self.config_path = config_path
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen[str]] = None
        self.base_url: Optional[str] = None
        self.owned_pids: Set[int] = set()
        self._log_file = None
        self._reader_thread: Optional[threading.Thread] = None
        self._ready_queue: queue.Queue[str] = queue.Queue()

    def start(self, timeout: float = 45.0) -> str:
        env = dict(os.environ)
        env.pop("GALLERY_DEV_BACKEND_URL", None)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["NO_ALBUMENTATIONS_UPDATE"] = "1"
        env["GALLERY_DATA_DIR"] = str(self.data_dir)
        if DEFAULT_MODELS_DIR.is_dir():
            env["GALLERY_MODELS_DIR"] = str(DEFAULT_MODELS_DIR)
        if (
            (DEFAULT_WEIGHTS_DIR / "dinov2-large.safetensors").is_file()
            and (DEFAULT_WEIGHTS_DIR / "siglip-base.safetensors").is_file()
        ):
            env["GALLERY_GROUPING_WEIGHTS"] = str(DEFAULT_WEIGHTS_DIR)

        cmd = [
            sys.executable,
            "-m",
            "backend.main",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--data-dir",
            str(self.data_dir),
            "--config",
            str(self.config_path),
            "--parent-pid",
            str(os.getpid()),
        ]
        self._log_file = self.log_path.open("w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.owned_pids.add(self.proc.pid)

        def _pump_stdout() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            assert self._log_file is not None
            for line in self.proc.stdout:
                self._log_file.write(line)
                self._log_file.flush()
                if line.startswith("READY http://"):
                    self._ready_queue.put(line.strip().split(" ", 1)[1])

        self._reader_thread = threading.Thread(target=_pump_stdout, daemon=True)
        self._reader_thread.start()

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Backend exited early with code {self.proc.returncode}; see {self.log_path}")
            self.owned_pids.update(process_tree(self.proc.pid))
            try:
                self.base_url = self._ready_queue.get(timeout=0.25)
                break
            except queue.Empty:
                continue

        if not self.base_url:
            raise TimeoutError(f"Backend did not announce READY within {timeout}s")

        # Wait until /health returns HTTP 200
        while time.monotonic() < deadline:
            self.owned_pids.update(process_tree(self.proc.pid))
            try:
                status, payload = http_json(self.base_url, "GET", "/health")
                if status == 200 and payload.get("db_ready"):
                    return self.base_url
            except (OSError, URLError):
                time.sleep(0.15)
        raise TimeoutError(f"Backend /health did not become ready within {timeout}s")

    def refresh_owned_pids(self) -> Set[int]:
        if self.proc is not None and self.proc.poll() is None:
            self.owned_pids.update(process_tree(self.proc.pid))
        return set(self.owned_pids)

    def terminate_hard(self) -> List[int]:
        """Terminate ONLY this private backend process and its tracked descendants."""
        if self.proc is None:
            return []
        self.refresh_owned_pids()
        # A previously observed child PID may have exited. Only terminate current descendants.
        if self.proc.poll() is None:
            for pid in process_tree(self.proc.pid):
                _terminate_pid_win32(pid)
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        survivors = surviving_processes(self.owned_pids, timeout=8.0)
        self._close_streams()
        return survivors

    def shutdown_clean(self, timeout: float = 20.0) -> Tuple[int, List[int]]:
        if self.proc is None:
            return 0, []
        self.refresh_owned_pids()
        if self.base_url and self.proc.poll() is None:
            status, payload = http_json(self.base_url, "POST", "/api/shutdown", {})
            assert status == 200 and payload.get("status") == "shutting_down", (status, payload)
        rc = self.proc.wait(timeout=timeout)
        survivors = surviving_processes(self.owned_pids, timeout=8.0)
        self._close_streams()
        return rc, survivors

    def ensure_stopped(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.terminate_hard()
        else:
            self._close_streams()

    def _close_streams(self) -> None:
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


def http_json(base_url: str, method: str, path: str, body: Any = None, timeout: float = 15.0) -> Tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(base_url + path, method=method, data=data, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else None
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, raw


def http_bytes(base_url: str, path: str, timeout: float = 15.0) -> Tuple[int, Dict[str, str], bytes]:
    req = Request(base_url + path, method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, headers, resp.read()
    except HTTPError as exc:
        headers = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, headers, exc.read()


class SSEReader:
    """Reads /events/progress lines on a background thread into a queue."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.events: queue.Queue[Dict[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        host_port = self.base_url.replace("http://", "", 1)
        host, port_str = host_port.split(":", 1)
        conn = http.client.HTTPConnection(host, int(port_str), timeout=30)
        self._conn = conn
        try:
            conn.request("GET", "/events/progress")
            resp = conn.getresponse()
            while not self._stop.is_set():
                line = resp.fp.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text.startswith("data: "):
                    try:
                        self.events.put(json.loads(text[6:]))
                    except json.JSONDecodeError:
                        pass
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _wait_hardware_ready(base_url: str, timeout: float = 30.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st, health = http_json(base_url, "GET", "/health")
        if st == 200 and not health.get("hardware_pending", False):
            return health
        time.sleep(0.15)
    raise TimeoutError("Hardware probe did not finish in time")


def _wait_job_completion(
    base_url: str,
    job_id: Optional[str] = None,
    sse: Optional[SSEReader] = None,
    timeout: float = 180.0,
) -> Optional[Dict[str, Any]]:
    deadline = time.monotonic() + timeout
    terminal_event: Optional[Dict[str, Any]] = None
    while time.monotonic() < deadline:
        if sse is not None:
            while True:
                try:
                    evt = sse.events.get_nowait()
                except queue.Empty:
                    break
                if (job_id is None or evt.get("job_id") == job_id) and evt.get("state") in ("complete", "error"):
                    terminal_event = evt
        _, health = http_json(base_url, "GET", "/health")
        if health.get("active_job") is None:
            if terminal_event is not None:
                return terminal_event
            # Give SSE queue a tiny grace window for terminal event delivery
            if sse is not None:
                try:
                    evt = sse.events.get(timeout=0.3)
                    if (job_id is None or evt.get("job_id") == job_id) and evt.get("state") in ("complete", "error"):
                        return evt
                except queue.Empty:
                    pass
            return None
        time.sleep(0.25)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def _copy_db_for_inspection(src_data_dir: Path, inspect_dir: Path) -> Path:
    inspect_dir.mkdir(parents=True, exist_ok=True)
    for name in ("gallery.db", "gallery.db-wal", "gallery.db-shm"):
        src = src_data_dir / name
        if src.exists():
            shutil.copy2(src, inspect_dir / name)
    return inspect_dir / "gallery.db"


def _inspect_sqlite(db_path: Path) -> Dict[str, Any]:
    with closing(sqlite3.connect(str(db_path), timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        fk_errors = [tuple(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
        folders = [dict(r) for r in conn.execute("SELECT id, path, status, photo_count FROM folders ORDER BY id").fetchall()]
        photos = [
            dict(r)
            for r in conn.execute(
                "SELECT id, folder_id, file_path, file_name, sha256, thumbnail_path, ingest_status, "
                "faces_processed, clip_processed, trip_cluster_id, scene_cluster_id, scene_category "
                "FROM photos ORDER BY id"
            ).fetchall()
        ]
        jobs = [
            dict(r)
            for r in conn.execute(
                "SELECT job_id, folder_id, recluster_only, status, stage, completed_folders_json, "
                "attempt_count, error_code FROM scan_jobs ORDER BY created_at, rowid"
            ).fetchall()
        ]
        people = [
            dict(r)
            for r in conn.execute(
                "SELECT id, name, is_user_named, face_count, photo_count FROM person_clusters ORDER BY id"
            ).fetchall()
        ]
        faces_count = int(conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
        trips_count = int(conn.execute("SELECT COUNT(*) FROM trip_clusters").fetchone()[0])
        cat_count = int(conn.execute("SELECT COUNT(*) FROM photo_categories").fetchone()[0])
        stack_rows = [
            dict(r)
            for r in conn.execute("SELECT stack_id, photo_id, digest FROM stack_members ORDER BY stack_id, photo_id").fetchall()
        ]
        dup_paths = [
            dict(r)
            for r in conn.execute(
                "SELECT file_path, COUNT(*) AS c FROM photos GROUP BY file_path HAVING c > 1"
            ).fetchall()
        ]
    return {
        "journal_mode": str(journal_mode),
        "integrity": integrity,
        "fk_errors": fk_errors,
        "folders": folders,
        "photos": photos,
        "jobs": jobs,
        "people": people,
        "faces_count": faces_count,
        "trips_count": trips_count,
        "photo_categories_count": cat_count,
        "stack_members": stack_rows,
        "duplicate_file_paths": dup_paths,
    }


def _verify_all_previews_via_http(
    base_url: str,
    photos_items: List[Dict[str, Any]],
    expected_hashes: Dict[str, str],
    *,
    expect_thumbs: bool,
) -> Dict[str, Any]:
    checked = 0
    for item in photos_items:
        pid = int(item["id"])
        st_detail, detail = http_json(base_url, "GET", f"/api/photos/{pid}")
        assert st_detail == 200, (pid, st_detail, detail)
        file_path = str(Path(detail["file_path"]).resolve())
        assert detail["sha256"] == expected_hashes[file_path], (pid, file_path, detail["sha256"])

        st_full, _, full_bytes = http_bytes(base_url, f"/api/media/full/{pid}")
        assert st_full == 200, (pid, st_full)
        assert _sha256_bytes(full_bytes) == expected_hashes[file_path], f"Full media mismatch for photo {pid}"

        st_thumb, thumb_hdrs, thumb_bytes = http_bytes(base_url, f"/api/media/thumb/{pid}")
        if expect_thumbs:
            assert st_thumb == 200, f"Expected valid thumb for photo {pid}, got {st_thumb}"
            assert thumb_hdrs.get("content-type", "").startswith("image/webp"), thumb_hdrs
            with Image.open(io.BytesIO(thumb_bytes)) as im:
                im.load()
                assert im.format == "WEBP" and im.width > 0 and im.height > 0, (pid, im.format, im.size)
        else:
            assert st_thumb == 404, f"Expected 404 for excluded thumb before rescan, got {st_thumb}"
        checked += 1
    return {"checked_photos": checked, "expect_thumbs": expect_thumbs}


def run_verification(keep_temp: bool = False) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "weights": {
            "models_dir_exists": DEFAULT_MODELS_DIR.is_dir(),
            "grouping_weights_exists": (
                (DEFAULT_WEIGHTS_DIR / "dinov2-large.safetensors").is_file()
                and (DEFAULT_WEIGHTS_DIR / "siglip-base.safetensors").is_file()
            ),
        },
        "timings_sec": {},
    }
    models_before = _snapshot_tree(DEFAULT_MODELS_DIR)
    weights_before = _snapshot_tree(DEFAULT_WEIGHTS_DIR)
    config_before = _sha256_file(DEFAULT_CONFIG_PATH)

    temp_ctx = tempfile.TemporaryDirectory(prefix="lumina-recovery-verify-", delete=not keep_temp)
    temp_root = Path(temp_ctx.name)
    try:
        fixtures_dir = temp_root / "fixtures"
        data_dir = temp_root / "catalog"
        restore_dir = temp_root / "restored_catalog"
        crash_inspect_dir = temp_root / "crash_inspect"
        cfg_path = temp_root / "config.yaml"
        restore_cfg_path = temp_root / "restore_config.yaml"
        shutil.copyfile(DEFAULT_CONFIG_PATH, cfg_path)
        shutil.copyfile(DEFAULT_CONFIG_PATH, restore_cfg_path)

        original_hashes = _create_fixtures(fixtures_dir)
        folder_a = fixtures_dir / "folder_a"
        folder_b = fixtures_dir / "folder_b"

        # ------------------------------------------------------------------
        # Phase 1: Real HTTP backend #1 -> start scan -> hard-terminate mid-scan
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        b1 = PrivateBackend(data_dir, cfg_path, temp_root / "backend1.log")
        sse1: Optional[SSEReader] = None
        try:
            url1 = b1.start()
            hw1 = _wait_hardware_ready(url1)
            results["backend1_hardware"] = hw1["hardware"]

            sse1 = SSEReader(url1)
            sse1.start()

            st_a, res_a = http_json(url1, "POST", "/api/folders", {"path": str(folder_a), "trigger_scan": False})
            assert st_a == 200, (st_a, res_a)
            st_b, res_b = http_json(url1, "POST", "/api/folders", {"path": str(folder_b), "trigger_scan": False})
            assert st_b == 200, (st_b, res_b)

            st_scan, res_scan = http_json(
                url1, "POST", "/api/jobs/scan", {"folder_id": None, "recluster_only": False}
            )
            assert st_scan == 200, (st_scan, res_scan)
            interrupted_job_id = res_scan["job_id"]

            interrupted_evt = None
            seen_stages: List[str] = []
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                try:
                    evt = sse1.events.get(timeout=0.5)
                except queue.Empty:
                    continue
                if evt.get("job_id") != interrupted_job_id:
                    continue
                stage = str(evt.get("stage"))
                state = str(evt.get("state"))
                if not seen_stages or seen_stages[-1] != stage:
                    seen_stages.append(stage)
                if state in ("complete", "error"):
                    raise RuntimeError(f"Scan finished before interruption could fire: {evt}")
                if state == "running" and stage in ("grouping", "faces", "locations", "scenes"):
                    interrupted_evt = evt
                    break

            assert interrupted_evt is not None, f"Never reached interruptible stage; seen={seen_stages}"
            sse1.close()
            sse1 = None

            survivors_1 = b1.terminate_hard()
            assert survivors_1 == [], f"Backend 1 left surviving descendants: {survivors_1}"
        finally:
            if sse1 is not None:
                sse1.close()
            b1.ensure_stopped()
        results["timings_sec"]["phase1_until_interrupt"] = round(time.perf_counter() - t0, 3)

        # Inspect a copy of the crashed DB without altering data_dir's WAL/SHM state
        crash_db_copy = _copy_db_for_inspection(data_dir, crash_inspect_dir)
        crash_state = _inspect_sqlite(crash_db_copy)
        assert crash_state["integrity"] == ["ok"], crash_state["integrity"]
        assert crash_state["fk_errors"] == [], crash_state["fk_errors"]
        assert crash_state["duplicate_file_paths"] == [], crash_state["duplicate_file_paths"]
        crash_job = next(j for j in crash_state["jobs"] if j["job_id"] == interrupted_job_id)
        assert crash_job["status"] == "running", f"Expected running job on crash, got {crash_job}"
        pre_crash_id_by_path = {p["file_path"]: int(p["id"]) for p in crash_state["photos"]}
        results["phase1_interrupted"] = {
            "job_id": interrupted_job_id,
            "sse_stage": interrupted_evt["stage"],
            "seen_stages": seen_stages,
            "db_job_status": crash_job["status"],
            "db_job_stage": crash_job["stage"],
            "db_completed_folders": crash_job["completed_folders_json"],
            "pre_crash_photo_count": len(pre_crash_id_by_path),
            "pre_crash_photo_ids": sorted(pre_crash_id_by_path.values()),
        }

        # ------------------------------------------------------------------
        # Phase 2: Restart Backend #2 on same data_dir -> verify recovery & edits
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        b2 = PrivateBackend(data_dir, cfg_path, temp_root / "backend2.log")
        sse2: Optional[SSEReader] = None
        try:
            url2 = b2.start()
            hw2 = _wait_hardware_ready(url2)
            sse2 = SSEReader(url2)
            sse2.start()

            st_bk0, bk_startup = http_json(url2, "GET", "/api/backups")
            assert st_bk0 == 200, (st_bk0, bk_startup)
            results["startup_auto_backup_after_crash"] = bk_startup

            terminal_evt = _wait_job_completion(url2, interrupted_job_id, sse2, timeout=180.0)
            sse2.close()
            sse2 = None
            if terminal_evt is not None:
                assert terminal_evt.get("state") == "complete", terminal_evt

            st_stats, stats2 = http_json(url2, "GET", "/api/stats")
            assert st_stats == 200 and stats2["total_photos"] == 8 and stats2["total_folders"] == 2, stats2

            st_photos, photos2 = http_json(url2, "GET", "/api/photos?grouped=false&limit=100")
            assert st_photos == 200 and photos2["total"] == 8 and len(photos2["items"]) == 8, photos2
            seen_ids = [int(p["id"]) for p in photos2["items"]]
            assert len(set(seen_ids)) == 8, f"Duplicate IDs in API response: {seen_ids}"

            preview_check_2 = _verify_all_previews_via_http(url2, photos2["items"], original_hashes, expect_thumbs=True)

            # Check stacks (exact copy pair must form a stack)
            st_stacks, stacked = http_json(url2, "GET", "/api/photos?grouped=true&stacks_only=true&limit=100")
            assert st_stacks == 200, (st_stacks, stacked)
            assert any(int(item.get("stack_size", 1)) >= 2 for item in stacked["items"]), stacked

            # Check people & perform a persistent user edit (rename)
            st_ppl, people2 = http_json(url2, "GET", "/api/people")
            assert st_ppl == 200 and len(people2["items"]) >= 1, people2
            for person in people2["items"]:
                if person.get("avatar_url"):
                    av_st, av_hdr, av_bytes = http_bytes(url2, person["avatar_url"])
                    assert av_st == 200 and av_hdr.get("content-type", "").startswith("image/webp"), (person, av_st)
                    with Image.open(io.BytesIO(av_bytes)) as im:
                        im.load()
                        assert im.width > 0 and im.height > 0
            target_person_id = int(people2["items"][0]["id"])
            st_ren, renamed_person = http_json(
                url2, "PATCH", f"/api/people/{target_person_id}", {"name": "Verified Recovery Person"}
            )
            assert st_ren == 200 and renamed_person["name"] == "Verified Recovery Person", (st_ren, renamed_person)

            # Patch settings in isolated config
            st_set, patched_settings = http_json(
                url2, "PATCH", "/api/settings", {"scenes": {"zero_shot_threshold": 0.25}}
            )
            assert st_set == 200 and patched_settings["scenes"]["zero_shot_threshold"] == 0.25, patched_settings

            st_album, album = http_json(url2, "POST", "/api/albums", {
                "name": "Verified picks", "photo_ids": seen_ids[:3],
            })
            assert st_album == 201 and album["changed_ids"] == seen_ids[:3], album
            st_fav, fav = http_json(url2, "PUT", "/api/favorites", {"photo_ids": seen_ids[:1], "present": True})
            assert st_fav == 200 and fav["changed_ids"] == seen_ids[:1], fav
            st_matches, matches = http_json(url2, "GET", f"/api/search?similar_to={seen_ids[0]}")
            assert st_matches == 200 and matches["total"] == 7, matches
            assert seen_ids[0] not in {p["id"] for p in matches["items"]}
            results["library"] = {"album_id": album["album_id"], "photo_ids": seen_ids[:3],
                                  "favorite_id": seen_ids[0], "other_visual_matches": matches["total"]}

            # Create manual populated backup via HTTP API
            st_bk_post, bk_manual = http_json(url2, "POST", "/api/backups")
            assert st_bk_post == 200, (st_bk_post, bk_manual)
            assert bk_manual["latest"] and bk_manual["latest"].startswith("manual-"), bk_manual

            rc2, survivors2 = b2.shutdown_clean()
            assert rc2 == 0 and survivors2 == [], (rc2, survivors2)
        finally:
            if sse2 is not None:
                sse2.close()
            b2.ensure_stopped()
        results["timings_sec"]["phase2_recovery_and_backup"] = round(time.perf_counter() - t1, 3)

        # Inspect recovered DB directly after clean shutdown
        recovered_state = _inspect_sqlite(data_dir / "gallery.db")
        assert recovered_state["journal_mode"].lower() == "wal"
        assert recovered_state["integrity"] == ["ok"], recovered_state["integrity"]
        assert recovered_state["fk_errors"] == [], recovered_state["fk_errors"]
        assert recovered_state["duplicate_file_paths"] == [], recovered_state["duplicate_file_paths"]
        assert len(recovered_state["photos"]) == 8
        post_id_by_path = {p["file_path"]: int(p["id"]) for p in recovered_state["photos"]}
        for path_str, pre_id in pre_crash_id_by_path.items():
            assert post_id_by_path[path_str] == pre_id, (
                f"Photo ID changed across recovery for {path_str}: {pre_id} -> {post_id_by_path[path_str]}"
            )
        recovered_job = next(j for j in recovered_state["jobs"] if j["job_id"] == interrupted_job_id)
        assert recovered_job["status"] == "completed", recovered_job
        assert recovered_job["stage"] == "complete", recovered_job
        assert recovered_job["attempt_count"] >= 2, recovered_job
        results["phase2_recovered"] = {
            "stats": stats2,
            "hardware": hw2["hardware"],
            "job_attempt_count": recovered_job["attempt_count"],
            "photo_ids_preserved_from_crash": len(pre_crash_id_by_path),
            "all_photo_ids": sorted(post_id_by_path.values()),
            "previews_verified": preview_check_2["checked_photos"],
            "faces_count": recovered_state["faces_count"],
            "trips_count": recovered_state["trips_count"],
            "photo_categories_count": recovered_state["photo_categories_count"],
            "stack_members_count": len(recovered_state["stack_members"]),
            "manual_backup_name": bk_manual["latest"],
        }

        # ------------------------------------------------------------------
        # Phase 3: Restore manual populated backup into separate directory
        # ------------------------------------------------------------------
        t2 = time.perf_counter()
        manual_backup_path = data_dir / "backups" / bk_manual["latest"]
        assert manual_backup_path.is_file(), f"Missing backup file: {manual_backup_path}"
        source_db_sha_before_restore = _sha256_file(data_dir / "gallery.db")

        from backend.services import catalog_backup

        restored_db_path = catalog_backup.restore(manual_backup_path, restore_dir)
        assert restored_db_path == restore_dir / "gallery.db" and restored_db_path.is_file()
        assert _sha256_file(data_dir / "gallery.db") == source_db_sha_before_restore

        restored_state = _inspect_sqlite(restored_db_path)
        assert restored_state["integrity"] == ["ok"], restored_state["integrity"]
        assert restored_state["fk_errors"] == [], restored_state["fk_errors"]
        assert restored_state["duplicate_file_paths"] == []
        assert all(j["status"] not in ("running", "queued") for j in restored_state["jobs"]), restored_state["jobs"]

        # Exact equivalence of populated rows between source DB and restored DB
        src_photo_tuples = [
            (p["id"], p["folder_id"], p["file_path"], p["sha256"], p["thumbnail_path"])
            for p in recovered_state["photos"]
        ]
        rst_photo_tuples = [
            (p["id"], p["folder_id"], p["file_path"], p["sha256"], p["thumbnail_path"])
            for p in restored_state["photos"]
        ]
        assert rst_photo_tuples == src_photo_tuples, "Restored photo rows/IDs diverged from source"
        assert restored_state["people"] == recovered_state["people"], "Restored people diverged"
        assert restored_state["faces_count"] == recovered_state["faces_count"]
        assert restored_state["trips_count"] == recovered_state["trips_count"]
        assert restored_state["photo_categories_count"] == recovered_state["photo_categories_count"]
        assert restored_state["stack_members"] == recovered_state["stack_members"]

        # Launch Backend #3 against restored_dir to verify live serving + thumbnail regeneration
        b3 = PrivateBackend(restore_dir, restore_cfg_path, temp_root / "backend3.log")
        sse3: Optional[SSEReader] = None
        try:
            url3 = b3.start()
            _wait_hardware_ready(url3)
            _, health3 = http_json(url3, "GET", "/health")
            assert health3.get("active_job") is None, f"Restored catalog unexpectedly started job: {health3}"
            sse3 = SSEReader(url3)
            sse3.start()

            st_stats3, stats3 = http_json(url3, "GET", "/api/stats")
            assert st_stats3 == 200 and stats3 == stats2, (stats3, stats2)

            st_trips3, trips3 = http_json(url3, "GET", "/api/trips")
            assert st_trips3 == 200 and len(trips3["items"]) == recovered_state["trips_count"], trips3

            st_p3, photos3 = http_json(url3, "GET", "/api/photos?grouped=false&limit=100")
            assert st_p3 == 200 and photos3["total"] == 8
            assert sorted(int(p["id"]) for p in photos3["items"]) == sorted(post_id_by_path.values())

            st_ppl3, people3 = http_json(url3, "GET", "/api/people")
            assert st_ppl3 == 200
            assert any(p["name"] == "Verified Recovery Person" and p["is_user_named"] for p in people3["items"])

            # Before rescan: full media works, excluded thumbnails return 404
            _verify_all_previews_via_http(url3, photos3["items"], original_hashes, expect_thumbs=False)

            # Rescan restored catalog -> regenerates thumbnails without changing IDs or user edits
            st_rescan, rescan_resp = http_json(
                url3, "POST", "/api/jobs/scan", {"folder_id": None, "recluster_only": False}
            )
            assert st_rescan == 200, (st_rescan, rescan_resp)
            rescan_evt = _wait_job_completion(url3, rescan_resp["job_id"], sse3, timeout=180.0)
            sse3.close()
            sse3 = None
            if rescan_evt is not None:
                assert rescan_evt.get("state") == "complete", rescan_evt

            st_p3_after, photos3_after = http_json(url3, "GET", "/api/photos?grouped=false&limit=100")
            assert st_p3_after == 200 and photos3_after["total"] == 8
            assert sorted(int(p["id"]) for p in photos3_after["items"]) == sorted(post_id_by_path.values())
            _verify_all_previews_via_http(url3, photos3_after["items"], original_hashes, expect_thumbs=True)

            st_picks, picks = http_json(url3, "GET", f"/api/photos?album_id={album['album_id']}")
            assert st_picks == 200 and sorted(x["id"] for x in picks["items"]) == sorted(seen_ids[:3])
            assert [x["id"] for x in picks["items"] if x["favorite"]] == seen_ids[:1]
            results["library"]["restored_after_rescan"] = True

            st_ppl3_after, people3_after = http_json(url3, "GET", "/api/people")
            assert st_ppl3_after == 200
            assert any(
                p["name"] == "Verified Recovery Person" and p["is_user_named"]
                for p in people3_after["items"]
            )
            for person in people3_after["items"]:
                if person.get("avatar_url"):
                    av_st, av_hdr, av_bytes = http_bytes(url3, person["avatar_url"])
                    assert av_st == 200 and av_hdr.get("content-type", "").startswith("image/webp"), (person, av_st)
                    with Image.open(io.BytesIO(av_bytes)) as im:
                        im.load()
                        assert im.width > 0 and im.height > 0

            rc3, survivors3 = b3.shutdown_clean()
            assert rc3 == 0 and survivors3 == [], (rc3, survivors3)
        finally:
            if sse3 is not None:
                sse3.close()
            b3.ensure_stopped()
        results["timings_sec"]["phase3_restore_and_verify"] = round(time.perf_counter() - t2, 3)

        # Final integrity check on restored DB after rescan + clean shutdown
        restored_after_rescan = _inspect_sqlite(restored_db_path)
        assert restored_after_rescan["integrity"] == ["ok"]
        assert restored_after_rescan["fk_errors"] == []
        assert restored_after_rescan["duplicate_file_paths"] == []
        assert [p["id"] for p in restored_after_rescan["photos"]] == [p["id"] for p in recovered_state["photos"]]

        for catalog_root in (data_dir, restore_dir):
            cache_db = catalog_root / "cache.db"
            if cache_db.is_file():
                with closing(sqlite3.connect(str(cache_db), timeout=5)) as cconn:
                    assert [r[0] for r in cconn.execute("PRAGMA integrity_check").fetchall()] == ["ok"]
            for sub in ("thumbnails", "avatars"):
                subdir = catalog_root / sub
                if subdir.is_dir():
                    stray = [p for p in subdir.rglob("*") if p.is_file() and ".tmp" in p.name]
                    assert stray == [], f"Stray temp preview files in {subdir}: {stray}"

        # Verify original fixtures, cached models, and repo backend/config.yaml remained untouched
        _verify_fixture_hashes(original_hashes)
        assert _sha256_file(DEFAULT_CONFIG_PATH) == config_before, "Repo backend/config.yaml was modified!"
        models_after = _snapshot_tree(DEFAULT_MODELS_DIR)
        weights_after = _snapshot_tree(DEFAULT_WEIGHTS_DIR)
        results["readonly_guards"] = {
            "fixture_hashes_verified": len(original_hashes),
            "repo_config_unchanged": True,
            "models_tree_unchanged": models_before == models_after,
            "weights_tree_unchanged": weights_before == weights_after,
            "models_added_or_changed": sorted(
                set(models_after) - set(models_before)
                | {k for k in set(models_after) & set(models_before) if models_after[k] != models_before[k]}
            ),
        }
        assert models_before == models_after and weights_before == weights_after, results["readonly_guards"]
        results["status"] = "PASS"
        return results
    finally:
        if not keep_temp:
            temp_ctx.cleanup()
        else:
            results["kept_temp_dir"] = str(temp_root)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-temp", action="store_true", help="Preserve the temporary test directory after completion.")
    args = parser.parse_args()
    summary = run_verification(keep_temp=args.keep_temp)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
