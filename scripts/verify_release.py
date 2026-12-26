"""Exercise the packaged or workspace Windows backend on CPU and CUDA with disposable data."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "src-tauri/target/release"


def prepare(device, work, release, *, workspace=False):
    images = work / "images"
    images.mkdir()
    packages = Path(sys.prefix) / "Lib/site-packages" if workspace else release / "_internal"
    samples = packages / "insightface/data/images"
    shutil.copy(samples / "t1.jpg", images)
    shutil.copy(samples / "t1.jpg", images / "copy.jpg")
    shutil.copy(samples / "mask_blue.jpg", images)
    config_path = ROOT / "backend/config.yaml" if workspace else release / "_internal/config.yaml"
    config = config_path.read_text(encoding="utf-8")
    config, count = re.subn(r"prefer_gpu: (true|false)", "prefer_gpu: " + str(device == "cuda").lower(), config)
    assert count == 1
    (work / "config.yaml").write_text(config, encoding="utf-8")


def verify(device, work, release, *, models=None, restart=False, workspace=False, face_model="buffalo_s",
           without_faces=False):
    images = work / "images"
    models = models or (ROOT / "data/models" if workspace else release / "models")
    weights = ROOT / "data/grouping/weights" if workspace else models / "grouping/weights"
    env = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
               GALLERY_DATA_DIR=str(work), GALLERY_MODELS_DIR=str(models),
               GALLERY_GROUPING_WEIGHTS=str(weights))
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    log = work / "backend.log"

    def output():
        return log.read_text(errors="replace")

    def request(route, data=None, method=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(url + route, body, {"Content-Type": "application/json"}, method=method)
        with urlopen(req, timeout=120) as response:
            return response.read()

    with log.open("w") as stream:
        command = [sys.executable, "-m", "backend.main"] if workspace else [release / "gallery-backend.exe"]
        proc = subprocess.Popen(
            [*command, "--host", "127.0.0.1", "--port", "0",
             "--data-dir", work, "--parent-pid", str(os.getpid())],
            env=env, stdout=stream, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 150
            while proc.poll() is None and time.monotonic() < deadline:
                match = re.search(r"^READY (http://127\.0\.0\.1:\d+)$", output(), re.M)
                if match:
                    url = match[1]
                    break
                time.sleep(.5)
            else:
                raise RuntimeError("Backend startup failed")
            while True:
                health = json.loads(request("/health"))
                if not health.get("hardware_pending"):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Hardware detection did not finish")
                time.sleep(.3)
            provider = device.upper() + "ExecutionProvider"
            assert health["db_ready"] and health["hardware"]["onnx_provider"] == provider, health
            assert health["version"] == "3.0.0", health
            if restart:
                saved = json.loads((work / "expected.json").read_text())
                settings = json.loads(request("/api/settings"))
                assert settings["scenes"]["batch_size_gpu"] == saved["batch"]
                assert settings["faces"]["model_name"] == face_model
                assert settings["face_model_options"]["locked"]
                rows = json.loads(request("/api/photos"))
                assert rows["total"] == 3 and sorted(p["id"] for p in rows["items"]) == saved["ids"]
                picks = json.loads(request(f"/api/photos?favorite=true&album_id={saved['album_id']}"))
                assert picks["total"] == 1 and picks["items"][0]["id"] == saved["id"]
                assert request(saved["thumb"]).startswith(b"RIFF")
                packages = Path(sys.prefix) / "Lib/site-packages" if workspace else release / "_internal"
                assert (images / "t1.jpg").read_bytes() == (packages / "insightface/data/images/t1.jpg").read_bytes()
                assert (images / "copy.jpg").read_bytes() == (images / "t1.jpg").read_bytes()
                assert (images / "mask_blue.jpg").read_bytes() == (packages / "insightface/data/images/mask_blue.jpg").read_bytes()
                request("/api/shutdown", {})
                assert proc.wait(30) == 0
                print(device, "PASS restart, settings, album, favorite, photo IDs, preview and original bytes", flush=True)
                return
            if device == "cpu":
                subprocess.run(
                    ["node", "--experimental-strip-types", "frontend/tests/api-contract.mjs", "--packaged"],
                    cwd=ROOT, input=request("/openapi.json"), check=True, timeout=60,
                )
            selected = json.loads(request("/api/settings", {"faces": {"model_name": face_model}}, "PATCH"))
            assert selected["faces"]["model_name"] == face_model
            request("/api/folders", {"path": str(images), "trigger_scan": True})
            deadline = time.monotonic() + 480
            while time.monotonic() < deadline:
                time.sleep(1)
                if not json.loads(request("/health"))["active_job"] and "Scene CLIP stage finished" in output():
                    break
            else:
                raise RuntimeError("Indexing did not finish")
            if without_faces:
                assert face_model not in selected["face_model_options"]["installed"]
                assert "Skipping People" in output()
                faces = "People skipped"
            else:
                faces = next(line for line in output().splitlines() if "Face detection stage finished" in line)
                assert faces.count(provider) == 5 and re.search(r"faces=[1-9]", faces), faces
            people = json.loads(request("/api/people"))
            review = json.loads(request("/api/people/review-pairs?minimum=1"))
            assert review["membership_version"] == people["membership_version"]
            assert not review["items"], "All profiles in this group photo appear together"
            assert "device=" + device in next(line for line in output().splitlines() if "Scene CLIP stage finished" in line)
            result = json.loads(request("/api/search?q=person&filename=t1.jpg"))
            item, = result["items"]
            assert item["file_name"] == "t1.jpg" and math.isfinite(item["score"])
            assert request(item["thumbnail_url"]).startswith(b"RIFF")
            ids = sorted(p["id"] for p in json.loads(request("/api/photos"))["items"])
            assert len(ids) == 3
            cache = json.loads(request("/api/cache/stats"))["entries"]
            assert cache["grouping_features_cache"] >= 2, cache
            stacks = json.loads(request("/api/photos?stacks_only=true"))
            assert stacks["total"] >= 1 and stacks["items"][0]["stack_size"] >= 2
            matches = json.loads(request(f"/api/search?similar_to={item['id']}"))
            assert matches["items"][0]["file_name"] == "copy.jpg", matches
            album = json.loads(request("/api/albums", {"name": "Verified album", "photo_ids": ids}))
            request("/api/favorites", {"photo_ids": [item["id"]], "present": True}, "PUT")
            backup = json.loads(request("/api/backups", {}))
            assert not backup["warning"] and (work / "backups" / backup["latest"]).is_file()
            print(device, "PASS grouping features", cache["grouping_features_cache"],
                  "stacks", stacks["total"], "image search, favorites, album and backup", flush=True)
            current = json.loads(request("/api/settings"))["scenes"]["batch_size_gpu"]
            batch = 12 if current != 12 else 16
            request("/api/settings", {"scenes": {"batch_size_gpu": batch}}, "PATCH")
            (work / "expected.json").write_text(json.dumps({
                "id": item["id"], "ids": ids, "album_id": album["album_id"],
                "thumb": item["thumbnail_url"], "batch": batch,
            }))
            request("/api/shutdown", {})
            assert proc.wait(30) == 0
            print(device, "PASS", health["device_name"], item["score"], faces, flush=True)
        except Exception:
            print(output()[-3500:])
            raise
        finally:
            if proc.poll() is None and 'url' in locals():
                try:
                    request("/api/shutdown", {})
                    proc.wait(30)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if proc.poll() is None:
                proc.kill()
                proc.wait(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", action="store_true", help="Use this Python environment and local weights")
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--models", type=Path, help="Separate staged weights directory before Tauri bundling")
    parser.add_argument("--face-model", choices=("buffalo_s", "buffalo_l"), default="buffalo_s")
    parser.add_argument("--without-faces", action="store_true", help="Test a standard install without InsightFace weights")
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    args = parser.parse_args()
    build = ROOT / "backend/build"
    build.mkdir(exist_ok=True)
    release = args.release.resolve()
    models = args.models.resolve() if args.models else None
    for mode in (("cpu", "cuda") if args.device == "both" else (args.device,)):
        with tempfile.TemporaryDirectory(dir=build) as directory:
            work = Path(directory)
            prepare(mode, work, release, workspace=args.workspace)
            if args.without_faces:
                source = models or (ROOT / "data/models" if args.workspace else release / "models")
                models_for_test = work / "models"
                shutil.copytree(source / "open_clip", models_for_test / "open_clip")
            else:
                models_for_test = models
            for restart in (False, True):
                verify(mode, work, release, models=models_for_test, restart=restart,
                       workspace=args.workspace, face_model=args.face_model, without_faces=args.without_faces)
