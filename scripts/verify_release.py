"""Exercise the packaged Windows backend on CPU and CUDA with disposable data."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "src-tauri/target/release"


def prepare(device, work, release):
    images = work / "images"
    images.mkdir()
    shutil.copy(release / "_internal/insightface/data/images/t1.jpg", images)
    config = (release / "_internal/config.yaml").read_text(encoding="utf-8")
    config, count = re.subn(r"prefer_gpu: (true|false)", "prefer_gpu: " + str(device == "cuda").lower(), config)
    assert count == 1
    (work / "config.yaml").write_text(config, encoding="utf-8")


def verify(device, work, release, *, restart=False):
    images = work / "images"
    env = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
               GALLERY_DATA_DIR=str(work), GALLERY_MODELS_DIR=str(release / "models"))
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
        proc = subprocess.Popen(
            [release / "gallery-backend.exe", "--host", "127.0.0.1", "--port", "0",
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
            health = json.loads(request("/health"))
            provider = device.upper() + "ExecutionProvider"
            assert health["db_ready"] and health["hardware"]["onnx_provider"] == provider, health
            if restart:
                saved = json.loads((work / "expected.json").read_text())
                assert json.loads(request("/api/settings"))["scenes"]["batch_size_gpu"] == saved["batch"]
                rows = json.loads(request("/api/photos"))
                assert rows["total"] == 1 and rows["items"][0]["id"] == saved["id"]
                assert request(saved["thumb"]).startswith(b"RIFF")
                assert (images / "t1.jpg").read_bytes() == (release / "_internal/insightface/data/images/t1.jpg").read_bytes()
                request("/api/shutdown", {})
                assert proc.wait(30) == 0
                print(device, "PASS restart, settings, photo, thumbnail and original bytes", flush=True)
                return
            if device == "cpu":
                subprocess.run(
                    ["node", "--experimental-strip-types", "frontend/tests/api-contract.mjs", "--packaged"],
                    cwd=ROOT, input=request("/openapi.json"), check=True, timeout=60,
                )
            request("/api/folders", {"path": str(images), "trigger_scan": True})
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                time.sleep(1)
                if not json.loads(request("/health"))["active_job"] and "Scene CLIP stage finished" in output():
                    break
            else:
                raise RuntimeError("Indexing did not finish")
            faces = next(line for line in output().splitlines() if "Face detection stage finished" in line)
            assert faces.count(provider) == 5 and re.search(r"faces=[1-9]", faces), faces
            assert "device=" + device in next(line for line in output().splitlines() if "Scene CLIP stage finished" in line)
            result = json.loads(request("/api/search?q=person"))
            item, = result["items"]
            assert item["file_name"] == "t1.jpg" and math.isfinite(item["score"])
            assert request(item["thumbnail_url"]).startswith(b"RIFF")
            current = json.loads(request("/api/settings"))["scenes"]["batch_size_gpu"]
            batch = 12 if current != 12 else 16
            request("/api/settings", {"scenes": {"batch_size_gpu": batch}}, "PATCH")
            (work / "expected.json").write_text(json.dumps({
                "id": item["id"], "thumb": item["thumbnail_url"], "batch": batch,
            }))
            request("/api/shutdown", {})
            assert proc.wait(30) == 0
            print(device, "PASS", health["device_name"], item["score"], faces, flush=True)
        except Exception:
            print(output()[-3500:])
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    args = parser.parse_args()
    build = ROOT / "backend/build"
    build.mkdir(exist_ok=True)
    release = args.release.resolve()
    for mode in (("cpu", "cuda") if args.device == "both" else (args.device,)):
        with tempfile.TemporaryDirectory(dir=build) as directory:
            work = Path(directory)
            prepare(mode, work, release)
            verify(mode, work, release)
            verify(mode, work, release, restart=True)
