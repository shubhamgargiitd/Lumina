"""Provision the desktop models explicitly. The app never imports this module."""
import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from lumina_grouping.weights import DINO, SIGLIP

CLIP = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"
CLIP_HASH = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"
FACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
FACE_HASH = "d85a87f503f691807cd8bb97128bdf7a0660326cd9cd02657127fa978bab8b5e"


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}. Move the damaged file aside and retry.")


def fetch(url: str, path: Path, expected: str) -> None:
    if path.exists():
        verify(path, expected)
        print(f"Verified {path.name}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}", flush=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                for i, chunk in enumerate(response.iter_content(1024 * 1024), 1):
                    stream.write(chunk)
                    if i % 100 == 0:
                        print(f"  {stream.tell() // 2**20} MiB", flush=True)
            stream.close()
            verify(temporary, expected)
            temporary.rename(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
    print(f"Verified {path.name}", flush=True)


def setup_faces(models: Path, bundled: Path | None = None) -> None:
    if bundled is not None:
        verify(bundled, FACE_HASH)
        print("Installing the included InsightFace model for non-commercial research.", flush=True)
    from backend.pipelines.face_adapter import import_local_face_model, inspect_face_model_dir

    pack = models / "insightface/models/buffalo_s"
    if pack.exists():
        if not inspect_face_model_dir(pack, model_name="buffalo_s").usable:
            raise ValueError(f"Invalid face model. Move {pack} aside and retry.")
    else:
        archive = bundled or pack.with_suffix(".zip")
        if bundled is None:
            fetch(FACE_URL, archive, FACE_HASH)
        import_local_face_model(archive, models, model_name="buffalo_s", overwrite=True)
    print("Verified People model", flush=True)


def setup(data: Path, include_faces: bool) -> None:
    models = data / "models"
    bundle = data.parent / "bundled" / "buffalo_s.zip"
    if bundle.is_file() or include_faces:
        setup_faces(models, bundle if bundle.is_file() else None)
    # Use the same snapshot layout as OpenCLIP and the existing installer.
    repo = models / "open_clip" / ("models--" + CLIP.replace("/", "--"))
    ref = repo / "refs/main"
    if ref.exists() and ref.read_text().strip() != REVISION:
        raise ValueError(f"Different OpenCLIP revision in {repo}. Move this cache aside before setup.")
    name = "open_clip_model.safetensors"
    fetch(f"https://huggingface.co/{CLIP}/resolve/{REVISION}/{name}",
          repo / "snapshots" / REVISION / name, CLIP_HASH)
    if not ref.exists():
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(REVISION, encoding="ascii")
    for model in (DINO, SIGLIP):
        fetch(f"https://huggingface.co/timm/{model.model}/resolve/{model.revision}/model.safetensors",
              data / "grouping/weights" / model.filename, model.sha256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-faces", action="store_true",
                        help="Only for uses permitted by the InsightFace pretrained model terms")
    setup(Path(__file__).resolve().parents[1] / "data", parser.parse_args().include_faces)
