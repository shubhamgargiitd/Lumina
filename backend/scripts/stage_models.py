"""Stage the cached default model weights, materializing HF links for Windows installers."""
from pathlib import Path
from shutil import copy2
import sys

backend = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend.parent))
from lumina_grouping.weights import DINO, SIGLIP

source = backend.parent / "data" / "models"
target = backend / "build" / "models"
face_dir = Path("insightface/models/buffalo_s")
clip_repo = Path("open_clip/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K")
ref = clip_repo / "refs" / "main"
revision = (source / ref).read_text().strip()
if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
    raise ValueError("Invalid cached OpenCLIP revision")

files = [face_dir / name for name in (
    "1k3d68.onnx", "2d106det.onnx", "det_500m.onnx", "genderage.onnx", "w600k_mbf.onnx"
)]
files.extend([ref, clip_repo / "snapshots" / revision / "open_clip_model.safetensors"])
sources = {relative: source / relative for relative in files}
grouping = Path("grouping/weights")
for model in (DINO, SIGLIP):
    sources[grouping / model.filename] = backend.parent / "data" / grouping / model.filename
for path in sources.values():
    if not path.is_file():
        raise FileNotFoundError(path)
for relative, path in sources.items():
    destination = target / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    copy2(path, destination, follow_symlinks=True)
for model in (DINO, SIGLIP):
    model.verify(target / grouping / model.filename)
print(f"Staged {len(sources)} files ({sum((target / f).stat().st_size for f in sources):,} bytes). "
      "Verified DINOv2 and SigLIP checksums.")
