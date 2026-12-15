"""Stage the cached default model weights, materializing HF links for Windows installers."""
from pathlib import Path
from shutil import copy2

backend = Path(__file__).resolve().parents[1]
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
for relative in files:
    if not (source / relative).is_file():
        raise FileNotFoundError(source / relative)
for relative in files:
    destination = target / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    copy2(source / relative, destination, follow_symlinks=True)
print(f"Staged {len(files)} files ({sum((target / f).stat().st_size for f in files):,} bytes)")
