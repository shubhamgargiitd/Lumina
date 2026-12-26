"""Run with the project venv from the repository root (python -m scripts.verify_gpu)."""
import gc
import os
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from backend.config import FacesConfig, ScenesConfig
from backend.pipelines.faces import _load_face_analyzer
from backend.pipelines.scenes import _encode_tensor_batch, _load_clip_model, _preprocess_batch_tensors
from concurrent.futures import ThreadPoolExecutor


def main():
    packages = {d.metadata["Name"].lower(): d.version for d in distributions()}
    print({k: packages.get(k) for k in ("torch", "onnxruntime-gpu", "onnxruntime", "insightface")})
    print("torch.cuda.is_available() =", torch.cuda.is_available())
    assert "onnxruntime" not in packages and "onnxruntime-gpu" in packages
    print("device =", torch.cuda.get_device_name(0))
    models = Path(os.environ.get("GALLERY_MODELS_DIR", Path(__file__).resolve().parents[1] / "data" / "models"))
    faces, _ = _load_face_analyzer(FacesConfig(), models, True)
    providers = {k: m.session.get_providers() for k, m in faces.models.items()}
    print("InsightFace session.get_providers() =", providers)
    assert len(providers) == 5 and all(p[0] == "CUDAExecutionProvider" for p in providers.values())
    import insightface
    with Image.open(Path(insightface.__file__).parent / "data/images/t1.jpg") as im:
        count = len(faces.get(np.asarray(im.convert("RGB"))[:, :, ::-1].copy()))
    print("faces in bundled test image =", count)
    assert count
    del faces
    gc.collect()

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model, preprocess, _ = _load_clip_model(ScenesConfig(), models, device)
    with TemporaryDirectory() as directory, ThreadPoolExecutor(4) as pool:
        root = Path(directory)
        sample = root / "sample.webp"
        Image.new("RGB", (300, 225), (50, 70, 80)).save(sample)
        photos = [{"id": i, "file_path": str(sample)} for i in range(48)]
        def prepare():
            return _preprocess_batch_tensors(photos, root, preprocess, executor=pool, pin_memory=True)
        start = perf_counter()
        ids, batch = prepare()
        prep = perf_counter() - start
        with ThreadPoolExecutor(1) as producer:
            next_batch = producer.submit(prepare)
            start = perf_counter()
            result = _encode_tensor_batch(model, ids, batch, device)
            elapsed = perf_counter() - start
            ready = next_batch.done()
            ids, batch = next_batch.result()
            assert len(_encode_tensor_batch(model, ids, batch, device)) == len(result) == 48
        mib = torch.cuda.max_memory_reserved() / 2**20
        print(f"OpenCLIP: 2 x 48, CUDA FP16, peak PyTorch reserved {mib:.0f} MiB; "
              f"CPU decode/preprocess {prep:.3f}s, encode {elapsed:.3f}s, next batch ready={ready}")
        assert mib < 4096


if __name__ == "__main__":
    main()
