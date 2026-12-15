"""Local FP32 image towers, rotation-aware pHash and exhaustive top-K retrieval."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .catalog import Photo, read_rgb
from .weights import DINO, SIGLIP, Checkpoint


@dataclass(frozen=True)
class Features:
    dino: np.ndarray
    siglip: np.ndarray
    phashes: tuple[int, ...]


def phashes(rgb: Image.Image) -> tuple[int, ...]:
    pixels = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS), np.float32)
    hashes = []
    for turn in range(4):
        coeff = cv.dct(np.rot90(pixels, turn).copy())[:8, :8].ravel()[1:]
        hashes.append(int.from_bytes(np.packbits(coeff > np.median(coeff)), "big"))
    return tuple(hashes)


def _load(checkpoint: Checkpoint, directory: Path, device: str):
    import timm
    import torch
    from safetensors.torch import load_file

    path = directory / checkpoint.filename
    # Do not ask timm for pretrained weights or execute code from the model repository.
    with torch.device("meta"):
        model = timm.create_model(checkpoint.model, pretrained=False, num_classes=0)
    state = load_file(str(path), device="cpu")
    model.load_state_dict(state, strict=True, assign=True)
    return model.float().eval().to(device)


def _vector(model, image: Image.Image, device: str) -> np.ndarray:
    import torch
    from torchvision.transforms.functional import normalize, pil_to_tensor

    cfg = model.pretrained_cfg
    size = cfg["input_size"][-1]
    # Keep the full composition, including borders that may be missing from crops.
    resized = image.resize((size, size), Image.Resampling.BICUBIC)
    pixels = pil_to_tensor(resized).float().div_(255)
    tensor = normalize(pixels, cfg["mean"], cfg["std"]).unsqueeze(0)
    if model.global_pool == "token":
        # Balance the global subject token with dense scene structure. A small
        # moving subject can change the CLS vector even in an otherwise fixed view.
        tokens = model.forward_features(tensor.to(device))[0]
        patches = tokens[model.num_prefix_tokens :]
        vector = torch.cat(
            [torch.nn.functional.normalize(v, dim=0) for v in (tokens[0], patches.mean(0))]
        )
    else:
        vector = model(tensor.to(device)).squeeze(0)
    vector = vector.cpu().numpy().astype(np.float64)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid image embedding")
    return vector / norm


def extract(
    photos: list[Photo],
    root: Path,
    weights: Path,
    device: str,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, Features]:
    """One entry per distinct decodable SHA, bounded GPU memory, no autocasting."""
    if not photos:
        return {}
    for checkpoint in (DINO, SIGLIP):
        checkpoint.verify(weights / checkpoint.filename)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    old_threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.get_float32_matmul_precision()
    result = {}
    try:
        torch.set_num_threads(min(old_threads, 6))
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        with (
            torch.inference_mode(),
            torch.autocast(device, enabled=False),
            sdpa_kernel(SDPBackend.MATH),
            torch.backends.cudnn.flags(allow_tf32=False),
        ):
            dino = _load(DINO, weights, device)
            siglip = _load(SIGLIP, weights, device)
            for number, photo in enumerate(photos, 1):
                rgb = read_rgb(root / photo.path)
                result[photo.sha256] = Features(
                    _vector(dino, rgb, device), _vector(siglip, rgb, device), phashes(rgb)
                )
                if number % 50 == 0:
                    progress(f"Encoded {number}/{len(photos)}")
            del dino, siglip
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_float32_matmul_precision(precision)
    return result


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def hamming(a: Features, b: Features) -> int:
    return min((a.phashes[0] ^ h).bit_count() for h in b.phashes)


def candidates(features: dict[str, Features], k: int, radius: int) -> Iterator[tuple[str, str]]:
    """Union of directed DINO neighbours and pHash hits. No dense NxN matrix."""
    keys = sorted(features)
    if len(keys) < 2:
        return
    matrix = np.stack([features[key].dino for key in keys])
    hashes = np.array([features[key].phashes for key in keys], dtype=np.uint64)
    for i, key in enumerate(keys):
        scores = np.einsum("ij,j->i", matrix, matrix[i])
        scores[i] = -np.inf
        top = np.argsort(-scores, kind="stable")[: min(k, len(keys) - 1)]
        close = np.bitwise_count(hashes ^ hashes[i, 0]).min(axis=1) <= radius
        for j in np.union1d(top, np.flatnonzero(close)):
            if i != j:
                yield (key, keys[j]) if i < j else (keys[j], key)
