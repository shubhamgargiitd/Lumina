"""Local FP32 image towers, rotation-aware pHash and exhaustive top-K retrieval."""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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


def _preprocess_tensor(model, image: Image.Image):
    from torchvision.transforms.functional import normalize, pil_to_tensor

    cfg = model.pretrained_cfg
    size = cfg["input_size"][-1]
    # Keep the full composition, including borders that may be missing from crops.
    resized = image.resize((size, size), Image.Resampling.BICUBIC)
    pixels = pil_to_tensor(resized).float().div_(255)
    return normalize(pixels, cfg["mean"], cfg["std"])


def _normalize_batch_vectors(raw: np.ndarray) -> np.ndarray:
    vectors = np.asarray(raw, dtype=np.float64)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        raise ValueError("Invalid image embedding")
    return vectors / norms


def _embed_batch(model, batch_tensor, device: str) -> np.ndarray:
    import torch

    moved = batch_tensor.to(device, non_blocking=(device == "cuda"))
    if model.global_pool == "token":
        # Balance the global subject token with dense scene structure. A small
        # moving subject can change the CLS vector even in an otherwise fixed view.
        tokens = model.forward_features(moved)
        cls_tokens = torch.nn.functional.normalize(tokens[:, 0], dim=1)
        patch_mean = torch.nn.functional.normalize(
            tokens[:, model.num_prefix_tokens :].mean(dim=1), dim=1
        )
        vectors = torch.cat([cls_tokens, patch_mean], dim=1)
    else:
        vectors = model(moved)
        if vectors.ndim == 1:
            vectors = vectors.unsqueeze(0)
    return _normalize_batch_vectors(vectors.detach().cpu().numpy())


def _vector(model, image: Image.Image, device: str) -> np.ndarray:
    tensor = _preprocess_tensor(model, image).unsqueeze(0)
    return _embed_batch(model, tensor, device)[0]


def _prepare_photo_item(photo: Photo, root: Path, dino_cfg: dict, siglip_cfg: dict):
    from torchvision.transforms.functional import normalize, pil_to_tensor

    rgb = read_rgb(root / photo.path)
    hashes = phashes(rgb)
    dino_size = dino_cfg["input_size"][-1]
    siglip_size = siglip_cfg["input_size"][-1]
    dino_img = rgb.resize((dino_size, dino_size), Image.Resampling.BICUBIC)
    siglip_img = rgb.resize((siglip_size, siglip_size), Image.Resampling.BICUBIC)
    dino_t = normalize(pil_to_tensor(dino_img).float().div_(255), dino_cfg["mean"], dino_cfg["std"])
    siglip_t = normalize(
        pil_to_tensor(siglip_img).float().div_(255), siglip_cfg["mean"], siglip_cfg["std"]
    )
    return photo.sha256, dino_t, siglip_t, hashes


def _extract_batched(
    photos: list[Photo],
    root: Path,
    dino,
    siglip,
    device: str,
    batch_size: int,
    progress: Callable[[str], None],
) -> dict[str, Features]:
    import torch

    result: dict[str, Features] = {}
    dino_cfg = dino.pretrained_cfg
    siglip_cfg = siglip.pretrained_cfg
    prefetch_queue: queue.Queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()
    sentinel = object()
    cur_batch = max(1, int(batch_size))
    producer_batch = cur_batch
    pin_memory = device == "cuda"

    def _put_with_stop(item) -> bool:
        while not stop_event.is_set():
            try:
                prefetch_queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=4) as executor:
                for start in range(0, len(photos), producer_batch):
                    if stop_event.is_set():
                        break
                    chunk = photos[start : start + producer_batch]
                    prepared = list(
                        executor.map(
                            lambda p: _prepare_photo_item(p, root, dino_cfg, siglip_cfg), chunk
                        )
                    )
                    shas = [item[0] for item in prepared]
                    dino_batch = torch.stack([item[1] for item in prepared], dim=0)
                    siglip_batch = torch.stack([item[2] for item in prepared], dim=0)
                    hash_list = [item[3] for item in prepared]
                    if pin_memory:
                        dino_batch = dino_batch.pin_memory()
                        siglip_batch = siglip_batch.pin_memory()
                    if not _put_with_stop(("batch", shas, dino_batch, siglip_batch, hash_list)):
                        break
        except Exception as exc:
            _put_with_stop(("error", exc))
        finally:
            _put_with_stop(sentinel)

    producer = threading.Thread(target=_producer, daemon=True)
    producer.start()
    done = 0
    last_reported = 0
    try:
        while True:
            item = prefetch_queue.get()
            if item is sentinel:
                break
            if item[0] == "error":
                raise item[1]
            _, shas, dino_batch, siglip_batch, hash_list = item
            sub_start = 0
            total_in_chunk = len(shas)
            while sub_start < total_in_chunk:
                sub_end = min(total_in_chunk, sub_start + cur_batch)
                try:
                    dino_vecs = _embed_batch(dino, dino_batch[sub_start:sub_end], device)
                    siglip_vecs = _embed_batch(siglip, siglip_batch[sub_start:sub_end], device)
                except torch.cuda.OutOfMemoryError:
                    if device != "cuda" or cur_batch <= 1:
                        raise
                    torch.cuda.empty_cache()
                    cur_batch = max(1, cur_batch // 2)
                    continue
                for offset, sha in enumerate(shas[sub_start:sub_end]):
                    result[sha] = Features(
                        dino_vecs[offset], siglip_vecs[offset], hash_list[sub_start + offset]
                    )
                done += sub_end - sub_start
                sub_start = sub_end
                if done - last_reported >= 50:
                    last_reported = done
                    progress(f"Encoded {done}/{len(photos)}")
    finally:
        stop_event.set()
        while not prefetch_queue.empty():
            try:
                prefetch_queue.get_nowait()
            except queue.Empty:
                break
        producer.join(timeout=5.0)
    return result


def extract(
    photos: list[Photo],
    root: Path,
    weights: Path,
    device: str,
    progress: Callable[[str], None] = lambda _: None,
    *,
    deterministic: bool = True,
    batch_size: int | None = None,
) -> dict[str, Features]:
    """One entry per distinct decodable SHA, bounded GPU memory, no autocasting.

    Set ``deterministic=False`` for batched gallery indexing with CPU prefetch threads.
    """
    if not photos:
        return {}
    for checkpoint in (DINO, SIGLIP):
        checkpoint.verify(weights / checkpoint.filename)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.get_float32_matmul_precision()
    effective_batch = (
        1 if deterministic else max(1, int(batch_size or (16 if device == "cuda" else 8)))
    )
    result = {}
    try:
        torch.set_num_threads(min(old_threads, 6))
        if deterministic:
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
            attn_ctx = sdpa_kernel(SDPBackend.MATH)
            cudnn_ctx = torch.backends.cudnn.flags(allow_tf32=False)
        else:
            torch.use_deterministic_algorithms(False)
            torch.set_float32_matmul_precision("high")
            attn_ctx = nullcontext()
            cudnn_ctx = torch.backends.cudnn.flags(allow_tf32=True)
        with (
            torch.inference_mode(),
            torch.autocast(device, enabled=False),
            attn_ctx,
            cudnn_ctx,
        ):
            dino = _load(DINO, weights, device)
            siglip = _load(SIGLIP, weights, device)
            if deterministic or effective_batch <= 1:
                for number, photo in enumerate(photos, 1):
                    rgb = read_rgb(root / photo.path)
                    result[photo.sha256] = Features(
                        _vector(dino, rgb, device), _vector(siglip, rgb, device), phashes(rgb)
                    )
                    if number % 50 == 0:
                        progress(f"Encoded {number}/{len(photos)}")
            else:
                result = _extract_batched(
                    photos, root, dino, siglip, device, effective_batch, progress
                )
            del dino, siglip
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=warn_only)
        torch.set_float32_matmul_precision(precision)
    return result


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def hamming(a: Features, b: Features) -> int:
    return min((a.phashes[0] ^ h).bit_count() for h in b.phashes)


def candidates(features: dict[str, Features], k: int, radius: int) -> Iterator[tuple[str, str]]:
    """Union of directed DINO neighbours and pHash hits via blocked GEMM + argpartition."""
    keys = sorted(features)
    n = len(keys)
    if n < 2:
        return
    matrix = np.stack([features[key].dino for key in keys])
    hashes = np.array([features[key].phashes for key in keys], dtype=np.uint64)
    k_eff = min(max(0, int(k)), n - 1)
    block_size = 256
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        scores_block = matrix[start:end] @ matrix.T
        row_offsets = np.arange(end - start)
        scores_block[row_offsets, start + row_offsets] = -np.inf
        if k_eff > 0:
            part = np.argpartition(-scores_block, kth=k_eff - 1, axis=1)[:, :k_eff]
        else:
            part = None
        for local_i in range(end - start):
            i = start + local_i
            key = keys[i]
            if part is not None:
                row_scores = scores_block[local_i]
                cand_top = part[local_i]
                if k_eff < n - 1:
                    kth_score = row_scores[cand_top[np.argmin(row_scores[cand_top])]]
                    tied_or_better = np.flatnonzero(row_scores >= kth_score)
                    if len(tied_or_better) > k_eff:
                        order = np.argsort(-row_scores[tied_or_better], kind="stable")[:k_eff]
                        top = tied_or_better[order]
                    else:
                        top = cand_top
                else:
                    top = cand_top
            else:
                top = np.empty(0, dtype=np.intp)
            close = np.bitwise_count(hashes ^ hashes[i, 0]).min(axis=1) <= radius
            for j in np.union1d(top, np.flatnonzero(close)):
                if i != j:
                    yield (key, keys[j]) if i < j else (keys[j], key)
