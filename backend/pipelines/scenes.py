from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import inspect
import json
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.config import HardwareConfig, ScenesConfig
from backend.db import Database, blob_to_vector, vector_to_blob
from backend.services.cache_store import PersistentCacheStore

logger = logging.getLogger(__name__)

HDBSCAN_PCA_THRESHOLD = 5000
HDBSCAN_PCA_COMPONENTS = 48
HDBSCAN_PCA_RANDOM_STATE = 0
_CLIP_SETTINGS_VERSION = "clip_v1"


def _scene_settings_signature(
    cfg: ScenesConfig,
    active_cats: List[Tuple[str, List[str]]],
    *,
    pca_threshold: int = HDBSCAN_PCA_THRESHOLD,
    pca_components: int = HDBSCAN_PCA_COMPONENTS,
) -> str:
    payload = {
        "clip_settings_version": _CLIP_SETTINGS_VERSION,
        "model_name": cfg.model_name,
        "pretrained": cfg.pretrained,
        "zero_shot_threshold": float(cfg.zero_shot_threshold),
        "zero_shot_top_k": int(cfg.zero_shot_top_k),
        "hdbscan_min_cluster_size": int(cfg.hdbscan_min_cluster_size),
        "hdbscan_min_samples": int(cfg.hdbscan_min_samples),
        "pca_threshold": int(pca_threshold),
        "pca_components": int(pca_components),
        "categories": active_cats,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _compute_scene_signature(db: Database, settings_sig: str) -> Tuple[int, Optional[str]]:
    get_emb_sig = getattr(db, "get_clip_embedding_signature", None)
    if not callable(get_emb_sig):
        return 0, None
    emb_count, emb_digest = get_emb_sig()
    combined = hashlib.sha256(
        f"{settings_sig}|{emb_count}|{emb_digest}".encode("utf-8")
    ).hexdigest()
    return int(emb_count), combined


def _reduce_for_hdbscan(
    image_matrix: np.ndarray,
    *,
    pca_threshold: int = HDBSCAN_PCA_THRESHOLD,
    pca_components: int = HDBSCAN_PCA_COMPONENTS,
) -> Tuple[np.ndarray, bool]:
    """Project high-dimensional CLIP embeddings with randomized PCA for large libraries."""
    n_samples, n_features = image_matrix.shape
    target_dim = int(pca_components)
    if (
        n_samples <= int(pca_threshold)
        or target_dim <= 0
        or n_features <= target_dim
        or n_samples < target_dim
    ):
        return image_matrix, False

    if not np.any(np.std(image_matrix, axis=0) > 0.0):
        return image_matrix, False

    from sklearn.decomposition import PCA

    reduced = PCA(
        n_components=target_dim,
        svd_solver="randomized",
        random_state=HDBSCAN_PCA_RANDOM_STATE,
    ).fit_transform(image_matrix)
    return np.ascontiguousarray(reduced, dtype=np.float32), True


def _select_torch_device(prefer_gpu: bool) -> torch.device:
    import torch
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_clip_model(cfg: ScenesConfig, models_dir: Path, device: torch.device):
    clip_cache = models_dir / "open_clip"
    clip_cache.mkdir(parents=True, exist_ok=True)

    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg.model_name,
        pretrained=cfg.pretrained,
        cache_dir=str(clip_cache),
    )
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(cfg.model_name)
    return model, preprocess, tokenizer


def _load_pil_for_clip(photo: Dict[str, Any], thumbs_dir: Path) -> Optional[Image.Image]:
    thumb_rel = photo.get("thumbnail_path")
    candidates: List[Path] = []
    if thumb_rel:
        candidates.append(thumbs_dir / thumb_rel)
    candidates.append(Path(photo["file_path"]))

    for path in candidates:
        if not path.exists():
            continue
        try:
            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.load()
                return img
        except Exception as exc:
            logger.debug("Failed reading %s for CLIP: %s", path, exc)
    return None


def _encode_category_prompts(
    model: Any,
    tokenizer: Any,
    cfg: ScenesConfig,
    device: torch.device,
) -> Tuple[List[str], Optional[np.ndarray]]:
    if not cfg.categories:
        return [], None

    names: List[str] = []
    category_vectors: List[np.ndarray] = []
    import torch

    with torch.inference_mode():
        for cat in cfg.categories:
            if not cat.prompts:
                continue
            tokens = tokenizer(cat.prompts).to(device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    text_feats = model.encode_text(tokens)
            else:
                text_feats = model.encode_text(tokens)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            mean_feat = text_feats.mean(dim=0)
            mean_feat = mean_feat / mean_feat.norm()
            names.append(cat.name)
            category_vectors.append(mean_feat.detach().cpu().numpy().astype(np.float32))

    if not category_vectors:
        return [], None
    return names, np.vstack(category_vectors)


def _preprocess_one_photo(
    photo: Dict[str, Any],
    thumbs_dir: Path,
    preprocess: Any,
) -> Optional[Tuple[int, torch.Tensor]]:
    img = _load_pil_for_clip(photo, thumbs_dir)
    if img is None:
        return None
    return int(photo["id"]), preprocess(img)


def _preprocess_batch_tensors(
    batch_photos: List[Dict[str, Any]],
    thumbs_dir: Path,
    preprocess: Any,
    executor: Optional[ThreadPoolExecutor] = None,
    pin_memory: bool = False,
) -> Tuple[List[int], Optional[torch.Tensor]]:
    """Decode and preprocess a batch of photos on CPU into a stacked tensor."""
    if executor is not None and len(batch_photos) > 1:
        results = list(
            executor.map(
                lambda p: _preprocess_one_photo(p, thumbs_dir, preprocess),
                batch_photos,
            )
        )
    else:
        results = [_preprocess_one_photo(p, thumbs_dir, preprocess) for p in batch_photos]

    tensors: List[torch.Tensor] = []
    photo_ids: List[int] = []
    for item in results:
        if item is not None:
            pid, tensor = item
            photo_ids.append(pid)
            tensors.append(tensor)

    if not tensors:
        return [], None

    import torch
    batch_tensor = torch.stack(tensors)
    if pin_memory:
        try:
            batch_tensor = batch_tensor.pin_memory()
        except Exception:
            pass
    return photo_ids, batch_tensor


def _encode_tensor_batch(
    model: Any,
    photo_ids: List[int],
    cpu_tensor: torch.Tensor,
    device: torch.device,
) -> List[Tuple[int, bytes]]:
    """Run CLIP image encoding on a pre-stacked CPU tensor."""
    import torch
    batch_tensor = cpu_tensor.to(device, non_blocking=(device.type == "cuda"))
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                feats = model.encode_image(batch_tensor)
        else:
            feats = model.encode_image(batch_tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        arr = feats.detach().cpu().numpy().astype(np.float32)

    return [(pid, vector_to_blob(arr[i])) for i, pid in enumerate(photo_ids)]


def run_scene_pipeline(
    db: Database,
    data_dir: Path,
    models_dir: Path,
    cfg: ScenesConfig,
    hardware_cfg: HardwareConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    *,
    cache_store: Optional[PersistentCacheStore] = None,
) -> Dict[str, int]:
    """Encodes pending photos in memory-safe batches using open_clip, assigns zero-shot categories, and discovers HDBSCAN themes."""
    import torch
    from sklearn.cluster import HDBSCAN
    thumbs_dir = data_dir / "thumbnails"
    pending = db.get_pending_clip_photos()

    device = _select_torch_device(hardware_cfg.prefer_gpu)
    batch_size = cfg.batch_size_gpu if device.type == "cuda" else cfg.batch_size_cpu
    batch_size = max(1, int(batch_size))

    cat_names: List[str] = []
    cat_matrix: Optional[np.ndarray] = None
    clip_model_calls = 0
    clip_cache_hits = 0
    clip_settings_hash = _CLIP_SETTINGS_VERSION

    active_cats = [(cat.name, list(cat.prompts)) for cat in (cfg.categories or []) if cat.prompts]
    prompts_cache_key: Optional[str] = None
    if active_cats:
        prompts_hash = hashlib.sha256(json.dumps(active_cats).encode("utf-8")).hexdigest()
        prompts_cache_key = f"prompts:{prompts_hash}"

    settings_sig = _scene_settings_signature(cfg, active_cats)
    get_snapshot = getattr(db, "get_scene_snapshot", None)

    def _matching_snapshot(scene_sig: Optional[str]) -> Optional[Dict[str, Any]]:
        if scene_sig is None or not callable(get_snapshot):
            return None
        snap = get_snapshot()
        if snap is not None and snap.get("signature") == scene_sig:
            return snap
        return None

    # Fast-path: skip cache open, prompt encoding, and HDBSCAN when nothing changed.
    if not pending:
        _, pre_scene_sig = _compute_scene_signature(db, settings_sig)
        snap = _matching_snapshot(pre_scene_sig)
        if snap is not None:
            logger.info(
                "Scene stage skipped recomputation: snapshot hit (themes=%d categorized=%d)",
                int(snap["themes_count"]),
                int(snap["categorized"]),
            )
            return {
                "encoded_photos": 0,
                "themes": int(snap["themes_count"]),
                "categorized": int(snap["categorized"]),
                "clip_model_calls": 0,
                "clip_cache_hits": 0,
                "themes_recomputed": 0,
                "pca_applied": 0,
            }

    owns_cache = cache_store is None
    cache = cache_store if cache_store is not None else PersistentCacheStore(data_dir)
    try:
        with cache.batch(flush_every=64):
            if prompts_cache_key is not None:
                cached_prompts_blob = cache.get_clip_embedding(
                    prompts_cache_key,
                    cfg.model_name,
                    cfg.pretrained,
                    "clip_prompts_v1",
                )
                if cached_prompts_blob is not None:
                    try:
                        arr = np.frombuffer(cached_prompts_blob, dtype=np.float32)
                        if arr.size % len(active_cats) == 0 and arr.size > 0:
                            mat = arr.reshape(len(active_cats), -1).copy()
                            if np.all(np.isfinite(mat)):
                                cat_names = [c[0] for c in active_cats]
                                cat_matrix = mat
                    except (ValueError, TypeError):
                        cat_matrix = None

            miss_primary: List[Dict[str, Any]] = []
            miss_dup_ids_by_sha: Dict[str, List[int]] = {}
            seen_miss_sha: set[str] = set()
            cached_db_embeddings: List[Tuple[int, bytes]] = []

            for photo in pending:
                sha = str(photo.get("sha256") or "")
                pid = int(photo["id"])
                cached_blob = (
                    cache.get_clip_embedding(sha, cfg.model_name, cfg.pretrained, clip_settings_hash)
                    if sha
                    else None
                )
                if cached_blob is not None:
                    clip_cache_hits += 1
                    cached_db_embeddings.append((pid, cached_blob))
                elif sha and sha in seen_miss_sha:
                    miss_dup_ids_by_sha.setdefault(sha, []).append(pid)
                else:
                    if sha:
                        seen_miss_sha.add(sha)
                    miss_primary.append(photo)

            if cached_db_embeddings:
                db.save_clip_embeddings(cached_db_embeddings)

            need_categories = bool(active_cats and cat_matrix is None)
            if miss_primary or need_categories:
                model, preprocess, tokenizer = _load_clip_model(cfg, models_dir, device)
                try:
                    if need_categories:
                        cat_names, cat_matrix = _encode_category_prompts(model, tokenizer, cfg, device)
                        if cat_matrix is not None and prompts_cache_key is not None:
                            try:
                                cache.put_clip_embedding(
                                    prompts_cache_key,
                                    cfg.model_name,
                                    cfg.pretrained,
                                    "clip_prompts_v1",
                                    np.asarray(cat_matrix, dtype=np.float32).reshape(-1).tobytes(),
                                )
                            except Exception as exc:
                                logger.warning("Could not write CLIP category cache: %s", exc)

                    total_pending = len(miss_primary)
                    processed = 0
                    stage_start = time.perf_counter()
                    pending_db_embeddings: List[Tuple[int, bytes]] = []
                    batches_since_flush = 0
                    pin_memory = device.type == "cuda"
                    miss_sha_by_pid = {
                        int(p["id"]): str(p.get("sha256") or "") for p in miss_primary
                    }

                    def _flush_embeddings() -> None:
                        nonlocal batches_since_flush
                        if pending_db_embeddings:
                            db.save_clip_embeddings(pending_db_embeddings)
                            pending_db_embeddings.clear()
                        batches_since_flush = 0

                    if total_pending > 0:
                        prefetch_queue: queue.Queue[Any] = queue.Queue(maxsize=2)
                        stop_event = threading.Event()
                        sentinel = object()
                        producer_batch_size = batch_size

                        def _put_with_stop(item: Any) -> bool:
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
                                    for start_idx in range(0, total_pending, producer_batch_size):
                                        if stop_event.is_set():
                                            break
                                        chunk = miss_primary[start_idx : start_idx + producer_batch_size]
                                        photo_ids_chunk, cpu_tensor = _preprocess_batch_tensors(
                                            chunk,
                                            thumbs_dir,
                                            preprocess,
                                            executor=executor,
                                            pin_memory=pin_memory,
                                        )
                                        if not _put_with_stop(("batch", len(chunk), photo_ids_chunk, cpu_tensor)):
                                            break
                            except Exception as exc:
                                _put_with_stop(("error", exc))
                            finally:
                                _put_with_stop(sentinel)

                        producer_thread = threading.Thread(target=_producer, daemon=True)
                        producer_thread.start()

                        try:
                            while True:
                                item = prefetch_queue.get()
                                if item is sentinel:
                                    break
                                if item[0] == "error":
                                    raise item[1]

                                _, chunk_len, photo_ids_chunk, cpu_tensor = item
                                if cpu_tensor is not None and photo_ids_chunk:
                                    sub_idx = 0
                                    total_valid = len(photo_ids_chunk)
                                    while sub_idx < total_valid:
                                        end_idx = min(total_valid, sub_idx + batch_size)
                                        sub_ids = photo_ids_chunk[sub_idx:end_idx]
                                        sub_tensor = cpu_tensor[sub_idx:end_idx]
                                        try:
                                            encoded = _encode_tensor_batch(model, sub_ids, sub_tensor, device)
                                            clip_model_calls += len(encoded)
                                            if encoded:
                                                for enc_pid, enc_blob in encoded:
                                                    pending_db_embeddings.append((enc_pid, enc_blob))
                                                    sha = miss_sha_by_pid.get(enc_pid, "")
                                                    if sha:
                                                        try:
                                                            cache.put_clip_embedding(
                                                                sha,
                                                                cfg.model_name,
                                                                cfg.pretrained,
                                                                clip_settings_hash,
                                                                enc_blob,
                                                            )
                                                        except Exception as exc:
                                                            logger.warning(
                                                                "Could not write CLIP cache entry for %s: %s",
                                                                sha[:12],
                                                                exc,
                                                            )
                                                        for dup_pid in miss_dup_ids_by_sha.pop(sha, []):
                                                            clip_cache_hits += 1
                                                            pending_db_embeddings.append((dup_pid, enc_blob))
                                                batches_since_flush += 1
                                            sub_idx = end_idx
                                            if batches_since_flush >= 4:
                                                _flush_embeddings()
                                        except torch.cuda.OutOfMemoryError:
                                            if device.type != "cuda":
                                                raise
                                            torch.cuda.empty_cache()
                                            _flush_embeddings()
                                            if batch_size > 1:
                                                batch_size = max(1, batch_size // 2)
                                                logger.warning(
                                                    "CUDA OOM during CLIP encoding; reducing batch size to %d.",
                                                    batch_size,
                                                )
                                            else:
                                                logger.warning(
                                                    "CUDA OOM at batch_size=1; falling back to CPU for CLIP."
                                                )
                                                device = torch.device("cpu")
                                                model = model.to(device)
                                                batch_size = max(1, int(cfg.batch_size_cpu))

                                processed += chunk_len
                                if progress_cb:
                                    progress_cb(
                                        clip_cache_hits + processed,
                                        len(pending),
                                        f"Analyzing scenes ({clip_cache_hits + processed}/{len(pending)})",
                                    )
                        finally:
                            stop_event.set()
                            while not prefetch_queue.empty():
                                try:
                                    prefetch_queue.get_nowait()
                                except queue.Empty:
                                    break
                            producer_thread.join(timeout=5.0)
                            _flush_embeddings()

                    elapsed = time.perf_counter() - stage_start
                    throughput = (total_pending / elapsed) if elapsed > 0 else 0.0
                    logger.info(
                        "Scene CLIP stage finished: photos=%d model_calls=%d cache_hits=%d elapsed=%.2fs throughput=%.2f photos/sec device=%s batch_size=%d",
                        total_pending,
                        clip_model_calls,
                        clip_cache_hits,
                        elapsed,
                        throughput,
                        device.type,
                        batch_size,
                    )
                finally:
                    if hardware_cfg.unload_models_between_stages or not miss_primary:
                        del model
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
    finally:
        if owns_cache:
            cache.close()
        else:
            cache.flush()

    emb_count, scene_sig = _compute_scene_signature(db, settings_sig)
    snap = _matching_snapshot(scene_sig)
    if snap is not None:
        logger.info(
            "Scene stage skipped recomputation after pending check: snapshot hit (themes=%d categorized=%d)",
            int(snap["themes_count"]),
            int(snap["categorized"]),
        )
        return {
            "encoded_photos": len(pending),
            "themes": int(snap["themes_count"]),
            "categorized": int(snap["categorized"]),
            "clip_model_calls": clip_model_calls,
            "clip_cache_hits": clip_cache_hits,
            "themes_recomputed": 0,
            "pca_applied": 0,
        }

    if emb_count == 0 and scene_sig is not None:
        db.replace_scene_assignments([], [], [], [], snapshot=(scene_sig, 0, 0))
        return {
            "encoded_photos": len(pending),
            "themes": 0,
            "categorized": 0,
            "clip_model_calls": clip_model_calls,
            "clip_cache_hits": clip_cache_hits,
            "themes_recomputed": 1,
            "pca_applied": 0,
        }

    rows = db.get_all_clip_embeddings()
    if not rows:
        snap_payload = (scene_sig, 0, 0) if scene_sig is not None else None
        db.replace_scene_assignments([], [], [], [], snapshot=snap_payload)
        return {
            "encoded_photos": len(pending),
            "themes": 0,
            "categorized": 0,
            "clip_model_calls": clip_model_calls,
            "clip_cache_hits": clip_cache_hits,
            "themes_recomputed": 1,
            "pca_applied": 0,
        }

    image_matrix = np.vstack([blob_to_vector(r["clip_embedding"]) for r in rows])
    photo_ids = [int(r["id"]) for r in rows]

    # Zero-shot classification
    photo_primary: List[Tuple[Optional[str], Optional[float], int]] = []
    photo_categories: List[Tuple[int, str, float]] = []
    categorized_count = 0

    if cat_matrix is not None and len(cat_names) > 0:
        sims = image_matrix @ cat_matrix.T  # (N, C)
        top_k = max(1, min(int(cfg.zero_shot_top_k), len(cat_names)))
        for row_idx, pid in enumerate(photo_ids):
            scores = sims[row_idx]
            sorted_idx = np.argsort(-scores)
            best_idx = int(sorted_idx[0])
            best_score = float(scores[best_idx])
            if best_score >= cfg.zero_shot_threshold:
                photo_primary.append((cat_names[best_idx], round(best_score, 4), pid))
                categorized_count += 1
            else:
                photo_primary.append((None, None, pid))

            for c_idx in sorted_idx[:top_k]:
                sc = float(scores[int(c_idx)])
                if sc >= cfg.zero_shot_threshold:
                    photo_categories.append((pid, cat_names[int(c_idx)], round(sc, 4)))
    else:
        photo_primary = [(None, None, pid) for pid in photo_ids]

    # Unsupervised HDBSCAN theme discovery
    theme_clusters: List[Dict[str, Any]] = []
    theme_assignments: List[Tuple[int, List[int]]] = []
    pca_applied = False

    if len(rows) >= max(cfg.hdbscan_min_cluster_size, cfg.hdbscan_min_samples):
        cluster_matrix, pca_applied = _reduce_for_hdbscan(
            image_matrix,
            pca_threshold=HDBSCAN_PCA_THRESHOLD,
            pca_components=HDBSCAN_PCA_COMPONENTS,
        )
        if pca_applied:
            logger.info(
                "Projected %d CLIP embeddings from %d-d to %d-d with randomized PCA before HDBSCAN.",
                cluster_matrix.shape[0],
                image_matrix.shape[1],
                cluster_matrix.shape[1],
            )
        hdb_kwargs: Dict[str, Any] = {
            "min_cluster_size": cfg.hdbscan_min_cluster_size,
            "min_samples": cfg.hdbscan_min_samples,
            "metric": "euclidean",
        }
        if "copy" in inspect.signature(HDBSCAN.__init__).parameters:
            hdb_kwargs["copy"] = False
        hdb_labels = HDBSCAN(**hdb_kwargs).fit_predict(cluster_matrix)

        unique_themes = sorted({int(lbl) for lbl in hdb_labels if lbl >= 0})
        for t_idx, lbl in enumerate(unique_themes):
            member_indices = [i for i, v in enumerate(hdb_labels) if int(v) == lbl]
            sub = image_matrix[member_indices]
            centroid = sub.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid = centroid / norm

            # Cover photo = photo closest to cluster centroid
            centroid_sims = sub @ centroid
            best_local_idx = int(np.argmax(centroid_sims))
            cover_photo_id = photo_ids[member_indices[best_local_idx]]

            # Derive human-readable label from closest zero-shot category if available
            theme_label = f"Visual Theme {t_idx + 1}"
            if cat_matrix is not None and len(cat_names) > 0:
                cat_scores = cat_matrix @ centroid
                top_cat_idx = int(np.argmax(cat_scores))
                if float(cat_scores[top_cat_idx]) >= cfg.zero_shot_threshold:
                    theme_label = f"{cat_names[top_cat_idx]} · Theme {t_idx + 1}"

            member_pids = [photo_ids[i] for i in member_indices]
            theme_clusters.append(
                {
                    "label": theme_label,
                    "source": "hdbscan",
                    "photo_count": len(member_pids),
                    "cover_photo_id": cover_photo_id,
                }
            )
            theme_assignments.append((t_idx, member_pids))

    snap_payload = (scene_sig, len(theme_clusters), categorized_count) if scene_sig is not None else None
    db.replace_scene_assignments(
        theme_clusters,
        theme_assignments,
        photo_primary,
        photo_categories,
        snapshot=snap_payload,
    )
    return {
        "encoded_photos": len(pending),
        "themes": len(theme_clusters),
        "categorized": categorized_count,
        "clip_model_calls": clip_model_calls,
        "clip_cache_hits": clip_cache_hits,
        "themes_recomputed": 1,
        "pca_applied": int(pca_applied),
    }
