from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import os
import re
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.config import FacesConfig, HardwareConfig
from backend.db import Database, blob_to_vector, vector_to_blob
from backend.hardware import prepare_onnx_runtime
from backend.pipelines.eye_state import assess_face_eye_state, compute_face_sharpness
from backend.pipelines.face_adapter import (
    DEFAULT_PREPROC_VERSION,
    ModelPackInfo,
    compute_face_model_fingerprint,
    load_offline_face_analyzer,
)
from backend.services.cache_store import PersistentCacheStore
from backend.services.cover_scoring import recompute_stack_cover_scores
from backend.services.people_ops import apply_face_overrides

logger = logging.getLogger(__name__)

MAX_DETECTION_EDGE = 1280


def _cluster_unit_faces(matrix: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Exact cosine DBSCAN for unit vectors, with bounded scratch space at the default density."""
    if min_samples != 2 or len(matrix) < 2048:
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)

    # With min_samples=2 each face counts itself. Every non-isolated point is
    # core, so clusters are connected components of the radius graph. Consume
    # one triangle in strips and discard edges instead of storing all neighbors.
    size = len(matrix)
    groups = np.arange(size, dtype=np.int32)
    block = max(1, min(512, 8_000_000 // size))
    for start in range(0, size, block):
        stop = min(start + block, size)
        neighbors = matrix[start:stop] @ matrix[:stop].T >= 1.0 - eps
        for i, row in enumerate(neighbors, start):
            hits = np.flatnonzero(row[:i])
            if not hits.size:
                continue
            roots = groups[hits]
            first = roots.min()
            groups[i] = first
            if roots.max() != first:
                # A bridge joins previously separate components.
                prefix = groups[:i]
                prefix[np.isin(prefix, np.unique(roots))] = first
    # Label by first occurrence as in sklearn, leaving singletons as noise.
    counts = np.bincount(groups, minlength=size)
    labels = np.full(size, -1, dtype=np.int32)
    labels[counts > 1] = np.arange(np.count_nonzero(counts > 1))
    return labels[groups]


def _select_onnx_providers(prefer_gpu: bool) -> List[str]:
    prepare_onnx_runtime()
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        if prefer_gpu and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception as exc:
        logger.debug("Could not inspect onnxruntime providers: %s", exc)
    return ["CPUExecutionProvider"]


def _load_face_analyzer(
    cfg: FacesConfig,
    models_dir: Path,
    prefer_gpu: bool,
) -> Tuple[Any, ModelPackInfo]:
    app, info, _ = load_offline_face_analyzer(
        cfg.model_name,
        models_dir,
        det_size=tuple(cfg.det_size),
        det_thresh=cfg.det_thresh,
        prefer_gpu=prefer_gpu,
    )
    return app, info


def _verify_analyzer_providers(analyzer: Any, prefer_gpu: bool) -> Dict[str, Any]:
    """Inspect InsightFace sub-model ONNX Runtime providers and warn on unexpected CPU fallback."""
    raw_models = getattr(analyzer, "models", {})
    if isinstance(raw_models, dict):
        items = list(raw_models.items())
    elif isinstance(raw_models, (list, tuple)):
        items = [(str(idx), model) for idx, model in enumerate(raw_models)]
    else:
        items = []

    sub_models: Dict[str, List[str]] = {}
    active_providers: Dict[str, str] = {}
    cpu_fallback = False

    for model_key, model in items:
        session = getattr(model, "session", None)
        if session is None or not hasattr(session, "get_providers"):
            continue
        providers = [str(p) for p in session.get_providers()]
        active = providers[0] if providers else "unknown"
        key = str(model_key)
        sub_models[key] = providers
        active_providers[key] = active
        logger.info("InsightFace sub-model '%s' active provider: %s (all=%s)", key, active, providers)
        if prefer_gpu and active != "CUDAExecutionProvider":
            cpu_fallback = True
            logger.warning(
                "InsightFace sub-model '%s' fell back to %s when CUDAExecutionProvider was preferred.",
                key,
                active,
            )

    return {
        "models": sub_models,
        "active_providers": active_providers,
        "cpu_fallback": cpu_fallback,
    }


def _release_gpu_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _crop_face_avatar(
    photo_path: Path,
    bbox_norm: Tuple[float, float, float, float],
    dest_path: Path,
    avatar_size_px: int,
    padding: float,
) -> bool:
    try:
        with Image.open(photo_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            w, h = img.size
            x1 = bbox_norm[0] * w
            y1 = bbox_norm[1] * h
            x2 = bbox_norm[2] * w
            y2 = bbox_norm[3] * h

            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            side = max(bw, bh) * (1.0 + 2.0 * padding)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            left = max(0, int(round(cx - side / 2.0)))
            top = max(0, int(round(cy - side / 2.0)))
            right = min(w, int(round(cx + side / 2.0)))
            bottom = min(h, int(round(cy + side / 2.0)))

            if right <= left or bottom <= top:
                return False

            crop = img.crop((left, top, right, bottom))
            crop = crop.resize((avatar_size_px, avatar_size_px), Image.Resampling.LANCZOS)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.with_suffix(".tmp.webp")
            crop.save(tmp_path, format="WEBP", quality=86, method=4)
            os.replace(tmp_path, dest_path)
            return True
    except Exception as exc:
        logger.warning("Failed to crop avatar from %s: %s", photo_path, exc)
        return False


def _match_preserved_names(
    centroids: List[np.ndarray],
    existing_named: List[Dict[str, Any]],
    threshold: float,
) -> Dict[int, str]:
    if not centroids or not existing_named:
        return {}

    candidates: List[Tuple[float, int, str]] = []
    for c_idx, centroid in enumerate(centroids):
        for old in existing_named:
            old_vec = blob_to_vector(old["centroid_embedding"])
            sim = float(np.dot(centroid, old_vec))
            if sim >= threshold:
                candidates.append((sim, c_idx, old["name"]))

    candidates.sort(key=lambda item: item[0], reverse=True)
    assigned_names: Dict[int, str] = {}
    used_names = set()
    for _, c_idx, name in candidates:
        if c_idx in assigned_names or name in used_names:
            continue
        assigned_names[c_idx] = name
        used_names.add(name)
    return assigned_names


def _prefetch_face_image(photo: Dict[str, Any]) -> Tuple[int, Optional[np.ndarray], int, int, Optional[str]]:
    """Decode and resize an image on a CPU worker thread for InsightFace."""
    photo_id = int(photo["id"])
    photo_path = Path(photo["file_path"])
    try:
        with Image.open(photo_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            orig_w, orig_h = img.size
            if max(orig_w, orig_h) > MAX_DETECTION_EDGE:
                scale = MAX_DETECTION_EDGE / float(max(orig_w, orig_h))
                det_w = max(1, int(round(orig_w * scale)))
                det_h = max(1, int(round(orig_h * scale)))
                det_img = img.resize((det_w, det_h), Image.Resampling.BILINEAR)
            else:
                det_img = img
                det_w, det_h = orig_w, orig_h
            bgr = np.asarray(det_img, dtype=np.uint8)[:, :, ::-1].copy()
        return photo_id, bgr, orig_w, orig_h, None
    except Exception as exc:
        return photo_id, None, 0, 0, f"{photo_path}: {exc}"


def run_face_pipeline(
    db: Database,
    data_dir: Path,
    models_dir: Path,
    cfg: FacesConfig,
    hardware_cfg: HardwareConfig,
    progress_cb: Optional[Callable[[int, int, str, int], None]] = None,
    *,
    cache_store: Optional[PersistentCacheStore] = None,
) -> Dict[str, int]:
    """Detects faces on pending photos and clusters all faces with cosine DBSCAN."""
    pending = db.get_pending_face_photos()
    total_pending = len(pending)
    total_detected_now = 0
    face_model_calls = 0
    face_cache_hits = 0

    lookup_fp: Optional[str] = None
    settings_hash = f"{tuple(cfg.det_size)}:{float(cfg.det_thresh):.4f}:{int(cfg.min_face_size_px)}"
    active_pack_info: Optional[ModelPackInfo] = None

    if total_pending > 0:
        lookup_fp = compute_face_model_fingerprint(models_dir, cfg.model_name)
        stage_start = time.perf_counter()
        pending_face_batch: List[Tuple[int, List[Dict[str, Any]]]] = []
        db_batch_size = 20

        def _flush_face_batch() -> None:
            if pending_face_batch:
                db.save_photo_faces_batch(pending_face_batch)
                pending_face_batch.clear()

        owns_cache = cache_store is None
        cache = cache_store if cache_store is not None else PersistentCacheStore(data_dir)
        try:
            with cache.batch(flush_every=32):
                miss_primary: List[Dict[str, Any]] = []
                miss_dup_ids_by_sha: Dict[str, List[int]] = {}
                seen_miss_sha: set[str] = set()
                hit_count = 0

                for photo in pending:
                    sha = str(photo.get("sha256") or "")
                    pid = int(photo["id"])
                    cached_rows = (
                        cache.get_faces(sha, lookup_fp, DEFAULT_PREPROC_VERSION, settings_hash)
                        if sha
                        else None
                    )
                    if cached_rows is not None:
                        face_cache_hits += 1
                        total_detected_now += len(cached_rows)
                        pending_face_batch.append((pid, cached_rows))
                        hit_count += 1
                        if len(pending_face_batch) >= db_batch_size:
                            _flush_face_batch()
                        if progress_cb:
                            progress_cb(
                                hit_count,
                                total_pending,
                                f"Detecting faces ({hit_count}/{total_pending})",
                                total_detected_now,
                            )
                    elif sha and sha in seen_miss_sha:
                        miss_dup_ids_by_sha.setdefault(sha, []).append(pid)
                    else:
                        if sha:
                            seen_miss_sha.add(sha)
                        miss_primary.append(photo)

                _flush_face_batch()

                provider_info: Dict[str, Any] = {}
                if miss_primary:
                    analyzer, active_pack_info = _load_face_analyzer(cfg, models_dir, hardware_cfg.prefer_gpu)
                    provider_info = _verify_analyzer_providers(analyzer, hardware_cfg.prefer_gpu)
                    prefetch_window = 8
                    miss_by_id = {int(p["id"]): p for p in miss_primary}
                    try:
                        with ThreadPoolExecutor(max_workers=4) as executor:
                            pending_iter = iter(miss_primary)
                            in_flight: deque = deque()
                            for _ in range(min(prefetch_window, len(miss_primary))):
                                in_flight.append(executor.submit(_prefetch_face_image, next(pending_iter)))

                            idx = hit_count
                            while in_flight:
                                future = in_flight.popleft()
                                next_photo = next(pending_iter, None)
                                if next_photo is not None:
                                    in_flight.append(executor.submit(_prefetch_face_image, next_photo))

                                idx += 1
                                photo_id, bgr, orig_w, orig_h, err = future.result()
                                photo_meta = miss_by_id[photo_id]
                                sha = str(photo_meta.get("sha256") or "")
                                face_rows: List[Dict[str, Any]] = []
                                detection_ok = False
                                if err is not None or bgr is None:
                                    logger.warning("Face detection skipped for %s", err)
                                else:
                                    try:
                                        det_h, det_w = bgr.shape[:2]
                                        face_model_calls += 1
                                        detected = analyzer.get(bgr)
                                        for face in detected:
                                            score = float(getattr(face, "det_score", 0.0))
                                            if score < cfg.det_thresh:
                                                continue
                                            emb = getattr(face, "normed_embedding", None)
                                            if emb is None:
                                                raw_emb = getattr(face, "embedding", None)
                                                if raw_emb is None:
                                                    continue
                                                emb = raw_emb
                                            bbox = face.bbox
                                            x1 = max(0.0, min(1.0, float(bbox[0]) / float(det_w)))
                                            y1 = max(0.0, min(1.0, float(bbox[1]) / float(det_h)))
                                            x2 = max(0.0, min(1.0, float(bbox[2]) / float(det_w)))
                                            y2 = max(0.0, min(1.0, float(bbox[3]) / float(det_h)))

                                            face_px_w = (x2 - x1) * orig_w
                                            face_px_h = (y2 - y1) * orig_h
                                            if min(face_px_w, face_px_h) < cfg.min_face_size_px:
                                                continue

                                            emb_arr = np.asarray(emb, dtype=np.float32).reshape(-1)
                                            eye_res = assess_face_eye_state(
                                                bgr,
                                                face,
                                                det_w=det_w,
                                                det_h=det_h,
                                                orig_w=orig_w,
                                                orig_h=orig_h,
                                            )
                                            face_sharp = compute_face_sharpness(bgr, bbox)
                                            face_rows.append(
                                                {
                                                    "bbox_x1": x1,
                                                    "bbox_y1": y1,
                                                    "bbox_x2": x2,
                                                    "bbox_y2": y2,
                                                    "det_score": score,
                                                    "embedding": vector_to_blob(emb_arr),
                                                    "embedding_model": cfg.model_name,
                                                    "embedding_fingerprint": (
                                                        active_pack_info.model_fingerprint
                                                        if active_pack_info is not None
                                                        else None
                                                    ),
                                                    "preprocessing_version": DEFAULT_PREPROC_VERSION,
                                                    "embedding_dim": int(emb_arr.shape[0]),
                                                    "eye_state": eye_res.state,
                                                    "eye_openness": eye_res.openness,
                                                    "face_sharpness": face_sharp,
                                                }
                                            )
                                        detection_ok = True
                                        total_detected_now += len(face_rows)
                                    except Exception as exc:
                                        logger.warning("Face detection failed for photo %s: %s", photo_id, exc, exc_info=True)

                                if detection_ok and sha:
                                    try:
                                        cache.put_faces(sha, lookup_fp, DEFAULT_PREPROC_VERSION, settings_hash, face_rows)
                                    except Exception as exc:
                                        logger.warning("Could not write face cache entry for %s: %s", sha[:12], exc)

                                pending_face_batch.append((photo_id, face_rows))
                                for dup_pid in miss_dup_ids_by_sha.pop(sha, []):
                                    idx += 1
                                    face_cache_hits += 1
                                    total_detected_now += len(face_rows)
                                    pending_face_batch.append((dup_pid, [dict(r) for r in face_rows]))

                                if len(pending_face_batch) >= db_batch_size:
                                    _flush_face_batch()

                                if progress_cb:
                                    progress_cb(
                                        idx,
                                        total_pending,
                                        f"Detecting faces ({idx}/{total_pending})",
                                        total_detected_now,
                                    )
                    finally:
                        _flush_face_batch()
                        if hardware_cfg.unload_models_between_stages:
                            del analyzer
                            _release_gpu_cache()
        finally:
            _flush_face_batch()
            if owns_cache:
                cache.close()
            else:
                cache.flush()

        elapsed = time.perf_counter() - stage_start
        throughput = (total_pending / elapsed) if elapsed > 0 else 0.0
        logger.info(
            "Face detection stage finished: photos=%d faces=%d model_calls=%d cache_hits=%d elapsed=%.2fs throughput=%.2f photos/sec providers=%s",
            total_pending,
            total_detected_now,
            face_model_calls,
            face_cache_hits,
            elapsed,
            throughput,
            provider_info.get("active_providers", {}),
        )

    # Cluster all indexed faces in SQLite belonging to the active model & preprocessing space
    with db.clustering_section():
        raw_faces = db.get_all_faces_for_clustering()
        active_fp = (
            active_pack_info.model_fingerprint
            if active_pack_info is not None
            else (
                lookup_fp
                if (lookup_fp and face_cache_hits > 0 and not lookup_fp.endswith((":missing", ":empty")))
                else None
            )
        )
        active_dim = active_pack_info.embedding_dim if active_pack_info is not None else None

        all_faces: List[Dict[str, Any]] = []
        valid_vecs: List[np.ndarray] = []
        skipped_incompatible = 0
        for f in raw_faces:
            row_model = f.get("embedding_model") or "buffalo_s"
            row_preproc = f.get("preprocessing_version") or DEFAULT_PREPROC_VERSION
            if row_model != cfg.model_name or row_preproc != DEFAULT_PREPROC_VERSION:
                skipped_incompatible += 1
                continue
            row_fp = f.get("embedding_fingerprint")
            if active_fp and row_fp and row_fp != active_fp:
                skipped_incompatible += 1
                continue
            vec = blob_to_vector(f["embedding"])
            if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
                skipped_incompatible += 1
                continue
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-6:
                skipped_incompatible += 1
                continue
            if active_dim is not None and int(vec.shape[0]) != int(active_dim):
                skipped_incompatible += 1
                continue
            all_faces.append(f)
            valid_vecs.append((vec / norm).astype(np.float32, copy=False))

        if valid_vecs and active_dim is None:
            # Keep only the dominant dimension if model pack wasn't loaded during recluster-only
            dim_counts: Dict[int, int] = {}
            for v in valid_vecs:
                dim_counts[int(v.shape[0])] = dim_counts.get(int(v.shape[0]), 0) + 1
            dom_dim = max(dim_counts.keys(), key=lambda d: (dim_counts[d], d))
            filtered_faces = []
            filtered_vecs = []
            for f, v in zip(all_faces, valid_vecs):
                if int(v.shape[0]) == dom_dim:
                    filtered_faces.append(f)
                    filtered_vecs.append(v)
                else:
                    skipped_incompatible += 1
            all_faces, valid_vecs = filtered_faces, filtered_vecs

        if skipped_incompatible:
            logger.info(
                "Skipped %d faces outside active embedding space (model=%s preproc=%s)",
                skipped_incompatible,
                cfg.model_name,
                DEFAULT_PREPROC_VERSION,
            )

        if not all_faces:
            with db.write_tx() as conn:
                db.replace_person_clusters([], [])
                apply_face_overrides(db, data_dir)
                count = conn.execute("SELECT count(*) FROM person_clusters").fetchone()[0]
            return {"faces_detected": total_detected_now, "people_clusters": count}

        matrix = np.vstack(valid_vecs)
        del valid_vecs
        labels = _cluster_unit_faces(matrix, cfg.dbscan_eps, cfg.dbscan_min_samples)

        existing_named = db.get_named_person_centroids()
        by_label: Dict[int, List[int]] = {}
        for index, label in enumerate(labels):
            if label >= 0:
                by_label.setdefault(int(label), []).append(index)

        cluster_infos: List[Dict[str, Any]] = []
        centroids: List[np.ndarray] = []
        rep_faces: List[Dict[str, Any]] = []
        label_to_temp_id: Dict[int, int] = {}

        for temp_id, lbl in enumerate(sorted(by_label)):
            label_to_temp_id[lbl] = temp_id
            idxs = by_label[lbl]
            sub_mat = matrix[idxs]
            centroid = sub_mat.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid = centroid / norm
            centroids.append(centroid)

            # Pick largest & crispest face in the cluster as representative
            best_face = max(
                (all_faces[i] for i in idxs),
                key=lambda f: float(f["det_score"])
                * np.sqrt(max(1e-6, (f["bbox_x2"] - f["bbox_x1"]) * (f["bbox_y2"] - f["bbox_y1"]))),
            )
            rep_faces.append(best_face)
            photo_ids = {int(all_faces[i]["photo_id"]) for i in idxs}
            cluster_infos.append(
                {
                    "temp_id": temp_id,
                    "name": f"Person {temp_id + 1}",
                    "is_user_named": False,
                    "avatar_path": None,
                    "representative_face_id": int(best_face["id"]),
                    "centroid_embedding": vector_to_blob(centroid),
                    "face_count": len(idxs),
                    "photo_count": len(photo_ids),
                }
            )

        preserved_names = _match_preserved_names(
            centroids, existing_named, cfg.preserve_name_sim_threshold
        )
        used_names = set(preserved_names.values())
        auto_idx = 1
        for temp_id, info in enumerate(cluster_infos):
            if temp_id in preserved_names:
                info["name"] = preserved_names[temp_id]
                info["is_user_named"] = True
            else:
                while f"Person {auto_idx}" in used_names:
                    auto_idx += 1
                info["name"] = f"Person {auto_idx}"
                used_names.add(info["name"])
                auto_idx += 1

        face_assignments = [
            (label_to_temp_id[int(lbl)] if int(lbl) >= 0 else None, int(all_faces[i]["id"]))
            for i, lbl in enumerate(labels)
        ]

        avatars_dir = data_dir / "avatars"
        avatars_dir.mkdir(parents=True, exist_ok=True)
        for temp_id, best_face in enumerate(rep_faces):
            avatar_name = f"face_{best_face['id']}.webp"
            dest_path = avatars_dir / avatar_name
            ok = _crop_face_avatar(
                Path(best_face["file_path"]),
                (
                    float(best_face["bbox_x1"]),
                    float(best_face["bbox_y1"]),
                    float(best_face["bbox_x2"]),
                    float(best_face["bbox_y2"]),
                ),
                dest_path,
                avatar_size_px=cfg.avatar_size_px,
                padding=cfg.avatar_padding,
            )
            if ok:
                cluster_infos[temp_id]["avatar_path"] = avatar_name

        with db.write_tx() as conn:
            previous = {row[0] for row in conn.execute("SELECT avatar_path FROM person_clusters WHERE avatar_path IS NOT NULL")}
            db.replace_person_clusters(cluster_infos, face_assignments)
            apply_face_overrides(db, data_dir)
            current = {row[0] for row in conn.execute("SELECT avatar_path FROM person_clusters WHERE avatar_path IS NOT NULL")}
            count = conn.execute("SELECT count(*) FROM person_clusters").fetchone()[0]
        for name in previous - current:
            if re.fullmatch(r"(?:person|face)_[0-9]+\.webp", name):
                try:
                    (avatars_dir / name).unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove stale avatar: %s", exc)

    if total_detected_now > 0:
        recompute_stack_cover_scores(db, data_dir)

    return {
        "faces_detected": total_detected_now,
        "people_clusters": count,
        "face_model_calls": face_model_calls,
        "face_cache_hits": face_cache_hits,
    }
