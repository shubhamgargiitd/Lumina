from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple
import heapq

import numpy as np
if TYPE_CHECKING:
    import torch

from backend.config import AppConfig, ScenesConfig
from backend.db import Database
from backend.photo_filters import LibraryFilters, photo_predicates

logger = logging.getLogger(__name__)

_CLIP_CACHE_LOCK = threading.Lock()
_DEFAULT_CLIP_CACHE: Dict[str, Any] = {}
DEFAULT_CLIP_IDLE_TTL_SEC = 300.0


def _release_clip_entry(entry: Dict[str, Any]) -> None:
    model = entry.get("model")
    device = entry.get("device")
    del entry["model"]
    if model is not None:
        del model
    gc.collect()
    if device is not None and getattr(device, "type", None) == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def unload_text_encoder(cache: Optional[Dict[str, Any]] = None) -> bool:
    """Release cached OpenCLIP text encoder from memory immediately."""
    target_cache = cache if cache is not None else _DEFAULT_CLIP_CACHE
    with _CLIP_CACHE_LOCK:
        entry = target_cache.pop("clip_text_encoder", None)
    if entry is None:
        return False
    _release_clip_entry(entry)
    return True


def evict_idle_text_encoder(
    cache: Optional[Dict[str, Any]] = None,
    *,
    ttl_sec: float = DEFAULT_CLIP_IDLE_TTL_SEC,
) -> bool:
    """Release cached OpenCLIP text encoder if unused for at least `ttl_sec` seconds."""
    target_cache = cache if cache is not None else _DEFAULT_CLIP_CACHE
    now = time.monotonic()
    with _CLIP_CACHE_LOCK:
        entry = target_cache.get("clip_text_encoder")
        if entry is None:
            return False
        last_used = float(entry.get("last_used_at", 0.0))
        if (now - last_used) < float(ttl_sec):
            return False
        entry = target_cache.pop("clip_text_encoder", None)
    if entry is None:
        return False
    _release_clip_entry(entry)
    logger.info("Unloaded idle CLIP text encoder after %.0fs", ttl_sec)
    return True


def _select_device(prefer_gpu: bool) -> torch.device:
    import torch

    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_or_load_text_encoder(
    scenes_cfg: ScenesConfig,
    models_dir: Path,
    prefer_gpu: bool,
    cache: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any, torch.device]:
    import torch

    target_cache = cache if cache is not None else _DEFAULT_CLIP_CACHE
    key = (scenes_cfg.model_name, scenes_cfg.pretrained, prefer_gpu)

    with _CLIP_CACHE_LOCK:
        cached = target_cache.get("clip_text_encoder")
        if cached is not None and cached.get("key") == key:
            cached["last_used_at"] = time.monotonic()
            return cached["model"], cached["tokenizer"], cached["device"]

        device = _select_device(prefer_gpu)
        clip_cache = models_dir / "open_clip"
        clip_cache.mkdir(parents=True, exist_ok=True)

        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(
            scenes_cfg.model_name,
            pretrained=scenes_cfg.pretrained,
            cache_dir=str(clip_cache),
        )
        try:
            model = model.to(device)
        except Exception as exc:
            logger.warning("Failed to move CLIP model to %s, falling back to CPU: %s", device, exc)
            device = torch.device("cpu")
            model = model.to(device)

        model.eval()
        tokenizer = open_clip.get_tokenizer(scenes_cfg.model_name)
        target_cache["clip_text_encoder"] = {
            "key": key,
            "model": model,
            "tokenizer": tokenizer,
            "device": device,
            "last_used_at": time.monotonic(),
        }
        return model, tokenizer, device


def encode_text_query(
    query: str,
    config: AppConfig,
    data_dir: Path,
    cache: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    import torch

    models_dir = Path(os.environ.get("GALLERY_MODELS_DIR", data_dir / "models"))
    model, tokenizer, device = _get_or_load_text_encoder(
        config.scenes,
        models_dir,
        config.hardware.prefer_gpu and not config.hardware.unload_models_between_stages,
        cache=cache,
    )
    with torch.inference_mode():
        tokens = tokenizer([query]).to(device)
        if device.type == "cuda":
            with torch.amp.autocast("cuda"):
                feats = model.encode_text(tokens)
        else:
            feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        vec = feats[0].detach().cpu().numpy().astype(np.float32)

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec


def _ranked_page(conn, where: str, params, query, sort: str, offset: int, limit: int, similar: bool):
    """Stream the vectors in bounded blocks. Keep metadata only for the requested page."""
    rows = conn.execute(
        f"SELECT p.id, p.effective_at, p.clip_embedding FROM photos p "
        f"WHERE {where} AND p.clip_embedding IS NOT NULL", params,
    )
    total = 0

    def scores():
        nonlocal total
        while batch := rows.fetchmany(2048):
            valid = [r for r in batch if len(r[2]) == query.nbytes]
            if not valid:
                continue
            matrix = np.frombuffer(b"".join(r[2] for r in valid), dtype=np.float32).reshape(len(valid), -1)
            sq_norms = np.einsum("ij,ij->i", matrix, matrix)
            dots = matrix @ query
            with np.errstate(divide="ignore", invalid="ignore"):
                values = dots / np.sqrt(sq_norms)
            for i in np.flatnonzero(np.isfinite(values) & (sq_norms > 0.0)):
                total += 1
                yield float(values[i]), valid[i][1], valid[i][0]

    # The image-based view is a short list of nearest neighbors, not every photo with a vector.
    size = min(60, offset + limit) if similar else offset + limit
    if sort in ("date_asc", "date_desc") and not similar:
        rank = heapq.nsmallest if sort == "date_asc" else heapq.nlargest
        page = rank(size, scores(), key=lambda r: (r[1], r[2]))[offset:]
    else:
        page = heapq.nlargest(size, scores())[offset:]
    if similar:
        total = min(60, total)
    if not page:
        return [], total
    placeholders = ",".join("?" for _ in page)
    summaries = conn.execute(f"""
        SELECT id, folder_id, file_name, width, height, taken_at, effective_at, gps_lat, gps_lon,
               trip_cluster_id, scene_cluster_id, scene_category, favorite
        FROM photos WHERE id IN ({placeholders})
    """, [r[2] for r in page])
    by_id = {r["id"]: dict(r) for r in summaries}
    return [dict(by_id[pid], score=score) for score, _, pid in page if pid in by_id], total


def search_photos(
    db: Database,
    *,
    q: Optional[str] = None,
    person_id: Optional[int] = None,
    trip_id: Optional[int] = None,
    category: Optional[str] = None,
    scene_cluster_id: Optional[int] = None,
    folder_id: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    sort: str = "relevance",
    offset: int = 0,
    limit: int = 60,
    config: Optional[AppConfig] = None,
    data_dir: Optional[Path] = None,
    model_cache: Optional[Dict[str, Any]] = None,
    query_vector: Optional[np.ndarray] = None,
    library: LibraryFilters | None = None,
    similar_to: int | None = None,
) -> Dict[str, Any]:
    filters = dict(person_id=person_id, trip_id=trip_id, category=category,
                   scene_cluster_id=scene_cluster_id, folder_id=folder_id,
                   date_from=date_from, date_to=date_to, library=library)
    clean_q = q.strip() if q else ""
    if not clean_q and query_vector is None:
        items, total = db.query_photos(offset=offset, limit=limit, sort=sort, **filters)
    else:
        if query_vector is None:
            if config is None or data_dir is None:
                raise ValueError("config and data_dir are required when encoding text query")
            query_vector = encode_text_query(clean_q, config, data_dir, cache=model_cache)
        vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid search vector")
        clauses, params = photo_predicates(**filters)
        if similar_to is not None:
            clauses.append("p.id<>?")
            params.append(similar_to)
        conn = db.get_conn()
        # Keep ranking and page lookup on the same WAL snapshot during a background scan.
        own_snapshot = not conn.in_transaction
        if own_snapshot:
            conn.execute("BEGIN")
        try:
            items, total = _ranked_page(conn, " AND ".join(clauses), params, vec / norm,
                                        sort, offset, limit, similar_to is not None)
        finally:
            if own_snapshot:
                conn.rollback()

    for item in items:
        item["favorite"] = bool(item["favorite"])
        item["thumbnail_url"] = f"/api/media/thumb/{item['id']}"
    return {"items": items, "total": total, "offset": offset, "limit": limit, "query": clean_q or None}
