from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from backend.config import AppConfig, ScenesConfig
from backend.db import Database, blob_to_vector

logger = logging.getLogger(__name__)

_CLIP_CACHE_LOCK = threading.Lock()
_DEFAULT_CLIP_CACHE: Dict[str, Any] = {}


def _select_device(prefer_gpu: bool) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_or_load_text_encoder(
    scenes_cfg: ScenesConfig,
    models_dir: Path,
    prefer_gpu: bool,
    cache: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any, torch.device]:
    target_cache = cache if cache is not None else _DEFAULT_CLIP_CACHE
    key = (scenes_cfg.model_name, scenes_cfg.pretrained, prefer_gpu)

    with _CLIP_CACHE_LOCK:
        cached = target_cache.get("clip_text_encoder")
        if cached is not None and cached.get("key") == key:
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
        }
        return model, tokenizer, device


def encode_text_query(
    query: str,
    config: AppConfig,
    data_dir: Path,
    cache: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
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


def _build_filter_sql(
    person_id: Optional[int] = None,
    trip_id: Optional[int] = None,
    category: Optional[str] = None,
    scene_cluster_id: Optional[int] = None,
    folder_id: Optional[int] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Tuple[str, List[Any]]:
    clauses: List[str] = ["p.ingest_status = 'indexed'"]
    params: List[Any] = []

    if person_id is not None:
        clauses.append(
            "EXISTS (SELECT 1 FROM faces f WHERE f.photo_id = p.id AND f.person_cluster_id = ?)"
        )
        params.append(person_id)

    if trip_id is not None:
        clauses.append("p.trip_cluster_id = ?")
        params.append(trip_id)

    if category is not None and category.strip():
        cat = category.strip()
        clauses.append(
            "(p.scene_category = ? OR EXISTS (SELECT 1 FROM photo_categories pc WHERE pc.photo_id = p.id AND pc.category_name = ?))"
        )
        params.extend([cat, cat])

    if scene_cluster_id is not None:
        clauses.append("p.scene_cluster_id = ?")
        params.append(scene_cluster_id)

    if folder_id is not None:
        clauses.append("p.folder_id = ?")
        params.append(folder_id)

    if date_from is not None and date_from.strip():
        clauses.append("p.effective_at >= ?")
        params.append(date_from.strip())

    if date_to is not None and date_to.strip():
        dt_to = date_to.strip()
        if len(dt_to) == 10:
            dt_to = f"{dt_to}T23:59:59.999999"
        clauses.append("p.effective_at <= ?")
        params.append(dt_to)

    return " AND ".join(clauses), params


def _row_to_summary(row: Any, score: Optional[float] = None) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": row["id"],
        "folder_id": row["folder_id"],
        "file_name": row["file_name"],
        "width": row["width"],
        "height": row["height"],
        "taken_at": row["taken_at"],
        "effective_at": row["effective_at"],
        "gps_lat": row["gps_lat"],
        "gps_lon": row["gps_lon"],
        "trip_cluster_id": row["trip_cluster_id"],
        "scene_cluster_id": row["scene_cluster_id"],
        "scene_category": row["scene_category"],
        "thumbnail_url": f"/api/media/thumb/{row['id']}",
    }
    if score is not None:
        item["score"] = float(score)
    return item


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
) -> Dict[str, Any]:
    where_sql, params = _build_filter_sql(
        person_id=person_id,
        trip_id=trip_id,
        category=category,
        scene_cluster_id=scene_cluster_id,
        folder_id=folder_id,
        date_from=date_from,
        date_to=date_to,
    )

    clean_q = q.strip() if q else ""
    if clean_q or query_vector is not None:
        if query_vector is None:
            if config is None or data_dir is None:
                raise ValueError("config and data_dir are required when encoding text query")
            query_vector = encode_text_query(clean_q, config, data_dir, cache=model_cache)

        q_vec = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm

        conn = db.get_conn()
        rows = conn.execute(
                f"""
                SELECT p.id, p.folder_id, p.file_name, p.width, p.height,
                       p.taken_at, p.effective_at, p.gps_lat, p.gps_lon,
                       p.trip_cluster_id, p.scene_cluster_id, p.scene_category,
                       p.clip_embedding
                FROM photos p
                WHERE {where_sql} AND p.clip_embedding IS NOT NULL
                """,
                params,
            ).fetchall()

        scored: List[Tuple[float, Any]] = []
        for row in rows:
            vec = blob_to_vector(row["clip_embedding"])
            if vec.shape[0] != q_vec.shape[0]:
                continue
            v_norm = float(np.linalg.norm(vec))
            if v_norm > 0.0:
                vec = vec / v_norm
            sim = float(np.dot(q_vec, vec))
            scored.append((sim, row))

        if sort == "date_desc":
            scored.sort(key=lambda x: (x[1]["effective_at"], x[1]["id"]), reverse=True)
        elif sort == "date_asc":
            scored.sort(key=lambda x: (x[1]["effective_at"], x[1]["id"]))
        else:
            scored.sort(key=lambda x: (x[0], x[1]["effective_at"], x[1]["id"]), reverse=True)

        total = len(scored)
        page = scored[offset : offset + limit]
        items = [_row_to_summary(row, score=sim) for sim, row in page]
        return {
            "items": items,
            "total": total,
            "offset": offset,
            "limit": limit,
            "query": clean_q or None,
        }

    order_sql = "p.effective_at ASC, p.id ASC" if sort == "date_asc" else "p.effective_at DESC, p.id DESC"
    conn = db.get_conn()
    total_row = conn.execute(
        f"SELECT COUNT(*) AS cnt FROM photos p WHERE {where_sql}",
        params,
    ).fetchone()
    total = int(total_row["cnt"]) if total_row else 0

    rows = conn.execute(
        f"""
        SELECT p.id, p.folder_id, p.file_name, p.width, p.height,
               p.taken_at, p.effective_at, p.gps_lat, p.gps_lon,
               p.trip_cluster_id, p.scene_cluster_id, p.scene_category
        FROM photos p
        WHERE {where_sql}
        ORDER BY {order_sql}
        LIMIT ? OFFSET ?
        """,
        [*params, limit, offset],
    ).fetchall()

    items = [_row_to_summary(row) for row in rows]
    return {
        "items": items,
        "total": total,
        "offset": offset,
        "limit": limit,
        "query": None,
    }
