from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.db import Database, blob_to_vector

logger = logging.getLogger(__name__)


def compute_dhash(image_path: Path, hash_size: int = 8) -> Optional[str]:
    try:
        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            img = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            pixels = np.asarray(img, dtype=np.int16)
    except Exception as exc:
        logger.debug("Failed to compute dhash for %s: %s", image_path, exc)
        return None

    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def _resolve_image_path(photo: Any, thumbs_dir: Path) -> Optional[Path]:
    thumb_rel = photo["thumbnail_path"]
    if thumb_rel:
        thumb_path = thumbs_dir / thumb_rel
        if thumb_path.exists():
            return thumb_path
    src_path = Path(photo["file_path"])
    if src_path.exists():
        return src_path
    return None


def find_duplicate_groups(
    db: Database,
    data_dir: Path,
    *,
    clip_threshold: float = 0.96,
    max_hamming: int = 10,
) -> Dict[str, Any]:
    thumbs_dir = data_dir / "thumbnails"

    conn = db.get_conn()
    rows = conn.execute(
            """
            SELECT p.id, p.folder_id, p.file_name, p.file_path, p.file_size,
                   p.width, p.height, p.effective_at, p.thumbnail_path,
                   p.clip_embedding, p.sha256, p.favorite, h.phash
            FROM photos p
            LEFT JOIN photo_hashes h ON h.photo_id = p.id
            WHERE p.ingest_status = 'indexed'
            ORDER BY p.id ASC
            """
        ).fetchall()

    new_hashes: List[Tuple[str, int, str]] = []
    candidates: List[Dict[str, Any]] = []

    for row in rows:
        phash = row["phash"]
        if not phash:
            img_path = _resolve_image_path(row, thumbs_dir)
            if img_path is not None:
                phash = compute_dhash(img_path)
                if phash:
                    new_hashes.append((phash, row["id"], row["sha256"]))

        if not phash or row["clip_embedding"] is None:
            continue

        candidates.append(
            {
                "id": row["id"],
                "favorite": bool(row["favorite"]),
                "folder_id": row["folder_id"],
                "file_name": row["file_name"],
                "file_path": row["file_path"],
                "file_size": row["file_size"],
                "width": row["width"],
                "height": row["height"],
                "effective_at": row["effective_at"],
                "thumbnail_url": f"/api/media/thumb/{row['id']}",
                "phash": phash,
                "clip_blob": row["clip_embedding"],
            }
        )

    if new_hashes:
        with db.write_tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO photo_hashes (photo_id, phash) SELECT id, ? FROM photos WHERE id=? AND sha256=?",
                new_hashes,
            )

    n = len(candidates)
    if n < 2 or max_hamming < 0:
        return {"groups": [], "total_groups": 0, "total_duplicate_photos": 0}

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    vec_cache: Dict[int, Optional[np.ndarray]] = {}

    def _get_unit_vec(idx: int) -> Optional[np.ndarray]:
        if idx in vec_cache:
            return vec_cache[idx]
        vec = blob_to_vector(candidates[idx]["clip_blob"])
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 0.0:
            vec_cache[idx] = None
            return None
        unit = vec / norm
        vec_cache[idx] = unit
        return unit

    pair_metrics: Dict[Tuple[int, int], Tuple[float, int]] = {}
    all_64bit = all(len(c["phash"]) <= 16 for c in candidates)
    if all_64bit:
        hashes_u64 = np.array([int(c["phash"], 16) for c in candidates], dtype=np.uint64)
        for i in range(n - 1):
            dists = np.bitwise_count(hashes_u64[i + 1 :] ^ hashes_u64[i])
            hits = np.flatnonzero(dists <= max_hamming)
            if hits.size == 0:
                continue
            vi = _get_unit_vec(i)
            if vi is None:
                continue
            for off in hits:
                j = i + 1 + int(off)
                vj = _get_unit_vec(j)
                if vj is None or vi.shape[0] != vj.shape[0]:
                    continue
                sim = float(np.dot(vi, vj))
                if sim >= clip_threshold:
                    union(i, j)
                    pair_metrics[(i, j)] = (sim, int(dists[off]))
    else:
        for i in range(n):
            ci = candidates[i]
            vi = None
            for j in range(i + 1, n):
                cj = candidates[j]
                hdist = hamming_distance(ci["phash"], cj["phash"])
                if hdist > max_hamming:
                    continue
                if vi is None:
                    vi = _get_unit_vec(i)
                    if vi is None:
                        break
                vj = _get_unit_vec(j)
                if vj is None or vi.shape[0] != vj.shape[0]:
                    continue
                sim = float(np.dot(vi, vj))
                if sim >= clip_threshold:
                    union(i, j)
                    pair_metrics[(i, j)] = (sim, hdist)

    comp_map: Dict[int, List[int]] = {}
    for idx in range(n):
        root = find(idx)
        comp_map.setdefault(root, []).append(idx)

    groups: List[Dict[str, Any]] = []
    total_dup_photos = 0
    group_id = 1

    for indices in comp_map.values():
        if len(indices) < 2:
            continue

        anchor = indices[0]
        anchor_vec = _get_unit_vec(anchor)
        if anchor_vec is None:
            continue
        max_sim = 0.0
        min_hdist = max_hamming
        photos_out: List[Dict[str, Any]] = []

        for idx in indices:
            c = candidates[idx]
            if idx == anchor:
                sim_to_anchor = 1.0
                hdist_to_anchor = 0
            else:
                pair = (min(anchor, idx), max(anchor, idx))
                if pair in pair_metrics:
                    sim_to_anchor, hdist_to_anchor = pair_metrics[pair]
                else:
                    c_vec = _get_unit_vec(idx)
                    sim_to_anchor = float(np.dot(anchor_vec, c_vec)) if c_vec is not None else 0.0
                    hdist_to_anchor = hamming_distance(candidates[anchor]["phash"], c["phash"])

                max_sim = max(max_sim, sim_to_anchor)
                min_hdist = min(min_hdist, hdist_to_anchor)

            photos_out.append(
                {
                    "id": c["id"],
                    "favorite": c["favorite"],
                    "folder_id": c["folder_id"],
                    "file_name": c["file_name"],
                    "file_path": c["file_path"],
                    "file_size": c["file_size"],
                    "width": c["width"],
                    "height": c["height"],
                    "effective_at": c["effective_at"],
                    "thumbnail_url": c["thumbnail_url"],
                    "clip_similarity": round(sim_to_anchor, 4),
                    "hamming_distance": hdist_to_anchor,
                }
            )

        groups.append(
            {
                "group_id": group_id,
                "max_clip_similarity": round(max_sim, 4),
                "min_hamming_distance": min_hdist,
                "photos": photos_out,
            }
        )
        total_dup_photos += len(photos_out)
        group_id += 1

    return {
        "groups": groups,
        "total_groups": len(groups),
        "total_duplicate_photos": total_dup_photos,
    }
