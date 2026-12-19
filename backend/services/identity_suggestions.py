"""Local multi-example profile match suggestions using stored face embeddings.

Provenance note:
    Pre-V2 database rows have ``faces.embedding_model IS NULL`` because the V1
    schema did not store per-face model identifiers. Those legacy rows came from
    the default ``buffalo_s`` pipeline; therefore this module treats untagged
    rows as ``buffalo_s`` provenance and validates vector finiteness, non-zero
    norm, and dimension consistency before comparison. Rows tagged with a
    different model name or dimension are never mixed into scoring.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.db import Database

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "buffalo_s"
MAX_EXEMPLARS_PER_PROFILE = 12
MIN_BURST_CAP = 4
BURST_SIM_THRESHOLD = 0.92

# Frozen multi-example thresholds (derived from ArcFace cosine geometry, not tuned to any case)
SUPPORT_SIM_THRESHOLD = 0.42
MIN_PEAK_SIM = 0.46
MIN_COMBINED_SIM = 0.44
MIN_CONSISTENCY_SIM = 0.36
MIN_BACKGROUND_MARGIN = 0.06
RIVAL_UNRELATED_CUTOFF = 0.40
RIVAL_DOMINANCE_MARGIN = 0.08
RIVAL_MIN_SIM = 0.52


def parse_valid_embedding(
    blob: Any,
    expected_dim: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Decode and L2-normalize a stored float32 embedding blob, rejecting invalid vectors."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return None
    raw = bytes(blob)
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None
    vec = np.frombuffer(raw, dtype=np.float32).copy()
    if vec.ndim != 1 or vec.size == 0:
        return None
    if not np.all(np.isfinite(vec)):
        return None
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-6:
        return None
    if expected_dim is not None and int(vec.shape[0]) != int(expected_dim):
        return None
    return (vec / norm).astype(np.float32, copy=False)


def _face_quality(row: Any) -> float:
    det = max(0.0, float(row["det_score"]))
    area = max(
        1e-6,
        float(row["bbox_x2"] - row["bbox_x1"]) * float(row["bbox_y2"] - row["bbox_y1"]),
    )
    # Weight detection confidence and bounded square-root face size without inventing metadata
    return det * (0.65 + 0.35 * min(1.0, math.sqrt(area) / 0.18))


def _row_field(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError):
        return default


def select_profile_exemplars(
    face_rows: Sequence[Any],
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    preprocessing_version: str = "orig_v1",
    model_fingerprint: Optional[str] = None,
    max_exemplars: int = MAX_EXEMPLARS_PER_PROFILE,
) -> Tuple[np.ndarray, List[Dict[str, Any]], int]:
    """Select a deterministic, diverse set of real face exemplars for one profile.

    Returns ``(exemplar_matrix, exemplar_meta_list, embedding_dim)``.
    Burst near-duplicates (cosine >= 0.92) are capped so rare confirmed appearances
    (side angles, alternate lighting, glasses) remain represented.
    """
    best_by_photo: Dict[int, Tuple[float, Dict[str, Any], np.ndarray]] = {}
    dim_counts: Dict[int, int] = defaultdict(int)
    decoded_candidates: List[Tuple[float, Dict[str, Any], np.ndarray]] = []

    for row in face_rows:
        row_model = _row_field(row, "embedding_model") or DEFAULT_MODEL_NAME
        if row_model != model_name:
            continue
        row_preproc = _row_field(row, "preprocessing_version") or "orig_v1"
        if row_preproc != preprocessing_version:
            continue
        row_fp = _row_field(row, "embedding_fingerprint")
        if model_fingerprint and row_fp and row_fp != model_fingerprint:
            continue
        vec = parse_valid_embedding(row["embedding"])
        if vec is None:
            continue
        dim = int(vec.shape[0])
        dim_counts[dim] += 1
        quality = _face_quality(row)
        meta = {
            "id": int(row["id"]),
            "photo_id": int(row["photo_id"]),
            "det_score": float(row["det_score"]),
            "face_url": f"/api/media/face/{row['id']}",
            "thumbnail_url": f"/api/media/thumb/{row['photo_id']}" if row["thumbnail_path"] else None,
            "quality": quality,
        }
        decoded_candidates.append((quality, meta, vec))

    if not decoded_candidates:
        return np.zeros((0, 0), dtype=np.float32), [], 0

    dominant_dim = max(dim_counts.keys(), key=lambda d: (dim_counts[d], d))
    for quality, meta, vec in decoded_candidates:
        if int(vec.shape[0]) != dominant_dim:
            continue
        pid = meta["photo_id"]
        prev = best_by_photo.get(pid)
        if prev is None or (quality, -meta["id"]) > (prev[0], -prev[1]["id"]):
            best_by_photo[pid] = (quality, meta, vec)

    candidates = sorted(
        best_by_photo.values(),
        key=lambda item: (-item[0], item[1]["id"]),
    )
    if not candidates:
        return np.zeros((0, 0), dtype=np.float32), [], 0

    top_quality = max(1e-6, candidates[0][0])
    chosen_indices: List[int] = [0]
    chosen_vecs: List[np.ndarray] = [candidates[0][2]]
    max_sims = np.array(
        [float(np.dot(c[2], chosen_vecs[0])) for c in candidates],
        dtype=np.float32,
    )

    burst_count = 1
    while len(chosen_indices) < max_exemplars and len(chosen_indices) < len(candidates):
        best_idx: Optional[int] = None
        best_obj = -1e9
        best_is_distinct = False

        # Prefer distinct appearances (max_sim < BURST_SIM_THRESHOLD) first
        for idx, (quality, meta, _) in enumerate(candidates):
            if idx in chosen_indices:
                continue
            sim_to_sel = float(max_sims[idx])
            is_distinct = sim_to_sel < BURST_SIM_THRESHOLD
            if not is_distinct and burst_count >= MIN_BURST_CAP:
                continue
            diversity = 1.0 - sim_to_sel
            q_norm = quality / top_quality
            obj = (10.0 if is_distinct else 0.0) + 0.45 * q_norm + 0.55 * diversity
            if obj > best_obj or (
                obj == best_obj and best_idx is not None and meta["id"] < candidates[best_idx][1]["id"]
            ):
                best_obj = obj
                best_idx = idx
                best_is_distinct = is_distinct

        if best_idx is None:
            break

        chosen_indices.append(best_idx)
        new_vec = candidates[best_idx][2]
        chosen_vecs.append(new_vec)
        if not best_is_distinct:
            burst_count += 1
        new_sims = np.array([float(np.dot(c[2], new_vec)) for c in candidates], dtype=np.float32)
        max_sims = np.maximum(max_sims, new_sims)

    matrix = np.vstack(chosen_vecs).astype(np.float32, copy=False)
    metas = [candidates[i][1] for i in chosen_indices]
    return matrix, metas, dominant_dim


@dataclass
class ProfileEntry:
    person_id: int
    name: str
    is_user_named: bool
    avatar_url: Optional[str]
    face_count: int
    photo_count: int
    identity_id: Optional[str]
    exemplars: np.ndarray
    exemplar_metas: List[Dict[str, Any]]
    centroid: Optional[np.ndarray]
    dim: int


@dataclass
class ProfileIndexSnapshot:
    membership_version: int
    model_name: str
    profiles: Dict[int, ProfileEntry]
    co_occurring: Dict[int, Set[int]]
    rejected_pairs: Set[Tuple[str, str]]
    suggestions_by_person: Dict[Tuple[int, int], List[Dict[str, Any]]]
    built_at_ms: float
    review_pairs: Optional[List[Dict[str, Any]]] = None

    def estimated_memory_bytes(self) -> int:
        total = 0
        for p in self.profiles.values():
            total += int(p.exemplars.nbytes)
            if p.centroid is not None:
                total += int(p.centroid.nbytes)
        return total


class SuggestionCache:
    """Thread-safe versioned cache for bounded profile exemplars and suggestion lists."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.review_lock = threading.Lock()
        self._snapshot: Optional[ProfileIndexSnapshot] = None

    def invalidate(self) -> None:
        with self._lock:
            self._snapshot = None

    def get_or_build_snapshot(
        self,
        db: Database,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> ProfileIndexSnapshot:
        version = db.get_membership_version()
        with self._lock:
            if (
                self._snapshot is not None
                and self._snapshot.membership_version == version
                and self._snapshot.model_name == model_name
            ):
                return self._snapshot

        snapshot = _build_profile_index_snapshot(db, version, model_name)
        with self._lock:
            # Only install if version didn't race ahead while building
            if db.get_membership_version() == snapshot.membership_version:
                self._snapshot = snapshot
            return snapshot


_DEFAULT_SUGGESTION_CACHE = SuggestionCache()


def _build_profile_index_snapshot(
    db: Database,
    version: int,
    model_name: str,
) -> ProfileIndexSnapshot:
    conn = db.get_conn()
    cluster_rows = conn.execute(
        """
        SELECT id, name, is_user_named, avatar_path, face_count, photo_count
        FROM person_clusters
        ORDER BY id ASC
        """
    ).fetchall()

    has_space_cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(faces)").fetchall()
    } >= {"embedding_fingerprint", "preprocessing_version"}
    extra_cols = (
        ", f.embedding_fingerprint, f.preprocessing_version"
        if has_space_cols
        else ""
    )
    face_rows = conn.execute(
        f"""
        SELECT f.id, f.photo_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               f.det_score, f.embedding, f.embedding_model, f.person_cluster_id,
               p.thumbnail_path{extra_cols}
        FROM faces f
        JOIN photos p ON p.id = f.photo_id
        WHERE p.ingest_status = 'indexed'
          AND f.person_cluster_id IS NOT NULL
          AND NOT EXISTS (
              SELECT 1 FROM face_overrides fo WHERE fo.face_id = f.id AND fo.removed = 1
          )
        ORDER BY f.id ASC
        """
    ).fetchall()

    faces_by_pid: Dict[int, List[Any]] = defaultdict(list)
    for r in face_rows:
        faces_by_pid[int(r["person_cluster_id"])].append(r)

    ident_rows = conn.execute(
        """
        SELECT f.person_cluster_id, ia.identity_id, COUNT(*) AS cnt
        FROM identity_anchors ia
        JOIN faces f ON f.id = ia.face_id
        WHERE f.person_cluster_id IS NOT NULL
        GROUP BY f.person_cluster_id, ia.identity_id
        ORDER BY cnt DESC, ia.identity_id ASC
        """
    ).fetchall()
    ident_by_pid: Dict[int, str] = {}
    for r in ident_rows:
        pid = int(r["person_cluster_id"])
        if pid not in ident_by_pid:
            ident_by_pid[pid] = str(r["identity_id"])

    co_occurring: Dict[int, Set[int]] = defaultdict(set)
    co_rows = conn.execute(
        """
        SELECT DISTINCT f1.person_cluster_id AS pid_a, f2.person_cluster_id AS pid_b
        FROM faces f1
        JOIN faces f2 ON f1.photo_id = f2.photo_id
        WHERE f1.person_cluster_id IS NOT NULL
          AND f2.person_cluster_id IS NOT NULL
          AND f1.person_cluster_id < f2.person_cluster_id
        """
    ).fetchall()
    for r in co_rows:
        a, b = int(r["pid_a"]), int(r["pid_b"])
        co_occurring[a].add(b)
        co_occurring[b].add(a)

    rejected_pairs: Set[Tuple[str, str]] = set()
    rej_rows = conn.execute(
        "SELECT identity_a, identity_b FROM person_pair_rejections"
    ).fetchall()
    for r in rej_rows:
        ia, ib = str(r["identity_a"]), str(r["identity_b"])
        rejected_pairs.add((min(ia, ib), max(ia, ib)))

    profiles: Dict[int, ProfileEntry] = {}
    for c in cluster_rows:
        pid = int(c["id"])
        p_faces = faces_by_pid.get(pid, [])
        exemplars, metas, dim = select_profile_exemplars(
            p_faces,
            model_name=model_name,
            max_exemplars=MAX_EXEMPLARS_PER_PROFILE,
        )
        centroid = None
        if exemplars.shape[0] > 0:
            # Compute normalized centroid over all valid faces of same model, preprocessing & dim
            all_valid = []
            for fr in p_faces:
                row_model = _row_field(fr, "embedding_model") or DEFAULT_MODEL_NAME
                row_preproc = _row_field(fr, "preprocessing_version") or "orig_v1"
                if row_model != model_name or row_preproc != "orig_v1":
                    continue
                v = parse_valid_embedding(fr["embedding"], expected_dim=dim)
                if v is not None:
                    all_valid.append(v)
            if all_valid:
                mean_v = np.mean(np.vstack(all_valid), axis=0)
                m_norm = float(np.linalg.norm(mean_v))
                if m_norm > 1e-6:
                    centroid = (mean_v / m_norm).astype(np.float32, copy=False)

        profiles[pid] = ProfileEntry(
            person_id=pid,
            name=str(c["name"]),
            is_user_named=bool(c["is_user_named"]),
            avatar_url=f"/api/media/avatar/{pid}" if c["avatar_path"] else None,
            face_count=int(c["face_count"]),
            photo_count=int(c["photo_count"]),
            identity_id=ident_by_pid.get(pid),
            exemplars=exemplars,
            exemplar_metas=metas,
            centroid=centroid,
            dim=dim,
        )

    return ProfileIndexSnapshot(
        membership_version=version,
        model_name=model_name,
        profiles=profiles,
        co_occurring=co_occurring,
        rejected_pairs=rejected_pairs,
        suggestions_by_person={},
        built_at_ms=time.perf_counter() * 1000.0,
    )


def _pair_is_rejected(snapshot: ProfileIndexSnapshot, p1: ProfileEntry, p2: ProfileEntry) -> bool:
    if not p1.identity_id or not p2.identity_id:
        return False
    pair = (min(p1.identity_id, p2.identity_id), max(p1.identity_id, p2.identity_id))
    return pair in snapshot.rejected_pairs


def _score_profile_pair(
    q: ProfileEntry,
    c: ProfileEntry,
) -> Optional[Dict[str, Any]]:
    if q.exemplars.shape[0] == 0 or c.exemplars.shape[0] == 0 or q.dim != c.dim:
        return None
    sim_mat = q.exemplars @ c.exemplars.T
    m, n = sim_mat.shape
    f_vec = sim_mat.max(axis=1)  # Q -> C
    r_vec = sim_mat.max(axis=0)  # C -> Q

    if m <= n:
        small_vec, large_vec = f_vec, r_vec
    else:
        small_vec, large_vec = r_vec, f_vec

    max_sim = float(sim_mat.max())
    small_mean = float(np.mean(small_vec))
    small_min = float(np.min(small_vec))
    small_p25 = float(np.percentile(small_vec, 25)) if len(small_vec) >= 4 else small_min
    k_large = min(len(large_vec), max(2, len(small_vec)))
    large_top_k = float(np.mean(np.sort(large_vec)[-k_large:]))

    support_small = int(np.sum(small_vec >= SUPPORT_SIM_THRESHOLD))
    support_large = int(np.sum(large_vec >= SUPPORT_SIM_THRESHOLD))

    combined_sim = (
        0.40 * small_mean
        + 0.25 * large_top_k
        + 0.20 * small_p25
        + 0.15 * max_sim
    )

    return {
        "combined_sim": float(combined_sim),
        "max_sim": max_sim,
        "small_mean": small_mean,
        "small_min": small_min,
        "small_p25": small_p25,
        "large_top_k": large_top_k,
        "support_small": support_small,
        "support_large": support_large,
        "small_len": len(small_vec),
        "large_len": len(large_vec),
        "f_vec": f_vec,
        "r_vec": r_vec,
    }


def _passes_evidence_gate(metrics: Dict[str, Any]) -> bool:
    if metrics["max_sim"] < MIN_PEAK_SIM:
        return False
    if metrics["combined_sim"] < MIN_COMBINED_SIM:
        return False
    if metrics["small_p25"] < MIN_CONSISTENCY_SIM:
        return False
    if metrics["small_len"] == 2 and (metrics["small_min"] < MIN_CONSISTENCY_SIM or metrics["support_small"] < 2):
        return False
    if metrics["support_small"] < 2 or metrics["support_large"] < 1:
        return False
    return True


def _build_reason_text(metrics: Dict[str, Any], q: ProfileEntry, c: ProfileEntry) -> str:
    support_c = int(np.sum(metrics["r_vec"] >= SUPPORT_SIM_THRESHOLD))
    support_q = int(np.sum(metrics["f_vec"] >= SUPPORT_SIM_THRESHOLD))
    peak = metrics["max_sim"]
    comb = metrics["combined_sim"]
    return (
        f"Matches across {support_c} of {len(metrics['r_vec'])} sample "
        f"{'photo' if len(metrics['r_vec']) == 1 else 'photos'} in {c.name} and "
        f"{support_q} appearance{'s' if support_q != 1 else ''} in {q.name} "
        f"(cosine similarity {comb:.2f}, peak {peak:.2f})"
    )


def _evaluate_candidates_for_profile(
    snapshot: ProfileIndexSnapshot,
    person_id: int,
    *,
    dismissed_ids: Optional[Set[int]] = None,
    collect_diagnostics: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    """Run the V2 multi-example scoring and gates, optionally collecting per-candidate diagnostics."""
    q = snapshot.profiles.get(person_id)
    diag: Dict[int, Dict[str, Any]] = {}
    if q is None or q.exemplars.shape[0] == 0:
        if collect_diagnostics:
            reason = "query_missing" if q is None else "invalid_or_incompatible_vectors"
            for cand_pid, c in snapshot.profiles.items():
                if cand_pid == person_id:
                    continue
                diag[cand_pid] = {
                    "candidate_id": cand_pid,
                    "candidate_name": c.name,
                    "candidate_photo_count": c.photo_count,
                    "candidate_face_count": c.face_count,
                    "first_exclusion": reason,
                    "metrics": None,
                }
        return [], diag

    dismissed = dismissed_ids or set()
    co_pids = snapshot.co_occurring.get(person_id, set())
    all_raw: List[Tuple[ProfileEntry, Dict[str, Any]]] = []
    pre_excluded: Dict[int, str] = {}
    diag_metrics: Dict[int, Optional[Dict[str, Any]]] = {}

    for cand_pid, c in snapshot.profiles.items():
        if cand_pid == person_id:
            continue
        metrics = _score_profile_pair(q, c)
        diag_metrics[cand_pid] = (
            {
                "combined_sim": round(float(metrics["combined_sim"]), 4),
                "max_sim": round(float(metrics["max_sim"]), 4),
                "small_mean": round(float(metrics["small_mean"]), 4),
                "small_min": round(float(metrics["small_min"]), 4),
                "small_p25": round(float(metrics["small_p25"]), 4),
                "large_top_k": round(float(metrics["large_top_k"]), 4),
                "support_small": int(metrics["support_small"]),
                "support_large": int(metrics["support_large"]),
                "small_len": int(metrics["small_len"]),
                "large_len": int(metrics["large_len"]),
            }
            if metrics is not None
            else None
        )
        if metrics is None:
            pre_excluded[cand_pid] = "invalid_or_incompatible_vectors"
            continue
        if metrics["small_len"] < 2:
            pre_excluded[cand_pid] = "insufficient_examples"
            if cand_pid not in co_pids and not _pair_is_rejected(snapshot, q, c):
                all_raw.append((c, metrics))
            continue
        if cand_pid in co_pids:
            pre_excluded[cand_pid] = "same_photo_conflict"
            continue
        if _pair_is_rejected(snapshot, q, c):
            pre_excluded[cand_pid] = "prior_rejection"
            continue
        all_raw.append((c, metrics))

    if not all_raw:
        if collect_diagnostics:
            for cand_pid, c in snapshot.profiles.items():
                if cand_pid == person_id:
                    continue
                diag[cand_pid] = {
                    "candidate_id": cand_pid,
                    "candidate_name": c.name,
                    "candidate_photo_count": c.photo_count,
                    "candidate_face_count": c.face_count,
                    "first_exclusion": pre_excluded.get(cand_pid, "no_eligible_candidates"),
                    "metrics": diag_metrics.get(cand_pid),
                }
        return [], diag

    all_scores = np.array([m["combined_sim"] for _, m in all_raw], dtype=np.float32)
    bg_median = float(np.median(all_scores))

    passing: List[Tuple[ProfileEntry, Dict[str, Any]]] = []
    raw_by_pid: Dict[int, Dict[str, Any]] = {c.person_id: m for c, m in all_raw}
    gate_reason: Dict[int, str] = dict(pre_excluded)

    for c, metrics in all_raw:
        pid = c.person_id
        if pid in gate_reason:
            continue
        if metrics["max_sim"] < MIN_PEAK_SIM:
            gate_reason[pid] = "peak_similarity_below_threshold"
            continue
        if metrics["combined_sim"] < MIN_COMBINED_SIM:
            gate_reason[pid] = "combined_score_threshold"
            continue
        if not _passes_evidence_gate(metrics):
            gate_reason[pid] = "consistency_or_support_failure"
            continue
        if len(all_scores) >= 4 and (metrics["combined_sim"] - bg_median) < MIN_BACKGROUND_MARGIN:
            gate_reason[pid] = "background_margin"
            continue
        passing.append((c, metrics))

    passing.sort(
        key=lambda item: (
            -item[1]["combined_sim"],
            -item[1]["max_sim"],
            -item[0].photo_count,
            item[0].person_id,
        )
    )

    pre_rival_ranks: Dict[int, int] = {
        c.person_id: idx + 1 for idx, (c, _) in enumerate(passing)
    }
    for c, _ in passing[15:]:
        gate_reason.setdefault(c.person_id, "candidate_pool_truncation")

    # Check margin over unrelated competing identities on bounded top pool
    verified: List[Dict[str, Any]] = []
    rival_info: Dict[int, Dict[str, Any]] = {}
    for c, metrics in passing[:15]:
        c_co = snapshot.co_occurring.get(c.person_id, set())
        suppressed_by_rival = False
        suppressing_rival: Optional[Dict[str, Any]] = None
        for rival_pid, rival in snapshot.profiles.items():
            if rival_pid in (person_id, c.person_id) or rival_pid in c_co:
                continue
            if _pair_is_rejected(snapshot, c, rival):
                continue
            q_to_rival = raw_by_pid.get(rival_pid)
            if q_to_rival is not None and q_to_rival["combined_sim"] >= RIVAL_UNRELATED_CUTOFF:
                # Rival itself resembles Q, so it may be another fragment of the same person
                continue
            c_to_rival = _score_profile_pair(c, rival)
            if c_to_rival is None or not _passes_evidence_gate(c_to_rival):
                continue
            if (
                c_to_rival["combined_sim"] >= RIVAL_MIN_SIM
                and (c_to_rival["combined_sim"] - metrics["combined_sim"]) > RIVAL_DOMINANCE_MARGIN
            ):
                suppressed_by_rival = True
                suppressing_rival = {
                    "rival_person_id": rival_pid,
                    "rival_name": rival.name,
                    "rival_combined_sim": round(float(c_to_rival["combined_sim"]), 4),
                    "margin": round(float(c_to_rival["combined_sim"] - metrics["combined_sim"]), 4),
                }
                break

        if suppressed_by_rival:
            gate_reason[c.person_id] = "rival_suppression"
            if suppressing_rival:
                rival_info[c.person_id] = suppressing_rival
            continue

        # Order sample faces by highest bidirectional similarity so matching appearances appear first
        q_order = np.argsort(-metrics["f_vec"])[:4]
        c_order = np.argsort(-metrics["r_vec"])[:4]
        q_samples = [
            {
                "id": q.exemplar_metas[int(i)]["id"],
                "photo_id": q.exemplar_metas[int(i)]["photo_id"],
                "det_score": q.exemplar_metas[int(i)]["det_score"],
                "face_url": q.exemplar_metas[int(i)]["face_url"],
                "thumbnail_url": q.exemplar_metas[int(i)]["thumbnail_url"],
            }
            for i in q_order
        ]
        c_samples = [
            {
                "id": c.exemplar_metas[int(i)]["id"],
                "photo_id": c.exemplar_metas[int(i)]["photo_id"],
                "det_score": c.exemplar_metas[int(i)]["det_score"],
                "face_url": c.exemplar_metas[int(i)]["face_url"],
                "thumbnail_url": c.exemplar_metas[int(i)]["thumbnail_url"],
            }
            for i in c_order
        ]

        verified.append(
            {
                "person_id": c.person_id,
                "name": c.name,
                "is_user_named": c.is_user_named,
                "avatar_url": c.avatar_url,
                "face_count": c.face_count,
                "photo_count": c.photo_count,
                "similarity": round(float(metrics["combined_sim"]), 4),
                "peak_similarity": round(float(metrics["max_sim"]), 4),
                "support_photos": int(np.sum(metrics["r_vec"] >= SUPPORT_SIM_THRESHOLD)),
                "reason": _build_reason_text(metrics, q, c),
                "target_sample_faces": q_samples,
                "candidate_sample_faces": c_samples,
            }
        )

    if collect_diagnostics:
        verified_rank_all: Dict[int, int] = {
            item["person_id"]: idx + 1 for idx, item in enumerate(verified)
        }
        visible_verified = [item for item in verified if item["person_id"] not in dismissed]
        visible_rank: Dict[int, int] = {
            item["person_id"]: idx + 1 for idx, item in enumerate(visible_verified)
        }
        for cand_pid, c in snapshot.profiles.items():
            if cand_pid == person_id:
                continue
            reason = gate_reason.get(cand_pid)
            if reason is None:
                if cand_pid in dismissed:
                    reason = "temporary_dismissal"
                elif visible_rank.get(cand_pid, 999) <= 5:
                    reason = "surfaced"
                else:
                    reason = "top_five_cutoff"
            diag[cand_pid] = {
                "candidate_id": cand_pid,
                "candidate_name": c.name,
                "candidate_photo_count": c.photo_count,
                "candidate_face_count": c.face_count,
                "first_exclusion": reason,
                "dismissed": cand_pid in dismissed,
                "bg_median": round(bg_median, 4),
                "bg_margin": (
                    round(float(diag_metrics[cand_pid]["combined_sim"] - bg_median), 4)
                    if diag_metrics.get(cand_pid) is not None
                    else None
                ),
                "pre_rival_rank": pre_rival_ranks.get(cand_pid),
                "verified_rank": verified_rank_all.get(cand_pid),
                "visible_rank": visible_rank.get(cand_pid),
                "rival_info": rival_info.get(cand_pid),
                "metrics": diag_metrics.get(cand_pid),
            }

    return verified, diag


def _rank_candidates_for_profile(
    snapshot: ProfileIndexSnapshot,
    person_id: int,
) -> List[Dict[str, Any]]:
    verified, _ = _evaluate_candidates_for_profile(snapshot, person_id)
    return verified


def _review_neighborhoods(snapshot: ProfileIndexSnapshot):
    """Bound the automatic pass. Manual Find matches still searches every profile."""
    spaces: Dict[int, List[ProfileEntry]] = defaultdict(list)
    for profile in snapshot.profiles.values():
        if profile.centroid is not None and len(profile.exemplars) >= 2:
            spaces[profile.dim].append(profile)
    for profiles in spaces.values():
        if len(profiles) <= 64:
            for profile in profiles:
                yield profile, snapshot
            continue
        centers = np.stack([p.centroid for p in profiles])
        # Only retain a block of similarities, even for thousands of people.
        for start in range(0, len(profiles), 128):
            scores = centers[start:start + 128] @ centers.T
            for i, row in enumerate(scores, start):
                row[i] = -np.inf
                if row.max() < 0.20:
                    continue
                near = np.argsort(-row, kind="stable")[:24]
                pool = {profiles[j].person_id: profiles[j] for j in near}
                pool[profiles[i].person_id] = profiles[i]
                yield profiles[i], replace(snapshot, profiles=pool)


def _rank_review_pairs(snapshot: ProfileIndexSnapshot) -> List[Dict[str, Any]]:
    pairs = {}
    for target, neighborhood in _review_neighborhoods(snapshot):
        for match in _rank_candidates_for_profile(neighborhood, target.person_id):
            other = snapshot.profiles[match["person_id"]]
            # Prefer the user's name, then the larger album, as merge destination.
            if (target.is_user_named, target.photo_count, -target.person_id) < (
                other.is_user_named, other.photo_count, -other.person_id
            ):
                continue
            if match["support_photos"] < 2:
                continue
            pairs[target.person_id, other.person_id] = {
                "target_id": target.person_id,
                "candidate_id": other.person_id,
                "target_face": match["target_sample_faces"][0]["face_url"],
                "candidate_face": match["candidate_sample_faces"][0]["face_url"],
                "similarity": match["similarity"],
            }
    return sorted(pairs.values(), key=lambda p: (-p["similarity"], p["target_id"], p["candidate_id"]))


def get_review_pairs(db: Database, cache: SuggestionCache, model_name: str, minimum: int):
    with cache.review_lock:
        snapshot = cache.get_or_build_snapshot(db, model_name=model_name)
        if snapshot.review_pairs is None:
            snapshot.review_pairs = _rank_review_pairs(snapshot)
    # Later does not bump the membership version. Always re-read it, in either direction.
    snoozed = {frozenset(row) for row in db.get_conn().execute(
        "SELECT source_person_id, candidate_person_id FROM person_suggestion_dismissals"
    )}
    items = []
    for pair in snapshot.review_pairs:
        target = snapshot.profiles[pair["target_id"]]
        if not target.is_user_named and target.photo_count < minimum:
            continue
        if frozenset((target.person_id, pair["candidate_id"])) in snoozed:
            continue
        items.append(pair)
        if len(items) == 12:
            break
    return {"membership_version": snapshot.membership_version, "items": items}


def get_profile_suggestions(
    db: Database,
    person_id: int,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    limit: int = 5,
    include_dismissed: bool = False,
    cache: Optional[SuggestionCache] = None,
) -> Optional[Dict[str, Any]]:
    """Compute or retrieve cached match suggestions for a selected person profile."""
    started = time.perf_counter()
    target_cache = cache or _DEFAULT_SUGGESTION_CACHE
    snapshot = target_cache.get_or_build_snapshot(db, model_name=model_name)
    q = snapshot.profiles.get(int(person_id))
    if q is None:
        return None

    cache_key = (int(person_id), int(limit))
    with target_cache._lock:
        cached_ranked = snapshot.suggestions_by_person.get((int(person_id), MAX_EXEMPLARS_PER_PROFILE))

    if cached_ranked is None:
        cached_ranked = _rank_candidates_for_profile(snapshot, int(person_id))
        with target_cache._lock:
            snapshot.suggestions_by_person[(int(person_id), MAX_EXEMPLARS_PER_PROFILE)] = cached_ranked

    conn = db.get_conn()
    dismissed_rows = conn.execute(
        "SELECT candidate_person_id FROM person_suggestion_dismissals WHERE source_person_id = ?",
        (int(person_id),),
    ).fetchall()
    dismissed_ids = {int(r["candidate_person_id"]) for r in dismissed_rows}

    if include_dismissed:
        filtered = list(cached_ranked)
        dismissed_count = sum(1 for item in cached_ranked if item["person_id"] in dismissed_ids)
    else:
        filtered = [item for item in cached_ranked if item["person_id"] not in dismissed_ids]
        dismissed_count = len(cached_ranked) - len(filtered)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "person_id": q.person_id,
        "person_name": q.name,
        "membership_version": snapshot.membership_version,
        "model_name": snapshot.model_name,
        "candidates": filtered[: max(1, int(limit))],
        "dismissed_count": dismissed_count,
        "latency_ms": round(elapsed_ms, 3),
        "cache_memory_bytes": snapshot.estimated_memory_bytes(),
    }


def score_centroid_baseline(
    db: Database,
    person_id: int,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    cache: Optional[SuggestionCache] = None,
) -> List[Dict[str, Any]]:
    """Simple centroid cosine-similarity baseline for benchmarking against multi-example scoring."""
    target_cache = cache or _DEFAULT_SUGGESTION_CACHE
    snapshot = target_cache.get_or_build_snapshot(db, model_name=model_name)
    q = snapshot.profiles.get(int(person_id))
    if q is None or q.centroid is None:
        return []

    co_pids = snapshot.co_occurring.get(int(person_id), set())
    out: List[Dict[str, Any]] = []
    for cand_pid, c in snapshot.profiles.items():
        if cand_pid == int(person_id) or cand_pid in co_pids:
            continue
        if _pair_is_rejected(snapshot, q, c):
            continue
        if c.centroid is None or c.dim != q.dim:
            continue
        sim = float(np.dot(q.centroid, c.centroid))
        out.append(
            {
                "person_id": cand_pid,
                "name": c.name,
                "photo_count": c.photo_count,
                "similarity": round(sim, 4),
            }
        )
    out.sort(key=lambda item: (-item["similarity"], item["person_id"]))
    return out
