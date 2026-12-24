"""Build the gallery's collapsed view from the standalone verifier with persistent corrections."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import inspect
import json
import logging
import os
from pathlib import Path
import stat as stat_mod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
from PIL import Image

from backend.db import utc_now_iso

log = logging.getLogger(__name__)


class EvidenceCacheMissError(RuntimeError):
    """Raised when cached_evidence_only=True and stack pair evidence is missing."""


def _parse_captured_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _stat_regular_file(path: Path) -> Optional[os.stat_result]:
    try:
        st = path.stat()
    except OSError:
        return None
    return st if stat_mod.S_ISREG(st.st_mode) else None


def _stat_matches_row(st: Optional[os.stat_result], row: Any) -> bool:
    if st is None:
        return False
    file_size = row["file_size"]
    mtime_ns = row["mtime_ns"]
    return (
        file_size is not None
        and mtime_ns is not None
        and int(st.st_size) == int(file_size)
        and int(st.st_mtime_ns) == int(mtime_ns)
    )


def photo_key(file_path: str, file_sha256: str) -> str:
    return sha256(f"{file_path}\0{file_sha256}".encode()).hexdigest()


def _rows(conn):
    return conn.execute(
        """SELECT id,file_path,sha256,width,height,thumbnail_path,file_size,mtime_ns,captured_iso
        FROM photos WHERE ingest_status='indexed' ORDER BY id"""
    ).fetchall()


def _core_row_tuples(rows: Sequence[Any]) -> List[Tuple[Any, ...]]:
    return [
        (r["id"], r["file_path"], r["sha256"], r["width"], r["height"], r["thumbnail_path"])
        for r in rows
    ]


def _load_active_stack_overrides(conn) -> Tuple[List[Any], str]:
    from lumina_grouping.cluster import Override

    rows = conn.execute(
        """
        SELECT id, sequence, action, member_keys_json, group_type
        FROM stack_overrides
        WHERE undone_at IS NULL
        ORDER BY sequence ASC, id ASC
        """
    ).fetchall()
    actions: List[Override] = []
    sig_parts: List[Tuple[Any, ...]] = []
    for r in rows:
        action = str(r["action"])
        keys = [str(k) for k in json.loads(r["member_keys_json"])]
        gtype = r["group_type"]
        sig_parts.append((int(r["id"]), int(r["sequence"]), action, tuple(keys), gtype))
        if action == "split_pair" and len(keys) >= 2:
            actions.append(Override("split_pair", tuple(sorted((keys[0], keys[1])))))
        elif action == "remove_outlier" and len(keys) >= 2:
            outlier = keys[0]
            for other in keys[1:]:
                if outlier != other:
                    actions.append(Override("split_pair", tuple(sorted((outlier, other)))))
        elif action == "merge_groups" and len(keys) >= 2:
            actions.append(Override("merge_groups", tuple(sorted(set(keys))), gtype or "similar_stack"))
    return actions, sha256(repr(sig_parts).encode()).hexdigest()


def _serialize_evidence(evidence: Dict[Tuple[str, str], Any]) -> List[Tuple[str, str, str]]:
    out = []
    for (lk, rk), ev in sorted(evidence.items()):
        out.append((lk, rk, json.dumps(asdict(ev), sort_keys=True)))
    return out


def _deserialize_evidence(rows: Sequence[Any]) -> Dict[Tuple[str, str], Any]:
    from lumina_grouping.rules import Evidence

    evidence: Dict[Tuple[str, str], Evidence] = {}
    for r in rows:
        payload = json.loads(r["evidence_json"])
        ev = Evidence(**payload)
        evidence[(str(r["left_key"]), str(r["right_key"]))] = ev
    return evidence


def _group_reason(group: Any, evidence: Dict[Tuple[str, str], Any]) -> str:
    if getattr(group, "origin", "algorithm") == "user":
        return "Manually combined by user"
    if group.group_type == "exact":
        return "Exact binary copies (identical SHA-256)"
    members = sorted(group.member_ids)
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            ev = evidence.get((members[i], members[j]))
            if ev is None:
                continue
            if group.group_type == "near_duplicate":
                return f"Edited copy ({ev.reason})"
            if ev.time_delta_sec is not None and ev.dino_cosine is not None and ev.siglip_cosine is not None:
                return (
                    f"Similar shots within {round(ev.time_delta_sec)}s "
                    f"(DINO {ev.dino_cosine:.2f}, SigLIP {ev.siglip_cosine:.2f})"
                )
            return str(ev.reason)
    return "Verified similar stack"


def _analyse_incremental(
    photos,
    weights: Path,
    device: str,
    policy,
    forced,
    progress,
    cache,
    feature_version: str,
    geom_version: str,
    metrics: Dict[str, int],
):
    from collections import defaultdict
    from functools import lru_cache
    from itertools import product
    from lumina_grouping import features
    from lumina_grouping.cluster import pairs
    from lumina_grouping.engine import _time_candidates
    from lumina_grouping.geometry import Geometry, describe, verify
    from lumina_grouping.rules import AUTO, NEAR, decide, measure

    by_id = {photo.id: photo for photo in photos}
    by_hash = defaultdict(list)
    for photo in photos:
        by_hash[photo.sha256].append(photo)
    unique = [items[0] for items in by_hash.values() if not items[0].error]
    progress(f"{len(photos)} files, {len(unique)} distinct decodable images")

    vectors = {}
    missing_unique = []
    if len(unique) > 1:
        for p in unique:
            cached_feat = cache.get_grouping_features(p.sha256, feature_version)
            if cached_feat is not None:
                vectors[p.sha256] = cached_feat
                metrics["feature_cache_hits"] += 1
            else:
                missing_unique.append(p)
        if missing_unique:
            extract_kwargs: Dict[str, Any] = {}
            try:
                extract_params = inspect.signature(features.extract).parameters
            except (TypeError, ValueError):
                extract_params = {}
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in extract_params.values()
            )
            if has_var_kw or "deterministic" in extract_params:
                extract_kwargs["deterministic"] = False
            if has_var_kw or "batch_size" in extract_params:
                extract_kwargs["batch_size"] = 16 if device == "cuda" else 8
            extracted = features.extract(
                missing_unique, Path(), weights, device, progress, **extract_kwargs
            )
            metrics["feature_model_calls"] += len(missing_unique)
            for sha, feat in extracted.items():
                vectors[sha] = feat
                cache.put_grouping_features(sha, feature_version, feat)

    evidence = {}
    for copies in by_hash.values():
        for a, b in pairs(p.id for p in copies):
            e = measure(by_id[a], by_id[b], None, None, Geometry())
            evidence[e.key] = decide(e, policy)

    @lru_cache(maxsize=128)
    def local(key: str):
        return describe(Path(by_hash[key][0].path))

    candidates = set(features.candidates(vectors, policy.top_k, policy.hash_radius))
    candidates.update(_time_candidates(unique, policy.stack_seconds))
    for group in forced:
        for a, b in pairs(group.member_ids):
            left, right = by_id[a].sha256, by_id[b].sha256
            if left != right:
                candidates.add(tuple(sorted((left, right))))

    neighbours = defaultdict(set)

    def check(a: str, b: str) -> None:
        x, y = vectors.get(a), vectors.get(b)
        if x and y:
            geometry = cache.get_grouping_geometry(a, b, geom_version)
            if geometry is not None:
                metrics["geometry_cache_hits"] += 1
            else:
                geometry = verify(local(a), local(b))
                metrics["geometry_verify_calls"] += 1
                cache.put_grouping_geometry(a, b, geom_version, geometry)
        else:
            geometry = Geometry()
        for left, right in product(by_hash[a], by_hash[b]):
            e = decide(measure(left, right, x, y, geometry), policy)
            evidence[e.key] = e
            if e.decision == AUTO and e.predicted_type == NEAR:
                neighbours[a].add(b)
                neighbours[b].add(a)

    progress(f"Verifying {len(candidates)} candidate pairs")
    try:
        for i, (a, b) in enumerate(sorted(candidates), 1):
            check(a, b)
            if i % 250 == 0:
                progress(f"Verified {i}/{len(candidates)}")
        extra = {
            link
            for adjacent in neighbours.values()
            for link in pairs(adjacent)
            if link not in candidates
        }
        if extra:
            progress(f"Checking {len(extra)} missing edit-family edges")
        for a, b in sorted(extra):
            check(a, b)
    finally:
        local.cache_clear()
    return evidence


def rebuild(
    db,
    data,
    prefer_gpu,
    progress,
    *,
    force_recluster_from_cache: bool = False,
    cached_evidence_only: bool = False,
    metrics_out: Optional[Dict[str, int]] = None,
    cache_store: Optional[Any] = None,
):
    from backend.services.cache_store import PersistentCacheStore
    from lumina_grouping.catalog import Photo, _timestamp, digest
    from lumina_grouping.cluster import constraints
    from lumina_grouping.engine import cluster, DEFAULT_POLICY, AUTO, DINO, SIGLIP
    from lumina_grouping.rules import REVIEW

    metrics: Dict[str, int] = {
        "snapshot_hit": 0,
        "evidence_cache_hit": 0,
        "feature_cache_hits": 0,
        "feature_model_calls": 0,
        "geometry_cache_hits": 0,
        "geometry_verify_calls": 0,
        "timestamp_disk_opens": 0,
        "digest_checks": 0,
    }
    weights = Path(os.environ.get("GALLERY_GROUPING_WEIGHTS", data / "grouping" / "weights"))
    full = all((weights / model.filename).is_file() for model in (DINO, SIGLIP))
    conn = db.get_conn()
    rows = _rows(conn)
    core_rows = _core_row_tuples(rows)
    version = f"2:{DEFAULT_POLICY}:{full}:{DINO.sha256}:{SIGLIP.sha256}"
    lib_sig = sha256((version + repr(core_rows)).encode()).hexdigest()
    actions, overrides_sig = _load_active_stack_overrides(conn)
    full_sig = sha256(f"{lib_sig}|{overrides_sig}".encode()).hexdigest()

    if not force_recluster_from_cache and conn.execute(
        "SELECT 1 FROM stack_snapshot WHERE signature=?", (full_sig,)
    ).fetchone():
        metrics["snapshot_hit"] = 1
        if metrics_out is not None:
            metrics_out.update(metrics)
        return full

    offline_photo_meta: Dict[int, Optional[str]] = {
        int(r[0]): r[1]
        for r in conn.execute(
            "SELECT p.id, p.taken_at FROM photos p JOIN folders f ON f.id = p.folder_id WHERE f.status = 'offline'"
        ).fetchall()
    }
    photos, lookup = [], {}
    stat_by_key: Dict[str, Optional[os.stat_result]] = {}
    for row in rows:
        path = Path(row["file_path"])
        pid = int(row["id"])
        st = _stat_regular_file(path)
        is_offline = (st is None) and (pid in offline_photo_meta)
        if st is None and not is_offline:
            continue
        key = photo_key(row["file_path"], row["sha256"])
        lookup[key] = row
        stat_by_key[key] = st

    cached_ev_rows = conn.execute(
        "SELECT left_key, right_key, evidence_json FROM stack_pair_evidence WHERE library_signature = ?",
        (lib_sig,),
    ).fetchall()

    backfill_captured: List[Tuple[str, int, str]] = []
    evidence = None
    if cached_ev_rows:
        evidence = _deserialize_evidence(cached_ev_rows)
        metrics["evidence_cache_hit"] = 1
    elif cached_evidence_only and full:
        raise EvidenceCacheMissError(
            "Cached stack pair evidence is missing; background recluster required."
        )
    else:
        progress(f"Reading capture times for {len(rows)} photos")
        for key, row in lookup.items():
            path = Path(row["file_path"])
            pid = int(row["id"])
            st = stat_by_key.get(key)
            is_offline = (st is None) and (pid in offline_photo_meta)
            stamp: Optional[datetime] = None
            error: Optional[str] = None
            analysis_path = path
            cached_cap = row["captured_iso"]
            if is_offline:
                stamp = (
                    _parse_captured_iso(cached_cap)
                    if cached_cap is not None
                    else _parse_captured_iso(offline_photo_meta.get(pid))
                )
                thumb_rel = row["thumbnail_path"]
                thumb_candidate = (Path(data) / "thumbnails" / thumb_rel) if thumb_rel else None
                if thumb_candidate is not None and thumb_candidate.is_file():
                    analysis_path = thumb_candidate
                elif not full:
                    error = "exact only"
                else:
                    error = "offline"
            elif full:
                if cached_cap is not None and _stat_matches_row(st, row):
                    stamp = _parse_captured_iso(cached_cap)
                else:
                    metrics["timestamp_disk_opens"] += 1
                    try:
                        with Image.open(path) as image:
                            stamp = _timestamp(image)
                        if cached_cap is None and _stat_matches_row(st, row):
                            backfill_captured.append(
                                (stamp.isoformat() if stamp is not None else "", pid, row["sha256"])
                            )
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                        error = "undecodable"
            else:
                error = "exact only"
            photos.append(Photo(key, str(analysis_path), row["sha256"], stamp, error=error))
        photos.sort(key=lambda p: p.id)

        blocked_pre, forced_pre = constraints(actions, set(lookup))
        device = "cpu"
        if full and prefer_gpu:
            import torch
            if torch.cuda.is_available():
                device = "cuda"

        feature_version = f"v1:{DINO.sha256[:12]}:{SIGLIP.sha256[:12]}:{full}"
        geom_version = "geom_v1"
        owns_cache = cache_store is None
        cache = cache_store if cache_store is not None else PersistentCacheStore(Path(data))
        threads = cv.getNumThreads()
        try:
            cv.setNumThreads(1)

            def analyse(target):
                with cache.batch(flush_every=64):
                    return _analyse_incremental(
                        photos,
                        weights,
                        target,
                        DEFAULT_POLICY,
                        forced_pre,
                        progress,
                        cache,
                        feature_version,
                        geom_version,
                        metrics,
                    )

            try:
                evidence = analyse(device)
            except RuntimeError as exc:
                if device != "cuda" or "cuda" not in str(exc).lower():
                    raise
                log.warning("CUDA unavailable for grouping. Retrying on CPU.")
                evidence = None
            if evidence is None:
                progress("Retrying photo grouping on CPU")
                evidence = analyse("cpu")
        finally:
            cv.setNumThreads(threads)
            if owns_cache:
                cache.close()
            else:
                cache.flush()

    blocked, forced = constraints(actions, set(lookup))
    groups = cluster(set(lookup), evidence, blocked, forced, DEFAULT_POLICY)

    from backend.services.cover_scoring import SCORER_VERSION, recompute_stack_cover_scores

    existing_quality_scores: Dict[Tuple[int, str], float] = {
        (int(r["photo_id"]), str(r["digest"])): float(r["total_score"])
        for r in conn.execute(
            "SELECT photo_id, digest, total_score FROM photo_quality_scores WHERE scorer_version = ?",
            (SCORER_VERSION,),
        ).fetchall()
    }

    members: List[Tuple[int, str, str, str, float, str]] = []
    review_rows: List[Tuple[int, int, str, str, str, float, str]] = []
    used = set()
    auto_group_meta: Dict[str, Tuple[List[str], Dict[str, int]]] = {}

    # Edits can contain exact copies and bursts can contain edits.
    for group in sorted(groups, key=lambda g: (-len(g.member_ids), g.group_id)):
        if group.status == REVIEW and len(group.member_ids) == 2:
            lk, rk = sorted(group.member_ids)
            if lk in lookup and rk in lookup:
                ev = evidence.get((lk, rk))
                reason_txt = ev.reason if ev is not None else "Uncertain visual similarity"
                review_rows.append(
                    (
                        int(lookup[lk]["id"]),
                        int(lookup[rk]["id"]),
                        lk,
                        rk,
                        str(group.group_type),
                        float(group.confidence or 0.0),
                        reason_txt,
                    )
                )
            continue
        if group.status != AUTO or used.intersection(group.member_ids):
            continue
        used.update(group.member_ids)
        reason_txt = _group_reason(group, evidence)
        key_to_pid: Dict[str, int] = {}
        for key in group.member_ids:
            row = lookup[key]
            row_path = Path(row["file_path"])
            if not cached_ev_rows:
                st_now = _stat_regular_file(row_path)
                if st_now is not None and not _stat_matches_row(st_now, row):
                    metrics["digest_checks"] += 1
                    if digest(row_path) != row["sha256"]:
                        raise ValueError("Photo changed while grouping. Rescan the folder.")
            pid = int(row["id"])
            seed_score = existing_quality_scores.get((pid, str(row["sha256"])), 0.0)
            members.append(
                (pid, row["sha256"], group.group_id, group.group_type, seed_score, reason_txt)
            )
            key_to_pid[key] = pid
        auto_group_meta[group.group_id] = (sorted(group.member_ids), key_to_pid)

    progress(f"Saving {len({m[2] for m in members})} photo stacks")
    now = utc_now_iso()
    with db.write_tx() as tx:
        if _core_row_tuples(_rows(tx)) != core_rows:
            raise ValueError("Library changed during grouping. Rescan the folder.")

        if backfill_captured:
            tx.executemany(
                "UPDATE photos SET captured_iso = ? WHERE id = ? AND sha256 = ? AND captured_iso IS NULL",
                backfill_captured,
            )

        # Preserve pinned covers and ungrouped preferences across membership changes
        existing_prefs = [
            dict(r)
            for r in tx.execute(
                "SELECT stack_id, cover, expanded, cover_photo_key, member_keys_json FROM stack_preferences"
            ).fetchall()
        ]
        pref_by_sid = {p["stack_id"]: p for p in existing_prefs}
        for sid, (mkeys, key_to_pid) in auto_group_meta.items():
            mset = set(mkeys)
            if sid in pref_by_sid:
                p = pref_by_sid[sid]
                cov_id = p["cover"]
                cov_key = p.get("cover_photo_key")
                if cov_id is not None and not cov_key:
                    for mk, pid in key_to_pid.items():
                        if pid == cov_id:
                            cov_key = mk
                            break
                tx.execute(
                    "UPDATE stack_preferences SET cover_photo_key = ?, member_keys_json = ? WHERE stack_id = ?",
                    (cov_key, json.dumps(mkeys), sid),
                )
            else:
                # Look for a surviving pinned cover or expanded preference whose photos overlap
                matched_cover_id: Optional[int] = None
                matched_cover_key: Optional[str] = None
                matched_expanded = 0
                for p in existing_prefs:
                    ckey = p.get("cover_photo_key")
                    if ckey and ckey in key_to_pid:
                        matched_cover_id = key_to_pid[ckey]
                        matched_cover_key = ckey
                    elif p["cover"] is not None and int(p["cover"]) in key_to_pid.values():
                        matched_cover_id = int(p["cover"])
                        matched_cover_key = next(k for k, v in key_to_pid.items() if v == matched_cover_id)
                    if p.get("member_keys_json"):
                        old_keys = set(json.loads(p["member_keys_json"]))
                        if len(old_keys & mset) >= 2 and p["expanded"]:
                            matched_expanded = 1
                    if matched_cover_id is not None:
                        break
                if matched_cover_id is not None or matched_expanded:
                    tx.execute(
                        """
                        INSERT OR IGNORE INTO stack_preferences(
                            stack_id, cover, expanded, cover_photo_key, member_keys_json
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (sid, matched_cover_id, matched_expanded, matched_cover_key, json.dumps(mkeys)),
                    )

        tx.execute("DELETE FROM stack_members")
        tx.executemany(
            "INSERT INTO stack_members(photo_id, digest, stack_id, kind, score, reason) VALUES (?,?,?,?,?,?)",
            members,
        )
        refresh_covers = getattr(db, "refresh_stack_covers", None)
        if callable(refresh_covers):
            refresh_covers(tx)

        # Preserve prior 'dismissed'/'rejected' statuses on review suggestions while updating current pending ones
        prior_review_status = {
            (str(r["left_key"]), str(r["right_key"])): str(r["status"])
            for r in tx.execute("SELECT left_key, right_key, status FROM stack_review_suggestions").fetchall()
        }
        tx.execute("DELETE FROM stack_review_suggestions")
        if review_rows:
            tx.executemany(
                """
                INSERT INTO stack_review_suggestions(
                    left_photo_id, right_photo_id, left_key, right_key,
                    group_type, confidence, reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        lpid,
                        rpid,
                        lk,
                        rk,
                        gtype,
                        conf,
                        rtxt,
                        prior_review_status.get((lk, rk), "pending"),
                        now,
                    )
                    for (lpid, rpid, lk, rk, gtype, conf, rtxt) in review_rows
                ],
            )

        if not cached_ev_rows:
            tx.execute("DELETE FROM stack_pair_evidence WHERE library_signature != ?", (lib_sig,))
            serialized = _serialize_evidence(evidence)
            if serialized:
                tx.executemany(
                    """
                    INSERT OR REPLACE INTO stack_pair_evidence(
                        library_signature, left_key, right_key, evidence_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [(lib_sig, lk, rk, ej) for lk, rk, ej in serialized],
                )

        tx.execute("DELETE FROM stack_snapshot")
        if len(lookup) == len(rows):
            tx.execute("INSERT INTO stack_snapshot VALUES (?)", (full_sig,))
    if members:
        recompute_stack_cover_scores(db, data, photo_ids=[m[0] for m in members])
    if metrics_out is not None:
        metrics_out.update(metrics)
    return full
