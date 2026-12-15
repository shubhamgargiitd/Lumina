"""Local difficult-condition face recognition benchmark and stage-separated error evaluator.

Usage:
    # Run on local InsightFace package fixtures (no personal media):
    backend\\.venv\\Scripts\\python.exe -m backend.services.recognition_benchmark ^
        --models-dir data/models --fixture-mode package

    # Run on an external labeled manifest (CSV or JSONL):
    backend\\.venv\\Scripts\\python.exe -m backend.services.recognition_benchmark ^
        --models-dir data/models --manifest path\\to\\labels.csv --split holdout

Manifest columns (CSV/JSONL):
    image_path,person_label,condition,split,photo_group[,bbox_x1,bbox_y1,bbox_x2,bbox_y2]
    condition: normal | dark | side_view | blur | glasses | headwear | lookalike | same_photo_negative
    split: dev | holdout (identities and bursts must remain disjoint across splits)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import DBSCAN

from backend.pipelines.face_adapter import (
    DEFAULT_FACE_MODEL,
    SUPPORTED_PREPROC_VERSIONS,
    OfflineModelError,
    inventory_face_models,
    load_offline_face_analyzer,
    preprocess_for_recognition,
)

SUPPORTED_CONDITIONS = (
    "normal",
    "dark",
    "side_view",
    "blur",
    "glasses",
    "headwear",
    "lookalike",
    "same_photo_negative",
)


def load_benchmark_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {path}")
    rows: List[Dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        raw_items = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        with path.open("r", encoding="utf-8", newline="") as fh:
            raw_items = list(csv.DictReader(fh))

    for obj in raw_items:
        bbox = None
        if all(obj.get(k) not in (None, "") for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")):
            bbox = (
                float(obj["bbox_x1"]),
                float(obj["bbox_y1"]),
                float(obj["bbox_x2"]),
                float(obj["bbox_y2"]),
            )
        rows.append(
            {
                "image_path": str(obj["image_path"]),
                "person_label": str(obj["person_label"]),
                "condition": str(obj.get("condition", "normal")).strip().lower() or "normal",
                "split": str(obj.get("split", "holdout")).strip().lower() or "holdout",
                "photo_group": str(obj.get("photo_group", obj["image_path"])),
                "bbox": bbox,
                "in_memory_variant": obj.get("in_memory_variant"),
            }
        )
    return rows


def _apply_synthetic_variant(bgr: np.ndarray, variant: Optional[str], *, pad_border: bool = False) -> np.ndarray:
    """Create controlled in-memory difficult-condition variants of package fixtures."""
    out = bgr.copy()
    if pad_border:
        h0, w0 = out.shape[:2]
        pad_y, pad_x = max(64, h0), max(64, w0)
        out = cv.copyMakeBorder(out, pad_y, pad_y, pad_x, pad_x, cv.BORDER_CONSTANT, value=(110, 110, 110))
    if not variant or variant == "normal":
        return out
    h, w = out.shape[:2]
    if variant == "dark":
        out = np.clip(out.astype(np.float32) * 0.28, 0, 255).astype(np.uint8)
    elif variant == "blur":
        k = max(5, (min(h, w) // 48) | 1)
        out = cv.GaussianBlur(out, (k, k), 0)
    elif variant == "side_view":
        # Subtle perspective skew simulating off-angle yaw without external assets
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[w * 0.08, h * 0.03], [w * 0.94, h * 0.0], [w * 0.92, h], [w * 0.07, h * 0.97]])
        mat = cv.getPerspectiveTransform(src, dst)
        out = cv.warpPerspective(out, mat, (w, h), borderMode=cv.BORDER_REPLICATE)
    elif variant == "glasses":
        # Draw dark horizontal eyewear frame across eye region inside padded frame
        cy, cx = h // 2, w // 2
        fw = w // 6
        fh = max(6, h // 32)
        cv.rectangle(out, (cx - fw, cy - fh - 6), (cx + fw, cy - 2), (25, 25, 30), 2)
    elif variant == "headwear":
        cy, cx = h // 2, w // 2
        fw = w // 4
        cv.rectangle(out, (cx - fw, max(0, cy - h // 4)), (cx + fw, cy - h // 10), (35, 40, 50), -1)
    return out


def build_package_fixture_entries() -> List[Dict[str, Any]]:
    """Return non-personal InsightFace package sample entries for repeatable software benchmarking."""
    import insightface

    img_dir = Path(insightface.__file__).resolve().parent / "data" / "images"
    entries: List[Dict[str, Any]] = []
    tom = img_dir / "Tom_Hanks_54745.png"
    if tom.is_file():
        for cond, split, grp in (
            ("normal", "dev", "tom_0"),
            ("normal", "holdout", "tom_1"),
            ("dark", "holdout", "tom_2"),
            ("blur", "holdout", "tom_3"),
            ("side_view", "holdout", "tom_4"),
            ("glasses", "holdout", "tom_5"),
            ("headwear", "holdout", "tom_6"),
        ):
            entries.append(
                {
                    "image_path": str(tom),
                    "person_label": "pkg_subject_a",
                    "condition": cond,
                    "split": split,
                    "photo_group": grp,
                    "bbox": None,
                    "in_memory_variant": cond,
                    "pad_border": True,
                }
            )
    for idx, fname in enumerate(("mask_white.jpg", "mask_blue.jpg", "mask_black.jpg")):
        p = img_dir / fname
        if p.is_file():
            entries.append(
                {
                    "image_path": str(p),
                    "person_label": "pkg_subject_b",
                    "condition": "headwear" if idx > 0 else "normal",
                    "split": "holdout" if idx > 0 else "dev",
                    "photo_group": f"b_{idx}",
                    "bbox": None,
                    "in_memory_variant": None,
                    "pad_border": True,
                }
            )
    t1 = img_dir / "t1.jpg"
    if t1.is_file():
        for idx, cond, split, grp in (
            (0, "normal", "dev", "t1_0"),
            (1, "normal", "holdout", "t1_1"),
            (2, "dark", "holdout", "t1_2"),
        ):
            entries.append(
                {
                    "image_path": str(t1),
                    "person_label": "pkg_group_neg",
                    "condition": "same_photo_negative" if idx == 0 else cond,
                    "split": split,
                    "photo_group": grp,
                    "bbox": None,
                    "in_memory_variant": cond,
                    "pad_border": False,
                }
            )
    return entries


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _select_face_for_entry(
    detected: Sequence[Any],
    det_w: int,
    det_h: int,
    target_bbox: Optional[Tuple[float, float, float, float]],
) -> Optional[Any]:
    if not detected:
        return None
    if target_bbox is None:
        return max(
            detected,
            key=lambda f: float(getattr(f, "det_score", 0.0))
            * max(1.0, float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))),
        )
    best_face = None
    best_iou = 0.0
    for f in detected:
        nb = (
            float(f.bbox[0]) / max(1, det_w),
            float(f.bbox[1]) / max(1, det_h),
            float(f.bbox[2]) / max(1, det_w),
            float(f.bbox[3]) / max(1, det_h),
        )
        score = _iou(nb, target_bbox)
        if score > best_iou:
            best_iou = score
            best_face = f
    return best_face if best_iou >= 0.15 else None


def _pairwise_cluster_metrics(
    labels_true: Sequence[str],
    labels_pred: Sequence[int],
    photo_groups: Sequence[str],
    conditions: Sequence[str],
) -> Dict[str, Any]:
    tp = fp = fn = 0
    same_photo_false_merges = 0
    lookalike_false_merges = 0
    n = len(labels_true)
    for i in range(n):
        for j in range(i + 1, n):
            same_true = labels_true[i] == labels_true[j]
            same_pred = labels_pred[i] >= 0 and labels_pred[i] == labels_pred[j]
            if same_true and same_pred:
                tp += 1
            elif (not same_true) and same_pred:
                fp += 1
                if photo_groups[i] == photo_groups[j]:
                    same_photo_false_merges += 1
                if "lookalike" in (conditions[i], conditions[j]):
                    lookalike_false_merges += 1
            elif same_true and (not same_pred):
                fn += 1

    return {
        "pairwise_tp": tp,
        "pairwise_fp": fp,
        "pairwise_fn": fn,
        "pairwise_precision": {
            "numerator": tp,
            "denominator": tp + fp,
            "value": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
        },
        "pairwise_recall": {
            "numerator": tp,
            "denominator": tp + fn,
            "value": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
        },
        "false_merges": fp,
        "same_photo_false_merges": same_photo_false_merges,
        "lookalike_false_merges": lookalike_false_merges,
    }


def evaluate_model_config(
    entries: Sequence[Dict[str, Any]],
    models_dir: Path,
    *,
    model_name: str,
    preprocessing_version: str = "orig_v1",
    scoring_method: str = "multi_reference",
    det_thresh: float = 0.55,
    dbscan_eps: float = 0.42,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Run one (model, preprocessing, scoring_method) configuration on labeled examples."""
    analyzer, pack_info, providers = load_offline_face_analyzer(
        model_name,
        models_dir,
        det_thresh=det_thresh,
        prefer_gpu=prefer_gpu,
    )

    records: List[Dict[str, Any]] = []
    stage_errors = {
        "decode_errors": 0,
        "detection_misses": 0,
        "alignment_failures": 0,
        "embedding_failures": 0,
        "ranking_misses": 0,
    }
    by_condition: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "detection_misses": 0,
            "alignment_failures": 0,
            "embedding_failures": 0,
            "valid_embeddings": 0,
            "top5_hits": 0,
            "false_suggestions": 0,
            "abstentions": 0,
        }
    )

    tracemalloc.start()
    t_start = time.perf_counter()

    for entry in entries:
        cond = entry["condition"]
        by_condition[cond]["total"] += 1
        img_path = Path(entry["image_path"])
        try:
            with Image.open(img_path) as raw_img:
                rgb = ImageOps.exif_transpose(raw_img)
                if rgb.mode != "RGB":
                    rgb = rgb.convert("RGB")
                bgr = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1].copy()
        except Exception:
            stage_errors["decode_errors"] += 1
            continue

        bgr = _apply_synthetic_variant(
            bgr,
            entry.get("in_memory_variant"),
            pad_border=bool(entry.get("pad_border")),
        )
        proc_bgr = preprocess_for_recognition(bgr, preprocessing_version)
        det_h, det_w = proc_bgr.shape[:2]

        # Stage 1: Detection
        bboxes, kpss = analyzer.det_model.detect(proc_bgr, max_num=0, metric="default")
        if bboxes is None or len(bboxes) == 0:
            stage_errors["detection_misses"] += 1
            by_condition[cond]["detection_misses"] += 1
            continue

        # Select matching detection (if target_bbox provided)
        det_scores = [float(b[4]) for b in bboxes]
        if not any(s >= det_thresh for s in det_scores):
            stage_errors["detection_misses"] += 1
            by_condition[cond]["detection_misses"] += 1
            continue

        class _DetProxy:
            def __init__(self, bbox, kps):
                self.bbox = bbox[:4]
                self.det_score = float(bbox[4])
                self.kps = kps

        proxies = [
            _DetProxy(bboxes[i], kpss[i] if kpss is not None and i < len(kpss) else None)
            for i in range(len(bboxes))
            if float(bboxes[i][4]) >= det_thresh
        ]
        chosen = _select_face_for_entry(proxies, det_w, det_h, entry.get("bbox"))
        if chosen is None:
            stage_errors["detection_misses"] += 1
            by_condition[cond]["detection_misses"] += 1
            continue

        # Stage 2: Alignment
        if chosen.kps is None or np.asarray(chosen.kps).shape != (5, 2) or not np.all(np.isfinite(chosen.kps)):
            stage_errors["alignment_failures"] += 1
            by_condition[cond]["alignment_failures"] += 1
            continue

        # Stage 3: Embedding
        rec_model = analyzer.models.get("recognition")
        if rec_model is None:
            stage_errors["embedding_failures"] += 1
            by_condition[cond]["embedding_failures"] += 1
            continue
        try:
            emb = rec_model.get(proc_bgr, chosen)
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if vec.size == 0 or not np.all(np.isfinite(vec)) or norm <= 1e-6:
                raise ValueError("Invalid embedding vector")
            vec = (vec / norm).astype(np.float32, copy=False)
        except Exception:
            stage_errors["embedding_failures"] += 1
            by_condition[cond]["embedding_failures"] += 1
            continue

        by_condition[cond]["valid_embeddings"] += 1
        records.append(
            {
                "person_label": entry["person_label"],
                "condition": cond,
                "split": entry["split"],
                "photo_group": entry["photo_group"],
                "vec": vec,
            }
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Stage 4: Retrieval (leave-same-burst-out top-5 retrieval)
    top5_hits = 0
    top5_total = 0
    false_suggestions = 0
    abstentions = 0

    for idx, q in enumerate(records):
        gallery_by_label: Dict[str, List[np.ndarray]] = defaultdict(list)
        for j, g in enumerate(records):
            if j == idx or g["photo_group"] == q["photo_group"]:
                continue
            gallery_by_label[g["person_label"]].append(g["vec"])

        has_true_gallery = q["person_label"] in gallery_by_label
        if not gallery_by_label:
            continue
        if has_true_gallery:
            top5_total += 1

        scored_labels: List[Tuple[float, str]] = []
        for lbl, vecs in gallery_by_label.items():
            mat = np.vstack(vecs)
            if scoring_method == "centroid":
                cent = mat.mean(axis=0)
                cn = float(np.linalg.norm(cent))
                sim = float(np.dot(q["vec"], cent / cn)) if cn > 1e-6 else -1.0
            else:
                # multi_reference: max similarity across up to diverse gallery refs
                sims = mat @ q["vec"]
                top_k = min(3, int(sims.shape[0]))
                sim = float(0.60 * np.max(sims) + 0.40 * np.mean(np.sort(sims)[-top_k:]))
            scored_labels.append((sim, lbl))

        scored_labels.sort(key=lambda t: (-t[0], t[1]))
        abstain_floor = 0.36
        kept = [(s, lbl) for s, lbl in scored_labels if s >= abstain_floor][:5]
        if not kept:
            abstentions += 1
            by_condition[q["condition"]]["abstentions"] += 1
            if has_true_gallery:
                stage_errors["ranking_misses"] += 1
            continue

        top_labels = [lbl for _, lbl in kept]
        if has_true_gallery:
            if q["person_label"] in top_labels:
                top5_hits += 1
                by_condition[q["condition"]]["top5_hits"] += 1
            else:
                stage_errors["ranking_misses"] += 1
                false_suggestions += 1
                by_condition[q["condition"]]["false_suggestions"] += 1
        else:
            # Query has no true match in gallery (e.g. negative/stranger): any returned suggestion is a false suggestion
            false_suggestions += 1
            by_condition[q["condition"]]["false_suggestions"] += 1

    # Stage 5: Clustering at default eps=0.42 (do not change global threshold)
    cluster_metrics: Dict[str, Any] = {}
    if len(records) >= 2:
        mat = np.vstack([r["vec"] for r in records])
        pred = DBSCAN(eps=dbscan_eps, min_samples=2, metric="cosine").fit_predict(mat)
        cluster_metrics = _pairwise_cluster_metrics(
            [r["person_label"] for r in records],
            [int(x) for x in pred],
            [r["photo_group"] for r in records],
            [r["condition"] for r in records],
        )

    return {
        "model_name": model_name,
        "model_fingerprint": pack_info.model_fingerprint,
        "embedding_dim": pack_info.embedding_dim,
        "preprocessing_version": preprocessing_version,
        "scoring_method": scoring_method,
        "providers": providers,
        "examples_evaluated": len(entries),
        "valid_embeddings": len(records),
        "inference_time_ms": round(elapsed_ms, 2),
        "ms_per_image": round(elapsed_ms / max(1, len(entries)), 2),
        "peak_traced_memory_bytes": int(peak_mem),
        "stage_errors": stage_errors,
        "top5_retrieval": {
            "numerator": top5_hits,
            "denominator": top5_total,
            "value": round(top5_hits / top5_total, 4) if top5_total > 0 else None,
        },
        "false_suggestions": false_suggestions,
        "abstentions": abstentions,
        "clustering_at_default_eps": cluster_metrics,
        "by_condition": {k: dict(v) for k, v in sorted(by_condition.items())},
    }


def run_benchmark_suite(
    models_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    split_filter: Optional[str] = None,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Inventory installed models and run controlled baseline vs experimental comparisons."""
    inv = inventory_face_models(models_dir)
    if manifest_path is not None:
        entries = load_benchmark_manifest(manifest_path)
        source_kind = "external_labeled_manifest"
    else:
        entries = build_package_fixture_entries()
        source_kind = "package_fixture_stress_test"

    if split_filter:
        entries = [e for e in entries if e["split"] == split_filter]

    results: List[Dict[str, Any]] = []
    pending_models: Dict[str, str] = {}

    for candidate_model in ("buffalo_s", "buffalo_l"):
        pack = inv["packs"].get(candidate_model)
        if not pack or not pack.get("usable"):
            pending_models[candidate_model] = (
                "Weights absent or invalid locally; stronger-model experiment remains pending until imported."
            )
            continue

        # Evaluate baseline (orig_v1, centroid) and experimental options (multi_reference, clahe_luma_v1)
        results.append(
            evaluate_model_config(
                entries,
                models_dir,
                model_name=candidate_model,
                preprocessing_version="orig_v1",
                scoring_method="centroid",
                prefer_gpu=prefer_gpu,
            )
        )
        results.append(
            evaluate_model_config(
                entries,
                models_dir,
                model_name=candidate_model,
                preprocessing_version="orig_v1",
                scoring_method="multi_reference",
                prefer_gpu=prefer_gpu,
            )
        )
        results.append(
            evaluate_model_config(
                entries,
                models_dir,
                model_name=candidate_model,
                preprocessing_version="clahe_luma_v1",
                scoring_method="multi_reference",
                prefer_gpu=prefer_gpu,
            )
        )

    return {
        "source_kind": source_kind,
        "split": split_filter or "all",
        "general_accuracy_disclaimer": (
            "Package fixture results test software behavior and synthetic perturbations only; "
            "they do not establish general real-world recognition accuracy."
            if source_kind == "package_fixture_stress_test"
            else "Evaluated on supplied labeled manifest."
        ),
        "inventory": inv,
        "pending_models": pending_models,
        "comparisons": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="V2.2 offline difficult-condition face recognition benchmark."
    )
    parser.add_argument("--models-dir", default="data/models")
    parser.add_argument("--manifest", default=None, help="Optional labeled CSV/JSONL manifest.")
    parser.add_argument("--fixture-mode", choices=["package"], default="package")
    parser.add_argument("--split", default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    report = run_benchmark_suite(
        Path(args.models_dir),
        manifest_path=Path(args.manifest) if args.manifest else None,
        split_filter=args.split,
        prefer_gpu=not args.cpu,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
