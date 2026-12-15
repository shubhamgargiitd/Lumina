"""Offline InsightFace model inventory, validation, local import, and recognition adapter."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import zipfile

import cv2 as cv
import numpy as np

from backend.hardware import prepare_onnx_runtime

logger = logging.getLogger(__name__)

DEFAULT_FACE_MODEL = "buffalo_s"
DEFAULT_PREPROC_VERSION = "orig_v1"
SUPPORTED_PREPROC_VERSIONS = ("orig_v1", "clahe_luma_v1")

_INSIGHTFACE_DOWNLOAD_LOCK = threading.Lock()


class OfflineModelError(RuntimeError):
    """Raised when a requested local face model pack is missing, incomplete, or incompatible."""


@dataclass
class SubModelInfo:
    filename: str
    role: str
    size_bytes: int
    sha256: str
    input_names: List[str]
    input_shapes: List[List[Any]]
    output_shapes: List[List[Any]]


@dataclass
class ModelPackInfo:
    model_name: str
    path: str
    usable: bool
    model_fingerprint: str
    embedding_dim: Optional[int]
    roles_present: List[str]
    missing_required_roles: List[str]
    errors: List[str]
    sub_models: List[SubModelInfo]
    provenance: str


_FINGERPRINT_MEM_CACHE: Dict[Tuple[Any, ...], str] = {}


def compute_face_model_fingerprint(models_dir: Path, model_name: str) -> str:
    """Compute a deterministic fingerprint for an installed local face model pack without loading ORT."""
    pack_dir = Path(models_dir) / "insightface" / "models" / model_name
    if not pack_dir.exists() or not pack_dir.is_dir():
        return f"{model_name}:missing"
    onnx_files = sorted(pack_dir.glob("*.onnx"))
    if not onnx_files:
        return f"{model_name}:empty"
    stat_key = (
        model_name,
        str(pack_dir),
        tuple((p.name, int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in onnx_files),
    )
    cached = _FINGERPRINT_MEM_CACHE.get(stat_key)
    if cached is not None:
        return cached
    fp_hash = hashlib.sha256()
    for onnx_path in onnx_files:
        file_sha = _sha256_file(onnx_path)
        fp_hash.update(f"{onnx_path.name}:{file_sha}\n".encode("utf-8"))
    fp = f"{model_name}:{fp_hash.hexdigest()[:12]}"
    _FINGERPRINT_MEM_CACHE[stat_key] = fp
    return fp


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _classify_onnx_role(filename: str, input_shapes: List[List[Any]], output_shapes: List[List[Any]]) -> Tuple[str, Optional[int]]:
    low = filename.lower()
    out_dims = [o[-1] for o in output_shapes if isinstance(o, list) and o and isinstance(o[-1], int)]
    in0 = input_shapes[0] if input_shapes else []

    if "det_" in low or "scrfd" in low or "retina" in low or (len(in0) == 4 and any(isinstance(d, str) or d is None for d in in0[2:])):
        return "detection", None
    if "2d106" in low or 212 in out_dims:
        return "landmark_2d_106", None
    if "1k3d68" in low or "3d68" in low or 3309 in out_dims:
        return "landmark_3d_68", None
    if "genderage" in low or 3 in out_dims:
        return "genderage", None
    if (
        len(in0) == 4
        and in0[2:] == [112, 112]
        and len(output_shapes) == 1
        and len(output_shapes[0]) == 2
        and isinstance(output_shapes[0][1], int)
        and output_shapes[0][1] >= 128
    ):
        return "recognition", int(output_shapes[0][1])
    return "unknown", None


def inspect_face_model_dir(model_dir: Path, model_name: Optional[str] = None) -> ModelPackInfo:
    """Inspect and validate a local InsightFace model pack directory without network calls."""
    prepare_onnx_runtime()
    import onnxruntime as ort

    resolved = Path(model_dir)
    name = model_name or resolved.name
    errors: List[str] = []
    sub_models: List[SubModelInfo] = []

    if not resolved.exists() or not resolved.is_dir():
        return ModelPackInfo(
            model_name=name,
            path=str(resolved),
            usable=False,
            model_fingerprint=f"{name}:missing",
            embedding_dim=None,
            roles_present=[],
            missing_required_roles=["detection", "recognition"],
            errors=[f"Model directory does not exist: {resolved}"],
            sub_models=[],
            provenance="absent",
        )

    onnx_files = sorted(resolved.glob("*.onnx"))
    if not onnx_files:
        return ModelPackInfo(
            model_name=name,
            path=str(resolved),
            usable=False,
            model_fingerprint=f"{name}:empty",
            embedding_dim=None,
            roles_present=[],
            missing_required_roles=["detection", "recognition"],
            errors=[f"No .onnx model files found in {resolved}"],
            sub_models=[],
            provenance="incomplete",
        )

    fp_hash = hashlib.sha256()
    roles_present: List[str] = []
    embedding_dim: Optional[int] = None

    for onnx_path in onnx_files:
        file_sha = _sha256_file(onnx_path)
        fp_hash.update(f"{onnx_path.name}:{file_sha}\n".encode("utf-8"))
        try:
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            inputs = sess.get_inputs()
            outputs = sess.get_outputs()
            in_names = [str(i.name) for i in inputs]
            in_shapes = [list(i.shape) for i in inputs]
            out_shapes = [list(o.shape) for o in outputs]
            role, dim = _classify_onnx_role(onnx_path.name, in_shapes, out_shapes)
            if role not in roles_present:
                roles_present.append(role)
            if dim is not None:
                if embedding_dim is not None and embedding_dim != dim:
                    errors.append(
                        f"Conflicting recognition dimensions in {onnx_path.name}: {dim} vs {embedding_dim}"
                    )
                embedding_dim = dim
            sub_models.append(
                SubModelInfo(
                    filename=onnx_path.name,
                    role=role,
                    size_bytes=int(onnx_path.stat().st_size),
                    sha256=file_sha,
                    input_names=in_names,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                )
            )
        except Exception as exc:
            errors.append(f"Failed to load {onnx_path.name} in ONNX Runtime: {exc}")

    missing_req = [r for r in ("detection", "recognition") if r not in roles_present]
    usable = (not missing_req) and (not errors) and (embedding_dim is not None)
    fp = f"{name}:{fp_hash.hexdigest()[:12]}"
    provenance = "local_verified" if usable else "local_invalid"
    return ModelPackInfo(
        model_name=name,
        path=str(resolved),
        usable=usable,
        model_fingerprint=fp,
        embedding_dim=embedding_dim,
        roles_present=roles_present,
        missing_required_roles=missing_req,
        errors=errors,
        sub_models=sub_models,
        provenance=provenance,
    )


def inventory_face_models(models_dir: Path) -> Dict[str, Any]:
    """Inventory all installed local face model packs and flag expected candidates."""
    models_root = Path(models_dir) / "insightface" / "models"
    packs: Dict[str, ModelPackInfo] = {}
    if models_root.is_dir():
        for entry in sorted(models_root.iterdir()):
            if entry.is_dir():
                info = inspect_face_model_dir(entry, model_name=entry.name)
                packs[entry.name] = info

    for expected in ("buffalo_s", "buffalo_l"):
        if expected not in packs:
            packs[expected] = inspect_face_model_dir(models_root / expected, model_name=expected)

    return {
        "models_root": str(models_root),
        "baseline_model": DEFAULT_FACE_MODEL,
        "installed_usable_models": [k for k, v in packs.items() if v.usable],
        "packs": {k: asdict(v) for k, v in sorted(packs.items())},
    }


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise OfflineModelError(f"Unsafe zip member path rejected: {member.filename}")
            if "__MACOSX" in rel.parts:
                continue
            target = (dest_resolved / rel).resolve()
            if not target.is_relative_to(dest_resolved):
                raise OfflineModelError(f"Zip path traversal rejected: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    direct_onnx = list(dest_resolved.glob("*.onnx"))
    if direct_onnx:
        return dest_resolved
    subdirs = [p for p in dest_resolved.iterdir() if p.is_dir()]
    if len(subdirs) == 1 and list(subdirs[0].glob("*.onnx")):
        return subdirs[0]
    return dest_resolved


def import_local_face_model(
    source_path: Path,
    models_dir: Path,
    *,
    model_name: Optional[str] = None,
    overwrite: bool = False,
) -> ModelPackInfo:
    """Validate and install a local directory or .zip of InsightFace ONNX weights offline."""
    src = Path(source_path)
    if not src.exists():
        raise OfflineModelError(f"Source model path does not exist: {src}")

    target_name = (model_name or (src.stem if src.is_file() else src.name)).strip()
    if not target_name or any(ch in target_name for ch in ("/", "\\", "..")):
        raise OfflineModelError(f"Invalid target model name: {target_name!r}")
    if target_name == DEFAULT_FACE_MODEL and not overwrite:
        raise OfflineModelError(
            "Refusing to overwrite baseline buffalo_s without explicit overwrite=True."
        )

    dest_root = Path(models_dir) / "insightface" / "models"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_dir = dest_root / target_name
    if dest_dir.exists() and not overwrite:
        raise OfflineModelError(
            f"Target model '{target_name}' already exists at {dest_dir}. Pass overwrite=True to replace."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if src.is_file():
            if src.suffix.lower() != ".zip":
                raise OfflineModelError(f"Unsupported model archive format: {src.suffix}")
            staged_dir = _safe_extract_zip(src, tmp_path / "unzipped")
        elif src.is_dir():
            staged_dir = src
        else:
            raise OfflineModelError(f"Unsupported source path: {src}")

        info = inspect_face_model_dir(staged_dir, model_name=target_name)
        if not info.usable:
            raise OfflineModelError(
                f"Model pack '{target_name}' failed offline validation: "
                f"missing={info.missing_required_roles}, errors={info.errors}"
            )

        staging_copy = dest_root / f".{target_name}.staging"
        if staging_copy.exists():
            shutil.rmtree(staging_copy)
        staging_copy.mkdir(parents=True, exist_ok=True)
        try:
            for onnx_file in sorted(staged_dir.glob("*.onnx")):
                shutil.copy2(onnx_file, staging_copy / onnx_file.name)
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            staging_copy.rename(dest_dir)
        finally:
            if staging_copy.exists():
                shutil.rmtree(staging_copy, ignore_errors=True)

    return inspect_face_model_dir(dest_dir, model_name=target_name)


@contextmanager
def _block_insightface_downloads() -> Iterator[None]:
    """Prevent InsightFace from attempting any network download for absent assets."""
    import insightface.utils.download as dl_mod
    import insightface.utils.storage as storage_mod

    def _blocked_download_file(*args: Any, **kwargs: Any) -> Any:
        raise OfflineModelError(
            f"Offline mode blocked InsightFace network download (args={args!r}). "
            "Import local weights explicitly with face_adapter.import_local_face_model."
        )

    with _INSIGHTFACE_DOWNLOAD_LOCK:
        orig_dl_mod = getattr(dl_mod, "download_file", None)
        orig_storage_dl_file = getattr(storage_mod, "download_file", None)
        try:
            if orig_dl_mod is not None:
                dl_mod.download_file = _blocked_download_file
            if orig_storage_dl_file is not None:
                storage_mod.download_file = _blocked_download_file
            yield
        finally:
            if orig_dl_mod is not None:
                dl_mod.download_file = orig_dl_mod
            if orig_storage_dl_file is not None:
                storage_mod.download_file = orig_storage_dl_file


def load_offline_face_analyzer(
    model_name: str,
    models_dir: Path,
    *,
    det_size: Tuple[int, int] = (640, 640),
    det_thresh: float = 0.55,
    prefer_gpu: bool = True,
) -> Tuple[Any, ModelPackInfo, List[str]]:
    """Validate local weights and initialize InsightFace FaceAnalysis strictly offline."""
    from insightface.app import FaceAnalysis

    insight_root = Path(models_dir) / "insightface"
    pack_dir = insight_root / "models" / model_name
    info = inspect_face_model_dir(pack_dir, model_name=model_name)
    if not info.usable:
        raise OfflineModelError(
            f"Face model '{model_name}' is unavailable or invalid at {pack_dir}: "
            f"missing={info.missing_required_roles}, errors={info.errors}"
        )

    prepare_onnx_runtime()
    providers = ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort

        if prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass

    with _block_insightface_downloads():
        try:
            app = FaceAnalysis(name=model_name, root=str(insight_root), providers=providers)
            ctx_id = 0 if providers[0] == "CUDAExecutionProvider" else -1
            app.prepare(ctx_id=ctx_id, det_size=tuple(det_size), det_thresh=det_thresh)
            return app, info, providers
        except Exception as exc:
            if providers[0] != "CPUExecutionProvider":
                logger.warning(
                    "CUDA FaceAnalysis init failed for %s (%s); falling back to CPU.",
                    model_name,
                    exc,
                )
                app = FaceAnalysis(
                    name=model_name,
                    root=str(insight_root),
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=tuple(det_size), det_thresh=det_thresh)
                return app, info, ["CPUExecutionProvider"]
            raise


def preprocess_for_recognition(
    bgr: np.ndarray,
    version: str = DEFAULT_PREPROC_VERSION,
) -> np.ndarray:
    """Apply optional conservative preprocessing in memory without modifying originals."""
    if version == "orig_v1":
        return bgr
    if version == "clahe_luma_v1":
        lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv.split(lab)
        mean_l = float(np.mean(l_ch))
        # Mild CLAHE blended 50% with original luma to avoid skin-tone artifacts
        clahe = cv.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_ch)
        l_blend = cv.addWeighted(l_ch, 0.5, l_clahe, 0.5, 0.0)
        if mean_l < 75.0:
            # Conservative dark-scene gamma lift
            lut = np.array(
                [min(255, int(round(((i / 255.0) ** 0.82) * 255.0))) for i in range(256)],
                dtype=np.uint8,
            )
            l_blend = cv.LUT(l_blend, lut)
        merged = cv.merge((l_blend, a_ch, b_ch))
        return cv.cvtColor(merged, cv.COLOR_LAB2BGR)
    raise ValueError(f"Unsupported preprocessing version: {version!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline InsightFace model inventory and import tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inv = sub.add_parser("inventory", help="Inspect installed local face models.")
    p_inv.add_argument("--models-dir", default="data/models")

    p_imp = sub.add_parser("import", help="Validate and import a local ONNX pack or .zip offline.")
    p_imp.add_argument("--source", required=True, help="Local directory or .zip archive containing .onnx files.")
    p_imp.add_argument("--models-dir", default="data/models")
    p_imp.add_argument("--name", default=None, help="Target model pack name (e.g. buffalo_l).")
    p_imp.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "inventory":
        print(json.dumps(inventory_face_models(Path(args.models_dir)), indent=2))
        return 0
    if args.cmd == "import":
        info = import_local_face_model(
            Path(args.source),
            Path(args.models_dir),
            model_name=args.name,
            overwrite=args.overwrite,
        )
        print(json.dumps(asdict(info), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
