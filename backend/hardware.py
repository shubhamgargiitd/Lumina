from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DLL_DIRS_REGISTERED = False
_DLL_HANDLES = []
_DLL_LOCK = threading.Lock()


@dataclass(frozen=True)
class HardwareStatus:
    cuda_available: bool
    device_name: str | None
    onnx_provider: str
    onnx_available_providers: list[str]
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare_onnx_runtime() -> None:
    # Desktop hardware probing can overlap a resumed indexing job.
    with _DLL_LOCK:
        _prepare_onnx_runtime()


def _prepare_onnx_runtime() -> None:
    """Import torch and register CUDA/cuDNN DLL directories before ONNX Runtime sessions."""
    global _DLL_DIRS_REGISTERED
    if _DLL_DIRS_REGISTERED:
        return

    try:
        import torch  # noqa: F401

        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            if torch_lib.is_dir():
                _DLL_HANDLES.append(os.add_dll_directory(str(torch_lib)))
    except Exception as exc:
        logger.debug("torch import/DLL registration skipped: %s", exc)

    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload()
    except Exception as exc:
        logger.debug("onnxruntime.preload_dlls skipped: %s", exc)

    _DLL_DIRS_REGISTERED = True


def _build_minimal_onnx_model_bytes() -> bytes:
    """Build a minimal valid ONNX Identity graph in memory for provider probing."""
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "probe_graph", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


def probe_hardware(prefer_gpu: bool = True) -> HardwareStatus:
    """Probe PyTorch CUDA and ONNX Runtime execution providers."""
    prepare_onnx_runtime()

    cuda_available = False
    device_name: str | None = None
    fallback_reason: str | None = None

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        fallback_reason = f"PyTorch CUDA probe failed: {exc}"

    onnx_available_providers: list[str] = []
    onnx_provider = "CPUExecutionProvider"

    try:
        import onnxruntime as ort

        onnx_available_providers = list(ort.get_available_providers())
        requested = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if prefer_gpu and cuda_available
            else ["CPUExecutionProvider"]
        )

        if prefer_gpu and not cuda_available and fallback_reason is None:
            fallback_reason = "CUDA is not available in PyTorch; using CPUExecutionProvider"

        model_bytes = _build_minimal_onnx_model_bytes()
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        session = ort.InferenceSession(model_bytes, sess_options=sess_options, providers=requested)
        active_providers = list(session.get_providers())
        if active_providers:
            onnx_provider = active_providers[0]

        if prefer_gpu and cuda_available and onnx_provider != "CUDAExecutionProvider":
            fallback_reason = (
                f"CUDAExecutionProvider requested but InferenceSession fell back to {onnx_provider} "
                f"(available: {onnx_available_providers})"
            )
    except Exception as exc:
        if fallback_reason is None:
            fallback_reason = f"ONNX Runtime probe failed: {exc}"
        onnx_provider = "CPUExecutionProvider"

    if onnx_provider == "CUDAExecutionProvider":
        logger.info("Hardware probe: CUDA active (%s), ONNX provider=%s", device_name, onnx_provider)
    else:
        logger.warning(
            "Hardware probe: using %s (cuda_available=%s, reason=%s)",
            onnx_provider,
            cuda_available,
            fallback_reason,
        )

    return HardwareStatus(
        cuda_available=cuda_available,
        device_name=device_name,
        onnx_provider=onnx_provider,
        onnx_available_providers=onnx_available_providers,
        fallback_reason=fallback_reason,
    )
