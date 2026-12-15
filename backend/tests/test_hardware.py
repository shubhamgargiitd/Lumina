from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from backend.api import create_app
from backend.config import AppConfig, HardwareConfig, ScenesConfig, load_config
from backend.db import Database, vector_to_blob
from backend.hardware import HardwareStatus, probe_hardware
from backend.pipelines.faces import _verify_analyzer_providers
from backend.pipelines.scenes import run_scene_pipeline


def test_probe_hardware_returns_valid_status():
    status = probe_hardware(prefer_gpu=True)
    assert isinstance(status, HardwareStatus)
    assert isinstance(status.cuda_available, bool)
    assert status.onnx_provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
    if status.cuda_available:
        assert status.device_name is not None
        assert status.onnx_provider == "CUDAExecutionProvider"
        assert status.fallback_reason is None


def test_probe_hardware_cpu_fallback_sets_reason():
    status = probe_hardware(prefer_gpu=False)
    assert status.onnx_provider == "CPUExecutionProvider"


def test_health_and_settings_endpoints(tmp_path):
    cfg = AppConfig()
    app = create_app(data_dir=tmp_path / "data", config=cfg, config_path=tmp_path / "config.yaml")
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        for key in ("status", "version", "db_ready", "gpu_available", "device_name", "active_job", "hardware"):
            assert key in data
        assert data["status"] == "ok"
        assert data["db_ready"] is True
        assert "onnx_provider" in data["hardware"]

        s_resp = client.get("/api/settings")
        assert s_resp.status_code == 200
        s_data = s_resp.json()
        assert "watcher_enabled" in s_data
        assert "faces" in s_data
        assert "scenes" in s_data

        p_resp = client.patch("/api/settings", json={"scenes": {"batch_size_gpu": 8}})
        assert p_resp.status_code == 200
        assert p_resp.json()["scenes"]["batch_size_gpu"] == 8



def test_batch_size_gpu_default_is_48():
    cfg = AppConfig()
    assert cfg.scenes.batch_size_gpu == 48
    yaml_cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
    assert yaml_cfg.scenes.batch_size_gpu == 48
    assert yaml_cfg.ingestion.watcher_enabled is False
    assert len(yaml_cfg.scenes.categories) == 8


def test_verify_analyzer_providers_dict_and_list(caplog):
    class FakeSession:
        def __init__(self, providers):
            self._providers = providers

        def get_providers(self):
            return self._providers

    dict_analyzer = SimpleNamespace(
        models={
            "detection": SimpleNamespace(session=FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])),
            "recognition": SimpleNamespace(session=FakeSession(["CPUExecutionProvider"])),
        }
    )
    with caplog.at_level(logging.WARNING):
        info = _verify_analyzer_providers(dict_analyzer, prefer_gpu=True)
    assert info["active_providers"] == {
        "detection": "CUDAExecutionProvider",
        "recognition": "CPUExecutionProvider",
    }
    assert info["cpu_fallback"] is True
    assert "fell back to CPUExecutionProvider" in caplog.text

    list_analyzer = SimpleNamespace(
        models=[
            SimpleNamespace(session=FakeSession(["CUDAExecutionProvider"])),
            SimpleNamespace(session=FakeSession(["CUDAExecutionProvider"])),
        ]
    )
    info_list = _verify_analyzer_providers(list_analyzer, prefer_gpu=True)
    assert info_list["active_providers"] == {
        "0": "CUDAExecutionProvider",
        "1": "CUDAExecutionProvider",
    }
    assert info_list["cpu_fallback"] is False


def test_scene_pipeline_double_buffered_prefetch_and_oom_backoff(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    thumbs_dir = data_dir / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    db = Database(data_dir / "gallery.db")
    folder_id = db.add_or_get_folder(str(tmp_path / "photos"))["id"]

    for i in range(5):
        img_path = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 30, 100, 150)).save(img_path)
        db.upsert_photo(
            {
                "folder_id": folder_id,
                "file_path": str(img_path),
                "file_name": img_path.name,
                "file_size": 100,
                "mtime_ns": 1,
                "sha256": f"sha_{i}",
                "width": 64,
                "height": 64,
                "taken_at": None,
                "effective_at": "2026-01-01T00:00:00Z",
                "camera_make": None,
                "camera_model": None,
                "lens_model": None,
                "exif_json": None,
                "gps_lat": None,
                "gps_lon": None,
                "thumbnail_path": None,
                "clip_embedding": None,
                "faces_processed": 0,
                "clip_processed": 0,
                "ingest_status": "indexed",
                "error_message": None,
            }
        )

    class DummyModel:
        def to(self, device):
            return self

    def fake_load_clip(cfg, models_dir, device):
        preprocess = lambda im: torch.zeros((3, 8, 8), dtype=torch.float32)
        return DummyModel(), preprocess, None

    observed_batch_sizes = []

    def fake_encode_tensor_batch(model, photo_ids, cpu_tensor, device):
        observed_batch_sizes.append(len(photo_ids))
        if len(photo_ids) > 2:
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        return [(pid, vector_to_blob(np.ones(8, dtype=np.float32))) for pid in photo_ids]

    monkeypatch.setattr("backend.pipelines.scenes._select_torch_device", lambda prefer_gpu: torch.device("cuda"))
    monkeypatch.setattr("backend.pipelines.scenes._load_clip_model", fake_load_clip)
    monkeypatch.setattr("backend.pipelines.scenes._encode_tensor_batch", fake_encode_tensor_batch)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)

    stats = run_scene_pipeline(
        db=db,
        data_dir=data_dir,
        models_dir=tmp_path / "models",
        cfg=ScenesConfig(batch_size_gpu=4, batch_size_cpu=4, categories=[], hdbscan_min_cluster_size=10),
        hardware_cfg=HardwareConfig(prefer_gpu=True, unload_models_between_stages=True),
    )

    assert stats["encoded_photos"] == 5
    assert observed_batch_sizes[0] == 4  # initial batch hit OOM
    assert all(sz <= 2 for sz in observed_batch_sizes[1:])  # backed off to <= 2
    assert len(db.get_all_clip_embeddings()) == 5
