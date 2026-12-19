from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ]
    )


class IngestionConfig(BaseModel):
    supported_extensions: List[str] = Field(
        default_factory=lambda: [
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
            ".bmp",
            ".tiff",
            ".tif",
            ".heic",
            ".heif",
        ]
    )
    thumbnail_max_size: int = 300
    thumbnail_quality: int = 82
    hash_chunk_bytes: int = 1048576
    watcher_enabled: bool = False


class HardwareConfig(BaseModel):
    prefer_gpu: bool = True
    unload_models_between_stages: bool = True


class FacesConfig(BaseModel):
    model_name: str = "buffalo_s"
    det_size: List[int] = Field(default_factory=lambda: [640, 640])
    det_thresh: float = 0.55
    min_face_size_px: int = 32
    avatar_size_px: int = 192
    avatar_padding: float = 0.25
    dbscan_eps: float = 0.42
    dbscan_min_samples: int = 2
    preserve_name_sim_threshold: float = 0.75


class LocationsConfig(BaseModel):
    dbscan_eps_km: float = 5.0
    dbscan_min_samples: int = 2
    trip_gap_hours: float = 48.0
    reverse_geocoder_mode: int = 1


class CategoryPromptConfig(BaseModel):
    name: str
    prompts: List[str]


class ScenesConfig(BaseModel):
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    batch_size_gpu: int = 48
    batch_size_cpu: int = 16
    zero_shot_threshold: float = 0.23
    zero_shot_top_k: int = 2
    hdbscan_min_cluster_size: int = 5
    hdbscan_min_samples: int = 3
    categories: List[CategoryPromptConfig] = Field(default_factory=list)


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    faces: FacesConfig = Field(default_factory=FacesConfig)
    locations: LocationsConfig = Field(default_factory=LocationsConfig)
    scenes: ScenesConfig = Field(default_factory=ScenesConfig)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resolve_default_config_path() -> Path:
    if is_frozen():
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        candidate = meipass / "config.yaml"
        if candidate.exists():
            return candidate
    return Path(__file__).resolve().parent / "config.yaml"


def resolve_default_data_dir() -> Path:
    override = os.environ.get("GALLERY_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "PhotoGallery"
        return Path.home() / ".local" / "share" / "PhotoGallery"
    return Path(__file__).resolve().parent.parent / "data"


def load_config(config_path: Optional[Path] = None) -> AppConfig:
    path = config_path or resolve_default_config_path()
    if not path.exists():
        return AppConfig()
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(raw)
