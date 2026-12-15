from __future__ import annotations

import json
import sys
from pathlib import Path

from backend.config import load_config, resolve_default_config_path, resolve_default_data_dir

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_sidecar_uses_onedir_and_avoids_duplicate_onnxruntime_data() -> None:
    """Ensure PyInstaller packaging avoids >2 GiB --onefile binaries and duplicated onnxruntime DLL data."""
    script = (REPO_ROOT / "backend" / "scripts" / "build_sidecar.ps1").read_text(encoding="utf-8")
    assert "--onedir" in script
    assert "--onefile" not in script
    assert "--collect-all onnxruntime" not in script
    assert "--collect-binaries onnxruntime" in script
    assert "--collect-submodules onnxruntime" in script
    assert "--collect-all torchvision" in script
    assert "insightface\\data\\objects" in script

    dev_ps1 = (REPO_ROOT / "scripts" / "dev.ps1").read_text(encoding="utf-8")
    assert "cab*.cab" in dev_ps1


def test_tauri_sidecar_config_and_wix_split_media() -> None:
    """Ensure Tauri sidecar bundle config maps _internal/ and models/ and splits MSI cabs below 2 GiB."""
    conf = json.loads((REPO_ROOT / "src-tauri" / "tauri.sidecar.conf.json").read_text(encoding="utf-8"))
    bundle = conf["bundle"]
    assert bundle["targets"] == ["msi"]
    assert bundle["externalBin"] == ["binaries/gallery-backend"]
    assert bundle["resources"]["../backend/build/models/"] == "models/"
    assert bundle["resources"]["../backend/build/sidecar/gallery-backend/_internal/"] == "_internal/"
    assert bundle["windows"]["wix"]["template"] == "wix/main.wxs"

    wxs = (REPO_ROOT / "src-tauri" / "wix" / "main.wxs").read_text(encoding="utf-8")
    assert 'Cabinet="app.cab"' not in wxs
    assert "<MediaTemplate" in wxs
    assert 'EmbedCab="no"' in wxs
    for token in ("{{product_name}}", "{{resources}}", "{{#each binaries", "{{#each resource_file_ids"):
        assert token in wxs


def test_frozen_onedir_config_and_data_dir_resolution(tmp_path: Path, monkeypatch) -> None:
    """Verify frozen --onedir layout resolves bundled config from _internal and data dir under LOCALAPPDATA."""
    internal_dir = tmp_path / "_internal"
    internal_dir.mkdir(parents=True)
    cfg_file = internal_dir / "config.yaml"
    cfg_file.write_text("scenes:\n  batch_size_gpu: 32\n", encoding="utf-8")
    local_app_data = tmp_path / "localappdata"

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal_dir), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    resolved_cfg = resolve_default_config_path()
    assert resolved_cfg == cfg_file
    assert load_config(resolved_cfg).scenes.batch_size_gpu == 32
    assert resolve_default_data_dir() == local_app_data / "PhotoGallery"


def test_built_sidecar_executable_under_msi_2gb_limit() -> None:
    """Guard against regression to >2 GiB monolithic sidecar binaries when artifacts are built."""
    binaries_dir = REPO_ROOT / "src-tauri" / "binaries"
    if not binaries_dir.exists():
        return
    exes = list(binaries_dir.glob("gallery-backend-*.exe"))
    for exe in exes:
        assert exe.stat().st_size < 2_147_483_648, f"{exe} exceeds 2 GiB MSI/NSIS file limit"
