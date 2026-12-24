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
    assert "--collect-submodules lumina_grouping" in script
    assert "--collect-all timm" in script
    assert "--collect-all safetensors" in script
    assert "insightface\\data\\objects" in script
    for excluded in (
        "--exclude-module pytest",
        "--exclude-module matplotlib",
        "--exclude-module tkinter",
        "--exclude-module torch.testing",
        "--exclude-module scipy.tests",
        "--exclude-module numpy.tests",
        "--exclude-module sklearn.tests",
    ):
        assert excluded in script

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
    monkeypatch.delenv("GALLERY_DATA_DIR", raising=False)

    resolved_cfg = resolve_default_config_path()
    assert resolved_cfg == cfg_file
    assert load_config(resolved_cfg).scenes.batch_size_gpu == 32
    assert resolve_default_data_dir() == local_app_data / "PhotoGallery"
    monkeypatch.setenv("GALLERY_DATA_DIR", str(tmp_path / "test gallery"))
    assert resolve_default_data_dir() == tmp_path / "test gallery"


def test_grouping_models_packaged_in_the_directory_the_sidecar_uses():
    stage = (REPO_ROOT / "backend/scripts/stage_models.py").read_text(encoding="utf-8")
    shell = (REPO_ROOT / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    assert 'grouping = Path("grouping/weights")' in stage
    assert "model.verify(target / grouping / model.filename)" in stage
    assert '.env("GALLERY_GROUPING_WEIGHTS", models.join("grouping/weights"))' in shell


def test_release_versions_match():
    import tomllib
    from backend import __version__
    for path in ["package.json", "frontend/package.json", "src-tauri/tauri.conf.json"]:
        assert json.loads((REPO_ROOT / path).read_text(encoding="utf-8"))["version"] == __version__
    for path, key in [("backend/pyproject.toml", "project"), ("src-tauri/Cargo.toml", "package")]:
        assert tomllib.loads((REPO_ROOT / path).read_text(encoding="utf-8"))[key]["version"] == __version__


def test_built_sidecar_executable_under_msi_2gb_limit() -> None:
    """Guard against regression to >2 GiB monolithic sidecar binaries when artifacts are built."""
    binaries_dir = REPO_ROOT / "src-tauri" / "binaries"
    if not binaries_dir.exists():
        return
    exes = list(binaries_dir.glob("gallery-backend-*.exe"))
    for exe in exes:
        assert exe.stat().st_size < 2_147_483_648, f"{exe} exceeds 2 GiB MSI/NSIS file limit"
