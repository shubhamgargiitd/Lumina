# Lumina Photo Gallery

Browse, search and organize photos on **Windows x64**. Lumina indexes folders in place, stores its catalog locally and runs offline after setup. Try searching for “beach at sunset”, finding similar shots or comparing the sharpest photos in a stack.

**[Download Lumina for Windows](https://github.com/shubhamgargiitd/Lumina/releases/latest/download/Lumina-Windows-x64.zip)** · [Release notes and checksum](https://github.com/shubhamgargiitd/Lumina/releases/latest) · [Desktop guide](docs/DESKTOP.md)

## Install and open

**Private People build** · If you have **Lumina-Windows-x64-People.zip**, start at step 2. This ZIP includes the 128 MB InsightFace `buffalo_s` archive. **Setup.cmd installs People automatically** without a separate face model download or prompt. The other models and Python dependencies still require internet access. Review the [InsightFace terms](https://github.com/deepinsight/insightface#license) before setup. The pretrained model is restricted to non-commercial research.

1. Download **Lumina-Windows-x64.zip** under Releases. GitHub’s **Source code** archives are for developers and omit the executable.
2. Right-click the ZIP, choose **Extract All** and pick a short, writable location outside cloud sync. Keep the extracted folder together.
3. Double-click **Setup.cmd** inside the folder containing **Lumina.exe**. Leave the window open until it reports success. First setup needs internet access and several GB of downloads.
4. Open **Lumina.exe**. Choose **Add Folder**, select a small folder of photos and wait for indexing. Once previews appear, try **Grouped**, **Find similar** and the heart button. On later visits just open **Lumina.exe**.

Use a 64-bit Intel or AMD Windows PC. Allow **15 GB of free space** for setup and additional room for thumbnails and backups. An NVIDIA GPU is optional. CPU indexing can take a while. The release includes the desktop UI. You do not need Node, Rust or a compiler.

The ZIP is unsigned. Download from this repository and check the SHA-256 against **SHA256SUMS.txt** on the release page. From PowerShell in your downloads folder run

```powershell
Get-FileHash .\Lumina-Windows-x64*.zip -Algorithm SHA256
```

### What setup downloads

Setup uses [uv](https://github.com/astral-sh/uv/releases/tag/0.12.19) to install Python 3.12 if needed and the locked backend packages from PyPI and PyTorch. The same build supports CPU and CUDA. Models come directly from their publishers. Setup checks their SHA-256 hashes and runs a startup check in a temporary gallery.

| Feature | Model | Default |
| --- | --- | --- |
| Text search, similar photos and scene categories | [OpenCLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | 605 MB |
| Stacks and near duplicates | [DINOv2](https://huggingface.co/timm/vit_large_patch14_dinov2.lvd142m) and [SigLIP](https://huggingface.co/timm/vit_base_patch16_siglip_224.webli) | 1.59 GB |
| People and face grouping | [InsightFace buffalo_s](https://github.com/deepinsight/insightface/releases/tag/v0.7) | Optional, 128 MB |

**Standard ZIP only** · People is off on a fresh standard install. InsightFace restricts its pretrained models to non-commercial research. Review the [upstream terms](https://github.com/deepinsight/insightface#license) first. Only if your use is permitted, close Lumina and run the following in PowerShell from the extracted folder. Then reopen Lumina and rescan your folders.

```powershell
.\backend\.venv\Scripts\python.exe -m scripts.setup_models --include-faces
```

### Your library

- Add JPEG, PNG, WebP, BMP, TIFF, HEIC or HEIF files. Lumina reads originals in place. Removing a folder from the gallery leaves the files on disk.
- The app runs a local service on 127.0.0.1 with a per-session token. Photos stay on your PC. The catalog can contain file paths, GPS coordinates, thumbnails and face data. **Keep the entire data folder private.**
- Choose **Settings & Hardware → Catalog backups → Back up now**. Keep a separate backup of your original photos. For updates, close Lumina, back up the whole `data` folder and extract the new release separately. Copy the old `data\desktop` folder into the new `data` folder before opening the new version. Keep the old copy until you verify the upgrade. Run setup in the new folder and reinstall optional models as needed.
- To remove Lumina, close it and save any catalogs and originals you want to keep outside the app directory before removing the extracted folder. Shared uv caches and Python installations can remain.

### Troubleshooting

- **Setup stopped** — check disk space and access to GitHub, PyPI, PyTorch and Hugging Face. Run Setup.cmd again. It verifies completed model files and retries missing files. For a checksum error, move only the named damaged file aside first.
- **Missing runtime or blank window** — check the [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) and [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). If the folder moved, rerun setup before launching.
- **Slow scan** — start with a smaller folder. For GPU issues, turn off GPU preference in Settings and rescan. Check that the photo drive is connected.
- **People empty** — see the optional model instructions above and [People controls](docs/DESKTOP.md#people).

## Starting from a GitHub clone

### Restore on Windows x64

Install Git, Node 22.16+ with npm, Rust stable with the x64 MSVC toolchain and Visual Studio C++ Build Tools with a Windows SDK. Setup locates uv or downloads it. From PowerShell run

```powershell
git clone https://github.com/shubhamgargiitd/Lumina.git
cd Lumina
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Dev
npm.cmd ci
npm.cmd --prefix frontend ci
npm.cmd run build:desktop
.\Lumina.exe
```

Use `npm.cmd run dev` for live development. It checks the lockfiles and starts Vite and Tauri. Development uses `data/gallery.db`. The built launcher uses `data/desktop/gallery.db`. Keep the launcher alongside the backend directory.

### Check an existing Windows build

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify_shell.ps1 -WorkspaceExe .\Lumina.exe
.\backend\.venv\Scripts\python.exe scripts/verify_release.py --workspace --device cpu --without-faces
```

The checks use temporary galleries. The shell check requires an interactive Windows session. See [benchmarks](docs/BENCHMARKS.md) for performance measurements.

### Package a Windows ZIP

Build the launcher first, then run `backend\.venv\Scripts\python.exe scripts/package_windows.py` from a Git checkout. The script writes the ZIP and SHA256SUMS.txt to `release-archive/`. Only runtime source files, guides, setup scripts and Lumina.exe go into the ZIP.

For the private research build, append `--include-faces`. The packager checks the original `data/models/insightface/models/buffalo_s.zip` against its pinned SHA-256 and includes just that model archive. The ZIP and checksum go to `release-archive/people/`. Confirm redistribution rights with InsightFace before sharing a build containing weights.

### Packaging as a PyInstaller sidecar

The experimental `npm.cmd run build:sidecar` workflow stages local models and builds a separate MSI with external CAB files. It requires additional dependencies, disk space and local weights including buffalo_s. Keep that build private and check all third-party terms before distributing anything containing weights. The GitHub download uses the ZIP workflow above.

See [all guides](docs/README.md) for backups, the standalone grouping engine and development notes.
