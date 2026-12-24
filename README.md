# Lumina Photo Gallery

Local, offline desktop photo gallery application built with **Tauri v2**, **React + TypeScript + Tailwind CSS**, and a **Python FastAPI + SQLite (WAL)** AI indexing backend.

For the existing Windows workspace, open **Lumina-V3.0.exe**. See [the desktop guide](docs/DESKTOP.md) for People suggestions, visibility settings, album and favorite workflows, comparison, visual search, viewer shortcuts, backups and standalone packaging.

## Starting from a GitHub clone

This repository contains the application source, tests, dependency lockfiles and Windows build scripts. The desktop executable, private gallery, face data, cached models and local environments stay on the original computer.

1. Follow the [Windows prerequisites](#restore-on-windows-x64). From the original workspace, copy only the following model directories to the same paths in your checkout. Preserve the OpenCLIP cache layout and ensure the weight files are readable.
   - `data/models/insightface/models/buffalo_s/` for face detection and recognition
   - `data/models/open_clip/` for visual search and categories
   - `data/grouping/weights/` for DINOv2 and SigLIP. The [grouping guide](docs/GROUPING.md) also explains how to download these two checkpoints.
2. Run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/restore.ps1` from the repository root to restore dependencies and run the checks.
3. Run `npm run build:desktop -- -OutputName Lumina-V3.0.exe` to build a launcher for the current checkout. Keep it in this folder. Open it and choose **Add Folder** to index your own photos locally.

## Features
- **Incremental Indexing (`backend/ingest.py`, `backend/db.py`):** Quick rescans reuse unchanged file metadata. **Verify file integrity** reads every supported file and checks its SHA-256 digest. Lumina records unreadable images and caches 300-pixel WebP thumbnails.
- **People Clustering (`backend/pipelines/faces.py`):** `insightface` (`buffalo_s` by default, optional `buffalo_l` for new catalogs) with `onnxruntime` (CUDA GPU when available, CPU fallback) + cosine `DBSCAN` clustering and cropped WebP face avatars.
- **Trips & Locations (`backend/pipelines/locations.py`):** `DBSCAN` (`metric="haversine"`) on EXIF GPS coordinates, automatic split at >48h gaps, and offline naming via `reverse_geocoder`.
- **Scenes & Categories (`backend/pipelines/scenes.py`):** Memory-safe batched `open_clip` (`ViT-B-32`) encoding, configurable zero-shot category prompts in `backend/config.yaml`, and unsupervised `HDBSCAN` visual theme discovery.
- **Desktop UI (`frontend/`, `src-tauri/`):** Splash screen polling `/health`, native OS folder picker (`tauri-plugin-dialog`), `@tanstack/react-virtual` virtualized photo grid, full-res Lightbox with EXIF & face boxes, live SSE progress bar (`/events/progress`), and automatic backend process cleanup on exit (`tauri-plugin-shell`).

## Development Quickstart

For the standalone offline grouping engine, see [Precision-first photo grouping](docs/GROUPING.md).
It writes a separate SQLite database and includes a [labeled accuracy benchmark](grouping_benchmark/README.md).
The desktop gallery uses the same grouping features with its own catalog, cache and manual corrections.

### Start from source on Windows

Run `npm run dev` from the repository root. Before Tauri starts, the
`predev` script checks the root CLI and frontend dependencies against their
npm lockfiles. It runs `npm ci` for missing or mismatched installations and
uses `uv sync` with Python 3.12 in `backend/.venv`. The repository includes
`backend/uv.lock`. The development setup enforces that lock. An explicit
`GALLERY_DEV_BACKEND_URL` skips local Python setup.

The first run requires registry access or populated package caches.
On success, Tauri starts Vite at 127.0.0.1:5173 and runs the backend from
source. No installer is created. Run `npm run test:dev` to check the
dependency setup logic offline using temporary fixtures.

### Restore on Windows x64

Use a checkout on C with Node 22.16+, npm, uv, Python 3.12, Rust MSVC,
Visual Studio C++ build tools and the offline model files in `data/models`.
Use an x64 developer PowerShell with the MSVC linker first on PATH.
The CUDA tests require an NVIDIA GPU and compatible driver.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/restore.ps1
```

The first run needs PyPI, the PyTorch CUDA 12.6 index, npm and any missing
Cargo crates. The restore enforces the checked-in Python lockfile with `uv sync --locked`.
The project uses the GPU ONNX Runtime wheel for both GPU and CPU execution.
Installing the CPU wheel alongside it can overwrite the same Python module.
Both npm projects use `npm ci` and Cargo tests use `--locked`.

Add `-Build` only for the final package. Keep the MSI together with
all external CAB files under `src-tauri/target/release/bundle/msi`.
To test a staged backend without downloading packages, run
`backend\.venv\Scripts\python.exe scripts/verify_release.py`. This uses the
Python standard library, Node 22.16+ and disposable galleries to exercise CPU
and CUDA inference, image search, thumbnail retrieval and graceful shutdown.
Each mode restarts the backend against the same temporary database to check
settings, photo IDs, thumbnail availability and the original fixture bytes.
The CPU pass checks the TypeScript HTTP client against the running backend's
OpenAPI schema. Only native IPC and file dialog imports are stubbed in that
check. The source check still uses esbuild and the development Python environment.

### Check an existing Windows build

In PowerShell, set `$release` to the directory containing both executables,
`_internal` and `models`. The desktop check requires an interactive Windows
session. It starts with an isolated WebView profile and gallery.

```powershell
$release = (Resolve-Path 'src-tauri/target/release').Path
backend\.venv\Scripts\python.exe scripts/verify_release.py --release $release
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify_shell.ps1 -ReleaseDir $release
```

Use `--device cpu` to test on a machine without CUDA. To check a split MSI,
pass the full installer path to `scripts/verify_installer.ps1 -Msi` and the
matching staged application directory to `-ReleaseDir`. This checks the file
identifiers and sizes in the external cabinets against the MSI, compares both
executable hashes and writes SHA256SUMS.txt next to the package. It uses the
WiX 3.14.1 deployment libraries in Tauri's cache. Supply `-WixDir` to use
another installed copy. Installation and uninstallation still require a
separate test in a clean Windows profile.

### Performance and face recognition

See [the benchmark guide](docs/BENCHMARKS.md) for reproducible indexing, memory,
paging and model comparisons. The [desktop guide](docs/DESKTOP.md) explains
how to try the optional larger pack in a separate catalog. Keep all models,
private images, labels and generated reports outside source control.

### Backend tests
```powershell
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

### Packaging as a PyInstaller Sidecar
```powershell
npm run build:sidecar
```
