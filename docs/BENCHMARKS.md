# Lumina workspace measurements

These runs used temporary catalogs and generated or bundled images on Windows x64 on 24 December 2026. They did not use the owner's media.

## File indexing and memory

Run from the repository root in PowerShell.

```powershell
& .\backend\.venv\Scripts\python.exe -m scripts.benchmark_ingest --count 15000
& .\backend\.venv\Scripts\python.exe -m scripts.benchmark_gallery
```

The first command creates 15,000 distinct 640 × 480 JPEGs with a colored background and a numeric label. It measures the real folder walk, hashing, metadata extraction, WebP thumbnail creation and SQLite writes, followed by two passes over unchanged files. The three modes run in one Python process. The first pass starts with an empty catalog. The OS file cache stays warm.

| Pass | Elapsed | Files per second | Peak working set |
| --- | ---: | ---: | ---: |
| Initial index | 108.408 s | 138.4 | 122.8 MiB |
| Quick rescan | 14.796 s | 1,013.8 | 104.9 MiB |
| Full SHA-256 verification | 21.917 s | 684.4 | 109.0 MiB |

Memory is the Python process working set sampled every 25 ms. Short peaks can be missed. These single-run timings exclude fixture generation, AI models, grouping, GPU memory and the desktop UI. Full-resolution photos, complex scenes and external drives can take substantially longer. The benchmark checks the number of indexed or unchanged files on every pass and fails on errors.

The second command tests SQLite paging with 100,000 synthetic rows. Median first-page times across three runs were 12.6 ms for individual photos, 19.0 ms for grouped results and 15.2 ms for stacks only. Each page contains 120 tiles.

## Face recognition

Follow the [local pack setup](DESKTOP.md#try-the-larger-face-model) for the optional second model. These commands evaluate installed models and exercise a disposable large-model gallery with the workspace backend.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
& .\backend\.venv\Scripts\python.exe -m backend.services.recognition_benchmark --split holdout --cpu
& .\backend\.venv\Scripts\python.exe -m scripts.verify_release --workspace --device cuda --face-model buffalo_l
```

The CPU stress test uses six fixed face positions in the InsightFace group photo and one bundled portrait. Each subject appears in six variants including the original, dimming, blur, perspective skew, simulated glasses and a simulated head covering. The fixed positions keep labels consistent across models. Queries exclude the matching photo group. The benchmark compares centroid and multi-reference scoring, with a separate contrast-enhancement experiment. The default clustering distance is 0.42.

| Model and local fingerprint | Valid embeddings | Correct first result | Correctly grouped same-person pairs | False merges |
| --- | ---: | ---: | ---: | ---: |
| buffalo_s · `9120def6e188` | 42/42 | 42/42 | 105/105 | 0 |
| buffalo_l · `0fe159b3b557` | 42/42 | 42/42 | 105/105 | 0 |

All three configurations per model gave the same counts. Neither model abstained. The test reached its ceiling, so there is no measured accuracy advantage here. Lumina keeps the compact model as the default. A separate end-to-end test with the large pack on the RTX 2050 detected 12 faces in three fixture photos, used CUDA for all five InsightFace sessions and passed grouping, search, favorites, album, backup and restart checks.

These are repeated versions of seven source faces. They cannot measure recognition across ages, separate events or an owner's library. For a more representative test, pass `--manifest` with a private CSV or JSONL file containing `image_path,person_label,condition,split,photo_group`. Specify normalized `bbox_x1,bbox_y1,bbox_x2,bbox_y2` for group shots. Give images from one burst a shared group ID and keep identities and bursts separate across splits. Keep labels and reports outside Git.
