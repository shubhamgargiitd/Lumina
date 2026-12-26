# Lumina desktop guide

Follow [Install and open](../README.md#install-and-open) once. Then open **Lumina.exe** from the extracted Windows folder. Keep it with the backend, models and catalog.

## Add and verify photos

1. Choose **Add Folder** and select a folder of still images. Leave the drive connected while Lumina indexes the files in place.
2. Hover over the folder or focus it with the keyboard. Use the **circular arrow** for a quick rescan. Enable the watcher in Settings to check for changes while Lumina is open.
3. For a full check, choose the **shield > Verify file integrity > Verify files**. Lumina recomputes SHA-256 even when size and modification time match. It reports changes and errors, indexes changed files and removes missing entries from the catalog.

Verification cannot repair damaged originals. Removing a folder from Lumina leaves the originals on disk. Disconnected folders keep their index.

## Browse and organize

| Task | Control |
| --- | --- |
| Search by description or filename | Ctrl+F or /, then use **Filters** or **Find similar** |
| Select photos | Ctrl+click to toggle, Shift+click for a range, Ctrl+A for up to 5,000 results |
| Compare or add to an album | Use the selection bar. Compare accepts two to four photos |
| Mark a favorite | Click the heart or press F in the viewer |
| Navigate and zoom | Arrow keys to move, wheel or double-click to zoom, drag to pan, 0 to fit, 1 for actual size |
| View details or faces | I for details, Shift+F for face boxes, Esc to close |

Deleting an album leaves its photos in the library. Use **Undo** to reverse the last supported edit.

## People

In the private People build, **Setup.cmd** installs the included `buffalo_s` model. With the standard ZIP, follow the [model terms and setup instructions](../README.md#what-setup-downloads) to enable People. Rescan existing folders to pick up faces in photos indexed before installation.

**Minimum appearances** starts at five distinct photos. Named profiles stay visible. Choose **Show all** to see smaller groups.

- **Review merge** previews a suggested match. Choose **Make Target** to keep a particular profile, then **Confirm Merge**. **Find matches** searches more widely. Use **Merge People** for manual selections.
- **Different people** prevents repeat suggestions. Reverse this under **Separated Pairs**. **Later** postpones a suggestion. **Undo Merge** reverses the latest eligible merge.
- **Find missing photos** and **Unassigned Faces** let you review, assign or reject faces. Use **Undo Assignment** to reverse an assignment.

## Stacks and duplicates

Turn on **Grouped** in All Photos or a folder. Open a numbered tile to see its members. Selecting a collapsed stack selects its cover.

- **Compare covers** shows how sharpness, exposure, resolution and eye state affected the choice. **Pin** keeps your choice until you reset it or the group changes.
- **Ungroup** shows members individually. **Regroup** collapses them again. Use **Remove**, **Split stack** or **Combine photos** to correct membership. **Undo stack edit** reverses the last correction.
- **Duplicates** uses the same stack records. Review uncertain pairs before accepting or dismissing them. Missing timestamps can prevent similar shots from grouping.

## Try the larger face model

If `buffalo_l` is already installed, skip the import. Otherwise download the archive from the [InsightFace release](https://github.com/deepinsight/insightface/releases/tag/v0.7). Review the [model terms](https://github.com/deepinsight/insightface/tree/master/model_zoo) before use. The application never downloads the weights automatically. Import an existing archive once from the repository root.

```powershell
& .\backend\.venv\Scripts\python.exe -m backend.pipelines.face_adapter import --source "$env:USERPROFILE\Downloads\buffalo_l.zip" --name buffalo_l
```

Close Lumina, then run the following in PowerShell from the app folder to start a separate persistent catalog for comparison. Reuse the command to reopen it. Double-click the usual executable to return to the original catalog.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/open_model_catalog.ps1
```

Before adding folders, choose **Settings & Hardware > Face recognition model > buffalo_l (large)** and save. Add the same folder to compare results. Each catalog keeps its own People edits and thumbnails. Model selection locks once you add a folder. The standalone installer includes only `buffalo_s`.

See the [benchmark results](BENCHMARKS.md#face-recognition) for a comparison of the two models.

## Troubleshooting

- **Interrupted scan** — Reopen the same catalog to resume. Rescan failed or cancelled jobs.
- **Stale previews** — Use **Settings & Hardware > Rebuild Caches**. Manual edits remain in the catalog.
- **Unexpected library** — The desktop catalog is `data/desktop/gallery.db`. Development uses `data/gallery.db` and model comparisons use `data/model-comparison`.

## Catalog backups

Choose **Settings & Hardware > Catalog backups > Back up now**. Lumina keeps seven automatic snapshots. Manual snapshots remain until removed.

Snapshots include private metadata, face embeddings and corrections. Back up originals and settings separately. Thumbnails, models and caches are excluded.

<details>
<summary>Restore a snapshot into a separate catalog</summary>

Close Lumina before recovery. This PowerShell example verifies the latest snapshot and creates a separate directory. Choose an earlier snapshot when the latest one already contains an unwanted edit.

```powershell
$copy = Get-ChildItem -LiteralPath .\data\desktop\backups -Filter '*.sqlite' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (!$copy) { throw "No catalog backup found" }
$recovered = Join-Path (Resolve-Path .\data).Path ("recovered-" + [guid]::NewGuid())
& .\backend\.venv\Scripts\python.exe -m backend.services.catalog_backup restore $copy.FullName $recovered
if ($LASTEXITCODE -ne 0) { throw "Restore failed" }
$start = [System.Diagnostics.ProcessStartInfo]::new()
$start.FileName = (Resolve-Path .\Lumina.exe).Path
$start.UseShellExecute = $false
$start.EnvironmentVariables.Remove("GALLERY_DEV_BACKEND_URL")
$start.EnvironmentVariables["GALLERY_DATA_DIR"] = $recovered
$start.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = Join-Path $recovered "webview"
[System.Diagnostics.Process]::Start($start) | Out-Null
```

Only the restored copy has pending scans cancelled. It still references the original photo folders. Preview files may need regeneration. A normal double-click continues to use the original desktop catalog.


</details>

## Rebuild

To rebuild from source, follow the [Windows build guide](../README.md#starting-from-a-github-clone).
