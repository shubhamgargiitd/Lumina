# Lumina for this Windows workspace

Open **Lumina-V3.0.exe** in the project root. It starts the local backend on a private loopback port and opens the embedded gallery. Keep this project in its build location with its Python environment, local weights and data folder. This is the smallest option for this computer. It uses the existing workspace catalog in `data/desktop`.

## First scan and People review

1. Click **Add Folder** and select the folder containing your photos. Leave Lumina open and the drive connected during the first scan. The app indexes files in place. Keep a separate backup of your originals.
2. After face processing finishes, open **People**. **Minimum appearances** starts at **5+ photos**. Lumina counts distinct photos and always includes anyone you named. Choose **All people**, 3, 5, 10, 20 or 50 photos. The app remembers your choice on this computer. **Show all** reveals smaller groups. Hiding a group leaves its photos and face data intact.
3. When there is a likely match, **Are these the same person?** shows two face crops. The second group can be smaller than your minimum. Lumina skips pairs that share a photo or were marked as different. On large libraries the automatic check looks at a shortlist. Use **Find matches** on a profile to check more broadly.
4. Click **Review merge** to see sample photos and the combined photo count. Check the name you want to keep and use **Make Target** to switch if needed. Only **Confirm Merge** combines the suggested profiles. **Undo Merge** reverses the latest eligible merge.
5. Use **Different people** to keep the profiles separate. Reverse this under **Separated Pairs**. Choose **Later** to hide a suggestion until you restore snoozed matches under **Find matches** on the first profile.

## Organize photos in V3.0

- Use **Ctrl+click** to select individual photos, **Shift+click** for a range and **Ctrl+A** for up to 5,000 results. Selecting a collapsed stack picks its cover. Open the stack to choose individual members.
- Select two to four photos to compare them. Mark favorites with the heart or **F** in the viewer. Change album membership from the selection bar. Undo reverses only the entries changed by the last action. Removing an album leaves the original files in place.
- Press **Ctrl+F** or **/** to search. Choose a description or file name, refine the results with **Filters**, or use **Find similar** for up to 60 other indexed images.
- In the viewer, use the wheel or double-click to zoom, drag to pan, **0** to fit, **1** for actual size, **I** for details, **Shift+F** for faces, and **Esc** to close.

## Windows delivery

The V3.0 executable uses the environment and models in this project. Keep it here. Older installations and installers are unnecessary on this computer. To test the workspace backend with disposable images, run `backend\.venv\Scripts\python.exe -m scripts.verify_release --workspace --device both` from the project root.

## Try V3.0 on a separate catalog

Close any running Lumina windows. In PowerShell at the project root, run the following to start with a fresh catalog and isolated WebView settings. Add a small test folder in that window. The test catalog stays on disk in the printed location.

```powershell
& {
    $testRoot = Join-Path $env:LOCALAPPDATA ("Lumina-Test-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $testRoot | Out-Null
    Write-Output $testRoot
    $start = [System.Diagnostics.ProcessStartInfo]::new()
    $start.FileName = (Resolve-Path .\Lumina-V3.0.exe).Path
    $start.UseShellExecute = $false
    $start.EnvironmentVariables.Remove("GALLERY_DEV_BACKEND_URL")
    $start.EnvironmentVariables["GALLERY_DATA_DIR"] = Join-Path $testRoot "catalog"
    $start.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = Join-Path $testRoot "webview"
    [System.Diagnostics.Process]::Start($start) | Out-Null
}
```

Normal launches use the shared desktop catalog. A full rollback requires matching prior backend code, dependencies and catalog backup.

## Verify file integrity

Hover over a folder in the sidebar or focus its row with the keyboard. Use the circular arrow for a quick rescan. Use the shield **Verify file integrity** and confirm **Verify files** to recompute SHA-256 for every supported image, including those with unchanged size and modification time.

The full check compares each digest with the previous catalog entry, retries previously unreadable images, updates the index and removes entries for missing files. A disconnected folder keeps its index. The progress bar reports changes and errors. Verification cannot distinguish intentional edits from corruption or repair originals. Keep an independent backup. An interrupted check keeps its verification mode on restart.

## Working with stacks

- **Add Folder** starts a scan. The folder’s rescan button checks for changes. Enable the watcher in Settings to scan automatically while Lumina is open.
- In **All Photos**, **Grouped** shows one cover per accepted stack. Click the stack count above the grid to see only stacks. Click a numbered tile to browse every member. Select any member to view it full size.
- **Stack explanations & manual fixes (V2.3):** Open a stack to view its grouping reason (e.g. exact SHA-256 copy, edited copy, or similar shots). Click **Remove** on an outlier, **Split stack** to dissolve an incorrect automatic group, or **Combine photos** to manually merge individual photos/stacks. Click **Undo stack edit** to revert the last manual stack change. Uncertain borderline pairs stay separate and can be confirmed or dismissed from the **Review N uncertain match** bar without silently collapsing.
- **Best-shot cover & eye state (V2.4):** Automatic cover selection combines local edge sharpness, quiet-region noise stability, highlight/shadow exposure balance, resolution, and (when 106-point face landmarks are sufficiently clear) local eye openness (`eye_openness` / `eye_state`). Click **Compare covers** inside a stack to view factor scores, **Pin** a photo as cover (preserved across scans), or **Reset pin** to restore automatic selection. Low-resolution, heavily dark, or occluded faces safely fall back to `unknown` rather than guessing closed eyes.
- **Set cover** pins a photo. **Ungroup** shows the members individually. Click a **Regroup** badge and confirm with **Regroup** to collapse them again. These choices are stored for that set of files. If members change, Lumina may create a different stack.
- Turn **Grouped** off for a flat view. Searches, dates, people, categories and trips show individual matches. Folder views group within the folder. A cover or ungrouping change applies to the stack across the library.
- **Duplicates** lists exact copies and near duplicates from the same stack records used by All Photos. Accepting or dismissing an uncertain pair updates the shared review queue.

## Reuniting fragmented People profiles (V2)

- **Find likely matches:** In the **People** tab, click **Find matches** on any person card (or inside its **Faces** dialog). Lumina compares up to 12 diverse face examples per profile offline using local embeddings and shows up to 5 ranked candidates side by side with sample face crops and similarity reasons. Nothing is merged automatically.
- **Review or dismiss suggestions:** Use the arrow keys or click a candidate to compare faces side by side. Click **Review** (or check multiple candidates and click **Review N Selected**), pick which profile name and avatar to keep, inspect the distinct-photo union, and click **Confirm Merge**. Click **Different people** to durably suppress that pair, or **Later** to snooze it temporarily. Manage reversed **Different people** decisions under **Separated Pairs**.
- **Manual multi-profile merge:** If a match is missed (for example due to heavy blur, side profile, headwear or lighting), click **Merge People** in the **People** toolbar, click all profiles to combine (clicking avatars only toggles selection and never merges), choose the surviving **Target** with **Set target** / **Make Target**, inspect the distinct-photo union and sample faces, and click **Confirm Merge** (or **Cancel**). Profiles that share a photo require an extra conflict confirmation checkbox.
- **Undo:** Click **Undo** in the confirmation banner or **Undo Merge** in the **People** toolbar (available across restarts and reclusters unless a conflicting edit was later made to the merged profile).

## Recovering unassigned faces & local models (V2.1–V2.2)

- **Find missing photos / Unassigned Faces (V2.1):** Click **Find missing photos** on a person card or **Unassigned Faces** in the **People** toolbar to inspect detected faces that DBSCAN left ungrouped. Switch between centroid and opt-in multi-exemplar ranking or **Browse all**, inspect the full-photo bbox overlay, assign confirmed faces cleanly, **Reject** wrong suggestions, **Later** snooze candidates, or **Undo Assignment**.
- **Local face models (V2.2):** `buffalo_s` (`9120def6e188`, 512-d) remains the offline default. Embeddings stored in different `(model, fingerprint, preprocessing, dim)` spaces are strictly isolated so incompatible vectors never mix. Larger packs (e.g. `buffalo_l`) can be validated and imported offline via `backend.pipelines.face_adapter`.

### Try the larger face model

The workspace supports an optional local `buffalo_l` pack. Download the archive from the [InsightFace release](https://github.com/deepinsight/insightface/releases/tag/v0.7) if needed. Review the [model terms](https://github.com/deepinsight/insightface/tree/master/model_zoo) before use. The application never downloads the weights automatically. Import an existing archive once from the repository root.

```powershell
& .\backend\.venv\Scripts\python.exe -m backend.pipelines.face_adapter import --source "$env:USERPROFILE\Downloads\buffalo_l.zip" --name buffalo_l
```

Close Lumina, then run the following in PowerShell to start a separate persistent catalog for comparison. Reuse the command to reopen it. Double-click the usual executable to return to the original catalog.

```powershell
& .\scripts\open_model_catalog.ps1
```

Before adding any folders, open **Settings & Hardware**, select **buffalo_l (large)** and save. Choose **Add Folder** to index files in place. Both catalogs reference the same originals and maintain separate thumbnails, face profiles and manual corrections. Model selection locks once folders are added, protecting existing People edits. For the default small pack, continue using the original catalog. The current standalone packaging script includes only the small pack.

## Local data and limitations

The desktop catalog is in `data/desktop/gallery.db`. The development catalog in `data/gallery.db` is separate. Removing a folder from Lumina removes its index entry and cached previews. Original files stay on disk.

The app processes still images. The first analysis can take many minutes. The engine verifies edits with local features and uses capture times for similar shots. Missing timestamps can prevent automatic stacks. Local eye-state checks only score clear frontal faces with 106-point landmarks; blurred, tiny, masked, or extreme profile eyes remain `unknown`.

## Persistent caches & incremental indexing (V2.5)

Derived features (`cache.db` next to `gallery.db`) store SHA-256 content-addressed DINOv2/SigLIP/pHash features, content-only pair geometry, face detections/embeddings/eye state, and OpenCLIP scene/prompt embeddings without pickle. Unchanged rescans, exact binary copies, renames, single-photo edits, and removals reuse prior results across restarts. Temporarily disconnected folders mark `offline` without deleting indexed photos or manual stack/people decisions. Use **Settings & Hardware -> Rebuild Caches** to clear derived caches while preserving manual edits. If `cache.db` becomes corrupted, Lumina quarantines and recreates it automatically without modifying `gallery.db`.

## Recovering from an interruption

Reopen Lumina with the same catalog to resume queued or interrupted scans. Lumina checkpoints completed folders and pipeline stages. A partly processed folder or stage can run again. A normal shutdown may wait for the current folder. Failed or cancelled scans require a new rescan. Use **Retry now** on the startup screen to repeat a health check. Local diagnostic events rotate in the catalog directory.

## Catalog backups

Use **Settings & Hardware -> Catalog backups -> Back up now**. Lumina also attempts a snapshot before opening an existing catalog for migration, every 24 hours while running and after a clean worker shutdown. Check Settings for failures. Seven automatic snapshots are retained. Manual and baseline snapshots stay until you remove them.

The snapshots contain private catalog metadata, face embeddings and manual corrections. They exclude original files, settings, thumbnails, models and derived cache files. Keep a separate protected copy of your originals and backups on another drive for disk failure.

Close Lumina before recovery. This PowerShell example verifies the latest snapshot and creates a separate directory. Choose an earlier snapshot when the latest one already contains an unwanted edit.

```powershell
$copy = Get-ChildItem -LiteralPath .\data\desktop\backups -Filter '*.sqlite' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (!$copy) { throw "No catalog backup found" }
$recovered = Join-Path (Resolve-Path .\data).Path ("recovered-" + [guid]::NewGuid())
& .\backend\.venv\Scripts\python.exe -m backend.services.catalog_backup restore $copy.FullName $recovered
if ($LASTEXITCODE -ne 0) { throw "Restore failed" }
$start = [System.Diagnostics.ProcessStartInfo]::new()
$start.FileName = (Resolve-Path .\Lumina-V3.0.exe).Path
$start.UseShellExecute = $false
$start.EnvironmentVariables.Remove("GALLERY_DEV_BACKEND_URL")
$start.EnvironmentVariables["GALLERY_DATA_DIR"] = $recovered
$start.EnvironmentVariables["WEBVIEW2_USER_DATA_FOLDER"] = Join-Path $recovered "webview"
[System.Diagnostics.Process]::Start($start) | Out-Null
```

Only the restored copy has pending scans cancelled. It still references the original photo folders. Preview files may need regeneration. A normal double-click continues to use the original desktop catalog.

## Rebuild

Run `powershell -ExecutionPolicy Bypass -File scripts/build_desktop.ps1 -OutputName Lumina-V3.0.exe` with Lumina closed. This embeds the React bundle and binds the executable to this checkout. Rebuild if the checkout moves. Reserve `npm run build:sidecar` for producing a new standalone installer. That build stages about 6.83 GiB twice and writes about 4.84 GiB of release files, plus compiler and WiX temporary data.
