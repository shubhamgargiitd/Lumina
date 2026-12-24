$ErrorActionPreference = "Stop"
$env:HF_HUB_OFFLINE = "1"
$env:NO_ALBUMENTATIONS_UPDATE = "1"

$BackendDir = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent $BackendDir
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$SitePackagesDir = Join-Path $BackendDir ".venv\Lib\site-packages"
$BinariesDir = Join-Path $RepoRoot "src-tauri\binaries"
$BuildDir = Join-Path $BackendDir "build"
$SidecarDist = Join-Path $BuildDir "sidecar"
$SidecarName = "gallery-backend"
$SidecarDir = Join-Path $SidecarDist $SidecarName
$WorkDir = Join-Path $BuildDir "pyinstaller"
$InsightObjectsDir = Join-Path $SitePackagesDir "insightface\data\objects"

if (-not (Test-Path $VenvPython)) {
    throw "Backend venv not found at $VenvPython"
}
if (-not (Test-Path $InsightObjectsDir)) {
    throw "InsightFace objects directory not found at $InsightObjectsDir"
}

New-Item -ItemType Directory -Force -Path $BinariesDir | Out-Null
New-Item -ItemType Directory -Force -Path $SidecarDist | Out-Null

$env:PATH = "$(Join-Path $env:USERPROFILE '.cargo\bin');$env:PATH"
$TargetTriple = ((& rustc -vV) -match '^host: ') -replace '^host: ', ''
if ($LASTEXITCODE -ne 0 -or -not $TargetTriple) { throw "Could not determine rustc host triple" }

$OutName = "gallery-backend-$TargetTriple"
Write-Host "Building PyInstaller sidecar (--onedir): $OutName"

& $VenvPython -m PyInstaller `
    --noconfirm `
    --clean `
    --paths $RepoRoot `
    --onedir `
    --name $SidecarName `
    --distpath $SidecarDist `
    --workpath $WorkDir `
    --specpath $BuildDir `
    --add-data "$BackendDir\config.yaml;." `
    --add-data "$InsightObjectsDir;objects" `
    --collect-submodules onnxruntime `
    --collect-binaries onnxruntime `
    --copy-metadata onnxruntime-gpu `
    --collect-all torchvision `
    --collect-all reverse_geocoder `
    --collect-all open_clip `
    --collect-submodules lumina_grouping `
    --collect-all timm `
    --collect-all safetensors `
    --collect-all insightface `
    --exclude-module pytest `
    --exclude-module matplotlib `
    --exclude-module tkinter `
    --exclude-module torch.testing `
    --exclude-module scipy.tests `
    --exclude-module numpy.tests `
    --exclude-module sklearn.tests `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.lifespan.on `
    (Join-Path $BackendDir "main.py")

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$SidecarExe = Join-Path $SidecarDir "$SidecarName.exe"
if (-not (Test-Path $SidecarExe)) {
    throw "Expected PyInstaller sidecar executable not found at $SidecarExe"
}

$InternalDir = Join-Path $SidecarDir "_internal"
if (Test-Path $InternalDir) {
    Get-ChildItem -Path $InternalDir -Recurse -File -Filter "*.lib" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    $TrtDll = Join-Path $InternalDir "onnxruntime\capi\onnxruntime_providers_tensorrt.dll"
    if (Test-Path $TrtDll) {
        Remove-Item -Force $TrtDll -ErrorAction SilentlyContinue
    }
}

Copy-Item -Force $SidecarExe (Join-Path $BinariesDir "$OutName.exe")
if (Test-Path $WorkDir) {
    $expected = [IO.Path]::GetFullPath((Join-Path $RepoRoot 'backend\build\pyinstaller'))
    if ((Resolve-Path -LiteralPath $WorkDir).Path -ne $expected -or (Get-Item -LiteralPath $WorkDir).LinkType) {
        throw "Unexpected PyInstaller work directory: $WorkDir"
    }
    Remove-Item -LiteralPath $expected -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "Sidecar built at $BinariesDir\$OutName.exe (runtime dir: $InternalDir)"
& $VenvPython (Join-Path $PSScriptRoot "stage_models.py")
exit $LASTEXITCODE
