param([switch]$Build)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($PWD.Drive.Name -ne 'C') { throw 'Run from a checkout on C.' }
$cache = (New-Item -Force -Type Directory backend\build\cache).FullName
$env:UV_CACHE_DIR = "$cache\uv"
$env:npm_config_cache = "$cache\npm"
$env:TEMP = $env:TMP = (New-Item -Force -Type Directory "$cache\temp").FullName
$env:CARGO_TARGET_DIR = "$PWD\src-tauri\target"
$env:UV_PROJECT_ENVIRONMENT = "$PWD\backend\.venv"
$py = "$env:UV_PROJECT_ENVIRONMENT\Scripts\python.exe"
function Invoke-LuminaStep {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program $Arguments failed ($LASTEXITCODE)" }
}
if (!(Test-Path backend\uv.lock)) {
    Invoke-LuminaStep uv @('lock','--project','backend','--python','3.12')
}
Invoke-LuminaStep uv @('sync','--locked','--project','backend','--python','3.12','--all-extras')
Invoke-LuminaStep $py @('-c',"from importlib.metadata import distributions; names = {d.name.lower() for d in distributions()}; assert 'onnxruntime-gpu' in names and 'onnxruntime' not in names")
Invoke-LuminaStep npm.cmd @('ci','--no-audit')
Invoke-LuminaStep npm.cmd @('--prefix','frontend','ci','--no-audit')
Invoke-LuminaStep npm.cmd @('--prefix','frontend','run','build')
$env:HF_HUB_OFFLINE = '1'
$env:NO_ALBUMENTATIONS_UPDATE = '1'
$env:GALLERY_MODELS_DIR = "$PWD\data\models"
Invoke-LuminaStep $py @('-m','pytest','backend/tests','-q')
Invoke-LuminaStep npm.cmd @('run','test:dev')
Invoke-LuminaStep node @('--experimental-strip-types','--test','frontend/tests/grid-progress.test.mjs')
Invoke-LuminaStep node @('frontend/tests/api-contract.mjs')
Invoke-LuminaStep $py @('-m','scripts.verify_gpu')
Invoke-LuminaStep $py @('-m','scripts.verify_startup')
Invoke-LuminaStep cargo @('test','--locked','--manifest-path','src-tauri/Cargo.toml')
if ($Build) {
    if ((Get-PSDrive C).Free -lt 12GB) { throw 'Insufficient build space on C.' }
    Invoke-LuminaStep npm.cmd @('run','build:sidecar')
    $packages = @(Get-ChildItem "$env:CARGO_TARGET_DIR\release\bundle\msi" -File -Filter '*.msi')
    if ($packages.Count -ne 1) { throw 'Expected exactly one Windows installer in the build output.' }
    & "$PSScriptRoot\verify_installer.ps1" -Msi $packages[0].FullName
    Invoke-LuminaStep $py @('scripts/verify_release.py')
    & "$PSScriptRoot\verify_shell.ps1" -ReleaseDir "$env:CARGO_TARGET_DIR\release"
}
