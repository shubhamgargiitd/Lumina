$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$BackendScript = Join-Path $RepoRoot "backend\scripts\build_sidecar.ps1"

if (-not (Test-Path $BackendScript)) {
    throw "Missing backend packaging script: $BackendScript"
}

Write-Host "Building Python backend Tauri sidecar..."
& $BackendScript @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "Sidecar build completed."
