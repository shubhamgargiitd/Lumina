# Use a dedicated persistent catalog and WebView profile for model comparisons.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'Lumina.exe'
if (!(Test-Path -LiteralPath $exe)) { $exe = Join-Path $root 'Lumina-V3.0.exe' }
$catalog = Join-Path $root 'data\model-comparison'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Build the workspace app first: $exe" }
if (!(Test-Path -LiteralPath (Join-Path $root 'data\models\insightface\models\buffalo_l'))) {
    throw 'Import buffalo_l first using the instructions in docs/DESKTOP.md.'
}
$start = [System.Diagnostics.ProcessStartInfo]::new()
$start.FileName = $exe
$start.WorkingDirectory = $root
$start.UseShellExecute = $false
$start.EnvironmentVariables.Remove('GALLERY_DEV_BACKEND_URL')
$start.EnvironmentVariables['GALLERY_DATA_DIR'] = $catalog
$start.EnvironmentVariables['WEBVIEW2_USER_DATA_FOLDER'] = Join-Path $catalog 'webview'
Write-Host "Opening $catalog. Choose buffalo_l in Settings before adding folders."
[System.Diagnostics.Process]::Start($start) | Out-Null
