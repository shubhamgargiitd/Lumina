param(
    [string]$OutputName = 'Lumina.exe'
)

# Build a one-click executable backed by this checkout's Python and offline models.
$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($OutputName) -or $OutputName -match '[\\/]') {
    throw "Invalid OutputName: $OutputName"
}
if (-not $OutputName.EndsWith('.exe', [StringComparison]::OrdinalIgnoreCase)) {
    $OutputName = "$OutputName.exe"
}
$root = Split-Path -Parent $PSScriptRoot
$env:CARGO_TARGET_DIR = Join-Path $root 'src-tauri\target'
# Keep local profile paths out of Rust diagnostics embedded in the launcher.
$remap = "--remap-path-prefix=$env:USERPROFILE=/build"
if ($env:CARGO_ENCODED_RUSTFLAGS) {
    $env:CARGO_ENCODED_RUSTFLAGS += [char]31 + $remap
} elseif ($env:USERPROFILE -match '\s') {
    $flags = @($env:RUSTFLAGS -split '\s+' | Where-Object { $_ })
    $env:CARGO_ENCODED_RUSTFLAGS = ($flags + $remap) -join [char]31
} else {
    $env:RUSTFLAGS = "$env:RUSTFLAGS $remap".Trim()
}
foreach ($item in @('backend\.venv\Scripts\python.exe', 'data\grouping\weights\dinov2-large.safetensors',
                    'data\grouping\weights\siglip-base.safetensors')) {
    if (-not (Test-Path -LiteralPath (Join-Path $root $item))) { throw "Missing $item" }
}
& "$PSScriptRoot\dev.ps1" -TauriArgs @('build','--no-bundle','--features','workspace-gallery')
if ($LASTEXITCODE) { throw "Desktop build failed ($LASTEXITCODE)" }
$exe = Join-Path $env:CARGO_TARGET_DIR 'release\lumina-photo-gallery.exe'
$dest = Join-Path $root $OutputName
Copy-Item -LiteralPath $exe -Destination $dest -Force
Write-Host "Ready to open $dest"
