param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$TauriArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$env:PATH = "$(Join-Path $env:USERPROFILE '.cargo\bin');$env:PATH"
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vsRoot = if (Test-Path -LiteralPath $vswhere) {
    & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (-not $vsRoot) {
    $fallback = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\2019\BuildTools'
    if (Test-Path -LiteralPath (Join-Path $fallback 'VC\Auxiliary\Build\vcvars64.bat')) {
        $vsRoot = $fallback
    } else { throw "Visual Studio x64 C++ Build Tools could not be located" }
}
$vcvars = Join-Path $vsRoot "VC\Auxiliary\Build\vcvars64.bat"
$environment = & $env:ComSpec /d /c "call `"$vcvars`" >nul && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed to initialize the x64 toolchain" }
foreach ($line in $environment) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}
$linker = (Get-Command link.exe -CommandType Application | Select-Object -First 1).Source
if (-not $linker.StartsWith($env:VCToolsInstallDir, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Expected MSVC link.exe, found $linker"
}
Write-Host "Using $linker"
if (-not $TauriArgs) { $TauriArgs = @("dev") }
Set-Location -LiteralPath $RepoRoot
& node (Join-Path $RepoRoot "node_modules\@tauri-apps\cli\tauri.js") @TauriArgs
$exitCode = $LASTEXITCODE
if ($exitCode -eq 0 -and ($TauriArgs -contains 'build')) {
    $targetBase = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $RepoRoot "src-tauri\target" }
    $wixDir = Join-Path $targetBase "release\wix\x64"
    $msiDir = Join-Path $targetBase "release\bundle\msi"
    if ((Test-Path -LiteralPath $wixDir) -and (Test-Path -LiteralPath $msiDir)) {
        Get-ChildItem -LiteralPath $wixDir -Filter "cab*.cab" -File -ErrorAction SilentlyContinue | ForEach-Object {
            Move-Item -Force -LiteralPath $_.FullName -Destination (Join-Path $msiDir $_.Name)
        }
    }
}
exit $exitCode
