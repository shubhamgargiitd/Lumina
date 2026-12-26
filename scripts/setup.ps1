param([switch]$IncludeFaces, [switch]$Dev)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
if (![Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw 'This release needs Windows x64 and 64-bit PowerShell.'
}
if (!$Dev -and !(Test-Path -LiteralPath "$root\Lumina.exe" -PathType Leaf)) {
    throw 'Download the Windows ZIP under GitHub Releases and extract it first. For source builds see README.md.'
}

function Get-LuminaUv {
    $installed = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($installed) { return $installed.Source }
    $tools = Join-Path $root 'data\tools'
    $exe = Join-Path $tools 'uv.exe'
    if (Test-Path -LiteralPath $exe -PathType Leaf) { return $exe }
    New-Item -ItemType Directory -Force -Path $tools | Out-Null
    $archive = Join-Path $tools 'uv.zip'
    $url = 'https://github.com/astral-sh/uv/releases/download/0.12.19/uv-x86_64-pc-windows-msvc.zip'
    $expected = '6dbb02d79e419522f1c500f0adb1cddcff0cda7d59b0d66ea7f5e3b4a1b2f5f0'
    Write-Host 'Downloading uv 0.12.19 from Astral...'
    $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
        throw 'Unexpected uv archive checksum. Setup stopped before extraction.'
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $tools -Force
    if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'uv.exe missing from verified archive.' }
    return $exe
}

Write-Host 'Close Lumina before setup. The first installation downloads several GB.'
$uv = Get-LuminaUv
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root 'backend\.venv'
$env:UV_HTTP_TIMEOUT = '300'
$sync = @('sync', '--locked', '--project', 'backend', '--python', '3.12')
if ($Dev) { $sync += '--all-extras' }
& $uv @sync
if ($LASTEXITCODE) { throw 'Dependency installation failed. Check network access and available storage.' }
$python = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts\python.exe'
$models = @('-m', 'scripts.setup_models')
if ($IncludeFaces) { $models += '--include-faces' }
& $python @models
if ($LASTEXITCODE) { throw 'Model setup failed. Completed files will be checked again on retry.' }
& $python -m scripts.verify_startup
if ($LASTEXITCODE) { throw 'Backend check failed. See the troubleshooting section in README.md.' }
