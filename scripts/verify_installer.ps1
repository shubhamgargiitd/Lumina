param(
    [Parameter(Mandatory = $true)][string]$Msi,
    [string]$ReleaseDir,
    [string]$WixDir = "$HOME\AppData\Local\tauri\WixTools-3.14.1"
)
$ErrorActionPreference = 'Stop'
if (!$ReleaseDir) { $ReleaseDir = Join-Path (Split-Path -Parent $PSScriptRoot) "src-tauri\target\release" }
foreach ($library in 'WindowsInstaller', 'Compression', 'Compression.Cab') {
    Add-Type -Path (Join-Path $WixDir "Microsoft.Deployment.$library.dll")
}
$package = Get-Item -LiteralPath $Msi
$folder = $package.DirectoryName
$artifacts = @($package.FullName)
$expected = @{}
$checked = 0
$binaries = @{Path='lumina-photo-gallery.exe'; 'Bin_gallery_backend.exe'='gallery-backend.exe'}
$temp = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("lumina-verify-" + [guid]::NewGuid()))
$db = [Microsoft.Deployment.WindowsInstaller.Database]::new(
    $package.FullName, [Microsoft.Deployment.WindowsInstaller.DatabaseOpenMode]::ReadOnly)
try {
    $files = $db.OpenView('SELECT File, FileSize FROM File')
    $files.Execute()
    while ($row = $files.Fetch()) {
        $expected[$row.GetString(1)] = $row.GetInteger(2)
        $row.Dispose()
    }
    $files.Dispose()
    $media = $db.OpenView('SELECT Cabinet FROM Media')
    $media.Execute()
    while ($row = $media.Fetch()) {
        $name = $row.GetString(1)
        $row.Dispose()
        if ($name -notmatch '^cab[0-9]+\.cab$') { throw "Unexpected cabinet name $name" }
        $path = Join-Path $folder $name
        $artifacts += $path
        $cab = [Microsoft.Deployment.Compression.Cab.CabInfo]::new($path)
        $items = $cab.GetFiles()
        foreach ($file in $items) {
            $key = $file.Name
            if (!$expected.ContainsKey($key) -or $expected[$key] -ne $file.Length) {
                throw "Unexpected, duplicated or incorrectly sized entry $key in $name"
            }
            if ($binaries.ContainsKey($key)) {
                $output = Join-Path $temp.FullName $binaries[$key]
                $cab.UnpackFile($key, $output)
                $source = Join-Path $ReleaseDir $binaries[$key]
                if ((Get-FileHash -LiteralPath $output).Hash -ne (Get-FileHash -LiteralPath $source).Hash) {
                    throw "Packaged binary differs from $source"
                }
                Remove-Item -LiteralPath $output
                $binaries.Remove($key)
            }
            $expected.Remove($key)
            $checked++
        }
        Write-Host "$name verified $($items.Count) entries"
    }
    $media.Dispose()
} finally {
    $db.Dispose()
}
if ($expected.Count -or $binaries.Count) {
    throw "Missing $($expected.Count) file entries or $($binaries.Count) required executables"
}
Remove-Item -LiteralPath $temp.FullName
$lines = foreach ($artifact in $artifacts) {
    $hash = Get-FileHash -LiteralPath $artifact -Algorithm SHA256
    "$($hash.Hash)  $([IO.Path]::GetFileName($artifact))"
}
Set-Content -LiteralPath (Join-Path $folder 'SHA256SUMS.txt') -Value $lines -Encoding ascii
Write-Host "PASS $checked file identifiers and sizes, both executable hashes and SHA256SUMS.txt"
