param([string]$ReleaseDir, [string]$WorkspaceExe)
if ($ReleaseDir -and $WorkspaceExe) { throw "Choose one executable type." }
$ErrorActionPreference = "Stop"
if (-not ("LuminaWindowProbe" -as [type])) {
    Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class LuminaWindowProbe {
    private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);

    [DllImport("user32.dll")]
    private static extern bool IsWindowVisible(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowTextLength(IntPtr hWnd);

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);

    [DllImport("user32.dll", SetLastError = true)]
    public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);

    public static IntPtr FindVisibleWindowByTitle(int pid, string expectedTitle) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((hWnd, lParam) => {
            uint winPid;
            GetWindowThreadProcessId(hWnd, out winPid);
            if (winPid == (uint)pid && IsWindowVisible(hWnd)) {
                int len = GetWindowTextLength(hWnd);
                if (len > 0) {
                    var sb = new StringBuilder(len + 1);
                    GetWindowText(hWnd, sb, sb.Capacity);
                    if (string.Equals(sb.ToString(), expectedTitle, StringComparison.Ordinal)) {
                        found = hWnd;
                        return false;
                    }
                }
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@
}
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
$probeDir = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("lumina-shell-" + [guid]::NewGuid()))
$oldData = $env:GALLERY_DATA_DIR
$oldWebView = $env:WEBVIEW2_USER_DATA_FOLDER
$oldLocal = $env:LOCALAPPDATA
$oldOverride = $env:GALLERY_DEV_BACKEND_URL
$env:GALLERY_DATA_DIR = $probeDir.FullName
$env:WEBVIEW2_USER_DATA_FOLDER = Join-Path $probeDir.FullName "webview"
try {
    $env:GALLERY_DEV_BACKEND_URL = $null
    $gallery = $probeDir.FullName
    $executable = 'src-tauri/target/debug/lumina-photo-gallery.exe'
    if ($WorkspaceExe) { $executable = $WorkspaceExe }
    $backendPattern = '^python(w)?\.exe$'
    if ($ReleaseDir) {
        $executable = Join-Path $ReleaseDir 'lumina-photo-gallery.exe'
        $backendPattern = '^gallery-backend\.exe$'
        $env:LOCALAPPDATA = $probeDir.FullName
        $env:GALLERY_DATA_DIR = $null
        $gallery = Join-Path $probeDir.FullName 'PhotoGallery'
    }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $shell = Start-Process -WindowStyle Hidden -PassThru -FilePath (Resolve-Path $executable) -RedirectStandardOutput (Join-Path $probeDir.FullName 'stdout.log') -RedirectStandardError (Join-Path $probeDir.FullName 'stderr.log')
    $until = (Get-Date).AddSeconds(30)
    $galleryHwnd = [IntPtr]::Zero
    while (-not $shell.HasExited -and $galleryHwnd -eq [IntPtr]::Zero -and (Get-Date) -lt $until) {
        Start-Sleep -Milliseconds 200
        $galleryHwnd = [LuminaWindowProbe]::FindVisibleWindowByTitle($shell.Id, "Lumina Photo Gallery")
    }
    $until = (Get-Date).AddSeconds(60)
    do {
        $snapshot = & backend/.venv/Scripts/python.exe -c "import json,sys; from scripts.verify_startup import process_tree,process_inventory; ps=process_inventory(); print(json.dumps([dict(pid=i,name=ps[i][1]) for i in process_tree(int(sys.argv[1]),ps)]))" $shell.Id
        if ($LASTEXITCODE -ne 0) { throw "Process enumeration failed" }
        $tracked = @((ConvertFrom-Json -InputObject $snapshot))
        $backends = @($tracked | Where-Object { $_.name -match $backendPattern })
        $openedGallery = Test-Path -LiteralPath (Join-Path $gallery 'gallery.db')
        $galleryHwnd = [LuminaWindowProbe]::FindVisibleWindowByTitle($shell.Id, "Lumina Photo Gallery")
        $windowReady = $galleryHwnd -ne [IntPtr]::Zero
        if (-not ($backends.Count -gt 0 -and $openedGallery -and $windowReady)) { Start-Sleep -Milliseconds 350 }
    } until (($backends.Count -gt 0 -and $openedGallery -and $windowReady) -or $shell.HasExited -or (Get-Date) -ge $until)
    if (-not $backends.Count -or -not $openedGallery -or -not $windowReady) {
        Get-Content -LiteralPath (Join-Path $probeDir.FullName 'stderr.log') -Tail 12
        $shell.Refresh()
        throw "Shell readiness timed out. Window='$($shell.MainWindowTitle)' gallery=$openedGallery processes=$($tracked.name -join ', ')"
    }
    Write-Host "Observed $($backends.name -join ', ') among $($tracked.Count) descendants."
    if ($WorkspaceExe) {
        $python = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($shell.Id) AND Name='python.exe'"
        if (!$python -or !$python.CommandLine.Contains($gallery) -or $python.CommandLine -notmatch '--port (\d+)') {
            throw 'Unable to identify isolated backend'
        }
        $url = "http://127.0.0.1:$($Matches[1])"
        do {
            try { $health = Invoke-RestMethod "$url/health" -TimeoutSec 2 }
            catch { Start-Sleep -Milliseconds 200 }
        } until ($health.db_ready -or $timer.Elapsed.TotalSeconds -gt 60)
        if (!$health.db_ready) { throw 'Catalog startup failed' }
        Write-Host "Window and catalog ready by $($timer.ElapsedMilliseconds) ms"
        $authEnforced = $false
        try {
            $backup = Invoke-RestMethod "$url/api/backups" -Method Post -TimeoutSec 10
            if (!$backup.latest -or !(Test-Path -LiteralPath (Join-Path "$gallery\backups" $backup.latest))) {
                throw 'No isolated backup produced'
            }
        } catch {
            $status = $null
            if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
                $status = [int]$_.Exception.Response.StatusCode
            }
            if ($status -eq 401) {
                $authEnforced = $true
            } else {
                throw
            }
        }
        do {
            $health = Invoke-RestMethod "$url/health" -TimeoutSec 5
            if ($health.hardware_pending) { Start-Sleep -Milliseconds 250 }
        } until (!$health.hardware_pending -or $timer.Elapsed.TotalSeconds -gt 90)
        if ($health.hardware_pending) { throw 'Hardware detection timed out' }
        if ($authEnforced) {
            Write-Host "Loopback session auth verified (HTTP 401 without token). Hardware provider $($health.hardware.onnx_provider)"
        } else {
            Write-Host "Backup verified. Hardware provider $($health.hardware.onnx_provider)"
        }
    }
    if (-not [LuminaWindowProbe]::PostMessage($galleryHwnd, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)) { throw "WM_CLOSE was not accepted" }
    if (-not $shell.WaitForExit(15000)) {
        Get-Content -LiteralPath (Join-Path $probeDir.FullName 'stdout.log') -Tail 12
        Get-Content -LiteralPath (Join-Path $probeDir.FullName 'stderr.log') -Tail 12
        throw "Shell did not exit within 15 seconds"
    }
    $monitor = @'
import sys, time
from scripts.verify_startup import process_inventory
pending = set(map(int, sys.argv[1].split(',')))
started = time.monotonic()
seen = set()
while pending:
    processes = process_inventory()
    pending.intersection_update(processes)
    elapsed = time.monotonic() - started
    for name in ('gallery-backend.exe', 'python.exe', 'msedgewebview2.exe'):
        if name in sys.argv[2].lower().split(',') and name not in seen and not any(processes[i][1].lower() == name for i in pending):
            print(f'{name} exited by {elapsed:.2f}s after monitoring began')
            seen.add(name)
    if pending and elapsed >= 5:
        if elapsed >= 15 or any(processes[i][1].lower() != 'msedgewebview2.exe' for i in pending):
            raise SystemExit(f'Survivors: {[(i, processes[i][1]) for i in pending]}')
    if pending:
        time.sleep(.1)
'@
    & backend/.venv/Scripts/python.exe -c $monitor ($tracked.pid -join ',') ($tracked.name -join ',')
    if ($LASTEXITCODE -ne 0) { throw "Shell descendants survived WM_CLOSE" }
    if ($WorkspaceExe) {
        $snapshots = @(Get-ChildItem -LiteralPath (Join-Path $gallery 'backups') -Filter '*.sqlite' -ErrorAction SilentlyContinue)
        if ($snapshots.Count -lt 1) {
            throw 'No isolated backup produced on shutdown'
        }
        Write-Host "Shutdown backup verified: $($snapshots[0].Name)"
    }
    Write-Host "WM_CLOSE accepted. Shell exited. Tracked survivors: 0."
} finally {
    if ($shell -and -not $shell.HasExited) { $shell.Kill(); $shell.WaitForExit() }
    $env:GALLERY_DATA_DIR = $oldData
    $env:LOCALAPPDATA = $oldLocal
    $env:GALLERY_DEV_BACKEND_URL = $oldOverride
    $env:WEBVIEW2_USER_DATA_FOLDER = $oldWebView
    Pop-Location
}
