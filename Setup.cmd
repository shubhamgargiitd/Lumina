@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1"
if errorlevel 1 (
  echo Setup failed. Check the message above and run Setup.cmd again.
  pause
  popd
  exit /b 1
)
echo Setup complete. Double-click Lumina.exe to open the gallery.
pause
popd
