@echo off
rem Double-click to try the SOLO app with made-up example stars.
rem Sets SOLO up in its own private folder (%LOCALAPPDATA%\SOLO-app-try).
rem It does not change any other SOLO copy, any "solo" command you already
rem use, or your data folder. Close this window to stop the app.
setlocal
cd /d "%~dp0.."

where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv, the tool that installs Python and SOLO...
  powershell -NoProfile -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\SOLO-app-try\env"
echo.
echo Setting up SOLO (the first time takes a few minutes)...
uv sync --frozen --extra app --no-dev --python 3.12
if errorlevel 1 goto failed

echo.
echo Starting the app. Your browser opens on http://127.0.0.1:8765
echo Close this window to stop it.
uv run --frozen --no-sync solo app --demo
goto end

:failed
echo.
echo Setup did not finish. Please send a photo of this window.

:end
pause
