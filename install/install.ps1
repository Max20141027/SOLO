# Install SOLO on Windows. In PowerShell, from inside the SOLO folder, run:
#     powershell -ExecutionPolicy Bypass -File install\install.ps1
# It installs uv (a Python installer) if missing, then installs the `solo`
# command with the app. Nothing else on your computer is changed.
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv (the tool that installs Python and SOLO)..."
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "Installing SOLO from $here ..."
uv tool install --force --python 3.12 "$here[app]"
uv tool update-shell 2>$null | Out-Null

Write-Host ""
Write-Host "Done. Open a NEW PowerShell window and try:"
Write-Host "    solo app --demo     (the app with made-up example data)"
Write-Host "    solo --help         (every command)"
