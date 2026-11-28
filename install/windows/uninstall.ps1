# Removes a SOLO that was installed with the one-line command (get-solo.ps1).
# Settings > Apps > SOLO > Uninstall runs this file. Your data folder and your
# settings stay. Only what the install made is removed, and only when this file
# sits in a real SOLO install folder.
$ErrorActionPreference = "SilentlyContinue"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $env:TEMP
$trial = Test-Path -LiteralPath (Join-Path $dir "trial")

$real = (Test-Path -LiteralPath (Join-Path $dir "uv.exe")) -and (Test-Path -LiteralPath (Join-Path $dir "app\pyproject.toml"))
if (-not $real) {
    Write-Host "$dir is not a SOLO install folder. Nothing was removed."
    if (-not $trial) { Start-Sleep -Seconds 3 }
    return
}

$shell = New-Object -ComObject WScript.Shell
$programs = $shell.SpecialFolders.Item("Programs")
$desktop = $shell.SpecialFolders.Item("Desktop")
$apps = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\SOLO"
if ($trial) {
    # A trial install (SOLO_SETUP_TRIAL) keeps its shortcuts and its entry to itself.
    $programs = Join-Path $dir "shortcuts"
    $desktop = $programs
    $apps = "HKCU:\Software\SOLO-trial"
}

Write-Host "Removing SOLO from $dir"
Remove-Item -LiteralPath (Join-Path $programs "SOLO.lnk") -Force
Remove-Item -LiteralPath (Join-Path $programs "SOLO (example stars).lnk") -Force
Remove-Item -LiteralPath (Join-Path $desktop "SOLO.lnk") -Force
Remove-Item -LiteralPath $apps -Recurse -Force

foreach ($folder in "app", "app.old", "app.new", "setup.tmp", "env", "python", "shortcuts") {
    Remove-Item -LiteralPath (Join-Path $dir $folder) -Recurse -Force
}
foreach ($file in "uv.exe", "solo.ico", "trial", "Uninstall SOLO.exe", "uninstall.ps1") {
    Remove-Item -LiteralPath (Join-Path $dir $file) -Force
}
# The folder itself goes only when nothing else is left in it.
if (-not (Get-ChildItem -LiteralPath $dir -Force)) { Remove-Item -LiteralPath $dir -Force }

if (Test-Path -LiteralPath (Join-Path $dir "env")) {
    Write-Host "Some files could not be removed. Close SOLO and uninstall again."
}
else {
    Write-Host "SOLO is removed. Your data folder and your settings are still there."
}
# Leave the message on screen for a moment when Settings opened this window.
if (-not $trial) { Start-Sleep -Seconds 3 }
