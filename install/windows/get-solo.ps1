# Install SOLO on Windows with one line instead of the Setup program.
# Open PowerShell (Start, type "PowerShell", Enter), paste this line and press Enter:
#
#     irm https://github.com/Max20141027/SOLO/releases/latest/download/get-solo.ps1 | iex
#
# It does what Setup does: SOLO goes into %LOCALAPPDATA%\Programs\SOLO for you only
# (no administrator rights), with its own Python, a Start menu entry, a desktop
# shortcut and an entry under Settings > Apps. Your data folder and your settings are
# never changed. Paste the line again to repair SOLO or to move to this version.
#
# This file in the repository is a template: the release build (build_installer.sh)
# fills in the version and the checksum of the files it downloads.
#
# To try it without touching a real install, set SOLO_SETUP_TRIAL to an empty folder
# first: SOLO goes there, the shortcuts go into that folder, nothing is added to the
# Apps list and SOLO is not opened. SOLO_SETUP_ZIP can name a files zip already on
# this computer, which is then used instead of the download.
& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    $version = "@VERSION@"
    $sha256 = "@SHA256@"
    $url = "https://github.com/Max20141027/SOLO/releases/download/v$version/SOLO-$version-windows-files.zip"

    $trial = $env:SOLO_SETUP_TRIAL
    $dir = Join-Path $env:LOCALAPPDATA "Programs\SOLO"
    if ($trial) { $dir = $trial }
    $py = Join-Path $dir "python\cpython-3.12-windows-x86_64-none\pythonw.exe"
    $launcher = Join-Path $dir "app\solo\app\launcher.py"
    $stage = Join-Path $dir "setup.tmp"
    $tmp = Join-Path $env:TEMP ("solo-setup-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    $kept = @{}
    $uvSettings = @{
        UV_PROJECT_ENVIRONMENT = (Join-Path $dir "env")
        UV_PYTHON_INSTALL_DIR  = (Join-Path $dir "python")
        UV_PYTHON_PREFERENCE   = "only-managed"
        UV_NO_PROGRESS         = "1"
    }

    try {
        if ([Environment]::OSVersion.Version.Major -lt 10 -or -not [Environment]::Is64BitOperatingSystem) {
            throw "SOLO needs 64-bit Windows 10 or 11."
        }
        # A program that is running cannot be opened for writing: SOLO is still open.
        foreach ($program in $py, ($py -replace "pythonw\.exe$", "python.exe")) {
            if (Test-Path -LiteralPath $program) {
                try { [IO.File]::Open($program, "Open", "ReadWrite", "None").Close() }
                catch { throw "SOLO is open. Close it and paste the line again." }
            }
        }
        Write-Host ""
        Write-Host "Installing SOLO $version into $dir"
        Write-Host "This downloads Python and the parts SOLO needs (a few hundred MB). It takes a few minutes."

        # 1. The program files, checked against the checksum of this release.
        New-Item -ItemType Directory -Force -Path $tmp | Out-Null
        $zip = Join-Path $tmp "files.zip"
        if ($env:SOLO_SETUP_ZIP) {
            Copy-Item -LiteralPath $env:SOLO_SETUP_ZIP -Destination $zip
        }
        else {
            try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch { }
            Write-Host "Downloading SOLO..."
            Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        }
        $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLower()
        if ($got -ne $sha256.ToLower()) {
            throw "The download does not match this release (checksum $got). Nothing was installed. Please try again."
        }
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        Expand-Archive -LiteralPath $zip -DestinationPath $stage
        foreach ($need in "app\pyproject.toml", "uv.exe", "solo.ico", "uninstall.ps1") {
            if (-not (Test-Path -LiteralPath (Join-Path $stage $need))) { throw "The download is incomplete ($need is missing)." }
        }

        # 2. A fresh copy of the program files (the data folder lives elsewhere).
        foreach ($old in "app", "app.old", "app.new") {
            $target = Join-Path $dir $old
            if (Test-Path -LiteralPath $target) {
                try { Remove-Item -LiteralPath $target -Recurse -Force }
                catch { throw "Could not replace $target. If SOLO is open, close it and paste the line again." }
            }
        }
        Move-Item -LiteralPath (Join-Path $stage "app") -Destination (Join-Path $dir "app")
        foreach ($file in "uv.exe", "solo.ico", "uninstall.ps1") {
            Move-Item -LiteralPath (Join-Path $stage $file) -Destination (Join-Path $dir $file) -Force
        }
        if ($trial) { Set-Content -LiteralPath (Join-Path $dir "trial") -Value "A trial install made with SOLO_SETUP_TRIAL." -Encoding ASCII }

        # 3. Python and SOLO's parts, set up by uv inside the SOLO folder.
        foreach ($name in $uvSettings.Keys) {
            $kept[$name] = [Environment]::GetEnvironmentVariable($name)
            [Environment]::SetEnvironmentVariable($name, $uvSettings[$name])
        }
        Write-Host "Setting up Python and SOLO's parts..."
        $uv = Join-Path $dir "uv.exe"
        $code = 1
        foreach ($try in 1..3) {
            # uv reports its progress on the error stream; that must not stop the install.
            $ErrorActionPreference = "Continue"
            & $uv sync --project (Join-Path $dir "app") --frozen --no-dev --extra app --no-editable --python 3.12
            $code = $LASTEXITCODE
            $ErrorActionPreference = "Stop"
            if ($code -eq 0) { break }
            if ($try -lt 3) {
                Write-Host "That did not finish (code $code). Trying again in 20 seconds..."
                Start-Sleep -Seconds 20
            }
        }
        if ($code -ne 0) {
            throw "SOLO could not finish setting up (code $code). Check the internet connection and paste the line again."
        }
        if (-not (Test-Path -LiteralPath (Join-Path $dir "env\Scripts\solo-desktop.exe"))) {
            throw "SOLO was set up, but its program file is missing. Please paste the line again."
        }
        if (-not (Test-Path -LiteralPath $py)) {
            throw "SOLO was set up, but its Python is missing. Please paste the line again."
        }

        # 4. Shortcuts. SOLO opens through its own Python and launcher.py, not the small
        # unsigned starters in env\Scripts, which Windows Smart App Control can block.
        $shell = New-Object -ComObject WScript.Shell
        $programs = $shell.SpecialFolders.Item("Programs")
        $desktop = $shell.SpecialFolders.Item("Desktop")
        if ($trial) {
            $programs = Join-Path $dir "shortcuts"
            $desktop = $programs
            New-Item -ItemType Directory -Force -Path $programs | Out-Null
        }
        $links = @(
            @{ Path = (Join-Path $programs "SOLO.lnk"); Extra = ""; Tip = "SOLO single-transit search" },
            @{ Path = (Join-Path $programs "SOLO (example stars).lnk"); Extra = " --demo"; Tip = "SOLO with made-up example stars" }
        )
        if (-not $trial) {
            $links += @{ Path = (Join-Path $desktop "SOLO.lnk"); Extra = ""; Tip = "SOLO single-transit search" }
        }
        foreach ($link in $links) {
            $s = $shell.CreateShortcut($link.Path)
            $s.TargetPath = $py
            $s.Arguments = "-I `"$launcher`"" + $link.Extra
            $s.WorkingDirectory = $dir
            $s.IconLocation = (Join-Path $dir "solo.ico") + ",0"
            $s.Description = $link.Tip
            $s.Save()
        }

        # 5. The entry under Settings > Apps, so SOLO can be uninstalled from there.
        $apps = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\SOLO"
        if ($trial) { $apps = "HKCU:\Software\SOLO-trial\Uninstall" }
        $remove = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"" + (Join-Path $dir "uninstall.ps1") + "`""
        New-Item -Path $apps -Force | Out-Null
        Set-ItemProperty -Path $apps -Name "DisplayName" -Value "SOLO"
        Set-ItemProperty -Path $apps -Name "DisplayVersion" -Value $version
        Set-ItemProperty -Path $apps -Name "Publisher" -Value "Maxwell Gergely"
        Set-ItemProperty -Path $apps -Name "DisplayIcon" -Value (Join-Path $dir "solo.ico")
        Set-ItemProperty -Path $apps -Name "InstallLocation" -Value $dir
        Set-ItemProperty -Path $apps -Name "UninstallString" -Value $remove
        New-ItemProperty -Path $apps -Name "NoModify" -Value 1 -PropertyType DWord -Force | Out-Null
        New-ItemProperty -Path $apps -Name "NoRepair" -Value 1 -PropertyType DWord -Force | Out-Null

        Write-Host ""
        if ($trial) {
            Write-Host "SOLO $version is installed in the trial folder $dir."
        }
        else {
            Write-Host "SOLO $version is installed. It is in the Start menu and on the desktop."
            Write-Host "Opening SOLO now. To remove it later: Settings > Apps > SOLO > Uninstall."
            Start-Process -FilePath $py -ArgumentList "-I", "`"$launcher`"" -WorkingDirectory $dir
        }
    }
    catch {
        Write-Host ""
        Write-Host "SOLO was not installed: $($_.Exception.Message)" -ForegroundColor Red
    }
    finally {
        foreach ($name in $kept.Keys) { [Environment]::SetEnvironmentVariable($name, $kept[$name]) }
        foreach ($left in $stage, $tmp) {
            if (Test-Path -LiteralPath $left) { Remove-Item -LiteralPath $left -Recurse -Force -ErrorAction SilentlyContinue }
        }
    }
}
