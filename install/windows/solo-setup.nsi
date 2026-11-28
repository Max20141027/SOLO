; SOLO for Windows: a per-user installer (no administrator rights needed).
; Build on any computer with NSIS: see build_installer.sh next to this file.
; It puts SOLO in %LOCALAPPDATA%\Programs\SOLO, sets up its own Python there with
; uv, and adds SOLO to the Start menu and the desktop. Your data folder and your
; settings are never touched, not even by the uninstaller.

Unicode true
!include "MUI2.nsh"
!include "LogicLib.nsh"

!ifndef VERSION
  !define VERSION "0.1.0"
!endif
!ifndef SRC
  !define SRC "build\app"
!endif
!ifndef OUT
  !define OUT "SOLO-Setup-${VERSION}.exe"
!endif

Name "SOLO"
OutFile "${OUT}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\SOLO"
SetCompressor /SOLID lzma
BrandingText "SOLO ${VERSION}"
ShowInstDetails show
ShowUninstDetails show

!define MUI_ICON "build\solo.ico"
!define MUI_UNICON "build\solo.ico"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "Install SOLO"
!define MUI_WELCOMEPAGE_TEXT "SOLO searches NASA TESS light curves for planets that cross their star only once.$\r$\n$\r$\nSetup installs SOLO for you only, in your own user folder. It downloads Python and the parts SOLO needs (a few hundred MB, less if you already use uv), so stay online. This takes a few minutes.$\r$\n$\r$\nYour data folder and settings are never changed."
; SOLO opens through its own Python and launcher.py, not the small unsigned starters
; in env\Scripts, which Windows Smart App Control can block.
!define SOLO_PY "$INSTDIR\python\cpython-3.12-windows-x86_64-none\pythonw.exe"
; The quotes around the path are written $\" because this text ends up inside another
; quoted command on the last page of Setup; plain quotes there stop the build
; ("Exec expects 1 parameters, got 2").
!define SOLO_LAUNCH '-I $\"$INSTDIR\app\solo\app\launcher.py$\"'
!define MUI_FINISHPAGE_RUN "${SOLO_PY}"
!define MUI_FINISHPAGE_RUN_PARAMETERS '${SOLO_LAUNCH}'
!define MUI_FINISHPAGE_RUN_TEXT "Open SOLO now"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "build\app\LICENSE"
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\SOLO"

Section "SOLO" SecMain
  SetShellVarContext current

  ; A fresh copy of the program files (the data folder lives elsewhere).
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\app.old"
  RMDir /r "$INSTDIR\app.new"
  SetOutPath "$INSTDIR\app"
  File /r "${SRC}\*.*"
  SetOutPath "$INSTDIR"
  File "build\uv.exe"
  File "build\solo.ico"

  System::Call 'Kernel32::SetEnvironmentVariable(t "UV_PROJECT_ENVIRONMENT", t "$INSTDIR\env")i'
  System::Call 'Kernel32::SetEnvironmentVariable(t "UV_PYTHON_INSTALL_DIR", t "$INSTDIR\python")i'
  System::Call 'Kernel32::SetEnvironmentVariable(t "UV_PYTHON_PREFERENCE", t "only-managed")i'
  System::Call 'Kernel32::SetEnvironmentVariable(t "UV_NO_PROGRESS", t "1")i'

  DetailPrint "Setting up Python and SOLO's parts. This takes a few minutes..."
  nsExec::ExecToLog '"$INSTDIR\uv.exe" sync --project "$INSTDIR\app" --frozen --no-dev --extra app --no-editable --python 3.12'
  Pop $0
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "SOLO could not finish setting up (code $0).$\r$\n$\r$\nCheck the internet connection and run Setup again. The details are in the window behind this message."
    Abort
  ${EndIf}
  ${IfNot} ${FileExists} "$INSTDIR\env\Scripts\solo-desktop.exe"
    MessageBox MB_ICONSTOP "SOLO was set up, but its program file is missing. Please run Setup again."
    Abort
  ${EndIf}

  ${IfNot} ${FileExists} "${SOLO_PY}"
    MessageBox MB_ICONSTOP "SOLO was set up, but its Python is missing. Please run Setup again."
    Abort
  ${EndIf}

  ; Shortcuts
  SetOutPath "$INSTDIR"
  CreateShortCut "$SMPROGRAMS\SOLO.lnk" "${SOLO_PY}" '${SOLO_LAUNCH}' "$INSTDIR\solo.ico" 0 SW_SHOWNORMAL "" "SOLO single-transit search"
  CreateShortCut "$SMPROGRAMS\SOLO (example stars).lnk" "${SOLO_PY}" '${SOLO_LAUNCH} --demo' "$INSTDIR\solo.ico" 0 SW_SHOWNORMAL "" "SOLO with made-up example stars"
  CreateShortCut "$DESKTOP\SOLO.lnk" "${SOLO_PY}" '${SOLO_LAUNCH}' "$INSTDIR\solo.ico" 0 SW_SHOWNORMAL "" "SOLO single-transit search"

  ; Uninstaller and the Apps list entry
  WriteUninstaller "$INSTDIR\Uninstall SOLO.exe"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "SOLO"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "Maxwell Gergely"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\solo.ico"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall SOLO.exe"'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  SetShellVarContext current
  Delete "$SMPROGRAMS\SOLO.lnk"
  Delete "$SMPROGRAMS\SOLO (example stars).lnk"
  Delete "$DESKTOP\SOLO.lnk"
  DeleteRegKey HKCU "${UNINST_KEY}"
  ; Remove only what Setup made, and only from a real SOLO install folder.
  ${If} ${FileExists} "$INSTDIR\uv.exe"
  ${AndIf} ${FileExists} "$INSTDIR\app\pyproject.toml"
    RMDir /r "$INSTDIR\app"
    RMDir /r "$INSTDIR\app.old"
    RMDir /r "$INSTDIR\app.new"
    RMDir /r "$INSTDIR\env"
    RMDir /r "$INSTDIR\python"
    Delete "$INSTDIR\uv.exe"
    Delete "$INSTDIR\solo.ico"
    Delete "$INSTDIR\Uninstall SOLO.exe"
    ; Left by the one-line install (get-solo.ps1) if that was used here before.
    Delete "$INSTDIR\uninstall.ps1"
    RMDir "$INSTDIR"
  ${EndIf}
SectionEnd
