# Releasing SOLO

Notes for whoever publishes a SOLO release.

## What is in place
- Windows installer (`install/windows/build_installer.sh`), Mac and Linux install
  script (`install/install.sh`).
- Windows one-line install (`install/windows/get-solo.ps1`): the same build packs the
  files it downloads and fills in the version and their checksum. With no Setup file
  there is no "Windows protected your PC" box. It only works from a public release.
- Mac drag-to-Applications app (`install/mac/build_app.sh`, makes a .dmg on a Mac) and
  Linux AppImage (`install/linux/build_appimage.sh`). Both set SOLO up the first time
  they open, with no Terminal.
- Self-updating app. With no GitHub key it updates from the latest public release.
- `.github/workflows/release.yml` builds the downloads and publishes the release when
  a version tag is pushed.

## Still to do
1. Code signing, so Windows trusts the installer: SignPath (free for open source) or
   Microsoft Trusted Signing (a paid service). Then fill in the signing step in
   `release.yml` and set the repository secret `SIGNING_CONFIGURED` to `yes`. Until
   then Windows shows a warning, and Smart App Control can block the installer.
2. Mac signing, so Macs open SOLO without a warning: needs a paid Apple developer
   account. Until then Mac users right-click SOLO and choose Open the first time
   (newer macOS: System Settings, Privacy & Security, Open Anyway).

## Making a release
1. Set the version in `pyproject.toml` (and `uv.lock`) and in `CITATION.cff`, and add
   its `CHANGELOG.md` entry.
2. Push a tag that matches the version, for example
   `git tag v1.0.0 && git push origin v1.0.0`.
3. The release workflow checks the tag, version and changelog agree, builds
   `SOLO-Setup-<v>-windows.zip`, `SOLO-<v>-mac.dmg`, `SOLO-<v>-x86_64.AppImage`,
   `SOLO-<v>-mac-linux.zip`, `get-solo.ps1` with `SOLO-<v>-windows-files.zip` (the
   one-line install) and `SHA256SUMS.txt`, and publishes the release.
4. Everyone's SOLO, including copies with no GitHub key, then updates from releases.
   The owner's Downloads page counts each download.
