# Releasing SOLO

Notes for whoever publishes a SOLO release.

## What is in place
- Windows installer (`install/windows/build_installer.sh`), Mac and Linux install
  script (`install/install.sh`).
- One-line installs: `install/windows/get-solo.ps1` for Windows and
  `install/get-solo.sh` for macOS and Linux. The release build packs the files they
  download and fills in the version and the checksum. With no Setup or app file to
  download there is no Windows or Apple warning. They only work from a public release.
- Every release is tried first: the build is saved as a draft, each download is
  installed and opened on a Windows, a Mac and a Linux machine, and the release is
  published only if all of that worked.
- Which computers: Windows 10 or 11 (64-bit), Macs with an Apple chip and macOS 14 or
  newer, Linux on 64-bit Intel or AMD. `batman-package` and `onnxruntime` have no
  files for Intel Macs, older macOS or ARM Linux, and no source to build from.
- Mac drag-to-Applications app (`install/mac/build_app.sh`, makes a .dmg on a Mac) and
  Linux AppImage (`install/linux/build_appimage.sh`). Both set SOLO up the first time
  they open, with no Terminal.
- Self-updating app. It updates from the latest public release: it fetches the
  release's `SOLO-<v>-update.zip`, checks it against `SHA256SUMS.txt`, and falls back
  to GitHub's copy of the code if that file is missing or damaged.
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
   `SOLO-<v>-mac-linux.zip`, the one-line installs (`get-solo.ps1` with
   `SOLO-<v>-windows-files.zip`, `get-solo.sh` with `SOLO-<v>-mac-linux.tar.gz`),
   `SOLO-<v>-update.zip` and `SHA256SUMS.txt`. It then installs and opens them on a
   Windows, a Mac and a Linux machine, straight from the build, and makes the release
   from the same files if all of that worked. If a test fails, no release is made:
   fix the problem and release the next version number.
4. Everyone's SOLO then updates from the release. The app's Downloads page shows
   GitHub's counts: installs (the install files) and updates (the update file). The
   test machines do not add to them.
