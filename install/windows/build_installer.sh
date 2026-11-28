#!/usr/bin/env bash
# Build SOLO-Setup-<version>.exe with NSIS (works on Linux, macOS or Windows).
# Needs: git, makensis, curl, unzip, zip. Downloads uv for Windows and checks its sha256.
# Also packs the files for the one-line install: SOLO-<version>-windows-files.zip and
# build/get-solo.ps1.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
uv_version="${UV_VERSION:-0.11.32}"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/pyproject.toml" | head -1)"
build="$here/build"
rm -rf "$build" && mkdir -p "$build/app"
# The program files exactly as committed: no data, no local files.
git -C "$repo" archive HEAD | tar -x -C "$build/app"
cp "$repo/solo/app/solo.ico" "$build/solo.ico"
zip="$build/uv.zip"
url="https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-pc-windows-msvc.zip"
curl -sSLf -o "$zip" "$url"
want="$(curl -sSLf "$url.sha256" | awk '{print $1}')"
got="$(sha256sum "$zip" | awk '{print $1}')"
[ "$want" = "$got" ] || { echo "uv download failed its checksum" >&2; exit 1; }
unzip -o -q "$zip" uv.exe -d "$build"
cd "$here"
out="$here/SOLO-Setup-$version${BUILD_TAG:+-$BUILD_TAG}.exe"
makensis -V2 -DVERSION="$version" -DOUT="$out" solo-setup.nsi
echo "Built $out"

# The one-line install (get-solo.ps1) uses the same files without the Setup program:
# a zip of them, and the script with this version and the zip's checksum filled in,
# so that a changed or broken download is refused.
files="$here/SOLO-$version-windows-files.zip"
cp "$here/uninstall.ps1" "$build/uninstall.ps1"
rm -f "$files"
(cd "$build" && zip -q -r "$files" app uv.exe solo.ico uninstall.ps1)
sum="$(sha256sum "$files" | awk '{print $1}')"
sed -e "s/@VERSION@/$version/" -e "s/@SHA256@/$sum/" "$here/get-solo.ps1" > "$build/get-solo.ps1"
if grep -q '@VERSION@\|@SHA256@' "$build/get-solo.ps1"; then
  echo "get-solo.ps1 still has an unfilled placeholder" >&2; exit 1
fi
echo "Built $files and $build/get-solo.ps1"
