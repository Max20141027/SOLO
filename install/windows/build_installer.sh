#!/usr/bin/env bash
# Build SOLO-Setup-<version>.exe with NSIS (works on Linux, macOS or Windows).
# Needs: git, makensis, curl, unzip. Downloads uv for Windows and checks its sha256.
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
