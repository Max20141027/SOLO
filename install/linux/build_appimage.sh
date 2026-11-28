#!/usr/bin/env sh
# Builds SOLO-<version>-x86_64.AppImage: one file to download and double-click. The first
# time it opens it installs Python and SOLO's parts into ~/.local/share/solo-app.
#   sh install/linux/build_appimage.sh     -> install/linux/build/
set -eu
repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$repo/install/linux/build"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/pyproject.toml" | head -1)"
tool_url="https://github.com/AppImage/appimagetool/releases/download/1.9.0/appimagetool-x86_64.AppImage"
dir="$out/SOLO.AppDir"

rm -rf "$dir"
mkdir -p "$dir/usr/share/solo"
(cd "$repo" && git archive HEAD) | tar -xf - -C "$dir/usr/share/solo"
cp "$repo/install/linux/AppRun" "$dir/AppRun"
chmod +x "$dir/AppRun"
cp "$repo/install/linux/solo.png" "$dir/solo.png"
cat > "$dir/solo.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=SOLO
Comment=Look for single transits in TESS light curves
Exec=AppRun
Icon=solo
Terminal=false
Categories=Science;Astronomy;
DESKTOP

tool="$out/appimagetool"
if [ ! -x "$tool" ]; then
  curl -sSLf "$tool_url" -o "$tool"
  chmod +x "$tool"
fi
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tool" --no-appstream "$dir" "$out/SOLO-$version-x86_64.AppImage"
echo "Built $out/SOLO-$version-x86_64.AppImage"
