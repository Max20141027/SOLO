#!/usr/bin/env sh
# Builds SOLO.app (and, on a Mac, SOLO-<version>-mac.dmg with drag-to-Applications).
# The app holds SOLO's code and a small launcher; the first time it opens it installs
# Python and SOLO's parts into ~/Library/Application Support/SOLO-app.
#   sh install/mac/build_app.sh            -> install/mac/build/
set -eu
repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="$repo/install/mac/build"
version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$repo/pyproject.toml" | head -1)"
app="$out/SOLO.app"

rm -rf "$out"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/solo"
(cd "$repo" && git archive HEAD) | tar -xf - -C "$app/Contents/Resources/solo"
cp "$repo/install/mac/launcher.sh" "$app/Contents/MacOS/SOLO"
chmod +x "$app/Contents/MacOS/SOLO"
cp "$repo/install/mac/solo.icns" "$app/Contents/Resources/solo.icns"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>SOLO</string>
  <key>CFBundleDisplayName</key><string>SOLO</string>
  <key>CFBundleIdentifier</key><string>org.solo-tess.app</string>
  <key>CFBundleExecutable</key><string>SOLO</string>
  <key>CFBundleIconFile</key><string>solo</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST

if command -v hdiutil >/dev/null 2>&1; then
  stage="$out/dmg"
  mkdir -p "$stage"
  cp -R "$app" "$stage/"
  ln -s /Applications "$stage/Applications"
  hdiutil create -volname "SOLO $version" -srcfolder "$stage" -ov -format UDZO "$out/SOLO-$version-mac.dmg"
  rm -rf "$stage"
  echo "Built $out/SOLO-$version-mac.dmg"
else
  (cd "$out" && zip -qry "SOLO-$version-mac.zip" SOLO.app)
  echo "Built $out/SOLO-$version-mac.zip (no hdiutil here, so no .dmg)"
fi
