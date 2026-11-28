#!/usr/bin/env sh
# Install the SOLO app on macOS or Linux. From inside the unpacked SOLO folder:
#     sh install/install.sh
# It sets up SOLO in its own folder (the same layout as the Windows installer, so
# it can update itself), adds a SOLO launcher, and changes nothing else.
#   Linux: ~/.local/share/solo-app, a menu entry, and ~/.local/bin/solo-desktop
#   macOS: ~/Library/Application Support/SOLO-app and ~/Applications/SOLO.app
# Remove it again with:  sh install/install.sh --uninstall
# (the installed copy keeps this file: <SOLO folder>/app/install/install.sh).
# It works on Linux with a 64-bit Intel or AMD chip, and on Macs with an Apple chip
# and macOS 14 or newer.
set -eu

UV_VERSION="${UV_VERSION:-0.11.32}"
here="$(cd "$(dirname "$0")/.." && pwd)"
os="$(uname -s)"
arch="$(uname -m)"

case "$os" in
  Darwin) root="${SOLO_INSTALL_ROOT:-$HOME/Library/Application Support/SOLO-app}" ;;
  Linux) root="${SOLO_INSTALL_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/solo-app}" ;;
  *) echo "This script is for macOS and Linux. On Windows use SOLO-Setup.exe." >&2; exit 1 ;;
esac
apps="${SOLO_APPS_DIR:-}"
bin="${SOLO_BIN_DIR:-$HOME/.local/bin}"

uninstall() {
  echo "Removing SOLO from $root (your data folder and settings are kept)."
  for name in solo-desktop solo; do  # only SOLO's own links, nothing else
    case "$(readlink "$bin/$name" 2>/dev/null || true)" in
      "$root"/*) rm -f "$bin/$name" ;;
    esac
  done
  if [ "$os" = Darwin ]; then
    rm -rf "${apps:-$HOME/Applications}/SOLO.app"
  else
    rm -f "${apps:-${XDG_DATA_HOME:-$HOME/.local/share}/applications}/solo.desktop"
  fi
  rm -rf "$root"
  echo "Done."
}

if [ "${1:-}" = "--uninstall" ]; then
  uninstall
  exit 0
fi

if [ ! -f "$here/pyproject.toml" ] || [ ! -f "$here/uv.lock" ]; then
  echo "Run this from inside the SOLO folder (the one with pyproject.toml)." >&2
  exit 1
fi

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  else shasum -a 256 "$1" | awk '{print $1}'; fi
}

# Two parts SOLO needs (the transit model and the engine behind Ask SOLO) are only
# published ready-made for some systems, with no source to build from. Say so here,
# in plain words, instead of failing later with a long error from the installer.
case "$os-$arch" in
  Darwin-arm64)
    target="aarch64-apple-darwin"
    mac="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
    if [ -n "$mac" ] && [ "$mac" -lt 14 ] 2>/dev/null; then
      echo "SOLO needs macOS 14 (Sonoma) or newer. This Mac has macOS $(sw_vers -productVersion)." >&2
      exit 1
    fi
    ;;
  Darwin-x86_64)
    echo "SOLO needs a Mac with an Apple chip (M1 or newer). This Mac has an Intel chip," >&2
    echo "and two parts SOLO needs are not made for Intel Macs." >&2
    exit 1
    ;;
  Linux-x86_64) target="x86_64-unknown-linux-gnu" ;;
  Linux-aarch64 | Linux-arm64)
    echo "SOLO needs a 64-bit Intel or AMD computer on Linux. This one has an ARM chip" >&2
    echo "(like a Raspberry Pi), and two parts SOLO needs are not made for it yet." >&2
    exit 1
    ;;
  *) echo "Sorry, SOLO has no installer for $os on $arch yet." >&2; exit 1 ;;
esac

echo "Installing SOLO into $root"
mkdir -p "$root"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# 1. uv, the tool that installs Python and SOLO's parts (checked against its sha256).
if [ ! -x "$root/uv" ]; then
  url="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$target.tar.gz"
  echo "Downloading uv $UV_VERSION ..."
  curl -sSLf "$url" -o "$tmp/uv.tar.gz"
  want="$(curl -sSLf "$url.sha256" | awk '{print $1}')"
  got="$(sha256 "$tmp/uv.tar.gz")"
  if [ -z "$want" ] || [ "$want" != "$got" ]; then
    echo "The uv download did not match its checksum; stopping." >&2
    exit 1
  fi
  tar -xzf "$tmp/uv.tar.gz" -C "$tmp"
  cp "$tmp/uv-$target/uv" "$root/uv"
  chmod +x "$root/uv"
fi

# 2. SOLO's code, copied into app/ (git, node and cache folders left out).
rm -rf "$root/app.new"
mkdir -p "$root/app.new"
(cd "$here" && tar -cf - --exclude=.git --exclude=node_modules --exclude=.venv \
  --exclude=__pycache__ --exclude='*.exe' --exclude=build . ) | (cd "$root/app.new" && tar -xf -)
rm -rf "$root/app"
mv "$root/app.new" "$root/app"

# 3. Python 3.12 and SOLO's parts, all inside $root.
echo "Installing Python and SOLO's parts (a few minutes the first time) ..."
UV_PROJECT_ENVIRONMENT="$root/env" UV_PYTHON_INSTALL_DIR="$root/python" \
  UV_PYTHON_PREFERENCE=only-managed \
  "$root/uv" sync --project "$root/app" --frozen --no-dev --extra app --no-editable \
  --python 3.12 --reinstall-package solo-tess

# 4. A launcher (skipped when SOLO.app or the AppImage is the launcher itself).
if [ "${SOLO_NO_LAUNCHER:-}" = 1 ]; then
  echo "Done."
  exit 0
fi
mkdir -p "$bin"
ln -sf "$root/env/bin/solo-desktop" "$bin/solo-desktop"
ln -sf "$root/env/bin/solo" "$bin/solo"
if [ "$os" = Darwin ]; then
  app="${apps:-$HOME/Applications}/SOLO.app"
  mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
  cat > "$app/Contents/MacOS/SOLO" <<EOF
#!/bin/sh
exec "$root/env/bin/solo-desktop" "\$@"
EOF
  chmod +x "$app/Contents/MacOS/SOLO"
  cp "$root/app/install/mac/solo.icns" "$app/Contents/Resources/solo.icns" 2>/dev/null || true
  cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>SOLO</string>
  <key>CFBundleIdentifier</key><string>org.solo-tess.app</string>
  <key>CFBundleExecutable</key><string>SOLO</string>
  <key>CFBundleIconFile</key><string>solo</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
</dict></plist>
EOF
  where="Open SOLO from your Applications folder ($app)."
else
  dir="${apps:-${XDG_DATA_HOME:-$HOME/.local/share}/applications}"
  mkdir -p "$dir"
  icon="$root/app/install/linux/solo.png"
  cat > "$dir/solo.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=SOLO
Comment=Look for single transits in TESS light curves
Exec="$root/env/bin/solo-desktop"
Icon=$icon
Terminal=false
Categories=Science;Astronomy;
EOF
  where="Open SOLO from your apps menu, or run: solo-desktop"
fi

echo
echo "Done. $where"
echo "SOLO keeps itself up to date. To remove it:"
echo "    sh \"$root/app/install/install.sh\" --uninstall"
