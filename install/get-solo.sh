#!/bin/sh
# Install SOLO on macOS or Linux with one line. Open a terminal, paste this line and
# press Enter:
#
#     curl -LsSf https://github.com/Max20141027/SOLO/releases/latest/download/get-solo.sh | sh
#
# It downloads this release of SOLO, checks it against its checksum, and runs SOLO's
# own install script (install/install.sh): SOLO goes into its own folder for you only,
# with its own Python and an entry in your apps. Nothing else is changed, and no
# administrator password is needed. Paste the line again to repair SOLO or to move
# to this version. To remove SOLO:
#
#     curl -LsSf https://github.com/Max20141027/SOLO/releases/latest/download/get-solo.sh | sh -s -- --uninstall
#
# It works on Linux with a 64-bit Intel or AMD chip, and on Macs with an Apple chip
# and macOS 14 or newer.
#
# This file in the repository is a template: the release build fills in the version
# and the checksum of the download. SOLO_SETUP_ARCHIVE can name a SOLO .tar.gz already
# on this computer, which is then used instead of the download.
set -eu

version="@VERSION@"
sha256="@SHA256@"
url="https://github.com/Max20141027/SOLO/releases/download/v$version/SOLO-$version-mac-linux.tar.gz"

checksum() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'
  else shasum -a 256 "$1" | awk '{print $1}'; fi
}

# Everything runs from this function, called on the last line, so that a download of
# this file that stopped half-way does nothing at all.
main() {
  os="$(uname -s)"
  case "$os" in
    Darwin) root="${SOLO_INSTALL_ROOT:-$HOME/Library/Application Support/SOLO-app}" ;;
    Linux) root="${SOLO_INSTALL_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/solo-app}" ;;
    *) echo "This line is for macOS and Linux. On Windows use the PowerShell line in the README." >&2; exit 1 ;;
  esac

  if [ "${1:-}" = "--uninstall" ]; then
    if [ -f "$root/app/install/install.sh" ]; then
      sh "$root/app/install/install.sh" --uninstall
    else
      echo "SOLO is not installed in $root. Nothing was removed."
    fi
    exit 0
  fi

  for tool in curl tar awk; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "SOLO's install needs the program '$tool', which this computer does not have." >&2
      exit 1
    fi
  done

  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  if [ -n "${SOLO_SETUP_ARCHIVE:-}" ]; then
    cp "$SOLO_SETUP_ARCHIVE" "$tmp/solo.tar.gz"
  else
    echo "Downloading SOLO $version ..."
    curl -LsSf "$url" -o "$tmp/solo.tar.gz"
  fi
  got="$(checksum "$tmp/solo.tar.gz")"
  if [ "$got" != "$sha256" ]; then
    echo "The download does not match this release (checksum $got)." >&2
    echo "Nothing was installed. Please try again." >&2
    exit 1
  fi
  tar -xzf "$tmp/solo.tar.gz" -C "$tmp"
  if [ ! -f "$tmp/SOLO-$version/install/install.sh" ]; then
    echo "The download is incomplete. Nothing was installed. Please try again." >&2
    exit 1
  fi
  sh "$tmp/SOLO-$version/install/install.sh"
}

main "$@"
