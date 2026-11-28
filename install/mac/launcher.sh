#!/bin/sh
# SOLO.app's launcher. The first time, it sets SOLO up in its own folder (no Terminal
# needed), then opens it. After that it just opens SOLO, which keeps itself up to date.
res="$(cd "$(dirname "$0")/../Resources" && pwd)"
root="$HOME/Library/Application Support/SOLO-app"
exe="$root/env/bin/solo-desktop"

if [ -x "$exe" ]; then
  exec "$exe" "$@"
fi

say() {  # a plain macOS dialog
  osascript -e "display dialog \"$1\" with title \"SOLO\" buttons {$2} default button 1 with icon note" 2>/dev/null
}

# Two parts SOLO needs are only made for Macs with an Apple chip and macOS 14 or newer.
# Say so before any download starts.
if [ "$(uname -m)" != arm64 ]; then
  say "SOLO needs a Mac with an Apple chip (M1 or newer). This Mac has an Intel chip, and two parts SOLO needs are not made for Intel Macs." '"OK"'
  exit 1
fi
mac="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ -n "$mac" ] && [ "$mac" -lt 14 ] 2>/dev/null; then
  say "SOLO needs macOS 14 (Sonoma) or newer." '"OK"'
  exit 1
fi

mkdir -p "$root"
log="$root/setup.log"
osascript -e 'display dialog "SOLO is setting itself up. It takes a few minutes the first time and needs the internet.

SOLO opens by itself when it is ready. You can close this message." with title "SOLO" buttons {"OK"} default button 1 with icon note giving up after 1800' >/dev/null 2>&1 &
note=$!

if SOLO_NO_LAUNCHER=1 sh "$res/solo/install/install.sh" >"$log" 2>&1 && [ -x "$exe" ]; then
  kill "$note" 2>/dev/null
  exec "$exe" "$@"
fi

kill "$note" 2>/dev/null
answer="$(say "SOLO could not finish setting up. Check the internet connection and open SOLO again. If it keeps happening, click Show details and send that text to the SOLO author." '"Show details", "OK"')"
case "$answer" in
  *"Show details"*) open -e "$log" ;;
esac
exit 1
