#!/bin/sh
# Double-click to install SOLO on a Mac. If macOS says it can't be opened, right-click
# this file, choose Open, then Open again.
cd "$(dirname "$0")" || exit 1
sh install/install.sh
echo
echo "You can close this window."
