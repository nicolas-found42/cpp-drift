#!/bin/sh
set -eu
cd "$(dirname "$0")"

app="$PWD/hub/build/Drift Garage Launcher.app"
mkdir -p "$app/Contents/MacOS"
cp hub/macos/Info.plist "$app/Contents/Info.plist"
swiftc -O -parse-as-library -target "$(uname -m)-apple-macosx13.0" hub/macos/Launcher.swift \
  -o "$app/Contents/MacOS/DriftGarageLauncher"
codesign --force --sign - "$app"

# Opening the bundle once gives Launch Services its URL-scheme registration.
open -g -a "$app"
printf '%s\n' "Drift Garage Launcher is ready. Open index.html to play."
