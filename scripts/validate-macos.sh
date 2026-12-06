#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    printf '%s\n' 'Run this validation on macOS on Apple Silicon, outside Rosetta.' >&2
    exit 2
fi

report_dir="${1:-build/native-validation}"
mkdir -p "$report_dir"
cmake --preset debug 2>&1 | tee "$report_dir/debug-configure.log"
cmake --build --preset debug 2>&1 | tee "$report_dir/debug-build.log"
ctest --preset debug 2>&1 | tee "$report_dir/debug-ctest.log"

SDL_WINDOW_NO_ACTIVATION_WHEN_SHOWN=1 \
MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert \
MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
    ./build/debug/bin/rx7drift --mute --smoke-test "$report_dir/window" \
    2>&1 | tee "$report_dir/window.log"
python3 scripts/verify-captures.py "$report_dir/window" | tee "$report_dir/captures.log"

cmake --preset release 2>&1 | tee "$report_dir/release-configure.log"
cmake --build --preset release 2>&1 | tee "$report_dir/release-build.log"
ctest --preset release 2>&1 | tee "$report_dir/release-ctest.log"
app=build/release/bin/rx7drift.app
binary="$app/Contents/MacOS/rx7drift"
plutil -lint "$app/Contents/Info.plist"
test "$(lipo -archs "$binary")" = arm64
otool -L "$binary" | tee "$report_dir/dependencies.log"
if grep -i 'libSDL' "$report_dir/dependencies.log"; then
    printf '%s\n' 'The application links a shared SDL library.' >&2
    exit 1
fi
printf '\n%s\n' 'Native validation complete. See docs/VALIDATION.md for the hands-on checks.'
