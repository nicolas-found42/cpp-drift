#!/bin/bash
set -euo pipefail

headless=0
report_dir=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --headless)
            headless=1
            ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/validate-macos.sh [--headless] [report-dir]

Runs Apple Silicon (arm64) macOS debug (ASan + UBSan) and release builds,
CTest suites, Info.plist and static SDL2 linkage checks, CLI smoke check,
and Finder app archive creation.

Options:
  --headless   Skip the live Metal window smoke test (used by .githooks/pre-push).
  -h, --help   Show this help message.
EOF
            exit 0
            ;;
        -*)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            if [[ -n "$report_dir" ]]; then
                printf 'Unexpected extra argument: %s\n' "$1" >&2
                exit 2
            fi
            report_dir="$1"
            ;;
    esac
    shift
done

cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    printf '%s\n' 'Run this validation on macOS on Apple Silicon, outside Rosetta.' >&2
    exit 2
fi

if [[ -d /opt/homebrew/bin && ":$PATH:" != *":/opt/homebrew/bin:"* ]]; then
    export PATH="$PATH:/opt/homebrew/bin"
fi

jobs="$(sysctl -n hw.ncpu 2>/dev/null || printf '4')"
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || jobs=4

report_dir="${report_dir:-build/native-validation}"
mkdir -p "$report_dir"

cmake --preset debug 2>&1 | tee "$report_dir/debug-configure.log"
cmake --build --preset debug --parallel "$jobs" 2>&1 | tee "$report_dir/debug-build.log"
ctest --preset debug --parallel "$jobs" 2>&1 | tee "$report_dir/debug-ctest.log"

if (( headless == 0 )); then
    rm -rf "$report_dir/window"
    SDL_WINDOW_NO_ACTIVATION_WHEN_SHOWN=1 \
    MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert \
    MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
    MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
        ./build/debug/bin/rx7drift --mute --smoke-test "$report_dir/window" \
        2>&1 | tee "$report_dir/window.log"
    python3 scripts/verify-captures.py "$report_dir/window" | tee "$report_dir/captures.log"
fi

cmake --preset release 2>&1 | tee "$report_dir/release-configure.log"
cmake --build --preset release --parallel "$jobs" 2>&1 | tee "$report_dir/release-build.log"
ctest --preset release --parallel "$jobs" 2>&1 | tee "$report_dir/release-ctest.log"

app=build/release/bin/rx7drift.app
binary="$app/Contents/MacOS/rx7drift"
plutil -lint "$app/Contents/Info.plist"
test "$(lipo -archs "$binary")" = arm64
otool -L "$binary" | tee "$report_dir/dependencies.log"
if grep -i 'libSDL' "$report_dir/dependencies.log"; then
    printf '%s\n' 'The application links a shared SDL library.' >&2
    exit 1
fi
"$binary" --help > "$report_dir/help.log"
test -s "$report_dir/help.log"

archive="$report_dir/rx7drift-arm64.zip"
rm -f "$archive"
ditto -c -k --keepParent "$app" "$archive"
test -s "$archive"

if (( headless == 1 )); then
    printf '\n%s\n' "Headless arm64 macOS validation complete. Archive: $archive"
else
    printf '\n%s\n' "Native arm64 macOS validation complete. Archive: $archive. See docs/VALIDATION.md for the hands-on checks."
fi
