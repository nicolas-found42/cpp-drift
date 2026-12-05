#!/bin/bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "This integration script requires a native Apple Silicon macOS session." >&2
    exit 1
fi

cmake --preset debug "$@"
cmake --build --preset debug
ctest --preset debug --output-on-failure

game_path="$project_dir/build/debug/tokyo_drift.app/Contents/MacOS/tokyo_drift"
file "$game_path"
if ! lipo -archs "$game_path" | /usr/bin/grep -qx arm64; then
    echo "Expected an arm64-only executable." >&2
    exit 1
fi

# This requires a logged-in GUI session. It exercises the real SDL window,
# Metal device, runtime MSL compilation, resize path, simulation, and shutdown.
# It cannot judge visual fidelity, flicker, controller feel, or Retina migration.
ASAN_OPTIONS=halt_on_error=1:abort_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "$game_path" --smoke-test --mute

echo "Sanitized automated checks completed. Perform the manual checks in VALIDATION.md."
