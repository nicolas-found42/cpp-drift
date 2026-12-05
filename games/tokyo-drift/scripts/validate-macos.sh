#!/bin/bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    printf '%s\n' 'Run this native verification script on an Apple Silicon Mac, outside Rosetta.' >&2
    exit 2
fi

for program in cmake ctest ninja clang++; do
    if ! command -v "$program" >/dev/null 2>&1; then
        printf 'Required build tool is unavailable: %s\n' "$program" >&2
        exit 2
    fi
done

report_dir="$project_root/build/native-verification"
mkdir -p "$report_dir"

cmake --preset debug 2>&1 | tee "$report_dir/debug-configure.log"
cmake --build --preset debug 2>&1 | tee "$report_dir/debug-build.log"
ctest --preset debug --output-on-failure 2>&1 | tee "$report_dir/debug-ctest.log"

# Both CPU and GPU validation are enabled. Apple documents these Metal
# environment variables; their startup overhead is expected in a debug run.
ASAN_OPTIONS=halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
MTL_DEBUG_LAYER=1 \
MTL_DEBUG_LAYER_ERROR_MODE=assert \
MTL_SHADER_VALIDATION=1 \
MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1 \
MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1 \
    ./build/debug/tokyo-drift --smoke-test "$report_dir/screenshots" \
    2>&1 | tee "$report_dir/native-run.log"

cmake --preset release 2>&1 | tee "$report_dir/release-configure.log"
cmake --build --preset release 2>&1 | tee "$report_dir/release-build.log"
file ./build/release/tokyo-drift | tee "$report_dir/executable-format.log"
lipo -verify_arch arm64 ./build/release/tokyo-drift
otool -L ./build/release/tokyo-drift | tee "$report_dir/dynamic-dependencies.log"

printf '\n%s\n' \
    'Automated native run completed. Review the screenshots and native-run.log.' \
    'Then run ./build/debug/tokyo-drift for the hands-on checks in docs/NATIVE_VERIFICATION.md.' \
    'A successful script does not certify steering feel, sound quality, flicker, or Retina/display migration.'
