# Validation

Apple Silicon (`arm64`) macOS builds, sanitizer tests, release tests, bundle/static-SDL2 linkage
checks, CLI `--help` checks, and Finder `.app` archiving run locally via the
[native validation script](../scripts/validate-macos.sh) rather than on GitHub-hosted macOS
runners.

```bash
bash scripts/validate-macos.sh --headless
```

Run without `--headless` in a logged-in macOS GUI session to also execute the live Metal exercise
with CPU and GPU validation enabled; logs, the archived Finder `.app` ZIP, and five actual drawable
captures are written under `build/native-validation`.

```bash
bash scripts/validate-macos.sh
```

Enable the repository's [pre-push hook](../.githooks/pre-push) once per clone so every `git push`
from an Apple Silicon Mac runs `bash scripts/validate-macos.sh --headless` automatically (set
`DRIFT_PRE_PUSH_METAL_SMOKE=1` to include the live Metal window smoke test, or pass `--no-verify`
/ `SKIP_MACOS_PRE_PUSH=1` to bypass).

```bash
git config core.hooksPath .githooks
```

The smoke driver accelerates into a collision, resizes from wide to portrait and back, resets
onto the roof deck, changes camera, and cycles the remaining courses using the normal keyboard
handler. Driving, course changes, and the finish run on the 240 Hz physics clock, including
when a frame batches several steps. Resizes and captures happen on rendered frames, with at
least 60 physics ticks between each resize and its capture. The smoke run has a 120-second
wall-clock deadline and checks finite car state, collisions, and GPU errors.
The capture verifier checks the course change ticks, camera change, finish tick, and PPM
dimensions, payload, and image detail. The Linux workflow runs the equivalent OpenGL path
under Xvfb and software Mesa. [Portable workflow](../.github/workflows/portable.yml)

Use the normal game for the checks that require a player and hardware.

- Drive and bank a linked combo. Scrape a barrier, then compare a hard impact on the gymkhana course.
- Cycle all seven courses with `N` and the D-pad. Check the start position, light fixtures, arrows and sky.
- Plug in two gamepads, press buttons on each, and unplug the one you are using while parked.
- Listen to idle, acceleration, tyre squeal, wall impact and mute at two system volumes.
- Move the window across mixed-DPI displays, then minimize, restore, pause and resume. Look for visual flicker and clipped HUD controls.
- Open the app from Finder and check the optional local launcher from the browser you use.
