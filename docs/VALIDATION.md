# Validation

Build and test both macOS presets and run the live Metal exercise with CPU and GPU validation
enabled. The script expects a logged-in macOS GUI session and leaves its logs and five actual
drawable captures under `build/native-validation`. [Native validation script](../scripts/validate-macos.sh)

```bash
bash scripts/validate-macos.sh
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
