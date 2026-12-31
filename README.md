# RX-7 FD3S Garage Drift

Drive a Mazda RX-7 through seven Tokyo parking courses in a C++26 drifting game. Metal is the
native Apple Silicon renderer. The SDL2 and OpenGL build shares the same car, courses, HUD,
controls and audio on Linux and Windows.

## Build and play

Play in a WebGL 2 browser from the [RX-7 Drift docs site](https://nicolas-found42.github.io/cpp-drift/).
Keep the [offline site](https://nicolas-found42.github.io/cpp-drift/rx7-drift-offline.zip) by extracting
the archive and opening its `index.html`. The archive contains the game and the rendered guides.

Run from the repository root on Apple Silicon macOS.

```bash
cmake --preset release
cmake --build --preset release
open build/release/bin/rx7drift.app
```

Open the same executable from a terminal with `./build/release/bin/rx7drift`. For Linux or
Windows, use the `portable` preset and run the binary under `build/portable/bin`.
[Build instructions for each platform](docs/BUILDING.md)

To launch the Mac app from the checkout's [home page](index.html), run `./setup-hub.command`
once and use **Launch the native macOS app** in the macOS quick start.

## Watch a roof-to-B2 run

```sh
build/release/bin/rx7drift --ai --mute
build/release/drift_ai_bench --descent --seed 97001
```

The game starts on the roof with a fresh layout and pickup positions. During
**PLANNING ROUTE** a worker searches a copy of the tower. It compares pickup
orders, tries steering and pedal sequences through the 240 Hz simulation,
and checks each ramp exit. The live car receives only shaped 30 Hz controller
inputs. It must collect all four pickups on each of six floors, then bank
each set on the downhill ramp. **B2 REACHED** ends the drive. Press **R**
to roll another tower. If the search runs out of candidates, **NO ROUTE**
ends the attempt. The planner never skips a floor or resets the car mid-run.

This driver has access to the map and pickup positions. Use `--neural-ai` for
the original camera-only policy starting on B2. The setup keys **B**, **V**
and **X** are disabled during planned runs to preserve the simulated setup.

The headless benchmark uses the supplied seed for both walls and pickups.
It replays the planned controls from spawn. Add `--csv` for a single row or
`--seconds 180` to impose a three-minute driving limit. It exits with status
1 on a failed plan, collision or incomplete drive. Planning time is reported
separately. This benchmark cannot promote a neural checkpoint.

## Courses

All seven courses share a compact 100 m × 88 m parking-structure footprint and are stacked vertically into a single seven-story Tokyo parking tower (`B2F` through `RF`), linked by six alternating east/west express ramps (`N` or D-pad Up still jumps directly to any floor's start box).

| Floor | Course | Layout |
|---|---|---|
| B2F | B2 Garage | Low beams, tight structural bays, two-way pillar spine, outer express lanes and east ramp up |
| B1F | B2 Practice | Compact indoor floor with the 5.56 m central practice ring and four outer corner drift rings |
| 1F | Gymkhana | Tight central plaza with a 9.85 m drift ring and flanking slalom pillar wings |
| 2F | Figure Eight | Compact open-sided elevated deck with twin median islands, outer sweeper islands and skyline views |
| 3F | P2 Night Shift | Covered parking deck with a compact central spine and dual structural column bays |
| 4F | P3 Slalom | Two parallel slalom pillar rows and sweeping return boulevards feeding the rooftop ramp |
| RF | Roof Deck | Open-air rooftop with night skyline, median planters and a painted drift ring around the centre mast |

Each new run connects pillars on every floor with a different mix of straight and
diagonal concrete walls. Amber strips mark their edges. Taking a ramp preserves
the tower. Resetting or choosing another level rolls a fresh one.

## Controls

| Key | Action | Gamepad |
|---|---|---|
| W / Up | throttle | RT |
| S / Down | brake; in auto, hold at a standstill to reverse (in manual, Q from 1st at a standstill selects R) | LT |
| A D / Left Right | steer | left stick |
| Space | handbrake (auto-declutches) | A |
| Left / Right Shift | clutch kick | X |
| Q / E | shift down / up (switches to manual) | LB / RB |
| T | toggle auto / manual | |
| V | cycle rear differential (2-Way LSD / 1.5-Way / OEM Torsen / Spool) | |
| B | engine map: light street tune (~325 PS, default) / factory Series 8 (280 PS, 314 N·m) | |
| R | reset to spawn, shuffle walls and pickups, and wipe the skid marks (the session's BEST is kept) | B |
| M | mute (click-free ramp) | Back |
| C | camera: chase (pulls back with speed) / low / wide / bonnet / TV / orbit | Y |
| , / . | look left / right (bounded camera rotation in Chase / Low / Wide / Bonnet) | right stick X |
| - / = / 0 | zoom in / out / reset (realistic bounded camera distance and FOV) | right stick Y |
| L | headlights (animated pop-up pods) | |
| K | cycle factory FD3S paint (Vintage Red / Yellow / Blue / White / Black) | |
| N | cycle the seven courses | D-pad Up |
| P / Esc | pause (also pauses automatically on focus loss) | Start |
| F | fullscreen | |
| G | telemetry: per-tyre load, grip use and slip angle; LSD torque; steering / countersteer | |
| X | arcade stability assist: resists slip past 35° and caps yaw rate (off by default) | |
| H | expand or collapse the driving controls | |
| Cmd+Q / Ctrl+Q | quit | |
| mouse | the MUTE / RESET / PAUSE / CAMERA buttons under the score | |

**Drifting.** In 1st or 2nd gear, initiate with power-over, a handbrake pull (auto-declutches so
you can stay on throttle), a `Shift` clutch-kick, trail-braking, or a Scandinavian flick. Hold the
angle by modulating throttle and counter-steering (41.3° drift lock with SAT/caster-weighted
self-alignment `VehicleParams::countersteer_assist` and direct analog stick steering). Press `V`
to compare the default 2-Way LSD against 1.5-Way LSD, OEM Torsen T-1, and welded spool.

**Scoring.** The combo grows with slip angle × speed and a multiplier that rises 0.5× every 2 s of
unbroken drift (to 5× on a single floor, or up to **8×** when chaining across multiple stories).
Drifting with 1.5 m or less between the car and a fresh pillar is a **pillar clip**: the combo and
multiplier build 1.65× faster. Collect the four pickups on a floor to open its gate.
Each pickup is worth 600 points times your multiplier, with another 1.5× while drifting.
Enter a ramp early and lose half your live combo and drift time. Finish a clean
crossing with the gate open to bank the combo and a 1,500-point bonus scaled by
multiplier and floors cleared. A fresh pickup set appears on arrival.
Going in circles or camping a single pillar is penalized: continuous same-direction
rotation beyond 243°, revisiting the same patch of concrete, or orbiting one pillar triggers
`CIRCLING!`, halts scoring, and bleeds the multiplier and combo until you transition direction or
sweep into fresh ground. Rapid straight-line fish-tailing or ramp weaving triggers `ZIG-ZAG!`,
halts scoring, cancels floor-chain bonuses, and bleeds the combo until you commit to one clean arc. A graze pauses scoring while the car is in contact.
A collision **ends the run immediately**, even with no active combo. The game measures
how fast the contact point moves into the surface. The limit is 4.2 m/s on most
floors and 3.2 m/s on Gymkhana. A glancing pass can be fast along the wall and
still stay below the limit. **R** or **B** on the controller starts a fresh run.

Catching the next drift
within 1.2 s links it into the same combo; otherwise it banks into TOTAL. BEST keeps the session's
best combo across resets.

### Reading the instruments

The upper-left gauge tracks your drift score and which way the tail is sliding. The yellow sign
at the other corner marks your floor. Watch the red band on the tachometer as you accelerate.
The gear indicator flashes at the limiter. Speed, boost, wheel loads and g-forces
sit beside the dial so you can read them in one glance.

![RX-7 at the B2 start line with the driving controls and instruments](docs/media/hud-b2-garage.webp)

Press **H** for more controls or **G** for tyre grip, steering, differential torque and frame rate.
**P** or **Esc** opens a parking ticket with your total, best combo and car setup. Click an action
on the ticket or use its shortcut. **AUDIO OFF** means that the game found no audio device.
**MUTED** means you can switch sound back on with **M**.

![Parking ticket with pause actions and the current session](docs/media/hud-pause.webp)

The [launcher](https://nicolas-found42.github.io/cpp-drift/) lets you preview all seven floors
with the arrow keys. Each picture comes from the game renderer. A new drive starts on B2F.
Use **N** to cycle through the courses. The previews, start screen and guide also work from the offline ZIP.

The [earlier HUD study](docs/ui/RX-7-HUD-Art-Direction.md) documents the original type, icon
and material sources. Its [print edition](docs/ui/RX-7-HUD-Art-Direction.pdf),
[design board](docs/ui/rx7-hud-design.png), [review deck](docs/ui/RX-7-HUD-Review.pdf)
and [reel](docs/ui/rx7-hud-before-after.mp4) show the earlier layout.

## Training on Apple silicon

For a quick warm start, run a sprint and check the saved driver on a different layout.

```sh
build/release/drift_ai_train --sprint --layouts 16 --seed 2027 --updates 1200 --out-bin build/trial.bin
build/release/drift_ai_bench --weights build/trial.bin --seed 2028 --seconds 60
build/release/drift_ai_bench --seed 2028 --seconds 60
```

A sprint starts from the bundled driver or `--init-bin FILE`. It stops after four
checks without improvement following critic warmup. The update count is a cap.
A best update of 1 usually means the original driver won. Compare points,
pickups, gates and impacts against the bundled driver before keeping a trial.

For a fixed number of training updates, use the efficient schedule.

```sh
build/release/drift_ai_train --efficient --init-pretrained --seed 2027 --updates 600 --out-bin build/driver.bin
```

The [efficient PPO preset](docs/neural-engine-research.md) uses the Neural Engine for
one in four actor batches when supported. Use `--efficient --metal-only` for maximum
measured throughput or omit both flags to keep the original two-epoch schedule.

### Recovery and floor progression

With `--layouts 16`, the Metal simulator trains on 16 towers and rotates cars
between them at reset. The [wall generation notes](docs/training-wall-research.md)
cover route and collision checks. The default randomized curriculum allocates
12% of starts to recovering near pillars, barriers and diagonal link walls.
The car starts at rest facing the obstacle with room to reverse. If no safe
pose is available it uses the normal start. A quarter of other tower episodes
get up to four seconds to recover from their first stall. A hard impact
ends every episode, including drills and stall recovery. `--no-curriculum` disables both kinds of practice.

A clean escape requires four metres of displacement, forward gear, speed
of at least 4.5 m/s and no scraping. Resuming a drift increases the bonus.
Finishing the pickup set earns six extra reward units. A clean bank into
a new lower floor earns 32 instead of eight, followed by 12 for the first
pickup there. Assisted ramp drills and repeat visits cannot earn that chain.
These are trainer rewards. The points shown in the game are unchanged.

### Checkpoints and driver acceptance

The primary tower still supplies the dashboard and level sampling feedback.
For seeded PPO and FastSAC runs the trainer selects checkpoints on three
separate towers, normally seven starts each. Ranking combines 75% mean and
25% weakest start. It rewards drifting and banked descents and penalizes
inactivity, unresolved recoveries, early ramps, impacts and rough driving.
Tokyo-only runs use one start per tower. Classic and skidpad modes keep their
fixed layouts. `--no-eval` skips selection. JSONL records the validation seeds
and each checkpoint's results separately from the primary course scores.

Run the release check on the saved candidate with the same camera, gearbox,
engine and differential options used for training.

```sh
build/release/drift_ai_train --verify-descent --init-bin build/trial.bin
build/release/drift_ai_train --verify-descent --init-pretrained
build/release/drift_ai_bench --seed 94001 --seconds 60 --weights build/trial.bin --csv
```

The benchmark reports per-course pickup, gate, recovery and inactivity
metrics for any seed using the bundled car setup. Omit `--weights` to compare
the shipped driver.

Each neural acceptance test starts on the roof with no pickup credit. The driver must bank
all six gates in order down to B2, with no premature ramp entry, on seeds
93001, 93002 and 93003 within 180 simulated seconds per tower. Reserve these
seeds for acceptance. Exit code 0 means pass, 2 means a failed drive and 1
means invalid input. The trainer and recovery tool check this before writing
`drift_ai_weights.cpp` via `--out-cpp`. Use a different filename for experiments.
Check an external candidate's training history separately since raw weight
files contain no seed metadata.

## Verification and tools

```bash
ctest --preset release
ctest --preset release -L collision
bash scripts/validate-macos.sh --headless
git config core.hooksPath .githooks
./build/release/bin/rx7drift --capture build/reference-frames
./build/release/bin/rx7drift --mute --smoke-test build/window-smoke
python3 scripts/verify-captures.py build/window-smoke
```

CTest reports individual cases. The physics, geometry, camera, HUD and audio DSP tests can
run without SDL or a display. The optional SDL controller check uses virtual devices. The
window smoke exercise drives into a collision, changes course, and saves real drawable frames
at wide and portrait sizes. [Automated and hands-on checks](docs/VALIDATION.md)

- `physics/` contains the 240 Hz vehicle simulation, combined-slip tyres, drivetrain, swept collisions and course layouts.
- `game/` contains the SDL entry point, both renderers, procedural scenery, HUD and stereo DSP. The generated HUD atlas lives in `game/hud_atlas.hpp`/`game/hud_atlas.cpp`; regenerate it with `python3 tools/build_hud_atlas.py` from the OFL fonts in `game/assets/fonts/`, the VectorCraft pictogram sheet and the MaterialCraft graphite tile in `docs/ui/sources/`.
- `docs/ui/` holds the HUD art-direction source files and printable artefacts produced with Storytold's open-source tools (FigCraft, VectorCraft, MaterialCraft, CADCraft, TextureCraft, PhotoCraft, LightCraft, EffectCraft, AniCraft, SoundCraft, FilmCraft, DeckCraft, DesignCraft, GridCraft, WordCraft and PDFCraft); [tool provenance and layout measurements](docs/ui/RX-7-HUD-Art-Direction.md) are recorded alongside them. No generative imagery was used.
- `tools/drift_bench.cpp` reports handling figures by engine map and differential. The `car_glb` build target exports the current car for comparison with `tools/glb_scan.py`.
- `tools/drift_ai_train.cpp`, `tools/drift_ai_recover.cpp` and `tools/drift_ai_bench.cpp` train, refine and benchmark the headless, muted neural drift AI (`physics/include/drift/drift_ai.hpp`) constrained strictly to player-camera-viewpoint perception (no 360° x-ray, through-wall GPS, or hidden physics/scoring internals), legal car/camera setup parity (transmission, diff, engine map, camera mode, bounded camera rotation & zoom), and 30 Hz 16-bit SDL2 gamepad inputs. Every AI path runs through a shared AI-only `AiInputShaper` (asymmetric steering slew/EMA, trigger deadband/EMA, optional dwell/slew limits), demo traces sample 15 Hz for 20 s with raw+shaped inputs, and `--neural-ai` lets the trained policy drive in `rx7drift`. `--telemetry-csv` exports 75-channel 60 Hz telemetry including raw-vs-shaped controller columns. `drift_ai_recover` uses exact failure snapshots (including shaper state), early-rejection local corrective search, bounded demonstration/rehearsal memory, selective output-row updates, independent validation/holdout splits, protected regression gates and resumable checkpoints; the Metal trainer allocates only the PPO or FastSAC buffers needed by the active algorithm. [Human-like AI input shaper](docs/ai-input-realism.md) · [RL training and telemetry research](docs/drift-ai-training-research.md) · [failure-focused recovery trainer](docs/ai-recovery-training.md)
- `tools/drift_ai_tui.py` and `tools/drift_drone_render.cpp` (macOS Metal) provide a zero-dependency racing-HUD terminal dashboard (`--demo`, `--train`, `--watch-log`, `--snapshot`) with a 60 fps real-pixel overhead drone camera (Kitty shared-memory / iTerm2 / half-block fallback), strict camera-frustum AI Vision overlay (`V`), AI Brain & Frustum Radar view (`B`), 7-story garage cutaway, Braille gauges, and live score chart.
- The SDL-free `handling_bench` runs 500 scripted driving cases and pairs results against a frozen baseline. [Handling benchmark and tuning workflow](docs/HANDLING.md)
- `tools/glb_bake.py` creates the baked mesh header from a donor GLB. [Model reference catalogue](docs/rx7-fd3s-reference-images.md), [third-party notes](docs/THIRD_PARTY.md)
