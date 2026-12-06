# Headless handling benchmark

Version 1 exercises the production simulation for **500 driving cases, seven shipped courses and
14 maneuver families**. The benchmark runs without the game window, SDL or a GPU. Its reference
run used the release game's default tuning at commit `8313847`. The frozen CSV has every input
and result, so changes to the fixtures can be distinguished from changes to handling.
[Frozen baseline](../tools/handling_baseline_v1.csv) ·
[Fixtures and driver](../tools/handling_scenarios.hpp) ·
[Run and telemetry recorder](../tools/handling_bench.cpp) ·
[Scoring and comparison](../scripts/handling-feedback.py)

## Design and research

The first 30 case IDs are the original nominal runs. Another 350 cases are for development, and
120 were reserved for confirmation before the first tuning screen. Each group keeps the course,
maneuver and differential fixed while deliberately varying longitudinal and lateral start offsets,
initial heading, entry speed or pace, steering and brake command scales, and command latency.
Seeded permutations sample each marginal stratum once within each anchor. Practice uses smaller
lateral offsets to reflect its narrower lanes. The reserved variants belong to nine anchors
across all seven courses, including both mirrored Gymkhana power-over routes. Their nine nominal
anchors are still visible among the 30 canonical cases. This gives sensitivity near known routes.
Broader claims require fresh grouped routes and input profiles before the next tuning campaign.
[NIST on blocking](https://www.itl.nist.gov/div898/handbook/pri/section3/pri332.htm) ·
[McKay et al. on stratified simulation inputs](https://www.stat.cmu.edu/technometrics/70-79/VOL-21-02/v2102239.pdf) ·
[Dwork et al. on adaptive holdout reuse](https://proceedings.neurips.cc/paper_files/paper/2015/file/bad5f33780c42f2588878a9d07405083-Paper.pdf)

The suite includes prescribed steering and braking commands alongside feedback drivers for
tracking and drifting. A paired comparison holds the case and driver fixed so differences
can be attributed to the change under test within that fixture. It records both the commanded
and applied steering, road-wheel angle, signed body slip, yaw rate, speed, contact and scoring.
This makes it possible to see whether a track improvement required additional steering or a
drift link occurred before a loss of control. Real-vehicle procedures motivate repeatable
entries and yaw measurements. The thresholds and measured rates describe these scripted
in-game cases, with no inference about player failure rates or road-vehicle fidelity.
[Glasserman and Yao on paired simulation inputs](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.38.6.884) ·
[FMVSS No. 126](https://www.govinfo.gov/content/pkg/CFR-2024-title49-vol6/xhtml/CFR-2024-title49-vol6-sec571-126.html) ·
[Goh, Goel and Gerdes on drift path and sideslip control](https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/marty_avec2018_fullpaper_0.pdf) ·
[NASA simulation credibility standard](https://standards.nasa.gov/standard/NASA/NASA-STD-7009)

## Measures

| Family | Main measures |
| --- | --- |
| Launch, ABS stop, reverse | Target speed, heading, stopping distance and time, and distance driven backward before going forward |
| Lane change, slalom, surface grip | Minimum route progress, RMS and peak lateral error sampled on physics ticks, body slip, and change in grip for the surface probes |
| Grip turn and trail braking | Correct signed heading change, exit speed relative to entry, body slip and clearance |
| Handbrake and clutch kick | Entry slip, recovered exit angle and speed, and RPM rise for clutch kicks |
| Power-over, linked drift and recovery | Time in signed drift bands, confirmed in-game link and opposite drift, exit speed, and time to sustained alignment |
| Full-lock probes | Sustained spin as an expected limit with arcade assist disabled, or controlled slip and yaw with it enabled |

All scores use the 240 Hz physics ticks. An unexpected spin means at least 100 ms at 90° or
greater absolute body slip, above the 8 km/h speed floor and in a forward gear. Recovery
requires 100 ms with absolute slip below 10°, absolute yaw rate below 43°/s and speed above
10 km/h. It reports the beginning of that continuous interval. The catch exercises seed a
slide using the candidate's own dynamics and measure end-to-end recovery. Contact and every
applicable reason are kept even if a case already requires review. The telemetry trace is
optional and can be sampled at 30 Hz for review or at 240 Hz for tick-level diagnosis.

## Run and compare

Build only the benchmark on Apple Silicon macOS. Set `DRIFT_BUILD_GAME=OFF` to configure
without the game or renderer, and use the `portable` preset on Linux or Windows.

```bash
cmake --preset release
cmake --build --preset release --target handling_bench
./build/release/handling_bench --out build/handling-baseline --trace all --trace-hz 30
python3 scripts/handling-feedback.py report build/handling-baseline/summary.csv --out build/handling-report
```

1. Write down the handling hypothesis, parameter change, target metric and acceptable trade-offs.
   Freeze driver inputs and scoring for a physics comparison. Use probes with the same setup
   and one change at a time to distinguish driver, vehicle and course effects.
2. Compare on the 380 canonical and development cases. Inspect new failures at their earliest
   trace event, then check median, 90th-percentile and worst deltas. Continuous deltas use only
   pairs that both meet the criteria and have the metric available. Smaller positive deltas
   are less degradation, and negative deltas are improvements.
3. If a candidate clears development, record the chosen settings before running the 120 reserved
   cases. Apply the same outcome gate and the original target-metric criteria. Changes to case
   inputs, scoring or driver behavior require an explicit versioned reference. Use direct
   keyboard and gamepad play before making claims about player feel.

```bash
./build/release/handling_bench --split tuning --countersteer-assist 0.36 \
  --out build/handling-candidate --trace 17 --trace-hz 240
python3 scripts/handling-feedback.py compare tools/handling_baseline_v1.csv \
  build/handling-candidate/summary.csv --split tuning --out build/handling-deltas --gate
```

The example is a rejected tuning from the first screen. The compare command also accepts
`--split holdout` with a matching candidate run. Each command saves one scored or paired row
per case and a JSON summary by course, maneuver and split. With `--gate`, exit 1 means a new
hard reason or a regression in case status. Exit 2 means invalid or incompatible input. Run
into a fresh directory because the executable preserves existing reports. Linux CI runs the
full comparison and uploads the paired evidence.

## First benchmark

| Set | Cases | Criteria met | Review | Expected limit |
| --- | ---: | ---: | ---: | ---: |
| Canonical | 30 | 21 | 8 | 1 |
| Development | 350 | 251 | 82 | 17 |
| Reserved | 120 | 73 | 47 | 0 |
| Total | 500 | 345 | 137 | 18 |

The baseline contains 697,880 observations. A repeat on arm64 macOS and a release run on
arm64 Linux produced byte-identical summary CSVs. Linux x86-64 matched all outcomes and hard
reasons, with one difference of 0.00000001 N·s in peak collision impulse. Review reasons
overlap. Contacts affected 94 cases and unexpected spins affected 17. All 67 straight ABS
stops, 50 conventional lane changes and 17 recovery probes met their respective criteria.

- **Linked Gymkhana drift.** All 18 cases required review. Twelve registered a spin, 11 had
  contact and 14 finished without enough exit speed. Link credit alone did not delimit a
  controlled transition. A separate driver probe used 12% throttle and 42% steering during
  transition, then 45% of the original throttle command in the second drift. The nominal case
  linked with 44.33° peak body slip and a 22.93 km/h exit. Across all 18 cases, unexpected spins
  fell from 12 to two and contact from 11 to eight, but 14 cases missed the linked-drift criteria
  and only the nominal case met all criteria. Keep this probe separate from the frozen driver.
  Investigate transition timing, opposite-band entry and throttle together across varied starts.
- **Trail braking.** All 18 B2 and 13 of 14 Figure Eight trials touched a boundary. A wider
  Figure Eight run-up removed the nominal contact in an isolated probe. Match the command
  sequence in open space before changing brakes or tires.
- **Slalom.** Roof Deck and P2 Night Shift contributed every path-error miss, 32 of 50
  slaloms. Compare tracking phase lag, steering saturation and lookahead at matched speed
  and path wavelength. Lane changes and Figure Eight slaloms met their respective criteria.
- **Differential.** The P3 recovery contact also occurred with the default 2-way LSD. Moving
  its run-up removed contact. Compare differentials at the same entry, progress and command
  sequence to distinguish handling differences from line placement.

All four parameter screens failed the tuning gate. The least disruptive candidate received
one diagnostic reserved run after the decision to keep the release tuning was recorded.

| Candidate | Split | Improved | Status regressions | Cases with new hard reasons |
| --- | --- | ---: | ---: | ---: |
| Countersteer self-alignment 0.36 | Tuning | 12 | 10 | 19 |
| Countersteer self-alignment 0.60 | Tuning | 5 | 22 | 34 |
| Steering rate 5.0 rad/s | Tuning | 5 | 4 | 23 |
| Self-alignment 0.60 and steering rate 5.0 rad/s | Tuning | 5 | 21 | 43 |
| Countersteer self-alignment 0.36 | Reserved | 10 | 9 | 12 |

Hard-reason counts can overlap status regressions. On the reserved cases where both runs
met their criteria, 0.36 self-alignment lengthened median measured recovery by 0.167 s and
increased its 90th-percentile degradation to 0.521 s across 29 pairs. The shipped baseline
uses 0.48 self-alignment and a steering rate of 3.8 rad/s.
