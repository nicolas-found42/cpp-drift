# Apple Neural Engine in PPO training

The original trainer used Metal tensor operations on the GPU. Apple distinguishes
[GPU Neural Accelerators from the separate Neural Engine](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/).
The efficient preset runs selected policy predictions through Core ML during
training. Their outputs directly determine actions, rewards and subsequent states.

## Choosing a schedule

| Flags | Environments × steps | PPO epochs | Evaluation interval | Core ML batches per update |
| --- | ---: | ---: | ---: | ---: |
| Default Metal PPO | 1,024 × 24 | 2 | 20 | 0 |
| `--sprint` | 2,048 × 12 | 1 | 5, with early stopping | 3 if available |
| `--efficient` | 2,048 × 12 | 1 | 100 | 3 if available |
| `--efficient --metal-only` | 2,048 × 12 | 1 | 100 | 0 |
| `--efficient --ane` | 2,048 × 12 | 1 | 100 | 12 |

The efficient preset keeps the first and twentieth tower checkpoints as well as the
final evaluation. Checking only every 100 updates after the start missed useful
early policies in warm-started runs. An explicit interval overrides this behavior.
Explicit environment, horizon, epoch and evaluation settings take priority.
`--ane-every N` requests steps 0, N, 2N and so on within each rollout.
`--ane` and `--ane-every` require the Metal simulator, 2,048 environments and a
successful Core ML placement check. They also work with the regular two-epoch
budget. The automatic preset uses Metal for other shapes or if initialization
fails. Once active, a prediction or validation failure stops training.
Keep `rollout.mlpackage` beside the trainer when moving it. CMake copies the
package at build time. Only [regenerating it](../tools/build_ane_actor.py)
requires coremltools 9.

## What executes where

1. Metal simulates the car and prepares normalized observations. Selected steps
   also write a shared FP16 matrix containing the same BF16-rounded values.
2. The [Core ML actor](../tools/drift_ai_ane.hpp) packs the current weights once per
   update. [Matrix multiplication](https://apple.github.io/coremltools/_modules/coremltools/converters/mil/mil/ops/defs/iOS15/linear.html)
   accepts runtime weights, so training can change the policy without compiling a
   model per update. The graph has three matrix products, two biases and two tanh
   activations. The first prediction checks 80 logits from eight environments
   against CPU FP32 inference. The tolerance is 0.025 plus 1% of the reference magnitude.
3. Metal applies the output bias, samples controls and computes rewards, advantages,
   gradients and optimizer updates. Each Core ML prediction requires waiting for
   Metal and handing the result back. Sending every step through Core ML increases
   synchronization overhead.

Core ML uses [CPU and Neural Engine](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine)
on macOS 15+ with a compatible Metal trainer. All three matrix products must prefer
the Neural Engine in the [compute plan](https://developer.apple.com/documentation/coreml/mlcomputeplandeviceusage).
Preference predicts placement. CPU fallback is possible. On the M5 Pro, both
ANE memory links showed active bandwidth states during a 200-update hybrid run
and remained idle during the Metal-only control. These are system-wide observations.
Use [Instruments](https://developer.apple.com/videos/play/wwdc2023/10049/) for
per-operation attribution. CPU and ANE energy readings were inconsistent across samples and are excluded.

## Benchmark procedure

Run each preset in a fresh process, alternating order. Use the same release build,
seed, layout, pretrained policy, validation duration and transition count. Measure
elapsed time including setup and final evaluation, user plus system CPU time,
the training loop's reported steps per second, and the system GPU energy delta.
The latter includes other GPU users. It cannot establish total power or battery life.

```sh
/usr/bin/time -p build/release/drift_ai_train --efficient --init-pretrained \
  --seed 2027 --updates 600 --eval-seconds 30 --log-jsonl build/driver.jsonl \
  --out-bin build/driver.bin
```

Every schedule collects 14,745,600 transitions. Reducing epochs cuts gradient
work. Reducing validation frequency saves CPU time and changes checkpoint selection
and curriculum feedback. Use `--eval-every 20` to restore the original cadence.
Always compare final 60-second score and impacts separately from throughput.

## Measured results

On an Apple M5 Pro, three interleaved runs per schedule started with the same pretrained actor on seed 2027. Each collected 14,745,600 transitions over 600 updates, evaluated checkpoints for 30 seconds per course and scored the selected policy for 60 seconds on each of the seven courses. Values are medians per column. CPU time sums user and system time. GPU energy is a system-wide counter delta.

| Schedule | M steps/s | Elapsed | CPU time | GPU energy | Points/s | Impacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 1.119 | 13.92 s | 8.41 s | 148.5 J | 43.1 | 16 |
| Efficient + ANE | 1.442 | 11.40 s | 5.04 s | 114.1 J | 45.7 | 14 |
| Efficient Metal | 2.117 | 7.57 s | 2.40 s | 94.1 J | 33.6 | 14 |

The regular schedule uses two epochs and evaluates every 20 updates. Both efficient schedules use one epoch, retain the early check at 20 and space later evaluations 100 updates apart. Comparing the two efficient rows isolates the cost of Core ML handoffs. The Neural Engine path uses changing weights and feeds actual sampled controls back into training. Both ANE memory links became active during a separate hybrid run and stayed idle during its Metal-only control.

All nine selected checkpoints also ran for 60 seconds from each of the seven floors on seeds 2028–2032. The median points per second across the three checkpoints for each schedule were 39.1 for Standard (54 impacts, 64 pickups, 0 gates banked), 36.2 for Efficient + ANE (62 impacts, 64 pickups, 0 gates banked), 53.6 for Efficient Metal (62 impacts, 84 pickups, 0 gates banked). Counts cover 35 episodes per checkpoint. These results measure a short warm start. They do not establish time to a target score.

The starting policy scored 53.6 points/s on those five held-out layouts. Two Metal-only runs and one hybrid run retained that starting behavior. The nine selected checkpoints banked only two gates in 315 held-out episodes. These timing results justify a faster training option. They do not justify promoting any of these checkpoints.

## More layouts per batch

On Metal PPO, `--layouts N` partitions the existing environments across 1–64
seeded towers. For example, `--efficient --layouts 16` starts 128 cars on each
tower. All 2,048 cars still supply 12 decisions per update. Each car moves to
the next tower on episode reset. Crossing a ramp keeps its current geometry.
A timeout saves the outgoing tower index with the state used to predict the
terminal value. The simulator uploads all geometry at initialization.

The first tower uses the requested seed. Tower i uses the seed plus
`i * 0x9e3779b97f4a7c15` modulo 2⁶⁴. The curriculum feedback, terminal map and demo track the first tower.
For randomized training the selector uses three other towers starting at
index 64 and skips reserved acceptance seeds. The evaluation log separates
the selection metric from the first tower's seven course results. Increasing the layout count spreads samples more widely
and reduces samples per tower. It does not multiply the number of decisions.
Multiple layouts require at least one car per tower and cannot be combined
with the flat skidpad mode or classic geometry.

## Short warm-start trials

Use `--sprint` to screen changes to the driver. It requires Metal GPU simulation
and checkpoint evaluations. Like `--efficient`, it can use Core ML or accept
`--metal-only`. The default actor learning rate stays at 0.00008 to limit how far a
warm start moves between checks. Use `--lr` and `--lr-max` to tune it.

The first update establishes the reference score. The trainer then evaluates
every five updates by default, including during the ten-update critic warmup.
Each checkpoint runs all seven courses. A higher score resets patience. Four
consecutive checks without improvement after warmup end the run. The score also considers time stationary, recovery success, drift time,
premature ramp entries and banked descents. The [driver acceptance check](../README.md#checkpoints-and-driver-acceptance)
uses a separate roof-to-B2 test. A later improvement
can be missed. Use a fixed schedule to investigate late learning.

The output binary holds the highest-scoring checkpoint. Its `.last` sibling
holds the final actor. Keep the input and both output paths separate. The final
JSONL evaluation reports `step`, `total`, `best_step` and `stopped_early`. The
update stream reports `decisions_s` for the 30 Hz policy and retains `sps` for
240 Hz physics ticks. Each decision spans eight ticks.

Sprints evaluate independent courses in parallel and wait for each result
so a busy evaluator cannot silently change the stopping rule. Fixed schedules
use one background evaluator to limit peak CPU load and report any skipped
evaluations. The final report reuses results only for
the winning weights, matching course set and exact duration. The other duration
still runs in full.

To compare runs, change the training seed and keep a separate set of benchmark
seeds. The benchmark reads the trainer's raw FP32 binary with the bundled driver
setup. It selects the original geometry if no seed is supplied. A seed applies
to the whole tower, including the scripted baseline, telemetry and replay trace.

```sh
build/release/drift_ai_train --sprint --seed 2027 --updates 1200 --eval-seconds 60 \
  --log-jsonl build/trial.jsonl --out-bin build/trial.bin
for seed in 2028 2029 2030 2031 2032; do
  build/release/drift_ai_bench --seed "$seed" --seconds 60
  build/release/drift_ai_bench --seed "$seed" --seconds 60 --weights build/trial.bin
done
```
### Timing and driving quality

On an Apple M5 Pro, the release trainer at `7ef35b8` and the updated build each
ran 120 updates with the bundled driver on seeds 2027, 42 and 1337. We varied
the order within each seed. Each run collected 2,949,120 policy decisions with
JSONL logging, binary output and 60-second checkpoint evaluations. The table
shows median process elapsed time, user plus system CPU time, system GPU energy
delta and trainer-reported buffer allocation.

| Schedule | Elapsed | CPU time | GPU energy | Buffers |
| --- | ---: | ---: | ---: | ---: |
| Previous standard | 3.001 s | 3.32 s | 30.85 J | 69.4 MiB |
| Standard | 2.918 s | 2.28 s | 33.46 J | 69.4 MiB |
| Efficient, one tower | 2.150 s | 1.33 s | 24.54 J | 72.2 MiB |
| Efficient, 16 towers | 2.162 s | 1.38 s | 25.42 J | 73.1 MiB |

Only the standard rows match the two-epoch optimizer schedule. Background
evaluation can skip checkpoints when busy, affecting curriculum feedback.
All six efficient runs selected the initial checkpoint. The small timing
difference between one and 16 towers is within run-to-run variation. Other
system workloads affect the GPU counter. No total device energy claim follows.

In a separate comparison using the same seeds and a 1,200-update budget, the
previous standard runs took a median 24.932 s and 19.37 CPU seconds. The
16-tower sprints took 1.472 s and 3.17 CPU seconds. They stopped at updates
45, 35 and 30, selecting updates 25, 15 and 1 respectively. This is about
17× shorter wall time for a trial with far fewer updates. The timings come
from separate runs under variable load.

Each saved driver was evaluated for 60 seconds on each floor of five unseen
towers (2028–2032). The three sprints scored 43.70, 35.87 and 53.63 points/s.
The previous full runs scored 36.63, 53.63 and 53.63. The starting policy scored
53.63. None of these six checkpoints banked a gate on the unseen towers.
The sprints improved the training-layout score on two seeds. They did
not demonstrate faster learning to a target score on unseen layouts.
