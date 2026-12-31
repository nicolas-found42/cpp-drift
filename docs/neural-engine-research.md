# Apple Neural Engine in PPO training

The original trainer used Metal tensor operations on the GPU. Apple distinguishes
[GPU Neural Accelerators from the separate Neural Engine](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/).
The efficient preset runs selected policy predictions through Core ML during
training. Their outputs directly determine actions, rewards and subsequent states.

## Choosing a schedule

| Flags | Environments × steps | PPO epochs | Evaluation interval | Core ML batches per update |
| --- | ---: | ---: | ---: | ---: |
| Default Metal PPO | 1,024 × 24 | 2 | 20 | 0 |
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
