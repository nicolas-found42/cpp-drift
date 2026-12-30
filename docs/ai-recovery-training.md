# Failure-focused recovery trainer

`drift_ai_recover` is a headless, CPU-only recovery-learning tool for the existing
`256 -> 384 -> 256 -> 10` drift policy. It does not change the 240 Hz physics, the legal 30 Hz
gamepad pipeline, the strict player-camera observation, or the deployed policy ABI.

The tool turns exact simulator snapshots of failures into a small, verified demonstration set,
updates only the requested policy output rows, and rejects any revision that regresses independent
validation or the repository's protected perturbed-spawn checks.

## Workflow

1. **Evaluate deterministic splits.** Standard starts, seeded perturbed starts and a separate
   holdout split are evaluated with the same 60 s legal gamepad evaluator used by
   `drift_ai_bench`. The holdout split is never used for candidate selection.
2. **Capture exact failure snapshots.** A bounded ring of `Simulation + PlayerCamera +
   ControllerAdapter + AiInputShaper + controller history` value copies keeps the state immediately
   before an impact or extended low-speed trap. Copying `RollState` is an exact snapshot: restoring
   it and replaying the same policy reproduces the next 60 steps bit-for-bit
   (`exact_snapshot_restore` self-test).
3. **Search legal corrective maneuvers.** Up to 16 candidates per failure try lift-off, braking,
   left/right steering, countersteering, handbrake rotations, reverse-out and brake-transfer
   recoveries. A candidate is rejected the instant it becomes irreversible (new impact, sustained
   low-speed trap, or more than two new rapid reversals), rather than simulating the rest of the
   episode. A reward is accepted only when it completes the episode without new impacts, sustains
   at least 1 s of drift, finishes uninjured/non-stalled, and improves the failed run by at least
   250 points (minimum 1,000).
4. **Store compact demonstrations.** Accepted corrections retain only the override + transition
   observations and action targets in a bounded ring (`4,096 * 1,056 B` = 4.12 MiB). A separate
   bounded behavior-preservation rehearsal ring (`2,048` samples = 2.06 MiB) keeps the existing
   policy's behavior on clean and dev trajectories. Total demonstration storage is capped at
   ~6.2 MiB before policy/checkpoint buffers.
5. **Selective policy updates.** Only the final output rows (and optionally the last hidden layer
   in `--scope auto`) are trained with Adam and an anchor toward the original weights; layers 1–2
   stay byte-identical under `--scope output`. `--outputs` can restrict updates to `drive`
   (steering/throttle/brake), individual outputs, or `all`.
6. **Validation and protected gates.** A candidate must improve the validation objective and mean
   score without adding validation impacts, zero-score starts, scoring losses, circling or
   zig-zagging; standard-start mean/scoring/zero must not collapse; and the repository's three
   perturbed-spawn checks (30 s, impact/circle/score limits) must still pass. The tool tries up to
   six deterministic trial variations of learning rate, anchor and rehearsal weight and stops on
   the first candidate that clears every gate.
7. **Resumable checkpoint.** `--checkpoint PATH` stores the original and current policy, bounded
   demonstration and rehearsal rings, and pass counter atomically for `--resume`.

## Running

```bash
cmake --build --preset release --target drift_ai_recover
./build/release/drift_ai_recover --self-test
./build/release/drift_ai_recover --workers 3 --passes 1 \
  --out-bin build/recovered.bin
```

Useful controls: `--init-pretrained` (default) or `--init-bin PATH`, `--checkpoint PATH --resume`,
`--dev-alt-per-course N`, `--val-alt-per-course N`, `--holdout-alt-per-course N`, `--max-demos N`,
`--search-lead N`, `--capture-post N`, `--trials N`, `--scope output|last2|auto`, `--epochs N`,
`--lr F`, `--anchor F`, `--preserve-weight F`, and `--seed N`. All work is bounded to the
requested worker count (default 3); workers sleep/join normally rather than spin.

## Measured reference run (Apple M5 Pro, release build)

Historical pre-shaper baseline `drift_ai_bench --seconds 60`: 7-course mean `4,110` points,
2 impacts, Roof Deck `0`. With the current AI input shaper defaults, `drift_ai_bench --seconds 60`
reports 7-course mean `3,297`, 3 impacts, mean shaped `steer_rms_dt` `0.070` (see
[human-like AI inputs](ai-input-realism.md)). The recovery run below was measured before the
shaper; recovery evaluations now apply the same shaper through `evaluate_policy_headless`.
Recovery run with the default 49-start dev split and 49-start validation split:

- `30/49` dev starts captured a failure; local search reduced `354` candidate evaluations to
  `332` early rejections and solved `13/30` failures, producing `307` verified correction samples.
- Search elapsed time: `0.94 s` wall on 3 workers.
- Demonstration memory: `0.31 MiB` used (ring capacity `4.12 MiB`), rehearsal `2.06 MiB`.
- Full one-pass run (including both split evaluations, training trials and checkpointless holdout)
  elapsed ~`16 s` wall, `35 s` CPU, with `3` workers (~`2.2x` parallelism efficiency).
- The first selective candidate improved validation mean `2,455.6 -> 2,475.8` and the untouched
  56-start holdout `2,067.8 -> 2,373.4` (`+305.5`, impacts `57 -> 43`, scoring starts `28 -> 31`),
  but **the protected regression gate rejected it** because one repository perturbed-spawn check
  fell below its 900-point floor (`3,093` vs `3,709` sum across the three checks). The shipped
  policy weights therefore remain unchanged. This is the intended safety behavior: an independent
  validation improvement is not sufficient to ship if existing generalization is harmed.
- Checkpoint resume was exercised: a second invocation loaded `111` pending demos and `1,969`
  rehearsal samples and continued at pass 2.

This establishes that exact-snapshot maneuver search is fast and memory-light, and that output-row
imitating updates can transfer to held-out starts, while also showing that unconstrained global
output-layer updates can overfit canonical regression starts if the gate is not present.

## Metal trainer allocation modes

`MetalTrainer::init(..., MetalTrainMode)` now supports `Ppo` and `FastSac` modes in addition to
the `Both` self-test mode. An on-policy PPO run no longer allocates FastSAC's twin Q critics,
targets, Q-only scratch, next-observation critic buffers or replay ring; FastSAC no longer allocates
the PPO critic, PPO rollout/advantage/eval buffers or SAC-unused PPO scratch. The allocation
self-test at `max_half_envs=64, max_ppo_steps=256, max_batch_size=256` reports:

| Mode | Device allocation delta | Saved vs Both |
|---|---:|---:|
| Both | 55.02 MiB | — |
| PPO | 20.42 MiB | 34.59 MiB |
| FastSAC | 46.09 MiB | 8.92 MiB |

The delta includes each trainer's own buffers plus the shared compiled shader context; the savings
column is the direct allocation difference. Production PPO and FastSAC runs at larger batch sizes
were exercised after the split and complete normally; the trainer prints `buffers=X MiB` at startup.
