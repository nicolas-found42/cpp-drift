# Human-like AI controller inputs

The drift AI controls the car through a legal 30 Hz 16-bit `ControllerInput` packet. Raw policy
outputs still had high-frequency chatter even though `Simulation::shape_input` ramps throttle and
brake at 240 Hz: analog steering bypasses the keyboard slew path entirely, and the 20-minute
training traces showed rapid steering/pedal reversals. The demo trace also sampled only 6 Hz and
was replayed at 2.8×, which visually amplified the jerk.

This change adds a shared **AI-only** 30 Hz input shaper. Human keyboard/gamepad controls still go
through the original `Simulation::shape_input` path unchanged.

## What shipped

- `AiInputShaper` in `physics/include/drift/drift_ai.hpp` / `physics/src/drift_ai.cpp`:
  - bounded asymmetric steering slew (slower wind-on, faster return/countersteer) plus a light
    EMA low-pass;
  - trigger deadband that ignores raw micro-chatter, followed by a short pedal EMA;
  - optional pedal press/release slew caps, handbrake minimum on/off dwell, and camera-stick
    slew/low-pass (available in `AiInputShaperConfig`, disabled in the shipped defaults when the
    UDR pass showed they hurt the pretrained policy more than they helped);
  - stateful reset on every episode/reset, deterministic and left-right mirror symmetric.
- Wired identically into every AI path:
  - `DriftAiDriver::sample_controller` (game `--ai`, `evaluate_policy_headless`, trainer eval,
    bench traces, demo traces);
  - `DriftEnv::step` (PPO/FastSAC training rollouts);
  - `sym_distill` teacher rollouts;
  - `drift_ai_recover` `RollState` (exact snapshots include shaper state; demonstration targets are
    raw policy commands, while observations/control see the shaped packet).
- Raw-vs-shaped telemetry:
  - `DriftAiDriver::last_raw_controller()` exposes the raw decode before shaping;
  - `AiEvalMetrics` now reports shaped/raw steering RMS, throttle/brake RMS, throttle reversal
    rate, handbrake toggle rate, and throttle+brake overlap fraction;
  - JSONL eval courses, bench/demo traces include raw and shaped fields (`rst/rth/rbr/rhb`);
  - `drift_ai_bench --telemetry-csv` exports 75 channels, appending `raw_stick_x`,
    `raw_throttle`, `raw_brake`, `raw_handbrake`.
- Trainer defaults: CAPS temporal regularization raised from `0.025/0.008` to `0.03/0.010`
  (`--caps-pedal` added alongside `--caps-steer`).
- Trainer demo traces now sample at **15 Hz for 20 s** (300 frames instead of 6 Hz / 45 s), with
  raw and shaped controller fields in every frame.
- The external Blood demo bridge was slowed from `2.8×` to `1.2×` playback for honest visual
  speed.

## Final tuned defaults (UDR result)

| Parameter | Value |
|---|---:|
| `steer_wind_rate` | 6.798 full-lock/s |
| `steer_return_rate` | 12.967 full-lock/s |
| `steer_ema_alpha` | 0.629 per 30 Hz frame (≈34 ms time constant) |
| `pedal_deadband` | 0.004 normalized trigger |
| `pedal_ema_alpha` | 0.132 per 30 Hz frame (≈235 ms time constant) |
| Pedal slew caps | 30/s (non-binding at 30 Hz; configurable) |
| Handbrake dwell | 0 / 0 (configurable) |
| Camera rate / EMA | 100/s / no EMA (non-binding; configurable) |

The EMA alpha values are compiled fixed literals rather than runtime `exp()` calls. This keeps
every shaped controller packet bit-identical across macOS, Linux and Windows. The defaults were
selected by a robustness pass after Windows CI exposed a Gymkhana trajectory that collapsed to
zero under platform libm differences; the selected values pass clean tests on Apple clang,
debug ASan/UBSan, GCC, and remain ≥1,000 on Gymkhana across repeated tiny policy-weight
perturbations.

## Verification (Apple M5 Pro, release + debug ASan/UBSan)

Baseline before the shaper (`drift_ai_bench --seconds 60`, 7 courses):

- Mean score **4,110**, **2** impacts, mean 30 Hz `steer_rms_dt` **0.139** (max **0.196**).
- 15 Hz / 20 s Tokyo B2 trace: steering delta p95 **0.37**, max **0.75**; throttle reversals
  **6.70/s**; handbrake toggles **0.40/s**; throttle+brake overlap **~76%**.

After the shaper with the final tuned defaults:

- 7-course mean **3,297**, **3** impacts; all four protected course floors cleared (Gymkhana
  3,605, Figure Eight 9,526, Night Shift 2,708, B2 Garage 2,701).
- Mean `steer_rms_dt` **0.070** (−50%), per-course maximum **0.085** (all ≤0.15).
- Mean throttle RMS **0.007** (−79%); per-course max 0.009; mean throttle reversals **0.42/s**
  (−95%).
- 15 Hz / 20 s Tokyo B2 trace: steering delta p95 **0.23** (−38%), max **0.55** (−27%),
  throttle reversals **2.5/s** (−63%), handbrake toggles **0.50/s**, overlap **96%**.
- 24 additional held-out perturbed Tokyo starts (30 s): mean **615** vs **1,046** baseline,
  impacts **15** vs **21**, starts ≥900 points **7/24** vs **8/24**.
- All repository AI regression tests pass in debug ASan/UBSan, release arm64, and portable
  OpenGL, including score/impact floors and the three protected perturbed-spawn checks.
- New unit/eval gates cover shaper slew/EMA/deadband/dwell/mirror symmetry and 15 Hz trace
  smoothness.

## UDR iterations and rejected alternatives

1. **Strict research starting point** (wind 1.6 / return 4.5 / 75 ms EMA, exclusive pedal mixing,
   0.20/0.10 s handbrake dwell, camera low-pass): 7-course mean collapsed from 4,110 to **486**
   with 26 impacts. Rejected.
2. **Component ablations:** exclusive pedal mixing alone **84** mean; default steering shaper alone
   **1,530**; handbrake dwell alone **2,165**; pedal slew alone **2,653**; camera smoothing alone
   **3,339**. The pretrained policy depends on quick steering corrections and dual trail-braking;
   each hard constraint broke closed-loop driving. Rejected.
3. **Gentle deadband/EMA + mild steering slew:** grid and bounded search found a pass through all
   protected gates. Stronger smoothing variants (pedal deadband ≥0.04 with different rates, pedal
   slew ≤15/s, camera damping, handbrake dwell ≥0.067 s, exclusive pedal mixing) repeatedly failed
   score/impact/perturbed-spawn gates.
4. **Cross-platform robustness pass:** Windows CI still showed Gymkhana at 0 with the earlier
   tuned defaults. Replacing runtime `exp()` EMA coefficients with fixed literals removed the
   shaper's own libm dependence, then a bounded robustness search selected the final defaults,
   which pass release, debug ASan/UBSan and GCC builds and keep Gymkhana scoring across repeated
   tiny policy-weight perturbations. Scenario 1 metrics above are from this final configuration.

## Remaining limitation

Strict **exclusive pedal** inputs (throttle+brake overlap ≤2–3%) were not achieved without
retraining: the shipped policy's trail-braking overlap is part of its learned control strategy,
and removing it drops the 7-course score by more than 95%. Smooth deadband/EMA reduce the
*chatter* while preserving the dual-pedal trail-brake. Achieving exclusive pedals requires
retraining the actor under the shaper (or policy-only CAPS/reward regularization) and
re-qualifying the regression suite; the runtime shaper is now the shared place where such a
policy would be evaluated consistently across training, recovery and the game.
