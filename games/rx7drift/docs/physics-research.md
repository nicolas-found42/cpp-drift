# Primary-Source Vehicle Dynamics & Drift Physics Research: Mazda RX-7 (FD3S) in Tokyo B2F Garage

> **Scope & Hard Constraints (verified directly against `CMakeLists.txt`, `physics/`, `tests/`, and `game/`):**
> 1. **Pure C++26, zero external dependencies:** `drift_physics` links nothing beyond the C++ runtime and compiles cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror` (`CMakeLists.txt:56-78`).
> 2. **Fixed 240 Hz determinism:** Every upgrade must preserve bit-identical replay under `Simulation::kHz = 240` (`simulation.hpp:31-32`) and refresh-rate independence across 60/120/144 Hz via `FixedStepClock`'s exact integer `ns * hz` accumulator (`timestep.hpp:11-38`, `test_timestep.cpp:91-121`). No non-deterministic `<random>` distributions or platform-varying wall-clock reads inside `physics/`.
> 3. **Performance budget:** Sustain real-time 240 Hz on Apple Silicon M1+ alongside Metal rendering AND keep the entire headless CTest suite well under `2 s` total (current unmodified release baseline measured on disk: **`0.068 s`** for all 45 tests across 7 suites).
> 4. **Collision OBB & geometry invariance:** Preserve FD3S collision OBB extents (`4.285 × 1.760 m`, `vehicle.hpp:56-57`) and Tokyo B2F garage walls/pillars/barriers (`garage.hpp:29-34`, `garage.cpp:9-33`). Note also the existing front inner wheel-well clearance test (`test_meshgen.cpp:155-181`, `meshgen.cpp:655-658`), which enforces `min_steered_z > 0.425 m` against `inner = 0.41 m` — bounding `max_steer <= 0.75 rad (43.0°)` unless `meshgen.cpp` is updated in tandem.
> 5. **Dual-input playability (Keyboard + Analog Gamepad):** Must feel intuitive, forgiving to learn, and expressive to master on both digital keyboard (`W/A/S/D/Space`) and analog gamepad (`main.cpp:336-356`), while delivering authentic rear-wheel-drive FD3S drift dynamics.

---

## 1. Baseline Audit of Current `rx7drift` Physics Implementation

Direct line-by-line inspection of `physics/include/drift/*.hpp`, `physics/src/*.cpp`, `tests/*.cpp`, and `game/main.cpp` shows a remarkably clean, defensive foundation — paired with nine concrete, mathematically verifiable physics defects and high-leverage authenticity gaps.

### What the Current Architecture Gets Right (Preserve)
- **Exact integer fixed-timestep clock** (`timestep.hpp:11-38`, `timestep.cpp:13-33`): zero float accumulation drift across 60/90/120/144 Hz displays; spiral-of-death cap (`max_frame_ns = 100 ms`, `max_steps_per_frame = 24`).
- **Linearly-implicit wheel-speed solver** (`vehicle.cpp:34-65`): backward Euler with frozen positive secant stiffness `kx_secant` avoids explicit-Euler low-speed stiffness blowup and guarantees brakes cannot reverse wheel spin.
- **Exact normal-load conservation & NaN hardening** (`vehicle.cpp:69-114`, `vehicle.cpp:322-327`): clamping negative loads and renormalizing preserves $\sum F_{z,i} = mg$ strictly at every step.
- **Correct body-frame total inertial acceleration** (`vehicle.cpp:304-306`): `accel_body = rotate(force_world / m, -s.yaw)` equals $(\dot{v}_x - r v_y,\; \dot{v}_y + r v_x)$, properly including centripetal acceleration without separate Coriolis bookkeeping. Visual pitch/roll matrix signs (`main.cpp:446-449`, `mathx.hpp:66-86`) also verify correct (nose lifts on accel, dives on brake; roof leans toward $+Z$ = outside right on left turn).
- **Thoughtful drift-aware details:** Auto-upshift blocks premature gear changes mid-slide when `rear_slip >= 0.3` (`vehicle.cpp:186`); reverse-gear `std::swap(throttle, brake)` (`vehicle.cpp:180`) cleanly coordinates brake lights (`main.cpp:435`) and reverse lamps (`main.cpp:438`).

### Concrete Physics Defects & Authenticity Gaps

| # | Domain | Current Code (`file:line`) | Verified Defect / Physics Gap |
|---|---|---|---|
| **D1** | **Tire load sensitivity & roll balance** | `tire.cpp:35`, `vehicle.hpp:41`, `vehicle.cpp:94-100` | **Zero tire load sensitivity:** `max_force = mu * fz` with constant `mu`. Because inner-front wheel lift requires $a_y = t / (4 s_f h) = \mathbf{1.417\,g}$ (unreachable on $\mu = 1.05$), lateral load transfer cancels identically on an equal-slip axle (proof in §3.1). Empirical baseline skidpad tests (`v = 15 m/s`) confirm that `front_roll_share` (`0.30` vs `0.56` vs `0.80`) only alters balance today via the parasitic locked-spool left/right slip asymmetry (D3), not physical tire load sensitivity. |
| **D2** | **Handbrake + throttle stall/override** | `vehicle.cpp:200-214, 264-280` | **Handbrake does not declutch:** Holding `W` + `Space` applies `axle_torque` (`4,740 Nm` in 1st gear at `launch_rpm = 4800`, `2,742 Nm` in 2nd) directly *against* `handbrake_nm = 3,200 Nm`. In 1st gear, the engine **overpowers the handbrake by `+1,540 Nm`** (rear wheels cannot lock!); in 2nd gear, **85.7%** of handbrake torque is cancelled. `test_drift.cpp:103` only passed because it passed `throttle = 0.0`. |
| **D3** | **Hardcoded locked spool differential** | `vehicle.cpp:182, 200, 278-279` | **`wheel_omega[RL] = wheel_omega[RR]`** hardcodes a welded spool. In an $R = 8\text{ m}$ garage turn off-throttle (`v = 8 m/s`), geometric speed difference forces `+10.0% / -8.4%` opposite longitudinal slips (`±3,150 N`), generating a **`-4,609 Nm` yaw-resisting moment** — eating **57%** of peak front turning torque (`8,118 Nm`) and saturating the rear friction circle before cornering even begins. |
| **D4** | **OBB–OBB contact point bug** | `collision.cpp:34-52, 92-98` | When a car's long side (`4.285 m`) grazes a `0.90 m` pillar nearly axis-aligned (`best_index < 2`), `support_average(car_pts, normal, true)` averages both corners of the car's side, placing `c.point` at the **car's longitudinal center (`r × n = 0`) — up to `1.35 m` outside the pillar**, producing **zero yaw deflection torque** on rear-fender or front-bumper clips. |
| **D5** | **13B-REW power curve, boost & inertia** | `vehicle.hpp:29-30, 45`, `vehicle.cpp:200-214` | Current curve outputs **358.8 PS (263.9 kW) @ 7,000–8,000 rpm** and **380 Nm @ 6,000 rpm** (+28% power / +21% torque over factory Series 8 `280 PS / 314 Nm`), with huge off-boost torque (`185–235 Nm` @ 1,000–2,000 rpm), **zero turbo spool lag**, **zero 4,500 rpm sequential transition valley**, no clutch-kick mechanic, and a fixed gear-independent `rear_axle_inertia = 3.2 kg·m²` (understating 1st-gear reflected engine inertia `~35.9 kg·m²` by ~11×). Audio boost (`audio.cpp:119`) is faked independently of physics. |
| **D6** | **Steering lock ceiling, assist snap & double slew** | `vehicle.hpp:46-49`, `vehicle.cpp:217-224`, `simulation.cpp:54-58` | (a) `max_steer = 0.64 rad (36.7°)` clips countersteer recovery above `β ≈ -35°` and forces pro-spin front slip past `-45°`. (b) `if (v_local.x > 2.0)` creates an **instant `36.7°` target drop** at `β ≈ 78°–82°` (`v = 10–15 m/s`). (c) `shape_input` (`5/9 s⁻¹`) and `steer_rate` (`3.4 rad/s`) stack two serial slew limiters even on analog gamepads. (d) Zero physical self-aligning torque (SAT / caster trail). |
| **D7** | **Low-speed `v_low = 2.5 m/s` distortion & missing relaxation/E-factor** | `tire.hpp:9-14`, `tire.cpp:10-25` | `denom = sqrt(vx² + 2.5²)` attenuates slip and cornering stiffness by **15.2%** at `4 m/s`, **7.7%** at `6 m/s`, and **22.1%–36.0%** during `75°–80°` drifts (`v = 12 m/s`). `magic_formula` fixes Pacejka curvature $E = 0$ (coupling initial slope tightly to sliding asymptote) and lacks physical relaxation length, load sensitivity, and anisotropic $\mu_x/\mu_y$. |
| **D8** | **First-order load lag & brake bias** | `vehicle.hpp:42, 50-51`, `vehicle.cpp:314-316` | Pure first-order `load_lag = 0.06 s` has **0% overshoot**, muting Scandinavian flick / pendulum rebound (`+15–25%` real damped 2nd-order roll overshoot). Fixed `61.5% F / 38.5% R` brake bias is rear-biased above `0.608 g` (ideal FD3S at `0.9–1.0 g` is `67–69% F`). |
| **D9** | **Garage surface grip & drift scoring bugs** | `tire.hpp:9, 53`, `vehicle.hpp:59`, `simulation.cpp:14-44` | (a) `mu = 1.05/1.00` models dry outdoor asphalt rather than Tokyo B2F epoxy-sealed concrete (`~0.78–0.88`), and `tire.hpp:53`'s `grip_scale` parameter is never called by `vehicle.cpp`. (b) In `simulation.cpp:25`, `vl.x > 4.0` makes `beta_deg < 100.0` dead code and kills scoring past `60°` (`8 m/s`) / `70.5°` (`12 m/s`) (verified: an `82°` entry at `12 m/s` reports `drifting = 0`). (c) `simulation.cpp:32` resets `drift_time = 0.0` the instant `drifting` turns false, **wiping `multiplier` back to `1.0x` on every S-turn/manji transition** even though `idle_time <= 1.2 s` keeps `combo` alive (verified: `1.5× -> 1.0×` across a `0.3 s` transition). |
| **D10** | **Manual-mode auto-reverse override** | `vehicle.cpp:175-179` | Arcade auto-reverse (`if (s.gear > 0 && brake > 0.1 ...) s.gear = -1`) runs even when `s.manual == true`. Empirical baseline check: braking to a stop in manual mode shifts silently into `gear = -1` and launches backwards at `-6.82 m/s` while holding brake. |
| **D11** | **98.2 Hz bang-bang rev-limiter chatter** | `vehicle.cpp:208` | Hard single-tick torque cut (`s.engine_rpm < e.limiter_rpm`) with no hysteresis/cut-window oscillates `393` times over `2 s` (`98.2 Hz`, RPM swinging `8,047–8,650`) in manual 1st gear instead of a realistic `~16–20 Hz` rotary ignition/fuel cut. |
| **D12** | **Deep-drift smoke/screech dropout & partial interpolation** | `main.cpp:68-72`, `vehicle.cpp:330-346` | `analyse_slide` gates smoke/skids/screech on `(utilization - 0.80) / 0.15`, which **collapses to `0.22`** in a deep slide (`β = -95°`, `κ = 5.74`) because `utilization` drops toward `sliding_ratio = 0.827` past peak slip. Also `interpolate()` interpolates `vel`/`yaw` while copying `wheel_omega` and slip fields uninterpolated from `b`. |

---

## 2. Mazda RX-7 (FD3S Series 8) 13B-REW Powertrain & Drivetrain

### 2.1 Verified Factory Specifications vs. Current Code

| Parameter | Late JDM Series 8 (1999–2002 Type RS / Spirit R) | Current `rx7drift` (`file:line`) | Primary Source |
|---|---|---|---|
| Engine | **13B-REW** 654 cc × 2 twin-rotor Wankel, Hitachi sequential twin-turbo | 10-point static torque table (`vehicle.hpp:29-30`) | [Mazda 1998/12/15 Press Release (EN)](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html) / [(JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html); Tashima et al., [SAE 941030](https://doi.org/10.4271/941030) |
| Peak power (stock) | **280 PS (206 kW) @ 6,500 rpm** *(Series 6/7: 255–265 PS)* | **358.8 PS (263.9 kW) @ 7,000–8,000 rpm** (+28%) | [Mazda 1998/12/15 Release](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html); [Mazda 2002/03/25 Spirit R Release](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html) |
| Peak torque (stock) | **314 N·m (32.0 kg·m) @ 5,000 rpm** *(computed @ 6,500 rpm: `302.6 N·m`)* | **380 N·m @ 6,000 rpm** (+21%); `185 N·m` @ 1,000 rpm | [Mazda 1998/12/15 Release (JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html) |
| Sequential turbo pattern | **10–8–10 psi (~0.69–0.55–0.69 bar)** WOT: primary spools ~1,800–4,500 rpm; pre-control & charge-control valves bring secondary online at **~4,500 rpm** (brief ~15–20% boost dip); both parallel 4,500–8,000 rpm | Instantaneous torque; **no boost state, no spool lag, no 4,500 rpm transition** (`vehicle.cpp:209`) | Tashima, Okimoto, Fujimoto & Nakao, *"Sequential Twin Turbocharged Rotary Engine of the Latest RX-7"*, [SAE 941030 (1994)](https://doi.org/10.4271/941030); Mazda FD3S Training / Workshop Manual |
| Redline / fuel cut | **8,000 rpm** redline, **~8,400–8,500 rpm** fuel cut, **~750–900 rpm** idle | `idle = 950`, `redline = 8000`, `limiter = 8400` (`vehicle.hpp:16-19`) — **accurate** | Mazda FD3S Workshop Manual |
| 5-speed gearbox ratios | **3.483 / 2.015 / 1.391 / 1.000 / 0.762** (late Series 8 RS/Spirit R; early Series 6/USDM used **0.719** 5th), Reverse **3.288** | `3.483, 2.015, 1.391, 1.000, 0.762`, Rev `3.288` (`vehicle.hpp:25-26`) — **exact match** | [Mazda 1998/12/15 Release (JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html); FD3S Workshop Manual |
| Final drive | **4.300** (JDM Type RS / RZ / Spirit R MT); **4.100** (Type R / RB / USDM MT); **3.909** (AT) | `final_drive = 4.300` (`vehicle.hpp:27`) — **exact RS/Spirit R match** | [Mazda 1998/12/15 Release (JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html) |
| OEM flywheel & rotating inertia | Stock cast-iron flywheel **~7.7–9.1 kg (17–20 lb)** rim-biased (`I_e ≈ 0.14–0.18 kg·m²` total assembly); lightweight drift chromoly `~4.5–5.5 kg` (`I_e ≈ 0.08–0.11 kg·m²`) | No separate engine inertia; fixed `rear_axle_inertia = 3.2 kg·m²` across all gears (`vehicle.hpp:45`) | FD3S OEM flywheel measurements; rotary engine dynamics |

### 2.2 Sequential Twin-Turbo Torque & Boost Lag Dynamics

A defining sensory and driving signature of the FD3S 13B-REW (Tashima et al., [SAE 941030](https://doi.org/10.4271/941030)) is its **two-stage sequential boost delivery**:
1. **Off-boost (atmospheric) base torque** $T_{\text{NA}}(\omega_e)$: Because a 13B displaces only `1,308 cc` (equivalent 4-stroke swept intake `2,616 cc`), unboosted low-RPM torque is modest (~`95–155 N·m` across 1,000–7,000 rpm).
2. **Primary turbo spool (1,800–4,500 rpm):** All exhaust flow drives the primary turbine while the secondary compressor is isolated by the Charge Control Valve (CCV) and pre-spooled via the Pre-Control Valve. Boost builds briskly ($\tau_{\text{spool,1}} \approx 0.18\text{–}0.25\text{ s}$) by ~3,000 rpm.
3. **Sequential transition valley (~4,300–4,700 rpm):** Opening the CCV and Turbo Control Valve briefly shares exhaust enthalpy across both turbines, causing the classic **10–8–10 psi** dip (~10–15% transient boost dip over ~300–400 rpm), followed by a crisp surge as both turbos come online cleanly to 8,000 rpm.

**Recommended C++26 state-space formulation (2 extra scalars in `CarState`: `boost_primary`, `boost_secondary`, or unified `boost` + `secondary_blend`):**
Let $T_{\text{WOT}}(\text{rpm})$ be the steady-state full-boost curve and $T_{\text{NA}}(\text{rpm})$ the off-boost curve. Model normalized boost pressure $b \in [0, 1]$ with an exact exponential update (unconditionally stable at 240 Hz):
$$b_{\text{target}}(\text{rpm}, u_{\text{thr}}) = u_{\text{thr}} \cdot \eta_{\text{seq}}(\text{rpm}), \qquad \tau_b = \begin{cases} \tau_{\text{spool}}(\text{rpm}) & b_{\text{target}} > b \\ \tau_{\text{bov}} \approx 0.08\text{ s} & b_{\text{target}} \le b \end{cases}$$
$$b_{k+1} = b_{\text{target}} + (b_k - b_{\text{target}}) e^{-\Delta t / \tau_b}$$
where $\eta_{\text{seq}}(\text{rpm})$ rises smoothly from `0` at 1,500 rpm to `~0.92` at 3,500–4,100 rpm, dips to `~0.80` around 4,500 rpm (`±250 rpm` Gaussian notch), and reaches `1.00` from 5,000–7,500 rpm; $\tau_{\text{spool}}$ is short (`~0.20 s`) above 4,500 rpm and slower (`~0.40 s`) below 2,800 rpm. Effective crank torque is:
$$T_{\text{eng}} = u_{\text{thr}} \left[ T_{\text{NA}}(\text{rpm}) + b \cdot \left(T_{\text{WOT}}(\text{rpm}) - T_{\text{NA}}(\text{rpm})\right) \right] - T_{\text{brake,eng}}(\text{rpm}, 1 - u_{\text{thr}})$$
- **Stock Series 8 WOT curve calibration** (computed to hit official `314 N·m @ 5,000` and `280.0 PS / 206.0 kW @ 6,500`):
  - `rpm`: `{1000, 2000, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500}`
  - `WOT Nm`: `{120, 175, 255, 285, 298, 284, 314, 312, 308, 302.6, 280, 255, 228, 195}`
  - *(Note: On realistic B2F epoxy concrete with $\mu \approx 0.85$ instead of `1.00`, stock `280 PS / 314 N·m` easily breaks the rear tires loose in 1st and 2nd gear — at `4.300` final drive, 2nd gear produces `2,329 N·m` at the axle = `7,278 N` at the contact patches against `0.85 × 6,376 = 5,420 N` total rear static grip! An optional "Street-Tuned / Stage 1 ~330 PS" preset can remain selectable without distorting the stock baseline.)*
- **Direct audio synergy:** Exposing `CarState::boost` lets `game/audio.cpp` drive its existing turbo whine and blow-off valve (`bov_env_` at `audio.hpp:66-67`) directly from physical boost drop (`prev_boost - boost`) instead of its decoupled 0.6 s fake filter (`audio.cpp:119`).

### 2.3 Rotary Inertia, Reflected Driveline Inertia & Clutch-Kick Mechanics

1. **Reflected inertia scales with $N^2$:** For an engine + flywheel inertia $I_e \approx 0.14\text{ kg}\cdot\text{m}^2$ (stock FD3S) or `0.10 kg·m²` (lightweight drift flywheel) and total gear ratio $N = g_i \cdot g_{\text{final}}$, the kinetic-energy-equivalent inertia reflected to the rear axle when the clutch is locked is $I_{\text{axle,eff}} = I_{w,\text{RL}} + I_{w,\text{RR}} + I_e N^2$. Computed for `I_e = 0.15 kg·m²` (`I_w = 1.1` per wheel):
   - **1st gear (`N = 14.977`):** $I_{\text{eff}} = 2.2 + 33.65 = \mathbf{35.85\text{ kg}\cdot\text{m}^2}$ (11.2× current fixed `3.2 kg·m²`).
   - **2nd gear (`N = 8.665`):** $I_{\text{eff}} = 2.2 + 11.26 = \mathbf{13.46\text{ kg}\cdot\text{m}^2}$ (4.2× current).
   - **3rd gear (`N = 5.981`):** $I_{\text{eff}} = 2.2 + 5.37 = \mathbf{7.57\text{ kg}\cdot\text{m}^2}$.
   - **4th gear (`N = 4.300`):** $I_{\text{eff}} = 2.2 + 2.77 = \mathbf{4.97\text{ kg}\cdot\text{m}^2}$.
   - **5th gear (`N = 3.277`):** $I_{\text{eff}} = 2.2 + 1.61 = \mathbf{3.81\text{ kg}\cdot\text{m}^2}$.
2. **Decoupled engine $\omega_e$ + friction clutch model (enables real clutch kicks & handbrake declutch):**
   Replace `s.clutch_rpm` (`vehicle.cpp:201-203`) with dynamic engine angular velocity $\omega_e$ (`engine_rpm = omega_e * 60 / 2pi`) coupled to the gearbox input shaft $\omega_{\text{in}} = \frac{1}{2}(\omega_{RL} + \omega_{RR}) \cdot N$ via a capacity-limited friction clutch (`T_clutch_max ≈ 460–520 N·m`, ~1.5× peak torque):
   $$T_{\text{clutch}} = \operatorname{clamp}\!\left(c_{\text{cl}} (\omega_e - \omega_{\text{in}}),\; -e_{\text{cl}} T_{\text{cl,max}},\; +e_{\text{cl}} T_{\text{cl,max}}\right)$$
   where engagement $e_{\text{cl}} \in [0, 1]$ drops to `0` automatically when: (a) `shift_timer > 0`, (b) **`handbrake > 0.15`** (eliminating Defect D2!), (c) driver presses a dedicated **clutch-kick button** (e.g., `Left Shift` / gamepad `X` or `LB`), or (d) auto-launch slip below `idle_rpm + 300` at standstill.
   - **Why clutch kicks work physically:** Disengaging the clutch for `0.15–0.25 s` while on throttle lets the low-inertia 13B-REW rocket from `4,000` to `7,500 rpm` ($\Delta\omega_e \approx +366\text{ rad/s}$). Re-engaging (`e_cl -> 1`) dumps both crank torque AND stored flywheel angular momentum $I_e \Delta\omega_e / \Delta t_{\text{engage}}$ into the rear axle (`T_clutch` saturates at `~500 N·m` -> `~3,725 N·m` in 2nd gear, breaking rear traction instantaneously!).
   - Integrate $(\omega_e, \omega_{RL}, \omega_{RR})$ semi-implicitly so `c_cl` never rings at 240 Hz.
3. **Rotary engine braking:** Wankel rotaries lack poppet valves and have small geometric displacement (`1.3 L`), yielding noticeably lighter closed-throttle pumping drag than comparable V6/I6 engines (~`22–30 N·m` at redline vs. current `45 N·m`, which produces `0.142 g` off-throttle deceleration in 1st gear). Lowering `engine_brake_nm` to `~28 N·m` (with a modest viscous+friction curve) matches authentic FD3S coast-down feel while preserving lift-off weight transfer.

---

## 3. Tire Model: Load Sensitivity, Magic Formula Curvature, Relaxation Length & SAT

### 3.1 Mathematical Proof: Why `front_roll_share` Currently Has Zero Effect

In `vehicle.cpp:94-100`, lateral load transfer distributes roll moment $M_{\text{roll}} = m a_y h$ across front and rear axles by $s_f = \text{front\_roll\_share} = 0.56$:
$$\Delta F_f = s_f \frac{m a_y h}{t_f}, \qquad \Delta F_r = (1 - s_f) \frac{m a_y h}{t_r}$$
With static 50:50 distribution ($F_{z0} = \frac{1}{4} m g = 3,188.25\text{ N}$ per wheel), inner-front wheel lift ($F_{z,FL} = 0$) occurs only at:
$$\frac{a_y}{g} = \frac{t_f}{4 s_f h} = \frac{1.460}{4 \times 0.56 \times 0.46} = \mathbf{1.417\,g}$$
Because peak tire friction is $\mu_f = 1.05, \mu_r = 1.00$, pure cornering can never reach $1.417\,g$, so `load[FL] + load[FR]` remains identically equal to $F_{z,\text{front}} = 2 F_{z0}$.

Now inspect `tire.cpp:35, 51-52`:
$$F_{y,w} = -\mu F_{z,w} \cdot \frac{s_{y,w}}{s_w} \operatorname{MF}(s_w)$$
Because $\mu$, $\kappa_{\text{peak}}$, and $\tan\alpha_{\text{peak}}$ are all independent of $F_z$, and FL/FR have nearly identical slip angles ($s_{FL} \approx s_{FR} = s$), the total front axle lateral force is:
$$F_{y,\text{front}} = F_{y,FL} + F_{y,FR} \approx -\mu_f \left[(F_{z0} - \Delta F_f) + (F_{z0} + \Delta F_f)\right] \frac{s_y}{s} \operatorname{MF}(s) = -2\mu_f F_{z0} \frac{s_y}{s}\operatorname{MF}(s)$$
The load transfer $\Delta F_f$ **cancels out identically** on any equal-slip axle. Note an important empirical nuance verified in closed-loop baseline probes (`v = 15 m/s`, `steer = 0.22`): changing `front_roll_share` (`0.30` vs `0.56` vs `0.80`) still shifts balance in the unmodified codebase *only* as an indirect artifact of the welded spool (D3) creating opposite-sign longitudinal slips on `RL` and `RR` (`s_RL != s_RR`), plus `±yaw_rate * t/2` speed asymmetry — meaning that once the spool is replaced by a real differential, `front_roll_share` would become completely inert without tire load sensitivity.

### 3.2 Pacejka Tire Load Sensitivity & The Quadratic Grip-Loss Theorem

In real pneumatic tires (Pacejka, *Tire and Vehicle Dynamics*, 3rd ed., Ch. 4; Milliken & Milliken, *Race Car Vehicle Dynamics*, Ch. 2; Beckman, *Physics of Racing*), peak friction coefficient decreases with vertical load due to viscoelastic rubber contact mechanics:
$$\mu(F_z) = \mu_0 \left(1 + p_{D2} \, df_z\right), \qquad df_z = \frac{F_z - F_{z0}}{F_{z0}}, \qquad p_{D2} \in [-0.20,\; -0.08]$$
(with $\mu(F_z)$ clamped to a floor like `0.55 * mu0` at extreme overloads to prevent negative friction). Let $\lambda = -p_{D2} > 0$. Evaluating total axle peak force when lateral load transfer shifts $\Delta F$ from inner to outer tire:
$$F_{\max,\text{axle}}(\Delta F) = \mu(F_{z0} + \Delta F)(F_{z0} + \Delta F) + \mu(F_{z0} - \Delta F)(F_{z0} - \Delta F) = 2 \mu_0 F_{z0} \left[1 - \lambda \left(\frac{\Delta F}{F_{z0}}\right)^2\right]$$
**Total axle grip degrades quadratically with lateral load transfer.** Therefore, putting a larger share of roll stiffness on the front axle ($s_f > 0.50$) makes $\Delta F_f > \Delta F_r$, costing the front axle *more* total lateral capacity than the rear — producing genuine, tunable chassis balance!

Verified numerically for the FD3S at $a_y = 0.85\,g$, $\lambda = 0.15$ ($p_{D2} = -0.15$), $\mu_{0,f} = 1.05$, $\mu_{0,r} = 1.00$:

| `front_roll_share` ($s_f$) | Front $\Delta F_f$ | Front Axle Grip Loss | Rear $\Delta F_r$ | Rear Axle Grip Loss | Effective $F_{\max,f} / F_{\max,r}$ |
|---|---|---|---|---|---|
| `0.44` (stiffer rear ARB) | `1,503 N` | `-3.33%` | `1,913 N` | `-5.40%` | **`1.073`** (loose / oversteer) |
| `0.50` (even roll split) | `1,708 N` | `-4.30%` | `1,708 N` | `-4.30%` | `1.050` (baseline) |
| `0.56` (FD3S-like front roll bias) | `1,913 N` | `-5.40%` | `1,503 N` | `-3.33%` | **`1.028`** (balanced) |
| `0.65` (heavy front ARB) | `2,220 N` | `-7.27%` | `1,195 N` | `-2.11%` | **`0.995`** (understeer) |
| *Current `rx7drift` ($\lambda = 0$, any $s_f$)* | *any* | *`0.00%`* | *any* | *`0.00%`* | *always `1.050`* |

*Cornering stiffness load sensitivity:* Real tires also exhibit sub-linear cornering stiffness $C_\alpha(F_z)$ (Milliken *RCVD* Ch. 2; normalized $C_\alpha / F_z$ typically `0.20–0.30 /deg` lightly loaded, falling to `0.10–0.15 /deg` heavily loaded — i.e., `6–17 rad⁻¹`). Modeling $\tan\alpha_{\text{peak}}(F_z) = \tan\alpha_{\text{peak},0} \cdot (1 + c_{\text{load}} \, df_z)$ with $c_{\text{load}} \approx 0.15$ naturally reproduces both sub-linear $C_\alpha(F_z)$ and broader peak slip angle under heavy outside-tire load!

### 3.3 Full Pacejka Curvature Factor $E$ & Anisotropic Combined Slip

1. **Why $E = 0$ is overly restrictive (`tire.cpp:10-12`):**
   Currently `magic_formula(s) = sin(C * atan(B * s))` fixes $E = 0$ and sets $B = \tan(\pi / (2C))$. This couples three distinct physical tire behaviors into one scalar `shape_c`:
   - Post-peak sliding asymptote $\sin(C \pi / 2)$ (`0.853` for `C = 1.35`, `0.827` for `C = 1.38`),
   - Initial slope $B \cdot C$ (`3.13` front -> `C_alpha = 69.8 kN/rad`, i.e., `21.9 rad⁻¹ = 0.38 /deg` — slightly stiffer than typical street radials `0.15–0.30 /deg`),
   - Sharpness of the breakaway knee around $s = 1$.
   Adding Pacejka's curvature factor $E \le 1$ (typically $E \in [-1.0, -0.3]$ for progressive street/drift tires):
   $$\operatorname{MF}(s) = \sin\!\Big(C \arctan\!\big(B s - E (B s - \arctan(B s))\big)\Big)$$
   decouples initial slope ($B \cdot C$), breakaway progressiveness, and sliding grip ($\sin(C\pi/2)$). Computed values solving $B - E(B - \arctan B) = \tan(\pi / 2C)$ so peak stays at exactly $s = 1$:
   - `C = 1.35, E =  0.00` (current): $B = 2.318$, initial slope $BC = 3.13$, asymptote `0.853`, $\text{MF}(4) = 0.919$.
   - `C = 1.45, E = -0.80` (progressive drift tire): $B = 1.482$, initial slope $BC = 2.15$ ($C_\alpha/F_z \approx 14.3\text{ rad}^{-1} = 0.25/\text{deg}$ — dead-center of Milliken/Pacejka sport radial data!), asymptote `0.760`, $\text{MF}(2) = 0.929$, $\text{MF}(4) = 0.850$.
   The flatter pre-peak knee and clearer `~20–24%` peak-to-slide drop make breakaway both **telegraphed** (feel the tire load up) and **distinct** (real oversteer transition when broken loose).
2. **Staggered 235/45ZR17 (front) vs. 255/40ZR17 (rear) & anisotropic $\mu_x$ vs. $\mu_y$:**
   `meshgen.cpp` and `test_meshgen.cpp:85-89` already model the authentic Series 8 Type RS / Spirit R staggered tires (`235/45ZR17` front, `255/40ZR17` rear). Physically:
   - Peak longitudinal friction $\mu_x$ is typically `~5–10%` higher than peak lateral friction $\mu_y$ (Pacejka *TVD* Ch. 4: friction ellipse, not circle).
   - Keeping the clean normalized combined-slip formulation (`sx = kappa / kappa_peak`, `sy = tan_alpha / tan_alpha_peak`, `s = hypot(sx, sy)`) with **separate** `mu_x(Fz)` and `mu_y(Fz)` gives an exact friction ellipse $(F_x / F_{x,\max})^2 + (F_y / F_{y,\max})^2 \le 1$ at ~2 extra FLOPs (far simpler and easier to calibrate than full MF-Tyre cosine weighting functions $G_{x\alpha}, G_{y\kappa}$ while preserving exact monotonicity and zero overshoot).
   - For authentic FD3S staggered balance: give the wider `255/40` rear slightly higher `tan_alpha_peak` stiffness / lateral baseline or slightly more progressive post-peak drop (`C_rear = 1.48`, `E_rear = -0.6`) while letting chassis roll bias + power delivery (rather than artificially nerfing rear `mu` below front `mu`) govern drift balance! (In street-drift builds, running slightly harder/higher-pressure rear compound `mu_rear ≈ 0.96 * mu_front` is also realistic — just keep it subtle rather than masking missing load sensitivity.)

### 3.4 Replacing `v_low = 2.5 m/s` Distortion with Physical Relaxation Length (Bernard & Clover SAE 950311)

**Current defect (`tire.cpp:22-24`):** `denom = sqrt(vx² + 2.5²)` avoids division-by-zero by adding a huge `2.5 m/s` floor directly into slip at ALL speeds:
- At `vx = 4.0 m/s` (`14.4 km/h`, tight garage hairpin): **15.2% stiffness & slip attenuation**.
- At `vx = 6.0 m/s` (`21.6 km/h`): **7.7% attenuation**.
- During a **`12 m/s` drift at `β = 75°`** (`vx = 3.11 m/s`): **22.1% slip attenuation**; at `β = 80°` (`vx = 2.08 m/s`): **36.0% attenuation**!

**Primary-source physical replacement:** Bernard & Clover (*"Tire Modeling for Low-Speed and High-Speed Calculations"*, [SAE 950311, 1995](https://www.sae.org/publications/technical-papers/content/950311/)) and Pacejka (*Tire and Vehicle Dynamics*, Ch. 7) model transient tire carcass deflection $u_x, u_y$ (meters) with **relaxation lengths** $\sigma_x, \sigma_y$ (for 17" 40/45-series low-profile radial tires: $\sigma_y \approx 0.22\text{–}0.30\text{ m}$, $\sigma_x \approx 0.12\text{–}0.18\text{ m}$):
$$\frac{du_y}{dt} + \frac{|v_x|}{\sigma_y} u_y = -v_y, \qquad \frac{du_x}{dt} + \frac{|v_x|}{\sigma_x} u_x = \omega r - v_x$$
Effective dynamic slips are simply $\tan\alpha' = -u_y / \sigma_y$ and $\kappa' = u_x / \sigma_x$ (clamped to physical sliding saturation bounds $|u_y| \le \sigma_y \cdot \tan\alpha_{\text{sat}}$ so pure sideways sliding at $v_x = 0$ stays bounded).
- **Zero speed distortion:** At any steady speed $|v_x| > 0$, $\dot{u} = 0 \implies \tan\alpha' = v_y / |v_x|$ and $\kappa' = (\omega r - v_x) / |v_x|$ **identically**, with zero `v_low` bias!
- **Authentic transient feel:** At `10 m/s`, $\tau_y = \sigma_y / |v_x| = 25\text{ ms}$ — giving crisp, physical turn-in build-up instead of instantaneous algebraic force jumps.
- **Standstill stability at 240 Hz:**
  - Integrate $u_y$ with the **exact exponential solution** for constant $(v_x, v_y)$ over $\Delta t$: unconditionally stable for all $|v_x| \ge 0$ (even at `300 m/s`).
  - Near standstill ($|v_x| < 1.5\text{ m/s}$), $u_y$ acts as a rubber carcass spring ($k_{ty} = C_\alpha / \sigma_y \approx 260\text{ kN/m}$, body natural frequency $\omega_n = \sqrt{4 k_{ty} / m} = 28.3\text{ rad/s}$, $\omega_n \Delta t = 0.118 \ll 2$). Adding Pacejka's standard low-speed carcass damping term $F_{y,\text{damp}} = -c_{\text{low}}(|v_x|) \, v_y$ (fading smoothly to `0` above `|vx| = 2.0 m/s`, with $c_{\text{low}}(0) \approx 2 \zeta \sqrt{k_{ty} m/4}$, $\zeta \approx 0.8$) damps creeping motion to exact rest without springs ringing (`test_tire.cpp:139-162`).
  - For longitudinal $u_x$, because wheel spring frequency $\omega_{n,\text{wheel}} = \sqrt{k_{tx} r^2 / I_w} \approx 230\text{ rad/s}$ ($\omega_n \Delta t = 0.96$ for explicit Euler), keep the **implicit coupling** with `solve_wheel_speed` (backward-Euler on $(u_x, \omega)$ is unconditionally stable at 240 Hz).

### 3.5 Self-Aligning Torque (SAT / $M_z$), Pneumatic Trail & Mechanical Caster Trail

In real rear-wheel-drive drifting, the steering wheel whips into countersteer automatically because of **total steering trail** acting on front lateral force $F_y$ (Pacejka *TVD* Ch. 4; Milliken *RCVD* Ch. 2 & 16):
$$M_{\text{steer}} = -\left(t_p(\alpha) + t_m\right) F_y \cos\nu + M_{zr}$$
1. **Pneumatic trail $t_p(\alpha)$:** At zero slip angle, the resultant lateral force acts behind the contact-patch center by $t_{p0} \approx 0.030\text{–}0.045\text{ m}$ (roughly $\frac{1}{6}$ of contact-patch length). As $\alpha$ grows toward peak grip, sliding starts at the rear of the contact patch, shifting the force center forward — so $t_p(\alpha)$ **collapses to zero before/near peak slip angle** and turns slightly negative past peak:
   $$t_p(\alpha) = t_{p0} \cos\!\left(C_t \arctan(B_t |\alpha|)\right), \qquad C_t \approx 2.2\text{–}2.5, \quad B_t \approx \frac{1.1}{\tan\alpha_{\text{peak}}}$$
   (giving peak $M_z$ around `4°–5°`, zero crossing around `10°–12°`, slight negative recovery beyond).
2. **Mechanical caster trail $t_m$ (the hero of drifting):** Per the Mazda FD3S Factory Workshop Manual, factory front caster is **`+6°40'` (`6.67°`, `0.1164 rad`)**. With `wheel_radius = 0.32 m`, geometric caster trail is:
   $$t_m = r \tan(6.667^\circ) - e_{\text{offset}} \approx \mathbf{37.4\text{ mm}} \text{ (net ~28–35 mm with spindle offset)}$$
   Unlike $t_p(\alpha)$, $t_m$ **never collapses at large slip angles**. Even when front tires slide at `20°–40°` drift angles and $t_p \le 0$, $t_m \cdot F_y$ continues generating strong, consistent self-aligning torque pulling the front wheels directly toward the velocity vector!
   *(Also feed front $M_{z,\text{tire}} = -t_p(\alpha) F_y$ back into chassis `yaw_moment` for physical small-angle turn-in feel, and use the combined $(t_p + t_m) F_y$ to drive physical steering-column self-alignment in §6.3!)*

---

## 4. Differential Dynamics: Open vs. OEM Torsen T-1 vs. 1.5-Way / 2-Way Clutch LSD vs. Spool

### 4.1 Audit of Current Hardcoded Spool (`vehicle.cpp:278-279`)

Setting `wheel_omega[RL] = wheel_omega[RR]` models a welded spool. In a tight Tokyo B2F garage (aisle turnarounds `R ≈ 8–10 m`, pillar donuts `R ≈ 6 m`, track `t = 1.460 m`), even at `throttle = 0` (geometric slips `(v - v_wheel)/v_wheel` shown; with current `v_low = 2.5 m/s` at `v = 8 m/s`, `R = 8 m` slips are `+9.50% / -8.04%`):

| Turn Radius $R$ | Kinematic Rear Slip ($\kappa_{\text{in}} / \kappa_{\text{out}}$) | Longitudinal Force ($v = 8\text{ m/s}$, $\mu = 1.0$) | Parasitic Yaw Moment $M_{z,\text{spool}}$ | Share of Max Front Yaw Authority (`8,118 N·m`) |
|---|---|---|---|---|
| `6.0 m` (pillar donut) | `+13.85%` / `-10.85%` | `+3,177 N` / `-3,187 N` | **`-4,646 N·m`** | **57.2%** |
| `8.0 m` (aisle U-turn) | `+10.04%` / `-8.36%` | `+3,178 N` / `-3,136 N` | **`-4,609 N·m`** | **56.8%** |
| `10.0 m` (sweeping bay) | `+7.87%` / `-6.80%` | `+3,106 N` / `-3,031 N` | **`-4,480 N·m`** | **55.2%** |
| `14.0 m` (wide entry) | `+5.50%` / `-4.96%` | `+2,846 N` / `-2,746 N` | **`-4,082 N·m`** | **50.3%** |

*Consequence:* A welded spool produces brutal low-speed turn-in understeer ("push") off-throttle and wastes the rear tires' friction budget fighting each other longitudinally, then snaps abruptly into oversteer once front-end turn-in overcomes it.

### 4.2 Primary-Source Torque Equations Across Differential Architectures

Let $T_{\text{in}}$ be ring-gear input torque ($T_L + T_R = T_{\text{in}}$) and $\Delta\omega = \omega_L - \omega_R$. The internal locking torque $T_{\text{lock}}$ transfers torque from the faster wheel to the slower wheel so that $T_L = \frac{1}{2}T_{\text{in}} - T_{\text{lock}}$ and $T_R = \frac{1}{2}T_{\text{in}} + T_{\text{lock}}$ (with $|T_L - T_R| = 2|T_{\text{lock}}|$):

1. **Open Differential:** $T_{\text{lock}} = 0 \implies T_L = T_R = \frac{1}{2}T_{\text{in}}$. Spinning the unloaded inner wheel limits total drive torque to $2 T_{\text{inner}}$ — unable to sustain predictable drifts.
2. **OEM FD3S Torsen Type-1 (Helical Gear Torque-Sensing, Chocholek IMechE C368/88; Torsen Technical Docs):**
   The factory manual FD3S ships with a **Torsen T-1** with nominal Torque Bias Ratio $\text{TBR} \in [2.5,\; 4.0]$ (typically ~`3.0:1`). Internal worm-gear pocket friction obeys:
   $$|T_{\text{high}}| \le \text{TBR} \cdot |T_{\text{low}}| \iff |T_{\text{lock}}| \le \frac{\text{TBR} - 1}{2(\text{TBR} + 1)} |T_{\text{in}}| \quad (\text{for } T_{\text{TBR}=3}:\; |T_{\text{lock}}| \le 0.25\,|T_{\text{in}}|)$$
   - **Drift behavior:** Super smooth on corner entry (zero preload -> behaves open off-throttle, crisp turn-in!), great for grip track driving, **but** unpredictable in aggressive drifting because (a) off-throttle transitions immediately unlock, and (b) if an inner rear wheel drops load sharply, $T_{\text{high}} \le \text{TBR} \cdot T_{\text{low}}$ collapses.
3. **Salisbury Clutch-Pack Drift LSD — 1.5-Way & 2-Way (Milliken & Milliken *RCVD*; OptimumG LSD Model):**
   Pressure-ring ramps convert input torque into axial clamping force on multi-plate clutch packs, summed with Belleville spring **preload** $T_{\text{pre}}$:
   $$T_{\text{lock,cap}} = T_{\text{pre}} + k_{\text{ramp}}(T_{\text{in}}) \cdot |T_{\text{in}}|, \qquad k_{\text{ramp}} = \begin{cases} k_{\text{accel}} & T_{\text{in}} \ge 0 \\ k_{\text{decel}} & T_{\text{in}} < 0 \end{cases}$$
   where $k_{\text{ramp}} = \frac{\mu_c n_{\text{faces}} r_c}{r_{\text{pin}} \tan\alpha_{\text{ramp}}}$ (shallower ramp angle $\alpha_{\text{ramp}}$ -> higher locking factor $k$):
   - **2-Way Drift LSD** (e.g., Kaaz / Cusco / OS Giken `45°/45°` symmetric, $T_{\text{pre}} \approx 60\text{–}100\text{ N·m}$, $k_{\text{accel}} = k_{\text{decel}} \approx 0.45\text{–}0.60$): Locks strongly on power AND predictably under deceleration/lift-off, stabilizing high-angle transitions and engine-braking drift entries while still differentiating cleanly around tight `R = 8 m` garage turns off-throttle (`T_lock ≈ 80 N·m` vs. spool's `4,609 N·m`!).
   - **1.5-Way Street/Track LSD** (`45°/65°`, $T_{\text{pre}} \approx 40\text{–}60\text{ N·m}$, $k_{\text{accel}} \approx 0.45$, $k_{\text{decel}} \approx 0.15\text{–}0.20$): Freer turn-in during trail-braking with strong on-throttle drift lock.

### 4.3 Unconditionally Stable 2×2 Implicit Differential Solver (240 Hz, Pure C++26)

Instead of a stiff explicit `tanh(d_omega)` clutch torque (which oscillates when locked at 240 Hz), solve the two rear wheel equations $(\omega_L, \omega_R)$ **exactly in closed form** per step using a stick-slip constraint (analogous to Erin Catto's Coulomb friction clamp):
1. First compute the **locked-diff trial speed** $\omega_{\text{lock}}$ (same 1-DOF backward-Euler formula as current `solve_wheel_speed`, with both rear contacts and total rear inertia $I_{RL} + I_{RR}$).
2. Back-solve the internal torque $T_{\text{lock,req}}$ required to keep $\omega_L = \omega_R = \omega_{\text{lock}}$:
   $$T_{\text{lock,req}} = \frac{1}{2}\Big[ (T_{\text{tire},R}(\omega_{\text{lock}}) - T_{\text{tire},L}(\omega_{\text{lock}})) + (T_{\text{brake},R} - T_{\text{brake},L}) + \frac{I_w}{\Delta t}(\omega_{R,0} - \omega_{L,0}) \Big]$$
3. Clamp $T_{\text{lock}} = \operatorname{clamp}(T_{\text{lock,req}},\; -T_{\text{lock,cap}},\; +T_{\text{lock,cap}})$.
   - If $|T_{\text{lock,req}}| \le T_{\text{lock,cap}}$: the clutch packs **stick** cleanly with $\omega_L = \omega_R = \omega_{\text{lock}}$ (zero chatter!).
   - Otherwise: the clutch packs **slip** at exact torque $\pm T_{\text{lock,cap}}$, and each rear wheel solves independently via `solve_wheel_speed` with drive torque $\frac{1}{2}T_{\text{in}} \mp T_{\text{lock}}$!

**Recommendation:** Make a **2-Way Clutch LSD** the default Tokyo garage drift diff (authentic JDM street-drift FD3S build), with **1.5-Way** and **OEM Torsen T-1** selectable as `DiffType` presets in `VehicleParams`. Cost: ~15 extra FLOPs/step, unconditionally stable, zero chatter.

---

## 5. Suspension, Weight Transfer, Roll/Pitch Dynamics & FD3S Chassis Parameters

### 5.1 FD3S Mass, Yaw Inertia ($I_{zz}$), CG Height & Aero Audit

| Parameter | Primary-Source FD3S Value | Current `vehicle.hpp` | Audit Verdict |
|---|---|---|---|
| Mass | `1,260–1,280 kg` curb (Series 8 Type R `1,260`, Spirit R `1,270`, Type RS `1,280`) + ~75 kg driver = **`1,335–1,355 kg`** ([Mazda 1998/12/15](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html); [2002/03/25 Spirit R](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html)) | `1300.0 kg` (`vehicle.hpp:34`) | Reasonable (matches lightweight Type R + light driver; `1,340–1,355 kg` is closer for RS + driver). |
| Static F/R split | **50:50** (front-midship 13B-REW behind front axle) | `cg_to_front = 1.2125` / `2.425` = **50:50** (`vehicle.hpp:36-37`) | Exact. |
| CG height $h$ | ~`0.45–0.48 m` (low-slung coupe; NHTSA sports-car class, Heydinger et al. [SAE 1999-01-1336](https://doi.org/10.4271/1999-01-1336)) | `0.46 m` (`vehicle.hpp:38`) | Accurate. |
| Yaw inertia $I_{zz}$ | Dynamic Index $\text{DI} = k_z^2 / (ab) = I_{zz} / (m a b)$ (Gillespie *FVD* Ch. 6; Milliken *RCVD* Ch. 16). For compact front-midship sports cars, $\text{DI} \approx 0.78\text{–}0.86$ (`m a b = 1,911 kg·m²` -> **`1,490–1,640 kg·m²`**; general passenger car range `1,300–1,600 kg·m²` for ~1,300 kg mass per NHTSA/Garrott [SAE 930897](https://www.sae.org/publications/technical-papers/content/930897/)). | `1750.0 kg·m²` ($\text{DI} = \mathbf{0.916}$, `vehicle.hpp:35`) | **~8–14% sluggish** for a front-midship rotary FD3S. Tuning $I_{zz} \approx \mathbf{1,550\text{–}1,600\text{ kg}\cdot\text{m}^2}$ ($\text{DI} \approx 0.81\text{–}0.84$) sharpens FD3S transition agility while remaining controllable. |
| Aero drag $\frac{1}{2}\rho C_d A$ | Base $C_d = 0.29$, R1/Series 8 wing+lip $C_d = 0.31$, frontal area $A \approx 1.79\text{ m}^2$ -> $\frac{1}{2}(1.225)(0.31)(1.79) = \mathbf{0.340\text{ kg/m}}$ (`0.318` base) | `drag_coeff = 0.36` (`vehicle.hpp:54`) | Slightly high (+6% vs winged RS); update to **`0.34`**. |
| Suspension stiffness | Factory R1/RS springs: **~5.0 kg/mm F (~49 N/mm), ~3.6 kg/mm R (~35 N/mm)**; front hollow ARB ~`28.6 mm`, thinner rear ARB (yielding front roll stiffness bias `~55–58%`) | `front_roll_share = 0.56` (`vehicle.hpp:41`) | Spot-on once tire load sensitivity (§3.2) activates it! |

### 5.2 Second-Order Sprung Roll & Pitch Dynamics + Roll-Center Split

Currently `vehicle.cpp:314-316` filters `accel_long` and `accel_lat` with a first-order low-pass `load_lag = 0.06 s`. Two physical phenomena are missing:
1. **Instantaneous geometric vs. sprung roll transfer (Milliken & Milliken *RCVD*, Ch. 17–18; Gillespie *FVD*, Ch. 9):**
   Total lateral load transfer is the sum of:
   - **Unsprung / geometric jacking transfer** through axle roll-center heights ($h_{\text{rc},f} \approx 0.07\text{ m}$, $h_{\text{rc},r} \approx 0.11\text{ m}$ on FD3S double-wishbone): acts **instantaneously** with tire force $F_{y,\text{axle}} \cdot h_{\text{rc}} / t$, independent of body roll angle!
   - **Sprung body-roll elastic transfer** through roll-moment arm $(h_{\text{cg}} - h_{\text{rc}}) \approx 0.37\text{ m}$: governed by the **damped second-order roll oscillator** (roll stiffness $K_\phi$, roll damping $C_\phi$, roll inertia $I_{xx} \approx 420\text{ kg}\cdot\text{m}^2$):
   $$\ddot{\phi} + 2 \zeta_\phi \omega_\phi \dot{\phi} + \omega_\phi^2 \phi = \omega_\phi^2 \, \phi_{\text{ss}}(a_{\text{lat}})$$
   with typical sports-car double-wishbone natural frequency $f_\phi = \omega_\phi / (2\pi) \approx 1.9\text{–}2.3\text{ Hz}$ ($\omega_\phi \approx 12\text{–}14\text{ rad/s}$) and damping ratio $\zeta_\phi \approx 0.42\text{–}0.50$, and analogously for pitch ($\omega_\theta \approx 11\text{–}13\text{ rad/s}$, $\zeta_\theta \approx 0.50\text{–}0.58$).
2. **Why this transforms Scandinavian flicks & lift-off oversteer:**
   A first-order filter has **0.0% overshoot**. A second-order roll oscillator at $\zeta_\phi = 0.45$ has **`+20.5%` step overshoot** (and even higher dynamic amplification during a counter-phase left-right flick at ~`1.5–2 Hz`!). When you feint right then snap left, stored roll spring energy slingshots the body past steady-state roll angle, momentarily spiking rear lateral load transfer — which, coupled with **quadratic tire load sensitivity (§3.2)**, breaks the rear tires loose cleanly **without touching the handbrake!**
   - Even better: passing the actual integrated $(\phi, \theta)$ (or equivalent effective accelerations) to `main.cpp:446-449` makes the FD3S body visually load up, rebound, and settle with authentic suspension weight!

---

## 6. Steering Geometry, Ackermann / Drift Lock, SAT & Input Ergonomics

### 6.1 Steady-State Drift Lock Requirement & Wheel-Well Clearance

From nonlinear drift-equilibrium analysis (Velenis, Frazzoli & Tsiotras, *IEEE CDC 2009*; Hindiyeh & Gerdes, *ASME JDSMC 2014*), in a steady left drift ($v = 12\text{ m/s}$, $R = 10\text{ m}$, $r = 1.2\text{ rad/s}$, $a = 1.2125\text{ m}$), the front axle velocity vector points at angle $\psi_{v,f} = \operatorname{atan2}(v\sin\beta + a r,\; v\cos\beta)$. To **catch** over-rotation (generating a restorative $-8^\circ$ front tire slip angle opposing the spin), required road-wheel countersteer $\delta_{\text{catch}} = \psi_{v,f} - 8^\circ$:

| Body Drift Angle $\beta$ | Front Axle Velocity Angle $\psi_{v,f}$ | Zero-Slip Alignment $\delta_0$ | Catching Over-Rotation ($\delta_{\text{catch}}$) | Current `max_steer = 36.7°` (`0.64 rad`) |
|---|---|---|---|---|
| `-20°` | `-13.2°` | `-13.2°` | `-21.2°` | OK |
| `-30°` | `-23.6°` | `-23.6°` | `-31.6°` | OK (5.1° margin) |
| **`-40°`** | `-34.2°` | `-34.2°` | **`-42.2°`** | **CLIPPED** (cannot generate restorative slip) |
| **`-50°`** | `-45.1°` | **`-45.1°`** | **`-53.1°`** | **CLIPPED (+8.4° pro-spin front slip!)** |
| **`-60°`** | `-56.1°` | **`-56.1°`** | **`-64.1°`** | **UNRECOVERABLE SPIN** |

- **Factory FD3S vs. Drift Knuckles:** Factory FD3S curb-to-curb turning radius `5.1–5.4 m` (`15.0:1` rack, `2.9` turns) yields `~29°–34°` inner / `~23°–27°` outer road-wheel lock. Modified street-drift FD3S knuckles/rack spacers target **`45°–52°` (`0.78–0.91 rad`)**.
- **Exact visual clearance constraint (`meshgen.cpp:655-658`, `test_meshgen.cpp:155-181`):**
  For the `235 mm` front tire at `z_hub = 0.730 m`, minimum inner steered `z` is $z_{\min}(\delta) = 0.730 - 0.32\sin|\delta| - 0.1175\cos\delta$:
  - `0.64 rad (36.7°)` -> `z_min = 0.445 m` (current).
  - **`0.75 rad (43.0°)`** -> `z_min = 0.426 m` (**strictly passes** `test_meshgen.cpp:179`'s `0.410 + 0.015 = 0.425 m` check with **zero edits to `meshgen.cpp`**!).
  - **`0.84 rad (48.1°)`** -> `z_min = 0.413 m` (requires moving `meshgen.cpp:658` inner liner `0.41f -> 0.39f`, keeping OBB untouched, to catch `~50°–55°` drifts cleanly).

### 6.2 Ackermann vs. Zero/Parallel Ackermann in Drifting

Currently `vehicle.cpp:235` steers FL and FR identically (**parallel / 0% Ackermann**). Let's evaluate against primary vehicle dynamics sources (Milliken *RCVD* Ch. 19; Wisefab & competition drift kinematics):
- **100% Positive Ackermann** ($\cot\delta_{\text{out}} - \cot\delta_{\text{in}} = t / L$) minimizes tire scrub in slow grip turns, **but hurts high-angle drifting**: at `45°` outer lock, 100% Ackermann demands `~63°` inner (leading) lock, causing the leading tire to drag/scrub sideways, bind on transition, and stall drift exit speed!
- **Parallel (0%) or mild positive (`~20–30%`) Ackermann** is standard on real drift knuckles because both front tires operate near equal slip angles during countersteer, maximizing front-end linearity and self-centering predictability.
- **Recommendation:** Parameterize an `ackermann_factor` in `VehicleParams` (default `0.0`–`0.25` for drift knuckles, `0.6–0.8` for street grip preset) using the exact geometric relation $\delta_{L,R} = \arctan\!\left(\frac{L \tan\delta}{L \mp 0.5 k_{\text{ack}} t \tan\delta}\right)$, and pass per-wheel `steer_angle[FL/FR]` to `main.cpp:460` if non-zero! Keeping default `~0.15–0.25` preserves zero-binding drift behavior while modestly tightening low-speed garage U-turns.

### 6.3 Fixing Countersteer Assist Discontinuity, SAT Steering Column & Keyboard/Gamepad Ergonomics

1. **Fix the `v_local.x > 2.0` binary snap (`vehicle.cpp:220-222`):**
   At `v = 10–15 m/s`, crossing `β ≈ 78.5°–82.3°` drops `v_local.x` below `2.0 m/s`, instantaneously zeroing `countersteer_assist * beta` (a **`36.7°` step discontinuity** in `steer_target`!).
   - **Fix:** Gate smooth self-alignment on **total ground speed** `smoothstep(1.5, 5.0, speed)` (never `v_local.x`!), and suppress only when reversing (`gear < 0` or `v_local.x < -1.5 && abs(v_local.y) < 1.0`), using `atan2(v_local.y, max(v_local.x, 0.2))` or direct **front-axle velocity angle** $\psi_{v,f} = \operatorname{atan2}(v_y + a r,\; v_x)$!
2. **Physical SAT-driven steering column (replacing magic `0.55 * beta`):**
   Model road-wheel steering angle with physical aligning torque from §3.5:
   $$\tau_{\text{align}} = \sum_{w \in \{FL,FR\}} \left(t_p(\alpha_w) + t_m\right) F_{y,w} \cos\nu$$
   - For **keyboard / gamepad** (where the player commands a desired heading/drift offset rather than torque through a force-feedback wheel), blend a **SAT-proportional self-centering term** (which naturally pulls the front wheels toward the actual front-axle travel vector $\psi_{v,f}$, automatically countersteering faster when caster load is high and easing off when the front tires unload or wash out!) with the player's steering offset `steer_in * max_steer`.
   - Crucially, unlike `0.55 * beta`, SAT-weighted alignment scales with **actual front tire grip & vertical load** (e.g., under trail-braking, heavier front load sharpens self-alignment; on a slick oil patch, front feedback goes light — authentic tactile communication!).
3. **Eliminate double steering slew lag on analog gamepad (`simulation.cpp:54-58` + `vehicle.cpp:224`):**
   Currently `shape_input` slews `steer` at `5.0 /s` (`0.20 s` to full lock) *before* `step_vehicle` slews `steer_angle` again at `3.4 rad/s` (`0.19 s` to full lock), adding ~`0.30–0.38 s` lock-to-lock sluggishness even on an analog stick.
   - **Fix:** Add `bool analog_steer{false}` (or separate keyboard shaping in `main.cpp` vs physical rack slew `steer_rate ≈ 5.5–6.5 rad/s` in `physics/`, matching the speed at which a real drifter lets the steering wheel spin freely under caster SAT — ~`1000°/s` steering wheel / `15:1` rack $\approx 1.16\text{ rad/s}$ manual, up to `5–6 rad/s` on fast countersteer release!). Keep smooth digital keyboard shaping (`~6.5 /s` in, `~12 /s` return) ONLY when keyboard drives `steer`, while letting analog thumbsticks bypass `shape_input`'s steer ramp (applying only a mild nonlinear response curve `0.6*x + 0.4*x³` for center precision) and keeping `high_speed_steer_scale` gentler (`~0.65` at `35 m/s`) or disabled when countersteering into a slide!

---

## 7. Braking, Handbrake & Drift Initiation Techniques

### 7.1 Fixing the Handbrake + Throttle Conflict (`vehicle.cpp:264-280`)

As verified in §1 (Defect D2), `vehicle.cpp:270-271` applies `axle_torque` simultaneously against `handbrake_nm = 3,200 Nm`:
- **1st gear WOT (`4,800 rpm`):** `axle_torque = 4,740 N·m` vs `hand = 3,200 N·m` -> **net `+1,540 N·m` forward drive (handbrake completely fails to lock!)**.
- **2nd gear WOT (`4,800 rpm`):** `axle_torque = 2,742 N·m` vs `hand = 3,200 N·m` -> **only `458 N·m` net brake (85.7% cancelled!)**.

In real RWD manual-transmission drifting (and specifically in an FD3S with mechanical cable handbrake acting on the rear calipers), the driver **always depresses the clutch when pulling the handbrake** (or installs a hydraulic handbrake + clutch tap) so the rear wheels lock instantaneously while the 13B-REW stays spooled on throttle, ready to slam power back down on release!
- **Fix:** Disengage clutch (`e_cl = 0`) whenever `handbrake > 0.15` (and smoothly ramp `e_cl` back to `1` over `~0.08 s` on release). Result:
  1. Tapping `Space` while holding `W` immediately locks the rear wheels in **every gear** without stalling the engine.
  2. Engine stays spooled at high RPM/boost during the pull, so releasing `Space` delivers an authentic mini clutch-kick transition straight into powered drift!
  3. Existing `test_drift.cpp:98-107` (`throttle = 0.0, handbrake = 1.0`) continues to pass identically.

### 7.2 Brake Proportioning, ABS & Trail-Braking Balance

Real FD3S Series 8 Type RS / Spirit R brakes feature `314 × 32 mm` front rotors (opposed 4-piston aluminum calipers) and `314 × 20 mm` rear rotors (single-piston sliding calipers) with a factory hydraulic **proportioning valve** + 3-channel 4-sensor ABS (Mazda FD3S FSM Section P).
- **Ideal longitudinal brake distribution** for FD3S (`50:50`, $h/L = 0.46 / 2.425 = 0.1897$):
  $$f_{\text{front,ideal}}(a_x) = 0.50 + \frac{|a_x|}{g}\frac{h}{L} \implies \mathbf{65.2\%\text{ at }0.8\,g,\quad 67.1\%\text{ at }0.9\,g,\quad 69.0\%\text{ at }1.0\,g}$$
- **Current `vehicle.hpp:50-51`:** `2,400 N·m` front / `1,500 N·m` rear = **`61.5% F / 38.5% R`** -> rear-biased above `0.608 g`!
- **Recommendation:** Set static proportioning to **`~66–68% F / 32–34% R`** (e.g., `2,600 N·m` front per wheel, `1,250 N·m` rear per wheel, or a simple piecewise knee reducing rear pressure slope above `0.5` pedal input). With tire load sensitivity (§3.2) active, **trail-braking** (`brake = 0.3–0.6` while turning in) shifts load forward (`+1,400 N` front, `-1,400 N` rear), increasing front turn-in grip while simultaneously spending part of the rear tire friction ellipse on braking slip — naturally rotating the FD3S nose into a corner without locking!

### 7.3 Five Canonical Drift Initiation Techniques: Baseline vs. Target

| Technique | Physical Mechanism | Current `rx7drift` | After Research Upgrades |
|---|---|---|---|
| **1. Handbrake** | Declutch + rear lock breaks rear lateral grip -> release clutch on power | **Broken if holding `W`** (D2); works only off-throttle | Auto-declutch locks rear instantaneously at any throttle; release slams spooled boost |
| **2. Power-over** | Rear wheelspin saturates friction ellipse, stealing rear $F_y$ | Works, but overpowered (`359 PS`), zero spool lag, spool fights entry | Authentic 13B-REW boost surge + 2-way LSD lock transitions cleanly on B2F concrete |
| **3. Clutch-kick** | Momentary declutch -> rev spike -> dump flywheel angular momentum | **Impossible** (no clutch model / fixed inertia) | Real decoupled $\omega_e$ + finite clutch capacity + optional kick key (`Shift`/`X`) |
| **4. Trail-braking** | Forward load transfer + light rear braking slip rotates tail on turn-in | Weak (no load sensitivity; rear-biased brake hits ABS early) | Load sensitivity + `67/33` proportioning + 2nd-order pitch dive produces crisp rotation |
| **5. Scandinavian flick (feint)** | Counter-steer then snap into turn -> sprung roll rebound spikes rear $\Delta F_z$ | Muted (`0%` overshoot from 1st-order `load_lag`; zero load sensitivity!) | 2nd-order roll oscillator (`+20%` overshoot) + quadratic load sensitivity breaks rear cleanly |

---

## 8. Rigid-Body Integration, Low-Speed Stability & Collision Mechanics

### 8.1 Integration Scheme at 240 Hz (`vehicle.cpp:308-316`)

`rx7drift` integrates chassis kinematics with **semi-implicit (symplectic) Euler** at `dt = 1/240 s (4.167 ms)`, paired with backward-Euler wheel speed solves.
- **Why keep semi-implicit Euler over RK4:** Rigid-body vehicle dynamics with non-smooth Coulomb stick-slip (brakes, clutch, LSD, contact impulses) break RK4's $C^4$ smoothness assumptions and quadruple per-step cost without improving contact accuracy. At `240 Hz`:
  - Chassis translational/yaw time scales are `~0.1–0.5 s` ($\Delta t / \tau < 0.04$), where symplectic Euler preserves energy envelopes with negligible phase error (`< 0.2%`).
  - Stiff fast modes (tire relaxation $\sigma / v_x$, boost lag $\tau_b$, wheel spin $I_w$, LSD lock, 2nd-order roll/pitch oscillator) should each use **analytic exponential integration** or **linearly-implicit backward Euler** inside the 240 Hz step — guaranteeing unconditional stability at `< 1 µs/step` on M1!
- **Standstill / rolling resistance (`vehicle.cpp:301`):** `tanh(v_local.x / 0.3)` smoothly opposes rolling motion without chattering at `v = 0`. Paired with relaxation-length low-speed carcass damping (§3.4), a stopped or creeping car (`test_tire.cpp:129-162`) decays monotonically to exact rest without needing `v_low = 2.5 m/s`.

### 8.2 Fixing the `collide_obb_obb` Contact Point Bug (`collision.cpp:34-52, 92-98`)

**Verified failure case:** Car at `(0, 0)`, `yaw = 0`, `half = (2.143, 0.880)` (spans `x ∈ [-2.143, +2.143]`, `y ∈ [-0.880, +0.880]`). Pillar at `(-1.80, -1.28)`, `half = (0.45, 0.45)` (spans `x ∈ [-2.25, -1.35]`, `y ∈ [-1.73, -0.83]`). They overlap strictly on the **rear-right quarter panel** (`x ∈ [-2.143, -1.35]`, depth `0.05 m` along `+y`).
- `collide_obb_obb` selects `best_index = 1` (`obs_axes[1] = (0, 1)`).
- Line 94 runs `support_average(car_pts, (0, 1), true)` -> averages `(-2.143, -0.88)` and `(+2.143, -0.88)` -> returns **`c.point = (0.000, -0.880)`** — **`1.35 m` outside the pillar**, directly under the CG (`r × n = 0.000 m`), imparting **zero yaw spin**!

**Primary-source fix (Erin Catto, *"Contact Manifolds"*, GDC 2007 / Box2D):**
Replace `support_average` in `collide_obb_obb` with standard 2D **Sutherland-Hodgman incident-edge clipping** (~25 lines of pure C++26):
1. Identify the **reference face** (on the box that owns `best_axis`) and the **incident face** (the edge of the other box whose outward normal is most anti-parallel to `c.normal`).
2. Clip the incident edge segment `[v0, v1]` against the two **side planes** orthogonal to the reference face (bounding the reference face's extent).
3. Keep clipped points penetrating behind the reference face plane; average them (or apply sequential impulses at both manifold points, up to 2 points!).
- On the exact rear-fender counterexample above, clipping returns the segment `[-2.143, -1.350]` at `y = -0.880`, midpoint **`(-1.747, -0.880)`** (`r × n = -1.747 m`), producing authentic rear-bumper deflection spin when clipping a pillar!

### 8.3 Glancing Wall-Taps, Scraping Friction & Sweep Sub-Stepping (`simulation.cpp:34-35, 105-124`)

1. **Glancing wall-tap feel (`kRestitution = 0.25`, `kWallFriction = 0.30`):**
   - Applying `e = 0.25` at all approach velocities makes gentle wall-taps (`|v_n| < 1.0 m/s`) micro-bounce visibly off perimeter walls. Standard rigid-body practice (Box2D `velocityThreshold = 1.0 m/s`) sets effective restitution to `0.0` below `|v_n| = 1.0 m/s` (ramping smoothly to `0.25` above `2.5 m/s`), so light rear-bumper wall-taps ("kissing the wall") glide cleanly along concrete!
   - Dropping glancing scrape friction slightly (`~0.18–0.22`) prevents the car from aggressively hooking/spinning into the wall during shallow parallel wall-scrapes while still scrubbing speed on hard angled impacts.
2. **Sweep sub-step note (`simulation.cpp:105-124`):**
   At 240 Hz (`dt = 4.17 ms`), linear+rotational travel stays below `kMaxSweepStep = 0.15 m` up to ~`32–36 m/s` (`115–130 km/h`), so normal garage driving (`< 25 m/s`) executes `n = 1` cleanly. For high-speed impacts (`test_collision.cpp:160-179`), clamping `next.pos = probe.pos` discards the remaining `(1 - t) * dt` post-impact travel; advancing `next.pos += next.vel * ((1.0 - t) * dt)` *after* `resolve_contacts` (with a safety re-check) preserves exact post-bounce displacement on large-`dt` sweeps without breaking any collision tests.

---

## 9. Tokyo B2F Garage Surface Physics & Drift Scoring

### 9.1 Underground Garage Epoxy-Sealed Concrete Friction

Primary engineering, ASTM, and TRB pavement-tribology references (*The Little Book of Tire Pavement Friction*, NCHRP/TRB; ASTM D2047 / E1845; parking-deck coating specs) establish clear friction hierarchy for rubber tires:
- **Dry coarse outdoor asphalt:** $\mu_{\text{peak}} \approx 0.90\text{–}1.10$ (sliding `0.70–0.85`).
- **Dry uncoated broom concrete:** $\mu_{\text{peak}} \approx 0.80\text{–}0.95$ (sliding `0.60–0.85`).
- **Tokyo B2F aggregate-broadcast epoxy/urethane concrete** (standard enclosed parking deck): $\mu_{\text{peak}} \approx \mathbf{0.78\text{–}0.88}$, with **distinctively loud high-pitched harmonic tire squeal** at lower slip angles due to smooth microtexture!
- **Smooth ungritted epoxy / painted stall stripes / damp concrete puddles:** $\mu_{\text{peak}} \approx \mathbf{0.50\text{–}0.65}$ (sharp friction drop when tires cross wet/oil patches or thick thermoplastic paint).

**Actionable zero-asset upgrade using existing architecture:**
1. Calibrate baseline B2F garage tire grip to **$\mu_0 \approx 0.85\text{–}0.90$** (matching authentic sealed underground concrete AND making factory `280 PS / 314 N·m` 13B-REW power feel exhilaratingly crisp without artificial `359 PS` inflation!).
2. Wire `tire.hpp:53`'s **already-existing unused `grip_scale` parameter** to a fast deterministic `surface_grip_at(const Garage&, Vec2 world_pt)` query:
   - Main troweled drive lanes (`|y| ∈ [5, 21]`): `1.00`.
   - Smoother epoxy-painted stall bays (`|y| > 21` or center island `|y| < 5`): `~0.92` (slightly slicker, encouraging dramatic bay-skimming lines!).
   - Deterministic damp/puddle patches (sharing the exact procedural hash coordinates with `game/shaders.hpp` wet-puddle regions so visual reflections and physics slick spots match 1:1!): `~0.72` (subtle enough not to unfairly spin keyboard players, noticeable enough to reward car control!).
   - *Note:* Keep `scen::skidpad()` returning uniform `1.00` so all unit tests stay isolated and deterministic.

### 9.2 Fixing Drift Scoring Defects (`simulation.cpp:9-44`)

Two concrete bugs currently break chaining and deep-angle style in `update_drift_score`:
1. **`vl.x > 4.0` dead-codes `beta_deg < 100.0` and kills deep angles (`simulation.cpp:14, 25`):**
   Because $v_{l,x} = v \cos\beta$, requiring `vl.x > 4.0` cuts off drifting at **`60.0°` at `8 m/s`**, **`70.5°` at `12 m/s`**, and **`74.5°` at `15 m/s`** — making `< 100.0` completely unreachable! And `sc.angle_deg = (vl.x > 0.0) ? beta_deg : 0.0` zeroes the HUD angle meter the moment a reverse entry crosses `90°`.
   - **Fix:** Gate drifting on total **speed** (`speed > 4.5 m/s`), `s.gear > 0`, and `beta_deg > 12.0 && beta_deg < 115.0` (with hysteresis: enter `> 13°`, hold `> 10°` to prevent low-angle jitter!), and display `sc.angle_deg = (speed > 1.0 && s.gear > 0 && beta_deg < 135.0) ? beta_deg : 0.0`.
2. **S-turn / manji transitions wipe the multiplier (`simulation.cpp:29-35`):**
   When linking a left drift into a right drift, `beta` passes through `0°` for `~0.3–0.6 s`. Line 32 sets `sc.drift_time = 0.0` immediately, so as soon as the opposite slide begins, line 29 computes `multiplier = 1.0` — **destroying a `5.0×` multiplier on every single transition** even though `idle_time <= 1.2 s` kept `combo` alive!
   - **Fix:** Move `sc.drift_time = 0.0` **inside** the `if (sc.idle_time > 1.2)` bank-out block (and inside `if (impact)`). During the `1.2 s` transition grace window, freeze `drift_time` and `multiplier`! Optionally add a **transition bonus** (e.g., `+0.5×` multiplier bump or small point bonus when `sign(beta)` flips cleanly within `1.2 s` without crashing) and differentiate a **gentle wall-tap** (`last_impact_ < 1.5 * mass` — keep combo alive, even bonus!) from a **combo-breaking crash** (`last_impact_ >= 2.2 * mass`).

---

## 10. Prioritized Phased Implementation Plan (Pure C++26, 240 Hz, Zero External Deps)

Every phase stays inside `drift_physics` (with tiny optional hookups in `game/main.cpp` and `game/audio.cpp`), compiles cleanly under `-Werror`, and preserves `< 0.2 s` total CTest runtime.

| Phase | Target Files | Key Physics Changes | Impact / Test & Perf Notes |
|---|---|---|---|
| **P1: Critical Bug Fixes & Scoring** | `vehicle.cpp`, `collision.cpp`, `simulation.cpp` | Auto-declutch on `handbrake > 0.15` (fixes D2); Sutherland-Hodgman 2D OBB contact clipping (fixes D4) + velocity-threshold restitution (`0` below `1.0 m/s`); smooth `speed`-gated countersteer transition removing `v_local.x > 2.0` snap (fixes D6b); fix `update_drift_score` `vl.x` cutoff & S-turn `drift_time` multiplier wipe (fixes D9b/c). | **Immediate dramatic feel & fairness jump.** Fixes all glaring bugs while keeping all 45 existing tests green + adds regression tests for W+Space handbrake, fender-clip yaw torque, and manji multiplier preservation. |
| **P2: Tire Load Sensitivity, Pacejka $E$ & Relaxation Length** | `tire.hpp/cpp`, `vehicle.hpp/cpp` | Add Pacejka load sensitivity `p_D2` (`mu(Fz)` + `tan_alpha_peak(Fz)`) activating `front_roll_share` (fixes D1); add curvature factor $E$ & anisotropic $\mu_x/\mu_y$; replace `v_low = 2.5 m/s` slip distortion with exact-exponential stretched-string deflection $(u_x, u_y)$ + low-speed carcass damping (fixes D7); calibrate B2F epoxy concrete baseline ($\mu_0 \approx 0.86$) + wire `grip_scale` to garage zones. | **Core handling realism leap.** Authentic weight-transfer balance, progressive breakaway, sharp low-speed cornering, zero high-angle distortion. Re-verify `test_tire.cpp` (update exact `v_low` formula test to test relaxation steady-state + standstill decay). |
| **P3: 2-Way Clutch LSD, 13B-REW Sequential Turbo & Clutch-Kick** | `vehicle.hpp/cpp`, `game/audio.cpp`, `game/main.cpp` | Replace spool with unconditionally stable 2×2 stick-slip differential (`2-Way` default, `1.5-Way` & `Torsen T-1` presets, fixes D3); decouple engine $\omega_e$ + finite clutch capacity + $N^2$-reflected inertia + clutch-kick input; add Series 8 13B-REW (`280 PS / 314 N·m`) curve + two-stage sequential boost state with 4,500 rpm transition valley; feed physical `CarState::boost` to `audio.cpp`. | **Unmistakable FD3S mechanical soul.** Eliminates `-4,609 N·m` spool push in garage U-turns, adds real turbo spool/transition feel, enables clutch kicks, and synchronizes audio BOV with physics. |
| **P4: 2nd-Order Roll/Pitch, Physical SAT Countersteer & Steering Lock** | `vehicle.hpp/cpp`, `simulation.cpp`, `game/main.cpp` *(optional `meshgen.cpp`)* | Upgrade `load_lag` to damped 2nd-order roll & pitch oscillators + geometric roll-center split (fixes D8); calibrate `Izz ≈ 1,580 kg·m²`, `drag_coeff = 0.34`, `67/33` brake bias; add pneumatic + `+6°40'` mechanical caster trail SAT driving physical countersteer; raise `max_steer` to `0.75 rad (43°)` (or `0.84 rad / 48°` with `meshgen.cpp:658` inner liner `0.41 -> 0.39`); bypass `shape_input` steer slew on analog gamepad. | **Pro-grade drift feel on both keyboard & gamepad.** Authentic Scandinavian flicks, deep-angle recovery, living chassis motion, crisp gamepad response. Total added cost across P1–P4: ~150 FLOPs/step (< `0.5 µs` on M1, keeping CTest `< 0.15 s`). |

---

## 11. Verification Ledger: Primary Facts vs. Analytical Computations vs. Design Choices

### Verified Directly from Primary Sources or Repository Code
- **On-disk codebase baseline & empirical probes:** All structs, constants, line numbers, compiler flags, and test behaviors verified directly in `CMakeLists.txt`, `physics/include/drift/{math,tire,vehicle,collision,garage,simulation,timestep}.hpp`, `physics/src/{tire,vehicle,collision,garage,simulation,timestep}.cpp`, `tests/{scenarios.hpp,test_tire.cpp,test_weight_transfer.cpp,test_drift.cpp,test_collision.cpp,test_timestep.cpp,test_meshgen.cpp}`, and `game/{main.cpp,mathx.hpp,meshgen.cpp,audio.hpp,audio.cpp,hud.hpp}`. Unmodified release `drift_tests all` measured directly at `0.068 s` (45/45 passing). Key defects were directly reproduced via headless probes against `libdrift_physics.a`: WOT+handbrake in 1st gear (`wheel_omega[RL] = 46.29 rad/s`, `beta = -2.4°`), manual-mode auto-reverse (`gear = -1`, `v_long = -6.82 m/s`), parallel front-corner pillar clip (`contact_pt = (0.000, 0.880)`, `yaw_rate = 0.0000 rad/s`), countersteer cliff across `v_local.x = 2.0` (`-0.640 rad` jump), `98.2 Hz` rev-limiter chatter (`393` flips / `2 s`), deep-drift smoke utilization collapse (`0.22` at `β = -95°`), S-turn multiplier wipe (`1.5× -> 1.0×`), `82°` entry `drifting = 0`, and wall-scrape micro-bounce (`227` contact ticks / `1 s`).
- **Mazda RX-7 FD3S official & workshop specs:** Series 8 `280 PS (206 kW) @ 6,500 rpm`, `314 N·m @ 5,000 rpm`, `3.483 / 2.015 / 1.391 / 1.000 / 0.762` ratios, `4.300` RS/Spirit R vs `4.100` final drive, curb weights `1,260–1,280 kg`, 50:50 split, staggered `235/45ZR17` / `255/40ZR17`, and `314 mm` ventilated brakes verified from [Mazda 1998/12/15 Press Release (EN)](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html) / [(JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html) and [Mazda 2002/03/25 Spirit R Release](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html). Sequential twin-turbo architecture & 4,500 rpm pre-control / charge-control transition verified from Tashima, Okimoto, Fujimoto & Nakao, [SAE 941030 (1994)](https://doi.org/10.4271/941030) and Mazda FD3S FSM/training documentation. Factory `+6°40'` caster, `15.0:1` steering ratio (`2.9` turns), `5.1 m` min turning radius (`10.8 m` curb-to-curb), Torsen T-1 differential (`2.5–4.0:1` TBR), `Cd = 0.29/0.31`, $A \approx 1.79\text{ m}^2$, and 4-piston F / 1-piston R brake hardware with proportioning valve & 3-channel ABS verified from Mazda FD3S Workshop Manual references.
- **Vehicle dynamics & tire primary literature:** Pacejka Magic Formula curvature $E$, load sensitivity `pDy2` (`-0.05` to `-0.20`), pneumatic trail $t(\alpha)$, combined-slip weighting, and stretched-string relaxation length ($\sigma \approx 0.1\text{–}0.5\text{ m}$) from H. B. Pacejka, *Tire and Vehicle Dynamics* (3rd ed.) and J. E. Bernard & C. L. Clover, [SAE 950311 (1995)](https://www.sae.org/publications/technical-papers/content/950311/); normalized radial cornering stiffness ($C_\alpha/F_z \approx 0.10\text{–}0.30/\text{deg}$), roll-center load transfer split, Ackermann, dynamic index $k^2/(ab)$, and Salisbury LSD equations ($|T_L - T_R| \le B + C|T_{\text{in}}|$) from W. F. & D. L. Milliken, *Race Car Vehicle Dynamics* (SAE R-146), T. D. Gillespie, *Fundamentals of Vehicle Dynamics* (SAE R-114), and OptimumG LSD technical papers; Torsen TBR mechanics from S. E. Chocholek (Gleason / IMechE C368/88); NHTSA inertial database & measurement methodology from W. R. Garrott ([SAE 930897](https://www.sae.org/publications/technical-papers/content/930897/)) and G. J. Heydinger et al. ([SAE 1999-01-1336](https://doi.org/10.4271/1999-01-1336)); nonlinear drift equilibria & stabilization from E. Velenis, E. Frazzoli & P. Tsiotras (*IEEE CDC 2009*) and R. Y. Hindiyeh & J. C. Gerdes (*ASME JDSMC*, Vol. 136(5), 2014); 2D SAT incident-edge clipping manifolds from Erin Catto (*GDC 2006/2007*, Box2D); parking-deck epoxy vs concrete/asphalt friction ranges from TRB/NCHRP (*Little Book of Tire Pavement Friction*) and ASTM D2047/E1845 standards.

### Analytically / Numerically Recomputed Against Exact On-Disk Constants
- All numerical audits in §§1–9 were computed directly in Python from exact `rx7drift` constants: current power curve (`358.8 PS @ 7,000–8,000 rpm`), gear speeds & axle torques (`4,740 N·m` 1st / `2,742 N·m` 2nd vs `3,200 N·m` handbrake), $N^2$-reflected driveline inertia (`35.85 kg·m²` in 1st), inner-front wheel lift threshold (`1.417 g`), quadratic axle grip loss (`-5.40%` vs `-3.33%` at `0.85 g, λ = 0.15`), `v_low = 2.5 m/s` attenuation (`15.2%` @ `4 m/s`, `22.1%–36.0%` @ `75°–80°` drift), spool parasitic yaw moment (`-4,609 N·m` at `R = 8 m`), FD3S dynamic index (`0.916` current vs `0.81–0.84` target), mechanical caster trail (`37.4 mm` at `+6°40'`), steady-state drift lock clipping (`-42.2°` needed at `β = -40°`), `meshgen.cpp` wheel-well clearance (`0.426 m` at `0.75 rad`), brake bias balance point (`0.608 g`), 2nd-order step overshoot (`+20.5%` at `ζ = 0.45`), relaxation-length frequencies (`ω_n dt = 0.118` lat, `0.957` wheel), `collide_obb_obb` rear-fender error (`1.35 m` off pillar, `r × n = 0`), and `vl.x > 4.0` scoring cutoff (`60.0°` @ `8 m/s`, `70.5°` @ `12 m/s`).

### Unverified / Unreachable Sources & Analytical Tuning Choices (Clearly Separated)
- **Exact NHTSA measured `Izz` row for 1993 Mazda RX-7:** SAE 1999-01-1336 & SAE 930897 tables are behind SAE MOBILUS / NHTSA VRTC request access and could not be inspected directly; the `1,550–1,600 kg·m²` recommendation is therefore derived analytically from Gillespie/Milliken Dynamic Index ($\text{DI} \approx 0.81\text{–}0.84$) and general 1,300 kg sports-car class bounds (`1,300–1,600 kg·m²`), not a direct VRTC IPMD printout for a specific FD3S VIN.
- **Exact Mazda Series 8 hydraulic brake proportioning valve knee pressure & factory roll-center CAD heights:** Dealer FSM sections omit internal proportioning knee charts and exact kinematic roll-center coordinates (`h_rc ≈ 0.07/0.11 m` and `67/33` bias are analytical engineering values for a low-CG double-wishbone 50:50 coupe).
- **No empirical in-engine driving trials were run:** All recommended physics parameters (`λ = 0.15`, `E = -0.8`, `σ_y = 0.25 m`, `T_pre = 80 N·m`, `k_ramp = 0.50`, `ζ_φ = 0.45`, `μ_0 = 0.86`) are primary-source-grounded analytical starting points that require closed-loop drift test verification (including `scen::drift_driver` in `tests/scenarios.hpp` and interactive keyboard/gamepad playtesting) upon implementation.
