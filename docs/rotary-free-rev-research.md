# 13B-REW Free-Rev Decay, Friction/Pumping Drag & Engine Braking: Source Audit for `rx7drift`

> **Scope.** Research only; no code was changed and nothing was built or run. Every number below is labelled **[M]** measured by the cited party, **[M-2]** measured but reached only through a secondary report of it, **[A]** analytical/model output from the cited paper, **[I]** inferred by this document (arithmetic shown), or **[S]** secondary/vendor/forum. Conventions follow `docs/physics-research.md` (inline links, `file:line` references to the model).
>
> **Unit conversions used throughout.**
> - $1\ \text{rpm/s} = 2\pi/60 = 0.10472\ \text{rad/s}^2$; $1\ \text{rad/s}^2 = 9.549\ \text{rpm/s}$.
> - Free-rev deceleration: $\dot\omega = -T_{\text{drag}}/I_e$; in rpm/s, $\dot N = -9.549\,T_{\text{drag}}/I_e$.
> - **Mean effective pressure to crank torque for a Wankel.** Mazda's quoted 1,308 cc counts one face per rotor; each rotor completes one face-cycle per eccentric-shaft revolution, so the work per shaft revolution is $\text{MEP}\cdot V_d$ and $T = \text{MEP}\cdot V_d/(2\pi)$. This is the same torque as a 4-stroke of twice the displacement ($\text{MEP}\cdot 2V_d/4\pi$); the EPA/University of Michigan report below rates the 13B as "160 cid equivalent 4-cycle displacement" (= 2 × 80 cu in), and NASA's GSMEP definition (power / ($V_d$ · rpm)) uses the same one-displacement-per-revolution form. **For the 13B: $T\,[\text{N·m}] = 0.2082 \times \text{MEP}\,[\text{kPa}]$; for the 12A (1,146 cc): $0.1824 \times \text{MEP}$.** If a source silently used another convention (e.g. 1,308 cc with $4\pi$), its torque would be half of what is computed here; none of the sources below indicates that.

---

## 1. Question

1. How fast (rpm/s) does a 13B-REW free-rev **down** from ~8,000 rpm to idle (~800 rpm) with the throttle closed and the clutch disengaged / in neutral?
2. What total friction + pumping torque (FMEP in kPa, and N·m at the crank) does that imply, and how does it compare with a piston engine of similar output/displacement?
3. What closed-throttle engine-braking torque does a 1.3 L Wankel produce in gear at 3,000 / 6,000 / 8,000 rpm?
4. What is the rotating inertia (eccentric shaft + rotors + flywheel/clutch) of a 13B-REW?

**Short answer:** no primary source found gives a measured 13B/13B-REW free-rev decay trace or a measured 13B-REW rotating inertia. The friction answer has to be assembled from motoring/FMEP measurements on Mazda 12A/13B engines, converted with the arithmetic above. That evidence is thin, but it consistently points the same way: **the model's drag is too low at 1,000–3,000 rpm, and its linear-through-zero shape is wrong.** It is roughly right, or unresolved, near redline.

---

## 2. Summary Table

| Quantity | Value | Source | Status |
|---|---|---|---|
| Rotary motoring FMEP, **pumping subtracted**, Mazda **12A** | **70 kPa @ 2,000 rpm, 105 kPa @ 2,900 rpm** | Schock, Rice & Meng, NASA TM-81662 / [SAE 810150](https://ntrs.nasa.gov/api/citations/19810007539/downloads/19810007539.pdf?attachment=true) (1981), as reported in Knoll et al., [NASA / SAE 840035](https://ntrs.nasa.gov/api/citations/19840006451/downloads/19840006451.pdf) (1984) | [M] |
| → same MEP as crank torque on a **13B** | **14.6 N·m @ 2,000; 21.9 N·m @ 2,900** (12A itself: 12.8 / 19.2 N·m) | arithmetic: $0.2082 \times$ MEP | [I] |
| Mazda **13B** FMEP (firing, part load, IMEP 3.76 bar) | **~198 kPa @ 6,000 rpm** → **41.2 N·m** | Kutlar & Malkaz, [SAE 2005-01-1779](https://doi.org/10.4271/2005-01-1779), as reported by [Energies 14(4):1130 (2021)](https://mdpi.com/1996-1073/14/4/1130) | [M-2]; torque [I] |
| Other twin-rotor FMEPs | KKM 871 (2 × 750 cc) ~225 kPa @ 5,500 rpm (IMEP 7 bar); Norton (2 × 294 cc) ~150 kPa @ 7,500 rpm | same [Energies 2021](https://mdpi.com/1996-1073/14/4/1130) review citing Basshuysen 1979 and Garside 1992 | [M-2] |
| 13B vs V-6 motoring friction (WOT, motored) | 13B FMEP **higher at low speed**, but rises with speed **much more slowly** than a Buick 3.8 L V-6; 13B friction horsepower lower | Cole & Patterson, [EPA-460/3-76-024 (1976)](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=9100XQ1M.TXT), Fig. 42 (figure values not machine-readable) | [M], qualitative only |
| Mazda 13B FMEP vs AIE 225CS (90 °C) | Plotted only (Fig. 22). Text says the 13B FMEP is higher and that the 13B drives more ancillaries | Vorraro, Turner & Brace, [SAE 2022-01-0592](https://saemobilus.sae.org/papers/testing-a-modern-wankel-rotary-engine-part-ii-motoring-analysis-2022-01-0592) / [abstract mirror](https://academia.edu/111968132/Testing_of_a_Modern_Wankel_Rotary_Engine_Part_II_Motoring_Analysis) | [M], numbers not extractable |
| Rotary seal-friction share | Gas-sealing losses > 50% of total friction (Yamamoto). Modelled seal MEP is lower at small throttle (~52 kPa @ 2,053 rpm, 9% throttle) than at WOT (~74 kPa) | Knoll et al., [NASA / SAE 840035](https://ntrs.nasa.gov/api/citations/19840006451/downloads/19840006451.pdf) | [A] (analytic, assumed μ) |
| Piston reference: Barnes-Moss WOT motored tfmep (4-cyl SI, 0.85–2 L, 1,000–5,000 rpm) | $0.97 + 0.15(N/1000) + 0.05(N/1000)^2$ bar → **187 kPa @ 3,000**, 297 kPa @ 5,000 | Barnes-Moss 1975 via Heywood Eq. 13.5, quoted in [OSTI 79753](https://osti.gov/servlets/purl/79753) and [UNT 104996](https://digital.library.unt.edu/ark:/67531/metadc621679/m2/1/high_res_d/104996.pdf) | [M] correlation, reached via secondary quotation |
| Piston reference: GM 3.8 L V-6 **closed-throttle free deceleration** | $\dot\omega = 36.397 + 0.07787\,N$ rad/s², with $I = 0.16489$ ft·lbf·s² (= **0.2236 kg·m²**) → **60.4 N·m / 200 kPa / 2,578 rpm/s @ 3,000 rpm** | Mueller & Haddad, [SAE 881326](https://doi.org/10.4271/881326) and [thesis (1988)](https://mospace.umsystem.edu/bitstreams/33263701-04d3-4326-a2f0-6ffbd54f77a8/download) | decel [M]; $I$ fitted to GM friction data; torque/FMEP [I] |
| Closed-throttle pumping, piston example (1.6 L, $p_i$ = 30 kPa) | 62.1 kPa @ 2,000 rpm, 38.7 kPa @ 4,000 rpm | [SAE 1999-01-0554](https://doi.org/10.4271/1999-01-0554) (Patton/Heywood-based model) | [A] |
| 13B-REW manifold pressure | Idle: ~380–440 mmHg vacuum (≈ 43–51 kPa abs at sea level); one log at 3,500 ft: MAP 40 kPa at 950 rpm. Overrun: 22–25 inHg vacuum reported | [rx7club thread (2019)](https://rx7club.com/3rd-generation-specific-1993-2002-16/tip-acceleration-solved-need-input-write-up-1135206), [rx7club thread (2011)](https://rx7club.com/single-turbo-rx-7s-23/how-much-vac-does-your-13b-pull-you-shut-throttle-idle-942489) | [S] owner readings, modified cars |
| **Inferred 13B closed-throttle drag** (friction + pumping) | **~26 N·m @ 1,000; ~32 N·m @ 3,000; ~41 N·m @ 6,000; ~47 N·m @ 8,000 (extrapolated)** | §4, §8 | [I] |
| **Measured 13B-REW free-rev rpm/s** | **Not found** | — | — |
| Stock FD3S flywheel mass | **8.47 kg** (HKS: stock flywheel weight 8.47 kg, stock clutch kit 15.21 kg, stock clutch capacity 680 N·m); 19 lb (8.6 kg) for 93–95 per Mazdatrix | [HKS LA Clutch FD3S](https://hksusa.com/product/26010-AZ001), [HKS LA Clutch Twin FD3S](https://hksusa.com/product/26011-AZ001), [Mazdatrix](https://mazdatrix.com/product-category/clutch-flywheel/flywheels) | [S] (vendor-measured) |
| 13B rotor mass | 4,920 g (1997 Mazda Competition Catalog, as quoted by a forum user) | [rx7club (2023)](https://rx7club.com/general-rotary-tech-support-11/rotating-assembly-balancing-rotor-weight-1162503) | [S] |
| **13B-REW rotating inertia (stock flywheel + clutch)** | **~0.14–0.20 kg·m²** | §6 arithmetic with assumed radii of gyration | [I] |

---

## 3. Free-Rev Decay Evidence

**No primary measurement of a 13B / 13B-REW free-rev (clutch-in or neutral) rpm-vs-time trace was found.** Searches covered SAE abstracts, NASA NTRS rotary reports, the EPA rotary characterization report, the Bath/KAUST AIE 225CS series, and rx7club/rx8club. The forum threads only describe it qualitatively ("doesn't have much engine braking", idle undershoot and stall on clutch-in after a rev). None gives a datalog with timestamps. They are not used for numbers.

**The method is standard.** SAE 950028 ([abstract](https://saemobilus.sae.org/papers/measurement-engine-friction-power-using-inertia-tests-950028), [doi](https://doi.org/10.4271/950028)) measures total friction by cutting ignition and recording $\alpha$, using $\text{tfmep} = 2\pi I\alpha/V_d$. It reports agreement within ±3% with indicated-minus-brake friction except at very low speed. That is exactly our $\dot\omega = -T_{\text{drag}}/I$. It also notes that a shut-off engine runs with lower cylinder pressures than a firing one, so seal/ring friction is lower than when firing.

**The only measured free-decel curve found is for a piston engine (GM 3.8 L V-6, closed throttle).** Mueller & Haddad ([SAE 881326](https://doi.org/10.4271/881326); [thesis](https://mospace.umsystem.edu/bitstreams/33263701-04d3-4326-a2f0-6ffbd54f77a8/download)) fit 20 decelerations: $\dot\omega = 36.397 + 0.07787\,N$ [rad/s²]. Their inertia, $I = 0.16489\ \text{ft·lbf·s}^2 \times 1.3558 = 0.2236\ \text{kg·m}^2$, was **fitted** so that $I\dot\omega$ matched GM's friction-torque data. So $T = I\dot\omega$ reproduces GM's friction curve by construction; it is not an independent measurement. [I] arithmetic:

| rpm | $\dot\omega$ (rad/s²) | rpm/s | $T = I\dot\omega$ (N·m) | tfmep $= 4\pi T/3.8\text{ L}$ (kPa) |
|---|---|---|---|---|
| 1,000 | 114.3 | 1,091 | 25.5 | 84 |
| 3,000 | 270.0 | 2,578 | 60.4 | 200 |
| 5,000 | 425.7 | 4,066 | 95.2 | 315 |

(The rpm range of the fit is not stated in the extracted text; values at 5,000 rpm may be extrapolated.) Two things carry over to the rotary. Closed-throttle drag has a **large constant term** (8 N·m, plus 36.4 rad/s² of the deceleration, at zero speed). And the V-6 drops from 5,000 to 800 rpm in ≈ 2.0 s ([I]: integrating $\dot N = -(347.6 + 0.7436N)$).

---

## 4. Friction + Pumping Torque (FMEP): Rotary vs Piston

### 4.1 Rotary data, converted

| Engine / condition | MEP (kPa) | Crank torque, own engine | Same MEP on a 13B | Status |
|---|---|---|---|---|
| 12A, motored, pumping subtracted, 2,000 rpm | 70 | 12.8 N·m | **14.6 N·m** | [M] Schock 1981 via Knoll 1984 |
| 12A, motored, pumping subtracted, 2,900 rpm | 105 | 19.2 N·m | **21.9 N·m** | [M] same |
| 13B, firing part load (IMEP 376 kPa), 6,000 rpm | ~198 | **41.2 N·m** | — | [M-2] Kutlar & Malkaz 2005 |
| KKM 871, firing (IMEP 700 kPa), 5,500 rpm | ~225 | — | 46.8 N·m | [M-2] Basshuysen 1979 |
| Norton twin-rotor, 7,500 rpm | ~150 | — | 31.2 N·m | [M-2] Garside 1992 |

Caveats, in order of importance:
- **The 12A numbers exclude pumping.** Knoll states that pumping was subtracted from MMEP. A closed throttle adds pumping work on top (§4.3).
- **The 13B 6,000 rpm number is firing, at part load.** The extracted text does not say whether pumping sits in the IMEP or in the FMEP. Firing friction is higher than motored friction because gas pressure loads the seals. Knoll's modelled seal MEP is ~74 kPa motored at WOT and ~132 kPa firing at 6,000 rpm. Shut-off friction at 6,000 rpm is therefore plausibly **below** 198 kPa. That is not verified.
- Cole & Patterson ([EPA 1976](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=9100XQ1M.TXT)) motored a 13B and a Buick 231 cu in V-6 at WOT. The rotary's FMEP was **higher at low speed** and grew **much more slowly** with speed. The authors warn that motored rotary seal friction understates firing friction. Their Fig. 42 values could not be read from the OCR text.

### 4.2 Piston comparison

| rpm | Barnes-Moss tfmep (WOT motored, kPa) | → torque if scaled to 2.616 L 4-stroke-equivalent (= 13B) | GM 3.8 V-6 closed-throttle tfmep (kPa) | 13B inferred closed-throttle total (kPa, §4.4) |
|---|---|---|---|---|
| 1,000 | 117 | 24.4 N·m | 84 | ~127 |
| 3,000 | 187 | 38.9 N·m | 200 | ~155 |
| 6,000 | 367 (outside the fitted 1,000–5,000 range) | 76.4 N·m | — | ~198 |
| 8,000 | 537 (extrapolated) | 111.8 N·m | — | ~226 (extrapolated) |

[I] **Per unit of 4-stroke-equivalent displacement**, a 13B's friction is similar to a piston engine at ~2,000–3,000 rpm and far below it (roughly half) at 6,000 rpm and above. That matches Cole & Patterson qualitatively. **In absolute crank torque**, a 280 PS piston engine (typically 2.0–3.0 L) would see roughly 30–45 N·m at 3,000 rpm and ≈ 58–128 N·m at 6,000–8,000 rpm under the Barnes-Moss form (extrapolated beyond 5,000 rpm). The 13B's ~32 / ~41 / ~47 N·m is therefore noticeably lighter at high rpm. This supports the qualitative claim in `physics-research.md` §2.3 item 3 ("lighter closed-throttle drag than comparable V6/I6").

### 4.3 Closed-throttle pumping for the rotary (inferred)

No rotary source gives closed-throttle PMEP. [I] For any throttled 4-stroke-cycle machine, intake pumping is roughly $p_{\text{exh}} - p_{\text{man}}$. Owner readings ([S]) put 13B-REW idle MAP at ~43–51 kPa absolute and overrun vacuum at 22–25 inHg (≈ 17–27 kPa absolute). The piston closed-throttle example in [SAE 1999-01-0554](https://doi.org/10.4271/1999-01-0554) gives total pumping of 39–62 kPa at $p_i$ = 30 kPa. **I use ~60 kPa (≈ 12.5 N·m on a 13B), with a plausible range of 40–80 kPa (8–17 N·m).** This is the weakest link in the chain.

### 4.4 Inferred 13B closed-throttle total drag curve

[I] Two anchors:
- **(2,450 rpm, 147.5 kPa)**: the mean of Schock's two motored points, (70 + 105)/2 = 87.5 kPa, plus 60 kPa pumping.
- **(6,000 rpm, 198 kPa)**: Kutlar & Malkaz, taken as total.

A line through them: $\text{FMEP}_{\text{total}} \approx 112.6 + 0.01423\,N$ kPa, i.e.

$$T_{\text{drag}}(N) \approx 23.5 + 0.00296\,N\ \ [\text{N·m}]$$

| rpm | $T_{\text{drag}}$ (N·m) | rpm/s at $I$ = 0.095 | at $I$ = 0.15 | at $I$ = 0.20 |
|---|---|---|---|---|
| 1,000 | 26.4 | 2,655 | 1,681 | 1,261 |
| 2,000 | 29.4 | 2,953 | 1,870 | 1,402 |
| 3,000 | 32.3 | 3,250 | 2,058 | 1,544 |
| 6,000 | 41.2 | 4,143 | 2,624 | 1,968 |
| 8,000 | 47.1 (extrapolated) | 4,739 | 3,001 | 2,251 |

Integrated free-rev time from 8,000 to 1,000 rpm: **1.95 s** ($I$ = 0.095), **3.07 s** ($I$ = 0.15), **4.10 s** ($I$ = 0.20).

The slope is deliberately shallower than a straight extrapolation of Schock's two points. Those two points are almost proportional to rpm, and extending them would give ~300 kPa at 8,000 rpm, which contradicts both the 13B datum at 6,000 rpm and the Cole & Patterson "rises slowly" finding.

---

## 5. Engine-Braking Torque in Gear

Physically, the engine's drag torque is the same whether the clutch is engaged or not. In gear it is just reflected through the ratio. [I] Using §4.4, and the 2nd-gear overall ratio 2.015 × 4.300 = 8.665 (`physics-research.md` §2.1). Axle values are before driveline losses.

| rpm | Inferred 13B drag (crank) | 2nd-gear axle | Model in gear today: 28 × N/8000 | Model 2nd-gear axle |
|---|---|---|---|---|
| 3,000 | **~32 N·m** (range ~27–37) | ~280 N·m | 10.5 N·m | 91 N·m |
| 6,000 | **~41 N·m** (single [M-2] datum; firing friction may overstate) | ~357 N·m | 21.0 N·m | 182 N·m |
| 8,000 | **~47 N·m** (extrapolated, no data) | ~408 N·m | 28.0 N·m | 243 N·m |

Ranges at 3,000 rpm: 12A-scaled mechanical friction of 21.9 N·m at 2,900 rpm, plus 8–17 N·m pumping, gives ~27–37 N·m.

**Disagreement with `physics-research.md` §2.3 item 3, stated explicitly.** That section settled on ~22–30 N·m at redline with a linear curve. It gives no primary citation for the magnitude. The measured Schock data alone, mechanical friction only and **excluding pumping**, give 14.6 N·m at 2,000 rpm and 21.9 N·m at 2,900 rpm on a 13B. The model's in-gear values at those speeds are 7.0 and 10.2 N·m. So at 2,000–3,000 rpm the model's in-gear drag is **below the measured friction floor by ~2×, before any pumping is added.** The evidence is stronger there than at redline. Near redline I have no measurement stronger than the existing choice: one secondary-reported firing FMEP at 6,000 rpm plus extrapolation. The qualitative conclusion of that section ("lighter than a comparable piston engine") is supported (§4.2).

---

## 6. Inertia

**No primary (Mazda) value for 13B-REW rotating inertia was found.** The FD3S workshop manual and the press releases cited in `physics-research.md` do not give it. [I] Estimate from vendor and catalogue masses with **assumed** radii of gyration:

| Component | Mass (source) | Assumed radius of gyration | $I$ about e-shaft (kg·m²) |
|---|---|---|---|
| Stock flywheel | 8.47 kg ([HKS](https://hksusa.com/product/26010-AZ001)) [S] | 0.10–0.12 m (Racing Beat/Mazdatrix note the stock wheel is 1–2 in thick at its rim) | 0.085–0.122 |
| Clutch cover + disc | 15.21 − 8.47 = 6.74 kg ([HKS](https://hksusa.com/product/26011-AZ001) "kit weight") [S] | 0.08–0.10 m | 0.043–0.067 |
| 2 rotors | 4.92 kg each ([S], Mazda Competition Catalog via forum) | orbit radius $e$ = 15 mm at shaft speed; own spin at ω/3 ([Wikipedia: Mazda Wankel engine](https://en.wikipedia.org/wiki/Mazda_Wankel_engine) [S] for e = 15 mm and the 3:1 ratio); $r_g$ 0.06–0.08 m | $2(m e^2 + m r_g^2/9)$ = 0.006–0.009 |
| E-shaft + counterweights | not found | guess | ~0.002–0.006 |
| **Total, stock** | | | **≈ 0.14–0.20** |

This brackets the `physics-research.md` value of 0.14–0.18 kg·m² for stock. The model's 0.095 kg·m² is labelled "lightweight" (`vehicle.hpp:26`). The HKS lightweight flywheel is 5.9 kg, about 70% of stock. [I] At the same radii of gyration, 0.095 would mean a flywheel-plus-clutch roughly 35–50% lighter in inertia than stock, plausible for a chromoly/aluminium drift flywheel. **The rotating core (rotors + e-shaft) is only ~5–10% of the total**, so the flywheel choice dominates the free-rev rate.

---

## 7. Comparison with Our Model

**Model as read from the worktree at `5f506c3`, before the retune.** Note that `EngineParams` in this worktree has `idle_rpm = 950` and `limiter_rpm = 8400` (`vehicle.hpp:16,19`), not the 850 / 8,500 in the brief. With the clutch disengaged and throttle 0, `step_vehicle` applies two drag terms:
- `−engine_brake_nm·(1−throttle)·N/redline`, only when $N >$ idle + 250 (`vehicle.cpp:398-401`);
- `free_drag = −0.6·engine_brake_nm·N/redline` whenever $N >$ idle (`vehicle.cpp:540-542`).

So free-rev drag is $1.6 \times 28 \times N/8000 = 44.8\,N/8000$ N·m above 1,200 rpm, and $16.8\,N/8000$ between 950 and 1,200 rpm. In gear only the first term applies: 28 × N/8000.

[I] Analytic decay with $I$ = 0.095: $\dot N = -0.5629\,N$ rpm/s above 1,200 rpm (time constant 1.78 s). That gives **4,503 rpm/s at 8,000 rpm**, 1,689 rpm/s at 3,000 rpm, and 675 rpm/s at 1,200 rpm. Below 1,200 rpm the time constant is 4.74 s (≈ 230 rpm/s at 1,100 rpm). A numerical integration from 8,650 rpm reaches 1,200 rpm at 3.51 s, 1,100 rpm at 3.92 s, and 1,000 rpm at 4.37 s.
- **The brief's "≈ 3.8 s to idle" is consistent with this reading.** It lands between 1,200 and 1,100 rpm.
- **The brief's "≈ 1,700 rpm/s at redline" is not.** 1,688 rpm/s is what the `free_drag` term alone produces at 8,000 rpm. **Measured afterwards** with a headless probe (clutch in, throttle snapped shut from the limiter, `drift_physics` at commit `5f506c3`): 4,510 rpm/s at 7,993 rpm, 2,256 rpm/s at 3,998 rpm, 1,126 rpm/s at 1,995 rpm, 704 rpm/s at 1,248 rpm, and 4.18 s from 8,000 rpm to idle + 60. That matches the analytic reading above; the brief's 1,700 rpm/s was the ~3,000 rpm rate mislabelled as redline.

**Plausibility of 3.8 s and the curve shape.**
- **Overall time is somewhat too slow.** Integrating the inferred 13B drag curve gives 8,000 → 1,000 rpm in 1.95 s at the model's $I$ = 0.095, or 3.07 s at a stock-like $I$ = 0.15. Even a heavy stock assembly ($I$ = 0.20) gives 4.10 s. The current model is in that range only because its low-rpm drag is weak.
- **Shape is wrong.** The linear-through-zero drag makes the bottom of the range a slow exponential tail. The model spends ≈ 1.3 s going from 2,000 to 1,100 rpm; the inferred curve covers 2,000 → 1,000 rpm in ≈ 0.36 s at the same inertia. The rotary data (14.6 N·m mechanical at 2,000 rpm), the V-6 decel fit (8 N·m intercept), and Barnes-Moss (97 kPa intercept) all show substantial drag at low rpm. Closed-throttle pumping is roughly rpm-independent on top of that.
- **Redline end is fine for free-rev.** At 8,000 rpm the model's 44.8 N·m is within the inferred ~47 N·m (extrapolated). The in-gear 28 N·m is low by the same evidence but is unresolved (§5).
- **Free-rev and in-gear drag differ by 1.6× in the model.** No source supports that. The engine's friction does not depend on the clutch.

---

## 8. Recommendation

Confidence: **medium** below 3,000 rpm (measured, converted), **low** at 6,000 rpm (one secondary-reported firing datum), **none** at 8,000 rpm (extrapolation).

**Applied (`6c01676`, `c63e962`).** Recommendation 2 is used only where the engine is declutched outside a gear change: `free_rev_drag_nm = 23.5` and `free_rev_drag_per_rpm = 0.00296` (`vehicle.hpp`), ramped in over the 250 rpm above idle. Measured: 8,000 rpm to idle in 2.0 s (was 4.2 s). In-gear engine braking (`engine_brake_nm`) and the drag during the 160 ms shift window are unchanged. Applying the same curve there would roughly triple in-gear drag at 3,000 rpm and change drift handling, so that is left as a decision for the author.

1. **Use one drag curve for both clutch states**: the same $T_{\text{drag}}(N)$ in gear and in free-rev, scaled by closed-throttle fraction. Drop the extra `0.6 × engine_brake_nm` free-rev term. This is a physics-consistency fix, not a source-driven magnitude change.
2. **Change the shape to affine:** $T_{\text{drag}}(N) = a + b\,N$, with $a \approx 23.5$ N·m and $b \approx 0.00296$ N·m/rpm (§4.4). That is ≈ 26 / 32 / 41 / 47 N·m at 1,000 / 3,000 / 6,000 / 8,000 rpm. If adopting it, phase the constant term in above idle (e.g. ramp over idle → idle + 250 rpm) so the idle governor (`vehicle.cpp:537-539`) is not fighting a 26 N·m step. That ramp is a game-design choice, not a sourced one.
3. **Keep `engine_inertia = 0.095`** as a lightweight-flywheel choice; the sources neither confirm nor refute it. For a stock-flywheel preset, ≈ 0.15 kg·m² is the centre of the inferred 0.14–0.20 bracket.
4. **Expected result with (1)+(2) at $I$ = 0.095:** 8,000 → 1,000 rpm in ≈ 1.9–2.0 s; ≈ 4,700 rpm/s at 8,000 rpm and ≈ 3,250 rpm/s at 3,000 rpm. In 2nd gear, crank drag at 3,000 rpm rises from 10.5 to ~32 N·m.
5. **If a smaller change is preferred** because evidence above 3,000 rpm is weak: keep the current redline magnitudes and only add a constant term of ~12–15 N·m (≈ 60–70 kPa, the inferred pumping plus a share of low-speed friction). Leaving the model as-is is defensible at redline, **not** at 1,000–3,000 rpm, where the measured friction floor alone exceeds the model's in-gear drag.

---

## 9. Not Verified / Open Questions

- **No measured 13B/13B-REW free-rev trace.** The cleanest fix is one datalog: a stock or known-flywheel FD, neutral, warm, throttle snapped shut from ~7,500 rpm, logged at ≥ 50 Hz. Together with an inertia estimate it would replace §4.4 entirely.
- **Vorraro et al. SAE 2022-01-0592, Fig. 22** contains a measured Mazda 13B FMEP-vs-rpm curve at 90 °C (IAAPS, Bath). The KAUST preprint returned no extractable text and HTTP 403 to fetches. This is the best primary source to read next.
- **Cole & Patterson (EPA 1976) Fig. 42** has motored 13B vs Buick V-6 FMEP/FHP curves; only the caption and discussion text were extractable.
- **Kutlar & Malkaz (SAE 2005-01-1779)** was not read directly. The 198 kPa @ 6,000 rpm figure, and whether it includes pumping, come from a 2021 review.
- **Schock 1981 (NASA TM-81662)**: OCR of the original was garbled. The 70 / 105 kPa values come from Knoll et al. 1984, quoting it (re-checked against the Knoll PDF: "values of FMEP of 70 kPa and 105 kPa while motoring at 2000 rpm and 2900 rpm, respectively. Pumping losses were subtracted from MMEP"). The engine was a 12A (not a 13B) fitted with steel seals.
- **Displacement convention**: assumed $T = \text{MEP}\cdot V_d/2\pi$ with $V_d$ = 1,308 cc (consistent with EPA's "160 cid equivalent 4-cycle" and NASA's GSMEP definition). A source using a different convention would shift its torque by 2×.
- **Closed-throttle pumping on a 13B-REW**: inferred from forum vacuum readings and a piston model; not measured. The FD's idle-speed-control bypass air, any decel dashpot behaviour, and turbo back-pressure on overrun are unknown.
- **ECU behaviour in neutral**: whether the stock FD ECU fuel-cuts on overrun when unloaded (clutch in / neutral), and above what rpm, was not found. If it keeps fuelling, the real free-rev is slower than pure friction suggests.
- **Rotating inertia**: all [I]. The masses are vendor/forum numbers, and the radii of gyration are assumptions.
- ~~**The "≈ 1,700 rpm/s at redline" figure in the brief**~~ Resolved by measurement (§7): 4,510 rpm/s at 8,000 rpm, as the analytic reading predicted.

---

## 10. Sources

**Primary (measured or original analysis)**
- H. J. Schock, W. J. Rice, P. R. Meng, *Experimental Analysis of IMEP in a Rotary Combustion Engine*, NASA TM-81662 / SAE 810150 (1981): [NTRS PDF](https://ntrs.nasa.gov/api/citations/19810007539/downloads/19810007539.pdf?attachment=true).
- J. Knoll, C. R. Vilmann, H. J. Schock, R. P. Stumpf, *A Dynamic Analysis of Rotary Combustion Engine Seals*, SAE 840035 (1984): [NTRS PDF](https://ntrs.nasa.gov/api/citations/19840006451/downloads/19840006451.pdf), [SAE](https://doi.org/10.4271/840035).
- D. E. Cole, D. J. Patterson, *Exhaust Emission and Fuel Economy Characterization of a Modern Automotive Wankel Rotary Engine*, EPA-460/3-76-024, Univ. of Michigan (1976): [NEPIS](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=9100XQ1M.TXT).
- G. Vorraro, J. W. G. Turner, C. Brace, *Testing of a Modern Wankel Rotary Engine – Part II: Motoring Analysis*, SAE 2022-01-0592: [SAE](https://saemobilus.sae.org/papers/testing-a-modern-wankel-rotary-engine-part-ii-motoring-analysis-2022-01-0592), [KAUST record](https://repository.kaust.edu.sa/handle/10754/676213).
- G. Mueller, S. D. Haddad, J. A. Marino, *The Acceleration-Deceleration Test Technique for Condition Monitoring of SI Engines*, SAE 881326 (1988): [SAE](https://doi.org/10.4271/881326); G. Mueller, M.S. thesis (1988): [MOspace](https://mospace.umsystem.edu/bitstreams/33263701-04d3-4326-a2f0-6ffbd54f77a8/download).
- *Measurement of Engine Friction Power by Using Inertia Tests*, SAE 950028 (1995): [SAE](https://doi.org/10.4271/950028).
- *Spark-Ignition Engine Fuel Consumption Modeling*, SAE 1999-01-0554: [SAE](https://doi.org/10.4271/1999-01-0554).

**Secondary (reports of primary data; vendor/forum)**
- *Numerical Investigation of the Combined Influence of Three-Plug Arrangement and Slot Positioning on Wankel Engine Performance*, Energies 14(4):1130 (2021), which reports Kutlar & Malkaz (SAE 2005-01-1779), Basshuysen et al. (SAE Trans. 88, 1979), Garside (Proc. IMechE D 206, 1992) and Turner et al. (SAE 2014-01-2182): [MDPI](https://mdpi.com/1996-1073/14/4/1130).
- Barnes-Moss (1975) friction correlation, as quoted from Heywood, *Internal Combustion Engine Fundamentals*, Eq. 13.5: [OSTI 79753](https://osti.gov/servlets/purl/79753), [UNT 104996](https://digital.library.unt.edu/ark:/67531/metadc621679/m2/1/high_res_d/104996.pdf).
- HKS LA Clutch FD3S spec tables (stock flywheel 8.47 kg, kit 15.21 kg, capacity 680 N·m): [26010-AZ001](https://hksusa.com/product/26010-AZ001), [26011-AZ001](https://hksusa.com/product/26011-AZ001). Mazdatrix flywheel weights: [link](https://mazdatrix.com/product-category/clutch-flywheel/flywheels).
- rx7club owner data (rotor mass from Mazda Competition Catalog; 13B-REW idle/decel vacuum): [rotor weight](https://rx7club.com/general-rotary-tech-support-11/rotating-assembly-balancing-rotor-weight-1162503), [idle vacuum](https://rx7club.com/3rd-generation-specific-1993-2002-16/tip-acceleration-solved-need-input-write-up-1135206), [decel vacuum](https://rx7club.com/single-turbo-rx-7s-23/how-much-vac-does-your-13b-pull-you-shut-throttle-idle-942489).
- Rotor geometry (e = 15 mm, R = 105 mm, 3:1 shaft/rotor speed): [Wikipedia – Mazda Wankel engine](https://en.wikipedia.org/wiki/Mazda_Wankel_engine).
