# Mazda RX-7 FD3S (Series 8, 1999–2002 Type RS / Spirit R) — Engineering-Grade 3D Specification & Procedural Modeling Blueprint

> **Target implementation:** `games/rx7drift/game/` (`meshgen.hpp`, `car_mesh.cpp`, `meshgen.cpp`, `shaders.hpp`, `renderer.cpp`, `main.cpp`)
> **Hard constraints:** Zero external assets (100% procedural C++26 + runtime-compiled MSL); pure C++26 + `metal-cpp` (no `.mm`), warning-clean under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror`; zero edits to `physics/`; single-pass Metal 4× memoryless MSAA sustaining 60–120 Hz on Apple Silicon M1+ (`~50k–150k` hero-car vertices, `< 50 ms` startup meshgen).
> **Primary reference trim:** JDM `GF-FD3S` Series 8 **RX-7 Spirit R Type A** (April–August 2002, 2-seater slicktop, 5MT, Titanium Grey Metallic / Pure White / Vintage Red / Innocent Blue Mica / Brilliant Black, 17″ forged BBS RG384/RG385 wheels, red Recaro Kevlar buckets, 4-step adjustable rear wing), with Type RS (Jan 1999–2002) callouts where trim details differ.

---

## Executive Audit: Pre-Upgrade Baseline `meshgen.cpp` Defects vs. Real FD3S Series 8

Direct inspection of the pre-upgrade baseline (`main` @ `e660e4a`, before car geometry was extracted into `games/rx7drift/game/car_mesh.cpp`) against the Mazda Factory Bodyshop Manual (Pub `3256-10-92A`) and factory-stock Mazda Museum / Brand Space Spirit R Type A photography reveals **nine structural discrepancies** that kept the baseline car from reading as a real FD3S:

| # | Defect in Current `meshgen.cpp` | True OEM FD3S Series 8 / Spirit R Fact |
|---|---|---|
| 1 | **Flat vertical nose & tail end-caps** (`n = {±1, 0, 0}` at `x = ±2.1425`) and symmetric 50/50 overhangs (`930 / 930 mm`). | Continuous compound-curved elliptical nose & tapered wrap-around rear bumper; **asymmetric overhangs** (`~870 mm` front vs. `~990 mm` rear). |
| 2 | **Vertical wheel-arch crease pinching** (lifting cross-section points `pts[2..3]` vertically across arch X-span). | Separate circular rolled fender lip arches seamlessly blended with $G^1$/$G^2$ normal continuity into the fender haunches. |
| 3 | **Fake B-pillar splitting side glazing into door glass + rear quarter window.** | **Single frameless curved teardrop side window** — **no** B-pillar glass divider and **no** separate rear quarter window. |
| 4 | **Fake horizontal exterior door handle on the painted door skin.** | **Zero handle on the painted door skin**; the black vertical pull handle and keyhole are hidden inside the pointed rear corner of the black side-window frame (`F100-56-870A` / `FD14-58-410F`). |
| 5 | **Flat black rectangular fender vent box with painted horizontal bar.** | Sculpted **body-colored concave C-scoop** recessed directly aft of the front wheel arch opening into a dark forward-inner extraction throat. |
| 6 | **Two small reverse boxes flanking the rear license plate.** | Wide outboard **combined stadium capsules** (`|z| ∈ [0.43, 0.65] m`) housing outer 2/3 red reflector + inner 1/3 white reverse lamp inside one slim red-rimmed pod. |
| 7 | **Fake black vertical rear diffuser fins under the rear bumper.** | Stock Series 8 / Spirit R has a **smooth, clean body-colored tucked-under rear valence** with a single right-side (`+Z`) arched exhaust cutout (zero diffuser strakes). |
| 8 | **Boxy straight rear wing uprights & slab endplates.** | Gracefully **forward-swept sculpted teardrop boot pedestals** curving organically up into **hollowed wrap-around side endplates** cradling a cambered 4-step airfoil. |
| 9 | **Generic 5-spoke wheels & opaque dark glass hiding a minimal cabin.** | Spirit R uses **17″ forged 8-Y-spoke (16 split-spoke) BBS RG384/RG385** wheels; real FD3S glazing reveals the red Recaro Kevlar buckets (and carbon-Kevlar backs through the bubble hatch) and driver-angled RHD dash. |

---

## 1. Exact Series 8 FD3S Orthographic & Coordinate Proportions

### 1.1 Coordinate Convention & Physics / OBB Invariants

In `games/rx7drift` (`physics/include/drift/vehicle.hpp` and `game/meshgen.cpp`):
- **Axes:** `+X` forward, `+Y` up (ground contact at `Y = 0`), `-Z` left (passenger side on JDM RHD), `+Z` right (driver side on JDM RHD).
- **Origin `(0, 0, 0)`:** CG / wheelbase midpoint on the ground plane (`cg_to_front = 1.2125 m`, `wheelbase = 2.425 m`), so:
  - **Front axle centerline:** $x_f = +1.2125\text{ m}$
  - **Rear axle centerline:** $x_r = -1.2125\text{ m}$
  - **Wheel hubs (`wheel_radius = 0.320 m`, `track = 1.460 m`):** $(\pm 1.2125,\; 0.320,\; \pm 0.730)\text{ m}$
  - **Collision OBB:** `half_length = 2.143 m` ($x \in [-2.1425, +2.1425]\text{ m}$), `half_width = 0.880 m` ($z \in [-0.880, +0.880]\text{ m}$).
  - **Steering lock:** `max_steer = 0.72 rad` ($41.25^\circ$).

### 1.2 Factory Dimensions (Primary Mazda Documentation)

| Parameter | Series 8 JDM (`GF-FD3S`, 1999–2002) | Source |
|---|---|---|
| Overall length | **4,285 mm** (Series 6 V1: 4,295 mm; V2–V4: 4,280 mm) | [Mazda 1998/12/15 Press Release (EN)](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html), [Mazda 2002/03/25 Spirit R PR (JP)](https://newsroom.mazda.com/ja/publicity/release/2002/200203/0325.html) |
| Overall width (body) | **1,760 mm** (`half_width = 0.880 m`; USDM 1,750 mm) | [Mazda 1998/12/15 PR](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html), [J's Garage 2002 Spirit R Catalog](https://j-garage.com/mazda/rx7fdspec51.html) |
| Mirror-to-mirror width | **~1,940–1,960 mm** (`|z| ≈ 0.97–0.98 m`, inside `test_meshgen.cpp` `±1.02 m` bound) | Photogrammetric check on [`SPIRIT R Type A` front view](https://upload.wikimedia.org/wikipedia/commons/1/1b/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg), [Mazda Bodyshop Manual](http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf) |
| Overall height (unladen) | **1,230 mm** | [Mazda 1998/12/15 PR](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html), [Miki Press / Takao Kijima FD3S Book](https://mikipress.com/wp/wp-content/uploads/2022/07/746.pdf) |
| Wheelbase | **2,425 mm** *(note: Wikipedia's 2,446 mm is erroneous)* | [Mazda 1998/12/15 PR](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html), [J's Garage Catalog](https://j-garage.com/mazda/rx7fdspec51.html), [Miki Press](https://mikipress.com/wp/wp-content/uploads/2022/07/746.pdf) |
| Track (F / R) | **1,460 / 1,460 mm** (2002 Spirit R catalog lists 1,450/1,440 mm on 8.0/8.5J +50 rims; `physics/` uses 1,460/1,460 mm) | [J's Garage 2002 Spirit R Catalog](https://j-garage.com/mazda/rx7fdspec51.html), [Greeco JDM Spec](https://spec.greeco-channel.com/en/rx7-3_m) |
| Minimum ground clearance | **135 mm** (unladen spec; laden ~115 mm) | [J's Garage 2002 Spirit R Catalog](https://j-garage.com/mazda/rx7fdspec51.html), [Greeco JDM Spec](https://spec.greeco-channel.com/en/rx7-3_m) |
| Interior L × W × H | **1,415 × 1,425 × 1,025 mm** (2-seater Type RZ / Spirit R Type A length: **860 mm**) | [Miki Press](https://mikipress.com/wp/wp-content/uploads/2022/07/746.pdf), [J's Garage Catalog](https://j-garage.com/mazda/rx7fdspec51.html) |
| Aerodynamics ($C_d$, $A$) | **$C_d = 0.31$**, frontal area **$1.79\text{ m}^2$** | [Mazda 1998/12/15 Technical Translation (`rx7.net.nz`)](http://rx7.net.nz/newrx7.htm) |
| Packaging delta vs. FC3S | Hood **-70 mm**, overall height **-35 to -40 mm**, front overhang **-125 to -135 mm**, engine **-50 mm**, hip point **-30 to -50 mm**, wheelbase **-5 mm** | [Shannons Club Retro Road Test](https://club.shannons.com.au/club/news/retro-road-tests/mazda-rx-7-7th-heaven), [Miki Press](https://mikipress.com/wp/wp-content/uploads/2022/07/746.pdf) |

#### Factory Structural Unibody Datum Dimensions — Mazda Bodyshop Manual (`Pub 3256-10-92A`)

From the official [Mazda FD3S Bodyshop Manual](http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf) (© 1992 Mazda Motor Corp., Section II *Dimensions*, pp. 15–22):

- **Underbody Flat-Plane Longitudinal Datum Chain (p. 15, front datum `A` → rear datum `J`):**
  - `A → B` (front side-frame hole to front suspension member bolt): **457 mm** (datum heights above baseline: `A = 217 mm`, `B = 140 mm`)
  - `B → C` (front suspension housing upper hole center): **103 mm** (height `C = 610 mm`, width `C–C' = 930 mm`)
  - `B → D` (front frame standard hole): **254 mm** $\implies$ `C → D = 151 mm` (height `D = 143 mm`)
  - `D → E` (front frame rear standard hole): **341 mm** (height `E = 39 mm`, lowest floorpan datum)
  - `E → F` (cabin floorpan span to tension-rod mount): **1,265 mm** (height `F = 143 mm`)
  - `F → G` (rear suspension housing upper hole center): **464 mm** (height `G = 730.5 mm`, lower width `869 mm`, upper shock-tower width `815 mm`)
  - `G → H` (Crossmember No. 4 standard hole): **192 mm** (height `372–373 mm`)
  - `H → J` (rear frame standard hole): **353 mm** (height `J = 366 mm`)
  - **Total structural datum span `A → J` = 3,326 mm** (`C → G` shock-tower span = **2,221 mm**; positive front caster & rear trailing-arm offset add ~204 mm to yield the **2,425 mm** wheelbase).
- **Exact Structural Body Openings (pp. 18–22):**
  - **Front hood opening rear width (`A–A'`, p. 18):** **1,400 mm** (`|z| = 0.700 m`); front frame-rail nose width: **750 mm** (`|z| = 0.375 m`).
  - **Windshield opening (p. 19):** Top header width `N–N'` = **1,089 mm** (`|z| = 0.5445 m`), bottom cowl width `O–O'` = **1,302 mm** (`|z| = 0.651 m`), A-pillar straight-line opening chord `N'–O'` = **563 mm**, diagonal `N–O'` = **1,317 mm**.
  - **Door opening (p. 20):** Upper hinge `A` to rear latch striker `D` = **1,147 mm**; lower hinge `B` to `D` = **1,152 mm**; `A` to roof rail center `C` = **1,130 mm**; `B` to `C` = **1,280 mm**; `C` to `D` = **609 mm**.
  - **Rear hatch & rear body (p. 22):** Rear hatch opening shoulder width = **1,278 mm** (`|z| = 0.639 m`); rear lock recess width `E–E'` = **600 mm**; rear quarter lower outer panel width `F–F'` = **1,523 mm** (`|z| = 0.7615 m`).

### 1.3 Overhang Asymmetry Analysis & Clean Mapping Inside `[-2.1425, +2.1425]`

Total overhang is fixed by factory geometry: $4{,}285 - 2{,}425 = \mathbf{1{,}860\text{ mm}}$. Three independent evidence streams confirm that the FD3S overhang split is **asymmetric — shorter in front, longer in rear**:
1. **Unibody frame geometry ([Bodyshop Manual p. 15](http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf)):** Front frame datum `A` sits ~460 mm forward of the front axle (plus ~140 mm frame horn + ~270 mm urethane bumper cover $\approx \mathbf{870\text{ mm}}$), whereas rear frame datum `J` sits ~441 mm aft of the rear axle (plus rear panel + deep energy-absorbing crash beam/bumper $\approx \mathbf{990\text{ mm}}$).
2. **FC3S $\to$ FD3S design delta ([Shannons Club](https://club.shannons.com.au/club/news/retro-road-tests/mazda-rx-7-7th-heaven), [Road & Track](https://roadandtrack.com/car-culture/a36609490/jaguar-e-type-mazda-rx-7-fd)):** Wu-Huang Chin placed the compact 13B-REW behind the front axle to cut front overhang by **125–135 mm** vs. the FC3S's ~1,000 mm front overhang, landing at **~865–875 mm** front / **~985–995 mm** rear.
3. **Curved-bumper pinhole photogrammetry** on the factory Mazda Brand Space Osaka Spirit R Type A side elevation ([Wikimedia `SPIRIT R Type A (3)`](https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg), $f \approx 950\text{–}980\text{ px}, D \approx 3.8\text{ m}$): matches the observed pixel wheel-center-to-bumper ratios at **~860–875 mm front / ~985–1,000 mm rear**.

**Coordinate mapping constraint in `games/rx7drift`:** Because `physics/include/drift/vehicle.hpp` centers the symmetric collision OBB (`half_length = 2.143 m`) on the wheelbase midpoint `(0, 0, 0)` and `tests/test_meshgen.cpp:76` asserts `min_x >= -2.18 && max_x <= 2.18`:
- True OEM `870 / 990 mm` anchored at $x_f = +1.2125, x_r = -1.2125$ would put the nose at $+2.0825\text{ m}$ and the rear bumper at $-2.2025\text{ m}$ — **violating** `min_x >= -2.18` by 22.5 mm and poking 60 mm through rear garage wall collisions.
- **Recommended `rx7drift` OBB-safe asymmetric mapping (used throughout Sections 1–7 below):**
  - **Front nose bumper apex:** $x_{\text{nose}} = \mathbf{+2.0925\text{ m}}$ ($F_{\text{ovh}} = \mathbf{880\text{ mm}}$, within 10 mm of true OEM; chin lip leading edge at $+2.108\text{ m}$, well inside `+2.1425 m` OBB).
  - **Rear bumper apex:** $x_{\text{tail}} = \mathbf{-2.1425\text{ m}}$ ($R_{\text{ovh}} = \mathbf{930\text{ mm}}$, flush with the `-2.1425 m` rear OBB plane; twin exhaust tips protrude $+17.5\text{ mm}$ to $-2.160\text{ m}$, matching the prompt's `~1.8 cm` allowance and passing `min_x >= -2.18`).
  - **Resulting total envelope:** Body shell `4.235 m` (with chin lip + exhaust tips `4.268 m` = **99.6% of OEM `4.285 m`**), preserving a crisp **50 mm shorter front overhang** so the FD3S's front-midship long-hood / short-nose stance reads unmistakably while maintaining **zero OBB wall penetration**. *(If strict `4.285 m` painted length is preferred over strict rear OBB flushness, use `x ∈ [-2.1625, +2.1225]` with exhaust at `-2.178 m` — 40 mm asymmetry, still passes `test_meshgen.cpp`.)*

### 1.4 Master Longitudinal Profile Table (Side Elevation & Centerline)

All values in car-local meters (`+X` forward, `+Y` up, `Z = 0` centerline; outer-body crests noted with `|z|`). Synthesized from the [Bodyshop Manual](http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf), [Mazda 1998/2002 Press Releases](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html), and plate-calibrated photogrammetry on the Mazda Brand Space Spirit R Type A (`330 × 165 mm` JDM plate = `697 px/m` front, `620 px/m` rear).

| Station / Landmark | $X$ (m) | $Y_{\text{center}}$ (m) | $Y_{\text{outer}}$ / Feature Height (m) | Notes / Geometry |
|---|---:|---:|---:|---|
| Front chin lip leading edge | `+2.108` | `0.138` | Bottom `0.135` (at `|z|=0..0.72`) | 2-piece urethane lip, sweeps up to `Y=0.22` at outer winglets (`|z|=0.79`) |
| Front bumper nose apex | `+2.092` | `0.455` | Lower bumper edge `0.185` | Rounded elliptical wrap — zero vertical flat cap |
| Nose crest / Flying-M emblem | `+1.960` | `0.555` | Emblem center `Y=0.530` | Smooth downward dive into bumper |
| Pop-up headlight front seam | `+1.840` | `0.620` | Outer corner `(1.79, 0.615, ±0.64)` | Curves back smoothly toward wheel arch |
| Front axle centerline ($x_f$) | `+1.2125` | `0.735` (hood center) | **Twin fender crests `0.768` at `|z|=0.65`**; arch crest `0.678` at `|z|=0.88` | Signature FD3S feature: hood dips **33 mm below** twin muscular fender peaks! |
| Rear of hood / cowl trough | `+0.600` | `0.815` | Fender belt `0.815` (`|z|=0.83`), recessed black cowl `0.785` | Windshield base `O–O'` width `1,302 mm` (`|z|=0.651`) |
| A-pillar base (glass lower corner) | `+0.520` | `0.822` | Outer A-pillar edge `|z|=0.651` | Steep compound-curved wrap |
| Windshield mid-bow | `+0.210` | `1.030` | Glass crowned `+28 mm` at `Z=0` vs. edges | **Rake angle: `60.5°` from vertical (`29.5°` from horizontal)**; chord = `563 mm` (Bodyshop Manual p. 19) |
| Windshield header (top seam) | `-0.020` | `1.195` | Header width `N–N' = 1,089 mm` (`|z|=0.5445`) | Flows seamlessly into double-bubble roof |
| **Roof apex ("Aero-Wave")** | **`-0.380`** | **`1.214`** (valley) | **Twin bubble crests `1.230` at `|z|=0.31`** | **Double-bubble valley depth = `16 mm`**, full valley width `~0.42 m` (`|z| < 0.21` concave, crests at `|z|=0.31`, drops smoothly to drip rail `1.145` at `|z|=0.55`) |
| Roof rear crown / hatch hinge | `-0.820` | `1.198` | Twin bubbles taper out smoothly by `X=-0.88` | Hatch upper glass seam |
| Fastback bubble hatch glass mid | `-1.320` | `1.030` | Glass domes `+35 mm` convex above chord (`Z=0`) | **Hatch glass rake: `~23.5°` from horizontal** (`66.5°` from vertical), compound barrel-curved |
| Hatch glass trailing base | `-1.780` | `0.838` | Rear deck shoulder `0.845` at `|z|=0.64` | Rear hatch wiper pivot on left (`-Z`) deck just aft |
| Rear deck / hatch lip | `-2.005` | `0.785` | Center CHMSL top `0.775` | Wing pedestals sit `X ∈ [-1.72, -2.06]` |
| Kouki taillight bar center | `-2.080` | `0.690` | Bar spans `Y ∈ [0.615, 0.768]` | Wraps smoothly around quarters to `X=-1.86` at `|z|=0.76` |
| Rear bumper upper shelf | `-2.115` | `0.585` | Slight horizontal ledge beneath taillights | Crisp body-colored bumper-to-quarter seam |
| Rear bumper furthest apex | `-2.1425` | `0.455` | Lower plate pocket `Y ∈ [0.220, 0.385]` | Smooth continuous wrap; **no flat back cap** |
| Rear bumper lower tuck-under | `-2.020` | `0.215` | Rolls inward cleanly to underbody `Y=0.195` | Arched exhaust cutout on right (`+Z`) only |
| Rocker sill bottom edge | `+0.82..-0.82` | `0.145` (floor) | Painted rocker outer bottom `Y=0.158` at `|z|=0.79` | Slight upward sweep toward rear wheel arch |

### 1.5 Planform Curve Table (Top-Down Half-Width $|z(X)|$ — Coke-Bottle & Rounded Ends)

The FD3S planform is defined by an organic **rounded elliptical nose**, bulging **front fenders**, a dramatic **Coke-bottle door waist tuck**, powerfully flared **rear haunches**, and a **tapered wrap-around rear bumper** ([Hagerty *Vellum Venom: 1993 Mazda RX-7 (FD)*](https://www.hagerty.com/media/opinion/vellum-venom/vellum-venom-1993-mazda-rx-7-fd/)).

| $X$ (m) | Region | Max Body Half-Width $\|z\|_{\max}$ (m) | Beltline Half-Width $\|z\|_{\text{belt}}$ (m) | Greenhouse / Roof $\|z\|_{\text{glass}}$ (m) | Planform Curvature Character |
|---:|---|---:|---:|---:|---|
| `+2.092` | Nose centerline apex | `0.000` | — | — | Smooth tangent ellipse: $\left(\frac{x-1.712}{0.380}\right)^2 + \left(\frac{z}{0.840}\right)^2 = 1$ |
| `+2.020` | Front nose quarter-turn | `0.500` | — | — | Rapid elliptical rounding into combo lamps |
| `+1.840` | Combo lamps / pop-up front | `0.745` | `0.695` | — | Smooth wrap toward front arch flare |
| `+1.550` | Front arch leading edge | `0.855` | `0.790` | — | Fender blister flares outward cleanly |
| **`+1.2125`** | **Front axle peak** | **`0.880`** | **`0.825`** | — | **Maximum front width (`1,760 mm`)** |
| `+0.720` | Fender extraction vent | `0.858` | `0.818` | — | Begins inward Coke-bottle taper |
| `+0.450` | Front door / A-pillar base | `0.835` | `0.805` | `0.651` | Deepest forward waist taper; mirrors extend to `\|z\| = 0.975` |
| **`-0.050`** | **Mid-door Coke-bottle waist** | **`0.818`** | **`0.788`** | **`0.560`** | **62 mm inward waist tuck per side vs. fenders!** |
| `-0.550` | Rear door / haunch kick-out | `0.842` | `0.808` | `0.555` | Muscular S-curve rise into rear quarter |
| **`-1.2125`** | **Rear axle haunch peak** | **`0.880`** | **`0.835`** | **`0.615`** | **Maximum rear width (`1,760 mm`)**, bulbous shoulder |
| `-1.650` | Rear quarter / fuel door | `0.848` | `0.790` | `0.635` | Tapers cleanly inward toward tail |
| `-1.920` | Outer taillight wrap corner | `0.775` | `0.735` | — | Wrap-around taillight outer barrel |
| `-2.060` | Rear bumper corner | `0.620` | — | — | Smooth rounded rear ellipse |
| `-2.1425` | Rear bumper center apex | `0.000` | — | — | Continuous $C^2$ wrap across `Z = 0` |

---

## 2. Series 8 ('99-Spec / Spirit R) Front Fascia & Pop-Up Headlights

Introduced in December 1998 for the January 1999 model year ([Mazda 1998/12/15 Press Release](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html); [Technical Translation](http://rx7.net.nz/newrx7.htm)), the Series 8 front bumper (`F138-50-031B`) was redesigned in the wind tunnel to boost cooling airflow (radiator opening area **2.1–2.5×**, intercooler duct **1.8×**, oil-cooler duct **1.75–1.8×**, brake-cooling duct **1.6×**) and cut front lift ($C_{Lf}$ reduced from $+0.05$ to $0.00$, [rx7.net.nz](http://rx7.net.nz/newrx7.htm)).

### 2.1 Series 8 Front Bumper Openings, Splitters & Chin Lip

All dimensions calibrated against the `330 × 165 mm` JDM front plate in [Mazda Brand Space Spirit R Type A front photo](https://upload.wikimedia.org/wikipedia/commons/1/1b/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg) (`697 px/m`) and [Mazda Museum 3/4 view](https://upload.wikimedia.org/wikipedia/commons/2/2a/Mazda_RX-7_Spirit_R_%28FD3S%29_%28front_three-quarter_view%29_at_Mazda_Museum.jpg):

- **Central Recessed Pentagonal / Trapezoidal Intercooler & Radiator Opening:**
  - Outer bezel aperture: upper edge `|z| <= 0.330 m` (`660 mm` wide) at `Y = 0.376 m`, tapering down to lower edge `|z| <= 0.293 m` (`585 mm` wide) at `Y = 0.204 m`, with generously rounded corner radii (`R ≈ 35 mm`).
  - **True 3D recessed tunnel:** Loft inward `-0.14 m` along `-X` (`x = 2.06 → 1.92 m`) with painted body-colored rolled inlet cheeks transitioning at `depth = 55 mm` to satin-black shroud walls (`mat::Trim`), terminating at a dark cross-hatched intercooler/radiator core (`mat::Trim` / procedural core louvers in MSL) plus a subtle horizontal structural cross-tube visible behind the lower mouth.
  - **OEM JDM Front License Plate Plinth:** On factory JDM Series 8 bumpers, a raised body-colored rectangular plinth (`~335 mm W × 165 mm H`, protruding to `x = 2.092 m` at `Y ∈ [0.29, 0.45] m`) hangs from the top center of the mouth, dividing the upper aperture. *(For `rx7drift`, either model the authentic removable JDM plinth carrying a matching front `"FD3S"` plate or render the clean unobstructed '99-spec mouth — the clean mouth is popular on track/drift FDs, whereas factory-stock Spirit R carries the plinth; expose as a `constexpr bool kFrontPlatePlinth = true;` toggle.)*
- **Twin Outer Oil-Cooler & Brake-Cooling Air Ducts:**
  - Span `|z| ∈ [0.438, 0.653] m` (`215 mm` wide each), `Y ∈ [0.220, 0.355] m`, rounded trapezoidal outline sweeping slightly upward outboard to follow the bumper contour.
  - **True 3D recessed tunnels (`-0.13 m` deep):** Smooth body-colored inner wall fillet (`25 mm` deep) handing off to satin-black duct walls (`mat::Trim`), fitted with **2–3 thin horizontal dark louver/splitter blades** + recessed dark oil-cooler fin matrix at the back wall (`x ≈ 1.88 m`).
  - **Fog Lamp Trim Distinction:** Type RB / RS offered optional round 55W projector fog lamps (`F138-51-680B`/`690B`) inside the outer corner of these ducts; **Spirit R omits fog lamps** to maximize twin oil-cooler & brake airflow ([J's Garage 2002 Spirit R Catalog](https://j-garage.com/mazda/rx7fdspec51.html), visually confirmed on both Mazda Museum and Brand Space Spirit R Type A cars).
- **2-Piece Satin Charcoal Urethane Chin Lip Spoiler (`F138-51-9H1` L / `F138-51-9H2` R):**
  - Extends `~35–45 mm` forward of the lower bumper face (`x_lead = +2.108 m` at `Z = 0`, `Y_bottom = 0.135 m`, `Y_top = 0.168 m`).
  - **Center parting seam** strictly at `Z = 0` (`~2 mm` hairline notch between left and right halves).
  - **Swept-up outer winglets / canard corners:** Beyond `|z| = 0.66 m`, the lip flares slightly wider (`|z| → 0.805 m` at `x ≈ 1.72 m`) and curls **upward** to `Y = 0.225 m` along the lower bumper corners, terminating cleanly right ahead of the front wheel arch. Material: unpainted satin dark charcoal-grey urethane (`mat::Trim`, linear RGB `(0.055, 0.058, 0.064)`, roughness `0.42`).
- **Front Bumper Side Reflectors:** **NONE.** Mazda deleted the Series 6/7 front bumper side reflectors during the December 1998 Series 8 facelift ([`rx7.net.nz/newrx7.htm`](http://rx7.net.nz/newrx7.htm); visually confirmed on all Spirit R photos).
- **Front Emblem:** Chrome 3D **Mazda Flying-M** (`~80 mm` wide × `64 mm` tall, `|z| <= 0.040 m`, centered at `X = 2.025 m, Y = 0.522 m`, angled ~28° back on the sloping nose crown, `mat::Chrome`).

### 2.2 Curved Flush Two-Piece Combination Lamps (`STANLEY P0294L`, `F138-51-060B` / `070B`)

- **Position & Outline:** Mounted flush in contoured bumper pockets directly above the outer ducts at `|z| ∈ [0.441, 0.659] m` (`218 mm` wide), `Y ∈ [0.425, 0.515] m`, sweeping back along the curved nose from `x ≈ 2.01 m` (inboard) to `x ≈ 1.88 m` (outboard). Silhouette is a sleek **almond / teardrop** (sharper inboard point, fuller rounded outboard lobe).
- **Internal Optics (verified on close-up [`SPIRIT R Type A (7)`](https://upload.wikimedia.org/wikipedia/commons/e/e6/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%287%29.jpg)):**
  - Clear polycarbonate curved outer cover lens (`mat::Glass`, thin clear rim with fluted inner perimeter border) over a **dark charcoal/black internal mask bezel** (`mat::GlossTrim`).
  - **Two distinct circular multi-faceted reflector bowls per lamp:**
    - **Inboard bowl (`|z| ≈ 0.505 m`, Ø `52 mm`):** **Clear / chrome position (parking) lamp** with multi-faceted chrome reflector + clear bulb dome (`mat::Chrome` / warm white daytime glow).
    - **Outboard bowl (`|z| ≈ 0.592 m`, Ø `56 mm`):** **Deep amber turn signal** (faceted amber reflector + amber bulb tint, linear RGB `(0.85, 0.34, 0.015)`).

### 2.3 Articulated Pop-Up Headlights

Verified directly from raised-headlight photos ([`SPIRIT R Type A (10)`](https://upload.wikimedia.org/wikipedia/commons/b/b1/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%2810%29.jpg) and close-up [`SPIRIT R Type A (11)`](https://upload.wikimedia.org/wikipedia/commons/4/48/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%2811%29.jpg)):
- **Closed Lid Planform:** Curved soft-trapezoid / rounded-D shape flush with the fender crest (`±1.5 mm` panel gap):
  - **Rear transverse hinge seam:** Straight line at $X_{\text{hinge}} = \mathbf{+1.470\text{ m}}$ (`Y ≈ 0.728 m`), spanning `|z| ∈ [0.405, 0.640] m` (`235 mm` wide at hinge).
  - **Inboard seam:** Straight longitudinal line along the hood shut line from `(1.470, 0.728, ±0.405)` forward to `(1.840, 0.625, ±0.425)` (`370 mm` long).
  - **Front & outboard seam:** Sweeps forward-outboard from `(1.840, 0.625, ±0.425)` around a generous corner radius (`R ≈ 85 mm`) to `(1.795, 0.618, ±0.645)` and back along the fender flank to `(1.470, 0.710, ±0.640)`.
- **Pivot Mechanics & Raised Angle:**
  - Hinges along its transverse rear axis (`+Z` rotation in right-handed car frame lifts the front `+X` edge upward).
  - Full open angle: **`~36°–38°` (`0.62–0.66 rad`)** so the headlamp lens aims horizontally forward (`~-2°` dipped beam) while the curved painted lid sits cleanly above the fender with a slight forward "eyebrow" overhang.
  - **Codebase sync note (`meshgen.hpp`, `main.cpp`, `tests/test_meshgen.cpp`):** The hinge pivot (`kHeadlightHingeX/Y/Z`) and open angle (`kHeadlightOpenRad`) are shared constants in `games/rx7drift/game/meshgen.hpp` consumed uniformly by `car_mesh.cpp`, `main.cpp`, and `test_meshgen.cpp` so closed-bay stowage (`closed_min_y > 0.45`, `closed_max_y < 0.79`) and open-lens clearance invariants stay synchronized.
- **Contoured Dark Bezel Shroud & Bespoke FD Headlamp Unit:**
  - Satin-black textured ABS surround bezel (`mat::Trim`, with 2 subtle side aiming-screw bosses) + dark rear/side modesty shrouds sealing the bucket cleanly when raised (zero floating gap into empty air).
  - **Headlamp lens:** Bespoke FD3S **rounded-corner rectangular vertically-fluted glass housing** (`168 mm W × 104 mm H`, `H4 / 9003` halogen reflector, NOT a generic flat square sealed beam) recessed `18 mm` inside the black bezel, rendered with `mat::HeadLamp` + vertical glass prism fluting in MSL (Section 7.2).

---

## 3. Iconic FD3S Side Profile & Greenhouse Details

Every feature in this section was verified against OEM Mazda parts diagrams, [Bodyshop Manual pp. 19–22](http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf), and factory-stock [Mazda Brand Space Spirit R Type A side photography](https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg).

### 3.1 Frameless Curved Teardrop Side Window & Hidden B-Pillar Door Handles

- **Single Frameless Teardrop Daylight Opening (DLO):**
  - The FD3S has **NO B-pillar dividing the side glass** and **NO rear quarter window**. Each side features one continuous curved frameless door window bounded by a sleek satin-black perimeter molding (`~14 mm` wide, `mat::Trim`) tapering smoothly from a black triangular A-pillar "shark-fin" corner (`X ∈ [0.35, 0.49] m, Y ∈ [0.82, 0.90] m`) up along the arched roof rail (`Y_peak = 1.135 m` at `X = -0.38 m`) and curling tightly around the rounded rear tip at `(X = -0.785 m, Y = 0.895 m)`.
  - Lower window beltline rises gently rearward from `Y = 0.820 m` at `X = +0.42 m` to `Y = 0.855 m` at `X = -0.72 m`.
- **Hidden Exterior Door Handles (ZERO Door-Skin Handle!):**
  - OEM parts `FD14-58-410F` (RH) / `FD14-59-410F` (LH) and black frame trim `F100-56-870A` integrate the vertical satin-black pull handle and circular chrome key cylinder **directly into the pointed trailing corner of the black side-window frame** (`X ∈ [-0.805, -0.730] m`, `Y ∈ [0.858, 0.965] m`, `|z| ≈ 0.675–0.715 m`).
  - The painted door skin (`X ∈ [-0.78, +0.45] m`, `Y ∈ [0.16, 0.84] m`) is **100% smooth and uninterrupted** — zero door-skin handle, zero beltline rub strip.
- **C-Pillar Sail Contour:** Smoothly widens aft of the teardrop window tip (`X = -0.80 m`) into the muscular fastback sail bridging the roof rear crown down into the rear haunch shoulder, wrapping around the bubble hatch glass perimeter.

### 3.2 Sculpted 3D Front Fender Extraction Vents, Repeaters & Spirit R Badges

- **Front Fender Extraction Vent (verified on [`SPIRIT R Type A (9)`](https://upload.wikimedia.org/wikipedia/commons/1/10/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%289%29.jpg) & [`(3)`](https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg)):**
  - Located directly behind the lower-rear quadrant of the front wheel arch: `X ∈ [+0.605, +0.765] m` (`160 mm` long), `Y ∈ [0.295, 0.485] m` (`190 mm` tall), `|z| ≈ 0.845 → 0.790 m` recessed inward.
  - **Exact 3D shape (NOT a flat black box with a bar!):** A sculpted **body-colored concave C-scoop** recessed smoothly `~45 mm` into the fender flank; its trailing edge ramps smoothly back flush with the fender skin toward the front door shut line, while its **leading (`+X`) vertical wall opens into a curved dark shaded extraction throat** (`~32 mm` wide, `mat::Trim`) venting front wheel-well air pressure. A soft sculpted body-colored lip frames the upper and lower arcs of the C-scoop.
- **JDM Series 8 Oval Amber Side Repeater Lamps:**
  - Standard on all JDM fenders (`F100-52-111F` RH / `F100-52-211F` LH; [RX7Club OEM Fender Part Numbers](https://rx7club.com/3rd-generation-specific-1993-2002-16/oem-fender-part-numbers-side-marker-hole-1133363)).
  - Horizontal **smooth amber oval capsule** (`78 mm L × 24 mm H`, protruding `9 mm`) mounted directly above the extraction vent at `X = +0.710 m, Y = 0.565 m, |z| = 0.858 m`.
- **Spirit R Fender Badges (`F151-51-711`):**
  - Small inverted **rotary-triangle shield** (`42 mm W × 46 mm H`, black background, silver border, red `R` and white `SPIRIT` lettering) mounted strictly aft of the amber repeater at `X = +0.585 m, Y = 0.562 m, |z| = 0.848 m` (just ahead of the front door shut line).
- **Rear Bumper Side Reflectors:**
  - Slim horizontal **red oval reflector** (`108 mm L × 24 mm H`, white/chrome thin border bezel) on the rear bumper flank behind the rear wheel arch at `X = -1.805 m, Y = 0.455 m, |z| = 0.810 m`.

### 3.3 Wing Mirrors, Left-Side Fuel Filler Door, Wipers & Washers

- **Sculpted Teardrop Wing Mirrors (verified on [`SPIRIT R Type A (6)`](https://upload.wikimedia.org/wikipedia/commons/9/92/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%286%29.jpg) & [front view](https://upload.wikimedia.org/wikipedia/commons/1/1b/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg)):**
  - Mounted on the **painted upper door skin** just below and slightly aft of the black A-pillar shark-fin triangle (stalk base at `X = +0.345 m, Y = 0.795 m, |z| = 0.780 m`), **NOT** on the black glass triangle.
  - Smooth egg/teardrop body-colored aerodynamic housing (`168 mm` outboard span × `102 mm` tall × `132 mm` deep, outer tip at `|z| = 0.975 m, X = +0.265 m, Y = 0.865 m`), sweeping cleanly up and outward from a curved body-colored stalk with a hairline circular fold-pivot seam collar (`~2 mm` above door base) and recessed dark mirror glass (`mat::Chrome` tinted slight blue-silver) facing `-X`.
- **Left-Side (`-Z`) Fuel Filler Door (`FD01-42-41X`):**
  - **LEFT side (`-Z`) ONLY** — strictly absent on the right (`+Z`) quarter panel ([RX7Club OEM Fuel Lid `FD01-42-41X`](https://rx7club.com/market/1173580); verified on [`SPIRIT R Type A (3)`](https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg) and [`(4)`](https://upload.wikimedia.org/wikipedia/commons/a/a2/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%284%29.jpg)).
  - Flush **near-perfect circle** (`Ø 148 mm`, radius `0.074 m`) centered high on the left rear haunch directly aft of the rear wheel arch at `X = -1.665 m, Y = 0.625 m, Z = -0.838 m`, defined by a crisp `1.8 mm` recessed circular shut line (zero external finger notch — cable-released from cabin).
- **Wipers, Cowl Grille & Washer Nozzles:**
  - **Twin parked JDM RHD front wipers:** Pivot stalks mounted in the recessed satin-black louvered cowl trough (`X = +0.58 m, Y = 0.795 m`) at `Z = +0.44 m` (driver right) and `Z = -0.04 m` (center-left); arms and slim `500 mm` blades park sweeping **left (`-Z`)** nearly horizontally along the windshield lower ceramic frit (`Y ≈ 0.815 m`).
  - **Hood washer nozzles (`FD01-67-510`):** Two small body-colored teardrop nubs (`18 × 12 × 7 mm`) on the trailing hood at `X = +0.720 m, Y = 0.800 m, Z = ±0.340 m`.
  - **JDM rear hatch wiper:** Standard on JDM FD3S Spirit R / Type RS (verified on [`SPIRIT R Type A (5)`](https://upload.wikimedia.org/wikipedia/commons/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg) & [`(4)`](https://upload.wikimedia.org/wikipedia/commons/a/a2/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%284%29.jpg)). Pivot boss emerges through the **left (`-Z`) rear deck** directly below the hatch glass at `(X = -1.785 m, Y = 0.832 m, Z = -0.425 m)` with a slim black arm + `420 mm` blade parked pointing diagonally **upward-inboard** across the left lower quadrant of the hatch glass (tip around `X = -1.48 m, Y = 0.99 m, Z = -0.35 m`). Accompanied by a tiny black rear washer nozzle centered on the trailing roof header (`X = -0.84 m, Y = 1.198 m, Z = 0.0 m`, `FD03-67-510`).

### 3.4 Complete Panel Shut-Line Map (`(X, Y, Z)` Trajectories)

Real automotive bodies owe much of their photorealism to precise `2.0–3.5 mm` panel gaps with subtly rounded micro-bevels catching specular highlights along both edges. Map these exact curves both geometrically (patch boundaries) and via `fwidth()`-filtered MSL crevice/bevel evaluation (Section 7.2):

| Panel Seam | Exact Car-Local `(X, Y, Z)` Trajectory | Visual Signature |
|---|---|---|
| **Front bumper-to-fender / hood** | Transverse arc across nose at `X ≈ 1.84 m` (`Z ∈ [-0.425, +0.425]`), jogging behind pop-up lid corners and sweeping smoothly down-aft from `(1.79, 0.618, ±0.645)` to the front wheel arch at `(1.54, 0.495, ±0.855)`. | Clean horizontal/swept urethane-to-steel joint. |
| **Hood outer seams** | Straight longitudinal seams flanking pop-up lids at `|z| = 0.425 → 0.405 m` (`X = 1.84 → 1.47 m`), then curving **outboard** along the upper fender shoulder to `(0.62, 0.812, ±0.695)` (matches Bodyshop Manual p. 18 `A–A' = 1,400 mm`). | Signature FD3S wrap-around clamshell-style hood seam curving outside the A-pillar base! |
| **Pop-up headlight lids** | Rounded D-trapezoid per side: rear `X = 1.470 m`, inboard `|z| = 0.405..0.425 m`, front-outer corner radius `R = 85 mm` reaching `(1.840, ±0.425)` and `(1.795, ±0.645)`. | Must stay crisp even when lids are closed. |
| **Front door shut line** | Drops steeply from cowl corner `(0.58, 0.812, ±0.81)` down behind the front fender vent, jogging slightly forward around the lower vent tail `(0.51, 0.46, ±0.835)` and curving softly down to the sill at `(0.48, 0.165, ±0.79)`. | Passes tightly behind the Spirit R badge & concave C-scoop. |
| **Rear door shut line** | **Iconic sweeping forward arc!** Starts at rear tip of teardrop window `(-0.79, 0.86, ±0.76)`, sweeps smoothly down **and forward** across the Coke-bottle haunch through `(-0.73, 0.56, ±0.835)` down to the lower sill at `(-0.48, 0.21, ±0.79)`! | Never vertical — curves forward ~310 mm from belt to sill! |
| **Door lower sill cut** | Horizontal seam along rocker at `Y = 0.205 m` (`X ∈ [-0.48, +0.48] m`). | Separates door skin from painted rocker panel. |
| **Rear hatch shut line** | Runs parallel to the bubble hatch glass perimeter (`~22 mm` outboard in painted deck), then drops vertically around the rear deck lip above the taillight garnish at `X = -2.02 m` (`|z| <= 0.64 m`). | Clean framing of the liftback glass & wing deck. |
| **Rear bumper seam** | Runs horizontally beneath the outer taillight wrap at `Y = 0.605 m` from `X = -1.96 m` forward to the rear wheel arch at `(X = -1.55, Y = 0.495, |z| = 0.865)`. | Tight horizontal joint below the Kouki bar. |
| **Left fuel door circle** | Circle radius `0.074 m` centered at `(-1.665, 0.625, -0.838)` projected onto left quarter surface (`Z < 0` only). | Pure circle, left side only. |

---

## 4. Kouki (1996–2002) Rear Fascia, Taillights, Series 8 Wing & Exhaust

### 4.1 Full-Width Curved Smoked-Acrylic Kouki Taillight Bar (`KOITO 220-61859`)

Calibrated directly to the `330 × 165 mm` JDM rear plate in [`SPIRIT R Type A (5)`](https://upload.wikimedia.org/wikipedia/commons/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg) (`620 px/m`, matching [RX7Club physical circle measurements](https://rx7club.com/3rd-generation-specific-1993-2002-16/99-spec-tail-light-circle-diameters-111342) within **0.8 mm**!):

- **Outer Smoked-Black Acrylic "Telephone-Handset" Silhouette:**
  - Total width: `1,410 mm` (`|z| <= 0.705 m`), curving smoothly forward around the rear quarter corners from `X = -2.085 m` at `Z = 0` to `X = -1.870 m` at `|z| = 0.750 m` (true continuous wrap — zero sharp box edges).
  - **Center garnish bridge (`|z| <= 0.365 m`):** Slim smoked-black gloss acrylic bar (`Y ∈ [0.715, 0.768] m`, height `53 mm`) housing the recessed **center high-mounted stop lamp (CHMSL)** (`315 mm` wide, `|z| <= 0.157 m`, `Y ∈ [0.735, 0.752] m`, `mat::Chmsl`).
  - **Outer lamp pods (`|z| ∈ [0.398, 0.705] m`):** Flair gracefully downward via an S-curve fillet from the center bridge down to `Y = 0.618 m` (`150 mm` tall), with generously rounded outer semicircular ends (`R ≈ 72 mm`).
- **Three Circular 3D Internal Reflector Buckets Per Side (`Y_center = 0.685 m`):**
  1. **Inner red tail/brake circle:** Center `|z| = 0.457 m`, diameter **`80 mm`** (`r = 0.040 m`), `mat::Taillight`.
  2. **Middle red tail/brake circle:** Center `|z| = 0.544 m`, diameter **`80 mm`** (`r = 0.040 m`), `mat::Taillight` (separated from inner & outer by thin dark internal vertical divider ribs).
  3. **Outer amber turn-signal circle:** Center `|z| = 0.626 m`, diameter **`75 mm`** (`r = 0.0375 m`), warm deep amber acrylic (linear RGB `(0.72, 0.24, 0.01)`), curving slightly forward along the outer corner wrap.
  - **Optical character (verified on close-up [`SPIRIT R Type A (8)`](https://upload.wikimedia.org/wikipedia/commons/9/91/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%288%29.jpg)):** Each circular bucket sits recessed `~22 mm` behind the glossy dark-smoked outer acrylic cover (`mat::GlossTrim`) with a fine **rectangular pillow-grid micro-lens texture** + radial parabolic reflector hot-spot inside each circle (Section 7.2).
  - **Repo sync note (`tests/test_meshgen.cpp:141`):** The existing test asserts `CHECK(max_tail_abs_z < 0.52f)` (written for the old narrow flat taillight strip). With true OEM Kouki lamp centers, the middle red lamp extends to `|z| = 0.544 + 0.040 = 0.584 m`. Either update `test_meshgen.cpp:141` to `< 0.60f` (strictly inboard of the `0.626 m` outer amber center!) or document the test update alongside `meshgen.cpp` changes.

### 4.2 Rear Badges, JDM License Pocket, Lower Bumper Capsules & Twin Exhaust

- **Series 8 Rear Badge Layout (verified on [`SPIRIT R Type A (5)`](https://upload.wikimedia.org/wikipedia/commons/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg) & [RX7Club '99-Spec Badge Measurements](https://www.rx7club.com/3rd-generation-specific-1993-2002-16/placement-99-spec-emblems-1168612/)):**
  - **Center (`Z = 0`):** Chrome 3D **Mazda Flying-M** (`76 mm` wide × `60 mm` tall, centered at `Y = 0.655 m`, `X = -2.098 m`, `mat::Chrome`) mounted directly above the flush circular chrome **hatch lock keyhole** (`Ø 22 mm` at `Y = 0.598 m, Z = 0`).
  - **Left side (`-Z`):** Chrome **`RX-7`** script emblem (`~112 mm` wide × `18 mm` tall, centered at `Z = -0.335 m`, `Y = 0.646 m` — inboard edge `~180–185 mm` from Flying-M edge, `~50 mm` below the taillight shut line).
  - **Right side (`+Z`):** Chrome lowercase **`mazda`** emblem (`~108 mm` wide × `20 mm` tall, centered at `Z = +0.343 m`, `Y = 0.646 m`, symmetric with `RX-7`).
- **Recessed Trapezoidal JDM License Plate Pocket:**
  - Centered at `Z = 0`, width `360 mm` at top tapering to `340 mm` at bottom (`|z| <= 0.180 m`), height `185 mm` (`Y ∈ [0.215, 0.400] m`), recessed `55 mm` forward (`X = -2.135 → -2.080 m`) with an overhanging upper lip housing two small warm-white downward plate-illumination lenses.
  - Houses a **`330 × 165 mm`** JDM plate (`|z| <= 0.165 m, Y ∈ [0.220, 0.385] m`) centered symmetrically at `Z = 0` (`±2 mm`).
  - **Repo sync note (`tests/test_meshgen.cpp:198`):** Existing plate-centering test scans `v.px < -2.155f && v.py > 0.42f && v.py < 0.52f` (from the old raised flat bumper plate). Moving the plate to the true recessed OEM JDM bumper pocket (`Y ∈ [0.220, 0.385] m`, `X ≈ -2.085 m`) requires updating the bounding box filter in `test_meshgen.cpp:198` to match!
- **Outboard Combined Lower Bumper Lamps (Reverse + Reflector Stadium Pods):**
  - Mounted far outboard on the lower bumper face at **`|z| ∈ [0.429, 0.648] m`** (`219 mm` wide × `36 mm` tall, `Y_center = 0.382 m`, following the curved bumper wrap, slightly angled upward outboard from `Y = 0.368` inboard to `Y = 0.397` outboard).
  - Each single sleek red-rimmed stadium capsule is split internally: **inner ~1/3 (`|z| ∈ [0.435, 0.512] m`) = clear/white fluted reverse lamp (`mat::ReverseLamp`)**, **outer ~2/3 (`|z| ∈ [0.515, 0.642] m`) = crimson reflex reflector**!
- **Clean Tucked Lower Valence & Right-Side Twin Exhaust:**
  - Smooth body-colored bumper rolls cleanly inward under the rear (`Y = 0.215 → 0.195 m`) with **zero aftermarket diffuser fins**.
  - On the **right side (`+Z`) ONLY** (`Z ∈ [+0.385, +0.580] m`), a neat arched cutout rises to `Y = 0.295 m` framing the **twin side-by-side rolled slant-cut stainless steel exhaust tips**:
    - Tip centers: `Z = +0.445 m` and `Z = +0.525 m` (`80 mm` center-to-center pitch), `Y = 0.252 m`.
    - Outer tip diameter: **`76 mm`** (`r = 0.038 m`), rolled lip thickness `4 mm` (`mat::Chrome`), inner blackened soot throat (`mat::Trim`), subtle `~10°` top-forward slant cut terminating at `X = -2.160 m` (`17.5 mm` beyond rear bumper apex — inside `-2.18 m` bound).
    - Recessed satin-stainless oval muffler canister (`~0.38 m` wide × `0.17 m` tall, `mat::Metal`) faintly visible tucked behind the valence (`X = -1.92 m, Y = 0.24 m, Z = +0.47 m`).

### 4.3 Series 8 / Spirit R 4-Step Adjustable Rear Wing

Introduced in December 1998 for Series 8 Type RS / RZ and carried over to Spirit R ([Mazda 1998/12/15 Press Release](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html); [Technical Release `rx7.net.nz`](http://rx7.net.nz/newrx7.htm)):
- **Aerodynamic spec:** 4 selectable blade pitch angles — **`1° / 5° / 10° / 14.5°`** — shifting rear lift coefficient $C_{Lr}$ from `0.000` (flat `1°`) down to **`-0.075`** (max downforce `14.5°`). Model at the aggressive factory **Step 3 (`10°`)** or **Step 2 (`5°`)** pitch.
- **Forward-Swept Sculpted Teardrop Boot Pedestals:**
  - Sit flush on the rear hatch deck at `|z| ∈ [0.475, 0.640] m`, spanning longitudinally from a pointed teardrop leading toe at `X = -1.720 m, Y = 0.822 m` back to `X = -2.065 m, Y = 0.778 m` (`345 mm` footprint length).
  - Top/inner surface features a distinctive **elongated concave scoop/hollow** (clearly visible in [`SPIRIT R Type A (5)`](https://upload.wikimedia.org/wikipedia/commons/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg)) as the outer flank curves organically upward without a sharp seam into the **sculpted wrap-around outer endplates**.
- **Contoured Wrap-Around Endplates:**
  - Total endplate outer span: **`1,280 mm`** (`|z| = 0.640 m`), rising smoothly to `Y = 0.968 m` (`~185 mm` above rear deck), extending rearward to `X = -2.105 m` (strictly inside `-2.1425 m` rear bumper plane).
  - Thick rounded aerodynamic rim (`~22 mm` lip thickness) with a recessed inner circular/oval adjustment cover pocket on the inboard face where the blade bolts in.
- **Arched Cambered Airfoil Blade:**
  - Span between endplates: **`1,155 mm`** (`|z| <= 0.577 m`), chord `~155 mm`, thickness `~22 mm`, cambered inverted-wing cross-section (`NACA-like` flat-convex top, steeper curved underside) with a subtle gentle upward arch (`+12 mm` higher at `Z = 0`, `Y_top ≈ 0.925 m` at `X = -1.97 m`), finished with a crisp trailing **wicker / Gurney lip** along the rear edge (`X ≈ -2.055 m`).

---

## 5. Spirit R 17″ Forged BBS Wheels, Bridgestone Tires & 314 mm Brakes

### 5.1 Spirit R OEM Forged BBS Cross-Spoke (Y-Spoke) Wheels vs. Type RS 5-Spoke

> **Important Part-Number Clarification:** Primary BBS Japan product catalogs and authentic JDM Spirit R wheel auction/for-sale archives confirm that the OEM 17″ forged Spirit R wheels are **BBS `RG384`** (`17×8.0J +50`, Front) and **BBS `RG385`** (`17×8.5J +50`, Rear) in Gun Metallic (Spirit R Type A), or **`RG378` / `RG379`** in Diamond Silver (Type B / Type C) ([Bring a Trailer Spirit R BBS RG384/RG385](https://bringatrailer.com/listing/wheels-250), [BaT RG384/RG385 Gunmetal Set](https://bringatrailer.com/listing/wheels-271), [Yahoo Japan Auctions Spirit R RG384/RG385](https://yahoo.aleado.com/lot?auctionID=j1112836054)). The number `RG357` in BBS Japan's catalog belongs to a 15×6.5 4×100 Mazda Roadster (Miata) wheel, not the FD3S. Structurally, `RG384`/`RG385` share the 1-piece die-forged aluminum cross-spoke architecture of the [BBS Japan RG-R](https://bbs-japan.co.jp/en/products/1266) (see also [BBS Japan FD3S fitment](https://bbs-japan.co.jp/en/products/category/vehicle/MAZDA/FD3S::2526)).

| Specification | Spirit R OEM Forged BBS (`RG384` / `RG385`) | Type RS OEM 5-Spoke (Jan 1999–2002) |
|---|---|---|
| Size & Offset | **F: `17×8.0JJ +50`** / **R: `17×8.5JJ +50`** | **F: `17×8.0JJ +50`** / **R: `17×8.5JJ +50`** |
| Bolt Pattern & Bore | **`5 × 114.3 mm` PCD**, **`67.1 mm`** center bore | `5 × 114.3 mm` PCD, `67.1 mm` center bore |
| Spoke Architecture | **8 Y-spokes (= 16 split spokes)** — 8 paired V/Y forks radiating from a compact recessed central hub bowl, diverging cleanly at $r \approx 0.088\text{ m}$ to 16 evenly-spaced rim-barrel landings (`22.5°` pitch at lip) | 5 sculpted twin-edged solid spokes (clean 5-star layout, silver painted) |
| Rim Lip & Barrel | **Multi-step machined outer lip** (`~26 mm` bright-cut step on F, `~32 mm` slightly deeper step on R), bead-seat radius `0.2159 m`, outer flange `0.231 m`, inner barrel clearance radius **`0.193 m`** (`386 mm` ID). Small cast `FORGED` / `BBS` pads on rim well flats. | Single smooth painted flange lip, identical `0.193 m` inner barrel clearance for 17″ brakes |
| Hub & Center Cap | Deeply recessed circular hub (`r = 0.072 m`) with **5 deep lug wells** (`r_bcd = 0.05715 m`, hex chrome lug nuts) alternating with **5 small circular weight-saving dimples** (`r = 0.057 m`, $36^\circ$ offset); flush **black circular center cap (`Ø 56 mm`) with raised chrome Mazda Flying-M emblem** (verified on [`SPIRIT R Type A (9)`](https://upload.wikimedia.org/wikipedia/commons/1/10/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%289%29.jpg)). | Flush silver center cap with chrome Mazda Flying-M emblem |
| Finish | **Gun Metallic** (Type A, linear RGB `(0.26, 0.27, 0.29)`, bright machined outer rim flange `mat::Chrome`) / **Diamond Silver** (Type B/C, linear RGB `(0.58, 0.60, 0.63)`) | Bright metallic silver |

**Procedural BBS 8-Y-Spoke Generator Math (C++26):**
- For each pair index $k \in \{0, \dots, 7\}$, base azimuth $\theta_k = \frac{2\pi k}{8}$.
- Each pair splits into two slender rectangular-chamfered arms ($s \in \{-1, +1\}$) starting from a shared hub bridge at $(r_0 = 0.068\text{ m},\; \theta_k + s \cdot 0.095\text{ rad},\; z = z_{\text{hub}})$, curving slightly outboard in $z$ to clear the 4-piston caliper (minimum caliper axial clearance $\ge 40\text{ mm}$ per [BBS Japan FD3S fitment note](https://rx7club.com/suspension-wheels-tires-brakes-20/bbs-rg-r-follow-up-222753/page2)) at mid-span $(r_1 = 0.132\text{ m},\; \theta_k + s \cdot 0.140\text{ rad})$, and landing crisply inside the stepped lip pocket at $(r_2 = 0.204\text{ m},\; \theta_k + s \cdot 0.196\text{ rad})$ (`0.196 rad = 11.25°`, making all 16 spoke tips uniformly spaced at $22.5^\circ$ around the rim!).
- Model each arm as an 8-quad tapered I/U-section loft (`12 mm` wide at hub $\to$ `9.5 mm` at rim, `11 mm` axial depth with subtle concave face groove).

### 5.2 Staggered Bridgestone Potenza S-07 Tires & Full-Lock (`±0.72 rad`) Clearance Math

Factory Spirit R / Type RS / RZ tires ([Mazda 2002/03/25 Spirit R PR](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html), [Miki Press](https://mikipress.com/wp/wp-content/uploads/2022/07/746.pdf)):
- **Front:** Bridgestone Potenza S-07 **`235/45ZR17`** — width `0.235 m`, sidewall `105.75 mm`, nominal OD `643.3 mm` ($R = 0.32165\text{ m}$, matching `physics/` `wheel_radius = 0.320 m` within `+1.65 mm`).
- **Rear:** Bridgestone Potenza S-07 **`255/40ZR17`** — width `0.255 m`, sidewall `102.0 mm`, nominal OD `635.8 mm` ($R = 0.31790\text{ m}$, within `-2.10 mm` of `0.320 m`).
- **Sidewall & Tread Profile:** Build each tire as a 44-segment × 12-ring smooth revolution with a subtle **rim-protector bead ridge** at $r = 0.228\text{ m}$, a **gently rounded ballooned sidewall** peaking at $\pm \frac{W}{2}$ around $r = 0.272\text{ m}$, a crisp chamfered **directional shoulder** ($r = 0.305 \to 0.318\text{ m}$), and a slightly crowned tread face peaking at $R = 0.320\text{ m}$ at $z = 0$ (matching `test_meshgen.cpp:89-91`).

**Verified Full-Lock (`±0.72 rad` = `±41.25°`) Front Swept-Envelope Clearance:**
Computed over the exact rigid transform `translate(+1.2125, 0.320, ±0.730) * rotate_y(θ)` for $\theta \in [-0.72, +0.72]\text{ rad}$, $R_{\text{env}} = 0.322\text{ m}$, $W_F = 0.235\text{ m}$:
- **Minimum inboard $|z|$ reached by steered front tire:** **`0.4293 m`** (vs. `0.6125 m` straight).
- **Maximum outboard $|z|$ reached at full lock:** `1.0307 m` (pokes past `0.880 m` fender lip as on a real high-angle drift car).
- **Maximum longitudinal reach $|x - x_f|$ across all steer angles:** $\sqrt{0.322^2 + 0.1175^2} = \mathbf{0.3428\text{ m}}$ (achieved at $\theta = 20.05^\circ$; at full lock $\pm 0.72\text{ rad}$, $|x - x_f| = 0.3196\text{ m}$).
- **Required inner wheel-well geometry (`mat::Trim`):**
  - Front inner vertical tub wall at **`|z| = 0.395 m`** $\implies$ **`34.3 mm` clearance** at full lock (exceeding `test_meshgen.cpp:191`'s `> 15 mm` AND `> 0.35 m` invariants!).
  - Front wheel-arch outer lip cutout radius: **`R_arch = 0.358 m`** centered at `(+1.2125, 0.320)` (`38 mm` static radial gap — matches OEM `35–42 mm` fender gap), with the inner wheel-well dome expanding to `R_well = 0.368 m` (`>= 25 mm` radial clearance at every steer angle).
  - Rear (`255/40ZR17`, zero steer): inner sidewall at `|z| = 0.6025 m`, outer sidewall at `|z| = 0.8575 m` (`22.5 mm` flush tuck inside `0.880 m` rear haunch lip); place rear inner tub wall at **`|z| = 0.565 m`** (`37.5 mm` clearance) and rear arch lip radius **`0.356 m`**.

### 5.3 314 mm Cross-Drilled Ventilated Rotors & Red 4-Piston Calipers

From [Mazda 1998/12/15 Technical Release (`rx7.net.nz`)](http://rx7.net.nz/newrx7.htm) and [Mazda 2002/03/25 Spirit R PR](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html):
- **Rotors (`mat::BrakeRotor`):** 17″ RS / RZ / Spirit R ventilated cast-iron discs — **Front: `314 mm` Ø × `32 mm` thick** (`R = 0.157 m`, friction sweep `r ∈ [0.095, 0.155] m`, central gunmetal-black aluminum/iron hat `r <= 0.088 m`); **Rear: `314 mm` Ø × `20 mm` thick** (`R = 0.157 m`, larger drum-in-hat parking brake bell `r <= 0.096 m`). Spirit R Type A & B rotors are **factory cross-drilled** (curved radial arcs of 3–4 cooling holes; Spirit R Type C uses solid-face 314 mm ventilated rotors).
- **Red Painted Calipers (`mat::Caliper`, vivid gloss red linear RGB `(0.58, 0.022, 0.018)`):**
  - **Front:** Opposed **4-piston aluminum monoblock-style** caliper with differential pistons (**`33.9 mm` leading / `38.1 mm` trailing**), mounted **trailing (`-X`, rearward of hub centerline)** spanning $\phi \in [148^\circ, 212^\circ]$ (verified on [`SPIRIT R Type A (9)`](https://upload.wikimedia.org/wikipedia/commons/1/10/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%289%29.jpg) and [`200209 FD3S spirit R`](https://upload.wikimedia.org/wikipedia/commons/3/38/200209_FD3S_spirit_R.jpg)), featuring sculpted outer bridge ribs, dual circular piston bosses, and raised silver-white **`MAZDA`** lettering along the outer bridge spine.
  - **Rear:** Single-piston sliding red caliper (`34.9 mm` piston), mounted **leading (`+X`, forward of rear hub)** spanning $\phi \in [-24^\circ, +24^\circ]$ (verified on [`SPIRIT R Type A (3)`](https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg)!).
  - **Barrel Clearance Invariant (`test_meshgen.cpp:109`):** Outer radial extent strictly **`<= 0.180 m`** (`< 0.185 m` test limit and `13 mm` clear inside the `0.193 m` BBS forged inner barrel).

---

## 6. JDM RHD (`+Z`) Cockpit Interior Visible Through Curved Fresnel Glass

Because the FD3S has a wide low windshield (`1,302 mm` cowl) and a huge transparent fastback bubble hatch, the cockpit silhouette — especially the **two tall red Recaro buckets with exposed carbon-Kevlar shells** and the **wrap-around driver-angled RHD dash** — is immediately visible from almost every camera angle (verified on [`SPIRIT R Type A` front](https://upload.wikimedia.org/wikipedia/commons/1/1b/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg), [rear `(5)`](https://upload.wikimedia.org/wikipedia/commons/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg), [side `(3)`](https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg), and [`Instrument_panel_of_RX-7_sprt_R.jpg`](https://upload.wikimedia.org/wikipedia/commons/b/b6/Instrument_panel_of_RX-7_sprt_R.jpg)).

| Interior Assembly | Car-Local `(X, Y, Z)` Coordinates & Dimensions | Authentic Spirit R Type A Detail |
|---|---|---|
| **Wrap-around RHD Dashboard** | `X ∈ [+0.16, +0.58] m`, `Y ∈ [0.56, 0.84] m`, `Z ∈ [-0.66, +0.66] m` | Iconic FD3S "fighter-jet" soft-textured matte black dash (`mat::Trim`) curving seamlessly from the driver (`+Z`) door card around the binnacle and into the high center console, angling ~12° toward the right-side driver. |
| **Domed 5-Gauge Instrument Hood** | `X ∈ [+0.20, +0.46] m`, `Y ∈ [0.74, 0.865] m`, `Z ∈ [+0.16, +0.54] m` | Smooth semicircular dome over 5 circular dials: **central 9,000 rpm tachometer** (6-o'clock zero start, 8,000 rpm redline, Spirit R logo), right 180 km/h speedo, 3 left aux dials (boost/coolant/fuel). Spirit R features **white/silver-cream gauge faces with thin chrome trim rings** ([Mazda 2002 PR](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html)). |
| **370 mm Nardi 3-Spoke Steering Wheel** | Center `(X = +0.06 m, Y = 0.725 m, Z = +0.355 m)`, diameter **`0.370 m`** (`r = 0.185 m`), tilted `~22°` back toward driver | Perforated black leather rim (`26 mm` grip section) with subtle red inner stitching accent, 3 tapered metallic-black spokes (at 3, 6, 9 o'clock), trapezoidal black airbag hub with small chrome **Mazda Flying-M** center emblem. |
| **High Center Console, Shifter & Handbrake** | Tunnel `X ∈ [-0.55, +0.36] m`, `Y ∈ [0.34, 0.56] m`, `Z ∈ [-0.12, +0.12] m` | High transmission tunnel angled into center HVAC/audio stack (`Soft-touch dark gunmetal Spirit R center panel`, [Mazda 2002 PR](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html)); short black leather-booted 5MT shifter knob at `(+0.02, 0.62, +0.03)` + parallel black handbrake lever at `(-0.18, 0.57, +0.08)` with red stitch accents. |
| **2× Red Recaro Spirit R / RZ Kevlar Bucket Seats (`F104-88-6H0`/`6J0`)** | Seat centers `Z = ±0.355 m`, cushion `X ∈ [-0.48, -0.04] m, Y = 0.30..0.44 m`, sculpted backrest rising from `(-0.46, 0.40)` reclined ~20° up to headrest apex **`(X = -0.66 m, Y = 1.045 m)`** (`W = 0.49 m`) | **Signature Spirit R Type A visual landmark!** Deep-bolstered crimson-red suede/cloth front cushions (linear RGB `(0.42, 0.018, 0.018)`, `mat::Trim`), **exposed golden-black woven carbon-Kevlar composite shell backs** (highly visible through the bubble rear hatch!), and a **single wide rounded-rectangle harness pass-through slot** (`155 × 55 mm`, centered at `Y = 0.905 m`) cut completely through the upper backrest so light passes right through the seat! |
| **Rear 2-Seater Storage Deck & Strut Bar** | Cargo floor `X ∈ [-1.68, -0.78] m`, `Y = 0.48 m`; twin lidded storage bins at `X ∈ [-0.95, -0.72] m, Y = 0.54 m`; rear strut tower bar across `X = -1.18 m, Y = 0.68 m, Z ∈ [-0.45, +0.45] m` | Spirit R Type A is a pure 2-seater with twin dark carpeted rear storage boxes behind the Recaros ([Mazda 2002 PR](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html)) and a brushed metallic rear shock-tower brace visible through the hatch glass. |
| **Interior Rearview Mirror & Door Cards** | Mirror stalk suspended from windshield header at `(X = +0.06 m, Y = 1.115 m, Z = 0.0 m)` (`195 × 52 mm` housing); curved dark interior door panels (`|z| ≈ 0.66..0.72 m`) | Clearly visible silhouetted against the sky/garage ceiling through the windshield ([`SPIRIT R Type A` front](https://upload.wikimedia.org/wikipedia/commons/1/1b/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29.jpg)). |

---

## 7. Procedural Class-A Surfacing (C++26) & Zero-Texture MSL Shader Architecture

### 7.1 Multi-Patch Class-A Surfacing in Pure C++26 (Zero Flat End-Caps, Zero Arch Creases)

Automotive Class-A surfacing requires **$G^2$ curvature continuity** across compound body panels so overhead fluorescent tube reflections flow in uninterrupted liquid ribbons ([Autodesk Alias Class-A Surfacing Guide](https://help.autodesk.com/cloudhelp/2021/ENU/Alias-Tutorials/files/GUID-64611955-D2CC-44F2-98F0-D4F1FE931D8B.htm)). Replacing `meshgen.cpp`'s single 1D cross-section loft with a **decomposed multi-patch bicubic surface architecture** eliminates every flat cap and pinch crease in ~800 lines of clean C++26:

1. **Core Surface Primitive — Tensor-Product Bicubic Bézier & Centripetal Catmull-Rom Patches:**
   - Implement a compact `struct BicubicPatch { std::array<std::array<V3, 4>, 4> cp; };` evaluator returning **exact analytical position $\mathbf{P}(u, v)$ and analytical surface normal $\mathbf{N}(u, v) = \operatorname{normalize}\!\left(\frac{\partial \mathbf{P}}{\partial u} \times \frac{\partial \mathbf{P}}{\partial v}\right)$** via exact cubic Bernstein derivatives (avoiding faceted finite-difference normal jitter!).
   - Guarantee $C^1/G^2$ continuity across panel joints (e.g., nose $\to$ hood $\to$ fender $\to$ door $\to$ rear haunch $\to$ rear bumper) by sharing boundary control polygons and enforcing collinear cross-boundary tangents $\mathbf{P}_{3,j} - \mathbf{P}_{2,j} = \alpha\,(\mathbf{Q}_{1,j} - \mathbf{Q}_{0,j})$ and symmetry zero-slope $\frac{\partial \mathbf{P}}{\partial z}\big|_{z=0} = (0, 0, \neq 0)$ along the vehicle centerline `Z = 0`.
2. **True Curved 3D Nose & Tail Wrap Patches (Eliminates Flat End-Caps):**
   - Parameterize the front bumper and rear bumper in **cylindrical-elliptical wrap coordinates** $(u \in [0, 1]\text{ from } Z=0 \text{ around to the wheel arch},\; v \in [0, 1]\text{ from chin/valence up to hood/taillight})$.
   - At $u = 0$ (`Z = 0`), set tangent $\frac{\partial \mathbf{P}}{\partial u} = (0, 0, +1)$ so left and right mirrored halves join seamlessly with exact forward/rearward normal $(\pm 1, n_y, 0)$ and smooth elliptical horizontal curvature — **zero vertical planar end-cap anywhere on the car**.
   - Carve the **Series 8 pentagonal central mouth** and **twin outer oil-cooler ducts** cleanly by splitting the front bumper into an upper bridge strip, two vertical nose pillars (`|z| ∈ [0.33, 0.44] m`), outer cheeks (`|z| > 0.65 m`), and lower chin bar, then extruding rolled `R = 14 mm` radiused inlet cheeks inward `-0.14 m` into dark recessed heat-exchanger tunnels!
3. **Separate Rolled Circular Wheel-Arch Lip Patches (Eliminates Vertical Arch Creases):**
   - Instead of distorting a longitudinal loft vertically over the wheels, treat each fender as a **topological polar-blended annular patch** around the wheel center $(x_a, y_a) = (\pm 1.2125, 0.320)$:
     - Inner boundary ($r = R_{\text{arch}} = 0.358\text{ m}$, $\phi \in [-0.18\pi, 1.18\pi]$): forms a **crisp circular rolled fender lip** (`18 mm` radius roll curling `22 mm` inward toward the tire) that stitches cleanly to the recessed dark inner wheel-well liner (`|z| = 0.395 m` F / `0.565 m` R).
     - Outer boundary: blends smoothly along radial rays out to the fender shoulder/beltline curve, matching the exact position and analytical normal of the neighboring hood, door, and bumper patches!
   - Result: specular tube highlights arc smoothly around the circular FD3S fender flares with **zero triangular pinching**.
4. **Sculpted 3D Fender C-Scoop Vent & Lofted Curved Greenhouse Pillars:**
   - Carve the front fender trailing-lower quadrant (`X ∈ [0.60, 0.77] m`) cleanly into the recessed **body-colored concave C-scoop** (inward spline depression of `45 mm` tapering to `0 mm` aft, with a separate dark recessed throat mesh inside its leading vertical lip).
   - Build the **A-pillars, B-pillar hidden-handle window frame, and C-pillar sails** as **Frenet/Bishop-frame curved tube/ribbon lofts** directly along the exact 3D compound perimeter curves of the windshield, single frameless teardrop side window, and bubble fastback hatch glass — completely sealing the cabin with zero hairline gaps.
5. **Strict C++26 Warning Hygiene (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror`):**
   - Use `std::size_t` for grid loop indices, explicit `static_cast<float>(i) / static_cast<float>(n)` for parameter ratios (no implicit `size_t → float` narrowing), distinct inner loop variable names (no `-Wshadow`), and guard all `normalize()` calls against zero-length tangents at poles so `test_meshgen.cpp`'s finite / unit-normal / non-degenerate (`area2 > 1e-10`) invariants pass deterministically.

#### Verified Hero-Car Vertex Budget & Performance Envelope

`renderer.cpp` allocates 4 separate wheel buffers (`wheel_buf_[0..3]`) and 4 caliper buffers (`caliper_buf_[0..3]`) using `sizeof(Vertex) == 40` bytes non-indexed triangles (`6` vertices per quad). The tuned tessellation below hits **120,492 rendered vertices (`40,164` triangles)** — squarely inside the `50k–150k` target:

| Component / Buffer | Tessellation Architecture | Vertices | Triangles |
|---|---|---:|---:|
| Hood + twin fender crests + nose crown | Bicubic patch grid `28×16 × 2` | `5,376` | `1,792` |
| Series 8 front bumper + 3D recessed mouth & outer ducts | Curved wrap `24×12 × 2` + 3 recessed tunnels | `4,128` | `1,376` |
| 2-piece urethane chin lip spoiler w/ swept side winglets | Lofted ribbon `36×6` w/ center seam | `1,296` | `432` |
| Front fenders + sculpted 3D concave C-scoop vents | Bicubic `24×14 × 2` + 2× `10×8` recessed C-scoops | `4,992` | `1,664` |
| Doors (Coke-bottle waist) + rocker sills | Bicubic `28×14 × 2` | `4,704` | `1,568` |
| Rear haunches + quarter panels + wrap rear bumper & tucked valence | Bicubic `32×16 × 2` | `6,144` | `2,048` |
| Double-bubble "Aero-Wave" roof + cowl + rear deck | Bicubic `22×16 × 2` | `4,224` | `1,408` |
| 4× rolled circular wheel-arch lips + full-lock-cleared inner wells | `36×4 × 4` lips + `24×5 × 4` inner tubs | `6,336` | `2,112` |
| Lofted A-pillars, B-pillar hidden-handle frames, C-pillar sails | Curved frame lofts (`16×6 + 14×6 + 14×6`) `× 2` | `3,168` | `1,056` |
| Series 8 4-step adjustable rear wing | Cambered airfoil `32×10` + 2× `14×8` pedestals + 2× `20×6` endplates | `4,704` | `1,568` |
| Front flush two-piece combination lamps (L+R) | Curved housings + 4 faceted bowls + clear lenses | `3,216` | `1,072` |
| Kouki rear smoked taillight bar + 6 circular 3D buckets + CHMSL | Curved wrap `36×8` + 6× `18×5` buckets + CHMSL | `5,256` | `1,752` |
| Rear lower bumper stadium lamp capsules + reflectors + plate pocket | 2× stadium pods + side reflectors + 330×165 pocket | `1,992` | `664` |
| Sculpted teardrop wing mirrors + curved stalks + collars (L+R) | `2× (18×10 + 10×6)` | `2,880` | `960` |
| RHD front wipers (2) + rear hatch wiper + cowl + nozzles + emblems | Flying-M ×2, `RX-7`, `mazda`, Spirit R ×2, wipers | `2,400` | `800` |
| Right-side twin 76 mm slant-cut exhaust tips + muffler + floorpan | 2× `20×5` rolled tips + `16×5` muffler + floor | `2,184` | `728` |
| JDM RHD cockpit: wrap-around dash, 5-gauge hood, console, Nardi wheel | Driver-angled cabin assembly | `3,900` | `1,300` |
| 2× Red Recaro Spirit R Kevlar buckets + rear deck + strut bar + mirror | Sculpted shells w/ pass-through slot | `4,800` | `1,600` |
| **Subtotal — `car_body` (`body_buf_`)** | | **`71,700`** | **`23,900`** |
| **Glazing — `car_glass` (`glass_buf_`)** | Windshield `22×12` + 2× teardrop `18×10` + bubble hatch `22×14` | **`5,592`** | **`1,864`** |
| **Pop-up headlight pods (`pod_buf_[0..1]`)** | 2× (curved lid `14×10` + bezel `18×6` + fluted lamp `14×6`) | **`3,984`** | **`1,328`** |
| **4× Staggered BBS RG384/385 + Potenza tires + 314 mm rotors** | Per wheel `8,892` (BBS 8-Y-spoke `4,572` + tire `3,168` + rotor `1,152`) `× 4` | **`35,568`** | **`11,856`** |
| **4× Red 4-piston F / rear brake calipers (`caliper_buf_[0..3]`)** | `912` verts/caliper `× 4` | **`3,648`** | **`1,216`** |
| **TOTAL HERO CAR (GPU Buffers & Per-Frame Rendered)** | **`4.60 MB` @ 40 B/vert · Est. C++26 `-O2` build `< 12 ms`** | **`120,492`** | **`40,164`** |

### 7.2 Zero-Texture MSL Shader Upgrades Using Existing `VOut::local_pos`

Inspection of `games/rx7drift/game/shaders.hpp:36-56` confirms that **`VOut::local_pos` (`o.local_pos = float3(v.pos);`) is already passed from `scene_vs` to `scene_fs`**, alongside `filtered_pulse()`, `fbm_filtered()`, Karis tube area lights ([Karis UE4 SIGGRAPH 2013 v2](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf)), and Filament GGX + clearcoat BRDF ([Google Filament PBR](https://google.github.io/filament/Filament.md.html)). All seven recipes below drop directly into `scene_fs` with **zero vertex format changes** and **zero textures**:

#### 1. `fwidth()`-Filtered Panel Shut Lines with Micro-Bevel Normal Perturbation & Crevice AO (`m == 4`)
Instead of cutting thousands of extra triangles for door/hood/fuel seams, evaluate signed distance $d(p)$ in `local_pos` to each polyline/arc from Section 3.4 (door front/rear arcs, hood seams, bumper cuts, left-only circular fuel lid `length(p.xy - float2(-1.665, 0.625)) - 0.074` gated by `p.z < -0.65`), and apply Inigo Quilez's screen-space derivative filtering ([IQ *Filterable Procedurals*](https://iquilezles.org/articles/filterableprocedurals/)):
```metal
// Given signed distance d (meters) to nearest panel gap & local gradient direction g_dir (world/local):
float fw   = max(fwidth(d), 0.0006);
float gap  = 1.0 - smoothstep(0.0011 - fw, 0.0014 + fw, abs(d));   // crisp 2.5 mm dark shut line
// Micro-bevel normal roll: edges within +/-5 mm bend gently inward into the seam so overhead tubes glint!
float bev_zone = smoothstep(0.0012, 0.0022, abs(d)) * (1.0 - smoothstep(0.0022, 0.0065, abs(d)));
float bevel_sign = (d >= 0.0) ? -1.0 : 1.0;
N = normalize(N + bevel_sign * g_world * (0.22 * bev_zone * (1.0 - smoothstep(0.003, 0.010, fw))));
// Soft crevice AO hugging the seam + deep black interior gap:
float seam_ao = 1.0 - 0.25 * (1.0 - smoothstep(0.0015, 0.012, abs(d)));
base = mix(base * seam_ao, float3(0.006, 0.007, 0.008), gap);
clearcoat *= (1.0 - gap);
```

#### 2. Micro-Flake Metallic / Mica Paint & Metallic Flop (`m == 4`)
Following [Günther et al. VMV 2005 *Efficient Acquisition and Realistic Rendering of Car Paint*](https://sci.utah.edu/~wald/Publications/2005/CarPaint/carpaint.pdf) and [Filament Clearcoat](https://google.github.io/filament/Filament.md.html):
- **Angle-dependent metallic flop (two-tone base coat):** Modulate diffuse/metallic base with `ndv` so Titanium Grey Metallic, Vintage Red, and Innocent Blue Mica deepen toward shadowed grazing angles (`base *= mix(0.62, 1.08, pow(ndv, 0.65))` scaled by `fu.paint_color.w`).
- **Anti-aliased triplanar micro-flake sparkle:** Hash `floor(in.local_pos * 1850.0)` (0.54 mm flake pitch) into a tiny jittered flake normal `N_flake = normalize(N + 0.11 * flake_rnd)`. Fade flake variance smoothly to `0.0` as pixel footprint `length(fwidth(in.local_pos * 1850.0))` exceeds `0.45` so distant views never shimmer, while close-up orbit shots catch crisp sparkling metallic pinpoints under the fluorescent tubes! Add Spirit R factory paint **`TITANIUM GREY`** (`linear RGB (0.205, 0.202, 0.194)`, `metallic = 0.58`) to `kFactoryPaints` in `main.cpp:473`.

#### 3. Analytical Car Self-AO (`m == 4, 14, 15`)
Compute cheap, closed-form ambient occlusion in car-local space (`p = in.local_pos`) to ground every recessed surface in the single-pass renderer without shadow maps:
- **Under-wing deck shadow:** Gaussian/box lobe over `p.x ∈ [-2.08, -1.70], |p.z| < 0.62, p.y ∈ [0.75, 0.90]` darkening the rear deck beneath the cambered airfoil by up to `38%`.
- **Wheel-arch cavity occlusion:** Smooth radial falloff near both axles `hypot(p.x - (±1.2125), p.y - 0.320) < 0.385` when `|p.z| < 0.855`, darkening inner fender lip returns & liners by up to `65%`.
- **Lower rocker & under-bumper skirt bounce occlusion:** `smoothstep(0.13, 0.32, p.y)` blended with `saturate(N.y * 0.5 + 0.5)` so downward-facing sills and tucked rear valence naturally read darker.
- **Front intake & fender C-scoop pocket depth AO:** Smooth inward ramp along recessed tunnel depth (`smoothstep(1.90, 2.04, p.x)` inside nose apertures; `smoothstep(0.79, 0.85, abs(p.z))` inside fender C-scoop).

#### 4. Kouki Pillow-Grid / Fresnel Taillight Optics (`m == 8, 15`) & Fluted Headlamps (`m == 18`)
- **Kouki circular lamps (`m == 8`):** Compute local radial/cartesian offset `(du, dv)` from the nearest lamp center `(|z| ∈ {0.457, 0.544, 0.626}, y = 0.685)`. Evaluate a `fwidth()`-filtered fine **rectangular pillow-grid** (`pitch = 4.2 mm`) multiplied by concentric Fresnel ring modulation (`cos(r * 260.0)`) plus a bright central incandescent parabolic core (`exp(-r*r / 0.00055)`) and darker crimson/amber bezel rim at `r → r_lamp`. Modulate intensity cleanly by `fu.params.y` (brake pedal) so tail-lamp running glow shows distinct circular pillow optics while braking erupts into bright glowing crimson rings!
- **Vertically-fluted pop-up headlamp glass (`m == 18`):** In pod-local space, apply `filtered_pulse(in.local_pos.z * 145.0, 0.50)` vertical glass prism flutes + warm halogen central hotspot (`exp(-r2 * 180.0)`), perturbing lens reflection normal slightly along `±Z` when lamps are unlit/raising.

#### 5. Automotive Glazing: Ceramic Frit Border, Dot-Matrix Fade & Rear Defroster Lines (`m == 5`)
- **Visibility of the RHD cockpit:** Lower current `shaders.hpp:488` glass base alpha from `mix(0.64, 0.95, f_glass)` to physically accurate lightly-tinted JDM automotive safety glass: **`mix(0.28, 0.92, f_schlick_scalar(ndv, 0.045))`** (subtle green-blue tint RGB `(0.015, 0.032, 0.030)`). This keeps strong grazing-angle specular reflections of the garage tubes while letting the **red Recaro Kevlar seats, carbon-Kevlar backs, Nardi wheel, and 5-gauge hood** shine crisply through the windshield and bubble hatch!
- **Black ceramic frit perimeter band + dot-matrix sun-visor band:** Compute normalized distance `d_edge` from the glass panel boundary (using `local_pos` projections of the windshield, teardrop side window, and hatch glass outlines): opaque satin-black frit (`alpha = 0.97`, `base = 0.008`) within `28 mm` of glass perimeter, transitioning via a `fwidth()`-filtered halftone dot-matrix band (`28..42 mm`) into clear glass.
- **Rear hatch copper-orange defroster grid:** On the fastback hatch glass (`p.x < -0.92 && p.y > 0.84 && abs(p.z) < 0.52`), draw 13 hairline horizontal copper-brown defroster filaments (`filtered_pulse(p.x * 16.0, 0.035)`) framed by two thin vertical busbars at `|z| = 0.49 m`.

#### 6. Radial-Brushed Anisotropic GGX Brake Rotor (`m == 22`)
Upgrade `shaders.hpp:529-552` from isotropic roughness to true **tangent-frame anisotropic GGX** ([Burley SIGGRAPH 2012 Disney BRDF](https://disneyanimation.com/publications/physically-based-shading-at-disney/), [Filament Anisotropy Eq. 43](https://google.github.io/filament/Filament.md.html)):
- Compute circumferential brush tangent $\mathbf{T} = \operatorname{normalize}(\operatorname{cross}(\mathbf{N},\; \text{radial\_vec}))$ and bitangent $\mathbf{B} = \operatorname{cross}(\mathbf{N}, \mathbf{T})$ in world space from wheel-local `in.local_pos.xy`.
- Set anisotropic roughness $\alpha_t = 0.14$ (tight along the circular lathe-turning direction) and $\alpha_b = 0.46$ (broad radially) in $D_{\text{GGX-Aniso}}(\mathbf{N}, \mathbf{H}, \mathbf{T}, \mathbf{B}, \alpha_t, \alpha_b)$ — producing the unmistakable rotating radial "bowtie" glint across the 314 mm cross-drilled cast-iron face! Keep the 10 curved arcs × 3 `fwidth()`-antialiased cross-drilled cooling holes (`r ∈ [0.105, 0.140] m`, Ø `4.8 mm`) and add subtle chamfered bright metallic hole edges.

#### 7. Bridgestone Potenza S-07 Tire Tread & Sidewall Enhancement (`m == 6`)
Build on `shaders.hpp:489-524`: refine the tread into Potenza S-07's **asymmetric pattern** (4 crisp `filtered_pulse()` circumferential drainage grooves + denser swept outer-shoulder tread blocks vs. finer inner wet-sipes), add subtle `fwidth()`-filtered micro-pebble rubber roughness (`0.52..0.76`) on the sidewall, crisp twin concentric styling rings (`r = 0.236, 0.282 m`), and darken the bead-to-rim-flange contact crease (`r < 0.228 m`) so the bright machined BBS stepped lip pops sharply against matte vulcanized rubber.

---

## 8. Verified Primary Visual Reference Photo URLs (Calibration Set)

All URLs below are direct, unproxied official Mazda press or Wikimedia Commons photographs of 100% factory-stock **Mazda RX-7 FD3S Series 8 / Spirit R Type A (`GF-FD3S`)** vehicles, directly inspected during this specification:

1. **Official Mazda 2002 Press Release Hero Photo (Spirit R Type A, Titanium Grey Metallic, front-3/4):**
   - `https://newsroom.mazda.com/en/publicity/release/2002/200203/0325.jpg` (from [Mazda Official Release 2002/03/25](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html))
   - *Use for:* Factory Titanium Grey paint flop, Spirit R ride height, front fascia balance, BBS Gun Metallic wheel tone.
2. **Front 3/4 View — Hiroshima Mazda Museum Spirit R Type A (`GF-FD3S`):**
   - `https://upload.wikimedia.org/wikipedia/commons/2/2a/Mazda_RX-7_Spirit_R_%28FD3S%29_%28front_three-quarter_view%29_at_Mazda_Museum.jpg`
   - *Use for:* Series 8 pentagonal mouth, twin outer ducts (no fog lamps), 2-piece charcoal urethane chin lip winglets, flush combo lamps, concave body-colored fender C-scoop, twin fender crests dipping down to hood, red 4-piston caliper behind BBS RG384 wheel.
3. **Pure Side Elevation — Mazda Brand Space Osaka Spirit R Type A (`GF-FD3S`):**
   - `https://upload.wikimedia.org/wikipedia/commons/9/94/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%283%29.jpg`
   - *Use for:* Exact asymmetric overhang ratio, single frameless teardrop side window, hidden B-pillar vertical door handle (zero door-skin handle), forward-sweeping rear door shut line, left-side circular fuel door, rear wing pedestal/endplate profile, rear bumper side reflector.
4. **Rear 3/4 Left View — Mazda Brand Space Osaka Spirit R Type A (`GF-FD3S`):**
   - `https://upload.wikimedia.org/wikipedia/commons/a/a2/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%284%29.jpg`
   - *Use for:* Coke-bottle waist tuck into rear haunches, bubble fastback hatch curvature, left fuel door placement, JDM rear hatch wiper, Series 8 wing wrap-around endplates, Kouki taillight corner wrap.
5. **Straight Rear View — Mazda Brand Space Osaka Spirit R Type A (`GF-FD3S`):**
   - `https://upload.wikimedia.org/wikipedia/commons/e/ee/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%285%29.jpg`
   - *Use for:* Full-width smoked Kouki taillight bar + 3-circle lamp spacing (`75 / 80 / 80 mm`), center Flying-M + keyhole + left `RX-7` / right `mazda` badges, recessed `330 × 165 mm` JDM plate pocket, outboard combined reverse/reflector stadium pods, clean tucked valence + right-side twin 76 mm exhaust tips, carbon-Kevlar Recaro backs with harness slots visible through hatch glass.
6. **Wheel, Brake & Fender Vent Close-Up — Mazda Brand Space Osaka Spirit R Type A (`GF-FD3S`):**
   - `https://upload.wikimedia.org/wikipedia/commons/1/10/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%289%29.jpg`
   - *Use for:* 17″ forged BBS RG384 8-Y-spoke (16 split-spoke) geometry, stepped machined lip, 5-lug + 5-dimple recessed hub, black Flying-M center cap, cross-drilled 314 mm rotor, trailing red 4-piston caliper, concave body-colored fender C-scoop vent, amber oval repeater, Spirit R rotary-shield fender badge.
7. **Pop-Up Headlights Raised — Mazda Brand Space Osaka Spirit R Type A (`GF-FD3S`):**
   - `https://upload.wikimedia.org/wikipedia/commons/b/b1/Mazda_RX-7_SPIRIT_R_Type_A_%28GF-FD3S%29_%2810%29.jpg`
   - *Use for:* Raised pop-up angle (`~36°–38°`), curved lid eyebrow overhang, contoured satin-black textured bezel shroud, rounded-corner rectangular vertically-fluted glass headlamp lens.
8. **JDM RHD Cockpit & Instrument Panel — Spirit R:**
   - `https://upload.wikimedia.org/wikipedia/commons/b/b6/Instrument_panel_of_RX-7_sprt_R.jpg`
   - *Use for:* Driver-angled wrap-around RHD dashboard, domed 5-gauge white/silver-cream cluster with chrome rings & 6-o'clock-start tach, 370 mm 3-spoke perforated leather Nardi steering wheel with red stitching.

---

## Primary Sources Bibliography

1. Mazda Motor Corporation, *Mazda Introduces Upgraded RX-7* (Series 8 press release, Dec 15, 1998): [EN](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html) | [JP](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html)
2. Mazda Motor Corporation, *Mazda Launches Limited Edition "RX-7 Spirit R"* (Mar 25, 2002): [EN](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html) | [JP](https://newsroom.mazda.com/ja/publicity/release/2002/200203/0325.html)
3. Mazda Motor Corporation, *RX-7 (FD3S) Bodyshop Manual* (Pub `3256-10-92A / 9999-95-049F-93`, ©1992, pp. 15–22 structural dimensions): [PDF (`foxed.ca`)](http://foxed.ca/rx7manual/manuals/FD%20bodyshop%20manual.pdf)
4. Takao Kijima / Miki Press, *Mazda RX-7 (FD3S) Technical History* excerpt: [PDF (`mikipress.com`)](https://mikipress.com/wp/wp-content/uploads/2022/07/746.pdf)
5. Mazda `'99 FD3S` Technical Release Translation (4-step wing angles, $C_{Lf}/C_{Lr}$, brake piston/rotor specs, intake area ratios): [`rx7.net.nz/newrx7.htm`](http://rx7.net.nz/newrx7.htm)
6. J's Garage, *2002 Mazda RX-7 Spirit R JDM Catalog Specifications*: [`j-garage.com/mazda/rx7fdspec51.html`](https://j-garage.com/mazda/rx7fdspec51.html)
7. BBS Japan Official Catalog, *RG-R Forged 1-Piece* & *Mazda FD3S Fitment*: [RG-R](https://bbs-japan.co.jp/en/products/1266) | [FD3S Fitment](https://bbs-japan.co.jp/en/products/category/vehicle/MAZDA/FD3S::2526)
8. Authentic OEM Spirit R BBS `RG384`/`RG385` Hardware Documentation: [Bring a Trailer #250](https://bringatrailer.com/listing/wheels-250) | [Bring a Trailer #271](https://bringatrailer.com/listing/wheels-271) | [Yahoo Japan Lot `j1112836054`](https://yahoo.aleado.com/lot?auctionID=j1112836054)
9. RX7Club OEM Parts & Physical Measurements: ['99-Spec Rear Emblem Placement](https://www.rx7club.com/3rd-generation-specific-1993-2002-16/placement-99-spec-emblems-1168612/) | [Kouki Taillight Circle Diameters](https://rx7club.com/3rd-generation-specific-1993-2002-16/99-spec-tail-light-circle-diameters-111342) | [OEM Fender Part Numbers (`F100-52-111F`)](https://rx7club.com/3rd-generation-specific-1993-2002-16/oem-fender-part-numbers-side-marker-hole-1133363) | [OEM Fuel Lid `FD01-42-41X`](https://rx7club.com/market/1173580) | [BBS RG-R FD3S Brake Clearance](https://rx7club.com/suspension-wheels-tires-brakes-20/bbs-rg-r-follow-up-222753/page2)
10. Automotive Design & Historical Packaging: [Hagerty *Vellum Venom: 1993 Mazda RX-7 (FD)*](https://www.hagerty.com/media/opinion/vellum-venom/vellum-venom-1993-mazda-rx-7-fd/) | [Shannons Club Retro Road Test](https://club.shannons.com.au/club/news/retro-road-tests/mazda-rx-7-7th-heaven) | [Road & Track FD3S / E-Type Design History](https://roadandtrack.com/car-culture/a36609490/jaguar-e-type-mazda-rx-7-fd)
11. Class-A Surfacing & Procedural PBR Shading References: [Autodesk Alias Class-A Guide](https://help.autodesk.com/cloudhelp/2021/ENU/Alias-Tutorials/files/GUID-64611955-D2CC-44F2-98F0-D4F1FE931D8B.htm) | [Google Filament PBR Documentation](https://google.github.io/filament/Filament.md.html) | [Inigo Quilez *Filterable Procedurals*](https://iquilezles.org/articles/filterableprocedurals/) | [Günther et al. VMV 2005 *Car Paint*](https://sci.utah.edu/~wald/Publications/2005/CarPaint/carpaint.pdf) | [Karis UE4 SIGGRAPH 2013 v2](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf) | [Burley SIGGRAPH 2012 Disney BRDF](https://disneyanimation.com/publications/physically-based-shading-at-disney/)
