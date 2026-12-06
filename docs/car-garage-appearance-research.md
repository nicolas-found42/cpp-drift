# Primary-Source Visual Elevation Research: Mazda RX-7 (FD3S) & Tokyo Underground Parking Garage (B2F)

> **Scope & Hard Constraints (verified against `CMakeLists.txt`, `physics/`, and `game/`):**
> 1. **Zero external assets:** All geometry, surface detail, signage, and shading stay procedural in C++26 + runtime-compiled MSL (`game/shaders.hpp:1-8`, `game/renderer.cpp:55-56`).
> 2. **Toolchain & language:** Pure C++26 + `metal-cpp` only (no `.mm` / Objective-C++), compiling cleanly under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror` (`CMakeLists.txt:39-64`).
> 3. **Physics & OBB invariance:** Rendered geometry must stay consistent with existing collision OBBs (`physics/include/drift/vehicle.hpp:56-57`: car 4.285 m × 1.760 m; `physics/include/drift/garage.hpp:29-34` and `physics/src/garage.cpp:9-33`: perimeter ±42 m × ±26 m, ceiling 3.2 m, 17 pillars of 0.90 × 0.90 m, 4 angled barriers of 3.2 × 0.6 m). No physics or gameplay tuning changes.
> 4. **Performance budget:** Sustain 60–120 Hz on Apple Silicon M1+ (`Apple7`+) in a single-pass (or minimal multi-pass) Metal pipeline.

---

## 1. Baseline Audit of Current `rx7drift` Rendering & Geometry

Before prescribing upgrades, direct inspection of the repository identifies concrete mismatches and high-leverage visual gaps:

| Area | Current Implementation (`file:line`) | Concrete Gap / Defect |
|---|---|---|
| **Coordinate frame** | `game/mathx.hpp:115-118`, `game/renderer.cpp:246`, `game/meshgen.cpp:365-370,538` | Physics `(x, y)` → render `(X, Y, Z) = (x, height, -y)`. Car local: `+X` forward, `+Y` up, **`-Z` left**, **`+Z` right**. |
| **Pop-up headlights** | `game/main.cpp:416,478,573`, `game/shaders.hpp:216-224`, `game/meshgen.cpp:546-547` | `headlights` defaults `true` (`L` toggles) and casts a forward spotlight, yet `build_car_body` only draws flat closed lid outlines on the nose. |
| **Taillight layout** | `game/meshgen.cpp:523-533` | **Inverted vs. real FD3S:** puts 2 red lamps on the *outside* (`±0.58`, `±0.43`) and an always-lit amber disc on the *inside* (`±0.29`); missing center third brake light (CHMSL) and lower-bumper reverse lamps. |
| **Exhaust & rear lower** | `game/meshgen.cpp:503-540` | Flat fan-triangulated end cap; completely missing the FD3S right-side muffler/tailpipes and lower bumper cutout/diffuser. |
| **Roof & greenhouse** | `game/meshgen.cpp:380-438` | Single convex roof crown (`pts[10..11]`), opaque dark `mat::Glass`, no A/B/C pillars, no interior silhouette, no front fender gills/vents. |
| **Wheels & brakes** | `game/meshgen.cpp:568-598`, `game/renderer.cpp:83-85` | Uniform `0.235 m` tire width all around (not staggered), sharp 90° cylinder sidewall edge, 2D flat quad spokes, no brake rotors or non-rotating calipers. |
| **MSAA** | `game/renderer.cpp:122-170,219-230` | `sampleCount = 1` (no MSAA); draws directly into `drawable->texture()` with `StorageModePrivate` depth. |
| **Reverse-Z** | `game/mathx.hpp:103-113`, `game/renderer.cpp:70-75,229` | **Already implemented** (`Depth32Float`, clear `0.0`, `CompareFunctionGreater`, infinite-far `[0,1]` Metal NDC). Retain as-is. |
| **Area lighting** | `game/shaders.hpp:203-214`, `game/main.cpp:587-604` | Treats 1.2 m fluorescent tubes as 16 isotropic Blinn-Phong point lights. Near `(0,0)`, **20 fixtures** fall inside the `24 m` shader cutoff (`shaders.hpp:209`), so `kMaxLights = 16` (`renderer.hpp:21`) clips lights at 22.2 m. |
| **Reflection grid bug** | `game/shaders.hpp:94-95` vs `physics/src/garage.cpp:77-80` | Real fixtures sit at `z ∈ {-19.0, -9.25, +9.25, +19.0}`. `fract((hit.y - 9.25)/9.75 + 0.5) - 0.5` reflects **5 rows at `z ∈ {-20.0, -10.25, -0.5, +9.25, +19.0}`**: a phantom row over the center island (`-0.5 m`) and a `1.0 m` error on both negative-Z rows. |
| **Procedural aliasing** | `game/shaders.hpp:147-164` | Hazard stripes use hard un-filtered `s < 0.5`; concrete uses unfiltered multi-octave `fbm`/`vnoise`, causing distance shimmer. |
| **Tone map & dithering** | `game/shaders.hpp:103-105,242-243`, `game/renderer.cpp:12` | Narkowicz ACES shifts bright Vintage Red/taillights toward orange; linear `±0.5/255` dithering before `BGRA8Unorm_sRGB` hardware encode amplifies to **9.75–12.69 sRGB 8-bit levels** of dark-tone sparkle (peaking near `lin = 0.002`). |
| **Ambient occlusion** | `game/shaders.hpp:197-199,117-122` | Only a 1D `P.y` ramp on non-horizontal surfaces (`N.y <= 0.7`); floor (`N.y = 1`) gets zero AO around pillars/walls/barriers, ceiling gets zero crevice AO, and `build_shadow_quad` (`q = abs(uv) - (0.62, 0.42)`) fades to `alpha = 0.021` at the side rocker (`z = 0.88 m`) and `0.070` at the front bumper. |
| **Baseline Metal render findings** | `game/meshgen.cpp:395-401,546-560`, `game/main.cpp:603,608` | Direct headless Metal captures (9 angles, 1280×720) exposed four additional severe visual defects: (1) overexposed bleached-white floor (`floor_mid = 0.741–0.829` sRGB from linear `concrete = 0.42` + 16 overlapping `4.6`-intensity lights); (2) detached floating door mirrors (`+6.1 cm` vertical / `+8.9 cm` lateral gap from beltline at `x = 0.27`); (3) flat headlight lid boxes overhanging the sloping hood by `+8.8 cm` into mid-air at `x = 1.80`; (4) sharp folding wheel-arch lip crease from `arch = min(arch, yh - 0.08f)`. |

---

## 2. Mazda RX-7 (FD3S) Exterior Proportions & Unmistakable Styling Cues

### 2.1 Factory Dimensions, Running Gear & Brakes (Primary Manufacturer Specs)

| Dimension / Spec | Factory Value (Late JDM Series 8 / 1999–2002) | `rx7drift` Current (`file:line`) | Primary Source |
|---|---|---|---|
| Overall length × width × height | **4,285 × 1,760 × 1,230 mm** *(1991–92 Series 6 Version 1: 4,295 mm; V2–V4: 4,280 mm; V5–V6 / '99–'02: 4,285 mm)* | `4.285 × 1.760 × 1.230 m` (`vehicle.hpp:56-57`, `meshgen.cpp:371,381`) | [Mazda 1998/12/15 Press Release (JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html); [JDM GF-FD3S Spec Table](https://cars-japan.net/body/n005100277.html); [GAZOO Museum FD3S](https://gazoo.com/feature/gazoo-museum/meisha/100ps/15/06/10) |
| Wheelbase | **2,425 mm** *(note: English Wikipedia erroneously lists 2,446 mm; JDM/Mazda spec is 2,425 mm / 95.5 in)* | `2.425 m` (`vehicle.hpp:36`) | [JDM GF-FD3S Spec Table](https://cars-japan.net/body/n005100277.html); [GAZOO Museum FD3S](https://gazoo.com/feature/gazoo-museum/meisha/100ps/15/06/10) |
| Front / Rear track | **1,460 mm / 1,460 mm** | `1.460 m / 1.460 m` (`vehicle.hpp:39-40`) | [JDM GF-FD3S Spec Table](https://cars-japan.net/body/n005100277.html) |
| Ground clearance | **135–140 mm** | `0.14 m` belly (`meshgen.cpp:377-378`) | [JDM E-FD3S Spec Table](https://rx7.net.nz/jpnspc.htm) |
| Tires (16" Type R / RB) | **225/50ZR16** F&R (computed outer radius **0.3157 m**, rim radius **0.2032 m**) | `wheel_radius = 0.32 m` (`vehicle.hpp:43`) | [Mazda 1998/12/15 Press Release (EN)](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html) |
| Tires (17" Type RS / RZ / Spirit R) | **235/45ZR17** front (outer r = **0.3216 m**), **255/40ZR17** rear (outer r = **0.3179 m**); 17" rim radius **0.2159 m** | `rim_r = 0.215 m` (`meshgen.cpp:577`), uniform width `0.235 m` (`renderer.cpp:84-85`) | [Mazda 1998/12/15 Press Release (JP)](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html); [Mazda 2002/03/25 Spirit R Press Release](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html) |
| Brakes (16" standard vs. 17" RS/RZ/Spirit R) | 4-wheel ventilated discs: **294 × 22 mm F / 294 × 20 mm R** (16"); **314 × 32 mm F / 314 × 20 mm R** (17" RS/RZ/Spirit R, cross-drilled + **red-painted calipers** on Spirit R Type A/B; opposed 4-piston front calipers) | None rendered (`meshgen.cpp:568-598`) | [Mazda 2002/03/25 Spirit R Press Release (EN/JP)](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html); [RX-7 17" RS OEM Brake Dimensions](https://www.rx7club.com/suspension-wheels-tires-brakes-20/fd3s-brakes-can-survive-track-work-fit-17-wheels-1111134/); [RDA 294 mm OEM Rotor Spec](https://empoweredautoparts.com.au/full-set-dimpled-slotted-mazda-rx7-fd-294mm-4-1992) |
| Rear JDM license plate | **330 × 165 mm** (`中板`, medium registered plate): white background, dark green lettering for private passenger cars (`自家用登録自動車`), two upper bolts + aluminum seal (`封印`) on upper-left bolt | `0.330 × 0.165 m` flat quad (`meshgen.cpp:535-540`), no recess or seal | [Road Transport Vehicle Act Enforcement Regulations Art. 11, Form 1 (`道路運送車両法施行規則 第一号様式`)](https://laws.e-gov.go.jp/law/326M50000800074) |

**Actionable wheel/brake recommendation:** Because `vehicle.hpp:43` (`wheel_radius = 0.32 m`) and `meshgen.cpp:577` (`rim_r = 0.215 m`) already match the 17" Type RS / Spirit R package to within 2 mm, render staggered **0.235 m front / 0.255 m rear** wheel widths (purely cosmetic, no physics change), bevel the tire shoulder with 2–3 profile rings so the tire reads as rounded rubber rather than a sharp drum, give the 5 spokes (or BBS-style twin-spoke mesh for Spirit R) real 3D thickness and concavity, and add a **314 mm ventilated rotor (`r = 0.157 m`, spins with wheel)** plus a **separate non-spinning red caliper mesh** drawn with `car_ground * translate(wp) * rotate_y(steer)` (omitting `rotate_z(-wheel_angle)` from `main.cpp:621-622`) mounted toward the trailing/leading side of the hub.

### 2.2 Signature FD3S Silhouette & Exterior Details to Model Procedurally

1. **Double-Bubble ("Aero-Wave") Roof Contour:**
   - Designed by Wu-huang Chin (Mazda Irvine) and refined aerodynamically to reduce rear lift, slicktop FD3S coupes feature a subtle longitudinal center valley between twin shallow domes over the driver and passenger seats ([Car and Driver Dec 1991 Archive](https://caranddriver.com/reviews/a73670245/1993-mazda-rx-7-archive-drive); [PistonHeads PH Heroes](https://pistonheads.com/news/ph-features/mazda-rx-7-ph-heroes/30540)).
   - *Code fix (`meshgen.cpp:362,416-421`):* Expand `kProfile` from 12 to ~18–20 stations; over the roof span (`x ∈ [-0.95, -0.30]`), peak the roof height `yr` at `|z| ≈ 0.26–0.32 m` (`y = 1.230 m`) and dip the centerline `z = 0` by `~14–18 mm` (`y ≈ 1.213 m`). Under overhead tube speculars, this twin ridge creates an unmistakable dual highlight strip along the roof!
2. **Articulated Pop-Up Headlight Pods:**
   - The FD3S uses flush-mounted body-colored rectangular retractable headlamp pods in front of the wheel arches (`x ≈ 1.40..1.80 m`, `|z| ≈ 0.45..0.72 m`).
   - *Code fix (`meshgen.cpp:546-547`, `renderer.hpp/cpp`, `main.cpp:416,573`):* Carve/darken the two pod recesses on the upper fenders, and build a small separate `headlight_pod_buf_` mesh (body-colored top lid + matte-black side shroud/bezel + recessed rectangular glass/emissive reflector lens). In `main.cpp`, smoothly animate a `headlight_angle` state (`0°` closed → `~38°–42°` open over ~0.25 s when `L` is toggled) and draw both pods using `car_body * translate(hinge) * rotate_z(angle)`. This immediately resolves the glaring mismatch where the headlights illuminate the garage while the car's lids stay shut.
3. **Series 8 ('99+) Front Bumper, Pentagonal Air-Dam, Combination Lamp Pods & Lip Spoiler:**
   - Mazda's Dec 15, 1998 facelift introduced an enlarged **pentagon-shaped central radiator/intercooler air intake**, enlarged front brake cooling/oil-cooler side ducts, larger two-part **front combination lamps** (inner clear/white position/fog lamp + outer amber turn lamp), and a prominent black urethane front chin lip ([Mazda 1998/12/15 Press Release (EN/JP)](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html); [RX-7 '99 Spec Combination Lamp Wiring](https://rx7club.com/3rd-generation-specific-1993-2002-16/how-wire-99-spec-amber-bumper-light-running-light-873086-printthread)).
   - *Code fix:* Replace the flat nose cap (`meshgen.cpp:503-520`) with a recessed dark central pentagonal grille pocket (`mat::Trim` + subtle metallic intercooler core fins behind it), twin outer oil-cooler ducts, a matte-black front lip spoiler along `y ≈ 0.14–0.18 m`, and flush two-chamber combination lamps (white inner running/fog lens + amber outer corner) flanking the intake.
4. **Front Fender Side Vents (Gills), Coke-Bottle Waist & Teardrop Mirrors:**
   - Behind the front wheel arch (`x ≈ 0.60..0.85 m`, `y ≈ 0.28..0.52 m`), every FD3S has a dark triangular/trapezoidal fender extraction vent with a sharp body-colored horizontal strake splitting it, flowing into sculpted lower rocker skirts and pronounced rear haunches ("Coke-bottle" waist: slight tuck around doors `x ≈ -0.35..+0.35`, flaring back out over rear fenders `x ≈ -1.21`) ([TopSpeed FD3S Design](https://topspeed.com/cars/mazda/2001-mazda-rx7)).
   - Replace the boxy mirrors (`meshgen.cpp:556-560`) with tapered aerodynamic teardrop pods mounted on swept stalks at the A-pillar door base (`x ≈ 0.22 m`).
5. **Rear Wing Options (Series 6/7 Hoop vs. Series 8 Adjustable Wing):**
   - Series 6/7 used a low curved wraparound hoop spoiler; Series 8 ('99+ Type RS / Type R / Spirit R) introduced a taller **4-step adjustable wing with vertical endplates and a trailing wicker/Gurney flap** ([Mazda 1998/12/15 Press Release (EN/JP)](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html); [FD3S Specs](https://ssk1010.com/mazdafd3s-tdc057rx7-spec-post-4289-4289)).
   - *Code fix (`meshgen.cpp:550-555`):* Replace the 3 flat axis-aligned boxes with a cambered airfoil cross-section, sculpted vertical endplates matching the rear deck taper, and angled uprights.
6. **Taillights (CRITICAL CORRECTION — Kouki 1996–2002 Triple-Round Layout):**
   - The iconic 3-circle-per-side taillights debuted on JDM Series 7 (1996) and continued through Series 8 (1999–2002) (colloquially called "'99-spec") ([RX-7 Taillight Wiring & Housing Teardown](https://rx7club.com/3rd-generation-specific-1993-2002-16/david-hayes-diy-led-taillight-modification-955336); [RX-7 OEM Socket Verification](https://rx7club.com/3rd-generation-specific-1993-2002-16/need-help-led-tail-lights-1129068)).
   - **Verified exact layout per side inside the full-width smoked-black tail fascia:**
     - **Outermost circle (`|z| ≈ 0.59 m`):** **Amber turn signal**, slightly smaller (**~75 mm diameter**, single-filament 1156 socket), sitting slightly lower and angled with the body taper. Unlit (dark amber/smoked lens) during normal straight driving.
     - **Middle & Inner circles (`|z| ≈ 0.44 m` and `0.29 m`):** **Red tail + brake lamps** (**~80 mm diameter**, dual-filament 1157 sockets) — dim crimson glow as running lights, flaring intensely under braking (`fu.params.y`).
     - **Center black garnish (`z ∈ [-0.18, +0.18]`):** Houses the horizontal **center high-mounted stop lamp (CHMSL)** bar, which illuminates red only under braking.
     - **Lower rear bumper (flanking the recessed license plate at `y ≈ 0.45 m`, `|z| ≈ 0.26–0.32 m`):** Separate **white reverse/backup lamps + red reflectors** ([RX-7 Rear Fog/Reverse Housing](https://rx7club.com/3rd-generation-specific-1993-2002-16/how-rear-fog-light-taillights-895671); [OEM FD3S Backup Lamp Set](https://www.ebay.com/b/Genuine-OEM-Tail-Light-Assemblies-for-Mazda-RX-7/33716/bn_32236526)). Note `CarState::gear == -1` (`vehicle.hpp:103`) can even trigger white reverse-lamp emission when reversing!
   - *Compare against `meshgen.cpp:526-533`:* Currently places red on the outside and always-on bright amber on the inside — swapping them immediately restores authentic FD3S rear identity.
7. **Exhaust Muffler & Tip Placement (Verified Right Side = `+Z`):**
   - Unlike the twin-exit FC3S, the FD3S uses a **single-sided exhaust exiting on the right side of the car** (viewed from behind: right side = passenger side on US LHD / driver side on JDM RHD = **`+Z` in `rx7drift`'s car frame**), because the fuel tank occupies the rear-left underbody ([GReddy FD3S Cat-Back Spec](http://greddy.com/products/exhausts/all-exhaust/sort:partnum-i): *"single-sided cat-back layout exits the right side of the vehicle"*; [FD3S Rear Bumper/Tank Layout](https://rx7club.com/3rd-generation-specific-1993-2002-16/dual-pipe-exhaust-fd-224239)).
   - Factory OEM FD3S (and OEM-style Racing Beat) mufflers exit through the right bumper cutout with **twin side-by-side ~76 mm (3") slant-cut stainless tips** (or a single angled 115–118 mm JDM stainless/titanium cannon canister such as GReddy Trust PE-TR / HKS Hi-Power) ([Racing Beat FD3S Dual Tip](https://racingbeat.com/mazda/performance/rotary-tech-tips/configurations.html); [GReddy FD3S Specs](http://greddy.com/products/exhausts/all-exhaust/sort:make-i)). Place the dark bumper exhaust cutout + stainless muffler canister + recessed black-interior twin tips (or single angled cannon) at `x ≈ -2.15 m`, `y ≈ 0.22 m`, `z ≈ +0.44 to +0.58 m`.
8. **Interior Cabin Silhouette & Pillar Framing:**
   - Currently `segment_material` (`meshgen.cpp:425-438`) makes the entire upper greenhouse solid dark `mat::Glass` without A/B/C pillars.
   - Add distinct painted roof rails + dark-trim A-pillars, slim B-pillars, and curved C-pillar sail panels framing the windshield, side windows, and sweeping rear glass hatch. For maximum realism in single-pass rendering: render a low-poly dark cabin interior (dashboard cowl, 370 mm steering wheel on the **right side `+Z`** for an authentic JDM RHD FD3S — verified steering wheel OD 370 mm from [Mazda 1998/12/15 JP Release](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html), two high-bolstered bucket seats—optionally dark charcoal or Spirit R crimson red, rear parcel shelf) in the opaque pass, then draw the tinted greenhouse windows in `scene_blend_` (depth-tested, Fresnel-modulated alpha `0.35..0.85` with sharp clearcoat environment reflections).
9. **Vintage Red Paint (`NU` / `NT` Hi-Reflex):**
   - Vintage Red was the #1 FD3S color (38% of early production) ([Hagerty FD Guide](https://hagerty.com/media/buying-and-selling/fd-mazda-rx-7-buyers-guide)); early Touring/JDM models offered Mazda's **Hi-Reflex** baking-oven rotating clearcoat (`NT` vs. `NU`) for an extra-thick, mirror-deep gloss finish ([FD3S Color Codes](https://jonsim.com/blog/2025-03-02_notes-rx7/model_info.html)). Physically, this is a **deep, saturated red base coat beneath a crystal-clear dielectric clearcoat (`IOR = 1.5`, `F0 = 0.04`)**, which maps directly to the Filament dual-lobe clearcoat BRDF in Section 4.3.

---

## 3. Authentic Tokyo Underground Parking Garage (`地下2階` / B2F)

### 3.1 Japanese Statutory & JIS Architectural Baseline

| Feature | Japanese Law / JIS Standard | Exact Spec | `rx7drift` Match (`garage.cpp` / `meshgen.cpp`) | Primary Source |
|---|---|---|---|---|
| **Beam / ceiling clearance** | Parking Lot Act Enforcement Order (`駐車場法施行令`) Art. 8 & 9 | Drive lanes **≥ 2.3 m**, parking stalls **≥ 2.1 m** clear under beams | Ceiling `3.2 m`, beam bottom `2.75 m` (`meshgen.cpp:213,217`) — compliant & roomy for chase cam (`pos_.y <= 2.6 m`, `main.cpp:296`) | [e-Gov `駐車場法施行令` Art. 8–9](https://laws.e-gov.go.jp/law/332CO0000000340) |
| **Aisle widths** | `駐車場法施行令` Art. 8 | One-way **≥ 3.5 m**, two-way **≥ 5.5 m** | North/south drive lanes ~7–8 m wide — compliant | [e-Gov `駐車場法施行令` Art. 8](https://laws.e-gov.go.jp/law/332CO0000000340) |
| **Stall dimensions** | MLIT `駐車場設計・施工指針` | Compact/standard module **2.3–2.5 m × 5.0 m** (full-size 2.5 × 6.0 m) | **2.5 m × 5.0 m** (`garage.cpp:38-53`) — spot on | [MLIT Parking Guidelines](https://www.mlit.go.jp/road/sign/kijyun/pdf/19920610tyuusyajou.pdf) |
| **Illuminance (statutory min vs. JIS)** | `駐車場法施行令` Art. 13 & **JIS Z 9110:2010** | Legal floor: **≥ 10 lx** lanes / **≥ 2 lx** stalls. JIS Z 9110 maintained: **75–150 lx** lanes, **30–75 lx** stalls (dim atmospheric contrast!) | Currently uniform across lanes & bays; differentiating brighter drive lanes vs. dimmer perimeter bays heightens Tokyo B2F mood | [e-Gov `駐車場法施行令` Art. 13](https://laws.e-gov.go.jp/law/332CO0000000340); [JIS Z 9110:2010 Parking Table (GS Yuasa)](https://gyls.gs-yuasa.jp/jp/products/LED/doc/technic/06.php) |
| **Ventilation** | `駐車場法施行令` Art. 12 | Mechanical air exchange **≥ 14 m³/h per m²** of floor area for enclosed/underground floors | No HVAC ducts currently modeled! Overhead rectangular galvanized ducts are visually mandatory for B2F realism | [e-Gov `駐車場法施行令` Art. 12](https://laws.e-gov.go.jp/law/332CO0000000340) |
| **Fluorescent tubes** | Japanese 40W straight tubes (`FL40S` / `FLR40S`, G13) | Length **1,198 mm**, tube Ø **32.5 mm** (`S`) or **28 mm** (`SS`), dual-tube industrial troffer; **4,200 K** (`W` white) or **5,000 K** (`N` neutral white `昼白色`) | `meshgen.cpp:300-303` uses 1.2 m box tubes (already accurate length!) with warm `{1.0, 0.97, 0.90}` (`shaders.hpp:201`) | [Toshiba Lighting `FL40SSN/37` Datasheet](https://saturn.tlt.co.jp/pdocs/s/FL40SSN37); [Panasonic `FLR40S` Spec](https://www.monotaro.com/g/05304432/) |
| **Emergency exit signs (`誘導灯`)** | Fire Service Act Enforcement Order (`消防法施行令`) Art. 26; Fire Defense Agency Notice (`誘導灯及び誘導標識の基準`); **JIS Z 8210:2020** | **Two distinct color polarities:** (1) **Green ground / white pictogram** (`避難口誘導灯`, 150–800 cd/m²) over actual exits; (2) **White ground / green pictogram + arrow** (`通路誘導灯`, 300–1,000 cd/m²) along aisles pointing toward exits | West wall has green-ground `出口 EXIT` (`meshgen.cpp:196-206`), but no white-ground directional aisle signs (`通路誘導灯`) or running-man pictogram | [e-Gov `消防法施行令` Art. 26](https://laws.e-gov.go.jp/law/336CO0000000037); [FDMA Exit Light Standard (Archive)](https://web.archive.org/web/20051106023358/http:/www.fdma.go.jp/concern/law/kokuji/hen52/52030103020.htm); [JIS Z 8210:2020](https://kikakurui.com/z8/Z8210-2020-01.html) |
| **Fire-suppression piping** | **JIS Z 9102:1987** (`配管系の識別表示`) | Fire pipes (`消火表示`): **Red** (`7.5R 4/14`) bordered by **white bands**; Water = blue (`2.5PB 5/8`), Electrical = light yellow-red (`2.5YR 7/6`), Air = white | Red + grey pipes along north/south walls (`meshgen.cpp:220-225`); adding white collar bands + cross-branch sprinkler drops makes them read authentically | [JIS Z 9102:1987](https://jis.eomec.com/jisz91021987); [JIS Safety & Pipe Color Table](https://paint-city.com/imgdb/webman_file/609-1.pdf) |
| **Drainage trench grates (`グレーチング`)** | **JIS A 5372** U-channel + hot-dip galvanized grating | Standard vehicle trench width **150–300 mm**, 995 mm modules, cross-bar pitch 50–100 mm, bearing-bar pitch ~30–33 mm | None currently modeled | [Chubu Steel Grating Catalog 2024 (JIS A 5372)](https://www.chubu-net.co.jp/kenzai/pdf/23-steelgrating.pdf) |
| **Wheel stops (`車止め`)** | Precast concrete blocks (`NSP-100` / `NSP-120`) | Trapezoidal cross-section **600 mm W × 150–180 mm D × 100–120 mm H**, paired **700 mm apart**, **1,000–1,200 mm** from bay back wall, with yellow/white reflectors | None currently modeled — **see OBB consistency warning below!** | [Matsusaka Kosan Concrete Car Stop Spec](https://matsusaka-kosan.co.jp/files/cad/f47/car_stop_pdf.pdf); [Japanese Wheel Stop Standards](https://parkingline.jp/wheel-stopper-bundle) |

### 3.2 High-Impact Procedural Garage Upgrades (Respecting Collision OBBs)

1. **Industrial Double-Tube Fluorescent Fixtures (`meshgen.cpp:297-307`):**
   - Replace the plain rectangular box with an angled white-enameled sheet-metal **inverted-V / flared reflector hood** (`width ≈ 0.24 m`, `length ≈ 1.26 m`), end tombstone sockets (`G13`), cylindrical/octagonal tubes (`r = 0.016 m`, `len = 1.20 m`), wire guard clips, and dual suspension rods anchored to the ceiling slab.
   - Shift fixture color slightly cooler and faintly green-shifted (`~4500–5000 K` commercial fluorescent, e.g., linear `{0.94, 1.00, 0.96}` vs. current warm `{1.0, 0.97, 0.90}`) — this creates rich **cool-neutral overhead vs. warm-red Vintage Red car paint** color contrast! Keep fixture #13 flickering (`main.cpp:580-585`) with a slightly warmer/yellower failing-ballast tint.
2. **Floor Concrete, Expansion-Joint Grid, Sealed Epoxy Sheen & Wet/Oil Puddles (`shaders.hpp:146-160`):**
   - Tokyo underground garages typically use **power-troweled concrete with gray/greenish-gray urethane/epoxy sealer** (dust-proofing coating), sawn expansion joints on the structural column bay grid (`6 m × 6 m` matching `meshgen.cpp:162,216`), dark oil drips inside parking stalls, and occasional damp tire-track streaks or shallow puddles.
   - Replace the geometric expansion-joint quads (`meshgen.cpp:160-165`, currently only along X) with **procedural `fwidth()`-filtered X+Z slab joints** right in the concrete fragment shader (eliminating geometry strips and adding recessed joint normal darkening), plus two-scale noise for trowel swirl, wear along the drive-lane racing line, and sharp low-roughness puddles (`roughness ≈ 0.05`) that mirror the overhead fluorescent tubes cleanly.
3. **Pillar Rubber Corner Guards (`コーナーガード`) & Antialiased Hazard Stripes (`meshgen.cpp:236-262`, `shaders.hpp:161-165`):**
   - Wrap the lower 1.0 m of each `0.90 × 0.90 m` pillar corner with 4 thin L-profile black/yellow ribbed rubber guards protruding only `~12–15 mm` (visually crisp, negligible vs. OBB) and a thin concrete plinth/kickplate at the floor junction.
   - Replace the hard-step diagonal hazard stripe (`shaders.hpp:162`: `s < 0.5`) with the `fwidth()` analytic stripe filter (Section 4.1) and add subtle rubber scuff marks near bumper height (`y ≈ 0.35–0.65 m`).
   - Add the **JIS Z 8210 red fire-extinguisher pictogram** (`消火器`) above the pillar fire-extinguisher cabinets (`meshgen.cpp:258-261`) using the existing procedural bitmap/quad system.
4. **Overhead MEP (Ventilation Ducts, Cable Trays, Sprinkler Mains & Convex Mirrors):**
   - Everything mounted at **`y ∈ [2.62, 3.15 m]`** is strictly above both the car (`1.23 m`) and the camera ceiling clamp (`pos_.y <= 2.60 m` at `main.cpp:296`), creating rich underground clutter with zero collision or occlusion risk:
     - Rectangular galvanized sheet-metal **HVAC exhaust ducts** (`0.55 × 0.28 m` cross-section with flanged joints every 2.4 m and dark intake louver grilles) running along the outer bay lines and center spine (legally mandated by `駐車場法施行令` Art. 12).
     - **White collar bands** on the red fire-suppression mains (`JIS Z 9102`) plus perpendicular branch pipes and small downward sprinkler rosettes.
     - **Perforated electrical cable trays** running parallel to the longitudinal beams (`y ≈ 2.78 m`).
     - **Convex safety mirrors (`カーブミラー` / `ガレージミラー`)** at `y ≈ 2.25–2.45 m` on the four inner corner pillars (`x = ±30, y = ±13.5`) and island-end pillars (`x = ±24, y = 0`): a segmented spherical cap (`r ≈ 0.20 m`, `mat::Metal`, `roughness = 0.02`, high Fresnel reflection sampling `environment()`) framed by an orange high-visibility visor hood and wall bracket.
5. **Illuminated Japanese Signage (`誘導灯` & Wayfinding):**
   - Upgrade the west-wall `出口 EXIT` box (`meshgen.cpp:196-206`) with the iconic **JIS Z 8210 / ISO 7010 running-man doorway glyph** (easy to encode as a 10×7 or two-tile 7×7 bitmap in `font5x7.hpp`) on a bright green emissive panel, and mount **white-ground / green-pictogram + arrow `通路誘導灯`** hanging signs at `y ≈ 2.55 m` along the north/south aisles pointing toward the west exit.
   - Add painted Japanese floor legends (`徐行` / `STOP`, bay numbers, directional chevron stripes) and **flush galvanized drainage trench grates (`グレーチング`)** (`0.25 m` wide, rendered flush at `y = 0.004 m` with `fwidth`-antialiased procedural metal bars and dark recessed trench underneath — zero collision impact!) across the east/west turnaround thresholds (`x = ±34.5 m`).
6. **Wheel Stops (`車止め`) — Explicit OBB Consistency Analysis (Constraint #3):**
   - Standard Japanese wheel stops are **100–120 mm tall** concrete trapezoids placed **1.0–1.2 m** inside each bay (`garage.cpp:38-53`).
   - **Risk under Constraint #3:** Because `physics/src/garage.cpp` has *no* collision OBBs for wheel stops and cars can freely drift through the perimeter and center-island parking bays, placing 100 mm raised 3D wheel stops in drivable bays without physics collision would cause the FD3S front lip (`y = 0.14 m`) and tires to clip visibly right through solid concrete blocks.
   - **Constraint-safe recommendation:** Either (a) keep the drivable bays clear of raised blocks and paint **flush yellow-bordered wheel-stop target bars** at `1.1 m` from the north/south walls (`y = ±24.9 m`), or (b) place low-profile `~35 mm` rubberized curb strips *only* against the outer perimeter wall apron (`< 0.5 m` from `y = ±26 m`, inside the car's bumper overhang where the wall OBB already prevents wheels from reaching!). Treat full 100–120 mm raised concrete wheel stops as a **future physics-coupled option**, not a render-only hack.

---

## 4. Real-Time Procedural Metal / MSL Rendering Techniques (Zero-Texture)

### 4.1 4× MSAA with Memoryless Tile Render Targets & Derivative Antialiasing

#### 4× MSAA on Apple Silicon TBDR (Zero-RAM, Single-Pass)
Per Apple's official Metal documentation ([Improving Edge Rendering Quality with MSAA](https://developer.apple.com/documentation/metal/improving-edge-rendering-quality-with-multisample-antialiasing-msaa.md), [Choosing a Resource Storage Mode for Apple GPUs](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus), [WWDC20 Session 10602](https://developer.apple.com/videos/play/wwdc2020/10602), and [Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)):
- Apple GPUs (`Apple2` through `Apple9`, covering all **M1/M2/M3/M4** Macs — M1 is `Apple7`) support **4× MSAA** (`Maximum sample count in render passes with MSAA = 4`) and **`MTLStorageModeMemoryless`** render targets directly in on-chip tile memory.
- When the multisample color attachment uses `MTL::StoreActionMultisampleResolve` (resolving directly into `drawable->texture()`) and the multisample depth attachment uses `MTL::StoreActionDontCare`, neither multisample buffer is ever allocated in system RAM or written across memory bandwidth! Moreover, Apple's TBDR hardware tracks primitive edges per pixel and only executes per-sample blending on edge pixels ([WWDC20 10602](https://developer.apple.com/videos/play/wwdc2020/10602)).

Verified exact `metal-cpp` C++26 API symbols from `build/release/_deps/metal_cpp-src/Metal/` on disk:
- Check runtime support: `device_->supportsTextureSampleCount(4)` (`MTLDevice.hpp:395,1109`) and `device_->supportsFamily(MTL::GPUFamilyApple2)` (`MTLDevice.hpp:90,393,1103`) — use `MTL::StorageModeMemoryless` (`MTLResource.hpp:52`) when true, falling back to `MTL::StorageModePrivate` on non-TBDR GPUs.
- Multisample color & depth descriptors (`renderer.cpp:156-170`):
  - `td->setTextureType(MTL::TextureType2DMultisample)` (`MTLTexture.hpp:42,113,329`)
  - `td->setSampleCount(sample_count_)` (`MTLTexture.hpp:131,395`)
  - `td->setUsage(MTL::TextureUsageRenderTarget)`
  - `td->setStorageMode(memoryless ? MTL::StorageModeMemoryless : MTL::StorageModePrivate)`
- Pipelines (`renderer.cpp:122-154`): set `d->setRasterSampleCount(sample_count_)` (`MTLRenderPipeline.hpp:189,747`) on `scene_opaque_`, `scene_blend_`, **and** `hud_pipeline_` so the entire frame stays in **one single `MTLRenderCommandEncoder` pass**.
- Render pass (`renderer.cpp:219-230`):
  - `color->setTexture(msaa_color_)`, `color->setResolveTexture(drawable->texture())` (`MTLRenderPass.hpp:89,338`), `color->setStoreAction(MTL::StoreActionMultisampleResolve)` (`MTLRenderPass.hpp:57`).
  - `depth->setTexture(msaa_depth_)`, `depth->setStoreAction(MTL::StoreActionDontCare)`.

#### Reverse-Z & Screen-Space Derivative Antialiasing (`fwidth` / `dfdx` / `dfdy`)
- **Reverse-Z:** `rx7drift` already implements infinite-far reverse-Z (`mathx.hpp:103-113`, `renderer.cpp:70-75,229`) matching MSL's `[0.0, 1.0]` NDC depth range ([Metal Shading Language Specification §1.7](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)). Keep unchanged.
- **MSL derivatives:** MSL §6.11.1.1 defines built-in `dfdx(p)`, `dfdy(p)`, and `fwidth(p) = fabs(dfdx(p)) + fabs(dfdy(p))` for `float`/`half` scalars and vectors ([Metal Shading Language Specification §6.11.1.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)).
- **Analytic box-filtered stripes & grids (Inigo Quilez):** For periodic patterns (pillar hazard stripes at `shaders.hpp:162`, procedural floor expansion joints, drainage trench grating bars, panel gaps), replace `fract(u) < duty` with the exact box-filter integral ([Inigo Quilez, Filterable Procedurals](https://iquilezles.org/articles/filterableprocedurals/)):
  ```metal
  // Analytic box filter for periodic lines/stripes of duty 1/N (e.g. N=2 for 50% hazard stripes,
  // N=150 for 4 cm expansion joints every 6 m). Zero shimmer at any grazing angle or distance.
  float filtered_pulse(float p, float duty) {
      float w = max(fwidth(p), 1e-5);
      float a = p + 0.5 * w;
      float b = p - 0.5 * w;
      float inv_d = 1.0 / duty;
      float i = (floor(a) + min(fract(a) * inv_d, 1.0)
               - floor(b) - min(fract(b) * inv_d, 1.0)) / (inv_d * w);
      return saturate(i);
  }
  ```
- **Octave clamping for procedural concrete `fbm`:** For each octave `freq` in `fbm(P.xz * freq)` (`shaders.hpp:77-86,147-152`), multiply that octave's amplitude by `1.0 - smoothstep(0.25, 0.75, max(fwidth(P.x * freq), fwidth(P.z * freq)))` so sub-pixel high-frequency noise fades gracefully to its mean (`0.5`) instead of aliasing on distant concrete!

---

### 4.2 Analytical Tube / Linear Area Lights (Fluorescent Fixtures)

Isotropic point lights (`shaders.hpp:203-214`) create tiny circular specular dots on glossy car paint and polished garage floors instead of long, crisp fluorescent tube reflections.

**Primary-source formulation:** Brian Karis (Epic Games), SIGGRAPH 2013 *"Real Shading in Unreal Engine 4"* ([UE4 SIGGRAPH 2013 Course Notes, pp. 14–18](https://cdn2.unrealengine.com/Resources/files/2013SiggraphPresentationsNotes-26915738.pdf), Eqs. 10–20; cross-checked against v2 sign-corrected notes [s2013_pbs_epic_notes_v2.pdf](https://faculty.digipen.edu/~gherron/references/References/BRDF/PBL/s2013_pbs_epic_notes_v2.pdf)) and Sébastien Lagarde & Charles de Rousiers (EA Frostbite), SIGGRAPH 2014 *"Moving Frostbite to Physically Based Rendering 3.0"* ([Frostbite PBR Course Notes v3.2, Listing 13](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/course-notes-moving-frostbite-to-pbr-v32.pdf)):

Each garage fixture (`meshgen.cpp:298-303`) is a horizontal tube segment along world `X` from $A = c - (0.6, 0, 0)$ to $B = c + (0.6, 0, 0)$ with effective radius $r \approx 0.06\text{ m}$ (spanning the twin 32.5 mm tubes spaced `0.09 m` apart). Because all fixtures share the same orientation `(±0.6, 0, 0)`, **`FrameUniforms::lights[i]` needs ZERO extra bytes per light** — endpoints are simply $L_0 = c - (0.6, 0, 0) - P$ and $L_1 = c + (0.6, 0, 0) - P$!

1. **Analytical Line-Segment Diffuse Irradiance (Karis Eq. 15–16):**
   $$E_{\text{diff}} = \frac{2\,\operatorname{saturate}\!\left(\frac{N\cdot L_0}{2|L_0|} + \frac{N\cdot L_1}{2|L_1|}\right)}{|L_0||L_1| + (L_0\cdot L_1) + 2}$$
   (The `+ 2` prevents divide-by-zero and smooths near-field falloff; alternatively keep distance shaping `1 / (1 + k * (|L0||L1| + L0·L1))` matched to garage exposure, and multiply by the downward troffer baffle factor `0.25 + 0.75 * saturate(L_mid.y)`.)
2. **Specular Representative Point on Tube (Karis Eq. 11, 17, 19 — using v2 sign fix!):**
   Let $R = \operatorname{reflect}(-V, N)$ and $L_d = L_1 - L_0$.
   - Closest point on the segment to ray $R$ (Eq. 19):
     $$t = \operatorname{saturate}\!\left(\frac{(R\cdot L_0)(R\cdot L_d) - (L_0\cdot L_d)}{|L_d|^2 - (R\cdot L_d)^2 + \epsilon}\right), \qquad L_{\text{seg}} = L_0 + t\,L_d$$
   - Finite tube radius $r$ shift toward ray $R$ (Eq. 11, **note v2 sign fix**: v1 PDF had a sign typo `L - (L·r)r`; the mathematically correct vector pointing *from* the tube center *toward* the ray is `(L·r)r - L`):
     $$\text{centerToRay} = (L_{\text{seg}}\cdot R)\,R - L_{\text{seg}}, \qquad L_{\text{rep}} = L_{\text{seg}} + \text{centerToRay}\cdot\operatorname{saturate}\!\left(\frac{r}{|\text{centerToRay}|}\right)$$
   - Use $L = \operatorname{normalize}(L_{\text{rep}})$ and $d_{\text{rep}} = |L_{\text{rep}}|$ in the GGX specular BRDF!
3. **Energy Normalization (Karis Eq. 10, 14, 20):**
   Widening the effective reflection angle inflates highlight energy unless normalized by the widened GGX roughness $\alpha'$:
   $$\alpha'_{\text{rad}} = \operatorname{saturate}\!\left(\alpha + \frac{r}{3\,d_{\text{rep}}}\right), \qquad \alpha'_{\text{len}} = \operatorname{saturate}\!\left(\alpha + \frac{0.5\,|L_d|}{3\,d_{\text{rep}}}\right)$$
   Multiply the GGX specular term by $\left(\frac{\alpha}{\alpha'_{\text{rad}}}\right)^2 \cdot \frac{\alpha}{\alpha'_{\text{len}}}$ (or Karis Eq. 14 $(\alpha/\alpha'_{\text{rad}})^2$ if length intensity is pre-scaled; verify brightness visually once integrated). Note Karis's documented caveat: Eq. 19 treats $R$ as a line rather than a half-ray, so grazing rays pointing away from the segment can jump endpoints if unclamped — guarding with `dot(L_seg, R) > 0` or clamping `N·L` smoothly avoids artifacts.
4. **Fix `environment()` & Light Selection Cutoff:**
   - Fix `shaders.hpp:95`: replace `fract((hit.y - 9.25) / 9.75 + 0.5) - 0.5` with the exact fixture Z rows `min(abs(abs(hit.y) - 9.25), abs(abs(hit.y) - 19.0))` and clamp reflections to the garage ceiling footprint (`abs(hit.x) < 36.8`, `abs(hit.y) < 20.0`). Even better, fade the reflected tube sharpness as a function of surface `roughness` (wider `smoothstep` width + lower peak brightness at higher roughness) so rough alloy/concrete receives broad soft ceiling streaks while clearcoat paint and wet puddles get razor-sharp twin fluorescent bars!
   - Fix light popping near `(0,0)`: raise `kMaxLights` (`renderer.hpp:21`, `shaders.hpp:26`) from `16` to `20` (still only `400 + 64 = 464` bytes in `FrameUniforms`, well under Metal's 4 KB `setFragmentBytes` limit!) so every fixture inside the `24 m` attenuation radius is always included without popping.

---

### 4.3 Physically Based Automotive Clearcoat Paint & Materials (Filament PBR Spec)

**Primary source:** Google Filament PBR Specification ([Physically Based Rendering in Filament](https://google.github.io/filament/Filament.md.html), Sections 4.4–4.9; [Filament Materials Guide](https://google.github.io/filament/Materials.md.html)).

Replace the current non-energy-conserving Blinn-Phong (`shaders.hpp:172-190,213,235`) with Filament's Cook-Torrance microfacet BRDF + dual-lobe clearcoat:

- **Roughness remapping:** $\alpha = \text{perceptualRoughness}^2$ (clamped $\ge 0.045$ in fp32 or $0.089$ for clearcoat per Filament to prevent fp16/aliasing blowup).
- **Base lobe (Lambertian diffuse + GGX specular):**
  - $D_{\text{GGX}}(N\cdot H, \alpha) = \dfrac{\alpha^2}{\pi\left((N\cdot H)^2(\alpha^2 - 1) + 1\right)^2}$
  - $V_{\text{SmithGGXCorrelated}}(N\cdot V, N\cdot L, \alpha) = \dfrac{0.5}{N\cdot L\sqrt{N\cdot V^2(1-\alpha^2)+\alpha^2} + N\cdot V\sqrt{N\cdot L^2(1-\alpha^2)+\alpha^2}}$
  - $F_{\text{Schlick}}(u, F_0) = F_0 + (1 - F_0)(1 - u)^5$, with $F_0 = \operatorname{mix}(0.04, \text{baseColor}, \text{metallic})$ and $c_{\text{diff}} = (1 - \text{metallic})\cdot\text{baseColor}$.
  - Base response: $f_{\text{base}} = \frac{c_{\text{diff}}}{\pi}(1 - F) + D_{\text{GGX}}\,V_{\text{Smith}}\,F$.
- **Clearcoat lobe (dielectric `IOR = 1.5` $\Rightarrow F_{0c} = 0.04$, Kelemen visibility):**
  - $D_c = D_{\text{GGX}}(N\cdot H, \alpha_c)$
  - $V_c = V_{\text{Kelemen}}(L\cdot H) = \dfrac{0.25}{\max((L\cdot H)^2, 10^{-4})}$ (cheap & accurate for low-roughness clearcoats per Filament §4.9.1)
  - $F_c = F_{\text{Schlick}}(L\cdot H, 0.04)\cdot\text{clearCoat}$
  - **Energy-conserving combination (Filament §4.9.2):**
    $$f(V, L) = f_{\text{base}}(V, L)\cdot(1 - F_c) + D_c\,V_c\,F_c$$
  - For **environment reflections**, evaluate a roughness-blurred `environment(R, P, roughness)` for the base layer attenuated by $(1 - F_{c,\text{env}})$ and add a sharp clearcoat reflection `environment(R, P, clearCoatRoughness) * F_c_env`!
- **Optional subtle Vintage Red metallic/mica depth:** Even though factory `NU`/`NT` Vintage Red is a deep rich red rather than heavy coarse silver-flake metallic, setting a slight `metallic ≈ 0.15–0.22` and `perceptualRoughness ≈ 0.32–0.38` on the base layer underneath a crisp `clearCoat = 1.0`, `clearCoatPerceptualRoughness = 0.06–0.08` creates the signature dual-lobe automotive paint look: a **wide, velvety crimson sheen** around curves topped by a **razor-sharp white fluorescent ribbon**!

#### Recommended Zero-Texture Material Table for `rx7drift`

| Material (`meshgen.hpp:22-38`) | `metallic` | Base `roughness` | `clearCoat` | `ccRoughness` | Visual Role |
|---|---|---|---|---|---|
| `Paint` (FD3S Vintage Red) | `0.18` | `0.34` | `1.0` | `0.07` | Broad crimson base lobe + sharp clearcoat fluorescent ribbon |
| `Glass` (tinted greenhouse / headlight lens) | `0.0` | `0.05` | `0.0` (dielectric `F0 = 0.04`–`0.05`) | — | Crisp Fresnel reflection (`0.04` head-on → `1.0` grazing) over dark interior |
| `Rubber` (tires, pillar guards) | `0.0` | `0.78–0.85` | `0.0` | — | Matte vulcanized tire sidewalls (dark linear `{0.025, 0.025, 0.028}`) |
| `Metal` (wheels, rotors, exhaust, ducts, mirrors) | `0.90–0.98` | `0.22` (alloy) / `0.10` (exhaust) / `0.02` (mirror) | `0.0` | — | Chromatic conductor `F0 = baseColor` |
| `Concrete` (garage floor) | `0.0` | `0.55` (dry) → `0.06` (oil/water puddle) | `0.0` | — | Epoxy-sealed trowel sheen + crisp puddle tube reflections |
| `Trim` (bumper ducts, arch liners, tail garnish) | `0.0` | `0.42` (tail acrylic: `0.10`) | `0.0` (tail garnish: `0.8`) | `0.10` | Glossy smoked tail fascia vs. satin-matte intake/arch plastics |

---

### 4.4 Tone Mapping Comparison & Linear-vs-sRGB Dithering Fix

#### Primary-Source Tone Mapper Comparison on `rx7drift` Exact Colors
Comparing the three primary-source operators mathematically on `rx7drift`'s actual linear colors (`meshgen.cpp:446` Vintage Red `{0.62, 0.035, 0.03}`, `meshgen.cpp:528` + `shaders.hpp:171` brake taillight `≈ {3.0, 0.18, 0.12}`, `meshgen.cpp:532` amber `≈ {2.16, 1.08, 0.12}` — computed directly in Python against the exact spec equations):

| Input Scenario (Linear Rec.709) | **Narkowicz ACES** *(current, `shaders.hpp:103-105`)* | **Khronos PBR Neutral** *(2024 Spec)* | **Minimal AgX** *(Sobotka/Iolite, no Punchy CDL)* |
|---|---|---|---|
| **Midtone Vintage Red** `0.8×base + 0.04` | Hue `1.49°`, Sat `0.655`, Val `0.820` *(boosts midtone gain > 1)* | **Hue `1.53°`, Sat `0.763`, Val `0.734`** *(true rich red)* | Hue `1.28°`, Sat `0.526`, Val `0.729` *(muted without Punchy)* |
| **Bright Lit Vintage Red** `1.5×base + 0.08` | Hue `2.12°`, Sat `0.505`, Val `0.909` *(washes out sat)* | **Hue `1.15°`, Sat `0.651`, Val `0.941`** *(vivid & punchy)* | Hue `1.38°`, Sat `0.437`, Val `0.827` *(milky without Punchy)* |
| **Brake Taillight** `(3.0, 0.18, 0.12)` | **Hue `12.73°`** *(shifts red → salmon-orange!)* | **Hue `1.96°`** *(holds true crimson rolling to white)* | Hue `5.69°`, Sat `0.443` *(mild shift, soft roll-off)* |
| **Bright Amber Signal** `(2.16, 1.08, 0.12)` | **Hue `54.36°`** *(shifts amber → lemon yellow!)* | **Hue `35.18°`** *(holds authentic automotive amber)* | Hue `44.75°`, Sat `0.399` |
| **ALU Cost & Spec Properties** | 1 rational poly (`knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/`) — author notes *"very simple luminance-only fit, which over-saturates brights"*; Khronos documents Red→Orange & Blue→Purple skew | **13 lines of MSL**, zero LUTs, C¹ continuous, **mathematically zero hue shift** (`KhronosGroup/ToneMapping/PBR_Neutral/README.md`) | Two 3×3 matrices + `log2` + degree-6 poly (`iolite-engine.com/blog_posts/minimal_agx_implementation`); Blender 4.0 AgX (`EaryChow/AgX`) intentionally rotates red primary `+2.14°` toward orange for fire |

- **Recommendation:** Adopt **Khronos PBR Neutral** ([Khronos PBR Neutral Spec](https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md), [Reference GLSL](https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/pbrNeutral.glsl), [Khronos Release Presentation](https://www.khronos.org/developers/linkto/pbr-neutral-tone-mapper)). It is specifically engineered for physically based Rec.709 rendering with `F_0 = 0.04` dielectric reflections, eliminates the orange/salmon hue twist on Vintage Red paint and brake lamps, preserves amber turn/hazard yellows, and runs in 13 lines of branch-minimal MSL. (If an even softer cinematic highlight shoulder is desired later, Minimal AgX + a Punchy power/saturation CDL look is the secondary option, noting that Blender 4.0's rotated inset matrix should *not* be used if strict red fidelity is preferred.)

#### Fix Linear-Space Dithering Bug (`shaders.hpp:243`)
`renderer.cpp:12` uses `MTL::PixelFormatBGRA8Unorm_sRGB`, meaning Metal applies the **IEC 61966-2-1** transfer function *after* `scene_fs` returns (`12.92 * c` for `c <= 0.0031308`, `1.055 * pow(c, 1/2.4) - 0.055` otherwise; [Khronos EXT_sRGB Spec](https://registry.khronos.org/OpenGL/extensions/EXT/EXT_sRGB.txt)).
- Currently `shaders.hpp:243` adds `(hash21(...) - 0.5) / 255.0` in **linear space**. Evaluated through IEC 61966-2-1:
  - At `lin = 0.001`–`0.003` (dark garage fog/walls/tires), `±0.5/255` linear spans **9.75 levels at `0.001`**, peaks at **12.69 levels at `0.002`**, and is **12.04 levels at `0.003`** — producing visible animated sparkle noise!
  - At `lin = 0.80`, it spans only **0.50 sRGB levels**.
- **Fix:** Scale the linear dither by the inverse sRGB slope (or convert linear → sRGB, add `±0.5/255` triangular-PDF dither in sRGB space, and convert back via exact sRGB → linear before returning to the `_sRGB` target), giving an exact 1-LSB noise floor across the entire tonal range.

---

### 4.5 Analytical Grounding & Ambient Occlusion (Zero-Pass, Zero-Texture)

Because the entire Tokyo garage is defined by closed-form coordinates (`physics/src/garage.cpp:9-33`), we can compute **exact analytical crevice & pillar AO** in the fragment shader in ~15 ALU instructions with zero textures or SSAO passes:

1. **Garage Wall-Floor, Wall-Ceiling & Beam Crevice AO:**
   - Distance to nearest perimeter wall: `d_wall = min(min(P.x - (-42.0), 42.0 - P.x), min(P.z - (-26.0), 26.0 - P.z))`.
   - Distance to floor / ceiling: `d_floor = P.y`, `d_ceil = 3.2 - P.y`.
   - Darken ambient near 90° dihedrals: `ao_wall_floor = mix(0.50, 1.0, smoothstep(0.0, 1.1, max(d_wall, d_floor)))` (and symmetrically `ao_wall_ceil` near `max(d_wall, d_ceil)` + ceiling beam soffits at `z ∈ {-13.5, 0, +13.5}` and `x = 6k`). Now the floor darkens naturally right up to the perimeter walls!
2. **Pillar Base & Corner Barrier Analytical AO:**
   - The 17 pillars sit on two deterministic regular lattices (`garage.cpp:19-26`): outer rows `(x = -30..30 step 12, z = ±13.5)` and center spine `(x = -24..24 step 12, z = 0)`, all with `half = (0.45, 0.45)`.
   - Computing the exact 2D signed distance `d_pillar` to the nearest lattice pillar (using `round(clamp(P.x, -30, 30) / 12)` + half-step for center row) takes ~8 scalar instructions — zero loop over 17 pillars! For a fragment on the floor (`N.y > 0.7`), `ao_pillar = mix(0.42, 1.0, smoothstep(0.0, 0.95, d_pillar))` grounds every single pillar solidly onto the concrete slab. (For even higher physical accuracy on vertical-to-horizontal junctions, Inigo Quilez's closed-form analytic box occlusion integrates the exact solid angle over visible box faces via Green's theorem: [Analytic Box Occlusion](http://iquilezles.org/www/articles/boxocclusion/boxocclusion.htm).)
3. **Multi-Lobe Car Contact Shadow & Wheel-Well Darkness (`shaders.hpp:117-122`, `meshgen.cpp:600-611`):**
   - Enhance the `mat::Shadow` fragment shader (which already receives car-local `uv ∈ [-1, 1]` on a `4.90 × 2.40 m` quad) by combining:
     - Soft wide body ambient shadow (narrowed cleanly along the Coke-bottle waist and tapered at nose/tail),
     - Tight deep underbody core shadow (`alpha ≈ 0.85` directly beneath the sill footprint `4.1 × 1.65 m`), and
     - **Four crisp dark tire-contact ellipses** at the exact normalized axle/track coordinates (`x = ±1.2125 / 2.45 = ±0.495`, `z = ±0.73 / 1.20 = ±0.608`), instantly gluing all four tires to the concrete even under drifting body roll!
   - On the car mesh itself (`build_car_body`), apply procedural/vertex darkening inside wheel-well liners (`seg <= 2`), front air-dam cavity, under-spoiler overhang, and headlight recesses (e.g., attenuate base albedo / ambient factor on recessed segments or pack a static AO scalar `[0.25..1.0]` into vertex normal length `length(in.normal)` before normalizing in `scene_fs`, as documented by [Inigo Quilez, Breakpoint 2007](https://iquilezles.org/articles/breakpoint2007/bp2007.pdf) — zero change to the 40-byte `Vertex` layout!).

---

## 5. Prioritized Implementation Plan (Single-Pass, M1+ 60–120 Hz)

All phases keep `physics/` untouched, use zero external assets, and stay inside the single `MTLRenderCommandEncoder` pass (`renderer.cpp:232-274`).

| Phase | Target Files | Changes | Visual Impact / Perf Cost |
|---|---|---|---|
| **P1: Render Foundations** | `renderer.hpp/cpp`, `shaders.hpp`, `main.cpp` | 4× MSAA with `StorageModeMemoryless` + `StoreActionMultisampleResolve`; Khronos PBR Neutral tone mapper; sRGB-space dithering fix; `fwidth()` analytic stripe/grid/octave filtering; fix `environment()` Z-row bug & raise `kMaxLights` to 20. | **Huge clarity jump** (zero shimmer, crisp edges, true Vintage Red, clean shadows). Near-zero RAM/bandwidth cost on M1+ TBDR. |
| **P2: Tube Lights, Clearcoat PBR & Analytic AO** | `shaders.hpp` | Karis 2013 representative-point tube lights; Filament dual-lobe GGX clearcoat BRDF (`Paint`) + PBR roughness/metallic table; analytic garage wall/floor/ceiling/pillar crevice AO; multi-lobe body + 4-tire contact shadow. | **Photoreal material & lighting leap** (long fluorescent ribbons across car & wet floor, grounded pillars & tires). ~40–60 extra ALU ops/frag — easily 120 Hz on M1+. |
| **P3: FD3S Hero Car Upgrade** | `meshgen.hpp/cpp`, `renderer.hpp/cpp`, `main.cpp` | Fix taillight order (outer amber + inner twin red + center CHMSL + lower bumper reverse lamps); add articulated pop-up headlight pods (`L` animated); double-bubble roof; pentagonal Series 8 air dam + lip + front combo lamps + fender gills + teardrop mirrors + adjustable rear wing; right-side (`+Z`) dual-tip muffler; staggered `235/255` rounded tires + 3D spokes + 314 mm rotors + non-spinning red calipers; A/B/C pillars + dark RHD cabin silhouette under tinted glass. | **Unmistakable FD3S iconicity** from every camera angle (Chase, Bonnet, TV). +~15–25k static vertices total (trivial for M1 GPU). |
| **P4: Tokyo B2F Garage Details** | `meshgen.hpp/cpp`, `font5x7.hpp`, `shaders.hpp` | Flared industrial double-tube troffers (cooler 4500–5000 K tint); procedural X+Z floor slab joints + puddles/wear; pillar rubber corner guards + JIS extinguisher icons; overhead galvanized HVAC ducts, white-banded red fire pipes, sprinkler drops, cable trays; JIS running-man `非常口` + hanging white/green aisle `通路誘導灯`; high-mounted convex corner mirrors; flush procedural drainage trench grates (`グレーチング`). | **Rich underground Tokyo atmosphere** with zero collision/OBB conflicts. +~15–20k static vertices. |

---

## 6. Verification Ledger: Primary Facts vs. Derived Calculations vs. Assumptions

### Verified Directly from Primary Sources or Repo Code
- **Repo baseline & constraints:** Exact structs, constants, line numbers, compiler flags, and coordinate frames verified directly from `CMakeLists.txt`, `physics/include/drift/{vehicle,garage}.hpp`, `physics/src/garage.cpp`, and `game/{meshgen.hpp,meshgen.cpp,shaders.hpp,renderer.hpp,renderer.cpp,main.cpp,mathx.hpp,font5x7.hpp}`.
- **`metal-cpp` C++26 APIs:** Exact signatures verified on disk in `build/release/_deps/metal_cpp-src/Metal/{MTLResource,MTLTexture,MTLRenderPipeline,MTLRenderPass,MTLDevice}.hpp` and cross-checked against [Apple Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) (`Apple2`+ memoryless render targets, `Apple2–Apple9` 4× MSAA max), [Apple MSAA Guide](https://developer.apple.com/documentation/metal/improving-edge-rendering-quality-with-multisample-antialiasing-msaa.md), [WWDC20 10602](https://developer.apple.com/videos/play/wwdc2020/10602), and [MSL Spec §1.7 & §6.11.1.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).
- **Mazda RX-7 FD3S official specs:** Late-model JDM dimensions (`4,285 × 1,760 × 1,230 mm`, wheelbase `2,425 mm`, track `1,460/1,460 mm`), tire sizes (`225/50ZR16`, staggered `235/45ZR17` / `255/40ZR17`), pentagonal '99+ front bumper, larger front combination/fog lamps, variable rear spoiler with wicker, 370 mm Nardi wheel, BBS 17" wheels, drilled large rotors, and red calipers verified from [Mazda 1998/12/15 Press Release](https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html), [JP version](https://newsroom.mazda.com/ja/publicity/release/1998/9812/981215b.html), [Mazda 2000/10/18 Type RZ Release](https://newsroom.mazda.com/en/publicity/release/2000/200010/1018e.html), and [Mazda 2002/03/25 Spirit R Release](https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html). Right-side exhaust exit verified via [GReddy](http://greddy.com/products/exhausts/all-exhaust/sort:partnum-i) & [Racing Beat](https://racingbeat.com/mazda/performance/rotary-tech-tips/configurations.html); 1996–2002 triple-round taillight ordering (outer amber 75 mm turn, inner twin red 80 mm brake/tail, center CHMSL, lower bumper backup lamps) verified across FD3S wiring/housing teardowns.
- **Japanese legal & JIS standards:** Parking beam clearance (2.3 m lanes / 2.1 m stalls), aisle width (3.5 m / 5.5 m), ventilation (14 m³/h/m²), and minimum illuminance (10 lx / 2 lx) verified from [e-Gov `駐車場法施行令`](https://laws.e-gov.go.jp/law/332CO0000000340); JDM plate size (`330 × 165 mm`, white/green private) from [e-Gov `道路運送車両法施行規則`](https://laws.e-gov.go.jp/law/326M50000800074); exit sign dual color polarity from [e-Gov `消防法施行令`](https://laws.e-gov.go.jp/law/336CO0000000037), [FDMA Notice](https://web.archive.org/web/20051106023358/http:/www.fdma.go.jp/concern/law/kokuji/hen52/52030103020.htm), and [JIS Z 8210:2020](https://kikakurui.com/z8/Z8210-2020-01.html); fire pipe red+white bands from [JIS Z 9102:1987](https://jis.eomec.com/jisz91021987); FL40S tube dimensions (1,198 × 32.5/28 mm, 4200K/5000K) from [Toshiba Lighting](https://saturn.tlt.co.jp/pdocs/s/FL40SSN37); JIS Z 9110:2010 lux table from [GS Yuasa](https://gyls.gs-yuasa.jp/jp/products/LED/doc/technic/06.php); steel trench grates (JIS A 5372, 150–300 mm) from [Chubu Catalog](https://www.chubu-net.co.jp/kenzai/pdf/23-steelgrating.pdf).
- **Rendering equations:** Karis 2013 tube/sphere MRP & $\alpha' = \operatorname{saturate}(\alpha + r/(3d))$ verified verbatim from [UE4 SIGGRAPH 2013 PDF](https://cdn2.unrealengine.com/Resources/files/2013SiggraphPresentationsNotes-26915738.pdf) & v2 sign-fix PDF; Lagarde/de Rousiers Frostbite capsule tube light from [Frostbite PBR v3.2 PDF](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/course-notes-moving-frostbite-to-pbr-v32.pdf); Filament dual-lobe clearcoat BRDF from [Filament PBR Spec](https://google.github.io/filament/Filament.md.html); Khronos PBR Neutral from [KhronosGroup/ToneMapping](https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md); Narkowicz ACES from [knarkowicz.wordpress.com](https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/); Minimal AgX from [IOLITE](https://iolite-engine.com/blog_posts/minimal_agx_implementation); IEC 61966-2-1 sRGB transfer function from [Khronos EXT_sRGB](https://registry.khronos.org/OpenGL/extensions/EXT/EXT_sRGB.txt); analytic box filtering from [Inigo Quilez](https://iquilezles.org/articles/filterableprocedurals/).

### Computed / Numerically Verified Against Repo Parameters
- Tone-mapper hue/saturation outputs in §4.4 evaluated numerically in Python on exact `rx7drift` linear colors (`{0.62, 0.035, 0.03}`, `{3.0, 0.18, 0.12}`, `{2.16, 1.08, 0.12}`).
- Linear `±0.5/255` dithering amplification (`9.75` at `lin = 0.001`, peaking at `12.69` at `lin = 0.002`, `12.04` at `lin = 0.003`, `0.50` at `lin = 0.80`) recomputed and verified directly via IEC 61966-2-1.
- Headless Metal baseline capture measurements (9 shots at 1280×720: `floor_mid = 0.741–0.829` sRGB; mirror gap `+6.1 cm` Y / `+8.9 cm` Z; headlight lid overhang `+8.8 cm` at `x = 1.80`; shadow alpha `0.021` at rocker / `0.070` at bumper) verified directly against the unmodified `main` build.
- `environment()` reflection mismatch (`z ∈ {-20.0, -10.25, -0.5, +9.25, +19.0}` vs. actual `{-19.0, -9.25, +9.25, +19.0}`) and center-of-garage light count (`20` fixtures within `24 m` at `(0,0)`, 16th at `22.20 m`) computed directly from `garage.cpp:77-80` and `shaders.hpp:95,209`.
- Tire outer radii (`0.3157 m` for 225/50R16, `0.3216 m` for 235/45R17, `0.3179 m` for 255/40R17) computed from ETRTO/ISO tire sizing formulas.

### Design / Artistic Choices & Unverified Assumptions (Clearly Separated)
- **Material artistic tuning:** Suggested `metallic = 0.18`, `roughness = 0.34`, `clearCoatRoughness = 0.07` for Vintage Red, puddle roughness `0.06`, and cool-neutral fluorescent RGB `{0.94, 1.00, 0.96}` are physically plausible starting points that require in-engine visual calibration after integrating PBR Neutral and tube lights.
- **Pop-up headlight exact open angle & double-bubble valley depth:** The `~38°–42°` pod pivot angle and `14–18 mm` roof valley dip are ergonomic/stylistic estimates (Mazda's official press releases do not publish exact CAD coordinates for the roof depression or pod pivot linkage).
- **Performance projection:** Estimating 60–120 Hz on M1+ for +40–60 ALU ops/fragment and +35–45k static vertices is an architectural estimate grounded in Apple TBDR specs, not an empirical GPU frame-time profile — validate with Xcode Metal System Trace / HUD FPS counter after implementation.
