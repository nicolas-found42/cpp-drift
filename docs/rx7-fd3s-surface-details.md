# Mazda RX-7 FD3S Series 8 / Spirit R: surface details for a procedural renderer

Companion to `rx7-fd3s-reference-images.md` (the photo catalogue and its Q1–Q7 findings) and
`rx7-fd3s-model-research.md` (the body-proportion spec). This file covers **surface detail only** —
shut lines, lamp construction, emblem geometry, small trim parts and the tyre footprint. Body
proportions are already calibrated elsewhere and are not repeated here.

Compiled 2026-12-06. Photo IDs in square brackets (`[c064]`, `[b1_06]`) refer to the catalogue.
Part numbers are Mazda OEM unless stated.

## How to read the numbers

Every entry carries one of three confidence labels:

| Label | Meaning |
|---|---|
| **measured** | Read off a photo or drawing at a known scale. The ± figure is the real uncertainty, not the arithmetic. |
| **derived** | Computed from other numbers here (load, pressure, wheel diameter, a stated ratio). The inputs are listed. |
| **assumed** | No direct evidence. A typical value for a 1990s Japanese production car, stated so the renderer has something to use. |

Two things limit the photo measurements and are worth stating once:

1. **Resolution floor.** The best side photo `[b1_06]` is 2.03 mm/px; the front `[c056]` and rear
   `[c062]` are about 1.1–1.4 mm/px. A 4 mm gap is therefore 2–4 px wide. At that size the dark
   line you measure is the gap **plus the shadow it throws**, so photo widths are upper bounds and
   the realistic error is ±1 mm even where the arithmetic looks tighter.
2. **No body manual for gaps.** The bodyshop manual (Pub `3256-10-92A`, pp. 15–22, local copies in
   `.afk/refs/drawings/`) contains only body-in-white datum dimensions. Page 24 (manual p. 21) was
   checked specifically: it is a datum-point sheet (`993 / 1242 / 1293 / 773 / 728 / 690 / 741 mm`
   between body holes), not a fit-and-finish table. **Mazda published no panel-gap specification for
   this car that I could find**, so all gap widths below are photo measurements and the ranges are
   honest.

## Quick reference: the numbers a renderer needs

| Feature | Value | Confidence |
|---|---|---|
| Door shut line, dark width | 4–5 mm | measured |
| Bonnet leading edge to bumper | 1.5–2.5 mm | measured |
| Bonnet side (hood-to-fender) | 2.5–4 mm, hood ~1–2 mm below fender crest | measured |
| Hatch panel to quarter panel | 4–6 mm | measured |
| Hatch glass to paint joint | 1–2 mm seam behind a 15–20 mm black frit band | derived |
| Front combo lamp lens | ~220 × 78 mm, two round bowls Ø 50 / 56 mm | derived |
| Kouki tail circles | 80 / 80 / 75 mm, 16.5 mm apart | measured |
| Front M emblem | 80 × 49 mm, aspect 1.6 | measured |
| Rear M emblem | 80 × ~50 mm | measured |
| `RX-7` rear badge | 116 × 22 mm | measured |
| `mazda` rear badge | ~110 × 20 mm | measured |
| Fuel door | Ø 150 mm | measured |
| Tyre patch, 235/45R17 @ 2.2 bar | 195 × 73 mm | derived |
| Tyre patch, 255/40R17 @ 2.2 bar | 215 × 66 mm | derived |
| Wheel-arch lip, visible rolled band | 5–8 mm | measured |

---

## 1. Door shut lines

**Source:** `[b1_06]` (2048×1365 near-orthographic left profile, 2.03 mm/px, scaled on the 2425 mm
wheelbase). Front axle falls at x = 383 px, rear axle at x = 1578 px, ground at y = 1105 px in that
file. Seam traces were read from 6× crops of the same file.

### Width

- **Measured dark width: 4–5 mm** at mid-door. The intensity profile across the seam at y = 900
  reads `34, 15, 9, 23, 37` — a 2 px black core with a 1 px penumbra each side. At 2.03 mm/px that
  is 4.1 mm of core and about 6 mm including the shading.
- **It is a real gap, not a scribed line.** The profile has no bright return on either side of the
  dark core; the door skin and the fender simply end, and the shadow between them is what you see.
  There is a soft highlight along the fender side in raking light, which is the paint roll-over on
  the gap edge, not a step.
- The rear door cut measures the same within the resolution of the photo. Both cuts come off the
  same tooling, so model them at the same width.
- **Renderer value: 4.5 mm gap, 1.0–1.2 mm edge roll on each side, 0.6 mm deep shadow before the
  black falls off.** Below about 3 mm the FD stops reading as a 1990s car; above 6 mm it reads as a
  badly rebuilt one.

### Front shut line: where it runs

Traced in `[b1_06]`, coordinates as (mm aft of the front axle, mm above ground):

| Point | Aft of front axle | Height |
|---|---:|---:|
| Top end, at the base of the A-pillar, where it meets the black belt moulding | **860** | **818** |
| Forward-most point, at repeater height | **737** | 517 |
| Bottom end, where it rounds into the rocker seam | **765** | 258 |

So the seam **starts at the beltline at the A-pillar foot**, bows **forward ~120 mm** as it drops
past the fender vent, then straightens and turns **rearward ~30 mm** into the sill. It does not run
vertically and it does not run into the cowl — the A-pillar trim caps it.

Relative to the front wheel arch: the arch's trailing edge at hub height is 369 mm aft of the axle,
so the door cut sits **370 mm behind the arch at the bottom** and **490 mm behind it at the top**.
The whole fender vent / Spirit R badge / scoop group lives in that gap.

### Rear shut line: where it runs

| Point | Aft of rear axle (negative = ahead of it) | Height |
|---|---:|---:|
| Top end, at the rounded rear tip of the side glass | **428 ahead** | **889** |
| Beltline crossing | 410 ahead | 846 |
| Bottom end, T-junction with the rocker seam | **666 ahead** | 369 |

The signature move: from the glass tip the seam sweeps **forward 238 mm** on its way down to the
sill, following the Coke-bottle haunch. It is never vertical. `[c060]` and `[c118]` show the same
curve from other angles.

Top-to-top the door is 1137 mm long (860 aft of the front axle to 428 ahead of the rear axle), which
matches the bodyshop manual's door-opening figure `A–D = 1147 mm` (p. 20) to 10 mm. That is a useful
sanity check on the trace.

### Rocker / sill seam

The bottom edge of the door runs roughly horizontally from (765 aft, 258 high) to (666 ahead of the
rear axle, 369 high) — it **rises ~110 mm toward the rear**, following the rocker kick-up. Same 4–5 mm
width.

---

## 2. Bonnet shut lines and leading edge

**Source:** `[c056]` (2560×1920 straight-on front, 1.415 px/mm derived from the 330 × 165 mm JDM
display plate in the same frame) and `[c059]` (2560×1920 front 3/4 left).

### Leading edge

- **The bonnet meets the bumper with a visible but very narrow gap: 1.5–2.5 mm.** A vertical
  intensity profile through the seam at x = 1500 reads `204, 46, 40, 148` — a two-pixel near-black
  core at 1.4 px/mm, i.e. ~1.4 mm, with almost no penumbra. This is the tightest shut line on the
  car.
- **Why it is so tight:** the bumper cover's upper flange tucks **under** the bonnet's leading
  edge. You are looking at an overlap, not a butt joint, so only the shadow line shows. Model it as a
  butt joint with a 1.5 mm gap and a 1 mm step down onto the bumper; that reproduces the photo.
- **Router:** the seam runs transversely across the nose, meeting each pop-up lid aperture at its
  lower-inboard corner. In `[c056]` it sits at y ≈ 833 px beside the left lid, **dips ~10 mm at the
  centreline** (y ≈ 850), and rises again to y ≈ 844 on the right. The dip follows the nose crown.
- The bonnet edge is **5–8 mm above** the top of the Mazda emblem at the centreline; the emblem is
  entirely on the bumper, not the bonnet [c056].

### Side seams (bonnet to fender)

- **Measured 2.5–4 mm** in `[c059]`, narrowing to ~2 mm along the flat run beside the pop-up lid and
  opening to ~5 mm at the rounded front corner.
- **The bonnet sits 1–2 mm below the fender crest.** In `[c059]` the fender lip carries a bright
  reflection immediately above the dark gap; the bonnet surface does not. Model a small step, not a
  flush joint — this is what makes the FD's twin fender crests read.
- **Router:** from the pop-up aperture's inboard edge the seam runs **rearward and outboard** along
  the top of the fender, curving outside the A-pillar base at the cowl. It is a clamshell-style
  hood whose side seams flare outward at the rear — not a parallel-sided hood.

---

## 3. Hatch and rear glass shut lines

**Source:** `[b1_07]` (2025×1350 rear 3/4 right, ~2.5 mm/px from the 305 × 152 mm US dealer plate)
and `[c062]` (straight-on rear).

- **Hatch panel to quarter panel: 4–6 mm**, measured as a 2–3 px line in `[b1_07]`. The seam runs
  outside the glass, roughly parallel to it, with a strip of painted hatch metal between the glass
  surround and the seam. It is a conventional gapped joint, wider than the door gaps because the
  hatch carries a weather seal.
- **Glass to paint: flush, no visible rubber lip.** In `[b1_07]` the glass reads as sitting level
  with the painted deck with only a thin dark line at the joint (3–6 px, ≈ 8–15 mm at that scale,
  which is certainly over-read). There is no chrome or bright trim and no raised seal on the outside
  — the seal is under the glass. The FD hatch glass is bonded, and the visible black band is the
  **ceramic frit** printed on the glass, not a gap.
- **Frit band:** reads 20–30 px wide in `[b1_07]` (50–75 mm at that scale — too wide for a frit,
  so this is the frit plus the blacked-out edge of the frame seen at a shallow angle). For rendering,
  a **12–18 mm** frit band inside the glass edge is the right order and matches `[c062]`'s look.
- **Renderer recipe:** 1.5 mm seam, 0.8 mm edge roll, 15 mm black frit fading over 8 mm, no
  chrome. The hatch reads as a black-outline bubble, not a framed window.

---

## 4. Front combination lamp (Series 8 bumper indicator)

**Source:** `[c064]` (1920×1440 close-up of the lamp, `[SPIRIT R Type A (7)]`), cross-checked
against `[c056]`. Part `F138-51-060B` / `070B`, maker's mark **STANLEY** moulded into the lens
(visible in `[c064]`). Mazda's own 1998-12-15 release describes them only as "newly designed, larger
front combination lamps" — no dimensions are published.

### Shape and size

- **Almond / swept-wedge outline**, sharper at the inboard point, fuller and rounder at the outboard
  lobe, with a **ribbed border** moulded into the lens perimeter (a ring of short radial flutes).
- **Derived size: ~220 mm wide × ~78 mm tall.** Two independent readings agree: the lens in `[c064]`
  measures 1490 × 515 px, and the two bowls in the same frame measure 330 and 370 px. If the bowls
  are 50 and 56 mm (the only sizes that make the pair read correctly against the lens), the scale is
  6.7 px/mm, giving 222 × 77 mm. The `[c056]` bounding box of 354 × 188 px at 1.415 px/mm gives
  250 × 133 mm, but that box includes the painted recess and its shadow. **Use 220 × 78 mm, ±8 %.**

### Internal construction

- **Two round reflector bowls per lamp, not a grid of cells.** One clear/white, one amber:
  - **Inboard bowl — clear park lamp, Ø ~50 mm**, multi-faceted chrome-look reflector with a clear
    bulb.
  - **Outboard bowl — amber turn lamp, Ø ~56 mm**, faceted amber reflector, amber bulb.
- **Facets:** each bowl is a single free-form faceted reflector, not a matrix of separate cells.
  The pattern reads as **concentric rings of facets, roughly 8–12 rings** in the clearer sectors of
  the amber bowl, with occasional radial divisions. Individual facet counts per ring cannot be
  resolved even at 3× on a 1920 px frame; do not model an exact count, model concentric rings with
  a pseudo-random radial break-up.
- **Chrome bezel ring: present as a bright rim, but it is not a separate part.** Both bowls have a
  thin bright edge that stands out against the dark charcoal housing, and it is very likely the
  reflector's own rolled rim catching the light rather than a chrome ring. `[c064]` cannot separate
  the two. **Render a 1.5 mm bright rim on the bowl edge**; do not model a separate bezel torus.
- **Housing:** dark charcoal / near-black mask bezel behind a single clear polycarbonate cover. The
  cover has a slight crown; there is no visible bulb dome through the lens.

### Position in the bumper

- Set in a **moulded pocket that follows the lens outline**, with a **painted margin of ~15–25 mm
  above and ~30–40 mm below** the lens (measured 20–40 px above, 45–60 px below at 6.7 px/mm in
  `[c064]`; note this is the recess, not the seam).
- The lens is **flush-to-slightly-recessed** — it does not stand proud. A thin dark seam follows the
  perimeter; roughly **1.5 mm**.
- Sits directly above the outer bumper duct, inboard edge at about |z| = 0.44 m, outboard at 0.66 m,
  and follows the nose's rearward sweep from x ≈ 2.01 m inboard to 1.88 m outboard (matching the
  body spec). Spirit R cars have **no fog lamps** in the ducts below; Type RS/RB cars do.

---

## 5. Kouki round tail lamp cluster

**Source:** `[c065]` (left lamp close-up), `[c062]` (straight-on rear, used for the scale),
`[b1_07]`, `[c133]`. Owner measurements from RX7Club threads (see Sources).

### The optics

- **Three round optics per side**, outboard to inboard: **amber turn, red, red.** The two reds are
  the same size; the amber is one size smaller.
- **Diameters: 80 mm (both red), 75 mm (amber).** This is the figure owners converge on across
  several independent threads ("75 and 80 mm are used for the oem taillights", "the real 99 circles
  are 75 and 80 mm"); one thread quotes 81/83 mm as a hand measurement, and 85 mm is a common
  aftermarket oversize that everyone agrees looks wrong. Photo check in `[c062]`: the three circles
  measure 74, 68 and 56 px wide and 76, 74 and 67 px tall, ratios 0.90 : 0.97 : 1.0 against the
  expected 0.94 : 1 : 1 — consistent, with the width losses coming from thresholding the shadowed
  edges. **Use 80 / 80 / 75 mm.**
- **Gap between adjacent circles: 16.5 mm** edge to edge (RX7Club, quoted directly: "The space
  between the two circles are 16.5mm also"). The close-up ratio (0.15–0.2 × diameter ≈ 12–16 mm)
  agrees within the reading error.
- **Distance from the lens edge:** at the ends, about **0.3 × diameter ≈ 24 mm** from the circle
  edge to the lens edge at mid-height; at the top **~5–8 mm**; at the bottom **~8–12 mm**. The
  circles sit high in the lens, with a wider dark strip below them. The end margins are visibly
  wider than the gaps between circles.
- **No chrome ring.** The circles are bordered by the shared black backing and separated by thin
  vertical divider ribs (clearest between the amber and the first red). Their own rims are moulded
  and catch light occasionally but there is no continuous chrome bezel.

### The lens

- **Unlit it is dark, smoked, nearly black over the backing — not bright red.** Confirmed in
  `[c065]`, `[c062]`, `[c133]`, `[b1_07]` and on the factory Brand Space car, so the smoked finish is
  stock, not a modification. The colour lives in the three round inserts; the surrounding lens is a
  dark gloss.
- **Lens outline:** a long, shallow, asymmetric "bracket" shape — top edge nearly flat over the two
  reds, lower edge bowing down and then sweeping up at the outer end, outer end broader and more
  rounded than the inner end. Each side's lens is roughly **270–300 mm wide × 95–110 mm tall at the
  circle station**, flaring to ~135–150 mm tall at the outer end where the pod drops.
- **Micro-optics:** each circle has a **dense moulded pillow grid** (square-ish cells, pitch of the
  order of 3–4 mm) plus a radial reflector hot-spot. The individual cells are at the resolution
  limit of `[c065]` and cannot be counted; the grid is what gives the unlit lamp its texture.
- **Recess:** each bucket sits roughly **20 mm behind the outer acrylic cover**, which is why the
  circles go dark and flat as you move off-axis.

---

## 6. Mazda "M" emblem, front

**Source:** `[c056]` straight-on front (8× crop), scale 1.415 px/mm from the JDM plate. Part
**`F138-51-731`** (the 1999-spec front mascot; the pre-Series-8 Efini badge was `F100-51-731A`).

- **Measured 112 × 69 px = 79 × 49 mm.** Call it **80 × 49 mm, aspect 1.6:1, ±2 mm.** The rear
  emblem measures 80 mm wide from an independent scale (below), so 80 mm is solid; the height is the
  softer number — the badge's soft chrome edge is hard to threshold, and a true 52–54 mm is possible.
- **Shape:** a closed, horizontally stretched oval ring with two swept arms rising from the upper
  sides and meeting in a sharp downward point — the flying M. The point stops short of the lower rim,
  leaving a small painted gap inside the oval at the bottom. The ring is **closed all the way round**;
  it is not open at the bottom.
- **Mounting:** it sits **directly on the painted nose crown, standing slightly proud**. There is no
  recess, no plinth and no separate backing panel in `[c056]`; only a thin contact shadow along the
  lower edge. The badge is tilted back with the nose surface (of the order of 25–30° from vertical),
  so from straight ahead it foreshortens slightly in height.
- **Finish:** bright chrome over ABS, with the recessed inner face of the oval in a slightly darker,
  satin chrome. No colour fill on the Series 8 badge (the red/black Efini badge is the earlier part).

---

## 7. Rear badge set (Spirit R)

**Source:** `[c062]` straight-on rear (scale 1.10 mm/px from the 80 mm tail circles), 3× crop of the
badge band; `[c061]`, `[b1_07]`.

**A Spirit R carries exactly three rear badges and none of them says "Spirit R".**

| Badge | Position | Size | Confidence |
|---|---|---|---|
| Mazda **M** (chrome, part `F141-51-731A`) | On the centreline, on the hatch panel, directly above the round hatch lock | **80 × ~50 mm** | measured |
| **`RX-7`** (chrome script) | Left of centre, inboard of the left lamp | **116 × 22 mm**, centre 286 mm left of centreline | measured |
| **`mazda`** (chrome, lowercase) | Right of centre, inboard of the right lamp | **~110 × 20 mm**, centre ~282 mm right of centreline | measured |

- **Spacing check:** the gap from the right-hand extreme of `RX-7` to the nearest edge of the M
  measured **188 mm** in `[c062]`. RX7Club's widely-quoted figure is **185 mm**, and "the R in RX-7
  is 50 mm from the shut line / taillight return". Two independent routes agreeing to 3 mm is the
  best-verified number in this document.
- **Vertical alignment:** the two wordmarks share a baseline; the taller M is centred on the same
  band and extends above and below them by roughly 10 mm each way. `mazda` sits ~2 mm higher than
  `RX-7` in the photo, which is almost certainly build tolerance — model them level.
- **All three sit directly on the paint with no recess and no plinth**, each with a thin contact
  shadow. The hatch lock below the M is a **~22 mm** chrome-rimmed keyhole in a small circular
  recess; the visible chrome ring measures ~32 mm across.
- The **fender badges** are the only "Spirit R" marks on the car — one per side, aft of the amber
  repeater (see the catalogue's Q1 for their size and artwork).

---

## 8. Fuel filler door

**Source:** `[b1_06]` (photogrammetry), `[c060]`, `[b1_04]`, `[c061]`.

- **Diameter 150 mm** (measured radius 37 px × 2.029 mm/px → Ø 150 mm). The catalogue's earlier 152 mm
  and the body spec's Ø 148 mm both fall inside the reading error; **use Ø 149 mm**.
- **Position:** centre **428 mm aft of the rear axle**, **672 mm above the ground** (measured);
  the catalogue's 645 mm comes from a slightly different ground reference — treat 645–672 mm as the
  band. Left side only, high on the haunch, directly behind the rear arch.
- **Flush, no finger notch.** The door is a shallow dish pressed into the quarter panel, released by
  cable from the cabin. The shut line is a **1.5–2 mm** ring, visibly finer than the door gaps, and
  there is no external lever or recess to grab.
- **Renderer note:** the dish is **2–3 mm deep at the centre**, not flat. A perfectly flat disc reads
  as a decal.

---

## 9. Tyre contact patch

**Derived, not measured.** Inputs: Spirit R kerb weight 1,280 kg (JDM catalogue figure), 50:50
static distribution (Mazda's own claim for the FD, and the reason the car is famous), so 320 kg per
corner; cold inflation 2.2 bar (220 kPa), the usual JDM FD road setting; tread contact width taken
as ~83 % of section width (195 mm for the 235, 215 mm for the 255).

| | 235/45R17 front | 255/40R17 rear |
|---|---:|---:|
| Load per tyre | 320 kg = 3,139 N | 320 kg = 3,139 N |
| Contact area at 2.2 bar | 143 cm² | 143 cm² |
| **Contact patch** | **195 × 73 mm** | **215 × 66 mm** |
| At 2.0 bar | 195 × 80 mm | 215 × 73 mm |
| At 2.4 bar | 195 × 67 mm | 215 × 61 mm |

- Area scales as load ÷ pressure, so **pressure moves patch length, not width** — the width is set by
  the tread and the rim. If the renderer wants a single pair of numbers, use **195 × 73** and
  **215 × 66 mm** and vary the length ±10 % with load.
- The patch is a rounded rectangle with heavily rounded ends, roughly 8:3 (front) and 10:3 (rear).
  The tyre's static loaded radius drops ~10–12 mm from the unloaded 321 mm, which is what puts the
  sidewall bulge at the bottom of the tyre.
- Do **not** compute the patch from a torus deflection model: it over-predicts length by 2× because
  the steel belt resists flattening. The pressure method is the one that matches measured footprints.

---

## 10. Wheel-arch lip

**Source:** `[c066]` (front left wheel and fender, 1920×1440), `[c118]` (3840×2880 fender detail),
`[c060]`.

- **Yes, there is a rolled lip, and it is visible as a bright band.** Measured in `[c066]` against
  the 17″ rim (560 px for 431.8 mm, 0.771 mm/px): the painted edge band is **6–10 px = 5–8 mm**
  wide before it drops into the shadow of the well.
- **What that band is:** the outer paint roll-over, not the full lip. The metal turns inboard behind
  it; the inboard return is not visible in any of the photos (no shot looks up into the arch), so the
  full lip depth is **assumed at 18–22 mm**, which is what the bodyshop manual's arch section implies
  and what the body spec already uses.
- **Renderer value:** 5 mm radius on the outer roll, 20 mm inboard return, then the dark liner. A
  hard 90° edge here is the single most obvious tell that a car mesh is procedural.
- The lip is **continuous and even** all round — no flare, no flat spot at the top, and the same
  treatment front and rear. The rear arch lip sits ~20 mm further outboard than the front at the
  same station, following the wider rear track.

---

## 11. Materials, for the shader

Small stuff that decides whether the details above read:

| Part | Material | Notes |
|---|---|---|
| Door / bonnet / hatch shut lines | body paint, then black | The gap interior is **near-black satin**, not shadow-grey. Paint rolls over the gap edge by ~1 mm and catches a highlight there. |
| Belt moulding (top of door skin) | matte black rubber, ~14 mm wide | Runs the full length under the side glass, sits slightly proud. This is the strongest horizontal line on the side view. |
| Window surround | satin black, ~14 mm | Frameless glass, one continuous teardrop; the surround is the only black frame. |
| Front combo lamp lens | clear polycarbonate, slight crown | Ribbed/fluted border ring; behind it a charcoal mask. |
| Tail lamp lens | **smoked red-black acrylic**, gloss, ~20 mm thick visually | Dark and near-black unlit; the red only lives in the three circles. Pillow-grid texture inside each circle. |
| Front / rear M emblem | bright chrome over ABS, satin inner face | Stands ~2 mm proud; no recess. |
| `RX-7` / `mazda` badges | bright chrome, flat-faced | Sit ~1.5 mm proud with a contact shadow. |
| Fuel door | body paint, **2–3 mm dished** | 1.5–2 mm shut line. |
| Arch lip | body paint, 5 mm roll | The highest-curvature painted surface on the car; it needs the tightest normal continuity. |
| Bumper covers (front/rear) | urethane, painted | Softer reflection than the steel panels — slightly lower clearcoat gloss and a broader highlight. The shut lines where bumper meets steel are where this shows. |

---

## Sources

**Primary**

- Mazda Motor Corporation, *The New Mazda RX-7 Powered by 280 PS Rotary Engine*, 1998-12-15 —
  <https://newsroom.mazda.com/en/publicity/release/1998/9812/981215be.html>. Confirms the new front
  bumper with pentagon intake, "newly designed, larger front combination lamps", the 4-step rear
  spoiler and the 235/45ZR17 + 255/40ZR17 tyre fitment. Gives **no** exterior dimensions, lamp
  dimensions or panel gaps.
- Mazda Motor Corporation, *Mazda Launches Limited Edition "RX-7 Spirit R"*, 2002-03-25 —
  <https://newsroom.mazda.com/en/publicity/release/2002/200203/0325e.html>. Trim and equipment only;
  nothing on badges or surfaces.
- Mazda, *RX-7 (FD3S) Bodyshop Manual*, Pub `3256-10-92A`, pp. 15–22 (local:
  `.afk/refs/drawings/`). Body-in-white datums only. Page 24 (manual p. 21) checked for gap
  specifications: none present.
- Mazda parts: front mascot `F138-51-731`, rear mascot `F141-51-731A`, front combination lamp
  `F138-51-060B` / `070B`, fuel lid `FD01-42-41X`.

**Owner measurements**

- RX7Club, *99 spec tail light circle diameters?* —
  <https://www.rx7club.com/3rd-generation-specific-1993-2002-16/99-spec-tail-light-circle-diameters-111342/>
  ("75 and 80 mm are used for the oem taillights").
- RX7Club, *instructions 99 spec tail light conversion* —
  <https://www.rx7club.com/3rd-generation-specific-1993-2002-16/instructions-99-spec-tail-light-conversion-308428/>
  ("The space between the two circles are 16.5mm also").
- RX7Club, *Placement for 99 spec emblems?* —
  <https://www.rx7club.com/3rd-generation-specific-1993-2002-16/placement-99-spec-emblems-1168612/>
  ("The R/H extreme of the 7 was 185mm from the closest edge of the flying M badge. The R in RX-7 is
  50mm from the shut line / taillight return"). The thread body is behind Cloudflare and could not
  be read in full; the quoted lines are from the indexed text and were independently reproduced on
  `[c062]` to within 3 mm.

**Photos** — all IDs as catalogued in `rx7-fd3s-reference-images.md`, local copies under
`.afk/refs/`. Measurements in this file used `b1_06` (side photogrammetry), `c056` (front scale),
`c059` (bonnet/fender), `c062` (rear scale), `c064` (front lamp), `c065` (tail lamp), `c066`
(arch lip), `b1_07` (hatch).

## Not verified

- **Any official panel-gap figure.** Mazda published none that I could find, and the bodyshop manual
  has no fit-and-finish table. Every gap width here is a photo measurement at 1.4–2.0 px/mm, i.e.
  ±1 mm at best. The door gap of 4–5 mm is the best supported; the bonnet's 1.5–2.5 mm is a
  two-pixel reading and could be 3 mm.
- **Whether the door skin is flush or slightly proud of the fender.** The photos show a highlight on
  the fender side of the gap but not a measurable step. Modelled as flush.
- **The hatch glass joint.** No photo resolves the joint under the glass edge. "Flush, frit, no
  chrome" is inferred from the outside appearance; the glass-to-frame bond line and the seal's
  section are unknown.
- **Front combination lamp dimensions.** 220 × 78 mm is derived, not published, and rests on
  assuming the two bowls are 50 and 56 mm. A ±10 % error is possible. No Mazda or Stanley drawing
  was found.
- **Facet count in the lamp bowls.** The concentric-ring structure is visible; the number of facets
  per ring is not resolvable at any available resolution.
- **Whether the bright rim around each lamp bowl is a separate chrome bezel** or the reflector's own
  rolled edge. Photos cannot separate them.
- **Tail lamp lens outer dimensions.** The circle diameters are well verified; the overall lens
  width/height is read from one straight-on photo and is ±10 %.
- **Whether the two red tail lamps are tail or brake.** No lit or night photo exists (carried over
  from the catalogue's "Not verified").
- **Front M emblem height.** 49 mm measured; the soft chrome edge could be hiding 3–5 mm. Width
  (80 mm) is confirmed two ways.
- **Tyre contact patch.** Entirely derived from kerb weight, 50:50 distribution, 2.2 bar and an
  assumed 83 % tread contact ratio. No footprint was measured. The rear figure also assumes the
  static distribution is 50:50 with a driver aboard, which shifts it maybe 1 %.
- **Wheel-arch lip depth.** Only the 5–8 mm outer band is measured; the 18–22 mm inboard return is
  assumed.
- **Spirit R rear badge content.** Three badges (M, RX-7, mazda) and no Spirit R script were seen on
  the factory Brand Space car and the BaT car. Whether any market or trim variant got an extra rear
  badge is unknown.
- **Fuel door ground height.** 672 mm from `[b1_06]` versus 645 mm in the catalogue, from different
  ground references. The 27 mm spread is not resolved.
