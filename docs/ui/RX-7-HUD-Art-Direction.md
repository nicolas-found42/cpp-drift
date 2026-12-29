# RX-7 Drift — Instrument Cluster Art Direction

**Revision 1997.12 · Tokyo / Night Shift**

## 1. Objective

Refine the in-game UI of RX-7 FD3S Garage Drift — not the terminal trainer dashboard — so that it
reads as the work of a specific design culture rather than a generic game overlay. The target is the
farthest practical thing from an "AI-generated" HUD: no glassmorphism, no violet neon gradients, no
generic sci-fi chamfer cards, no stock interface kit, and **no generative images**. Every asset in
this pass is deterministic: vector artwork, OpenType outlines, signed-distance fields, a procedural
material graph, and CAD geometry.

Gameplay must not move: physics, scoring, controls, audio synthesis, course geometry and the AI are
untouched. What changes is the visual system that renders the existing HUD state.

## 2. Research: what was wrong with the old HUD

The baseline (captured in `docs/ui/sources/media/before-telemetry.png`) was functional and fast but
looked like a debug overlay:

- a single 5×7 LCD bitmap font carried every role, from a 4,000-point drift-combo readout to helper
  copy, so hierarchy had to come only from scale and colour;
- nearly every element sat on the same opaque charcoal rectangle;
- the always-visible control card occupied almost a quarter of the viewport and still competed with
  the telemetry table;
- labels were long machine strings ("DRIFT!", "TOTAL", "CAM CHASE", "STREET 325PS") with no
  editorial voice, and there was no sense of place beyond the course name;
- the tachometer was a thick ring of chunky wedges; the score was a plain box with a thin slip bar.

The actual game art underneath is strong: a red FD3S in a moody 1990s Tokyo parking structure, with
Japanese wayfinding, hazard-striped pillars, sodium and fluorescent light. The interface should feel
like it belongs to that building and that era without imitating a generic cyberpunk game.

## 3. DIV — three directions

### A. Neon telemetry / glass cockpit (rejected)

Large translucent panels with blurred backgrounds, violet/cyan gradients, thin neon strokes and
monospaced sci-fi type. It would look contemporary, but it is the default visual language of current
generated game concepts and would cover the carefully built garage lighting. Rejected.

### B. Magazine-flat minimalism (rejected)

Purely editorial black-and-white typography with no panels, like a motorsport annual. Beautiful in a
still, but loses contrast against smoke, night skyline and wall signage in motion, and removes useful
telemetry affordances. Rejected as the primary system.

### C. Bayside service counter, 1997 (selected)

The HUD is a **timing tower printed on anodized graphite**: flat dark material plates with clipped
corners and hairline rules, warm bone ink, one signal vermilion for identity/action, safety amber for
drift scoring and warnings, and one cold teal reserved for clean telemetry. Typography is a
condensed grotesk for display and numerals, a mono face for machine labels and units, and a Japanese
Mincho serif for place and state accents. It borrows the confidence of late-90s Japanese tuning-shop
catalogues and timing boards without copying any existing game. This direction survives smoke,
night and daylight, and every mark can be produced deterministically.

## 4. SYN — the visual system

### Palette

| Token | Hex | Role |
|---|---|---|
| Bone ink | `#F2EDE3` | Primary numerals, labels, text |
| Signal vermilion | `#FF5B2E` | Floor tab, identity spine, gear badge, action rail |
| Safety amber | `#FFB31F` | DRIFT state, slip fill, banked callout, limiter warning |
| Bayside teal | `#6BCCBA` | Clean telemetry bars, pillar-clip and assist cues |
| Anodized graphite | `#0E1210` | Material-mode plate fill at 86% opacity with micro-grain |

Warning red (`#FF2E1F`) is reserved for crashes, scraping, zig-zag/circling penalties, redline and
muted/audio-off alerts. Dim warm grey and sand (`#EDC27A`) handle secondary metadata and Japanese
accents.

### Typography

- **Display — Noto Sans Condensed SemiBold** (from `storytold/craft-fonts`, OFL-1.1): course titles,
  combo numerals, speed and gear, banner headlines, table labels.
- **Mono — Liberation Mono Regular** (from `storytold/craft-fonts`, OFL-1.1): micro labels, units,
  key legends, FPS/physics line, status metadata.
- **Serif — Shippori Mincho Regular**, subset to 72 Japanese glyphs (from `storytold/craft-fonts`,
  OFL-1.1): Japanese course subtitles (`東京・第二地下駐車場`, `屋上デッキ`, `ジムカーナ`, …),
  controls heading (`操作`), telemetry heading (`計器`) and pause state (`一時停止`).

Each face is baked into a 96 px-em signed-distance-field atlas by `tools/build_hud_atlas.py`. The
shader converts the SDF to coverage with `fwidth`, so one glyph set stays crisp from a 320×200
window to 5K and on Retina displays.

### Layout (1280×720 reference)

At 1280×720 the logical unit is `u = 2 px`, margin `8u`; the screen is laid out on a 640×360 logical
grid and scales by integer `u` on larger displays.

- **Top-left identity**: vermilion floor tab (`B2F` … `RF`), large course title, Japanese subtitle in
  Mincho, small `/ FD3S / 13B-REW` mono suffix.
- **Score plate**: `DRIFT SCORE` micro header and status (`READY` / `DRIFTING` / `PILLAR`), 24u combo
  number with multiplier, a signed ±90° slip tape with engraved ticks and centre zero, then TOTAL and
  BEST columns. The slip gauge fills toward the side the tail hangs out; amber while drifting.
- **Utility row**: four hit-testable buttons (Mute, Reset, Pause, Camera) as slim plates with SDF
  pictograms and labels that collapse gracefully on narrow windows.
- **Telemetry (G)**: 163×92u graphite table, four wheel rows (load in kN, grip bar, slip angle in
  degrees), Ludwig/steering footer (`LSD … NM`, `COUNTER/STEER …`). The panel is appended last in both
  static and dynamic vertex partitions, preserving cache stability and the existing "leaves the rest
  alone" contract.
- **Controls (H)**: 238×54u plate with a three-row two-column control table and two compact legend
  lines. Hidden automatically when the viewport has no clear space for it.
- **Instrument cluster (bottom-right)**: anodized plate split by a hairline: left side has speed in
  condensed numerals, a vermilion gear badge, AUTO/MANUAL/HANDBRAKE mode, 13B-REW label and boost
  strip; right side is a 260° tachometer (140°→400° screen sweep, 37 ticks, 0–9 numerals, redline band
  from 8k–9k, live arc, needle, hub and RPM readout inside the lower dial).
- **Chassis strip above cluster**: four load pads around a top-view car silhouette, load coloured
  from dim → green → amber → red, plus a square G-ball with crosshair.
- **Session metadata (top-right)**: compact course, camera, paint, diff, engine map, assist/audio/pad
  state and FPS/physics line, right aligned and collapsible onto the camera line on short windows.
- **Centre banner**: chamfered graphite ribbon with a vermilion/teal/red spine, clamped between the
  left column and metadata; shrink steps 24u → 19u → 14u; exact wording preserved (`DRIFT!`,
  `PILLAR CLIP!`, `CIRCLING!`, `ZIG-ZAG!`, `SCRAPING`, `LINK IT`, `CRASH!`, `+N BANKED`).
- **Pause card**: full-screen dim plus a 340×156u chamfered panel — `PAUSED`, `一時停止`, key-cap rows
  for resume/reset/controls/telemetry/course/quit, and a session column with TOTAL/BEST and current
  setup.
- **Telemetry-free state**: all base vertices keep the same order whether telemetry is off or on, so
  the GPU-retained static buffer and static/dynamic vertex contract continue to work.

All panels remain inside the drawable, never overlap one another, and are tested across 17 window
sizes from 320×200 to 5120×2880 including portrait and narrow aspect ratios.

### Motion

Motion is data-driven and quiet: 8 Hz limiter blink on the active tach arc, needle, hub and gear
badge; the slip tape fills continuously; the banked banner shows for 1.6 s; nothing else animates
except existing HUD state transitions. No decorative idle animations were added, which keeps the
screen readable for a driver and keeps per-frame CPU cost unchanged.

## 5. Tool pipeline and provenance (storytold)

All visual assets were produced or composed with the Storytold open-source tools; no generative
image model (ArtCraft, Nano Banana, etc.) was used.

| Tool | Use in this pass | Source / output |
|---|---|---|
| **SCS → RESEARCH → DIV → SYN → CRIT → FORGE** | Planning, three-direction divergence, synthesis and adversarial review of real captures (text sizes, plate compositing, pause rule overlap, footer legibility, fp16 export regression). | This document, git history |
| **VectorCraft** | Rendered/optimised the 10-icon pictogram sheet and converted it to native `.vectorcraft`; rendered the RX-7 identity mark. | `docs/ui/sources/rx7-ui-icons.svg/.png/.vectorcraft`, `rx7-ui-mark.*` |
| **MaterialCraft** | Authored an anodized-graphite material graph from a fine bead-blast/brush height input; exported the basecolour tile used in the runtime HUD atlas; rendered a material-ball preview. | `hud-panel-material.sbs`, `hud-panel-basecolor.png`, `hud-panel-material-render.png` |
| **CADCraft** | Drafted the 260° tachometer geometry (37 ticks, 0–9 numerals, 8k–9k redline, 8250 rpm needle) as a real DXF and plotted it. | `tach-dial.dxf`, `tach-dial.png` |
| **FigCraft** | Composed the 1800×1260 layered design board with live text, palette swatches, plates, screenshots and footer; exported the PNG. | `rx7-hud-design.figcraft`, `docs/ui/rx7-hud-design.png` |
| **craft-fonts / FontCraft catalogue** | Supplied the three OFL faces and licence texts; the font manager app uses the same catalogue. Shippori Mincho was subset to the 72 glyphs actually used. | `game/assets/fonts/` + OFL files |
| **TextureCraft** | Created a baked PBR material-study project around a smart material on a rounded cube and rendered a 3D viewport preview. | `hud-material-texturecraft.tcraft`, `docs/ui/rx7-hud-material-study.png` |
| **StencilCraft** | Imported the SVG identity into its native cut format and exported a kerf-adjustable cut stencil. | `rx7-ui-mark.stencilcraft`, `docs/ui/rx7-hud-stencil.svg` |
| **PhotoCraft** | Resized final in-game captures to docs WebP assets and applied a gentle levels pass for the telemetry still. | `docs/media/hud-b2-garage.webp`, `hud-roof-deck.webp`, `rx7-hud-telemetry-photocraft.webp` |
| **LightCraft** | Developed the roof-deck capture with a mild exposure/contrast/shadows recipe and exported the hero still. | `docs/ui/rx7-hud-roof-lightcraft.webp` |
| **EffectCraft** | Built the 1280×720 title/comparison card as an editable `.ecproj` with native shape and text layers; rendered the title frame. | `rx7-hud-title.ecproj`, `docs/ui/rx7-hud-title-card.png` |
| **AniCraft** | Built the 960×540 ident card with native rect/text layers; exported GIF. | `rx7-hud-ident.anicraft`, `docs/ui/rx7-hud-ident.gif` |
| **SoundCraft** | Converted, peak-normalised and dithered the procedural garage idle sound bed to 48 kHz/16-bit stereo for the comparison reel. | `docs/ui/sources/media/rx7-hud-bed.wav` |
| **FilmCraft** | Edited the 12 s 1280×720 30 fps before/after reel (title → before → after → pause → roof → audio) and exported H.264/AAC MP4. | `rx7-hud-before-after.fcproj`, `docs/ui/rx7-hud-before-after.mp4` |
| **DeckCraft** | Built the four-slide dark design-review deck as a native `.deckcraft` presentation and exported PDF. | `RX-7-HUD-Review.deckcraft`, `docs/ui/RX-7-HUD-Review.pdf` |
| **DesignCraft** | Laid out the one-page A4 field sheet from Markdown into a native `.designcraft` document and exported print PDF/PNG. | `rx7-hud-one-pager.designcraft`, `docs/ui/RX-7-HUD-One-Pager.pdf/.png` |
| **GridCraft** | Maintained the layout/palette/verification metrics sheet, converted to `.xlsx` and round-trip checked it. | `docs/ui/RX-7-HUD-Metrics.xlsx` |
| **WordCraft** | Authored this art-direction document from Markdown into `.docx` and PDF. | `docs/ui/RX-7-HUD-Art-Direction.docx/.pdf` |
| **PDFCraft** | Combined the WordCraft body, title card and design-board pages into the final PDF; checked structure and audit. | `docs/ui/RX-7-HUD-Art-Direction.pdf` |

## 6. Runtime implementation

- `tools/build_hud_atlas.py` rasterises the three faces at 96 px em, computes signed distance fields
  with SciPy distance transforms, packs 297 glyphs, 10 VectorCraft icons and the 128×128 MaterialCraft
  graphite tile into a 2048×1536 RGBA8 atlas, and RLE-compresses the four channels into
  `game/hud_atlas.cpp` (1,088,261 bytes encoded). The metric/UV tables live in `game/hud_atlas.hpp`.
- `game/hud.hpp/.cpp` now emit quads with `uv` and a `mode` attribute: mode 0 samples SDF coverage
  from the alpha channel, mode 1 multiplies a plate colour by the repeating graphite tile. The vertex
  is 36 bytes and stays `static_assert`-checked against MSL.
- `game/shaders.hpp` and `game/renderer.cpp` upload the atlas once as a shared `RGBA8Unorm` texture
  and add the SDF/material fragment path to `hud_fs`.
- `game/opengl_shaders.hpp` and `game/opengl_renderer.cpp` implement the identical path in GLSL for
  the portable and WebGL2 builds (texture upload once, two new vertex attributes, material rect
  uniform).
- Existing `HudBatch` static/dynamic vertex caching, line caching and pre-flash partition are
  preserved. The layout still returns the same named rects and hit-test behaviour.

## 7. CRIT findings and FORGE fixes

1. **Faint small text at 1280×720**: the first SDF build used 4.2u em sizes (≈8 px em) and a 7 px
   spread, so micro labels barely crossed the coverage threshold. Raised type scale (micro 5.8–6.2u,
   body 6.8–7.2u, combo 24u), reduced SDF spread to 4.5 reference px, and increased status/FPS type.
2. **Milky plates**: material quads were first drawn as white alpha overlays, washing graphite to
   grey. Reworked `draw_plate` (and banner/pause/header plates) to use one material-mode fill whose
   colour is multiplied by the texture.
3. **Tach label collisions and clipped name plates**: moved RPM numerals into the lower dial gap,
   re-spaced the sweep numerals, and moved the Japanese pause subtitle and divider rule apart.
4. **Help card legibility**: the two legend lines were clipped/dim at 720p; enlarged and shortened
   the footer, raised contrast, and kept every control documented.
5. **Prior-work AI regression**: exporting the strict-camera policy as fp16 silently changed
   closed-loop drift trajectories (B2F 4,347 → 71 points). FORGE re-exported exact float32 weights in
   `drift_ai_weights.cpp` and restored the trainer's C++ exporter to float32. The strict-camera
   performance regression floors in `tests/test_drift_ai.cpp` were then aligned to the measured
   baseline across debug (ASan/UBSan), macOS arm64 release and Linux x86_64 release (B2F ≥ 1,000
   pts / ≥ 3.0× / ≥ 20 km/h, 7-course mean ≥ 2,500, top-four courses ≥ 1,000, 5 scoring courses,
   ≤ 2 impacts per course, ≤ 8 flips, perturbed spawns ≥ 900 pts) while keeping all safety,
   camera-visibility, circling and zig-zag guards intact.

## 8. Verification

- **Designed layout / behavior tests**: 13 HUD cases in `tests/test_hud.cpp` cover the generated
  atlas, SDF white texel/material tile, 17 window sizes and all panel states, telemetry subsequence
  stability, sliding/countersteer flags, 8 Hz limiter blink, banner wording, hit testing, audio-off
  versus muted, compact status folding and the signed slip gauge. Full CTest: see final validation
  log (`158/158` expected).
- **Metal reference capture**: `rx7drift --capture` produced 47 4× MSAA frames, including spawn, drift,
  telemetry, pillar-clip, paused, crash flash, tiny HUD, roof deck and tower exterior captures.
- **Metal window smoke**: 5 drawable frames at 1280×720, 420×760, 960×540 and roof reset/driving,
  verified by `scripts/verify-captures.py` with zero GPU errors.
- **Portable OpenGL**: built `--preset portable` cleanly, captured 47 reference frames and ran the
  window-smoke capture; HUD text and material paths match the Metal output.
- **WebGL 2 / Emscripten**: built the browser target and passed `scripts/check-browser.mjs` on the
  generated offline site in headless Chrome (rendered docs, embedded wasm, throttle and course
  switching). The Emscripten single-file embed now uses base64 (`-sSINGLE_FILE_BINARY_ENCODE=0`):
  the 4.0.20 custom binary encoder duplicated a few 0x0b/0xa0 bytes in the larger wasm image,
  producing an invalid module.
- **Artifacts**: `docs/ui/rx7-hud-before-after.mp4` (12 s, 1280×720, 30 fps, H.264/AAC), design board,
  review deck and PDF all rendered from the final code and captures.

## 9. Known limits

- The runtime atlas is 12 MiB decoded in GPU memory (1.09 MiB on disk as generated source). It is
  uploaded once at renderer init; the per-frame HUD still draws from cached static/dynamic vertex
  buffers.
- Noto Sans Condensed SemiBold powers every Latin label; there is no separate italic/light weight —
  hierarchy comes from size, tracking, colour and the mono/mincho counterpoint.
- The SDF atlas generator requires Python with Pillow, NumPy and SciPy; it is a design-time tool, not
  a runtime dependency.
- The Shippori Mincho subset intentionally carries only the 72 Japanese glyphs currently used; new
  Japanese labels need the subset and atlas regenerated with `tools/build_hud_atlas.py`.
