# RX-7 Drift — HUD Field Sheet

**Instrument cluster refinement · revision 1997.12**

## Direction
A timing tower printed on anodized graphite. Condensed technical caps, warm bone ink, signal vermilion, safety amber and one cold teal. Flat chamfered plates and hairline rules; no glass blur, no neon gradients, no stock game-HUD chrome, no generative imagery.

## System
- **Display** — Noto Sans Condensed SemiBold: labels, combo, speed, gear, banners.
- **Mono** — Liberation Mono: telemetry, FPS/physics, key legends, units.
- **Serif** — Shippori Mincho subset: Japanese course and state accents.
- **Plate** — MaterialCraft anodized graphite at 86% opacity with fine bead-blast grain.
- **Tach** — 260° sweep (140° → 400°), 37 ticks, 8k–9k redline, 8 Hz limiter blink.
- **Slip** — signed ±90° tape from centre, amber while drifting.
- **Banner** — exact existing wording, graphite ribbon clamp-and-shrink at 24u → 19u → 14u.

## Runtime
A 2048×1536 RGBA8 SDF atlas holds 297 glyphs, 10 VectorCraft pictograms and the MaterialCraft tile, encoded to 1,088,261 bytes in `game/hud_atlas.cpp`. Metal and OpenGL/WebGL2 share the same 36-byte HUD vertex and SDF/material sampling path. Static/dynamic vertex caching is preserved.

## Verification
158/158 CTest cases pass; 13 HUD cases cover the atlas, 17 window sizes from 320×200 to 5120×2880, telemetry subsequence stability, banner wording, hit targets and the slip gauge. Metal reference capture produced 47 frames; window smoke produced 5 captures with zero GPU errors. Portable OpenGL builds and captures the same HUD.

## Provenance
Artwork authored with Storytold tools: VectorCraft (icons, mark), MaterialCraft (graphite tile), CADCraft (dial), FigCraft (design board), TextureCraft (material study), PhotoCraft + LightCraft (stills), EffectCraft + AniCraft (title and ident), SoundCraft (audio master), FilmCraft (before/after reel), DeckCraft (review deck), GridCraft (metrics), WordCraft + PDFCraft (document).
