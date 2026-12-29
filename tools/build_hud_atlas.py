#!/usr/bin/env python3
"""Build the signed-distance-field glyph/icon/material atlas for the game HUD.

Inputs are the open-licence faces fetched from storytold/craft-fonts, the VectorCraft-rendered
pictogram sheet, and the MaterialCraft-exported anodized graphite tile.  Output is a pair of
generated C++ files: game/hud_atlas.hpp (metrics and UVs) and game/hud_atlas.cpp (RLE-compressed
RGBA8 atlas).  Run from the repository root:

    python3 tools/build_hud_atlas.py
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "game" / "assets" / "fonts"
ICON_PATH = ROOT / "docs" / "ui" / "sources" / "rx7-ui-icons.png"
MATERIAL_PATH = ROOT / "docs" / "ui" / "sources" / "hud-panel-basecolor.png"
if not MATERIAL_PATH.exists():
    MATERIAL_PATH = ROOT / "docs" / "ui" / "sources" / "hud-panel-grain.png"
OUT_HPP = ROOT / "game" / "hud_atlas.hpp"
OUT_CPP = ROOT / "game" / "hud_atlas.cpp"

ATLAS_W = 2048
ATLAS_H = 1536
ATLAS = ATLAS_W
MAT_SIZE = 128
MAT_X = ATLAS_W - MAT_SIZE
MAT_Y = ATLAS_H - MAT_SIZE
EM = 96.0          # reference em size in atlas pixels
SS = 4             # glyph supersampling factor
SPREAD = 4.5       # signed-distance spread in reference pixels
PAD = 3            # padding around the glyph bitmap in reference pixels

FONTS = [
    ("Display", FONT_DIR / "noto-sans-condensed-NotoSans-CondensedSemiBold.ttf", "ascii+symbols"),
    ("Mono", FONT_DIR / "liberation-mono-LiberationMono-Regular.ttf", "ascii+symbols"),
    ("Serif", FONT_DIR / "shippori-mincho-RX7HudSubset.ttf", "japanese"),
]

ASCII = "".join(chr(c) for c in range(32, 127))
SYMBOLS = "×·°μ±→←↑↓—–•▸◂’“”…"
JAPANESE = (
    "東京湾岸夜間走行第二地下駐車場練習コースジムカーナ八の字ナイトシフト"
    "スラローム屋上デッキ操作計器一時停止再開終了音静音補助最高更新車載回転速度燃料解除設定切替"
)

ICON_NAMES = [
    "Rotor", "Wheel", "Volume", "Mute", "Reset",
    "Pause", "Play", "Camera", "Flag", "Gauge",
]


def sdf_from_alpha(alpha: np.ndarray, spread_px: float) -> np.ndarray:
    """alpha in [0,1] -> 0..1 SDF with 0.5 at the edge and +spread_px at full coverage."""
    inside = alpha >= 0.5
    if not inside.any():
        return np.zeros(alpha.shape, dtype=np.float32)
    d_in = distance_transform_edt(inside) - 0.5
    d_out = distance_transform_edt(~inside) - 0.5
    d = np.where(inside, d_in, -d_out).astype(np.float32)
    return np.clip(0.5 + d / (2.0 * spread_px), 0.0, 1.0)


def render_glyph(font_path: Path, ch: str):
    """Returns (advance_em, bearing_x_em, bearing_y_em, width_em, height_em, sdf array) or None."""
    big = ImageFont.truetype(str(font_path), int(EM * SS))
    adv = big.getlength(ch) / SS
    bbox = big.getbbox(ch, anchor="ls")
    if bbox is None:
        return (adv / EM, 0.0, 0.0, 0.0, 0.0, None)
    x0, y0, x1, y1 = bbox
    # Render the glyph into a supersampled cell whose top-left is the padded glyph box.
    pad_ss = PAD * SS
    bw_ss = max(1, int(math.ceil((x1 - x0) / SS) * SS))
    bh_ss = max(1, int(math.ceil((y1 - y0) / SS) * SS))
    cell = Image.new("L", (bw_ss + 2 * pad_ss + 2 * SS, bh_ss + 2 * pad_ss + 2 * SS), 0)
    draw = ImageDraw.Draw(cell)
    ox = SS + pad_ss - x0
    oy = SS + pad_ss - y0
    draw.text((ox, oy), ch, font=big, fill=255, anchor="ls")
    # High-res SDF, then downsample to the reference grid.
    alpha_hr = np.asarray(cell, dtype=np.float32) / 255.0
    sdf_hr = sdf_from_alpha(alpha_hr, SPREAD * SS)
    target_w = max(1, int(round(cell.width / SS)))
    target_h = max(1, int(round(cell.height / SS)))
    # Crop to exactly (bw + 2*PAD) at target resolution.
    tw = int(round(bw_ss / SS)) + 2 * PAD
    th = int(round(bh_ss / SS)) + 2 * PAD
    resized = Image.fromarray((sdf_hr * 65535.0).astype(np.uint16)).resize(
        (target_w, target_h), Image.Resampling.BOX
    )
    arr = np.asarray(resized, dtype=np.float32) / 65535.0
    left = (target_w - tw) // 2
    top = (target_h - th) // 2
    sdf = np.clip(arr[max(0, top):top + th, max(0, left):left + tw], 0.0, 1.0)
    # Express the bitmap box relative to the glyph's baseline/origin.
    bx_em = (x0 / SS - PAD) / EM
    by_em = (-y0 / SS + PAD) / EM
    w_em = tw / EM
    h_em = th / EM
    return (adv / EM, bx_em, by_em, w_em, h_em, (sdf * 255.0 + 0.5).astype(np.uint8))


def pack_atlas(items, width, height_limit):
    """Simple shelf packer. items: list of dicts with 'w','h'. Mutates x,y."""
    x = 10
    y = 10
    row_h = 0
    for it in items:
        if x + it["w"] + 2 > width:
            x = 10
            y += row_h + 2
            row_h = 0
        if y + it["h"] + 2 > height_limit:
            raise RuntimeError(f"atlas overflow at {it.get('name', '?')} ({x},{y})")
        it["x"] = x
        it["y"] = y
        x += it["w"] + 2
        row_h = max(row_h, it["h"])
    return y + row_h


def build():
    atlas = np.zeros((ATLAS_H, ATLAS_W, 4), dtype=np.uint8)
    atlas[:, :, :3] = 255  # SDF region: white RGB, distance in alpha
    atlas[0:8, 0:8, 3] = 255  # 8x8 solid white texel block for untextured geometry

    glyph_items = []
    glyph_records = {}
    font_metrics = {}

    for face_name, font_path, charset in FONTS:
        if not font_path.exists():
            raise SystemExit(f"missing font: {font_path}")
        f = ImageFont.truetype(str(font_path), int(EM))
        ascent, descent = f.getmetrics()
        font_metrics[face_name] = (ascent / EM, descent / EM)
        if charset == "ascii+symbols":
            chars = ASCII + SYMBOLS
        else:
            chars = JAPANESE
        seen = set()
        for ch in chars:
            if ch in seen:
                continue
            seen.add(ch)
            res = render_glyph(font_path, ch)
            adv, bx, by, w, h, sdf = res
            rec = {
                "face": face_name,
                "cp": ord(ch),
                "advance": adv,
                "bearing_x": bx,
                "bearing_y": by,
                "width": w,
                "height": h,
                "sdf": sdf,
            }
            if sdf is not None:
                rec["w"] = sdf.shape[1]
                rec["h"] = sdf.shape[0]
                rec["name"] = f"{face_name}:{ch}"
                glyph_items.append(rec)
            glyph_records[(face_name, ord(ch))] = rec

    # Pectoral icons: rendered by VectorCraft at 1600x640 (5 columns x 2 rows of 320px cells).
    icons = Image.open(ICON_PATH).convert("RGBA")
    if icons.size != (1600, 640):
        raise SystemExit(f"unexpected icon sheet size {icons.size}")
    icon_items = []
    icon_boxes = {}
    for idx, icon_name in enumerate(ICON_NAMES):
        col = idx % 5
        row = idx // 5
        cell = icons.crop((col * 320, row * 320, (col + 1) * 320, (row + 1) * 320))
        alpha = np.asarray(cell, dtype=np.float32)[:, :, 3] / 255.0
        # SDF of the anti-aliased icon at 320px, sampled down to 128px.
        sdf_hr = sdf_from_alpha(alpha, SPREAD * 320.0 / EM)
        sdf_img = Image.fromarray((sdf_hr * 65535.0).astype(np.uint16)).resize(
            (128, 128), Image.Resampling.BOX
        )
        sdf = np.asarray(sdf_img, dtype=np.float32) / 65535.0
        uint = (sdf * 255.0 + 0.5).astype(np.uint8)
        rec = {"name": f"Icon:{icon_name}", "w": 128, "h": 128, "sdf": uint}
        icon_items.append(rec)
        icon_boxes[icon_name] = rec

    all_items = glyph_items + icon_items
    used_h = pack_atlas(all_items, ATLAS_W, MAT_Y - 2)
    for it in all_items:
        atlas[it["y"]:it["y"] + it["h"], it["x"]:it["x"] + it["w"], 3] = it["sdf"]

    # MaterialCraft anodized graphite tile: linear luminance multiplier 0.72..1.0.
    mat_src = MATERIAL_PATH
    mat_img = Image.open(mat_src).convert("RGB").resize((MAT_SIZE, MAT_SIZE), Image.Resampling.LANCZOS)
    mat_rgb = np.asarray(mat_img, dtype=np.float32)
    gray = mat_rgb.mean(axis=2)
    lo, hi = float(gray.min()), float(gray.max())
    if hi <= lo:
        norm = np.full_like(gray, 1.0)
    else:
        norm = 0.72 + 0.28 * (gray - lo) / (hi - lo)
    tile = np.clip(norm * 255.0 + 0.5, 0, 255).astype(np.uint8)
    atlas[MAT_Y:MAT_Y + MAT_SIZE, MAT_X:MAT_X + MAT_SIZE, 0] = tile
    atlas[MAT_Y:MAT_Y + MAT_SIZE, MAT_X:MAT_X + MAT_SIZE, 1] = tile
    atlas[MAT_Y:MAT_Y + MAT_SIZE, MAT_X:MAT_X + MAT_SIZE, 2] = tile
    atlas[MAT_Y:MAT_Y + MAT_SIZE, MAT_X:MAT_X + MAT_SIZE, 3] = 255

    Image.fromarray(atlas[:, :, 3]).save(ROOT / "docs" / "ui" / "sources" / "hud-atlas-sdf.png")
    Image.fromarray(atlas[:, :, :3]).save(ROOT / "docs" / "ui" / "sources" / "hud-atlas-rgb.png")

    def norm_uv(x, y, w, h):
        return (x / ATLAS_W, y / ATLAS_H, (x + w) / ATLAS_W, (y + h) / ATLAS_H)

    def glyph_line(face_name: str, cp: int):
        rec = glyph_records[(face_name, cp)]
        if rec["sdf"] is not None:
            u0, v0, u1, v1 = norm_uv(rec["x"], rec["y"], rec["w"], rec["h"])
        else:
            u0 = v0 = u1 = v1 = 0.0
        return (
            f"{{{cp}u, {{{rec['advance']:.6f}f, {rec['bearing_x']:.6f}f, {rec['bearing_y']:.6f}f, "
            f"{rec['width']:.6f}f, {rec['height']:.6f}f, {u0:.8f}f, {v0:.8f}f, {u1:.8f}f, {v1:.8f}f}}}}"
        )

    lines = []
    lines.append("// Generated by tools/build_hud_atlas.py — do not edit by hand.")
    lines.append("// SDF glyphs: Noto Sans Condensed SemiBold, Liberation Mono, Shippori Mincho (subset)")
    lines.append("// from storytold/craft-fonts; pictograms rendered with VectorCraft; material tile exported")
    lines.append("// from MaterialCraft (docs/ui/sources/hud-panel-material.sbs).")
    lines.append("#pragma once")
    lines.append("")
    lines.append("#include <array>")
    lines.append("#include <cstdint>")
    lines.append("#include <string_view>")
    lines.append("#include <vector>")
    lines.append("")
    lines.append("namespace gfx::hud_atlas {")
    lines.append("")
    lines.append(f"inline constexpr int kAtlasWidth = {ATLAS_W};")
    lines.append(f"inline constexpr int kAtlasHeight = {ATLAS_H};")
    lines.append(f"inline constexpr int kMaterialSize = {MAT_SIZE};")
    lines.append(f"inline constexpr float kWhiteU = {2.0 / ATLAS_W:.8f}f;")
    lines.append(f"inline constexpr float kWhiteV = {2.0 / ATLAS_H:.8f}f;")
    lines.append(f"inline constexpr float kMaterialU0 = {MAT_X / ATLAS_W:.8f}f;")
    lines.append(f"inline constexpr float kMaterialV0 = {MAT_Y / ATLAS_H:.8f}f;")
    lines.append(f"inline constexpr float kMaterialU1 = {(MAT_X + MAT_SIZE) / ATLAS_W:.8f}f;")
    lines.append(f"inline constexpr float kMaterialV1 = {(MAT_Y + MAT_SIZE) / ATLAS_H:.8f}f;")
    lines.append("")
    lines.append("enum class Face : std::uint8_t { Display = 0, Mono = 1, Serif = 2 };")
    lines.append("")
    lines.append("struct Glyph {")
    lines.append("    float advance, bearing_x, bearing_y, width, height;")
    lines.append("    float u0, v0, u1, v1;")
    lines.append("};")
    lines.append("")
    lines.append("struct Entry {")
    lines.append("    std::uint32_t codepoint;")
    lines.append("    Glyph glyph;")
    lines.append("};")
    lines.append("")
    lines.append("inline constexpr float kAscent[3] = {"
                 f"{font_metrics['Display'][0]:.6f}f, {font_metrics['Mono'][0]:.6f}f, "
                 f"{font_metrics['Serif'][0]:.6f}f}};")
    lines.append("inline constexpr float kDescent[3] = {"
                 f"{font_metrics['Display'][1]:.6f}f, {font_metrics['Mono'][1]:.6f}f, "
                 f"{font_metrics['Serif'][1]:.6f}f}};")
    lines.append("")

    for face_name, _, charset in FONTS:
        chars = (ASCII + SYMBOLS) if charset == "ascii+symbols" else JAPANESE
        # Deduplicate and sort.
        cps = sorted({ord(c) for c in chars})
        lines.append(f"inline constexpr Entry k{face_name}Entries[] = {{")
        for cp in cps:
            lines.append("    " + glyph_line(face_name, cp) + ",")
        lines.append("};")
        lines.append("")

    lines.append("inline const Glyph* find(Face face, std::uint32_t cp) {")
    lines.append("    const Entry* entries = kDisplayEntries;")
    lines.append("    std::size_t count = std::size(kDisplayEntries);")
    lines.append("    if (face == Face::Mono) { entries = kMonoEntries; count = std::size(kMonoEntries); }")
    lines.append("    else if (face == Face::Serif) { entries = kSerifEntries; count = std::size(kSerifEntries); }")
    lines.append("    std::size_t lo = 0, hi = count;")
    lines.append("    while (lo < hi) {")
    lines.append("        const std::size_t mid = lo + (hi - lo) / 2;")
    lines.append("        if (entries[mid].codepoint < cp) lo = mid + 1;")
    lines.append("        else hi = mid;")
    lines.append("    }")
    lines.append("    return (lo < count && entries[lo].codepoint == cp) ? &entries[lo].glyph : nullptr;")
    lines.append("}")
    lines.append("")
    lines.append("enum class Icon : std::uint8_t { " + ", ".join(ICON_NAMES) + ", Count };")
    lines.append("struct IconBox { float u0, v0, u1, v1; };")
    lines.append("inline constexpr IconBox kIcons[] = {")
    for name in ICON_NAMES:
        it = icon_boxes[name]
        u0, v0, u1, v1 = norm_uv(it["x"], it["y"], it["w"], it["h"])
        lines.append(f"    {{{u0:.8f}f, {v0:.8f}f, {u1:.8f}f, {v1:.8f}f}},  // {name}")
    lines.append("};")
    lines.append("")
    lines.append("/// Decodes the RLE-compressed RGBA8 atlas into kAtlasWidth*kAtlasHeight*4 bytes.")
    lines.append("bool decode_atlas(std::vector<std::uint8_t>& rgba_out);")
    lines.append("")
    lines.append("}  // namespace gfx::hud_atlas")
    lines.append("")
    OUT_HPP.write_text("\n".join(lines))

    # PackBits-style RLE per channel (R/G/B are constant white outside the material tile, and
    # the alpha SDF is mostly zero, so planar channel coding shrinks the atlas massively).
    def packbits(data: bytes) -> bytes:
        out = bytearray()
        i, n = 0, len(data)
        while i < n:
            run = 1
            while i + run < n and run < 128 and data[i + run] == data[i]:
                run += 1
            if run >= 3:
                out.append(run - 1)
                out.append(data[i])
                i += run
                continue
            start = i
            i += 1
            while i < n and (i - start) < 128:
                if i + 2 < n and data[i] == data[i + 1] == data[i + 2]:
                    break
                i += 1
            lit = data[start:i]
            out.append(128 + len(lit) - 1)
            out.extend(lit)
        return bytes(out)

    channel_streams = [packbits(atlas[:, :, c].tobytes()) for c in range(4)]
    channel_sizes = [len(cs) for cs in channel_streams]
    rle = b"".join(channel_streams)
    raw_channel = ATLAS_W * ATLAS_H

    cpp = []
    cpp.append("// Generated by tools/build_hud_atlas.py — do not edit by hand.")
    cpp.append('#include "hud_atlas.hpp"')
    cpp.append("")
    cpp.append("namespace gfx::hud_atlas {")
    cpp.append("namespace {")
    cpp.append(f"constexpr std::size_t kRawChannel = {raw_channel}u;")
    cpp.append(f"constexpr std::size_t kChannelSize[4] = {{{channel_sizes[0]}u, {channel_sizes[1]}u, {channel_sizes[2]}u, {channel_sizes[3]}u}};")
    cpp.append(f"constexpr std::uint8_t kRle[{len(rle)}] = {{")
    for off in range(0, len(rle), 24):
        cpp.append("    " + ",".join(str(b) for b in rle[off:off + 24]) + ",")
    cpp.append("};")
    cpp.append("}  // namespace")
    cpp.append("")
    cpp.append("bool decode_atlas(std::vector<std::uint8_t>& rgba_out) {")
    cpp.append("    rgba_out.assign(kRawChannel * 4u, 0u);")
    cpp.append("    std::size_t rle_pos = 0;")
    cpp.append("    for (std::size_t ch = 0; ch < 4; ++ch) {")
    cpp.append("        const std::size_t end = rle_pos + kChannelSize[ch];")
    cpp.append("        std::size_t out_pos = 0;")
    cpp.append("        while (rle_pos < end) {")
    cpp.append("            const std::uint8_t ctrl = kRle[rle_pos++];")
    cpp.append("            if (ctrl < 128) {")
    cpp.append("                const std::size_t count = static_cast<std::size_t>(ctrl) + 1;")
    cpp.append("                if (rle_pos >= end || out_pos + count > kRawChannel) return false;")
    cpp.append("                const std::uint8_t v = kRle[rle_pos++];")
    cpp.append("                for (std::size_t k = 0; k < count; ++k) rgba_out[(out_pos++) * 4u + ch] = v;")
    cpp.append("            } else {")
    cpp.append("                const std::size_t count = static_cast<std::size_t>(ctrl - 128) + 1;")
    cpp.append("                if (rle_pos + count > end || out_pos + count > kRawChannel) return false;")
    cpp.append("                for (std::size_t k = 0; k < count; ++k) rgba_out[(out_pos++) * 4u + ch] = kRle[rle_pos++];")
    cpp.append("            }")
    cpp.append("        }")
    cpp.append("        if (out_pos != kRawChannel) return false;")
    cpp.append("    }")
    cpp.append("    return rle_pos == sizeof(kRle);")
    cpp.append("}")
    cpp.append("")
    cpp.append("}  // namespace gfx::hud_atlas")
    cpp.append("")
    OUT_CPP.write_text("\n".join(cpp))
    print(f"packed {len(glyph_items)} glyphs + {len(icon_items)} icons into top {used_h}px of {ATLAS_W}x{ATLAS_H} atlas")
    print(f"RLE atlas {len(rle):,} bytes ({channel_sizes}), header {OUT_HPP.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
