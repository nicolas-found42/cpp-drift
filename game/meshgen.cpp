#include "meshgen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr float kPiF = 3.14159265358979f;

struct Cutout {
    bool active{false};
    float x0{0}, x1{0};
    float zN{0}, zS{0};  // render Z = -plan_y, so zN < zS
};

Cutout ramp_cutout(const drift::Ramp& r) {
    const float y_lo = static_cast<float>(std::min(r.low_y, r.high_y));
    const float y_hi = static_cast<float>(std::max(r.low_y, r.high_y));
    return {true, static_cast<float>(r.min_x), static_cast<float>(r.max_x), -y_hi, -y_lo};
}

Cutout floor_cutout_for(const drift::Garage& g, const drift::ParkingTower* tower) {
    if (tower == nullptr) return {};
    const int dn = tower->down_ramp_for_floor(g.floor_index);
    if (dn < 0) return {};
    return ramp_cutout(tower->ramps[static_cast<std::size_t>(dn)]);
}

Cutout ceiling_cutout_for(const drift::Garage& g, const drift::ParkingTower* tower) {
    if (tower == nullptr || g.open_air) return {};
    const int up = tower->up_ramp_for_floor(g.floor_index);
    if (up < 0) return {};
    return ramp_cutout(tower->ramps[static_cast<std::size_t>(up)]);
}

void add_horizontal_quad(MeshBuilder& mb, float ax, float bx, float az, float bz, float y,
                         bool face_up, Color col, float m) {
    if (bx - ax < 1e-3f || bz - az < 1e-3f) return;
    if (face_up) {
        mb.quad({ax, y, bz}, {bx, y, bz}, {bx, y, az}, {ax, y, az}, col, m);
    } else {
        mb.quad({ax, y, az}, {bx, y, az}, {bx, y, bz}, {ax, y, bz}, col, m);
    }
}

/// Emits a rectangular horizontal slab [x0, x1] x [zN, zS] with an optional East/West ramp cutout.
void add_slab(MeshBuilder& mb, float x0, float x1, float zN, float zS, float y, bool face_up,
              Color col, float m, const Cutout& cut) {
    if (!cut.active) {
        add_horizontal_quad(mb, x0, x1, zN, zS, y, face_up, col, m);
        return;
    }
    const float cx0 = std::clamp(cut.x0, x0, x1);
    const float cx1 = std::clamp(cut.x1, x0, x1);
    const float czN = std::clamp(cut.zN, zN, zS);
    const float czS = std::clamp(cut.zS, zN, zS);
    // Left strip [x0, cx0], right strip [cx1, x1], plus north & south aprons in [cx0, cx1].
    add_horizontal_quad(mb, x0, cx0, zN, zS, y, face_up, col, m);
    add_horizontal_quad(mb, cx1, x1, zN, zS, y, face_up, col, m);
    add_horizontal_quad(mb, cx0, cx1, zN, czN, y, face_up, col, m);
    add_horizontal_quad(mb, cx0, cx1, czS, zS, y, face_up, col, m);
}

// Waist-high precast dividers keep the chase camera clear. The box footprint and
// yaw come directly from the collision shape, including on the rooftop.
void add_link_wall(MeshBuilder& mb, const drift::OBB& box) {
    const M4 xf = translate(from_plan(box.center.x, box.center.y, 0.0f)) * rotate_y(static_cast<float>(box.angle));
    const float x = static_cast<float>(box.half.x);
    const float z = static_cast<float>(box.half.y);
    mb.box({0, 0.47f, 0}, {x, 0.47f, z}, {0.34f, 0.36f, 0.38f}, mat::Matte, xf);
    mb.box({0, 0.99f, 0}, {x, 0.05f, z}, {0.96f, 0.64f, 0.06f}, mat::Matte, xf);
    for (float side : {-1.0f, 1.0f}) {
        mb.box({0, 0.23f, side * (z + 0.004f)}, {x, 0.17f, 0.004f},
               {0.95f, 0.60f, 0.03f}, mat::Hazard, xf);
        for (float t = -x + 1.0f; t < x; t += 2.0f) {
            mb.box({t, 0.78f, side * (z + 0.01f)}, {0.16f, 0.045f, 0.01f},
                   {1.0f, 0.36f, 0.03f}, mat::Emissive, xf);
        }
    }
}

bool is_ramp_structure_barrier(const drift::Garage& g, const drift::Obstacle& o) {
    if (!g.connected_tower || o.kind != drift::ObstacleKind::Barrier) return false;
    return std::abs(o.box.center.x) >= static_cast<float>(drift::kRampInnerEdgeX) - 1.5f &&
           std::abs(o.box.angle) < 1e-4;
}

bool is_upper_parapet_barrier(const drift::Garage& g, const drift::Obstacle& o) {
    if (!g.connected_tower || g.tower == nullptr) return false;
    const int dn = g.tower->down_ramp_for_floor(g.floor_index);
    if (dn < 0) return false;
    const drift::Ramp& r = g.tower->ramps[static_cast<std::size_t>(dn)];
    const bool same_side = (r.on_east && o.box.center.x > 0.0) || (!r.on_east && o.box.center.x < 0.0);
    return same_side && is_ramp_structure_barrier(g, o);
}

void add_ramp_barrier_wall(MeshBuilder& mb, const drift::Garage& g, const drift::Obstacle& o,
                           float roof_h) {
    const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
    const float hx = static_cast<float>(o.box.half.x);
    const float hz = static_cast<float>(o.box.half.y);
    const bool parapet_only = g.open_air || is_upper_parapet_barrier(g, o);
    // Lower-floor ramp divider walls rise through the slab thickness to meet the upper deck cleanly.
    const float wall_h = parapet_only ? 1.15f : (roof_h + static_cast<float>(g.slab_thickness));
    const Color concrete{0.28f, 0.30f, 0.32f};
    const Color coping{0.38f, 0.40f, 0.42f};
    const Color amber{0.84f, 0.58f, 0.045f};
    const Color dark_steel{0.16f, 0.18f, 0.20f};

    // Lower hazard plinth + concrete wall/parapet + top coping.
    const float haz_h = std::min(0.45f, 0.5f * wall_h);
    mb.box({c.x, haz_h, c.z}, {hx, haz_h, hz}, amber, mat::Hazard);
    if (wall_h > 2.0f * haz_h + 0.02f) {
        const float y0 = 2.0f * haz_h;
        mb.box({c.x, 0.5f * (y0 + wall_h), c.z}, {hx, 0.5f * (wall_h - y0), hz}, concrete,
               mat::Matte);
    }
    if (parapet_only) {
        mb.box({c.x, wall_h + 0.04f, c.z}, {hx + 0.04f, 0.04f, hz + 0.04f}, coping, mat::Matte);
        // Steel safety rail above the ramp stairwell parapet so drivers spot the drop clearly.
        mb.box({c.x, wall_h + 0.38f, c.z}, {std::min(hx, 0.06f), 0.03f, hz}, dark_steel, mat::Metal);
        if (hz > 2.0f) {
            for (float z = -hz + 2.0f; z <= hz - 2.0f; z += 4.0f) {
                mb.box({c.x, wall_h + 0.21f, c.z + z}, {0.03f, 0.17f, 0.03f}, dark_steel,
                       mat::Metal);
            }
        } else {
            for (float x = -hx + 1.5f; x <= hx - 1.5f; x += 3.0f) {
                mb.box({c.x + x, wall_h + 0.21f, c.z}, {0.03f, 0.17f, 0.03f}, dark_steel,
                       mat::Metal);
            }
        }
    }
}

void shift_vertices_y(std::vector<Vertex>& verts, std::size_t begin_idx, float dy) {
    if (std::abs(dy) < 1e-6f) return;
    for (std::size_t i = begin_idx; i < verts.size(); ++i) {
        verts[i].py += dy;
    }
}

}  // namespace

// --------------------------------------------------------------------------------------------
// MeshBuilder
// --------------------------------------------------------------------------------------------

void MeshBuilder::vertex(V3 p, V3 n, Color c, float m) {
    verts.push_back({p.x, p.y, p.z, n.x, n.y, n.z, c.r, c.g, c.b, m});
}

void MeshBuilder::tri(V3 a, V3 b, V3 c, V3 n, Color col, float m) {
    vertex(a, n, col, m);
    vertex(b, n, col, m);
    vertex(c, n, col, m);
}

void MeshBuilder::tri_auto(V3 a, V3 b, V3 c, Color col, float m) {
    tri(a, b, c, normalize(cross(b - a, c - a)), col, m);
}

void MeshBuilder::quad(V3 a, V3 b, V3 c, V3 d, Color col, float m) {
    const V3 n = normalize(cross(b - a, c - a));
    tri(a, b, c, n, col, m);
    tri(a, c, d, n, col, m);
}

void MeshBuilder::box(V3 center, V3 h, Color col, float m, const M4& xf) {
    auto P = [&](float sx, float sy, float sz) {
        return xf.transform_point(center + V3{sx * h.x, sy * h.y, sz * h.z});
    };
    // +X, -X, +Y, -Y, +Z, -Z faces, CCW from outside.
    quad(P(1, -1, 1), P(1, -1, -1), P(1, 1, -1), P(1, 1, 1), col, m);
    quad(P(-1, -1, -1), P(-1, -1, 1), P(-1, 1, 1), P(-1, 1, -1), col, m);
    quad(P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), P(-1, 1, -1), col, m);
    quad(P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), col, m);
    quad(P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), col, m);
    quad(P(1, -1, -1), P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), col, m);
}

void MeshBuilder::disc(V3 c, V3 n, V3 u, float r, int segs, Color col, float m) {
    const V3 v = cross(n, u);
    for (int i = 0; i < segs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(segs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(segs);
        const V3 p0 = c + (u * std::cos(a0) + v * std::sin(a0)) * r;
        const V3 p1 = c + (u * std::cos(a1) + v * std::sin(a1)) * r;
        tri(c, p0, p1, n, col, m);
    }
}

void MeshBuilder::annulus(V3 c, V3 n, V3 u, float r0, float r1, int segs, Color col, float m) {
    const V3 v = cross(n, u);
    for (int i = 0; i < segs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(segs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(segs);
        const V3 d0 = u * std::cos(a0) + v * std::sin(a0);
        const V3 d1 = u * std::cos(a1) + v * std::sin(a1);
        tri(c + d0 * r0, c + d0 * r1, c + d1 * r1, n, col, m);
        tri(c + d0 * r0, c + d1 * r1, c + d1 * r0, n, col, m);
    }
}

void MeshBuilder::tube(V3 c, V3 axis, V3 u, float r, float hl, int segs, Color col, float m) {
    const V3 v = cross(axis, u);
    for (int i = 0; i < segs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(segs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(segs);
        const V3 d0 = u * std::cos(a0) + v * std::sin(a0);
        const V3 d1 = u * std::cos(a1) + v * std::sin(a1);
        const V3 b0 = c + d0 * r - axis * hl, b1 = c + d1 * r - axis * hl;
        const V3 t0 = c + d0 * r + axis * hl, t1 = c + d1 * r + axis * hl;
        vertex(b0, d0, col, m); vertex(b1, d1, col, m); vertex(t1, d1, col, m);
        vertex(b0, d0, col, m); vertex(t1, d1, col, m); vertex(t0, d0, col, m);
    }
}

float MeshBuilder::text(const char* s, V3 origin, V3 right, V3 up, float px, Color col, float m) {
    const V3 n = normalize(cross(right, up));
    float x = 0.0f;
    for (const char* p = s; *p != '\0'; ++p) {
        const font::Glyph g = font::glyph(*p);
        for (int row = 0; row < font::kRows; ++row) {
            int col0 = -1;
            for (int colx = 0; colx <= g.width; ++colx) {
                const bool on = colx < g.width && font::pixel(g, colx, row);
                if (on && col0 < 0) col0 = colx;
                if (!on && col0 >= 0) {
                    const float x0 = x + static_cast<float>(col0) * px;
                    const float x1 = x + static_cast<float>(colx) * px;
                    const float y1 = static_cast<float>(font::kRows - row) * px;
                    const float y0 = y1 - px;
                    const V3 a = origin + right * x0 + up * y0;
                    const V3 b = origin + right * x1 + up * y0;
                    const V3 c = origin + right * x1 + up * y1;
                    const V3 d = origin + right * x0 + up * y1;
                    tri(a, b, c, n, col, m);
                    tri(a, c, d, n, col, m);
                    col0 = -1;
                }
            }
        }
        x += static_cast<float>(font::advance(*p)) * px;
    }
    return x - px;
}

// --------------------------------------------------------------------------------------------
// Floor & Skyline Builders
// --------------------------------------------------------------------------------------------

namespace {

void add_floor_paint(MeshBuilder& mb, const drift::Garage& g) {
    auto layer_height = [](drift::PaintColor c, bool arrow) {
        if (arrow) return layer::kLegend;
        switch (c) {
            case drift::PaintColor::White: return layer::kPaintWhite;
            case drift::PaintColor::Yellow: return layer::kPaintYellow;
            case drift::PaintColor::Red: return layer::kPaintRed;
        }
        return layer::kPaintWhite;
    };
    auto paint_color = [](drift::PaintColor c) {
        switch (c) {
            case drift::PaintColor::White: return Color{0.80f, 0.80f, 0.77f};
            case drift::PaintColor::Yellow: return Color{0.82f, 0.58f, 0.06f};
            case drift::PaintColor::Red: return Color{0.65f, 0.08f, 0.06f};
        }
        return Color{1, 1, 1};
    };
    for (const drift::Marking& mk : g.markings) {
        const float y = layer_height(mk.color, mk.arrow);
        const V3 a = from_plan(mk.a.x, mk.a.y, y);
        const V3 b = from_plan(mk.b.x, mk.b.y, y);
        const V3 d = normalize(b - a);
        const V3 side = cross(d, V3{0, 1, 0});
        const float w = static_cast<float>(mk.width);
        const Color col = paint_color(mk.color);
        if (!mk.arrow) {
            const V3 s = side * (0.5f * w);
            mb.quad(a - s, a + s, b + s, b - s, col, mat::FloorPaint);
        } else {
            const V3 mid = lerp(a, b, 0.55f);
            const V3 s = side * (0.17f * w);
            mb.quad(a - s, a + s, mid + s, mid - s, col, mat::FloorPaint);
            mb.tri_auto(mid - side * (0.5f * w), mid + side * (0.5f * w), b, col, mat::FloorPaint);
        }
    }
}

std::uint32_t deck_hash(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    std::uint32_t h = a * 73856093u ^ b * 19349663u ^ c * 83492791u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return h;
}

void tower_windows(MeshBuilder& mb, V3 o, V3 r, V3 n, float width, float y0, float y1,
                   std::uint32_t seed) {
    const Color warm{0.42f, 0.33f, 0.20f};
    const Color cool{0.27f, 0.33f, 0.40f};
    const int cols = std::max(1, static_cast<int>((width - 1.0f) / 3.2f));
    const float pitch = (width - 1.0f) / static_cast<float>(cols);
    const V3 up{0, 1, 0};
    const V3 lift = n * 0.05f;
    int floor_index = 0;
    for (float y = y0; y + 2.2f < y1; y += 4.2f, ++floor_index) {
        for (int c = 0; c < cols; ++c) {
            const std::uint32_t h = deck_hash(seed, static_cast<std::uint32_t>(floor_index),
                                              static_cast<std::uint32_t>(c));
            if (h % 100u >= 32u) continue;
            const Color col = (h >> 8) % 3u == 0u ? cool : warm;
            const float dim = 0.55f + 0.45f * static_cast<float>((h >> 12) % 64u) / 63.0f;
            const Color lit{col.r * dim, col.g * dim, col.b * dim};
            const V3 a = o + lift + r * (0.5f + pitch * static_cast<float>(c) + 0.6f) + up * (y + 0.9f);
            const V3 b = a + r * (pitch - 1.2f);
            mb.quad(a, b, b + up * 1.5f, a + up * 1.5f, lit, mat::Emissive);
        }
    }
}

void add_night_skyline(MeshBuilder& mb, float base_radius, float roof_y) {
    const V3 up{0, 1, 0};
    const Color dark_plate{0.045f, 0.052f, 0.060f};
    std::uint32_t lcg = 0x2f6b1d3u;
    auto rnd = [&lcg]() {
        lcg = lcg * 1664525u + 1013904223u;
        return static_cast<float>(lcg >> 8) / 16777216.0f;
    };
    const Color facade{0.020f, 0.022f, 0.028f};
    const Color neon[3] = {{0.46f, 0.11f, 0.19f}, {0.05f, 0.34f, 0.42f}, {0.44f, 0.30f, 0.06f}};
    constexpr int kTowers = 30;
    const float base = -36.0f;
    for (int t = 0; t < kTowers; ++t) {
        const float ang = 2.0f * kPiF * (static_cast<float>(t) + 0.35f * rnd()) / kTowers;
        const float radius = base_radius + 48.0f * rnd();
        const float w = 14.0f + 14.0f * rnd();
        const float d = 14.0f + 12.0f * rnd();
        const float h = roof_y + 18.0f + 68.0f * rnd() * rnd() + 8.0f * rnd();
        const V3 c{radius * std::cos(ang), 0.5f * (base + h), radius * std::sin(ang)};
        mb.box(c, {0.5f * w, 0.5f * (h - base), 0.5f * d}, facade, mat::Matte);
        const V3 faces[4][2] = {{{1, 0, 0}, {0, 0, -1}}, {{-1, 0, 0}, {0, 0, 1}},
                                {{0, 0, 1}, {1, 0, 0}}, {{0, 0, -1}, {-1, 0, 0}}};
        const V3 to_deck = normalize(V3{-c.x, 0.0f, -c.z});
        for (int f = 0; f < 4; ++f) {
            const V3 n = faces[f][0], r = faces[f][1];
            if (dot(n, to_deck) < 0.15f) continue;
            const float face_w = std::abs(n.x) > 0.5f ? d : w;
            const float off = std::abs(n.x) > 0.5f ? 0.5f * w : 0.5f * d;
            const V3 o = V3{c.x, 0.0f, c.z} + n * off - r * (0.5f * face_w);
            tower_windows(mb, o, r, n, face_w, 4.0f, h - 2.0f,
                          static_cast<std::uint32_t>(t * 4 + f));
        }
        mb.box({c.x, h - 0.6f, c.z}, {0.5f * w + 0.08f, 0.35f, 0.5f * d + 0.08f}, neon[t % 3],
               mat::Emissive);
        if (h > roof_y + 52.0f) {
            mb.box({c.x, h + 0.6f, c.z}, {0.40f, 0.40f, 0.40f}, {0.60f, 0.03f, 0.02f}, mat::Emissive);
        }
    }
    struct Board { const char* text; float x, z, h; V3 right; Color col; };
    const float bd = base_radius - 6.0f;
    const Board boards[] = {
        {"TOKYO", 12.0f, -bd, roof_y + 18.0f, {1, 0, 0}, {0.55f, 0.10f, 0.20f}},
        {"NIGHT SHIFT", bd, 8.0f, roof_y + 14.0f, {0, 0, 1}, {0.06f, 0.36f, 0.44f}},
        {"ROTARY CLUB", -bd, -6.0f, roof_y + 16.0f, {0, 0, -1}, {0.46f, 0.32f, 0.05f}},
    };
    for (const Board& b : boards) {
        const float px = 0.52f;
        const float tw = static_cast<float>(font::text_width(b.text)) * px;
        const V3 n = cross(b.right, up);
        const V3 centre{b.x, b.h, b.z};
        const V3 half = std::abs(b.right.x) > 0.5f ? V3{0.5f * tw + 1.4f, 2.6f, 0.28f}
                                                   : V3{0.28f, 2.6f, 0.5f * tw + 1.4f};
        mb.box(centre, half, dark_plate, mat::Matte);
        for (const float s : {-0.35f, 0.35f}) {
            const V3 leg = centre + b.right * (s * tw);
            const float top = b.h - 2.6f;
            mb.box({leg.x, 0.5f * (base + top), leg.z}, {0.45f, 0.5f * (top - base), 0.45f}, facade,
                   mat::Matte);
        }
        mb.text(b.text, centre + n * 0.34f - b.right * (0.5f * tw) - up * (3.5f * px), b.right, up,
                px, b.col, mat::Emissive);
    }

    // Night sky dome graded from city glow at horizon to near black overhead.
    {
        constexpr int kSeg = 48;
        constexpr int kRings = 8;
        constexpr float kR = 360.0f;
        const Color horizon{0.040f, 0.030f, 0.042f};
        const Color zenith{0.003f, 0.004f, 0.010f};
        for (int ring = 0; ring < kRings; ++ring) {
            const float e0 = (0.5f * kPiF) * static_cast<float>(ring) / kRings - 0.14f;
            const float e1 = (0.5f * kPiF) * static_cast<float>(ring + 1) / kRings - 0.14f;
            const float t0 = std::clamp(e0 / (0.5f * kPiF), 0.0f, 1.0f);
            const float t1 = std::clamp(e1 / (0.5f * kPiF), 0.0f, 1.0f);
            auto mix_c = [&](float t) {
                const float k = std::sqrt(t);
                return Color{horizon.r + (zenith.r - horizon.r) * k,
                             horizon.g + (zenith.g - horizon.g) * k,
                             horizon.b + (zenith.b - horizon.b) * k};
            };
            const Color c0 = mix_c(t0), c1 = mix_c(t1);
            for (int sgi = 0; sgi < kSeg; ++sgi) {
                const float a0 = 2.0f * kPiF * static_cast<float>(sgi) / kSeg;
                const float a1 = 2.0f * kPiF * static_cast<float>(sgi + 1) / kSeg;
                auto P = [&](float a, float e) {
                    return V3{kR * std::cos(e) * std::cos(a),
                              roof_y + kR * std::sin(e),
                              kR * std::cos(e) * std::sin(a)};
                };
                const V3 p00 = P(a0, e0), p10 = P(a1, e0), p11 = P(a1, e1), p01 = P(a0, e1);
                const V3 n0 = normalize(p00 - V3{0, roof_y, 0}) * -1.0f;
                mb.vertex(p00, n0, c0, mat::Emissive);
                mb.vertex(p10, n0, c0, mat::Emissive);
                mb.vertex(p11, n0, c1, mat::Emissive);
                mb.vertex(p00, n0, c0, mat::Emissive);
                mb.vertex(p11, n0, c1, mat::Emissive);
                mb.vertex(p01, n0, c1, mat::Emissive);
            }
        }
    }
}

void build_tokyo_b2_into(MeshBuilder& mb, const drift::Garage& g, const drift::ParkingTower* tower) {
    const std::size_t start_v = mb.verts.size();
    const float x0 = static_cast<float>(g.min_x), x1 = static_cast<float>(g.max_x);
    const float zN = static_cast<float>(-g.max_y), zS = static_cast<float>(-g.min_y);
    const float H = static_cast<float>(g.ceiling_height);
    const Color concrete{0.145f, 0.152f, 0.162f};
    const Color ceiling{0.19f, 0.20f, 0.215f};
    const Color wall{0.31f, 0.32f, 0.33f};
    const Color band{0.065f, 0.160f, 0.182f};
    const Color yellow{0.84f, 0.58f, 0.045f};
    const Color white{0.84f, 0.85f, 0.82f};

    const Cutout floor_cut = floor_cutout_for(g, tower);
    const Cutout ceil_cut = ceiling_cutout_for(g, tower);

    add_slab(mb, x0 - 0.5f, x1 + 0.5f, zN - 0.5f, zS + 0.5f, 0.0f, true, concrete, mat::Concrete,
             floor_cut);
    add_slab(mb, x0 - 0.5f, x1 + 0.5f, zN - 0.5f, zS + 0.5f, H, false, ceiling, mat::Matte,
             ceil_cut);

    struct WallDef { V3 a, b, n; };
    const WallDef walls[4] = {
        {{x0, 0, zS}, {x0, 0, zN}, {1, 0, 0}},    // west
        {{x1, 0, zN}, {x1, 0, zS}, {-1, 0, 0}},   // east
        {{x0, 0, zN}, {x1, 0, zN}, {0, 0, 1}},    // north
        {{x1, 0, zS}, {x0, 0, zS}, {0, 0, -1}},   // south
    };
    const Color dark_plate{0.045f, 0.052f, 0.060f};
    const Color curb_col{0.19f, 0.20f, 0.21f};
    for (const WallDef& w : walls) {
        const V3 up{0, 1, 0};
        mb.quad(w.a, w.b, w.b + up * H, w.a + up * H, wall, mat::Matte);
        const V3 o1 = w.n * 0.02f, o2 = w.n * 0.026f;
        mb.quad(w.a + o1, w.b + o1, w.b + o1 + up * 1.1f, w.a + o1 + up * 1.1f, band, mat::Matte);
        mb.quad(w.a + o2 + up * 1.1f, w.b + o2 + up * 1.1f, w.b + o2 + up * 1.18f,
                w.a + o2 + up * 1.18f, yellow, mat::Matte);
        const V3 o3 = w.n * 0.04f;
        mb.quad(w.a + o3, w.b + o3, w.b + o3 + up * 0.11f, w.a + o3 + up * 0.11f, curb_col,
                mat::Matte);
        mb.quad(w.a + up * 0.11f, w.b + up * 0.11f, w.b + o3 + up * 0.11f, w.a + o3 + up * 0.11f,
                curb_col, mat::Matte);
    }
    // Sign band & bay numbers along north and south walls.
    mb.quad({x0 + 4.0f, 1.48f, zN + 0.024f}, {x1 - 4.0f, 1.48f, zN + 0.024f},
            {x1 - 4.0f, 2.12f, zN + 0.024f}, {x0 + 4.0f, 2.12f, zN + 0.024f}, dark_plate,
            mat::Matte);
    mb.quad({x1 - 4.0f, 1.48f, zS - 0.024f}, {x0 + 4.0f, 1.48f, zS - 0.024f},
            {x0 + 4.0f, 2.12f, zS - 0.024f}, {x1 - 4.0f, 2.12f, zS - 0.024f}, dark_plate,
            mat::Matte);
    {
        char buf[16];
        for (int i = 0; i < 26; ++i) {
            const float x = -39.0f + 3.0f * static_cast<float>(i) + 1.5f;
            if (i % 2 == 0) {
                std::snprintf(buf, sizeof buf, "%02d", i + 1);
                const float wtext = static_cast<float>(font::text_width(buf)) * 0.072f;
                mb.text(buf, {x - 0.5f * wtext, 1.56f, zN + 0.032f}, {1, 0, 0}, {0, 1, 0}, 0.072f,
                        white, mat::Matte);
                std::snprintf(buf, sizeof buf, "%02d", 52 - i);
                mb.text(buf, {x + 0.5f * wtext, 1.56f, zS - 0.032f}, {-1, 0, 0}, {0, 1, 0}, 0.072f,
                        white, mat::Matte);
            }
            const Color stop_col{0.72f, 0.52f, 0.06f};
            constexpr float ws = layer::kWheelStop;
            mb.quad({x - 0.90f, ws, zN + 1.15f}, {x + 0.90f, ws, zN + 1.15f},
                    {x + 0.90f, ws, zN + 1.00f}, {x - 0.90f, ws, zN + 1.00f}, stop_col,
                    mat::FloorPaint);
            mb.quad({x - 0.90f, ws, zS - 1.00f}, {x + 0.90f, ws, zS - 1.00f},
                    {x + 0.90f, ws, zS - 1.15f}, {x - 0.90f, ws, zS - 1.15f}, stop_col,
                    mat::FloorPaint);
        }
    }
    // Flush galvanized drainage trench grates across turnaround thresholds.
    for (const float gx : {-34.6f, 34.6f}) {
        constexpr float gy = layer::kTrenchGrate;
        mb.quad({gx - 0.16f, gy, 20.6f}, {gx + 0.16f, gy, 20.6f},
                {gx + 0.16f, gy, -20.6f}, {gx - 0.16f, gy, -20.6f}, {0.46f, 0.49f, 0.52f},
                mat::TrenchGrate);
    }
    // JIS Z 8210 green/white illuminated EXIT sign on the west wall.
    {
        const float px = 0.044f;
        const char* label = "\x03 \x01\x02 EXIT";
        const float wtext = static_cast<float>(font::text_width(label)) * px;
        const float half_z = 0.5f * wtext + 0.16f;
        mb.box({x0 + 0.055f, 2.28f, 0.0f}, {0.045f, 0.255f, half_z + 0.035f},
               {0.05f, 0.055f, 0.06f}, mat::Trim);
        mb.box({x0 + 0.088f, 2.28f, 0.0f}, {0.018f, 0.220f, half_z}, {0.015f, 0.34f, 0.11f},
               mat::Emissive);
        mb.text(label, {x0 + 0.112f, 2.28f - 3.5f * px, 0.5f * wtext}, {0, 0, -1}, {0, 1, 0},
                px, {0.96f, 1.0f, 0.96f}, mat::Emissive);
    }
    // Level zone signplate on the east wall north of the ramp gallery.
    {
        const float sz = -30.0f;
        mb.box({x1 - 0.04f, 2.02f, sz}, {0.025f, 0.52f, 2.35f}, dark_plate, mat::Trim);
        mb.box({x1 - 0.068f, 2.495f, sz}, {0.008f, 0.035f, 2.30f}, yellow, mat::Matte);
        const float w_b2 = static_cast<float>(font::text_width("B2F")) * 0.085f;
        mb.text("B2F", {x1 - 0.072f, 1.81f, sz - 0.5f * w_b2}, {0, 0, 1}, {0, 1, 0}, 0.085f, yellow,
                mat::Matte);
        const float w_sub = static_cast<float>(font::text_width("TOKYO PARKING")) * 0.032f;
        mb.text("TOKYO PARKING", {x1 - 0.072f, 1.545f, sz - 0.5f * w_sub}, {0, 0, 1}, {0, 1, 0},
                0.032f, white, mat::Matte);
    }
    // RX-7 ONLY stencilled on the west wall.
    {
        const float px = 0.085f;
        const float w = static_cast<float>(font::text_width("RX-7 ONLY")) * px;
        const float zc = -19.0f;
        mb.text("RX-7 ONLY", {x0 + 0.03f, 1.42f, zc + 0.5f * w}, {0, 0, -1}, {0, 1, 0}, px, yellow,
                mat::Matte);
    }
    // ROTARY CLUB neon over the north bays at each neon light.
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        if (drift::light_tone(g, i) != drift::LightTone::Neon) continue;
        const V3 c = from_plan(g.lights[i].x, g.lights[i].y, 0.0f);
        const float px = 0.055f;
        const float w = static_cast<float>(font::text_width("ROTARY CLUB")) * px;
        const float yc = 2.47f;
        mb.box({c.x, yc, zN + 0.03f}, {0.5f * w + 0.18f, 0.26f, 0.03f}, dark_plate, mat::Trim);
        mb.text("ROTARY CLUB", {c.x - 0.5f * w, yc - 3.5f * px, zN + 0.065f}, {1, 0, 0}, {0, 1, 0}, px,
                lamp_rgb(drift::LightTone::Neon), mat::Emissive);
    }

    // Ceiling beams (stopping clear of any East ceiling ramp cutout).
    const Color beam{0.24f, 0.25f, 0.265f};
    const float beam_x1 = ceil_cut.active ? (ceil_cut.x0 - 0.5f) : x1;
    for (const float py : {-30.0f, -13.5f, 0.0f, 13.5f, 30.0f}) {
        const float bx1 = (std::abs(py) <= 19.0f) ? beam_x1 : x1;
        mb.box({0.5f * (x0 + bx1), 2.97f, -py}, {0.5f * (bx1 - x0), 0.22f, 0.25f}, beam, mat::Matte);
    }
    for (int i = -6; i <= 6; ++i) {
        const float x = 6.0f * static_cast<float>(i);
        mb.box({x, 3.0f, 0.5f * (zN + zS)}, {0.22f, 0.19f, 0.5f * (zS - zN)}, beam, mat::Matte);
    }

    // Overhead MEP: strictly y >= 2.62 m and clear of beams & ramp cutouts.
    const Color fire_red{0.58f, 0.075f, 0.055f};
    const Color galv{0.46f, 0.49f, 0.52f};
    const Color dark_steel{0.18f, 0.19f, 0.21f};
    for (const float z : {zN + 0.55f, zS - 0.55f}) {
        mb.tube({0.5f * (x0 + x1), 2.695f, z}, {1, 0, 0}, {0, 1, 0}, 0.050f, 0.5f * (x1 - x0), 10,
                fire_red, mat::Metal);
        for (float bx = -42.0f; bx <= 42.0f; bx += 12.0f) {
            mb.tube({bx, 2.695f, z}, {1, 0, 0}, {0, 1, 0}, 0.055f, 0.14f, 10, white, mat::Matte);
        }
        mb.tube({0.5f * (x0 + x1), 2.740f, z + (z < 0 ? 0.26f : -0.26f)}, {1, 0, 0}, {0, 1, 0},
                0.055f, 0.5f * (x1 - x0), 10, galv, mat::Metal);
    }
    for (const float sx : {-27.0f, -9.0f, 9.0f, 27.0f}) {
        mb.tube({sx, 2.710f, 0.0f}, {0, 0, 1}, {1, 0, 0}, 0.025f, 38.0f, 8, fire_red, mat::Metal);
        for (const float sz : {-34.0f, -18.0f, -9.25f, 9.25f, 18.0f, 34.0f}) {
            mb.box({sx, 2.670f, sz}, {0.014f, 0.025f, 0.014f}, galv, mat::Metal);
            mb.disc({sx, 2.644f, sz}, {0, -1, 0}, {1, 0, 0}, 0.032f, 8, {0.68f, 0.58f, 0.30f},
                    mat::Metal);
        }
    }
    for (const float dz : {-16.6f, 16.6f}) {
        mb.box({-2.0f, 2.715f, dz}, {38.0f, 0.075f, 0.24f}, galv, mat::Metal);
        for (float fx = -33.0f; fx <= 33.0f; fx += 6.0f) {
            mb.box({fx, 2.715f, dz}, {0.024f, 0.088f, 0.262f}, dark_steel, mat::Metal);
            mb.box({fx, 2.995f, dz - 0.25f}, {0.014f, 0.195f, 0.010f}, dark_steel, mat::Metal);
            mb.box({fx, 2.995f, dz + 0.25f}, {0.014f, 0.195f, 0.010f}, dark_steel, mat::Metal);
        }
    }
    for (const float cz : {-12.75f, 12.75f}) {
        mb.box({-2.0f, 2.730f, cz}, {38.0f, 0.018f, 0.16f}, dark_steel, mat::Metal);
        mb.box({-2.0f, 2.760f, cz}, {38.0f, 0.016f, 0.11f}, {0.04f, 0.045f, 0.05f}, mat::Trim);
    }

    // Pillars & barriers.
    const Color pillar_concrete{0.30f, 0.31f, 0.32f};
    const Color blue{0.055f, 0.16f, 0.42f};
    const Color rubber_guard{0.025f, 0.027f, 0.030f};
    int pillar_index = 0;
    for (const drift::Obstacle& o : g.obstacles) {
        if (o.kind == drift::ObstacleKind::LinkWall) {
            add_link_wall(mb, o.box);
            continue;
        }
        if (is_ramp_structure_barrier(g, o)) {
            add_ramp_barrier_wall(mb, g, o, H);
            continue;
        }
        const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
        const float hx = static_cast<float>(o.box.half.x);
        const float hz = static_cast<float>(o.box.half.y);
        const float yaw = static_cast<float>(o.box.angle);
        const M4 xf = translate(c) * rotate_y(yaw);
        if (o.kind == drift::ObstacleKind::Pillar) {
            mb.box({0, 0.04f, 0}, {hx + 0.015f, 0.04f, hz + 0.015f}, curb_col, mat::Matte, xf);
            mb.box({0, 0.5f, 0}, {hx, 0.5f, hz}, {0.9f, 0.7f, 0.1f}, mat::Hazard, xf);
            for (const float sx : {-1.0f, 1.0f}) {
                for (const float sz : {-1.0f, 1.0f}) {
                    mb.box({sx * (hx + 0.008f), 0.52f, sz * (hz - 0.035f)},
                           {0.012f, 0.46f, 0.045f}, rubber_guard, mat::Rubber, xf);
                    mb.box({sx * (hx - 0.035f), 0.52f, sz * (hz + 0.008f)},
                           {0.045f, 0.46f, 0.012f}, rubber_guard, mat::Rubber, xf);
                }
            }
            mb.box({0, 0.5f * (1.0f + H), 0}, {hx, 0.5f * (H - 1.0f), hz}, pillar_concrete,
                   mat::Matte, xf);
            mb.box({0, 1.38f, 0}, {hx + 0.010f, 0.24f, hz + 0.010f}, dark_plate, mat::Matte, xf);
            mb.box({0, 2.14f, 0}, {hx + 0.012f, 0.27f, hz + 0.012f}, blue, mat::Matte, xf);
            char label[8];
            std::snprintf(label, sizeof label, "%c%d", 'A' + (pillar_index % 8),
                          pillar_index / 8 + 1);
            const float px = 0.05f;
            const float tw = static_cast<float>(font::text_width(label)) * px;
            const V3 faces[4][2] = {{{1, 0, 0}, {0, 0, -1}}, {{-1, 0, 0}, {0, 0, 1}},
                                    {{0, 0, 1}, {1, 0, 0}}, {{0, 0, -1}, {-1, 0, 0}}};
            for (const auto& f : faces) {
                const V3 n = f[0], r = f[1];
                const float ext = (std::abs(n.x) > 0.5f) ? hx : hz;
                const V3 base = n * (ext + 0.025f) - r * (0.5f * tw) + V3{0, 2.14f - 3.5f * px, 0};
                mb.text(label, xf.transform_point(base), xf.transform_dir(r), {0, 1, 0}, px, white,
                        mat::Matte);
                const float b2_px = 0.056f;
                const float b2_w = static_cast<float>(font::text_width("B2")) * b2_px;
                const V3 b2 = n * (ext + 0.025f) - r * (0.5f * b2_w) + V3{0, 1.38f - 3.5f * b2_px, 0};
                mb.text("B2", xf.transform_point(b2), xf.transform_dir(r), {0, 1, 0}, b2_px, yellow,
                        mat::Matte);
            }
            if (pillar_index % 4 == 0) {
                mb.box({hx + 0.075f, 0.72f, 0}, {0.065f, 0.26f, 0.15f}, fire_red, mat::Matte, xf);
                mb.box({hx + 0.142f, 0.78f, 0}, {0.005f, 0.11f, 0.095f}, dark_plate, mat::GlossTrim,
                       xf);
                mb.box({hx + 0.020f, 1.745f, 0}, {0.012f, 0.070f, 0.155f}, fire_red, mat::Matte, xf);
            }
            ++pillar_index;
        } else {
            // Angled corner Jersey barrier.
            const std::array<std::array<float, 2>, 5> prof{{
                {0.35f, 0.0f}, {0.32f, 0.09f}, {0.16f, 0.30f}, {0.11f, 0.80f}, {0.0f, 0.82f}}};
            for (int s = 0; s < 4; ++s) {
                const float xa = -hx + 2.0f * hx * static_cast<float>(s) / 4.0f;
                const float xb = -hx + 2.0f * hx * static_cast<float>(s + 1) / 4.0f;
                const Color col =
                    (s % 2 == 0) ? Color{0.62f, 0.065f, 0.050f} : Color{0.78f, 0.79f, 0.76f};
                for (int side = -1; side <= 1; side += 2) {
                    const float sz = static_cast<float>(side);
                    for (std::size_t k = 0; k + 1 < prof.size(); ++k) {
                        const Color c_seg = (k == 0) ? curb_col : col;
                        const V3 a{xa, prof[k][1], sz * prof[k][0]};
                        const V3 b{xb, prof[k][1], sz * prof[k][0]};
                        const V3 cc{xb, prof[k + 1][1], sz * prof[k + 1][0]};
                        const V3 d{xa, prof[k + 1][1], sz * prof[k + 1][0]};
                        mb.quad(xf.transform_point(a), xf.transform_point(b),
                                xf.transform_point(cc), xf.transform_point(d), c_seg, mat::Matte);
                    }
                }
            }
        }
    }

    // Hanging JIS aisle exit signs.
    for (const float sx : {-15.0f, 15.0f}) {
        for (const float sz : {-9.25f, 9.25f}) {
            const float px = 0.024f;
            const char* txt = "\x03 \x01\x02 EXIT";
            const float tw = static_cast<float>(font::text_width(txt)) * px;
            const float hz_s = 0.5f * tw + 0.09f;
            mb.box({sx, 2.74f, sz}, {0.032f, 0.135f, hz_s + 0.02f}, dark_steel, mat::Trim);
            mb.box({sx, 2.74f, sz}, {0.036f, 0.115f, hz_s}, {0.36f, 0.40f, 0.38f}, mat::Emissive);
            const Color exit_green{0.01f, 0.22f, 0.07f};
            mb.text(txt, {sx + 0.040f, 2.74f - 3.5f * px, sz + 0.5f * tw}, {0, 0, -1}, {0, 1, 0},
                    px, exit_green, mat::Matte);
            mb.text(txt, {sx - 0.040f, 2.74f - 3.5f * px, sz - 0.5f * tw}, {0, 0, 1}, {0, 1, 0},
                    px, exit_green, mat::Matte);
            for (const float dz_r : {-hz_s * 0.7f, hz_s * 0.7f}) {
                mb.box({sx, 3.03f, sz + dz_r}, {0.008f, 0.16f, 0.008f}, galv, mat::Metal);
            }
        }
    }

    // Double-tube fluorescent troffers across core & extended wings.
    const Color enamel_white{0.58f, 0.60f, 0.62f};
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        if (drift::light_tone(g, i) == drift::LightTone::Neon) continue;
        const Color tube = lamp_rgb(drift::light_tone(g, i));
        const V3 c = from_plan(g.lights[i].x, g.lights[i].y, 0.0f);
        mb.box({c.x, 2.81f, c.z}, {0.63f, 0.022f, 0.075f}, dark_steel, mat::Metal);
        for (const float zs : {-1.0f, 1.0f}) {
            mb.quad({c.x - 0.63f, 2.79f, c.z + zs * 0.065f},
                    {c.x + 0.63f, 2.79f, c.z + zs * 0.065f},
                    {c.x + 0.63f, 2.735f, c.z + zs * 0.135f},
                    {c.x - 0.63f, 2.735f, c.z + zs * 0.135f}, enamel_white, mat::Matte);
        }
        const float m = (i == 13) ? mat::Flicker : mat::Emissive;
        mb.tube({c.x, 2.730f, c.z - 0.048f}, {1, 0, 0}, {0, 1, 0}, 0.017f, 0.595f, 6, tube, m);
        mb.tube({c.x, 2.730f, c.z + 0.048f}, {1, 0, 0}, {0, 1, 0}, 0.017f, 0.595f, 6, tube, m);
        for (const float dx : {-0.50f, 0.50f}) {
            mb.box({c.x + dx, 3.01f, c.z}, {0.008f, 0.18f, 0.008f}, galv, mat::Metal);
        }
    }

    add_floor_paint(mb, g);
    const float stop_half = 0.5f * 0.12f * static_cast<float>(font::text_width("STOP"));
    mb.text("STOP", {-37.6f, layer::kLegend, 18.0f - stop_half}, {0, 0, 1}, {1, 0, 0}, 0.12f, white,
            mat::FloorPaint);
    mb.text("STOP", {37.6f, layer::kLegend, -18.0f + stop_half}, {0, 0, -1}, {-1, 0, 0}, 0.12f, white,
            mat::FloorPaint);
    const float dz_px = 0.10f;
    const float dz_w = static_cast<float>(font::text_width("DRIFT ZONE")) * dz_px;
    mb.text("DRIFT ZONE", {38.3f - 0.5f * dz_w, layer::kLegend, 10.2f}, {1, 0, 0}, {0, 0, -1}, dz_px,
            white, mat::FloorPaint);

    shift_vertices_y(mb.verts, start_v, static_cast<float>(g.base_z));
}

void build_covered_floor_into(MeshBuilder& mb, const drift::Garage& g,
                              const drift::ParkingTower* tower, bool include_skyline) {
    const std::size_t start_v = mb.verts.size();
    const float x0 = static_cast<float>(g.min_x), x1 = static_cast<float>(g.max_x);
    const float zN = static_cast<float>(-g.max_y), zS = static_cast<float>(-g.min_y);
    const float hx = static_cast<float>(g.max_x);
    const float hz = static_cast<float>(g.max_y);
    const float roof = static_cast<float>(g.ceiling_height);
    const float wall = g.parapet_height > 0.0 ? static_cast<float>(g.parapet_height) : roof;
    const Color concrete{0.145f, 0.152f, 0.162f};
    const Color wall_concrete{0.28f, 0.30f, 0.32f};
    const Color ceiling{0.19f, 0.20f, 0.215f};
    const Color coping{0.32f, 0.35f, 0.38f};
    const Color steel{0.10f, 0.12f, 0.14f};
    const Color amber{0.84f, 0.58f, 0.045f};
    const Color white{0.84f, 0.85f, 0.82f};
    const Color teal{0.10f, 0.32f, 0.35f};

    const Cutout floor_cut = floor_cutout_for(g, tower);
    const Cutout ceil_cut = ceiling_cutout_for(g, tower);

    // Floor slab (with cutout for ramp arriving from below) and ceiling slab (with cutout for UP ramp).
    add_slab(mb, x0 - 0.36f, x1 + 0.36f, zN - 0.36f, zS + 0.36f, 0.0f, true, concrete,
             mat::Concrete, floor_cut);
    add_slab(mb, x0 - 0.36f, x1 + 0.36f, zN - 0.36f, zS + 0.36f, roof, false, ceiling, mat::Matte,
             ceil_cut);
    // Exterior slab-edge spandrel fascia wrapping the outside of the deck.
    const float slab = static_cast<float>(g.slab_thickness);
    mb.box({0, -0.5f * slab, zN - 0.25f}, {hx + 0.36f, 0.5f * slab, 0.15f}, wall_concrete, mat::Matte);
    mb.box({0, -0.5f * slab, zS + 0.25f}, {hx + 0.36f, 0.5f * slab, 0.15f}, wall_concrete, mat::Matte);
    mb.box({x0 - 0.25f, -0.5f * slab, 0}, {0.15f, 0.5f * slab, hz + 0.36f}, wall_concrete, mat::Matte);
    mb.box({x1 + 0.25f, -0.5f * slab, 0}, {0.15f, 0.5f * slab, hz + 0.36f}, wall_concrete, mat::Matte);

    // Perimeter walls or open-sided parapets + structural exterior corner/facade piers.
    for (float side : {-1.0f, 1.0f}) {
        mb.box({0, wall * 0.5f, side * (hz + 0.15f)}, {hx + 0.3f, wall * 0.5f, 0.15f},
               wall_concrete, mat::Matte);
        mb.box({side * (hx + 0.15f), wall * 0.5f, 0}, {0.15f, wall * 0.5f, hz}, wall_concrete,
               mat::Matte);
        const float trim_y = g.parapet_height > 0.0 ? wall - 0.1f : 1.0f;
        mb.box({0, trim_y, side * (hz + 0.02f)}, {hx, 0.045f, 0.035f}, coping, mat::Metal);
        mb.box({side * (hx + 0.02f), trim_y, 0}, {0.035f, 0.045f, hz}, coping, mat::Metal);
        if (g.parapet_height > 0.0) {
            // Exterior structural concrete columns tying open-sided floors together.
            for (float px = -hx; px <= hx + 0.1f; px += 28.0f) {
                mb.box({px, roof * 0.5f, side * (hz + 0.20f)}, {0.42f, roof * 0.5f, 0.28f},
                       wall_concrete, mat::Matte);
            }
            for (float pz = -hz + 24.0f; pz <= hz - 24.0f; pz += 24.0f) {
                mb.box({side * (hx + 0.20f), roof * 0.5f, pz}, {0.28f, roof * 0.5f, 0.42f},
                       wall_concrete, mat::Matte);
            }
        }
    }

    for (const auto& o : g.obstacles) {
        if (o.kind == drift::ObstacleKind::LinkWall) {
            add_link_wall(mb, o.box);
            continue;
        }
        if (is_ramp_structure_barrier(g, o)) {
            add_ramp_barrier_wall(mb, g, o, roof);
            continue;
        }
        const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
        const M4 xf = translate(c) * rotate_y(static_cast<float>(o.box.angle));
        const float x = static_cast<float>(o.box.half.x);
        const float z = static_cast<float>(o.box.half.y);
        if (o.kind == drift::ObstacleKind::Pillar) {
            mb.box({0, 0.45f, 0}, {x, 0.45f, z}, amber, mat::Hazard, xf);
            mb.box({0, (roof + 0.9f) * 0.5f, 0}, {x, (roof - 0.9f) * 0.5f, z}, wall_concrete,
                   mat::Matte, xf);
            mb.box({0, 1.75f, 0}, {x + 0.01f, 0.12f, z + 0.01f}, teal, mat::Matte, xf);
        } else {
            mb.box({0, 0.25f, 0}, {x, 0.25f, z}, coping, mat::Matte, xf);
            mb.box({0, 0.525f, 0}, {x, 0.025f, z}, amber, mat::Matte, xf);
        }
    }

    const float lamp_y = static_cast<float>(g.light_height);
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const V3 p = from_plan(g.lights[i].x, g.lights[i].y, lamp_y);
        mb.box(p + V3{0, 0.10f, 0}, {0.76f, 0.07f, 0.17f}, steel, mat::Metal);
        mb.box(p + V3{0, 0.025f, 0}, {0.65f, 0.02f, 0.11f}, lamp_rgb(drift::light_tone(g, i)),
               mat::Emissive);
    }
    // Ceiling structural ribs (skipping over any ceiling ramp cutout!).
    for (float x = -hx + 8.0f; x < hx - 4.0f; x += 12.0f) {
        if (ceil_cut.active && x >= ceil_cut.x0 - 1.0f && x <= ceil_cut.x1 + 1.0f) continue;
        mb.box({x, roof - 0.14f, 0}, {0.16f, 0.14f, hz}, ceiling, mat::Matte);
    }

    add_floor_paint(mb, g);
    if (g.level == drift::Level::Practice || g.level == drift::Level::Plaza) {
        const float px = g.level == drift::Level::Practice ? 0.16f : 0.24f;
        const float width = static_cast<float>(font::text_width("DRIFT ZONE")) * px;
        mb.text("DRIFT ZONE", {-width * 0.5f, layer::kLegend, 1.5f}, {1, 0, 0}, {0, 0, -1}, px,
                white, mat::FloorPaint);
    }
    char banner[64];
    std::snprintf(banner, sizeof banner, "%s  %s", drift::floor_code(g.level),
                  drift::level_name(g.level));
    const float sign_px = 0.14f;
    const float sign_w = static_cast<float>(font::text_width(banner)) * sign_px;
    const float sign_y = std::min(roof - 0.75f, 3.3f);
    for (float side : {-1.0f, 1.0f}) {
        const float z = side * (hz - 0.28f);
        mb.box({0, sign_y, z}, {0.5f * sign_w + 0.35f, 0.62f, 0.12f}, steel, mat::Metal);
        mb.text(banner, {side * 0.5f * sign_w, sign_y - 0.45f, z - side * 0.125f},
                {-side, 0, 0}, {0, 1, 0}, sign_px, amber, mat::Emissive);
    }

    shift_vertices_y(mb.verts, start_v, static_cast<float>(g.base_z));
    if (include_skyline && g.parapet_height > 0.0) {
        add_night_skyline(mb, std::max(148.0f, 1.4f * std::hypot(hx, hz)),
                          static_cast<float>(g.base_z));
    }
}

void build_open_deck_into(MeshBuilder& mb, const drift::Garage& g,
                          const drift::ParkingTower* tower, bool include_skyline) {
    const std::size_t start_v = mb.verts.size();
    const float x0 = static_cast<float>(g.min_x), x1 = static_cast<float>(g.max_x);
    const float zN = static_cast<float>(-g.max_y), zS = static_cast<float>(-g.min_y);
    const float lamp_h = static_cast<float>(g.light_height);
    const Color deck{0.145f, 0.152f, 0.162f};
    const Color parapet{0.30f, 0.31f, 0.32f};
    const Color coping{0.40f, 0.41f, 0.42f};
    const Color yellow{0.84f, 0.58f, 0.045f};
    const Color white{0.84f, 0.85f, 0.82f};
    const Color stripe_red{0.62f, 0.10f, 0.11f};
    const Color dark_plate{0.045f, 0.052f, 0.060f};
    const Color dark_steel{0.18f, 0.19f, 0.21f};
    const Color galv{0.46f, 0.49f, 0.52f};
    const Color curb_col{0.19f, 0.20f, 0.21f};
    constexpr float kParapetH = 1.1f;
    constexpr float kParapetT = 0.35f;

    const Cutout floor_cut = floor_cutout_for(g, tower);
    add_slab(mb, x0 - kParapetT, x1 + kParapetT, zN - kParapetT, zS + kParapetT, 0.0f, true, deck,
             mat::Concrete, floor_cut);

    struct WallDef { V3 a, b, n; };
    const WallDef walls[4] = {
        {{x0, 0, zS}, {x0, 0, zN}, {1, 0, 0}},
        {{x1, 0, zN}, {x1, 0, zS}, {-1, 0, 0}},
        {{x0, 0, zN}, {x1, 0, zN}, {0, 0, 1}},
        {{x1, 0, zS}, {x0, 0, zS}, {0, 0, -1}},
    };
    const V3 up{0, 1, 0};
    for (const WallDef& w : walls) {
        const V3 out = w.n * -kParapetT;
        const V3 run = normalize(w.b - w.a);
        const V3 ext = run * kParapetT;
        mb.quad(w.a, w.b, w.b + up * kParapetH, w.a + up * kParapetH, parapet, mat::Matte);
        mb.quad(w.b + out + ext, w.a + out - ext, w.a + out - ext + up * kParapetH,
                w.b + out + ext + up * kParapetH, parapet, mat::Matte);
        const V3 c = (w.a + w.b) * 0.5f + out * 0.5f + up * (kParapetH + 0.05f);
        const float half_run = 0.5f * length(w.b - w.a) + kParapetT + 0.04f;
        const V3 half = std::abs(run.x) > 0.5f ? V3{half_run, 0.05f, 0.5f * kParapetT + 0.04f}
                                               : V3{0.5f * kParapetT + 0.04f, 0.05f, half_run};
        mb.box(c, half, coping, mat::Matte);
        const V3 o3 = w.n * 0.04f;
        mb.quad(w.a + o3, w.b + o3, w.b + o3 + up * 0.11f, w.a + o3 + up * 0.11f, curb_col,
                mat::Matte);
        mb.quad(w.a + up * 0.11f, w.b + up * 0.11f, w.b + o3 + up * 0.11f, w.a + o3 + up * 0.11f,
                curb_col, mat::Matte);
        const float len = length(w.b - w.a);
        const V3 o1 = w.n * 0.02f;
        int k = 0;
        for (float s = 2.0f; s + 3.6f < len - 1.0f; s += 4.0f, ++k) {
            const V3 a = w.a + o1 + run * s;
            const V3 b = a + run * 3.6f;
            mb.quad(a + up * 0.44f, b + up * 0.44f, b + up * 0.66f, a + up * 0.66f,
                    k % 2 == 0 ? stripe_red : white, mat::Matte);
        }
    }

    // Lamp posts.
    for (const drift::Obstacle& o : g.obstacles) {
        if (o.kind != drift::ObstacleKind::Pillar) continue;
        const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
        const float hx = static_cast<float>(o.box.half.x);
        const float hz = static_cast<float>(o.box.half.y);
        mb.box({c.x, 0.04f, c.z}, {hx + 0.06f, 0.04f, hz + 0.06f}, curb_col, mat::Matte);
        mb.box({c.x, 0.45f, c.z}, {hx, 0.45f, hz}, yellow, mat::Hazard);
        mb.box({c.x, 0.93f, c.z}, {hx + 0.01f, 0.03f, hz + 0.01f}, dark_steel, mat::Metal);
        const float r = std::min(hx, hz) * 0.42f;
        mb.tube({c.x, 0.5f * (0.96f + lamp_h + 0.1f), c.z}, {0, 1, 0}, {1, 0, 0}, r,
                0.5f * (lamp_h + 0.1f - 0.96f), 8, galv, mat::Metal);
    }
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const V3 c = from_plan(g.lights[i].x, g.lights[i].y, 0.0f);
        mb.box({c.x, lamp_h + 0.16f, c.z}, {0.66f, 0.07f, 0.17f}, dark_steel, mat::Metal);
        mb.box({c.x, lamp_h + 0.08f, c.z}, {0.56f, 0.012f, 0.11f}, lamp_rgb(drift::light_tone(g, i)),
               i == 13 ? mat::Flicker : mat::Emissive);
    }

    // Median planters & ramp safety parapets.
    const Color kerb{0.36f, 0.37f, 0.38f};
    const Color soil{0.035f, 0.030f, 0.026f};
    const Color hedge{0.030f, 0.075f, 0.034f};
    for (const drift::Obstacle& o : g.obstacles) {
        if (o.kind == drift::ObstacleKind::Pillar) continue;
        if (o.kind == drift::ObstacleKind::LinkWall) {
            add_link_wall(mb, o.box);
            continue;
        }
        if (is_ramp_structure_barrier(g, o)) {
            add_ramp_barrier_wall(mb, g, o, 1.15f);
            continue;
        }
        const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
        const float hx = static_cast<float>(o.box.half.x);
        const float hz = static_cast<float>(o.box.half.y);
        const M4 xf = translate(c) * rotate_y(static_cast<float>(o.box.angle));
        mb.box({0, 0.16f, 0}, {hx, 0.16f, hz}, kerb, mat::Matte, xf);
        for (const float sz : {-1.0f, 1.0f}) {
            mb.box({0, 0.335f, sz * (hz - 0.07f)}, {hx, 0.015f, 0.07f}, yellow, mat::Matte, xf);
        }
        for (const float sx : {-1.0f, 1.0f}) {
            mb.box({sx * (hx - 0.07f), 0.335f, 0}, {0.07f, 0.015f, hz - 0.14f}, yellow, mat::Matte, xf);
        }
        mb.box({0, 0.33f, 0}, {hx - 0.14f, 0.01f, hz - 0.14f}, soil, mat::Matte, xf);
        for (float x = -hx + 0.9f; x < hx - 0.6f; x += 1.5f) {
            mb.box({x, 0.62f, 0}, {0.55f, 0.28f, hz - 0.30f}, hedge, mat::Matte, xf);
        }
    }

    add_floor_paint(mb, g);
    {
        const float px = 0.16f;
        const float w = static_cast<float>(font::text_width("DRIFT ZONE")) * px;
        mb.text("DRIFT ZONE", {-0.5f * w, layer::kLegend, -2.4f}, {1, 0, 0}, {0, 0, -1}, px, white,
                mat::FloorPaint);
        const float spx = 0.11f;
        const float sw = static_cast<float>(font::text_width("START")) * spx;
        const V3 sp = from_plan(g.spawn_pos.x - 2.3, g.spawn_pos.y, layer::kLegend);
        mb.text("START", {sp.x, sp.y, sp.z - 0.5f * sw}, {0, 0, 1}, {1, 0, 0}, spx, white,
                mat::FloorPaint);
    }
    // Level plate above the east parapet.
    {
        const float sx = x1 + 0.5f * -kParapetT + 0.17f;
        for (const float lz : {-2.0f, 2.0f}) {
            mb.box({sx + 0.05f, 1.45f, lz}, {0.03f, 0.30f, 0.03f}, dark_steel, mat::Metal);
        }
        mb.box({sx, 2.25f, 0.0f}, {0.025f, 0.52f, 2.35f}, dark_plate, mat::Trim);
        mb.box({sx - 0.028f, 2.725f, 0.0f}, {0.008f, 0.035f, 2.30f}, yellow, mat::Matte);
        const float w_rf = static_cast<float>(font::text_width("RF")) * 0.085f;
        mb.text("RF", {sx - 0.032f, 2.04f, -0.5f * w_rf}, {0, 0, 1}, {0, 1, 0}, 0.085f, yellow,
                mat::Matte);
        const float w_sub = static_cast<float>(font::text_width("TOKYO PARKING")) * 0.032f;
        mb.text("TOKYO PARKING", {sx - 0.032f, 1.775f, -0.5f * w_sub}, {0, 0, 1}, {0, 1, 0},
                0.032f, white, mat::Matte);
    }

    shift_vertices_y(mb.verts, start_v, static_cast<float>(g.base_z));
    if (include_skyline) {
        add_night_skyline(mb, 148.0f, static_cast<float>(g.base_z));
    }
}

void add_ramp_mesh(MeshBuilder& mb, const drift::Ramp& r, const drift::ParkingTower& tower) {
    constexpr int kSegs = 16;
    const float x0 = static_cast<float>(r.min_x);
    const float x1 = static_cast<float>(r.max_x);
    const float cx = 0.5f * (x0 + x1);
    const float slab_t = 0.42f;
    const Color road_col{0.155f, 0.162f, 0.172f};
    const Color soffit_col{0.20f, 0.21f, 0.22f};
    const Color wall_col{0.29f, 0.30f, 0.32f};
    const Color amber{0.84f, 0.58f, 0.045f};
    const Color white{0.84f, 0.85f, 0.82f};
    const Color dark_steel{0.12f, 0.14f, 0.16f};
    const Color up_glow{0.16f, 0.88f, 0.42f};
    const Color dn_glow{0.28f, 0.78f, 0.98f};

    const float dir_y = r.high_y > r.low_y ? 1.0f : -1.0f;  // +1 going north (-Z), -1 going south (+Z)
    for (int i = 0; i < kSegs; ++i) {
        const double t0 = static_cast<double>(i) / static_cast<double>(kSegs);
        const double t1 = static_cast<double>(i + 1) / static_cast<double>(kSegs);
        const double py0 = r.low_y + (r.high_y - r.low_y) * t0;
        const double py1 = r.low_y + (r.high_y - r.low_y) * t1;
        double rz0 = 0.0, rz1 = 0.0, s0 = 0.0, s1 = 0.0;
        r.sample(py0, rz0, s0);
        r.sample(py1, rz1, s1);

        const float y0 = static_cast<float>(rz0);
        const float y1 = static_cast<float>(rz1);
        const float z0 = static_cast<float>(-py0);
        const float z1 = static_cast<float>(-py1);

        // Top drivable ramp surface (ensure outward normal points +Y).
        const V3 a0{x0, y0, z0}, b0{x1, y0, z0}, b1{x1, y1, z1}, a1{x0, y1, z1};
        if (dir_y > 0.0f) {
            mb.quad(a0, b0, b1, a1, road_col, mat::Concrete);
            // Solid concrete soffit underneath.
            mb.quad(a0 - V3{0, slab_t, 0}, a1 - V3{0, slab_t, 0}, b1 - V3{0, slab_t, 0},
                    b0 - V3{0, slab_t, 0}, soffit_col, mat::Matte);
        } else {
            mb.quad(a1, b1, b0, a0, road_col, mat::Concrete);
            mb.quad(a1 - V3{0, slab_t, 0}, a0 - V3{0, slab_t, 0}, b0 - V3{0, slab_t, 0},
                    b1 - V3{0, slab_t, 0}, soffit_col, mat::Matte);
        }

        // Ramp side hazard curbs (0.85 m tall along both ramp chute edges) + outer concrete curb.
        const float ch = 0.85f;
        const float inset = 0.03f;
        mb.quad({x0 + inset, y0, z0}, {x0 + inset, y1, z1}, {x0 + inset, y1 + ch, z1},
                {x0 + inset, y0 + ch, z0}, amber, mat::Hazard);
        mb.quad({x1 - inset, y1, z1}, {x1 - inset, y0, z0}, {x1 - inset, y0 + ch, z0},
                {x1 - inset, y1 + ch, z1}, amber, mat::Hazard);

        // Painted lane edge stripes + dashed yellow centerline riding 14 mm above ramp concrete.
        const V3 n_surf = normalize(cross(b0 - a0, a1 - a0));
        const V3 up_n = (n_surf.y >= 0.0f ? n_surf : -n_surf) * 0.014f;
        auto stripe = [&](float sx, float hw, Color col) {
            const V3 p0{sx - hw, y0, z0}, p1{sx + hw, y0, z0}, p2{sx + hw, y1, z1}, p3{sx - hw, y1, z1};
            if (dir_y > 0.0f) mb.quad(p0 + up_n, p1 + up_n, p2 + up_n, p3 + up_n, col, mat::FloorPaint);
            else mb.quad(p3 + up_n, p2 + up_n, p1 + up_n, p0 + up_n, col, mat::FloorPaint);
        };
        stripe(x0 + 0.55f, 0.08f, white);
        stripe(x1 - 0.55f, 0.08f, white);
        if (i % 2 == 0) stripe(cx, 0.09f, amber);

        // Overhead ramp strip lights every 4 segments so the chute glows brightly.
        if (i == 2 || i == 6 || i == 10 || i == 14) {
            const float ym = 0.5f * (y0 + y1) + 2.85f;
            const float zm = 0.5f * (z0 + z1);
            mb.box({cx, ym + 0.08f, zm}, {2.6f, 0.05f, 0.14f}, dark_steel, mat::Metal);
            mb.box({cx, ym + 0.02f, zm}, {2.4f, 0.025f, 0.09f}, {0.94f, 0.99f, 1.00f},
                   mat::Emissive);
        }
    }

    // Seal the concrete slab thickness around the ramp stairwell opening so no light leaks
    // between the lower floor's ceiling and the upper floor's deck on either chute wall.
    const drift::Garage& low_fl = tower.floor(r.lower_floor);
    const drift::Garage& hi_fl = tower.floor(r.upper_floor);
    const float slab_y0 = static_cast<float>(r.low_z + low_fl.ceiling_height);
    const float slab_y1 = static_cast<float>(r.high_z);
    if (slab_y1 > slab_y0 + 1e-3f) {
        const float z_lo = static_cast<float>(-std::max(r.low_y, r.high_y));
        const float z_hi = static_cast<float>(-std::min(r.low_y, r.high_y));
        // West and east inner stairwell slab faces (facing inward toward the ramp lane).
        mb.quad({x0, slab_y0, z_hi}, {x0, slab_y0, z_lo}, {x0, slab_y1, z_lo}, {x0, slab_y1, z_hi},
                wall_col, mat::Matte);
        mb.quad({x1, slab_y0, z_lo}, {x1, slab_y0, z_hi}, {x1, slab_y1, z_hi}, {x1, slab_y1, z_lo},
                wall_col, mat::Matte);
        // North and south stairwell headers framing the slab cutout at both portals.
        mb.quad({x0, slab_y0, z_lo}, {x1, slab_y0, z_lo}, {x1, slab_y1, z_lo}, {x0, slab_y1, z_lo},
                soffit_col, mat::Matte);
        mb.quad({x1, slab_y0, z_hi}, {x0, slab_y0, z_hi}, {x0, slab_y1, z_hi}, {x1, slab_y1, z_hi},
                soffit_col, mat::Matte);
    }

    // Illuminated Ramp Portal Gantries at both ends (lower UP portal + upper DOWN portal).
    auto add_portal = [&](float y_floor, float py, float face_sign, const char* label, Color glow) {
        const float pz = -py;
        const float beam_y = y_floor + 2.68f;
        const float half_w = 0.5f * (x1 - x0);
        // Overhead steel gantry beam + backlit signboard facing approaching drivers.
        mb.box({cx, beam_y, pz}, {half_w, 0.24f, 0.12f}, dark_steel, mat::Metal);
        const float px = 0.052f;
        const float tw = static_cast<float>(font::text_width(label)) * px;
        const float sign_hw = 0.5f * tw + 0.28f;
        mb.box({cx, beam_y, pz + face_sign * 0.13f}, {sign_hw, 0.21f, 0.02f}, {0.03f, 0.04f, 0.05f},
               mat::Trim);
        const V3 right = face_sign > 0.0f ? V3{1, 0, 0} : V3{-1, 0, 0};
        mb.text(label, {cx - right.x * 0.5f * tw, beam_y - 3.5f * px, pz + face_sign * 0.16f},
                right, {0, 1, 0}, px, glow, mat::Emissive);
        // Side pillars framing the portal edges.
        mb.box({x0 + 0.12f, y_floor + 1.35f, pz}, {0.12f, 1.35f, 0.12f}, wall_col, mat::Matte);
        mb.box({x1 - 0.12f, y_floor + 1.35f, pz}, {0.12f, 1.35f, 0.12f}, wall_col, mat::Matte);
    };
    char up_txt[32];
    char dn_txt[32];
    std::snprintf(up_txt, sizeof up_txt, "UP TO %s", drift::floor_code(hi_fl.level));
    std::snprintf(dn_txt, sizeof dn_txt, "DOWN TO %s", drift::floor_code(low_fl.level));
    // Approaching lower portal from outside the chute: face_sign points outward in render Z (-plan_y).
    add_portal(static_cast<float>(r.low_z), static_cast<float>(r.low_y), dir_y > 0.0f ? 1.0f : -1.0f,
               up_txt, up_glow);
    add_portal(static_cast<float>(r.high_z), static_cast<float>(r.high_y),
               dir_y > 0.0f ? -1.0f : 1.0f, dn_txt, dn_glow);
}

}  // namespace

std::size_t TowerDrawLayout::visible_slices(const float cam_pos[4], std::uint32_t total_verts,
                                            std::array<MeshSlice, 16>& out) const noexcept {
    if (!is_tower || total_verts == 0) {
        if (total_verts == 0) return 0;
        out[0] = {0, total_verts};
        return 1;
    }
    const float cx = cam_pos[0];
    const float cy = cam_pos[1];
    const float cz = cam_pos[2];
    const float half_x = static_cast<float>(drift::kTowerHalfX);
    const float half_y = static_cast<float>(drift::kTowerHalfY);
    const float roof_z = floor_base_z[kMaxFloors - 1];
    // Exterior or high-altitude overview cameras draw the full 7-story tower.
    if (std::abs(cx) > half_x + 0.5f || std::abs(cz) > half_y + 0.5f || cy > roof_z + 3.5f ||
        cy < floor_base_z[0] - 1.0f) {
        out[0] = {0, total_verts};
        return 1;
    }

    int cf = 0;
    for (int f = 0; f < kMaxFloors; ++f) {
        if (cy >= floor_base_z[static_cast<std::size_t>(f)] - 0.5f) cf = f;
    }
    const bool open_sides = floor_open_sides[static_cast<std::size_t>(cf)];
    const bool near_ramp = std::abs(cx) >= static_cast<float>(drift::kRampInnerEdgeX) - 12.0f;
    const int f_lo = (open_sides || near_ramp) ? std::max(0, cf - 1) : cf;
    const int f_hi = (open_sides || near_ramp) ? std::min(kMaxFloors - 1, cf + 1) : cf;

    std::size_t n = 0;
    auto push = [&](MeshSlice s) {
        if (s.count == 0) return;
        // Coalesce contiguous slices to minimize draw calls.
        if (n > 0 && out[n - 1].first + out[n - 1].count == s.first) {
            out[n - 1].count += s.count;
        } else if (n < out.size()) {
            out[n++] = s;
        }
    };
    for (int f = f_lo; f <= f_hi; ++f) push(floors[static_cast<std::size_t>(f)]);
    for (int r = 0; r < kMaxRamps; ++r) {
        if (r == cf - 1 || r == cf) push(ramps[static_cast<std::size_t>(r)]);
    }
    if (open_sides) push(skyline);
    return n;
}

std::vector<Vertex> build_single_floor(const drift::Garage& g) {
    MeshBuilder mb;
    const drift::ParkingTower* tower = g.parking_tower();
    if (g.open_air) {
        build_open_deck_into(mb, g, tower, true);
    } else if (g.level == drift::Level::TokyoB2) {
        build_tokyo_b2_into(mb, g, tower);
    } else {
        build_covered_floor_into(mb, g, tower, true);
    }
    return mb.verts;
}

TowerMesh build_tower_mesh(const drift::ParkingTower& tower) {
    TowerMesh tm{};
    MeshBuilder mb;
    mb.verts.reserve(190'000);
    tm.layout.is_tower = true;
    for (int f = 0; f < drift::ParkingTower::kFloorCount; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const drift::Garage& fl = tower.floor(f);
        const auto start = static_cast<std::uint32_t>(mb.verts.size());
        if (fl.open_air) {
            build_open_deck_into(mb, fl, &tower, false);
        } else if (fl.level == drift::Level::TokyoB2) {
            build_tokyo_b2_into(mb, fl, &tower);
        } else {
            build_covered_floor_into(mb, fl, &tower, false);
        }
        tm.layout.floors[fi] = {start, static_cast<std::uint32_t>(mb.verts.size()) - start};
        tm.layout.floor_base_z[fi] = static_cast<float>(fl.base_z);
        tm.layout.floor_open_sides[fi] = fl.open_air || fl.parapet_height > 0.0;
    }
    for (std::size_t ri = 0; ri < tower.ramps.size() && ri < TowerDrawLayout::kMaxRamps; ++ri) {
        const auto start = static_cast<std::uint32_t>(mb.verts.size());
        add_ramp_mesh(mb, tower.ramps[ri], tower);
        tm.layout.ramps[ri] = {start, static_cast<std::uint32_t>(mb.verts.size()) - start};
    }
    // Single shared Tokyo night skyline + sky dome surrounding all 7 stories up through the Roof Deck.
    {
        const auto start = static_cast<std::uint32_t>(mb.verts.size());
        add_night_skyline(mb, 118.0f,
                          static_cast<float>(tower.floor(drift::ParkingTower::kFloorCount - 1).base_z));
        tm.layout.skyline = {start, static_cast<std::uint32_t>(mb.verts.size()) - start};
    }
    tm.verts = std::move(mb.verts);
    return tm;
}

std::vector<Vertex> build_tower(const drift::ParkingTower& tower) {
    return build_tower_mesh(tower).verts;
}

TowerMesh build_garage_layout(const drift::Garage& g) {
    if (const drift::ParkingTower* tw = g.parking_tower(); tw != nullptr) {
        return build_tower_mesh(*tw);
    }
    TowerMesh tm{};
    tm.verts = build_single_floor(g);
    tm.layout.is_tower = false;
    return tm;
}

std::vector<Vertex> build_garage(const drift::Garage& g) {
    return build_garage_layout(g).verts;
}

std::vector<Vertex> build_open_deck(const drift::Garage& g) {
    MeshBuilder mb;
    build_open_deck_into(mb, g, g.parking_tower(), true);
    return mb.verts;
}

}  // namespace gfx
