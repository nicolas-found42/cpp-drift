#include "meshgen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr float kPiF = 3.14159265358979f;

float smooth01(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
float mixf(float a, float b, float t) { return a + (b - a) * t; }

/// Piecewise smooth interpolation through (xs[i], ys[i]); xs ascending.
template <std::size_t N>
float curve(const std::array<float, N>& xs, const std::array<float, N>& ys, float x) {
    if (x <= xs[0]) return ys[0];
    for (std::size_t i = 1; i < N; ++i) {
        if (x <= xs[i]) return mixf(ys[i - 1], ys[i], smooth01(xs[i - 1], xs[i], x));
    }
    return ys[N - 1];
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
                if (!on && col0 >= 0) {  // emit a horizontal run [col0, colx)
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
// Garage
// --------------------------------------------------------------------------------------------

std::vector<Vertex> build_garage(const drift::Garage& g) {
    MeshBuilder mb;
    const float x0 = static_cast<float>(g.min_x), x1 = static_cast<float>(g.max_x);
    const float zN = static_cast<float>(-g.max_y), zS = static_cast<float>(-g.min_y);
    const float H = static_cast<float>(g.ceiling_height);
    const Color concrete{0.42f, 0.42f, 0.41f};
    const Color ceiling{0.36f, 0.37f, 0.38f};
    const Color wall{0.60f, 0.60f, 0.58f};
    const Color band{0.13f, 0.24f, 0.26f};
    const Color yellow{0.86f, 0.62f, 0.07f};
    const Color white{0.86f, 0.86f, 0.83f};

    // Floor (slightly oversized so wall bases never show a seam) and ceiling.
    mb.quad({x0 - 1, 0, zS + 1}, {x1 + 1, 0, zS + 1}, {x1 + 1, 0, zN - 1}, {x0 - 1, 0, zN - 1},
            concrete, mat::Concrete);
    mb.quad({x0 - 1, H, zN - 1}, {x1 + 1, H, zN - 1}, {x1 + 1, H, zS + 1}, {x0 - 1, H, zS + 1},
            ceiling, mat::Matte);

    // Expansion joints in the slab (below the paint layers).
    const Color joint{0.17f, 0.17f, 0.17f};
    for (float x = x0 + 6.0f; x < x1; x += 6.0f) {
        mb.quad({x - 0.02f, 0.003f, zS}, {x + 0.02f, 0.003f, zS}, {x + 0.02f, 0.003f, zN},
                {x - 0.02f, 0.003f, zN}, joint, mat::FloorPaint);
    }

    // Perimeter walls (inward-facing), lower teal band, yellow stripe, bay numbers.
    struct WallDef { V3 a, b, n; };
    const WallDef walls[4] = {
        {{x0, 0, zS}, {x0, 0, zN}, {1, 0, 0}},    // west
        {{x1, 0, zN}, {x1, 0, zS}, {-1, 0, 0}},   // east
        {{x0, 0, zN}, {x1, 0, zN}, {0, 0, 1}},    // north (plan y = max)
        {{x1, 0, zS}, {x0, 0, zS}, {0, 0, -1}},   // south (plan y = min)
    };
    for (const WallDef& w : walls) {
        const V3 up{0, 1, 0};
        mb.quad(w.a, w.b, w.b + up * H, w.a + up * H, wall, mat::Matte);
        const V3 o1 = w.n * 0.02f, o2 = w.n * 0.025f;
        mb.quad(w.a + o1, w.b + o1, w.b + o1 + up * 1.1f, w.a + o1 + up * 1.1f, band, mat::Matte);
        mb.quad(w.a + o2 + up * 1.1f, w.b + o2 + up * 1.1f, w.b + o2 + up * 1.18f,
                w.a + o2 + up * 1.18f, yellow, mat::Matte);
    }
    {
        char buf[16];
        for (int i = 0; i < 28; ++i) {
            const float x = -35.0f + 2.5f * static_cast<float>(i) + 1.25f;
            std::snprintf(buf, sizeof buf, "%02d", i + 1);
            const float wtext = static_cast<float>(font::text_width(buf)) * 0.07f;
            mb.text(buf, {x - 0.5f * wtext, 1.55f, zN + 0.03f}, {1, 0, 0}, {0, 1, 0}, 0.07f, white,
                    mat::Matte);
            std::snprintf(buf, sizeof buf, "%02d", 56 - i);
            mb.text(buf, {x + 0.5f * wtext, 1.55f, zS - 0.03f}, {-1, 0, 0}, {0, 1, 0}, 0.07f, white,
                    mat::Matte);
        }
    }
    // Emissive EXIT sign (出口 EXIT) over the west wall.
    {
        const float px = 0.045f;
        const char* label = "\x01\x02 EXIT";
        const float wtext = static_cast<float>(font::text_width(label)) * px;
        const float zc = 0.0f;
        mb.box({x0 + 0.06f, 2.3f, zc}, {0.04f, 0.24f, 0.5f * wtext + 0.15f}, {0.02f, 0.30f, 0.10f},
               mat::Emissive);
        mb.text(label, {x0 + 0.105f, 2.3f - 3.5f * px, zc + 0.5f * wtext}, {0, 0, -1}, {0, 1, 0}, px,
                {0.95f, 1.0f, 0.95f}, mat::Emissive);
    }
    // Level sign on the east wall.
    mb.text("B2F", {x1 - 0.03f, 1.7f, -1.4f}, {0, 0, 1}, {0, 1, 0}, 0.13f, yellow, mat::Matte);

    // Ceiling beams: longitudinal over the pillar rows, shallower cross beams.
    const Color beam{0.40f, 0.40f, 0.41f};
    for (const float py : {-13.5f, 0.0f, 13.5f}) {
        mb.box({0.5f * (x0 + x1), 2.97f, -py}, {0.5f * (x1 - x0), 0.22f, 0.25f}, beam, mat::Matte);
    }
    for (int i = -5; i <= 5; ++i) {
        const float x = 6.0f * static_cast<float>(i);
        mb.box({x, 3.0f, 0.5f * (zN + zS)}, {0.22f, 0.19f, 0.5f * (zS - zN)}, beam, mat::Matte);
    }
    // Sprinkler / conduit pipes along the long walls.
    for (const float z : {zN + 0.6f, zS - 0.6f}) {
        mb.tube({0.5f * (x0 + x1), 2.62f, z}, {1, 0, 0}, {0, 1, 0}, 0.06f, 0.5f * (x1 - x0), 10,
                {0.62f, 0.12f, 0.08f}, mat::Metal);
        mb.tube({0.5f * (x0 + x1), 2.85f, z + (z < 0 ? 0.25f : -0.25f)}, {1, 0, 0}, {0, 1, 0}, 0.09f,
                0.5f * (x1 - x0), 10, {0.55f, 0.56f, 0.58f}, mat::Metal);
    }

    // Pillars: hazard-striped base, concrete shaft, blue band with level + bay label.
    const Color blue{0.07f, 0.20f, 0.52f};
    int pillar_index = 0;
    for (const drift::Obstacle& o : g.obstacles) {
        const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
        const float hx = static_cast<float>(o.box.half.x);
        const float hz = static_cast<float>(o.box.half.y);
        const float yaw = static_cast<float>(o.box.angle);
        const M4 xf = translate(c) * rotate_y(yaw);
        if (o.kind == drift::ObstacleKind::Pillar) {
            mb.box({0, 0.5f, 0}, {hx, 0.5f, hz}, {0.9f, 0.7f, 0.1f}, mat::Hazard, xf);
            mb.box({0, 0.5f * (1.0f + H), 0}, {hx, 0.5f * (H - 1.0f), hz}, concrete, mat::Matte, xf);
            mb.box({0, 2.1f, 0}, {hx + 0.012f, 0.28f, hz + 0.012f}, blue, mat::Matte, xf);
            char label[8];
            std::snprintf(label, sizeof label, "%c%d", 'A' + (pillar_index % 6), pillar_index / 6 + 1);
            const float px = 0.05f;
            const float tw = static_cast<float>(font::text_width(label)) * px;
            // Four faces: outward normal n, text right vector r.
            const V3 faces[4][2] = {{{1, 0, 0}, {0, 0, -1}}, {{-1, 0, 0}, {0, 0, 1}},
                                    {{0, 0, 1}, {1, 0, 0}}, {{0, 0, -1}, {-1, 0, 0}}};
            for (const auto& f : faces) {
                const V3 n = f[0], r = f[1];
                const float ext = (std::abs(n.x) > 0.5f) ? hx : hz;
                const V3 base = n * (ext + 0.025f) - r * (0.5f * tw) + V3{0, 2.1f - 3.5f * px, 0};
                mb.text(label, xf.transform_point(base), xf.transform_dir(r), {0, 1, 0}, px, white,
                        mat::Matte);
                // "B2" level marking: 11 font px wide at 6 cm/px fits the 0.9 m face.
                const V3 b2 = n * (ext + 0.025f) - r * (0.5f * 0.06f * 11.0f) + V3{0, 1.2f, 0};
                mb.text("B2", xf.transform_point(b2), xf.transform_dir(r), {0, 1, 0}, 0.06f, yellow,
                        mat::Matte);
            }
            if (pillar_index % 3 == 0) {  // fire extinguisher cabinet on the hazard base
                mb.box({hx + 0.08f, 0.72f, 0}, {0.07f, 0.24f, 0.14f}, {0.75f, 0.06f, 0.05f},
                       mat::Matte, xf);
            }
            ++pillar_index;
        } else {
            // Jersey barrier: extruded profile along local X, alternating red/white sections.
            const std::array<std::array<float, 2>, 5> prof{{
                {0.30f, 0.0f}, {0.28f, 0.08f}, {0.14f, 0.30f}, {0.10f, 0.80f}, {0.0f, 0.82f}}};
            const int sections = 2;
            for (int s = 0; s < sections; ++s) {
                const float xa = -hx + 2.0f * hx * static_cast<float>(s) / sections;
                const float xb = -hx + 2.0f * hx * static_cast<float>(s + 1) / sections;
                const Color col = (s % 2 == 0) ? Color{0.70f, 0.08f, 0.06f} : Color{0.85f, 0.85f, 0.82f};
                for (int side = -1; side <= 1; side += 2) {
                    const float sz = static_cast<float>(side);
                    for (std::size_t k = 0; k + 1 < prof.size(); ++k) {
                        const V3 a{xa, prof[k][1], sz * prof[k][0]};
                        const V3 b{xb, prof[k][1], sz * prof[k][0]};
                        const V3 cc{xb, prof[k + 1][1], sz * prof[k + 1][0]};
                        const V3 d{xa, prof[k + 1][1], sz * prof[k + 1][0]};
                        mb.quad(xf.transform_point(a), xf.transform_point(b), xf.transform_point(cc),
                                xf.transform_point(d), col, mat::Matte);
                    }
                }
            }
            for (const float xe : {-hx, hx}) {  // end caps
                for (std::size_t k = 0; k + 1 < prof.size(); ++k) {
                    const V3 a{xe, prof[k][1], -prof[k][0]};
                    const V3 b{xe, prof[k][1], prof[k][0]};
                    const V3 cc{xe, prof[k + 1][1], prof[k + 1][0]};
                    const V3 d{xe, prof[k + 1][1], -prof[k + 1][0]};
                    mb.quad(xf.transform_point(a), xf.transform_point(b), xf.transform_point(cc),
                            xf.transform_point(d), {0.6f, 0.6f, 0.58f}, mat::Matte);
                }
            }
        }
    }

    // Hanging fluorescent fixtures (below beam level, so they never intersect a beam).
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const V3 c = from_plan(g.lights[i].x, g.lights[i].y, 0.0f);
        mb.box({c.x, 2.78f, c.z}, {0.65f, 0.03f, 0.11f}, {0.22f, 0.22f, 0.23f}, mat::Matte);
        const float m = (i == 13) ? mat::Flicker : mat::Emissive;
        mb.box({c.x, 2.725f, c.z - 0.045f}, {0.6f, 0.025f, 0.025f}, {1.0f, 0.98f, 0.92f}, m);
        mb.box({c.x, 2.725f, c.z + 0.045f}, {0.6f, 0.025f, 0.025f}, {1.0f, 0.98f, 0.92f}, m);
        for (const float dx : {-0.5f, 0.5f}) {
            mb.box({c.x + dx, 3.0f, c.z}, {0.008f, 0.19f, 0.008f}, {0.3f, 0.3f, 0.3f}, mat::Metal);
        }
    }

    // Floor paint: each colour on its own layer (1.5 mm apart) so crossings never z-fight.
    auto layer_height = [](drift::PaintColor c, bool arrow) {
        if (arrow) return 0.0105f;
        switch (c) {
            case drift::PaintColor::White: return 0.006f;
            case drift::PaintColor::Yellow: return 0.0075f;
            case drift::PaintColor::Red: return 0.009f;
        }
        return 0.006f;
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
    // Painted STOP legends before the red stop lines.
    // Glyph "up" points along the direction of travel and "right" is the driver's right, so the
    // legend reads upright on approach (cross(right, up) = +Y keeps it un-mirrored from above).
    const float stop_half = 0.5f * 0.12f * static_cast<float>(font::text_width("STOP"));
    mb.text("STOP", {-37.6f, 0.0105f, 18.0f - stop_half}, {0, 0, 1}, {1, 0, 0}, 0.12f, white,
            mat::FloorPaint);  // south lane, travelling +x
    mb.text("STOP", {37.6f, 0.0105f, -18.0f + stop_half}, {0, 0, -1}, {-1, 0, 0}, 0.12f, white,
            mat::FloorPaint);  // north lane, travelling -x
    return mb.verts;
}

// --------------------------------------------------------------------------------------------
// Car body: lofted cross-sections (FD3S proportions)
// --------------------------------------------------------------------------------------------

namespace {

constexpr int kProfile = 12;

struct Section {
    std::array<V3, kProfile> pts;  ///< right half (z >= 0), bottom-centre to roof-centre
    float greenhouse;              ///< 0..1
};

Section car_section(float x, float axle_front, float axle_rear) {
    // Key stations from tail (-2.1425) to nose (+2.1425).
    static const std::array<float, 14> kx{-2.1425f, -2.05f, -1.80f, -1.65f, -1.2125f, -0.95f, -0.35f,
                                          0.05f, 0.35f, 0.80f, 1.2125f, 1.60f, 1.95f, 2.1425f};
    static const std::array<float, 14> khw{0.70f, 0.80f, 0.865f, 0.875f, 0.885f, 0.872f, 0.86f,
                                           0.862f, 0.866f, 0.872f, 0.880f, 0.855f, 0.80f, 0.60f};
    static const std::array<float, 14> kyh{0.84f, 0.93f, 0.95f, 0.94f, 0.92f, 0.885f, 0.86f,
                                           0.84f, 0.82f, 0.80f, 0.80f, 0.72f, 0.60f, 0.47f};
    static const std::array<float, 14> kyb{0.32f, 0.25f, 0.17f, 0.15f, 0.15f, 0.15f, 0.14f,
                                           0.14f, 0.14f, 0.14f, 0.14f, 0.15f, 0.18f, 0.27f};
    // Greenhouse: roof height and half widths between rear-glass base and windshield base.
    static const std::array<float, 6> rx{-1.70f, -1.62f, -0.95f, -0.35f, 0.30f, 0.40f};
    static const std::array<float, 6> ry{0.95f, 0.96f, 1.205f, 1.23f, 0.84f, 0.82f};
    static const std::array<float, 6> rgw{0.66f, 0.66f, 0.62f, 0.60f, 0.66f, 0.67f};

    const float hw = curve(kx, khw, x);
    const float yh = curve(kx, kyh, x);
    const float yb = curve(kx, kyb, x);
    const float g = smooth01(-1.72f, -1.58f, x) * (1.0f - smooth01(0.28f, 0.42f, x));
    const float yr = std::max(curve(rx, ry, x), yh + 0.02f);
    const float gw = std::min(curve(rx, rgw, x), hw * 0.86f);
    const float rw = gw * 0.72f;
    // Hood dips between the FD's raised front fenders.
    const float crown = yh + 0.03f - 0.06f * smooth01(0.4f, 0.8f, x) * (1.0f - smooth01(1.85f, 2.05f, x));

    // Wheel arches: raise the outer bottom around each axle (semicircle, r = 0.365).
    float arch = yb;
    for (const float ax : {axle_front, axle_rear}) {
        const float dx = x - ax;
        const float r = 0.365f;
        if (std::abs(dx) < r) arch = std::max(arch, 0.32f + std::sqrt(r * r - dx * dx));
    }
    arch = std::min(arch, yh - 0.08f);
    const float inner = 0.58f;

    Section s{};
    s.greenhouse = g;
    s.pts[0] = {x, yb, 0.0f};
    s.pts[1] = {x, yb, inner};
    s.pts[2] = {x, arch, inner};
    s.pts[3] = {x, arch, hw * 0.985f};
    const float span = yh - arch;
    s.pts[4] = {x, arch + std::min(0.06f, span * 0.25f), hw};
    s.pts[5] = {x, arch + span * 0.55f, hw};
    s.pts[6] = {x, yh - std::min(0.05f, span * 0.2f), hw * 0.97f};
    s.pts[7] = {x, yh, hw * 0.88f};
    // Greenhouse vs hood/deck crown, blended by g.
    const std::array<V3, 4> gh{V3{x, yh + 0.02f, gw}, V3{x, mixf(yh, yr, 0.72f), mixf(gw, rw, 0.55f)},
                               V3{x, yr - 0.006f, rw}, V3{x, yr, 0.0f}};
    const std::array<V3, 4> hood{V3{x, mixf(yh, crown, 0.55f), hw * 0.66f},
                                 V3{x, mixf(yh, crown, 0.85f), hw * 0.45f},
                                 V3{x, crown, hw * 0.22f}, V3{x, crown, 0.0f}};
    for (std::size_t k = 0; k < 4; ++k) s.pts[8 + k] = lerp(hood[k], gh[k], g);
    return s;
}

float segment_material(int seg, float x, float g, Color& col, Color paint) {
    const Color trim{0.035f, 0.035f, 0.04f};
    const Color glass{0.05f, 0.06f, 0.07f};
    col = paint;
    if (seg <= 2) { col = trim; return mat::Trim; }       // floor, wheel well, arch liner
    if (seg == 4 && x > 1.97f) { col = trim; return mat::Trim; }  // nose intake
    if ((seg == 8 || seg == 9) && g > 0.5f) { col = glass; return mat::Glass; }
    if (seg == 10 && g > 0.5f) {
        const bool windshield = x > -0.33f && x < 0.30f;
        const bool rear_glass = x > -1.62f && x < -0.97f;
        if (windshield || rear_glass) { col = glass; return mat::Glass; }
    }
    return mat::Paint;
}

}  // namespace

std::vector<Vertex> build_car_body(const drift::VehicleParams& p) {
    MeshBuilder mb;
    const float af = static_cast<float>(p.cg_to_front);
    const float ar = static_cast<float>(-p.cg_to_rear());
    const Color paint{0.62f, 0.035f, 0.03f};  // Vintage Red
    const float xr = -2.1425f, xf = 2.1425f;
    constexpr int kStations = 120;

    std::vector<Section> sec(kStations + 1);
    for (int i = 0; i <= kStations; ++i) {
        const float x = xr + (xf - xr) * static_cast<float>(i) / static_cast<float>(kStations);
        sec[static_cast<std::size_t>(i)] = car_section(x, af, ar);
    }
    const float h = (xf - xr) / static_cast<float>(kStations);

    // Smooth normals by central differences over (station, profile) grid.
    auto normal_at = [&](int i, int j) {
        const auto ui = static_cast<std::size_t>(std::clamp(i, 0, kStations));
        const auto ip = static_cast<std::size_t>(std::min(i + 1, kStations));
        const auto im = static_cast<std::size_t>(std::max(i - 1, 0));
        const auto jp = static_cast<std::size_t>(std::min(j + 1, kProfile - 1));
        const auto jm = static_cast<std::size_t>(std::max(j - 1, 0));
        const auto uj = static_cast<std::size_t>(j);
        V3 tx = sec[ip].pts[uj] - sec[im].pts[uj];
        if (length(tx) < 1e-6f) tx = {h, 0, 0};
        V3 tu = sec[ui].pts[jp] - sec[ui].pts[jm];
        if (length(tu) < 1e-6f) tu = {0, 1, 0};
        V3 n = normalize(cross(tx, tu));
        const V3 p0 = sec[ui].pts[uj];
        const V3 out{0.0f, p0.y - 0.55f, p0.z + 0.001f};
        if (dot(n, out) < 0.0f) n = -n;
        return n;
    };

    for (int side = 0; side < 2; ++side) {
        const float sz = side == 0 ? 1.0f : -1.0f;
        auto P = [&](int i, int j) {
            V3 v = sec[static_cast<std::size_t>(i)].pts[static_cast<std::size_t>(j)];
            v.z *= sz;
            return v;
        };
        auto N = [&](int i, int j) {
            V3 n = normal_at(i, j);
            n.z *= sz;
            return n;
        };
        for (int i = 0; i < kStations; ++i) {
            const float xm = xr + (static_cast<float>(i) + 0.5f) * h;
            const float g = 0.5f * (sec[static_cast<std::size_t>(i)].greenhouse +
                                    sec[static_cast<std::size_t>(i + 1)].greenhouse);
            for (int j = 0; j < kProfile - 1; ++j) {
                Color col{};
                const float m = segment_material(j, xm, g, col, paint);
                const V3 a = P(i, j), b = P(i + 1, j), c = P(i + 1, j + 1), d = P(i, j + 1);
                const V3 na = N(i, j), nb = N(i + 1, j), nc = N(i + 1, j + 1), nd = N(i, j + 1);
                mb.vertex(a, na, col, m); mb.vertex(b, nb, col, m); mb.vertex(c, nc, col, m);
                mb.vertex(a, na, col, m); mb.vertex(c, nc, col, m); mb.vertex(d, nd, col, m);
            }
        }
    }

    // End caps (nose and tail) as fans around the section centroid.
    for (const int i : {0, kStations}) {
        const Section& s = sec[static_cast<std::size_t>(i)];
        std::vector<V3> ring;
        for (int j = 0; j < kProfile; ++j) ring.push_back(s.pts[static_cast<std::size_t>(j)]);
        for (int j = kProfile - 1; j >= 0; --j) {
            V3 v = s.pts[static_cast<std::size_t>(j)];
            v.z = -v.z;
            ring.push_back(v);
        }
        V3 c{};
        for (const V3& v : ring) c += v;
        c = c * (1.0f / static_cast<float>(ring.size()));
        const V3 n{i == 0 ? -1.0f : 1.0f, 0, 0};
        for (std::size_t k = 0; k < ring.size(); ++k) {
            mb.tri(c, ring[k], ring[(k + 1) % ring.size()], n, paint, mat::Paint);
        }
    }

    // Tail: smoked lamp panel with three round lamps per side (outer two brake/tail).
    const float xt = xr - 0.006f;
    mb.quad({xt, 0.70f, 0.66f}, {xt, 0.70f, -0.66f}, {xt, 0.835f, -0.66f}, {xt, 0.835f, 0.66f},
            {0.03f, 0.02f, 0.02f}, mat::Trim);
    for (const float zs : {1.0f, -1.0f}) {
        mb.disc({xt - 0.004f, 0.768f, zs * 0.58f}, {-1, 0, 0}, {0, 1, 0}, 0.055f, 18,
                {1.0f, 0.06f, 0.04f}, mat::Taillight);
        mb.disc({xt - 0.004f, 0.768f, zs * 0.43f}, {-1, 0, 0}, {0, 1, 0}, 0.050f, 18,
                {1.0f, 0.06f, 0.04f}, mat::Taillight);
        mb.disc({xt - 0.004f, 0.768f, zs * 0.29f}, {-1, 0, 0}, {0, 1, 0}, 0.045f, 18,
                {0.9f, 0.45f, 0.05f}, mat::Emissive);
    }
    // Japanese plate on the rear bumper.
    mb.quad({xr - 0.012f, 0.40f, 0.165f}, {xr - 0.012f, 0.40f, -0.165f},
            {xr - 0.012f, 0.565f, -0.165f}, {xr - 0.012f, 0.565f, 0.165f}, {0.85f, 0.86f, 0.82f},
            mat::Matte);
    // Seen from behind (looking +X) the viewer's right is +Z.
    mb.text("FD3S", {xr - 0.016f, 0.43f, -0.115f}, {0, 0, 1}, {0, 1, 0}, 0.0095f,
            {0.05f, 0.25f, 0.10f}, mat::Matte);

    // Nose: amber turn signals and a dark grille slot; closed pop-up lamp outlines.
    for (const float zs : {1.0f, -1.0f}) {
        mb.box({2.04f, 0.40f, zs * 0.60f}, {0.05f, 0.025f, 0.10f}, {0.9f, 0.45f, 0.05f},
               mat::Emissive);
        mb.box({1.60f, 0.735f, zs * 0.58f}, {0.20f, 0.004f, 0.11f}, {0.05f, 0.02f, 0.02f},
               mat::Trim);
    }

    // FD hoop spoiler.
    for (const float zs : {1.0f, -1.0f}) {
        mb.box({-1.98f, 1.00f, zs * 0.60f}, {0.07f, 0.08f, 0.02f}, paint, mat::Paint);
    }
    mb.box({-2.00f, 1.085f, 0.0f}, {0.12f, 0.016f, 0.66f}, paint, mat::Paint);

    // Door mirrors.
    for (const float zs : {1.0f, -1.0f}) {
        mb.box({0.22f, 0.93f, zs * 0.93f}, {0.06f, 0.045f, 0.06f}, paint, mat::Paint);
        mb.box({0.27f, 0.90f, zs * 0.89f}, {0.015f, 0.015f, 0.04f}, {0.05f, 0.05f, 0.05f}, mat::Trim);
    }
    return mb.verts;
}

// --------------------------------------------------------------------------------------------
// Wheels and decals
// --------------------------------------------------------------------------------------------

std::vector<Vertex> build_wheel(float radius, float width, bool outer_positive_z) {
    MeshBuilder mb;
    const float s = outer_positive_z ? 1.0f : -1.0f;
    const V3 axis{0, 0, s};  // points to the outer face
    const V3 u{1, 0, 0};
    const Color rubber{0.04f, 0.04f, 0.045f};
    const Color rim{0.72f, 0.73f, 0.75f};
    const Color dark{0.02f, 0.02f, 0.02f};
    const float hw = 0.5f * width;
    const float rim_r = 0.215f;
    const int segs = 36;

    mb.tube({0, 0, 0}, axis, u, radius, hw, segs, rubber, mat::Rubber);  // tread
    mb.annulus(axis * hw, axis, u, rim_r, radius, segs, rubber, mat::Rubber);        // outer wall
    mb.annulus(axis * -hw, -axis, u, 0.0f, radius, segs, dark, mat::Trim);          // inner face
    // Rim: lip, recessed barrel, five spokes and a hub.
    mb.annulus(axis * (hw + 0.002f), axis, u, rim_r - 0.035f, rim_r, segs, rim, mat::Metal);
    mb.tube(axis * (hw - 0.02f), axis, u, rim_r - 0.035f, 0.02f, segs, rim, mat::Metal);
    mb.disc(axis * (hw - 0.06f), axis, u, rim_r - 0.035f, segs, dark, mat::Trim);
    const V3 v = cross(axis, u);
    for (int k = 0; k < 5; ++k) {
        const float a = 2.0f * kPiF * static_cast<float>(k) / 5.0f;
        const V3 dir = u * std::cos(a) + v * std::sin(a);
        const V3 side = cross(axis, dir) * 0.024f;
        const V3 r0 = dir * 0.045f + axis * (hw - 0.012f);
        const V3 r1 = dir * (rim_r - 0.03f) + axis * (hw - 0.03f);
        mb.quad(r0 - side, r1 - side * 1.4f, r1 + side * 1.4f, r0 + side, rim, mat::Metal);
    }
    mb.disc(axis * (hw - 0.008f), axis, u, 0.05f, 16, {0.35f, 0.35f, 0.37f}, mat::Metal);
    return mb.verts;
}

std::vector<Vertex> build_shadow_quad(float hl, float hw) {
    MeshBuilder mb;
    const float y = 0.016f;
    // uv in [-1, 1] packed into the colour's rg; the shader shapes a soft rounded rectangle.
    mb.vertex({-hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({-hl, y, hw}, {0, 1, 0}, {-1, 1, 0}, mat::Shadow);
    mb.vertex({hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({-hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({hl, y, -hw}, {0, 1, 0}, {1, -1, 0}, mat::Shadow);
    return mb.verts;
}

}  // namespace gfx
