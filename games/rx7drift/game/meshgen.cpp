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

void add_tube_segment(MeshBuilder& mb, V3 a, V3 b, float r0, float r1, int segs, Color col,
                      float m) {
    const V3 axis = normalize(b - a);
    const V3 ref = std::abs(axis.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0};
    const V3 u = normalize(cross(axis, ref));
    const V3 v = cross(axis, u);
    for (int i = 0; i < segs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(segs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(segs);
        const V3 d0 = u * std::cos(a0) + v * std::sin(a0);
        const V3 d1 = u * std::cos(a1) + v * std::sin(a1);
        const V3 p00 = a + d0 * r0;
        const V3 p10 = a + d1 * r0;
        const V3 p11 = b + d1 * r1;
        const V3 p01 = b + d0 * r1;
        mb.vertex(p00, d0, col, m);
        mb.vertex(p10, d1, col, m);
        mb.vertex(p11, d1, col, m);
        mb.vertex(p00, d0, col, m);
        mb.vertex(p11, d1, col, m);
        mb.vertex(p01, d0, col, m);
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
    const Color concrete{0.145f, 0.152f, 0.162f};
    const Color ceiling{0.19f, 0.20f, 0.215f};
    const Color wall{0.31f, 0.32f, 0.33f};
    const Color band{0.065f, 0.160f, 0.182f};
    const Color yellow{0.84f, 0.58f, 0.045f};
    const Color white{0.84f, 0.85f, 0.82f};

    // Floor (slightly oversized so wall bases never show a seam) and ceiling.
    // Expansion joints are shaded analytically via fwidth() in scene_fs.
    mb.quad({x0 - 1, 0, zS + 1}, {x1 + 1, 0, zS + 1}, {x1 + 1, 0, zN - 1}, {x0 - 1, 0, zN - 1},
            concrete, mat::Concrete);
    mb.quad({x0 - 1, H, zN - 1}, {x1 + 1, H, zN - 1}, {x1 + 1, H, zS + 1}, {x0 - 1, H, zS + 1},
            ceiling, mat::Matte);

    // Perimeter walls (inward-facing), lower teal dado, yellow stripe, base curb, high-contrast bay numbers.
    struct WallDef { V3 a, b, n; };
    const WallDef walls[4] = {
        {{x0, 0, zS}, {x0, 0, zN}, {1, 0, 0}},    // west
        {{x1, 0, zN}, {x1, 0, zS}, {-1, 0, 0}},   // east
        {{x0, 0, zN}, {x1, 0, zN}, {0, 0, 1}},    // north (plan y = max)
        {{x1, 0, zS}, {x0, 0, zS}, {0, 0, -1}},   // south (plan y = min)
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
        // Subtle 10 cm concrete wall kick-curb (4 cm inward, well inside car bumper clearance).
        const V3 o3 = w.n * 0.04f;
        mb.quad(w.a + o3, w.b + o3, w.b + o3 + up * 0.11f, w.a + o3 + up * 0.11f, curb_col,
                mat::Matte);
        mb.quad(w.a + up * 0.11f, w.b + up * 0.11f, w.b + o3 + up * 0.11f, w.a + o3 + up * 0.11f,
                curb_col, mat::Matte);
    }
    // High-contrast dark horizontal sign band behind wall bay numbers on north & south walls.
    mb.quad({x0 + 2.0f, 1.48f, zN + 0.024f}, {x1 - 2.0f, 1.48f, zN + 0.024f},
            {x1 - 2.0f, 2.12f, zN + 0.024f}, {x0 + 2.0f, 2.12f, zN + 0.024f}, dark_plate,
            mat::Matte);
    mb.quad({x1 - 2.0f, 1.48f, zS - 0.024f}, {x0 + 2.0f, 1.48f, zS - 0.024f},
            {x0 + 2.0f, 2.12f, zS - 0.024f}, {x1 - 2.0f, 2.12f, zS - 0.024f}, dark_plate,
            mat::Matte);
    {
        char buf[16];
        for (int i = 0; i < 28; ++i) {
            const float x = -35.0f + 2.5f * static_cast<float>(i) + 1.25f;
            std::snprintf(buf, sizeof buf, "%02d", i + 1);
            const float wtext = static_cast<float>(font::text_width(buf)) * 0.072f;
            mb.text(buf, {x - 0.5f * wtext, 1.56f, zN + 0.032f}, {1, 0, 0}, {0, 1, 0}, 0.072f,
                    white, mat::Matte);
            std::snprintf(buf, sizeof buf, "%02d", 56 - i);
            mb.text(buf, {x + 0.5f * wtext, 1.56f, zS - 0.032f}, {-1, 0, 0}, {0, 1, 0}, 0.072f,
                    white, mat::Matte);
            // OBB-safe flush painted wheel-stop bars (1.1 m from north/south walls).
            const Color stop_col{0.72f, 0.52f, 0.06f};
            mb.quad({x - 0.85f, 0.008f, zN + 1.15f}, {x + 0.85f, 0.008f, zN + 1.15f},
                    {x + 0.85f, 0.008f, zN + 1.00f}, {x - 0.85f, 0.008f, zN + 1.00f}, stop_col,
                    mat::FloorPaint);
            mb.quad({x - 0.85f, 0.008f, zS - 1.00f}, {x + 0.85f, 0.008f, zS - 1.00f},
                    {x + 0.85f, 0.008f, zS - 1.15f}, {x - 0.85f, 0.008f, zS - 1.15f}, stop_col,
                    mat::FloorPaint);
        }
    }
    // Flush galvanized drainage trench grates (JIS A 5372) across turnaround thresholds.
    for (const float gx : {-34.6f, 34.6f}) {
        mb.quad({gx - 0.16f, 0.004f, 20.6f}, {gx + 0.16f, 0.004f, 20.6f},
                {gx + 0.16f, 0.004f, -20.6f}, {gx - 0.16f, 0.004f, -20.6f}, {0.46f, 0.49f, 0.52f},
                mat::TrenchGrate);
    }
    // JIS Z 8210 green/white illuminated EXIT sign (避難口誘導灯: running man + 出口 EXIT).
    {
        const float px = 0.044f;
        const char* label = "\x03 \x01\x02 EXIT";
        const float wtext = static_cast<float>(font::text_width(label)) * px;
        const float zc = 0.0f;
        const float half_z = 0.5f * wtext + 0.16f;
        // Dark metallic frame housing + rich emerald green illuminated panel + bright white glyphs.
        mb.box({x0 + 0.055f, 2.28f, zc}, {0.045f, 0.255f, half_z + 0.035f},
               {0.05f, 0.055f, 0.06f}, mat::Trim);
        mb.box({x0 + 0.088f, 2.28f, zc}, {0.018f, 0.220f, half_z}, {0.015f, 0.34f, 0.11f},
               mat::Emissive);
        mb.text(label, {x0 + 0.112f, 2.28f - 3.5f * px, zc + 0.5f * wtext}, {0, 0, -1}, {0, 1, 0},
                px, {0.96f, 1.0f, 0.96f}, mat::Emissive);
    }
    // High-contrast level zone signplate on the east wall (spaced cleanly inside backing plate).
    {
        mb.box({x1 - 0.04f, 2.02f, 0.0f}, {0.025f, 0.52f, 2.35f}, dark_plate, mat::Trim);
        mb.box({x1 - 0.068f, 2.495f, 0.0f}, {0.008f, 0.035f, 2.30f}, yellow, mat::Matte);
        const float w_b2 = static_cast<float>(font::text_width("B2F")) * 0.085f;
        mb.text("B2F", {x1 - 0.072f, 1.81f, -0.5f * w_b2}, {0, 0, 1}, {0, 1, 0}, 0.085f, yellow,
                mat::Matte);
        const float w_sub = static_cast<float>(font::text_width("TOKYO PARKING")) * 0.032f;
        mb.text("TOKYO PARKING", {x1 - 0.072f, 1.545f, -0.5f * w_sub}, {0, 0, 1}, {0, 1, 0}, 0.032f,
                white, mat::Matte);
    }

    // Ceiling beams: longitudinal over the pillar rows (soffit 2.75 m), shallower cross beams (2.81 m).
    const Color beam{0.24f, 0.25f, 0.265f};
    for (const float py : {-13.5f, 0.0f, 13.5f}) {
        mb.box({0.5f * (x0 + x1), 2.97f, -py}, {0.5f * (x1 - x0), 0.22f, 0.25f}, beam, mat::Matte);
    }
    for (int i = -5; i <= 5; ++i) {
        const float x = 6.0f * static_cast<float>(i);
        mb.box({x, 3.0f, 0.5f * (zN + zS)}, {0.22f, 0.19f, 0.5f * (zS - zN)}, beam, mat::Matte);
    }
    // Overhead MEP: strictly y >= 2.62 m (clear above 2.60 m camera clamp) and routed cleanly below
    // concrete beam soffits (2.75 m longitudinal / 2.81 m cross) so pipes & ducts never pierce beams.
    // 1. JIS Z 9102 red fire-suppression mains with white ID collar bands + cross sprinkler branches.
    const Color fire_red{0.58f, 0.075f, 0.055f};
    const Color galv{0.46f, 0.49f, 0.52f};
    const Color dark_steel{0.18f, 0.19f, 0.21f};
    for (const float z : {zN + 0.55f, zS - 0.55f}) {
        mb.tube({0.5f * (x0 + x1), 2.695f, z}, {1, 0, 0}, {0, 1, 0}, 0.050f, 0.5f * (x1 - x0), 10,
                fire_red, mat::Metal);
        for (float bx = -33.0f; bx <= 33.0f; bx += 6.0f) {
            mb.tube({bx, 2.695f, z}, {1, 0, 0}, {0, 1, 0}, 0.055f, 0.14f, 10, white, mat::Matte);
        }
        mb.tube({0.5f * (x0 + x1), 2.740f, z + (z < 0 ? 0.26f : -0.26f)}, {1, 0, 0}, {0, 1, 0},
                0.055f, 0.5f * (x1 - x0), 10, galv, mat::Metal);
    }
    // Cross-sprinkler branches at x in {-27, -9, +9, +27}: 3 m clear of cross-beams (6k),
    // >= 1 m clear of light fixtures (-36+8k), and 6 m clear of hanging aisle exit signs (+/-15).
    for (const float sx : {-27.0f, -9.0f, 9.0f, 27.0f}) {
        mb.tube({sx, 2.710f, 0.0f}, {0, 0, 1}, {1, 0, 0}, 0.025f, 24.5f, 8, fire_red, mat::Metal);
        for (const float sz : {-18.0f, -9.25f, 9.25f, 18.0f}) {
            mb.box({sx, 2.670f, sz}, {0.014f, 0.025f, 0.014f}, galv, mat::Metal);
            mb.disc({sx, 2.644f, sz}, {0, -1, 0}, {1, 0, 0}, 0.032f, 8, {0.68f, 0.58f, 0.30f},
                    mat::Metal);
        }
    }
    // 2. Galvanized rectangular HVAC exhaust ducts (駐車場法施行令 Art. 12) hung below 2.81 m cross-beams,
    // with flange collars and ceiling hanger rods placed midway between cross-beams (x = 6k + 3).
    for (const float dz : {-16.6f, 16.6f}) {
        mb.box({0.0f, 2.715f, dz}, {39.5f, 0.075f, 0.24f}, galv, mat::Metal);
        for (float fx = -33.0f; fx <= 33.0f; fx += 6.0f) {
            mb.box({fx, 2.715f, dz}, {0.024f, 0.088f, 0.262f}, dark_steel, mat::Metal);
            mb.box({fx, 2.995f, dz - 0.25f}, {0.014f, 0.195f, 0.010f}, dark_steel, mat::Metal);
            mb.box({fx, 2.995f, dz + 0.25f}, {0.014f, 0.195f, 0.010f}, dark_steel, mat::Metal);
        }
        for (float lx = -30.0f; lx <= 30.0f; lx += 12.0f) {
            const float face_z = dz < 0.0f ? dz + 0.245f : dz - 0.245f;
            mb.box({lx, 2.715f, face_z}, {0.40f, 0.048f, 0.010f}, {0.03f, 0.035f, 0.04f},
                   mat::Trim);
        }
    }
    // 3. Overhead galvanized cable trays routed below 2.81 m cross-beams parallel to pillar rows.
    for (const float cz : {-12.75f, 12.75f}) {
        mb.box({0.0f, 2.730f, cz}, {39.0f, 0.018f, 0.16f}, dark_steel, mat::Metal);
        mb.box({0.0f, 2.760f, cz}, {39.0f, 0.016f, 0.11f}, {0.04f, 0.045f, 0.05f}, mat::Trim);
    }

    // Pillars: concrete plinth, rubber corner guards, antialiased hazard base, high-contrast B2,
    // blue zone band, JIS extinguisher cabinet, and high-mounted convex corner safety mirrors.
    const Color pillar_concrete{0.30f, 0.31f, 0.32f};
    const Color blue{0.055f, 0.16f, 0.42f};
    const Color rubber_guard{0.025f, 0.027f, 0.030f};
    int pillar_index = 0;
    for (const drift::Obstacle& o : g.obstacles) {
        const V3 c = from_plan(o.box.center.x, o.box.center.y, 0.0f);
        const float hx = static_cast<float>(o.box.half.x);
        const float hz = static_cast<float>(o.box.half.y);
        const float yaw = static_cast<float>(o.box.angle);
        const M4 xf = translate(c) * rotate_y(yaw);
        if (o.kind == drift::ObstacleKind::Pillar) {
            mb.box({0, 0.04f, 0}, {hx + 0.015f, 0.04f, hz + 0.015f}, curb_col, mat::Matte, xf);
            mb.box({0, 0.5f, 0}, {hx, 0.5f, hz}, {0.9f, 0.7f, 0.1f}, mat::Hazard, xf);
            // Vertical L-profile rubber corner bumper guards on lower 1.0 m of each column.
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
            // High-contrast dark charcoal band behind yellow B2 level lettering + blue zone band,
            // leaving a clean vertical gap [1.62, 1.87] for the JIS FIRE extinguisher sign.
            mb.box({0, 1.38f, 0}, {hx + 0.010f, 0.24f, hz + 0.010f}, dark_plate, mat::Matte, xf);
            mb.box({0, 2.14f, 0}, {hx + 0.012f, 0.27f, hz + 0.012f}, blue, mat::Matte, xf);
            char label[8];
            std::snprintf(label, sizeof label, "%c%d", 'A' + (pillar_index % 6),
                          pillar_index / 6 + 1);
            const float px = 0.05f;
            const float tw = static_cast<float>(font::text_width(label)) * px;
            // Four faces: outward normal n, text right vector r.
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
            if (pillar_index % 3 == 0) {
                // Fire extinguisher cabinet + inspection window + JIS red extinguisher badge.
                mb.box({hx + 0.075f, 0.72f, 0}, {0.065f, 0.26f, 0.15f}, fire_red, mat::Matte, xf);
                mb.box({hx + 0.142f, 0.78f, 0}, {0.005f, 0.11f, 0.095f}, dark_plate, mat::GlossTrim,
                       xf);
                mb.box({hx + 0.144f, 0.62f, 0.09f}, {0.008f, 0.04f, 0.012f}, galv, mat::Metal, xf);
                mb.box({hx + 0.020f, 1.745f, 0}, {0.012f, 0.070f, 0.155f}, fire_red, mat::Matte, xf);
                const float fpx = 0.011f;
                const float fw = static_cast<float>(font::text_width("FIRE")) * fpx;
                mb.text("FIRE", xf.transform_point({hx + 0.036f, 1.745f - 3.5f * fpx, 0.5f * fw}),
                        xf.transform_dir({0, 0, -1}), {0, 1, 0}, fpx, white, mat::Matte);
            }
            // High-mounted convex traffic mirrors (カーブミラー) on inner corner & island-end pillars.
            const bool corner_pillar =
                (std::abs(std::abs(c.x) - 30.0f) < 0.5f && std::abs(std::abs(c.z) - 13.5f) < 0.5f) ||
                (std::abs(std::abs(c.x) - 24.0f) < 0.5f && std::abs(c.z) < 0.5f);
            if (corner_pillar) {
                const float mx = c.x > 0.0f ? -1.0f : 1.0f;
                const float mz = c.z > 0.0f ? -1.0f : (c.z < 0.0f ? 1.0f : 1.0f);
                const V3 mdir = normalize({mx, -0.18f, mz});
                const V3 mpos = c + V3{mx * (hx + 0.24f), 2.34f, mz * (hz + 0.24f)};
                // Steel mounting arm from pillar corner to convex mirror housing.
                add_tube_segment(mb, c + V3{mx * hx, 2.38f, mz * hz}, mpos - mdir * 0.06f, 0.018f,
                                 0.018f, 8, dark_steel, mat::Metal);
                // High-visibility orange visor rim + convex silvered mirror dome.
                const V3 mu = normalize(cross(mdir, V3{0, 1, 0}));
                const V3 mv = cross(mdir, mu);
                mb.tube(mpos - mdir * 0.02f, mdir, mu, 0.215f, 0.032f, 18,
                        {0.85f, 0.28f, 0.02f}, mat::Matte);
                mb.disc(mpos - mdir * 0.045f, -mdir, mu, 0.215f, 18, {0.85f, 0.28f, 0.02f},
                        mat::Matte);
                // Smooth convex spherical mirror cap (2 concentric rings + apex).
                const Color mirror_silver{0.86f, 0.89f, 0.92f};
                constexpr int kMSeg = 20;
                const float mr = 0.195f;
                const float mh = 0.055f;
                for (int s = 0; s < kMSeg; ++s) {
                    const float a0 = 2.0f * kPiF * static_cast<float>(s) / static_cast<float>(kMSeg);
                    const float a1 =
                        2.0f * kPiF * static_cast<float>(s + 1) / static_cast<float>(kMSeg);
                    const V3 d0 = mu * std::cos(a0) + mv * std::sin(a0);
                    const V3 d1 = mu * std::cos(a1) + mv * std::sin(a1);
                    const V3 p0 = mpos + d0 * mr;
                    const V3 p1 = mpos + d1 * mr;
                    const V3 q0 = mpos + d0 * (mr * 0.5f) + mdir * (mh * 0.72f);
                    const V3 q1 = mpos + d1 * (mr * 0.5f) + mdir * (mh * 0.72f);
                    const V3 apex = mpos + mdir * mh;
                    const V3 n_p0 = normalize(mdir * 0.75f + d0 * 0.65f);
                    const V3 n_p1 = normalize(mdir * 0.75f + d1 * 0.65f);
                    const V3 n_q0 = normalize(mdir * 0.92f + d0 * 0.38f);
                    const V3 n_q1 = normalize(mdir * 0.92f + d1 * 0.38f);
                    mb.vertex(p0, n_p0, mirror_silver, mat::Metal);
                    mb.vertex(p1, n_p1, mirror_silver, mat::Metal);
                    mb.vertex(q1, n_q1, mirror_silver, mat::Metal);
                    mb.vertex(p0, n_p0, mirror_silver, mat::Metal);
                    mb.vertex(q1, n_q1, mirror_silver, mat::Metal);
                    mb.vertex(q0, n_q0, mirror_silver, mat::Metal);
                    mb.vertex(q0, n_q0, mirror_silver, mat::Metal);
                    mb.vertex(q1, n_q1, mirror_silver, mat::Metal);
                    mb.vertex(apex, mdir, mirror_silver, mat::Metal);
                }
            }
            ++pillar_index;
        } else {
            // Jersey barrier: 4 alternating red/white sections with recessed concrete plinth.
            const std::array<std::array<float, 2>, 5> prof{{
                {0.30f, 0.0f}, {0.28f, 0.09f}, {0.14f, 0.30f}, {0.10f, 0.80f}, {0.0f, 0.82f}}};
            const int sections = 4;
            for (int s = 0; s < sections; ++s) {
                const float xa = -hx + 2.0f * hx * static_cast<float>(s) / sections;
                const float xb = -hx + 2.0f * hx * static_cast<float>(s + 1) / sections;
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
            for (const float xe : {-hx, hx}) {  // end caps
                for (std::size_t k = 0; k + 1 < prof.size(); ++k) {
                    const V3 a{xe, prof[k][1], -prof[k][0]};
                    const V3 b{xe, prof[k][1], prof[k][0]};
                    const V3 cc{xe, prof[k + 1][1], prof[k + 1][0]};
                    const V3 d{xe, prof[k + 1][1], -prof[k + 1][0]};
                    mb.quad(xf.transform_point(a), xf.transform_point(b), xf.transform_point(cc),
                            xf.transform_point(d), {0.35f, 0.36f, 0.37f}, mat::Matte);
                }
            }
        }
    }

    // Hanging JIS Z 8210 white-ground directional aisle exit signs (通路誘導灯) at x = +/-15 m,
    // centred between cross-beams (x = 6k) and 3 m clear of ceiling fluorescent troffers.
    for (const float sx : {-15.0f, 15.0f}) {
        for (const float sz : {-9.25f, 9.25f}) {
            const float px = 0.024f;
            const char* txt = "\x03 \x01\x02 EXIT";
            const float tw = static_cast<float>(font::text_width(txt)) * px;
            const float hz_s = 0.5f * tw + 0.09f;
            mb.box({sx, 2.74f, sz}, {0.032f, 0.135f, hz_s + 0.02f}, dark_steel, mat::Trim);
            // Soft backlit white acrylic panel so emerald-green JIS glyphs stay crisp at distance.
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

    // Flared industrial double-tube FL40S fluorescent troffers (below beam level, zero intersect).
    const Color enamel_white{0.58f, 0.60f, 0.62f};
    const Color tube_cool{0.94f, 0.99f, 1.00f};
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const V3 c = from_plan(g.lights[i].x, g.lights[i].y, 0.0f);
        // Upper ballast spine + flared angled sheet-metal reflector wings.
        mb.box({c.x, 2.81f, c.z}, {0.63f, 0.022f, 0.075f}, dark_steel, mat::Metal);
        for (const float zs : {-1.0f, 1.0f}) {
            mb.quad({c.x - 0.63f, 2.79f, c.z + zs * 0.065f},
                    {c.x + 0.63f, 2.79f, c.z + zs * 0.065f},
                    {c.x + 0.63f, 2.735f, c.z + zs * 0.135f},
                    {c.x - 0.63f, 2.735f, c.z + zs * 0.135f}, enamel_white, mat::Matte);
        }
        // End G13 tombstone socket caps.
        for (const float xs : {-0.615f, 0.615f}) {
            mb.box({c.x + xs, 2.76f, c.z}, {0.020f, 0.042f, 0.115f}, dark_steel, mat::Trim);
        }
        // Twin cylindrical 1.2 m fluorescent tubes (fixture 13 uses flickering ballast material).
        const float m = (i == 13) ? mat::Flicker : mat::Emissive;
        mb.tube({c.x, 2.730f, c.z - 0.048f}, {1, 0, 0}, {0, 1, 0}, 0.017f, 0.595f, 8, tube_cool, m);
        mb.tube({c.x, 2.730f, c.z + 0.048f}, {1, 0, 0}, {0, 1, 0}, 0.017f, 0.595f, 8, tube_cool, m);
        for (const float dx : {-0.50f, 0.50f}) {
            mb.box({c.x + dx, 3.01f, c.z}, {0.008f, 0.18f, 0.008f}, galv, mat::Metal);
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
// Car body: sculpted FD3S RX-7 (Series 8 nose, double-bubble roof, Kouki tail, RHD interior)
// --------------------------------------------------------------------------------------------

namespace {

constexpr int kBodyProf = 14;

struct BodySection {
    std::array<V3, kBodyProf> pts;  ///< right half (z >= 0), underbody to deck/cockpit centre
    float hw;
    float yh;
    float yb;
    float gw;
};

float body_hw(float x, float af, float ar) {
    static const std::array<float, 15> kx{-2.1425f, -2.06f, -1.85f, -1.60f, -1.2125f, -0.85f,
                                          -0.30f,   0.10f,  0.45f,  0.82f,  1.2125f,  1.58f,
                                          1.88f,    2.04f,  2.1425f};
    // Coke-bottle waist tuck around doors (-0.30..+0.45) with muscular flares over both axles.
    static const std::array<float, 15> khw{0.68f, 0.80f, 0.855f, 0.872f, 0.880f, 0.862f,
                                           0.848f, 0.852f, 0.858f, 0.868f, 0.878f, 0.852f,
                                           0.805f, 0.725f, 0.56f};
    float hw = curve(kx, khw, x);
    // Subtle organic fender lip flare centered on each axle.
    for (const float ax : {af, ar}) {
        const float dx = (x - ax) / 0.44f;
        hw += 0.014f * std::exp(-dx * dx * 2.2f);
    }
    return std::min(hw, 0.880f);
}

float body_yh(float x) {
    static const std::array<float, 15> kx{-2.1425f, -2.06f, -1.85f, -1.60f, -1.2125f, -0.85f,
                                          -0.30f,   0.10f,  0.45f,  0.82f,  1.2125f,  1.58f,
                                          1.88f,    2.04f,  2.1425f};
    static const std::array<float, 15> kyh{0.835f, 0.905f, 0.935f, 0.930f, 0.910f, 0.880f,
                                           0.852f, 0.832f, 0.818f, 0.795f, 0.792f, 0.722f,
                                           0.610f, 0.520f, 0.445f};
    return curve(kx, kyh, x);
}

float body_yb(float x) {
    static const std::array<float, 15> kx{-2.1425f, -2.06f, -1.85f, -1.60f, -1.2125f, -0.85f,
                                          -0.30f,   0.10f,  0.45f,  0.82f,  1.2125f,  1.58f,
                                          1.88f,    2.04f,  2.1425f};
    static const std::array<float, 15> kyb{0.31f, 0.23f, 0.165f, 0.145f, 0.145f, 0.140f,
                                           0.138f, 0.138f, 0.138f, 0.140f, 0.145f, 0.150f,
                                           0.165f, 0.195f, 0.245f};
    return curve(kx, kyb, x);
}

float greenhouse_gw(float x, float hw) {
    static const std::array<float, 6> rx{-1.66f, -1.45f, -0.95f, -0.35f, 0.28f, 0.42f};
    static const std::array<float, 6> rgw{0.65f, 0.67f, 0.66f, 0.67f, 0.69f, 0.70f};
    return std::min(curve(rx, rgw, x), hw * 0.84f);
}

/// Roof contour with the FD3S double-bubble ("Aero-Wave") center valley.
/// u in [0, 1] runs from roof rail (z = rw) to centerline (z = 0).
float roof_bubble_y(float base_y, float u, float bubble_strength) {
    // Dome peaks around u ~ 0.52 (|z| ~ 0.25 m) and dips ~16 mm at centerline u = 1.0.
    const float crown = 0.048f * std::sin(u * kPiF * 0.62f);
    const float valley = -0.016f * smooth01(0.55f, 1.0f, u) * bubble_strength;
    return base_y + crown + valley;
}

BodySection car_body_section(float x, float af, float ar) {
    const float hw = body_hw(x, af, ar);
    const float yh = body_yh(x);
    const float yb = body_yb(x);
    const float gw = greenhouse_gw(x, hw);

    // Smooth wheel arch cutouts around each axle (r = 0.375 m) with softened edge blend.
    float arch = yb;
    for (const float ax : {af, ar}) {
        const float dx = std::abs(x - ax);
        constexpr float r = 0.375f;
        if (dx < r) {
            const float semi = 0.315f + std::sqrt(r * r - dx * dx);
            const float blend = smooth01(r, r - 0.055f, dx);
            arch = std::max(arch, mixf(yb, semi, blend));
        }
    }
    arch = std::min(arch, yh - 0.095f);
    // Deepen the front inner wheel-well liner (z = 0.41 m) so the 235 mm front tire clears
    // cleanly across the full +/-0.64 rad drift steering lock (min tire inner z ~ 0.445 m).
    const float front_well = 1.0f - smooth01(0.36f, 0.48f, std::abs(x - af));
    const float inner = mixf(0.54f, 0.41f, front_well);
    const float span = std::max(yh - arch, 0.08f);

    // Hood center dips smoothly between the FD's raised front fender arches.
    const float hood_dip =
        -0.055f * smooth01(0.45f, 0.85f, x) * (1.0f - smooth01(1.82f, 2.08f, x));
    const float deck_crown = yh + 0.025f + hood_dip;

    // Cockpit tub opening between rear hatch base (-1.62) and cowl (+0.34).
    const float open = smooth01(-1.62f, -1.50f, x) * (1.0f - smooth01(0.24f, 0.36f, x));

    BodySection s{};
    s.hw = hw;
    s.yh = yh;
    s.yb = yb;
    s.gw = gw;
    s.pts[0] = {x, yb, 0.0f};
    s.pts[1] = {x, yb, inner};
    s.pts[2] = {x, arch, inner};
    s.pts[3] = {x, arch, hw * 0.975f};
    s.pts[4] = {x, arch + span * 0.14f, hw * 0.996f};
    s.pts[5] = {x, arch + span * 0.38f, hw};
    s.pts[6] = {x, arch + span * 0.66f, hw * 0.990f};
    s.pts[7] = {x, arch + span * 0.88f, hw * 0.945f};
    s.pts[8] = {x, yh, hw * 0.85f};

    const std::array<V3, 5> closed_top{{
        {x, mixf(yh, deck_crown, 0.35f), hw * 0.72f},
        {x, mixf(yh, deck_crown, 0.68f), hw * 0.54f},
        {x, mixf(yh, deck_crown, 0.88f), hw * 0.36f},
        {x, deck_crown, hw * 0.18f},
        {x, deck_crown, 0.0f},
    }};
    const std::array<V3, 5> open_tub{{
        {x, yh + 0.008f, gw},
        {x, yh - 0.04f, gw - 0.04f},
        {x, 0.56f, gw - 0.08f},
        {x, 0.52f, gw * 0.45f},
        {x, 0.52f, 0.0f},
    }};
    for (std::size_t k = 0; k < 5; ++k) {
        s.pts[9 + k] = lerp(closed_top[k], open_tub[k], open);
    }
    return s;
}

void add_tapered_bar(MeshBuilder& mb, V3 a, V3 b, V3 w_dir, float wa, float wb, V3 h_dir,
                     float ha, float hb, Color col, float m) {
    const V3 a0 = a - w_dir * wa - h_dir * ha;
    const V3 a1 = a + w_dir * wa - h_dir * ha;
    const V3 a2 = a + w_dir * wa + h_dir * ha;
    const V3 a3 = a - w_dir * wa + h_dir * ha;
    const V3 b0 = b - w_dir * wb - h_dir * hb;
    const V3 b1 = b + w_dir * wb - h_dir * hb;
    const V3 b2 = b + w_dir * wb + h_dir * hb;
    const V3 b3 = b - w_dir * wb + h_dir * hb;
    mb.quad(a0, a1, b1, b0, col, m);
    mb.quad(a1, a2, b2, b1, col, m);
    mb.quad(a2, a3, b3, b2, col, m);
    mb.quad(a3, a0, b0, b3, col, m);
    mb.quad(a3, a2, a1, a0, col, m);
    mb.quad(b0, b1, b2, b3, col, m);
}

}  // namespace

std::vector<Vertex> build_car_body(const drift::VehicleParams& p) {
    MeshBuilder mb;
    const float af = static_cast<float>(p.cg_to_front);
    const float ar = static_cast<float>(-p.cg_to_rear());
    const Color paint{1.0f, 1.0f, 1.0f};  // modulated by FrameUniforms::paint_color in scene_fs
    const Color trim{0.025f, 0.026f, 0.030f};
    const Color interior{0.030f, 0.032f, 0.038f};
    const Color seat_red{0.26f, 0.022f, 0.020f};  // Spirit R crimson bucket accent
    const Color alloy{0.70f, 0.72f, 0.75f};
    const Color dark_acrylic{0.014f, 0.012f, 0.014f};
    const float xr = -2.1425f, xf = 2.1425f;
    constexpr int kStations = 160;

    std::vector<BodySection> sec(kStations + 1);
    for (int i = 0; i <= kStations; ++i) {
        const float x = xr + (xf - xr) * static_cast<float>(i) / static_cast<float>(kStations);
        sec[static_cast<std::size_t>(i)] = car_body_section(x, af, ar);
    }
    const float h = (xf - xr) / static_cast<float>(kStations);

    // Smooth normals for the exterior painted skin (j >= 3) without blending across the sharp
    // 90-degree inward turn into the wheel-well liner (j <= 2), preventing arch-lip creases.
    auto skin_normal = [&](int i, int j) {
        const auto ui = static_cast<std::size_t>(std::clamp(i, 0, kStations));
        const auto ip = static_cast<std::size_t>(std::min(i + 1, kStations));
        const auto im = static_cast<std::size_t>(std::max(i - 1, 0));
        const int j_lo = (j >= 3) ? 3 : 0;
        const auto jp = static_cast<std::size_t>(std::min(j + 1, kBodyProf - 1));
        const auto jm = static_cast<std::size_t>(std::max(j - 1, j_lo));
        const auto uj = static_cast<std::size_t>(j);
        V3 tx = sec[ip].pts[uj] - sec[im].pts[uj];
        if (length(tx) < 1e-6f) tx = {h, 0, 0};
        V3 tu = sec[ui].pts[jp] - sec[ui].pts[jm];
        if (length(tu) < 1e-6f) tu = {0, 1, 0};
        V3 n = normalize(cross(tx, tu));
        const V3 p0 = sec[ui].pts[uj];
        const V3 out{0.0f, p0.y - 0.50f, p0.z + 0.001f};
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
            V3 n = skin_normal(i, j);
            n.z *= sz;
            return n;
        };
        for (int i = 0; i < kStations; ++i) {
            const float xm = xr + (static_cast<float>(i) + 0.5f) * h;
            const bool in_cockpit = xm > -1.56f && xm < 0.30f;
            for (int j = 0; j < kBodyProf - 1; ++j) {
                const V3 a = P(i, j), b = P(i + 1, j), c = P(i + 1, j + 1), d = P(i, j + 1);
                if (j <= 2) {
                    // Underbody, inner sill, and wheel-well arch liner: skip collapsed arch edges.
                    if (length(cross(b - a, c - a)) > 1e-8f) mb.tri_auto(a, b, c, trim, mat::Trim);
                    if (length(cross(c - a, d - a)) > 1e-8f) mb.tri_auto(a, c, d, trim, mat::Trim);
                    continue;
                }
                if (in_cockpit && j >= 9) {
                    // Recessed dark interior cockpit tub floor/walls.
                    mb.quad(a, b, c, d, interior, mat::Trim);
                    continue;
                }
                // Subtle dark shadow pocket strictly beneath the pop-up headlight pods.
                const bool in_pod_pocket = (xm > 1.48f && xm < 1.73f && j == 9);
                // Crisp subtle door shut lines via vertex shade multiplier.
                Color col = paint;
                float m = mat::Paint;
                if (in_pod_pocket) {
                    col = trim;
                    m = mat::Trim;
                } else if ((std::abs(xm - 0.52f) < 0.009f || std::abs(xm + 0.66f) < 0.009f) &&
                           j >= 4 && j <= 8) {
                    col = {0.62f, 0.62f, 0.62f};
                }
                const V3 na = N(i, j), nb = N(i + 1, j), nc = N(i + 1, j + 1), nd = N(i, j + 1);
                mb.vertex(a, na, col, m);
                mb.vertex(b, nb, col, m);
                mb.vertex(c, nc, col, m);
                mb.vertex(a, na, col, m);
                mb.vertex(c, nc, col, m);
                mb.vertex(d, nd, col, m);
            }
        }
    }

    // ---- Smoothly rounded nose & tail end-caps (within +/-2.1425 m collision OBB) ----------
    for (const int end_i : {0, kStations}) {
        const BodySection& s = sec[static_cast<std::size_t>(end_i)];
        const float dir_x = end_i == 0 ? -1.0f : 1.0f;
        std::vector<V3> ring;
        for (int j = 0; j < kBodyProf; ++j) ring.push_back(s.pts[static_cast<std::size_t>(j)]);
        for (int j = kBodyProf - 1; j >= 0; --j) {
            V3 v = s.pts[static_cast<std::size_t>(j)];
            v.z = -v.z;
            ring.push_back(v);
        }
        V3 c{};
        for (const V3& v : ring) c += v;
        c = c * (1.0f / static_cast<float>(ring.size()));
        const V3 n{dir_x, 0.0f, 0.0f};
        for (std::size_t k = 0; k < ring.size(); ++k) {
            const V3& a = ring[k];
            const V3& b = ring[(k + 1) % ring.size()];
            if (length(b - a) < 1e-5f) continue;
            mb.tri(c, a, b, n, paint, mat::Paint);
        }
    }

    // ---- Double-bubble ("Aero-Wave") roof skin + painted A/C pillars + black B-pillars ----
    {
        constexpr int kRoofX = 16;
        constexpr int kRoofU = 8;
        const float x_back = -0.96f;
        const float x_front = -0.28f;
        auto roof_pt = [&](int ix, int iu, float sz) -> V3 {
            const float tx = static_cast<float>(ix) / static_cast<float>(kRoofX);
            const float x = mixf(x_back, x_front, tx);
            const float arch_x = 0.024f * std::sin(tx * kPiF);
            const float rw = mixf(0.51f, 0.50f, tx) + 0.012f * std::sin(tx * kPiF);
            const float u = static_cast<float>(iu) / static_cast<float>(kRoofU);
            const float z = sz * rw * (1.0f - u);
            const float bubble_env = std::sin(tx * kPiF);
            const float y = roof_bubble_y(1.168f + arch_x, u, bubble_env);
            return {x, y, z};
        };
        for (int side = 0; side < 2; ++side) {
            const float sz = side == 0 ? 1.0f : -1.0f;
            auto roof_nrm = [&](int ix, int iu) {
                const int ixm = std::max(ix - 1, 0), ixp = std::min(ix + 1, kRoofX);
                const int ium = std::max(iu - 1, 0), iup = std::min(iu + 1, kRoofU);
                const V3 tx = roof_pt(ixp, iu, sz) - roof_pt(ixm, iu, sz);
                const V3 tu = roof_pt(ix, iup, sz) - roof_pt(ix, ium, sz);
                V3 n = normalize(cross(tx, tu));
                if (n.y < 0.0f) n = -n;
                return n;
            };
            for (int ix = 0; ix < kRoofX; ++ix) {
                for (int iu = 0; iu < kRoofU; ++iu) {
                    const V3 a = roof_pt(ix, iu, sz);
                    const V3 b = roof_pt(ix + 1, iu, sz);
                    const V3 c = roof_pt(ix + 1, iu + 1, sz);
                    const V3 d = roof_pt(ix, iu + 1, sz);
                    const V3 na = roof_nrm(ix, iu), nb = roof_nrm(ix + 1, iu);
                    const V3 nc = roof_nrm(ix + 1, iu + 1), nd = roof_nrm(ix, iu + 1);
                    mb.vertex(a, na, paint, mat::Paint);
                    mb.vertex(b, nb, paint, mat::Paint);
                    mb.vertex(c, nc, paint, mat::Paint);
                    mb.vertex(a, na, paint, mat::Paint);
                    mb.vertex(c, nc, paint, mat::Paint);
                    mb.vertex(d, nd, paint, mat::Paint);
                }
            }
            // Dark roof headliner backing underneath roof skin so cabin never leaks light.
            mb.quad({x_back, 1.155f, 0.0f}, {x_front, 1.155f, 0.0f},
                    {x_front, 1.155f, sz * 0.49f}, {x_back, 1.155f, sz * 0.50f}, interior,
                    mat::Trim);

            // Painted A-pillar sweeping cleanly from beltline cowl to windshield header.
            add_tapered_bar(mb, {0.34f, body_yh(0.34f) - 0.01f, sz * 0.675f},
                            {x_front, 1.175f, sz * 0.50f}, {0, 0, 1}, 0.028f, 0.024f, {1, 0, 0},
                            0.036f, 0.030f, paint, mat::Paint);
            // Slim black B-pillar divider between door glass and quarter glass.
            add_tapered_bar(mb, {-0.74f, body_yh(-0.74f) - 0.01f, sz * 0.655f},
                            {-0.70f, 1.185f, sz * 0.505f}, {0, 0, 1}, 0.014f, 0.014f, {1, 0, 0},
                            0.022f, 0.022f, trim, mat::Trim);
            // Sweeping FD3S fastback C-pillar sail rails framing the bubble rear hatch glass.
            add_tapered_bar(mb, {-1.60f, body_yh(-1.60f) - 0.01f, sz * 0.645f},
                            {x_back, 1.172f, sz * 0.505f}, {0, 0, 1}, 0.042f, 0.028f, {1, 0, 0},
                            0.045f, 0.035f, paint, mat::Paint);
            // Black rubber window sill trim along door beltline.
            mb.box({-0.52f, 0.855f, sz * 0.675f}, {0.82f, 0.012f, 0.018f}, trim, mat::Trim);
        }
        // Windshield header & rear hatch upper/lower matte-black rubber weatherstrip seals.
        mb.box({x_front + 0.01f, 1.172f, 0.0f}, {0.024f, 0.018f, 0.50f}, trim, mat::Trim);
        mb.box({x_back - 0.01f, 1.170f, 0.0f}, {0.024f, 0.018f, 0.50f}, trim, mat::Trim);
        mb.box({0.33f, body_yh(0.33f) + 0.008f, 0.0f}, {0.03f, 0.014f, 0.67f}, trim, mat::Trim);
        mb.box({-1.60f, body_yh(-1.60f) + 0.008f, 0.0f}, {0.03f, 0.014f, 0.64f}, trim, mat::Trim);
    }

    // ---- Dark RHD (+Z driver side) cabin interior visible through Fresnel-tinted glass -----
    {
        // Sculpted wrap-around FD3S dashboard & driver gauge binnacle on +Z (JDM RHD).
        mb.box({0.14f, 0.76f, 0.0f}, {0.22f, 0.12f, 0.62f}, interior, mat::Trim);
        mb.box({0.08f, 0.86f, 0.30f}, {0.14f, 0.06f, 0.20f}, interior, mat::Trim);
        // Center transmission tunnel + shifter stalk.
        mb.box({-0.35f, 0.62f, 0.0f}, {0.42f, 0.09f, 0.11f}, interior, mat::Trim);
        add_tube_segment(mb, {-0.14f, 0.68f, 0.02f}, {-0.18f, 0.80f, 0.02f}, 0.012f, 0.018f, 8,
                         trim, mat::Trim);
        // 370 mm RHD steering wheel (+Z = +0.30 m) tilted toward the driver.
        const V3 sw_c{-0.06f, 0.855f, 0.30f};
        const V3 sw_n = normalize(V3{-0.92f, 0.38f, 0.0f});
        const V3 sw_u{0.0f, 0.0f, 1.0f};
        mb.annulus(sw_c, sw_n, sw_u, 0.155f, 0.185f, 18, trim, mat::Trim);
        mb.disc(sw_c, sw_n, sw_u, 0.048f, 12, interior, mat::Trim);
        add_tube_segment(mb, {0.05f, 0.81f, 0.30f}, sw_c, 0.022f, 0.022f, 8, trim, mat::Trim);
        // Twin high-bolstered Spirit R bucket seats (RHD driver +Z, passenger -Z).
        for (const float zs : {-0.30f, 0.30f}) {
            mb.box({-0.46f, 0.59f, zs}, {0.22f, 0.06f, 0.21f}, seat_red, mat::Trim);
            const M4 recline = translate({-0.66f, 0.84f, zs}) * rotate_z(0.24f);
            mb.box({0.0f, 0.0f, 0.0f}, {0.055f, 0.23f, 0.20f}, seat_red, mat::Trim, recline);
            mb.box({0.02f, 0.0f, 0.18f}, {0.075f, 0.19f, 0.035f}, interior, mat::Trim, recline);
            mb.box({0.02f, 0.0f, -0.18f}, {0.075f, 0.19f, 0.035f}, interior, mat::Trim, recline);
            mb.box({-0.01f, 0.27f, 0.0f}, {0.045f, 0.075f, 0.11f}, seat_red, mat::Trim, recline);
        }
        // Rear cargo deck + metallic rear strut tower brace visible under the hatch glass.
        mb.box({-1.22f, 0.70f, 0.0f}, {0.32f, 0.05f, 0.58f}, interior, mat::Trim);
        add_tube_segment(mb, {-1.18f, 0.80f, -0.52f}, {-1.18f, 0.80f, 0.52f}, 0.018f, 0.018f, 10,
                         alloy, mat::Metal);
        // Interior rear-view mirror hanging from windshield header.
        mb.box({-0.14f, 1.08f, 0.0f}, {0.02f, 0.028f, 0.095f}, trim, mat::Trim);
    }

    // ---- Series 8 ('99+) front bumper: pentagonal air dam, intercooler, oil ducts, lip ----
    {
        // Sculpted tapered matte-black front chin lip hugging the nose planform.
        const float y0 = 0.140f, y1 = 0.172f;
        const std::array<V3, 6> lip_in{{
            {1.78f, y0, -0.78f}, {1.96f, y0, -0.70f}, {2.09f, y0, -0.44f},
            {2.09f, y0, 0.44f},  {1.96f, y0, 0.70f},  {1.78f, y0, 0.78f},
        }};
        const std::array<V3, 6> lip_out{{
            {1.78f, y0, -0.82f}, {1.98f, y0, -0.74f}, {2.135f, y0, -0.48f},
            {2.135f, y0, 0.48f}, {1.98f, y0, 0.74f},  {1.78f, y0, 0.82f},
        }};
        for (std::size_t k = 0; k + 1 < lip_out.size(); ++k) {
            const V3 a0 = lip_out[k], b0 = lip_out[k + 1];
            const V3 a1 = a0 + V3{0, y1 - y0, 0}, b1 = b0 + V3{0, y1 - y0, 0};
            const V3 i1 = lip_in[k] + V3{0, y1 - y0, 0}, j1 = lip_in[k + 1] + V3{0, y1 - y0, 0};
            mb.quad(a0, b0, b1, a1, trim, mat::Trim);
            mb.quad(a1, b1, j1, i1, trim, mat::Trim);
        }
        // Recessed pentagonal central radiator / intercooler opening on nose face (y >= 0.245).
        const float xn = xf + 0.003f;
        mb.quad({xn, 0.248f, -0.32f}, {xn, 0.248f, 0.32f}, {xn, 0.345f, 0.39f}, {xn, 0.345f, -0.39f},
                trim, mat::Trim);
        mb.quad({xn, 0.345f, -0.39f}, {xn, 0.345f, 0.39f}, {xn, 0.395f, 0.27f}, {xn, 0.395f, -0.27f},
                trim, mat::Trim);
        // Horizontal brushed aluminum front-mount intercooler core bars inside the intake.
        for (int row = 0; row < 4; ++row) {
            const float y = 0.268f + 0.028f * static_cast<float>(row);
            mb.box({xn - 0.010f, y, 0.0f}, {0.016f, 0.007f, 0.30f}, {0.42f, 0.45f, 0.49f},
                   mat::Metal);
        }
        // Swept twin oil-cooler ducts & Series 8 two-chamber combination lamps wrapped exactly
        // along the curved lofted bumper contour (multi-segment strip avoids chord slicing).
        const float tip_hw = body_hw(xf, af, ar);
        auto nose_surface_x = [&](float az) -> float {
            if (az <= tip_hw) return xf;
            float lo = 1.98f, hi = xf;
            for (int iter = 0; iter < 16; ++iter) {
                const float mid = 0.5f * (lo + hi);
                if (body_hw(mid, af, ar) > az) lo = mid;
                else hi = mid;
            }
            return 0.5f * (lo + hi);
        };
        for (const float zs : {1.0f, -1.0f}) {
            auto nose_strip = [&](float z_in, float z_out, float y_lo, float y_hi, float proud,
                                  int steps, Color col, float m) {
                // Include an explicit knot right at tip_hw so no segment cuts behind the nose corner.
                std::vector<float> knots;
                knots.reserve(static_cast<std::size_t>(steps) + 2);
                for (int k = 0; k <= steps; ++k) {
                    const float t = static_cast<float>(k) / static_cast<float>(steps);
                    knots.push_back(mixf(z_in, z_out, t));
                }
                if (z_in < tip_hw && tip_hw < z_out) {
                    knots.push_back(tip_hw);
                    std::sort(knots.begin(), knots.end());
                    knots.erase(std::unique(knots.begin(), knots.end(),
                                            [](float a, float b) { return std::abs(a - b) < 1e-4f; }),
                                knots.end());
                }
                auto sample = [&](float az) -> std::pair<float, float> {
                    const float x0s = nose_surface_x(az);
                    const float dz_e = 0.004f;
                    const float xa = nose_surface_x(std::max(0.0f, az - dz_e));
                    const float xb = nose_surface_x(az + dz_e);
                    const float dxdz = (xb - xa) / (2.0f * dz_e);
                    const V3 out_n = normalize({1.0f, 0.0f, -dxdz});
                    return {x0s + out_n.x * proud, az + out_n.z * proud};
                };
                for (std::size_t k = 0; k + 1 < knots.size(); ++k) {
                    const auto [xa, za] = sample(knots[k]);
                    const auto [xb, zb] = sample(knots[k + 1]);
                    mb.quad({xa, y_lo, zs * za}, {xb, y_lo, zs * zb}, {xb, y_hi, zs * zb},
                            {xa, y_hi, zs * za}, col, m);
                }
            };
            // Lower outer oil-cooler air duct flanking the pentagonal intercooler mouth.
            nose_strip(0.43f, 0.64f, 0.256f, 0.318f, 0.006f, 6, trim, mat::Trim);
            // Glossy dark smoked combination lamp housing bezel.
            nose_strip(0.415f, 0.675f, 0.338f, 0.396f, 0.006f, 6, dark_acrylic, mat::GlossTrim);
            // Inner clear/white fog/position lamp (emits cleanly when headlights are on).
            nose_strip(0.430f, 0.548f, 0.347f, 0.387f, 0.010f, 4, {0.96f, 0.97f, 0.92f},
                       mat::HeadLamp);
            // Outer warm amber combination turn lens wrapping the curved Series 8 bumper corner.
            nose_strip(0.558f, 0.660f, 0.347f, 0.387f, 0.010f, 4, {0.92f, 0.46f, 0.03f},
                       mat::GlossTrim);
        }
        // Subtle front Mazda badge emblem on the nose crest.
        mb.disc({2.055f, 0.525f, 0.0f}, normalize({0.45f, 0.90f, 0.0f}), {0, 0, 1}, 0.032f, 14,
                alloy, mat::Metal);
    }

    // ---- Front fender extraction gills (side vents), side skirts, flush door handles -------
    for (const float zs : {1.0f, -1.0f}) {
        const float z_vent = zs * (body_hw(0.72f, af, ar) - 0.002f);
        // Dark trapezoidal fender vent recess behind front wheel arch.
        mb.quad({0.80f, 0.27f, z_vent + zs * 0.005f}, {0.58f, 0.32f, z_vent + zs * 0.005f},
                {0.62f, 0.48f, z_vent + zs * 0.005f}, {0.82f, 0.44f, z_vent + zs * 0.005f}, trim,
                mat::Trim);
        // Iconic body-colored horizontal strake splitting the fender gill.
        mb.box({0.71f, 0.385f, z_vent + zs * 0.008f}, {0.115f, 0.016f, 0.012f}, paint, mat::Paint);
        // Sculpted lower rocker side skirt between axles.
        mb.box({0.0f, 0.155f, zs * 0.845f}, {0.80f, 0.024f, 0.036f}, trim, mat::Trim);
        // Flush door handle recessed into upper door shoulder.
        mb.box({-0.50f, 0.785f, zs * (body_hw(-0.50f, af, ar) - 0.012f)}, {0.068f, 0.016f, 0.016f},
               trim, mat::Trim);
    }

    // ---- Anchored sculpted aerodynamic teardrop door mirrors (zero air gap!) ---------------
    for (const float zs : {1.0f, -1.0f}) {
        const float x_m = 0.24f;
        const float y_belt = body_yh(x_m);
        // Matte-black mounting triangle embedded cleanly into door beltline (|z|=0.73..0.85).
        mb.box({x_m + 0.02f, y_belt - 0.01f, zs * 0.79f}, {0.065f, 0.025f, 0.075f}, trim,
               mat::Trim);
        // Swept stalk rising from door mount out to teardrop housing.
        add_tapered_bar(mb, {x_m + 0.02f, y_belt, zs * 0.82f},
                        {x_m - 0.01f, y_belt + 0.055f, zs * 0.905f}, {1, 0, 0}, 0.028f, 0.022f,
                        {0, 1, 0}, 0.014f, 0.014f, paint, mat::Paint);
        // Tapered aerodynamic teardrop mirror shell (wider inboard, rounded outboard).
        add_tapered_bar(mb, {x_m - 0.01f, y_belt + 0.062f, zs * 0.865f},
                        {x_m - 0.035f, y_belt + 0.066f, zs * 0.985f}, {1, 0, 0}, 0.062f, 0.038f,
                        {0, 1, 0}, 0.038f, 0.026f, paint, mat::Paint);
        // Reflective mirror glass inset on rear (-X) face of mirror pod.
        mb.quad({x_m - 0.075f, y_belt + 0.034f, zs * 0.875f},
                {x_m - 0.075f, y_belt + 0.038f, zs * 0.975f},
                {x_m - 0.075f, y_belt + 0.088f, zs * 0.975f},
                {x_m - 0.075f, y_belt + 0.094f, zs * 0.875f}, {0.35f, 0.40f, 0.45f},
                mat::GlossTrim);
    }

    // ---- Kouki (1996-2002) rear fascia: smoked garnish, outer amber + inner twin red -------
    {
        const float xt = xr - 0.005f;
        // Full-width glossy smoked-acrylic taillight surround panel.
        mb.box({xt + 0.006f, 0.770f, 0.0f}, {0.012f, 0.078f, 0.68f}, dark_acrylic, mat::GlossTrim);
        for (const float zs : {1.0f, -1.0f}) {
            // Outermost circle: 76 mm amber turn signal (dark glossy amber when unlit).
            mb.annulus({xt - 0.008f, 0.768f, zs * 0.585f}, {-1, 0, 0}, {0, 1, 0}, 0.036f, 0.044f,
                       18, trim, mat::Trim);
            mb.disc({xt - 0.009f, 0.768f, zs * 0.585f}, {-1, 0, 0}, {0, 1, 0}, 0.036f, 18,
                    {0.46f, 0.18f, 0.012f}, mat::GlossTrim);
            // Middle & inner circles: twin 80 mm crimson Kouki tail/brake rings with dark bezels.
            for (const float lz : {0.440f, 0.295f}) {
                mb.annulus({xt - 0.008f, 0.770f, zs * lz}, {-1, 0, 0}, {0, 1, 0}, 0.041f, 0.049f,
                           20, trim, mat::Trim);
                mb.disc({xt - 0.009f, 0.770f, zs * lz}, {-1, 0, 0}, {0, 1, 0}, 0.041f, 20,
                        {1.0f, 0.055f, 0.035f}, mat::Taillight);
            }
            // Lower-bumper white reverse/backup lamp (illuminates when gear == -1) + red reflector.
            mb.box({xr - 0.006f, 0.475f, zs * 0.275f}, {0.008f, 0.028f, 0.055f},
                   {0.92f, 0.94f, 0.96f}, mat::ReverseLamp);
            mb.box({xr - 0.006f, 0.475f, zs * 0.395f}, {0.008f, 0.020f, 0.048f},
                   {0.45f, 0.025f, 0.020f}, mat::GlossTrim);
        }
        // Center high-mounted stop lamp (CHMSL) bar inside the center smoked garnish.
        mb.box({xt - 0.008f, 0.822f, 0.0f}, {0.006f, 0.012f, 0.135f}, {1.0f, 0.04f, 0.02f},
               mat::Chmsl);

        // Recessed JDM 330 x 165 mm rear license plate pocket, plate, bolts & seal (封印).
        mb.box({xr - 0.004f, 0.482f, 0.0f}, {0.008f, 0.095f, 0.190f}, trim, mat::Trim);
        mb.quad({xr - 0.013f, 0.400f, 0.165f}, {xr - 0.013f, 0.400f, -0.165f},
                {xr - 0.013f, 0.565f, -0.165f}, {xr - 0.013f, 0.565f, 0.165f},
                {0.82f, 0.83f, 0.79f}, mat::Matte);
        // Seen from behind (looking +X) the viewer's right is +Z; center lettering on z = 0.
        const float plate_px = 0.0095f;
        const float plate_w = static_cast<float>(font::text_width("FD3S")) * plate_px;
        mb.text("FD3S", {xr - 0.016f, 0.432f, -0.5f * plate_w}, {0, 0, 1}, {0, 1, 0}, plate_px,
                {0.03f, 0.22f, 0.08f}, mat::Matte);
        mb.disc({xr - 0.016f, 0.542f, -0.105f}, {-1, 0, 0}, {0, 1, 0}, 0.010f, 10, alloy,
                mat::Metal);  // aluminum seal (封印)
        mb.disc({xr - 0.016f, 0.542f, 0.105f}, {-1, 0, 0}, {0, 1, 0}, 0.006f, 8, alloy,
                mat::Metal);

        // Rear lower matte-black diffuser valence + vertical strakes.
        mb.box({xr + 0.06f, 0.24f, 0.0f}, {0.06f, 0.075f, 0.70f}, trim, mat::Trim);
        for (const float fz : {-0.48f, -0.24f, 0.0f, 0.24f}) {
            mb.box({xr + 0.025f, 0.22f, fz}, {0.045f, 0.055f, 0.012f}, trim, mat::Trim);
        }

        // Authentic FD3S right-side (+Z) stainless muffler & twin 76 mm slant-cut exhaust tips.
        const Color polished{0.84f, 0.86f, 0.89f};
        mb.tube({-1.96f, 0.225f, 0.49f}, {1, 0, 0}, {0, 1, 0}, 0.072f, 0.12f, 14,
                {0.62f, 0.64f, 0.67f}, mat::Metal);
        for (const float tz : {0.44f, 0.54f}) {
            mb.tube({-2.095f, 0.222f, tz}, {1, 0, 0}, {0, 1, 0}, 0.039f, 0.065f, 16, polished,
                    mat::Metal);
            mb.annulus({-2.160f, 0.222f, tz}, {-1, 0, 0}, {0, 1, 0}, 0.030f, 0.039f, 16, polished,
                       mat::Metal);
            mb.disc({-2.156f, 0.222f, tz}, {-1, 0, 0}, {0, 1, 0}, 0.030f, 14,
                    {0.012f, 0.012f, 0.014f}, mat::Trim);
        }
    }

    // ---- Series 8 sculpted adjustable rear wing with cambered airfoil & endplates ---------
    {
        for (const float zs : {1.0f, -1.0f}) {
            // Swept tapered wing uprights anchored squarely onto the rear deck.
            add_tapered_bar(mb, {-1.92f, 0.91f, zs * 0.56f}, {-1.98f, 1.075f, zs * 0.56f},
                            {1, 0, 0}, 0.095f, 0.075f, {0, 0, 1}, 0.024f, 0.018f, paint,
                            mat::Paint);
            // Vertical aerodynamic wing endplates with tapered leading edge.
            add_tapered_bar(mb, {-1.98f, 1.015f, zs * 0.695f}, {-1.99f, 1.125f, zs * 0.695f},
                            {1, 0, 0}, 0.125f, 0.110f, {0, 0, 1}, 0.014f, 0.012f, paint,
                            mat::Paint);
        }
        // Cambered airfoil wing blade (5-station profile along chord, swept across +/-0.695 m).
        const std::array<std::array<float, 2>, 5> foil_top{{
            {-1.86f, 1.072f}, {-1.91f, 1.096f}, {-1.98f, 1.098f}, {-2.05f, 1.092f}, {-2.11f, 1.098f}}};
        const std::array<std::array<float, 2>, 5> foil_bot{{
            {-1.86f, 1.064f}, {-1.91f, 1.068f}, {-1.98f, 1.072f}, {-2.05f, 1.076f}, {-2.11f, 1.088f}}};
        const float wz = 0.695f;
        for (std::size_t k = 0; k + 1 < foil_top.size(); ++k) {
            mb.quad({foil_top[k][0], foil_top[k][1], -wz}, {foil_top[k][0], foil_top[k][1], wz},
                    {foil_top[k + 1][0], foil_top[k + 1][1], wz},
                    {foil_top[k + 1][0], foil_top[k + 1][1], -wz}, paint, mat::Paint);
            mb.quad({foil_bot[k + 1][0], foil_bot[k + 1][1], -wz},
                    {foil_bot[k + 1][0], foil_bot[k + 1][1], wz},
                    {foil_bot[k][0], foil_bot[k][1], wz}, {foil_bot[k][0], foil_bot[k][1], -wz},
                    paint, mat::Paint);
        }
        // Leading & trailing Gurney lip edges.
        mb.quad({foil_bot[0][0], foil_bot[0][1], -wz}, {foil_bot[0][0], foil_bot[0][1], wz},
                {foil_top[0][0], foil_top[0][1], wz}, {foil_top[0][0], foil_top[0][1], -wz}, paint,
                mat::Paint);
        mb.quad({foil_top[4][0], foil_top[4][1], -wz}, {foil_top[4][0], foil_top[4][1], wz},
                {foil_bot[4][0], foil_bot[4][1], wz}, {foil_bot[4][0], foil_bot[4][1], -wz}, trim,
                mat::Trim);
    }

    return mb.verts;
}

std::vector<Vertex> build_car_glass(const drift::VehicleParams& /*p*/) {
    MeshBuilder mb;
    const Color glass{1.0f, 1.0f, 1.0f};  // tinted & Fresnel-modulated in scene_fs (mat::Glass)

    // ---- Curved front windshield (smoothly bowed laterally from cowl to roof header) -------
    {
        constexpr int kU = 10;
        constexpr int kV = 6;
        auto ws_pt = [&](int iu, int iv) -> V3 {
            const float u = -1.0f + 2.0f * static_cast<float>(iu) / static_cast<float>(kU);
            const float v = static_cast<float>(iv) / static_cast<float>(kV);
            const float z_half = mixf(0.672f, 0.498f, v);
            const float bow_x = 0.048f * (1.0f - u * u) * (1.0f - 0.35f * v);
            const float x = mixf(0.328f, -0.285f, v) + bow_x;
            const float y_base = mixf(body_yh(0.33f) + 0.005f, 1.170f, v);
            const float bow_y = 0.020f * (1.0f - u * u) * v;
            return {x, y_base + bow_y, u * z_half};
        };
        auto ws_nrm = [&](int iu, int iv) {
            const V3 du = ws_pt(std::min(iu + 1, kU), iv) - ws_pt(std::max(iu - 1, 0), iv);
            const V3 dv = ws_pt(iu, std::min(iv + 1, kV)) - ws_pt(iu, std::max(iv - 1, 0));
            V3 n = normalize(cross(du, dv));
            if (n.x < 0.0f) n = -n;
            return n;
        };
        for (int iu = 0; iu < kU; ++iu) {
            for (int iv = 0; iv < kV; ++iv) {
                const V3 a = ws_pt(iu, iv), b = ws_pt(iu + 1, iv);
                const V3 c = ws_pt(iu + 1, iv + 1), d = ws_pt(iu, iv + 1);
                const V3 na = ws_nrm(iu, iv), nb = ws_nrm(iu + 1, iv);
                const V3 nc = ws_nrm(iu + 1, iv + 1), nd = ws_nrm(iu, iv + 1);
                mb.vertex(a, na, glass, mat::Glass);
                mb.vertex(b, nb, glass, mat::Glass);
                mb.vertex(c, nc, glass, mat::Glass);
                mb.vertex(a, na, glass, mat::Glass);
                mb.vertex(c, nc, glass, mat::Glass);
                mb.vertex(d, nd, glass, mat::Glass);
            }
        }
    }

    // ---- Sweeping FD3S bubble fastback rear hatch glass ------------------------------------
    {
        constexpr int kU = 10;
        constexpr int kV = 8;
        auto rh_pt = [&](int iu, int iv) -> V3 {
            const float u = -1.0f + 2.0f * static_cast<float>(iu) / static_cast<float>(kU);
            const float v = static_cast<float>(iv) / static_cast<float>(kV);
            const float z_half = mixf(0.625f, 0.492f, v);
            const float x = mixf(-1.595f, -0.955f, v) - 0.045f * (1.0f - u * u) * (1.0f - 0.4f * v);
            const float y_base = mixf(body_yh(-1.60f) + 0.005f, 1.168f, v);
            const float arch = 0.032f * std::sin(v * kPiF) + 0.024f * (1.0f - u * u) * (0.4f + 0.6f * v);
            return {x, y_base + arch, u * z_half};
        };
        auto rh_nrm = [&](int iu, int iv) {
            const V3 du = rh_pt(std::min(iu + 1, kU), iv) - rh_pt(std::max(iu - 1, 0), iv);
            const V3 dv = rh_pt(iu, std::min(iv + 1, kV)) - rh_pt(iu, std::max(iv - 1, 0));
            V3 n = normalize(cross(du, dv));
            if (n.y < 0.0f) n = -n;
            return n;
        };
        for (int iu = 0; iu < kU; ++iu) {
            for (int iv = 0; iv < kV; ++iv) {
                const V3 a = rh_pt(iu, iv), b = rh_pt(iu + 1, iv);
                const V3 c = rh_pt(iu + 1, iv + 1), d = rh_pt(iu, iv + 1);
                const V3 na = rh_nrm(iu, iv), nb = rh_nrm(iu + 1, iv);
                const V3 nc = rh_nrm(iu + 1, iv + 1), nd = rh_nrm(iu, iv + 1);
                mb.vertex(a, na, glass, mat::Glass);
                mb.vertex(b, nb, glass, mat::Glass);
                mb.vertex(c, nc, glass, mat::Glass);
                mb.vertex(a, na, glass, mat::Glass);
                mb.vertex(c, nc, glass, mat::Glass);
                mb.vertex(d, nd, glass, mat::Glass);
            }
        }
    }

    // ---- Curved side door + quarter windows (tumblehome-matched to A/B/C pillars) ----------
    for (const float sz : {1.0f, -1.0f}) {
        constexpr int kX = 12;
        constexpr int kV = 4;
        auto sw_pt = [&](int ix, int iv) -> V3 {
            const float tx = static_cast<float>(ix) / static_cast<float>(kX);
            const float v = static_cast<float>(iv) / static_cast<float>(kV);
            const float x_bot = mixf(-1.55f, 0.30f, tx);
            const float x_top = mixf(-0.96f, -0.29f, tx);
            const float x = mixf(x_bot, x_top, v);
            const float y_bot = body_yh(x_bot) + 0.005f;
            const float y_top = 1.168f + 0.022f * std::sin(tx * kPiF);
            const float y = mixf(y_bot, y_top, v);
            const float z_bot = mixf(0.640f, 0.665f, tx);
            const float z_top = 0.495f + 0.010f * std::sin(tx * kPiF);
            const float tumble = 0.022f * std::sin(v * kPiF);
            const float z = sz * (mixf(z_bot, z_top, v) + tumble);
            return {x, y, z};
        };
        auto sw_nrm = [&](int ix, int iv) {
            const V3 dx = sw_pt(std::min(ix + 1, kX), iv) - sw_pt(std::max(ix - 1, 0), iv);
            const V3 dv = sw_pt(ix, std::min(iv + 1, kV)) - sw_pt(ix, std::max(iv - 1, 0));
            V3 n = normalize(cross(dx, dv));
            if (n.z * sz < 0.0f) n = -n;
            return n;
        };
        for (int ix = 0; ix < kX; ++ix) {
            for (int iv = 0; iv < kV; ++iv) {
                const V3 a = sw_pt(ix, iv), b = sw_pt(ix + 1, iv);
                const V3 c = sw_pt(ix + 1, iv + 1), d = sw_pt(ix, iv + 1);
                const V3 na = sw_nrm(ix, iv), nb = sw_nrm(ix + 1, iv);
                const V3 nc = sw_nrm(ix + 1, iv + 1), nd = sw_nrm(ix, iv + 1);
                mb.vertex(a, na, glass, mat::Glass);
                mb.vertex(b, nb, glass, mat::Glass);
                mb.vertex(c, nc, glass, mat::Glass);
                mb.vertex(a, na, glass, mat::Glass);
                mb.vertex(c, nc, glass, mat::Glass);
                mb.vertex(d, nd, glass, mat::Glass);
            }
        }
    }

    return mb.verts;
}

std::vector<Vertex> build_headlight_pod(bool /*right_side*/) {
    MeshBuilder mb;
    const Color paint{1.0f, 1.0f, 1.0f};
    const Color trim{0.025f, 0.026f, 0.030f};
    const Color bezel{0.55f, 0.57f, 0.60f};
    const Color lens{1.0f, 0.96f, 0.86f};

    // Hinge at origin (0, 0, 0). At open=0, cambered lid follows the sloping front fender cleanly.
    const float hw_r = 0.136f;
    const float hw_f = 0.128f;
    const V3 r0{0.0f, 0.006f, -hw_r}, r1{0.0f, 0.006f, hw_r};
    const V3 m0{0.155f, -0.026f, -mixf(hw_r, hw_f, 0.5f)}, m1{0.155f, -0.026f, mixf(hw_r, hw_f, 0.5f)};
    const V3 f0{0.315f, -0.086f, -hw_f}, f1{0.315f, -0.086f, hw_f};
    const V3 rb0{0.0f, -0.010f, -hw_r}, rb1{0.0f, -0.010f, hw_r};
    const V3 fb0{0.305f, -0.100f, -hw_f}, fb1{0.305f, -0.100f, hw_f};
    // Lower wedge bottom of pod housing (hidden cleanly inside fender pocket when closed).
    const V3 b0{0.220f, -0.215f, -hw_f + 0.008f}, b1{0.220f, -0.215f, hw_f - 0.008f};

    // Painted cambered top lid + crisp beveled perimeter (flush when closed).
    mb.quad(r0, m0, m1, r1, paint, mat::Paint);
    mb.quad(m0, f0, f1, m1, paint, mat::Paint);
    mb.quad(r0, rb0, fb0, m0, paint, mat::Paint);
    mb.tri_auto(m0, fb0, f0, paint, mat::Paint);
    mb.quad(m1, f1, fb1, rb1, paint, mat::Paint);
    mb.tri_auto(r1, m1, rb1, paint, mat::Paint);
    mb.quad(f0, fb0, fb1, f1, paint, mat::Paint);
    mb.quad(r1, rb1, rb0, r0, paint, mat::Paint);

    // Matte-black side shrouds & bottom housing closing the wedge when raised.
    mb.tri_auto(rb0, b0, fb0, trim, mat::Trim);
    mb.tri_auto(rb1, fb1, b1, trim, mat::Trim);
    mb.quad(rb0, rb1, b1, b0, trim, mat::Trim);

    // Front headlamp bezel face (faces nearly horizontal +X when rotated +0.62 rad open).
    mb.quad(fb0, b0, b1, fb1, trim, mat::Trim);
    const V3 d_down = b0 - fb0;
    const V3 f_nrm = normalize(cross(fb1 - fb0, d_down));
    const V3 out_off = f_nrm * (f_nrm.x < 0.0f ? -0.004f : 0.004f);
    // Chrome reflector surround + rectangular glowing projector headlamp lens.
    const auto inset_quad = [&](float su0, float su1, float sv0, float sv1, float lift, Color col,
                                float m) {
        auto pt = [&](float u, float v) {
            const V3 top = lerp(fb0, fb1, u);
            const V3 bot = lerp(b0, b1, u);
            return lerp(top, bot, v) + out_off * lift;
        };
        mb.quad(pt(su0, sv0), pt(su0, sv1), pt(su1, sv1), pt(su1, sv0), col, m);
    };
    inset_quad(0.08f, 0.92f, 0.12f, 0.88f, 1.0f, bezel, mat::Metal);
    inset_quad(0.13f, 0.87f, 0.19f, 0.81f, 1.8f, lens, mat::HeadLamp);

    return mb.verts;
}

// --------------------------------------------------------------------------------------------
// Wheels (staggered 17" Spirit R BBS 8-Y-spoke forged mesh, 314 mm cross-drilled rotors,
//         sculpted 4-piston red calipers, 14-ring Potenza tires) & underbody shadow quad
// --------------------------------------------------------------------------------------------

namespace {

/// Smooth 6-sided chamfered beam extruded along a polyline of centers + lateral/depth half-extents.
void add_sculpted_spoke_strip(MeshBuilder& mb, const std::vector<V3>& pts,
                              const std::vector<V3>& sides, const std::vector<V3>& depths,
                              const std::vector<float>& hw, const std::vector<float>& hd,
                              Color col, float m) {
    // Hexagonal beveled profile: broad front face, chamfered outer flanks, tapered back ridge.
    constexpr std::array<std::array<float, 2>, 6> kSec{{
        {-0.80f, 1.00f},
        {0.80f, 1.00f},
        {1.00f, 0.35f},
        {0.68f, -1.00f},
        {-0.68f, -1.00f},
        {-1.00f, 0.35f},
    }};
    auto ring_pt = [&](std::size_t i, std::size_t k) {
        return pts[i] + sides[i] * (kSec[k][0] * hw[i]) + depths[i] * (kSec[k][1] * hd[i]);
    };
    auto ring_nrm = [&](std::size_t i, std::size_t k) {
        const std::size_t kp = (k + 1) % 6;
        const std::size_t km = (k + 5) % 6;
        const V3 t = ring_pt(i, kp) - ring_pt(i, km);
        const V3 fwd = (i + 1 < pts.size()) ? (pts[i + 1] - pts[i]) : (pts[i] - pts[i - 1]);
        V3 n = normalize(cross(t, fwd));
        if (dot(n, ring_pt(i, k) - pts[i]) < 0.0f) n = -n;
        return n;
    };
    for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
        for (std::size_t k = 0; k < 6; ++k) {
            const std::size_t kn = (k + 1) % 6;
            const V3 a = ring_pt(i, k), b = ring_pt(i + 1, k);
            const V3 c = ring_pt(i + 1, kn), d = ring_pt(i, kn);
            const V3 na = ring_nrm(i, k), nb = ring_nrm(i + 1, k);
            const V3 nc = ring_nrm(i + 1, kn), nd = ring_nrm(i, kn);
            if (length(cross(b - a, c - a)) > 1e-9f) {
                mb.vertex(a, na, col, m);
                mb.vertex(b, nb, col, m);
                mb.vertex(c, nc, col, m);
            }
            if (length(cross(c - a, d - a)) > 1e-9f) {
                mb.vertex(a, na, col, m);
                mb.vertex(c, nc, col, m);
                mb.vertex(d, nd, col, m);
            }
        }
    }
    // Cap both ends so no hollow tube openings appear from grazing angles.
    const V3 n_start = normalize(pts[0] - pts[1]);
    const V3 n_end = normalize(pts.back() - pts[pts.size() - 2]);
    for (std::size_t k = 0; k < 6; ++k) {
        const std::size_t kn = (k + 1) % 6;
        mb.tri(pts[0], ring_pt(0, kn), ring_pt(0, k), n_start, col, m);
        mb.tri(pts.back(), ring_pt(pts.size() - 1, k), ring_pt(pts.size() - 1, kn), n_end, col, m);
    }
}

/// Sweeps a smooth closed surface of revolution around `axis` through (z_along_axis, radius) pairs.
template <std::size_t N>
void add_lathe(MeshBuilder& mb, const std::array<std::array<float, 2>, N>& prof, V3 axis, V3 u,
               int segs, Color col, float m, bool flip_normals = false) {
    const V3 v = cross(axis, u);
    const float ns = flip_normals ? -1.0f : 1.0f;
    auto prof_n = [&](std::size_t k, V3 rad_dir) {
        const std::size_t km = k > 0 ? k - 1 : 0;
        const std::size_t kp = (k + 1 < N) ? k + 1 : N - 1;
        const float dz = prof[kp][0] - prof[km][0];
        const float dr = prof[kp][1] - prof[km][1];
        return normalize((rad_dir * dz - axis * dr) * ns);
    };
    for (int i = 0; i < segs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(segs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(segs);
        const V3 d0 = u * std::cos(a0) + v * std::sin(a0);
        const V3 d1 = u * std::cos(a1) + v * std::sin(a1);
        for (std::size_t k = 0; k + 1 < N; ++k) {
            const float z0 = prof[k][0], r0 = prof[k][1];
            const float z1 = prof[k + 1][0], r1 = prof[k + 1][1];
            if (std::hypot(z1 - z0, r1 - r0) < 1e-6f) continue;
            const V3 p00 = d0 * r0 + axis * z0;
            const V3 p10 = d1 * r0 + axis * z0;
            const V3 p11 = d1 * r1 + axis * z1;
            const V3 p01 = d0 * r1 + axis * z1;
            const V3 n00 = prof_n(k, d0), n10 = prof_n(k, d1);
            const V3 n11 = prof_n(k + 1, d1), n01 = prof_n(k + 1, d0);
            if (length(cross(p10 - p00, p11 - p00)) > 1e-9f) {
                mb.vertex(p00, n00, col, m);
                mb.vertex(p10, n10, col, m);
                mb.vertex(p11, n11, col, m);
            }
            if (length(cross(p11 - p00, p01 - p00)) > 1e-9f) {
                mb.vertex(p00, n00, col, m);
                mb.vertex(p11, n11, col, m);
                mb.vertex(p01, n01, col, m);
            }
        }
    }
}

}  // namespace

std::vector<Vertex> build_wheel(float radius, float width, bool outer_positive_z) {
    MeshBuilder mb;
    const float s = outer_positive_z ? 1.0f : -1.0f;
    const V3 axis{0, 0, s};  // points to the outer wheel face
    const V3 u{1, 0, 0};
    const V3 v = cross(axis, u);

    const Color rubber{0.036f, 0.038f, 0.042f};
    const Color bbs_face{0.83f, 0.85f, 0.89f};      // Spirit R BBS hyper-silver forged face
    const Color bbs_lip{0.92f, 0.94f, 0.97f};       // diamond-cut polished stepped rim lip
    const Color bbs_barrel{0.34f, 0.36f, 0.40f};    // shaded inner wheel barrel
    const Color rotor_iron{0.60f, 0.62f, 0.66f};    // 314 mm cross-drilled cast-iron rotor
    const Color rotor_hat{0.14f, 0.145f, 0.16f};    // anodized center rotor hat
    const Color cap_black{0.025f, 0.028f, 0.034f};  // Mazda center cap background
    const Color dark{0.015f, 0.016f, 0.019f};
    const Color lug_chrome{0.86f, 0.88f, 0.92f};

    const float hw = 0.5f * width;
    const float rim_r = 0.2159f;  // exact 17" bead seat radius (431.8 mm / 2)
    const int segs = 48;
    const bool is_rear = width > 0.245f;

    // 14-ring rounded Bridgestone Potenza profile (rim protector lip, convex sidewall belly,
    // smoothly rounded tread shoulders, subtle tread crown — stays strictly inside +/-hw).
    const float hw_tread = hw - 0.016f;
    const float hw_bead = hw - 0.005f;
    const std::array<std::array<float, 2>, 14> tprof{{
        {-hw_bead, rim_r - 0.003f},
        {-hw, rim_r + 0.008f},
        {-hw, rim_r + 0.032f},
        {-hw + 0.002f, radius - 0.052f},
        {-hw + 0.006f, radius - 0.026f},
        {-hw + 0.014f, radius - 0.008f},
        {-hw_tread - 0.012f, radius - 0.001f},
        {hw_tread + 0.012f, radius - 0.001f},
        {hw - 0.014f, radius - 0.008f},
        {hw - 0.006f, radius - 0.026f},
        {hw - 0.002f, radius - 0.052f},
        {hw, rim_r + 0.032f},
        {hw, rim_r + 0.008f},
        {hw_bead, rim_r - 0.003f},
    }};
    add_lathe(mb, tprof, axis, u, segs, rubber, mat::Rubber, false);
    // Subtle center tread crown highlight ring & inner barrel closure disc.
    mb.disc(axis * (-hw_bead + 0.004f), -axis, u, rim_r - 0.003f, segs, dark, mat::Trim);

    // Diamond-cut stepped 17" BBS outer lip (polished Chrome material catches crisp rim rings).
    const float lip_z = hw - 0.003f;
    const std::array<std::array<float, 2>, 7> lip_prof{{
        {lip_z - 0.006f, rim_r + 0.001f},
        {lip_z + 0.001f, rim_r - 0.002f},
        {lip_z + 0.002f, rim_r - 0.010f},
        {lip_z - 0.008f, rim_r - 0.014f},
        {lip_z - 0.015f, rim_r - 0.024f},
        {lip_z - 0.026f, rim_r - 0.026f},
        {lip_z - 0.034f, rim_r - 0.028f},
    }};
    add_lathe(mb, lip_prof, axis, u, segs, bbs_lip, mat::Chrome, true);

    // Deep concave shaded inner rim barrel (135 mm deep behind outer lip).
    const std::array<std::array<float, 2>, 4> barrel_prof{{
        {lip_z - 0.033f, rim_r - 0.028f},
        {lip_z - 0.072f, rim_r - 0.030f},
        {lip_z - 0.125f, rim_r - 0.032f},
        {-hw + 0.012f, rim_r - 0.034f},
    }};
    add_lathe(mb, barrel_prof, axis, u, segs, bbs_barrel, mat::Metal, true);

    // 314 mm ventilated cross-drilled Spirit R brake rotor (r = 0.157 m, 32 mm F / 20 mm R thick).
    const float rot_front_z = hw - (is_rear ? 0.074f : 0.068f);
    const float rot_thick = is_rear ? 0.020f : 0.028f;
    const float rot_back_z = rot_front_z - rot_thick;
    mb.annulus(axis * rot_front_z, axis, u, 0.084f, 0.157f, 40, rotor_iron, mat::BrakeRotor);
    mb.annulus(axis * rot_back_z, -axis, u, 0.084f, 0.157f, 40, rotor_iron, mat::BrakeRotor);
    // Vented dark outer rotor edge + stepped cast rotor hat.
    mb.tube(axis * (0.5f * (rot_front_z + rot_back_z)), axis, u, 0.157f, 0.5f * rot_thick, 40,
            {0.24f, 0.25f, 0.27f}, mat::Metal);
    const std::array<std::array<float, 2>, 4> hat_prof{{
        {rot_front_z - 0.002f, 0.086f},
        {rot_front_z + 0.016f, 0.082f},
        {rot_front_z + 0.020f, 0.076f},
        {rot_front_z + 0.020f, 0.042f},
    }};
    add_lathe(mb, hat_prof, axis, u, 28, rotor_hat, mat::Metal, false);

    // Spirit R BBS RG-R forged 8-Y-spoke (16-spoke mesh) center face with staggered rear concavity.
    const float dish = is_rear ? 0.014f : 0.008f;
    const float z_hub = hw - 0.028f - dish;
    const float z_rim_seat = hw - 0.015f;
    const float r_rim_seat = rim_r - 0.025f;

    for (int k = 0; k < 8; ++k) {
        const float a_root = 2.0f * kPiF * static_cast<float>(k) / 8.0f;
        const V3 d_root = u * std::cos(a_root) + v * std::sin(a_root);
        const V3 s_root = cross(axis, d_root);
        // Sculpted Y-stem from hub ring (r = 0.062) to crotch (r = 0.095).
        {
            std::vector<V3> pts;
            std::vector<V3> sides;
            std::vector<V3> depths;
            std::vector<float> hws;
            std::vector<float> hds;
            for (int st = 0; st <= 2; ++st) {
                const float t = static_cast<float>(st) / 2.0f;
                const float r = mixf(0.060f, 0.094f, t);
                const float z = mixf(z_hub, mixf(z_hub, z_rim_seat, 0.34f), t);
                pts.push_back(d_root * r + axis * z);
                sides.push_back(s_root);
                depths.push_back(axis);
                hws.push_back(mixf(0.0145f, 0.0125f, t));
                hds.push_back(mixf(0.0095f, 0.0085f, t));
            }
            add_sculpted_spoke_strip(mb, pts, sides, depths, hws, hds, bbs_face, mat::Metal);
        }
        // Twin curved Y-fork arms sweeping +/-14.8 deg out to the stepped rim lip.
        for (const float arm_sign : {-1.0f, 1.0f}) {
            std::vector<V3> pts;
            std::vector<V3> sides;
            std::vector<V3> depths;
            std::vector<float> hws;
            std::vector<float> hds;
            constexpr int kSteps = 5;
            for (int st = 0; st <= kSteps; ++st) {
                const float t = static_cast<float>(st) / static_cast<float>(kSteps);
                const float r = mixf(0.088f, r_rim_seat + 0.003f, t);
                // Graceful convex S-curve opening cleanly into the BBS mesh diamond rhythm.
                const float spread = arm_sign * 0.255f * std::pow(t, 0.76f);
                const float a = a_root + spread;
                const V3 dir = u * std::cos(a) + v * std::sin(a);
                const float z = mixf(mixf(z_hub, z_rim_seat, 0.32f), z_rim_seat,
                                     t * (0.70f + 0.30f * t));
                pts.push_back(dir * r + axis * z);
                sides.push_back(cross(axis, dir));
                depths.push_back(axis);
                // Muscular root and outer rim fillet foot tapering smoothly at mid-spoke.
                const float waist = 0.0072f + 0.0040f * (1.0f - std::sin(t * kPiF));
                hws.push_back(waist);
                hds.push_back(mixf(0.0082f, 0.0062f, t));
            }
            add_sculpted_spoke_strip(mb, pts, sides, depths, hws, hds, bbs_face, mat::Metal);
        }
    }

    // Sculpted recessed 5-lug center hub bowl (exact OEM 5x114.3 mm PCD -> r = 0.05715 m).
    const std::array<std::array<float, 2>, 5> hub_prof{{
        {z_hub - 0.012f, 0.068f},
        {z_hub + 0.006f, 0.068f},
        {z_hub + 0.007f, 0.062f},
        {z_hub - 0.002f, 0.052f},
        {z_hub - 0.002f, 0.028f},
    }};
    add_lathe(mb, hub_prof, axis, u, 32, bbs_face, mat::Metal, false);
    mb.disc(axis * (z_hub - 0.002f), axis, u, 0.062f, 32, bbs_face, mat::Metal);

    // Five recessed dark lug-nut pockets + gleaming 6-sided chrome lug nuts at r = 0.044 m (scaled
    // cleanly inside the compact 66 mm BBS hub ring).
    for (int k = 0; k < 5; ++k) {
        const float a = 2.0f * kPiF * (static_cast<float>(k) + 0.5f) / 5.0f;
        const V3 pc = (u * std::cos(a) + v * std::sin(a)) * 0.044f;
        mb.disc(pc + axis * (z_hub + 0.0005f), axis, u, 0.0095f, 12, dark, mat::Trim);
        mb.tube(pc + axis * (z_hub + 0.003f), axis, u, 0.0058f, 0.0045f, 6, lug_chrome,
                mat::Chrome);
        mb.disc(pc + axis * (z_hub + 0.0075f), axis, u, 0.0058f, 6, lug_chrome, mat::Chrome);
    }

    // Glossy black center cap with chrome bezel ring + stylized silver Mazda Flying-M gullwing.
    const float z_cap = z_hub + 0.0045f;
    mb.tube(axis * (z_cap - 0.003f), axis, u, 0.027f, 0.004f, 24, bbs_lip, mat::Chrome);
    mb.disc(axis * z_cap, axis, u, 0.026f, 24, cap_black, mat::GlossTrim);
    mb.annulus(axis * (z_cap + 0.0008f), axis, u, 0.017f, 0.0205f, 24, lug_chrome, mat::Chrome);
    // Crisp Flying-M V-wings inside center cap ring.
    const V3 cap_c = axis * (z_cap + 0.0012f);
    for (const float sv : {-1.0f, 1.0f}) {
        const V3 p0 = cap_c + u * (sv * 0.0155f) + v * 0.006f;
        const V3 p1 = cap_c + u * (sv * 0.004f) - v * 0.009f;
        const V3 p2 = cap_c + u * (sv * 0.001f) - v * 0.009f;
        const V3 p3 = cap_c + u * (sv * 0.013f) + v * 0.009f;
        mb.quad(p0, p1, p2, p3, lug_chrome, mat::Chrome);
    }

    // Small chrome tire inflation valve stem on outer rim step.
    const V3 valve_c = u * (rim_r - 0.018f) + axis * (lip_z - 0.011f);
    mb.tube(valve_c, axis, u, 0.0032f, 0.008f, 8, lug_chrome, mat::Chrome);
    mb.disc(valve_c + axis * 0.008f, axis, u, 0.0035f, 8, dark, mat::Trim);

    return mb.verts;
}

std::vector<Vertex> build_brake_caliper(bool outer_positive_z, bool front) {
    MeshBuilder mb;
    const float s = outer_positive_z ? 1.0f : -1.0f;
    const float hw = front ? 0.1175f : 0.1275f;
    const float rot_front_z = hw - (front ? 0.068f : 0.074f);
    const float rot_thick = front ? 0.028f : 0.020f;
    const float rot_mid_z = rot_front_z - 0.5f * rot_thick;

    const Color spirit_red{0.84f, 0.026f, 0.018f};
    const Color dark_red{0.48f, 0.018f, 0.014f};
    const Color pad_dark{0.055f, 0.058f, 0.065f};
    const Color silver{0.82f, 0.84f, 0.88f};

    // Mount trailing on front hubs (center angle = pi -> -X) and leading on rear hubs (angle = 0 -> +X).
    // Curved 8-segment opposed 4-piston caliper hugging the 314 mm rotor (AABB corner radius < 0.180 m).
    const float base_a = front ? kPiF : 0.0f;
    const float half_span = front ? 0.37f : 0.30f;
    const float r_in = front ? 0.108f : 0.114f;
    const float r_out = front ? 0.164f : 0.160f;
    const float z_outer_face = s * (rot_front_z + 0.024f);
    const float z_inner_face = s * (rot_mid_z - 0.5f * rot_thick - 0.018f);

    constexpr int kArc = 8;
    auto arc_pt = [&](int i, float r, float z) -> V3 {
        const float t = -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(kArc);
        const float a = base_a + t * half_span;
        // Gentle chamfer/taper at the caliper tips so it reads as a sculpted casting, not a brick.
        const float tip = 1.0f - 0.08f * t * t;
        const float rc = mixf(0.5f * (r_in + r_out), r, tip);
        return {rc * std::cos(a), rc * std::sin(a), z};
    };

    // Main curved caliper bridge straddling both sides of the ventilated rotor.
    for (int i = 0; i < kArc; ++i) {
        const V3 o0i = arc_pt(i, r_in, z_outer_face), o1i = arc_pt(i + 1, r_in, z_outer_face);
        const V3 o0o = arc_pt(i, r_out, z_outer_face), o1o = arc_pt(i + 1, r_out, z_outer_face);
        const V3 n0i = arc_pt(i, r_in, z_inner_face), n1i = arc_pt(i + 1, r_in, z_inner_face);
        const V3 n0o = arc_pt(i, r_out, z_inner_face), n1o = arc_pt(i + 1, r_out, z_inner_face);
        // Outer red face, inner backing face, outer curved bridge crown, inner rotor arch wall.
        mb.quad(o0i, o1i, o1o, o0o, spirit_red, mat::Caliper);
        mb.quad(n1i, n0i, n0o, n1o, dark_red, mat::Caliper);
        mb.quad(o0o, o1o, n1o, n0o, spirit_red, mat::Caliper);
        mb.quad(n0i, n1i, o1i, o0i, pad_dark, mat::Trim);
    }
    // Curved end-caps closing both tips of the caliper housing.
    mb.quad(arc_pt(0, r_in, z_inner_face), arc_pt(0, r_in, z_outer_face),
            arc_pt(0, r_out, z_outer_face), arc_pt(0, r_out, z_inner_face), spirit_red,
            mat::Caliper);
    mb.quad(arc_pt(kArc, r_in, z_outer_face), arc_pt(kArc, r_in, z_inner_face),
            arc_pt(kArc, r_out, z_inner_face), arc_pt(kArc, r_out, z_outer_face), spirit_red,
            mat::Caliper);

    // Sculpted raised twin outer piston bosses + silver pad retention bolts on outer face.
    const float r_boss = 0.5f * (r_in + r_out);
    for (const float off_a : {-0.18f, 0.18f}) {
        const float a = base_a + (front ? off_a : off_a * 0.7f);
        const V3 pc{r_boss * std::cos(a), r_boss * std::sin(a), z_outer_face + s * 0.005f};
        mb.tube(pc - V3{0, 0, s * 0.003f}, {0, 0, s}, {1, 0, 0}, front ? 0.017f : 0.014f, 0.004f,
                14, spirit_red, mat::Caliper);
        mb.disc(pc + V3{0, 0, s * 0.001f}, {0, 0, s}, {1, 0, 0}, front ? 0.017f : 0.014f, 14,
                spirit_red, mat::Caliper);
    }
    // Subtle silver caliper mounting bolts + cast rib detail (clean through BBS spokes).
    const float x_sign = front ? -1.0f : 1.0f;
    for (const float by : {-0.032f, 0.0f, 0.032f}) {
        mb.disc({x_sign * (r_boss + 0.015f), by, z_outer_face + s * 0.0025f}, {0, 0, s}, {1, 0, 0},
                0.0042f, 8, silver, mat::Chrome);
    }
    // Dark recessed center brake-pad window & twin stainless bridge pins across outer crown.
    mb.box({x_sign * (r_out + 0.001f), 0.0f, s * rot_mid_z},
           {0.003f, front ? 0.028f : 0.020f, 0.014f}, pad_dark, mat::Trim);
    for (const float py : {-0.022f, 0.022f}) {
        mb.tube({x_sign * (r_out - 0.001f), py, s * rot_mid_z}, {0, 0, 1}, {1, 0, 0}, 0.0028f,
                0.016f, 8, silver, mat::Chrome);
    }
    return mb.verts;
}

std::vector<Vertex> build_shadow_quad(float hl, float hw) {
    MeshBuilder mb;
    const float y = 0.016f;
    // uv in [-1, 1] packed into the colour's rg; the shader shapes a multi-lobe 4-tire shadow.
    mb.vertex({-hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({-hl, y, hw}, {0, 1, 0}, {-1, 1, 0}, mat::Shadow);
    mb.vertex({hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({-hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({hl, y, -hw}, {0, 1, 0}, {1, -1, 0}, mat::Shadow);
    return mb.verts;
}

}  // namespace gfx
