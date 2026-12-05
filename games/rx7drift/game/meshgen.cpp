#include "meshgen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr float kPiF = 3.14159265358979f;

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

}  // namespace gfx
