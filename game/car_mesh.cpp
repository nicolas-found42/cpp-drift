// car_mesh.cpp — the Mazda RX-7 FD3S as the game draws it: the owner's '95
// wireframe (car_mesh_data.hpp, baked by tools/glb_bake.py: shell, glass, lamps, bumpers,
// RHD-mirrored interior, suspension) with the photo-calibrated Spirit R fender badges, nose
// emblem and JDM front plate, procedural 17" Spirit R BBS 8-Y-spoke wheels, 314 mm
// cross-drilled rotors, 4-piston calipers, and the underbody shadow quad.
#include "meshgen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "car_mesh_data.hpp"
#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr float kPiF = 3.14159265358979f;

float mixf(float a, float b, float t) { return a + (b - a) * t; }

// The baked wireframe must agree with the constants the rest of the game compiles against.
static_assert(baked::kMatPaint == static_cast<int>(mat::Paint));
static_assert(baked::kMatGlass == static_cast<int>(mat::Glass));
static_assert(baked::kMatTaillight == static_cast<int>(mat::Taillight));
static_assert(baked::kMatHeadLamp == static_cast<int>(mat::HeadLamp));
static_assert(baked::kMatTrim == static_cast<int>(mat::Trim));
static_assert(baked::kWheelbase > 2.4249f && baked::kWheelbase < 2.4251f);
static_assert(kHeadlightHingeZ == baked::kPodHinge[2]);
static_assert(kHeadlightHingeX > baked::kPodHinge[0] && kHeadlightHingeY < baked::kPodHinge[1]);
static_assert(kCarNoseX == baked::kBoundsMax[0] && kCarTailX == baked::kBoundsMin[0]);
constexpr bool exhaust_tips_match() {
    if (baked::kExhaustTipCount != kExhaustTipCount) return false;
    for (int i = 0; i < kExhaustTipCount; ++i) {
        for (int k = 0; k < 3; ++k) {
            if (kExhaustTips[i][k] != baked::kExhaustTips[i][k]) return false;
        }
    }
    return true;
}
static_assert(exhaust_tips_match());

/// Donor GLB untextured alpha-cutout sticker quads (front nose emblem, rear center emblem,
/// rear right RX-7 bar, and blank rear license plate). Stripping them lets sculpted 3D chrome
/// emblems and matching JDM plates sit directly on the painted shell without blank rectangles.
bool is_donor_placeholder_decal(const baked::Vertex& v) {
    const float x = 0.001f * static_cast<float>(v.x);
    const float y = 0.001f * static_cast<float>(v.y);
    const float z = 0.001f * static_cast<float>(v.z);
    if (v.mat == static_cast<int>(mat::Chrome)) {
        const bool front_emblem = (x > 1.88f && y > 0.49f && y < 0.55f && std::abs(z) < 0.045f);
        const bool rear_emblem = (x < -2.05f && y > 0.68f && y < 0.77f && std::abs(z) < 0.045f);
        const bool rear_rx7 = (x < -2.05f && y > 0.68f && y < 0.73f && z > 0.25f && z < 0.40f);
        if (front_emblem || rear_emblem || rear_rx7) return true;
    }
    if (v.mat == static_cast<int>(mat::GlossTrim)) {
        if (x < -2.15f && y > 0.32f && y < 0.50f && std::abs(z) < 0.16f) return true;
    }
    return false;
}

Vertex unpack_baked_vertex(const baked::Vertex& b, float s, bool is_body) {
    Vertex v{0.001f * static_cast<float>(b.x), 0.001f * static_cast<float>(b.y),
             s * 0.001f * static_cast<float>(b.z), b.nx, b.ny, s * b.nz,
             b.r / 255.0f, b.g / 255.0f, b.b / 255.0f, static_cast<float>(b.mat)};
    // Donor interior gauges/console carry Emissive (mat=3), which renders as a bright orange-yellow
    // slab through the windows; remap body-interior emissives to dark matte charcoal cabin trim.
    if (is_body && b.mat == static_cast<int>(mat::Emissive)) {
        v.r = 0.034f;
        v.g = 0.036f;
        v.b = 0.042f;
        v.mat = mat::Trim;
    }
    return v;
}

template <std::size_t N, std::size_t M>
IndexedMesh unpack_indexed(const baked::Vertex (&verts)[N], const std::uint32_t (&indices)[M],
                           bool mirror_z, bool strip_body_decals = false) {
    IndexedMesh out;
    out.vertices.reserve(N);
    const float s = mirror_z ? -1.0f : 1.0f;
    for (const baked::Vertex& b : verts) {
        out.vertices.push_back(unpack_baked_vertex(b, s, strip_body_decals));
    }
    out.indices.reserve(M);
    for (std::size_t i = 0; i < M; i += 3) {
        const std::uint32_t i0 = indices[i];
        const std::uint32_t i1 = indices[mirror_z ? i + 2 : i + 1];
        const std::uint32_t i2 = indices[mirror_z ? i + 1 : i + 2];
        if (strip_body_decals && is_donor_placeholder_decal(verts[i0]) &&
            is_donor_placeholder_decal(verts[i1]) && is_donor_placeholder_decal(verts[i2])) {
            continue;
        }
        out.indices.push_back(i0);
        out.indices.push_back(i1);
        out.indices.push_back(i2);
    }
    return out;
}

/// Baked millimetres and normals -> the renderer's triangle soup. `mirror_z` reflects the
/// mesh across the centre plane (the right-hand pod becomes the left one) and flips winding.
template <std::size_t N, std::size_t M>
std::vector<Vertex> unpack(const baked::Vertex (&verts)[N], const std::uint32_t (&indices)[M],
                           bool mirror_z, bool strip_body_decals = false) {
    std::vector<Vertex> out;
    out.reserve(M);
    const float s = mirror_z ? -1.0f : 1.0f;
    for (std::size_t i = 0; i < M; i += 3) {
        const std::uint32_t tri[3] = {indices[i], indices[mirror_z ? i + 2 : i + 1],
                                      indices[mirror_z ? i + 1 : i + 2]};
        if (strip_body_decals && is_donor_placeholder_decal(verts[tri[0]]) &&
            is_donor_placeholder_decal(verts[tri[1]]) && is_donor_placeholder_decal(verts[tri[2]])) {
            continue;
        }
        for (const std::uint32_t v : tri) {
            out.push_back(unpack_baked_vertex(verts[v], s, strip_body_decals));
        }
    }
    return out;
}

/// Re-centres baked pod vertices from the donor's top-rear seam origin (`baked::kPodHinge`)
/// onto the internal bucket pivot (`kHeadlightHinge*`), preserving the exact closed-state
/// flush fit while keeping the lower bezel and side cheeks grounded as the pod rotates open.
void recenter_headlight_pod(std::vector<Vertex>& verts, bool right_side) {
    const float dx = baked::kPodHinge[0] - kHeadlightHingeX;
    const float dy = baked::kPodHinge[1] - kHeadlightHingeY;
    const float dz = (right_side ? 1.0f : -1.0f) * (baked::kPodHinge[2] - kHeadlightHingeZ);
    for (Vertex& v : verts) {
        v.px += dx;
        v.py += dy;
        v.pz += dz;
    }
}

/// Largest |z| among the baked paint vertices within 50 mm of (x, y) on the given side
/// (side = +1 right, -1 left). The donor's fender there is coarser than the badge, so this
/// returns the surface the badge is meant to sit on, not a neighbour panel.
float baked_fender_z(float x, float y, float side) {
    float best = 0.0f;
    for (const baked::Vertex& v : baked::kBody) {
        if (v.mat != baked::kMatPaint) continue;
        const float px = 0.001f * static_cast<float>(v.x);
        const float py = 0.001f * static_cast<float>(v.y);
        const float pz = side * 0.001f * static_cast<float>(v.z);
        if (pz <= 0.0f) continue;
        if (std::abs(px - x) > 0.05f || std::abs(py - y) > 0.05f) continue;
        best = std::max(best, pz);
    }
    return best;
}

/// Largest baked paint x inside the plate's footprint: the bumper's most forward panel.
float baked_nose_x(float half_height, float half_width) {
    constexpr float kPlateY = 0.362f;
    float best = 0.0f;
    for (const baked::Vertex& v : baked::kBody) {
        if (v.mat != baked::kMatPaint) continue;
        const float px = 0.001f * static_cast<float>(v.x);
        const float py = 0.001f * static_cast<float>(v.y);
        const float pz = 0.001f * static_cast<float>(v.z);
        if (py < kPlateY - half_height || py > kPlateY + half_height) continue;
        if (std::abs(pz) > half_width + 0.02f) continue;
        best = std::max(best, px);
    }
    return best;
}

/// Spirit R rotor-shaped fender badge, 68 x 64 mm, 4 mm proud of the paint at the photo's
/// centre (585-627 mm aft of the front axle, 565-572 mm up: reference catalogue Q1). The
/// right-hand badge is built unmirrored and the left one mirrored across the centre plane.
void add_spirit_r_badge(MeshBuilder& mb, float side) {
    constexpr float kBadgeX = 0.595f, kBadgeY = 0.572f;
    const float surface = baked_fender_z(kBadgeX, kBadgeY, side);
    if (surface <= 0.0f) return;
    const float z = side * (surface + 0.004f);
    const V3 normal = normalize(V3{0.0f, 0.08f, side});
    const V3 outward{0.0f, 0.0f, side};
    const V3 right{side, 0.0f, 0.0f};
    const auto outline = [](float t) -> std::pair<float, float> {
        // t in [0, 1) walks the rotor outline: right flank down to the tip, up the left flank,
        // across the convex top.
        constexpr float hw = 0.034f, top = 0.0277f, tip = -0.0363f, shoulder = 0.0083f;
        const float u = t * 3.0f;
        if (u < 1.0f) {
            const float a = u;
            return {hw * (1.0f - a * a * a), mixf(top - shoulder, tip, a)};
        }
        if (u < 2.0f) {
            const float a = 2.0f - u;
            return {-hw * (1.0f - a * a * a), mixf(top - shoulder, tip, a)};
        }
        const float a = (u - 2.0f) * kPiF;
        const float c = -std::cos(a);
        return {hw * c, top - shoulder * (1.0f - std::sqrt(std::max(1.0f - c * c, 0.0f)))};
    };
    const V3 centre{kBadgeX, kBadgeY, z};
    const auto lifted = [&](float lift) { return centre + outward * lift; };
    constexpr int kSegments = 36;
    for (int pass = 0; pass < 2; ++pass) {
        const float scale = (pass == 0) ? 1.0f : 0.88f;
        const V3 c = lifted((pass == 0) ? 0.0f : 0.0010f);
        const Color col = (pass == 0) ? Color{0.78f, 0.79f, 0.82f} : Color{0.014f, 0.012f, 0.014f};
        const float m = (pass == 0) ? mat::Chrome : mat::Trim;
        for (int k = 0; k < kSegments; ++k) {
            const auto [ax, ay] = outline(static_cast<float>(k) / kSegments);
            const auto [bx, by] = outline(static_cast<float>(k + 1) / kSegments);
            const V3 a{c.x + ax * scale, c.y + ay * scale, c.z};
            const V3 b{c.x + bx * scale, c.y + by * scale, c.z};
            if (length(cross(a - c, b - c)) < 1e-9f) continue;
            mb.tri(c, a, b, normal, col, m);
        }
    }
    const Color red{0.72f, 0.035f, 0.035f};
    const Color white{0.90f, 0.90f, 0.88f};
    const Color silver{0.78f, 0.79f, 0.82f};
    mb.annulus(lifted(0.0016f) + V3{0.0f, -0.0035f, 0.0f}, outward, right, 0.0210f, 0.0227f,
               40, red, mat::Matte);
    const auto centred_text = [&](const char* str, float px, V3 up, float dy, Color col) {
        const float w = static_cast<float>(font::text_width(str)) * px;
        const float lean = up.x * side * 3.5f * px;
        const V3 origin = lifted(0.0018f) + right * (-0.5f * w - lean) + V3{0.0f, dy, 0.0f};
        mb.text(str, origin, right, up, px, col, mat::Matte);
    };
    centred_text("SPIRIT", 0.00092f, {0.0f, 1.0f, 0.0f}, 0.0080f, white);
    centred_text("R", 0.0059f, {side * 0.14f, 0.47f, 0.0f}, -0.0120f, silver);
    centred_text("RX-7", 0.00089f, {0.0f, 1.0f, 0.0f}, -0.0205f, white);
}

/// Sculpted 3D beveled-chrome bar primitive: two crowned top facets tilted perpendicular to the
/// stroke catch bright overhead specular highlights from any viewing angle instead of reflecting
/// a single dark wall. Zero-length strokes are skipped safely.
void add_beveled_bar(MeshBuilder& mb, const auto& pt_fn, V3 normal, V3 across, V3 up,
                     float u0, float v0, float u1, float v1, float hw, float h0, float h1,
                     Color col, float mat_id, Color shadow_col = {0.0f, 0.0f, 0.0f},
                     bool add_shadow = false) {
    const float du = u1 - u0;
    const float dv = v1 - v0;
    const float len = std::sqrt(du * du + dv * dv);
    if (len < 1e-6f) return;
    const float pu = -dv / len;
    const float pv = du / len;
    const V3 perp = normalize(across * pu + up * pv);
    const V3 tang = normalize(across * (du / len) + up * (dv / len));
    const float hm = h0 + 0.62f * (h1 - h0);  // bevel shoulder height

    // Left outer, center ridge, right outer along the stroke.
    const V3 l0_b = pt_fn(u0 + pu * hw, v0 + pv * hw, h0);
    const V3 r0_b = pt_fn(u0 - pu * hw, v0 - pv * hw, h0);
    const V3 l1_b = pt_fn(u1 + pu * hw, v1 + pv * hw, h0);
    const V3 r1_b = pt_fn(u1 - pu * hw, v1 - pv * hw, h0);
    const V3 l0_m = pt_fn(u0 + pu * hw, v0 + pv * hw, hm);
    const V3 r0_m = pt_fn(u0 - pu * hw, v0 - pv * hw, hm);
    const V3 l1_m = pt_fn(u1 + pu * hw, v1 + pv * hw, hm);
    const V3 r1_m = pt_fn(u1 - pu * hw, v1 - pv * hw, hm);
    const V3 c0_t = pt_fn(u0, v0, h1);
    const V3 c1_t = pt_fn(u1, v1, h1);

    const V3 nl_top = normalize(normal + perp * 0.68f + up * 0.22f);
    const V3 nr_top = normalize(normal - perp * 0.68f + up * 0.22f);
    const V3 n_end0 = normalize(normal - tang * 0.60f);
    const V3 n_end1 = normalize(normal + tang * 0.60f);

    auto emit_quad_n = [&](V3 a, V3 b, V3 c, V3 d, V3 n, Color cc, float mm) {
        if (length(cross(b - a, c - a)) > 1e-10f) {
            mb.vertex(a, n, cc, mm);
            mb.vertex(b, n, cc, mm);
            mb.vertex(c, n, cc, mm);
        }
        if (length(cross(c - a, d - a)) > 1e-10f) {
            mb.vertex(a, n, cc, mm);
            mb.vertex(c, n, cc, mm);
            mb.vertex(d, n, cc, mm);
        }
    };
    // Crowned two-slope metallic front face.
    emit_quad_n(l0_m, c0_t, c1_t, l1_m, nl_top, col, mat_id);
    emit_quad_n(c0_t, r0_m, r1_m, c1_t, nr_top, col, mat_id);
    // Side walls.
    emit_quad_n(l0_b, l0_m, l1_m, l1_b, perp, col, mat_id);
    emit_quad_n(r0_m, r0_b, r1_b, r1_m, -perp, col, mat_id);
    // End caps (beveled triangular crowns + side strip).
    if (length(cross(r0_m - l0_m, c0_t - l0_m)) > 1e-10f) {
        mb.vertex(l0_m, n_end0, col, mat_id);
        mb.vertex(r0_m, n_end0, col, mat_id);
        mb.vertex(c0_t, n_end0, col, mat_id);
    }
    if (length(cross(c1_t - l1_m, r1_m - l1_m)) > 1e-10f) {
        mb.vertex(l1_m, n_end1, col, mat_id);
        mb.vertex(c1_t, n_end1, col, mat_id);
        mb.vertex(r1_m, n_end1, col, mat_id);
    }
    if (add_shadow) {
        const float sw = hw * 1.18f;
        emit_quad_n(pt_fn(u0 + pu * sw, v0 + pv * sw, h0),
                    pt_fn(u0 - pu * sw, v0 - pv * sw, h0),
                    pt_fn(u1 - pu * sw, v1 - pv * sw, h0),
                    pt_fn(u1 + pu * sw, v1 + pv * sw, h0), normal, shadow_col, mat::Trim);
    }
}

/// Sculpted 3D domed-chrome 1995 Mazda "eternal flame" oval emblem seated directly on body paint
/// (zero blank black backing sticker; crowned chrome bevel catches overhead garage reflections).
void add_mazda_flame_emblem(MeshBuilder& mb, V3 centre, V3 across, V3 up, V3 normal,
                            float a, float b, float rim, float lift_base, float depth) {
    constexpr int kSegments = 48;
    const Color chrome{0.96f, 0.97f, 0.99f};
    const Color shadow_trim{0.022f, 0.024f, 0.028f};
    const auto pt = [&](float u, float v, float h) {
        return centre + across * u + up * v + normal * h;
    };
    const auto add_ring_crowned = [&](float oa, float ob, float ia, float ib, float h0, float h1,
                                      bool with_shadow) {
        const float ma = 0.5f * (oa + ia);
        const float mb_r = 0.5f * (ob + ib);
        const float hm = h0 + 0.55f * (h1 - h0);
        for (int k = 0; k < kSegments; ++k) {
            const float a0 = 2.0f * kPiF * static_cast<float>(k) / kSegments;
            const float a1 = 2.0f * kPiF * static_cast<float>(k + 1) / kSegments;
            const float c0 = std::cos(a0), s0 = std::sin(a0);
            const float c1 = std::cos(a1), s1 = std::sin(a1);
            const V3 r0 = normalize(across * (c0 / oa) + up * (s0 / ob));
            const V3 r1 = normalize(across * (c1 / oa) + up * (s1 / ob));
            const V3 n_out0 = normalize(normal + r0 * 0.58f);
            const V3 n_out1 = normalize(normal + r1 * 0.58f);
            const V3 n_in0 = normalize(normal - r0 * 0.58f);
            const V3 n_in1 = normalize(normal - r1 * 0.58f);

            const V3 o0_m = pt(oa * c0, ob * s0, hm), o1_m = pt(oa * c1, ob * s1, hm);
            const V3 m0_t = pt(ma * c0, mb_r * s0, h1), m1_t = pt(ma * c1, mb_r * s1, h1);
            const V3 i0_m = pt(ia * c0, ib * s0, hm), i1_m = pt(ia * c1, ib * s1, hm);
            const V3 o0_b = pt(oa * c0, ob * s0, h0), o1_b = pt(oa * c1, ob * s1, h0);
            const V3 i0_b = pt(ia * c0, ib * s0, h0), i1_b = pt(ia * c1, ib * s1, h0);

            // Outer bevel slope (outer shoulder -> central chrome crown ridge).
            mb.vertex(o0_m, n_out0, chrome, mat::Chrome);
            mb.vertex(o1_m, n_out1, chrome, mat::Chrome);
            mb.vertex(m1_t, n_out1, chrome, mat::Chrome);
            mb.vertex(o0_m, n_out0, chrome, mat::Chrome);
            mb.vertex(m1_t, n_out1, chrome, mat::Chrome);
            mb.vertex(m0_t, n_out0, chrome, mat::Chrome);

            // Inner bevel slope (central crown ridge -> inner shoulder).
            mb.vertex(m0_t, n_in0, chrome, mat::Chrome);
            mb.vertex(m1_t, n_in1, chrome, mat::Chrome);
            mb.vertex(i1_m, n_in1, chrome, mat::Chrome);
            mb.vertex(m0_t, n_in0, chrome, mat::Chrome);
            mb.vertex(i1_m, n_in1, chrome, mat::Chrome);
            mb.vertex(i0_m, n_in0, chrome, mat::Chrome);

            // Extruded outer & inner chrome walls + optional dark shadow base ring.
            mb.quad(o0_b, o1_b, o1_m, o0_m, chrome, mat::Chrome);
            mb.quad(i1_b, i0_b, i0_m, i1_m, chrome, mat::Chrome);
            if (with_shadow) {
                mb.quad(o0_b, o1_b, i1_b, i0_b, shadow_trim, mat::Trim);
            }
        }
    };

    // 1. Outer elliptical crowned chrome bezel ring.
    add_ring_crowned(a, b, a - rim, b - rim * 0.88f, lift_base, lift_base + depth, true);
    // 2. Inner 1995 Mazda eternal-flame ring ("rotor jewel" upper circle + sculpted teardrop neck).
    const float flame_a = a * 0.45f;
    const float flame_b = b * 0.56f;
    const float flame_rim = rim * 0.86f;
    const float flame_cy = b * 0.14f;
    const auto pt_flame = [&](float u, float v, float h) {
        return pt(u, flame_cy + v, h);
    };
    const float ma = flame_a - 0.5f * flame_rim;
    const float mb_r = flame_b - 0.5f * flame_rim;
    const float h0 = lift_base, h1 = lift_base + depth, hm = h0 + 0.55f * depth;
    for (int k = 0; k < kSegments; ++k) {
        const float a0 = 2.0f * kPiF * static_cast<float>(k) / kSegments;
        const float a1 = 2.0f * kPiF * static_cast<float>(k + 1) / kSegments;
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float c1 = std::cos(a1), s1 = std::sin(a1);
        const V3 r0 = normalize(across * (c0 / flame_a) + up * (s0 / flame_b));
        const V3 r1 = normalize(across * (c1 / flame_a) + up * (s1 / flame_b));
        const V3 n_out0 = normalize(normal + r0 * 0.58f), n_out1 = normalize(normal + r1 * 0.58f);
        const V3 n_in0 = normalize(normal - r0 * 0.58f), n_in1 = normalize(normal - r1 * 0.58f);
        const V3 o0_m = pt_flame(flame_a * c0, flame_b * s0, hm);
        const V3 o1_m = pt_flame(flame_a * c1, flame_b * s1, hm);
        const V3 m0_t = pt_flame(ma * c0, mb_r * s0, h1);
        const V3 m1_t = pt_flame(ma * c1, mb_r * s1, h1);
        const V3 i0_m = pt_flame((flame_a - flame_rim) * c0, (flame_b - flame_rim) * s0, hm);
        const V3 i1_m = pt_flame((flame_a - flame_rim) * c1, (flame_b - flame_rim) * s1, hm);
        const V3 o0_b = pt_flame(flame_a * c0, flame_b * s0, h0);
        const V3 o1_b = pt_flame(flame_a * c1, flame_b * s1, h0);
        mb.vertex(o0_m, n_out0, chrome, mat::Chrome);
        mb.vertex(o1_m, n_out1, chrome, mat::Chrome);
        mb.vertex(m1_t, n_out1, chrome, mat::Chrome);
        mb.vertex(o0_m, n_out0, chrome, mat::Chrome);
        mb.vertex(m1_t, n_out1, chrome, mat::Chrome);
        mb.vertex(m0_t, n_out0, chrome, mat::Chrome);
        mb.vertex(m0_t, n_in0, chrome, mat::Chrome);
        mb.vertex(m1_t, n_in1, chrome, mat::Chrome);
        mb.vertex(i1_m, n_in1, chrome, mat::Chrome);
        mb.vertex(m0_t, n_in0, chrome, mat::Chrome);
        mb.vertex(i1_m, n_in1, chrome, mat::Chrome);
        mb.vertex(i0_m, n_in0, chrome, mat::Chrome);
        mb.quad(o0_b, o1_b, o1_m, o0_m, chrome, mat::Chrome);
    }
    // Crowned teardrop legs anchoring the flame cleanly to the bottom rim of the oval.
    add_beveled_bar(mb, pt, normal, across, up, -flame_a * 0.62f, flame_cy - flame_b * 0.68f,
                    -a * 0.16f, -b + rim * 0.55f, rim * 0.46f, h0, h1, chrome, mat::Chrome);
    add_beveled_bar(mb, pt, normal, across, up, flame_a * 0.62f, flame_cy - flame_b * 0.68f,
                    a * 0.16f, -b + rim * 0.55f, rim * 0.46f, h0, h1, chrome, mat::Chrome);
    add_beveled_bar(mb, pt, normal, across, up, -a * 0.18f, -b + rim * 0.70f,
                    a * 0.18f, -b + rim * 0.70f, rim * 0.40f, h0, h1, chrome, mat::Chrome);
}

/// 1995 front nose Mazda emblem: sits cleanly proud directly on the painted nose contour.
void add_mazda_emblem(MeshBuilder& mb) {
    const V3 normal = normalize(V3{0.673f, 0.740f, 0.0f});
    const V3 up = normalize(V3{-0.740f, 0.673f, 0.0f});
    const V3 across{0.0f, 0.0f, 1.0f};
    const V3 centre{1.9255f, 0.5130f, 0.0f};
    add_mazda_flame_emblem(mb, centre, across, up, normal, 0.0365f, 0.0225f, 0.0048f, 0.0012f,
                           0.0032f);
}

/// Smooth vector-stroked automotive lettering for `RX-7`, `mazda`, and stamped JDM plates
/// (`330` / `FD3S`) — zero blocky dot-matrix stair-stepping on close-up macro views.
void add_vector_glyph(MeshBuilder& mb, const auto& pt_fn, V3 normal, V3 right, V3 up, char ch,
                      float ox, float oy, float gw, float gh, float hw, float h0, float h1,
                      Color col, float mat_id, bool beveled_3d, Color shadow_col = {0.0f, 0.0f, 0.0f}) {
    const auto seg = [&](float x0, float y0, float x1, float y1) {
        const float u0 = ox + x0 * gw, v0 = oy + y0 * gh;
        const float u1 = ox + x1 * gw, v1 = oy + y1 * gh;
        if (beveled_3d) {
            add_beveled_bar(mb, pt_fn, normal, right, up, u0, v0, u1, v1, hw, h0, h1, col, mat_id,
                            shadow_col, true);
        } else {
            const float du = u1 - u0, dv = v1 - v0;
            const float len = std::sqrt(du * du + dv * dv);
            if (len < 1e-6f) return;
            // Extend each flat stroke by hw at both ends for clean mitered corners.
            const float tx = du / len * hw * 0.72f, ty = dv / len * hw * 0.72f;
            const float px = -dv / len * hw, py = du / len * hw;
            const V3 a = pt_fn(u0 - tx + px, v0 - ty + py, h1);
            const V3 b = pt_fn(u0 - tx - px, v0 - ty - py, h1);
            const V3 c = pt_fn(u1 + tx - px, v1 + ty - py, h1);
            const V3 d = pt_fn(u1 + tx + px, v1 + ty + py, h1);
            mb.vertex(a, normal, col, mat_id);
            mb.vertex(b, normal, col, mat_id);
            mb.vertex(c, normal, col, mat_id);
            mb.vertex(a, normal, col, mat_id);
            mb.vertex(c, normal, col, mat_id);
            mb.vertex(d, normal, col, mat_id);
        }
    };
    switch (ch) {
        case 'R':
            seg(0.06f, 0.04f, 0.06f, 0.96f);
            seg(0.06f, 0.96f, 0.76f, 0.96f);
            seg(0.76f, 0.96f, 0.92f, 0.80f);
            seg(0.92f, 0.80f, 0.92f, 0.64f);
            seg(0.92f, 0.64f, 0.76f, 0.50f);
            seg(0.76f, 0.50f, 0.06f, 0.50f);
            seg(0.56f, 0.50f, 0.94f, 0.04f);
            break;
        case 'X':
            seg(0.06f, 0.96f, 0.94f, 0.04f);
            seg(0.94f, 0.96f, 0.06f, 0.04f);
            break;
        case '-':
            seg(0.16f, 0.50f, 0.84f, 0.50f);
            break;
        case '7':
            seg(0.08f, 0.96f, 0.94f, 0.96f);
            seg(0.94f, 0.96f, 0.34f, 0.04f);
            break;
        case 'F':
            seg(0.10f, 0.04f, 0.10f, 0.96f);
            seg(0.10f, 0.96f, 0.92f, 0.96f);
            seg(0.10f, 0.52f, 0.78f, 0.52f);
            break;
        case 'D':
            seg(0.10f, 0.04f, 0.10f, 0.96f);
            seg(0.10f, 0.96f, 0.64f, 0.96f);
            seg(0.64f, 0.96f, 0.90f, 0.76f);
            seg(0.90f, 0.76f, 0.90f, 0.24f);
            seg(0.90f, 0.24f, 0.64f, 0.04f);
            seg(0.64f, 0.04f, 0.10f, 0.04f);
            break;
        case '3':
            seg(0.12f, 0.84f, 0.28f, 0.96f);
            seg(0.28f, 0.96f, 0.74f, 0.96f);
            seg(0.74f, 0.96f, 0.90f, 0.82f);
            seg(0.90f, 0.82f, 0.90f, 0.64f);
            seg(0.90f, 0.64f, 0.72f, 0.52f);
            seg(0.72f, 0.52f, 0.36f, 0.52f);
            seg(0.72f, 0.52f, 0.92f, 0.38f);
            seg(0.92f, 0.38f, 0.92f, 0.18f);
            seg(0.92f, 0.18f, 0.74f, 0.04f);
            seg(0.74f, 0.04f, 0.26f, 0.04f);
            seg(0.26f, 0.04f, 0.10f, 0.18f);
            break;
        case '0':
            seg(0.28f, 0.96f, 0.72f, 0.96f);
            seg(0.72f, 0.96f, 0.90f, 0.78f);
            seg(0.90f, 0.78f, 0.90f, 0.22f);
            seg(0.90f, 0.22f, 0.72f, 0.04f);
            seg(0.72f, 0.04f, 0.28f, 0.04f);
            seg(0.28f, 0.04f, 0.10f, 0.22f);
            seg(0.10f, 0.22f, 0.10f, 0.78f);
            seg(0.10f, 0.78f, 0.28f, 0.96f);
            break;
        case 'S':
            seg(0.88f, 0.84f, 0.72f, 0.96f);
            seg(0.72f, 0.96f, 0.28f, 0.96f);
            seg(0.28f, 0.96f, 0.12f, 0.82f);
            seg(0.12f, 0.82f, 0.12f, 0.64f);
            seg(0.12f, 0.64f, 0.28f, 0.53f);
            seg(0.28f, 0.53f, 0.74f, 0.47f);
            seg(0.74f, 0.47f, 0.90f, 0.34f);
            seg(0.90f, 0.34f, 0.90f, 0.18f);
            seg(0.90f, 0.18f, 0.74f, 0.04f);
            seg(0.74f, 0.04f, 0.26f, 0.04f);
            seg(0.26f, 0.04f, 0.10f, 0.16f);
            break;
        case 'm':
            seg(0.04f, 0.04f, 0.04f, 0.94f);
            seg(0.04f, 0.94f, 0.48f, 0.94f);
            seg(0.48f, 0.94f, 0.48f, 0.04f);
            seg(0.48f, 0.94f, 0.94f, 0.94f);
            seg(0.94f, 0.94f, 0.94f, 0.04f);
            break;
        case 'a':
            seg(0.12f, 0.94f, 0.86f, 0.94f);
            seg(0.86f, 0.94f, 0.86f, 0.04f);
            seg(0.86f, 0.52f, 0.14f, 0.52f);
            seg(0.14f, 0.52f, 0.14f, 0.04f);
            seg(0.14f, 0.04f, 0.86f, 0.04f);
            break;
        case 'z':
            seg(0.08f, 0.94f, 0.92f, 0.94f);
            seg(0.92f, 0.94f, 0.08f, 0.04f);
            seg(0.08f, 0.04f, 0.92f, 0.04f);
            break;
        case 'd':
            seg(0.88f, 1.12f, 0.88f, 0.04f);
            seg(0.88f, 0.94f, 0.16f, 0.94f);
            seg(0.16f, 0.94f, 0.16f, 0.04f);
            seg(0.16f, 0.04f, 0.88f, 0.04f);
            break;
        default:
            break;
    }
}

/// 1995 rear deck emblems: center domed-chrome Mazda eternal-flame oval above the trunk keyhole
/// plus crisp beveled 3D chrome `RX-7` and lowercase `mazda` badges (`rx7_95_200.jpg`).
void add_rear_badges(MeshBuilder& mb) {
    // Center emblem directly on the rear paint at (-2.116, 0.730, 0).
    add_mazda_flame_emblem(mb, {-2.1160f, 0.7300f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f},
                           {-1.0f, 0.0f, 0.0f}, 0.0355f, 0.0235f, 0.0046f, 0.0010f, 0.0030f);

    // Right rear `RX-7` + `mazda` beveled chrome badges following the curved rear deck.
    const V3 right = normalize(V3{0.145f, 0.0f, 0.989f});
    const V3 up{0.0f, 1.0f, 0.0f};
    const V3 normal = normalize(cross(right, up));  // (-0.989, 0, +0.145)
    const Color chrome{0.96f, 0.97f, 0.99f};
    const Color badge_shadow{0.022f, 0.024f, 0.028f};
    const V3 anchor{-2.0890f, 0.7060f, 0.3220f};
    const auto pt = [&](float u, float v, float h) {
        return anchor + right * u + up * v + normal * h;
    };

    // Bold wide 1995 `RX-7` badge (88 mm wide x 17.5 mm tall).
    struct GlyphSpec {
        char ch;
        float w;
        float gap;
    };
    const std::array<GlyphSpec, 4> rx7{{{'R', 0.024f, 0.004f},
                                        {'X', 0.023f, 0.002f},
                                        {'-', 0.011f, 0.002f},
                                        {'7', 0.021f, 0.0f}}};
    float total_rx7 = 0.0f;
    for (const auto& g : rx7) total_rx7 += g.w + g.gap;
    float cur = -0.5f * total_rx7;
    for (const auto& g : rx7) {
        add_vector_glyph(mb, pt, normal, right, up, g.ch, cur, -0.0035f, g.w, 0.0175f, 0.0021f,
                         0.0010f, 0.0038f, chrome, mat::Chrome, true, badge_shadow);
        cur += g.w + g.gap;
    }

    // Lowercase `mazda` right-aligned directly underneath `X-7`, matching `rx7_95_200.jpg`.
    const std::array<GlyphSpec, 5> mazda{{{'m', 0.0125f, 0.0022f},
                                          {'a', 0.0098f, 0.0022f},
                                          {'z', 0.0092f, 0.0022f},
                                          {'d', 0.0098f, 0.0022f},
                                          {'a', 0.0098f, 0.0f}}};
    float total_mazda = 0.0f;
    for (const auto& g : mazda) total_mazda += g.w + g.gap;
    cur = 0.5f * total_rx7 - total_mazda;
    for (const auto& g : mazda) {
        add_vector_glyph(mb, pt, normal, right, up, g.ch, cur, -0.0195f, g.w, 0.0095f, 0.0013f,
                         0.0010f, 0.0032f, chrome, mat::Chrome, true, badge_shadow);
        cur += g.w + g.gap;
    }
}

/// Domed chrome fastener / JDM aluminum seal cap that catches overhead garage reflections.
void add_domed_fastener(MeshBuilder& mb, V3 centre, V3 normal, V3 right, float radius, float height,
                        Color col) {
    const V3 up = normalize(cross(normal, right));
    constexpr int kSeg = 14;
    const V3 apex = centre + normal * height;
    const V3 rim_c = centre + normal * (height * 0.45f);
    for (int k = 0; k < kSeg; ++k) {
        const float a0 = 2.0f * kPiF * static_cast<float>(k) / kSeg;
        const float a1 = 2.0f * kPiF * static_cast<float>(k + 1) / kSeg;
        const V3 d0 = right * std::cos(a0) + up * std::sin(a0);
        const V3 d1 = right * std::cos(a1) + up * std::sin(a1);
        const V3 b0 = centre + d0 * radius, b1 = centre + d1 * radius;
        const V3 m0 = rim_c + d0 * radius, m1 = rim_c + d1 * radius;
        mb.quad(b0, b1, m1, m0, col, mat::Chrome);
        const V3 n0 = normalize(normal + d0 * 0.65f);
        const V3 n1 = normalize(normal + d1 * 0.65f);
        mb.vertex(m0, n0, col, mat::Chrome);
        mb.vertex(m1, n1, col, mat::Chrome);
        mb.vertex(apex, normal, col, mat::Chrome);
    }
}

/// JDM 330 x 165 mm front plate on a slim tapered body-coloured plinth hugging the curved nose,
/// centred under the emblem and 8 mm proud of the nose, with vector-stroked green lettering.
void add_front_plate(MeshBuilder& mb) {
    constexpr float kPlateY = 0.362f, kPlateHalfH = 0.0825f, kPlateHalfW = 0.165f;
    const float nose = baked_nose_x(kPlateHalfH, kPlateHalfW);
    if (nose <= 0.0f) return;
    const float x_pl = nose + 0.008f;

    // Slim tapered plinth hugging the elliptical bumper contour (no boxy horizontal shelf).
    const float x_front = x_pl - 0.0045f;
    const float x_back_c = x_pl - 0.036f;
    const float x_back_e = x_pl - 0.064f;
    const float pw = 0.166f, ph = 0.0835f;
    const float bw = 0.150f, bh_top = 0.068f, bh_bot = 0.056f;
    const Color paint_col{1.0f, 1.0f, 1.0f};
    const V3 fl_t{x_front, kPlateY + ph, -pw}, fr_t{x_front, kPlateY + ph, pw};
    const V3 fl_b{x_front, kPlateY - ph, -pw}, fr_b{x_front, kPlateY - ph, pw};
    const V3 bl_t{x_back_e, kPlateY + bh_top, -bw}, br_t{x_back_e, kPlateY + bh_top, bw};
    const V3 bl_b{x_back_e, kPlateY - bh_bot, -bw}, br_b{x_back_e, kPlateY - bh_bot, bw};
    const V3 bm_t{x_back_c, kPlateY + bh_top, 0.0f}, bm_b{x_back_c, kPlateY - bh_bot, 0.0f};
    const V3 fm_t{x_front, kPlateY + ph, 0.0f}, fm_b{x_front, kPlateY - ph, 0.0f};
    mb.quad(fl_t, fm_t, bm_t, bl_t, paint_col, mat::Paint);
    mb.quad(fm_t, fr_t, br_t, bm_t, paint_col, mat::Paint);
    mb.quad(fl_b, bl_b, bm_b, fm_b, paint_col, mat::Paint);
    mb.quad(fm_b, bm_b, br_b, fr_b, paint_col, mat::Paint);
    mb.quad(fl_b, fl_t, bl_t, bl_b, paint_col, mat::Paint);
    mb.quad(fr_t, fr_b, br_b, br_t, paint_col, mat::Paint);
    mb.quad(fl_t, fr_t, fr_b, fl_b, paint_col, mat::Paint);

    // Slim matte-black plate frame + off-white JDM plate face + smooth vector-stroked characters.
    mb.box({x_pl - 0.0032f, kPlateY, 0.0f}, {0.0018f, kPlateHalfH + 0.003f, kPlateHalfW + 0.003f},
           Color{0.025f, 0.027f, 0.032f}, mat::Trim);
    mb.box({x_pl - 0.002f, kPlateY, 0.0f}, {0.002f, kPlateHalfH, kPlateHalfW},
           Color{0.85f, 0.86f, 0.82f}, mat::Matte);

    const V3 normal{1.0f, 0.0f, 0.0f};
    const V3 right{0.0f, 0.0f, -1.0f};
    const V3 up{0.0f, 1.0f, 0.0f};
    const auto pt = [&](float u, float v, float h) {
        return V3{x_pl, kPlateY, 0.0f} + right * u + up * v + normal * h;
    };
    const Color jdm_green{0.025f, 0.21f, 0.075f};
    const auto draw_str = [&](const char* str, float y0, float gw, float gh, float gap, float hw) {
        const std::size_t n = std::strlen(str);
        const float tot = static_cast<float>(n) * gw + static_cast<float>(n > 0 ? n - 1 : 0) * gap;
        float cur = -0.5f * tot;
        for (std::size_t i = 0; i < n; ++i) {
            add_vector_glyph(mb, pt, normal, right, up, str[i], cur, y0, gw, gh, hw, 0.0005f,
                             0.0010f, jdm_green, mat::Matte, false);
            cur += gw + gap;
        }
    };
    draw_str("330", 0.037f, 0.017f, 0.027f, 0.0055f, 0.0022f);
    draw_str("FD3S", -0.056f, 0.044f, 0.072f, 0.013f, 0.0052f);

    const Color bolt_chrome{0.92f, 0.94f, 0.97f};
    for (const float bz : {-0.105f, 0.105f}) {
        add_domed_fastener(mb, {x_pl + 0.0002f, kPlateY + 0.063f, bz}, normal, right, 0.0072f,
                           0.0018f, bolt_chrome);
    }
}

/// Matching rear JDM `FD3S` license plate seated flush inside the donor rear bumper pocket
/// (`x ~ -2.187, y in [0.335, 0.484], z in [-0.149, 0.149]`), with slim dark frame, smooth
/// vector-stroked green lettering, domed right bolt, and raised JDM aluminum registration seal cap.
void add_rear_plate(MeshBuilder& mb) {
    const V3 centre{-2.1870f, 0.4095f, 0.0f};
    const V3 right{0.0f, 0.0f, 1.0f};
    const V3 up = normalize(V3{0.010f, 0.149f, 0.0f});
    const V3 normal = normalize(cross(right, up));  // (-0.9978, +0.0669, 0.0)
    constexpr float kHalfW = 0.148f;
    constexpr float kHalfH = 0.074f;
    const auto pt = [&](float u, float v, float h) {
        return centre + right * u + up * v + normal * h;
    };

    // Slim dark matte surround frame behind the plate.
    const float fw = kHalfW + 0.004f, fh = kHalfH + 0.004f;
    const Color frame_col{0.025f, 0.027f, 0.032f};
    mb.quad(pt(-fw, -fh, 0.0005f), pt(fw, -fh, 0.0005f), pt(fw, fh, 0.0005f), pt(-fw, fh, 0.0005f),
            frame_col, mat::Trim);

    // Off-white aluminum JDM plate face.
    const Color plate_col{0.85f, 0.86f, 0.82f};
    mb.quad(pt(-kHalfW, -kHalfH, 0.0022f), pt(kHalfW, -kHalfH, 0.0022f),
            pt(kHalfW, kHalfH, 0.0022f), pt(-kHalfW, kHalfH, 0.0022f), plate_col, mat::Matte);

    // Smooth vector-stroked JDM green `330` class header + `FD3S` characters.
    const Color jdm_green{0.025f, 0.21f, 0.075f};
    const auto draw_str = [&](const char* str, float y0, float gw, float gh, float gap, float hw) {
        const std::size_t n = std::strlen(str);
        const float tot = static_cast<float>(n) * gw + static_cast<float>(n > 0 ? n - 1 : 0) * gap;
        float cur = -0.5f * tot;
        for (std::size_t i = 0; i < n; ++i) {
            add_vector_glyph(mb, pt, normal, right, up, str[i], cur, y0, gw, gh, hw, 0.0026f,
                             0.0032f, jdm_green, mat::Matte, false);
            cur += gw + gap;
        }
    };
    draw_str("330", 0.033f, 0.015f, 0.024f, 0.005f, 0.0020f);
    draw_str("FD3S", -0.050f, 0.040f, 0.065f, 0.0115f, 0.0046f);

    // Domed right mounting bolt + raised domed left JDM aluminum registration seal cap.
    const Color bolt_chrome{0.92f, 0.94f, 0.97f};
    add_domed_fastener(mb, pt(0.095f, 0.056f, 0.0024f), normal, right, 0.0065f, 0.0036f,
                       bolt_chrome);
    add_domed_fastener(mb, pt(-0.095f, 0.056f, 0.0024f), normal, right, 0.0096f, 0.0058f,
                       bolt_chrome);
}

}  // namespace

IndexedMesh build_car_body_indexed(const drift::VehicleParams& /*p*/) {
    IndexedMesh out = unpack_indexed(baked::kBody, baked::kBodyIndices, false, true);
    MeshBuilder details;
    add_spirit_r_badge(details, -1.0f);
    add_spirit_r_badge(details, 1.0f);
    add_mazda_emblem(details);
    add_rear_badges(details);
    add_front_plate(details);
    add_rear_plate(details);
    const auto base = static_cast<std::uint32_t>(out.vertices.size());
    out.vertices.insert(out.vertices.end(), details.verts.begin(), details.verts.end());
    out.indices.reserve(out.indices.size() + details.verts.size());
    for (std::size_t i = 0; i < details.verts.size(); ++i) {
        out.indices.push_back(base + static_cast<std::uint32_t>(i));
    }
    return out;
}

IndexedMesh build_car_glass_indexed(const drift::VehicleParams& /*p*/) {
    return unpack_indexed(baked::kGlass, baked::kGlassIndices, false);
}

IndexedMesh build_headlight_pod_indexed(bool right_side) {
    IndexedMesh out = unpack_indexed(baked::kPod, baked::kPodIndices, !right_side);
    recenter_headlight_pod(out.vertices, right_side);
    return out;
}

std::vector<Vertex> build_car_body(const drift::VehicleParams& /*p*/) {
    std::vector<Vertex> out = unpack(baked::kBody, baked::kBodyIndices, false, true);
    MeshBuilder details;
    add_spirit_r_badge(details, -1.0f);
    add_spirit_r_badge(details, 1.0f);
    add_mazda_emblem(details);
    add_rear_badges(details);
    add_front_plate(details);
    add_rear_plate(details);
    out.insert(out.end(), details.verts.begin(), details.verts.end());
    return out;
}

std::vector<Vertex> build_car_glass(const drift::VehicleParams& /*p*/) {
    return unpack(baked::kGlass, baked::kGlassIndices, false);
}

std::vector<Vertex> build_headlight_pod(bool right_side) {
    std::vector<Vertex> out = unpack(baked::kPod, baked::kPodIndices, !right_side);
    recenter_headlight_pod(out, right_side);
    return out;
}

std::string car_shape_shader_constants(bool glsl) {
    char buf[640];
    const char* qualifier = glsl ? "const" : "constant";
    const float lens_cy = baked::kHeadlampLens[0] + (baked::kPodHinge[1] - kHeadlightHingeY);
    const float lens_cz = baked::kHeadlampLens[1] + (baked::kPodHinge[2] - kHeadlightHingeZ);
    std::snprintf(buf, sizeof buf,
                  "%s int kTailLampCount = %d;\n"
                  "%s float2 kHeadlampLensCenter = float2(%.9g, %.9g);\n"
                  "%s float2 kHeadlampLensHalf = float2(%.9g, %.9g);\n",
                  qualifier, baked::kTailLampCount, qualifier,
                  static_cast<double>(lens_cy), static_cast<double>(lens_cz),
                  qualifier, static_cast<double>(baked::kHeadlampLens[2]), static_cast<double>(baked::kHeadlampLens[3]));
    std::string out = buf;
    const char* arrays[] = {"kTailLampY", "kTailLampZ", "kTailLampR"};
    for (std::size_t axis = 0; axis < std::size(arrays); ++axis) {
        out += std::string(qualifier) + " float " + arrays[axis] + "[kTailLampCount] = ";
        out += glsl ? "float[kTailLampCount](" : "{";
        for (int i = 0; i < baked::kTailLampCount; ++i) {
            std::snprintf(buf, sizeof buf, "%s%.9g", i ? ", " : "",
                          static_cast<double>(baked::kTailLamps[i][axis]));
            out += buf;
        }
        out += glsl ? ");\n" : "};\n";
    }
    return out;
}

// --------------------------------------------------------------------------------------------
// Wheels (staggered 17" Spirit R BBS 8-Y-spoke forged mesh, 314 mm cross-drilled rotors,
//         sculpted 4-piston red calipers, 14-ring Potenza tires) & underbody shadow quad
// --------------------------------------------------------------------------------------------

namespace {

void add_sculpted_spoke_strip(MeshBuilder& mb, const std::vector<V3>& pts,
                              const std::vector<V3>& sides, const std::vector<V3>& depths,
                              const std::vector<float>& hw, const std::vector<float>& hd,
                              Color col, float m) {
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
    const V3 n_start = normalize(pts[0] - pts[1]);
    const V3 n_end = normalize(pts.back() - pts[pts.size() - 2]);
    for (std::size_t k = 0; k < 6; ++k) {
        const std::size_t kn = (k + 1) % 6;
        mb.tri(pts[0], ring_pt(0, kn), ring_pt(0, k), n_start, col, m);
        mb.tri(pts.back(), ring_pt(pts.size() - 1, k), ring_pt(pts.size() - 1, kn), n_end, col, m);
    }
}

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
    const V3 axis{0, 0, s};
    const V3 u{1, 0, 0};
    const V3 v = cross(axis, u);

    const Color rubber{0.036f, 0.038f, 0.042f};
    const Color bbs_face{0.83f, 0.85f, 0.89f};
    const Color bbs_lip{0.92f, 0.94f, 0.97f};
    const Color bbs_barrel{0.34f, 0.36f, 0.40f};
    const Color rotor_iron{0.60f, 0.62f, 0.66f};
    const Color rotor_hat{0.14f, 0.145f, 0.16f};
    const Color cap_black{0.025f, 0.028f, 0.034f};
    const Color dark{0.015f, 0.016f, 0.019f};
    const Color lug_chrome{0.86f, 0.88f, 0.92f};

    const float hw = 0.5f * width;
    const float rim_r = 0.2159f;
    const int segs = 48;
    const bool is_rear = width > 0.5f * (kFrontTireWidth + kRearTireWidth);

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
    mb.disc(axis * (-hw_bead + 0.004f), -axis, u, rim_r - 0.003f, segs, dark, mat::Trim);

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

    const std::array<std::array<float, 2>, 4> barrel_prof{{
        {lip_z - 0.033f, rim_r - 0.028f},
        {lip_z - 0.072f, rim_r - 0.030f},
        {lip_z - 0.125f, rim_r - 0.032f},
        {-hw + 0.012f, rim_r - 0.034f},
    }};
    add_lathe(mb, barrel_prof, axis, u, segs, bbs_barrel, mat::Metal, true);

    const float rot_front_z = hw - (is_rear ? 0.074f : 0.068f);
    const float rot_thick = is_rear ? 0.020f : 0.028f;
    const float rot_back_z = rot_front_z - rot_thick;
    mb.annulus(axis * rot_front_z, axis, u, 0.084f, 0.157f, 40, rotor_iron, mat::BrakeRotor);
    mb.annulus(axis * rot_back_z, -axis, u, 0.084f, 0.157f, 40, rotor_iron, mat::BrakeRotor);
    mb.tube(axis * (0.5f * (rot_front_z + rot_back_z)), axis, u, 0.157f, 0.5f * rot_thick, 40,
            {0.24f, 0.25f, 0.27f}, mat::Metal);
    const std::array<std::array<float, 2>, 4> hat_prof{{
        {rot_front_z - 0.002f, 0.086f},
        {rot_front_z + 0.016f, 0.082f},
        {rot_front_z + 0.020f, 0.076f},
        {rot_front_z + 0.020f, 0.042f},
    }};
    add_lathe(mb, hat_prof, axis, u, 28, rotor_hat, mat::Metal, false);

    const float dish = is_rear ? 0.014f : 0.008f;
    const float z_hub = hw - 0.028f - dish;
    const float z_rim_seat = hw - 0.015f;
    const float r_rim_seat = rim_r - 0.025f;

    for (int k = 0; k < 8; ++k) {
        const float a_root = 2.0f * kPiF * static_cast<float>(k) / 8.0f;
        const V3 d_root = u * std::cos(a_root) + v * std::sin(a_root);
        const V3 s_root = cross(axis, d_root);
        {
            std::vector<V3> pts, sides, depths;
            std::vector<float> hws, hds;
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
        for (const float arm_sign : {-1.0f, 1.0f}) {
            std::vector<V3> pts, sides, depths;
            std::vector<float> hws, hds;
            constexpr int kSteps = 5;
            for (int st = 0; st <= kSteps; ++st) {
                const float t = static_cast<float>(st) / static_cast<float>(kSteps);
                const float r = mixf(0.088f, r_rim_seat + 0.003f, t);
                const float spread = arm_sign * 0.255f * std::pow(t, 0.76f);
                const float a = a_root + spread;
                const V3 dir = u * std::cos(a) + v * std::sin(a);
                const float z = mixf(mixf(z_hub, z_rim_seat, 0.32f), z_rim_seat,
                                     t * (0.70f + 0.30f * t));
                pts.push_back(dir * r + axis * z);
                sides.push_back(cross(axis, dir));
                depths.push_back(axis);
                const float waist = 0.0072f + 0.0040f * (1.0f - std::sin(t * kPiF));
                hws.push_back(waist);
                hds.push_back(mixf(0.0082f, 0.0062f, t));
            }
            add_sculpted_spoke_strip(mb, pts, sides, depths, hws, hds, bbs_face, mat::Metal);
        }
    }

    const std::array<std::array<float, 2>, 5> hub_prof{{
        {z_hub - 0.012f, 0.068f},
        {z_hub + 0.006f, 0.068f},
        {z_hub + 0.007f, 0.062f},
        {z_hub - 0.002f, 0.052f},
        {z_hub - 0.002f, 0.028f},
    }};
    add_lathe(mb, hub_prof, axis, u, 32, bbs_face, mat::Metal, false);
    mb.disc(axis * (z_hub - 0.002f), axis, u, 0.062f, 32, bbs_face, mat::Metal);

    for (int k = 0; k < 5; ++k) {
        const float a = 2.0f * kPiF * (static_cast<float>(k) + 0.5f) / 5.0f;
        const V3 pc = (u * std::cos(a) + v * std::sin(a)) * 0.044f;
        mb.disc(pc + axis * (z_hub + 0.0005f), axis, u, 0.0095f, 12, dark, mat::Trim);
        mb.tube(pc + axis * (z_hub + 0.003f), axis, u, 0.0058f, 0.0045f, 6, lug_chrome,
                mat::Chrome);
        mb.disc(pc + axis * (z_hub + 0.0075f), axis, u, 0.0058f, 6, lug_chrome, mat::Chrome);
    }

    const float z_cap = z_hub + 0.0045f;
    mb.tube(axis * (z_cap - 0.003f), axis, u, 0.027f, 0.004f, 24, bbs_lip, mat::Chrome);
    mb.disc(axis * z_cap, axis, u, 0.026f, 24, cap_black, mat::GlossTrim);
    mb.annulus(axis * (z_cap + 0.0008f), axis, u, 0.017f, 0.0205f, 24, lug_chrome, mat::Chrome);
    const V3 cap_c = axis * (z_cap + 0.0012f);
    for (const float sv : {-1.0f, 1.0f}) {
        const V3 p0 = cap_c + u * (sv * 0.0155f) + v * 0.006f;
        const V3 p1 = cap_c + u * (sv * 0.004f) - v * 0.009f;
        const V3 p2 = cap_c + u * (sv * 0.001f) - v * 0.009f;
        const V3 p3 = cap_c + u * (sv * 0.013f) + v * 0.009f;
        mb.quad(p0, p1, p2, p3, lug_chrome, mat::Chrome);
    }

    const V3 valve_c = u * (rim_r - 0.018f) + axis * (lip_z - 0.011f);
    mb.tube(valve_c, axis, u, 0.0032f, 0.008f, 8, lug_chrome, mat::Chrome);
    mb.disc(valve_c + axis * 0.008f, axis, u, 0.0035f, 8, dark, mat::Trim);

    return mb.verts;
}

std::vector<Vertex> build_brake_caliper(bool outer_positive_z, bool front) {
    MeshBuilder mb;
    const float s = outer_positive_z ? 1.0f : -1.0f;
    const float hw = 0.5f * (front ? kFrontTireWidth : kRearTireWidth);
    const float rot_front_z = hw - (front ? 0.068f : 0.074f);
    const float rot_thick = front ? 0.028f : 0.020f;
    const float rot_mid_z = rot_front_z - 0.5f * rot_thick;

    const Color spirit_red{0.84f, 0.026f, 0.018f};
    const Color dark_red{0.48f, 0.018f, 0.014f};
    const Color pad_dark{0.055f, 0.058f, 0.065f};
    const Color silver{0.82f, 0.84f, 0.88f};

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
        const float tip = 1.0f - 0.08f * t * t;
        const float rc = mixf(0.5f * (r_in + r_out), r, tip);
        return {rc * std::cos(a), rc * std::sin(a), z};
    };

    for (int i = 0; i < kArc; ++i) {
        const V3 o0i = arc_pt(i, r_in, z_outer_face), o1i = arc_pt(i + 1, r_in, z_outer_face);
        const V3 o0o = arc_pt(i, r_out, z_outer_face), o1o = arc_pt(i + 1, r_out, z_outer_face);
        const V3 n0i = arc_pt(i, r_in, z_inner_face), n1i = arc_pt(i + 1, r_in, z_inner_face);
        const V3 n0o = arc_pt(i, r_out, z_inner_face), n1o = arc_pt(i + 1, r_out, z_inner_face);
        mb.quad(o0i, o1i, o1o, o0o, spirit_red, mat::Caliper);
        mb.quad(n1i, n0i, n0o, n1o, dark_red, mat::Caliper);
        mb.quad(o0o, o1o, n1o, n0o, spirit_red, mat::Caliper);
        mb.quad(n0i, n1i, o1i, o0i, pad_dark, mat::Trim);
    }
    mb.quad(arc_pt(0, r_in, z_inner_face), arc_pt(0, r_in, z_outer_face),
            arc_pt(0, r_out, z_outer_face), arc_pt(0, r_out, z_inner_face), spirit_red,
            mat::Caliper);
    mb.quad(arc_pt(kArc, r_in, z_outer_face), arc_pt(kArc, r_in, z_inner_face),
            arc_pt(kArc, r_out, z_inner_face), arc_pt(kArc, r_out, z_outer_face), spirit_red,
            mat::Caliper);

    const float r_boss = 0.5f * (r_in + r_out);
    for (const float off_a : {-0.18f, 0.18f}) {
        const float a = base_a + (front ? off_a : off_a * 0.7f);
        const V3 pc{r_boss * std::cos(a), r_boss * std::sin(a), z_outer_face + s * 0.005f};
        mb.tube(pc - V3{0, 0, s * 0.003f}, {0, 0, s}, {1, 0, 0}, front ? 0.017f : 0.014f, 0.004f,
                14, spirit_red, mat::Caliper);
        mb.disc(pc + V3{0, 0, s * 0.001f}, {0, 0, s}, {1, 0, 0}, front ? 0.017f : 0.014f, 14,
                spirit_red, mat::Caliper);
    }
    const float x_sign = front ? -1.0f : 1.0f;
    for (const float by : {-0.032f, 0.0f, 0.032f}) {
        mb.disc({x_sign * (r_boss + 0.015f), by, z_outer_face + s * 0.0025f}, {0, 0, s}, {1, 0, 0},
                0.0042f, 8, silver, mat::Chrome);
    }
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
    // Centred on the body, which sits behind the CG (see kCarNoseX and kCarTailX).
    const float cx = 0.5f * (kCarNoseX + kCarTailX);
    mb.vertex({cx - hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({cx - hl, y, hw}, {0, 1, 0}, {-1, 1, 0}, mat::Shadow);
    mb.vertex({cx + hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({cx - hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({cx + hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({cx + hl, y, -hw}, {0, 1, 0}, {1, -1, 0}, mat::Shadow);
    return mb.verts;
}

}  // namespace gfx
