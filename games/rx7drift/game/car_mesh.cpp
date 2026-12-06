// car_mesh.cpp — procedural Class-A Mazda RX-7 FD3S (Series 8 / Spirit R) geometry:
// compound-curved lower shell with superelliptical nose/tail wrap, analytically clipped circular
// wheel arches with rolled painted lips, stamped front fender D-scoops, greenhouse, lamps, and
// 17" Spirit R BBS 8-Y-spoke wheels with 314 mm cross-drilled rotors and 4-piston calipers.
#include "meshgen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "car_fit_field.hpp"
#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr float kPiF = 3.14159265358979f;

float smooth01(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float mixf(float a, float b, float t) { return a + (b - a) * t; }

/// Monotone cubic (PCHIP) through the knots: C1 with no overshoot. Easing each segment instead
/// would flatten the slope at every knot and leave visible terraces in the paint reflections.
template <std::size_t N>
float curve(const std::array<float, N>& xs, const std::array<float, N>& ys, float x) {
    static_assert(N >= 3);
    if (x <= xs[0]) return ys[0];
    if (x >= xs[N - 1]) return ys[N - 1];
    std::size_t i = 1;
    while (x > xs[i]) ++i;

    const auto h = [&](std::size_t k) { return xs[k + 1] - xs[k]; };
    const auto d = [&](std::size_t k) { return (ys[k + 1] - ys[k]) / h(k); };
    const auto tangent = [&](std::size_t k) -> float {
        if (k == 0 || k == N - 1) {
            const std::size_t a = (k == 0) ? 0 : N - 2;
            const std::size_t b = (k == 0) ? 1 : N - 3;
            const float m = ((2.0f * h(a) + h(b)) * d(a) - h(a) * d(b)) / (h(a) + h(b));
            if (m * d(a) <= 0.0f) return 0.0f;
            if (d(a) * d(b) <= 0.0f && std::abs(m) > 3.0f * std::abs(d(a))) return 3.0f * d(a);
            return m;
        }
        const float d0 = d(k - 1), d1 = d(k);
        if (d0 * d1 <= 0.0f) return 0.0f;
        const float w0 = 2.0f * h(k) + h(k - 1), w1 = h(k) + 2.0f * h(k - 1);
        return (w0 + w1) / (w0 / d0 + w1 / d1);
    };

    const float hk = h(i - 1);
    const float t = (x - xs[i - 1]) / hk;
    const float t2 = t * t, t3 = t2 * t;
    return (2.0f * t3 - 3.0f * t2 + 1.0f) * ys[i - 1] + (t3 - 2.0f * t2 + t) * hk * tangent(i - 1) +
           (3.0f * t2 - 2.0f * t3) * ys[i] + (t3 - t2) * hk * tangent(i);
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

void add_ellipsoid(MeshBuilder& mb, V3 center, V3 radii, int stacks, int slices, Color col,
                   float m) {
    auto pt = [&](int st, int sl) -> V3 {
        const float phi = -0.5f * kPiF + kPiF * static_cast<float>(st) / static_cast<float>(stacks);
        const float th = 2.0f * kPiF * static_cast<float>(sl) / static_cast<float>(slices);
        return center + V3{radii.x * std::cos(phi) * std::cos(th), radii.y * std::sin(phi),
                           radii.z * std::cos(phi) * std::sin(th)};
    };
    auto nrm = [&](int st, int sl) -> V3 {
        const float phi = -0.5f * kPiF + kPiF * static_cast<float>(st) / static_cast<float>(stacks);
        const float th = 2.0f * kPiF * static_cast<float>(sl) / static_cast<float>(slices);
        return normalize(V3{std::cos(phi) * std::cos(th) / radii.x, std::sin(phi) / radii.y,
                            std::cos(phi) * std::sin(th) / radii.z});
    };
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            const V3 a = pt(st, sl), b = pt(st, sl + 1);
            const V3 c = pt(st + 1, sl + 1), d = pt(st + 1, sl);
            const V3 na = nrm(st, sl), nb = nrm(st, sl + 1);
            const V3 nc = nrm(st + 1, sl + 1), nd = nrm(st + 1, sl);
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
}

// --------------------------------------------------------------------------------------------
// Class-A FD3S lower body analytical surface: seamless superelliptical nose & tail wrap,
// Coke-bottle door waist + lower undercut, muscular fender swells, hood power dome, and
// stamped body-colored front fender extraction D-scoop.
// --------------------------------------------------------------------------------------------

constexpr float kRearTip = -2.1425f;
constexpr float kFrontTip = 2.1425f;
constexpr float kRearJoin = -1.56f;
constexpr float kFrontJoin = 1.54f;

constexpr float kArchY = 0.320f;
constexpr float kArchRadiusFront = 0.358f;
constexpr float kArchRadiusRear = 0.356f;

constexpr int kRearSegs = 40;
constexpr int kMidSegs = 128;
constexpr int kFrontSegs = 40;
constexpr int kStations = kRearSegs + kMidSegs + kFrontSegs;  // 208 longitudinal intervals
constexpr int kSideProf = 18;                                 // 0..18: rocker -> belt shoulder
constexpr int kTopProf = 10;                                  // 18..28: shoulder -> centerline
constexpr int kProfPts = kSideProf + kTopProf + 1;            // 29 points per half-section

/// Base mid-body planform half-width (before superelliptical end rounding).
float fd3s_base_hw(float x, float af, float ar) {
    static const std::array<float, 11> kx{-2.1425f, -1.65f, -1.2125f, -0.78f, -0.25f, 0.15f,
                                          0.55f,    0.88f,  1.2125f,  1.58f,  2.1425f};
    // Authentic FD3S Coke-bottle planform: wide muscular hips over axles (0.880 m), pinched
    // sculpted door waist (0.836 m) for unmistakable hourglass reflection lines.
    static const std::array<float, 11> khw{0.858f, 0.870f, 0.880f, 0.850f, 0.836f, 0.838f,
                                           0.846f, 0.862f, 0.876f, 0.866f, 0.852f};
    float hw = curve(kx, khw, x);
    for (const float ax : {af, ar}) {
        const float dx = (x - ax) / 0.42f;
        hw += 0.012f * std::exp(-dx * dx * 2.4f);
    }
    return std::min(hw, 0.880f);
}

/// Upper fender / beltline shoulder height y(x).
float body_yh(float x) {
    static const std::array<float, 14> kx{-2.1425f, -2.06f, -1.85f, -1.58f, -1.2125f, -0.82f,
                                          -0.30f,   0.10f,  0.42f,  0.82f,  1.2125f,  1.56f,
                                          1.88f,    2.1425f};
    // Low sleek FD3S nose crest sloping monotonically from front wheel arch (0.788 m) to nose
    // tip (0.495 m), subtly rising rear haunch (0.905 m), gracefully rolling rear deck.
    static const std::array<float, 14> kyh{0.815f, 0.855f, 0.892f, 0.908f, 0.902f, 0.872f,
                                           0.842f, 0.822f, 0.806f, 0.786f, 0.788f, 0.720f,
                                           0.608f, 0.495f};
    return curve(kx, kyh, x);
}

/// Lower rocker / bumper bottom height y(x).
float body_yb(float x) {
    static const std::array<float, 13> kx{-2.1425f, -2.04f, -1.84f, -1.56f, -1.2125f, -0.60f,
                                          0.00f,    0.60f,  1.2125f, 1.56f, 1.86f,    2.04f,
                                          2.1425f};
    static const std::array<float, 13> kyb{0.255f, 0.215f, 0.172f, 0.148f, 0.144f, 0.138f,
                                           0.138f, 0.140f, 0.144f, 0.148f, 0.156f, 0.172f,
                                           0.200f};
    return curve(kx, kyb, x);
}

float greenhouse_gw(float x, float hw) {
    // Strictly inside the curved greenhouse dome base footprint so zero dark cockpit gap ever
    // shows along the rear deck or A-pillar shoulder from overhead top-down plan views.
    static const std::array<float, 7> rx{-1.62f, -1.42f, -1.05f, -0.45f, 0.05f, 0.32f, 0.44f};
    static const std::array<float, 7> rgw{0.34f, 0.54f, 0.61f, 0.63f, 0.63f, 0.54f, 0.36f};
    return std::min(curve(rx, rgw, x), hw * 0.78f);
}

/// Half-width of the greenhouse base footprint over its front (windshield) section, x in
/// 0.08..0.52, matching eval_greenhouse_pt's front stations; 1 m aft of it, 0 ahead of it.
float greenhouse_front_base_hz(float x) {
    if (x <= 0.08f) return 1.0f;
    if (x >= 0.52f) return 0.0f;
    const float s = (x - 0.08f) / (0.52f - 0.08f);
    return 0.685f * std::pow(std::sqrt(std::max(1.0f - s * s, 0.0f)), 0.48f);
}

/// Top-deck height above the belt shoulder at lateral fraction u (0 = shoulder, 1 = centreline).
/// Over the hood the front fenders crest ~26 mm above a lower centre: the FD3S's M-shaped nose.
/// Analytic rather than `curve()` knots, whose per-segment easing would ripple the reflections.
float top_deck_dy(float x0, float u, float front_w) {
    const float base_crown = 0.024f * std::sin(u * 0.5f * kPiF) * (1.0f - 0.25f * front_w);
    const float hood_mask = smooth01(0.46f, 0.82f, x0) * (1.0f - smooth01(1.68f, 1.98f, x0));
    if (hood_mask <= 0.0f) return base_crown;
    const auto crest = [](float uu) { return std::exp(-std::pow((uu - 0.24f) / 0.15f, 2.0f)); };
    const float hood = 0.009f * std::sin(u * 0.5f * kPiF) + 0.032f * (crest(u) - crest(0.0f));
    return mixf(base_crown, hood, hood_mask);
}

/// Inward depth of the stamped front-fender D-scoop at (x, y); 0 outside it (spirit_r_9.jpg).
/// Its edges span ~2 body stations (24 mm) and rows (~35 mm) so the grid can resolve them;
/// narrower edges land on the grid as a visible staircase.
float fd3s_scoop_depth(float x, float y) {
    if (x <= 0.50f || x >= 0.84f || y <= 0.17f || y >= 0.52f) return 0.0f;
    const float yn = (y - 0.345f) / 0.140f;
    const float y_env = 1.0f - smooth01(0.48f, 1.10f, std::abs(yn));
    const float x_front_lip = 0.770f - 0.024f * yn * yn + 0.012f * yn;
    const float x_back_fade = 0.530f + 0.022f * yn * yn;
    const float front_roll = 1.0f - smooth01(x_front_lip - 0.040f, x_front_lip + 0.028f, x);
    const float rear_sweep = smooth01(x_back_fade, x_front_lip - 0.040f, x);
    return 0.056f * y_env * front_roll * std::pow(rear_sweep, 1.05f);
}

struct StationParam {
    float x_base;
    float w_end;     ///< superelliptical end planform taper (1 in mid-body -> 0 at nose/tail apex)
    float rear_w;    ///< 0..1 rear bumper elevation shaping weight
    float front_w;   ///< 0..1 front nose elevation shaping weight
    bool at_apex;
};

StationParam station_param(int i) {
    StationParam sp{};
    if (i <= kRearSegs) {
        const float phi = (1.0f - static_cast<float>(i) / static_cast<float>(kRearSegs)) *
                          (0.5f * kPiF);
        sp.x_base = kRearJoin + (kRearTip - kRearJoin) * std::sin(phi);
        sp.w_end = (i == 0) ? 0.0f : std::pow(std::max(std::cos(phi), 0.0f), 0.70f);
        sp.at_apex = (i == 0);
    } else if (i <= kRearSegs + kMidSegs) {
        const float t = static_cast<float>(i - kRearSegs) / static_cast<float>(kMidSegs);
        sp.x_base = mixf(kRearJoin, kFrontJoin, t);
        sp.w_end = 1.0f;
    } else {
        const float phi = static_cast<float>(i - kRearSegs - kMidSegs) /
                          static_cast<float>(kFrontSegs) * (0.5f * kPiF);
        sp.x_base = kFrontJoin + (kFrontTip - kFrontJoin) * std::sin(phi);
        sp.w_end = (i == kStations) ? 0.0f : std::pow(std::max(std::cos(phi), 0.0f), 0.74f);
        sp.at_apex = (i == kStations);
    }
    sp.rear_w = smooth01(-1.46f, -1.94f, sp.x_base);
    sp.front_w = smooth01(1.42f, 1.94f, sp.x_base);
    return sp;
}

/// Evaluates one point on the right half (+Z >= 0) of the un-cut Class-A FD3S lower shell.
/// Zero wheel-arch distortion here -> 100% smooth fender normals across all 4 arches.
V3 eval_lower_shell_pt(const StationParam& sp, int j, float af, float ar) {
    const float x0 = sp.x_base;
    const float hw_full = fd3s_base_hw(x0, af, ar);
    const float hw = hw_full * sp.w_end;
    const float yb = body_yb(x0);
    const float yh = body_yh(x0);
    const float span = std::max(yh - yb, 0.12f);

    // Side elevation longitudinal wrap (eliminates flat vertical nose/tail walls completely):
    // - Front: bumper crest projects to +2.1425 m at v ~ 0.36; chin tucks smoothly under, upper
    //   nose rolls gracefully rearward onto the sloping aerodynamic hood.
    // - Rear: protruding rounded horizontal bumper shelf sits at -2.1425 m around v ~ 0.36;
    //   lower bumper tucks gracefully forward underneath; upper Kouki taillight fascia sits
    //   recessed ~62 mm ahead of the bumper shelf, creating the real Spirit R rear shelf line.
    const float v_side = std::min(static_cast<float>(j) / static_cast<float>(kSideProf), 1.0f);
    float x = x0;
    if (sp.front_w > 0.0f) {
        const float t_chin = smooth01(0.42f, 0.0f, v_side);
        const float t_hood = smooth01(0.46f, 1.0f, v_side);
        const float dx_f =
            -0.062f * std::pow(t_chin, 1.50f) - 0.102f * std::pow(t_hood, 1.65f);
        x += sp.front_w * dx_f;
    }
    if (sp.rear_w > 0.0f) {
        const float t_under = smooth01(0.42f, 0.0f, v_side);
        const float t_fascia = smooth01(0.46f, 0.72f, v_side);
        const float t_deck = smooth01(0.76f, 1.0f, v_side);
        const float dx_r =
            0.125f * std::pow(t_under, 1.50f) + 0.052f * t_fascia + 0.055f * t_deck;
        x += sp.rear_w * dx_r;
    }

    float y = 0.0f;
    float z = 0.0f;

    if (j <= kSideProf) {
        const float t = static_cast<float>(j) / static_cast<float>(kSideProf);
        // Slightly denser vertical spacing near the lower undercut & upper shoulder roll.
        const float y_frac = t;
        y = yb + span * y_frac;

        // Sculpted FD3S bodyside cross-section: concave tucked lower-door rocker undercut in
        // waist, lush convex mid-body hip around t = 0.45, graceful inward shoulder roll to belt.
        const float waist_mask =
            smooth01(-1.05f, -0.55f, x0) * (1.0f - smooth01(0.50f, 0.95f, x0));
        const float lower_tuck = mixf(0.935f, 0.855f, waist_mask);
        static const std::array<float, 8> kt{0.00f, 0.10f, 0.24f, 0.42f, 0.60f, 0.78f, 0.91f, 1.00f};
        const std::array<float, 8> kz{lower_tuck,
                                      mixf(lower_tuck, 0.975f, 0.48f),
                                      0.985f,
                                      1.000f,
                                      0.992f,
                                      0.955f,
                                      0.892f,
                                      0.828f};
        float z_frac = curve(kt, kz, t);

        // Extra smooth vertical rounding on front/rear bumper corners so top/bottom roll softly.
        const float end_mask = std::max(sp.front_w, sp.rear_w);
        if (end_mask > 0.0f) {
            const float end_round = 1.0f - 0.06f * std::pow(1.0f - std::sin(t * kPiF), 1.6f);
            z_frac *= mixf(1.0f, end_round, end_mask);
        }

        // Muscular subtle outward fender arch flare swell around both axles (smooth Gaussian).
        for (const float ax : {af, ar}) {
            const float dx = (x - ax) / 0.46f;
            const float dy = (y - 0.56f) / 0.26f;
            const float swell = std::exp(-(dx * dx * 1.9f + dy * dy * 1.4f));
            z_frac = std::min(1.015f, z_frac + 0.022f * swell * (1.0f - end_mask));
        }

        z = std::min(hw * z_frac, 0.880f);

        z -= fd3s_scoop_depth(x, y);
    } else {
        const float u = static_cast<float>(j - kSideProf) / static_cast<float>(kTopProf);
        const float z_shoulder = std::min(hw * 0.828f, 0.880f);

        // Cockpit tub opening strictly tucked inside the greenhouse base (-1.58..+0.34).
        const float open = smooth01(-1.58f, -1.42f, x0) * (1.0f - smooth01(0.22f, 0.34f, x0));

        const float y_closed = yh + top_deck_dy(x0, u, sp.front_w);
        const float z_closed = z_shoulder * (1.0f - u);

        // Recessed dark interior cockpit tub inside the greenhouse footprint.
        const float gw = greenhouse_gw(x0, hw_full);
        float y_open = yh;
        float z_open = z_shoulder;
        if (u <= 0.25f) {
            const float s = u / 0.25f;
            y_open = mixf(yh, yh + 0.008f, s);
            z_open = mixf(z_shoulder, gw, s);
        } else if (u <= 0.55f) {
            const float s = (u - 0.25f) / 0.30f;
            y_open = mixf(yh + 0.008f, 0.55f, s);
            z_open = mixf(gw, gw - 0.08f, s);
        } else {
            const float s = (u - 0.55f) / 0.45f;
            y_open = mixf(0.55f, 0.51f, s);
            z_open = mixf(gw - 0.08f, 0.0f, s);
        }
        y = mixf(y_closed, y_open, open);
        z = mixf(z_closed, z_open, open);
    }

    if (sp.at_apex) z = 0.0f;
    return {x, y, z};
}

/// Outer painted fender Z at arbitrary (x, y) near an axle, for exact arch-lip stitching.
float sample_fender_outer_z(float x, float y, float af, float ar) {
    const float hw = fd3s_base_hw(x, af, ar);
    const float yb = body_yb(x);
    const float yh = body_yh(x);
    const float t = std::clamp((y - yb) / std::max(yh - yb, 0.12f), 0.0f, 1.0f);
    const float waist_mask = smooth01(-1.05f, -0.55f, x) * (1.0f - smooth01(0.50f, 0.95f, x));
    const float lower_tuck = mixf(0.935f, 0.855f, waist_mask);
    static const std::array<float, 8> kt{0.00f, 0.10f, 0.24f, 0.42f, 0.60f, 0.78f, 0.91f, 1.00f};
    const std::array<float, 8> kz{lower_tuck,
                                  mixf(lower_tuck, 0.975f, 0.48f),
                                  0.985f,
                                  1.000f,
                                  0.992f,
                                  0.955f,
                                  0.892f,
                                  0.828f};
    float z_frac = curve(kt, kz, t);
    for (const float ax : {af, ar}) {
        const float dx = (x - ax) / 0.46f;
        const float dy = (y - 0.56f) / 0.26f;
        const float swell = std::exp(-(dx * dx * 1.9f + dy * dy * 1.4f));
        z_frac = std::min(1.015f, z_frac + 0.022f * swell);
    }
    return std::min(hw * z_frac, 0.880f);
}

struct ClipVert {
    V3 p;
    V3 n;
};

/// Clips one triangle against the exterior of a circular wheel arch: hypot(x - ax, y - cy) >= r.
/// Preserves exact smooth outer-fender normals right up to the circular opening.
void emit_clipped_outside_arch(MeshBuilder& mb, ClipVert v0, ClipVert v1, ClipVert v2, float ax,
                               float cy, float r, Color col, float m) {
    auto sdf = [&](const V3& p) { return std::hypot(p.x - ax, p.y - cy) - r; };
    const std::array<ClipVert, 3> in{v0, v1, v2};
    const std::array<float, 3> d{sdf(v0.p), sdf(v1.p), sdf(v2.p)};
    if (d[0] >= 0.0f && d[1] >= 0.0f && d[2] >= 0.0f) {
        if (length(cross(v1.p - v0.p, v2.p - v0.p)) > 1e-10f) {
            mb.vertex(v0.p, v0.n, col, m);
            mb.vertex(v1.p, v1.n, col, m);
            mb.vertex(v2.p, v2.n, col, m);
        }
        return;
    }
    if (d[0] <= 0.0f && d[1] <= 0.0f && d[2] <= 0.0f) return;

    std::array<ClipVert, 4> poly{};
    int count = 0;
    for (int k = 0; k < 3; ++k) {
        const int kn = (k + 1) % 3;
        const bool in_k = d[static_cast<std::size_t>(k)] >= 0.0f;
        const bool in_n = d[static_cast<std::size_t>(kn)] >= 0.0f;
        if (in_k) poly[static_cast<std::size_t>(count++)] = in[static_cast<std::size_t>(k)];
        if (in_k != in_n) {
            const float dk = d[static_cast<std::size_t>(k)];
            const float dn = d[static_cast<std::size_t>(kn)];
            const float t = std::clamp(dk / (dk - dn), 0.0f, 1.0f);
            ClipVert cv{};
            cv.p = lerp(in[static_cast<std::size_t>(k)].p, in[static_cast<std::size_t>(kn)].p, t);
            // Snap crossing cleanly onto the exact analytical circle radius so lip joins seamlessly.
            const float dx = cv.p.x - ax;
            const float dy = cv.p.y - cy;
            const float cur_r = std::hypot(dx, dy);
            if (cur_r > 1e-5f) {
                cv.p.x = ax + dx * (r / cur_r);
                cv.p.y = cy + dy * (r / cur_r);
            }
            cv.n = normalize(
                lerp(in[static_cast<std::size_t>(k)].n, in[static_cast<std::size_t>(kn)].n, t));
            poly[static_cast<std::size_t>(count++)] = cv;
        }
    }
    for (int k = 1; k + 1 < count; ++k) {
        const ClipVert& a = poly[0];
        const ClipVert& b = poly[static_cast<std::size_t>(k)];
        const ClipVert& c = poly[static_cast<std::size_t>(k + 1)];
        if (length(cross(b.p - a.p, c.p - a.p)) > 1e-10f) {
            mb.vertex(a.p, a.n, col, m);
            mb.vertex(b.p, b.n, col, m);
            mb.vertex(c.p, c.n, col, m);
        }
    }
}

/// Emits a smooth 48-segment rolled painted sheet-metal fender lip + deep recessed dark wheel-well
/// liner around one wheel arch (keeping inner wall at z_inner for full +/-0.72 rad drift lock).
void add_wheel_arch_and_well(MeshBuilder& mb, float ax, float r_arch, float sz, float z_inner,
                             float af, float ar, Color paint, Color trim) {
    constexpr int kSegs = 48;
    const float y_bot = body_yb(ax);
    const float sin_lo = std::clamp((y_bot - kArchY) / r_arch, -0.95f, 0.0f);
    const float a_start = std::asin(sin_lo);            // front-lower foot (negative angle)
    const float a_end = kPiF - a_start;                 // rear-lower foot (> pi)

    // 4-ring smooth quarter-torus rolled painted fender lip (r_arch -> r_arch + 0.008 inward roll,
    // tucking 19 mm inward in Z with smooth highlight normals), then direct transition to z_inner.
    constexpr std::array<std::array<float, 2>, 5> kLip{{
        {0.000f, 0.000f},
        {0.005f, 0.002f},
        {0.011f, 0.006f},
        {0.016f, 0.012f},
        {0.019f, 0.018f},
    }};  // {dz_inward, dr_inward_shrink}

    auto lip_pt = [&](int i, std::size_t ring) -> V3 {
        const float a = mixf(a_start, a_end, static_cast<float>(i) / static_cast<float>(kSegs));
        const float r = r_arch - kLip[ring][1] * 0.35f;
        const float x = ax + r * std::cos(a);
        const float y = std::max(kArchY + r * std::sin(a), body_yb(x));
        const float z_out = sample_fender_outer_z(x, y, af, ar);
        return {x, y, sz * (z_out - kLip[ring][0])};
    };
    auto lip_nrm = [&](int i, std::size_t ring) -> V3 {
        const float a = mixf(a_start, a_end, static_cast<float>(i) / static_cast<float>(kSegs));
        const float blend = static_cast<float>(ring) / 4.0f;
        // Rotates smoothly from outward fender normal (+sz Z) to inward arch normal (-rad).
        const V3 n_out{0.0f, 0.15f * std::sin(a), sz};
        const V3 n_in{-std::cos(a), -std::sin(a), 0.15f * sz};
        return normalize(lerp(n_out, n_in, blend));
    };

    for (int i = 0; i < kSegs; ++i) {
        for (std::size_t k = 0; k + 1 < kLip.size(); ++k) {
            const V3 a = lip_pt(i, k), b = lip_pt(i + 1, k);
            const V3 c = lip_pt(i + 1, k + 1), d = lip_pt(i, k + 1);
            const V3 na = lip_nrm(i, k), nb = lip_nrm(i + 1, k);
            const V3 nc = lip_nrm(i + 1, k + 1), nd = lip_nrm(i, k + 1);
            if (length(cross(b - a, c - a)) > 1e-10f) {
                mb.vertex(a, na, paint, mat::Paint);
                mb.vertex(b, nb, paint, mat::Paint);
                mb.vertex(c, nc, paint, mat::Paint);
            }
            if (length(cross(c - a, d - a)) > 1e-10f) {
                mb.vertex(a, na, paint, mat::Paint);
                mb.vertex(c, nc, paint, mat::Paint);
                mb.vertex(d, nd, paint, mat::Paint);
            }
        }
        // Deep matte-black wheel-well roof liner spanning directly from inner lip edge to z_inner
        // (zero intermediate trim vertices inside the steered front tire swept volume).
        const V3 l0 = lip_pt(i, kLip.size() - 1);
        const V3 l1 = lip_pt(i + 1, kLip.size() - 1);
        const float a0 = mixf(a_start, a_end, static_cast<float>(i) / static_cast<float>(kSegs));
        const float a1 =
            mixf(a_start, a_end, static_cast<float>(i + 1) / static_cast<float>(kSegs));
        const float r_tub = r_arch + 0.020f;
        const V3 w0{ax + r_tub * std::cos(a0),
                    std::max(kArchY + r_tub * std::sin(a0), body_yb(ax)), sz * z_inner};
        const V3 w1{ax + r_tub * std::cos(a1),
                    std::max(kArchY + r_tub * std::sin(a1), body_yb(ax)), sz * z_inner};
        if (length(cross(l1 - l0, w1 - l0)) > 1e-10f) mb.tri_auto(l0, l1, w1, trim, mat::Trim);
        if (length(cross(w1 - l0, w0 - l0)) > 1e-10f) mb.tri_auto(l0, w1, w0, trim, mat::Trim);

        // Dark vertical inner wheel-well backing wall at z = sz * z_inner (prevents see-through).
        const V3 hub_in{ax, y_bot + 0.02f, sz * z_inner};
        if (length(cross(w0 - hub_in, w1 - hub_in)) > 1e-10f) {
            mb.tri(hub_in, w0, w1, {0.0f, 0.0f, sz}, trim, mat::Trim);
        }
    }
}

/// Evaluates front nose surface X at height y and lateral distance |z| by inverting the exact
/// superelliptical nose curve (for sub-millimeter lamp/grille placement on the curved nose).
float eval_nose_surface_x(float y, float az, float af, float ar) {
    const float hw_f = fd3s_base_hw(kFrontJoin, af, ar);
    const float yb = body_yb(1.98f);
    const float yh = body_yh(1.98f);
    const float v_side = std::clamp((y - yb) / std::max(yh - yb, 0.12f), 0.0f, 1.0f);
    const float t_chin = smooth01(0.42f, 0.0f, v_side);
    const float t_hood = smooth01(0.46f, 1.0f, v_side);
    const float dx_f = -0.062f * std::pow(t_chin, 1.50f) - 0.102f * std::pow(t_hood, 1.65f);
    const float end_round = 1.0f - 0.06f * std::pow(1.0f - std::sin(v_side * kPiF), 1.6f);
    const float w_ratio = std::clamp(az / std::max(hw_f * end_round, 0.01f), 0.0f, 0.999f);
    const float cos_phi = std::pow(w_ratio, 1.0f / 0.74f);
    const float sin_phi = std::sqrt(std::max(1.0f - cos_phi * cos_phi, 0.0f));
    const float x0 = kFrontJoin + (kFrontTip - kFrontJoin) * sin_phi;
    const float front_w = smooth01(1.42f, 1.94f, x0);
    return x0 + front_w * dx_f;
}

V3 eval_nose_normal(float y, float z, float af, float ar) {
    const float az = std::abs(z);
    const float dz_e = 0.006f;
    const float dy_e = 0.006f;
    const float xa = eval_nose_surface_x(y, std::max(0.0f, az - dz_e), af, ar);
    const float xb = eval_nose_surface_x(y, az + dz_e, af, ar);
    const float dxdz = (xb - xa) / (2.0f * dz_e);
    const float ya = eval_nose_surface_x(y - dy_e, az, af, ar);
    const float yb = eval_nose_surface_x(y + dy_e, az, af, ar);
    const float dxdy = (yb - ya) / (2.0f * dy_e);
    const float sz = (z < 0.0f) ? -1.0f : 1.0f;
    return normalize({1.0f, -dxdy, -dxdz * sz});
}

/// Evaluates exact upper front fender / hood surface Y at (x, |z|) matching eval_lower_shell_pt
/// to sub-millimeter precision (both on the hood deck and onto the upper fender shoulder roll).
float eval_hood_surface_y(float x, float az, float af, float ar) {
    // Invert exact top-deck longitudinal pull x = x0 - 0.102 * front_w(x0) by bisection.
    float lo = std::clamp(x, 0.5f, kFrontTip - 0.002f);
    float hi = std::min(x + 0.12f, kFrontTip - 0.001f);
    for (int it = 0; it < 12; ++it) {
        const float mid = 0.5f * (lo + hi);
        const float fx = mid - 0.102f * smooth01(1.42f, 1.94f, mid);
        if (fx < x) lo = mid;
        else hi = mid;
    }
    const float x0 = 0.5f * (lo + hi);
    const float front_w = smooth01(1.42f, 1.94f, x0);
    const float hw_full = fd3s_base_hw(x0, af, ar);
    float w_end = 1.0f;
    if (x0 > kFrontJoin) {
        const float sin_phi = std::clamp((x0 - kFrontJoin) / (kFrontTip - kFrontJoin), 0.0f, 0.999f);
        const float cos_phi = std::sqrt(std::max(1.0f - sin_phi * sin_phi, 0.0f));
        w_end = std::pow(cos_phi, 0.74f);
    }
    const float hw = hw_full * w_end;
    const float z_shoulder = std::max(std::min(hw * 0.828f, 0.880f), 0.12f);
    const float yb = body_yb(x0);
    const float yh = body_yh(x0);

    if (az <= z_shoulder) {
        const float u = std::clamp(1.0f - az / z_shoulder, 0.0f, 1.0f);
        return yh + top_deck_dy(x0, u, front_w);
    }

    // Outside z_shoulder: invert the exact upper bodyside shoulder roll curve (t in [0.45, 1.0])
    // so closed pop-up outer corners track the curved fender shoulder with zero lift or gap!
    static const std::array<float, 8> kt{0.00f, 0.10f, 0.24f, 0.42f, 0.60f, 0.78f, 0.91f, 1.00f};
    const float waist_mask = smooth01(-1.05f, -0.55f, x0) * (1.0f - smooth01(0.50f, 0.95f, x0));
    const float lower_tuck = mixf(0.935f, 0.855f, waist_mask);
    const std::array<float, 8> kz{lower_tuck, mixf(lower_tuck, 0.975f, 0.48f), 0.985f, 1.000f,
                                  0.992f,     0.955f,                          0.892f, 0.828f};
    float t_lo = 0.45f, t_hi = 1.0f;
    for (int it = 0; it < 12; ++it) {
        const float tm = 0.5f * (t_lo + t_hi);
        const float ym = yb + (yh - yb) * tm;
        float zf = curve(kt, kz, tm);
        if (front_w > 0.0f) {
            const float end_round = 1.0f - 0.06f * std::pow(1.0f - std::sin(tm * kPiF), 1.6f);
            zf *= mixf(1.0f, end_round, front_w);
        }
        const float dx = (x - af) / 0.46f;
        const float dy = (ym - 0.56f) / 0.26f;
        const float swell = std::exp(-(dx * dx * 1.9f + dy * dy * 1.4f));
        zf = std::min(1.015f, zf + 0.022f * swell * (1.0f - front_w));
        const float zm = std::min(hw * zf, 0.880f);
        if (zm > az) t_lo = tm;
        else t_hi = tm;
    }
    return yb + (yh - yb) * (0.5f * (t_lo + t_hi));
}

/// Signed distance for a 2D rounded rectangle centered at (cx, cy) with half-extents (hx, hy)
/// and corner radius `r`. Negative inside opening, positive outside.
float sdf_rbox(float x, float y, float cx, float cy, float hx, float hy, float r) {
    const float qx = std::abs(x - cx) - (hx - r);
    const float qy = std::abs(y - cy) - (hy - r);
    return std::hypot(std::max(qx, 0.0f), std::max(qy, 0.0f)) + std::min(std::max(qx, qy), 0.0f) -
           r;
}

/// Series 8 central smiling radiator/intercooler opening SDF (negative inside opening).
float sdf_s8_center_mouth(float y, float z) {
    // Subtle smiling trapezoid: slightly wider near the top brow than at the bottom chin.
    const float t_y = std::clamp((y - 0.205f) / 0.125f, 0.0f, 1.0f);
    const float hz = mixf(0.335f, 0.375f, t_y);
    return sdf_rbox(z, y, 0.0f, 0.268f, hz, 0.062f, 0.036f);
}

/// Series 8 outboard oil-cooler / brake duct opening SDF (negative inside opening).
float sdf_s8_oil_duct(float y, float az) {
    return sdf_rbox(az, y, 0.592f, 0.260f, 0.122f, 0.047f, 0.026f);
}

/// Series 8 almond / cat-eye combination lamp pocket SDF (negative inside pocket).
float sdf_s8_almond_lamp(float y, float az) {
    // Swept almond contour: narrow inboard tip at az=0.43, arched upper brow peaking at az=0.60,
    // gracefully lifted outboard tail at az=0.73 (matches Mazda Museum Spirit R macro).
    const float u = (az - 0.580f) / 0.145f;
    if (std::abs(u) >= 1.18f) return 0.10f;
    const float u_cl = std::clamp(u, -0.995f, 0.995f);
    const float env = std::pow(std::max(1.0f - u_cl * u_cl, 0.0f), 0.62f);
    const float yc = 0.382f + 0.015f * u_cl;
    const float half_h = 0.042f * env;
    const float dy = std::abs(y - yc) - half_h;
    const float dz = (std::abs(u) - 1.0f) * 0.145f;
    return std::max(dy, dz);
}

/// Rounded-teardrop FD3S pop-up headlight lid cutout SDF in (x, |z|); negative inside cutout.
float sdf_popup_lid(float x, float az, float inset = 0.0f) {
    const float x0 = kHeadlightHingeX + inset;
    const float x1 = 1.775f - inset;
    const float z0 = 0.392f + inset;
    const float z1 = 0.678f - inset;
    // Gently tapered & heavily rounded front-outer teardrop corner hugging the upper fender curve.
    const float tx = std::clamp((x - x0) / std::max(x1 - x0, 0.01f), 0.0f, 1.0f);
    const float z_in = z0 + 0.024f * tx;
    const float z_out = z1 - 0.044f * tx * tx;
    const float cx = 0.5f * (x0 + x1);
    const float cz = 0.5f * (z_in + z_out);
    const float hx = 0.5f * (x1 - x0);
    const float hz = 0.5f * (z_out - z_in);
    // Larger corner radius on the front corners (0.088 m) than rear hinge corners (0.020 m).
    const float r = mixf(0.020f, 0.088f, smooth01(0.32f, 0.85f, tx));
    return sdf_rbox(x, az, cx, cz, hx, hz, std::min(r, std::min(hx, hz) - 0.002f));
}

/// Clips a list of triangles against the exterior (sdf >= 0) of an arbitrary 3D SDF.
template <typename SdfFn>
void clip_tris_outside_sdf(std::vector<std::array<ClipVert, 3>>& tris, SdfFn&& sdf_fn) {
    std::vector<std::array<ClipVert, 3>> out;
    out.reserve(tris.size());
    for (const auto& tri : tris) {
        const std::array<float, 3> d{sdf_fn(tri[0].p), sdf_fn(tri[1].p), sdf_fn(tri[2].p)};
        if (d[0] >= 0.0f && d[1] >= 0.0f && d[2] >= 0.0f) {
            out.push_back(tri);
            continue;
        }
        if (d[0] <= 0.0f && d[1] <= 0.0f && d[2] <= 0.0f) continue;
        std::array<ClipVert, 4> poly{};
        int count = 0;
        for (int k = 0; k < 3; ++k) {
            const int kn = (k + 1) % 3;
            const bool in_k = d[static_cast<std::size_t>(k)] >= 0.0f;
            const bool in_n = d[static_cast<std::size_t>(kn)] >= 0.0f;
            if (in_k) poly[static_cast<std::size_t>(count++)] = tri[static_cast<std::size_t>(k)];
            if (in_k != in_n) {
                const float dk = d[static_cast<std::size_t>(k)];
                const float dn = d[static_cast<std::size_t>(kn)];
                const float t = std::clamp(dk / (dk - dn), 0.0f, 1.0f);
                ClipVert cv{};
                cv.p = lerp(tri[static_cast<std::size_t>(k)].p,
                            tri[static_cast<std::size_t>(kn)].p, t);
                cv.n = normalize(lerp(tri[static_cast<std::size_t>(k)].n,
                                      tri[static_cast<std::size_t>(kn)].n, t));
                poly[static_cast<std::size_t>(count++)] = cv;
            }
        }
        for (int k = 1; k + 1 < count; ++k) {
            out.push_back({poly[0], poly[static_cast<std::size_t>(k)],
                           poly[static_cast<std::size_t>(k + 1)]});
        }
    }
    tris.swap(out);
}

/// Emits a 3D concave circular parabolic reflector bowl + central chrome bulb dome along `axis`.
void add_reflector_bowl(MeshBuilder& mb, V3 rim_center, V3 out_axis, float radius, float depth,
                        int segs, Color col, float m, bool add_bulb) {
    const V3 ref = std::abs(out_axis.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0};
    const V3 u = normalize(cross(out_axis, ref));
    const V3 v = cross(out_axis, u);
    constexpr int kRings = 5;
    for (int ir = 0; ir < kRings; ++ir) {
        const float t0 = static_cast<float>(ir) / static_cast<float>(kRings);
        const float t1 = static_cast<float>(ir + 1) / static_cast<float>(kRings);
        const float r0 = radius * (1.0f - t0);
        const float r1 = radius * (1.0f - t1);
        const float d0 = depth * (1.0f - (1.0f - t0) * (1.0f - t0));
        const float d1 = depth * (1.0f - (1.0f - t1) * (1.0f - t1));
        for (int i = 0; i < segs; ++i) {
            const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(segs);
            const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(segs);
            const V3 dir0 = u * std::cos(a0) + v * std::sin(a0);
            const V3 dir1 = u * std::cos(a1) + v * std::sin(a1);
            const V3 p00 = rim_center - out_axis * d0 + dir0 * r0;
            const V3 p10 = rim_center - out_axis * d0 + dir1 * r0;
            const V3 p11 = rim_center - out_axis * d1 + dir1 * r1;
            const V3 p01 = rim_center - out_axis * d1 + dir0 * r1;
            const float slope0 = 2.0f * depth * (1.0f - t0) / std::max(radius, 1e-4f);
            const float slope1 = 2.0f * depth * (1.0f - t1) / std::max(radius, 1e-4f);
            const V3 n00 = normalize(out_axis - dir0 * slope0);
            const V3 n10 = normalize(out_axis - dir1 * slope0);
            const V3 n11 = normalize(out_axis - dir1 * slope1);
            const V3 n01 = normalize(out_axis - dir0 * slope1);
            if (length(cross(p10 - p00, p11 - p00)) > 1e-10f) {
                mb.vertex(p00, n00, col, m);
                mb.vertex(p10, n10, col, m);
                mb.vertex(p11, n11, col, m);
            }
            if (r1 > 1e-5f && length(cross(p11 - p00, p01 - p00)) > 1e-10f) {
                mb.vertex(p00, n00, col, m);
                mb.vertex(p11, n11, col, m);
                mb.vertex(p01, n01, col, m);
            }
        }
    }
    if (add_bulb) {
        add_ellipsoid(mb, rim_center - out_axis * (depth * 0.62f),
                      {radius * 0.28f, radius * 0.28f, radius * 0.28f}, 6, 10,
                      {0.92f, 0.94f, 0.98f}, mat::Chrome);
    }
}

/// Emits a smooth 3D recessed painted-to-dark intake tunnel following an arbitrary closed loop
/// on the curved front bumper surface.
void add_bumper_recess_tunnel(MeshBuilder& mb, const std::vector<std::pair<float, float>>& loop_zy,
                              float depth, float af, float ar, Color paint, Color dark,
                              bool dark_inner_wall) {
    const std::size_t n = loop_zy.size();
    // 3 smooth painted fillet rings rolling 24 mm inward, then deep dark duct tunnel to `depth`.
    const std::array<float, 5> depths{0.0f, 0.008f, 0.018f, 0.028f, depth};
    const std::array<float, 5> scales{1.0f, 0.985f, 0.960f, 0.940f, 0.880f};
    float cz = 0.0f, cy = 0.0f;
    for (const auto& [z, y] : loop_zy) {
        cz += z;
        cy += y;
    }
    cz /= static_cast<float>(n);
    cy /= static_cast<float>(n);

    auto ring_pt = [&](std::size_t i, std::size_t r) -> V3 {
        const float z = mixf(cz, loop_zy[i].first, scales[r]);
        const float y = mixf(cy, loop_zy[i].second, scales[r]);
        const float x = eval_nose_surface_x(y, std::abs(z), af, ar) - depths[r];
        return {x, y, z};
    };
    for (std::size_t r = 0; r + 1 < depths.size(); ++r) {
        const bool is_dark = dark_inner_wall && r >= 2;
        const Color col = is_dark ? dark : paint;
        const float mat_id = is_dark ? mat::Trim : mat::Paint;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t in = (i + 1) % n;
            const V3 a = ring_pt(i, r), b = ring_pt(in, r);
            const V3 c = ring_pt(in, r + 1), d = ring_pt(i, r + 1);
            if (length(cross(b - a, c - a)) > 1e-10f) mb.tri_auto(a, b, c, col, mat_id);
            if (length(cross(c - a, d - a)) > 1e-10f) mb.tri_auto(a, c, d, col, mat_id);
        }
    }
    // Back closing wall deep inside the recess so light never passes through the nose.
    const V3 back_c{eval_nose_surface_x(cy, std::abs(cz), af, ar) - depth, cy, cz};
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t in = (i + 1) % n;
        const V3 a = ring_pt(i, depths.size() - 1);
        const V3 b = ring_pt(in, depths.size() - 1);
        if (length(cross(a - back_c, b - back_c)) > 1e-10f) {
            mb.tri(back_c, a, b, {1, 0, 0}, dark, mat::Trim);
        }
    }
}

/// Smooth polynomial max for Class-A C1 corner filleting on curved window daylight openings.
float smax_f(float a, float b, float k) {
    const float h = std::max(k - std::abs(a - b), 0.0f) / std::max(k, 1e-5f);
    return std::max(a, b) + h * h * k * 0.25f;
}

// --------------------------------------------------------------------------------------------
// Unified C2 compound-curved FD3S greenhouse dome (A-pillars + Aero-Wave double-bubble roof +
// wide sweeping C-pillar sails + 3 analytically clipped flush curved window openings).
// Shared verbatim between build_car_body (painted skin, weatherstrips, headliner) and
// build_car_glass (windshield, one-piece teardrop side glass, bubble fastback hatch) so window
// seams have guaranteed 0.00 mm gap and continuous liquid highlights!
// --------------------------------------------------------------------------------------------
constexpr int kGhRear = 18;
constexpr int kGhMid = 40;
constexpr int kGhFront = 18;
constexpr int kGhStations = kGhRear + kGhMid + kGhFront;  // 76 longitudinal intervals
constexpr int kGhSide = 14;                               // 0..14: beltline -> roof rail
constexpr int kGhRoof = 8;                                // 14..22: roof rail -> centerline
constexpr int kGhProf = kGhSide + kGhRoof + 1;            // 23 points per half-section

V3 eval_greenhouse_pt(int i, int j) {
    float x0 = 0.0f;
    float w_end = 1.0f;
    bool at_apex = false;
    if (i <= kGhRear) {
        const float phi =
            (1.0f - static_cast<float>(i) / static_cast<float>(kGhRear)) * (0.5f * kPiF);
        x0 = -1.26f + (-1.72f - (-1.26f)) * std::sin(phi);
        w_end = (i == 0) ? 0.0f : std::pow(std::max(std::cos(phi), 0.0f), 0.56f);
        at_apex = (i == 0);
    } else if (i <= kGhRear + kGhMid) {
        const float t = static_cast<float>(i - kGhRear) / static_cast<float>(kGhMid);
        x0 = mixf(-1.26f, 0.08f, t);
        w_end = 1.0f;
    } else {
        const float phi = static_cast<float>(i - kGhRear - kGhMid) /
                          static_cast<float>(kGhFront) * (0.5f * kPiF);
        x0 = 0.08f + (0.52f - 0.08f) * std::sin(phi);
        w_end = (i == kGhStations) ? 0.0f : std::pow(std::max(std::cos(phi), 0.0f), 0.48f);
        at_apex = (i == kGhStations);
    }

    // Monotonic C1 mapping from lower beltline station x0 up to the roof rail x_rail:
    // yields authentic 60-deg raked windshield (+0.52 -> -0.02) and sweeping 22-deg bubble fastback
    // rear hatch (-1.74 -> -0.84).
    static const std::array<float, 6> kxb{-1.74f, -1.26f, -0.82f, -0.44f, 0.08f, 0.52f};
    static const std::array<float, 6> kxr{-0.84f, -0.72f, -0.56f, -0.42f, -0.18f, -0.02f};
    const float x_rail = curve(kxb, kxr, x0);

    const float y_base = body_yh(x0) - 0.012f;
    const float z_base = mixf(0.672f, 0.685f, smooth01(-1.60f, 0.40f, x0)) * w_end;

    const float roof_t = std::clamp((x_rail + 0.84f) / 0.82f, 0.0f, 1.0f);
    const float roof_arch = std::sin(roof_t * kPiF);
    const float y_rail = 1.168f + 0.016f * roof_arch;
    const float z_rail = (0.506f + 0.024f * roof_arch) * w_end;

    float x = 0.0f, y = 0.0f, z = 0.0f;
    if (j <= kGhSide) {
        const float t = static_cast<float>(j) / static_cast<float>(kGhSide);
        const float st = std::sin(t * kPiF);
        const float front_bow = 0.024f * st * smooth01(-0.05f, 0.45f, x0);
        const float rear_bubble = -0.036f * st * smooth01(-0.90f, -1.65f, x0);
        x = mixf(x0, x_rail, t) + front_bow + rear_bubble;
        y = mixf(y_base, y_rail, t) +
            0.030f * st * (0.45f + 0.55f * smooth01(-0.85f, -1.62f, x0));
        z = mixf(z_base, z_rail, t) + 0.026f * st * w_end;
    } else {
        const float u = static_cast<float>(j - kGhSide) / static_cast<float>(kGhRoof);
        // Smooth dome roll-back along z = 0 + roof_arch-scaled Aero-Wave double-bubble crown
        // eliminates any header step/crease above the windshield or rear hatch!
        const float hdr_roll = (x0 > -0.44f ? -0.055f : 0.060f) * std::sin(u * 0.5f * kPiF) *
                               (1.0f - w_end);
        x = x_rail + hdr_roll;
        z = z_rail * (1.0f - u);
        const float bubble_crown =
            mixf(0.014f, 0.048f, roof_arch) * std::sin(u * mixf(0.50f, 0.65f, roof_arch) * kPiF);
        const float center_valley = -0.016f * smooth01(0.55f, 1.0f, u) * roof_arch;
        y = y_rail + bubble_crown + center_valley;
    }
    if (at_apex) z = 0.0f;
    return {x, y, z};
}

/// Front curved windshield daylight opening SDF (negative inside glass opening).
float sdf_windshield(const V3& p) {
    if (p.x < -0.10f) return 0.25f;
    const float ty = std::clamp((p.y - 0.825f) / (1.162f - 0.825f), 0.0f, 1.0f);
    // Slender authentic FD3S A-pillars (~56 mm wide) framing wide curved windshield!
    const float hz = mixf(0.608f, 0.468f, ty);
    return sdf_rbox(p.z, p.y, 0.0f, 0.994f, hz, 0.166f, 0.044f);
}

/// One-piece curved FD3S teardrop side window SDF (NO B-pillar split; negative inside glass).
/// Matches spirit_r_3.jpg: slender raked A-pillar, sweeping teardrop arc, graceful C-pillar sail.
float sdf_side_window(const V3& p) {
    const float az = std::abs(p.z);
    if (az < 0.44f || p.x < -0.94f || p.x > 0.48f) return 0.25f;
    const float d_bot = (body_yh(p.x) + 0.012f) - p.y;
    // Slender A-pillar inner edge tracking parallel to windshield edge (+0.425, 0.825) -> (+0.01, 1.15).
    const float d_front = (p.x - 0.425f) * 0.616f + (p.y - 0.825f) * 0.788f;
    // Sweeping roof rail + authentic rounded teardrop rear corner closing cleanly at x = -0.845!
    const float ex = (p.x + 0.345f) / 0.500f;
    const float ey = (p.y - 0.872f) / 0.278f;
    const float d_arc = (std::hypot(ex, ey) - 1.0f) * 0.35f;
    return smax_f(smax_f(d_bot, d_front, 0.024f), d_arc, 0.024f);
}

/// Compound-curved rounded-oval bubble fastback rear hatch glass SDF (negative inside glass).
/// Wraps wide enough around the rear fastback slope to be visibly curved in pure side profile!
float sdf_rear_hatch(const V3& p) {
    if (p.x > -0.82f || p.y < 0.865f) return 0.25f;
    const float tx = std::clamp((p.x - (-1.66f)) / (-0.87f - (-1.66f)), 0.0f, 1.0f);
    const float hz = mixf(0.515f, 0.455f, tx) + 0.072f * std::sin(tx * kPiF);
    const float rc = mixf(0.145f, 0.068f, tx);
    return sdf_rbox(p.x, p.z, -1.265f, 0.0f, 0.395f, hz, rc);
}

/// Clips triangles keeping ONLY the interior (sdf <= 0) of an SDF — inverse of clip_tris_outside_sdf.
template <typename SdfFn>
void clip_tris_inside_sdf(std::vector<std::array<ClipVert, 3>>& tris, SdfFn&& sdf_fn) {
    clip_tris_outside_sdf(tris, [&](const V3& p) { return -sdf_fn(p); });
}

/// Evaluates rear tail surface X at height y and lateral distance |z| on the curved rear fascia.
float eval_rear_surface_x(float y, float az, float af, float ar) {
    const float hw_r = fd3s_base_hw(kRearJoin, af, ar);
    const float yb = body_yb(-1.98f);
    const float yh = body_yh(-1.98f);
    const float v_side = std::clamp((y - yb) / std::max(yh - yb, 0.12f), 0.0f, 1.0f);
    const float t_under = smooth01(0.42f, 0.0f, v_side);
    const float t_fascia = smooth01(0.46f, 0.72f, v_side);
    const float t_deck = smooth01(0.76f, 1.0f, v_side);
    const float dx_r = 0.125f * std::pow(t_under, 1.50f) + 0.052f * t_fascia + 0.055f * t_deck;
    const float end_round = 1.0f - 0.06f * std::pow(1.0f - std::sin(v_side * kPiF), 1.6f);
    const float w_ratio = std::clamp(az / std::max(hw_r * end_round, 0.01f), 0.0f, 0.999f);
    const float cos_phi = std::pow(w_ratio, 1.0f / 0.70f);
    const float sin_phi = std::sqrt(std::max(1.0f - cos_phi * cos_phi, 0.0f));
    const float x0 = kRearJoin + (kRearTip - kRearJoin) * sin_phi;
    const float rear_w = smooth01(-1.46f, -1.94f, x0);
    return x0 + rear_w * dx_r;
}

V3 eval_rear_normal(float y, float z, float af, float ar) {
    const float az = std::abs(z);
    const float dz_e = 0.006f;
    const float dy_e = 0.006f;
    const float xa = eval_rear_surface_x(y, std::max(0.0f, az - dz_e), af, ar);
    const float xb = eval_rear_surface_x(y, az + dz_e, af, ar);
    const float dxdz = (xb - xa) / (2.0f * dz_e);
    const float ya = eval_rear_surface_x(y - dy_e, az, af, ar);
    const float yb = eval_rear_surface_x(y + dy_e, az, af, ar);
    const float dxdy = (yb - ya) / (2.0f * dy_e);
    const float sz = (z < 0.0f) ? -1.0f : 1.0f;
    return normalize({-1.0f, dxdy, dxdz * sz});
}

/// Iconic Kouki (KOITO 220-61859) "sunglasses" curved smoked taillight silhouette SDF in (y, |z|).
/// Negative inside the smoked taillight bar; positive on surrounding painted rear fascia.
float sdf_kouki_bar(float y, float az) {
    if (az > 0.78f || y < 0.65f || y > 0.87f) return 0.15f;
    // Upper continuous brow drops gently 8 mm toward outer wrap; matches semicircular endcap C1!
    const float y_top = 0.836f - 0.006f * smooth01(0.40f, 0.655f, az);
    // Lower S-curve bridge: sits high (0.782 m) across center badge panel, sweeps smoothly down
    // across az in [0.325, 0.435] to 0.696 m under the wide triple-round outer pods!
    const float pod_w = smooth01(0.325f, 0.435f, az);
    const float y_bot = mixf(0.782f, 0.696f, pod_w);
    const float cy = 0.5f * (y_top + y_bot);
    const float hy = 0.5f * (y_top - y_bot);
    // Tangent C1 semicircular outer wrap endcap at az = 0.655, cy = 0.763, radius = 0.067 m!
    const float d_main = std::max(std::abs(y - cy) - hy, az - 0.655f);
    const float d_end = std::hypot(az - 0.655f, y - 0.763f) - 0.067f;
    return std::min(d_main, d_end);
}

/// Recessed trapezoidal JDM 330x165 mm rear license plate pocket SDF (negative inside pocket).
float sdf_rear_plate_pocket(float y, float z) {
    const float ty = std::clamp((y - 0.278f) / (0.456f - 0.278f), 0.0f, 1.0f);
    const float hz = mixf(0.172f, 0.184f, ty);
    return sdf_rbox(z, y, 0.0f, 0.367f, hz, 0.089f, 0.014f);
}

/// Emits a smooth 3D recessed pocket wall along a closed (z, y) loop on the curved rear fascia.
void add_rear_recess_tunnel(MeshBuilder& mb, const std::vector<std::pair<float, float>>& loop_zy,
                            float depth, float af, float ar, Color outer_col, float outer_mat,
                            Color inner_col, float inner_mat) {
    const std::size_t n = loop_zy.size();
    const std::array<float, 4> depths{0.0f, 0.008f, 0.018f, depth};
    const std::array<float, 4> scales{1.0f, 0.990f, 0.976f, 0.945f};
    float cz = 0.0f, cy = 0.0f;
    for (const auto& [z, y] : loop_zy) {
        cz += z;
        cy += y;
    }
    cz /= static_cast<float>(n);
    cy /= static_cast<float>(n);
    auto ring_pt = [&](std::size_t i, std::size_t r) -> V3 {
        const float z = mixf(cz, loop_zy[i].first, scales[r]);
        const float y = mixf(cy, loop_zy[i].second, scales[r]);
        const float x = eval_rear_surface_x(y, std::abs(z), af, ar) + depths[r];
        return {x, y, z};
    };
    for (std::size_t r = 0; r + 1 < depths.size(); ++r) {
        const Color col = (r < 2) ? outer_col : inner_col;
        const float m = (r < 2) ? outer_mat : inner_mat;
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t in = (i + 1) % n;
            const V3 a = ring_pt(i, r), b = ring_pt(in, r);
            const V3 c = ring_pt(in, r + 1), d = ring_pt(i, r + 1);
            if (length(cross(b - a, c - a)) > 1e-10f) mb.tri_auto(a, b, c, col, m);
            if (length(cross(c - a, d - a)) > 1e-10f) mb.tri_auto(a, c, d, col, m);
        }
    }
    const V3 back_c{eval_rear_surface_x(cy, std::abs(cz), af, ar) + depth, cy, cz};
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t in = (i + 1) % n;
        const V3 a = ring_pt(i, depths.size() - 1);
        const V3 b = ring_pt(in, depths.size() - 1);
        if (length(cross(a - back_c, b - back_c)) > 1e-10f) {
            mb.tri(back_c, b, a, {-1, 0, 0}, inner_col, inner_mat);
        }
    }
}

}  // namespace

namespace {

/// Eased stretch past one start point: u in [0, 1] across the blend, then constant scale k.
float overhang_offset(float d, float k) {
    if (d <= 0.0f) return d;
    const float w = kOverhangBlend;
    if (d >= w) return w * (1.0f + 0.5f * (k - 1.0f)) + (d - w) * k;
    const float u = d / w;
    return w * (u + (k - 1.0f) * (u * u * u - 0.5f * u * u * u * u));
}

float overhang_offset_slope(float d, float k) {
    if (d <= 0.0f) return 1.0f;
    if (d >= kOverhangBlend) return k;
    const float u = d / kOverhangBlend;
    return 1.0f + (k - 1.0f) * u * u * (3.0f - 2.0f * u);
}

float overhang_offset_inverse(float e, float k) {
    if (e <= 0.0f) return e;
    const float w = kOverhangBlend;
    const float e_w = w * (1.0f + 0.5f * (k - 1.0f));
    if (e >= e_w) return w + (e - e_w) / k;
    float d = e;  // Newton on a monotone quartic; slope stays within [min(1,k), max(1,k)].
    for (int i = 0; i < 8; ++i) d -= (overhang_offset(d, k) - e) / overhang_offset_slope(d, k);
    return d;
}

/// Moves every vertex from the design grid to the FD3S overhangs. `x0` is the frame origin's
/// car-local x (the pop-up hinge for pods), which must lie in the identity span.
void apply_overhangs(std::vector<Vertex>& verts, float x0 = 0.0f) {
    for (Vertex& v : verts) {
        const float x = v.px + x0;
        const float k = overhang_slope(x);
        v.px = overhang_x(x) - x0;
        if (k != 1.0f) {
            // Normals transform by the inverse transpose of diag(k, 1, 1).
            const V3 n = normalize(V3{v.nx / k, v.ny, v.nz});
            v.nx = n.x;
            v.ny = n.y;
            v.nz = n.z;
        }
    }
}

}  // namespace

float overhang_x(float x) {
    if (x > kOverhangFrontStart)
        return kOverhangFrontStart + overhang_offset(x - kOverhangFrontStart, kOverhangFrontScale);
    if (x < -kOverhangRearStart)
        return -kOverhangRearStart - overhang_offset(-kOverhangRearStart - x, kOverhangRearScale);
    return x;
}

float overhang_slope(float x) {
    if (x > kOverhangFrontStart)
        return overhang_offset_slope(x - kOverhangFrontStart, kOverhangFrontScale);
    if (x < -kOverhangRearStart)
        return overhang_offset_slope(-kOverhangRearStart - x, kOverhangRearScale);
    return 1.0f;
}

float overhang_design_x(float x) {
    if (x > kOverhangFrontStart)
        return kOverhangFrontStart +
               overhang_offset_inverse(x - kOverhangFrontStart, kOverhangFrontScale);
    if (x < -kOverhangRearStart)
        return -kOverhangRearStart -
               overhang_offset_inverse(-kOverhangRearStart - x, kOverhangRearScale);
    return x;
}

namespace {

float fit_smooth01(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float fit_smooth01_slope(float a, float b, float x) {
    const float t = (x - a) / (b - a);
    if (t <= 0.0f || t >= 1.0f) return 0.0f;
    return 6.0f * t * (1.0f - t) / (b - a);
}

/// Uniform cubic B-spline over a control grid, so the field and its curvature are continuous
/// (a smoothstepped bilinear lookup ripples reflections at every 0.2 m cell). Control indices
/// clamp at the edges, so the field flattens out smoothly beyond the grid.
template <std::size_t NX, std::size_t NY>
float fit_lookup(const std::array<std::array<float, NY>, NX>& g, const std::array<float, NX>& gx,
                 const std::array<float, NY>& gy, float x, float y) {
    auto weights = [](float t) {
        const float t2 = t * t, t3 = t2 * t;
        return std::array<float, 4>{(1.0f - t) * (1.0f - t) * (1.0f - t) / 6.0f,
                                    (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f,
                                    (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f, t3 / 6.0f};
    };
    constexpr int nx = static_cast<int>(NX);
    constexpr int ny = static_cast<int>(NY);
    const float fx =
        std::clamp((x - gx.front()) / (gx[1] - gx[0]), -2.0f, static_cast<float>(nx + 1));
    const float fy =
        std::clamp((y - gy.front()) / (gy[1] - gy[0]), -2.0f, static_cast<float>(ny + 1));
    const int ix = static_cast<int>(std::floor(fx));
    const int iy = static_cast<int>(std::floor(fy));
    const std::array<float, 4> wx = weights(fx - static_cast<float>(ix));
    const std::array<float, 4> wy = weights(fy - static_cast<float>(iy));
    float sum = 0.0f;
    for (int a = 0; a < 4; ++a) {
        const auto i = static_cast<std::size_t>(std::clamp(ix + a - 1, 0, nx - 1));
        for (int b = 0; b < 4; ++b) {
            const auto j = static_cast<std::size_t>(std::clamp(iy + b - 1, 0, ny - 1));
            sum += g[i][j] * wx[static_cast<std::size_t>(a)] * wy[static_cast<std::size_t>(b)];
        }
    }
    return sum;
}

constexpr float kFitLiftFrom = 0.58f;  ///< height lift fades in from here...
constexpr float kFitLiftFull = 0.80f;  ///< ...to full strength here

/// A bolt-on part (vertex range) that keeps its shape and follows the panel it is mounted on:
/// it moves by the fit's displacement at `anchor`.
struct RigidPart {
    std::size_t begin, end;
    V3 anchor;
};

/// Moves body vertices onto the fitted shape. `origin` is the frame origin in car-local
/// coordinates (the pop-up hinge for pods). Normals use the inverse transpose of the map's
/// Jacobian, taken by central differences.
void apply_body_fit(std::vector<Vertex>& verts, V3 origin = {0.0f, 0.0f, 0.0f},
                    const std::vector<RigidPart>& rigid = {}) {
    constexpr float h = 1e-3f;
    for (const RigidPart& part : rigid) {
        const V3 shift = body_fit(part.anchor) - part.anchor;
        for (std::size_t i = part.begin; i < part.end; ++i) {
            verts[i].px += shift.x;
            verts[i].py += shift.y;
            verts[i].pz += shift.z;
        }
    }
    for (std::size_t i = 0; i < verts.size(); ++i) {
        if (std::any_of(rigid.begin(), rigid.end(), [i](const RigidPart& part) {
                return i >= part.begin && i < part.end;
            })) {
            continue;
        }
        Vertex& v = verts[i];
        const V3 p = origin + V3{v.px, v.py, v.pz};
        const V3 q = body_fit(p);
        auto column = [&](V3 e) { return (body_fit(p + e) - body_fit(p - e)) * (0.5f / h); };
        const V3 a = column({h, 0.0f, 0.0f});
        const V3 b = column({0.0f, h, 0.0f});
        const V3 c = column({0.0f, 0.0f, h});
        // det(J) * J^-T has columns b x c, c x a, a x b; det > 0, so normalising removes it.
        const V3 n = normalize(cross(b, c) * v.nx + cross(c, a) * v.ny + cross(a, b) * v.nz);
        v.px = q.x - origin.x;
        v.py = q.y - origin.y;
        v.pz = q.z - origin.z;
        v.nx = n.x;
        v.ny = n.y;
        v.nz = n.z;
    }
}

}  // namespace

V3 body_fit(V3 p) {
    const float s = fit_lookup(fit::kWidthScale, fit::kX, fit::kY, p.x, p.y);
    const float z = p.z * s;
    const float lift = fit_lookup(fit::kHeightOffset, fit::kX, fit::kZ, p.x, std::abs(z));
    return {p.x, p.y + lift * fit_smooth01(kFitLiftFrom, kFitLiftFull, p.y), z};
}

V3 body_fit_inverse(V3 q) {
    const float lift = fit_lookup(fit::kHeightOffset, fit::kX, fit::kZ, q.x, std::abs(q.z));
    // Solve y + lift * smooth01(y) = q.y; |lift| < 0.1 keeps the left side monotone in y.
    float y = q.y;
    for (int i = 0; i < 6; ++i) {
        y -= (y + lift * fit_smooth01(kFitLiftFrom, kFitLiftFull, y) - q.y) /
             (1.0f + lift * fit_smooth01_slope(kFitLiftFrom, kFitLiftFull, y));
    }
    return {q.x, y, q.z / fit_lookup(fit::kWidthScale, fit::kX, fit::kY, q.x, y)};
}

namespace {

template <std::size_t N>
void append_msl_array(std::string& out, const char* name, const std::array<float, N>& a) {
    char buf[64];
    out += "constant float ";
    out += name;
    out += "[" + std::to_string(N) + "] = {";
    for (std::size_t i = 0; i < N; ++i) {
        std::snprintf(buf, sizeof buf, "%s%.9g", i ? ", " : "", static_cast<double>(a[i]));
        out += buf;
    }
    out += "};\n";
}

template <std::size_t NX, std::size_t NY>
void append_msl_table(std::string& out, const char* name,
                      const std::array<std::array<float, NY>, NX>& g) {
    char buf[64];
    out += "constant float ";
    out += name;
    out += "[" + std::to_string(NX) + "][" + std::to_string(NY) + "] = {";
    for (std::size_t i = 0; i < NX; ++i) {
        out += i ? ", {" : "{";
        for (std::size_t j = 0; j < NY; ++j) {
            std::snprintf(buf, sizeof buf, "%s%.9g", j ? ", " : "", static_cast<double>(g[i][j]));
            out += buf;
        }
        out += "}";
    }
    out += "};\n";
}

}  // namespace

std::string car_shape_msl_constants() {
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "constant float kOverhangFrontStart = %.9g;\n"
                  "constant float kOverhangRearStart = %.9g;\n"
                  "constant float kOverhangBlend = %.9g;\n"
                  "constant float kOverhangFrontScale = %.9g;\n"
                  "constant float kOverhangRearScale = %.9g;\n"
                  "constant float kFitLiftFrom = %.9g;\n"
                  "constant float kFitLiftFull = %.9g;\n",
                  static_cast<double>(kOverhangFrontStart), static_cast<double>(kOverhangRearStart),
                  static_cast<double>(kOverhangBlend), static_cast<double>(kOverhangFrontScale),
                  static_cast<double>(kOverhangRearScale), static_cast<double>(kFitLiftFrom),
                  static_cast<double>(kFitLiftFull));
    std::string out = buf;
    append_msl_array(out, "kFitX", fit::kX);
    append_msl_array(out, "kFitY", fit::kY);
    append_msl_array(out, "kFitZ", fit::kZ);
    append_msl_table(out, "kFitWidthScale", fit::kWidthScale);
    append_msl_table(out, "kFitHeightOffset", fit::kHeightOffset);
    return out;
}

std::vector<Vertex> build_car_body(const drift::VehicleParams& p) {
    MeshBuilder mb;
    const float af = static_cast<float>(p.cg_to_front);
    const float ar = static_cast<float>(-p.cg_to_rear());
    const Color paint{1.0f, 1.0f, 1.0f};  // modulated by FrameUniforms::paint_color in scene_fs
    const Color trim{0.025f, 0.026f, 0.030f};
    const Color interior{0.030f, 0.032f, 0.038f};
    const Color alloy{0.76f, 0.78f, 0.82f};
    const Color chrome{0.92f, 0.94f, 0.97f};
    const Color dark_acrylic{0.014f, 0.012f, 0.014f};

    // ---- 1. Pre-evaluate Class-A compound-curved lower body shell grid (zero flat end-caps) -
    std::vector<StationParam> params(kStations + 1);
    std::vector<std::array<V3, kProfPts>> grid(kStations + 1);
    for (int i = 0; i <= kStations; ++i) {
        params[static_cast<std::size_t>(i)] = station_param(i);
        for (int j = 0; j < kProfPts; ++j) {
            grid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                eval_lower_shell_pt(params[static_cast<std::size_t>(i)], j, af, ar);
        }
    }

    // Smooth C2 central-difference normals (exact mirror symmetry nz=0 on nose/tail apexes & z=0).
    auto skin_normal = [&](int i, int j) -> V3 {
        const auto ui = static_cast<std::size_t>(i);
        const auto uj = static_cast<std::size_t>(j);
        const auto jm = static_cast<std::size_t>(std::max(j - 1, 0));
        const auto jp = static_cast<std::size_t>(std::min(j + 1, kProfPts - 1));
        V3 tu = grid[ui][jp] - grid[ui][jm];
        if (length(tu) < 1e-6f) tu = {0.0f, 1.0f, 0.0f};
        V3 tx;
        if (i == 0) {
            // Rear symmetry centerline: horizontal tangent points cleanly along +Z.
            tx = {0.0f, 0.0f, 1.0f};
        } else if (i == kStations) {
            // Front symmetry centerline: horizontal tangent points cleanly along -Z.
            tx = {0.0f, 0.0f, -1.0f};
        } else {
            const auto im = static_cast<std::size_t>(i - 1);
            const auto ip = static_cast<std::size_t>(i + 1);
            tx = grid[ip][uj] - grid[im][uj];
            if (length(tx) < 1e-6f) tx = {0.01f, 0.0f, 0.0f};
        }
        V3 n = normalize(cross(tx, tu));
        const V3 p0 = grid[ui][uj];
        // Orient consistently outward from the vehicle interior centroid.
        const V3 out{p0.x * 0.25f, p0.y - 0.44f, p0.z + 0.002f};
        if (dot(n, out) < 0.0f) n = -n;
        // Enforce exact symmetry across z = 0 centerline on top deck & nose/tail apexes.
        if (j == kProfPts - 1 || i == 0 || i == kStations) {
            n.z = 0.0f;
            n = normalize(n);
        }
        return n;
    };

    std::vector<std::array<V3, kProfPts>> ngrid(kStations + 1);
    for (int i = 0; i <= kStations; ++i) {
        for (int j = 0; j < kProfPts; ++j) {
            ngrid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = skin_normal(i, j);
        }
    }

    // ---- 2. Emit lower body skin clipped cleanly against the 4 circular wheel arches --------
    for (int side = 0; side < 2; ++side) {
        const float sz = (side == 0) ? 1.0f : -1.0f;
        auto P = [&](int i, int j) {
            V3 v = grid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            v.z *= sz;
            return v;
        };
        auto N = [&](int i, int j) {
            V3 n = ngrid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            n.z *= sz;
            return n;
        };
        for (int i = 0; i < kStations; ++i) {
            const float xm = 0.5f * (params[static_cast<std::size_t>(i)].x_base +
                                     params[static_cast<std::size_t>(i + 1)].x_base);
            const bool in_cockpit = xm > -1.56f && xm < 0.34f;

            // Flat dark underbody pan sealing the belly from z = 0 out to rocker edge j = 0.
            {
                const V3 b0 = P(i, 0), b1 = P(i + 1, 0);
                const V3 c0{b0.x, b0.y, 0.0f}, c1{b1.x, b1.y, 0.0f};
                const bool near_wheel =
                    std::abs(xm - af) < kArchRadiusFront + 0.04f ||
                    std::abs(xm - ar) < kArchRadiusRear + 0.04f;
                const float z_pan = near_wheel ? (std::abs(xm - af) < 0.5f ? 0.39f : 0.49f) : 0.90f;
                const V3 p0{b0.x, b0.y, sz * std::min(std::abs(b0.z), z_pan)};
                const V3 p1{b1.x, b1.y, sz * std::min(std::abs(b1.z), z_pan)};
                if (length(cross(p1 - c0, p0 - c0)) > 1e-9f) {
                    mb.tri(c0, p0, p1, {0.0f, -1.0f, 0.0f}, trim, mat::Trim);
                }
                if (length(cross(c1 - c0, p1 - c0)) > 1e-9f) {
                    mb.tri(c0, p1, c1, {0.0f, -1.0f, 0.0f}, trim, mat::Trim);
                }
            }

            for (int j = 0; j < kProfPts - 1; ++j) {
                const V3 a = P(i, j), b = P(i + 1, j), c = P(i + 1, j + 1), d = P(i, j + 1);
                // Deck under the windshield, just ahead of the cockpit opening: the dash top
                // seen through the glass, so it takes the cabin's dark trim instead of paint.
                // The greenhouse base sits 12 mm under the deck, so the glass meets the deck
                // ~70 mm aft of that footprint.
                const float face_hz = std::max({std::abs(a.z), std::abs(b.z), std::abs(c.z),
                                                std::abs(d.z)});
                const bool under_windshield = !in_cockpit && j >= kSideProf + 2 && xm < 0.52f &&
                                              face_hz < greenhouse_front_base_hz(xm + 0.07f) - 0.04f;
                if ((in_cockpit && j >= kSideProf + 2) || under_windshield) {
                    if (length(cross(b - a, c - a)) > 1e-9f) mb.tri_auto(a, b, c, interior, mat::Trim);
                    if (length(cross(c - a, d - a)) > 1e-9f) mb.tri_auto(a, c, d, interior, mat::Trim);
                    continue;
                }
                const Color col = paint;
                const float m = mat::Paint;
                const ClipVert va{a, N(i, j)}, vb{b, N(i + 1, j)};
                const ClipVert vc{c, N(i + 1, j + 1)}, vd{d, N(i, j + 1)};

                // Analytically clip bodyside triangles near front or rear axles against circular arch.
                const bool near_f =
                    j < kSideProf && std::abs(xm - af) < kArchRadiusFront + 0.08f;
                const bool near_r =
                    j < kSideProf && std::abs(xm - ar) < kArchRadiusRear + 0.08f;
                const bool on_front_bumper = j < kSideProf && xm > 1.66f;
                const bool on_rear_bumper = j < kSideProf && xm < -1.66f;
                const bool on_popup_zone = j >= kSideProf - 4 && xm > 1.38f && xm < 1.92f;
                if (near_f) {
                    emit_clipped_outside_arch(mb, va, vb, vc, af, kArchY, kArchRadiusFront, col, m);
                    emit_clipped_outside_arch(mb, va, vc, vd, af, kArchY, kArchRadiusFront, col, m);
                } else if (near_r) {
                    emit_clipped_outside_arch(mb, va, vb, vc, ar, kArchY, kArchRadiusRear, col, m);
                    emit_clipped_outside_arch(mb, va, vc, vd, ar, kArchY, kArchRadiusRear, col, m);
                } else if (on_front_bumper || on_rear_bumper || on_popup_zone) {
                    std::vector<std::array<ClipVert, 3>> tris;
                    tris.push_back({va, vb, vc});
                    tris.push_back({va, vc, vd});
                    if (on_front_bumper) {
                        clip_tris_outside_sdf(
                            tris, [](const V3& pt) { return sdf_s8_center_mouth(pt.y, pt.z); });
                        clip_tris_outside_sdf(tris, [](const V3& pt) {
                            return sdf_s8_oil_duct(pt.y, std::abs(pt.z));
                        });
                        clip_tris_outside_sdf(tris, [](const V3& pt) {
                            return sdf_s8_almond_lamp(pt.y, std::abs(pt.z));
                        });
                    }
                    if (on_rear_bumper) {
                        clip_tris_outside_sdf(tris, [](const V3& pt) {
                            return sdf_kouki_bar(pt.y, std::abs(pt.z));
                        });
                        clip_tris_outside_sdf(tris, [](const V3& pt) {
                            return sdf_rear_plate_pocket(pt.y, pt.z);
                        });
                    }
                    if (on_popup_zone) {
                        clip_tris_outside_sdf(tris, [](const V3& pt) {
                            return sdf_popup_lid(pt.x, std::abs(pt.z), 0.0f);
                        });
                    }
                    for (const auto& t : tris) {
                        if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                            mb.vertex(t[0].p, t[0].n, col, m);
                            mb.vertex(t[1].p, t[1].n, col, m);
                            mb.vertex(t[2].p, t[2].n, col, m);
                        }
                    }
                } else {
                    if (length(cross(b - a, c - a)) > 1e-10f) {
                        mb.vertex(va.p, va.n, col, m);
                        mb.vertex(vb.p, vb.n, col, m);
                        mb.vertex(vc.p, vc.n, col, m);
                    }
                    if (length(cross(c - a, d - a)) > 1e-10f) {
                        mb.vertex(va.p, va.n, col, m);
                        mb.vertex(vc.p, vc.n, col, m);
                        mb.vertex(vd.p, vd.n, col, m);
                    }
                }
            }
        }

        // ---- 3. 48-segment rolled painted fender arch lips + deep wheel wells ---------------
        add_wheel_arch_and_well(mb, af, kArchRadiusFront, sz, 0.395f, af, ar, paint, trim);
        add_wheel_arch_and_well(mb, ar, kArchRadiusRear, sz, 0.500f, af, ar, paint, trim);

        // ---- 4. Recessed dark extraction mesh tucked inside the stamped fender D-scoop ------
        // Plus authentic JDM oval amber fender repeater & Spirit R shield badge.
        {
            // Dark air-exit duct mouth laid on the scoop's deep forward wall, 1 mm proud of it.
            constexpr int kDuctSegs = 10;
            auto duct_pt = [&](float x, float y) {
                const float z = sample_fender_outer_z(x, y, af, ar) - fd3s_scoop_depth(x, y);
                return V3{x, y, sz * (z + 0.001f)};
            };
            for (int k = 0; k < kDuctSegs; ++k) {
                const float y0 = mixf(0.250f, 0.440f, static_cast<float>(k) / kDuctSegs);
                const float y1 = mixf(0.250f, 0.440f, static_cast<float>(k + 1) / kDuctSegs);
                const auto lip = [](float y) {
                    const float yn = (y - 0.345f) / 0.140f;
                    return 0.770f - 0.024f * yn * yn + 0.012f * yn;
                };
                mb.quad(duct_pt(lip(y0) - 0.036f, y0), duct_pt(lip(y0) - 0.006f, y0),
                        duct_pt(lip(y1) - 0.006f, y1), duct_pt(lip(y1) - 0.036f, y1), trim,
                        mat::Trim);
            }

            // Oval amber JDM front fender side repeater lamp, ~96 x 36 mm, its front edge level
            // with the scoop's front lip (docs/rx7-fd3s-reference-images.md, Q4; c118, c066).
            const float z_rep = sample_fender_outer_z(0.72f, 0.575f, af, ar);
            add_ellipsoid(mb, {0.72f, 0.575f, sz * (z_rep + 0.002f)}, {0.048f, 0.018f, 0.011f}, 8,
                          16, {0.95f, 0.42f, 0.015f}, mat::GlossTrim);
            // Spirit R badge (rotor-shaped shield), ~58 x 54 mm, ~48 mm aft of the repeater at
            // its height (reference catalogue Q1; c067 square-on, c118 and c066 for its size
            // against the repeater): flat top with rounded shoulders, flanks curving in to a
            // point; silver rim around a black field carrying a red ring, white "SPIRIT", a large
            // silver italic "R" and "RX-7" below it.
            const float z_bdg = sample_fender_outer_z(0.595f, 0.575f, af, ar) + 0.004f;
            const V3 bn = normalize(V3{0.0f, 0.08f, sz});
            const auto shield = [](float t) -> std::pair<float, float> {
                // t in [0, 1) walks the outline: right flank down to the tip, up the left flank,
                // across the top. Returns (dx, dy) from the badge centre.
                constexpr float hw = 0.029f, top = 0.0235f, tip = -0.0305f, sh = 0.007f;
                const float u = t * 3.0f;
                // Flanks bow outward like a rotor's: on c067 the half-width is still ~62% of
                // the maximum three quarters of the way down to the tip.
                if (u < 1.0f) {  // right flank: shoulder -> tip
                    const float a = u;
                    return {hw * (1.0f - a * a * a), mixf(top - sh, tip, a)};
                }
                if (u < 2.0f) {  // left flank: tip -> shoulder
                    const float a = 2.0f - u;
                    return {-hw * (1.0f - a * a * a), mixf(top - sh, tip, a)};
                }
                const float a = (u - 2.0f) * kPiF;  // top edge with rounded shoulders
                const float c = -std::cos(a);
                return {hw * c, top - sh * (1.0f - std::sqrt(std::max(1.0f - c * c, 0.0f)))};
            };
            const V3 bc{0.595f, 0.572f, sz * z_bdg};
            const auto lifted = [&](float lift) { return bc + V3{0.0f, 0.0f, sz * lift}; };
            constexpr int kShieldSegs = 36;
            for (int pass = 0; pass < 2; ++pass) {
                const float scale = (pass == 0) ? 1.0f : 0.88f;
                const V3 c = lifted((pass == 0) ? 0.0f : 0.0010f);
                for (int k = 0; k < kShieldSegs; ++k) {
                    const auto [ax, ay] = shield(static_cast<float>(k) / kShieldSegs);
                    const auto [bx, by] = shield(static_cast<float>(k + 1) / kShieldSegs);
                    const V3 a{c.x + ax * scale, c.y + ay * scale, c.z};
                    const V3 b{c.x + bx * scale, c.y + by * scale, c.z};
                    if (length(cross(a - c, b - c)) < 1e-9f) continue;
                    mb.tri(c, a, b, bn, (pass == 0) ? chrome : dark_acrylic,
                           (pass == 0) ? mat::Chrome : mat::Trim);
                }
            }
            // Artwork. Text runs left to right as seen from outside the car on either side.
            const V3 b_right{sz, 0.0f, 0.0f};
            const V3 b_out{0.0f, 0.0f, sz};
            const Color badge_red{0.72f, 0.035f, 0.035f};
            const Color badge_white{0.90f, 0.90f, 0.88f};
            const Color badge_silver{0.78f, 0.79f, 0.82f};
            mb.annulus(lifted(0.0016f) + V3{0.0f, -0.0030f, 0.0f}, b_out, b_right, 0.0178f,
                       0.0192f, 40, badge_red, mat::Matte);
            const auto centred_text = [&](const char* str, float px, V3 up, float dy, Color col) {
                const float w = static_cast<float>(font::text_width(str)) * px;
                // Shift left by half the width plus half the italic lean at mid-height.
                const float lean = up.x * sz * 3.5f * px;
                const V3 origin = lifted(0.0018f) + b_right * (-0.5f * w - lean) + V3{0.0f, dy, 0.0f};
                mb.text(str, origin, b_right, up, px, col, mat::Matte);
            };
            centred_text("SPIRIT", 0.00078f, {0.0f, 1.0f, 0.0f}, 0.0068f, badge_white);
            // Wide italic "R": 5 mm font pixels across, 0.47 of that upward, leaning forward.
            centred_text("R", 0.0050f, {sz * 0.14f, 0.47f, 0.0f}, -0.0102f, badge_silver);
            centred_text("RX-7", 0.00075f, {0.0f, 1.0f, 0.0f}, -0.0174f, badge_white);

            // Sleek flush integrated rocker trim strip tucked under the curved lower door undercut.
            mb.box({0.0f, 0.146f, sz * 0.725f}, {0.79f, 0.014f, 0.022f}, trim, mat::Trim);
        }
    }

    // ---- 5. Unified C2 compound-curved FD3S greenhouse dome (Aero-Wave double-bubble roof,
    //         sweeping A-pillars, voluptuous C-pillar sails, flush curved rubber weatherstrips,
    //         black triangular A-pillar sail gussets, and hidden rear-corner teardrop door handles)
    {
        std::vector<std::array<V3, kGhProf>> gh_grid(kGhStations + 1);
        std::vector<std::array<V3, kGhProf>> gh_nrm(kGhStations + 1);
        for (int i = 0; i <= kGhStations; ++i) {
            for (int j = 0; j < kGhProf; ++j) {
                gh_grid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    eval_greenhouse_pt(i, j);
            }
        }
        for (int i = 0; i <= kGhStations; ++i) {
            for (int j = 0; j < kGhProf; ++j) {
                const auto ui = static_cast<std::size_t>(i);
                const auto uj = static_cast<std::size_t>(j);
                const auto jm = static_cast<std::size_t>(std::max(j - 1, 0));
                const auto jp = static_cast<std::size_t>(std::min(j + 1, kGhProf - 1));
                V3 tu = gh_grid[ui][jp] - gh_grid[ui][jm];
                if (length(tu) < 1e-6f) tu = {0.0f, 1.0f, 0.0f};
                V3 tx;
                if (i == 0) tx = {0.0f, 0.0f, 1.0f};
                else if (i == kGhStations) tx = {0.0f, 0.0f, -1.0f};
                else {
                    tx = gh_grid[static_cast<std::size_t>(i + 1)][uj] -
                         gh_grid[static_cast<std::size_t>(i - 1)][uj];
                    if (length(tx) < 1e-6f) tx = {0.01f, 0.0f, 0.0f};
                }
                V3 n = normalize(cross(tx, tu));
                const V3 p0 = gh_grid[ui][uj];
                const V3 out{p0.x + 0.55f, p0.y - 0.78f, p0.z + 0.002f};
                if (dot(n, out) < 0.0f) n = -n;
                if (j == kGhProf - 1 || i == 0 || i == kGhStations) {
                    n.z = 0.0f;
                    n = normalize(n);
                }
                gh_nrm[ui][uj] = n;
            }
        }

        const Color weatherstrip{0.018f, 0.019f, 0.022f};
        for (int side = 0; side < 2; ++side) {
            const float sz = (side == 0) ? 1.0f : -1.0f;
            auto GP = [&](int i, int j) {
                V3 v = gh_grid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                v.z *= sz;
                return v;
            };
            auto GN = [&](int i, int j) {
                V3 n = gh_nrm[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                n.z *= sz;
                return n;
            };
            for (int i = 0; i < kGhStations; ++i) {
                for (int j = 0; j < kGhProf - 1; ++j) {
                    const ClipVert va{GP(i, j), GN(i, j)};
                    const ClipVert vb{GP(i + 1, j), GN(i + 1, j)};
                    const ClipVert vc{GP(i + 1, j + 1), GN(i + 1, j + 1)};
                    const ClipVert vd{GP(i, j + 1), GN(i, j + 1)};

                    // 1) Painted exterior greenhouse skin (A-pillars, double-bubble roof, C-pillars)
                    //    plus inset charcoal interior headliner / pillar inner trim!
                    std::vector<std::array<ClipVert, 3>> skin{{va, vb, vc}, {va, vc, vd}};
                    clip_tris_outside_sdf(skin, sdf_windshield);
                    clip_tris_outside_sdf(skin, sdf_side_window);
                    clip_tris_outside_sdf(skin, sdf_rear_hatch);
                    for (const auto& t : skin) {
                        if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                            mb.vertex(t[0].p, t[0].n, paint, mat::Paint);
                            mb.vertex(t[1].p, t[1].n, paint, mat::Paint);
                            mb.vertex(t[2].p, t[2].n, paint, mat::Paint);
                            // Dark charcoal interior headliner & A/C-pillar inner lining (14 mm inset).
                            const V3 h0 = t[0].p - t[0].n * 0.014f;
                            const V3 h1 = t[1].p - t[1].n * 0.014f;
                            const V3 h2 = t[2].p - t[2].n * 0.014f;
                            if (length(cross(h2 - h0, h1 - h0)) > 1e-10f) {
                                mb.vertex(h0, -t[0].n, interior, mat::Trim);
                                mb.vertex(h2, -t[2].n, interior, mat::Trim);
                                mb.vertex(h1, -t[1].n, interior, mat::Trim);
                            }
                        }
                    }

                    // 2) Crisp 15 mm satin-black rubber weatherstrip trim rings hugging all 3
                    //    rounded window openings seamlessly (2 mm recessed behind paint edge).
                    auto emit_trim_band = [&](auto&& sdf_fn) {
                        std::vector<std::array<ClipVert, 3>> band{{va, vb, vc}, {va, vc, vd}};
                        clip_tris_inside_sdf(band, [&](const V3& p) { return sdf_fn(p) - 0.002f; });
                        clip_tris_outside_sdf(band,
                                              [&](const V3& p) { return sdf_fn(p) + 0.015f; });
                        for (const auto& t : band) {
                            if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                                mb.vertex(t[0].p - t[0].n * 0.002f, t[0].n, weatherstrip,
                                          mat::Trim);
                                mb.vertex(t[1].p - t[1].n * 0.002f, t[1].n, weatherstrip,
                                          mat::Trim);
                                mb.vertex(t[2].p - t[2].n * 0.002f, t[2].n, weatherstrip,
                                          mat::Trim);
                            }
                        }
                    };
                    emit_trim_band(sdf_windshield);
                    emit_trim_band(sdf_side_window);
                    emit_trim_band(sdf_rear_hatch);

                    // 3) Black triangular A-pillar mirror sail gusset (spirit_r_6.jpg) and
                    //    iconic hidden vertical teardrop door handle (FD14-58-410F, spirit_r_3.jpg)
                    //    tucked strictly inside the trailing rear tip of the teardrop side window!
                    {
                        // Front triangular A-pillar corner sail gusset (x > 0.295 inside window).
                        std::vector<std::array<ClipVert, 3>> gusset{{va, vb, vc}, {va, vc, vd}};
                        clip_tris_inside_sdf(gusset, sdf_side_window);
                        clip_tris_outside_sdf(gusset, [](const V3& p) { return p.x - 0.295f; });
                        for (const auto& t : gusset) {
                            if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                                mb.vertex(t[0].p - t[0].n * 0.001f, t[0].n, weatherstrip,
                                          mat::Trim);
                                mb.vertex(t[1].p - t[1].n * 0.001f, t[1].n, weatherstrip,
                                          mat::Trim);
                                mb.vertex(t[2].p - t[2].n * 0.001f, t[2].n, weatherstrip,
                                          mat::Trim);
                            }
                        }
                        // Hidden matte-black trailing window-corner door handle bezel (x < -0.750).
                        std::vector<std::array<ClipVert, 3>> handle{{va, vb, vc}, {va, vc, vd}};
                        clip_tris_inside_sdf(handle, sdf_side_window);
                        clip_tris_outside_sdf(handle, [](const V3& p) { return -0.750f - p.x; });
                        for (const auto& t : handle) {
                            if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                                mb.vertex(t[0].p - t[0].n * 0.001f, t[0].n, weatherstrip,
                                          mat::Trim);
                                mb.vertex(t[1].p - t[1].n * 0.001f, t[1].n, weatherstrip,
                                          mat::Trim);
                                mb.vertex(t[2].p - t[2].n * 0.001f, t[2].n, weatherstrip,
                                          mat::Trim);
                            }
                        }
                    }
                }
            }

            // Sculpted recessed pull-flap lip + tiny circular chrome key cylinder inside the
            // hidden rear window-corner door handle (spirit_r_3.jpg, zero handle on door skin!).
            const V3 h_c{-0.798f, 0.902f, sz * 0.658f};
            const V3 h_n = normalize({-0.12f, 0.34f, sz * 0.93f});
            mb.disc(h_c + h_n * 0.003f + V3{0.0f, -0.022f, 0.0f}, h_n, {1, 0, 0}, 0.0095f, 12,
                    chrome, mat::Chrome);
            mb.disc(h_c + h_n * 0.004f + V3{0.0f, -0.022f, 0.0f}, h_n, {1, 0, 0}, 0.0045f, 10,
                    trim, mat::Trim);
            add_tapered_bar(mb, h_c + V3{0.012f, -0.004f, 0.0f}, h_c + V3{0.024f, 0.056f, -sz * 0.018f},
                            {1, 0, 0}, 0.012f, 0.010f, {0, 0, sz}, 0.007f, 0.006f,
                            {0.042f, 0.045f, 0.050f}, mat::GlossTrim);
        }

        // Curved recessed matte-black windshield cowl tray strictly following the lower windshield
        // arc (zero rectangular corners poking past the curved A-pillars in top-down plan view!).
        {
            constexpr int kCowlSegs = 16;
            for (int k = 0; k < kCowlSegs; ++k) {
                const float u0 = -1.0f + 2.0f * static_cast<float>(k) / kCowlSegs;
                const float u1 = -1.0f + 2.0f * static_cast<float>(k + 1) / kCowlSegs;
                const float z0 = u0 * 0.530f, z1 = u1 * 0.530f;
                const float bow0 = 0.052f * (1.0f - u0 * u0);
                const float bow1 = 0.052f * (1.0f - u1 * u1);
                const float y_c = body_yh(0.49f) + 0.006f;
                mb.quad({0.435f + bow0, y_c, z0}, {0.435f + bow1, y_c, z1},
                        {0.515f + bow1 * 0.6f, y_c - 0.008f, z1},
                        {0.515f + bow0 * 0.6f, y_c - 0.008f, z0}, weatherstrip, mat::Trim);
            }
        }
        // Twin parked JDM RHD front wipers sweeping smoothly left (-Z) along lower windshield frit.
        for (const auto& w : std::array<std::array<float, 3>, 2>{{{0.44f, 0.04f, 0.842f},
                                                                  {-0.04f, -0.49f, 0.838f}}}) {
            const float z_piv = w[0], z_tip = w[1], y_w = w[2];
            const float z_mid = mixf(z_piv, z_tip, 0.42f);
            add_tube_segment(mb, {0.495f, y_w - 0.020f, z_piv}, {0.465f, y_w + 0.008f, z_mid},
                             0.007f, 0.005f, 8, weatherstrip, mat::Trim);
            add_tube_segment(mb, {0.465f, y_w + 0.008f, z_mid}, {0.445f, y_w + 0.004f, z_tip},
                             0.0055f, 0.0045f, 8, weatherstrip, mat::Trim);
            // Slim rubber wiper blade bar hugging curved glass bow.
            add_tube_segment(mb, {0.478f, y_w + 0.002f, mixf(z_piv, z_tip, 0.14f)},
                             {0.448f, y_w + 0.001f, z_tip - 0.04f}, 0.004f, 0.004f, 6, trim,
                             mat::Trim);
        }
        // Two subtle painted hood washer nozzles (x = 0.70, z = +/-0.32).
        for (const float wz : {-0.32f, 0.32f}) {
            const float wy = eval_hood_surface_y(0.70f, std::abs(wz), af, ar);
            add_ellipsoid(mb, {0.70f, wy + 0.004f, wz}, {0.014f, 0.006f, 0.008f}, 6, 8, paint,
                          mat::Paint);
        }
        // JDM rear hatch wiper (left -Z deck pivot sweeping diagonally up-right on bubble hatch).
        {
            add_tube_segment(mb, {-1.685f, 0.892f, -0.355f}, {-1.665f, 0.916f, -0.345f}, 0.011f,
                             0.008f, 8, weatherstrip, mat::Trim);
            add_tube_segment(mb, {-1.665f, 0.916f, -0.345f}, {-1.380f, 1.045f, -0.195f}, 0.006f,
                             0.0045f, 8, weatherstrip, mat::Trim);
            add_tube_segment(mb, {-1.580f, 0.955f, -0.300f}, {-1.295f, 1.078f, -0.150f}, 0.0045f,
                             0.004f, 6, trim, mat::Trim);
        }
    }

    // ---- 6. Detailed JDM RHD (+Z driver side) Spirit R Type A cockpit interior --------------
    //         Visible cleanly through front windshield, teardrop side glass & bubble hatch!
    {
        const Color dash_blk{0.024f, 0.026f, 0.030f};
        const Color gunmetal{0.085f, 0.090f, 0.100f};
        const Color recaro_red{0.38f, 0.016f, 0.016f};
        const Color kevlar_shell{0.055f, 0.044f, 0.026f};
        const Color dial_cream{0.82f, 0.80f, 0.74f};

        // Wrap-around driver-angled FD3S "fighter-jet" curved dashboard + passenger upper cowl.
        // Kept inside the greenhouse, which narrows towards the windshield base, and aft of
        // x = 0.30, where the shell's deck closes over (forward of that the deck itself is
        // darkened as the dash top). Any wider or longer and it pokes out beside the A-pillars.
        mb.box({0.165f, 0.72f, 0.0f}, {0.135f, 0.11f, 0.50f}, dash_blk, mat::Trim);
        // Sculpted curved upper dash pad, narrowing forward to stay inside the windshield.
        for (int k = 0; k < 12; ++k) {
            const float u0 = mixf(-1.0f, 1.0f, static_cast<float>(k) / 12.0f);
            const float u1 = mixf(-1.0f, 1.0f, static_cast<float>(k + 1) / 12.0f);
            const float bow0 = 0.035f * (1.0f - u0 * u0);
            const float bow1 = 0.035f * (1.0f - u1 * u1);
            mb.quad({0.42f + bow0, 0.815f, u0 * 0.34f}, {0.42f + bow1, 0.815f, u1 * 0.34f},
                    {0.15f + bow1 * 0.5f, 0.828f, u1 * 0.50f},
                    {0.15f + bow0 * 0.5f, 0.828f, u0 * 0.50f}, dash_blk, mat::Trim);
        }
        // Domed RHD (+Z) 5-gauge instrument binnacle hood + Spirit R white/cream dials w/ chrome rings!
        add_ellipsoid(mb, {0.22f, 0.845f, 0.335f}, {0.14f, 0.068f, 0.195f}, 8, 14, dash_blk,
                      mat::Trim);
        // Five recessed white Spirit R gauge faces + chrome trim bezels facing driver (-X).
        const std::array<std::array<float, 3>, 5> dials{{
            {0.335f, 0.845f, 0.040f},  // center 9k rpm tachometer
            {0.422f, 0.838f, 0.034f},  // right 180 km/h speedometer
            {0.258f, 0.858f, 0.022f},  // upper-left boost gauge
            {0.258f, 0.815f, 0.020f},  // lower-left coolant temp
            {0.205f, 0.832f, 0.020f},  // far-left fuel gauge
        }};
        for (const auto& d : dials) {
            const V3 dc{0.105f, d[1], d[0]};
            mb.disc(dc, {-1, 0, 0}, {0, 1, 0}, d[2], 14, dial_cream, mat::Trim);
            mb.annulus(dc + V3{-0.002f, 0, 0}, {-1, 0, 0}, {0, 1, 0}, d[2] * 0.92f, d[2] * 1.08f,
                       14, chrome, mat::Chrome);
        }

        // High center transmission tunnel, angled Spirit R gunmetal center stack, 5MT shifter & handbrake.
        mb.box({-0.25f, 0.56f, 0.0f}, {0.48f, 0.10f, 0.12f}, dash_blk, mat::Trim);
        mb.box({0.14f, 0.69f, 0.02f}, {0.06f, 0.12f, 0.11f}, gunmetal, mat::GlossTrim,
               rotate_y(0.18f));
        add_tube_segment(mb, {0.02f, 0.64f, 0.03f}, {-0.02f, 0.77f, 0.03f}, 0.028f, 0.010f, 10,
                         dash_blk, mat::Trim);
        add_ellipsoid(mb, {-0.022f, 0.785f, 0.03f}, {0.022f, 0.026f, 0.022f}, 8, 12,
                      {0.035f, 0.036f, 0.040f}, mat::GlossTrim);
        add_tube_segment(mb, {-0.22f, 0.64f, 0.075f}, {-0.08f, 0.69f, 0.075f}, 0.011f, 0.012f, 8,
                         dash_blk, mat::Trim);

        // 370 mm 3-spoke perforated leather Nardi steering wheel (RHD +Z) with smooth torus rim!
        {
            const V3 sw_c{0.02f, 0.805f, 0.335f};
            const V3 sw_n = normalize(V3{-0.92f, 0.38f, 0.0f});
            const V3 sw_u{0.0f, 0.0f, 1.0f};
            const V3 sw_v = cross(sw_n, sw_u);
            constexpr int kRimN = 24;
            constexpr int kTubeN = 8;
            const float R_rim = 0.176f, r_grip = 0.0155f;
            for (int i = 0; i < kRimN; ++i) {
                const float a0 = 2.0f * kPiF * static_cast<float>(i) / kRimN;
                const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / kRimN;
                const V3 dir0 = sw_u * std::cos(a0) + sw_v * std::sin(a0);
                const V3 dir1 = sw_u * std::cos(a1) + sw_v * std::sin(a1);
                const V3 c0 = sw_c + dir0 * R_rim;
                const V3 c1 = sw_c + dir1 * R_rim;
                for (int k = 0; k < kTubeN; ++k) {
                    const float b0 = 2.0f * kPiF * static_cast<float>(k) / kTubeN;
                    const float b1 = 2.0f * kPiF * static_cast<float>(k + 1) / kTubeN;
                    const V3 off00 = dir0 * (std::cos(b0) * r_grip) + sw_n * (std::sin(b0) * r_grip);
                    const V3 off01 = dir0 * (std::cos(b1) * r_grip) + sw_n * (std::sin(b1) * r_grip);
                    const V3 off10 = dir1 * (std::cos(b0) * r_grip) + sw_n * (std::sin(b0) * r_grip);
                    const V3 off11 = dir1 * (std::cos(b1) * r_grip) + sw_n * (std::sin(b1) * r_grip);
                    mb.quad(c0 + off00, c1 + off10, c1 + off11, c0 + off01, dash_blk, mat::Trim);
                }
            }
            // 3 Nardi spokes (3, 6, 9 o'clock) + airbag hub + chrome Mazda center badge.
            for (const float ang : {0.0f, kPiF, -0.5f * kPiF}) {
                const V3 sp_dir = sw_u * std::cos(ang) + sw_v * std::sin(ang);
                add_tube_segment(mb, sw_c + sp_dir * 0.045f, sw_c + sp_dir * (R_rim - 0.01f),
                                 0.016f, 0.011f, 6, gunmetal, mat::Metal);
            }
            add_ellipsoid(mb, sw_c - sw_n * 0.012f, {0.042f, 0.056f, 0.062f}, 8, 12, dash_blk,
                          mat::Trim);
            mb.annulus(sw_c + sw_n * 0.032f, sw_n, sw_u, 0.014f, 0.019f, 14, chrome, mat::Chrome);
            add_tube_segment(mb, {0.16f, 0.755f, 0.335f}, sw_c, 0.026f, 0.024f, 8, dash_blk,
                             mat::Trim);
        }

        // 2x Sculpted Crimson Recaro RZ / Spirit R Carbon-Kevlar Bucket Seats (z = +/-0.335)
        // with TRUE OPEN HARNESS PASS-THROUGH SLOTS & exposed dark Kevlar composite shell backs!
        for (const float zs : {-0.335f, 0.335f}) {
            // Deep-bolstered seat base cushion + sculpted thigh side bolsters.
            mb.box({-0.32f, 0.54f, zs}, {0.22f, 0.055f, 0.175f}, recaro_red, mat::Trim);
            for (const float bs : {-1.0f, 1.0f}) {
                add_ellipsoid(mb, {-0.29f, 0.595f, zs + bs * 0.185f}, {0.21f, 0.068f, 0.045f}, 6,
                              10, recaro_red, mat::Trim);
            }
            // Reclined sculpted backrest frame (local +Y up along seat spine, +X forward).
            const M4 rec = translate({-0.55f, 0.80f, zs}) * rotate_z(0.24f);
            // Lower crimson backrest cushion + curved Kevlar back shell (y_loc in [-0.24, +0.08]).
            mb.box({0.015f, -0.08f, 0.0f}, {0.032f, 0.165f, 0.155f}, recaro_red, mat::Trim, rec);
            mb.box({-0.025f, -0.07f, 0.0f}, {0.022f, 0.175f, 0.178f}, kevlar_shell, mat::GlossTrim,
                   rec);
            // Deep curved lateral rib/shoulder bolsters sweeping organically into integrated headrest
            // (smooth tubular bolsters + flat-oval rounded Recaro headrest, zero ball/box look!).
            for (const float bs : {-1.0f, 1.0f}) {
                // Smooth curved rib-to-shoulder bolster tube
                add_tube_segment(mb, rec.transform_point({0.032f, -0.21f, bs * 0.172f}),
                                 rec.transform_point({0.038f, 0.05f, bs * 0.178f}), 0.046f, 0.048f,
                                 12, recaro_red, mat::Trim);
                add_tube_segment(mb, rec.transform_point({0.038f, 0.05f, bs * 0.178f}),
                                 rec.transform_point({0.014f, 0.21f, bs * 0.118f}), 0.048f, 0.038f,
                                 12, recaro_red, mat::Trim);
                add_tube_segment(mb, rec.transform_point({0.014f, 0.21f, bs * 0.118f}),
                                 rec.transform_point({0.004f, 0.265f, bs * 0.068f}), 0.038f, 0.034f,
                                 12, recaro_red, mat::Trim);
                // Smooth Kevlar composite outer back shell behind each bolster.
                add_tube_segment(mb, rec.transform_point({-0.016f, -0.20f, bs * 0.175f}),
                                 rec.transform_point({-0.020f, 0.20f, bs * 0.122f}), 0.030f, 0.026f,
                                 10, kevlar_shell, mat::GlossTrim);
            }
            // Dark charcoal harness-slot bezel frame flanking the TRUE OPEN cutout (y_loc 0.09..0.165)
            // — light passes straight through the Recaro neck opening just like spirit_r_1.jpg!
            mb.box({0.005f, 0.088f, 0.0f}, {0.034f, 0.010f, 0.115f}, dash_blk, mat::Trim, rec);
            mb.box({0.005f, 0.168f, 0.0f}, {0.034f, 0.010f, 0.105f}, dash_blk, mat::Trim, rec);
            for (const float bs : {-1.0f, 1.0f}) {
                mb.box({0.005f, 0.128f, bs * 0.098f}, {0.034f, 0.045f, 0.012f}, dash_blk, mat::Trim,
                       rec);
            }
            // Sculpted slim tapered Recaro integrated headrest pad + Kevlar rear cap (flat oval!).
            add_ellipsoid(mb, rec.transform_point({0.008f, 0.232f, 0.0f}), {0.038f, 0.078f, 0.112f},
                          10, 16, recaro_red, mat::Trim);
            add_ellipsoid(mb, rec.transform_point({-0.016f, 0.232f, 0.0f}),
                          {0.026f, 0.074f, 0.108f}, 8, 14, kevlar_shell, mat::GlossTrim);
        }

        // Interior door cards, rear 2-seater carpeted storage bins, aluminum strut bar, & rearview mirror.
        // The door cards end at x = 0.22: forward of that the greenhouse narrows inside them and
        // their top would poke through the deck beside the A-pillar foot.
        for (const float zs : {-1.0f, 1.0f}) {
            mb.box({-0.255f, 0.68f, zs * 0.645f}, {0.475f, 0.14f, 0.025f}, dash_blk, mat::Trim);
        }
        mb.box({-1.22f, 0.64f, 0.0f}, {0.42f, 0.06f, 0.58f}, interior, mat::Trim);
        for (const float zs : {-0.26f, 0.26f}) {
            mb.box({-0.86f, 0.67f, zs}, {0.14f, 0.055f, 0.21f}, dash_blk, mat::Trim);
        }
        add_tube_segment(mb, {-1.18f, 0.77f, -0.52f}, {-1.18f, 0.77f, 0.52f}, 0.017f, 0.017f, 10,
                         alloy, mat::Metal);
        // Interior rearview mirror suspended from upper windshield header on angled black stalk.
        add_tube_segment(mb, {-0.045f, 1.148f, 0.0f}, {0.025f, 1.095f, 0.0f}, 0.008f, 0.007f, 6,
                         dash_blk, mat::Trim);
        add_ellipsoid(mb, {0.025f, 1.088f, 0.0f}, {0.018f, 0.025f, 0.095f}, 6, 12, dash_blk,
                      mat::Trim);
    }

    // ---- 7. Series 8 ('99-spec / Spirit R) front fascia: 3D recessed three-intake bumper,
    //         almond dual-round combination lamps, flared urethane chin lip, Flying-M crest,
    //         and dark recessed pop-up headlamp bays -----------------------------------------
    {
        // Sculpted 36-segment OEM Series 8 front chin lip wrapping around nose with corner winglets.
        constexpr int kLipSegs = 36;
        const std::array<std::array<float, 2>, 5> lip_prof{{
            {0.000f, 0.140f},
            {0.036f, 0.144f},
            {0.044f, 0.158f},
            {0.034f, 0.178f},
            {-0.025f, 0.184f},
        }};  // {protrusion_along_normal, y}
        auto lip_pt = [&](int k, std::size_t r) -> V3 {
            const float t = -1.0f + 2.0f * static_cast<float>(k) / static_cast<float>(kLipSegs);
            const float z_base = t * 0.835f;
            const float az = std::abs(z_base);
            const float flare = 1.0f + 0.045f * smooth01(0.55f, 1.0f, std::abs(t));
            const float y = lip_prof[r][1] + 0.012f * smooth01(0.75f, 1.0f, std::abs(t)) *
                                                 (r >= 2 ? 1.0f : 0.0f);
            const V3 n = eval_nose_normal(y, z_base, af, ar);
            const float x0 = eval_nose_surface_x(y, az, af, ar);
            const float p_out = lip_prof[r][0] * flare;
            const float x = std::min(x0 + n.x * p_out, kFrontTip - 0.002f);
            const float z = std::clamp(z_base + n.z * p_out, -0.875f, 0.875f);
            return {x, y, z};
        };
        const Color urethane{0.042f, 0.045f, 0.052f};
        for (int k = 0; k < kLipSegs; ++k) {
            for (std::size_t r = 0; r + 1 < lip_prof.size(); ++r) {
                const V3 a = lip_pt(k, r), b = lip_pt(k + 1, r);
                const V3 c = lip_pt(k + 1, r + 1), d = lip_pt(k, r + 1);
                if (length(cross(b - a, c - a)) > 1e-10f) mb.tri_auto(a, b, c, urethane, mat::Trim);
                if (length(cross(c - a, d - a)) > 1e-10f) mb.tri_auto(a, c, d, urethane, mat::Trim);
            }
        }

        // Helper generating a smooth rounded-rectangle (z, y) boundary loop.
        auto make_rbox_loop = [](float cz, float cy, float hz, float hy, float rad, float top_flare,
                                 int segs) {
            std::vector<std::pair<float, float>> pts;
            pts.reserve(static_cast<std::size_t>(segs));
            for (int k = 0; k < segs; ++k) {
                const float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(segs);
                const float ca = std::cos(a), sa = std::sin(a);
                // Rounded-box boundary ray projection (exact superellipse approximation).
                const float z_core = (hz - rad) * std::clamp(ca * 2.2f, -1.0f, 1.0f);
                const float y_core = (hy - rad) * std::clamp(sa * 2.2f, -1.0f, 1.0f);
                const float dz = ca * rad;
                const float dy = sa * rad;
                const float y_val = cy + y_core + dy;
                const float t_y = std::clamp((y_val - (cy - hy)) / (2.0f * hy), 0.0f, 1.0f);
                const float z_val = cz + (z_core + dz) * mixf(1.0f - top_flare, 1.0f + top_flare, t_y);
                pts.emplace_back(z_val, y_val);
            }
            return pts;
        };

        // 1) Central recessed Series 8 radiator / intercooler mouth + brushed aluminum FMIC core.
        const auto mouth_loop = make_rbox_loop(0.0f, 0.268f, 0.356f, 0.062f, 0.036f, 0.055f, 36);
        add_bumper_recess_tunnel(mb, mouth_loop, 0.145f, af, ar, paint, trim, true);
        // Brushed aluminum front-mount intercooler core & dark mesh grille recessed 110 mm inside.
        const float x_ic = eval_nose_surface_x(0.268f, 0.0f, af, ar) - 0.112f;
        mb.box({x_ic - 0.018f, 0.268f, 0.0f}, {0.016f, 0.056f, 0.315f}, {0.10f, 0.11f, 0.13f},
               mat::Metal);
        for (int row = 0; row < 6; ++row) {
            const float y = 0.224f + 0.0175f * static_cast<float>(row);
            mb.box({x_ic + 0.002f, y, 0.0f}, {0.008f, 0.0030f, 0.315f}, {0.26f, 0.28f, 0.32f},
                   mat::Metal);
        }
        // Subtle twin Series 8 lower air-guide divider fins inside central mouth (spirit_r_1.jpg).
        for (const float dz : {-0.145f, 0.145f}) {
            mb.box({x_ic + 0.032f, 0.262f, dz}, {0.046f, 0.048f, 0.010f}, trim, mat::Trim);
        }

        // 2) Twin recessed outboard oil-cooler ducts + Almond / Cat-Eye dual-round combo lamps!
        for (const float zs : {1.0f, -1.0f}) {
            auto duct_loop = make_rbox_loop(zs * 0.592f, 0.260f, 0.122f, 0.047f, 0.026f, 0.0f, 28);
            if (zs < 0.0f) std::reverse(duct_loop.begin(), duct_loop.end());
            add_bumper_recess_tunnel(mb, duct_loop, 0.125f, af, ar, paint, trim, true);
            // Curved matte-black recessed oil-cooler shroud + 4 curved louver slats strictly inside
            // the nose curvature (zero axis-aligned protrusion at the swept outer bumper corner).
            {
                constexpr int kOcSegs = 6;
                const Color oc_dark{0.012f, 0.013f, 0.016f};
                const Color oc_slat{0.022f, 0.024f, 0.028f};
                for (int k = 0; k < kOcSegs; ++k) {
                    const float z0 = mixf(0.495f, 0.682f, static_cast<float>(k) / kOcSegs);
                    const float z1 = mixf(0.495f, 0.682f, static_cast<float>(k + 1) / kOcSegs);
                    const float xb0 = eval_nose_surface_x(0.260f, z0, af, ar) - 0.092f;
                    const float xb1 = eval_nose_surface_x(0.260f, z1, af, ar) - 0.092f;
                    mb.quad({xb0, 0.218f, zs * z0}, {xb1, 0.218f, zs * z1},
                            {xb1, 0.304f, zs * z1}, {xb0, 0.304f, zs * z0}, oc_dark, mat::Trim);
                    for (int row = 0; row < 4; ++row) {
                        const float y = 0.232f + 0.0185f * static_cast<float>(row);
                        const float xf0 = eval_nose_surface_x(y, z0, af, ar) - 0.060f;
                        const float xf1 = eval_nose_surface_x(y, z1, af, ar) - 0.060f;
                        const float xr0 = xf0 - 0.026f;
                        const float xr1 = xf1 - 0.026f;
                        mb.quad({xf0, y - 0.003f, zs * z0}, {xf1, y - 0.003f, zs * z1},
                                {xf1, y + 0.003f, zs * z1}, {xf0, y + 0.003f, zs * z0}, oc_slat,
                                mat::Trim);
                        mb.quad({xr0, y + 0.003f, zs * z0}, {xr1, y + 0.003f, zs * z1},
                                {xf1, y + 0.003f, zs * z1}, {xf0, y + 0.003f, zs * z0}, oc_dark,
                                mat::Trim);
                    }
                }
            }

            // Almond / cat-eye combination lamp perimeter loop (matches sdf_s8_almond_lamp!).
            std::vector<std::pair<float, float>> almond_loop;
            constexpr int kAlmN = 40;
            almond_loop.reserve(kAlmN);
            for (int k = 0; k < kAlmN; ++k) {
                const float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(kAlmN);
                const float u = std::cos(a);
                const float az = 0.580f + 0.145f * u;
                const float env = std::pow(std::max(1.0f - u * u, 0.0f), 0.62f);
                const float yc = 0.382f + 0.015f * u;
                const float y = yc + 0.042f * env * (std::sin(a) >= 0.0f ? 1.0f : -1.0f);
                almond_loop.emplace_back(zs * az, y);
            }
            if (zs < 0.0f) std::reverse(almond_loop.begin(), almond_loop.end());
            const Color lamp_mask{0.045f, 0.048f, 0.056f};
            add_bumper_recess_tunnel(mb, almond_loop, 0.052f, af, ar, paint, lamp_mask, true);

            // Thin chrome inner accent bezel outlining the almond combination housing.
            for (std::size_t k = 0; k < almond_loop.size(); ++k) {
                const std::size_t kn = (k + 1) % almond_loop.size();
                const float z0 = almond_loop[k].first, y0 = almond_loop[k].second;
                const float z1 = almond_loop[kn].first, y1 = almond_loop[kn].second;
                const float x0 = eval_nose_surface_x(y0, std::abs(z0), af, ar) - 0.009f;
                const float x1 = eval_nose_surface_x(y1, std::abs(z1), af, ar) - 0.009f;
                mb.quad({x0, y0, z0}, {x1, y1, z1}, {x1 - 0.008f, y1, z1}, {x0 - 0.008f, y0, z0},
                        chrome, mat::Chrome);
            }

            // TWO deep 3D circular parabolic reflector bowls inside the almond housing (spirit_r_7.jpg):
            // - Inboard circle (az = 0.525, y = 0.390): mirror-chrome clear driving/position lamp
            // - Outboard circle (az = 0.628, y = 0.399): jewel-like faceted deep amber turn signal
            const V3 n_in = eval_nose_normal(0.390f, zs * 0.525f, af, ar);
            const V3 c_in{eval_nose_surface_x(0.390f, 0.525f, af, ar) - 0.020f, 0.390f,
                          zs * 0.525f};
            add_reflector_bowl(mb, c_in, n_in, 0.0305f, 0.030f, 20, chrome, mat::Chrome, true);
            mb.annulus(c_in + n_in * 0.002f, n_in, {0, 1, 0}, 0.0295f, 0.0325f, 20, chrome,
                       mat::Chrome);

            const V3 n_out = eval_nose_normal(0.399f, zs * 0.628f, af, ar);
            const V3 c_out{eval_nose_surface_x(0.399f, 0.628f, af, ar) - 0.020f, 0.399f,
                           zs * 0.628f};
            add_reflector_bowl(mb, c_out, n_out, 0.0315f, 0.030f, 20, {0.98f, 0.38f, 0.014f},
                               mat::ReflectorAmber, false);
            mb.annulus(c_out + n_out * 0.002f, n_out, {0, 1, 0}, 0.0305f, 0.0335f, 20, chrome,
                       mat::Chrome);

            // Sloped recessed matte-black headlamp bay following exact fender contour; deeper
            // forward of the front wheel arch (x > 1.58) to house the full sculpted bezel pod.
            {
                constexpr int kBaySegs = 36;
                const float cx_b = 0.5f * (kHeadlightHingeX + 1.775f);
                const float cz_b = 0.5f * (0.392f + 0.678f);
                std::vector<std::pair<float, float>> bay_rim;
                bay_rim.reserve(kBaySegs);
                for (int k = 0; k < kBaySegs; ++k) {
                    const float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(kBaySegs);
                    const float ca = std::cos(a), sa = std::sin(a);
                    float lo = 0.0f, hi = 0.24f;
                    for (int it = 0; it < 16; ++it) {
                        const float mid = 0.5f * (lo + hi);
                        if (sdf_popup_lid(cx_b + ca * mid, cz_b + sa * mid, 0.0f) < 0.0f) lo = mid;
                        else hi = mid;
                    }
                    const float r = 0.5f * (lo + hi);
                    bay_rim.emplace_back(cx_b + ca * r, cz_b + sa * r);
                }
                const Color bay_black{0.008f, 0.009f, 0.011f};
                const V3 floor_c{cx_b, 0.555f, zs * cz_b};
                for (int k = 0; k < kBaySegs; ++k) {
                    const int kn = (k + 1) % kBaySegs;
                    const auto [x0, z0] = bay_rim[static_cast<std::size_t>(k)];
                    const auto [x1, z1] = bay_rim[static_cast<std::size_t>(kn)];
                    const float y0 = eval_hood_surface_y(x0, z0, af, ar) - 0.002f;
                    const float y1 = eval_hood_surface_y(x1, z1, af, ar) - 0.002f;
                    const float b0y = (x0 < 1.58f) ? std::max(y0 - 0.072f, 0.655f) : (y0 - 0.125f);
                    const float b1y = (x1 < 1.58f) ? std::max(y1 - 0.072f, 0.655f) : (y1 - 0.125f);
                    const V3 t0{x0, y0, zs * z0}, t1{x1, y1, zs * z1};
                    const V3 b0{x0, b0y, zs * z0}, b1{x1, b1y, zs * z1};
                    mb.quad(t0, t1, b1, b0, bay_black, mat::Trim);
                    if (length(cross(b0 - floor_c, b1 - floor_c)) > 1e-10f) {
                        mb.tri(floor_c, b0, b1, {0, 1, 0}, bay_black, mat::Trim);
                    }
                }
            }
        }

        // 3) Sculpted open 3D bright-chrome Mazda Flying-M nose emblem (no dark backing disc:
        //    body paint shows cleanly through the emblem just like spirit_r_1.jpg!).
        {
            const float y_em = 0.506f;
            const float x_em = eval_nose_surface_x(y_em, 0.0f, af, ar) - 0.011f;
            const V3 n_em = normalize({0.58f, 0.81f, 0.0f});
            const V3 u_z{0.0f, 0.0f, 1.0f};
            const V3 v_up = cross(u_z, n_em);
            const V3 c_em{x_em, y_em, 0.0f};
            constexpr int kEmSegs = 28;
            for (int k = 0; k < kEmSegs; ++k) {
                const float a0 = 2.0f * kPiF * static_cast<float>(k) / kEmSegs;
                const float a1 = 2.0f * kPiF * static_cast<float>(k + 1) / kEmSegs;
                auto oval = [&](float a, float sc, float h) {
                    return c_em + n_em * h + u_z * (0.036f * sc * std::cos(a)) +
                           v_up * (0.027f * sc * std::sin(a));
                };
                // Beveled 3-facet 3D chrome oval ring (catches front, side & overhead reflections).
                const V3 b0o = oval(a0, 1.04f, 0.001f), b1o = oval(a1, 1.04f, 0.001f);
                const V3 t0o = oval(a0, 0.94f, 0.0065f), t1o = oval(a1, 0.94f, 0.0065f);
                const V3 t0i = oval(a0, 0.81f, 0.0065f), t1i = oval(a1, 0.81f, 0.0065f);
                const V3 b0i = oval(a0, 0.74f, 0.001f), b1i = oval(a1, 0.74f, 0.001f);
                mb.quad(b0o, b1o, t1o, t0o, chrome, mat::Chrome);
                mb.quad(t0o, t1o, t1i, t0i, chrome, mat::Chrome);
                mb.quad(t0i, t1i, b1i, b0i, chrome, mat::Chrome);
            }
            for (const float sv : {-1.0f, 1.0f}) {
                const V3 p0 = c_em + n_em * 0.0070f + u_z * (sv * 0.028f) + v_up * 0.009f;
                const V3 p1 = c_em + n_em * 0.0070f + u_z * (sv * 0.002f) - v_up * 0.017f;
                const V3 p2 = c_em + n_em * 0.0070f + u_z * (sv * 0.000f) - v_up * 0.008f;
                const V3 p3 = c_em + n_em * 0.0070f + u_z * (sv * 0.024f) + v_up * 0.014f;
                mb.quad(p0, p1, p2, p3, chrome, mat::Chrome);
                mb.quad(p0 - n_em * 0.005f, p1 - n_em * 0.005f, p1, p0, chrome, mat::Chrome);
                mb.quad(p3, p2, p2 - n_em * 0.005f, p3 - n_em * 0.005f, chrome, mat::Chrome);
            }
        }

        // 4) JDM 330x165 mm front plate, centred on a black bracket (straight-on Mazda Brand
        //    Space Spirit R photo): its centre level with the combo lamps, its lower ~30%
        //    overlapping the mouth's top edge, its top ~35 mm under the Flying-M. Flat and
        //    vertical, standing just proud of the nose.
        {
            constexpr float kPlateY = 0.362f, kPlateHy = 0.0825f, kPlateHz = 0.165f;
            const float x_pl = std::max({eval_nose_surface_x(kPlateY - kPlateHy, 0.0f, af, ar),
                                         eval_nose_surface_x(kPlateY, 0.0f, af, ar),
                                         eval_nose_surface_x(kPlateY + kPlateHy, 0.0f, af, ar)}) +
                               0.008f;
            mb.box({x_pl - 0.052f, kPlateY, 0.0f}, {0.050f, 0.070f, 0.120f}, trim, mat::Trim);
            mb.box({x_pl - 0.002f, kPlateY, 0.0f}, {0.002f, kPlateHy, kPlateHz},
                   {0.85f, 0.86f, 0.82f}, mat::Matte);
            const float plate_px = 0.0092f;
            const float plate_w = static_cast<float>(font::text_width("FD3S")) * plate_px;
            // Text runs toward -Z so it reads left-to-right for a viewer facing the nose.
            mb.text("FD3S", {x_pl + 0.001f, kPlateY - 0.047f, 0.5f * plate_w}, {0, 0, -1},
                    {0, 1, 0}, plate_px, {0.03f, 0.22f, 0.08f}, mat::Matte);
            for (const float bz : {-0.105f, 0.105f}) {
                mb.disc({x_pl + 0.001f, kPlateY + 0.063f, bz}, {1, 0, 0}, {0, 1, 0}, 0.008f, 10,
                        chrome, mat::Chrome);
            }
        }
    }

    // ---- 8. Sculpted aerodynamic teardrop door mirrors (anchored cleanly on door shoulder,
    //         just aft/below the black A-pillar sail gusset — matches Mazda Museum spirit_r_6.jpg!)
    std::vector<RigidPart> mirrors;
    for (const float zs : {1.0f, -1.0f}) {
        const std::size_t mirror_begin = mb.verts.size();
        const float x_m = 0.31f;
        const float y_belt = body_yh(x_m);
        const float z_belt = sample_fender_outer_z(x_m, y_belt, af, ar);
        // Sculpted curved pedestal stalk + circular fold-pivot seam collar on upper door skin.
        const V3 base_c{x_m + 0.035f, y_belt - 0.026f, zs * (z_belt - 0.020f)};
        const V3 neck_c{x_m + 0.012f, y_belt + 0.025f, zs * (z_belt + 0.052f)};
        // The body fit pushes the door skin out under the mirror foot; the whole mirror follows
        // it (RigidPart below), so pull the head in by the same amount to keep it at |z| 0.892
        // and let the arm shorten instead.
        const float foot_out = std::abs(body_fit({x_m, y_belt, z_belt}).z) - z_belt;
        const V3 head_c{x_m - 0.018f, y_belt + 0.054f, zs * (0.892f - foot_out)};
        add_tube_segment(mb, base_c, base_c + V3{-0.008f, 0.018f, zs * 0.018f}, 0.034f, 0.028f, 14,
                         paint, mat::Paint);
        add_tube_segment(mb, base_c + V3{-0.008f, 0.018f, zs * 0.018f},
                         base_c + V3{-0.010f, 0.022f, zs * 0.022f}, 0.027f, 0.027f, 14, trim,
                         mat::Trim);
        add_tube_segment(mb, base_c + V3{-0.010f, 0.022f, zs * 0.022f}, neck_c, 0.026f, 0.024f, 14,
                         paint, mat::Paint);
        add_tube_segment(mb, neck_c, head_c + V3{0.02f, -0.01f, -zs * 0.02f}, 0.026f, 0.032f, 14,
                         paint, mat::Paint);
        // Compound-curved aerodynamic teardrop mirror shell + recessed dark frame & blue-silver glass.
        add_ellipsoid(mb, head_c, {0.064f, 0.046f, 0.082f}, 12, 20, paint, mat::Paint);
        mb.disc(head_c + V3{-0.060f, -0.002f, 0.0f}, {-1, 0, 0}, {0, 1, 0}, 0.041f, 18, trim,
                mat::Trim);
        mb.disc(head_c + V3{-0.062f, -0.002f, 0.0f}, {-1, 0, 0}, {0, 1, 0}, 0.036f, 18,
                {0.58f, 0.66f, 0.74f}, mat::Chrome);
        // Follows the door skin under its foot (x_m is inside the overhang identity span).
        mirrors.push_back({mirror_begin, mb.verts.size(), {x_m, y_belt, zs * z_belt}});
    }

    // ---- 9. Authentic Kouki (KOITO 220-61859) curved smoked "sunglasses" taillight assembly,
    //         3D recessed circular pillow-grid reflector buckets, Series 8 rear badges, true 3D
    //         recessed trapezoidal JDM plate pocket, outboard pill lamps & right-side exhaust --
    {
        const Color kouki_cavity{0.010f, 0.009f, 0.011f};

        // 1) Recessed 3D Kouki "sunglasses" chamber wall & curved black internal backing!
        //    Exact contour traced around the full wrap-around sunglasses perimeter.
        {
            std::vector<std::pair<float, float>> kloop;
            kloop.reserve(76);
            // Top brow from -0.655 to +0.655
            for (int k = 0; k <= 24; ++k) {
                const float z = mixf(-0.655f, 0.655f, static_cast<float>(k) / 24.0f);
                const float y = 0.836f - 0.006f * smooth01(0.40f, 0.655f, std::abs(z));
                kloop.emplace_back(z, y);
            }
            // Right (+Z) tangent C1 semicircular outer corner wrap (top -> bottom)
            for (int k = 1; k < 12; ++k) {
                const float a = mixf(0.5f * kPiF, -0.5f * kPiF, static_cast<float>(k) / 12.0f);
                kloop.emplace_back(0.655f + 0.067f * std::cos(a), 0.763f + 0.067f * std::sin(a));
            }
            // Lower S-curve bridge from +0.655 across center arch back to -0.655
            for (int k = 0; k <= 28; ++k) {
                const float z = mixf(0.655f, -0.655f, static_cast<float>(k) / 28.0f);
                const float az = std::abs(z);
                const float y = mixf(0.782f, 0.696f, smooth01(0.325f, 0.435f, az));
                kloop.emplace_back(z, y);
            }
            // Left (-Z) tangent C1 semicircular outer corner wrap (bottom -> top)
            for (int k = 1; k < 12; ++k) {
                const float a = mixf(-0.5f * kPiF, 0.5f * kPiF, static_cast<float>(k) / 12.0f);
                kloop.emplace_back(-0.655f - 0.067f * std::cos(a), 0.763f + 0.067f * std::sin(a));
            }
            add_rear_recess_tunnel(mb, kloop, 0.056f, af, ar, dark_acrylic, mat::GlossTrim,
                                   kouki_cavity, mat::Trim);

            // Curved dark interior floor recessed 48 mm behind outer lens (20 mm clear behind
            // every 3D parabolic circular Kouki reflector bowl so full glowing discs show!).
            constexpr int kKz = 44;
            constexpr int kKy = 6;
            for (int iz = 0; iz < kKz; ++iz) {
                const float za = mixf(-0.722f, 0.722f, static_cast<float>(iz) / kKz);
                const float zb = mixf(-0.722f, 0.722f, static_cast<float>(iz + 1) / kKz);
                const float zm = 0.5f * (za + zb);
                const float azm = std::abs(zm);
                const float y_hi = 0.835f - 0.006f * smooth01(0.40f, 0.655f, azm);
                const float y_lo = mixf(0.782f, 0.696f, smooth01(0.325f, 0.435f, azm));
                for (int iy = 0; iy < kKy; ++iy) {
                    const float ya = mixf(y_lo, y_hi, static_cast<float>(iy) / kKy);
                    const float yb = mixf(y_lo, y_hi, static_cast<float>(iy + 1) / kKy);
                    const float ym = 0.5f * (ya + yb);
                    if (sdf_kouki_bar(ym, azm) > 0.004f) continue;
                    const V3 p00{eval_rear_surface_x(ya, std::abs(za), af, ar) + 0.050f, ya, za};
                    const V3 p10{eval_rear_surface_x(ya, std::abs(zb), af, ar) + 0.050f, ya, zb};
                    const V3 p11{eval_rear_surface_x(yb, std::abs(zb), af, ar) + 0.050f, yb, zb};
                    const V3 p01{eval_rear_surface_x(yb, std::abs(za), af, ar) + 0.050f, yb, za};
                    mb.quad(p10, p00, p01, p11, kouki_cavity, mat::Trim);
                }
            }
        }

        // 2) Six deep 3D recessed circular Kouki reflector buckets (outer 74 mm amber turn signal
        //    at |z|=0.630, middle & inner 78 mm crimson rings at |z|=0.540 & 0.445) + internal
        //    vertical divider ribs + recessed center CHMSL brake strip!
        for (const float zs : {1.0f, -1.0f}) {
            auto kouki_bucket = [&](float lz, float r, Color col, float m) {
                const float y_c = 0.763f;
                const V3 n = eval_rear_normal(y_c, zs * lz, af, ar);
                const float x_s = eval_rear_surface_x(y_c, lz, af, ar);
                const V3 rim_c = V3{x_s, y_c, zs * lz} - n * 0.011f;
                add_reflector_bowl(mb, rim_c, n, r, 0.016f, 22, col, m, false);
                const V3 u_up = normalize(V3{0, 1, 0} - n * n.y);
                mb.annulus(rim_c + n * 0.002f, n, u_up, r, r + 0.0055f, 22,
                           {0.028f, 0.028f, 0.032f}, mat::GlossTrim);
            };
            kouki_bucket(0.628f, 0.0365f, {0.96f, 0.36f, 0.012f}, mat::ReflectorAmber);
            kouki_bucket(0.538f, 0.0390f, {1.0f, 0.050f, 0.030f}, mat::Taillight);
            kouki_bucket(0.443f, 0.0390f, {1.0f, 0.050f, 0.030f}, mat::Taillight);

            // Subtle vertical dark chamber divider ribs between the 3 circular lenses (spirit_r_8).
            for (const float dz : {0.491f, 0.584f}) {
                const float xd = eval_rear_surface_x(0.763f, dz, af, ar) + 0.014f;
                mb.box({xd + 0.012f, 0.763f, zs * dz}, {0.012f, 0.048f, 0.0025f},
                       {0.032f, 0.032f, 0.036f}, mat::GlossTrim);
            }
        }
        // Center recessed horizontal CHMSL brake strip inside upper smoked bridge.
        for (int k = 0; k < 8; ++k) {
            const float z0 = mixf(-0.165f, 0.165f, static_cast<float>(k) / 8.0f);
            const float z1 = mixf(-0.165f, 0.165f, static_cast<float>(k + 1) / 8.0f);
            const float x0 = eval_rear_surface_x(0.812f, std::abs(z0), af, ar) + 0.016f;
            const float x1 = eval_rear_surface_x(0.812f, std::abs(z1), af, ar) + 0.016f;
            mb.quad({x1, 0.802f, z1}, {x0, 0.802f, z0}, {x0, 0.822f, z0}, {x1, 0.822f, z1},
                    {1.0f, 0.04f, 0.02f}, mat::Chmsl);
        }

        // 3) Authentic Series 8 Rear Badges on arched center painted deck (spirit_r_5.jpg):
        //    - Center 3D open bright-chrome Mazda Flying-M + circular chrome keyhole underneath
        //    - Left (-Z): chrome "RX-7" script   |   Right (+Z): chrome "MAZDA" script
        {
            const float y_em = 0.708f;
            const float x_em = eval_rear_surface_x(y_em, 0.0f, af, ar);
            const V3 n_em = eval_rear_normal(y_em, 0.0f, af, ar);
            const V3 u_z{0.0f, 0.0f, 1.0f};
            const V3 v_up = normalize(cross(n_em, u_z));
            const V3 c_em{x_em, y_em, 0.0f};
            constexpr int kEmSegs = 26;
            for (int k = 0; k < kEmSegs; ++k) {
                const float a0 = 2.0f * kPiF * static_cast<float>(k) / kEmSegs;
                const float a1 = 2.0f * kPiF * static_cast<float>(k + 1) / kEmSegs;
                auto oval = [&](float a, float sc, float h) {
                    return c_em + n_em * h + u_z * (0.036f * sc * std::cos(a)) +
                           v_up * (0.028f * sc * std::sin(a));
                };
                mb.quad(oval(a0, 1.04f, 0.001f), oval(a1, 1.04f, 0.001f),
                        oval(a1, 0.94f, 0.006f), oval(a0, 0.94f, 0.006f), chrome, mat::Chrome);
                mb.quad(oval(a0, 0.94f, 0.006f), oval(a1, 0.94f, 0.006f),
                        oval(a1, 0.81f, 0.006f), oval(a0, 0.81f, 0.006f), chrome, mat::Chrome);
                mb.quad(oval(a0, 0.81f, 0.006f), oval(a1, 0.81f, 0.006f),
                        oval(a1, 0.74f, 0.001f), oval(a0, 0.74f, 0.001f), chrome, mat::Chrome);
            }
            for (const float sv : {-1.0f, 1.0f}) {
                const V3 p0 = c_em + n_em * 0.0065f + u_z * (sv * 0.027f) + v_up * 0.009f;
                const V3 p1 = c_em + n_em * 0.0065f + u_z * (sv * 0.002f) - v_up * 0.017f;
                const V3 p2 = c_em + n_em * 0.0065f + u_z * (sv * 0.000f) - v_up * 0.008f;
                const V3 p3 = c_em + n_em * 0.0065f + u_z * (sv * 0.023f) + v_up * 0.014f;
                mb.quad(p0, p1, p2, p3, chrome, mat::Chrome);
            }
            // Circular chrome trunk keyhole directly below Flying-M.
            const float y_key = 0.648f;
            const V3 c_key{eval_rear_surface_x(y_key, 0.0f, af, ar), y_key, 0.0f};
            const V3 n_key = eval_rear_normal(y_key, 0.0f, af, ar);
            mb.disc(c_key + n_key * 0.004f, n_key, {0, 1, 0}, 0.0105f, 14, chrome, mat::Chrome);
            mb.disc(c_key + n_key * 0.005f, n_key, {0, 1, 0}, 0.0050f, 10, trim, mat::Trim);

            // Crisp chrome "RX-7" (left -Z) and "MAZDA" (right +Z) rear badges!
            const float px_rx = 0.0038f;
            const float rx_w = static_cast<float>(font::text_width("RX-7")) * px_rx;
            const float x_rx = eval_rear_surface_x(0.692f, 0.285f, af, ar) - 0.006f;
            mb.text("RX-7", {x_rx, 0.684f, -0.285f - 0.5f * rx_w}, {0, 0, 1}, {0, 1, 0}, px_rx,
                    chrome, mat::Chrome);
            const float px_mz = 0.0032f;
            const float mz_w = static_cast<float>(font::text_width("MAZDA")) * px_mz;
            const float x_mz = eval_rear_surface_x(0.692f, 0.285f, af, ar) - 0.006f;
            mb.text("MAZDA", {x_mz, 0.684f, 0.285f - 0.5f * mz_w}, {0, 0, 1}, {0, 1, 0}, px_mz,
                    chrome, mat::Chrome);
        }

        // 4) True 3D recessed trapezoidal JDM 330x165 mm rear license plate pocket (spirit_r_5.jpg)!
        {
            std::vector<std::pair<float, float>> ploop;
            constexpr int kPlN = 28;
            ploop.reserve(kPlN);
            for (int k = 0; k < kPlN; ++k) {
                const float a = 2.0f * kPiF * static_cast<float>(k) / kPlN;
                const float ca = std::cos(a), sa = std::sin(a);
                const float y_v = 0.367f + (0.089f - 0.014f) * std::clamp(sa * 2.4f, -1.0f, 1.0f) +
                                  0.014f * sa;
                const float ty = std::clamp((y_v - 0.278f) / (0.456f - 0.278f), 0.0f, 1.0f);
                const float hz = mixf(0.172f, 0.184f, ty);
                const float z_v = (hz - 0.014f) * std::clamp(ca * 2.4f, -1.0f, 1.0f) + 0.014f * ca;
                ploop.emplace_back(z_v, y_v);
            }
            add_rear_recess_tunnel(mb, ploop, 0.056f, af, ar, paint, mat::Paint, paint, mat::Paint);

            // Recessed JDM 330x165 mm plate mounted cleanly inside the 56 mm deep pocket.
            const float x_pl = eval_rear_surface_x(0.367f, 0.0f, af, ar) + 0.044f;
            mb.box({x_pl + 0.004f, 0.367f, 0.0f}, {0.005f, 0.084f, 0.168f}, trim, mat::Trim);
            mb.quad({x_pl - 0.002f, 0.286f, 0.165f}, {x_pl - 0.002f, 0.286f, -0.165f},
                    {x_pl - 0.002f, 0.449f, -0.165f}, {x_pl - 0.002f, 0.449f, 0.165f},
                    {0.85f, 0.86f, 0.82f}, mat::Matte);
            const float plate_px = 0.0092f;
            const float plate_w = static_cast<float>(font::text_width("FD3S")) * plate_px;
            mb.text("FD3S", {x_pl - 0.005f, 0.320f, -0.5f * plate_w}, {0, 0, 1}, {0, 1, 0},
                    plate_px, {0.03f, 0.22f, 0.08f}, mat::Matte);
            // Twin chrome mounting bolts & aluminum JDM prefecture seal (封印).
            mb.disc({x_pl - 0.005f, 0.430f, -0.105f}, {-1, 0, 0}, {0, 1, 0}, 0.010f, 10, chrome,
                    mat::Chrome);
            mb.disc({x_pl - 0.005f, 0.430f, 0.105f}, {-1, 0, 0}, {0, 1, 0}, 0.006f, 8, chrome,
                    mat::Chrome);
        }

        // 5) Outboard rounded stadium / pill lower bumper capsules (inner 1/3 white reverse +
        //    outer 2/3 crimson reflex reflector) + slim red rear quarter side markers!
        for (const float zs : {1.0f, -1.0f}) {
            auto add_curved_pill = [&](float z_in, float z_out, float y_c, float hh, float proud,
                                       Color col, float m, bool round_in, bool round_out) {
                constexpr int kSegs = 12;
                for (int k = 0; k < kSegs; ++k) {
                    const float t0 = static_cast<float>(k) / kSegs;
                    const float t1 = static_cast<float>(k + 1) / kSegs;
                    auto env_h = [&](float t) {
                        float e = 1.0f;
                        if (round_in && t < 0.22f) {
                            const float u = 1.0f - t / 0.22f;
                            e = std::sqrt(std::max(1.0f - u * u, 0.0f));
                        }
                        if (round_out && t > 0.78f) {
                            const float u = (t - 0.78f) / 0.22f;
                            e = std::sqrt(std::max(1.0f - u * u, 0.0f));
                        }
                        return hh * e;
                    };
                    const float z0 = mixf(z_in, z_out, t0), z1 = mixf(z_in, z_out, t1);
                    const float h0 = env_h(t0), h1 = env_h(t1);
                    const float y0c = y_c + 0.014f * t0, y1c = y_c + 0.014f * t1;
                    auto pt = [&](float az, float y) -> V3 {
                        const V3 n = eval_rear_normal(y, zs * az, af, ar);
                        return V3{eval_rear_surface_x(y, az, af, ar), y, zs * az} + n * proud;
                    };
                    const V3 p00 = pt(z0, y0c - h0), p10 = pt(z1, y1c - h1);
                    const V3 p11 = pt(z1, y1c + h1), p01 = pt(z0, y0c + h0);
                    auto emit_tri = [&](V3 a, V3 b, V3 c) {
                        if (length(cross(b - a, c - a)) > 1e-9f) mb.tri_auto(a, b, c, col, m);
                    };
                    if (zs > 0.0f) {
                        emit_tri(p10, p00, p01);
                        emit_tri(p10, p01, p11);
                    } else {
                        emit_tri(p00, p10, p11);
                        emit_tri(p00, p11, p01);
                    }
                }
            };
            // Dark thin stadium perimeter bezel hugging the curved lower bumper.
            add_curved_pill(0.415f, 0.652f, 0.376f, 0.022f, 0.005f, dark_acrylic, mat::GlossTrim,
                            true, true);
            // Inner 1/3 white reverse lamp + outer 2/3 glossy ruby reflex reflector!
            add_curved_pill(0.422f, 0.502f, 0.376f, 0.017f, 0.0085f, {0.92f, 0.94f, 0.96f},
                            mat::ReverseLamp, true, false);
            add_curved_pill(0.505f, 0.644f, 0.381f, 0.017f, 0.0085f, {0.72f, 0.018f, 0.014f},
                            mat::GlossTrim, false, true);

            // Slim horizontal crimson rear-quarter bumper side marker flush with exact tapered
            // rear superellipse flank (spirit_r_3.jpg & spirit_r_4.jpg — zero floating offset!).
            const float xm_r = -1.78f, ym_r = 0.448f;
            const float sin_r = std::clamp((xm_r - kRearJoin) / (kRearTip - kRearJoin), 0.0f, 0.99f);
            const float w_r = std::pow(std::sqrt(std::max(1.0f - sin_r * sin_r, 0.0f)), 0.70f);
            const float zm_r = sample_fender_outer_z(xm_r, ym_r, af, ar) * w_r;
            add_ellipsoid(mb, {xm_r, ym_r, zs * (zm_r - 0.006f)}, {0.052f, 0.012f, 0.010f}, 8, 14,
                          {0.78f, 0.018f, 0.014f}, mat::GlossTrim);
        }

        // 6) Authentic FD3S right-side (+Z) stainless muffler & staggered twin 76 mm rolled
        //    slant-cut chrome tips tucked cleanly underneath the smooth curved rear bumper!
        mb.tube({-1.85f, 0.238f, 0.48f}, {1, 0, 0}, {0, 1, 0}, 0.068f, 0.11f, 16,
                {0.62f, 0.64f, 0.68f}, mat::Metal);
        const std::array<std::pair<float, float>, 2> tips{{{0.43f, -2.078f}, {0.525f, -2.064f}}};
        for (const auto& [tz, tx_end] : tips) {
            const float half_l = 0.065f;
            mb.tube({tx_end + half_l, 0.228f, tz}, {1, 0, 0}, {0, 1, 0}, 0.037f, half_l, 20, chrome,
                    mat::Chrome);
            mb.annulus({tx_end, 0.228f, tz}, {-1, 0, 0}, {0, 1, 0}, 0.029f, 0.037f, 20, chrome,
                       mat::Chrome);
            mb.disc({tx_end + 0.006f, 0.228f, tz}, {-1, 0, 0}, {0, 1, 0}, 0.029f, 16,
                    {0.012f, 0.012f, 0.014f}, mat::Trim);
        }
    }

    // ---- 10. Authentic Series 8 / Spirit R sculpted integrated-pylon rear wing ---------------
    //          Two bulbous forward-swept curved outer endplate-pedestals flowing organically out
    //          of the outer rear deck corners cradling a gently arched cambered airfoil blade!
    //          (Matches Mazda Museum spirit_r_4.jpg & spirit_r_5.jpg — zero flat plank sticks!)
    {
        constexpr int kFoilPts = 18;
        // Closed smooth cambered rounded airfoil / teardrop section in local (u_chord, v_thick).
        auto airfoil_uv = [](int k) -> std::pair<float, float> {
            const float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(kFoilPts);
            // Smooth NACA-like teardrop: rounded leading nose (+0.5), tapered trailing edge (-0.5).
            const float s = 0.5f * std::cos(a);  // +0.5 leading -> -0.5 trailing
            const float t_c = 0.5f - s;          // 0 at nose -> 1 at tail
            const float half_t =
                0.5f * (1.35f * std::sqrt(std::max(t_c, 0.0f)) - 0.55f * t_c - 0.52f * t_c * t_c);
            const float camber = 0.14f * std::sin(t_c * kPiF);
            const float v = (std::sin(a) >= 0.0f ? half_t : -half_t * 0.72f) + camber;
            return {s, v};
        };

        // 1) Sculpted bulbous outer endplate-pedestal J-cradles (18 stations from inboard deck toe
        //    curving smoothly outboard and upward into the forward-raked bulbous wing endplate!).
        for (const float zs : {1.0f, -1.0f}) {
            struct PylonStation {
                float x_c, y_c, z_c;  // spine center (z_c >= 0, mirrored by zs)
                float chord;          // longitudinal chord length (m)
                float thick;          // thickness normal to spine (m)
                float tilt;           // cross-section pitch angle (rad)
            };
            // Smooth 11-station J-curve flowing out of rear deck (y~0.875) up to taut OEM tip (1.046)!
            constexpr std::array<PylonStation, 11> kPylon{{
                {-1.865f, 0.872f, 0.425f, 0.165f, 0.018f, -0.08f},  // inboard deck toe fillet
                {-1.875f, 0.880f, 0.475f, 0.235f, 0.032f, -0.06f},
                {-1.882f, 0.888f, 0.540f, 0.280f, 0.042f, -0.04f},  // wide sculpted deck foot
                {-1.888f, 0.896f, 0.595f, 0.288f, 0.044f, -0.03f},
                {-1.896f, 0.914f, 0.632f, 0.282f, 0.045f, -0.02f},  // sweeping outer elbow bend
                {-1.906f, 0.940f, 0.648f, 0.270f, 0.042f, 0.00f},
                {-1.918f, 0.970f, 0.652f, 0.258f, 0.039f, 0.02f},   // vertical bulbous endplate
                {-1.930f, 1.000f, 0.648f, 0.242f, 0.036f, 0.04f},
                {-1.942f, 1.026f, 0.640f, 0.218f, 0.030f, 0.06f},
                {-1.954f, 1.042f, 0.630f, 0.172f, 0.022f, 0.08f},   // rounded upper crest
                {-1.962f, 1.048f, 0.620f, 0.082f, 0.010f, 0.10f},   // smooth dome cap
            }};
            constexpr std::size_t kSt = kPylon.size();
            std::array<std::array<V3, kFoilPts>, kSt> rings{};
            for (std::size_t s = 0; s < kSt; ++s) {
                const V3 c{kPylon[s].x_c, kPylon[s].y_c, zs * kPylon[s].z_c};
                const V3 prev = (s > 0) ? V3{kPylon[s - 1].x_c, kPylon[s - 1].y_c,
                                             zs * kPylon[s - 1].z_c}
                                        : c - V3{0.0f, 0.0f, zs * 0.05f};
                const V3 next = (s + 1 < kSt) ? V3{kPylon[s + 1].x_c, kPylon[s + 1].y_c,
                                                   zs * kPylon[s + 1].z_c}
                                              : c + V3{0.0f, 0.03f, -zs * 0.01f};
                const V3 tang = normalize(next - prev);
                // Normal in YZ plane perpendicular to the J-curve spine!
                const V3 n_yz = normalize(cross(V3{1.0f, 0.0f, 0.0f}, tang));
                const float ct = std::cos(kPylon[s].tilt), st = std::sin(kPylon[s].tilt);
                const V3 x_ax = normalize(V3{ct, st, 0.0f});
                for (int k = 0; k < kFoilPts; ++k) {
                    const auto [u, v] = airfoil_uv(k);
                    // On outboard cheek (s=5..8, outer side), subtle sculpted concave teardrop scoop.
                    rings[s][static_cast<std::size_t>(k)] =
                        c + x_ax * (u * kPylon[s].chord) + n_yz * (v * kPylon[s].thick * zs);
                }
            }
            auto ring_nrm = [&](std::size_t s, int k) -> V3 {
                const auto kp = static_cast<std::size_t>((k + 1) % kFoilPts);
                const auto km = static_cast<std::size_t>((k + kFoilPts - 1) % kFoilPts);
                const std::size_t sm = (s > 0) ? s - 1 : 0;
                const std::size_t sp = (s + 1 < kSt) ? s + 1 : kSt - 1;
                const V3 tu = rings[s][kp] - rings[s][km];
                const V3 ts = rings[sp][static_cast<std::size_t>(k)] -
                              rings[sm][static_cast<std::size_t>(k)];
                V3 n = normalize(cross(ts, tu));
                const V3 c{kPylon[s].x_c, kPylon[s].y_c, zs * kPylon[s].z_c};
                if (dot(n, rings[s][static_cast<std::size_t>(k)] - c) < 0.0f) n = -n;
                return n;
            };
            for (std::size_t s = 0; s + 1 < kSt; ++s) {
                for (int k = 0; k < kFoilPts; ++k) {
                    const int kn = (k + 1) % kFoilPts;
                    const auto uk = static_cast<std::size_t>(k);
                    const auto ukn = static_cast<std::size_t>(kn);
                    const V3 a = rings[s][uk], b = rings[s + 1][uk];
                    const V3 c = rings[s + 1][ukn], d = rings[s][ukn];
                    const V3 na = ring_nrm(s, k), nb = ring_nrm(s + 1, k);
                    const V3 nc = ring_nrm(s + 1, kn), nd = ring_nrm(s, kn);
                    if (length(cross(b - a, c - a)) > 1e-10f) {
                        mb.vertex(a, na, paint, mat::Paint);
                        mb.vertex(b, nb, paint, mat::Paint);
                        mb.vertex(c, nc, paint, mat::Paint);
                    }
                    if (length(cross(c - a, d - a)) > 1e-10f) {
                        mb.vertex(a, na, paint, mat::Paint);
                        mb.vertex(c, nc, paint, mat::Paint);
                        mb.vertex(d, nd, paint, mat::Paint);
                    }
                }
            }
            // Close top crest cap smoothly.
            const V3 top_c{kPylon[kSt - 1].x_c, kPylon[kSt - 1].y_c + 0.004f,
                           zs * kPylon[kSt - 1].z_c};
            for (int k = 0; k < kFoilPts; ++k) {
                const int kn = (k + 1) % kFoilPts;
                const V3 a = rings[kSt - 1][static_cast<std::size_t>(k)];
                const V3 b = rings[kSt - 1][static_cast<std::size_t>(kn)];
                if (length(cross(b - top_c, a - top_c)) > 1e-10f) {
                    mb.tri_auto(top_c, a, b, paint, mat::Paint);
                }
            }
        }

        // 2) Gently arched cambered Series 8 main airfoil blade spanning cleanly between the two
        //    sculpted outer endplates (24 spanwise stations x 18 smooth airfoil points + wicker lip).
        constexpr int kSpanN = 24;
        constexpr float kWingHalfZ = 0.640f;
        std::array<std::array<V3, kFoilPts>, kSpanN + 1> blade{};
        for (int iz = 0; iz <= kSpanN; ++iz) {
            const float u_span = -1.0f + 2.0f * static_cast<float>(iz) / static_cast<float>(kSpanN);
            const float z = u_span * kWingHalfZ;
            const float arch = 1.0f - u_span * u_span;
            const float y_c = 0.996f + 0.015f * arch;     // gentle +15 mm graceful upward arch
            const float x_c = -1.940f + 0.014f * arch;    // subtle forward-swept leading bow
            const float chord = 0.168f + 0.012f * arch;   // 180 mm center chord
            const float thick = 0.032f;
            const float pitch = -0.14f;  // ~8 deg factory Step-3 Series 8 downforce angle
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            for (int k = 0; k < kFoilPts; ++k) {
                const auto [u, v] = airfoil_uv(k);
                const float lx = u * chord;
                const float ly = v * thick;
                blade[static_cast<std::size_t>(iz)][static_cast<std::size_t>(k)] = {
                    x_c + lx * cp - ly * sp, y_c + lx * sp + ly * cp, z};
            }
        }
        auto blade_nrm = [&](int iz, int k) -> V3 {
            const int izm = std::max(iz - 1, 0), izp = std::min(iz + 1, kSpanN);
            const auto kp = static_cast<std::size_t>((k + 1) % kFoilPts);
            const auto km = static_cast<std::size_t>((k + kFoilPts - 1) % kFoilPts);
            const auto uk = static_cast<std::size_t>(k);
            const V3 tz = blade[static_cast<std::size_t>(izp)][uk] -
                          blade[static_cast<std::size_t>(izm)][uk];
            const V3 tu = blade[static_cast<std::size_t>(iz)][kp] -
                          blade[static_cast<std::size_t>(iz)][km];
            V3 n = normalize(cross(tu, tz));
            const float u_s = -1.0f + 2.0f * static_cast<float>(iz) / static_cast<float>(kSpanN);
            const V3 ctr{-1.940f + 0.014f * (1.0f - u_s * u_s),
                         0.996f + 0.015f * (1.0f - u_s * u_s), u_s * kWingHalfZ};
            if (dot(n, blade[static_cast<std::size_t>(iz)][uk] - ctr) < 0.0f) n = -n;
            return n;
        };
        for (int iz = 0; iz < kSpanN; ++iz) {
            for (int k = 0; k < kFoilPts; ++k) {
                const int kn = (k + 1) % kFoilPts;
                const auto uk = static_cast<std::size_t>(k);
                const auto ukn = static_cast<std::size_t>(kn);
                const V3 a = blade[static_cast<std::size_t>(iz)][uk];
                const V3 b = blade[static_cast<std::size_t>(iz + 1)][uk];
                const V3 c = blade[static_cast<std::size_t>(iz + 1)][ukn];
                const V3 d = blade[static_cast<std::size_t>(iz)][ukn];
                const V3 na = blade_nrm(iz, k), nb = blade_nrm(iz + 1, k);
                const V3 nc = blade_nrm(iz + 1, kn), nd = blade_nrm(iz, kn);
                if (length(cross(b - a, c - a)) > 1e-10f) {
                    mb.vertex(a, na, paint, mat::Paint);
                    mb.vertex(b, nb, paint, mat::Paint);
                    mb.vertex(c, nc, paint, mat::Paint);
                }
                if (length(cross(c - a, d - a)) > 1e-10f) {
                    mb.vertex(a, na, paint, mat::Paint);
                    mb.vertex(c, nc, paint, mat::Paint);
                    mb.vertex(d, nd, paint, mat::Paint);
                }
            }
        }
    }

    apply_overhangs(mb.verts);
    apply_body_fit(mb.verts, {0.0f, 0.0f, 0.0f}, mirrors);
    return mb.verts;
}

std::vector<Vertex> build_car_glass(const drift::VehicleParams& /*p*/) {
    MeshBuilder mb;
    const Color glass{1.0f, 1.0f, 1.0f};

    // Emit all 3 flush curved window panes directly from the EXACT unified C2 greenhouse dome
    // (guaranteed 0.00 mm seam gap against A-pillars, double-bubble roof & C-pillar sails!).
    // Vertex color channels encode exact glazing metadata for shaders.hpp:
    //   r = normalized inward distance from window edge (0 at black weatherstrip -> 1 at 45 mm inside)
    //   g = 1.0 on bubble rear hatch glass (enables horizontal copper defroster grid)
    //   b = 1.0 on front windshield (enables subtle top sun-visor tint band)
    {
        std::vector<std::array<V3, kGhProf>> gh_grid(kGhStations + 1);
        std::vector<std::array<V3, kGhProf>> gh_nrm(kGhStations + 1);
        for (int i = 0; i <= kGhStations; ++i) {
            for (int j = 0; j < kGhProf; ++j) {
                gh_grid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    eval_greenhouse_pt(i, j);
            }
        }
        for (int i = 0; i <= kGhStations; ++i) {
            for (int j = 0; j < kGhProf; ++j) {
                const auto ui = static_cast<std::size_t>(i);
                const auto uj = static_cast<std::size_t>(j);
                const auto jm = static_cast<std::size_t>(std::max(j - 1, 0));
                const auto jp = static_cast<std::size_t>(std::min(j + 1, kGhProf - 1));
                V3 tu = gh_grid[ui][jp] - gh_grid[ui][jm];
                if (length(tu) < 1e-6f) tu = {0.0f, 1.0f, 0.0f};
                V3 tx;
                if (i == 0) tx = {0.0f, 0.0f, 1.0f};
                else if (i == kGhStations) tx = {0.0f, 0.0f, -1.0f};
                else {
                    tx = gh_grid[static_cast<std::size_t>(i + 1)][uj] -
                         gh_grid[static_cast<std::size_t>(i - 1)][uj];
                    if (length(tx) < 1e-6f) tx = {0.01f, 0.0f, 0.0f};
                }
                V3 n = normalize(cross(tx, tu));
                const V3 p0 = gh_grid[ui][uj];
                const V3 out{p0.x + 0.55f, p0.y - 0.78f, p0.z + 0.002f};
                if (dot(n, out) < 0.0f) n = -n;
                if (j == kGhProf - 1 || i == 0 || i == kGhStations) {
                    n.z = 0.0f;
                    n = normalize(n);
                }
                gh_nrm[ui][uj] = n;
            }
        }

        for (int side = 0; side < 2; ++side) {
            const float sz = (side == 0) ? 1.0f : -1.0f;
            auto GP = [&](int i, int j) {
                V3 v = gh_grid[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                v.z *= sz;
                return v;
            };
            auto GN = [&](int i, int j) {
                V3 n = gh_nrm[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                n.z *= sz;
                return n;
            };
            for (int i = 0; i < kGhStations; ++i) {
                for (int j = 0; j < kGhProf - 1; ++j) {
                    const ClipVert va{GP(i, j), GN(i, j)};
                    const ClipVert vb{GP(i + 1, j), GN(i + 1, j)};
                    const ClipVert vc{GP(i + 1, j + 1), GN(i + 1, j + 1)};
                    const ClipVert vd{GP(i, j + 1), GN(i, j + 1)};

                    auto emit_pane = [&](auto&& sdf_fn, float tag_g, float tag_b, bool side_mask) {
                        std::vector<std::array<ClipVert, 3>> pane{{va, vb, vc}, {va, vc, vd}};
                        clip_tris_inside_sdf(pane, [&](const V3& p) { return sdf_fn(p) + 0.012f; });
                        if (side_mask) {
                            // Keep side glass strictly clear of the A-pillar sail gusset & hidden door handle.
                            clip_tris_outside_sdf(pane, [](const V3& p) { return 0.298f - p.x; });
                            clip_tris_outside_sdf(pane, [](const V3& p) { return p.x + 0.753f; });
                        }
                        for (const auto& t : pane) {
                            if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                                for (const auto& cv : t) {
                                    const float d_in = std::max(-(sdf_fn(cv.p) + 0.012f), 0.0f);
                                    const float edge_r = std::clamp(d_in / 0.048f, 0.0f, 1.0f);
                                    mb.vertex(cv.p - cv.n * 0.0045f, cv.n, {edge_r, tag_g, tag_b},
                                              mat::Glass);
                                }
                            }
                        }
                    };
                    emit_pane(sdf_windshield, 0.0f, 1.0f, false);
                    emit_pane(sdf_side_window, 0.0f, 0.0f, true);
                    emit_pane(sdf_rear_hatch, 1.0f, 0.0f, false);
                }
            }
        }
    }

    // Flush compound-curved crystal-clear acrylic cover lenses over the Series 8 almond combo lamps.
    {
        const float af = 1.2125f, ar = -1.2125f;
        for (const float zs : {1.0f, -1.0f}) {
            constexpr int kU = 14;
            constexpr int kV = 6;
            auto lens_pt = [&](int iu, int iv) -> V3 {
                const float u = -0.96f + 1.92f * static_cast<float>(iu) / static_cast<float>(kU);
                const float v = -0.94f + 1.88f * static_cast<float>(iv) / static_cast<float>(kV);
                const float az = 0.580f + 0.145f * u;
                const float env = std::pow(std::max(1.0f - u * u, 0.0f), 0.62f);
                const float yc = 0.382f + 0.015f * u;
                const float y = yc + 0.042f * env * v;
                const V3 n = eval_nose_normal(y, zs * az, af, ar);
                const float x = eval_nose_surface_x(y, az, af, ar);
                return V3{x, y, zs * az} + n * 0.0025f;
            };
            for (int iu = 0; iu < kU; ++iu) {
                for (int iv = 0; iv < kV; ++iv) {
                    const V3 a = lens_pt(iu, iv), b = lens_pt(iu + 1, iv);
                    const V3 c = lens_pt(iu + 1, iv + 1), d = lens_pt(iu, iv + 1);
                    const V3 na = eval_nose_normal(a.y, a.z, af, ar);
                    const V3 nb = eval_nose_normal(b.y, b.z, af, ar);
                    const V3 nc = eval_nose_normal(c.y, c.z, af, ar);
                    const V3 nd = eval_nose_normal(d.y, d.z, af, ar);
                    if (length(cross(b - a, c - a)) > 1e-10f) {
                        mb.vertex(a, na, glass, mat::LampGlass);
                        mb.vertex(b, nb, glass, mat::LampGlass);
                        mb.vertex(c, nc, glass, mat::LampGlass);
                    }
                    if (length(cross(c - a, d - a)) > 1e-10f) {
                        mb.vertex(a, na, glass, mat::LampGlass);
                        mb.vertex(c, nc, glass, mat::LampGlass);
                        mb.vertex(d, nd, glass, mat::LampGlass);
                    }
                }
            }
        }

        // Flush compound-curved glossy DARK-SMOKED outer acrylic cover over the entire Kouki
        // "sunglasses" taillight assembly (analytically clipped to exact sdf_kouki_bar!).
        {
            const Color smoked{0.14f, 0.12f, 0.14f};
            constexpr int kKz = 52;
            constexpr int kKy = 10;
            for (int iz = 0; iz < kKz; ++iz) {
                const float za = mixf(-0.74f, 0.74f, static_cast<float>(iz) / kKz);
                const float zb = mixf(-0.74f, 0.74f, static_cast<float>(iz + 1) / kKz);
                for (int iy = 0; iy < kKy; ++iy) {
                    const float ya = mixf(0.688f, 0.842f, static_cast<float>(iy) / kKy);
                    const float yb = mixf(0.688f, 0.842f, static_cast<float>(iy + 1) / kKy);
                    auto kv = [&](float y, float z) -> ClipVert {
                        const V3 n = eval_rear_normal(y, z, af, ar);
                        const float x = eval_rear_surface_x(y, std::abs(z), af, ar);
                        return {V3{x, y, z} + n * 0.0025f, n};
                    };
                    std::vector<std::array<ClipVert, 3>> tris{
                        {kv(ya, zb), kv(ya, za), kv(yb, za)},
                        {kv(ya, zb), kv(yb, za), kv(yb, zb)},
                    };
                    clip_tris_inside_sdf(tris, [](const V3& pt) {
                        return sdf_kouki_bar(pt.y, std::abs(pt.z));
                    });
                    for (const auto& t : tris) {
                        if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                            mb.vertex(t[0].p, t[0].n, smoked, mat::LampGlass);
                            mb.vertex(t[1].p, t[1].n, smoked, mat::LampGlass);
                            mb.vertex(t[2].p, t[2].n, smoked, mat::LampGlass);
                        }
                    }
                }
            }
        }
    }
    apply_overhangs(mb.verts);
    apply_body_fit(mb.verts);
    return mb.verts;
}

std::vector<Vertex> build_headlight_pod(bool right_side) {
    MeshBuilder mb;
    const float sz = right_side ? 1.0f : -1.0f;
    const float af = 1.2125f, ar = -1.2125f;
    const V3 hinge{kHeadlightHingeX, kHeadlightHingeY, sz * kHeadlightHingeZ};

    const Color paint{1.0f, 1.0f, 1.0f};
    const Color shroud{0.012f, 0.013f, 0.016f};
    const Color chrome{0.92f, 0.94f, 0.97f};
    const Color lens{1.0f, 0.96f, 0.88f};

    // ---- 1. Flush compound-curved rounded-teardrop painted lid (exact 0.4 mm fender match!) -
    constexpr int kNx = 16;
    constexpr int kNz = 14;
    const float kGap = 0.0028f;
    const float x_lo = kHeadlightHingeX + kGap;
    const float x_hi = 1.775f - kGap;
    const float z_lo = 0.392f + kGap;
    const float z_hi = 0.678f - kGap;

    auto lid_local_pt = [&](float x, float az, float dy) -> V3 {
        const float y = eval_hood_surface_y(x, az, af, ar) + dy;
        return V3{x, y, sz * az} - hinge;
    };
    auto lid_nrm = [&](float x, float az) -> V3 {
        const float e = 0.007f;
        const float dydx =
            (eval_hood_surface_y(x + e, az, af, ar) - eval_hood_surface_y(x - e, az, af, ar)) /
            (2.0f * e);
        const float dydz =
            (eval_hood_surface_y(x, az + e, af, ar) - eval_hood_surface_y(x, az - e, af, ar)) /
            (2.0f * e);
        return normalize({-dydx, 1.0f, -dydz * sz});
    };

    // Emit top painted lid surface analytically clipped to the rounded-teardrop SDF!
    for (int ix = 0; ix < kNx; ++ix) {
        for (int iz = 0; iz < kNz; ++iz) {
            const float xa = mixf(x_lo, x_hi, static_cast<float>(ix) / static_cast<float>(kNx));
            const float xb = mixf(x_lo, x_hi, static_cast<float>(ix + 1) / static_cast<float>(kNx));
            const float za = mixf(z_lo, z_hi, static_cast<float>(iz) / static_cast<float>(kNz));
            const float zb = mixf(z_lo, z_hi, static_cast<float>(iz + 1) / static_cast<float>(kNz));
            const ClipVert va{lid_local_pt(xa, za, 0.0004f), lid_nrm(xa, za)};
            const ClipVert vb{lid_local_pt(xb, za, 0.0004f), lid_nrm(xb, za)};
            const ClipVert vc{lid_local_pt(xb, zb, 0.0004f), lid_nrm(xb, zb)};
            const ClipVert vd{lid_local_pt(xa, zb, 0.0004f), lid_nrm(xa, zb)};
            std::vector<std::array<ClipVert, 3>> tris{{va, vb, vc}, {va, vc, vd}};
            // Keep strictly inside the rounded-teardrop lid (flip sign -> -sdf_popup_lid >= 0).
            clip_tris_outside_sdf(tris, [&](const V3& lp) {
                const V3 cp = lp + hinge;
                return -sdf_popup_lid(cp.x, std::abs(cp.z), kGap);
            });
            for (const auto& t : tris) {
                if (length(cross(t[1].p - t[0].p, t[2].p - t[0].p)) > 1e-10f) {
                    mb.vertex(t[0].p, t[0].n, paint, mat::Paint);
                    mb.vertex(t[1].p, t[1].n, paint, mat::Paint);
                    mb.vertex(t[2].p, t[2].n, paint, mat::Paint);
                }
            }
        }
    }

    // Smooth rolled painted perimeter lip around the rounded-teardrop lid edge (9 mm thickness).
    constexpr int kPerim = 40;
    std::vector<std::pair<float, float>> lid_rim;
    lid_rim.reserve(kPerim);
    for (int k = 0; k < kPerim; ++k) {
        const float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(kPerim);
        const float ca = std::cos(a), sa = std::sin(a);
        const float cx = 0.5f * (x_lo + x_hi);
        const float cz = 0.5f * (z_lo + z_hi);
        float lo = 0.0f, hi = 0.24f;
        for (int it = 0; it < 16; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (sdf_popup_lid(cx + ca * mid, cz + sa * mid, kGap) < 0.0f) lo = mid;
            else hi = mid;
        }
        const float r = 0.5f * (lo + hi);
        lid_rim.emplace_back(cx + ca * r, cz + sa * r);
    }
    for (int k = 0; k < kPerim; ++k) {
        const int kn = (k + 1) % kPerim;
        const auto [x0, z0] = lid_rim[static_cast<std::size_t>(k)];
        const auto [x1, z1] = lid_rim[static_cast<std::size_t>(kn)];
        const V3 t0 = lid_local_pt(x0, z0, 0.0004f);
        const V3 t1 = lid_local_pt(x1, z1, 0.0004f);
        const V3 b0 = lid_local_pt(x0, z0, -0.009f);
        const V3 b1 = lid_local_pt(x1, z1, -0.009f);
        if (length(cross(t1 - t0, b1 - t0)) > 1e-10f) mb.tri_auto(t0, t1, b1, paint, mat::Paint);
        if (length(cross(b1 - t0, b0 - t0)) > 1e-10f) mb.tri_auto(t0, b1, b0, paint, mat::Paint);
    }

    // ---- 2. Contoured thick matte-black FD3S pop-up bezel shroud + upper/side seal skirt +
    //         tall 166x92 mm fluted glass headlamp (matches Mazda Museum spirit_r_11.jpg!) ----
    // Lowered 18 mm so every outer corner sits strictly beneath the sloping closed fender lid!
    const float cos_o = std::cos(kHeadlightOpenRad);
    const float sin_o = std::sin(kHeadlightOpenRad);
    const V3 face_c{0.258f, -0.180f, 0.0f};
    const V3 face_n = normalize({cos_o, -sin_o, 0.0f});  // dead horizontal +X when opened 0.60 rad
    const V3 face_u{0.0f, 0.0f, 1.0f};
    const V3 face_v = normalize(cross(face_u, face_n));  // points vertically up when open

    auto rrect = [&](float hw_z, float hh_v, float cr, int idx, int total) -> std::pair<float, float> {
        const float a = 2.0f * kPiF * static_cast<float>(idx) / static_cast<float>(total);
        const float ca = std::cos(a), sa = std::sin(a);
        const float cz = (hw_z - cr) * std::clamp(ca * 2.4f, -1.0f, 1.0f);
        const float cv = (hh_v - cr) * std::clamp(sa * 2.4f, -1.0f, 1.0f);
        return {cz + ca * cr, cv + sa * cr};
    };

    // Thick sculpted matte-black rounded bezel shroud (outer 208x112 mm -> inner 166x92 mm).
    constexpr int kBezSegs = 32;
    const std::array<std::array<float, 4>, 4> bez_rings{{
        {0.104f, 0.056f, 0.022f, -0.028f},
        {0.102f, 0.054f, 0.021f, 0.005f},
        {0.090f, 0.048f, 0.017f, 0.009f},
        {0.083f, 0.045f, 0.015f, -0.009f},
    }};
    auto bez_pt = [&](int k, std::size_t r) -> V3 {
        const auto [u, v] = rrect(bez_rings[r][0], bez_rings[r][1], bez_rings[r][2], k, kBezSegs);
        return face_c + face_u * u + face_v * v + face_n * bez_rings[r][3];
    };
    for (std::size_t r = 0; r + 1 < bez_rings.size(); ++r) {
        for (int k = 0; k < kBezSegs; ++k) {
            const int kn = (k + 1) % kBezSegs;
            const V3 a = bez_pt(k, r), b = bez_pt(kn, r);
            const V3 c = bez_pt(kn, r + 1), d = bez_pt(k, r + 1);
            if (length(cross(b - a, c - a)) > 1e-10f) mb.tri_auto(a, b, c, shroud, mat::Trim);
            if (length(cross(c - a, d - a)) > 1e-10f) mb.tri_auto(a, c, d, shroud, mat::Trim);
        }
    }

    // Smooth matte-black wedge housing sealing shroud cleanly back to hinge + lid underside skirt
    // so side profiles (04_car_side, 07_wheel_arch_closeup) show ONE solid contoured pod!
    const V3 rear_l{0.015f, -0.018f, -0.104f};
    const V3 rear_r{0.015f, -0.018f, 0.104f};
    for (int k = 0; k < kBezSegs; ++k) {
        const int kn = (k + 1) % kBezSegs;
        const V3 p0 = bez_pt(k, 0), p1 = bez_pt(kn, 0);
        const V3 anchor0 = (p0.z >= 0.0f) ? rear_r : rear_l;
        const V3 anchor1 = (p1.z >= 0.0f) ? rear_r : rear_l;
        if (length(cross(p1 - p0, anchor1 - p0)) > 1e-10f) {
            mb.tri_auto(p0, p1, anchor1, shroud, mat::Trim);
        }
        if (anchor0.z != anchor1.z && length(cross(anchor1 - p0, anchor0 - p0)) > 1e-10f) {
            mb.tri_auto(p0, anchor1, anchor0, shroud, mat::Trim);
        }
    }
    for (int k = 0; k < kPerim; ++k) {
        const int kn = (k + 1) % kPerim;
        const auto [x0, z0] = lid_rim[static_cast<std::size_t>(k)];
        const auto [x1, z1] = lid_rim[static_cast<std::size_t>(kn)];
        const float tx0 = std::clamp((x0 - x_lo) / (x_hi - x_lo), 0.0f, 1.0f);
        const float tx1 = std::clamp((x1 - x_lo) / (x_hi - x_lo), 0.0f, 1.0f);
        const V3 t0 = lid_local_pt(x0, z0, -0.008f);
        const V3 t1 = lid_local_pt(x1, z1, -0.008f);
        const float drop0 = mixf(0.014f, 0.044f, tx0);
        const float drop1 = mixf(0.014f, 0.044f, tx1);
        const V3 s0 = {t0.x - 0.008f * tx0, t0.y - drop0, t0.z * 0.90f};
        const V3 s1 = {t1.x - 0.008f * tx1, t1.y - drop1, t1.z * 0.90f};
        if (length(cross(t1 - t0, s1 - t0)) > 1e-10f) mb.tri_auto(t0, t1, s1, shroud, mat::Trim);
        if (length(cross(s1 - t0, s0 - t0)) > 1e-10f) mb.tri_auto(t0, s1, s0, shroud, mat::Trim);
    }

    // Two subtle dark-steel bezel alignment screw buttons on each side cheek (spirit_r_11.jpg).
    for (const float cs : {-1.0f, 1.0f}) {
        for (const float fv : {-0.018f, 0.018f}) {
            const V3 sc = face_c + face_u * (cs * 0.103f) + face_v * fv - face_n * 0.008f;
            mb.disc(sc, {0.0f, 0.0f, cs}, face_v, 0.0048f, 10, {0.20f, 0.21f, 0.23f}, mat::Metal);
        }
    }

    // Recessed chrome reflector rim + gently bowed rounded-rectangle fluted glass headlamp lens!
    for (int k = 0; k < kBezSegs; ++k) {
        const int kn = (k + 1) % kBezSegs;
        const auto [u0, v0] = rrect(0.083f, 0.045f, 0.015f, k, kBezSegs);
        const auto [u1, v1] = rrect(0.083f, 0.045f, 0.015f, kn, kBezSegs);
        const auto [i0, j0] = rrect(0.079f, 0.042f, 0.013f, k, kBezSegs);
        const auto [i1, j1] = rrect(0.079f, 0.042f, 0.013f, kn, kBezSegs);
        const V3 o0 = face_c + face_u * u0 + face_v * v0 - face_n * 0.009f;
        const V3 o1 = face_c + face_u * u1 + face_v * v1 - face_n * 0.009f;
        const V3 m0 = face_c + face_u * i0 + face_v * j0 - face_n * 0.004f;
        const V3 m1 = face_c + face_u * i1 + face_v * j1 - face_n * 0.004f;
        mb.quad(o0, o1, m1, m0, chrome, mat::Chrome);

        // Gently domed multi-ring fluted glass headlamp lens (bowed 9 mm at center).
        const V3 l_center = face_c + face_n * 0.005f;
        const V3 l_mid0 = lerp(m0, l_center, 0.52f) + face_n * 0.005f;
        const V3 l_mid1 = lerp(m1, l_center, 0.52f) + face_n * 0.005f;
        mb.vertex(m0, normalize(face_n + (m0 - face_c) * 1.5f), lens, mat::HeadLamp);
        mb.vertex(m1, normalize(face_n + (m1 - face_c) * 1.5f), lens, mat::HeadLamp);
        mb.vertex(l_mid1, normalize(face_n + (l_mid1 - face_c) * 0.85f), lens, mat::HeadLamp);
        mb.vertex(m0, normalize(face_n + (m0 - face_c) * 1.5f), lens, mat::HeadLamp);
        mb.vertex(l_mid1, normalize(face_n + (l_mid1 - face_c) * 0.85f), lens, mat::HeadLamp);
        mb.vertex(l_mid0, normalize(face_n + (l_mid0 - face_c) * 0.85f), lens, mat::HeadLamp);

        mb.vertex(l_mid0, normalize(face_n + (l_mid0 - face_c) * 0.85f), lens, mat::HeadLamp);
        mb.vertex(l_mid1, normalize(face_n + (l_mid1 - face_c) * 0.85f), lens, mat::HeadLamp);
        mb.vertex(l_center, face_n, lens, mat::HeadLamp);
    }

    apply_overhangs(mb.verts, kHeadlightHingeX);
    // Fitted in the closed pose, which is a pure translation to the hinge.
    apply_body_fit(mb.verts, {kHeadlightHingeX, kHeadlightHingeY,
                              right_side ? kHeadlightHingeZ : -kHeadlightHingeZ});
    return mb.verts;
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
    const bool is_rear = width > 0.245f;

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
    const float hw = front ? 0.1175f : 0.1275f;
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
    // Centred on the body, which sits behind the CG (see kOverhangFront).
    const float cx = 0.5f * (kOverhangFront - kOverhangRear);
    mb.vertex({cx - hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({cx - hl, y, hw}, {0, 1, 0}, {-1, 1, 0}, mat::Shadow);
    mb.vertex({cx + hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({cx - hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({cx + hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({cx + hl, y, -hw}, {0, 1, 0}, {1, -1, 0}, mat::Shadow);
    return mb.verts;
}

}  // namespace gfx
