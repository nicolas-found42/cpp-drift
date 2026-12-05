// car_mesh.cpp — procedural Class-A Mazda RX-7 FD3S (Series 8 / Spirit R) geometry:
// compound-curved lower shell with superelliptical nose/tail wrap, analytically clipped circular
// wheel arches with rolled painted lips, stamped front fender D-scoops, greenhouse, lamps, and
// 17" Spirit R BBS 8-Y-spoke wheels with 314 mm cross-drilled rotors and 4-piston calipers.
#include "meshgen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "font5x7.hpp"

namespace gfx {

namespace {

constexpr float kPiF = 3.14159265358979f;

float smooth01(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float mixf(float a, float b, float t) { return a + (b - a) * t; }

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

constexpr int kRearSegs = 28;
constexpr int kMidSegs = 128;
constexpr int kFrontSegs = 40;
constexpr int kStations = kRearSegs + kMidSegs + kFrontSegs;  // 196 longitudinal intervals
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
    static const std::array<float, 6> rx{-1.66f, -1.45f, -0.95f, -0.35f, 0.28f, 0.42f};
    static const std::array<float, 6> rgw{0.64f, 0.66f, 0.65f, 0.66f, 0.68f, 0.69f};
    return std::min(curve(rx, rgw, x), hw * 0.84f);
}

float roof_bubble_y(float base_y, float u, float bubble_strength) {
    const float crown = 0.048f * std::sin(u * kPiF * 0.62f);
    const float valley = -0.016f * smooth01(0.55f, 1.0f, u) * bubble_strength;
    return base_y + crown + valley;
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

        // Stamped body-colored FD3S front fender extraction D-scoop behind front wheel arch
        // (matching Mazda Museum Spirit R: smooth recessed D-pocket, zero black stickers).
        if (x > 0.50f && x < 0.80f && y > 0.17f && y < 0.52f) {
            const float yn = (y - 0.345f) / 0.140f;
            const float y_env = 1.0f - smooth01(0.58f, 1.02f, std::abs(yn));
            const float x_front_lip = 0.770f - 0.024f * yn * yn + 0.012f * yn;
            const float x_back_fade = 0.530f + 0.022f * yn * yn;
            const float front_roll = 1.0f - smooth01(x_front_lip - 0.018f, x_front_lip + 0.008f, x);
            const float rear_sweep = smooth01(x_back_fade, x_front_lip - 0.026f, x);
            const float scoop = y_env * front_roll * std::pow(rear_sweep, 1.05f);
            z -= 0.056f * scoop;
        }
    } else {
        const float u = static_cast<float>(j - kSideProf) / static_cast<float>(kTopProf);
        const float z_shoulder = std::min(hw * 0.828f, 0.880f);

        // Cockpit tub opening between rear hatch base (-1.60) and windshield cowl (+0.34).
        const float open = smooth01(-1.60f, -1.48f, x0) * (1.0f - smooth01(0.24f, 0.35f, x0));

        // Taut, continuously smooth FD3S hood: subtle higher front fender arches rolling gently
        // into a clean smooth arched central hood crown (no concave waviness near the nose).
        const float hood_mask = smooth01(0.32f, 0.76f, x0) * (1.0f - smooth01(1.68f, 1.98f, x0));
        const float fender_crest = 0.018f * std::sin(std::min(u * 2.1f, 1.0f) * kPiF) * hood_mask;
        const float valley = -0.008f * std::exp(-std::pow((u - 0.42f) / 0.24f, 2.0f)) * hood_mask;
        const float center_dome = 0.010f * smooth01(0.50f, 1.0f, u) * hood_mask;
        const float base_crown = 0.024f * std::sin(u * 0.5f * kPiF) * (1.0f - 0.25f * sp.front_w);
        const float y_closed = yh + base_crown + fender_crest + valley + center_dome;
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
        const float hood_mask = smooth01(0.32f, 0.76f, x0) * (1.0f - smooth01(1.68f, 1.98f, x0));
        const float fender_crest = 0.018f * std::sin(std::min(u * 2.1f, 1.0f) * kPiF) * hood_mask;
        const float valley = -0.008f * std::exp(-std::pow((u - 0.42f) / 0.24f, 2.0f)) * hood_mask;
        const float center_dome = 0.010f * smooth01(0.50f, 1.0f, u) * hood_mask;
        const float base_crown = 0.024f * std::sin(u * 0.5f * kPiF) * (1.0f - 0.25f * front_w);
        return yh + base_crown + fender_crest + valley + center_dome;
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

}  // namespace

std::vector<Vertex> build_car_body(const drift::VehicleParams& p) {
    MeshBuilder mb;
    const float af = static_cast<float>(p.cg_to_front);
    const float ar = static_cast<float>(-p.cg_to_rear());
    const Color paint{1.0f, 1.0f, 1.0f};  // modulated by FrameUniforms::paint_color in scene_fs
    const Color trim{0.025f, 0.026f, 0.030f};
    const Color interior{0.030f, 0.032f, 0.038f};
    const Color seat_red{0.26f, 0.022f, 0.020f};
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
            const bool in_cockpit = xm > -1.55f && xm < 0.30f;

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
                if (in_cockpit && j >= kSideProf + 2) {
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
                const bool on_popup_zone = j >= kSideProf - 4 && xm > 1.38f && xm < 1.92f;
                if (near_f) {
                    emit_clipped_outside_arch(mb, va, vb, vc, af, kArchY, kArchRadiusFront, col, m);
                    emit_clipped_outside_arch(mb, va, vc, vd, af, kArchY, kArchRadiusFront, col, m);
                } else if (near_r) {
                    emit_clipped_outside_arch(mb, va, vb, vc, ar, kArchY, kArchRadiusRear, col, m);
                    emit_clipped_outside_arch(mb, va, vc, vd, ar, kArchY, kArchRadiusRear, col, m);
                } else if (on_front_bumper || on_popup_zone) {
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
        // Plus authentic JDM oval amber fender repeater & triangular Spirit R shield badge.
        {
            const float z_fend = sample_fender_outer_z(0.75f, 0.35f, af, ar);
            // Dark vertical air-exit duct mouth nestled inside the forward wall of the D-scoop.
            mb.quad({0.742f, 0.228f, sz * (z_fend - 0.052f)},
                    {0.774f, 0.228f, sz * (z_fend - 0.008f)},
                    {0.778f, 0.462f, sz * (z_fend - 0.008f)},
                    {0.746f, 0.462f, sz * (z_fend - 0.052f)}, trim, mat::Trim);

            // Oval amber JDM front fender side repeater lamp (x = 0.66, y = 0.575).
            const float z_rep = sample_fender_outer_z(0.66f, 0.575f, af, ar);
            add_ellipsoid(mb, {0.66f, 0.575f, sz * (z_rep + 0.002f)}, {0.036f, 0.015f, 0.010f}, 8,
                          14, {0.95f, 0.42f, 0.015f}, mat::GlossTrim);
            // Authentic dark rotor-triangle Spirit R shield badge with thin chrome border.
            const float z_bdg = sample_fender_outer_z(0.555f, 0.575f, af, ar) + 0.004f;
            const V3 bn = normalize(V3{0.0f, 0.08f, sz});
            mb.tri({0.580f, 0.592f, sz * z_bdg}, {0.530f, 0.592f, sz * z_bdg},
                   {0.555f, 0.548f, sz * z_bdg}, bn, chrome, mat::Chrome);
            mb.tri({0.576f, 0.589f, sz * (z_bdg + 0.0012f)},
                   {0.534f, 0.589f, sz * (z_bdg + 0.0012f)},
                   {0.555f, 0.553f, sz * (z_bdg + 0.0012f)}, bn, dark_acrylic, mat::GlossTrim);

            // Sleek flush integrated rocker trim strip tucked under the curved lower door undercut.
            mb.box({0.0f, 0.146f, sz * 0.725f}, {0.79f, 0.014f, 0.022f}, trim, mat::Trim);
        }
    }

    // ---- 5. Double-bubble ("Aero-Wave") roof skin + A/C pillars + greenhouse frame ----------
    {
        constexpr int kRoofX = 16;
        constexpr int kRoofU = 8;
        const float x_back = -0.96f;
        const float x_front = -0.28f;
        auto roof_pt = [&](int ix, int iu, float sz) -> V3 {
            const float tx = static_cast<float>(ix) / static_cast<float>(kRoofX);
            const float x = mixf(x_back, x_front, tx);
            const float arch_x = 0.024f * std::sin(tx * kPiF);
            const float rw = mixf(0.50f, 0.49f, tx) + 0.012f * std::sin(tx * kPiF);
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
            mb.quad({x_back, 1.155f, 0.0f}, {x_front, 1.155f, 0.0f},
                    {x_front, 1.155f, sz * 0.48f}, {x_back, 1.155f, sz * 0.49f}, interior,
                    mat::Trim);

            add_tapered_bar(mb, {0.34f, body_yh(0.34f) - 0.01f, sz * 0.670f},
                            {x_front, 1.175f, sz * 0.49f}, {0, 0, 1}, 0.028f, 0.024f, {1, 0, 0},
                            0.036f, 0.030f, paint, mat::Paint);
            add_tapered_bar(mb, {-1.58f, body_yh(-1.58f) - 0.01f, sz * 0.640f},
                            {x_back, 1.172f, sz * 0.495f}, {0, 0, 1}, 0.048f, 0.030f, {1, 0, 0},
                            0.052f, 0.038f, paint, mat::Paint);
            mb.box({-0.52f, 0.845f, sz * 0.670f}, {0.82f, 0.012f, 0.018f}, trim, mat::Trim);
        }
        mb.box({x_front + 0.01f, 1.172f, 0.0f}, {0.024f, 0.018f, 0.49f}, trim, mat::Trim);
        mb.box({x_back - 0.01f, 1.170f, 0.0f}, {0.024f, 0.018f, 0.49f}, trim, mat::Trim);
        mb.box({0.33f, body_yh(0.33f) + 0.008f, 0.0f}, {0.03f, 0.014f, 0.665f}, trim, mat::Trim);
        mb.box({-1.58f, body_yh(-1.58f) + 0.008f, 0.0f}, {0.03f, 0.014f, 0.635f}, trim, mat::Trim);
    }

    // ---- 6. Dark RHD (+Z driver side) cabin interior ---------------------------------------
    {
        mb.box({0.14f, 0.75f, 0.0f}, {0.22f, 0.12f, 0.62f}, interior, mat::Trim);
        mb.box({0.08f, 0.85f, 0.30f}, {0.14f, 0.06f, 0.20f}, interior, mat::Trim);
        mb.box({-0.35f, 0.61f, 0.0f}, {0.42f, 0.09f, 0.11f}, interior, mat::Trim);
        add_tube_segment(mb, {-0.14f, 0.67f, 0.02f}, {-0.18f, 0.79f, 0.02f}, 0.012f, 0.018f, 8,
                         trim, mat::Trim);
        const V3 sw_c{-0.06f, 0.850f, 0.30f};
        const V3 sw_n = normalize(V3{-0.92f, 0.38f, 0.0f});
        const V3 sw_u{0.0f, 0.0f, 1.0f};
        mb.annulus(sw_c, sw_n, sw_u, 0.155f, 0.185f, 18, trim, mat::Trim);
        mb.disc(sw_c, sw_n, sw_u, 0.048f, 12, interior, mat::Trim);
        add_tube_segment(mb, {0.05f, 0.80f, 0.30f}, sw_c, 0.022f, 0.022f, 8, trim, mat::Trim);
        for (const float zs : {-0.30f, 0.30f}) {
            mb.box({-0.46f, 0.58f, zs}, {0.22f, 0.06f, 0.21f}, seat_red, mat::Trim);
            const M4 recline = translate({-0.66f, 0.83f, zs}) * rotate_z(0.24f);
            mb.box({0.0f, 0.0f, 0.0f}, {0.055f, 0.23f, 0.20f}, seat_red, mat::Trim, recline);
            mb.box({0.02f, 0.0f, 0.18f}, {0.075f, 0.19f, 0.035f}, interior, mat::Trim, recline);
            mb.box({0.02f, 0.0f, -0.18f}, {0.075f, 0.19f, 0.035f}, interior, mat::Trim, recline);
            mb.box({-0.01f, 0.27f, 0.0f}, {0.045f, 0.075f, 0.11f}, seat_red, mat::Trim, recline);
        }
        mb.box({-1.22f, 0.69f, 0.0f}, {0.32f, 0.05f, 0.58f}, interior, mat::Trim);
        add_tube_segment(mb, {-1.18f, 0.79f, -0.52f}, {-1.18f, 0.79f, 0.52f}, 0.018f, 0.018f, 10,
                         alloy, mat::Metal);
        mb.box({-0.14f, 1.08f, 0.0f}, {0.02f, 0.028f, 0.095f}, trim, mat::Trim);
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
    }

    // ---- 8. Sculpted aerodynamic teardrop door mirrors (anchored cleanly on beltline) -------
    for (const float zs : {1.0f, -1.0f}) {
        const float x_m = 0.24f;
        const float y_belt = body_yh(x_m);
        const float z_belt = sample_fender_outer_z(x_m, y_belt, af, ar);
        add_tapered_bar(mb, {x_m + 0.02f, y_belt - 0.018f, zs * (z_belt - 0.035f)},
                        {x_m - 0.005f, y_belt + 0.048f, zs * 0.855f}, {1, 0, 0}, 0.036f, 0.026f,
                        {0, 1, 0}, 0.018f, 0.016f, paint, mat::Paint);
        add_ellipsoid(mb, {x_m - 0.020f, y_belt + 0.062f, zs * 0.895f}, {0.068f, 0.046f, 0.084f},
                      12, 18, paint, mat::Paint);
        mb.disc({x_m - 0.086f, y_belt + 0.060f, zs * 0.895f}, {-1, 0, 0}, {0, 1, 0}, 0.036f, 16,
                {0.38f, 0.44f, 0.50f}, mat::GlossTrim);
    }

    // ---- 9. Curved Kouki rear fascia, recessed plate pocket, pill lamps & right-side exhaust
    {
        auto curved_rear_strip = [&](float z_a, float z_b, float y_lo, float y_hi, float proud,
                                     int steps, Color col, float m) {
            auto sample = [&](float z, float y) -> V3 {
                const float az = std::abs(z);
                const float x0s = eval_rear_surface_x(y, az, af, ar);
                const float dz_e = 0.005f;
                const float xa = eval_rear_surface_x(y, std::max(0.0f, az - dz_e), af, ar);
                const float xb = eval_rear_surface_x(y, az + dz_e, af, ar);
                const float dxdz = (xb - xa) / (2.0f * dz_e);
                const float sign_z = (z < 0.0f) ? -1.0f : 1.0f;
                const V3 n = normalize({-1.0f, 0.0f, dxdz * sign_z});
                return {x0s + n.x * proud, y, z + n.z * proud};
            };
            for (int k = 0; k < steps; ++k) {
                const float za = mixf(z_a, z_b, static_cast<float>(k) / static_cast<float>(steps));
                const float zb =
                    mixf(z_a, z_b, static_cast<float>(k + 1) / static_cast<float>(steps));
                mb.quad(sample(zb, y_lo), sample(za, y_lo), sample(za, y_hi), sample(zb, y_hi), col,
                        m);
            }
        };

        // Full-width curved smoked Kouki "sunglasses" taillight bar: wide outer pods + slim center.
        curved_rear_strip(-0.22f, 0.22f, 0.775f, 0.838f, 0.007f, 10, dark_acrylic, mat::GlossTrim);
        for (const float zs : {1.0f, -1.0f}) {
            curved_rear_strip(zs * 0.21f, zs * 0.70f, 0.700f, 0.836f, 0.007f, 12, dark_acrylic,
                              mat::GlossTrim);
            // Outer amber 76 mm turn signal + middle & inner 80 mm crimson Kouki rings.
            auto tail_disc = [&](float lz, float r, Color col, float m) {
                const float lx = eval_rear_surface_x(0.768f, lz, af, ar) - 0.020f;
                const float dz_e = 0.005f;
                const float dxdz = (eval_rear_surface_x(0.768f, lz + dz_e, af, ar) -
                                    eval_rear_surface_x(0.768f, std::max(0.0f, lz - dz_e), af, ar)) /
                                   (2.0f * dz_e);
                const float dxdy = (eval_rear_surface_x(0.790f, lz, af, ar) -
                                    eval_rear_surface_x(0.746f, lz, af, ar)) /
                                   0.044f;
                const V3 n = normalize({-1.0f, dxdy, dxdz * zs});
                const V3 u_up = normalize(V3{dxdy, 1.0f, 0.0f} - n * dot(V3{dxdy, 1.0f, 0.0f}, n));
                mb.annulus({lx + 0.002f, 0.768f, zs * lz}, n, u_up, r, r + 0.007f, 20, trim,
                           mat::Trim);
                mb.disc({lx, 0.768f, zs * lz}, n, u_up, r, 20, col, m);
            };
            tail_disc(0.585f, 0.036f, {0.48f, 0.19f, 0.012f}, mat::GlossTrim);
            tail_disc(0.440f, 0.041f, {1.0f, 0.055f, 0.035f}, mat::Taillight);
            tail_disc(0.295f, 0.041f, {1.0f, 0.055f, 0.035f}, mat::Taillight);

            // Sleek horizontal pill-shaped lower bumper lamps (inner white reverse + outer red reflector).
            curved_rear_strip(zs * 0.34f, zs * 0.44f, 0.340f, 0.382f, 0.008f, 4,
                              {0.92f, 0.94f, 0.96f}, mat::ReverseLamp);
            curved_rear_strip(zs * 0.44f, zs * 0.56f, 0.340f, 0.382f, 0.008f, 4,
                              {0.58f, 0.025f, 0.018f}, mat::GlossTrim);
        }
        // Center CHMSL bar inside upper smoked bridge.
        curved_rear_strip(-0.135f, 0.135f, 0.806f, 0.826f, 0.011f, 6, {1.0f, 0.04f, 0.02f},
                          mat::Chmsl);

        // Rear Mazda chrome emblem centered cleanly on the arched painted fascia below CHMSL.
        const float x_rbdg = eval_rear_surface_x(0.715f, 0.0f, af, ar) - 0.007f;
        mb.annulus({x_rbdg, 0.715f, 0.0f}, {-1, 0, 0}, {0, 1, 0}, 0.019f, 0.026f, 18, chrome,
                   mat::Chrome);

        // Recessed JDM 330 x 165 mm rear license plate pocket, plate, bolts & seal (封印).
        const float x_pl = eval_rear_surface_x(0.475f, 0.0f, af, ar);
        mb.box({x_pl - 0.005f, 0.478f, 0.0f}, {0.008f, 0.092f, 0.186f}, trim, mat::Trim);
        mb.quad({x_pl - 0.014f, 0.396f, 0.165f}, {x_pl - 0.014f, 0.396f, -0.165f},
                {x_pl - 0.014f, 0.561f, -0.165f}, {x_pl - 0.014f, 0.561f, 0.165f},
                {0.84f, 0.85f, 0.81f}, mat::Matte);
        const float plate_px = 0.0095f;
        const float plate_w = static_cast<float>(font::text_width("FD3S")) * plate_px;
        mb.text("FD3S", {x_pl - 0.018f, 0.428f, -0.5f * plate_w}, {0, 0, 1}, {0, 1, 0}, plate_px,
                {0.03f, 0.22f, 0.08f}, mat::Matte);
        mb.disc({x_pl - 0.018f, 0.538f, -0.105f}, {-1, 0, 0}, {0, 1, 0}, 0.010f, 10, chrome,
                mat::Chrome);
        mb.disc({x_pl - 0.018f, 0.538f, 0.105f}, {-1, 0, 0}, {0, 1, 0}, 0.006f, 8, chrome,
                mat::Chrome);

        // Authentic FD3S right-side (+Z) stainless muffler & staggered twin 76 mm rolled tips,
        // tucked cleanly under the curved rear bumper apron (~30 mm proud of lower valance).
        mb.tube({-1.85f, 0.238f, 0.48f}, {1, 0, 0}, {0, 1, 0}, 0.068f, 0.11f, 16,
                {0.66f, 0.68f, 0.72f}, mat::Metal);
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

    // ---- 10. Series 8 rear wing (to be upgraded to sculpted integrated pylons in Iter 5) ----
    {
        for (const float zs : {1.0f, -1.0f}) {
            add_tapered_bar(mb, {-1.88f, 0.87f, zs * 0.56f}, {-1.95f, 1.055f, zs * 0.56f},
                            {1, 0, 0}, 0.095f, 0.075f, {0, 0, 1}, 0.024f, 0.018f, paint,
                            mat::Paint);
            add_tapered_bar(mb, {-1.95f, 0.995f, zs * 0.695f}, {-1.96f, 1.105f, zs * 0.695f},
                            {1, 0, 0}, 0.125f, 0.110f, {0, 0, 1}, 0.014f, 0.012f, paint,
                            mat::Paint);
        }
        const std::array<std::array<float, 2>, 5> foil_top{{
            {-1.83f, 1.052f}, {-1.88f, 1.076f}, {-1.95f, 1.078f}, {-2.02f, 1.072f}, {-2.08f, 1.078f}}};
        const std::array<std::array<float, 2>, 5> foil_bot{{
            {-1.83f, 1.044f}, {-1.88f, 1.048f}, {-1.95f, 1.052f}, {-2.02f, 1.056f}, {-2.08f, 1.068f}}};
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
    const Color glass{1.0f, 1.0f, 1.0f};

    // Curved front windshield.
    {
        constexpr int kU = 12;
        constexpr int kV = 8;
        auto ws_pt = [&](int iu, int iv) -> V3 {
            const float u = -1.0f + 2.0f * static_cast<float>(iu) / static_cast<float>(kU);
            const float v = static_cast<float>(iv) / static_cast<float>(kV);
            const float z_half = mixf(0.668f, 0.490f, v);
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

    // Sweeping FD3S bubble fastback rear hatch glass.
    {
        constexpr int kU = 12;
        constexpr int kV = 10;
        auto rh_pt = [&](int iu, int iv) -> V3 {
            const float u = -1.0f + 2.0f * static_cast<float>(iu) / static_cast<float>(kU);
            const float v = static_cast<float>(iv) / static_cast<float>(kV);
            const float z_half = mixf(0.620f, 0.486f, v);
            const float x = mixf(-1.580f, -0.955f, v) - 0.045f * (1.0f - u * u) * (1.0f - 0.4f * v);
            const float y_base = mixf(body_yh(-1.58f) + 0.005f, 1.168f, v);
            const float arch =
                0.034f * std::sin(v * kPiF) + 0.024f * (1.0f - u * u) * (0.4f + 0.6f * v);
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

    // One-piece curved side windows.
    for (const float sz : {1.0f, -1.0f}) {
        constexpr int kX = 14;
        constexpr int kV = 6;
        auto sw_pt = [&](int ix, int iv) -> V3 {
            const float tx = static_cast<float>(ix) / static_cast<float>(kX);
            const float v = static_cast<float>(iv) / static_cast<float>(kV);
            const float x_bot = mixf(-1.54f, 0.30f, tx);
            const float x_top = mixf(-0.96f, -0.29f, tx);
            const float x = mixf(x_bot, x_top, v);
            const float y_bot = body_yh(x_bot) + 0.005f;
            const float y_top = 1.168f + 0.022f * std::sin(tx * kPiF);
            const float y = mixf(y_bot, y_top, v);
            const float z_bot = mixf(0.635f, 0.660f, tx);
            const float z_top = 0.488f + 0.010f * std::sin(tx * kPiF);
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
    }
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
    mb.vertex({-hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({-hl, y, hw}, {0, 1, 0}, {-1, 1, 0}, mat::Shadow);
    mb.vertex({hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({-hl, y, -hw}, {0, 1, 0}, {-1, -1, 0}, mat::Shadow);
    mb.vertex({hl, y, hw}, {0, 1, 0}, {1, 1, 0}, mat::Shadow);
    mb.vertex({hl, y, -hw}, {0, 1, 0}, {1, -1, 0}, mat::Shadow);
    return mb.verts;
}

}  // namespace gfx
