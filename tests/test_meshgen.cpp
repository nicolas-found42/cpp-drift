// (7) Car and garage geometry invariants: finite vertices, unit normals, zero degenerate
// triangles, the baked wireframe's proportions and lamp, exhaust and pop-up placement, and
// garage MEP clearance.
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"
#include "meshgen.hpp"
#include "testing.hpp"

namespace {

struct Bounds {
    float min_x{std::numeric_limits<float>::infinity()};
    float max_x{-std::numeric_limits<float>::infinity()};
    float min_y{std::numeric_limits<float>::infinity()};
    float max_y{-std::numeric_limits<float>::infinity()};
    float min_z{std::numeric_limits<float>::infinity()};
    float max_z{-std::numeric_limits<float>::infinity()};
};

Bounds check_mesh_validity(const std::vector<gfx::Vertex>& verts, const char* label) {
    CHECK_MSG(!verts.empty(), "%s mesh is empty", label);
    CHECK_MSG(verts.size() % 3 == 0, "%s vertex count %zu not divisible by 3", label,
              verts.size());
    Bounds b{};
    int bad_finite = 0;
    int bad_normal = 0;
    int degenerate = 0;
    for (std::size_t i = 0; i < verts.size(); ++i) {
        const gfx::Vertex& v = verts[i];
        const bool fin = std::isfinite(v.px) && std::isfinite(v.py) && std::isfinite(v.pz) &&
                         std::isfinite(v.nx) && std::isfinite(v.ny) && std::isfinite(v.nz) &&
                         std::isfinite(v.r) && std::isfinite(v.g) && std::isfinite(v.b) &&
                         std::isfinite(v.mat);
        if (!fin) ++bad_finite;
        const float nlen = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
        if (std::abs(nlen - 1.0f) > 1e-2f) ++bad_normal;
        b.min_x = std::min(b.min_x, v.px);
        b.max_x = std::max(b.max_x, v.px);
        b.min_y = std::min(b.min_y, v.py);
        b.max_y = std::max(b.max_y, v.py);
        b.min_z = std::min(b.min_z, v.pz);
        b.max_z = std::max(b.max_z, v.pz);
    }
    for (std::size_t i = 0; i + 2 < verts.size(); i += 3) {
        const gfx::V3 a{verts[i].px, verts[i].py, verts[i].pz};
        const gfx::V3 bb{verts[i + 1].px, verts[i + 1].py, verts[i + 1].pz};
        const gfx::V3 c{verts[i + 2].px, verts[i + 2].py, verts[i + 2].pz};
        const float area2 = gfx::length(gfx::cross(bb - a, c - a));
        if (!(area2 > 1e-10f)) ++degenerate;
    }
    CHECK_MSG(bad_finite == 0, "%s had %d non-finite vertices", label, bad_finite);
    CHECK_MSG(bad_normal == 0, "%s had %d non-unit normals", label, bad_normal);
    CHECK_MSG(degenerate == 0, "%s had %d degenerate triangles", label, degenerate);
    return b;
}

}  // namespace

TEST_CASE(geometry, all_procedural_meshes_are_valid_and_non_degenerate) {
    const drift::Garage g = drift::make_tokyo_garage();
    const drift::VehicleParams vp{};
    const float r = gfx::kVisualWheelRadius;

    const Bounds fb = check_mesh_validity(gfx::build_single_floor(g), "single_floor_b2");
    CHECK(fb.min_x >= static_cast<float>(g.min_x) - 1.5f);
    CHECK(fb.max_x <= static_cast<float>(g.max_x) + 1.5f);
    CHECK(fb.min_y >= -0.01f &&
          fb.max_y <= static_cast<float>(g.ceiling_height + g.slab_thickness) + 0.05f);

    const Bounds tb = check_mesh_validity(gfx::build_garage(g), "connected_tower");
    CHECK(tb.max_y > 35.0f);  // stacks all 7 stories + night skyline dome

    // The baked RX-7 wireframe on the 2425 mm wheelbase: 4.244 m long,
    // 1.894 m over the door mirrors, 1.191 m tall, 0.112 m underbody clearance, the figures
    // tools/glb_scan.py measures on the donor GLB. The fitted Spirit R badge and front plate
    // add 9 mm at the nose, so the built body measures 4.253 m over them.
    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);
    const Bounds cb = check_mesh_validity(body, "car_body");
    CHECK_NEAR(cb.max_x - cb.min_x, 4.253f, 0.003f);
    CHECK_NEAR(cb.max_y, 1.191f, 0.003f);
    CHECK_NEAR(cb.min_y, 0.112f, 0.003f);
    CHECK(cb.max_z <= 0.950f && cb.max_z >= 0.940f && cb.min_z >= -0.950f && cb.min_z <= -0.940f);
    CHECK_NEAR(cb.max_x, gfx::kCarNoseX + 0.009f, 0.002f);
    CHECK_NEAR(cb.min_x, gfx::kCarTailX, 0.001f);
    // The physics collision box (4.285 m x 1.760 m, centred 0.115 m behind the mid-wheelbase)
    // covers the whole body with a little to spare at each end.
    const float box_front = static_cast<float>(vp.box_center_x + vp.half_length);
    const float box_rear = static_cast<float>(vp.box_center_x - vp.half_length);
    CHECK(box_front >= cb.max_x && box_front - cb.max_x < 0.03f);
    CHECK(box_rear <= cb.min_x && cb.min_x - box_rear < 0.03f);

    check_mesh_validity(gfx::build_car_glass(vp), "car_glass");
    check_mesh_validity(gfx::build_headlight_pod(false), "headlight_pod_left");
    check_mesh_validity(gfx::build_headlight_pod(true), "headlight_pod_right");

    const std::vector<gfx::Vertex> wf_mesh = gfx::build_wheel(r, gfx::kFrontTireWidth, true);
    const std::vector<gfx::Vertex> wr_mesh = gfx::build_wheel(r, gfx::kRearTireWidth, true);
    const Bounds wf = check_mesh_validity(wf_mesh, "wheel_front");
    const Bounds wr = check_mesh_validity(wr_mesh, "wheel_rear");
    CHECK_NEAR(wf.max_x, r, 0.005f);
    CHECK_NEAR(wr.max_x, r, 0.005f);
    CHECK(wr.max_z - wr.min_z > wf.max_z - wf.min_z + 0.015f);  // staggered 245 vs 225 mm
    int rotor_verts = 0;
    int chrome_verts = 0;
    for (const gfx::Vertex& v : wf_mesh) {
        const int m = static_cast<int>(v.mat + 0.5f);
        if (m == static_cast<int>(gfx::mat::BrakeRotor)) ++rotor_verts;
        if (m == static_cast<int>(gfx::mat::Chrome)) ++chrome_verts;
    }
    CHECK(rotor_verts > 0);
    CHECK(chrome_verts > 0);

    for (const bool outer_pos : {false, true}) {
        for (const bool front : {false, true}) {
            const Bounds cal =
                check_mesh_validity(gfx::build_brake_caliper(outer_pos, front), "brake_caliper");
            // Caliper must stay clear inside the 17" inner wheel barrel (r ~ 0.189 m).
            const float max_r = std::hypot(std::max(std::abs(cal.min_x), std::abs(cal.max_x)),
                                           std::max(std::abs(cal.min_y), std::abs(cal.max_y)));
            CHECK_MSG(max_r < 0.185f, "caliper radial extent %.3f intrudes on rim barrel", max_r);
        }
    }
    check_mesh_validity(gfx::build_shadow_quad(2.50f, 1.30f), "shadow_quad");
}

TEST_CASE(geometry, baked_lamps_exhaust_and_popups_match_the_donor) {
    const drift::VehicleParams vp{};
    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);
    const auto mat_of = [](const gfx::Vertex& v) { return static_cast<int>(v.mat + 0.5f); };
    const float wheel_r = gfx::kVisualWheelRadius;

    // '95 tail: two round red lamps a side, the high stop strip above them, reverse lamps low
    // in the bumper, both exhaust mouths on the right only.
    int lamp_verts = 0, inner_lamp_verts = 0, outer_lamp_verts = 0, chmsl_verts = 0,
        reverse_verts = 0, right_exhaust_verts = 0, left_exhaust_verts = 0, front_amber_verts = 0;
    float lamp_max_y = -10.0f, chmsl_min_y = 10.0f;
    for (const gfx::Vertex& v : body) {
        const int m = mat_of(v);
        if (m == static_cast<int>(gfx::mat::Taillight) && v.px < -1.9f) {
            ++lamp_verts;
            lamp_max_y = std::max(lamp_max_y, v.py);
            if (std::abs(v.pz) < 0.52f) ++inner_lamp_verts;
            if (std::abs(v.pz) > 0.60f) ++outer_lamp_verts;
        } else if (m == static_cast<int>(gfx::mat::Chmsl)) {
            ++chmsl_verts;
            chmsl_min_y = std::min(chmsl_min_y, v.py);
        } else if (m == static_cast<int>(gfx::mat::ReverseLamp)) {
            ++reverse_verts;
        } else if ((m == static_cast<int>(gfx::mat::Metal) || m == static_cast<int>(gfx::mat::Chrome)) &&
                   v.px < -2.05f && v.py < 0.32f) {
            if (v.pz > 0.30f) ++right_exhaust_verts;
            if (v.pz < -0.30f) ++left_exhaust_verts;
        } else if (m == static_cast<int>(gfx::mat::ReflectorAmber) && v.px > 1.70f) {
            ++front_amber_verts;
        }
    }
    CHECK(lamp_verts > 0 && inner_lamp_verts > 0 && outer_lamp_verts > 0);
    CHECK(chmsl_verts > 0);
    CHECK(chmsl_verts < 2000);  // the thin strip only: 52 triangles of the lamp part
    CHECK_MSG(chmsl_min_y > lamp_max_y, "stop strip starts at y %.3f, below the lamp tops %.3f",
              chmsl_min_y, lamp_max_y);
    CHECK(reverse_verts > 0);
    CHECK(front_amber_verts > 0);
    CHECK(right_exhaust_verts > 0);
    CHECK(left_exhaust_verts == 0);  // single right-side (+Z) FD3S exhaust layout
    // The flames leave from the baked mouths, which sit just inside the chrome pipe's rear.
    for (const auto& tip : gfx::kExhaustTips) {
        CHECK(tip[0] < -2.05f && tip[1] > 0.2f && tip[1] < 0.32f && tip[2] > 0.30f);
    }

    // Articulated pop-up headlight pod: closed it sits in the nose; at open rad the lens faces
    // forward above the bonnet.
    const std::vector<gfx::Vertex> pod = gfx::build_headlight_pod(true);
    const gfx::M4 closed_xf =
        gfx::translate({gfx::kHeadlightHingeX, gfx::kHeadlightHingeY, gfx::kHeadlightHingeZ});
    const gfx::M4 open_xf = closed_xf * gfx::rotate_z(gfx::kHeadlightOpenRad);
    float closed_min_y = 10.0f, closed_max_y = -10.0f;
    float lid_min_x = 10.0f, lid_max_x = -10.0f, lid_min_z = 10.0f, lid_max_z = -10.0f;
    float lens_min_y = 10.0f, lens_max_x = -10.0f, lens_min_z = 10.0f, lens_max_z = -10.0f;
    for (const gfx::Vertex& v : pod) {
        const gfx::V3 pc = closed_xf.transform_point({v.px, v.py, v.pz});
        closed_min_y = std::min(closed_min_y, pc.y);
        closed_max_y = std::max(closed_max_y, pc.y);
        lid_min_x = std::min(lid_min_x, pc.x);
        lid_max_x = std::max(lid_max_x, pc.x);
        lid_min_z = std::min(lid_min_z, pc.z);
        lid_max_z = std::max(lid_max_z, pc.z);
        if (mat_of(v) == static_cast<int>(gfx::mat::HeadLamp)) {
            const gfx::V3 po = open_xf.transform_point({v.px, v.py, v.pz});
            lens_min_y = std::min(lens_min_y, po.y);
            lens_max_x = std::max(lens_max_x, po.x);
            lens_min_z = std::min(lens_min_z, po.z);
            lens_max_z = std::max(lens_max_z, po.z);
        }
    }
    // Painted body in a 40 mm ring around the closed lid's planform, and directly ahead of the
    // raised lens across its width.
    float ring_max_y = -10.0f, ahead_max_y = -10.0f;
    for (const gfx::Vertex& v : body) {
        if (mat_of(v) != static_cast<int>(gfx::mat::Paint)) continue;
        const bool in_lid = v.px >= lid_min_x && v.px <= lid_max_x && v.pz >= lid_min_z &&
                            v.pz <= lid_max_z;
        const bool near_lid = v.px >= lid_min_x - 0.04f && v.px <= lid_max_x + 0.04f &&
                              v.pz >= lid_min_z - 0.04f && v.pz <= lid_max_z + 0.04f;
        if (near_lid && !in_lid) ring_max_y = std::max(ring_max_y, v.py);
        if (v.px >= lens_max_x && v.px < lens_max_x + 0.06f && v.pz >= lens_min_z &&
            v.pz <= lens_max_z) {
            ahead_max_y = std::max(ahead_max_y, v.py);
        }
    }
    CHECK(closed_min_y > 0.38f);  // closed housing stays inside the nose above bumper floor
    // Closed pod preserves the exact donor lid planform; the internal pivot sits inside it.
    CHECK(lid_min_x > 1.515f && lid_min_x < gfx::kHeadlightHingeX);
    CHECK_MSG(std::abs(closed_max_y - ring_max_y) < 0.015f,
              "closed lid top %.4f vs surrounding fender %.4f", closed_max_y, ring_max_y);
    // Raised lamp clears the nose: the lens's lowest point is above the body just ahead of it.
    CHECK_MSG(lens_min_y > ahead_max_y + 0.015f, "raised lens min y %.4f vs nose ahead %.4f",
              lens_min_y, ahead_max_y);

    // Pop-up kinematics check: across the entire opening arc the pod stays seated inside its
    // fender pocket (rear edge never pokes above the hood behind the cutout, and when fully open
    // the lower black bezel and outer painted cheek seat into the cutout rim instead of floating).
    for (const float open_frac : {0.25f, 0.50f, 0.75f, 1.00f}) {
        const gfx::M4 step_xf = closed_xf * gfx::rotate_z(open_frac * gfx::kHeadlightOpenRad);
        float step_min_x = 10.0f;
        float rear_max_y = -10.0f;
        for (const gfx::Vertex& v : pod) {
            const gfx::V3 p = step_xf.transform_point({v.px, v.py, v.pz});
            step_min_x = std::min(step_min_x, p.x);
            if (p.x < 1.55f) rear_max_y = std::max(rear_max_y, p.y);
        }
        CHECK_MSG(step_min_x >= 1.493f,
                  "open %.2f: pod rear min_x %.4f pierces rear bucket wall (1.493)",
                  static_cast<double>(open_frac), static_cast<double>(step_min_x));
        CHECK_MSG(rear_max_y <= ring_max_y + 0.002f,
                  "open %.2f: pod rear edge y %.4f pokes above hood rim %.4f",
                  static_cast<double>(open_frac), static_cast<double>(rear_max_y),
                  static_cast<double>(ring_max_y));
    }
    // Fully raised bezel bottom and outer side cheek must seat at or below the fender cutout rim
    // across the cutout width (no air gap underneath the headlight pod).
    for (const auto [z0, z1] : std::array<std::pair<float, float>, 4>{
             {{0.45f, 0.52f}, {0.52f, 0.60f}, {0.60f, 0.67f}, {0.67f, 0.74f}}}) {
        float bezel_min_y = 10.0f;
        float bezel_front_x = -10.0f;
        for (const gfx::Vertex& v : pod) {
            if (mat_of(v) != static_cast<int>(gfx::mat::Trim)) continue;
            const gfx::V3 p = open_xf.transform_point({v.px, v.py, v.pz});
            if (p.z >= z0 && p.z < z1) {
                bezel_min_y = std::min(bezel_min_y, p.y);
                bezel_front_x = std::max(bezel_front_x, p.x);
            }
        }
        float rim_max_y = -10.0f;
        for (const gfx::Vertex& v : body) {
            if (mat_of(v) != static_cast<int>(gfx::mat::Paint)) continue;
            if (v.pz >= z0 && v.pz < z1 && std::abs(v.px - bezel_front_x) < 0.035f) {
                rim_max_y = std::max(rim_max_y, v.py);
            }
        }
        CHECK_MSG(bezel_min_y <= rim_max_y + 0.004f,
                  "raised bezel floats in z=[%.2f,%.2f]: bezel_min_y=%.4f vs cutout_rim=%.4f",
                  static_cast<double>(z0), static_cast<double>(z1),
                  static_cast<double>(bezel_min_y), static_cast<double>(rim_max_y));
    }

    // Visual wheel-arch clearance at rest (with the factory ride-height lift applied): no body
    // vertex outside the 17" inner rim barrel enters either the front or rear tire cylinder.
    int front_intruders = 0;
    int rear_outside_barrel = 0;
    const float f_in = gfx::kFrontWheelTrackHalf - 0.5f * gfx::kFrontTireWidth;
    const float f_out = gfx::kFrontWheelTrackHalf + 0.5f * gfx::kFrontTireWidth;
    const float r_in = gfx::kRearWheelTrackHalf - 0.5f * gfx::kRearTireWidth;
    const float r_out = gfx::kRearWheelTrackHalf + 0.5f * gfx::kRearTireWidth;
    for (const gfx::Vertex& v : body) {
        const float py = v.py + gfx::kCarRideHeightOffset;
        const float fr = std::hypot(v.px - static_cast<float>(vp.cg_to_front), py - wheel_r);
        if (fr < wheel_r && fr > 0.215f && py > 0.05f && v.pz > f_in && v.pz < f_out) {
            ++front_intruders;
        }
        const float rr = std::hypot(v.px + static_cast<float>(vp.cg_to_rear()), py - wheel_r);
        if (rr < wheel_r && rr > 0.215f && py > 0.05f && v.pz > r_in && v.pz < r_out) {
            ++rear_outside_barrel;
        }
    }
    CHECK(front_intruders == 0);
    CHECK(rear_outside_barrel == 0);
}

TEST_CASE(geometry, front_and_rear_wheels_clear_fenders_at_full_lock_and_body_roll) {
    const drift::VehicleParams vp{};
    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);
    const gfx::M4 ground = gfx::M4::identity();
    const float max_s = static_cast<float>(vp.max_steer);

    // Build dense surface probe points across every exterior body triangle (100% of painted
    // fenders, bumpers, and rockers, plus all outer wheel-arch trim at |z| >= 0.64 m) using
    // vertices, edge midpoints, and centroid so coarse fender-arch triangles cannot straddle a
    // steered tire undetected. Stationary inner hub-knuckle trim behind |z| < 0.64 m is excluded.
    std::vector<gfx::V3> probes;
    probes.reserve(body.size() * 2);
    for (std::size_t i = 0; i + 2 < body.size(); i += 3) {
        const bool is_paint = static_cast<int>(body[i].mat + 0.5f) == static_cast<int>(gfx::mat::Paint);
        const gfx::V3 a{body[i].px, body[i].py, body[i].pz};
        const gfx::V3 b{body[i + 1].px, body[i + 1].py, body[i + 1].pz};
        const gfx::V3 c{body[i + 2].px, body[i + 2].py, body[i + 2].pz};
        const float max_abs_z = std::max({std::abs(a.z), std::abs(b.z), std::abs(c.z)});
        if (max_abs_z < (is_paint ? 0.40f : 0.64f)) continue;
        const float min_y = std::min({a.y, b.y, c.y});
        if (min_y > 0.78f) continue;  // greenhouse / mirrors well above wheels
        const std::array<gfx::V3, 7> tri_pts{{
            a, b, c, (a + b) * 0.5f, (b + c) * 0.5f, (c + a) * 0.5f, (a + b + c) * (1.0f / 3.0f),
        }};
        for (const gfx::V3& pt : tri_pts) {
            if (is_paint || std::abs(pt.z) >= 0.64f) probes.push_back(pt);
        }
    }

    struct AccelCase {
        double lat;
        double lon;
    };
    constexpr std::array<AccelCase, 5> kPoses{{
        {0.0, 0.0},
        {12.0, -12.0},   // peak right-compressing cornering roll + hard brake dive
        {-12.0, -12.0},  // peak left-compressing cornering roll + hard brake dive
        {12.0, 12.0},    // peak right-compressing roll + launch squat
        {-12.0, 12.0},   // peak left-compressing roll + launch squat
    }};
    const std::array<float, 5> kSteers{-max_s, -0.5f * max_s, 0.0f, 0.5f * max_s, max_s};

    int total_hits = 0;
    float worst_penetration = 0.0f;
    for (const AccelCase& pose : kPoses) {
        drift::CarState cs{};
        cs.accel_lat = pose.lat;
        cs.accel_long = pose.lon;
        const gfx::M4 body_xf = gfx::car_body_transform(cs, ground);
        for (const float steer : kSteers) {
            for (std::size_t w = 0; w < 4; ++w) {
                const bool front = w < 2;
                if (!front && steer != 0.0f) continue;  // rear wheels do not steer
                const gfx::V3 hub = gfx::visual_wheel_hub(vp, w);
                const float hw = 0.5f * (front ? gfx::kFrontTireWidth : gfx::kRearTireWidth);
                const float sa = front ? steer : 0.0f;
                const float c = std::cos(-sa);
                const float s = std::sin(-sa);
                for (const gfx::V3& bp : probes) {
                    const gfx::V3 wp = body_xf.transform_point(bp);
                    if (wp.y < 0.05f) continue;
                    // Transform world-ground point into steered wheel-local frame.
                    const float dx = wp.x - hub.x;
                    const float dy = wp.y - hub.y;
                    const float dz = wp.z - hub.z;
                    const float lx = dx * c + dz * s;
                    const float lz = -dx * s + dz * c;
                    const float r = std::hypot(lx, dy);
                    // Exclude donor inner suspension control arms inside the hollow 17" barrel.
                    if (r < 0.215f) continue;
                    if (r < gfx::kVisualWheelRadius && std::abs(lz) < hw) {
                        ++total_hits;
                        const float pen = std::min(gfx::kVisualWheelRadius - r, hw - std::abs(lz));
                        worst_penetration = std::max(worst_penetration, pen);
                    }
                }
            }
        }
    }
    CHECK_MSG(total_hits == 0,
              "%d body-triangle samples clipped a tire across full lock + roll/dive (worst %.1f mm)",
              total_hits, static_cast<double>(worst_penetration * 1000.0f));
}

TEST_CASE(geometry, spirit_r_badge_and_front_plate_follow_the_reference_photos) {
    const drift::VehicleParams vp{};
    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);
    const auto mat_of = [](const gfx::Vertex& v) { return static_cast<int>(v.mat + 0.5f); };

    // Rotor badge on both fenders: 68 x 64 mm, its centre 0.595 m ahead of the mid-wheelbase
    // (617 mm aft of the front axle) and 0.572 m up, 4 mm proud of the paint (catalogue Q1).
    Bounds right{}, left{};
    int right_n = 0, left_n = 0;
    for (const gfx::Vertex& v : body) {
        const int m = mat_of(v);
        if (m != static_cast<int>(gfx::mat::Chrome) && m != static_cast<int>(gfx::mat::Trim) &&
            m != static_cast<int>(gfx::mat::Matte)) {
            continue;
        }
        if (v.px < 0.55f || v.px > 0.64f || v.py < 0.52f || v.py > 0.62f) continue;
        if (std::abs(v.pz) < 0.860f || std::abs(v.pz) > 0.875f) continue;
        Bounds& b = v.pz > 0.0f ? right : left;
        b.min_x = std::min(b.min_x, v.px);
        b.max_x = std::max(b.max_x, v.px);
        b.min_y = std::min(b.min_y, v.py);
        b.max_y = std::max(b.max_y, v.py);
        b.min_z = std::min(b.min_z, v.pz);
        b.max_z = std::max(b.max_z, v.pz);
        (v.pz > 0.0f ? right_n : left_n)++;
    }
    CHECK_MSG(right_n > 0 && left_n > 0, "badge verts right=%d left=%d", right_n, left_n);
    for (const Bounds& b : {right, left}) {
        CHECK_NEAR(b.max_x - b.min_x, 0.068f, 0.003f);
        CHECK_NEAR(b.max_y - b.min_y, 0.064f, 0.003f);
        CHECK_NEAR(0.5f * (b.min_x + b.max_x), 0.595f, 0.002f);
        CHECK_NEAR(0.5f * (b.min_y + b.max_y), 0.5677f, 0.004f);
    }
    CHECK(right.max_z > 0.860f && right.max_z < 0.875f);
    CHECK(left.min_z < -0.860f && left.min_z > -0.875f);

    // JDM 330 x 165 mm front plate on its body-coloured plinth, centred under the emblem and
    // 9 mm proud of the painted nose, with a bolt either side (catalogue Q2).
    Bounds plate{};
    int plate_n = 0, plinth_paint = 0, left_bolts = 0, right_bolts = 0;
    for (const gfx::Vertex& v : body) {
        const int m = mat_of(v);
        if (m == static_cast<int>(gfx::mat::Matte) && v.px > 2.0f) {
            plate.min_x = std::min(plate.min_x, v.px);
            plate.max_x = std::max(plate.max_x, v.px);
            plate.min_y = std::min(plate.min_y, v.py);
            plate.max_y = std::max(plate.max_y, v.py);
            plate.min_z = std::min(plate.min_z, v.pz);
            plate.max_z = std::max(plate.max_z, v.pz);
            ++plate_n;
        }
        if (m == static_cast<int>(gfx::mat::Paint) && v.px > 2.009f && v.py > 0.26f &&
            v.py < 0.46f && std::abs(v.pz) < 0.18f) {
            ++plinth_paint;
        }
        if (m == static_cast<int>(gfx::mat::Chrome) && v.px > 2.010f && v.py > 0.41f &&
            v.py < 0.44f && std::abs(v.pz) > 0.09f && std::abs(v.pz) < 0.12f) {
            (v.pz > 0.0f ? right_bolts : left_bolts)++;
        }
    }
    CHECK(plate_n > 0);
    CHECK(plinth_paint > 0);
    CHECK_NEAR(plate.max_x - plate.min_x, 0.005f, 0.003f);
    CHECK_NEAR(plate.max_z - plate.min_z, 0.330f, 0.002f);
    CHECK_NEAR(plate.max_y - plate.min_y, 0.165f, 0.002f);
    CHECK_NEAR(0.5f * (plate.min_y + plate.max_y), 0.362f, 0.002f);
    CHECK_NEAR(0.5f * (plate.min_z + plate.max_z), 0.0f, 0.002f);
    CHECK(plate.min_x > gfx::kCarNoseX && plate.max_x < gfx::kCarNoseX + 0.012f);
    CHECK(left_bolts > 0 && right_bolts > 0);

    // The donor's flat 6-vertex chrome rectangle above the plate is stripped and replaced by a
    // sculpted 3D chrome oval flame emblem sitting directly on the nose paint.
    int emblem_chrome = 0, emblem_dark = 0;
    for (const gfx::Vertex& v : body) {
        const int m = mat_of(v);
        if (v.px < 1.88f || v.px > 1.97f || v.py < 0.49f || v.py > 0.54f) continue;
        if (std::abs(v.pz) > 0.045f) continue;
        if (m == static_cast<int>(gfx::mat::Chrome)) ++emblem_chrome;
        if (m == static_cast<int>(gfx::mat::Trim)) ++emblem_dark;
    }
    CHECK(emblem_chrome > 40);
    CHECK(emblem_dark > 0);
}

TEST_CASE(geometry, full_car_exterior_badges_plates_and_cabin_trim_are_clean) {
    const drift::VehicleParams vp{};
    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);
    const gfx::IndexedMesh body_idx = gfx::build_car_body_indexed(vp);
    const auto mat_of = [](const gfx::Vertex& v) { return static_cast<int>(v.mat + 0.5f); };

    // Flat and indexed body builders must produce identical triangle counts.
    CHECK(body.size() == body_idx.indices.size());

    int body_emissive = 0;
    int rear_center_chrome = 0;
    int rear_rx7_chrome = 0;
    int rear_plate_matte = 0;
    int rear_plate_trim = 0;
    int rear_plate_chrome = 0;
    int rear_plate_blank_gloss = 0;
    for (const gfx::Vertex& v : body) {
        const int m = mat_of(v);
        if (m == static_cast<int>(gfx::mat::Emissive)) ++body_emissive;
        if (m == static_cast<int>(gfx::mat::Chrome) && v.px < -2.10f && v.py > 0.70f &&
            v.py < 0.76f && std::abs(v.pz) < 0.045f) {
            ++rear_center_chrome;
        }
        if (m == static_cast<int>(gfx::mat::Chrome) && v.px < -2.06f && v.py > 0.67f &&
            v.py < 0.73f && v.pz > 0.24f && v.pz < 0.42f) {
            ++rear_rx7_chrome;
        }
        if (v.px < -2.15f && v.py > 0.32f && v.py < 0.50f && std::abs(v.pz) < 0.16f) {
            if (m == static_cast<int>(gfx::mat::Matte)) ++rear_plate_matte;
            if (m == static_cast<int>(gfx::mat::Trim)) ++rear_plate_trim;
            if (m == static_cast<int>(gfx::mat::Chrome)) ++rear_plate_chrome;
            if (m == static_cast<int>(gfx::mat::GlossTrim)) ++rear_plate_blank_gloss;
        }
    }
    CHECK_MSG(body_emissive == 0, "%d interior Emissive verts left in car body", body_emissive);
    CHECK_MSG(rear_center_chrome > 40, "rear center emblem has only %d chrome verts",
              rear_center_chrome);
    CHECK_MSG(rear_rx7_chrome > 40, "rear RX-7 badge has only %d chrome verts", rear_rx7_chrome);
    CHECK(rear_plate_matte > 50);       // off-white rear plate + green JDM FD3S lettering
    CHECK(rear_plate_trim > 0);         // slim dark rear plate frame
    CHECK(rear_plate_chrome > 20);      // right bolt + left JDM registration seal cap
    CHECK_MSG(rear_plate_blank_gloss == 0, "%d blank GlossTrim rear plate verts left",
              rear_plate_blank_gloss);
}

TEST_CASE(geometry, garage_overhead_signs_and_grates_respect_clearances) {
    const drift::Garage g = drift::make_tokyo_garage();
    const std::vector<gfx::Vertex> garage = gfx::build_single_floor(g);

    int grate_verts = 0;
    int flicker_verts = 0;
    int mep_below_cam = 0;
    int mep_hits_cross_beam = 0;
    for (const gfx::Vertex& v : garage) {
        const int m = static_cast<int>(v.mat + 0.5f);
        if (m == static_cast<int>(gfx::mat::TrenchGrate)) {
            ++grate_verts;
            CHECK_NEAR(v.py, gfx::layer::kTrenchGrate, 0.002f);  // strictly flush below paint/skid layers
        }
        if (m == static_cast<int>(gfx::mat::Flicker)) ++flicker_verts;
        // Overhead metallic pipes/ducts/trays (excluding wall/pillar hardware below 2.55 m and
        // ceiling hanger rods above 2.81 m) must stay above the 2.60 m chase-camera clamp and
        // never pierce the 2.81 m concrete cross-beams at x = 6k.
        if (m == static_cast<int>(gfx::mat::Metal) && v.py > 2.55f && v.py < 2.81f) {
            if (v.py < 2.60f) ++mep_below_cam;
        }
        if (m == static_cast<int>(gfx::mat::Metal) && v.py > 2.815f && v.py < 3.18f &&
            std::abs(v.px) <= 30.5f) {
            const float nearest_beam = std::round(v.px / 6.0f) * 6.0f;
            // Exclude fixture hanger rods (+/-0.50 m from light x = -36 + 8k) and check cross-beam clash.
            if (std::abs(v.px - nearest_beam) < 0.21f) ++mep_hits_cross_beam;
        }
    }
    CHECK(grate_verts > 0);
    CHECK(flicker_verts > 0);
    CHECK_MSG(mep_below_cam == 0, "%d overhead MEP vertices dropped below 2.60 m camera clamp",
              mep_below_cam);
    CHECK_MSG(mep_hits_cross_beam == 0, "%d overhead MEP vertices intersected concrete cross-beams",
              mep_hits_cross_beam);

    // Verify hanging aisle exit signs at x = +/-15, z = +/-9.25 stay clear of all light fixtures
    // and all cross-sprinkler branches (x in {-27, -9, +9, +27}).
    for (const float sx : {-15.0f, 15.0f}) {
        for (const float sz : {-9.25f, 9.25f}) {
            for (const drift::Vec2& l : g.lights) {
                const float lx = static_cast<float>(l.x);
                const float lz = static_cast<float>(-l.y);
                const float dist = std::hypot(sx - lx, sz - lz);
                CHECK_MSG(dist > 2.0f, "hanging sign (%.1f, %.2f) overlaps light (%.1f, %.2f)", sx,
                          sz, lx, lz);
            }
            for (const float spx : {-27.0f, -9.0f, 9.0f, 27.0f}) {
                CHECK_MSG(std::abs(sx - spx) > 3.0f,
                          "hanging sign x=%.1f too close to cross-sprinkler x=%.1f", sx, spx);
            }
        }
    }
}

TEST_CASE(geometry, floor_layers_stack_in_order_and_depth_tells_them_apart) {
    const auto& stack = gfx::layer::kStack;
    const std::size_t n = std::size(stack);
    CHECK(stack[0] == gfx::layer::kFloor);
    CHECK(stack[n - 1] == gfx::layer::kSkid);
    // A chase camera 1.6 m up, looking at the floor 200 m out: the ray through one layer meets
    // the next one up a little nearer, and float reverse-Z depth must still tell them apart.
    const gfx::M4 proj = gfx::perspective_reverse_z(1.1f, 16.0f / 9.0f, 0.05f);
    auto depth = [&](float view_dist) {
        const float z = -view_dist;
        return (proj.at(2, 2) * z + proj.at(2, 3)) / (proj.at(3, 2) * z + proj.at(3, 3));
    };
    const float eye_h = 1.6f;
    const float ground = 200.0f;
    for (std::size_t i = 0; i + 1 < n; ++i) {
        CHECK_MSG(stack[i + 1] - stack[i] >= 0.0005f - 1e-7f, "layers %zu and %zu are under 0.5 mm apart", i,
                  i + 1);
        const float s = (eye_h - stack[i + 1]) / (eye_h - stack[i]);
        const float lower = depth(ground);
        const float upper = depth(ground * s);
        // Reverse-Z: nearer is larger. Demand a few ulps of margin, not a bare inequality.
        CHECK_MSG(upper > std::nextafter(std::nextafter(lower, 1.0f), 1.0f), "layers %zu/%zu z-fight at %g m", i,
                  i + 1, static_cast<double>(ground));
    }
}

TEST_CASE(geometry, b2_draws_a_neon_sign_not_a_tube_at_its_neon_light) {
    const drift::Garage g = drift::make_tokyo_garage();
    const std::vector<gfx::Vertex> garage = gfx::build_single_floor(g);
    const gfx::Color neon = gfx::lamp_rgb(drift::LightTone::Neon);
    const gfx::Color cool = gfx::lamp_rgb(drift::LightTone::Cool);
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const gfx::V3 c = gfx::from_plan(g.lights[i].x, g.lights[i].y, 0.0f);
        int tube = 0;
        int tube_off_tone = 0;
        int sign = 0;
        for (const gfx::Vertex& v : garage) {
            const bool lit = v.mat == gfx::mat::Emissive || v.mat == gfx::mat::Flicker;
            if (!lit) continue;
            // Troffer tubes hang at 2.73 m within 0.65 m of the fixture centre.
            if (std::abs(v.px - c.x) < 0.65f && std::abs(v.pz - c.z) < 0.1f && std::abs(v.py - 2.73f) < 0.03f) {
                ++tube;
                if (v.r != cool.r || v.g != cool.g || v.b != cool.b) ++tube_off_tone;
            }
            // Neon lettering on the north wall face, around the light.
            if (std::abs(v.px - c.x) < 2.5f && v.pz > c.z - 0.5f && v.pz < c.z && v.py > 2.2f && v.py < 2.75f &&
                v.r == neon.r && v.g == neon.g && v.b == neon.b) {
                ++sign;
            }
        }
        if (drift::light_tone(g, i) == drift::LightTone::Neon) {
            CHECK_MSG(tube == 0, "neon light %zu got a ceiling tube", i);
            CHECK_MSG(sign > 100, "neon light %zu has no sign (%d vertices)", i, sign);
        } else {
            CHECK_MSG(tube > 0, "light %zu has no tube", i);
            CHECK_MSG(tube_off_tone == 0, "light %zu: tube is not cool white", i);
            CHECK_MSG(sign == 0, "light %zu has neon lettering", i);
        }
    }
}

TEST_CASE(geometry, the_roof_deck_matches_its_collision_world_and_has_no_ceiling) {
    const drift::Garage g = drift::make_open_deck();
    const std::vector<gfx::Vertex> deck = gfx::build_open_deck(g);
    CHECK(deck.size() == gfx::build_single_floor(g).size());
    CHECK(gfx::build_garage(g).size() == gfx::build_garage(drift::make_tokyo_garage()).size());
    check_mesh_validity(deck, "roof_deck");

    const float base_y = static_cast<float>(g.base_z);
    const float lamp_h = static_cast<float>(g.light_height);
    auto inside_obstacle = [&](float x, float z, float pad) {
        for (const drift::Obstacle& o : g.obstacles) {
            const drift::Vec2 local =
                drift::rotate(drift::Vec2{x, -z} - o.box.center, -o.box.angle);
            if (std::abs(local.x) <= o.box.half.x + pad && std::abs(local.y) <= o.box.half.y + pad) {
                return true;
            }
        }
        return false;
    };
    int overhead = 0;
    int floating = 0;
    int stray_paint = 0;
    int city_windows = 0;
    // Probe every vertex and every triangle's centroid, so a big quad spanning the deck with its
    // corners out at the parapets is caught too.
    std::vector<gfx::Vertex> probes = deck;
    for (std::size_t i = 0; i + 2 < deck.size(); i += 3) {
        gfx::Vertex c = deck[i];
        c.px = (deck[i].px + deck[i + 1].px + deck[i + 2].px) / 3.0f;
        c.py = (deck[i].py + deck[i + 1].py + deck[i + 2].py) / 3.0f;
        c.pz = (deck[i].pz + deck[i + 1].pz + deck[i + 2].pz) / 3.0f;
        probes.push_back(c);
    }
    for (const gfx::Vertex& v : probes) {
        const int m = static_cast<int>(v.mat + 0.5f);
        const float rel_y = v.py - base_y;
        const bool on_deck = std::abs(v.px) < static_cast<float>(g.max_x) - 0.6f &&
                             std::abs(v.pz) < static_cast<float>(g.max_y) - 0.6f;
        // Open sky: nothing over the deck between the lamp heads and the sky dome.
        if (on_deck && rel_y > lamp_h + 0.3f && rel_y < 200.0f) ++overhead;
        // Anything standing in the drivable space has a collision box under it.
        if (on_deck && rel_y > 0.02f && rel_y < lamp_h && !inside_obstacle(v.px, v.pz, 0.1f)) {
            ++floating;
        }
        if (m == static_cast<int>(gfx::mat::FloorPaint) && (!on_deck || rel_y > 0.02f)) ++stray_paint;
        if (m == static_cast<int>(gfx::mat::Emissive) && std::hypot(v.px, v.pz) > 130.0f &&
            rel_y < 200.0f) {
            ++city_windows;
        }
    }
    CHECK_MSG(overhead == 0, "%d vertices hang over the open deck", overhead);
    CHECK_MSG(floating == 0, "%d vertices stand in the drivable space with nothing to hit", floating);
    CHECK_MSG(stray_paint == 0, "%d paint vertices are off the deck or off the floor", stray_paint);
    CHECK(city_windows > 1000 * 2);  // vertices and centroids

    // Every light the shader is fed has a lit head drawn at its position and height.
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const gfx::V3 c = gfx::from_plan(g.lights[i].x, g.lights[i].y, base_y + lamp_h);
        const float want = i == 13 ? gfx::mat::Flicker : gfx::mat::Emissive;
        const gfx::Color lens = gfx::lamp_rgb(drift::light_tone(g, i));
        int lit = 0;
        int wrong_tone = 0;
        for (const gfx::Vertex& v : deck) {
            if (v.mat == want && std::abs(v.px - c.x) < 0.7f && std::abs(v.pz - c.z) < 0.2f &&
                v.py > base_y + lamp_h && v.py < base_y + lamp_h + 0.12f) {
                ++lit;
                if (v.r != lens.r || v.g != lens.g || v.b != lens.b) ++wrong_tone;
            }
        }
        CHECK_MSG(lit > 0, "light %zu has no lamp head", i);
        // The lens glows in the tone of the light the shader casts from it.
        CHECK_MSG(wrong_tone == 0, "light %zu: lens colour is not its tone's", i);
    }
}


TEST_CASE(geometry, every_covered_course_has_a_ceiling_and_only_parapets_on_open_sides) {
    for (drift::Level level = drift::Level::Practice; level != drift::Level::TokyoB2;
         level = drift::next_level(level)) {
        const drift::Garage g = drift::make_garage(level);
        const auto mesh = gfx::build_single_floor(g);
        check_mesh_validity(mesh, drift::level_name(level));
        const float ceil_y = static_cast<float>(g.base_z + g.ceiling_height);
        bool ceiling = false;
        bool skyline = false;
        for (const auto& v : mesh) {
            if (std::abs(v.py - ceil_y) < 0.002f && v.ny < -0.9f) ceiling = true;
            if (std::abs(v.px) > static_cast<float>(g.max_x + 8.0) ||
                std::abs(v.pz) > static_cast<float>(g.max_y + 8.0)) skyline = true;
        }
        CHECK(ceiling);
        CHECK(skyline == (g.parapet_height > 0.0));
    }
}

TEST_CASE(geometry, connected_tower_mesh_stacks_all_seven_floors_and_six_ramps) {
    const auto tower = drift::shared_parking_tower();
    const auto mesh = gfx::build_tower(*tower);
    check_mesh_validity(mesh, "parking_tower");

    // Verify drivable floor slab triangles exist at all 7 story elevations.
    for (int f = 0; f < drift::ParkingTower::kFloorCount; ++f) {
        const float fy = static_cast<float>(tower->floor(f).base_z);
        bool found_slab = false;
        for (const auto& v : mesh) {
            if (v.mat == gfx::mat::Concrete && std::abs(v.py - fy) < 0.01f && v.ny > 0.99f) {
                found_slab = true;
                break;
            }
        }
        CHECK_MSG(found_slab, "missing concrete floor slab for story %d at y=%.2f", f,
                  static_cast<double>(fy));
    }

    // Verify sloped ramp surface triangles bridge every adjacent floor pair.
    for (std::size_t i = 0; i < tower->ramps.size(); ++i) {
        const drift::Ramp& r = tower->ramps[i];
        const float mid_y = static_cast<float>(0.5 * (r.low_z + r.high_z));
        bool found_ramp = false;
        for (const auto& v : mesh) {
            if (v.mat == gfx::mat::Concrete && v.px >= static_cast<float>(r.min_x) - 0.1f &&
                v.px <= static_cast<float>(r.max_x) + 0.1f && std::abs(v.py - mid_y) < 0.6f &&
                v.ny > 0.85f && v.ny < 0.999f) {
                found_ramp = true;
                break;
            }
        }
        CHECK_MSG(found_ramp, "missing sloped concrete ramp mesh for ramp %zu", i);
    }
}
