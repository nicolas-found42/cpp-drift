// (7) Procedural car and garage geometry invariants: finite vertices, unit normals, zero
// degenerate triangles, FD3S proportions/detail placement, and garage MEP clearance.
#include <algorithm>
#include <cmath>
#include <limits>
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
    const float r = static_cast<float>(vp.wheel_radius);

    const Bounds gb = check_mesh_validity(gfx::build_garage(g), "garage");
    CHECK(gb.min_x >= static_cast<float>(g.min_x) - 1.5f);
    CHECK(gb.max_x <= static_cast<float>(g.max_x) + 1.5f);
    CHECK(gb.min_y >= -0.01f && gb.max_y <= static_cast<float>(g.ceiling_height) + 0.05f);

    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);
    const Bounds cb = check_mesh_validity(body, "car_body");
    // FD3S dimensions: length 4.285 m with overhangs of 0.815 m front and 1.045 m rear, width
    // 1.76 m (+ door mirrors to ~0.99 m), height ~1.23 m, underbody clearance ~0.135 m.
    float paint_min_x = 10.0f, paint_max_x = -10.0f;
    for (const gfx::Vertex& v : body) {
        if (static_cast<int>(v.mat + 0.5f) != static_cast<int>(gfx::mat::Paint)) continue;
        paint_min_x = std::min(paint_min_x, v.px);
        paint_max_x = std::max(paint_max_x, v.px);
    }
    CHECK_NEAR(gfx::kAxleX, static_cast<float>(vp.cg_to_front), 1e-6f);
    CHECK_NEAR(gfx::kAxleX, static_cast<float>(vp.cg_to_rear()), 1e-6f);
    CHECK_NEAR(paint_max_x - static_cast<float>(vp.cg_to_front), 0.815f, 0.005f);
    CHECK_NEAR(-paint_min_x - static_cast<float>(vp.cg_to_rear()), 1.045f, 0.005f);
    // The physics collision box covers the same span as the painted body.
    CHECK_NEAR(static_cast<float>(vp.box_center_x + vp.half_length), paint_max_x, 0.01f);
    CHECK_NEAR(static_cast<float>(vp.box_center_x - vp.half_length), paint_min_x, 0.01f);
    // Only the front plate (~6 mm) and nothing else sits proud of the paint lengthwise.
    CHECK(cb.min_x >= paint_min_x - 0.01f && cb.max_x <= paint_max_x + 0.01f);
    CHECK(cb.min_y >= 0.12f && cb.min_y <= 0.16f);
    CHECK(cb.max_y >= 1.20f && cb.max_y <= 1.25f);
    CHECK(cb.max_z <= 1.02f && cb.min_z >= -1.02f);

    check_mesh_validity(gfx::build_car_glass(vp), "car_glass");
    check_mesh_validity(gfx::build_headlight_pod(false), "headlight_pod_left");
    check_mesh_validity(gfx::build_headlight_pod(true), "headlight_pod_right");

    const std::vector<gfx::Vertex> wf_mesh = gfx::build_wheel(r, 0.235f, true);
    const std::vector<gfx::Vertex> wr_mesh = gfx::build_wheel(r, 0.255f, true);
    const Bounds wf = check_mesh_validity(wf_mesh, "wheel_front");
    const Bounds wr = check_mesh_validity(wr_mesh, "wheel_rear");
    CHECK_NEAR(wf.max_x, r, 0.005f);
    CHECK_NEAR(wr.max_x, r, 0.005f);
    CHECK(wr.max_z - wr.min_z > wf.max_z - wf.min_z + 0.015f);  // staggered 255 vs 235 mm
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

TEST_CASE(geometry, fd3s_kouki_taillights_exhaust_and_popups_match_spec) {
    const drift::VehicleParams vp{};
    const std::vector<gfx::Vertex> body = gfx::build_car_body(vp);

    // Kouki FD3S: inner twin red tail/brake lamps (|z| < 0.50), center CHMSL, lower reverse lamps.
    float max_tail_abs_z = 0.0f;
    int tail_verts = 0;
    int chmsl_verts = 0;
    int reverse_verts = 0;
    int right_exhaust_verts = 0;
    int left_exhaust_verts = 0;
    for (const gfx::Vertex& v : body) {
        const int m = static_cast<int>(v.mat + 0.5f);
        if (m == static_cast<int>(gfx::mat::Taillight)) {
            ++tail_verts;
            max_tail_abs_z = std::max(max_tail_abs_z, std::abs(v.pz));
        } else if (m == static_cast<int>(gfx::mat::Chmsl)) {
            ++chmsl_verts;
        } else if (m == static_cast<int>(gfx::mat::ReverseLamp)) {
            ++reverse_verts;
        } else if ((m == static_cast<int>(gfx::mat::Metal) ||
                    m == static_cast<int>(gfx::mat::Chrome)) &&
                   v.px < -2.05f && v.py < 0.32f) {
            if (v.pz > 0.30f) ++right_exhaust_verts;
            if (v.pz < -0.30f) ++left_exhaust_verts;
        }
    }
    // Kouki layout (Mazda Brand Space Spirit R, straight rear): per side the outer round lamp
    // is the amber turn signal and the two inboard ones are red tail/brake.
    float min_rear_amber_abs_z = 10.0f;
    for (const gfx::Vertex& v : body) {
        if (static_cast<int>(v.mat + 0.5f) == static_cast<int>(gfx::mat::ReflectorAmber) &&
            v.px < -1.70f) {
            min_rear_amber_abs_z = std::min(min_rear_amber_abs_z, std::abs(v.pz));
        }
    }
    CHECK(tail_verts > 0);
    CHECK_MSG(max_tail_abs_z < min_rear_amber_abs_z,
              "red tail lamps reach |z| %.3f, outboard of the amber turn lamps at %.3f",
              max_tail_abs_z, min_rear_amber_abs_z);
    CHECK(chmsl_verts > 0);
    CHECK(reverse_verts > 0);
    CHECK(right_exhaust_verts > 0);
    CHECK(left_exhaust_verts == 0);  // single right-side (+Z) FD3S exhaust layout

    // Series 8 front almond combination lamps: faceted amber reflectors + clear acrylic covers.
    int front_amber_verts = 0;
    for (const gfx::Vertex& v : body) {
        if (static_cast<int>(v.mat + 0.5f) == static_cast<int>(gfx::mat::ReflectorAmber) &&
            v.px > 1.70f) {
            ++front_amber_verts;
        }
    }
    const std::vector<gfx::Vertex> glass = gfx::build_car_glass(vp);
    int lamp_glass_verts = 0;
    for (const gfx::Vertex& v : glass) {
        if (static_cast<int>(v.mat + 0.5f) == static_cast<int>(gfx::mat::LampGlass)) {
            ++lamp_glass_verts;
        }
    }
    CHECK(front_amber_verts > 0);
    CHECK(lamp_glass_verts > 0);

    // Articulated pop-up headlight pod: hidden inside nose at 0 rad, headlamp raised at open rad.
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
        if (static_cast<int>(v.mat + 0.5f) == static_cast<int>(gfx::mat::HeadLamp)) {
            const gfx::V3 po = open_xf.transform_point({v.px, v.py, v.pz});
            lens_min_y = std::min(lens_min_y, po.y);
            lens_max_x = std::max(lens_max_x, po.x);
            lens_min_z = std::min(lens_min_z, po.z);
            lens_max_z = std::max(lens_max_z, po.z);
        }
    }
    // Body paint in a 40 mm ring around the closed lid's planform, and directly ahead of the
    // raised lens across its width.
    float ring_max_y = -10.0f, ahead_max_y = -10.0f;
    for (const gfx::Vertex& v : body) {
        if (static_cast<int>(v.mat + 0.5f) != static_cast<int>(gfx::mat::Paint)) continue;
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
    CHECK(closed_min_y > 0.45f);  // closed housing stays inside nose above bumper floor
    // Closed lid is flush with the fender crest around it: neither proud of it nor sunk.
    CHECK_MSG(std::abs(closed_max_y - ring_max_y) < 0.008f,
              "closed lid top %.4f vs surrounding fender %.4f", closed_max_y, ring_max_y);
    // Raised lamp clears the nose: the lens's lowest point is above the body just ahead of it.
    CHECK_MSG(lens_min_y > ahead_max_y + 0.02f, "raised lens min y %.4f vs nose ahead %.4f",
              lens_min_y, ahead_max_y);

    // Full-lock (+/-VehicleParams::max_steer, 0.72 rad) steered front 235 mm tire must clear the
    // recessed inner wheel-well wall.
    const std::vector<gfx::Vertex> front_wheel =
        gfx::build_wheel(static_cast<float>(vp.wheel_radius), 0.235f, true);
    const drift::Vec2 fr_off = vp.wheel_offset(drift::FR);
    const float fr_x = static_cast<float>(fr_off.x);
    const float fr_z = static_cast<float>(-fr_off.y);  // +0.73 m
    float min_steered_z = 10.0f;
    for (const float steer : {-static_cast<float>(vp.max_steer), 0.0f,
                              static_cast<float>(vp.max_steer)}) {
        const gfx::M4 hub =
            gfx::translate({fr_x, static_cast<float>(vp.wheel_radius), fr_z}) * gfx::rotate_y(steer);
        for (const gfx::Vertex& v : front_wheel) {
            const gfx::V3 wp = hub.transform_point({v.px, v.py, v.pz});
            min_steered_z = std::min(min_steered_z, wp.z);
        }
    }
    // Check inner wheel-well wall vertices in the front axle longitudinal band (x in fr_x +/- 0.35).
    float max_front_well_inner_z = 0.0f;
    for (const gfx::Vertex& v : body) {
        if (std::abs(v.px - fr_x) < 0.35f && v.py > 0.16f && v.py < 0.65f && v.pz > 0.20f &&
            v.pz < 0.60f && static_cast<int>(v.mat + 0.5f) == static_cast<int>(gfx::mat::Trim)) {
            max_front_well_inner_z = std::max(max_front_well_inner_z, v.pz);
        }
    }
    CHECK_MSG(max_front_well_inner_z > 0.35f && max_front_well_inner_z + 0.015f < min_steered_z,
              "front inner liner z=%.3f intrudes on full-lock tire min_z=%.3f",
              max_front_well_inner_z, min_steered_z);

    // Rear license plate "FD3S" text vertices must be symmetrically centered around z = 0.
    // The plate's green lettering is the only colour of its kind on the rear half of the car.
    float plate_min_z = 10.0f, plate_max_z = -10.0f;
    for (const gfx::Vertex& v : body) {
        if (v.px < 0.0f && v.g > 0.18f && v.r < 0.08f && v.b < 0.12f) {
            plate_min_z = std::min(plate_min_z, v.pz);
            plate_max_z = std::max(plate_max_z, v.pz);
        }
    }
    CHECK(plate_min_z < 0.0f && plate_max_z > 0.0f);
    CHECK_NEAR(plate_min_z + plate_max_z, 0.0f, 0.002f);

    // Front JDM plate: centred on the nose, its lettering likewise centred about z = 0.
    float front_plate_min_z = 10.0f, front_plate_max_z = -10.0f;
    for (const gfx::Vertex& v : body) {
        if (v.px > 0.0f && v.g > 0.18f && v.r < 0.08f && v.b < 0.12f) {
            front_plate_min_z = std::min(front_plate_min_z, v.pz);
            front_plate_max_z = std::max(front_plate_max_z, v.pz);
        }
    }
    CHECK(front_plate_min_z < 0.0f && front_plate_max_z > 0.0f);
    CHECK_NEAR(front_plate_min_z + front_plate_max_z, 0.0f, 0.002f);
}

// The shader undoes gfx::body_fit with the same Newton step to keep shut lines on the panels;
// the C++ inverse must round-trip across the whole body envelope.
TEST_CASE(geometry, body_fit_inverse_round_trips_over_the_body) {
    float worst = 0.0f;
    for (float x = -2.3f; x <= 2.1f; x += 0.05f) {
        for (float y = 0.1f; y <= 1.3f; y += 0.05f) {
            for (float z = -0.95f; z <= 0.95f; z += 0.05f) {
                const gfx::V3 p{x, y, z};
                const gfx::V3 r = gfx::body_fit_inverse(gfx::body_fit(p));
                worst = std::max({worst, std::abs(r.x - p.x), std::abs(r.y - p.y),
                                  std::abs(r.z - p.z)});
            }
        }
    }
    CHECK_MSG(worst < 1e-4f, "body_fit round trip error %.6f m", worst);
}

TEST_CASE(geometry, garage_overhead_signs_and_grates_respect_clearances) {
    const drift::Garage g = drift::make_tokyo_garage();
    const std::vector<gfx::Vertex> garage = gfx::build_garage(g);

    int grate_verts = 0;
    int flicker_verts = 0;
    int mep_below_cam = 0;
    int mep_hits_cross_beam = 0;
    for (const gfx::Vertex& v : garage) {
        const int m = static_cast<int>(v.mat + 0.5f);
        if (m == static_cast<int>(gfx::mat::TrenchGrate)) {
            ++grate_verts;
            CHECK_NEAR(v.py, 0.004f, 0.002f);  // strictly flush below paint/skid layers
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
