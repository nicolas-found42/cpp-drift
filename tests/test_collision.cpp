// (3) Pillar and wall collision: oriented detection, MTV, impulses, anti-tunneling, reset.
#include <cmath>

#include "scenarios.hpp"
#include "testing.hpp"

using namespace drift;

namespace {

const VehicleParams kP{};

OBB car_at(Vec2 c, double yaw) { return OBB{c, {kP.half_length, kP.half_width}, yaw}; }
OBB pillar_at(Vec2 c) { return OBB{c, {0.45, 0.45}, 0.0}; }

/// Smallest distance the car must move along `dir` to stop overlapping (bisection).
double separation_along(const OBB& car, const OBB& obs, Vec2 dir) {
    double lo = 0.0;
    double hi = 20.0;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (lo + hi);
        OBB moved = car;
        moved.center += dir * mid;
        if (collide_obb_obb(moved, obs).hit) lo = mid; else hi = mid;
    }
    return hi;
}

Garage single_pillar_garage() {
    Garage g = scen::skidpad();
    g.obstacles.push_back({pillar_at({0.0, 0.0}), ObstacleKind::Pillar});
    g.spawn_pos = {-10.0, 0.0};
    return g;
}

double max_penetration(const Garage& g, const OBB& car) {
    const Contact c = deepest_contact(g, car);
    return c.hit ? c.depth : 0.0;
}

}  // namespace

TEST_CASE(collision, separated_and_touching_boxes_do_not_collide) {
    CHECK(!collide_obb_obb(car_at({0, 0}, 0.0), pillar_at({5.0, 0.0})).hit);
    CHECK(!collide_obb_obb(car_at({0, 0}, 0.0), pillar_at({kP.half_length + 0.45, 0.0})).hit);
    CHECK(!collide_obb_obb(car_at({0, 0}, 0.3), pillar_at({0.0, 2.5})).hit);
}

TEST_CASE(collision, axis_aligned_overlap_gives_exact_mtv) {
    const Contact c = collide_obb_obb(car_at({0, 0}, 0.0), pillar_at({kP.half_length + 0.30, 0.0}));
    REQUIRE(c.hit);
    CHECK_NEAR(c.depth, 0.15, 1e-12);
    CHECK_NEAR(c.normal.x, -1.0, 1e-12);  // pushes the car away from the pillar
    CHECK_NEAR(c.normal.y, 0.0, 1e-12);
    CHECK_NEAR(c.point.x, kP.half_length, 1e-9);
    CHECK_NEAR(c.point.y, 0.0, 1e-9);
}

TEST_CASE(collision, oriented_car_mtv_is_minimal_and_separating) {
    scen::Lcg rng{};
    int hits = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const double yaw = (rng.next01() - 0.5) * kTau;
        const Vec2 c{(rng.next01() - 0.5) * 5.0, (rng.next01() - 0.5) * 3.0};
        const OBB car = car_at(c, yaw);
        const OBB obs = pillar_at({0.0, 0.0});
        const Contact k = collide_obb_obb(car, obs);
        if (!k.hit) continue;
        ++hits;
        CHECK_NEAR(length(k.normal), 1.0, 1e-12);
        OBB pushed = car;
        pushed.center += k.normal * (k.depth + 1e-9);
        CHECK(!collide_obb_obb(pushed, obs).hit);  // separating
        OBB short_push = car;
        short_push.center += k.normal * (k.depth * 0.95);
        CHECK(collide_obb_obb(short_push, obs).hit);  // not overshooting
        // Minimal: no other direction separates with a shorter translation.
        for (int d = 0; d < 32; ++d) {
            const double a = kTau * static_cast<double>(d) / 32.0;
            CHECK(separation_along(car, obs, heading_vec(a)) >= k.depth - 1e-6);
        }
    }
    CHECK(hits > 100);
}

TEST_CASE(collision, rotated_car_vs_perimeter_wall) {
    const Wall west{{1.0, 0.0}, -42.0};
    const double yaw = 0.5;
    OBB car = car_at({-41.0, 0.0}, yaw);
    double min_x = 1e9;
    for (const Vec2& p : car.corners()) min_x = std::min(min_x, p.x);
    const Contact c = collide_obb_wall(car, west);
    REQUIRE(c.hit);
    CHECK_NEAR(c.depth, -42.0 - min_x, 1e-12);
    CHECK_NEAR(c.normal.x, 1.0, 1e-15);
    CHECK_NEAR(c.point.x, min_x, 1e-12);
    car.center += c.normal * c.depth;
    CHECK(!collide_obb_wall(car, west).hit);
    CHECK(!collide_obb_wall(car_at({0.0, 0.0}, yaw), west).hit);
}

TEST_CASE(collision, garage_layout_is_consistent) {
    const Garage g = make_tokyo_garage();
    CHECK(g.obstacles.size() >= 17);
    CHECK(g.walls.size() == 4);
    CHECK(is_clear(g, car_at(g.spawn_pos, g.spawn_yaw)));
    for (const Obstacle& o : g.obstacles) {
        for (const Vec2& p : o.box.corners()) {
            CHECK(p.x > g.min_x && p.x < g.max_x && p.y > g.min_y && p.y < g.max_y);
        }
        CHECK(!is_clear(g, car_at(o.box.center, 0.7)));  // driving onto any obstacle collides
    }
}

TEST_CASE(collision, head_on_wall_impulse_applies_restitution) {
    RigidBody2D body{};
    body.pos = {-41.0 + kP.half_length - 0.05, 0.0};
    body.vel = {-20.0, 0.0};
    body.inv_mass = 1.0 / kP.mass;
    body.inv_inertia = 1.0 / kP.yaw_inertia;
    const Contact c = collide_obb_wall(car_at(body.pos, kPi), Wall{{1.0, 0.0}, -41.0});
    REQUIRE(c.hit);
    const ImpulseResult r = apply_contact_impulse(body, c, 0.25, 0.3);
    CHECK_NEAR(body.vel.x, 0.25 * 20.0, 1e-9);
    CHECK_NEAR(body.vel.y, 0.0, 1e-9);
    CHECK_NEAR(body.yaw_rate, 0.0, 1e-9);  // symmetric face contact -> no spin
    CHECK_NEAR(r.normal_impulse, kP.mass * 20.0 * 1.25, 1e-6);
    // Separating contact: no further impulse.
    const ImpulseResult again = apply_contact_impulse(body, c, 0.25, 0.3);
    CHECK(again.normal_impulse == 0.0);
}

TEST_CASE(collision, glancing_and_offset_hits_deflect_without_gaining_energy) {
    scen::Lcg rng{};
    for (int trial = 0; trial < 200; ++trial) {
        RigidBody2D b{};
        b.inv_mass = 1.0 / kP.mass;
        b.inv_inertia = 1.0 / kP.yaw_inertia;
        b.pos = {(rng.next01() - 0.5) * 4.0, 2.3};
        const double ang = -0.1 - rng.next01() * 1.4;  // heading down toward the pillar row
        b.vel = heading_vec(ang) * (5.0 + 40.0 * rng.next01());
        b.yaw_rate = (rng.next01() - 0.5) * 2.0;
        const OBB car = car_at(b.pos, (rng.next01() - 0.5) * kTau);
        const Contact c = collide_obb_obb(car, pillar_at({0.0, 0.0}));
        if (!c.hit) continue;
        const auto energy = [&](const RigidBody2D& x) {
            return 0.5 * length_sq(x.vel) / x.inv_mass +
                   0.5 * x.yaw_rate * x.yaw_rate / x.inv_inertia;
        };
        const Vec2 r = c.point - b.pos;
        const double vn0 = dot(b.vel + cross(b.yaw_rate, r), c.normal);
        const double e0 = energy(b);
        apply_contact_impulse(b, c, 0.25, 0.3);
        const double vn1 = dot(b.vel + cross(b.yaw_rate, r), c.normal);
        CHECK(energy(b) <= e0 * (1.0 + 1e-12));
        if (vn0 < 0.0) CHECK(vn1 >= -1e-9);  // contact point no longer approaching
    }
}

TEST_CASE(collision, high_speed_sweep_prevents_tunneling_through_pillar) {
    // 300 m/s with a 1/30 s step = 10 m per step: far more than the 0.9 m pillar.
    auto launch = [](bool sweep) {
        Simulation s(VehicleParams{}, single_pillar_garage());
        s.set_sweep_enabled(sweep);
        CarState c = s.state();
        c.pos = {-4.0, 0.0};
        c.vel = {300.0, 0.0};
        s.set_state(c);
        s.step_dt({}, 1.0 / 30.0);
        return s;
    };
    const Simulation unswept = launch(false);
    CHECK(unswept.state().pos.x > 2.0);  // control: without the sweep it passes straight through
    const Simulation swept = launch(true);
    CHECK(swept.state().pos.x < 0.0);    // stopped on the near side
    CHECK(swept.state().vel.x < 0.0);    // and deflected back by the impulse
    CHECK(swept.last_impact_impulse() > 0.0);
    CHECK(max_penetration(swept.garage(), swept.car_box(swept.state())) < 1e-6);
}

TEST_CASE(collision, full_speed_pillar_strike_at_fixed_rate_does_not_tunnel) {
    for (const double y_off : {0.0, 0.6, -1.1}) {
        Simulation s(VehicleParams{}, single_pillar_garage());
        CarState c = s.state();
        c.pos = {-12.0, y_off};
        c.vel = {75.0, 0.0};  // 270 km/h
        s.set_state(c);
        for (int i = 0; i < 120; ++i) {
            s.step({});
            CHECK(max_penetration(s.garage(), s.car_box(s.state())) < 1e-6);
        }
        // Either stopped short of the pillar or deflected around it; a tunnel would carry the
        // car straight through at its starting lateral offset.
        CHECK(s.state().pos.x < 0.0 || std::abs(s.state().pos.y - y_off) > 2.0);
    }
}

TEST_CASE(collision, random_driving_never_penetrates_or_escapes_the_garage) {
    Simulation s;
    scen::Lcg rng{};
    ControlInput in{};
    int impacts = 0;
    for (int i = 0; i < static_cast<int>(90.0 * Simulation::kHz); ++i) {
        if (i % 60 == 0) {
            in.throttle = rng.next01() < 0.75 ? 1.0 : 0.0;
            in.brake = rng.next01() < 0.1 ? 1.0 : 0.0;
            in.steer = std::round((rng.next01() - 0.5) * 2.0);
            in.handbrake = rng.next01() < 0.08 ? 1.0 : 0.0;
        }
        s.step(in);
        const CarState& c = s.state();
        REQUIRE(is_finite(c.pos));
        CHECK(max_penetration(s.garage(), s.car_box(c)) < 1e-6);
        CHECK(c.pos.x > s.garage().min_x && c.pos.x < s.garage().max_x);
        CHECK(c.pos.y > s.garage().min_y && c.pos.y < s.garage().max_y);
        if (s.last_impact_impulse() > 0.0) ++impacts;
    }
    CHECK(impacts > 0);  // the fuzz really exercised collisions
}

TEST_CASE(collision, reset_restores_pristine_state_after_a_crash) {
    const Simulation fresh;
    Simulation s;
    scen::run(s, {.throttle = 1.0, .steer = 0.4}, 12.0);  // drive into things
    REQUIRE(!(s == fresh));
    s.reset();
    CHECK(s == fresh);
    CHECK(s.state() == s.previous());
    CHECK(s.ticks() == 0);
    CHECK(s.last_impact_impulse() == 0.0);
    CHECK(s.score() == DriftScore{});
    CHECK(is_clear(s.garage(), s.car_box(s.state())));
    // After a reset, replays are bit-identical to a fresh simulation.
    Simulation a = s;
    Simulation b = fresh;
    scen::run(a, {.throttle = 1.0, .steer = -0.3}, 5.0);
    scen::run(b, {.throttle = 1.0, .steer = -0.3}, 5.0);
    CHECK(a == b);
}

TEST_CASE(collision, parallel_fender_pillar_clip_computes_clipped_contact_and_yaw_torque) {
    // Front-left parallel clip: pillar spans x in [1.55, 2.45], car spans [-2.143, +2.143].
    const OBB car = car_at({0.0, 0.0}, 0.0);
    const OBB front_pillar = pillar_at({2.0, 1.25});
    const Contact cf = collide_obb_obb(car, front_pillar);
    REQUIRE(cf.hit);
    CHECK_NEAR(cf.normal.x, 0.0, 1e-12);
    CHECK_NEAR(cf.normal.y, -1.0, 1e-12);
    CHECK_MSG(cf.point.x >= 1.55 - 1e-6 && cf.point.x <= kP.half_length + 1e-6,
              "clipped contact x=%.3f outside overlap [1.55, 2.143]", cf.point.x);
    CHECK_NEAR(cf.point.x, 0.5 * (1.55 + kP.half_length), 1e-6);

    RigidBody2D bf{};
    bf.pos = car.center;
    bf.vel = {0.0, 5.0};
    bf.inv_mass = 1.0 / kP.mass;
    bf.inv_inertia = 1.0 / kP.yaw_inertia;
    const double e0 = 0.5 * length_sq(bf.vel) * kP.mass;
    apply_contact_impulse(bf, cf, 0.25, 0.30);
    // Contact on +x pushing along -y produces negative (clockwise) yaw torque.
    CHECK(bf.yaw_rate < -1.0);
    const double e1 = 0.5 * length_sq(bf.vel) * kP.mass + 0.5 * bf.yaw_rate * bf.yaw_rate * kP.yaw_inertia;
    CHECK(e1 <= e0 * (1.0 + 1e-12));

    // Rear-right parallel clip: pillar spans x in [-2.25, -1.35], overlap [-2.143, -1.35].
    const OBB rear_pillar = pillar_at({-1.80, -1.28});
    const Contact cr = collide_obb_obb(car, rear_pillar);
    REQUIRE(cr.hit);
    CHECK_NEAR(cr.normal.y, 1.0, 1e-12);
    CHECK_NEAR(cr.point.x, 0.5 * (-kP.half_length - 1.35), 1e-6);
    RigidBody2D br{};
    br.pos = car.center;
    br.vel = {0.0, -5.0};
    br.inv_mass = 1.0 / kP.mass;
    br.inv_inertia = 1.0 / kP.yaw_inertia;
    apply_contact_impulse(br, cr, 0.25, 0.30);
    // Contact on -x pushing along +y also produces negative (clockwise) yaw torque.
    CHECK(br.yaw_rate < -1.0);
}

TEST_CASE(collision, gentle_wall_scrape_resolves_plastically_without_micro_bounce) {
    RigidBody2D body{};
    body.pos = {0.0, 26.0 - kP.half_width + 0.01};
    body.vel = {10.0, 0.4};  // 0.4 m/s normal approach (< 1.0 m/s restitution threshold)
    body.inv_mass = 1.0 / kP.mass;
    body.inv_inertia = 1.0 / kP.yaw_inertia;
    const Contact c = collide_obb_wall(car_at(body.pos, 0.0), Wall{{0.0, -1.0}, -26.0});
    REQUIRE(c.hit);
    apply_contact_impulse(body, c, 0.25, 0.30);
    CHECK_NEAR(body.vel.y, 0.0, 1e-9);  // plastic slide: zero rebound bounce
}

TEST_CASE(collision, car_box_spans_the_fd3s_overhangs_and_spawns_clear) {
    // FD3S overhangs: 0.815 m ahead of the front axle, 1.045 m behind the rear axle.
    const Simulation s;
    const CarState st{.pos = {3.0, -2.0}, .yaw = 0.0};
    const OBB box = s.car_box(st);
    const double front = box.center.x + box.half.x - st.pos.x;
    const double rear = box.center.x - box.half.x - st.pos.x;
    CHECK_NEAR(front - kP.cg_to_front, 0.815, 0.01);
    CHECK_NEAR(-rear - kP.cg_to_rear(), 1.045, 0.01);
    CHECK_NEAR(box.center.y, st.pos.y, 1e-12);
    // Facing backwards, the box sits ahead of the CG in world x.
    const OBB flipped = s.car_box(CarState{.pos = {3.0, -2.0}, .yaw = kPi});
    CHECK_NEAR(flipped.center.x - 3.0, -kP.box_center_x, 1e-9);
    // The offset box is still clear of every obstacle and wall at spawn.
    const Garage& g = s.garage();
    CHECK(!deepest_contact(g, s.car_box(CarState{.pos = g.spawn_pos, .yaw = g.spawn_yaw})).hit);
}

TEST_CASE(collision, pillar_clearance_is_the_gap_to_the_nearest_pillar_face) {
    Garage g = scen::skidpad();
    g.obstacles.push_back({pillar_at({0.0, 0.0}), ObstacleKind::Pillar});
    g.obstacles.push_back({pillar_at({30.0, 0.0}), ObstacleKind::Pillar});
    // Nose 1.0 m short of the near pillar's face.
    CHECK_NEAR(pillar_clearance(g, car_at({-(kP.half_length + 0.45 + 1.0), 0.0}, 0.0)), 1.0, 1e-9);
    // Broadside, rotated a quarter turn: the gap is measured from the car's flank.
    CHECK_NEAR(pillar_clearance(g, car_at({0.0, kP.half_length + 0.45 + 0.6}, kPi / 2.0)), 0.6, 1e-9);
    // Corner to corner across the diagonal.
    const double d = 0.8 / std::sqrt(2.0);
    CHECK_NEAR(pillar_clearance(g, car_at({-(kP.half_length + 0.45 + d), kP.half_width + 0.45 + d}, 0.0)), 0.8,
               1e-9);
    // Overlapping reads zero; the far pillar never wins over the near one.
    CHECK(pillar_clearance(g, car_at({-kP.half_length, 0.0}, 0.0)) == 0.0);
    // Barriers and walls are not pillars; an empty garage has infinite room.
    Garage barrier_only = scen::skidpad();
    barrier_only.obstacles.push_back({OBB{{0.0, 0.0}, {1.0, 0.3}, 0.0}, ObstacleKind::Barrier});
    CHECK(std::isinf(pillar_clearance(barrier_only, car_at({-kP.half_length - 1.2, 0.0}, 0.0))));
}

TEST_CASE(collision, the_roof_deck_layout_is_consistent) {
    const Garage g = make_open_deck();
    CHECK(g.level == Level::OpenDeck);
    CHECK(g.open_air);
    CHECK(!g.surface_variation);
    CHECK(g.walls.size() == 4);
    CHECK(g.light_height > make_tokyo_garage().ceiling_height);  // above where the slab would be
    CHECK(g.ceiling_height > g.light_height);
    CHECK(is_clear(g, car_at(g.spawn_pos, g.spawn_yaw)));
    int pillars = 0;
    int barriers = 0;
    for (const Obstacle& o : g.obstacles) {
        for (const Vec2& p : o.box.corners()) {
            CHECK(p.x > g.min_x && p.x < g.max_x && p.y > g.min_y && p.y < g.max_y);
        }
        CHECK(!is_clear(g, car_at(o.box.center, 0.7)));
        (o.kind == ObstacleKind::Pillar ? pillars : barriers) += 1;
    }
    CHECK(pillars == 27);
    CHECK(barriers == 10);
    // Every lamp head stands on a lamp post, and every post carries one.
    CHECK(g.lights.size() == static_cast<std::size_t>(pillars));
    for (const Vec2& l : g.lights) {
        bool on_post = false;
        for (const Obstacle& o : g.obstacles) {
            on_post = on_post || (o.kind == ObstacleKind::Pillar && length(o.box.center - l) < 1e-9);
        }
        CHECK_MSG(on_post, "a lamp head floats free of any post");
    }
    // Warm heads line the outer parapets & wings; the median islands and central mast run cool.
    CHECK(g.light_tones.size() == g.lights.size());
    int warm = 0;
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const bool outer_ring = std::abs(g.lights[i].y) > 35.0 || std::abs(g.lights[i].x) > 34.0;
        CHECK(light_tone(g, i) == (outer_ring ? LightTone::Warm : LightTone::Cool));
        warm += light_tone(g, i) == LightTone::Warm ? 1 : 0;
    }
    CHECK(warm == 18);
    CHECK(light_tone(g, g.lights.size() + 3) == LightTone::Cool);  // past the end reads cool
    // The paint stays on the deck, and the drift ring circles the mast without touching it.
    for (const Marking& m : g.markings) {
        for (const Vec2& p : {m.a, m.b}) {
            CHECK(p.x > g.min_x && p.x < g.max_x && p.y > g.min_y && p.y < g.max_y);
        }
    }
    // A car can lap the mast on the ring: clear all the way round, and close to a post.
    for (int i = 0; i < 64; ++i) {
        const double a = 2.0 * kPi * static_cast<double>(i) / 64.0;
        const OBB box = car_at({8.0 * std::cos(a), 8.0 * std::sin(a)}, a + kPi / 2.0);
        CHECK_MSG(is_clear(g, box), "the drift ring runs into something");
        CHECK(pillar_clearance(g, box) < 8.0);
    }
}

TEST_CASE(collision, b2_tubes_run_cool_and_a_neon_sign_glows_on_the_north_wall) {
    const Garage g = make_tokyo_garage();
    REQUIRE(g.light_tones.size() == g.lights.size());
    int neon = 0;
    for (std::size_t i = 0; i < g.lights.size(); ++i) {
        const Vec2 l = g.lights[i];
        if (light_tone(g, i) == LightTone::Neon) {
            ++neon;
            // Against the north wall, inside it, over the bays and clear of every pillar.
            CHECK(l.y < g.max_y && g.max_y - l.y < 0.6);
            CHECK(l.x > -35.0 && l.x < 35.0);
        } else {
            CHECK(light_tone(g, i) == LightTone::Cool);
        }
    }
    CHECK(neon == 1);
    CHECK(light_tone(g, 13) == LightTone::Cool);  // the flickering tube is still a tube
}

TEST_CASE(collision, the_b2_spawn_sits_in_its_painted_box) {
    const Garage g = make_tokyo_garage();
    // Two yellow rails either side of the car and a closing line ahead of it.
    int rails = 0;
    bool front = false;
    for (const Marking& m : g.markings) {
        if (m.color != PaintColor::Yellow || m.arrow) continue;
        const bool along_x = std::abs(m.a.y - m.b.y) < 1e-9;
        if (along_x && std::min(m.a.x, m.b.x) < g.spawn_pos.x - 2.2 && std::max(m.a.x, m.b.x) > g.spawn_pos.x + 2.2 &&
            std::abs(std::abs(m.a.y - g.spawn_pos.y) - 1.4) < 1e-9) {
            ++rails;
        }
        if (!along_x && std::abs(m.a.x - m.b.x) < 1e-9 && m.a.x > g.spawn_pos.x + 2.2 && m.a.x < g.spawn_pos.x + 3.5 &&
            std::min(m.a.y, m.b.y) <= g.spawn_pos.y - 1.4 && std::max(m.a.y, m.b.y) >= g.spawn_pos.y + 1.4) {
            front = true;
        }
    }
    CHECK(rails == 2);
    CHECK(front);
}

TEST_CASE(collision, levels_cycle_and_build_their_own_layout) {
    CHECK(next_level(Level::TokyoB2) == Level::OpenDeck);
    CHECK(next_level(Level::OpenDeck) == Level::Practice);
    CHECK(next_level(Level::Slalom) == Level::TokyoB2);
    CHECK(next_level(Level::Count) == Level::TokyoB2);
    CHECK(make_garage(Level::TokyoB2).level == Level::TokyoB2);
    CHECK(!make_garage(Level::TokyoB2).open_air);
    CHECK(make_garage(Level::OpenDeck).level == Level::OpenDeck);
    CHECK(make_garage(Level::Count).level == Level::TokyoB2);  // out of range falls back
    CHECK(std::string(level_name(Level::TokyoB2)) != std::string(level_name(Level::OpenDeck)));
    // Building a level is deterministic: the same call gives the same world.
    const Garage a = make_open_deck();
    const Garage b = make_open_deck();
    REQUIRE(a.obstacles.size() == b.obstacles.size());
    for (std::size_t i = 0; i < a.obstacles.size(); ++i) {
        CHECK(a.obstacles[i].box.center.x == b.obstacles[i].box.center.x);
        CHECK(a.obstacles[i].box.center.y == b.obstacles[i].box.center.y);
    }
    // Defaults describe the covered B2 floor, so a hand-built test garage keeps its old lighting.
    const Garage plain{};
    CHECK(!plain.open_air);
    CHECK(plain.light_height == 2.70);
    CHECK(plain.light_power == 1.0);
}

TEST_CASE(collision, every_source_course_has_a_clear_spawn_and_its_own_layout) {
    struct Expected { Level level; int floor_index; std::size_t min_obstacles; bool outside; };
    constexpr Expected source_courses[]{
        {Level::Practice, 1, 40, false},
        {Level::Plaza, 2, 24, false},
        {Level::FigureEight, 3, 24, true},
        {Level::NightShift, 4, 20, true},
        {Level::Slalom, 5, 30, true},
    };
    const double expected_w = 2.0 * kTowerHalfX;
    const double expected_l = 2.0 * kTowerHalfY;
    double prev_z = make_tokyo_garage().base_z;
    Level level = next_level(Level::OpenDeck);
    for (const auto& expected : source_courses) {
        CHECK(level == expected.level);
        const Garage g = make_garage(level);
        CHECK(g.level == expected.level);
        CHECK(g.connected_tower);
        REQUIRE(g.tower != nullptr);
        CHECK(g.floor_index == expected.floor_index);
        CHECK(g.base_z > prev_z + 2.5);
        prev_z = g.base_z;
        CHECK(!g.open_air);
        CHECK((g.parapet_height > 0) == expected.outside);
        CHECK(g.ceiling_height > g.light_height);
        CHECK_NEAR(g.max_x - g.min_x, expected_w, 1e-9);
        CHECK_NEAR(g.max_y - g.min_y, expected_l, 1e-9);
        CHECK(g.obstacles.size() >= expected.min_obstacles);
        CHECK(g.walls.size() == 4);
        CHECK(g.light_tones.size() == g.lights.size());
        const Simulation s(VehicleParams{}, g);
        CHECK(is_clear(g, s.car_box(s.state())));
        CHECK_NEAR(s.state().pos_z, g.base_z, 1e-9);
        for (const Obstacle& o : g.obstacles) {
            CHECK(!is_clear(g, OBB{o.box.center, {0.1, 0.1}, 0.0}));
            for (Vec2 c : o.box.corners()) {
                CHECK(c.x > g.min_x && c.x < g.max_x && c.y > g.min_y && c.y < g.max_y);
            }
        }
        for (const Marking& m : g.markings) {
            CHECK(length(m.b - m.a) > 0.0);
            for (Vec2 p : {m.a, m.b}) {
                CHECK(p.x > g.min_x && p.x < g.max_x && p.y > g.min_y && p.y < g.max_y);
            }
        }
        level = next_level(level);
    }
    CHECK(level == Level::TokyoB2);
}

TEST_CASE(collision, connected_tower_stacks_all_seven_floors_and_six_ramps) {
    const auto tower = shared_parking_tower();
    REQUIRE(tower != nullptr);
    CHECK(tower->ramps.size() == 6u);
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        const Garage& fl = tower->floor(f);
        CHECK(fl.floor_index == f);
        CHECK(fl.connected_tower);
        CHECK_NEAR(fl.max_x - fl.min_x, 2.0 * kTowerHalfX, 1e-9);
        CHECK_NEAR(fl.max_y - fl.min_y, 2.0 * kTowerHalfY, 1e-9);
        if (f > 0) {
            const Garage& below = tower->floor(f - 1);
            CHECK_NEAR(fl.base_z, below.base_z + below.ceiling_height + kFloorSlabThickness, 1e-9);
        }
    }
    for (std::size_t i = 0; i < tower->ramps.size(); ++i) {
        const Ramp& r = tower->ramps[i];
        CHECK(r.lower_floor == static_cast<int>(i));
        CHECK(r.upper_floor == static_cast<int>(i + 1));
        CHECK(r.on_east == (i % 2 == 0));
        double z0 = 0.0, s0 = 0.0, z1 = 0.0, s1 = 0.0, zm = 0.0, sm = 0.0;
        r.sample(r.low_y, z0, s0);
        r.sample(r.high_y, z1, s1);
        r.sample(0.5 * (r.low_y + r.high_y), zm, sm);
        CHECK_NEAR(z0, r.low_z, 1e-9);
        CHECK_NEAR(z1, r.high_z, 1e-9);
        CHECK_NEAR(s0, 0.0, 1e-9);
        CHECK_NEAR(s1, 0.0, 1e-9);
        CHECK_NEAR(zm, 0.5 * (r.low_z + r.high_z), 1e-6);
        CHECK(std::abs(sm) > 0.05 && std::abs(sm) < 0.20);
        // Both ramp portal approaches are clear of obstacles on their respective floors.
        const double cx = 0.5 * (r.min_x + r.max_x);
        const double dir = (r.high_y > r.low_y) ? 1.0 : -1.0;
        CHECK(is_clear(tower->floor(r.lower_floor), car_at({cx, r.low_y - dir * 5.0}, dir * kPi * 0.5)));
        CHECK(is_clear(tower->floor(r.upper_floor), car_at({cx, r.high_y + dir * 5.0}, dir * kPi * 0.5)));
    }
}

TEST_CASE(collision, car_drives_up_all_six_ramps_from_b2_to_roof_and_back_down) {
    const auto tower = shared_parking_tower();
    Simulation sim(VehicleParams{}, make_tokyo_garage());
    REQUIRE(sim.state().floor_index == 0);
    CHECK_NEAR(sim.state().pos_z, 0.0, 1e-9);

    // Climb every ramp from B2F (floor 0) all the way up to Roof Deck (floor 6).
    for (int f = 0; f < ParkingTower::kFloorCount - 1; ++f) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(f)];
        const double cx = 0.5 * (r.min_x + r.max_x);
        const double dir = (r.high_y > r.low_y) ? 1.0 : -1.0;
        const double yaw = dir > 0.0 ? (kPi * 0.5) : (-kPi * 0.5);
        sim.set_floor(f, -1);
        CarState c = make_rest_state(sim.params(), {cx, r.low_y - dir * 6.0}, yaw);
        c.floor_index = f;
        c.ramp_index = -1;
        c.pos_z = tower->floor(f).base_z;
        c.vel = {0.0, dir * 14.0};
        c.wheel_omega.fill(14.0 / sim.params().wheel_radius);
        sim.set_state(c);

        bool saw_ramp = false;
        bool saw_positive_pitch = false;
        double prev_z = c.pos_z;
        for (int t = 0; t < static_cast<int>(5.0 * Simulation::kHz); ++t) {
            sim.step({.throttle = 0.85});
            const CarState& st = sim.state();
            if (st.ramp_index == f) saw_ramp = true;
            if (st.road_pitch > 0.04) saw_positive_pitch = true;
            CHECK(st.pos_z >= prev_z - 0.02);
            prev_z = st.pos_z;
            if (st.floor_index == f + 1 && st.ramp_index < 0) break;
        }
        CHECK_MSG(saw_ramp, "floor %d -> %d never entered ramp %d", f, f + 1, f);
        CHECK_MSG(saw_positive_pitch, "floor %d -> %d had no positive uphill pitch", f, f + 1);
        CHECK_MSG(sim.state().floor_index == f + 1, "expected floor %d, got %d", f + 1,
                  sim.state().floor_index);
        CHECK(sim.state().ramp_index == -1);
        CHECK_NEAR(sim.state().pos_z, tower->floor(f + 1).base_z, 0.02);
        CHECK(sim.garage().floor_index == f + 1);
    }

    // Descend back down from Roof Deck (floor 6) to 4F (floor 5).
    const Ramp& top = tower->ramps.back();
    const double cx = 0.5 * (top.min_x + top.max_x);
    const double dn_dir = (top.low_y > top.high_y) ? 1.0 : -1.0;
    const double dn_yaw = dn_dir > 0.0 ? (kPi * 0.5) : (-kPi * 0.5);
    sim.set_floor(6, -1);
    CarState desc = make_rest_state(sim.params(), {cx, top.high_y - dn_dir * 6.0}, dn_yaw);
    desc.floor_index = 6;
    desc.pos_z = tower->floor(6).base_z;
    desc.vel = {0.0, dn_dir * 14.0};
    desc.wheel_omega.fill(14.0 / sim.params().wheel_radius);
    sim.set_state(desc);
    bool saw_down_pitch = false;
    for (int t = 0; t < static_cast<int>(5.0 * Simulation::kHz); ++t) {
        sim.step({.throttle = 0.45});
        if (sim.state().road_pitch < -0.04) saw_down_pitch = true;
        if (sim.state().floor_index == 5 && sim.state().ramp_index < 0) break;
    }
    CHECK(saw_down_pitch);
    CHECK(sim.state().floor_index == 5);
    CHECK(sim.state().ramp_index == -1);
    CHECK_NEAR(sim.state().pos_z, tower->floor(5).base_z, 0.02);
}

TEST_CASE(collision, ramp_chute_walls_contain_car_and_closed_ends_block_drop) {
    const auto tower = shared_parking_tower();
    const Ramp& r0 = tower->ramps[0];
    Simulation sim(VehicleParams{}, make_tokyo_garage());
    sim.set_floor(0, 0);
    CarState c = make_rest_state(sim.params(), {0.5 * (r0.min_x + r0.max_x), 0.0}, 0.0);
    c.floor_index = 0;
    c.ramp_index = 0;
    c.vel = {20.0, 0.0};  // drive straight sideways into the East outer ramp chute wall
    sim.set_state(c);
    for (int t = 0; t < 180; ++t) {
        sim.step({.throttle = 0.5});
        const OBB box = sim.car_box(sim.state());
        CHECK(!deepest_contact_on_ramp(r0, box).hit);
        CHECK(sim.state().pos.x > r0.min_x && sim.state().pos.x < r0.max_x);
    }
    CHECK(sim.last_impact_impulse() >= 0.0);

    // Closed north end of B2F's East ramp gallery (y = +24) is blocked by a safety barrier so a
    // car on B2F cannot drive under the rising ramp slab.
    const Garage& b2 = tower->floor(0);
    CHECK(!is_clear(b2, car_at({0.5 * (r0.min_x + r0.max_x), r0.high_y}, kPi * 0.5)));
}

TEST_CASE(collision, random_driving_on_the_roof_deck_never_escapes) {
    Simulation s(VehicleParams{}, make_open_deck());
    scen::Lcg rng{};
    ControlInput in{};
    int impacts = 0;
    for (int i = 0; i < static_cast<int>(90.0 * Simulation::kHz); ++i) {
        if (i % 60 == 0) {
            in.throttle = rng.next01() < 0.75 ? 1.0 : 0.0;
            in.brake = rng.next01() < 0.1 ? 1.0 : 0.0;
            in.steer = std::round((rng.next01() - 0.5) * 2.0);
            in.handbrake = rng.next01() < 0.08 ? 1.0 : 0.0;
        }
        s.step(in);
        const CarState& c = s.state();
        REQUIRE(is_finite(c.pos));
        CHECK(max_penetration(s.garage(), s.car_box(c)) < 1e-6);
        CHECK(c.pos.x > s.garage().min_x && c.pos.x < s.garage().max_x);
        CHECK(c.pos.y > s.garage().min_y && c.pos.y < s.garage().max_y);
        if (s.last_impact_impulse() > 0.0) ++impacts;
    }
    CHECK(impacts > 0);
}

TEST_CASE(collision, wall_stops_a_120_mps_entry_and_recovers_each_outside_spawn) {
    Garage g = scen::skidpad();
    g.walls = {{{1, 0}, -10}, {{-1, 0}, -10}, {{0, 1}, -10}, {{0, -1}, -10}};
    Simulation sim(VehicleParams{}, g);
    CarState car = sim.state();
    car.pos = {2, 0};
    car.vel = {120, 0};
    sim.set_state(car);
    sim.step_dt({}, 0.10);
    CHECK(sim.state().vel.x < 0.0);
    CHECK(sim.last_impact_impulse() > 0.0);
    CHECK(is_clear(g, sim.car_box(sim.state())));
    for (const auto& wall : g.walls) {
        sim.reset();
        car = sim.state();
        car.pos = wall.normal * -10.15;
        sim.set_state(car);
        sim.step({});
        CHECK(is_clear(g, sim.car_box(sim.state())));
    }
}

TEST_CASE(collision, sweep_tests_the_rotating_car_corner_between_clear_poses) {
    Garage g = scen::skidpad();
    g.obstacles.push_back({{{1.40, 1.40}, {0.12, 0.12}, 0.0}, ObstacleKind::Pillar});
    Simulation swept(VehicleParams{}, g);
    Simulation unswept(VehicleParams{}, g);
    unswept.set_sweep_enabled(false);
    CarState car = swept.state();
    car.yaw_rate = 16.0;
    REQUIRE(is_clear(g, swept.car_box(car)));
    swept.set_state(car);
    unswept.set_state(car);
    swept.step_dt({}, 0.10);
    unswept.step_dt({}, 0.10);
    CHECK(unswept.last_impact_impulse() == 0.0);
    CHECK(swept.last_impact_impulse() > 0.0);
    CHECK(std::abs(swept.state().yaw_rate) < std::abs(unswept.state().yaw_rate));
    CHECK(is_clear(g, swept.car_box(swept.state())));
}

TEST_CASE(collision, seeded_run_links_real_pillars_and_keeps_objectives_reachable) {
    const auto classic = shared_parking_tower();
    // Seeds 405 and 464 used to pinch off the route to a Slalom pickup.
    for (std::uint64_t seed_index = 0; seed_index < 34; ++seed_index) {
        const std::uint64_t seed = seed_index < 32 ? seed_index : (seed_index == 32 ? 405 : 464);
        const auto tower = make_run_tower(seed);
        const auto replay = make_run_tower(seed);
        const auto other = make_run_tower(seed + 1);
        for (const Garage& g : tower->floors) {
            const int f = g.floor_index;
            REQUIRE(g.parking_tower() == tower.get());
            REQUIRE(g.obstacle_grid && g.obstacle_grid->matches(g.obstacles));
            CHECK(g.obstacles.size() <= 64);
            CHECK(g.obstacle_grid->pillar_indices.size() <= 512);
            const auto start = classic->floor(f).obstacles.size();
            REQUIRE(g.obstacles.size() == replay->floor(f).obstacles.size());
            int diagonal = 0, straight = 0;
            bool changed = g.obstacles.size() != other->floor(f).obstacles.size();
            for (auto i = start; i < g.obstacles.size(); ++i) {
                const Obstacle& o = g.obstacles[i];
                REQUIRE(o.kind == ObstacleKind::LinkWall);
                const OBB& wall = o.box;
                const auto& copy = replay->floor(f).obstacles[i].box;
                CHECK(wall.center == copy.center && wall.angle == copy.angle && wall.half == copy.half);
                changed = changed || wall.center != other->floor(f).obstacles[i].box.center;
                if (std::abs(std::sin(2.0 * wall.angle)) > 1e-6) ++diagonal;
                else ++straight;
                for (double sign : {-1.0, 1.0}) {
                    const Vec2 end = wall.center + heading_vec(wall.angle) * (sign * wall.half.x);
                    CHECK(std::any_of(g.obstacles.begin(), g.obstacles.end(), [&](const Obstacle& p) {
                        return p.kind == ObstacleKind::Pillar && length(p.box.center - end) < 1e-6;
                    }));
                }
                CHECK(!is_clear(g, {wall.center, {0.1, 0.1}, 0.0}));
                for (auto j = start; j < i; ++j) CHECK(!collide_obb_obb(wall, g.obstacles[j].box).hit);
            }
            CHECK_MSG(diagonal && straight && diagonal + straight >= 4 && changed,
                      "seed %u floor %d has %d diagonal, %d straight", unsigned(seed), f, diagonal, straight);

            Simulation sim(kP, make_garage(g.level, tower));
            sim.set_pickup_seed(seed);
            REQUIRE(sim.pickups().size() == kFloorPickupCount);
            CHECK(is_clear(g, sim.car_box(sim.state())));
            // Flood one-metre cells using the car's turning envelope. Include a
            // margin for travel between samples, then check capture range and portals.
            constexpr int width = 101, height = 89;
            std::array<bool, width * height> seen{};
            auto index = [](Vec2 p) { return static_cast<std::size_t>(p.x + 50 + (p.y + 44) * width); };
            std::vector<Vec2> reachable{g.spawn_pos};
            seen[index(g.spawn_pos)] = true;
            for (std::size_t n = 0; n < reachable.size(); ++n) {
                for (Vec2 dir : {Vec2{1, 0}, Vec2{-1, 0}, Vec2{0, 1}, Vec2{0, -1}}) {
                    const Vec2 p = reachable[n] + dir;
                    if (std::abs(p.x) > 47 || std::abs(p.y) > 41 || seen[index(p)]) continue;
                    seen[index(p)] = true;
                    if (is_clear(g, {p, {2.5, 2.5}, 0.0})) reachable.push_back(p);
                }
            }
            const auto near = [&](Vec2 target, double radius) {
                return std::any_of(reachable.begin(), reachable.end(),
                                   [&](Vec2 p) { return length_sq(target - p) <= radius * radius; });
            };
            for (const auto& pk : sim.pickups())
                CHECK_MSG(near(pk.pos, kPickupRadius), "seed %u floor %d pickup %.1f %.1f", unsigned(seed), f,
                          pk.pos.x, pk.pos.y);
            for (const auto& r : tower->ramps) {
                if (f == r.lower_floor) CHECK(near(r.lower_portal(), 1.0));
                if (f == r.upper_floor) CHECK(near(r.upper_portal(), 1.0));
            }
        }
    }
}

TEST_CASE(collision, direct_pillar_hit_is_terminal_even_without_a_live_combo) {
    Simulation sim(kP, single_pillar_garage());
    auto car = sim.state();
    car.vel = {14., 0.};
    car.wheel_omega.fill(14. / kP.wheel_radius);
    sim.set_state(car);
    for (unsigned tick = 0; tick < Simulation::kHz && !sim.score().crashed; ++tick) sim.step({});
    CHECK(sim.score().crashed);
    CHECK(!sim.score().combo_lost_to_impact);
    sim.reset();
    CHECK(!sim.score().crashed);
}
