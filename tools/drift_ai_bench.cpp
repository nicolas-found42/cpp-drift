// Headless, muted evaluator for the trained drift AI policy.
// Runs strictly through the legal 30 Hz 16-bit gamepad ControllerInput pipeline from genuine
// Simulation::reset() on every course (zero SDL, zero audio, zero window dependencies).
// Usage: drift_ai_bench [--weights FILE] [--seed N] [--seconds S] [--csv] [--baseline] [--trace-json COURSE_IDX]
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string_view>

#include <unordered_set>

#include "drift/drift_ai.hpp"
#include "drift/descent.hpp"

namespace {

using namespace drift;

// Simple legal-gamepad baseline driver (launches straight, initiates a left drift, and countersteers
// with proportional feedback toward a 32-degree slip angle) for before/after comparison.
AiEvalMetrics run_scripted_baseline(const Garage& garage, double duration_s) noexcept {
    Simulation sim(VehicleParams{}, garage);
    ControllerAdapter adapter{};
    AiEvalMetrics m{};

    const int total_ticks =
        std::max(1, static_cast<int>(std::llround(std::max(duration_s, 0.0) * Simulation::kHz)));
    int drift_ticks = 0;
    int clip_ticks = 0;
    int circle_ticks = 0;
    int zigzag_ticks = 0;
    int scrape_ticks = 0;
    double speed_sum = 0.0;
    double drift_beta_sum = 0.0;
    double min_x = sim.state().pos.x, max_x = sim.state().pos.x;
    double min_y = sim.state().pos.y, max_y = sim.state().pos.y;
    std::uint32_t floor_mask = 1u << static_cast<unsigned>(std::clamp(sim.state().floor_index, 0, 15));
    int prev_floor = sim.state().floor_index;
    std::unordered_set<std::int64_t> cells;
    auto cell_key = [](int fl, Vec2 p) noexcept -> std::int64_t {
        const auto cx = static_cast<std::int64_t>(std::floor(p.x / 10.0));
        const auto cy = static_cast<std::int64_t>(std::floor(p.y / 10.0));
        return (static_cast<std::int64_t>(fl) << 40) ^ ((cx & 0xFFFFFLL) << 20) ^ (cy & 0xFFFFFLL);
    };
    cells.insert(cell_key(sim.state().floor_index, sim.state().pos));
    ControlInput held{};

    for (int t = 0; t < total_ticks; ++t) {
        if (t % kAiControlSubsteps == 0) {
            const CarState& st = sim.state();
            const double beta_deg = body_slip_angle(st) * (180.0 / kPi);
            const double spd = length(st.vel);
            ControllerInput pad{};
            pad.right_trigger = 32767;
            if (spd > 8.0 && std::abs(beta_deg) < 15.0) {
                // Initiate left drift with stick left (negative axis).
                pad.left_stick_x = -32767;
            } else if (spd > 4.5) {
                const double err = beta_deg - (-32.0);
                const double steer = std::clamp(0.06 * err - 0.20 * st.yaw_rate, -1.0, 1.0);
                pad.left_stick_x = static_cast<std::int16_t>(std::lround(-steer * 32767.0));
            }
            held = adapter.to_control_input(pad);
        } else {
            held.shift = 0;
        }

        sim.step(held);
        const DriftScore& sc = sim.score();
        const CarState& st = sim.state();
        speed_sum += length(st.vel);
        min_x = std::min(min_x, st.pos.x);
        max_x = std::max(max_x, st.pos.x);
        min_y = std::min(min_y, st.pos.y);
        max_y = std::max(max_y, st.pos.y);
        if (st.floor_index != prev_floor) {
            ++m.floor_changes;
            prev_floor = st.floor_index;
        }
        floor_mask |= 1u << static_cast<unsigned>(std::clamp(st.floor_index, 0, 15));
        if ((t & 31) == 0) cells.insert(cell_key(st.floor_index, st.pos));
        if (st.gear > m.max_gear) m.max_gear = st.gear;
        if (sc.multiplier > m.max_multiplier) m.max_multiplier = sc.multiplier;
        if (sc.links > m.links) m.links = sc.links;
        if (sc.combo > m.best_combo) m.best_combo = sc.combo;
        if (sc.best_combo > m.best_combo) m.best_combo = sc.best_combo;
        if (sc.drifting) {
            ++drift_ticks;
            drift_beta_sum += sc.angle_deg;
        }
        if (sc.near_pillar) ++clip_ticks;
        if (sc.circling) ++circle_ticks;
        if (sc.zigzagging) ++zigzag_ticks;
        if (sc.scraping) ++scrape_ticks;
        if (sc.crashed) {
            ++m.impacts;
            break;
        }
        m.banked_score = sc.total;
    }

    const DriftScore& final_sc = sim.score();
    m.banked_score = final_sc.total;
    m.final_combo = final_sc.combo;
    m.total_score = final_sc.total + final_sc.combo;
    m.best_combo = std::max({m.best_combo, final_sc.best_combo, final_sc.combo});
    const double actual_s = static_cast<double>(total_ticks) * Simulation::kDt;
    m.points_per_second = (actual_s > 0.0) ? (m.total_score / actual_s) : 0.0;
    m.drift_fraction = static_cast<double>(drift_ticks) / static_cast<double>(total_ticks);
    m.clip_fraction = static_cast<double>(clip_ticks) / static_cast<double>(total_ticks);
    m.circle_fraction = static_cast<double>(circle_ticks) / static_cast<double>(total_ticks);
    m.zigzag_fraction = static_cast<double>(zigzag_ticks) / static_cast<double>(total_ticks);
    m.scrape_fraction = static_cast<double>(scrape_ticks) / static_cast<double>(total_ticks);
    m.rapid_flips = final_sc.rapid_flips;
    m.mean_speed_ms = speed_sum / static_cast<double>(total_ticks);
    m.mean_beta_deg = (drift_ticks > 0) ? (drift_beta_sum / static_cast<double>(drift_ticks)) : 0.0;
    m.spatial_span_m = std::hypot(max_x - min_x, max_y - min_y);
    m.unique_cells = static_cast<int>(cells.size());
    int fl_cnt = 0;
    for (unsigned b = 0; b < 16; ++b) {
        if ((floor_mask & (1u << b)) != 0u) ++fl_cnt;
    }
    m.floors_visited = std::max(1, fl_cnt);
    return m;
}

double measure_inference_us(const PolicyWeights& w, const DriverSetup& setup) noexcept {
    Simulation sim(apply_driver_setup(VehicleParams{}, setup), make_tokyo_garage());
    DriftAiDriver drv(w, setup);
    constexpr int kIters = 10'000;
    const auto t0 = std::chrono::steady_clock::now();
    volatile std::int16_t sink = 0;
    for (int i = 0; i < kIters; ++i) {
        const ControllerInput pad = drv.sample_controller(sim);
        sink = pad.left_stick_x;
    }
    (void)sink;
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return us / static_cast<double>(kIters);
}

void emit_trace_json(const PolicyWeights& policy, const DriverSetup& setup, int course_idx,
                     double seconds, const std::shared_ptr<const ParkingTower>& tower) {
    const auto n_levels = static_cast<int>(Level::Count);
    const Level lv = static_cast<Level>(std::clamp(course_idx, 0, n_levels - 1));
    std::printf("{\"half_x\":%.1f,\"half_y\":%.1f,\"course_idx\":%d,\"actor_params\":%zu,"
                "\"obs_dim\":%zu,\"setup\":{\"camera\":\"%s\",\"diff\":\"%s\",\"engine\":\"%s\","
                "\"trans\":\"%s\"},\"floors\":[",
                kTowerHalfX, kTowerHalfY, static_cast<int>(lv), kAiParamCount, kAiObsDim,
                camera_mode_name(setup.camera_mode), diff_name(setup.diff_type),
                engine_map_name(setup.engine_map),
                setup.manual_transmission ? "MANUAL" : "AUTO");
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        const Garage& fl = tower->floor(f);
        if (f > 0) std::printf(",");
        std::printf("{\"idx\":%d,\"code\":\"%s\",\"name\":\"%s\",\"pillars\":[",
                    f, floor_code(fl.level), level_name(fl.level));
        bool fp = true;
        for (const Obstacle& o : fl.obstacles) {
            if (o.kind != ObstacleKind::Pillar) continue;
            if (!fp) std::printf(",");
            fp = false;
            std::printf("[%.1f,%.1f]", o.box.center.x, o.box.center.y);
        }
        std::printf("],\"links\":[");
        bool first_link = true;
        for (const Obstacle& o : fl.obstacles) {
            if (o.kind != ObstacleKind::LinkWall) continue;
            if (!first_link) std::printf(",");
            first_link = false;
            const Vec2 d = heading_vec(o.box.angle) * o.box.half.x;
            std::printf("[%.2f,%.2f,%.2f,%.2f]", o.box.center.x - d.x, o.box.center.y - d.y,
                        o.box.center.x + d.x, o.box.center.y + d.y);
        }
        std::printf("]}");
    }
    std::printf("],\"ramps\":[");
    for (std::size_t i = 0; i < tower->ramps.size(); ++i) {
        const Ramp& r = tower->ramps[i];
        if (i > 0) std::printf(",");
        std::printf("{\"lo\":%d,\"hi\":%d,\"east\":%s,\"min_x\":%.1f,\"max_x\":%.1f,"
                    "\"low_y\":%.1f,\"high_y\":%.1f}",
                    r.lower_floor, r.upper_floor, r.on_east ? "true" : "false",
                    r.min_x, r.max_x, r.low_y, r.high_y);
    }
    std::printf("],\"courses\":[");
    for (int i = 0; i < n_levels; ++i) {
        const Level clv = static_cast<Level>(i);
        const AiEvalMetrics m =
            evaluate_policy_headless(policy, make_garage(clv, tower), seconds, VehicleParams{}, setup);
        if (i > 0) std::printf(",");
        std::printf(
            "{\"idx\":%d,\"code\":\"%s\",\"name\":\"%s\",\"score\":%.0f,\"pts_s\":%.1f,"
            "\"mult\":%.1f,\"drift\":%.1f,\"clip\":%.1f,\"circ\":%.1f,\"zz\":%.1f,\"flips\":%d,"
            "\"kmh\":%.1f,\"beta\":%.1f,\"cells\":%d,\"flrs\":%d,\"fchg\":%d,\"links\":%d,"
            "\"imp\":%d,\"gear\":%d,\"jitr\":%.3f,\"raw_jitr\":%.3f,"
            "\"th_rms\":%.3f,\"br_rms\":%.3f,\"th_rev\":%.2f,\"hb_tog\":%.2f,\"ped_ovl\":%.4f}",
            i, floor_code(clv), level_name(clv), m.total_score, m.points_per_second,
            m.max_multiplier, m.drift_fraction * 100.0, m.clip_fraction * 100.0,
            m.circle_fraction * 100.0, m.zigzag_fraction * 100.0, m.rapid_flips,
            m.mean_speed_ms * 3.6, m.mean_beta_deg, m.unique_cells, m.floors_visited,
            m.floor_changes, m.links, m.impacts, m.max_gear, m.steer_rms_dt,
            m.raw_steer_rms_dt, m.throttle_rms_dt, m.brake_rms_dt,
            m.throttle_reversals_per_s, m.handbrake_toggles_per_s,
            m.throttle_brake_overlap_fraction);
    }
    std::printf("],\"trace\":[");
    Simulation sim(apply_driver_setup(VehicleParams{}, setup), make_garage(lv, tower));
    DriftAiDriver drv(policy, setup);
    const int total_ticks = static_cast<int>(std::llround(seconds * Simulation::kHz));
    constexpr int kSampleEvery = 16;  // 240 / 16 = 15 Hz smooth live playback
    bool first = true;
    for (int t = 0; t < total_ticks; ++t) {
        const ControlInput in = drv.next_control(sim);
        sim.step(in);
        if (sim.score().crashed) break;
        if (t % kSampleEvery != 0) continue;
        const CarState& st = sim.state();
        const DriftScore& sc = sim.score();
        const ControllerInput pad = drv.last_controller();
        const ControllerInput raw_pad = drv.last_raw_controller();
        const CameraView cv = drv.last_camera_view();
        const VehicleParams& vp = sim.params();
        const double v_long = local_velocity(st).x;
        const double rear_v = 0.5 * (st.wheel_omega[RL] + st.wheel_omega[RR]) * vp.wheel_radius;
        const double wsp_kmh = std::max(0.0, (rear_v - v_long) * 3.6);
        const double fl_s_deg = 0.5 * (st.front_steer[FL] + st.front_steer[FR]) * (180.0 / kPi);
        const double load_sum = std::max(st.load[FL] + st.load[FR] + st.load[RL] + st.load[RR], 1.0);
        const double grace_d = (st.ramp_index >= 0) ? kRampGraceSeconds : 1.2;
        const double mu_cur = surface_grip_at(sim.garage(), st.pos);
        if (!first) std::printf(",");
        first = false;
        std::printf(
            "{\"t\":%.2f,\"x\":%.1f,\"y\":%.1f,\"fl\":%d,\"rmp\":%d,\"yaw\":%.2f,\"kmh\":%.1f,"
            "\"rpm\":%.0f,\"g\":%d,\"bst\":%.2f,\"beta\":%.1f,\"st\":%.2f,\"th\":%.2f,\"br\":%.2f,"
            "\"hb\":%d,\"rst\":%.2f,\"rth\":%.2f,\"rbr\":%.2f,\"rhb\":%d,"
            "\"rsx\":%.2f,\"rsy\":%.2f,\"ce\":[%.1f,%.1f,%.2f],\"ck\":[%.1f,%.1f,%.2f],"
            "\"cfov\":%.2f,\"cyaw\":%.1f,\"czm\":%.2f,\"cm\":\"%s\","
            "\"u\":[%.2f,%.2f,%.2f,%.2f],\"ax\":%.2f,\"ay\":%.2f,\"cmb\":%.0f,"
            "\"tot\":%.0f,\"m\":%.1f,\"dr\":%d,\"cl\":%d,\"ci\":%d,\"zz\":%d,\"fc\":%d,\"vm\":%u,"
            "\"fl_s\":%.1f,\"wsp\":%.1f,\"sat\":%.1f,\"dlk\":%.0f,\"mu\":%.2f,"
            "\"wl\":[%.0f,%.0f,%.0f,%.0f],\"sa\":[%.1f,%.1f,%.1f,%.1f],"
            "\"df\":[%.1f,%.1f,%.1f,%.1f],\"zzh\":%.2f,\"sth\":%.2f,\"igr\":%.2f,\"flp\":%d}",
            static_cast<double>(t) * Simulation::kDt, st.pos.x, st.pos.y, st.floor_index,
            st.ramp_index, st.yaw, length(st.vel) * 3.6, st.engine_rpm, st.gear, st.boost,
            body_slip_angle(st) * (180.0 / kPi),
            static_cast<double>(pad.left_stick_x) / 32767.0,
            static_cast<double>(pad.right_trigger) / 32767.0,
            static_cast<double>(pad.left_trigger) / 32767.0, pad.button_a ? 1 : 0,
            static_cast<double>(raw_pad.left_stick_x) / 32767.0,
            static_cast<double>(raw_pad.right_trigger) / 32767.0,
            static_cast<double>(raw_pad.left_trigger) / 32767.0, raw_pad.button_a ? 1 : 0,
            static_cast<double>(pad.right_stick_x) / 32767.0,
            static_cast<double>(pad.right_stick_y) / 32767.0,
            static_cast<double>(cv.eye.x), static_cast<double>(cv.eye.y), static_cast<double>(cv.eye.z),
            static_cast<double>(cv.look.x), static_cast<double>(cv.look.y), static_cast<double>(cv.look.z),
            static_cast<double>(cv.fov_y), static_cast<double>(cv.look_yaw) * (180.0 / kPi),
            static_cast<double>(cv.zoom), camera_mode_name(cv.mode),
            st.utilization[FL], st.utilization[FR], st.utilization[RL], st.utilization[RR],
            st.accel_long / 9.81, st.accel_lat / 9.81, sc.combo, sc.total, sc.multiplier,
            sc.drifting ? 1 : 0, sc.near_pillar ? 1 : 0, sc.circling ? 1 : 0,
            sc.zigzagging ? 1 : 0, sc.floor_changes,
            static_cast<unsigned>(sc.visited_floors_mask), fl_s_deg, wsp_kmh, st.sat_nm,
            st.diff_lock_nm, mu_cur, (st.load[FL] / load_sum) * 100.0,
            (st.load[FR] / load_sum) * 100.0, (st.load[RL] / load_sum) * 100.0,
            (st.load[RR] / load_sum) * 100.0,
            st.slip_angle[FL] * (180.0 / kPi), st.slip_angle[FR] * (180.0 / kPi),
            st.slip_angle[RL] * (180.0 / kPi), st.slip_angle[RR] * (180.0 / kPi),
            st.tire_deflection_y[FL] * 1000.0, st.tire_deflection_y[FR] * 1000.0,
            st.tire_deflection_y[RL] * 1000.0, st.tire_deflection_y[RR] * 1000.0,
            sc.zigzag_heat, sc.stale_heat, std::clamp(sc.idle_time / grace_d, 0.0, 1.0),
            sc.rapid_flips);
    }
    std::printf("]}\n");
}

void emit_telemetry_csv(const PolicyWeights& policy, const DriverSetup& setup, int course_idx,
                        double seconds, int hz, const char* path,
                        const std::shared_ptr<const ParkingTower>& tower) {
    FILE* fp = std::fopen(path, "w");
    if (!fp) {
        std::fprintf(stderr, "failed to open telemetry CSV: %s\n", path);
        std::exit(1);
    }
    const auto n_levels = static_cast<int>(Level::Count);
    const Level lv = static_cast<Level>(std::clamp(course_idx, 0, n_levels - 1));
    Simulation sim(apply_driver_setup(VehicleParams{}, setup), make_garage(lv, tower));
    DriftAiDriver drv(policy, setup);
    const int sim_hz = static_cast<int>(Simulation::kHz);
    const int step_every = std::max(1, sim_hz / std::clamp(hz, 1, sim_hz));
    const int total_ticks = static_cast<int>(std::llround(seconds * Simulation::kHz));

    std::fprintf(
        fp,
        "t,x,y,z,floor,ramp,yaw_deg,speed_kmh,v_long_ms,v_lat_ms,beta_deg,yaw_rate_rads,"
        "rpm,clutch_rpm,clutch_engage,gear,boost_psi,limiter,throttle,brake,handbrake,stick_x,"
        "steer_fl_deg,steer_fr_deg,sat_nm,diff_lock_nm,rear_wheelspin_kmh,"
        "ax_g,ay_g,inst_ay_g,ax_rate,ay_rate,road_pitch_deg,road_roll_deg,"
        "u_fl,u_fr,u_rl,u_rr,load_fl_n,load_fr_n,load_rl_n,load_rr_n,"
        "sa_fl_deg,sa_fr_deg,sa_rl_deg,sa_rr_deg,sr_fl,sr_fr,sr_rl,sr_rr,"
        "defl_fl_mm,defl_fr_mm,defl_rl_mm,defl_rr_mm,mu_fl,mu_fr,mu_rl,mu_rr,"
        "combo,total,mult,drifting,pillar_clip,circling,zigzagging,stale_heat,zigzag_heat,"
        "idle_grace,rapid_flips,floor_changes,links,raw_stick_x,raw_throttle,raw_brake,"
        "raw_handbrake\n");

    for (int t = 0; t < total_ticks; ++t) {
        const ControlInput in = drv.next_control(sim);
        sim.step(in);
        if (sim.score().crashed) break;
        if (t % step_every != 0) continue;
        const CarState& st = sim.state();
        const DriftScore& sc = sim.score();
        const ControllerInput pad = drv.last_controller();
        const ControllerInput raw_pad = drv.last_raw_controller();
        const VehicleParams& vp = sim.params();
        const Vec2 vl = local_velocity(st);
        const double rear_v = 0.5 * (st.wheel_omega[RL] + st.wheel_omega[RR]) * vp.wheel_radius;
        const double wsp_kmh = std::max(0.0, (rear_v - vl.x) * 3.6);
        const double grace_d = (st.ramp_index >= 0) ? kRampGraceSeconds : 1.2;
        std::array<double, kWheelCount> mu_w{};
        for (std::size_t w = 0; w < kWheelCount; ++w) {
            const Vec2 wp = st.pos + rotate(vp.wheel_offset(w), st.yaw);
            mu_w[w] = surface_grip_at(sim.garage(), wp);
        }
        constexpr double kRad2Deg = 180.0 / kPi;
        std::fprintf(
            fp,
            "%.4f,%.3f,%.3f,%.3f,%d,%d,%.2f,%.2f,%.3f,%.3f,%.2f,%.3f,"
            "%.1f,%.1f,%.3f,%d,%.2f,%d,%.3f,%.3f,%.3f,%.3f,"
            "%.2f,%.2f,%.2f,%.1f,%.2f,"
            "%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,"
            "%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f,"
            "%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,"
            "%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,"
            "%.1f,%.1f,%.1f,%d,%d,%d,%d,%.3f,%.3f,%.3f,%d,%d,%d,"
            "%.3f,%.3f,%.3f,%d\n",
            static_cast<double>(t) * Simulation::kDt, st.pos.x, st.pos.y, st.pos_z,
            st.floor_index, st.ramp_index, st.yaw * kRad2Deg, length(st.vel) * 3.6, vl.x, vl.y,
            body_slip_angle(st) * kRad2Deg, st.yaw_rate, st.engine_rpm, st.clutch_rpm,
            st.clutch_engage, st.gear, st.boost * 10.0, st.limiter_cut_timer > 0.0 ? 1 : 0,
            st.throttle, st.brake, st.handbrake, static_cast<double>(pad.left_stick_x) / 32767.0,
            st.front_steer[FL] * kRad2Deg, st.front_steer[FR] * kRad2Deg, st.sat_nm,
            st.diff_lock_nm, wsp_kmh, st.accel_long / 9.81, st.accel_lat / 9.81,
            st.inst_accel_lat / 9.81, st.accel_long_rate, st.accel_lat_rate,
            st.road_pitch * kRad2Deg, st.road_roll * kRad2Deg, st.utilization[FL],
            st.utilization[FR], st.utilization[RL], st.utilization[RR], st.load[FL], st.load[FR],
            st.load[RL], st.load[RR], st.slip_angle[FL] * kRad2Deg, st.slip_angle[FR] * kRad2Deg,
            st.slip_angle[RL] * kRad2Deg, st.slip_angle[RR] * kRad2Deg, st.slip_ratio[FL],
            st.slip_ratio[FR], st.slip_ratio[RL], st.slip_ratio[RR],
            st.tire_deflection_y[FL] * 1000.0, st.tire_deflection_y[FR] * 1000.0,
            st.tire_deflection_y[RL] * 1000.0, st.tire_deflection_y[RR] * 1000.0, mu_w[FL],
            mu_w[FR], mu_w[RL], mu_w[RR], sc.combo, sc.total, sc.multiplier, sc.drifting ? 1 : 0,
            sc.near_pillar ? 1 : 0, sc.circling ? 1 : 0, sc.zigzagging ? 1 : 0, sc.stale_heat,
            sc.zigzag_heat, std::clamp(sc.idle_time / grace_d, 0.0, 1.0), sc.rapid_flips,
            sc.floor_changes, sc.links,
            static_cast<double>(raw_pad.left_stick_x) / 32767.0,
            static_cast<double>(raw_pad.right_trigger) / 32767.0,
            static_cast<double>(raw_pad.left_trigger) / 32767.0, raw_pad.button_a ? 1 : 0);
    }
    std::fclose(fp);
    std::printf("Wrote 75-channel telemetry CSV (%d Hz, %.0fs) to %s\n",
                sim_hz / step_every, seconds, path);
}

// Play every planned command on a fresh live simulation. Search results
// alone never count as passes, and a failed plan is a failed trial.
int run_descent(std::uint64_t seed, double limit, bool csv) {
    Simulation sim(apply_driver_setup(VehicleParams{}, pretrained_drift_setup()),
                   make_garage(Level::OpenDeck, make_run_tower(seed)));
    sim.set_pickup_seed(seed);
    DescentDriver driver;
    const auto start = std::chrono::steady_clock::now();
    const bool planned = driver.plan(sim);
    const auto planning = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    AiDescentProgress run(sim.state().floor_index);
    unsigned scrapes = 0, drifting = 0;
    const auto seconds = [&] { return static_cast<double>(sim.ticks()) * Simulation::kDt; };
    while (planned && !driver.exhausted() && !run.complete && (limit == 0.0 || seconds() < limit)) {
        const int from = sim.state().floor_index;
        sim.step(driver.next_control());
        const auto& sc = sim.score();
        if (sc.crashed) break;
        if (sc.scraping) ++scrapes;
        if (sc.drifting) ++drifting;
        run.observe(from, sim.state().floor_index, sc);
        if (sc.gate_banked_this_tick && !csv)
            std::printf("%6.2fs  %s -> %s   pickups %2d   banked %7.0f   total %7.0f\n",
                        seconds(), floor_code(level_for_floor_index(from)), floor_code(sim.garage().level),
                        sc.total_pickups_collected, sc.last_gate_bank, sc.total);
    }
    const auto& sc = sim.score();
    const bool passed = run.complete && !sc.crashed && sc.early_ramp_entries == 0 &&
                        sc.floors_cleared == ParkingTower::kFloorCount - 1 &&
                        sc.total_pickups_collected == (ParkingTower::kFloorCount - 1) * kFloorPickupCount;
    const double drift_pct = 100.0 * drifting / static_cast<double>(std::max<std::uint64_t>(sim.ticks(), 1));
    if (csv) {
        std::puts("seed,planned,completed,floor,pickups,banks,early,scrape_ticks,crashed,seconds,planning_s,drift_pct,score");
        std::printf("%llu,%d,%d,%d,%d,%d,%d,%u,%d,%.3f,%.3f,%.2f,%.1f\n",
                    static_cast<unsigned long long>(seed), planned, passed, sim.state().floor_index,
                    sc.total_pickups_collected, sc.floors_cleared, sc.early_ramp_entries, scrapes,
                    sc.crashed, seconds(), planning, drift_pct, sc.total);
    } else {
        std::printf("Map-assisted descent  seed %llu  planning %.2fs  driving %.2fs  drift %.1f%%\n"
                    "Banks %d  early %d  scrape ticks %u  crashes %d  %s\n",
                    static_cast<unsigned long long>(seed), planning, seconds(), drift_pct, sc.floors_cleared,
                    sc.early_ramp_entries, scrapes, sc.crashed, passed ? "PASS" : planned ? "FAIL" : "NO ROUTE");
    }
    return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    double seconds = 60.0;
    const char* weights_path = nullptr;
    auto tower = shared_parking_tower();
    bool csv = false;
    bool descent = false, timed = false;
    std::uint64_t seed = 2027;
    bool show_baseline = false;
    int trace_course = -1;
    int telem_course = 0;
    int telem_hz = 60;
    const char* telem_csv_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--weights" && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (a == "--seed" && i + 1 < argc) {
            const std::string_view value = argv[++i];
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, seed);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                std::fprintf(stderr, "--seed requires an unsigned integer\n");
                return 2;
            }
            tower = make_run_tower(seed);
        } else if (a == "--descent") {
            descent = true;
        } else if (a == "--csv") {
            csv = true;
        } else if (a == "--baseline") {
            show_baseline = true;
        } else if (a == "--seconds" && i + 1 < argc) {
            timed = true;
            seconds = std::atof(argv[++i]);
        } else if (a == "--trace-json" && i + 1 < argc) {
            trace_course = std::atoi(argv[++i]);
        } else if (a == "--telemetry-csv" && i + 1 < argc) {
            telem_csv_path = argv[++i];
        } else if (a == "--telemetry-course" && i + 1 < argc) {
            telem_course = std::atoi(argv[++i]);
        } else if (a == "--telemetry-hz" && i + 1 < argc) {
            telem_hz = std::atoi(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--descent | --weights FILE] [--seed N] [--seconds S] [--csv] [--baseline] [--trace-json COURSE_IDX] "
                        "[--telemetry-csv PATH] [--telemetry-course IDX] [--telemetry-hz HZ]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "usage: %s [--descent | --weights FILE] [--seed N] [--seconds S] [--csv] [--baseline] [--trace-json COURSE_IDX] "
                                 "[--telemetry-csv PATH] [--telemetry-course IDX] [--telemetry-hz HZ]\n",
                         argv[0]);
            return 2;
        }
    }
    if (!(seconds > 0.0) || !std::isfinite(seconds)) {
        std::fprintf(stderr, "--seconds must be positive\n");
        return 2;
    }

    if (descent) {
        if (weights_path || show_baseline || trace_course >= 0 || telem_csv_path) {
            std::fprintf(stderr, "--descent accepts only --seed, --seconds and --csv\n");
            return 2;
        }
        return run_descent(seed, timed ? seconds : 0.0, csv);
    }
    std::unique_ptr<PolicyWeights> loaded;
    if (weights_path) {
        loaded = std::make_unique<PolicyWeights>();
        std::ifstream file(weights_path, std::ios::binary);
        auto& values = loaded->data;
        const auto bytes = static_cast<std::streamsize>(values.size() * sizeof(float));
        if (!file.read(reinterpret_cast<char*>(values.data()), bytes) ||
            file.peek() != std::char_traits<char>::eof() ||
            !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) {
            std::fprintf(stderr, "Invalid policy file %s\n", weights_path);
            return 2;
        }
    }
    const PolicyWeights& policy = loaded ? *loaded : pretrained_drift_policy();
    const DriverSetup& setup = pretrained_drift_setup();
    if (telem_csv_path != nullptr) {
        emit_telemetry_csv(policy, setup, telem_course, seconds, telem_hz, telem_csv_path, tower);
        return 0;
    }
    if (trace_course >= 0) {
        emit_trace_json(policy, setup, trace_course, seconds, tower);
        return 0;
    }
    const auto n_levels = static_cast<std::size_t>(Level::Count);

    if (csv) {
        std::printf("policy,course,seconds,score,points_per_s,max_mult,drift_pct,clip_pct,"
                    "circle_pct,zigzag_pct,rapid_flips,mean_kmh,mean_beta_deg,cells,span_m,"
                    "floors,links,impacts,shifts,max_gear,jitr,raw_jitr,th_rms,br_rms,th_rev,hb_tog,"
                    "ped_ovl,pickups,banks,banked_descents,early_ramps,stationary_pct,"
                    "recovery_attempts,recoveries,completed_descent\n");
    } else {
        const double infer_us = measure_inference_us(policy, setup);
        std::printf("RX-7 Drift AI Headless Benchmark (%.0fs, 30 Hz player-camera gamepad [%s, %s, %s, %s], %zu params, "
                    "%.2f us/decision)\n\n",
                    seconds, camera_mode_name(setup.camera_mode), diff_name(setup.diff_type),
                    engine_map_name(setup.engine_map),
                    setup.manual_transmission ? "MANUAL" : "AUTO", kAiParamCount, infer_us);
        std::printf("%-14s %8s %7s %5s %5s %5s %5s %5s %5s %6s %6s %5s %4s %4s %4s %4s %5s\n", "COURSE",
                    "SCORE", "PTS/S", "MULT", "DRIFT", "CLIP", "CIRC", "ZZ", "FLIPS", "KM/H",
                    "BETA", "CELLS", "FLRS", "PKUP", "CLR", "IMP", "JITR");
    }

    double sum_pps = 0.0;
    double sum_circ = 0.0;
    double sum_zz = 0.0;
    double sum_cells = 0.0;
    double sum_jitr = 0.0;
    double sum_raw_jitr = 0.0;
    double sum_th_rms = 0.0;
    double sum_th_rev = 0.0;
    double sum_hb_tog = 0.0;
    double sum_ovl = 0.0;
    int total_flips = 0;
    int total_impacts = 0;
    int total_pickups = 0;
    int total_cleared = 0;
    int total_early = 0;
    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m =
            evaluate_policy_headless(policy, make_garage(lv, tower), seconds, VehicleParams{}, setup);
        sum_pps += m.points_per_second;
        sum_circ += m.circle_fraction;
        sum_zz += m.zigzag_fraction;
        sum_cells += static_cast<double>(m.unique_cells);
        sum_jitr += m.steer_rms_dt;
        sum_raw_jitr += m.raw_steer_rms_dt;
        sum_th_rms += m.throttle_rms_dt;
        sum_th_rev += m.throttle_reversals_per_s;
        sum_hb_tog += m.handbrake_toggles_per_s;
        sum_ovl += m.throttle_brake_overlap_fraction;
        total_flips += m.rapid_flips;
        total_impacts += m.impacts;
        total_pickups += m.pickups_collected;
        total_cleared += m.floors_cleared;
        total_early += m.early_ramp_entries;
        if (csv) {
            std::printf("trained,%s,%.1f,%.1f,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%.1f,%.1f,%d,%.1f,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.4f,"
                        "%d,%d,%d,%d,%.2f,%d,%d,%d\n",
                        level_name(lv), seconds, m.total_score, m.points_per_second,
                        m.max_multiplier, m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                        m.circle_fraction * 100.0, m.zigzag_fraction * 100.0, m.rapid_flips,
                        m.mean_speed_ms * 3.6, m.mean_beta_deg, m.unique_cells, m.spatial_span_m,
                        m.floors_visited, m.links, m.impacts, m.shifts, m.max_gear,
                        m.steer_rms_dt, m.raw_steer_rms_dt, m.throttle_rms_dt, m.brake_rms_dt,
                        m.throttle_reversals_per_s, m.handbrake_toggles_per_s,
                        m.throttle_brake_overlap_fraction, m.pickups_collected, m.floors_cleared,
                        m.banked_descents, m.early_ramp_entries, m.stationary_fraction * 100.0,
                        m.recovery_attempts, m.recoveries, static_cast<int>(m.completed_descent));
        } else {
            std::printf("%-14s %8.0f %7.1f %4.1fx %4.0f%% %4.0f%% %4.0f%% %4.0f%% %5d %6.1f %5.1f° %5d %4d %4d %4d %4d %5.3f\n",
                        level_name(lv), m.total_score, m.points_per_second, m.max_multiplier,
                        m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                        m.circle_fraction * 100.0, m.zigzag_fraction * 100.0, m.rapid_flips,
                        m.mean_speed_ms * 3.6, m.mean_beta_deg, m.unique_cells, m.floors_visited,
                        m.pickups_collected, m.floors_cleared, m.impacts, m.steer_rms_dt);
        }
    }
    if (!csv) {
        const double inv_n = 1.0 / static_cast<double>(n_levels);
        std::printf("----------------------------------------------------------------------------------------------------------------\n");
        std::printf("%-14s %8.0f %7.1f   circ: %.1f%%   zz: %.1f%%   flips: %d   cells: %.1f   pkup: %d   clr: %d   early: %d   impacts: %d\n",
                    "7-COURSE MEAN", sum_pps * inv_n * seconds, sum_pps * inv_n,
                    sum_circ * inv_n * 100.0, sum_zz * inv_n * 100.0, total_flips,
                    sum_cells * inv_n, total_pickups, total_cleared, total_early, total_impacts);
        std::printf("INPUT SMOOTHNESS: jitr=%.3f raw=%.3f | th_rms=%.3f | th_rev=%.2f/s | hb=%.2f/s | overlap=%.0f%%\n",
                    sum_jitr * inv_n, sum_raw_jitr * inv_n, sum_th_rms * inv_n,
                    sum_th_rev * inv_n, sum_hb_tog * inv_n, sum_ovl * inv_n * 100.0);
    }

    if (show_baseline) {
        if (!csv) {
            std::printf("\nScripted proportional-countersteer baseline (same 30 Hz gamepad):\n");
            std::printf("%-14s %8s %7s %5s %5s %5s %5s %5s %5s %6s %6s %5s %4s %4s %4s\n",
                        "COURSE", "SCORE", "PTS/S", "MULT", "DRIFT", "CLIP", "CIRC", "ZZ", "FLIPS",
                        "KM/H", "BETA", "CELLS", "FLRS", "IMP", "GEAR");
        }
        double base_pps = 0.0;
        int base_imp = 0;
        for (std::size_t i = 0; i < n_levels; ++i) {
            const Level lv = static_cast<Level>(i);
            const AiEvalMetrics m = run_scripted_baseline(make_garage(lv, tower), seconds);
            base_pps += m.points_per_second;
            base_imp += m.impacts;
            if (csv) {
                // The scripted baseline does not sample controller or progression metrics.
                std::printf("baseline,%s,%.1f,%.1f,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%d,%.1f,%.1f,%d,%.1f,%d,%d,%d,%d,%d"
                            ",,,,,,,,,,,,,,,\n",
                            level_name(lv), seconds, m.total_score, m.points_per_second,
                            m.max_multiplier, m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                            m.circle_fraction * 100.0, m.zigzag_fraction * 100.0, m.rapid_flips,
                            m.mean_speed_ms * 3.6, m.mean_beta_deg, m.unique_cells,
                            m.spatial_span_m, m.floors_visited, m.links, m.impacts, m.shifts,
                            m.max_gear);
            } else {
                std::printf("%-14s %8.0f %7.1f %4.1fx %4.0f%% %4.0f%% %4.0f%% %4.0f%% %5d %6.1f %5.1f° %5d %4d %4d %4d\n",
                            level_name(lv), m.total_score, m.points_per_second, m.max_multiplier,
                            m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                            m.circle_fraction * 100.0, m.zigzag_fraction * 100.0, m.rapid_flips,
                            m.mean_speed_ms * 3.6, m.mean_beta_deg, m.unique_cells,
                            m.floors_visited, m.impacts, m.max_gear);
            }
        }
        if (!csv) {
            std::printf("-----------------------------------------------------------------------------------------------------------\n");
            std::printf("%-14s %8.0f %7.1f   total impacts: %d\n", "BASELINE MEAN",
                        base_pps / static_cast<double>(n_levels) * seconds,
                        base_pps / static_cast<double>(n_levels), base_imp);
        }
    }
    return 0;
}
