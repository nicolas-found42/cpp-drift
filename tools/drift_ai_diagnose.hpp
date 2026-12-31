#pragma once

// Comprehensive headless telemetry & failure attribution for drift_ai_imitate --diagnose.
// Pure observer: never modifies physics, scoring, observations, or policy behavior.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "drift/descent.hpp"
#include "drift/drift_ai.hpp"

namespace drift::diagnose {

struct Options {
    std::string out_dir{};
    std::string model_name{"model"};
    std::uint64_t seed_base{95000};
    int n_towers{30};
    double seconds{60.0};
    bool all_floors{true};
    bool teacher{false};
    bool counterfactual_crashes{false};
    int cf_budget{600};
    int trace_limit{0};  // max episodes to emit 10 Hz traces for
    int threads{0};
};

struct HitInfo {
    const char* kind{"unknown"};
    int index{-1};
    double cx{0.0};
    double cy{0.0};
    double hx{0.0};
    double hy{0.0};
    double angle_deg{0.0};
    double nx{0.0};
    double ny{0.0};
    double pt_x{0.0};
    double pt_y{0.0};
    double depth{0.0};
    double normal_speed{0.0};
    bool in_fov{false};
    double rel_angle_deg{0.0};
    double screen_u{0.0};
    int obs_frustum_cols{0};
    const char* side{"front"};
};

inline double car_min_obs_clearance(const Simulation& sim) noexcept {
    const auto& g = sim.garage();
    const auto& st = sim.state();
    const Vec2 p = st.pos;
    double best = 100.0;
    if (st.ramp_index >= 0 && sim.tower()) {
        const auto& r = sim.tower()->ramps[static_cast<std::size_t>(st.ramp_index)];
        best = std::min(best, p.x - r.min_x);
        best = std::min(best, r.max_x - p.x);
        return std::max(0.0, best);
    }
    for (const auto& w : g.walls) {
        best = std::min(best, dot(w.normal, p) - w.offset);
    }
    for (const auto& ob : g.obstacles) {
        const auto [ax, ay] = ob.box.axes();
        const Vec2 v = p - ob.box.center;
        const double dx = std::abs(dot(v, ax)) - ob.box.half.x;
        const double dy = std::abs(dot(v, ay)) - ob.box.half.y;
        const double d = std::max(dx, dy);
        best = std::min(best, d);
    }
    return std::max(0.0, best);
}

inline OBB car_obb_of(const VehicleParams& vp, const CarState& s) noexcept {
    const double c = std::cos(s.yaw);
    const double sc = std::sin(s.yaw);
    return {{s.pos.x + c * vp.box_center_x, s.pos.y + sc * vp.box_center_x},
            {vp.half_length, vp.half_width},
            s.yaw};
}

inline bool point_in_camera_fov(const CameraView& cv, Vec2 p, double& rel_angle_deg) noexcept {
    const Vec3f fwd3 = normalize3(cv.look - cv.eye);
    const double fl = std::hypot(static_cast<double>(fwd3.x), static_cast<double>(fwd3.y));
    const Vec2 fwd = fl > 1e-5 ? Vec2{static_cast<double>(fwd3.x) / fl, static_cast<double>(fwd3.y) / fl}
                               : Vec2{1.0, 0.0};
    const Vec2 right{fwd.y, -fwd.x};
    const Vec2 d{p.x - static_cast<double>(cv.eye.x), p.y - static_cast<double>(cv.eye.y)};
    const double zf = dot(d, fwd);
    const double xr = dot(d, right);
    rel_angle_deg = std::atan2(xr, zf) * (180.0 / kPi);
    if (zf <= 0.1) return false;
    const double fovy = std::clamp(static_cast<double>(cv.fov_y),
                                   static_cast<double>(PlayerCamera::kMinVerticalFov),
                                   static_cast<double>(PlayerCamera::kMaxVerticalFov));
    const double aspect = std::clamp(static_cast<double>(cv.aspect), 0.5, 3.0);
    const double tan_half_x = std::tan(0.5 * fovy) * aspect;
    return std::abs(xr) <= zf * tan_half_x;
}

inline HitInfo classify_impact(const Simulation& sim_pre, const CarState& car_post,
                               const CameraView& cv) noexcept {
    HitInfo out{};
    const VehicleParams& vp = sim_pre.params();
    const Garage& g = sim_pre.garage();
    // Reconstruct the overlapping box using pre-impact velocity / post-impact position+yaw check.
    const OBB box_pre = car_obb_of(vp, sim_pre.state());
    const OBB box_post = car_obb_of(vp, car_post);
    const Vec2 pre_v = sim_pre.state().vel;
    const double dt = Simulation::kDt;
    const OBB box_proj{{box_pre.center.x + pre_v.x * dt * 1.5,
                        box_pre.center.y + pre_v.y * dt * 1.5},
                       box_pre.half,
                       car_post.yaw};

    auto score_contact = [&](const Contact& c, const char* kind, int idx,
                             Vec2 center, Vec2 half, double angle) {
        if (!c.hit) return;
        const double vn = std::max(0.0, -dot(pre_v, c.normal));
        const double cur_vn = out.normal_speed;
        // Prefer deepest penetrating contact; tie-break by highest incoming normal speed.
        if (out.index != -1 || std::string_view(out.kind) != "unknown") {
            if (c.depth < out.depth - 0.005 && vn <= cur_vn + 0.2) return;
            if (vn < cur_vn - 0.5) return;
        }
        out.kind = kind;
        out.index = idx;
        out.cx = center.x;
        out.cy = center.y;
        out.hx = half.x;
        out.hy = half.y;
        out.angle_deg = angle * (180.0 / kPi);
        out.nx = c.normal.x;
        out.ny = c.normal.y;
        out.pt_x = c.point.x;
        out.pt_y = c.point.y;
        out.depth = c.depth;
        out.normal_speed = vn;
    };

    auto probe_with_box = [&](const OBB& b) {
        if (car_post.ramp_index >= 0 && sim_pre.tower()) {
            const Ramp& r = sim_pre.tower()->ramps[static_cast<std::size_t>(car_post.ramp_index)];
            const std::array<Wall, 2> cw{{
                {{1.0, 0.0}, r.min_x},
                {{-1.0, 0.0}, -r.max_x},
            }};
            for (std::size_t i = 0; i < cw.size(); ++i) {
                score_contact(collide_obb_wall(b, cw[i]), "ramp_chute_wall", static_cast<int>(i),
                              {i == 0 ? r.min_x : r.max_x, 0.5 * (r.low_y + r.high_y)}, {0.0, 18.0}, 0.0);
            }
            return;
        }
        for (std::size_t i = 0; i < g.walls.size(); ++i) {
            const auto& w = g.walls[i];
            score_contact(collide_obb_wall(b, w), "perimeter_wall", static_cast<int>(i),
                          w.normal * w.offset, {0.0, 0.0}, std::atan2(w.normal.y, w.normal.x) * 1.0);
        }
        for (std::size_t i = 0; i < g.obstacles.size(); ++i) {
            const auto& ob = g.obstacles[i];
            const char* k = "pillar";
            if (ob.kind == ObstacleKind::Barrier) {
                k = "barrier";
            } else if (ob.kind == ObstacleKind::LinkWall) {
                const double a = std::abs(std::fmod(std::abs(ob.box.angle), kPi * 0.5));
                k = (a < 0.08 || a > kPi * 0.5 - 0.08) ? "link_wall_straight" : "link_wall_diag";
            }
            score_contact(collide_obb_obb(b, ob.box), k, static_cast<int>(i),
                          ob.box.center, ob.box.half, ob.box.angle);
        }
    };

    probe_with_box(box_proj);
    if (std::string_view(out.kind) == "unknown") probe_with_box(box_pre);
    if (std::string_view(out.kind) == "unknown") probe_with_box(box_post);

    // Fallback: classify nearest geometry within 1.0 m if MTV already pushed car clear.
    if (std::string_view(out.kind) == "unknown") {
        double best_d = 1.5;
        const Vec2 p = car_post.pos;
        if (car_post.ramp_index >= 0 && sim_pre.tower()) {
            const Ramp& r = sim_pre.tower()->ramps[static_cast<std::size_t>(car_post.ramp_index)];
            const double dl = p.x - r.min_x, dr = r.max_x - p.x;
            out.kind = "ramp_chute_wall";
            out.index = dl < dr ? 0 : 1;
            out.pt_x = dl < dr ? r.min_x : r.max_x;
            out.pt_y = p.y;
            out.nx = dl < dr ? 1.0 : -1.0;
            out.ny = 0.0;
            out.normal_speed = std::max(0.0, -dot(pre_v, {out.nx, out.ny}));
        } else {
            for (std::size_t i = 0; i < g.walls.size(); ++i) {
                const auto& w = g.walls[i];
                const double d = dot(w.normal, p) - w.offset - vp.half_width;
                if (d < best_d) {
                    best_d = d;
                    out.kind = "perimeter_wall";
                    out.index = static_cast<int>(i);
                    out.nx = w.normal.x;
                    out.ny = w.normal.y;
                    out.pt_x = p.x - w.normal.x * (vp.half_width + std::max(0.0, d));
                    out.pt_y = p.y - w.normal.y * (vp.half_width + std::max(0.0, d));
                    out.normal_speed = std::max(0.0, -dot(pre_v, w.normal));
                }
            }
            for (std::size_t i = 0; i < g.obstacles.size(); ++i) {
                const auto& ob = g.obstacles[i];
                const auto [ax, ay] = ob.box.axes();
                const Vec2 v = p - ob.box.center;
                const double dx = std::abs(dot(v, ax)) - ob.box.half.x;
                const double dy = std::abs(dot(v, ay)) - ob.box.half.y;
                const double d = std::max(dx, dy) - vp.half_width;
                if (d < best_d) {
                    best_d = d;
                    const char* k = "pillar";
                    if (ob.kind == ObstacleKind::Barrier) {
                        k = "barrier";
                    } else if (ob.kind == ObstacleKind::LinkWall) {
                        const double a = std::abs(std::fmod(std::abs(ob.box.angle), kPi * 0.5));
                        k = (a < 0.08 || a > kPi * 0.5 - 0.08) ? "link_wall_straight" : "link_wall_diag";
                    }
                    out.kind = k;
                    out.index = static_cast<int>(i);
                    out.cx = ob.box.center.x;
                    out.cy = ob.box.center.y;
                    out.hx = ob.box.half.x;
                    out.hy = ob.box.half.y;
                    out.angle_deg = ob.box.angle * (180.0 / kPi);
                    out.pt_x = ob.box.center.x;
                    out.pt_y = ob.box.center.y;
                    const Vec2 n = (dx >= dy) ? (dot(v, ax) >= 0 ? ax : -ax) : (dot(v, ay) >= 0 ? ay : -ay);
                    out.nx = n.x;
                    out.ny = n.y;
                    out.normal_speed = std::max(0.0, -dot(pre_v, n));
                }
            }
        }
    }

    double rel_deg = 0.0;
    out.in_fov = point_in_camera_fov(cv, {out.pt_x, out.pt_y}, rel_deg);
    out.rel_angle_deg = rel_deg;
    {
        const double fovy = std::clamp(static_cast<double>(cv.fov_y),
                                       static_cast<double>(PlayerCamera::kMinVerticalFov),
                                       static_cast<double>(PlayerCamera::kMaxVerticalFov));
        const double aspect = std::clamp(static_cast<double>(cv.aspect), 0.5, 3.0);
        const double tan_half_x = std::tan(0.5 * fovy) * aspect;
        out.screen_u = std::clamp(std::tan(rel_deg * (kPi / 180.0)) / std::max(tan_half_x, 1e-6), -2.0, 2.0);
        // Estimate how many of the 48 frustum columns the struck obstacle spans from eye.
        if (out.hx > 0.0 || out.hy > 0.0) {
            const double dist = std::max(0.5, std::hypot(out.cx - static_cast<double>(cv.eye.x),
                                                         out.cy - static_cast<double>(cv.eye.y)));
            const double rad = std::hypot(out.hx, out.hy);
            const double half_ang = std::atan2(rad, dist);
            const double half_u = half_ang / std::max(std::atan(tan_half_x), 1e-6);
            out.obs_frustum_cols = std::clamp(static_cast<int>(std::ceil(half_u * 48.0)), 1, 48);
        }
    }
    const Vec2 to_pt{out.pt_x - sim_pre.state().pos.x, out.pt_y - sim_pre.state().pos.y};
    const double cy = std::cos(sim_pre.state().yaw);
    const double sy = std::sin(sim_pre.state().yaw);
    const double loc_x = cy * to_pt.x + sy * to_pt.y;
    const double loc_y = -sy * to_pt.x + cy * to_pt.y;
    const double ang = std::atan2(loc_y, loc_x) * (180.0 / kPi);
    if (std::abs(ang) <= 45.0) out.side = "front";
    else if (std::abs(ang) >= 135.0) out.side = "rear";
    else out.side = loc_y > 0.0 ? "left" : "right";
    return out;
}

inline double nearest_uncollected_pickup_dist(const Simulation& sim) noexcept {
    double best = 1e4;
    for (const auto& pk : sim.pickups()) {
        if (!pk.collected) best = std::min(best, length(pk.pos - sim.state().pos));
    }
    return best >= 1e3 ? -1.0 : best;
}

inline double ramp_entry_dist(const Simulation& sim, bool down) noexcept {
    const auto* t = sim.tower();
    if (!t) return -1.0;
    const int idx = down ? t->down_ramp_for_floor(sim.state().floor_index)
                         : t->up_ramp_for_floor(sim.state().floor_index);
    if (idx < 0) return -1.0;
    const auto& r = t->ramps[static_cast<std::size_t>(idx)];
    const Vec2 mouth{0.5 * (r.min_x + r.max_x), down ? r.high_y : r.low_y};
    return length(mouth - sim.state().pos);
}

inline int steer_alignment(float stick_x_norm, float obj_u, float obj_prox) noexcept {
    if (obj_prox <= 1e-4f || std::abs(obj_u) < 0.05f || std::abs(stick_x_norm) < 0.08f) return 0;
    // Note: left_stick_x < 0 steers LEFT; obj_u < 0 is LEFT on screen.
    return (stick_x_norm * obj_u > 0.0f) ? 1 : -1;
}

struct FrameRec {
    double t{0.0};
    double x{0.0}, y{0.0}, yaw_deg{0.0}, kmh{0.0}, beta_deg{0.0};
    int floor{0}, ramp{-1}, pk_total{0}, pk_rem{4};
    bool gate_open{false}, drifting{false}, scraping{false}, near_wall{false};
    bool vis_pk{false}, vis_dn{false}, vis_up{false}, target_occ{false};
    float raw_st{0.0f}, raw_gas{0.0f}, raw_br{0.0f};
    float sh_st{0.0f}, sh_gas{0.0f}, sh_br{0.0f};
    float pk_u{0.0f}, pk_prox{0.0f}, dn_u{0.0f}, dn_prox{0.0f};
    float vel_vis_clr{0.0f}, max_frust_prox{0.0f};
    float left_open{0.0f}, right_open{0.0f}, center_open{0.0f};
    double min_obs_m{0.0}, dist_goal_m{0.0};
    int steer_align{0};
    bool hb{false}, clutch{false};
    float cam_x{0.0f};
};

struct WindowStats {
    double gas{0.0}, brake{0.0}, abs_steer{0.0};
    double overlap_pct{0.0}, target_vis_pct{0.0}, near_wall_pct{0.0};
    double drift_pct{0.0}, scrape_pct{0.0}, min_clr_m{100.0}, max_kmh{0.0};
};

inline WindowStats summarize_window(const std::vector<FrameRec>& frames, double crash_t, double win_s) noexcept {
    WindowStats w{};
    int n = 0, ovl = 0, tvis = 0, nw = 0, drf = 0, scr = 0;
    for (auto it = frames.rbegin(); it != frames.rend(); ++it) {
        if (crash_t - it->t > win_s) break;
        ++n;
        w.gas += it->sh_gas;
        w.brake += it->sh_br;
        w.abs_steer += std::abs(it->sh_st);
        if (it->sh_gas > 0.05f && it->sh_br > 0.05f) ++ovl;
        if (!it->target_occ) ++tvis;
        if (it->near_wall) ++nw;
        if (it->drifting) ++drf;
        if (it->scraping) ++scr;
        w.min_clr_m = std::min(w.min_clr_m, it->min_obs_m);
        w.max_kmh = std::max(w.max_kmh, it->kmh);
    }
    if (n > 0) {
        const double inv = 1.0 / static_cast<double>(n);
        w.gas *= inv;
        w.brake *= inv;
        w.abs_steer *= inv;
        w.overlap_pct = 100.0 * ovl * inv;
        w.target_vis_pct = 100.0 * tvis * inv;
        w.near_wall_pct = 100.0 * nw * inv;
        w.drift_pct = 100.0 * drf * inv;
        w.scrape_pct = 100.0 * scr * inv;
    } else {
        w.min_clr_m = -1.0;
    }
    return w;
}

inline int run_diagnose(const Options& opt, const PolicyWeights* weights_opt) {
    if (opt.out_dir.empty()) {
        std::fprintf(stderr, "--diagnose requires --out-dir DIR\n");
        return 2;
    }
    std::filesystem::create_directories(opt.out_dir);
    const DriverSetup setup = pretrained_drift_setup();
    const VehicleParams vp = apply_driver_setup(VehicleParams{}, setup);

    struct Job {
        std::uint64_t seed;
        int floor_idx;
        bool want_trace;
        std::string ep_csv;
        std::string crash_csv;
        std::string gate_csv;
        std::string trace_csv;
    };
    std::vector<Job> jobs;
    int traced = 0;
    for (int i = 0; i < opt.n_towers; ++i) {
        const std::uint64_t sd = opt.seed_base + static_cast<std::uint64_t>(i);
        if (opt.all_floors) {
            for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
                const bool wt = traced < opt.trace_limit;
                if (wt) ++traced;
                jobs.push_back({sd, f, wt, {}, {}, {}, {}});
            }
        } else {
            const bool wt = traced < opt.trace_limit;
            if (wt) ++traced;
            jobs.push_back({sd, ParkingTower::kFloorCount - 1, wt, {}, {}, {}, {}});
        }
    }

    const int n_threads = opt.threads > 0 ? opt.threads
                                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(std::min<int>(n_threads, static_cast<int>(jobs.size()))));

    for (int th = 0; th < std::min<int>(n_threads, static_cast<int>(jobs.size())); ++th) {
        workers.emplace_back([&] {
            constexpr float kAxisMax = 32767.0f;
            constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
            while (true) {
                const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= jobs.size()) break;
                auto& j = jobs[idx];
                const auto tower = make_run_tower(j.seed);
                const Level lv = level_for_floor_index(j.floor_idx);
                Simulation sim(vp, make_garage(lv, tower));
                sim.set_pickup_seed(j.seed);

                std::vector<ControllerInput> teacher_cmds;
                bool teacher_ok = true;
                if (opt.teacher) {
                    if (j.floor_idx > 0) {
                        DescentDriver dd;
                        teacher_ok = dd.plan(sim);
                        if (teacher_ok) teacher_cmds = dd.commands();
                    } else {
                        teacher_ok = false;
                    }
                }

                AiInputShaper shaper{};
                ControllerAdapter adapter{};
                PlayerCamera camera{};
                camera.reset(setup.camera_mode);
                camera.update(0.0f, sim.state(), sim.garage());
                ControllerInput prev_shaped{};
                int shift_cd = 0, cam_cd = 0;
                bool trans_synced = false;
                AiDescentProgress descent(sim.state().floor_index);

                const int total_ticks =
                    std::max(1, static_cast<int>(std::llround(opt.seconds * Simulation::kHz)));
                const int max_frames = (total_ticks + kAiControlSubsteps - 1) / kAiControlSubsteps;

                std::vector<FrameRec> recent;
                recent.reserve(90);
                struct Snap {
                    double t;
                    Simulation sim;
                    AiInputShaper shaper;
                };
                std::vector<Snap> snaps;
                snaps.reserve(10);

                std::ostringstream trace_ss;
                std::ostringstream gate_ss;

                // Accumulators
                int f_vis_pk = 0, f_vis_dn = 0, f_vis_up = 0, f_tocc = 0, f_blind = 0;
                int f_gate_open = 0, f_pk_align_ok = 0, f_pk_align_tot = 0;
                int f_dn_align_ok = 0, f_dn_align_tot = 0;
                int f_ovl = 0, f_hb = 0, f_cl = 0, cam_y_cnt = 0;
                double sum_abs_cam_x = 0.0, sum_min_obs = 0.0;
                double prev_st = 0.0, prev_rst = 0.0, prev_gas = 0.0, prev_br = 0.0;
                double st_sq = 0.0, rst_sq = 0.0, gas_sq = 0.0, br_sq = 0.0;
                int th_dir = 0, th_rev = 0;
                int n_frames = 0;
                int drift_ticks = 0, clip_ticks = 0, circ_ticks = 0, zz_ticks = 0;
                int scrape_ticks = 0, near_wall_ticks = 0, stat_ticks = 0;
                unsigned slow_streak = 0;
                bool recovering = false;
                Vec2 rec_origin{};
                int rec_att = 0, rec_ok = 0;
                double spd_sum = 0.0, max_kmh = 0.0, dist_m = 0.0, max_mult = 1.0, best_combo = 0.0;
                Vec2 prev_pos = sim.state().pos;
                double min_x = prev_pos.x, max_x = prev_pos.x, min_y = prev_pos.y, max_y = prev_pos.y;
                double t_first_pk = -1, t_pk2 = -1, t_pk3 = -1, t_gate_open = -1, t_first_bank = -1, t_first_scrape = -1;
                int max_pk_start = 0, entered_wrong_ramp = 0;
                int last_pk_total = 0;
                int prev_floor = sim.state().floor_index;
                int prev_ramp = sim.state().ramp_index;
                bool prev_gate = false;
                int scrapes_before_crash = 0;
                double drift_s_before_crash = 0.0;
                bool crashed = false;
                double crash_t = -1.0;
                int prev_tick_scrapes = 0;
                double prev_tick_first_scrape = -1.0;
                HitInfo hit{};
                std::array<float, kAiActDim> last_logits{};
                std::array<float, kAiObsDim> last_obs{};
                FrameRec last_fr{};
                Simulation pre_crash_sim = sim;
                CameraView pre_crash_cv = camera.view();

                // Active gate unlock tracker
                struct ActiveGate {
                    bool open{false};
                    int floor{0};
                    double unlock_t{0.0};
                    double x{0.0}, y{0.0}, yaw_deg{0.0}, kmh{0.0};
                    double dn_dist{0.0}, up_dist{0.0};
                    bool dn_vis0{false}, up_vis0{false};
                    bool ever_dn{false}, ever_up{false};
                    double dn_vis_s{0.0};
                } ag{};
                auto flush_gate = [&](const char* outcome, double end_t, const char* ckind) {
                    if (!ag.open) return;
                    gate_ss << opt.model_name << ',' << j.seed << ',' << j.floor_idx << ',' << ag.floor << ','
                            << std::fixed << std::setprecision(3) << ag.unlock_t << ','
                            << ag.x << ',' << ag.y << ',' << ag.yaw_deg << ',' << ag.kmh << ','
                            << ag.dn_dist << ',' << ag.up_dist << ','
                            << int(ag.dn_vis0) << ',' << int(ag.up_vis0) << ','
                            << int(ag.ever_dn) << ',' << int(ag.ever_up) << ','
                            << ag.dn_vis_s << ',' << outcome << ',' << (end_t - ag.unlock_t) << ','
                            << ckind << '\n';
                    ag.open = false;
                };

                // Unique 10m cells
                std::vector<std::int64_t> cells;
                cells.reserve(128);
                auto add_cell = [&](int fl, Vec2 p) {
                    const auto key = (std::int64_t(fl) << 40) ^
                                     ((std::int64_t(std::floor(p.x / 10.0)) & 0xFFFFFLL) << 20) ^
                                     (std::int64_t(std::floor(p.y / 10.0)) & 0xFFFFFLL);
                    if (std::find(cells.begin(), cells.end(), key) == cells.end()) cells.push_back(key);
                };
                add_cell(prev_floor, prev_pos);

                int ticks_run = 0;
                for (int f = 0; f < max_frames; ++f) {
                    if (opt.teacher && (!teacher_ok || static_cast<std::size_t>(f) >= teacher_cmds.size())) break;
                    if (f > 0) camera.update(kCtrlDt, sim.state(), sim.garage());
                    const CameraView cv = camera.view();
                    std::array<float, kAiObsDim> obs{};
                    std::array<float, kAiActDim> logits{};
                    extract_observation(sim, cv, prev_shaped, obs);

                    ControllerInput raw{};
                    if (opt.teacher) {
                        raw = teacher_cmds[static_cast<std::size_t>(f)];
                    } else {
                        evaluate_policy(*weights_opt, obs, logits);
                        raw = decode_controller_action(logits, shift_cd, cam_cd);
                    }
                    const ControllerInput shaped = shaper.apply(raw);
                    adapter.apply_camera_input(shaped, camera);
                    ControlInput ctrl = adapter.to_control_input(shaped);
                    if (!trans_synced) {
                        trans_synced = true;
                        if (setup.manual_transmission != sim.state().manual) ctrl.toggle_auto = true;
                    }
                    prev_shaped = shaped;

                    const double t_now = static_cast<double>(ticks_run) * Simulation::kDt;
                    if (opt.counterfactual_crashes && f % 6 == 0) {
                        if (snaps.size() >= 8) snaps.erase(snaps.begin());
                        snaps.push_back({t_now, sim, shaper});
                    }

                    FrameRec fr{};
                    fr.t = t_now;
                    fr.x = sim.state().pos.x;
                    fr.y = sim.state().pos.y;
                    fr.yaw_deg = sim.state().yaw * (180.0 / kPi);
                    fr.kmh = length(sim.state().vel) * 3.6;
                    fr.beta_deg = body_slip_angle(sim.state()) * (180.0 / kPi);
                    fr.floor = sim.state().floor_index;
                    fr.ramp = sim.state().ramp_index;
                    fr.pk_total = sim.score().total_pickups_collected;
                    fr.pk_rem = 0;
                    for (const auto& pk : sim.pickups()) if (!pk.collected) ++fr.pk_rem;
                    fr.gate_open = sim.score().gate_open;
                    fr.drifting = sim.score().drifting;
                    fr.scraping = sim.score().scraping;
                    fr.vis_pk = obs[243] > 1e-4f;
                    fr.vis_dn = obs[255] > 1e-4f;
                    fr.vis_up = obs[253] > 1e-4f;
                    fr.target_occ = fr.gate_open ? !fr.vis_dn : !fr.vis_pk;
                    fr.raw_st = static_cast<float>(raw.left_stick_x) / kAxisMax;
                    fr.raw_gas = static_cast<float>(raw.right_trigger) / kAxisMax;
                    fr.raw_br = static_cast<float>(raw.left_trigger) / kAxisMax;
                    fr.sh_st = static_cast<float>(shaped.left_stick_x) / kAxisMax;
                    fr.sh_gas = static_cast<float>(shaped.right_trigger) / kAxisMax;
                    fr.sh_br = static_cast<float>(shaped.left_trigger) / kAxisMax;
                    fr.pk_u = obs[242];
                    fr.pk_prox = obs[243];
                    fr.dn_u = obs[254];
                    fr.dn_prox = obs[255];
                    fr.vel_vis_clr = obs[247];
                    float mp = 0.0f;
                    for (std::size_t c = 0; c < 48; ++c) mp = std::max(mp, obs[68 + c]);
                    fr.max_frust_prox = mp;
                    fr.near_wall = mp > 0.72f;
                    fr.left_open = obs[244];
                    fr.right_open = obs[245];
                    fr.center_open = obs[246];
                    fr.min_obs_m = car_min_obs_clearance(sim);
                    fr.dist_goal_m = fr.gate_open ? ramp_entry_dist(sim, true) : nearest_uncollected_pickup_dist(sim);
                    fr.steer_align = fr.gate_open ? steer_alignment(fr.raw_st, fr.dn_u, fr.dn_prox)
                                                  : steer_alignment(fr.raw_st, fr.pk_u, fr.pk_prox);
                    fr.hb = shaped.button_a;
                    fr.clutch = shaped.button_x;
                    fr.cam_x = static_cast<float>(shaped.right_stick_x) / kAxisMax;

                    if (fr.vis_pk) ++f_vis_pk;
                    if (fr.vis_dn) ++f_vis_dn;
                    if (fr.vis_up) ++f_vis_up;
                    if (fr.target_occ) ++f_tocc;
                    if (!fr.vis_pk && !fr.vis_dn && !fr.vis_up) ++f_blind;
                    if (fr.gate_open) {
                        ++f_gate_open;
                        if (fr.steer_align != 0) {
                            ++f_dn_align_tot;
                            if (fr.steer_align > 0) ++f_dn_align_ok;
                        }
                    } else if (fr.steer_align != 0) {
                        ++f_pk_align_tot;
                        if (fr.steer_align > 0) ++f_pk_align_ok;
                    }
                    if (fr.sh_gas > 0.05f && fr.sh_br > 0.05f) ++f_ovl;
                    if (fr.hb) ++f_hb;
                    if (fr.clutch) ++f_cl;
                    if (raw.button_y) ++cam_y_cnt;
                    sum_abs_cam_x += std::abs(fr.cam_x);
                    sum_min_obs += fr.min_obs_m;
                    if (ag.open) {
                        if (fr.vis_dn) {
                            ag.ever_dn = true;
                            ag.dn_vis_s += static_cast<double>(kCtrlDt);
                        }
                        if (fr.vis_up) ag.ever_up = true;
                    }
                    if (n_frames > 0) {
                        const double ds = fr.sh_st - prev_st;
                        const double drs = fr.raw_st - prev_rst;
                        const double dg = fr.sh_gas - prev_gas;
                        const double db = fr.sh_br - prev_br;
                        st_sq += ds * ds;
                        rst_sq += drs * drs;
                        gas_sq += dg * dg;
                        br_sq += db * db;
                        if (std::abs(dg) > 0.01) {
                            const int dir = dg > 0 ? 1 : -1;
                            if (th_dir != 0 && dir != th_dir) ++th_rev;
                            th_dir = dir;
                        }
                    }
                    prev_st = fr.sh_st;
                    prev_rst = fr.raw_st;
                    prev_gas = fr.sh_gas;
                    prev_br = fr.sh_br;
                    ++n_frames;

                    recent.push_back(fr);
                    if (recent.size() > 75) recent.erase(recent.begin());
                    if (j.want_trace && f % 3 == 0) {
                        trace_ss << opt.model_name << ',' << j.seed << ',' << j.floor_idx << ','
                                 << std::fixed << std::setprecision(3) << fr.t << ','
                                 << std::setprecision(2) << fr.x << ',' << fr.y << ',' << fr.yaw_deg << ','
                                 << fr.kmh << ',' << fr.beta_deg << ',' << fr.floor << ',' << fr.ramp << ','
                                 << fr.pk_total << ',' << fr.pk_rem << ','
                                 << int(fr.gate_open) << ',' << int(fr.drifting) << ',' << int(fr.scraping) << ','
                                 << int(fr.vis_pk) << ',' << int(fr.vis_dn) << ',' << int(fr.vis_up) << ','
                                 << int(fr.target_occ) << ','
                                 << std::setprecision(3) << fr.raw_st << ',' << fr.raw_gas << ',' << fr.raw_br << ','
                                 << fr.sh_st << ',' << fr.sh_gas << ',' << fr.sh_br << ','
                                 << fr.vel_vis_clr << ',' << fr.max_frust_prox << ','
                                 << fr.left_open << ',' << fr.right_open << ',' << fr.center_open << ','
                                 << std::setprecision(2) << fr.min_obs_m << ',' << fr.dist_goal_m << ','
                                 << fr.steer_align << '\n';
                    }

                    last_logits = logits;
                    last_obs = obs;
                    last_fr = fr;

                    bool done_ep = false;
                    for (int sub = 0; sub < kAiControlSubsteps && ticks_run < total_ticks; ++sub) {
                        ControlInput step_in = ctrl;
                        if (sub > 0) {
                            step_in.shift = 0;
                            step_in.toggle_auto = false;
                        }
                        if (sub == 0) {
                            pre_crash_sim = sim;
                            pre_crash_cv = cv;
                        } else {
                            pre_crash_sim = sim;
                        }
                        sim.step(step_in);
                        ++ticks_run;
                        const auto& st = sim.state();
                        const auto& sc = sim.score();
                        const double t_tick = static_cast<double>(ticks_run) * Simulation::kDt;
                        const double spd = length(st.vel);
                        spd_sum += spd;
                        max_kmh = std::max(max_kmh, spd * 3.6);
                        dist_m += length(st.pos - prev_pos);
                        prev_pos = st.pos;
                        min_x = std::min(min_x, st.pos.x);
                        max_x = std::max(max_x, st.pos.x);
                        min_y = std::min(min_y, st.pos.y);
                        max_y = std::max(max_y, st.pos.y);
                        if ((ticks_run & 31) == 0) add_cell(st.floor_index, st.pos);
                        if (spd < 1.0) ++stat_ticks;
                        slow_streak = spd < 1.0 ? slow_streak + 1 : 0;
                        max_mult = std::max(max_mult, sc.multiplier);
                        best_combo = std::max({best_combo, sc.best_combo, sc.combo});
                        if (sc.drifting) { ++drift_ticks; drift_s_before_crash += Simulation::kDt; }
                        if (sc.near_pillar) ++clip_ticks;
                        if (sc.circling) ++circ_ticks;
                        if (sc.zigzagging) ++zz_ticks;
                        prev_tick_scrapes = scrapes_before_crash;
                        prev_tick_first_scrape = t_first_scrape;
                        if (sc.scraping) {
                            ++scrape_ticks;
                            ++scrapes_before_crash;
                            if (t_first_scrape < 0) t_first_scrape = t_tick;
                        }
                        if (fr.near_wall) ++near_wall_ticks;

                        if (sc.total_pickups_collected > last_pk_total) {
                            last_pk_total = sc.total_pickups_collected;
                            if (t_first_pk < 0) t_first_pk = t_tick;
                            else if (t_pk2 < 0) t_pk2 = t_tick;
                            else if (t_pk3 < 0) t_pk3 = t_tick;
                            if (st.floor_index == j.floor_idx && sc.pickups_collected > max_pk_start)
                                max_pk_start = sc.pickups_collected;
                        }
                        if (!prev_gate && sc.gate_open) {
                            if (t_gate_open < 0) t_gate_open = t_tick;
                            ag = {true, st.floor_index, t_tick, st.pos.x, st.pos.y,
                                  st.yaw * (180.0 / kPi), spd * 3.6,
                                  ramp_entry_dist(sim, true), ramp_entry_dist(sim, false),
                                  fr.vis_dn, fr.vis_up, fr.vis_dn, fr.vis_up, 0.0};
                        }
                        prev_gate = sc.gate_open;

                        if (prev_ramp < 0 && st.ramp_index >= 0 && !sc.gate_open) {
                            ++entered_wrong_ramp;
                            flush_gate("early_wrong", t_tick, "none");
                        }
                        prev_ramp = st.ramp_index;

                        descent.observe(prev_floor, st.floor_index, sc);
                        if (st.floor_index != prev_floor) {
                            if (t_first_bank < 0 && sc.gate_banked_this_tick) t_first_bank = t_tick;
                            if (ag.open) {
                                flush_gate(st.floor_index < prev_floor ? "banked_down" : "banked_up", t_tick, "none");
                            }
                            prev_floor = st.floor_index;
                        }

                        if (!recovering && slow_streak >= 2 * Simulation::kHz) {
                            recovering = true;
                            rec_origin = st.pos;
                            ++rec_att;
                        } else if (recovering && !sc.scraping && st.gear > 0 && spd >= 4.5 &&
                                   length(st.pos - rec_origin) >= 4.0) {
                            ++rec_ok;
                            recovering = false;
                        }

                        if (sc.crashed) {
                            crashed = true;
                            crash_t = t_tick;
                            hit = classify_impact(pre_crash_sim, st, pre_crash_cv);
                            stat_ticks += total_ticks - ticks_run;
                            flush_gate("crashed", t_tick, hit.kind);
                            done_ep = true;
                            break;
                        }
                        if (descent.complete) {
                            done_ep = true;
                            break;
                        }
                    }
                    if (done_ep) break;
                }

                const double end_t = static_cast<double>(ticks_run) * Simulation::kDt;
                if (ag.open) flush_gate(descent.complete ? "banked_down" : "timeout", end_t, "none");
                const auto& sc = sim.score();
                const auto& st = sim.state();
                const double horizon = static_cast<double>(total_ticks) * Simulation::kDt;
                const double total_score = sc.total + sc.combo;
                const double pts_s = total_score / horizon;
                const double inv_f = n_frames > 0 ? 1.0 / static_cast<double>(n_frames) : 0.0;
                const double sdenom = static_cast<double>(std::max(1, n_frames - 1));
                const char* outcome = crashed ? "crash" : descent.complete ? "complete" : "timeout";

                std::ostringstream ep;
                ep << opt.model_name << ',' << j.seed << ',' << j.floor_idx << ','
                   << floor_code(lv) << ',' << std::fixed << std::setprecision(3)
                   << horizon << ',' << end_t << ',' << outcome << ','
                   << (crashed ? hit.kind : "none") << ',' << crash_t << ','
                   << int(descent.complete) << ',' << std::popcount(descent.mask) << ','
                   << sc.floors_cleared << ',' << sc.total_pickups_collected << ','
                   << sc.early_ramp_entries << ',' << scrape_ticks << ',' << near_wall_ticks << ','
                   << std::setprecision(2) << max_kmh << ',' << (spd_sum / total_ticks * 3.6) << ','
                   << (100.0 * drift_ticks / total_ticks) << ',' << (100.0 * clip_ticks / total_ticks) << ','
                   << (100.0 * circ_ticks / total_ticks) << ',' << (100.0 * zz_ticks / total_ticks) << ','
                   << (100.0 * stat_ticks / total_ticks) << ',' << pts_s << ','
                   << total_score << ',' << best_combo << ',' << max_mult << ','
                   << sc.rapid_flips << ',' << rec_att << ',' << rec_ok << ','
                   << std::setprecision(4)
                   << (n_frames > 1 ? std::sqrt(st_sq / sdenom) : 0.0) << ','
                   << (n_frames > 1 ? std::sqrt(rst_sq / sdenom) : 0.0) << ','
                   << (n_frames > 1 ? std::sqrt(gas_sq / sdenom) : 0.0) << ','
                   << (n_frames > 1 ? std::sqrt(br_sq / sdenom) : 0.0) << ','
                   << (end_t > 0 ? static_cast<double>(th_rev) / end_t : 0.0) << ','
                   << std::setprecision(2)
                   << (100.0 * f_ovl * inv_f) << ',' << (100.0 * f_hb * inv_f) << ','
                   << (100.0 * f_cl * inv_f) << ',' << cam_y_cnt << ','
                   << std::setprecision(3) << (sum_abs_cam_x * inv_f) << ','
                   << std::setprecision(2)
                   << (100.0 * f_vis_pk * inv_f) << ',' << (100.0 * f_vis_dn * inv_f) << ','
                   << (100.0 * f_vis_up * inv_f) << ',' << (100.0 * f_tocc * inv_f) << ','
                   << (100.0 * f_blind * inv_f) << ','
                   << (f_pk_align_tot ? 100.0 * f_pk_align_ok / f_pk_align_tot : -1.0) << ','
                   << (f_dn_align_tot ? 100.0 * f_dn_align_ok / f_dn_align_tot : -1.0) << ','
                   << (100.0 * f_gate_open * inv_f) << ','
                   << t_first_pk << ',' << t_pk2 << ',' << t_pk3 << ','
                   << t_gate_open << ',' << t_first_bank << ',' << t_first_scrape << ','
                   << max_pk_start << ',' << entered_wrong_ramp << ','
                   << (sum_min_obs * inv_f) << ',' << dist_m << ',' << cells.size() << ','
                   << min_x << ',' << max_x << ',' << min_y << ',' << max_y << ','
                   << st.pos.x << ',' << st.pos.y << ',' << (st.yaw * 180.0 / kPi) << ','
                   << (length(st.vel) * 3.6) << ',' << (body_slip_angle(st) * 180.0 / kPi) << ','
                   << last_fr.pk_rem << ',' << int(sc.gate_open) << '\n';
                j.ep_csv = ep.str();
                j.gate_csv = gate_ss.str();
                j.trace_csv = trace_ss.str();

                if (crashed) {
                    const WindowStats w05 = summarize_window(recent, crash_t, 0.5);
                    const WindowStats w10 = summarize_window(recent, crash_t, 1.0);
                    const WindowStats w20 = summarize_window(recent, crash_t, 2.0);
                    int cf05 = -1, cf10 = -1, cf15 = -1;
                    if (opt.counterfactual_crashes && pre_crash_sim.state().floor_index > 0) {
                        std::vector<ControllerInput> cf_cmds;
                        auto check_cf = [&](double lead_s) -> int {
                            for (auto it = snaps.rbegin(); it != snaps.rend(); ++it) {
                                if (crash_t - it->t >= lead_s) {
                                    return plan_floor_descent(it->sim, it->shaper, cf_cmds, nullptr, opt.cf_budget, true) ? 1 : 0;
                                }
                            }
                            return -1;
                        };
                        cf05 = check_cf(0.4);
                        cf10 = check_cf(0.9);
                        cf15 = check_cf(1.4);
                    }
                    const Vec2 pre_v = pre_crash_sim.state().vel;
                    const double cy = std::cos(pre_crash_sim.state().yaw);
                    const double sy = std::sin(pre_crash_sim.state().yaw);
                    std::ostringstream cr;
                    cr << opt.model_name << ',' << j.seed << ',' << j.floor_idx << ','
                       << floor_code(level_for_floor_index(pre_crash_sim.state().floor_index)) << ','
                       << std::fixed << std::setprecision(3) << crash_t << ','
                       << hit.kind << ',' << hit.index << ',' << hit.side << ',' << int(hit.in_fov) << ','
                       << std::setprecision(2) << hit.rel_angle_deg << ',' << std::setprecision(3) << hit.screen_u << ','
                       << hit.obs_frustum_cols << ','
                       << std::setprecision(2)
                       << hit.normal_speed << ',' << (length(pre_v) * 3.6) << ','
                       << pre_crash_sim.state().pos.x << ',' << pre_crash_sim.state().pos.y << ','
                       << (pre_crash_sim.state().yaw * 180.0 / kPi) << ','
                       << (body_slip_angle(pre_crash_sim.state()) * 180.0 / kPi) << ','
                       << pre_crash_sim.state().yaw_rate << ',' << pre_crash_sim.state().gear << ','
                       << pre_crash_sim.state().engine_rpm << ','
                       << (cy * pre_v.x + sy * pre_v.y) << ',' << (-sy * pre_v.x + cy * pre_v.y) << ','
                       << hit.cx << ',' << hit.cy << ',' << hit.hx << ',' << hit.hy << ',' << hit.angle_deg << ','
                       << hit.pt_x << ',' << hit.pt_y << ',' << hit.nx << ',' << hit.ny << ','
                       << pre_crash_sim.score().total_pickups_collected << ',' << last_fr.pk_rem << ','
                       << int(pre_crash_sim.score().gate_open) << ',' << pre_crash_sim.state().ramp_index << ','
                       << int(last_fr.vis_pk) << ',' << last_fr.pk_u << ',' << last_fr.pk_prox << ','
                       << int(last_fr.vis_dn) << ',' << last_fr.dn_u << ',' << last_fr.dn_prox << ','
                       << int(last_fr.vis_up) << ',' << int(last_fr.target_occ) << ','
                       << last_fr.vel_vis_clr << ',' << last_fr.max_frust_prox << ','
                       << last_fr.left_open << ',' << last_fr.right_open << ',' << last_fr.center_open << ','
                       << last_obs[248] << ',' << last_obs[249] << ','
                       << std::setprecision(3)
                       << last_fr.raw_st << ',' << last_fr.raw_gas << ',' << last_fr.raw_br << ','
                       << last_fr.sh_st << ',' << last_fr.sh_gas << ',' << last_fr.sh_br << ','
                       << int(last_fr.hb) << ',' << int(last_fr.clutch) << ',' << last_fr.steer_align << ','
                       << last_logits[0] << ',' << last_logits[1] << ',' << last_logits[2] << ','
                       << last_logits[3] << ',' << last_logits[7] << ','
                       << std::setprecision(2)
                       << w05.gas << ',' << w05.brake << ',' << w05.abs_steer << ',' << w05.overlap_pct << ','
                       << w05.target_vis_pct << ',' << w05.near_wall_pct << ',' << w05.drift_pct << ','
                       << w05.scrape_pct << ',' << w05.min_clr_m << ',' << w05.max_kmh << ','
                       << w10.gas << ',' << w10.brake << ',' << w10.abs_steer << ',' << w10.overlap_pct << ','
                       << w10.target_vis_pct << ',' << w10.near_wall_pct << ',' << w10.drift_pct << ','
                       << w10.scrape_pct << ',' << w10.min_clr_m << ',' << w10.max_kmh << ','
                       << w20.gas << ',' << w20.brake << ',' << w20.abs_steer << ',' << w20.overlap_pct << ','
                       << w20.target_vis_pct << ',' << w20.near_wall_pct << ',' << w20.drift_pct << ','
                       << w20.scrape_pct << ',' << w20.min_clr_m << ',' << w20.max_kmh << ','
                       << prev_tick_first_scrape << ',' << prev_tick_scrapes << ',' << drift_s_before_crash << ','
                       << nearest_uncollected_pickup_dist(pre_crash_sim) << ','
                       << ramp_entry_dist(pre_crash_sim, true) << ','
                       << cf05 << ',' << cf10 << ',' << cf15 << '\n';
                    j.crash_csv = cr.str();
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    const std::string ep_path = opt.out_dir + "/episodes_" + opt.model_name + ".csv";
    const std::string cr_path = opt.out_dir + "/crashes_" + opt.model_name + ".csv";
    const std::string gt_path = opt.out_dir + "/gates_" + opt.model_name + ".csv";
    const std::string tr_path = opt.out_dir + "/traces_" + opt.model_name + ".csv";

    std::ofstream fep(ep_path);
    fep << "model,seed,floor,floor_code,horizon_s,survival_s,outcome,crash_kind,crash_t,completed,"
           "banked_descents,floors_cleared,pickups,early_ramps,scrape_ticks,near_wall_ticks,"
           "max_kmh,mean_kmh,drift_pct,clip_pct,circle_pct,zigzag_pct,stat_pct,pts_s,total_score,"
           "best_combo,max_mult,rapid_flips,recovery_attempts,recoveries,jitr,raw_jitr,th_rms,br_rms,"
           "th_rev,overlap_pct,hb_pct,clutch_pct,cam_y_count,mean_abs_cam_x,pct_vis_pk,pct_vis_dn,"
           "pct_vis_up,pct_target_occluded,pct_blind_all,pct_steer_toward_pk,pct_steer_toward_dn,"
           "pct_gate_open,t_first_pk,t_pk2,t_pk3,t_gate_open,t_first_bank,t_first_scrape,"
           "max_pk_start,entered_wrong_ramp,avg_min_obs_m,distance_m,unique_cells,min_x,max_x,min_y,max_y,"
           "final_x,final_y,final_yaw_deg,final_kmh,final_beta_deg,final_rem_pk,final_gate_open\n";

    std::ofstream fcr(cr_path);
    fcr << "model,seed,floor,floor_code,crash_t,crash_kind,obs_index,hit_side,in_fov,hit_rel_deg,hit_screen_u,hit_cols,normal_speed_ms,"
           "impact_kmh,pre_x,pre_y,pre_yaw_deg,pre_beta_deg,pre_yaw_rate,pre_gear,pre_rpm,pre_v_long,"
           "pre_v_lat,obs_cx,obs_cy,obs_hx,obs_hy,obs_angle_deg,pt_x,pt_y,nx,ny,pk_total,pk_rem,"
           "gate_open,ramp_index,vis_pk,pk_u,pk_prox,vis_dn,dn_u,dn_prox,vis_up,target_occ,"
           "vel_vis_clr,max_frust_prox,left_open,right_open,center_open,pillar_u,pillar_prox,"
           "raw_st,raw_gas,raw_br,sh_st,sh_gas,sh_br,hb,clutch,steer_align,"
           "logit_st,logit_gas,logit_br,logit_hb,logit_camx,"
           "w05_gas,w05_br,w05_abs_st,w05_ovl_pct,w05_tvis_pct,w05_nw_pct,w05_drf_pct,w05_scr_pct,w05_min_clr,w05_max_kmh,"
           "w10_gas,w10_br,w10_abs_st,w10_ovl_pct,w10_tvis_pct,w10_nw_pct,w10_drf_pct,w10_scr_pct,w10_min_clr,w10_max_kmh,"
           "w20_gas,w20_br,w20_abs_st,w20_ovl_pct,w20_tvis_pct,w20_nw_pct,w20_drf_pct,w20_scr_pct,w20_min_clr,w20_max_kmh,"
           "t_first_scrape,scrapes_before,drift_s_before,dist_pk_m,dist_dn_m,cf_04s,cf_09s,cf_14s\n";

    std::ofstream fgt(gt_path);
    fgt << "model,seed,start_floor,floor,unlock_t,x,y,yaw_deg,kmh,dn_dist_m,up_dist_m,"
           "dn_vis0,up_vis0,ever_dn,ever_up,dn_vis_s,outcome,time_after_s,crash_kind\n";

    std::ofstream ftr;
    if (opt.trace_limit > 0) {
        ftr.open(tr_path);
        ftr << "model,seed,start_floor,t,x,y,yaw_deg,kmh,beta_deg,floor,ramp,pk_total,pk_rem,"
               "gate_open,drifting,scraping,vis_pk,vis_dn,vis_up,target_occ,"
               "raw_st,raw_gas,raw_br,sh_st,sh_gas,sh_br,vel_vis_clr,max_frust_prox,"
               "left_open,right_open,center_open,min_obs_m,dist_goal_m,steer_align\n";
    }

    int n_crashes = 0, n_gates = 0;
    for (const auto& j : jobs) {
        fep << j.ep_csv;
        if (!j.crash_csv.empty()) { fcr << j.crash_csv; ++n_crashes; }
        if (!j.gate_csv.empty()) {
            fgt << j.gate_csv;
            n_gates += static_cast<int>(std::count(j.gate_csv.begin(), j.gate_csv.end(), '\n'));
        }
        if (ftr && !j.trace_csv.empty()) ftr << j.trace_csv;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DIAGNOSE [%s] (pickup_seed=seed): %zu episodes, %d crashes, %d gate-unlocks -> %s (%.2fs)\n",
                opt.model_name.c_str(), jobs.size(), n_crashes, n_gates, opt.out_dir.c_str(), secs);
    return 0;
}

}  // namespace drift::diagnose
