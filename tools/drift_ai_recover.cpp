// Failure-focused recovery trainer for the headless RX-7 drift AI.
//
// The trainer keeps the deployed 256 -> 384 -> 256 -> 10 actor and the legal 30 Hz gamepad /
// strict player-camera pipeline untouched. Starting from an existing policy, it:
//   1. evaluates deterministic standard and perturbed starts on independent dev/validation/holdout splits;
//   2. captures exact Simulation + PlayerCamera/ControllerAdapter snapshots immediately before crashes
//      and low-speed traps;
//   3. searches a small legal corrective maneuver tree from each snapshot in parallel, rejecting a
//      candidate the instant it becomes irreversible (new impact, stall, excess rapid flip);
//   4. stores successful observation/action corrections in a bounded demonstration ring (<= 4 MiB at
//      the default 4096 samples) plus a small behavior-preservation rehearsal set;
//   5. trains only the active output layer first, then the last hidden + output layers if needed;
//   6. accepts a revision only when an independent validation split improves without extra impacts,
//      zero-score starts, circling or zig-zagging; the untouched holdout split reports final generalization;
//   7. checkpoints the current policy, original policy, demonstration memory and progress for resume.
//
// Usage: drift_ai_recover [options]
//   --init-pretrained | --init-bin PATH
//   --out-bin PATH  [--out-cpp PATH]
//   --checkpoint PATH [--resume]
//   --workers N [--passes N] [--search-candidates N] [--max-demos N]
//   --scope auto|output|last2 [--epochs N] [--lr F] [--anchor F]
//   --dev-alt-per-course N [--val-alt-per-course N] [--holdout-alt-per-course N]
//   --ep-seconds S [--search-lead N] [--capture-post N] [--seed N]
//   --self-test
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "drift/drift_ai.hpp"
#include "drift_ai_validation.hpp"

namespace {

using namespace drift;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kActiveOutCount = 7;
constexpr std::array<std::size_t, kActiveOutCount> kActiveOut{0, 1, 2, 3, 4, 7, 8};
constexpr std::array<float, kActiveOutCount> kOutputWeight{4.0f, 2.0f, 2.0f, 0.5f, 0.5f, 1.5f, 1.0f};
constexpr std::array<bool, kActiveOutCount> kOutputTanh{true, false, false, false, false, true, true};
constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
constexpr float kAxisMaxF = 32767.0f;

struct FastRng {
    std::uint64_t state{1};
    explicit FastRng(std::uint64_t seed = 1) : state(seed) {}
    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11U) * (1.0 / 9007199254740992.0);
    }
    int rand_index(int n) noexcept {
        return static_cast<int>(next_u64() % static_cast<std::uint64_t>(std::max(1, n)));
    }
};

inline float sigmoid_f(float x) noexcept {
    if (!std::isfinite(x)) return 0.5f;
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

struct Config {
    bool init_pretrained{true};
    std::string init_bin{};
    std::string out_bin{};
    std::string out_cpp{};
    std::string checkpoint{};
    bool resume{false};
    bool self_test{false};
    int workers{3};
    int passes{2};
    int search_candidates{16};
    int max_demos{4096};
    int max_preserve{2048};
    std::string scope{"auto"};
    int epochs{0};
    int trials{6};
    double lr{5.0e-5};
    double anchor{3.0e-2};
    double demo_weight{1.0};
    double preserve_weight{4.2};
    std::string outputs{"all"};
    std::uint64_t train_seed_offset{0};
    int dev_alt_per_course{6};
    int val_alt_per_course{6};
    int holdout_alt_per_course{8};
    double ep_seconds{60.0};
    int search_lead{12};
    int capture_post{15};
    std::uint64_t seed{20261230};
    bool allow_shift{false};
    bool allow_cam_switch{false};
    DriverSetup setup{};
};

// ---------------------------------------------------------------------------------------------
// Exact roll state: value-copyable Simulation + PlayerCamera + ControllerAdapter + driver state.
// Copying this struct is an exact snapshot of the closed-loop physics/controller system.
// ---------------------------------------------------------------------------------------------
struct RollState {
    Simulation sim{};
    PlayerCamera camera{};
    ControllerAdapter adapter{};
    AiInputShaper shaper{};
    ControllerInput last_pad{};
    bool camera_initialized{false};
    bool trans_synced{false};
    int shift_cooldown{0};
    int cam_cooldown{0};
    int control_step{0};
    int stall_steps{0};
    int impacts{0};
    int rapid_flips{0};
    bool armed{false};
    bool stalled{false};
};

struct StartCondition {
    Level level{Level::TokyoB2};
    Garage garage{};
    bool standard{true};
    int alt_index{0};
};

struct StepOutcome {
    std::array<float, kAiObsDim> obs{};
    ControllerInput base_pad{};
    ControllerInput applied_pad{};
    bool crashed{false};
    bool stalled_now{false};
    bool ramp_entered{false};
    bool floor_changed{false};
    float speed_kmh{0.0f};
    float drift_angle{0.0f};
};

struct ActionSegment {
    int steps{0};
    bool keep_steer{false};
    bool steer_is_delta{false};
    float steer{0.0f};
    bool keep_pedals{false};
    float gas{0.0f};
    float brake{0.0f};
    bool handbrake{false};
    bool clutch{false};
};

struct Candidate {
    std::array<ActionSegment, 2> segments{};
    int segment_count{0};
    int total_steps() const noexcept {
        int n = 0;
        for (int i = 0; i < segment_count; ++i) n += segments[static_cast<std::size_t>(i)].steps;
        return n;
    }
};

void apply_segment_to_pad(ControllerInput& pad, const ControllerInput& base_pad,
                          const ActionSegment& seg) noexcept {
    float base_steer =
        std::clamp(static_cast<float>(base_pad.left_stick_x) / kAxisMaxF, -1.0f, 1.0f);
    if (!seg.keep_steer) {
        float steer = seg.steer_is_delta ? (base_steer + seg.steer) : seg.steer;
        steer = std::clamp(steer, -1.0f, 1.0f);
        pad.left_stick_x =
            static_cast<std::int16_t>(std::lround(steer * static_cast<double>(kAxisMaxF)));
    }
    if (!seg.keep_pedals) {
        const float gas = std::clamp(seg.gas, 0.0f, 1.0f);
        const float brake = std::clamp(seg.brake, 0.0f, 1.0f);
        pad.right_trigger =
            static_cast<std::int16_t>(std::lround(gas * static_cast<double>(kAxisMaxF)));
        pad.left_trigger =
            static_cast<std::int16_t>(std::lround(brake * static_cast<double>(kAxisMaxF)));
        pad.button_a = seg.handbrake;
        pad.button_x = seg.clutch;
    }
}

const ActionSegment* active_segment(const Candidate& cand, int k) noexcept {
    int acc = 0;
    for (int i = 0; i < cand.segment_count; ++i) {
        const ActionSegment& s = cand.segments[static_cast<std::size_t>(i)];
        acc += s.steps;
        if (k < acc) return &s;
    }
    return nullptr;
}

void init_roll_state(RollState& st, const StartCondition& cond, const DriverSetup& setup) {
    st = RollState{};
    const VehicleParams vp = apply_driver_setup(VehicleParams{}, setup);
    st.sim = Simulation(vp, cond.garage);
    st.camera.reset(setup.camera_mode);
    st.camera.update(0.0f, st.sim.state(), st.sim.garage());
    st.camera_initialized = true;
    st.adapter.reset();
    st.last_pad = ControllerInput{};
}

StepOutcome roll_step(RollState& st, const PolicyWeights& weights, const DriverSetup& setup,
                      const Candidate* cand, int override_step, bool stop_on_failure,
                      bool keep_shift_disabled) {
    StepOutcome out{};
    if (!st.camera_initialized) {
        st.camera.update(0.0f, st.sim.state(), st.sim.garage());
        st.camera_initialized = true;
    } else {
        st.camera.update(kCtrlDt, st.sim.state(), st.sim.garage());
    }
    const CameraView view = st.camera.view();
    extract_observation(st.sim, view, st.last_pad, out.obs);

    std::array<float, kAiActDim> logits{};
    evaluate_policy(weights, out.obs, logits);
    ControllerInput base_pad = decode_controller_action(logits, st.shift_cooldown, st.cam_cooldown);
    ControllerInput command_pad = base_pad;
    if (cand != nullptr) {
        if (const ActionSegment* seg = active_segment(*cand, override_step); seg != nullptr) {
            apply_segment_to_pad(command_pad, base_pad, *seg);
        }
    }
    if (keep_shift_disabled) {
        command_pad.button_lb = false;
        command_pad.button_rb = false;
    }
    const ControllerInput shaped_pad = st.shaper.apply(command_pad);
    out.base_pad = base_pad;
    out.applied_pad = command_pad;
    st.last_pad = shaped_pad;

    st.adapter.apply_camera_input(shaped_pad, st.camera);
    ControlInput ctrl = st.adapter.to_control_input(shaped_pad);
    if (!st.trans_synced) {
        st.trans_synced = true;
        if (setup.manual_transmission != st.sim.state().manual) ctrl.toggle_auto = true;
    }
    ControlInput first = ctrl;
    ctrl.shift = 0;
    ctrl.toggle_auto = false;

    bool crashed = false;
    bool ramp_entered = false;
    bool floor_changed = false;
    const int prev_floor = st.sim.state().floor_index;
    const int prev_ramp = st.sim.state().ramp_index;

    for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
        const DriftScore& before = st.sim.score();
        const double prev_combo = before.combo;
        st.sim.step(sub == 0 ? first : ctrl);
        const DriftScore& sc = st.sim.score();
        const double hard_thresh =
            st.sim.params().mass * st.sim.garage().combo_crash_speed * 0.55;
        const bool hit = sc.combo_lost_to_impact ||
                          (prev_combo == 0.0 && st.sim.last_impact_impulse() > hard_thresh);
        if (hit) {
            crashed = true;
            if (stop_on_failure) break;
        }
    }
    const CarState& end_st = st.sim.state();
    const DriftScore& end_sc = st.sim.score();
    if (end_st.floor_index != prev_floor) floor_changed = true;
    if (prev_ramp < 0 && end_st.ramp_index >= 0) ramp_entered = true;
    if (crashed) ++st.impacts;
    if (end_sc.rapid_flips > st.rapid_flips) st.rapid_flips = end_sc.rapid_flips;

    ++st.control_step;
    const double speed = length(end_st.vel);
    if (speed > 5.0) st.armed = true;
    if (!crashed && st.armed) {
        if (speed < 4.5 && !end_sc.drifting) {
            st.stall_steps += (speed < 1.8) ? 2 : 1;
        } else {
            st.stall_steps = 0;
        }
    }
    // Recovery exercises allow up to 4 s of low-speed maneuvering (enough to release throttle,
    // reverse away from an obstacle, reorient and rejoin), rather than the trainer's 0.78 s hard
    // stall termination. This is what makes trapped-state recovery actually learnable.
    constexpr int kRecoveryStallLimit = 120;
    const bool stalled_now = st.stall_steps >= kRecoveryStallLimit;
    if (stalled_now) st.stalled = true;

    out.crashed = crashed;
    out.stalled_now = stalled_now;
    out.ramp_entered = ramp_entered;
    out.floor_changed = floor_changed;
    out.speed_kmh = static_cast<float>(speed * 3.6);
    out.drift_angle = static_cast<float>(end_sc.angle_deg);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Compact demonstration memory + preservation rehearsal memory.
// ---------------------------------------------------------------------------------------------
struct DemoSample {
    std::array<float, kAiObsDim> obs{};
    std::array<float, kActiveOutCount> target{};
    float weight{1.0f};
};

std::array<float, kActiveOutCount> action_targets(const ControllerInput& pad) noexcept {
    return {
        std::clamp(static_cast<float>(pad.left_stick_x) / kAxisMaxF, -1.0f, 1.0f),
        std::clamp(static_cast<float>(std::max<std::int16_t>(pad.right_trigger, 0)) / kAxisMaxF,
                    0.0f, 1.0f),
        std::clamp(static_cast<float>(std::max<std::int16_t>(pad.left_trigger, 0)) / kAxisMaxF,
                    0.0f, 1.0f),
        pad.button_a ? 1.0f : 0.0f,
        pad.button_x ? 1.0f : 0.0f,
        std::clamp(static_cast<float>(pad.right_stick_x) / kAxisMaxF, -1.0f, 1.0f),
        std::clamp(static_cast<float>(pad.right_stick_y) / kAxisMaxF, -1.0f, 1.0f),
    };
}

class DemoMemory {
public:
    explicit DemoMemory(std::size_t capacity = 4096)
        : capacity_(std::max<std::size_t>(1, capacity)), slots_(capacity_) {}

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return capacity_ * sizeof(DemoSample); }

    void clear() noexcept {
        count_ = 0;
        head_ = 0;
    }

    void add(const DemoSample& s) {
        slots_[head_] = s;
        head_ = (head_ + 1u) % capacity_;
        if (count_ < capacity_) ++count_;
    }

    // Chronological iteration from oldest retained sample to newest.
    const DemoSample& at(std::size_t i) const noexcept {
        const std::size_t oldest = (count_ < capacity_) ? 0u : head_;
        return slots_[(oldest + i) % capacity_];
    }

    std::size_t head() const noexcept { return head_; }
    const std::vector<DemoSample>& slots() const noexcept { return slots_; }

    void restore(std::size_t count, std::size_t head, const std::vector<DemoSample>& slots) {
        if (slots.size() != capacity_) return;
        slots_ = slots;
        count_ = std::min(count, capacity_);
        head_ = head % capacity_;
    }

private:
    std::size_t capacity_{4096};
    std::size_t count_{0};
    std::size_t head_{0};
    std::vector<DemoSample> slots_;
};

class PreserveMemory {
public:
    explicit PreserveMemory(std::size_t capacity = 1024)
        : capacity_(std::max<std::size_t>(1, capacity)), slots_(capacity_) {}
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return capacity_ * sizeof(DemoSample); }
    void clear() noexcept {
        count_ = 0;
        head_ = 0;
    }
    void add(const DemoSample& s) {
        slots_[head_] = s;
        head_ = (head_ + 1u) % capacity_;
        if (count_ < capacity_) ++count_;
    }
    const DemoSample& at(std::size_t i) const noexcept {
        const std::size_t oldest = (count_ < capacity_) ? 0u : head_;
        return slots_[(oldest + i) % capacity_];
    }
    const std::vector<DemoSample>& slots() const noexcept { return slots_; }
    std::size_t head() const noexcept { return head_; }
    void restore(std::size_t count, std::size_t head, const std::vector<DemoSample>& slots) {
        if (slots.size() != capacity_) return;
        slots_ = slots;
        count_ = std::min(count, capacity_);
        head_ = head % capacity_;
    }

private:
    std::size_t capacity_{1024};
    std::size_t count_{0};
    std::size_t head_{0};
    std::vector<DemoSample> slots_;
};

// ---------------------------------------------------------------------------------------------
// Pattern-parallelism helper (plain threads, no busy-wait, bounded workers).
// ---------------------------------------------------------------------------------------------
template <typename Fn>
void parallel_for(std::size_t count, int workers, Fn&& fn) {
    if (count == 0) return;
    const int active = std::min<int>(std::max(1, workers), static_cast<int>(count));
    if (active <= 1) {
        for (std::size_t i = 0; i < count; ++i) fn(i, 0);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(active - 1));
    auto run = [&](int tid) {
        while (true) {
            const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i, tid);
        }
    };
    for (int t = 1; t < active; ++t) threads.emplace_back(run, t);
    run(0);
    for (auto& th : threads) th.join();
}

// ---------------------------------------------------------------------------------------------
// Deterministic starts and benchmark summaries.
// ---------------------------------------------------------------------------------------------
Garage clear_spawn_jitter(const Garage& base, double pos_radius, double yaw_radius, FastRng& rng) {
    Garage g = base;
    const VehicleParams vp{};
    for (int attempt = 0; attempt < 64; ++attempt) {
        const double dx = (rng.uniform01() * 2.0 - 1.0) * pos_radius;
        const double dy = (rng.uniform01() * 2.0 - 1.0) * pos_radius;
        const double dyaw = (rng.uniform01() * 2.0 - 1.0) * yaw_radius;
        const Vec2 p = base.spawn_pos + Vec2{dx, dy};
        const double yaw = wrap_angle(base.spawn_yaw + dyaw);
        const OBB box{{p.x + std::cos(yaw) * vp.box_center_x, p.y + std::sin(yaw) * vp.box_center_x},
                      {vp.half_length + 0.50, vp.half_width + 0.50},
                      yaw};
        if (is_clear(g, box)) {
            g.spawn_pos = p;
            g.spawn_yaw = yaw;
            return g;
        }
    }
    return g;
}

std::vector<StartCondition> make_condition_set(std::uint64_t seed, bool include_standard,
                                               int alt_per_course, const char* domain_tag) {
    std::vector<StartCondition> out;
    const auto n_levels = static_cast<std::size_t>(Level::Count);
    std::uint64_t tag = 1469598103934665603ULL;
    for (const char* p = domain_tag; p != nullptr && *p != '\0'; ++p) {
        tag ^= static_cast<std::uint64_t>(static_cast<unsigned char>(*p));
        tag *= 1099511628211ULL;
    }
    if (include_standard) {
        for (std::size_t lv = 0; lv < n_levels; ++lv) {
            StartCondition c{};
            c.level = static_cast<Level>(lv);
            c.garage = make_garage(c.level);
            c.standard = true;
            c.alt_index = -1;
            out.push_back(c);
        }
    }
    for (int a = 0; a < alt_per_course; ++a) {
        for (std::size_t lv = 0; lv < n_levels; ++lv) {
            StartCondition c{};
            c.level = static_cast<Level>(lv);
            c.standard = false;
            c.alt_index = a;
            FastRng rng(seed ^ tag ^ (static_cast<std::uint64_t>(lv + 1) * 0x9E3779B97F4A7C15ULL) ^
                        (static_cast<std::uint64_t>(a + 1) * 0xBF58476D1CE4E5B9ULL));
            c.garage = clear_spawn_jitter(make_garage(c.level), 2.2, 0.35, rng);
            out.push_back(c);
        }
    }
    return out;
}

struct BenchSummary {
    int n{0};
    double mean_score{0.0};
    double mean_pps{0.0};
    int impacts{0};
    int scoring{0};
    int zero{0};
    double drift_fraction{0.0};
    double circle_fraction{0.0};
    double zigzag_fraction{0.0};
    double mean_speed_ms{0.0};
    double mean_mult{0.0};
};

BenchSummary summarize(const std::vector<AiEvalMetrics>& metrics) noexcept {
    BenchSummary s{};
    s.n = static_cast<int>(metrics.size());
    if (metrics.empty()) return s;
    for (const auto& m : metrics) {
        s.mean_score += m.total_score;
        s.mean_pps += m.points_per_second;
        s.impacts += m.impacts;
        if (m.total_score >= 1000.0) ++s.scoring;
        if (m.total_score < 1.0) ++s.zero;
        s.drift_fraction += m.drift_fraction;
        s.circle_fraction += m.circle_fraction;
        s.zigzag_fraction += m.zigzag_fraction;
        s.mean_speed_ms += m.mean_speed_ms;
        s.mean_mult += m.max_multiplier;
    }
    const double inv = 1.0 / static_cast<double>(s.n);
    s.mean_score *= inv;
    s.mean_pps *= inv;
    s.drift_fraction *= inv;
    s.circle_fraction *= inv;
    s.zigzag_fraction *= inv;
    s.mean_speed_ms *= inv;
    s.mean_mult *= inv;
    return s;
}

double quality_objective(const BenchSummary& s) noexcept {
    if (s.n <= 0) return -1e18;
    const double impacts_per_run = static_cast<double>(s.impacts) / static_cast<double>(s.n);
    const double scoring_rate = static_cast<double>(s.scoring) / static_cast<double>(s.n);
    const double zero_rate = static_cast<double>(s.zero) / static_cast<double>(s.n);
    const double activity = std::clamp(s.mean_speed_ms / 10.0, 0.0, 1.0);
    return s.mean_score / 1000.0 + 1.5 * scoring_rate - 0.75 * zero_rate -
           0.80 * impacts_per_run + 0.50 * s.drift_fraction + 0.15 * activity -
           2.0 * s.circle_fraction - 4.0 * s.zigzag_fraction;
}

std::vector<AiEvalMetrics> evaluate_conditions(const PolicyWeights& weights,
                                               const std::vector<StartCondition>& conds,
                                               double seconds, const DriverSetup& setup,
                                               int workers) {
    std::vector<AiEvalMetrics> out(conds.size());
    parallel_for(conds.size(), workers, [&](std::size_t i, int) {
        out[i] =
            evaluate_policy_headless(weights, conds[static_cast<std::size_t>(i)].garage, seconds,
                                     VehicleParams{}, setup);
    });
    return out;
}

// ---------------------------------------------------------------------------------------------
// Failure capture + local corrective search.
// ---------------------------------------------------------------------------------------------
struct CapturedFailure {
    StartCondition cond{};
    RollState snapshot{};
    double base_final_score{0.0};
    int base_final_impacts{0};
    int failure_kind{0};  // 0 = impact, 1 = low-speed trap
    int failure_step{0};
    std::array<float, kAiActDim> dummy_logits{};
};

struct BaseDevRun {
    double final_score{0.0};
    int impacts{0};
    bool stalled{false};
    bool captured{false};
    CapturedFailure failure{};
    std::vector<DemoSample> preserve_samples;
};

BaseDevRun capture_dev_run(const StartCondition& cond, const PolicyWeights& weights,
                           const Config& cfg) {
    BaseDevRun out{};
    RollState st{};
    init_roll_state(st, cond, cfg.setup);
    const int max_steps = std::max(
        30, static_cast<int>(std::llround(cfg.ep_seconds * (Simulation::kHz / kAiControlSubsteps))));
    constexpr std::size_t kRing = 48;
    std::array<RollState, kRing> ring{};
    int failure_kind = -1;
    int failure_step = -1;
    bool stuck_saved = false;
    RollState stuck_snapshot{};
    int stuck_step = -1;
    RollState failure_snapshot{};
    double final_score = 0.0;
    bool stalled = false;
    std::vector<DemoSample> preserve;
    preserve.reserve(120);

    for (int t = 0; t < max_steps; ++t) {
        ring[static_cast<std::size_t>(t) % kRing] = st;
        const int prev_stall = st.stall_steps;
        const int prev_impacts = st.impacts;
        const StepOutcome so = roll_step(st, weights, cfg.setup, nullptr, 0, false, false);
        // Broad behavior-preservation rehearsal from every dev trajectory (pre-impact states).
        if (t % 12 == 0 && preserve.size() < 150 && st.impacts == 0 &&
            length(st.sim.state().vel) > 2.5) {
            DemoSample s{};
            s.obs = so.obs;
            s.target = action_targets(so.applied_pad);
            s.weight = 1.0f;
            preserve.push_back(s);
        }
        if (st.stall_steps == 0) {
            // A recovery/reset ended the previous low-speed sequence; the next one must capture
            // a fresh snapshot at its own beginning rather than reusing an unrelated state.
            stuck_saved = false;
        }
        if (st.stall_steps > 0 && prev_stall == 0) {
            // Save the exact state at the start of every new low-speed/stuck sequence.
            stuck_saved = true;
            stuck_snapshot = ring[static_cast<std::size_t>(t) % kRing];
            stuck_step = t;
        }
        if (st.impacts > prev_impacts && failure_kind < 0) {
            failure_kind = 0;
            failure_step = t;
            const int lead = std::min(cfg.search_lead, t);
            const int snap_step = std::max(0, t - lead);
            failure_snapshot = ring[static_cast<std::size_t>(snap_step) % kRing];
            failure_snapshot.control_step = snap_step;
        }
        if (st.stall_steps >= 120 && failure_kind < 0) {
            failure_kind = 1;
            failure_step = t;
            failure_snapshot = stuck_saved ? stuck_snapshot : ring[static_cast<std::size_t>(t) % kRing];
            failure_snapshot.control_step = stuck_saved ? stuck_step : t;
            stalled = true;
            break;
        }
    }
    const DriftScore& final_sc = st.sim.score();
    final_score = final_sc.total + final_sc.combo;
    // If no hard impact/stall but the run scored near zero, treat a captured stuck start as failure.
    if (failure_kind < 0 && stuck_saved && final_score < 500.0) {
        failure_kind = 2;
        failure_step = stuck_step;
        failure_snapshot = stuck_snapshot;
        failure_snapshot.control_step = stuck_step;
    }

    out.final_score = final_score;
    out.impacts = st.impacts;
    out.stalled = stalled;
    if (failure_kind >= 0) {
        out.captured = true;
        out.failure.cond = cond;
        out.failure.base_final_score = final_score;
        out.failure.base_final_impacts = st.impacts;
        out.failure.failure_kind = failure_kind;
        out.failure.failure_step = failure_step;
        out.failure.snapshot = failure_snapshot;
    }
    out.preserve_samples = std::move(preserve);
    return out;
}

std::vector<Candidate> build_candidates(const RollState& snap) {
    const CarState& cs = snap.sim.state();
    const double beta = body_slip_angle(cs);
    const float counter = (beta >= 0.0) ? -1.0f : 1.0f;
    std::vector<Candidate> v;
    auto add2 = [&](ActionSegment a, ActionSegment b) {
        Candidate c{};
        c.segments[0] = a;
        c.segments[1] = b;
        c.segment_count = 2;
        v.push_back(c);
    };
    auto add1 = [&](ActionSegment a) {
        Candidate c{};
        c.segments[0] = a;
        c.segment_count = 1;
        v.push_back(c);
    };

    // 1-3: lift / brake / hard brake while keeping the policy's steering.
    add1({.steps = 6, .keep_steer = true, .keep_pedals = false, .gas = 0.0f, .brake = 0.0f});
    add1({.steps = 6, .keep_steer = true, .keep_pedals = false, .gas = 0.0f, .brake = 1.0f});
    add1({.steps = 12, .keep_steer = true, .keep_pedals = false, .gas = 0.0f, .brake = 1.0f});
    // 4-7: steer out of trouble with light braking, both directions.
    add1({.steps = 8, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 0.35f});
    add1({.steps = 8, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 0.35f});
    add1({.steps = 6, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.8f,
          .brake = 0.0f});
    add1({.steps = 6, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.8f,
          .brake = 0.0f});
    // 8-11: countersteer / add bias relative to the current policy steering.
    add1({.steps = 8, .steer_is_delta = true, .steer = counter * 0.85f, .keep_pedals = false,
          .gas = 0.0f, .brake = 0.25f});
    add1({.steps = 8, .steer_is_delta = true, .steer = -counter * 0.85f, .keep_pedals = false,
          .gas = 0.0f, .brake = 0.25f});
    add1({.steps = 6, .steer_is_delta = true, .steer = counter * 0.65f, .keep_pedals = true});
    // 12-14: handbrake-assisted rotations.
    add1({.steps = 6, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 0.0f, .handbrake = true});
    add1({.steps = 6, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 0.0f, .handbrake = true});
    // 15-18: reverse out (brake at standstill) then rejoin forward with the drifting policy.
    add1({.steps = 24, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 1.0f});
    add1({.steps = 24, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 1.0f});
    // 19-20: brake transfer then committed throttle in the opposite steer direction.
    add2({.steps = 8, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 1.0f},
         {.steps = 10, .keep_steer = false, .steer = -0.8f, .keep_pedals = false, .gas = 0.8f,
          .brake = 0.0f});
    add2({.steps = 8, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 1.0f},
         {.steps = 10, .keep_steer = false, .steer = 0.8f, .keep_pedals = false, .gas = 0.8f,
          .brake = 0.0f});
    // 21-24: reverse then rejoin forward.
    add2({.steps = 16, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 1.0f},
         {.steps = 12, .steer_is_delta = false, .steer = -0.6f, .keep_pedals = false, .gas = 0.75f,
          .brake = 0.0f});
    add2({.steps = 16, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 1.0f},
         {.steps = 12, .steer_is_delta = false, .steer = 0.6f, .keep_pedals = false, .gas = 0.75f,
          .brake = 0.0f});
    // 25-28: longer steering commitments and a throttle pulse.
    add1({.steps = 12, .keep_steer = false, .steer = 1.0f, .keep_pedals = false, .gas = 0.45f,
          .brake = 0.0f});
    add1({.steps = 12, .keep_steer = false, .steer = -1.0f, .keep_pedals = false, .gas = 0.45f,
          .brake = 0.0f});
    add1({.steps = 4, .keep_steer = true, .keep_pedals = false, .gas = 1.0f, .brake = 0.0f});
    add1({.steps = 8, .keep_steer = false, .steer = 0.0f, .keep_pedals = false, .gas = 0.0f,
          .brake = 0.0f});
    return v;
}

struct CandidateResult {
    bool accepted{false};
    bool early_rejected{false};
    int steps_run{0};
    int reject_reason{0};  // 0 none, 1 impact, 2 stall, 3 rapid flip
    double final_score{0.0};
    int max_consecutive_drift{0};
    int new_flips{0};
    std::vector<DemoSample> demos;
};

CandidateResult evaluate_candidate(const CapturedFailure& failure, const Candidate& cand,
                                   const PolicyWeights& weights, const Config& cfg,
                                   const std::vector<StartCondition>& conditions_unused) {
    (void)conditions_unused;
    CandidateResult res{};
    RollState st = failure.snapshot;
    const int start_step = st.control_step;
    const int max_steps = std::max(
        30, static_cast<int>(std::llround(cfg.ep_seconds * (Simulation::kHz / kAiControlSubsteps))));
    const int total_override = cand.total_steps();
    const int capture_until = total_override + std::max(0, cfg.capture_post);
    const int base_flips = st.rapid_flips;
    int consecutive = 0;

    for (int k = 0; st.control_step < max_steps; ++k) {
        const bool capture = k < capture_until;
        const StepOutcome so = roll_step(st, weights, cfg.setup, &cand, k, true, false);
        res.steps_run = k + 1;
        if (so.crashed) {
            res.early_rejected = true;
            res.reject_reason = 1;
            return res;
        }
        // Give a trapped car up to 8 s of low-speed maneuvering to reverse out and rejoin.
        if (st.stall_steps >= 240) {
            res.early_rejected = true;
            res.reject_reason = 2;
            return res;
        }
        const int new_flips = st.rapid_flips - base_flips;
        if (new_flips > 2) {
            res.early_rejected = true;
            res.reject_reason = 3;
            return res;
        }
        if (st.sim.score().drifting) {
            ++consecutive;
            res.max_consecutive_drift = std::max(res.max_consecutive_drift, consecutive);
        } else {
            consecutive = 0;
        }
        if (capture) {
            DemoSample s{};
            s.obs = so.obs;
            s.target = action_targets(so.applied_pad);
            s.weight = (k < total_override) ? 1.0f : 0.45f;
            res.demos.push_back(s);
        }
    }
    const DriftScore& sc = st.sim.score();
    res.final_score = sc.total + sc.combo;
    res.new_flips = st.rapid_flips - base_flips;
    const double target_score = std::max(1000.0, failure.base_final_score + 250.0);
    const double final_speed = length(st.sim.state().vel);
    const bool sustained = res.max_consecutive_drift >= 30;
    const bool clean_finish = st.stall_steps < 90 && (final_speed > 1.2 || sc.drifting);
    res.accepted = res.final_score >= target_score && res.new_flips <= 2 && sustained && clean_finish;
    (void)start_step;
    if (!res.accepted) res.demos.clear();
    return res;
}

// Restores a snapshot and confirms it continues bit-identically to the original closed-loop run.
bool verify_snapshot_roundtrip() {
    StartCondition cond{};
    cond.level = Level::TokyoB2;
    cond.garage = make_tokyo_garage();
    RollState st{};
    init_roll_state(st, cond, DriverSetup{});
    const PolicyWeights& w = pretrained_drift_policy();
    for (int t = 0; t < 45; ++t) (void)roll_step(st, w, DriverSetup{}, nullptr, 0, false, false);
    RollState copy = st;
    RollState restored = copy;
    for (int t = 0; t < 60; ++t) {
        const StepOutcome a = roll_step(st, w, DriverSetup{}, nullptr, 0, false, false);
        const StepOutcome b = roll_step(restored, w, DriverSetup{}, nullptr, 0, false, false);
        if (!(st.sim.state() == restored.sim.state()) ||
            !(st.sim.score() == restored.sim.score()) || st.sim.ticks() != restored.sim.ticks() ||
            st.sim.last_impact_impulse() != restored.sim.last_impact_impulse() ||
            st.stall_steps != restored.stall_steps || st.impacts != restored.impacts ||
            a.crashed != b.crashed || a.stalled_now != b.stalled_now ||
            std::memcmp(a.obs.data(), b.obs.data(), kAiObsDim * sizeof(float)) != 0) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Selective network training (frozen earlier layers; active 7 output rows only).
// ---------------------------------------------------------------------------------------------
void compute_hidden2(const PolicyWeights& w, const std::array<float, kAiObsDim>& x,
                     std::array<float, kAiHidden2>& h2) noexcept {
    evaluate_policy_hidden2(w, x, h2);
}

void compute_hidden1(const PolicyWeights& w, const std::array<float, kAiObsDim>& x,
                     std::array<float, kAiHidden1>& h1) noexcept {
    const float* w1 = w.data.data();
    const float* b1 = w1 + kAiW1Size;
    for (std::size_t i = 0; i < kAiHidden1; ++i) {
        float s = b1[i];
        const float* row = w1 + i * kAiObsDim;
        for (std::size_t j = 0; j < kAiObsDim; ++j) s += row[j] * x[j];
        h1[i] = std::tanh(s);
    }
}

struct AdamBuffers {
    std::vector<float> m;
    std::vector<float> v;
    int step{0};
    void init(std::size_t n) {
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        step = 0;
    }
};

void adam_step_index(PolicyWeights& w, const std::vector<float>& grad,
                     const PolicyWeights& base, AdamBuffers& ab, std::size_t idx,
                     float lr, float anchor, std::size_t collective_n) {
    const float g = grad[idx] + anchor * (w.data[idx] - base.data[idx]);
    constexpr float kB1 = 0.9f;
    constexpr float kB2 = 0.999f;
    constexpr float kEps = 1e-8f;
    const float mi = kB1 * ab.m[idx] + (1.0f - kB1) * g;
    const float vi = kB2 * ab.v[idx] + (1.0f - kB2) * g * g;
    ab.m[idx] = mi;
    ab.v[idx] = vi;
    const float inv_bc1 = 1.0f / (1.0f - std::pow(kB1, static_cast<float>(ab.step)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(kB2, static_cast<float>(ab.step)));
    w.data[idx] -= lr * (mi * inv_bc1) / (std::sqrt(vi * inv_bc2) + kEps);
    (void)collective_n;
}

struct TrainingSet {
    std::vector<DemoSample> samples;
    std::array<float, kActiveOutCount> out_scale{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
};

std::array<float, kActiveOutCount> output_scale_for(const std::string& mode) {
    std::array<float, kActiveOutCount> mask{};
    auto enable = [&](const char* name) {
        if (std::strcmp(name, "steer") == 0) mask[0] = 1.0f;
        else if (std::strcmp(name, "gas") == 0) mask[1] = 1.0f;
        else if (std::strcmp(name, "brake") == 0) mask[2] = 1.0f;
        else if (std::strcmp(name, "handbrake") == 0) mask[3] = 1.0f;
        else if (std::strcmp(name, "clutch") == 0) mask[4] = 1.0f;
        else if (std::strcmp(name, "cam_x") == 0) mask[5] = 1.0f;
        else if (std::strcmp(name, "cam_y") == 0) mask[6] = 1.0f;
    };
    if (mode == "all") {
        mask.fill(1.0f);
    } else if (mode == "drive") {
        mask[0] = mask[1] = mask[2] = 1.0f;
    } else if (mode == "pedals") {
        mask[1] = mask[2] = 1.0f;
    } else {
        std::string_view v(mode);
        while (!v.empty()) {
            const std::size_t comma = v.find(',');
            const std::string_view tok = (comma == std::string_view::npos) ? v : v.substr(0, comma);
            char buf[32];
            const std::size_t n = std::min<std::size_t>(tok.size(), sizeof(buf) - 1u);
            std::memcpy(buf, tok.data(), n);
            buf[n] = '\0';
            enable(buf);
            if (comma == std::string_view::npos) break;
            v.remove_prefix(comma + 1u);
        }
    }
    return mask;
}

TrainingSet merge_training_set(const DemoMemory& demos, const PreserveMemory& preserve,
                               float demo_weight, float preserve_weight,
                               const std::string& outputs) {
    TrainingSet ts;
    ts.out_scale = output_scale_for(outputs);
    ts.samples.reserve(demos.size() + preserve.size());
    for (std::size_t i = 0; i < demos.size(); ++i) {
        DemoSample s = demos.at(i);
        s.weight *= demo_weight;
        ts.samples.push_back(s);
    }
    for (std::size_t i = 0; i < preserve.size(); ++i) {
        DemoSample s = preserve.at(i);
        s.weight *= preserve_weight;
        ts.samples.push_back(s);
    }
    return ts;
}

void compute_loss_and_dy(const float* y_active, const DemoSample& s, float inv_weight_sum,
                         const std::array<float, kActiveOutCount>& out_scale, float* dy_out,
                         double& loss_acc) noexcept {
    for (std::size_t a = 0; a < kActiveOutCount; ++a) {
        const float scale = out_scale[a];
        if (scale <= 0.0f) {
            dy_out[a] = 0.0f;
            continue;
        }
        const float y = y_active[a];
        const float t = s.target[a];
        const float sw = s.weight * inv_weight_sum;
        const float ow = kOutputWeight[a] * scale;
        if (kOutputTanh[a]) {
            const float p = std::tanh(y);
            const float e = p - t;
            loss_acc += static_cast<double>(ow * e * e * sw);
            dy_out[a] = ow * 2.0f * e * (1.0f - p * p) * sw;
        } else {
            const float p = sigmoid_f(y);
            const float e = p - t;
            loss_acc += static_cast<double>(ow * e * e * sw);
            dy_out[a] = ow * 2.0f * e * p * (1.0f - p) * sw;
        }
    }
}

PolicyWeights train_output_scope(const PolicyWeights& base, const TrainingSet& ts, int epochs,
                                 double lr_start, double anchor, std::uint64_t seed) {
    PolicyWeights w = base;
    const std::size_t n = ts.samples.size();
    if (n == 0) return w;
    std::vector<std::array<float, kAiHidden2>> h2(n);
    for (std::size_t i = 0; i < n; ++i) compute_hidden2(base, ts.samples[i].obs, h2[i]);

    const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
    const std::size_t b3_off = w3_off + kAiW3Size;
    std::vector<float> grad(kAiParamCount, 0.0f);
    AdamBuffers ab;
    ab.init(kAiParamCount);
    FastRng rng(seed ^ 0x6f7574707574ULL);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    constexpr std::size_t kBatch = 128;
    for (int ep = 0; ep < epochs; ++ep) {
        for (std::size_t i = n - 1; i > 0; --i) {
            std::swap(order[i], order[static_cast<std::size_t>(rng.rand_index(static_cast<int>(i + 1)))]);
        }
        const double frac = static_cast<double>(ep) / static_cast<double>(std::max(1, epochs - 1));
        const float lr = static_cast<float>(lr_start *
                                            (0.85 * 0.5 * (1.0 + std::cos(kPi * frac)) + 0.15));
        double epoch_loss = 0.0;
        for (std::size_t start = 0; start < n; start += kBatch) {
            const std::size_t end = std::min(start + kBatch, n);
            float weight_sum = 0.0f;
            for (std::size_t k = start; k < end; ++k) weight_sum += ts.samples[order[k]].weight;
            const float inv_ws = 1.0f / std::max(weight_sum, 1e-6f);
            std::array<float, kActiveOutCount * kAiHidden2> dw{};
            std::array<float, kActiveOutCount> db{};
            double batch_loss = 0.0;
            for (std::size_t k = start; k < end; ++k) {
                const std::size_t si = order[k];
                const DemoSample& s = ts.samples[si];
                const auto& hv = h2[si];
                float y[kActiveOutCount]{};
                for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                    const std::size_t row = kActiveOut[a];
                    const float* wr = w.data.data() + w3_off + row * kAiHidden2;
                    float sum = w.data[b3_off + row];
                    for (std::size_t j = 0; j < kAiHidden2; ++j) sum += wr[j] * hv[j];
                    y[a] = sum;
                }
                float dy[kActiveOutCount]{};
                compute_loss_and_dy(y, s, inv_ws, ts.out_scale, dy, batch_loss);
                for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                    db[a] += dy[a];
                    float* dwr = dw.data() + a * kAiHidden2;
                    for (std::size_t j = 0; j < kAiHidden2; ++j) dwr[j] += dy[a] * hv[j];
                }
            }
            epoch_loss += batch_loss;
            std::fill(grad.begin(), grad.end(), 0.0f);
            for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                const std::size_t row = kActiveOut[a];
                std::memcpy(grad.data() + w3_off + row * kAiHidden2,
                            dw.data() + a * kAiHidden2, kAiHidden2 * sizeof(float));
                grad[b3_off + row] = db[a];
            }
            ++ab.step;
            for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                const std::size_t row = kActiveOut[a];
                for (std::size_t j = 0; j < kAiHidden2; ++j) {
                    const std::size_t idx = w3_off + row * kAiHidden2 + j;
                    adam_step_index(w, grad, base, ab, idx, lr, static_cast<float>(anchor), n);
                }
                adam_step_index(w, grad, base, ab, b3_off + row, lr, static_cast<float>(anchor), n);
            }
        }
        (void)epoch_loss;
    }
    return w;
}

PolicyWeights train_last2_scope(const PolicyWeights& base, const TrainingSet& ts, int epochs,
                                double lr_start, double anchor, std::uint64_t seed) {
    PolicyWeights w = base;
    const std::size_t n = ts.samples.size();
    if (n == 0) return w;
    std::vector<std::array<float, kAiHidden1>> h1(n);
    for (std::size_t i = 0; i < n; ++i) compute_hidden1(base, ts.samples[i].obs, h1[i]);

    const std::size_t w2_off = kAiW1Size + kAiB1Size;
    const std::size_t b2_off = w2_off + kAiW2Size;
    const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
    const std::size_t b3_off = w3_off + kAiW3Size;
    std::vector<float> grad(kAiParamCount, 0.0f);
    AdamBuffers ab;
    ab.init(kAiParamCount);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    FastRng rng(seed ^ 0x6c61737432ULL);
    constexpr std::size_t kBatch = 64;
    for (int ep = 0; ep < epochs; ++ep) {
        for (std::size_t i = n - 1; i > 0; --i) {
            std::swap(order[i], order[static_cast<std::size_t>(rng.rand_index(static_cast<int>(i + 1)))]);
        }
        const double frac = static_cast<double>(ep) / static_cast<double>(std::max(1, epochs - 1));
        const float lr = static_cast<float>(lr_start *
                                            (0.85 * 0.5 * (1.0 + std::cos(kPi * frac)) + 0.15));
        for (std::size_t start = 0; start < n; start += kBatch) {
            const std::size_t end = std::min(start + kBatch, n);
            float weight_sum = 0.0f;
            for (std::size_t k = start; k < end; ++k) weight_sum += ts.samples[order[k]].weight;
            const float inv_ws = 1.0f / std::max(weight_sum, 1e-6f);
            std::vector<float> dw2(kAiW2Size, 0.0f);
            std::vector<float> db2(kAiHidden2, 0.0f);
            std::array<float, kActiveOutCount * kAiHidden2> dw3{};
            std::array<float, kActiveOutCount> db3{};
            double batch_loss = 0.0;
            for (std::size_t k = start; k < end; ++k) {
                const std::size_t si = order[k];
                const DemoSample& s = ts.samples[si];
                const auto& h1v = h1[si];
                alignas(16) std::array<float, kAiHidden2> h2{};
                for (std::size_t i = 0; i < kAiHidden2; ++i) {
                    const float* wr = w.data.data() + w2_off + i * kAiHidden1;
                    float sum = w.data[b2_off + i];
                    for (std::size_t j = 0; j < kAiHidden1; ++j) sum += wr[j] * h1v[j];
                    h2[i] = std::tanh(sum);
                }
                float y[kActiveOutCount]{};
                for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                    const std::size_t row = kActiveOut[a];
                    const float* wr = w.data.data() + w3_off + row * kAiHidden2;
                    float sum = w.data[b3_off + row];
                    for (std::size_t j = 0; j < kAiHidden2; ++j) sum += wr[j] * h2[j];
                    y[a] = sum;
                }
                float dy[kActiveOutCount]{};
                compute_loss_and_dy(y, s, inv_ws, ts.out_scale, dy, batch_loss);
                std::array<float, kAiHidden2> dh2{};
                for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                    const std::size_t row = kActiveOut[a];
                    db3[a] += dy[a];
                    const float* wr = w.data.data() + w3_off + row * kAiHidden2;
                    float* dwr = dw3.data() + a * kAiHidden2;
                    for (std::size_t j = 0; j < kAiHidden2; ++j) {
                        dwr[j] += dy[a] * h2[j];
                        dh2[j] += dy[a] * wr[j];
                    }
                }
                for (std::size_t i = 0; i < kAiHidden2; ++i) {
                    const float dz2 = dh2[i] * (1.0f - h2[i] * h2[i]);
                    db2[i] += dz2;
                    float* dr = dw2.data() + i * kAiHidden1;
                    for (std::size_t j = 0; j < kAiHidden1; ++j) dr[j] += dz2 * h1v[j];
                }
            }
            (void)batch_loss;
            std::fill(grad.begin(), grad.end(), 0.0f);
            std::memcpy(grad.data() + w2_off, dw2.data(), kAiW2Size * sizeof(float));
            std::memcpy(grad.data() + b2_off, db2.data(), kAiHidden2 * sizeof(float));
            for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                const std::size_t row = kActiveOut[a];
                std::memcpy(grad.data() + w3_off + row * kAiHidden2,
                            dw3.data() + a * kAiHidden2, kAiHidden2 * sizeof(float));
                grad[b3_off + row] = db3[a];
            }
            ++ab.step;
            for (std::size_t i = 0; i < kAiW2Size; ++i) {
                adam_step_index(w, grad, base, ab, w2_off + i, lr, static_cast<float>(anchor), n);
            }
            for (std::size_t i = 0; i < kAiHidden2; ++i) {
                adam_step_index(w, grad, base, ab, b2_off + i, lr, static_cast<float>(anchor), n);
            }
            for (std::size_t a = 0; a < kActiveOutCount; ++a) {
                const std::size_t row = kActiveOut[a];
                for (std::size_t j = 0; j < kAiHidden2; ++j) {
                    adam_step_index(w, grad, base, ab, w3_off + row * kAiHidden2 + j, lr,
                                    static_cast<float>(anchor), n);
                }
                adam_step_index(w, grad, base, ab, b3_off + row, lr, static_cast<float>(anchor), n);
            }
        }
    }
    return w;
}

// ---------------------------------------------------------------------------------------------
// Weight + checkpoint IO.
// ---------------------------------------------------------------------------------------------
bool read_weights_bin(const std::string& path, PolicyWeights& w) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(w.data.data()),
            static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    return static_cast<bool>(in) &&
           in.gcount() == static_cast<std::streamsize>(w.data.size() * sizeof(float));
}

bool write_weights_bin(const std::string& path, const PolicyWeights& w) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(w.data.data()),
              static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    return static_cast<bool>(out);
}

const char* camera_enum_lit(CameraMode m) noexcept {
    switch (m) {
        case CameraMode::Chase: return "CameraMode::Chase";
        case CameraMode::Low: return "CameraMode::Low";
        case CameraMode::Wide: return "CameraMode::Wide";
        case CameraMode::Bonnet: return "CameraMode::Bonnet";
        case CameraMode::Tv: return "CameraMode::Tv";
        case CameraMode::Orbit: return "CameraMode::Orbit";
        default: return "CameraMode::Wide";
    }
}

const char* diff_enum_lit(DiffType d) noexcept {
    switch (d) {
        case DiffType::TwoWayLsd: return "DiffType::TwoWayLsd";
        case DiffType::OnePointFiveWayLsd: return "DiffType::OnePointFiveWayLsd";
        case DiffType::Torsen: return "DiffType::Torsen";
        case DiffType::Spool: return "DiffType::Spool";
        case DiffType::Open: return "DiffType::Open";
        default: return "DiffType::TwoWayLsd";
    }
}

const char* engine_enum_lit(EngineMap e) noexcept {
    return (e == EngineMap::Stock) ? "EngineMap::Stock" : "EngineMap::StreetTune";
}

std::string format_weight_cpp(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g",
                  static_cast<double>(std::isfinite(v) ? v : 0.0f));
    std::string lit(buf);
    if (lit.find_first_of(".eE") == std::string::npos) lit += ".0";
    lit += 'f';
    return lit;
}

bool write_weights_cpp(const std::string& path, const PolicyWeights& w, const DriverSetup& setup,
                       const std::string& comment) {
    if (validation::is_bundled_driver(path) && !validation::verify_descent(w, setup)) {
        std::fprintf(stderr, "Refusing to replace the bundled driver after a failed descent test.\n");
        return false;
    }
    std::ofstream out(path);
    if (!out) return false;
    out << "#include \"drift/drift_ai.hpp\"\n\n";
    out << "namespace drift {\n\n";
    if (!comment.empty()) out << "// " << comment << "\n";
    out << "const DriverSetup& pretrained_drift_setup() noexcept {\n";
    out << "    static constexpr DriverSetup kSetup{\n";
    out << "        .camera_mode = " << camera_enum_lit(setup.camera_mode) << ",\n";
    out << "        .diff_type = " << diff_enum_lit(setup.diff_type) << ",\n";
    out << "        .engine_map = " << engine_enum_lit(setup.engine_map) << ",\n";
    out << "        .manual_transmission = " << (setup.manual_transmission ? "true" : "false")
        << ",\n";
    out << "    };\n";
    out << "    return kSetup;\n";
    out << "}\n\n";
    out << "const PolicyWeights& pretrained_drift_policy() noexcept {\n";
    out << "    static constexpr PolicyWeights kWeights{{\n";
    for (std::size_t i = 0; i < w.data.size(); ++i) {
        if (i % 8 == 0) out << "        ";
        out << format_weight_cpp(w.data[i]);
        if (i + 1 < w.data.size()) out << ",";
        if (i % 8 == 7 || i + 1 == w.data.size()) out << "\n";
        else out << " ";
    }
    out << "    }};\n";
    out << "    return kWeights;\n";
    out << "}\n\n";
    out << "}  // namespace drift\n";
    return static_cast<bool>(out);
}

struct CheckpointHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t demo_capacity;
    std::uint32_t demo_count;
    std::uint32_t demo_head;
    std::uint32_t preserve_capacity;
    std::uint32_t preserve_count;
    std::uint32_t preserve_head;
    std::uint32_t passes_done;
    std::uint32_t reserved;
};

bool write_checkpoint(const std::string& path, const PolicyWeights& origin,
                      const PolicyWeights& current, std::uint32_t passes_done,
                      const DemoMemory& demos, const PreserveMemory& preserve) {
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    CheckpointHeader h{};
    std::memcpy(h.magic, "DRFTREC1", 8);
    h.version = 1;
    h.demo_capacity = static_cast<std::uint32_t>(demos.capacity());
    h.demo_count = static_cast<std::uint32_t>(demos.size());
    h.demo_head = static_cast<std::uint32_t>(demos.head());
    h.preserve_capacity = static_cast<std::uint32_t>(preserve.capacity());
    h.preserve_count = static_cast<std::uint32_t>(preserve.size());
    h.preserve_head = static_cast<std::uint32_t>(preserve.head());
    h.passes_done = passes_done;
    out.write(reinterpret_cast<const char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    out.write(reinterpret_cast<const char*>(origin.data.data()),
              static_cast<std::streamsize>(origin.data.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(current.data.data()),
              static_cast<std::streamsize>(current.data.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(demos.slots().data()),
              static_cast<std::streamsize>(demos.slots().size() * sizeof(DemoSample)));
    out.write(reinterpret_cast<const char*>(preserve.slots().data()),
              static_cast<std::streamsize>(preserve.slots().size() * sizeof(DemoSample)));
    out.flush();
    if (!out) return false;
    out.close();
#ifdef _WIN32
    // MoveFileEx replaces an existing destination atomically without deleting it first.
    const std::filesystem::path tmp_path(tmp);
    const std::filesystem::path dst_path(path);
    if (!MoveFileExW(tmp_path.c_str(), dst_path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code cleanup;
        std::filesystem::remove(tmp_path, cleanup);
        return false;
    }
    return true;
#else
    // POSIX rename(2) atomically replaces the destination; a failed rename preserves the old file.
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::error_code cleanup;
        std::filesystem::remove(tmp, cleanup);
        return false;
    }
    return true;
#endif
}

bool read_checkpoint(const std::string& path, PolicyWeights& origin, PolicyWeights& current,
                     std::uint32_t& passes_done, DemoMemory& demos, PreserveMemory& preserve) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    CheckpointHeader h{};
    in.read(reinterpret_cast<char*>(&h), static_cast<std::streamsize>(sizeof(h)));
    if (!in || std::memcmp(h.magic, "DRFTREC1", 8) != 0 || h.version != 1) return false;
    if (h.demo_capacity != demos.capacity() || h.preserve_capacity != preserve.capacity()) {
        return false;
    }
    in.read(reinterpret_cast<char*>(origin.data.data()),
            static_cast<std::streamsize>(origin.data.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(current.data.data()),
            static_cast<std::streamsize>(current.data.size() * sizeof(float)));
    std::vector<DemoSample> dslots(demos.capacity());
    std::vector<DemoSample> pslots(preserve.capacity());
    in.read(reinterpret_cast<char*>(dslots.data()),
            static_cast<std::streamsize>(dslots.size() * sizeof(DemoSample)));
    in.read(reinterpret_cast<char*>(pslots.data()),
            static_cast<std::streamsize>(pslots.size() * sizeof(DemoSample)));
    if (!in) return false;
    demos.restore(h.demo_count, h.demo_head, dslots);
    preserve.restore(h.preserve_count, h.preserve_head, pslots);
    passes_done = h.passes_done;
    return true;
}

std::vector<StartCondition> make_guard_conditions();
bool guard_conditions_pass(const PolicyWeights& w, const std::vector<StartCondition>& guards,
                           const DriverSetup& setup, int workers, std::string& detail);
bool accept_revision(const BenchSummary& base, const BenchSummary& cand,
                     const BenchSummary& base_std, const BenchSummary& cand_std,
                     std::string& reason);

// ---------------------------------------------------------------------------------------------
// Self-test.
// ---------------------------------------------------------------------------------------------
bool run_self_test() {
    bool ok = true;
    auto report = [&](const char* name, bool pass) {
        std::printf("recover self-test %-24s -> %s\n", name, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    };

    report("exact_snapshot_restore", verify_snapshot_roundtrip());

    DemoMemory mem(8);
    for (int i = 0; i < 12; ++i) {
        DemoSample s{};
        s.obs.fill(static_cast<float>(i));
        s.target.fill(0.1f * static_cast<float>(i));
        mem.add(s);
    }
    bool cap_ok = mem.size() == 8 && mem.at(0).obs[0] == 4.0f && mem.at(7).obs[0] == 11.0f;
    report("bounded_demo_ring", cap_ok);

    // Forward parity of the cached-hidden forward path against the deployed evaluator.
    {
        PolicyWeights w = pretrained_drift_policy();
        std::array<float, kAiObsDim> x{};
        for (std::size_t j = 0; j < kAiObsDim; ++j) x[j] = 0.01f * static_cast<float>(static_cast<int>(j) - 128);
        std::array<float, kAiHidden2> h2{};
        compute_hidden2(w, x, h2);
        std::array<float, kAiActDim> y_cached{};
        evaluate_policy_from_hidden2(w, h2, y_cached);
        std::array<float, kAiActDim> y_ref{};
        evaluate_policy(w, x, y_ref);
        const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
        const std::size_t b3_off = w3_off + kAiW3Size;
        double max_cached_err = 0.0;
        double max_scalar_rel = 0.0;
        for (std::size_t a = 0; a < kActiveOutCount; ++a) {
            const std::size_t o = kActiveOut[a];
            max_cached_err = std::max(max_cached_err,
                                      std::abs(static_cast<double>(y_cached[o] - y_ref[o])));
            float y = w.data[b3_off + o];
            for (std::size_t j = 0; j < kAiHidden2; ++j) {
                y += w.data[w3_off + o * kAiHidden2 + j] * h2[j];
            }
            const double scale = std::max(1.0, std::abs(static_cast<double>(y_ref[o])));
            max_scalar_rel = std::max(max_scalar_rel,
                                      std::abs(static_cast<double>(y - y_ref[o])) / scale);
        }
        report("cached_forward_parity", max_cached_err < 1e-6 && max_scalar_rel < 1e-5);
    }

    // Selective update: active output rows change, frozen layer 1/2 weights stay byte-identical.
    PolicyWeights base = pretrained_drift_policy();
    DemoMemory dmem(16);
    PreserveMemory pmem(4);
    for (int i = 0; i < 8; ++i) {
        DemoSample s{};
        for (std::size_t j = 0; j < kAiObsDim; ++j) s.obs[j] = 0.05f * static_cast<float>((i * 7 + static_cast<int>(j)) % 13 - 6);
        s.target = {0.5f, 0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        s.weight = 1.0f;
        dmem.add(s);
    }
    TrainingSet ts = merge_training_set(dmem, pmem, 1.0f, 1.0f, "all");
    PolicyWeights trained = train_output_scope(base, ts, 2, 1e-3, 0.0f, 123);
    const std::size_t frozen = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
    bool frozen_ok = std::equal(base.data.begin(), base.data.begin() + static_cast<std::ptrdiff_t>(frozen),
                                trained.data.begin());
    bool finite_ok = true;
    bool changed = false;
    for (float x : trained.data) finite_ok = finite_ok && std::isfinite(x);
    for (std::size_t i = frozen; i < kAiParamCount; ++i) {
        if (trained.data[i] != base.data[i]) changed = true;
    }
    report("selective_output_update", frozen_ok && finite_ok && changed);

    // Early rejection on a synthetic high-speed wall impact (independent of policy weights).
    Config cfg{};
    Garage crash_garage = make_tokyo_garage();
    crash_garage.obstacles.clear();
    crash_garage.walls.clear();
    crash_garage.tower.reset();
    crash_garage.connected_tower = false;
    crash_garage.surface_variation = false;
    crash_garage.spawn_pos = {0.0, 0.0};
    crash_garage.spawn_yaw = 0.0;
    crash_garage.walls.push_back(Wall{{-1.0, 0.0}, -10.0});  // drivable x <= 10 m
    StartCondition crash_cond{};
    crash_cond.level = Level::TokyoB2;
    crash_cond.garage = crash_garage;
    crash_cond.standard = true;
    RollState crash_state{};
    init_roll_state(crash_state, crash_cond, DriverSetup{});
    CarState car = make_rest_state(crash_state.sim.params(), {2.0, 0.0}, 0.0);
    car.vel = {22.0, 0.0};
    car.gear = 2;
    car.engine_rpm = 6000.0;
    car.boost = 0.5;
    car.wheel_omega.fill(22.0 / crash_state.sim.params().wheel_radius);
    crash_state.sim.set_state(car);
    CapturedFailure crash_fail{};
    crash_fail.cond = crash_cond;
    crash_fail.snapshot = crash_state;
    crash_fail.failure_kind = 0;
    Candidate straight{};
    ActionSegment full_throttle{};
    full_throttle.steps = 600;
    full_throttle.keep_steer = false;
    full_throttle.steer = 0.0f;
    full_throttle.keep_pedals = false;
    full_throttle.gas = 1.0f;
    full_throttle.brake = 0.0f;
    straight.segments[0] = full_throttle;
    straight.segment_count = 1;
    std::vector<StartCondition> unused;
    const CandidateResult early = evaluate_candidate(crash_fail, straight, base, cfg, unused);
    const int max_steps = static_cast<int>(
        std::llround(cfg.ep_seconds * (Simulation::kHz / kAiControlSubsteps)));
    report("early_irreversible_reject",
           early.early_rejected && early.reject_reason == 1 && early.steps_run < max_steps);

    // Protected regression gate: canonical perturbed starts pass for the shipped policy and fail
    // for an all-zero policy, so a candidate cannot trade away existing generalization.
    std::string guard_detail;
    const auto guards = make_guard_conditions();
    const bool shipped_guard =
        guard_conditions_pass(base, guards, DriverSetup{}, 1, guard_detail);
    PolicyWeights zero_weights{};
    std::string zero_detail;
    const bool zero_guard =
        guard_conditions_pass(zero_weights, guards, DriverSetup{}, 1, zero_detail);
    report("protected_guard_gate", shipped_guard && !zero_guard);

    // Validation gate must accept a strict Pareto improvement and reject zero-score or impact regressions.
    {
        BenchSummary vb{};
        vb.n = 49;
        vb.mean_score = 2000.0;
        vb.impacts = 20;
        vb.scoring = 25;
        vb.zero = 5;
        vb.drift_fraction = 0.40;
        vb.circle_fraction = 0.02;
        vb.zigzag_fraction = 0.001;
        vb.mean_speed_ms = 18.0;
        BenchSummary vc = vb;
        vc.mean_score = 2100.0;
        vc.impacts = 19;
        vc.scoring = 26;
        vc.zero = 4;
        vc.drift_fraction = 0.42;
        BenchSummary sb = vb;
        sb.n = 7;
        sb.mean_score = 4000.0;
        sb.impacts = 2;
        sb.scoring = 6;
        sb.zero = 1;
        BenchSummary sc = sb;
        sc.mean_score = 4050.0;
        sc.impacts = 2;
        sc.scoring = 6;
        sc.zero = 0;
        std::string r1, r2, r3;
        const bool good = accept_revision(vb, vc, sb, sc, r1);
        BenchSummary vc_zero = vc;
        vc_zero.zero = 6;
        const bool bad_zero = !accept_revision(vb, vc_zero, sb, sc, r2);
        BenchSummary vc_imp = vc;
        vc_imp.impacts = 22;
        const bool bad_impact = !accept_revision(vb, vc_imp, sb, sc, r3);
        report("validation_gate", good && bad_zero && bad_impact);
    }

    // Checkpoint round-trip.
    const std::string ck = (std::filesystem::temp_directory_path() / "drift_recover_selftest.ckpt").string();
    PolicyWeights origin = base;
    PolicyWeights cur = trained;
    PreserveMemory pm(4);
    const bool wrote = write_checkpoint(ck, origin, cur, 2, dmem, pm);
    // Overwrite an existing checkpoint to exercise replacement without deleting it first.
    const bool overwrote = write_checkpoint(ck, origin, cur, 3, dmem, pm);
    DemoMemory d2(16);
    PreserveMemory p2(4);
    PolicyWeights o2{}, c2{};
    std::uint32_t p2done = 0;
    const bool read = wrote && overwrote && read_checkpoint(ck, o2, c2, p2done, d2, p2);
    const bool ck_ok =
        read && p2done == 3 && d2.size() == dmem.size() &&
        std::memcmp(o2.data.data(), origin.data.data(), kAiParamCount * sizeof(float)) == 0 &&
        std::memcmp(c2.data.data(), cur.data.data(), kAiParamCount * sizeof(float)) == 0;
    std::error_code ec;
    std::filesystem::remove(ck, ec);
    report("checkpoint_roundtrip", ck_ok);

    return ok;
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--init-bin") {
            const char* v = need("--init-bin");
            if (!v) return false;
            cfg.init_pretrained = false;
            cfg.init_bin = v;
        } else if (a == "--init-pretrained") {
            cfg.init_pretrained = true;
            cfg.init_bin.clear();
        } else if (a == "--out-bin") {
            const char* v = need("--out-bin");
            if (!v) return false;
            cfg.out_bin = v;
        } else if (a == "--out-cpp") {
            const char* v = need("--out-cpp");
            if (!v) return false;
            cfg.out_cpp = v;
        } else if (a == "--checkpoint") {
            const char* v = need("--checkpoint");
            if (!v) return false;
            cfg.checkpoint = v;
        } else if (a == "--resume") {
            cfg.resume = true;
        } else if (a == "--workers") {
            const char* v = need("--workers");
            if (!v) return false;
            cfg.workers = std::clamp(std::atoi(v), 1, 32);
        } else if (a == "--passes") {
            const char* v = need("--passes");
            if (!v) return false;
            cfg.passes = std::max(0, std::atoi(v));
        } else if (a == "--search-candidates") {
            const char* v = need("--search-candidates");
            if (!v) return false;
            cfg.search_candidates = std::clamp(std::atoi(v), 1, 32);
        } else if (a == "--max-demos") {
            const char* v = need("--max-demos");
            if (!v) return false;
            cfg.max_demos = std::clamp(std::atoi(v), 64, 16384);
        } else if (a == "--scope") {
            const char* v = need("--scope");
            if (!v) return false;
            if (std::strcmp(v, "auto") != 0 && std::strcmp(v, "output") != 0 &&
                std::strcmp(v, "last2") != 0) {
                std::fprintf(stderr, "unknown --scope: %s (expected auto|output|last2)\n", v);
                return false;
            }
            cfg.scope = v;
        } else if (a == "--epochs") {
            const char* v = need("--epochs");
            if (!v) return false;
            cfg.epochs = std::clamp(std::atoi(v), 1, 200);
        } else if (a == "--trials") {
            const char* v = need("--trials");
            if (!v) return false;
            cfg.trials = std::clamp(std::atoi(v), 1, 64);
        } else if (a == "--lr") {
            const char* v = need("--lr");
            if (!v) return false;
            cfg.lr = std::atof(v);
        } else if (a == "--anchor") {
            const char* v = need("--anchor");
            if (!v) return false;
            cfg.anchor = std::max(0.0, std::atof(v));
        } else if (a == "--demo-weight") {
            const char* v = need("--demo-weight");
            if (!v) return false;
            cfg.demo_weight = std::max(0.0, std::atof(v));
        } else if (a == "--preserve-weight") {
            const char* v = need("--preserve-weight");
            if (!v) return false;
            cfg.preserve_weight = std::max(0.0, std::atof(v));
        } else if (a == "--outputs") {
            const char* v = need("--outputs");
            if (!v) return false;
            cfg.outputs = v;
        } else if (a == "--dev-alt-per-course") {
            const char* v = need("--dev-alt-per-course");
            if (!v) return false;
            cfg.dev_alt_per_course = std::clamp(std::atoi(v), 0, 32);
        } else if (a == "--val-alt-per-course") {
            const char* v = need("--val-alt-per-course");
            if (!v) return false;
            cfg.val_alt_per_course = std::clamp(std::atoi(v), 0, 32);
        } else if (a == "--holdout-alt-per-course") {
            const char* v = need("--holdout-alt-per-course");
            if (!v) return false;
            cfg.holdout_alt_per_course = std::clamp(std::atoi(v), 0, 32);
        } else if (a == "--ep-seconds") {
            const char* v = need("--ep-seconds");
            if (!v) return false;
            cfg.ep_seconds = std::atof(v);
        } else if (a == "--search-lead") {
            const char* v = need("--search-lead");
            if (!v) return false;
            cfg.search_lead = std::clamp(std::atoi(v), 1, 47);
        } else if (a == "--capture-post") {
            const char* v = need("--capture-post");
            if (!v) return false;
            cfg.capture_post = std::clamp(std::atoi(v), 0, 90);
        } else if (a == "--seed") {
            const char* v = need("--seed");
            if (!v) return false;
            cfg.seed = static_cast<std::uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (a == "--train-seed") {
            const char* v = need("--train-seed");
            if (!v) return false;
            cfg.train_seed_offset = static_cast<std::uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (a == "--allow-shift") {
            cfg.allow_shift = true;
        } else if (a == "--allow-cam-switch") {
            cfg.allow_cam_switch = true;
        } else if (a == "--self-test") {
            cfg.self_test = true;
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: drift_ai_recover [--init-pretrained | --init-bin PATH] [--out-bin PATH]\n"
                "  [--out-cpp PATH] [--checkpoint PATH [--resume]] [--workers N] [--passes N]\n"
                "  [--search-candidates N] [--max-demos N] [--scope auto|output|last2]\n"
                "  [--trials N] [--epochs N] [--lr F] [--anchor F] [--demo-weight F]\n"
                "  [--preserve-weight F] [--outputs all|drive|steer,gas,brake,...]\n"
                "  [--dev-alt-per-course N] [--val-alt-per-course N] [--holdout-alt-per-course N]\n"
                "  [--ep-seconds S] [--search-lead N] [--capture-post N] [--seed N]\n"
                "  [--train-seed N] [--allow-shift] [--allow-cam-switch] [--self-test]\n");
            return false;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argv[i]);
            return false;
        }
    }
    return cfg.ep_seconds > 1.0 && cfg.workers >= 1;
}

std::string summary_line(const BenchSummary& s) {
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "n=%d mean=%.1f impacts=%d scored=%d/%d zero=%d drift=%.0f%% circ=%.1f%% zz=%.1f%% speed=%.1f",
                  s.n, s.mean_score, s.impacts, s.scoring, s.n, s.zero,
                  s.drift_fraction * 100.0, s.circle_fraction * 100.0,
                  s.zigzag_fraction * 100.0, s.mean_speed_ms * 3.6);
    return buf;
}

bool accept_revision(const BenchSummary& base, const BenchSummary& cand,
                     const BenchSummary& base_std, const BenchSummary& cand_std,
                     std::string& reason) {
    const double qb = quality_objective(base);
    const double qc = quality_objective(cand);
    char buf[320];
    if (qc <= qb + 0.01) {
        std::snprintf(buf, sizeof(buf), "quality %.3f -> %.3f (need > +0.01)", qb, qc);
        reason = buf;
        return false;
    }
    if (cand.mean_score <= base.mean_score + 1.0) {
        std::snprintf(buf, sizeof(buf), "mean score %.1f -> %.1f (need > +1)",
                      base.mean_score, cand.mean_score);
        reason = buf;
        return false;
    }
    if (cand.impacts > base.impacts) {
        std::snprintf(buf, sizeof(buf), "impacts %d -> %d", base.impacts, cand.impacts);
        reason = buf;
        return false;
    }
    if (cand.zero > base.zero) {
        std::snprintf(buf, sizeof(buf), "zero-score starts %d -> %d", base.zero, cand.zero);
        reason = buf;
        return false;
    }
    if (cand.scoring < base.scoring) {
        std::snprintf(buf, sizeof(buf), "scoring starts %d -> %d", base.scoring, cand.scoring);
        reason = buf;
        return false;
    }
    if (cand.circle_fraction > base.circle_fraction + 0.01) {
        std::snprintf(buf, sizeof(buf), "circling %.1f%% -> %.1f%%",
                      base.circle_fraction * 100.0, cand.circle_fraction * 100.0);
        reason = buf;
        return false;
    }
    if (cand.zigzag_fraction > base.zigzag_fraction + 0.005) {
        std::snprintf(buf, sizeof(buf), "zig-zag %.1f%% -> %.1f%%",
                      base.zigzag_fraction * 100.0, cand.zigzag_fraction * 100.0);
        reason = buf;
        return false;
    }
    if (base_std.n > 0) {
        if (cand_std.mean_score < base_std.mean_score - 60.0) {
            std::snprintf(buf, sizeof(buf), "standard mean %.1f -> %.1f (allowed -60)",
                          base_std.mean_score, cand_std.mean_score);
            reason = buf;
            return false;
        }
        if (cand_std.scoring < base_std.scoring) {
            std::snprintf(buf, sizeof(buf), "standard scoring starts %d -> %d",
                          base_std.scoring, cand_std.scoring);
            reason = buf;
            return false;
        }
        if (cand_std.zero > base_std.zero) {
            std::snprintf(buf, sizeof(buf), "standard zero starts %d -> %d",
                          base_std.zero, cand_std.zero);
            reason = buf;
            return false;
        }
    }
    reason = "accepted: validation objective and generalization gates improved";
    return true;
}

BenchSummary subset_summary(const std::vector<AiEvalMetrics>& all,
                            const std::vector<StartCondition>& conds, bool standard) {
    std::vector<AiEvalMetrics> sub;
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (conds[i].standard == standard) sub.push_back(all[i]);
    }
    return summarize(sub);
}

// Protected regression starts matching the repository's existing perturbed-spawn checks.
std::vector<StartCondition> make_guard_conditions() {
    const std::array<std::pair<Vec2, double>, 3> perturbations{{
        {{2.0, -1.0}, 0.25},
        {{-2.0, 1.5}, -0.30},
        {{3.5, -1.5}, -0.20},
    }};
    std::vector<StartCondition> out;
    for (const auto& [offset, dyaw] : perturbations) {
        StartCondition c{};
        c.level = Level::TokyoB2;
        c.garage = make_tokyo_garage();
        c.garage.spawn_pos += offset;
        c.garage.spawn_yaw = wrap_angle(c.garage.spawn_yaw + dyaw);
        c.standard = false;
        c.alt_index = -2;
        out.push_back(c);
    }
    return out;
}

bool guard_conditions_pass(const PolicyWeights& w, const std::vector<StartCondition>& guards,
                           const DriverSetup& setup, int workers, std::string& detail) {
    const auto metrics = evaluate_conditions(w, guards, 30.0, setup, workers);
    bool ok = true;
    double score_sum = 0.0;
    for (std::size_t i = 0; i < metrics.size(); ++i) {
        const auto& m = metrics[i];
        score_sum += m.total_score;
        if (m.impacts > 1 || m.total_score < 900.0 || m.circle_fraction > 0.06) ok = false;
    }
    const BenchSummary s = summarize(metrics);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "guard n=%d sum=%.0f mean=%.1f impacts=%d circ=%.1f%%",
                  s.n, score_sum, s.mean_score, s.impacts, s.circle_fraction * 100.0);
    detail = buf;
    return ok;
}

}  // namespace

int drift_main(int argc, char** argv) {
    Config cfg{};
    if (!parse_args(argc, argv, cfg)) return 1;
    if (validation::is_bundled_driver(cfg.out_bin) || validation::is_bundled_driver(cfg.checkpoint)) {
        std::fprintf(stderr, "The bundled driver is C++ source, use --out-cpp.\n");
        return 1;
    }
    if (cfg.self_test) return run_self_test() ? 0 : 1;

    const auto start_time = Clock::now();
    const std::clock_t cpu_start = std::clock();

    PolicyWeights origin{};
    PolicyWeights current{};
    if (cfg.init_pretrained) {
        origin = pretrained_drift_policy();
        current = origin;
    } else if (!read_weights_bin(cfg.init_bin, origin)) {
        std::fprintf(stderr, "failed to read --init-bin %s\n", cfg.init_bin.c_str());
        return 1;
    }
    current = origin;

    DemoMemory demos(static_cast<std::size_t>(cfg.max_demos));
    PreserveMemory preserve(static_cast<std::size_t>(cfg.max_preserve));
    std::uint32_t passes_done = 0;
    if (cfg.resume && !cfg.checkpoint.empty()) {
        if (!read_checkpoint(cfg.checkpoint, origin, current, passes_done, demos, preserve)) {
            std::fprintf(stderr, "failed to read/validate checkpoint %s\n", cfg.checkpoint.c_str());
            return 1;
        }
        std::printf("Resumed checkpoint %s at pass %u (demos=%zu preserve=%zu)\n",
                    cfg.checkpoint.c_str(), passes_done, demos.size(), preserve.size());
    }

    const std::uint64_t split_seed = cfg.seed;
    const auto dev_conds =
        make_condition_set(split_seed, true, cfg.dev_alt_per_course, "dev");
    const auto guard_conds = make_guard_conditions();
    const auto val_conds =
        make_condition_set(split_seed, true, cfg.val_alt_per_course, "validation");
    const auto hold_conds =
        make_condition_set(split_seed, false, cfg.holdout_alt_per_course, "holdout");

    std::printf(
        "drift_ai_recover: actor=%zu params, workers=%d, passes=%d, candidates=%d, demo_cap=%zu (%.2f MiB) + preserve=%zu (%.2f MiB)\n",
        kAiParamCount, cfg.workers, cfg.passes, cfg.search_candidates, demos.capacity(),
        static_cast<double>(demos.bytes()) / (1024.0 * 1024.0), preserve.capacity(),
        static_cast<double>(preserve.bytes()) / (1024.0 * 1024.0));
    std::printf("  splits: dev=%zu (7 standard + %zu alt), validation=%zu, holdout=%zu, guard=%zu, ep=%.0fs\n",
                dev_conds.size(), static_cast<std::size_t>(dev_conds.size() - 7),
                val_conds.size(), hold_conds.size(), guard_conds.size(), cfg.ep_seconds);

    std::vector<AiEvalMetrics> holdout_base_metrics =
        evaluate_conditions(origin, hold_conds, cfg.ep_seconds, cfg.setup, cfg.workers);
    const BenchSummary holdout_base = summarize(holdout_base_metrics);

    for (int pass = 0; pass < cfg.passes; ++pass) {
        const int pass_id = static_cast<int>(passes_done) + 1;
        std::printf("\n=== Recovery pass %d/%d ===\n", pass_id, static_cast<int>(passes_done) + cfg.passes);
        std::fflush(stdout);

        // 1. Baseline validation objective for the current policy.
        std::vector<AiEvalMetrics> val_base_metrics =
            evaluate_conditions(current, val_conds, cfg.ep_seconds, cfg.setup, cfg.workers);
        const BenchSummary val_base = summarize(val_base_metrics);
        const BenchSummary val_base_std = subset_summary(val_base_metrics, val_conds, true);
        std::printf("  validation baseline: %s\n", summary_line(val_base).c_str());

        // 2. Evaluate dev starts and capture pre-failure snapshots + preserve rehearsal samples.
        const auto t_search = Clock::now();
        std::vector<BaseDevRun> dev_runs(dev_conds.size());
        parallel_for(dev_conds.size(), cfg.workers, [&](std::size_t i, int) {
            dev_runs[i] = capture_dev_run(dev_conds[i], current, cfg);
        });
        std::vector<CapturedFailure> failures;
        failures.reserve(dev_runs.size());
        int clean_dev = 0;
        for (auto& r : dev_runs) {
            if (r.captured) failures.push_back(r.failure);
            else if (r.impacts == 0 && !r.stalled) ++clean_dev;
            for (const auto& s : r.preserve_samples) {
                if (preserve.size() >= preserve.capacity()) break;
                preserve.add(s);
            }
        }
        std::printf("  dev: %zu starts, %zu failures captured, %d clean; preserve memory=%zu samples\n",
                    dev_conds.size(), failures.size(), clean_dev, preserve.size());

        // 3. Local corrective search from each snapshot (bounded workers, early rejection).
        std::atomic<int> solved{0};
        std::atomic<int> attempted{0};
        std::atomic<int> early_rejected{0};
        std::atomic<std::size_t> new_samples{0};
        const auto candidate_lists = [&]() {
            std::vector<std::vector<Candidate>> lists;
            lists.reserve(failures.size());
            for (const auto& f : failures) lists.push_back(build_candidates(f.snapshot));
            return lists;
        }();
        std::vector<std::vector<DemoSample>> solved_demos(failures.size());
        std::vector<std::size_t> solved_candidates(failures.size(), 0);
        parallel_for(failures.size(), cfg.workers, [&](std::size_t fi, int) {
            const auto& cand_list = candidate_lists[fi];
            const int lim = std::min<int>(cfg.search_candidates, static_cast<int>(cand_list.size()));
            for (int ci = 0; ci < lim; ++ci) {
                attempted.fetch_add(1, std::memory_order_relaxed);
                std::vector<StartCondition> unused;
                CandidateResult cr =
                    evaluate_candidate(failures[fi], cand_list[static_cast<std::size_t>(ci)],
                                       current, cfg, unused);
                if (cr.early_rejected) early_rejected.fetch_add(1, std::memory_order_relaxed);
                if (cr.accepted) {
                    solved.fetch_add(1, std::memory_order_relaxed);
                    solved_candidates[fi] = static_cast<std::size_t>(ci);
                    solved_demos[fi] = std::move(cr.demos);
                    new_samples.fetch_add(solved_demos[fi].size(), std::memory_order_relaxed);
                    break;
                }
            }
        });
        for (auto& v : solved_demos) {
            for (auto& s : v) demos.add(s);
        }
        const double search_s = std::chrono::duration<double>(Clock::now() - t_search).count();
        std::printf(
            "  search: solved %d/%zu failures | %d candidates evaluated (%d early-rejected) | +%zu demos | %.2fs\n",
            solved.load(), failures.size(), attempted.load(), early_rejected.load(),
            new_samples.load(), search_s);
        if (demos.size() == 0) {
            std::printf("  no verified corrections available; stopping.\n");
            break;
        }

        // 4. Selective candidate training + independent validation gate.
        std::vector<std::string> scopes;
        if (cfg.scope == "auto") scopes = {"output", "last2"};
        else scopes.emplace_back(cfg.scope);

        bool accepted_any = false;
        PolicyWeights best_policy = current;
        BenchSummary best_val = val_base;
        BenchSummary best_val_std = val_base_std;
        std::string best_scope;
        struct TrialVar {
            double lr_mult;
            double anchor_mult;
            double preserve_mult;
            int epoch_delta;
            std::uint64_t seed_offset;
        };
        static constexpr std::array<TrialVar, 6> kTrials{{
            {1.0, 1.0, 1.0, 0, 0},
            {0.8, 1.0, 1.0, 0, 1},
            {1.2, 1.0, 1.0, 0, 2},
            {1.0, 1.2, 1.0, 0, 3},
            {1.0, 0.8, 1.1, -1, 4},
            {0.6, 1.0, 1.2, 1, 5},
        }};
        for (const auto& scope : scopes) {
            const int base_epochs = cfg.epochs > 0 ? cfg.epochs : (scope == "output" ? 8 : 6);
            bool scope_done = false;
            for (int ti = 0; ti < cfg.trials && !scope_done; ++ti) {
                TrialVar tv{};
                if (ti < static_cast<int>(kTrials.size())) {
                    tv = kTrials[static_cast<std::size_t>(ti)];
                } else {
                    FastRng trng(cfg.seed ^ (0x747269616cULL * static_cast<std::uint64_t>(ti + 1)));
                    const double u1 = trng.uniform01();
                    const double u2 = trng.uniform01();
                    const double u3 = trng.uniform01();
                    const double u4 = trng.uniform01();
                    tv.lr_mult = 0.45 + 1.35 * u1;
                    tv.anchor_mult = 0.55 + 1.7 * u2;
                    tv.preserve_mult = 0.75 + 0.85 * u3;
                    tv.epoch_delta = -2 + static_cast<int>(u4 * 7.0);
                    tv.seed_offset = static_cast<std::uint64_t>(ti);
                }
                const int epochs = std::max(1, base_epochs + tv.epoch_delta);
                const double lr = (scope == "last2" ? std::min(cfg.lr, 5.0e-4) : cfg.lr) *
                                  tv.lr_mult;
                const double anchor = cfg.anchor * tv.anchor_mult;
                const double pw = cfg.preserve_weight * tv.preserve_mult;
                const TrainingSet trial_ts = merge_training_set(
                    demos, preserve, static_cast<float>(cfg.demo_weight),
                    static_cast<float>(pw), cfg.outputs);
                const double t0 =
                    std::chrono::duration<double>(Clock::now() - start_time).count();
                const std::uint64_t train_seed =
                    cfg.seed + static_cast<std::uint64_t>(pass_id) + cfg.train_seed_offset +
                    tv.seed_offset * 0x9E3779B97F4A7C15ULL;
                PolicyWeights cand =
                    (scope == "output")
                        ? train_output_scope(current, trial_ts, epochs, lr, anchor, train_seed)
                        : train_last2_scope(current, trial_ts, epochs, lr, anchor, train_seed);
                const auto t_train = Clock::now();
                std::vector<AiEvalMetrics> val_cand_metrics =
                    evaluate_conditions(cand, val_conds, cfg.ep_seconds, cfg.setup, cfg.workers);
                const BenchSummary val_cand = summarize(val_cand_metrics);
                const BenchSummary val_cand_std =
                    subset_summary(val_cand_metrics, val_conds, true);
                std::string reason;
                const bool accept_val =
                    accept_revision(val_base, val_cand, val_base_std, val_cand_std, reason);
                bool accept_guard = true;
                std::string guard_detail;
                if (accept_val) {
                    accept_guard = guard_conditions_pass(cand, guard_conds, cfg.setup,
                                                         cfg.workers, guard_detail);
                    if (!accept_guard) {
                        reason = "protected regression gate failed: " + guard_detail;
                    } else {
                        reason += "; " + guard_detail;
                    }
                }
                const bool accept = accept_val && accept_guard;
                const double eval_s =
                    std::chrono::duration<double>(Clock::now() - t_train).count();
                std::printf(
                    "  %-6s trial=%d ep=%d lr=%.1e anchor=%.2g pw=%.2g | val %s | std=%.1f imp=%d zero=%d | %s (eval %.2fs, wall t=%.1fs)\n",
                    scope.c_str(), ti, epochs, lr, anchor, pw, summary_line(val_cand).c_str(),
                    val_cand_std.mean_score, val_cand_std.impacts, val_cand_std.zero,
                    reason.c_str(), eval_s, t0);
                if (accept) {
                    best_policy = cand;
                    best_val = val_cand;
                    best_val_std = val_cand_std;
                    best_scope = scope + " trial " + std::to_string(ti);
                    accepted_any = true;
                    scope_done = true;
                    break;
                }
            }
            if (accepted_any) break;
        }
        ++passes_done;
        if (accepted_any) {
            current = best_policy;
            const double improvement = best_val.mean_score - val_base.mean_score;
            std::printf("  ACCEPT pass %d (%s): validation mean %.1f -> %.1f (%+.1f), impacts %d -> %d\n",
                        pass_id, best_scope.c_str(), val_base.mean_score, best_val.mean_score,
                        improvement, val_base.impacts, best_val.impacts);
            if (!cfg.out_bin.empty() && !write_weights_bin(cfg.out_bin, current)) {
                std::fprintf(stderr, "failed to write --out-bin %s\n", cfg.out_bin.c_str());
                return 1;
            }
        } else {
            std::printf("  REJECT pass %d: no candidate met the validation gate; current policy retained\n",
                        pass_id);
        }
        if (!cfg.checkpoint.empty() &&
            !write_checkpoint(cfg.checkpoint, origin, current, passes_done, demos, preserve)) {
            std::fprintf(stderr, "failed to write checkpoint %s\n", cfg.checkpoint.c_str());
            return 1;
        }
        if (!accepted_any) break;
    }

    // Final untouched holdout generalization report.
    std::vector<AiEvalMetrics> holdout_final_metrics =
        evaluate_conditions(current, hold_conds, cfg.ep_seconds, cfg.setup, cfg.workers);
    const BenchSummary holdout_final = summarize(holdout_final_metrics);
    const auto std_conds = make_condition_set(split_seed, true, 0, "standard-report");
    const auto std_before_m = evaluate_conditions(origin, std_conds, cfg.ep_seconds, cfg.setup, cfg.workers);
    const auto std_after_m = evaluate_conditions(current, std_conds, cfg.ep_seconds, cfg.setup, cfg.workers);
    const BenchSummary std_before = summarize(std_before_m);
    const BenchSummary std_after = summarize(std_after_m);
    std::printf("\n=== Final independent report ===\n");
    std::printf("standard-before: %s\n", summary_line(std_before).c_str());
    std::printf("standard-after : %s\n", summary_line(std_after).c_str());
    std::printf("holdout-before : %s\n", summary_line(holdout_base).c_str());
    std::printf("holdout-after  : %s\n", summary_line(holdout_final).c_str());
    std::printf("holdout delta  : mean=%+.1f impacts=%+d scored=%+d zero=%+d quality=%+.3f\n",
                holdout_final.mean_score - holdout_base.mean_score,
                holdout_final.impacts - holdout_base.impacts,
                holdout_final.scoring - holdout_base.scoring,
                holdout_final.zero - holdout_base.zero,
                quality_objective(holdout_final) - quality_objective(holdout_base));
    const double wall_s = std::chrono::duration<double>(Clock::now() - start_time).count();
    const double cpu_s = static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC;
    std::printf("memory: demo ring %.2f MiB + preserve %.2f MiB + policy/checkpoint buffers\n",
                static_cast<double>(demos.size() * sizeof(DemoSample)) / (1024.0 * 1024.0),
                static_cast<double>(preserve.size() * sizeof(DemoSample)) / (1024.0 * 1024.0));
    std::printf("time: wall=%.2fs cpu=%.2fs workers=%d efficiency=%.2fx\n\n", wall_s, cpu_s,
                cfg.workers, cpu_s / std::max(wall_s, 1e-6));

    if (!cfg.out_bin.empty() && (current.data != origin.data)) {
        if (!write_weights_bin(cfg.out_bin, current)) {
            std::fprintf(stderr, "failed to write --out-bin %s\n", cfg.out_bin.c_str());
            return 1;
        }
        std::printf("Saved binary weights to %s\n", cfg.out_bin.c_str());
    }
    if (!cfg.out_cpp.empty()) {
        const AiEvalMetrics tm =
            evaluate_policy_headless(current, make_tokyo_garage(), 60.0, VehicleParams{}, cfg.setup);
        char note[320];
        std::snprintf(note, sizeof(note),
                      "Recovery-trained via drift_ai_recover (strict player camera viewpoint [%s, %s, %s, %s], 30 Hz legal gamepad, Tokyo B2F 60s: %.0f pts, %.1f pts/s, %d floors, %d impacts).",
                      camera_mode_name(cfg.setup.camera_mode), diff_name(cfg.setup.diff_type),
                      engine_map_name(cfg.setup.engine_map),
                      cfg.setup.manual_transmission ? "MANUAL" : "AUTO", tm.total_score,
                      tm.points_per_second, tm.floors_visited, tm.impacts);
        if (!write_weights_cpp(cfg.out_cpp, current, cfg.setup, note)) {
            std::fprintf(stderr, "failed to write --out-cpp %s\n", cfg.out_cpp.c_str());
            return 1;
        }
        std::printf("Saved C++ weights to %s\n", cfg.out_cpp.c_str());
    }
    return 0;
}

#ifdef _WIN32
namespace {
struct WinRecoverMainArgs {
    int argc{0};
    char** argv{nullptr};
    int rc{1};
};

DWORD WINAPI win_recover_main_thread(LPVOID param) {
    auto* ctx = static_cast<WinRecoverMainArgs*>(param);
    ctx->rc = drift_main(ctx->argc, ctx->argv);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    // PolicyWeights snapshots and demonstration buffers exceed the default 1 MiB
    // Windows process stack; run the tool on a 32 MiB reserved-stack thread.
    WinRecoverMainArgs ctx{argc, argv, 1};
    HANDLE th = CreateThread(nullptr, 32u * 1024u * 1024u, win_recover_main_thread, &ctx, 0, nullptr);
    if (th == nullptr) return drift_main(argc, argv);
    WaitForSingleObject(th, INFINITE);
    CloseHandle(th);
    return ctx.rc;
}
#else
int main(int argc, char** argv) { return drift_main(argc, argv); }
#endif
