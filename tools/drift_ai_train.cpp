// Headless, muted multi-threaded PPO trainer for the RX-7 drift AI policy.
// Trains the compact ego-centric MLP (drift::PolicyWeights) directly on the 240 Hz physics engine
// through the exact 60 Hz legal 16-bit SDL2 gamepad pipeline (ControllerInput -> ControllerAdapter).
// Zero SDL, zero audio, zero GPU dependencies.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "drift/drift_ai.hpp"

namespace {

using namespace drift;

enum class TrainMode { Tokyo, All, Hybrid, Skidpad };

struct Config {
    TrainMode mode{TrainMode::Hybrid};
    int updates{1200};
    int envs{64};
    int horizon{384};
    int epochs{4};
    int batch_size{512};
    int threads{0};
    double lr_start{4.5e-4};
    double lr_end{4.0e-5};
    double gamma{0.997};
    double gae_lambda{0.95};
    double clip_eps{0.2};
    double vf_coef{0.5};
    double ent_start{0.004};
    double ent_end{0.0003};
    double max_grad_norm{0.5};
    double ep_seconds{60.0};
    double eval_seconds{60.0};
    double jitter_pos{1.8};
    double jitter_yaw{0.25};
    double init_log_std{-0.85};
    double rolling_start_prob{0.0};
    int critic_warmup{0};
    bool allow_shift{true};
    bool no_clip_bonus{false};
    bool zero_lidar_init{false};
    bool init_pretrained{false};
    bool es_polish{false};
    int es_gens{100};
    int es_pop{144};
    double es_sigma_start{0.012};
    double es_sigma_end{0.002};
    double es_lr_start{0.0035};
    double es_lr_end{0.0005};
    std::uint64_t seed{42};
    std::string init_bin{};
    std::string out_bin{};
    std::string out_cpp{};
};

// Fast deterministic SplitMix64 PRNG.
struct FastRng {
    std::uint64_t state;
    explicit FastRng(std::uint64_t s) noexcept : state(s) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float normal() noexcept {
        const double u1 = std::max(uniform01(), 1e-12);
        const double u2 = uniform01();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(kTau * u2));
    }
};

constexpr float kAxisMax = 32767.0f;
constexpr float kHalfLog2Pi = 0.9189385332046727f;

float sigmoid_f(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

float softplus_f(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

std::int16_t quantize_signed(float v) noexcept {
    const float c = std::clamp(std::isfinite(v) ? v : 0.0f, -1.0f, 1.0f);
    return static_cast<std::int16_t>(std::lround(c * kAxisMax));
}

std::int16_t quantize_trigger(float v) noexcept {
    const float c = std::clamp(std::isfinite(v) ? v : 0.0f, 0.0f, 1.0f);
    return static_cast<std::int16_t>(std::lround(c * kAxisMax));
}

// ---------------------------------------------------------------------------------------------
// Actor (PolicyWeights + 3 continuous log_std) and Critic (54 -> 64 -> 64 -> 1) with backprop
// ---------------------------------------------------------------------------------------------
constexpr std::size_t kActorTotalParams = kAiParamCount + 3;  // + log_std[0..2]
constexpr std::size_t kCritH1 = 128;
constexpr std::size_t kCritH2 = 128;
constexpr std::size_t kCritW1 = kCritH1 * kAiObsDim;
constexpr std::size_t kCritB1 = kCritH1;
constexpr std::size_t kCritW2 = kCritH2 * kCritH1;
constexpr std::size_t kCritB2 = kCritH2;
constexpr std::size_t kCritW3 = kCritH2;
constexpr std::size_t kCritB3 = 1;
constexpr std::size_t kCritTotalParams = kCritW1 + kCritB1 + kCritW2 + kCritB2 + kCritW3 + kCritB3;

struct ActorModel {
    PolicyWeights w{};
    std::array<float, 3> log_std{-0.45f, -0.55f, -0.65f};
};

struct CriticModel {
    std::array<float, kCritTotalParams> data{};
};

void init_actor(ActorModel& m, std::uint64_t seed) noexcept {
    FastRng rng(seed);
    m.w.data.fill(0.0f);
    auto fill_xavier = [&](std::size_t off, std::size_t n, float scale) {
        for (std::size_t i = 0; i < n; ++i) m.w.data[off + i] = rng.normal() * scale;
    };
    std::size_t off = 0;
    fill_xavier(off, kAiW1Size, std::sqrt(2.0f / static_cast<float>(kAiObsDim + kAiHidden1)));
    off += kAiW1Size + kAiB1Size;
    fill_xavier(off, kAiW2Size, std::sqrt(2.0f / static_cast<float>(kAiHidden1 + kAiHidden2)));
    off += kAiW2Size + kAiB2Size;
    fill_xavier(off, kAiW3Size, 0.02f);  // small final layer init (standard PPO best practice)
    off += kAiW3Size;
    m.w.data[off + 0] = 0.0f;   // steer neutral
    m.w.data[off + 1] = 1.2f;   // throttle ~0.77 (launch forward immediately)
    m.w.data[off + 2] = -2.4f;  // brake ~0.08
    m.w.data[off + 3] = -2.8f;  // handbrake rare (~6%)
    m.w.data[off + 4] = -3.4f;  // clutch rare (~3%)
    m.w.data[off + 5] = -4.0f;  // RB upshift rare (~1.8%)
    m.w.data[off + 6] = -4.2f;  // LB downshift rare (~1.5%)
    m.log_std = {-0.35f, -0.50f, -0.60f};
}

void init_critic(CriticModel& c, std::uint64_t seed) noexcept {
    FastRng rng(seed);
    c.data.fill(0.0f);
    auto fill_xavier = [&](std::size_t off, std::size_t n, float scale) {
        for (std::size_t i = 0; i < n; ++i) c.data[off + i] = rng.normal() * scale;
    };
    std::size_t off = 0;
    fill_xavier(off, kCritW1, std::sqrt(2.0f / static_cast<float>(kAiObsDim + kCritH1)));
    off += kCritW1 + kCritB1;
    fill_xavier(off, kCritW2, std::sqrt(2.0f / static_cast<float>(kCritH1 + kCritH2)));
    off += kCritW2 + kCritB2;
    fill_xavier(off, kCritW3, 0.1f);
}

struct ActorCache {
    std::array<float, kAiHidden1> h1{};
    std::array<float, kAiHidden2> h2{};
    std::array<float, kAiActDim> y{};
};

void actor_forward(const ActorModel& m, const float* obs, ActorCache& c) noexcept {
    const float* p = m.w.data.data();
    const float* w1 = p;
    p += kAiW1Size;
    const float* b1 = p;
    p += kAiB1Size;
    const float* w2 = p;
    p += kAiW2Size;
    const float* b2 = p;
    p += kAiB2Size;
    const float* w3 = p;
    p += kAiW3Size;
    const float* b3 = p;

    for (std::size_t i = 0; i < kAiHidden1; ++i) {
        const float* row = w1 + i * kAiObsDim;
        float acc = b1[i];
        for (std::size_t j = 0; j < kAiObsDim; ++j) acc += row[j] * obs[j];
        c.h1[i] = std::tanh(acc);
    }
    for (std::size_t i = 0; i < kAiHidden2; ++i) {
        const float* row = w2 + i * kAiHidden1;
        float acc = b2[i];
        for (std::size_t j = 0; j < kAiHidden1; ++j) acc += row[j] * c.h1[j];
        c.h2[i] = std::tanh(acc);
    }
    for (std::size_t i = 0; i < kAiActDim; ++i) {
        const float* row = w3 + i * kAiHidden2;
        float acc = b3[i];
        for (std::size_t j = 0; j < kAiHidden2; ++j) acc += row[j] * c.h2[j];
        c.y[i] = acc;
    }
}

// Accumulates d(objective)/d(actor_params) given d(objective)/d(y[0..6]) and d(objective)/d(log_std[0..2]).
void actor_backward_add(const ActorModel& m, const float* obs, const ActorCache& c,
                        const std::array<float, kAiActDim>& dy,
                        const std::array<float, 3>& dlog_std, float* grad) noexcept {
    const float* p = m.w.data.data();
    const float* w2 = p + kAiW1Size + kAiB1Size;
    const float* w3 = w2 + kAiW2Size + kAiB2Size;

    float* gw1 = grad;
    float* gb1 = gw1 + kAiW1Size;
    float* gw2 = gb1 + kAiB1Size;
    float* gb2 = gw2 + kAiW2Size;
    float* gw3 = gb2 + kAiB2Size;
    float* gb3 = gw3 + kAiW3Size;
    float* gls = gb3 + kAiB3Size;

    for (std::size_t i = 0; i < 3; ++i) gls[i] += dlog_std[i];

    std::array<float, kAiHidden2> dh2{};
    for (std::size_t i = 0; i < kAiActDim; ++i) {
        const float d = dy[i];
        gb3[i] += d;
        float* grow = gw3 + i * kAiHidden2;
        const float* wrow = w3 + i * kAiHidden2;
        for (std::size_t j = 0; j < kAiHidden2; ++j) {
            grow[j] += d * c.h2[j];
            dh2[j] += d * wrow[j];
        }
    }

    std::array<float, kAiHidden1> dh1{};
    for (std::size_t i = 0; i < kAiHidden2; ++i) {
        const float dt = dh2[i] * (1.0f - c.h2[i] * c.h2[i]);
        gb2[i] += dt;
        float* grow = gw2 + i * kAiHidden1;
        const float* wrow = w2 + i * kAiHidden1;
        for (std::size_t j = 0; j < kAiHidden1; ++j) {
            grow[j] += dt * c.h1[j];
            dh1[j] += dt * wrow[j];
        }
    }

    for (std::size_t i = 0; i < kAiHidden1; ++i) {
        const float dt = dh1[i] * (1.0f - c.h1[i] * c.h1[i]);
        gb1[i] += dt;
        float* grow = gw1 + i * kAiObsDim;
        for (std::size_t j = 0; j < kAiObsDim; ++j) {
            grow[j] += dt * obs[j];
        }
    }
}

struct CriticCache {
    std::array<float, kCritH1> h1{};
    std::array<float, kCritH2> h2{};
    float v{0.0f};
};

float critic_forward(const CriticModel& c, const float* obs, CriticCache& cache) noexcept {
    const float* p = c.data.data();
    const float* w1 = p;
    p += kCritW1;
    const float* b1 = p;
    p += kCritB1;
    const float* w2 = p;
    p += kCritW2;
    const float* b2 = p;
    p += kCritB2;
    const float* w3 = p;
    p += kCritW3;
    const float* b3 = p;

    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float* row = w1 + i * kAiObsDim;
        float acc = b1[i];
        for (std::size_t j = 0; j < kAiObsDim; ++j) acc += row[j] * obs[j];
        cache.h1[i] = std::tanh(acc);
    }
    for (std::size_t i = 0; i < kCritH2; ++i) {
        const float* row = w2 + i * kCritH1;
        float acc = b2[i];
        for (std::size_t j = 0; j < kCritH1; ++j) acc += row[j] * cache.h1[j];
        cache.h2[i] = std::tanh(acc);
    }
    float v = b3[0];
    for (std::size_t j = 0; j < kCritH2; ++j) v += w3[j] * cache.h2[j];
    cache.v = v;
    return v;
}

void critic_backward_add(const CriticModel& c, const float* obs, const CriticCache& cache, float dv,
                         float* grad) noexcept {
    const float* p = c.data.data();
    const float* w2 = p + kCritW1 + kCritB1;
    const float* w3 = w2 + kCritW2 + kCritB2;

    float* gw1 = grad;
    float* gb1 = gw1 + kCritW1;
    float* gw2 = gb1 + kCritB1;
    float* gb2 = gw2 + kCritW2;
    float* gw3 = gb2 + kCritB2;
    float* gb3 = gw3 + kCritW3;

    gb3[0] += dv;
    std::array<float, kCritH2> dh2{};
    for (std::size_t j = 0; j < kCritH2; ++j) {
        gw3[j] += dv * cache.h2[j];
        dh2[j] = dv * w3[j];
    }

    std::array<float, kCritH1> dh1{};
    for (std::size_t i = 0; i < kCritH2; ++i) {
        const float dt = dh2[i] * (1.0f - cache.h2[i] * cache.h2[i]);
        gb2[i] += dt;
        float* grow = gw2 + i * kCritH1;
        const float* wrow = w2 + i * kCritH1;
        for (std::size_t j = 0; j < kCritH1; ++j) {
            grow[j] += dt * cache.h1[j];
            dh1[j] += dt * wrow[j];
        }
    }

    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float dt = dh1[i] * (1.0f - cache.h1[i] * cache.h1[i]);
        gb1[i] += dt;
        float* grow = gw1 + i * kAiObsDim;
        for (std::size_t j = 0; j < kAiObsDim; ++j) {
            grow[j] += dt * obs[j];
        }
    }
}

struct SampledAction {
    std::array<float, 3> z{};  // continuous pre-squash samples
    std::uint8_t btn_a{0};
    std::uint8_t btn_x{0};
    std::uint8_t shift_cat{0};  // 0 = none, 1 = RB, 2 = LB
    float log_prob{0.0f};
};

void softmax3(float l1, float l2, float& q0, float& q1, float& q2) noexcept {
    const float m = std::max({0.0f, l1, l2});
    const float e0 = std::exp(0.0f - m);
    const float e1 = std::exp(l1 - m);
    const float e2 = std::exp(l2 - m);
    const float inv = 1.0f / (e0 + e1 + e2);
    q0 = e0 * inv;
    q1 = e1 * inv;
    q2 = e2 * inv;
}

SampledAction sample_action(const ActorModel& m, const std::array<float, kAiActDim>& y,
                            FastRng& rng, bool allow_shift) noexcept {
    SampledAction a{};
    float lp = 0.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        const float ls = std::clamp(m.log_std[i], -2.5f, -0.1f);
        const float sd = std::exp(ls);
        const float eps = rng.normal();
        a.z[i] = y[i] + sd * eps;
        lp += -0.5f * eps * eps - ls - kHalfLog2Pi;
    }
    const float pa = sigmoid_f(y[3]);
    a.btn_a = (rng.uniform01() < static_cast<double>(pa)) ? 1u : 0u;
    lp += a.btn_a ? -softplus_f(-y[3]) : -softplus_f(y[3]);

    const float px = sigmoid_f(y[4]);
    a.btn_x = (rng.uniform01() < static_cast<double>(px)) ? 1u : 0u;
    lp += a.btn_x ? -softplus_f(-y[4]) : -softplus_f(y[4]);

    if (allow_shift) {
        float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f;
        softmax3(y[5], y[6], q0, q1, q2);
        const double u = rng.uniform01();
        if (u < static_cast<double>(q0)) {
            a.shift_cat = 0;
            lp += std::log(std::max(q0, 1e-8f));
        } else if (u < static_cast<double>(q0 + q1)) {
            a.shift_cat = 1;
            lp += std::log(std::max(q1, 1e-8f));
        } else {
            a.shift_cat = 2;
            lp += std::log(std::max(q2, 1e-8f));
        }
    } else {
        a.shift_cat = 0;
    }
    a.log_prob = lp;
    return a;
}

// Computes new log_prob, entropy, and exact gradients wrt y[0..6] and log_std[0..2].
void eval_action_logprob_and_entropy(const ActorModel& m, const std::array<float, kAiActDim>& y,
                                     const SampledAction& a, bool allow_shift, float& log_prob,
                                     float& entropy, std::array<float, kAiActDim>& dlogp_dy,
                                     std::array<float, 3>& dlogp_dls,
                                     std::array<float, kAiActDim>& dent_dy,
                                     std::array<float, 3>& dent_dls) noexcept {
    log_prob = 0.0f;
    entropy = 0.0f;
    dlogp_dy.fill(0.0f);
    dlogp_dls.fill(0.0f);
    dent_dy.fill(0.0f);
    dent_dls.fill(0.0f);

    for (std::size_t i = 0; i < 3; ++i) {
        const float ls = std::clamp(m.log_std[i], -2.5f, -0.1f);
        const float sd = std::exp(ls);
        const float inv_sd = 1.0f / sd;
        const float u = (a.z[i] - y[i]) * inv_sd;
        log_prob += -0.5f * u * u - ls - kHalfLog2Pi;
        entropy += ls + 0.5f + kHalfLog2Pi;
        dlogp_dy[i] = u * inv_sd;
        dlogp_dls[i] = u * u - 1.0f;
        dent_dls[i] = 1.0f;
    }

    auto bern = [&](std::size_t idx, std::uint8_t act) {
        const float p = sigmoid_f(y[idx]);
        log_prob += act ? -softplus_f(-y[idx]) : -softplus_f(y[idx]);
        const float lp1 = std::log(std::max(p, 1e-8f));
        const float lp0 = std::log(std::max(1.0f - p, 1e-8f));
        const float h_btn = -(p * lp1 + (1.0f - p) * lp0);
        entropy += 0.15f * h_btn;
        dlogp_dy[idx] = static_cast<float>(act) - p;
        dent_dy[idx] = 0.15f * (-p * (1.0f - p) * y[idx]);
    };
    bern(3, a.btn_a);
    bern(4, a.btn_x);

    if (allow_shift) {
        float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f;
        softmax3(y[5], y[6], q0, q1, q2);
        const float lq0 = std::log(std::max(q0, 1e-8f));
        const float lq1 = std::log(std::max(q1, 1e-8f));
        const float lq2 = std::log(std::max(q2, 1e-8f));
        const float h = -(q0 * lq0 + q1 * lq1 + q2 * lq2);
        log_prob += (a.shift_cat == 0) ? lq0 : ((a.shift_cat == 1) ? lq1 : lq2);
        entropy += 0.10f * h;
        dlogp_dy[5] = (a.shift_cat == 1 ? 1.0f : 0.0f) - q1;
        dlogp_dy[6] = (a.shift_cat == 2 ? 1.0f : 0.0f) - q2;
        dent_dy[5] = 0.10f * (-q1 * (lq1 + h));
        dent_dy[6] = 0.10f * (-q2 * (lq2 + h));
    }
}

ControllerInput action_to_controller(const SampledAction& a, int& shift_cooldown) noexcept {
    ControllerInput pad{};
    pad.left_stick_x = quantize_signed(std::tanh(a.z[0]));
    pad.right_trigger = quantize_trigger(sigmoid_f(a.z[1]));
    pad.left_trigger = quantize_trigger(sigmoid_f(a.z[2]));
    pad.button_a = a.btn_a != 0;
    pad.button_x = a.btn_x != 0;
    if (shift_cooldown > 0) {
        --shift_cooldown;
    } else if (a.shift_cat == 1) {
        pad.button_rb = true;
        shift_cooldown = 7;
    } else if (a.shift_cat == 2) {
        pad.button_lb = true;
        shift_cooldown = 7;
    }
    return pad;
}

// ---------------------------------------------------------------------------------------------
// Parallel Vector Environment
// ---------------------------------------------------------------------------------------------
struct DriftEnv {
    Level level{Level::TokyoB2};
    bool allow_jitter{false};
    bool no_clip_bonus{false};
    double jitter_pos{0.0};
    double jitter_yaw{0.0};
    double rolling_start_prob{0.0};
    double gamma{0.997};
    int max_steps{1800};  // 60s at 30 Hz
    Garage base_garage{};
    Simulation sim{};
    ControllerAdapter adapter{};
    ControllerInput last_pad{};
    int shift_cooldown{0};
    int step_count{0};
    int stall_steps{0};
    FastRng rng{1};

    static double potential(const Simulation& s) noexcept {
        // Policy-invariant potential Phi(s) = 0.25 * min(drift_time, 16.0):
        // rewards climbing to 5.0x and penalizes dropping a chain early without altering optimality.
        return 0.25 * std::min(s.score().drift_time, 16.0);
    }

    void init(Level lv, bool jitter, double jp, double jy, double ep_s, double gm,
              bool no_clip, double roll_prob, bool skidpad, std::uint64_t seed) {
        level = lv;
        allow_jitter = jitter;
        no_clip_bonus = no_clip;
        jitter_pos = jp;
        jitter_yaw = jy;
        rolling_start_prob = roll_prob;
        gamma = gm;
        const double ctrl_hz = static_cast<double>(Simulation::kHz) / kAiControlSubsteps;
        max_steps = std::max(30, static_cast<int>(std::llround(ep_s * ctrl_hz)));
        base_garage = make_garage(lv);
        if (skidpad) {
            base_garage.walls.clear();
            base_garage.obstacles.clear();
            base_garage.surface_variation = false;
            base_garage.spawn_pos = {0.0, 0.0};
            base_garage.spawn_yaw = 0.0;
        }
        rng = FastRng(seed);
        reset();
    }

    void reset() {
        Garage g = base_garage;
        if (allow_jitter && (jitter_pos > 0.0 || jitter_yaw > 0.0)) {
            const VehicleParams vp{};
            for (int attempt = 0; attempt < 8; ++attempt) {
                const double dx = (rng.uniform01() * 2.0 - 1.0) * jitter_pos;
                const double dy = (rng.uniform01() * 2.0 - 1.0) * jitter_pos;
                const double dyaw = (rng.uniform01() * 2.0 - 1.0) * jitter_yaw;
                const Vec2 p = base_garage.spawn_pos + Vec2{dx, dy};
                const double yaw = wrap_angle(base_garage.spawn_yaw + dyaw);
                const OBB box{{p.x + std::cos(yaw) * vp.box_center_x,
                               p.y + std::sin(yaw) * vp.box_center_x},
                              {vp.half_length + 0.5, vp.half_width + 0.5},
                              yaw};
                if (is_clear(base_garage, box)) {
                    g.spawn_pos = p;
                    g.spawn_yaw = yaw;
                    break;
                }
            }
        }
        sim = Simulation(VehicleParams{}, std::move(g));
        adapter.reset();
        last_pad = ControllerInput{};
        shift_cooldown = 0;
        step_count = 0;
        stall_steps = 0;

        // Optional Stage-A training curriculum: legal straight-line launch so the agent experiences
        // 45-85 km/h high-speed corner entries early (never used during evaluation).
        if (rolling_start_prob > 0.0 && rng.uniform01() < rolling_start_prob) {
            const double launch_s = 1.2 + 2.0 * rng.uniform01();
            const int ticks = static_cast<int>(std::llround(launch_s * Simulation::kHz));
            ControlInput launch{};
            launch.throttle = 1.0;
            for (int t = 0; t < ticks; ++t) {
                const CarState prev_s = sim.state();
                sim.step(launch);
                if (sim.score().scraping) {
                    sim.set_state(prev_s);
                    break;
                }
            }
        }
    }

    struct StepResult {
        float reward{0.0f};
        bool terminated{false};
        bool truncated{false};
    };

    StepResult step(const SampledAction& act) noexcept {
        const double phi_before = potential(sim);
        const ControllerInput pad = action_to_controller(act, shift_cooldown);
        last_pad = pad;
        ControlInput ctrl = adapter.to_control_input(pad);

        double step_reward = 0.0;
        bool crashed = false;

        for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
            const double prev_total = sim.score().total;
            const double prev_combo = sim.score().combo;
            const double prev_pts = prev_total + prev_combo;

            ControlInput tick_in = ctrl;
            if (sub > 0) tick_in.shift = 0;
            sim.step(tick_in);

            const DriftScore& sc = sim.score();
            const double now_pts = sc.total + sc.combo;
            const bool combo_wiped = (prev_combo > 0.0 && sc.combo == 0.0 && sc.total <= prev_total + 1e-9);
            const bool hard_hit =
                (prev_combo == 0.0 &&
                 sim.last_impact_impulse() > sim.params().mass * sim.garage().combo_crash_speed * 0.55);

            if (combo_wiped || hard_hit) {
                crashed = true;
                step_reward -= std::min(15.0, prev_combo / 250.0) + 2.0;
                break;
            }

            const double delta = now_pts - prev_pts;
            if (delta > 0.0) {
                const double eff_delta =
                    (no_clip_bonus && sc.near_pillar) ? (delta / kPillarClipBonus) : delta;
                step_reward += eff_delta / 50.0;
            }
            if (sc.scraping) {
                step_reward -= 0.015;
            }
        }

        // Potential-based shaping (Ng, Harada & Russell 1999): Phi_after = 0 on crash terminal.
        const double phi_after = crashed ? 0.0 : potential(sim);
        step_reward += gamma * phi_after - phi_before;

        ++step_count;
        const CarState& st = sim.state();
        const double speed = length(st.vel);

        if (!crashed) {
            // ZERO non-drift cruising reward! Only penalize stalling/inactivity so the ONLY way
            // to obtain positive return is to earn real drift points.
            if (speed < 4.5 && !sim.score().drifting) {
                ++stall_steps;
            } else {
                stall_steps = 0;
            }
        }

        const bool stalled = (stall_steps >= 150);  // 5 seconds without reaching drift speed
        if (stalled) {
            step_reward -= 2.0;
        }
        const bool terminated = crashed || stalled;
        const bool truncated = !terminated && (step_count >= max_steps);
        return {static_cast<float>(step_reward), terminated, truncated};
    }
};

// Adam optimizer helper with global L2 gradient clipping.
struct Adam {
    std::vector<double> m;
    std::vector<double> v;
    int step_num{0};

    explicit Adam(std::size_t n) : m(n, 0.0), v(n, 0.0) {}

    void update(float* params, const float* grad, std::size_t n, double lr, double max_norm,
                bool ascent, double weight_decay = 0.0) {
        double norm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(grad[i]);
            norm2 += g * g;
        }
        const double norm = std::sqrt(norm2);
        const double clip_scale = (norm > max_norm && norm > 1e-12) ? (max_norm / norm) : 1.0;

        ++step_num;
        constexpr double kB1 = 0.9;
        constexpr double kB2 = 0.999;
        constexpr double kEps = 1e-8;
        const double bc1 = 1.0 - std::pow(kB1, static_cast<double>(step_num));
        const double bc2 = 1.0 - std::pow(kB2, static_cast<double>(step_num));
        const double sign = ascent ? 1.0 : -1.0;

        for (std::size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(grad[i]) * clip_scale;
            m[i] = kB1 * m[i] + (1.0 - kB1) * g;
            v[i] = kB2 * v[i] + (1.0 - kB2) * g * g;
            const double step = lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + kEps);
            double p = static_cast<double>(params[i]);
            p += sign * step - lr * weight_decay * p;
            params[i] = static_cast<float>(p);
        }
    }
};

bool write_weights_bin(const std::string& path, const PolicyWeights& w) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(w.data.data()),
              static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    return static_cast<bool>(out);
}

bool read_weights_bin(const std::string& path, PolicyWeights& w) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(w.data.data()),
            static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    return static_cast<bool>(in);
}

bool write_weights_cpp(const std::string& path, const PolicyWeights& w, const std::string& comment) {
    std::ofstream out(path);
    if (!out) return false;
    out << "#include \"drift/drift_ai.hpp\"\n\n";
    out << "namespace drift {\n\n";
    if (!comment.empty()) {
        out << "// " << comment << "\n";
    }
    out << "const PolicyWeights& pretrained_drift_policy() noexcept {\n";
    out << "    static constexpr PolicyWeights kWeights{{\n";
    for (std::size_t i = 0; i < w.data.size(); ++i) {
        if (i % 8 == 0) out << "        ";
        float v = std::isfinite(w.data[i]) ? w.data[i] : 0.0f;
        if (std::abs(v) < 1e-7f) v = 0.0f;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
        out << buf;
        if (std::strpbrk(buf, ".eE") == nullptr) out << ".0";
        out << "f";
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

void print_full_report(const PolicyWeights& w, double eval_s) {
    std::printf("\n=== Deterministic Headless Evaluation (%.0fs, 30 Hz legal gamepad) ===\n", eval_s);
    std::printf("%-14s %9s %7s %5s %5s %5s %6s %5s %4s %4s %4s\n", "COURSE", "SCORE", "PTS/S",
                "MULT", "DRIFT", "CLIP", "KM/H", "BETA", "IMP", "SHFT", "GEAR");
    double sum_pps = 0.0;
    const auto n_levels = static_cast<std::size_t>(Level::Count);
    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m = evaluate_policy_headless(w, make_garage(lv), eval_s);
        sum_pps += m.points_per_second;
        std::printf("%-14s %9.0f %7.1f %4.1fx %4.0f%% %4.0f%% %6.1f %4.1f° %4d %4d %4d\n",
                    level_name(lv), m.total_score, m.points_per_second, m.max_multiplier,
                    m.drift_fraction * 100.0, m.clip_fraction * 100.0, m.mean_speed_ms * 3.6,
                    m.mean_beta_deg, m.impacts, m.shifts, m.max_gear);
    }
    std::printf("Mean across all %zu courses: %.1f pts/s\n\n", n_levels,
                sum_pps / static_cast<double>(n_levels));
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
        if (a == "--mode") {
            const char* v = need("--mode");
            if (!v) return false;
            if (std::strcmp(v, "tokyo") == 0) cfg.mode = TrainMode::Tokyo;
            else if (std::strcmp(v, "all") == 0) cfg.mode = TrainMode::All;
            else if (std::strcmp(v, "hybrid") == 0) cfg.mode = TrainMode::Hybrid;
            else if (std::strcmp(v, "skidpad") == 0) cfg.mode = TrainMode::Skidpad;
            else {
                std::fprintf(stderr, "unknown mode: %s\n", v);
                return false;
            }
        } else if (a == "--updates") {
            const char* v = need("--updates");
            if (!v) return false;
            cfg.updates = std::atoi(v);
        } else if (a == "--envs") {
            const char* v = need("--envs");
            if (!v) return false;
            cfg.envs = std::atoi(v);
        } else if (a == "--horizon") {
            const char* v = need("--horizon");
            if (!v) return false;
            cfg.horizon = std::atoi(v);
        } else if (a == "--epochs") {
            const char* v = need("--epochs");
            if (!v) return false;
            cfg.epochs = std::atoi(v);
        } else if (a == "--batch") {
            const char* v = need("--batch");
            if (!v) return false;
            cfg.batch_size = std::atoi(v);
        } else if (a == "--threads") {
            const char* v = need("--threads");
            if (!v) return false;
            cfg.threads = std::atoi(v);
        } else if (a == "--lr") {
            const char* v = need("--lr");
            if (!v) return false;
            cfg.lr_start = std::atof(v);
        } else if (a == "--lr-end") {
            const char* v = need("--lr-end");
            if (!v) return false;
            cfg.lr_end = std::atof(v);
        } else if (a == "--gamma") {
            const char* v = need("--gamma");
            if (!v) return false;
            cfg.gamma = std::atof(v);
        } else if (a == "--ent") {
            const char* v = need("--ent");
            if (!v) return false;
            cfg.ent_start = std::atof(v);
        } else if (a == "--ent-end") {
            const char* v = need("--ent-end");
            if (!v) return false;
            cfg.ent_end = std::atof(v);
        } else if (a == "--ep-seconds") {
            const char* v = need("--ep-seconds");
            if (!v) return false;
            cfg.ep_seconds = std::atof(v);
        } else if (a == "--eval-seconds") {
            const char* v = need("--eval-seconds");
            if (!v) return false;
            cfg.eval_seconds = std::atof(v);
        } else if (a == "--jitter-pos") {
            const char* v = need("--jitter-pos");
            if (!v) return false;
            cfg.jitter_pos = std::atof(v);
        } else if (a == "--jitter-yaw") {
            const char* v = need("--jitter-yaw");
            if (!v) return false;
            cfg.jitter_yaw = std::atof(v);
        } else if (a == "--init-log-std") {
            const char* v = need("--init-log-std");
            if (!v) return false;
            cfg.init_log_std = std::atof(v);
        } else if (a == "--critic-warmup") {
            const char* v = need("--critic-warmup");
            if (!v) return false;
            cfg.critic_warmup = std::atoi(v);
        } else if (a == "--seed") {
            const char* v = need("--seed");
            if (!v) return false;
            cfg.seed = static_cast<std::uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (a == "--init-bin") {
            const char* v = need("--init-bin");
            if (!v) return false;
            cfg.init_bin = v;
        } else if (a == "--init-pretrained") {
            cfg.init_pretrained = true;
        } else if (a == "--out-bin") {
            const char* v = need("--out-bin");
            if (!v) return false;
            cfg.out_bin = v;
        } else if (a == "--out-cpp") {
            const char* v = need("--out-cpp");
            if (!v) return false;
            cfg.out_cpp = v;
        } else if (a == "--no-shift") {
            cfg.allow_shift = false;
        } else if (a == "--no-clip-bonus") {
            cfg.no_clip_bonus = true;
        } else if (a == "--zero-lidar-init") {
            cfg.zero_lidar_init = true;
        } else if (a == "--es-polish") {
            cfg.es_polish = true;
        } else if (a == "--es-gens") {
            const char* v = need("--es-gens");
            if (!v) return false;
            cfg.es_gens = std::atoi(v);
        } else if (a == "--es-pop") {
            const char* v = need("--es-pop");
            if (!v) return false;
            cfg.es_pop = std::atoi(v);
        } else if (a == "--rolling-start-prob") {
            const char* v = need("--rolling-start-prob");
            if (!v) return false;
            cfg.rolling_start_prob = std::atof(v);
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: drift_ai_train [--mode tokyo|all|hybrid|skidpad] [--updates N] [--envs N]\n"
                "  [--horizon N] [--epochs N] [--batch N] [--threads N] [--lr F] [--lr-end F]\n"
                "  [--gamma F] [--ent F] [--ent-end F] [--ep-seconds S] [--eval-seconds S]\n"
                "  [--jitter-pos M] [--jitter-yaw RAD] [--init-log-std F] [--critic-warmup N]\n"
                "  [--no-clip-bonus] [--rolling-start-prob P] [--zero-lidar-init] [--no-shift]\n"
                "  [--es-polish] [--es-gens N] [--es-pop N] [--seed N]\n"
                "  [--init-bin PATH] [--init-pretrained] [--out-bin PATH] [--out-cpp PATH]\n");
            return false;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argv[i]);
            return false;
        }
    }
    return cfg.envs > 0 && cfg.horizon > 0 && cfg.updates > 0;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg{};
    if (!parse_args(argc, argv, cfg)) return 1;

    const int n_threads =
        cfg.threads > 0 ? cfg.threads : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const std::size_t n_envs = static_cast<std::size_t>(cfg.envs);
    const std::size_t horizon = static_cast<std::size_t>(cfg.horizon);
    const std::size_t total_steps = n_envs * horizon;

    const char* mode_str = "hybrid";
    if (cfg.mode == TrainMode::Tokyo) mode_str = "tokyo";
    else if (cfg.mode == TrainMode::All) mode_str = "all";
    else if (cfg.mode == TrainMode::Skidpad) mode_str = "skidpad";
    std::printf("drift_ai_train (PPO): actor=%zu params, critic=%zu params, updates=%d, envs=%zu, "
                "horizon=%zu (%zu steps/upd), threads=%d, mode=%s, shift=%s, seed=%llu\n",
                kAiParamCount, kCritTotalParams, cfg.updates, n_envs, horizon, total_steps,
                n_threads, mode_str,
                cfg.allow_shift ? "LB/RB" : "auto", static_cast<unsigned long long>(cfg.seed));

    ActorModel actor{};
    CriticModel critic{};
    init_actor(actor, cfg.seed);
    if (!cfg.allow_shift) {
        const std::size_t b3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size + kAiW3Size;
        for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) {
            actor.w.data[kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size + i] = 0.0f;
        }
        actor.w.data[b3_off + 5] = -10.0f;
        actor.w.data[b3_off + 6] = -10.0f;
    }
    init_critic(critic, cfg.seed ^ 0x123456789abcdef0ULL);
    if (cfg.init_pretrained || !cfg.init_bin.empty()) {
        if (cfg.init_pretrained) {
            actor.w = pretrained_drift_policy();
        } else if (!read_weights_bin(cfg.init_bin, actor.w)) {
            std::fprintf(stderr, "failed to read init weights: %s\n", cfg.init_bin.c_str());
            return 1;
        }
        const float ls = static_cast<float>(std::clamp(cfg.init_log_std, -2.5, -0.1));
        actor.log_std = {ls, ls, ls - 0.1f};
        const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
        const std::size_t b3_off = w3_off + kAiW3Size;
        if (!cfg.allow_shift) {
            for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) actor.w.data[w3_off + i] = 0.0f;
            actor.w.data[b3_off + 5] = -10.0f;
            actor.w.data[b3_off + 6] = -10.0f;
        } else if (actor.w.data[b3_off + 5] < -6.0f) {
            // Re-enable gentle shift exploration when warm-starting from an auto-gearbox policy.
            FastRng srng(cfg.seed ^ 0x51a7f00dULL);
            for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) {
                actor.w.data[w3_off + i] = srng.normal() * 0.015f;
            }
            actor.w.data[b3_off + 5] = -4.2f;
            actor.w.data[b3_off + 6] = -4.5f;
        }
        if (cfg.zero_lidar_init) {
            // Shrink untrained lidar/pillar input weights (cols 25..53) when transferring from skidpad.
            for (std::size_t r = 0; r < kAiHidden1; ++r) {
                for (std::size_t c = 25; c < 54; ++c) {
                    actor.w.data[r * kAiObsDim + c] *= 0.05f;
                }
            }
        }
        if (cfg.critic_warmup == 0) cfg.critic_warmup = 20;
    }

    // Build parallel environments.
    std::vector<DriftEnv> envs(n_envs);
    const auto n_levels = static_cast<std::size_t>(Level::Count);
    for (std::size_t e = 0; e < n_envs; ++e) {
        Level lv = Level::TokyoB2;
        bool jitter = false;
        if (cfg.mode == TrainMode::Tokyo) {
            lv = Level::TokyoB2;
            jitter = (e >= n_envs / 2);
        } else if (cfg.mode == TrainMode::All) {
            lv = static_cast<Level>(e % n_levels);
            jitter = ((e / n_levels) % 2 == 1);
        } else {
            // Hybrid: 37.5% Tokyo B2F (24/64) + balanced coverage across the other 6 courses,
            // with slightly extra weight on tight/pillar-seeking courses (RoofDeck & Practice).
            constexpr std::array<Level, 16> kCycle{
                Level::TokyoB2,    Level::TokyoB2,     Level::TokyoB2,     Level::TokyoB2,
                Level::TokyoB2,    Level::TokyoB2,     Level::OpenDeck,    Level::OpenDeck,
                Level::Practice,   Level::Practice,    Level::Plaza,       Level::FigureEight,
                Level::NightShift, Level::NightShift,  Level::Slalom,      Level::Slalom};
            lv = kCycle[e % kCycle.size()];
            jitter = ((e / kCycle.size()) % 2 == 1);
        }
        envs[e].init(lv, jitter, cfg.jitter_pos, cfg.jitter_yaw, cfg.ep_seconds, cfg.gamma,
                     cfg.no_clip_bonus, cfg.rolling_start_prob, cfg.mode == TrainMode::Skidpad,
                     cfg.seed + 1009ULL * (e + 1));
    }

    // Prebuild garages for periodic deterministic evaluation.
    std::array<Garage, static_cast<std::size_t>(Level::Count)> eval_garages{};
    for (std::size_t i = 0; i < eval_garages.size(); ++i) {
        eval_garages[i] = make_garage(static_cast<Level>(i));
    }

    const auto save_outputs = [&](const PolicyWeights& w) -> bool {
        if (!cfg.out_bin.empty() && !write_weights_bin(cfg.out_bin, w)) {
            std::fprintf(stderr, "failed to write %s\n", cfg.out_bin.c_str());
            return false;
        }
        if (!cfg.out_cpp.empty()) {
            const AiEvalMetrics tm = evaluate_policy_headless(w, eval_garages[0], 60.0);
            char note[256];
            std::snprintf(note, sizeof(note),
                          "Trained headlessly via drift_ai_train (30 Hz legal gamepad, Tokyo B2F 60s: %.0f pts, %.1f pts/s, %d impacts).",
                          tm.total_score, tm.points_per_second, tm.impacts);
            if (!write_weights_cpp(cfg.out_cpp, w, note)) {
                std::fprintf(stderr, "failed to write %s\n", cfg.out_cpp.c_str());
                return false;
            }
            std::printf("Saved C++ weights to %s\n", cfg.out_cpp.c_str());
        }
        if (!cfg.out_bin.empty()) std::printf("Saved binary weights to %s\n", cfg.out_bin.c_str());
        return true;
    };

    if (cfg.es_polish) {
        // Stage 2: deterministic antithetic ES polish directly on the 7-course + perturbed suite.
        const int pop = std::max(4, cfg.es_pop - (cfg.es_pop % 2));
        const int pairs = pop / 2;
        std::vector<std::pair<Garage, double>> suite;
        suite.push_back({eval_garages[0], 2.5});
        {
            Garage g = eval_garages[0];
            g.spawn_pos += Vec2{2.0, -1.0};
            g.spawn_yaw = wrap_angle(g.spawn_yaw + 0.20);
            suite.push_back({g, 0.75});
        }
        {
            Garage g = eval_garages[0];
            g.spawn_pos += Vec2{-2.0, 1.5};
            g.spawn_yaw = wrap_angle(g.spawn_yaw - 0.25);
            suite.push_back({g, 0.75});
        }
        for (std::size_t lv = 1; lv < eval_garages.size(); ++lv) {
            suite.push_back({eval_garages[lv], lv == static_cast<std::size_t>(Level::OpenDeck) ? 1.5 : 1.0});
        }
        double total_w = 0.0;
        for (const auto& [g, wt] : suite) total_w += wt;
        auto eval_suite = [&](const PolicyWeights& w, double dur_s) -> double {
            double sum = 0.0;
            for (const auto& [g, wt] : suite) {
                const AiEvalMetrics m = evaluate_policy_headless(w, g, dur_s);
                sum += wt * (m.points_per_second - 40.0 * static_cast<double>(m.impacts));
            }
            return sum / total_w;
        };

        auto fill_eps = [](std::uint64_t seed, std::vector<float>& eps) {
            FastRng rng(seed);
            for (std::size_t j = 0; j < eps.size(); ++j) eps[j] = rng.normal();
        };

        PolicyWeights mean = actor.w;
        PolicyWeights best = mean;
        double best_fit = eval_suite(mean, cfg.eval_seconds);
        std::printf("drift_ai_train (ES polish): params=%zu, gens=%d, pop=%d, threads=%d, start_fit=%.2f\n",
                    kAiParamCount, cfg.es_gens, pop, n_threads, best_fit);

        std::vector<double> m_ad(kAiParamCount, 0.0);
        std::vector<double> v_ad(kAiParamCount, 0.0);
        std::vector<double> fit(static_cast<std::size_t>(pop), 0.0);
        std::vector<std::uint64_t> p_seeds(static_cast<std::size_t>(pairs), 0);
        FastRng meta(cfg.seed ^ 0x99991ULL);
        const auto t_es = std::chrono::steady_clock::now();

        for (int gen = 0; gen < cfg.es_gens; ++gen) {
            const double frac =
                (cfg.es_gens > 1) ? static_cast<double>(gen) / static_cast<double>(cfg.es_gens - 1) : 1.0;
            const double decay = 0.5 * (1.0 + std::cos(kPi * frac));
            const double sigma = cfg.es_sigma_end + (cfg.es_sigma_start - cfg.es_sigma_end) * decay;
            const double lr = cfg.es_lr_end + (cfg.es_lr_start - cfg.es_lr_end) * decay;
            const double dur_s = (gen < cfg.es_gens / 2) ? std::min(35.0, cfg.eval_seconds) : cfg.eval_seconds;
            for (int p = 0; p < pairs; ++p) p_seeds[static_cast<std::size_t>(p)] = meta.next_u64();

            std::atomic<int> next_p{0};
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(n_threads));
            for (int th = 0; th < n_threads; ++th) {
                pool.emplace_back([&]() {
                    std::vector<float> eps(kAiParamCount);
                    PolicyWeights cand{};
                    while (true) {
                        const int p = next_p.fetch_add(1, std::memory_order_relaxed);
                        if (p >= pairs) break;
                        fill_eps(p_seeds[static_cast<std::size_t>(p)], eps);
                        const float sf = static_cast<float>(sigma);
                        for (std::size_t j = 0; j < kAiParamCount; ++j) cand.data[j] = mean.data[j] + sf * eps[j];
                        fit[static_cast<std::size_t>(2 * p)] = eval_suite(cand, dur_s);
                        for (std::size_t j = 0; j < kAiParamCount; ++j) cand.data[j] = mean.data[j] - sf * eps[j];
                        fit[static_cast<std::size_t>(2 * p + 1)] = eval_suite(cand, dur_s);
                    }
                });
            }
            for (auto& th : pool) th.join();

            std::vector<int> ord(static_cast<std::size_t>(pop));
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return fit[static_cast<std::size_t>(a)] < fit[static_cast<std::size_t>(b)];
            });
            std::vector<double> shaped(static_cast<std::size_t>(pop), 0.0);
            for (int r = 0; r < pop; ++r) {
                shaped[static_cast<std::size_t>(ord[static_cast<std::size_t>(r)])] =
                    static_cast<double>(r) / static_cast<double>(pop - 1) - 0.5;
            }

            if ((gen + 1) % 10 == 0 || gen + 1 == cfg.es_gens) {
                std::vector<float> eps(kAiParamCount);
                const int bi = ord.back();
                fill_eps(p_seeds[static_cast<std::size_t>(bi / 2)], eps);
                const float sgn = (bi % 2 == 0) ? 1.0f : -1.0f;
                const float sf = static_cast<float>(sigma);
                PolicyWeights elite{};
                for (std::size_t j = 0; j < kAiParamCount; ++j) elite.data[j] = mean.data[j] + sgn * sf * eps[j];
                const double ef = eval_suite(elite, cfg.eval_seconds);
                if (ef > best_fit) {
                    best_fit = ef;
                    best = elite;
                }
            }

            std::vector<double> grad(kAiParamCount, 0.0);
            std::vector<std::vector<double>> pg(static_cast<std::size_t>(n_threads),
                                                std::vector<double>(kAiParamCount, 0.0));
            std::vector<std::thread> gp;
            gp.reserve(static_cast<std::size_t>(n_threads));
            for (int th = 0; th < n_threads; ++th) {
                gp.emplace_back([&, th]() {
                    std::vector<float> eps(kAiParamCount);
                    for (int p = th; p < pairs; p += n_threads) {
                        const double wd = shaped[static_cast<std::size_t>(2 * p)] -
                                          shaped[static_cast<std::size_t>(2 * p + 1)];
                        if (std::abs(wd) < 1e-12) continue;
                        fill_eps(p_seeds[static_cast<std::size_t>(p)], eps);
                        for (std::size_t j = 0; j < kAiParamCount; ++j) {
                            pg[static_cast<std::size_t>(th)][j] += wd * static_cast<double>(eps[j]);
                        }
                    }
                });
            }
            for (auto& th : gp) th.join();
            for (int th = 0; th < n_threads; ++th) {
                for (std::size_t j = 0; j < kAiParamCount; ++j) grad[j] += pg[static_cast<std::size_t>(th)][j];
            }

            const double inv = 1.0 / (static_cast<double>(pop) * sigma);
            const double bc1 = 1.0 - std::pow(0.9, static_cast<double>(gen + 1));
            const double bc2 = 1.0 - std::pow(0.999, static_cast<double>(gen + 1));
            for (std::size_t j = 0; j < kAiParamCount; ++j) {
                const double g_val = grad[j] * inv;
                m_ad[j] = 0.9 * m_ad[j] + 0.1 * g_val;
                v_ad[j] = 0.999 * v_ad[j] + 0.001 * g_val * g_val;
                mean.data[j] += static_cast<float>(lr * (m_ad[j] / bc1) / (std::sqrt(v_ad[j] / bc2) + 1e-8));
            }

            if ((gen + 1) % 10 == 0 || gen + 1 == cfg.es_gens) {
                const double mf = eval_suite(mean, cfg.eval_seconds);
                if (mf > best_fit) {
                    best_fit = mf;
                    best = mean;
                }
                const AiEvalMetrics tm = evaluate_policy_headless(best, eval_garages[0], cfg.eval_seconds);
                const double wall =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_es).count();
                std::printf("es gen %3d/%d [%5.1fs] sig=%.4f | best_fit=%5.1f | Tokyo %.0fs: %7.0f (%5.1f/s, c%2.0f%%, imp%d)\n",
                            gen + 1, cfg.es_gens, wall, sigma, best_fit, cfg.eval_seconds,
                            tm.total_score, tm.points_per_second, tm.clip_fraction * 100.0, tm.impacts);
                std::fflush(stdout);
            }
        }
        print_full_report(best, 30.0);
        print_full_report(best, 60.0);
        return save_outputs(best) ? 0 : 1;
    }

    // Rollout buffers [env * horizon + t].
    std::vector<float> buf_obs(total_steps * kAiObsDim, 0.0f);
    std::vector<SampledAction> buf_act(total_steps);
    std::vector<float> buf_rew(total_steps, 0.0f);
    std::vector<float> buf_val(total_steps, 0.0f);
    std::vector<float> buf_trunc_v(total_steps, 0.0f);
    std::vector<std::uint8_t> buf_term(total_steps, 0);
    std::vector<std::uint8_t> buf_trunc(total_steps, 0);
    std::vector<float> buf_adv(total_steps, 0.0f);
    std::vector<float> buf_ret(total_steps, 0.0f);
    std::vector<float> end_bootstrap(n_envs, 0.0f);

    Adam actor_adam(kActorTotalParams);
    Adam critic_adam(kCritTotalParams);

    std::vector<std::vector<float>> t_actor_grad(static_cast<std::size_t>(n_threads),
                                                 std::vector<float>(kActorTotalParams, 0.0f));
    std::vector<std::vector<float>> t_critic_grad(static_cast<std::size_t>(n_threads),
                                                  std::vector<float>(kCritTotalParams, 0.0f));
    std::vector<float> actor_grad(kActorTotalParams, 0.0f);
    std::vector<float> critic_grad(kCritTotalParams, 0.0f);
    std::vector<std::size_t> perm(total_steps);
    std::iota(perm.begin(), perm.end(), 0);

    PolicyWeights best_weights = actor.w;
    double best_eval_metric = -1e18;
    FastRng shuffle_rng(cfg.seed ^ 0xfeedfacecafebeefULL);
    const auto t0 = std::chrono::steady_clock::now();

    // Helper: pack/unpack actor params for Adam.
    auto pack_actor = [&](std::array<float, kActorTotalParams>& flat) {
        std::copy(actor.w.data.begin(), actor.w.data.end(), flat.begin());
        for (std::size_t i = 0; i < 3; ++i) flat[kAiParamCount + i] = actor.log_std[i];
    };
    auto unpack_actor = [&](const std::array<float, kActorTotalParams>& flat) {
        std::copy(flat.begin(), flat.begin() + static_cast<std::ptrdiff_t>(kAiParamCount),
                  actor.w.data.begin());
        for (std::size_t i = 0; i < 3; ++i) {
            actor.log_std[i] = std::clamp(flat[kAiParamCount + i], -2.5f, -0.1f);
        }
    };
    std::array<float, kActorTotalParams> flat_actor{};

    for (int upd = 0; upd < cfg.updates; ++upd) {
        const double frac =
            (cfg.updates > 1) ? static_cast<double>(upd) / static_cast<double>(cfg.updates - 1) : 1.0;
        const double lr = cfg.lr_start + (cfg.lr_end - cfg.lr_start) * frac;
        const double ent_coef = cfg.ent_start + (cfg.ent_end - cfg.ent_start) * frac;

        // 1. Collect parallel rollouts across threads.
        std::atomic<std::size_t> next_env{0};
        std::atomic<int> crash_count{0};
        {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(n_threads));
            for (int th = 0; th < n_threads; ++th) {
                pool.emplace_back([&]() {
                    ActorCache ac{};
                    CriticCache cc{};
                    std::array<float, kAiObsDim> obs_tmp{};
                    int local_crashes = 0;
                    while (true) {
                        const std::size_t e = next_env.fetch_add(1, std::memory_order_relaxed);
                        if (e >= n_envs) break;
                        DriftEnv& env = envs[e];
                        for (std::size_t t = 0; t < horizon; ++t) {
                            const std::size_t idx = e * horizon + t;
                            float* obs_dst = buf_obs.data() + idx * kAiObsDim;
                            extract_observation(env.sim, env.last_pad,
                                                std::span<float, kAiObsDim>(obs_dst, kAiObsDim));
                            actor_forward(actor, obs_dst, ac);
                            const float v = critic_forward(critic, obs_dst, cc);
                            const SampledAction act =
                                sample_action(actor, ac.y, env.rng, cfg.allow_shift);

                            const auto sr = env.step(act);
                            buf_act[idx] = act;
                            buf_rew[idx] = sr.reward;
                            buf_val[idx] = v;
                            buf_term[idx] = sr.terminated ? 1u : 0u;
                            buf_trunc[idx] = sr.truncated ? 1u : 0u;
                            buf_trunc_v[idx] = 0.0f;

                            if (sr.truncated) {
                                extract_observation(env.sim, env.last_pad, obs_tmp);
                                buf_trunc_v[idx] = critic_forward(critic, obs_tmp.data(), cc);
                                env.reset();
                            } else if (sr.terminated) {
                                ++local_crashes;
                                env.reset();
                            }
                        }
                        extract_observation(env.sim, env.last_pad, obs_tmp);
                        end_bootstrap[e] = critic_forward(critic, obs_tmp.data(), cc);
                    }
                    crash_count.fetch_add(local_crashes, std::memory_order_relaxed);
                });
            }
            for (auto& th : pool) th.join();
        }

        // 2. Compute GAE-lambda advantages & returns.
        double adv_sum = 0.0;
        double adv_sq_sum = 0.0;
        const double g = cfg.gamma;
        const double lam = cfg.gae_lambda;
        for (std::size_t e = 0; e < n_envs; ++e) {
            double gae = 0.0;
            for (std::size_t rev = 0; rev < horizon; ++rev) {
                const std::size_t t = horizon - 1 - rev;
                const std::size_t idx = e * horizon + t;
                const bool term = buf_term[idx] != 0;
                const bool trunc = buf_trunc[idx] != 0;
                double next_v = 0.0;
                double mask = 1.0;
                if (term) {
                    next_v = 0.0;
                    mask = 0.0;
                } else if (trunc) {
                    next_v = static_cast<double>(buf_trunc_v[idx]);
                    mask = 0.0;
                } else if (t + 1 == horizon) {
                    next_v = static_cast<double>(end_bootstrap[e]);
                } else {
                    next_v = static_cast<double>(buf_val[idx + 1]);
                }
                const double delta =
                    static_cast<double>(buf_rew[idx]) + g * next_v - static_cast<double>(buf_val[idx]);
                gae = delta + g * lam * mask * gae;
                buf_adv[idx] = static_cast<float>(gae);
                buf_ret[idx] = static_cast<float>(gae + static_cast<double>(buf_val[idx]));
                adv_sum += gae;
                adv_sq_sum += gae * gae;
            }
        }
        const double adv_mean = adv_sum / static_cast<double>(total_steps);
        const double adv_var = std::max(0.0, adv_sq_sum / static_cast<double>(total_steps) - adv_mean * adv_mean);
        const float inv_adv_std = static_cast<float>(1.0 / (std::sqrt(adv_var) + 1e-8));
        const float adv_mean_f = static_cast<float>(adv_mean);
        for (std::size_t i = 0; i < total_steps; ++i) {
            buf_adv[i] = (buf_adv[i] - adv_mean_f) * inv_adv_std;
        }

        // 3. PPO minibatch SGD epochs (multi-threaded gradient accumulation per minibatch).
        const std::size_t mb = static_cast<std::size_t>(std::max(32, cfg.batch_size));
        const float clip_lo = static_cast<float>(1.0 - cfg.clip_eps);
        const float clip_hi = static_cast<float>(1.0 + cfg.clip_eps);
        const float ent_f = static_cast<float>(ent_coef);
        const float vf_f = static_cast<float>(cfg.vf_coef);

        double mean_ent = 0.0;
        double mean_kl = 0.0;
        std::size_t stat_n = 0;

        for (int ep = 0; ep < cfg.epochs; ++ep) {
            // Fisher-Yates shuffle.
            for (std::size_t i = total_steps - 1; i > 0; --i) {
                const std::size_t j = static_cast<std::size_t>(shuffle_rng.next_u64() % (i + 1));
                std::swap(perm[i], perm[j]);
            }

            for (std::size_t start = 0; start < total_steps; start += mb) {
                const std::size_t end = std::min(start + mb, total_steps);
                const std::size_t bsz = end - start;
                const float inv_bsz = 1.0f / static_cast<float>(bsz);

                const int use_threads = std::min<int>(n_threads, static_cast<int>(bsz / 32 + 1));
                std::vector<double> t_ent(static_cast<std::size_t>(use_threads), 0.0);
                std::vector<double> t_kl(static_cast<std::size_t>(use_threads), 0.0);

                auto mb_worker = [&](int tid) {
                    auto& ag = t_actor_grad[static_cast<std::size_t>(tid)];
                    auto& cg = t_critic_grad[static_cast<std::size_t>(tid)];
                    std::fill(ag.begin(), ag.end(), 0.0f);
                    std::fill(cg.begin(), cg.end(), 0.0f);

                    ActorCache ac{};
                    CriticCache cc{};
                    std::array<float, kAiActDim> dlogp_dy{};
                    std::array<float, 3> dlogp_dls{};
                    std::array<float, kAiActDim> dent_dy{};
                    std::array<float, 3> dent_dls{};
                    std::array<float, kAiActDim> dy{};
                    std::array<float, 3> dls{};

                    const std::size_t chunk = (bsz + static_cast<std::size_t>(use_threads) - 1) /
                                              static_cast<std::size_t>(use_threads);
                    const std::size_t i0 = start + static_cast<std::size_t>(tid) * chunk;
                    const std::size_t i1 = std::min(end, i0 + chunk);

                    double ent_acc = 0.0;
                    double kl_acc = 0.0;
                    for (std::size_t k = i0; k < i1; ++k) {
                        const std::size_t idx = perm[k];
                        const float* obs = buf_obs.data() + idx * kAiObsDim;
                        const SampledAction& act = buf_act[idx];
                        const float adv = buf_adv[idx];
                        const float ret = buf_ret[idx];

                        actor_forward(actor, obs, ac);
                        float new_lp = 0.0f;
                        float ent = 0.0f;
                        eval_action_logprob_and_entropy(actor, ac.y, act, cfg.allow_shift, new_lp,
                                                        ent, dlogp_dy, dlogp_dls, dent_dy, dent_dls);
                        const float log_ratio = std::clamp(new_lp - act.log_prob, -10.0f, 10.0f);
                        const float ratio = std::exp(log_ratio);
                        ent_acc += static_cast<double>(ent);
                        kl_acc += static_cast<double>((ratio - 1.0f) - log_ratio);

                        float coeff = 0.0f;
                        if ((adv >= 0.0f && ratio <= clip_hi) || (adv < 0.0f && ratio >= clip_lo)) {
                            coeff = ratio * adv;
                        }
                        for (std::size_t j = 0; j < kAiActDim; ++j) {
                            dy[j] = (coeff * dlogp_dy[j] + ent_f * dent_dy[j]) * inv_bsz;
                        }
                        for (std::size_t j = 0; j < 3; ++j) {
                            dls[j] = (coeff * dlogp_dls[j] + ent_f * dent_dls[j]) * inv_bsz;
                        }
                        actor_backward_add(actor, obs, ac, dy, dls, ag.data());

                        const float v_new = critic_forward(critic, obs, cc);
                        const float dv = vf_f * (v_new - ret) * inv_bsz;
                        critic_backward_add(critic, obs, cc, dv, cg.data());
                    }
                    t_ent[static_cast<std::size_t>(tid)] = ent_acc;
                    t_kl[static_cast<std::size_t>(tid)] = kl_acc;
                };

                if (use_threads == 1) {
                    mb_worker(0);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(static_cast<std::size_t>(use_threads));
                    for (int tid = 0; tid < use_threads; ++tid) pool.emplace_back(mb_worker, tid);
                    for (auto& th : pool) th.join();
                }

                std::fill(actor_grad.begin(), actor_grad.end(), 0.0f);
                std::fill(critic_grad.begin(), critic_grad.end(), 0.0f);
                for (int tid = 0; tid < use_threads; ++tid) {
                    const auto& ag = t_actor_grad[static_cast<std::size_t>(tid)];
                    const auto& cg = t_critic_grad[static_cast<std::size_t>(tid)];
                    for (std::size_t j = 0; j < kActorTotalParams; ++j) actor_grad[j] += ag[j];
                    for (std::size_t j = 0; j < kCritTotalParams; ++j) critic_grad[j] += cg[j];
                    mean_ent += t_ent[static_cast<std::size_t>(tid)];
                    mean_kl += t_kl[static_cast<std::size_t>(tid)];
                }
                stat_n += bsz;

                if (upd >= cfg.critic_warmup) {
                    pack_actor(flat_actor);
                    actor_adam.update(flat_actor.data(), actor_grad.data(), kActorTotalParams, lr,
                                      cfg.max_grad_norm, /*ascent=*/true, 1e-4);
                    unpack_actor(flat_actor);
                }

                critic_adam.update(critic.data.data(), critic_grad.data(), kCritTotalParams, lr * 1.5,
                                   cfg.max_grad_norm, /*ascent=*/false, 1e-4);
            }
        }

        // 4. Periodic deterministic evaluation & checkpointing.
        if (upd == 0 || (upd + 1) % 20 == 0 || upd + 1 == cfg.updates) {
            Garage primary_g = eval_garages[0];
            if (cfg.mode == TrainMode::Skidpad) {
                primary_g.walls.clear();
                primary_g.obstacles.clear();
                primary_g.surface_variation = false;
                primary_g.spawn_pos = {0.0, 0.0};
                primary_g.spawn_yaw = 0.0;
            }
            const AiEvalMetrics tm = evaluate_policy_headless(actor.w, primary_g, cfg.eval_seconds);
            double metric = tm.points_per_second - 12.0 * static_cast<double>(tm.impacts);
            double other_mean = 0.0;
            if (cfg.mode == TrainMode::All || cfg.mode == TrainMode::Hybrid) {
                double other_clean = 0.0;
                for (std::size_t lv = 1; lv < eval_garages.size(); ++lv) {
                    const AiEvalMetrics om =
                        evaluate_policy_headless(actor.w, eval_garages[lv], cfg.eval_seconds);
                    other_mean += om.points_per_second;
                    other_clean += om.points_per_second - 12.0 * static_cast<double>(om.impacts);
                }
                other_mean /= static_cast<double>(eval_garages.size() - 1);
                other_clean /= static_cast<double>(eval_garages.size() - 1);
                metric = (cfg.mode == TrainMode::All)
                             ? (metric + other_clean * static_cast<double>(eval_garages.size() - 1)) /
                                   static_cast<double>(eval_garages.size())
                             : (0.50 * metric + 0.50 * other_clean);
            }
            if (metric > best_eval_metric) {
                best_eval_metric = metric;
                best_weights = actor.w;
                if (!cfg.out_bin.empty()) write_weights_bin(cfg.out_bin, best_weights);
            }
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double avg_r =
                std::accumulate(buf_rew.begin(), buf_rew.end(), 0.0) / static_cast<double>(total_steps);
            std::printf("upd %4d/%d [%5.1fs] r=%.4f ent=%.2f kl=%.4f cr=%3d | "
                        "Tokyo %.0fs: %7.0f (%5.1f/s, %3.1fx, d%2.0f%%, c%2.0f%%, %.0fkm/h, %2.0f°, imp%d, g%d) | "
                        "all7=%.1f best=%.1f\n",
                        upd + 1, cfg.updates, wall, avg_r,
                        stat_n > 0 ? mean_ent / static_cast<double>(stat_n) : 0.0,
                        stat_n > 0 ? mean_kl / static_cast<double>(stat_n) : 0.0,
                        crash_count.load(), cfg.eval_seconds, tm.total_score, tm.points_per_second,
                        tm.max_multiplier, tm.drift_fraction * 100.0, tm.clip_fraction * 100.0,
                        tm.mean_speed_ms * 3.6, tm.mean_beta_deg, tm.impacts, tm.max_gear,
                        cfg.mode == TrainMode::Tokyo ? tm.points_per_second : other_mean,
                        best_eval_metric);
            std::fflush(stdout);
        }
    }

    print_full_report(best_weights, 30.0);
    print_full_report(best_weights, 60.0);
    return save_outputs(best_weights) ? 0 : 1;
}
