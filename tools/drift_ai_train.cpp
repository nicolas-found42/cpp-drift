// Headless, muted multi-threaded PPO + ES trainer for the RX-7 FD3S multi-floor drift AI.
// Implements the primary-source continuous-control RL architecture documented in
// docs/drift-ai-training-research.md:
//   - L1-resident ego-centric actor (80 -> 128 -> 64 -> 7, 74.5 KB) with Welford RunningMeanStd
//     folded algebraically into (W1, b1) at export (0 extra runtime FLOPs)
//   - Asymmetric privileged critic (102 -> 256 -> 256 -> 1, LayerNorm + SiLU) trained on DreamerV3
//     symlog return targets / symexp decoding to handle 629x-3200x multi-floor chain bonuses
//   - Orthogonal QR initialization, Adam eps=1e-5, zero weight decay on log_std & biases,
//     per-minibatch advantage normalization, Schulman k3 target-KL early stopping
//   - Deterministic 2-point Gauss-Hermite squashed-Normal entropy + logit-saturation guard
//   - Exact PPO minibatch left-right symmetry data augmentation (Mittal et al., ICRA 2024)
//   - CAPS temporal action-smoothness regularization (Mysore et al., ICRA 2021)
//   - Stratified 40/25/25/10 mixed-scenario curriculum + Prioritized Level Replay (Jiang et al. 2021)
//   - Dual-layer JSONL telemetry stream (--log-jsonl) for real-time motorsport pit-wall TUI
//
// Zero SDL, zero audio, zero GPU dependencies; strictly legal 30 Hz 16-bit gamepad control.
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
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "drift/drift_ai.hpp"

namespace {

using namespace drift;

enum class TrainMode { Tokyo, All, Hybrid, Skidpad };

struct Config {
    TrainMode mode{TrainMode::All};
    int updates{1200};
    int envs{70};
    int horizon{384};
    int epochs{4};
    int batch_size{512};
    int threads{0};
    int eval_every{20};
    double lr_start{3.5e-4};
    double lr_end{3.0e-5};
    double gamma{0.997};
    double gae_lambda{0.95};
    double clip_eps{0.2};
    double vf_coef{0.5};
    double ent_start{0.004};
    double ent_end{0.0003};
    double target_kl{0.025};
    double caps_steer{0.025};
    double caps_pedal{0.008};
    double max_grad_norm{1.0};
    double ep_seconds{60.0};
    double eval_seconds{60.0};
    double jitter_pos{2.0};
    double jitter_yaw{0.30};
    double init_log_std{-0.75};
    int critic_warmup{0};
    bool allow_shift{false};
    bool symmetry_aug{true};
    bool curriculum{true};
    bool plr{true};
    bool init_pretrained{false};
    bool sym_distill{false};
    bool es_polish{false};
    int es_gens{80};
    int es_pop{144};
    double es_sigma_start{0.010};
    double es_sigma_end{0.0018};
    double es_lr_start{0.0030};
    double es_lr_end{0.0004};
    std::uint64_t seed{42};
    std::string init_bin{};
    std::string out_bin{};
    std::string out_cpp{};
    std::string log_jsonl{};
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
constexpr float kLogStdMin = -1.70f;  // sigma >= 0.18 keeps 1/sigma^2 bounded during PPO
constexpr float kLogStdMax = -0.15f;
constexpr float kLnEps = 1e-5f;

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

float symlog_f(float x) noexcept {
    return std::copysign(std::log1p(std::abs(x)), x);
}

float symexp_f(float y) noexcept {
    const float c = std::clamp(std::isfinite(y) ? y : 0.0f, -10.0f, 10.0f);
    return std::copysign(std::expm1(std::abs(c)), c);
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
// Exact Orthogonal QR Initialization (Modified Gram-Schmidt, Saxe et al. 2014 / CleanRL)
// ---------------------------------------------------------------------------------------------
void fill_orthogonal(float* out, std::size_t rows, std::size_t cols, float gain, FastRng& rng) {
    const std::size_t m = std::max(rows, cols);
    const std::size_t n = std::min(rows, cols);
    std::vector<double> q(m * n, 0.0);
    for (std::size_t i = 0; i < m * n; ++i) q[i] = static_cast<double>(rng.normal());

    // Orthonormalize the `n` columns of length `m` via two-pass modified Gram-Schmidt.
    for (std::size_t j = 0; j < n; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t k = 0; k < j; ++k) {
                double dot_jk = 0.0;
                for (std::size_t i = 0; i < m; ++i) dot_jk += q[i * n + k] * q[i * n + j];
                for (std::size_t i = 0; i < m; ++i) q[i * n + j] -= dot_jk * q[i * n + k];
            }
        }
        double norm2 = 0.0;
        for (std::size_t i = 0; i < m; ++i) norm2 += q[i * n + j] * q[i * n + j];
        const double inv = (norm2 > 1e-18) ? (1.0 / std::sqrt(norm2)) : 0.0;
        for (std::size_t i = 0; i < m; ++i) q[i * n + j] *= inv;
    }

    if (rows >= cols) {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                out[r * cols + c] = static_cast<float>(q[r * cols + c]) * gain;
            }
        }
    } else {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                out[r * cols + c] = static_cast<float>(q[c * rows + r]) * gain;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Symmetry-Preserving Running Observation Normalization (Welford RunningMeanStd)
// ---------------------------------------------------------------------------------------------
constexpr std::array<std::size_t, 17> kOddActorIdx{1,  3,  6,  7,  14, 22, 47, 51, 56,
                                                   62, 64, 70, 71, 72, 73, 76, 77};

template <std::size_t Dim>
struct RunningMeanStd {
    std::array<double, Dim> mean{};
    std::array<double, Dim> m2{};
    std::array<bool, Dim> odd_parity{};
    double count{1e-4};

    RunningMeanStd() noexcept {
        // Gentle prior (std = 0.5) so upd=0 never spikes to inv_std=31.6 on pre-scaled features.
        count = 256.0;
        m2.fill(256.0 * 0.25);
        for (std::size_t idx : kOddActorIdx) {
            if (idx < Dim) odd_parity[idx] = true;
        }
    }

    void update_batch(const float* data, std::size_t n_samples) noexcept {
        if (n_samples == 0) return;
        std::array<double, Dim> b_mean{};
        std::array<double, Dim> b_var{};
        const double inv_n = 1.0 / static_cast<double>(n_samples);
        for (std::size_t s = 0; s < n_samples; ++s) {
            const float* row = data + s * Dim;
            for (std::size_t d = 0; d < Dim; ++d) {
                const double x = static_cast<double>(row[d]);
                if (!odd_parity[d]) b_mean[d] += x;
            }
        }
        for (std::size_t d = 0; d < Dim; ++d) b_mean[d] *= inv_n;

        // Enforce identical mean/std across left-right symmetric ray pairs so mirroring commutes
        // strictly with observation normalization.
        for (std::size_t i = 1; i < 8; ++i) {
            const double avg = 0.5 * (b_mean[25 + i] + b_mean[25 + (16 - i)]);
            b_mean[25 + i] = avg;
            b_mean[25 + (16 - i)] = avg;
        }
        {
            const double avg0 = 0.5 * (b_mean[41] + b_mean[45]);
            b_mean[41] = b_mean[45] = avg0;
            const double avg1 = 0.5 * (b_mean[42] + b_mean[44]);
            b_mean[42] = b_mean[44] = avg1;
        }

        for (std::size_t s = 0; s < n_samples; ++s) {
            const float* row = data + s * Dim;
            for (std::size_t d = 0; d < Dim; ++d) {
                const double diff = static_cast<double>(row[d]) - b_mean[d];
                b_var[d] += diff * diff;
            }
        }
        for (std::size_t d = 0; d < Dim; ++d) b_var[d] *= inv_n;
        for (std::size_t i = 1; i < 8; ++i) {
            const double avg = 0.5 * (b_var[25 + i] + b_var[25 + (16 - i)]);
            b_var[25 + i] = avg;
            b_var[25 + (16 - i)] = avg;
        }
        {
            const double avg0 = 0.5 * (b_var[41] + b_var[45]);
            b_var[41] = b_var[45] = avg0;
            const double avg1 = 0.5 * (b_var[42] + b_var[44]);
            b_var[42] = b_var[44] = avg1;
        }

        const double batch_n = static_cast<double>(n_samples);
        const double tot = count + batch_n;
        for (std::size_t d = 0; d < Dim; ++d) {
            const double delta = b_mean[d] - mean[d];
            const double new_mean = odd_parity[d] ? 0.0 : (mean[d] + delta * batch_n / tot);
            const double new_m2 =
                m2[d] + b_var[d] * batch_n + delta * delta * count * batch_n / tot;
            mean[d] = new_mean;
            m2[d] = new_m2;
        }
        count = tot;
    }

    float inv_std(std::size_t d) const noexcept {
        // Floor variance at 0.0625 (std >= 0.25, inv_std <= 4.0) so sparse binary features never
        // clip at +/-10 during training and export_folded_policy() stays bit-consistent with eval.
        const double var = std::max(m2[d] / std::max(count, 1.0), 0.0625);
        return static_cast<float>(1.0 / std::sqrt(var + 1e-6));
    }

    void normalize(const float* raw, float* out) const noexcept {
        for (std::size_t d = 0; d < Dim; ++d) {
            const float x = (raw[d] - static_cast<float>(mean[d])) * inv_std(d);
            out[d] = std::clamp(std::isfinite(x) ? x : 0.0f, -10.0f, 10.0f);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Actor (80 -> 128 -> 64 -> 7 + 3 log_std) and Asymmetric Privileged Critic (102 -> 256 -> 256 -> 1)
// ---------------------------------------------------------------------------------------------
constexpr std::size_t kActorTotalParams = kAiParamCount + 3;  // + log_std[0..2]

constexpr std::size_t kPrivExtraDim = 22;
constexpr std::size_t kCritObsDim = kAiObsDim + kPrivExtraDim;  // 102
constexpr std::size_t kCritH1 = 192;
constexpr std::size_t kCritH2 = 192;
constexpr std::size_t kCritW1 = kCritH1 * kCritObsDim;
constexpr std::size_t kCritB1 = kCritH1;
constexpr std::size_t kCritG1 = kCritH1;  // LayerNorm gamma1
constexpr std::size_t kCritN1 = kCritH1;  // LayerNorm beta1
constexpr std::size_t kCritW2 = kCritH2 * kCritH1;
constexpr std::size_t kCritB2 = kCritH2;
constexpr std::size_t kCritG2 = kCritH2;  // LayerNorm gamma2
constexpr std::size_t kCritN2 = kCritH2;  // LayerNorm beta2
constexpr std::size_t kCritW3 = kCritH2;
constexpr std::size_t kCritB3 = 1;
constexpr std::size_t kCritTotalParams = kCritW1 + kCritB1 + kCritG1 + kCritN1 + kCritW2 + kCritB2 +
                                         kCritG2 + kCritN2 + kCritW3 + kCritB3;

struct ActorModel {
    PolicyWeights w{};
    std::array<float, 3> log_std{-0.55f, -0.65f, -0.75f};
};

struct CriticModel {
    std::array<float, kCritTotalParams> data{};
};

void extract_privileged_critic_obs(const Simulation& sim, const std::array<float, kAiObsDim>& actor_obs,
                                   std::span<float, kCritObsDim> out) noexcept {
    std::copy(actor_obs.begin(), actor_obs.end(), out.begin());
    const CarState& s = sim.state();
    const DriftScore& sc = sim.score();
    const Garage& g = sim.garage();
    const ParkingTower* tower = sim.tower();

    // [80..86] 7-hot current floor index (all even-parity under L-R body reflection).
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        out[kAiObsDim + static_cast<std::size_t>(f)] = (s.floor_index == f) ? 1.0f : 0.0f;
    }
    // [87..93] 7-bit visited_floors_mask in active combo chain.
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        const bool vis = (sc.visited_floors_mask &
                          static_cast<std::uint8_t>(1u << static_cast<unsigned>(f))) != 0u;
        out[kAiObsDim + 7u + static_cast<std::size_t>(f)] = vis ? 1.0f : 0.0f;
    }
    // [94..101] Escalating chain progress, combo scale, grip, crash margin, ramp progress, tower direction.
    out[kAiObsDim + 14u] = static_cast<float>(std::clamp(sc.floor_changes / 6.0, 0.0, 1.5));
    out[kAiObsDim + 15u] = static_cast<float>(std::log1p(std::max(0.0, sc.combo)) / 11.0);
    const double mult_cap = std::min(kMaxTowerMultiplier,
                                     5.0 + kFloorMultiplierBoost * static_cast<double>(sc.floor_changes));
    out[kAiObsDim + 16u] = static_cast<float>(mult_cap / kMaxTowerMultiplier);
    out[kAiObsDim + 17u] = static_cast<float>(surface_grip_at(g, s.pos));
    out[kAiObsDim + 18u] = static_cast<float>(g.combo_crash_speed / 4.2);

    float ramp_prog = 0.0f;
    if (tower != nullptr && s.ramp_index >= 0 &&
        s.ramp_index < static_cast<int>(tower->ramps.size())) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(s.ramp_index)];
        const double raw_p = std::clamp(r.progress(s.pos.y), 0.0, 1.0);
        const bool asc = (s.floor_index == r.lower_floor);
        ramp_prog = static_cast<float>(asc ? raw_p : (1.0 - raw_p));
    }
    out[kAiObsDim + 19u] = ramp_prog;

    double wall_d = 60.0;
    for (const Wall& w : g.walls) {
        wall_d = std::min(wall_d, dot(w.normal, s.pos) - w.offset);
    }
    out[kAiObsDim + 20u] = static_cast<float>(std::clamp(wall_d / 30.0, 0.0, 1.5));

    int unvis_above = 0;
    int unvis_below = 0;
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        if ((sc.visited_floors_mask & static_cast<std::uint8_t>(1u << static_cast<unsigned>(f))) != 0u) {
            continue;
        }
        if (f > s.floor_index) ++unvis_above;
        else if (f < s.floor_index) ++unvis_below;
    }
    out[kAiObsDim + 21u] = static_cast<float>(unvis_above - unvis_below) / 6.0f;
}

void mirror_critic_obs(std::span<float, kCritObsDim> o) noexcept {
    mirror_observation(std::span<float, kAiObsDim>(o.data(), kAiObsDim));
    // All 22 privileged features [80..101] are strictly even-parity under L-R reflection!
}

// Algebraically folds Welford obs normalization (obs - mean)/std into Actor layer-1 (W1, b1)
// so deployed PolicyWeights runs with ZERO extra runtime FLOPs.
PolicyWeights export_folded_policy(const ActorModel& actor,
                                   const RunningMeanStd<kAiObsDim>& rms) noexcept {
    PolicyWeights out = actor.w;
    float* w1 = out.data.data();
    float* b1 = w1 + kAiW1Size;
    for (std::size_t i = 0; i < kAiHidden1; ++i) {
        float* row = w1 + i * kAiObsDim;
        double bias_shift = 0.0;
        for (std::size_t j = 0; j < kAiObsDim; ++j) {
            const double inv_s = static_cast<double>(rms.inv_std(j));
            const double w_orig = static_cast<double>(row[j]);
            bias_shift += w_orig * rms.mean[j] * inv_s;
            row[j] = static_cast<float>(w_orig * inv_s);
        }
        b1[i] = static_cast<float>(static_cast<double>(b1[i]) - bias_shift);
    }
    return out;
}

void init_actor(ActorModel& m, std::uint64_t seed) noexcept {
    FastRng rng(seed);
    m.w.data.fill(0.0f);
    std::size_t off = 0;
    fill_orthogonal(m.w.data.data() + off, kAiHidden1, kAiObsDim, std::sqrt(2.0f), rng);
    off += kAiW1Size + kAiB1Size;
    fill_orthogonal(m.w.data.data() + off, kAiHidden2, kAiHidden1, std::sqrt(2.0f), rng);
    off += kAiW2Size + kAiB2Size;
    fill_orthogonal(m.w.data.data() + off, kAiActDim, kAiHidden2, 0.01f, rng);
    off += kAiW3Size;
    m.w.data[off + 0] = 0.0f;   // steer neutral
    m.w.data[off + 1] = 1.2f;   // throttle ~0.77 (launch immediately)
    m.w.data[off + 2] = -2.4f;  // brake ~0.08
    m.w.data[off + 3] = -2.8f;  // handbrake rare
    m.w.data[off + 4] = -3.4f;  // clutch rare
    m.w.data[off + 5] = -4.2f;  // RB upshift rare
    m.w.data[off + 6] = -4.4f;  // LB downshift rare
    m.log_std = {-0.45f, -0.55f, -0.65f};
}

void init_critic(CriticModel& c, std::uint64_t seed) noexcept {
    FastRng rng(seed);
    c.data.fill(0.0f);
    std::size_t off = 0;
    fill_orthogonal(c.data.data() + off, kCritH1, kCritObsDim, std::sqrt(2.0f), rng);
    off += kCritW1 + kCritB1;
    for (std::size_t i = 0; i < kCritG1; ++i) c.data[off + i] = 1.0f;  // LN gamma1 = 1
    off += kCritG1 + kCritN1;
    fill_orthogonal(c.data.data() + off, kCritH2, kCritH1, std::sqrt(2.0f), rng);
    off += kCritW2 + kCritB2;
    for (std::size_t i = 0; i < kCritG2; ++i) c.data[off + i] = 1.0f;  // LN gamma2 = 1
    off += kCritG2 + kCritN2;
    fill_orthogonal(c.data.data() + off, 1, kCritH2, 1.0f, rng);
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
    std::array<float, kCritH1> z1_hat{};
    std::array<float, kCritH1> u1{};
    std::array<float, kCritH1> h1{};
    float inv_std1{1.0f};
    std::array<float, kCritH2> z2_hat{};
    std::array<float, kCritH2> u2{};
    std::array<float, kCritH2> h2{};
    float inv_std2{1.0f};
    float y_symlog{0.0f};
};

// Returns symlog value prediction (decode with symexp_f for GAE returns).
float critic_forward_symlog(const CriticModel& c, const float* obs, CriticCache& cache) noexcept {
    const float* p = c.data.data();
    const float* w1 = p; p += kCritW1;
    const float* b1 = p; p += kCritB1;
    const float* g1 = p; p += kCritG1;
    const float* n1 = p; p += kCritN1;
    const float* w2 = p; p += kCritW2;
    const float* b2 = p; p += kCritB2;
    const float* g2 = p; p += kCritG2;
    const float* n2 = p; p += kCritN2;
    const float* w3 = p; p += kCritW3;
    const float* b3 = p;

    std::array<float, kCritH1> z1{};
    float mean1 = 0.0f;
    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float* row = w1 + i * kCritObsDim;
        float acc = b1[i];
        for (std::size_t j = 0; j < kCritObsDim; ++j) acc += row[j] * obs[j];
        z1[i] = acc;
        mean1 += acc;
    }
    mean1 /= static_cast<float>(kCritH1);
    float var1 = 0.0f;
    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float d = z1[i] - mean1;
        var1 += d * d;
    }
    cache.inv_std1 = 1.0f / std::sqrt(var1 / static_cast<float>(kCritH1) + kLnEps);
    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float zh = (z1[i] - mean1) * cache.inv_std1;
        cache.z1_hat[i] = zh;
        const float u = g1[i] * zh + n1[i];
        cache.u1[i] = u;
        cache.h1[i] = u * sigmoid_f(u);  // SiLU
    }

    std::array<float, kCritH2> z2{};
    float mean2 = 0.0f;
    for (std::size_t i = 0; i < kCritH2; ++i) {
        const float* row = w2 + i * kCritH1;
        float acc = b2[i];
        for (std::size_t j = 0; j < kCritH1; ++j) acc += row[j] * cache.h1[j];
        z2[i] = acc;
        mean2 += acc;
    }
    mean2 /= static_cast<float>(kCritH2);
    float var2 = 0.0f;
    for (std::size_t i = 0; i < kCritH2; ++i) {
        const float d = z2[i] - mean2;
        var2 += d * d;
    }
    cache.inv_std2 = 1.0f / std::sqrt(var2 / static_cast<float>(kCritH2) + kLnEps);
    for (std::size_t i = 0; i < kCritH2; ++i) {
        const float zh = (z2[i] - mean2) * cache.inv_std2;
        cache.z2_hat[i] = zh;
        const float u = g2[i] * zh + n2[i];
        cache.u2[i] = u;
        cache.h2[i] = u * sigmoid_f(u);  // SiLU
    }

    float y = b3[0];
    for (std::size_t j = 0; j < kCritH2; ++j) y += w3[j] * cache.h2[j];
    cache.y_symlog = y;
    return y;
}

void critic_backward_add(const CriticModel& c, const float* obs, const CriticCache& cache, float dy,
                         float* grad) noexcept {
    const float* p = c.data.data();
    const float* g1 = p + kCritW1 + kCritB1;
    const float* w2 = g1 + kCritG1 + kCritN1;
    const float* g2 = w2 + kCritW2 + kCritB2;
    const float* w3 = g2 + kCritG2 + kCritN2;

    float* gw1 = grad;
    float* gb1 = gw1 + kCritW1;
    float* gg1 = gb1 + kCritB1;
    float* gn1 = gg1 + kCritG1;
    float* gw2 = gn1 + kCritN1;
    float* gb2 = gw2 + kCritW2;
    float* gg2 = gb2 + kCritB2;
    float* gn2 = gg2 + kCritG2;
    float* gw3 = gn2 + kCritN2;
    float* gb3 = gw3 + kCritW3;

    gb3[0] += dy;
    std::array<float, kCritH2> dzhat2{};
    float m1_2 = 0.0f;
    float m2_2 = 0.0f;
    for (std::size_t i = 0; i < kCritH2; ++i) {
        gw3[i] += dy * cache.h2[i];
        const float dh = dy * w3[i];
        const float s = sigmoid_f(cache.u2[i]);
        const float du = dh * s * (1.0f + cache.u2[i] * (1.0f - s));
        gg2[i] += du * cache.z2_hat[i];
        gn2[i] += du;
        const float dzh = du * g2[i];
        dzhat2[i] = dzh;
        m1_2 += dzh;
        m2_2 += dzh * cache.z2_hat[i];
    }
    m1_2 /= static_cast<float>(kCritH2);
    m2_2 /= static_cast<float>(kCritH2);

    std::array<float, kCritH1> dh1{};
    for (std::size_t i = 0; i < kCritH2; ++i) {
        const float dz = cache.inv_std2 * (dzhat2[i] - m1_2 - cache.z2_hat[i] * m2_2);
        gb2[i] += dz;
        float* grow = gw2 + i * kCritH1;
        const float* wrow = w2 + i * kCritH1;
        for (std::size_t j = 0; j < kCritH1; ++j) {
            grow[j] += dz * cache.h1[j];
            dh1[j] += dz * wrow[j];
        }
    }

    std::array<float, kCritH1> dzhat1{};
    float m1_1 = 0.0f;
    float m2_1 = 0.0f;
    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float s = sigmoid_f(cache.u1[i]);
        const float du = dh1[i] * s * (1.0f + cache.u1[i] * (1.0f - s));
        gg1[i] += du * cache.z1_hat[i];
        gn1[i] += du;
        const float dzh = du * g1[i];
        dzhat1[i] = dzh;
        m1_1 += dzh;
        m2_1 += dzh * cache.z1_hat[i];
    }
    m1_1 /= static_cast<float>(kCritH1);
    m2_1 /= static_cast<float>(kCritH1);

    for (std::size_t i = 0; i < kCritH1; ++i) {
        const float dz = cache.inv_std1 * (dzhat1[i] - m1_1 - cache.z1_hat[i] * m2_1);
        gb1[i] += dz;
        float* grow = gw1 + i * kCritObsDim;
        for (std::size_t j = 0; j < kCritObsDim; ++j) {
            grow[j] += dz * obs[j];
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
        const float ls = std::clamp(m.log_std[i], kLogStdMin, kLogStdMax);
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

float eval_action_logprob_only(const ActorModel& m, const std::array<float, kAiActDim>& y,
                               const SampledAction& a, bool allow_shift) noexcept {
    float lp = 0.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        const float ls = std::clamp(m.log_std[i], kLogStdMin, kLogStdMax);
        const float u = (a.z[i] - y[i]) / std::exp(ls);
        lp += -0.5f * u * u - ls - kHalfLog2Pi;
    }
    lp += a.btn_a ? -softplus_f(-y[3]) : -softplus_f(y[3]);
    lp += a.btn_x ? -softplus_f(-y[4]) : -softplus_f(y[4]);
    if (allow_shift) {
        float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f;
        softmax3(y[5], y[6], q0, q1, q2);
        lp += std::log(std::max((a.shift_cat == 0) ? q0 : ((a.shift_cat == 1) ? q1 : q2), 1e-8f));
    }
    return lp;
}

// Computes log_prob, deterministic 2-point Gauss-Hermite squashed-Normal entropy (penalizing logit
// saturation inside tanh/sigmoid tails), and exact gradients wrt y[0..6] and log_std[0..2].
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
        const float ls = std::clamp(m.log_std[i], kLogStdMin, kLogStdMax);
        const float sd = std::exp(ls);
        const float inv_sd = 1.0f / sd;
        const float u = (a.z[i] - y[i]) * inv_sd;
        log_prob += -0.5f * u * u - ls - kHalfLog2Pi;
        dlogp_dy[i] = u * inv_sd;
        dlogp_dls[i] = u * u - 1.0f;

        // 2-point Gauss-Hermite squashed-Normal entropy on steer and scale; do not pull
        // throttle/brake means toward 50% (a real drift car wants full gas + zero brake!).
        const float zp = y[i] + sd;
        const float zm = y[i] - sd;
        if (i == 0) {
            const float tp = std::tanh(zp);
            const float tm = std::tanh(zm);
            const float j_p = 2.0f * (0.69314718f - zp - softplus_f(-2.0f * zp));
            const float j_m = 2.0f * (0.69314718f - zm - softplus_f(-2.0f * zm));
            entropy += (ls + 0.5f + kHalfLog2Pi) + 0.5f * (j_p + j_m);
            dent_dy[0] = -(tp + tm);
            dent_dls[0] = 1.0f - sd * (tp - tm);
        } else {
            entropy += ls + 0.5f + kHalfLog2Pi;
            dent_dy[i] = 0.0f;
            dent_dls[i] = 1.0f;
        }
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
// Parallel Vector Environment with Stratified 40/25/25/10 Mixed-Scenario Curriculum & PLR
// ---------------------------------------------------------------------------------------------
struct DriftEnv {
    Level level{Level::TokyoB2};
    bool allow_jitter{true};
    bool use_curriculum{true};
    bool is_skidpad{false};
    double jitter_pos{2.0};
    double jitter_yaw{0.30};
    double gamma{0.997};
    int max_steps{1800};  // 60s at 30 Hz
    std::array<Garage, static_cast<std::size_t>(Level::Count)> garages{};
    Simulation sim{};
    ControllerAdapter adapter{};
    ControllerInput last_pad{};
    int shift_cooldown{0};
    int step_count{0};
    int stall_steps{0};
    int start_level_idx{0};
    std::uint8_t ep_visited_mask{0};
    bool entered_ramp_ep{false};
    FastRng rng{1};

    // Bounded episodic PBRS (Grzes 2017): rewards unbroken multi-floor chains (drift_time +
    // floor_changes), anti-circle freshness, and ramp progress strictly toward floors NOT YET
    // visited in this episode (preventing bank-out ramp ping-pong!).
    double potential(const Simulation& s) const noexcept {
        const DriftScore& sc = s.score();
        const CarState& st = s.state();
        const double speed = length(st.vel);
        const double turn_excess = std::max(0.0, std::abs(sc.same_dir_turn_rad) - 1.10 * kPi);
        double phi = 0.30 * std::min(sc.drift_time, 24.0) +
                     0.60 * static_cast<double>(std::min(sc.floor_changes, 6)) +
                     0.15 * std::min(speed / 12.0, 1.0) - 0.80 * sc.stale_heat -
                     0.45 * turn_excess;
        const ParkingTower* tower = s.tower();
        if (tower != nullptr && st.ramp_index >= 0 &&
            st.ramp_index < static_cast<int>(tower->ramps.size()) && sc.combo > 0.0) {
            const Ramp& r = tower->ramps[static_cast<std::size_t>(st.ramp_index)];
            const bool asc = (st.floor_index == r.lower_floor);
            const int dest = asc ? r.upper_floor : r.lower_floor;
            const bool unvisited =
                dest >= 0 && dest < ParkingTower::kFloorCount &&
                (ep_visited_mask &
                 static_cast<std::uint8_t>(1u << static_cast<unsigned>(dest))) == 0u;
            if (unvisited) {
                const double raw_p = std::clamp(r.progress(st.pos.y), 0.0, 1.0);
                const double prog = asc ? raw_p : (1.0 - raw_p);
                phi += 4.0 * prog;
            }
        }
        return phi;
    }

    void init(Level lv, bool jitter, bool curr, double jp, double jy, double ep_s, double gm,
              bool skidpad, std::uint64_t seed) {
        level = lv;
        start_level_idx = static_cast<int>(lv);
        allow_jitter = jitter;
        use_curriculum = curr && !skidpad;
        is_skidpad = skidpad;
        jitter_pos = jp;
        jitter_yaw = jy;
        gamma = gm;
        const double ctrl_hz = static_cast<double>(Simulation::kHz) / kAiControlSubsteps;
        max_steps = std::max(30, static_cast<int>(std::llround(ep_s * ctrl_hz)));
        for (std::size_t i = 0; i < garages.size(); ++i) {
            garages[i] = make_garage(static_cast<Level>(i));
            if (skidpad) {
                garages[i].walls.clear();
                garages[i].obstacles.clear();
                garages[i].tower.reset();
                garages[i].connected_tower = false;
                garages[i].surface_variation = false;
                garages[i].spawn_pos = {0.0, 0.0};
                garages[i].spawn_yaw = 0.0;
            }
        }
        rng = FastRng(seed);
        reset_with_level(lv);
    }

    void reset_with_level(Level lv) {
        level = lv;
        start_level_idx = static_cast<int>(lv);
        Garage g = garages[static_cast<std::size_t>(lv)];
        const VehicleParams vp{};

        // Stratified 50/20/25/5 mixed-scenario start distribution (Wurman et al. 2022).
        const double scenario_u = use_curriculum ? rng.uniform01() : 0.0;

        if (scenario_u < 0.50) {
            // 50%: Genuine standing start with optional jitter.
            if (allow_jitter && (jitter_pos > 0.0 || jitter_yaw > 0.0)) {
                for (int attempt = 0; attempt < 8; ++attempt) {
                    const double dx = (rng.uniform01() * 2.0 - 1.0) * jitter_pos;
                    const double dy = (rng.uniform01() * 2.0 - 1.0) * jitter_pos;
                    const double dyaw = (rng.uniform01() * 2.0 - 1.0) * jitter_yaw;
                    const Vec2 p = g.spawn_pos + Vec2{dx, dy};
                    const double yaw = wrap_angle(g.spawn_yaw + dyaw);
                    const OBB box{{p.x + std::cos(yaw) * vp.box_center_x,
                                   p.y + std::sin(yaw) * vp.box_center_x},
                                  {vp.half_length + 0.5, vp.half_width + 0.5},
                                  yaw};
                    if (is_clear(g, box)) {
                        g.spawn_pos = p;
                        g.spawn_yaw = yaw;
                        break;
                    }
                }
            }
            sim = Simulation(vp, std::move(g));
        } else if (scenario_u < 0.70) {
            // 20%: Rolling mid-floor high-speed entry (13..19 m/s, 2nd gear) in an open expressway.
            sim = Simulation(vp, g);
            const ParkingTower* tower = sim.tower();
            if (tower != nullptr) {
                for (int attempt = 0; attempt < 16; ++attempt) {
                    const double px = (rng.uniform01() * 2.0 - 1.0) * 60.0;
                    const double py = (rng.uniform01() * 2.0 - 1.0) * 52.0;
                    const double yaw = (rng.uniform01() * 2.0 - 1.0) * kPi;
                    const OBB box{{px + std::cos(yaw) * vp.box_center_x,
                                   py + std::sin(yaw) * vp.box_center_x},
                                  {vp.half_length + 2.5, vp.half_width + 2.5},
                                  yaw};
                    if (is_clear(g, box)) {
                        CarState st = make_rest_state(vp, {px, py}, yaw);
                        st.floor_index = g.floor_index;
                        st.pos_z = g.base_z;
                        const double spd = 13.0 + 6.0 * rng.uniform01();
                        const double slip = (rng.uniform01() * 2.0 - 1.0) * 0.45;
                        st.vel = heading_vec(yaw + slip) * spd;
                        st.gear = 2;
                        st.engine_rpm = 5600.0;
                        st.boost = 0.65;
                        st.wheel_omega.fill(spd / vp.wheel_radius);
                        sim.set_state(st);
                        break;
                    }
                }
            }
        } else if (scenario_u < 0.95) {
            // 25%: Ramp-approach start (both uphill climbs AND Roof-Deck/upper-floor clockwise
            // descents!) with an already-rolling car so multi-floor chains get rich dense experience.
            sim = Simulation(vp, g);
            const ParkingTower* tower = sim.tower();
            if (tower != nullptr) {
                const int up_r = tower->up_ramp_for_floor(g.floor_index);
                const int dn_r = tower->down_ramp_for_floor(g.floor_index);
                bool ascending = true;
                int ridx = up_r;
                if (up_r < 0 || (dn_r >= 0 && rng.uniform01() < 0.45)) {
                    ridx = dn_r;
                    ascending = false;
                }
                if (ridx >= 0) {
                    const Ramp& r = tower->ramps[static_cast<std::size_t>(ridx)];
                    const double portal_y = ascending ? r.low_y : r.high_y;
                    const double ramp_dir = (r.high_y > r.low_y) ? 1.0 : -1.0;
                    const double entry_dir = ascending ? ramp_dir : -ramp_dir;
                    const double approach_sign = -entry_dir;
                    const double lead_dist = 14.0 + 16.0 * rng.uniform01();
                    const double ramp_mid_x = 0.5 * (r.min_x + r.max_x);
                    const double px = ramp_mid_x + (rng.uniform01() * 2.0 - 1.0) * 6.0;
                    const double py = std::clamp(portal_y + approach_sign * lead_dist, -52.0, 52.0);
                    const double target_yaw = (entry_dir > 0.0) ? (0.5 * kPi) : (-0.5 * kPi);
                    const double yaw = wrap_angle(target_yaw + (rng.uniform01() * 2.0 - 1.0) * 0.28);
                    const OBB box{{px + std::cos(yaw) * vp.box_center_x,
                                   py + std::sin(yaw) * vp.box_center_x},
                                  {vp.half_length + 1.8, vp.half_width + 1.8},
                                  yaw};
                    if (is_clear(g, box)) {
                        CarState st = make_rest_state(vp, {px, py}, yaw);
                        st.floor_index = g.floor_index;
                        st.pos_z = g.base_z;
                        const double spd = 12.0 + 7.0 * rng.uniform01();
                        const double slip = (rng.uniform01() * 2.0 - 1.0) * 0.40;
                        st.vel = heading_vec(yaw + slip) * spd;
                        st.gear = 2;
                        st.engine_rpm = 5400.0;
                        st.boost = 0.6;
                        st.wheel_omega.fill(spd / vp.wheel_radius);
                        sim.set_state(st);
                        // If practicing a downhill descent from an intermediate floor, pre-mark
                        // upper floors visited via a legal 1-tick drift start so descending targets
                        // the unvisited lower stories cleanly.
                        if (!ascending && g.floor_index < ParkingTower::kFloorCount - 1) {
                            // Launch 1/60s drift so combo is live cleanly without cheating physics.
                            for (int k = 0; k < 12; ++k) sim.step({.throttle = 0.8, .steer = 0.3});
                        }
                    }
                }
            }
        } else {
            // 10%: High-angle drift-catch recovery starts (50..78 deg slip at 12..17 m/s).
            sim = Simulation(vp, g);
            for (int attempt = 0; attempt < 16; ++attempt) {
                const double px = (rng.uniform01() * 2.0 - 1.0) * 58.0;
                const double py = (rng.uniform01() * 2.0 - 1.0) * 48.0;
                const double yaw = (rng.uniform01() * 2.0 - 1.0) * kPi;
                const OBB box{{px + std::cos(yaw) * vp.box_center_x,
                               py + std::sin(yaw) * vp.box_center_x},
                              {vp.half_length + 3.0, vp.half_width + 3.0},
                              yaw};
                if (is_clear(g, box)) {
                    CarState st = make_rest_state(vp, {px, py}, yaw);
                    st.floor_index = g.floor_index;
                    st.pos_z = g.base_z;
                    const double spd = 12.0 + 5.0 * rng.uniform01();
                    const double sign = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
                    const double slip = sign * (0.85 + 0.45 * rng.uniform01());
                    st.vel = heading_vec(yaw + slip) * spd;
                    st.yaw_rate = -sign * (1.2 + 0.8 * rng.uniform01());
                    st.gear = 2;
                    st.engine_rpm = 6000.0;
                    st.boost = 0.7;
                    st.wheel_omega.fill(spd / vp.wheel_radius);
                    sim.set_state(st);
                    break;
                }
            }
        }

        adapter.reset();
        last_pad = ControllerInput{};
        shift_cooldown = 0;
        step_count = 0;
        stall_steps = 0;
        ep_visited_mask = static_cast<std::uint8_t>(
            1u << static_cast<unsigned>(std::clamp(sim.state().floor_index, 0, 7)));
        entered_ramp_ep = false;
    }

    struct StepResult {
        float reward{0.0f};
        bool terminated{false};
        bool truncated{false};
        bool crashed{false};
        bool ramp_entered{false};
        bool floor_changed{false};
    };

    StepResult step(const SampledAction& act) noexcept {
        const double phi_before = potential(sim);
        const ControllerInput pad = action_to_controller(act, shift_cooldown);
        last_pad = pad;
        ControlInput ctrl = adapter.to_control_input(pad);

        double step_reward = 0.0;
        bool crashed = false;
        bool ramp_entered = false;
        bool floor_changed = false;

        for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
            const double prev_total = sim.score().total;
            const double prev_combo = sim.score().combo;
            const double prev_pts = prev_total + prev_combo;
            const int prev_ramp = sim.state().ramp_index;
            const int prev_fl = sim.state().floor_index;

            ControlInput tick_in = ctrl;
            if (sub > 0) tick_in.shift = 0;
            sim.step(tick_in);

            const DriftScore& sc = sim.score();
            const CarState& st = sim.state();
            if (prev_ramp < 0 && st.ramp_index >= 0) {
                ramp_entered = true;
                entered_ramp_ep = true;
            }
            if (st.floor_index != prev_fl) {
                floor_changed = true;
                ep_visited_mask |= static_cast<std::uint8_t>(
                    1u << static_cast<unsigned>(std::clamp(st.floor_index, 0, 7)));
            }

            const double now_pts = sc.total + sc.combo;
            const bool combo_wiped =
                (prev_combo > 0.0 && sc.combo == 0.0 && sc.total <= prev_total + 1e-9);
            const bool hard_hit =
                (prev_combo == 0.0 &&
                 sim.last_impact_impulse() >
                     sim.params().mass * sim.garage().combo_crash_speed * 0.55);

            if (combo_wiped || hard_hit) {
                crashed = true;
                step_reward -= std::min(15.0, prev_combo / 250.0) + 2.0;
                break;
            }

            const double delta = now_pts - prev_pts;
            step_reward += delta / 50.0;
            if (sc.circling) step_reward -= 0.025;
            if (sc.scraping) step_reward -= 0.015;
        }

        ++step_count;
        const double speed = length(sim.state().vel);
        if (!crashed) {
            if (speed < 4.5 && !sim.score().drifting) {
                ++stall_steps;
            } else {
                stall_steps = 0;
            }
        }
        const bool stalled = !crashed && (stall_steps >= 90);  // 3 s below drift speed
        if (stalled) step_reward -= 3.0;

        // Exact episodic PBRS (Grzes 2017): Phi(s_term) == 0 for EVERY terminal state (crashed OR stalled).
        const bool terminated = crashed || stalled;
        const double phi_after = terminated ? 0.0 : potential(sim);
        step_reward += gamma * phi_after - phi_before;

        const bool truncated = !terminated && (step_count >= max_steps);
        return {static_cast<float>(step_reward), terminated, truncated, crashed, ramp_entered,
                floor_changed};
    }
};

// Adam optimizer with eps=1e-5 (CleanRL/SB3) and selective weight-decay mask (excluding biases & log_std).
struct Adam {
    std::vector<double> m;
    std::vector<double> v;
    std::vector<std::uint8_t> decay_mask;
    int step_num{0};

    explicit Adam(std::size_t n) : m(n, 0.0), v(n, 0.0), decay_mask(n, 1u) {}

    struct Stats {
        double grad_norm{0.0};
        bool clipped{false};
    };

    Stats update(float* params, const float* grad, std::size_t n, double lr, double max_norm,
                 bool ascent, double weight_decay = 0.0) {
        double norm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(grad[i]);
            norm2 += g * g;
        }
        const double norm = std::sqrt(norm2);
        const bool clipped = (norm > max_norm && norm > 1e-12);
        const double clip_scale = clipped ? (max_norm / norm) : 1.0;

        ++step_num;
        constexpr double kB1 = 0.9;
        constexpr double kB2 = 0.999;
        constexpr double kEps = 1e-5;  // CleanRL / Andrychowicz et al. 2021
        const double bc1 = 1.0 - std::pow(kB1, static_cast<double>(step_num));
        const double bc2 = 1.0 - std::pow(kB2, static_cast<double>(step_num));
        const double sign = ascent ? 1.0 : -1.0;

        for (std::size_t i = 0; i < n; ++i) {
            const double g = static_cast<double>(grad[i]) * clip_scale;
            m[i] = kB1 * m[i] + (1.0 - kB1) * g;
            v[i] = kB2 * v[i] + (1.0 - kB2) * g * g;
            const double step = lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + kEps);
            double p = static_cast<double>(params[i]);
            const double wd = decay_mask[i] ? weight_decay : 0.0;
            p += sign * step - lr * wd * p;
            params[i] = static_cast<float>(p);
        }
        return {norm, clipped};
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

// ---------------------------------------------------------------------------------------------
// Dual-Layer JSONL Pit-Wall Telemetry Export (for tools/drift_ai_tui.py)
// ---------------------------------------------------------------------------------------------
void write_jsonl_meta(std::ofstream& out, const Config& cfg, int n_threads) {
    if (!out.is_open()) return;
    const auto tower = shared_parking_tower();
    out << "{\"type\":\"meta\",\"actor_params\":" << kAiParamCount
        << ",\"critic_params\":" << kCritTotalParams << ",\"obs_dim\":" << kAiObsDim
        << ",\"updates\":" << cfg.updates << ",\"envs\":" << cfg.envs
        << ",\"horizon\":" << cfg.horizon << ",\"threads\":" << n_threads
        << ",\"half_x\":" << kTowerHalfX << ",\"half_y\":" << kTowerHalfY
        << ",\"floors\":[";
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        const Garage& fl = tower->floor(f);
        if (f > 0) out << ",";
        out << "{\"idx\":" << f << ",\"code\":\"" << floor_code(fl.level)
            << "\",\"name\":\"" << level_name(fl.level) << "\",\"base_z\":" << fl.base_z
            << ",\"pillars\":[";
        bool first_p = true;
        for (const Obstacle& o : fl.obstacles) {
            if (o.kind != ObstacleKind::Pillar) continue;
            if (!first_p) out << ",";
            first_p = false;
            out << "[" << std::round(o.box.center.x * 10.0) / 10.0 << ","
                << std::round(o.box.center.y * 10.0) / 10.0 << "]";
        }
        out << "]}";
    }
    out << "],\"ramps\":[";
    for (std::size_t i = 0; i < tower->ramps.size(); ++i) {
        const Ramp& r = tower->ramps[i];
        if (i > 0) out << ",";
        out << "{\"lo\":" << r.lower_floor << ",\"hi\":" << r.upper_floor
            << ",\"east\":" << (r.on_east ? "true" : "false") << ",\"min_x\":" << r.min_x
            << ",\"max_x\":" << r.max_x << ",\"low_y\":" << r.low_y << ",\"high_y\":" << r.high_y
            << "}";
    }
    out << "]}\n";
    out.flush();
}

// Captures a compact 6 Hz (~180-frame, 30 s) showcase cockpit & top-down trace for the live TUI.
void append_demo_trace_json(std::ostream& out, const PolicyWeights& w, const Garage& g,
                            double dur_s = 30.0) {
    Simulation sim(VehicleParams{}, g);
    DriftAiDriver drv(w);
    const int total_ticks = static_cast<int>(std::llround(dur_s * Simulation::kHz));
    constexpr int kSampleEvery = 40;  // 240 / 40 = 6 Hz (180 frames over 30 s)
    out << "[";
    bool first = true;
    for (int t = 0; t < total_ticks; ++t) {
        const ControlInput in = drv.next_control(sim);
        sim.step(in);
        if (t % kSampleEvery != 0) continue;
        const CarState& st = sim.state();
        const DriftScore& sc = sim.score();
        const ControllerInput pad = drv.last_controller();
        const double kmh = length(st.vel) * 3.6;
        const double beta_deg = body_slip_angle(st) * (180.0 / kPi);
        if (!first) out << ",";
        first = false;
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "{\"t\":%.2f,\"x\":%.1f,\"y\":%.1f,\"fl\":%d,\"rmp\":%d,\"yaw\":%.2f,\"kmh\":%.1f,"
            "\"rpm\":%.0f,\"g\":%d,\"bst\":%.2f,\"beta\":%.1f,\"st\":%.2f,\"th\":%.2f,\"br\":%.2f,"
            "\"hb\":%d,\"u\":[%.2f,%.2f,%.2f,%.2f],\"ax\":%.2f,\"ay\":%.2f,\"cmb\":%.0f,"
            "\"tot\":%.0f,\"m\":%.1f,\"dr\":%d,\"cl\":%d,\"ci\":%d,\"fc\":%d,\"vm\":%u}",
            static_cast<double>(t) * Simulation::kDt, st.pos.x, st.pos.y, st.floor_index,
            st.ramp_index, st.yaw, kmh, st.engine_rpm, st.gear, st.boost, beta_deg,
            static_cast<double>(pad.left_stick_x) / kAxisMax,
            static_cast<double>(pad.right_trigger) / kAxisMax,
            static_cast<double>(pad.left_trigger) / kAxisMax, pad.button_a ? 1 : 0,
            st.utilization[FL], st.utilization[FR], st.utilization[RL], st.utilization[RR],
            st.accel_long / 9.81, st.accel_lat / 9.81, sc.combo, sc.total, sc.multiplier,
            sc.drifting ? 1 : 0, sc.near_pillar ? 1 : 0, sc.circling ? 1 : 0, sc.floor_changes,
            static_cast<unsigned>(sc.visited_floors_mask));
        out << buf;
    }
    out << "]";
}

void print_full_report(const PolicyWeights& w, double eval_s) {
    std::printf("\n=== Deterministic Headless Evaluation (%.0fs, 30 Hz legal gamepad) ===\n", eval_s);
    std::printf("%-14s %8s %7s %5s %5s %5s %5s %6s %5s %5s %4s %4s %4s %5s\n", "COURSE", "SCORE",
                "PTS/S", "MULT", "DRIFT", "CLIP", "CIRC", "KM/H", "BETA", "CELLS", "FLRS", "IMP",
                "GEAR", "JITR");
    double sum_pps = 0.0;
    double sum_circ = 0.0;
    double sum_cells = 0.0;
    double sum_jitr = 0.0;
    int sum_imp = 0;
    const auto n_levels = static_cast<std::size_t>(Level::Count);
    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics m = evaluate_policy_headless(w, make_garage(lv), eval_s);
        sum_pps += m.points_per_second;
        sum_circ += m.circle_fraction;
        sum_cells += static_cast<double>(m.unique_cells);
        sum_jitr += m.steer_rms_dt;
        sum_imp += m.impacts;
        std::printf("%-14s %8.0f %7.1f %4.1fx %4.0f%% %4.0f%% %4.0f%% %6.1f %4.1f° %5d %4d %4d %4d %5.2f\n",
                    level_name(lv), m.total_score, m.points_per_second, m.max_multiplier,
                    m.drift_fraction * 100.0, m.clip_fraction * 100.0, m.circle_fraction * 100.0,
                    m.mean_speed_ms * 3.6, m.mean_beta_deg, m.unique_cells, m.floors_visited,
                    m.impacts, m.max_gear, m.steer_rms_dt);
    }
    std::printf("Mean across all %zu courses: %.1f pts/s | circ=%.1f%% | cells=%.1f | jitr=%.2f | imp=%d\n\n",
                n_levels, sum_pps / static_cast<double>(n_levels),
                (sum_circ / static_cast<double>(n_levels)) * 100.0,
                sum_cells / static_cast<double>(n_levels),
                sum_jitr / static_cast<double>(n_levels), sum_imp);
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
        } else if (a == "--eval-every") {
            const char* v = need("--eval-every");
            if (!v) return false;
            cfg.eval_every = std::max(1, std::atoi(v));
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
        } else if (a == "--target-kl") {
            const char* v = need("--target-kl");
            if (!v) return false;
            cfg.target_kl = std::atof(v);
        } else if (a == "--caps-steer") {
            const char* v = need("--caps-steer");
            if (!v) return false;
            cfg.caps_steer = std::atof(v);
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
        } else if (a == "--log-jsonl") {
            const char* v = need("--log-jsonl");
            if (!v) return false;
            cfg.log_jsonl = v;
        } else if (a == "--allow-shift") {
            cfg.allow_shift = true;
        } else if (a == "--no-shift") {
            cfg.allow_shift = false;
        } else if (a == "--no-symmetry") {
            cfg.symmetry_aug = false;
        } else if (a == "--no-curriculum") {
            cfg.curriculum = false;
        } else if (a == "--no-plr") {
            cfg.plr = false;
        } else if (a == "--sym-distill") {
            cfg.sym_distill = true;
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
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: drift_ai_train [--mode tokyo|all|hybrid|skidpad] [--updates N] [--envs N]\n"
                "  [--horizon N] [--epochs N] [--batch N] [--threads N] [--eval-every N]\n"
                "  [--lr F] [--lr-end F] [--gamma F] [--ent F] [--ent-end F] [--target-kl F]\n"
                "  [--caps-steer F] [--ep-seconds S] [--eval-seconds S] [--jitter-pos M]\n"
                "  [--jitter-yaw RAD] [--init-log-std F] [--critic-warmup N] [--allow-shift|--no-shift]\n"
                "  [--no-symmetry] [--no-curriculum] [--no-plr] [--es-polish] [--es-gens N]\n"
                "  [--es-pop N] [--seed N] [--init-bin PATH] [--init-pretrained]\n"
                "  [--out-bin PATH] [--out-cpp PATH] [--log-jsonl PATH]\n");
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
    const auto n_levels = static_cast<std::size_t>(Level::Count);

    std::ofstream jsonl_out;
    if (!cfg.log_jsonl.empty()) {
        jsonl_out.open(cfg.log_jsonl, std::ios::out | std::ios::trunc);
        if (!jsonl_out) {
            std::fprintf(stderr, "failed to open --log-jsonl %s\n", cfg.log_jsonl.c_str());
            return 1;
        }
        write_jsonl_meta(jsonl_out, cfg, n_threads);
    }

    const char* mode_str = "all";
    if (cfg.mode == TrainMode::Tokyo) mode_str = "tokyo";
    else if (cfg.mode == TrainMode::Hybrid) mode_str = "hybrid";
    else if (cfg.mode == TrainMode::Skidpad) mode_str = "skidpad";
    std::printf(
        "drift_ai_train (PPO+Symlog+AsymCritic+SymAug+CAPS+PLR): actor=%zu params (%.1f KB), "
        "critic=%zu params, updates=%d, envs=%zu, horizon=%zu (%zu steps/upd), threads=%d, "
        "mode=%s, sym=%s, curr=%s, plr=%s, shift=%s, seed=%llu\n",
        kAiParamCount, static_cast<double>(kAiParamCount * sizeof(float)) / 1024.0,
        kCritTotalParams, cfg.updates, n_envs, horizon, total_steps, n_threads, mode_str,
        cfg.symmetry_aug ? "2x" : "off", cfg.curriculum ? "50/20/25/5" : "standing",
        cfg.plr ? "on" : "off", cfg.allow_shift ? "LB/RB" : "auto",
        static_cast<unsigned long long>(cfg.seed));

    ActorModel actor{};
    CriticModel critic{};
    RunningMeanStd<kAiObsDim> actor_rms{};
    RunningMeanStd<kCritObsDim> critic_rms{};
    init_actor(actor, cfg.seed);
    if (!cfg.allow_shift) {
        const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
        const std::size_t b3_off = w3_off + kAiW3Size;
        for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) actor.w.data[w3_off + i] = 0.0f;
        actor.w.data[b3_off + 5] = -10.0f;
        actor.w.data[b3_off + 6] = -10.0f;
    }
    init_critic(critic, cfg.seed ^ 0x123456789abcdef0ULL);
    // Ego observations are already physics-scaled to [-1.5, 1.5]; keeping actor inputs stationary
    // avoids RMS coordinate drift on sparse ramp/pillar flags while LayerNorm normalizes the critic.
    bool use_obs_norm = false;
    if (cfg.init_pretrained || !cfg.init_bin.empty()) {
        if (cfg.init_pretrained) {
            actor.w = pretrained_drift_policy();
        } else if (!read_weights_bin(cfg.init_bin, actor.w)) {
            std::fprintf(stderr, "failed to read init weights: %s\n", cfg.init_bin.c_str());
            return 1;
        }
        // Loaded weights already have any prior RMS folded into (W1, b1), so keep obs norm identity
        // during fine-tuning / ES polish.
        use_obs_norm = false;
        const float ls = static_cast<float>(std::clamp(cfg.init_log_std, static_cast<double>(kLogStdMin),
                                                       static_cast<double>(kLogStdMax)));
        actor.log_std = {ls, ls, ls - 0.1f};
        const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
        const std::size_t b3_off = w3_off + kAiW3Size;
        if (!cfg.allow_shift) {
            for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) actor.w.data[w3_off + i] = 0.0f;
            actor.w.data[b3_off + 5] = -10.0f;
            actor.w.data[b3_off + 6] = -10.0f;
        }
        if (cfg.critic_warmup == 0) cfg.critic_warmup = 20;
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
                          "Trained headlessly via drift_ai_train (30 Hz legal gamepad, Tokyo B2F 60s: %.0f pts, %.1f pts/s, %d floors, %d impacts).",
                          tm.total_score, tm.points_per_second, tm.floors_visited, tm.impacts);
            if (!write_weights_cpp(cfg.out_cpp, w, note)) {
                std::fprintf(stderr, "failed to write %s\n", cfg.out_cpp.c_str());
                return false;
            }
            std::printf("Saved C++ weights to %s\n", cfg.out_cpp.c_str());
        }
        if (!cfg.out_bin.empty()) std::printf("Saved binary weights to %s\n", cfg.out_bin.c_str());
        return true;
    };

    auto eval_all_courses_and_log = [&](const PolicyWeights& w, int step_idx, int total_idx,
                                        double wall_s, const char* phase_name,
                                        std::array<AiEvalMetrics, 7>& out_metrics) {
        for (std::size_t lv = 0; lv < n_levels; ++lv) {
            Garage g = eval_garages[lv];
            if (cfg.mode == TrainMode::Skidpad && lv == 0) {
                g.walls.clear();
                g.obstacles.clear();
                g.tower.reset();
                g.connected_tower = false;
                g.surface_variation = false;
                g.spawn_pos = {0.0, 0.0};
                g.spawn_yaw = 0.0;
            }
            out_metrics[lv] = evaluate_policy_headless(w, g, cfg.eval_seconds);
        }
        if (jsonl_out.is_open()) {
            jsonl_out << "{\"type\":\"eval\",\"phase\":\"" << phase_name
                      << "\",\"step\":" << step_idx << ",\"total\":" << total_idx
                      << ",\"wall_s\":" << wall_s << ",\"eval_s\":" << cfg.eval_seconds
                      << ",\"courses\":[";
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                const auto& m = out_metrics[lv];
                const Level l = static_cast<Level>(lv);
                if (lv > 0) jsonl_out << ",";
                char cbuf[320];
                std::snprintf(
                    cbuf, sizeof(cbuf),
                    "{\"idx\":%zu,\"code\":\"%s\",\"name\":\"%s\",\"score\":%.0f,\"pts_s\":%.1f,"
                    "\"mult\":%.1f,\"drift\":%.1f,\"clip\":%.1f,\"circ\":%.1f,\"kmh\":%.1f,"
                    "\"beta\":%.1f,\"cells\":%d,\"flrs\":%d,\"fchg\":%d,\"links\":%d,"
                    "\"imp\":%d,\"gear\":%d,\"jitr\":%.3f}",
                    lv, floor_code(l), level_name(l), m.total_score, m.points_per_second,
                    m.max_multiplier, m.drift_fraction * 100.0, m.clip_fraction * 100.0,
                    m.circle_fraction * 100.0, m.mean_speed_ms * 3.6, m.mean_beta_deg,
                    m.unique_cells, m.floors_visited, m.floor_changes, m.links, m.impacts,
                    m.max_gear, m.steer_rms_dt);
                jsonl_out << cbuf;
            }
            jsonl_out << "],\"demo_trace\":";
            append_demo_trace_json(jsonl_out, w, eval_garages[0], 45.0);
            jsonl_out << "}\n";
            jsonl_out.flush();
        }
    };

    if (cfg.sym_distill) {
        // Symmetry Self-Distillation: turn a high-scoring unidirectional (CCW climbing) teacher
        // into a single pure ambidextrous MLP by rolling out teacher(obs) on ascending runs and
        // M(teacher(M(obs))) on descending runs (e.g. Roof Deck RF -> 4F -> 3F -> 2F -> 1F), then
        // distilling both (obs, y) and (M(obs), M(y)) into one zero-hack 80->128->64->7 network.
        const PolicyWeights teacher = actor.w;
        auto eval_mirrored_teacher = [&](const Garage& g, double dur_s) {
            Simulation sim(VehicleParams{}, g);
            ControllerAdapter adp{};
            ControllerInput pad{};
            ControlInput held{};
            int scd = 0;
            int sub = 0;
            std::array<float, kAiObsDim> o{};
            std::array<float, kAiActDim> y{};
            const int ticks = static_cast<int>(std::llround(dur_s * Simulation::kHz));
            std::uint32_t fmask = 1u << static_cast<unsigned>(sim.state().floor_index);
            int imp = 0;
            for (int t = 0; t < ticks; ++t) {
                if (sub == 0) {
                    extract_observation(sim, pad, o);
                    mirror_observation(o);
                    evaluate_policy(teacher, o, y);
                    y[0] = -y[0];
                    pad = decode_controller_action(y, scd);
                    held = adp.to_control_input(pad);
                    ControlInput first = held;
                    held.shift = 0;
                    sub = (kAiControlSubsteps > 1) ? 1 : 0;
                    const double pc = sim.score().combo;
                    const double pt = sim.score().total;
                    sim.step(first);
                    if (pc > 0.0 && sim.score().combo == 0.0 && sim.score().total <= pt + 1e-9) ++imp;
                } else {
                    if (++sub >= kAiControlSubsteps) sub = 0;
                    const double pc = sim.score().combo;
                    const double pt = sim.score().total;
                    sim.step(held);
                    if (pc > 0.0 && sim.score().combo == 0.0 && sim.score().total <= pt + 1e-9) ++imp;
                }
                fmask |= 1u << static_cast<unsigned>(std::clamp(sim.state().floor_index, 0, 15));
            }
            int flrs = 0;
            for (unsigned b = 0; b < 16; ++b) flrs += static_cast<int>((fmask >> b) & 1u);
            std::printf("  Mirrored teacher on %-14s (%.0fs): score=%6.0f  mult=%.1fx  flrs=%d  imp=%d\n",
                        level_name(g.level), dur_s, sim.score().total + sim.score().combo,
                        sim.score().multiplier, flrs, imp);
        };
        std::printf("drift_ai_train (Symmetry Self-Distillation):\n");
        eval_mirrored_teacher(eval_garages[static_cast<std::size_t>(Level::OpenDeck)], 60.0);
        eval_mirrored_teacher(eval_garages[static_cast<std::size_t>(Level::Slalom)], 60.0);

        // Collect 60s trajectories across all 7 courses (original ascending + mirrored descending +
        // jittered starts) so the student sees complete coverage of both CCW & CW helices.
        struct DistillPair {
            std::array<float, kAiObsDim> obs{};
            std::array<float, kAiActDim> y{};
        };
        std::vector<DistillPair> dataset;
        dataset.reserve(60000);
        FastRng drng(cfg.seed ^ 0x51a77eULL);

        auto collect_rollout = [&](Garage g, bool mirrored) {
            Simulation sim(VehicleParams{}, g);
            ControllerAdapter adp{};
            ControllerInput pad{};
            ControlInput held{};
            int scd = 0;
            int sub = 0;
            std::array<float, kAiObsDim> o{};
            std::array<float, kAiObsDim> mo{};
            std::array<float, kAiActDim> y{};
            const int ticks = static_cast<int>(std::llround(60.0 * Simulation::kHz));
            for (int t = 0; t < ticks; ++t) {
                if (sub == 0) {
                    extract_observation(sim, pad, o);
                    if (mirrored) {
                        mo = o;
                        mirror_observation(mo);
                        evaluate_policy(teacher, mo, y);
                        y[0] = -y[0];
                    } else {
                        evaluate_policy(teacher, o, y);
                    }
                    dataset.push_back({o, y});
                    // Also include exact left-right reflection pair for every collected state!
                    DistillPair mp{};
                    mp.obs = o;
                    mirror_observation(mp.obs);
                    mp.y = y;
                    mp.y[0] = -mp.y[0];
                    dataset.push_back(mp);

                    pad = decode_controller_action(y, scd);
                    held = adp.to_control_input(pad);
                    ControlInput first = held;
                    held.shift = 0;
                    sub = (kAiControlSubsteps > 1) ? 1 : 0;
                    sim.step(first);
                } else {
                    if (++sub >= kAiControlSubsteps) sub = 0;
                    sim.step(held);
                }
            }
        };

        for (std::size_t lv = 0; lv < n_levels; ++lv) {
            const bool is_rf = (lv == static_cast<std::size_t>(Level::OpenDeck));
            collect_rollout(eval_garages[lv], is_rf);
            // Extra jittered rollouts on RF and upper floors for rock-solid robustness.
            const int extra = is_rf ? 4 : 1;
            for (int k = 0; k < extra; ++k) {
                Garage g = eval_garages[lv];
                const VehicleParams vp{};
                for (int att = 0; att < 8; ++att) {
                    const Vec2 p = g.spawn_pos + Vec2{(drng.uniform01() * 2.0 - 1.0) * 2.5,
                                                      (drng.uniform01() * 2.0 - 1.0) * 2.5};
                    const double yaw = wrap_angle(g.spawn_yaw + (drng.uniform01() * 2.0 - 1.0) * 0.30);
                    const OBB box{{p.x + std::cos(yaw) * vp.box_center_x,
                                   p.y + std::sin(yaw) * vp.box_center_x},
                                  {vp.half_length + 0.5, vp.half_width + 0.5},
                                  yaw};
                    if (is_clear(g, box)) {
                        g.spawn_pos = p;
                        g.spawn_yaw = yaw;
                        break;
                    }
                }
                collect_rollout(g, is_rf);
            }
        }
        std::printf("  Collected %zu ambidextrous state-action pairs; distilling single MLP...\n",
                    dataset.size());

        // Train student MLP from clean orthogonal init (or teacher) to match both helices cleanly.
        ActorModel student{};
        init_actor(student, cfg.seed ^ 0xabcdefULL);
        Adam sadam(kActorTotalParams);
        std::vector<std::size_t> dperm(dataset.size());
        std::iota(dperm.begin(), dperm.end(), 0);
        std::vector<std::vector<float>> tgrad(static_cast<std::size_t>(n_threads),
                                              std::vector<float>(kActorTotalParams, 0.0f));
        std::vector<float> grad(kActorTotalParams, 0.0f);
        std::array<float, kActorTotalParams> flat{};
        const int d_epochs = std::max(20, cfg.updates);
        constexpr std::size_t kMB = 512;

        for (int ep = 0; ep < d_epochs; ++ep) {
            for (std::size_t i = dperm.size() - 1; i > 0; --i) {
                std::swap(dperm[i], dperm[static_cast<std::size_t>(drng.next_u64() % (i + 1))]);
            }
            const double frac = static_cast<double>(ep) / static_cast<double>(std::max(1, d_epochs - 1));
            const double lr = 2.0e-3 * (0.5 * (1.0 + std::cos(kPi * frac))) + 1.0e-4;
            double ep_loss = 0.0;
            for (std::size_t st_i = 0; st_i < dperm.size(); st_i += kMB) {
                const std::size_t ed_i = std::min(st_i + kMB, dperm.size());
                const std::size_t bsz = ed_i - st_i;
                const float inv_b = 1.0f / static_cast<float>(bsz);
                std::vector<double> tloss(static_cast<std::size_t>(n_threads), 0.0);
                std::vector<std::thread> pool;
                pool.reserve(static_cast<std::size_t>(n_threads));
                for (int tid = 0; tid < n_threads; ++tid) {
                    pool.emplace_back([&, tid]() {
                        auto& g = tgrad[static_cast<std::size_t>(tid)];
                        std::fill(g.begin(), g.end(), 0.0f);
                        ActorCache ac{};
                        std::array<float, kAiActDim> dy{};
                        std::array<float, 3> dls{};
                        const std::size_t ch = (bsz + static_cast<std::size_t>(n_threads) - 1) /
                                               static_cast<std::size_t>(n_threads);
                        const std::size_t i0 = st_i + static_cast<std::size_t>(tid) * ch;
                        const std::size_t i1 = std::min(ed_i, i0 + ch);
                        double ll = 0.0;
                        for (std::size_t k = i0; k < i1; ++k) {
                            const auto& pr = dataset[dperm[k]];
                            actor_forward(student, pr.obs.data(), ac);
                            dy.fill(0.0f);
                            for (std::size_t j = 0; j < 5; ++j) {
                                const float w_j = (j == 0) ? 2.0f : 1.0f;
                                const float err = ac.y[j] - pr.y[j];
                                ll += static_cast<double>(w_j * err * err);
                                dy[j] = w_j * err * inv_b;
                            }
                            actor_backward_add(student, pr.obs.data(), ac, dy, dls, g.data());
                        }
                        tloss[static_cast<std::size_t>(tid)] = ll;
                    });
                }
                for (auto& th : pool) th.join();
                std::fill(grad.begin(), grad.end(), 0.0f);
                for (int tid = 0; tid < n_threads; ++tid) {
                    ep_loss += tloss[static_cast<std::size_t>(tid)];
                    for (std::size_t j = 0; j < kActorTotalParams; ++j) {
                        grad[j] += tgrad[static_cast<std::size_t>(tid)][j];
                    }
                }
                std::copy(student.w.data.begin(), student.w.data.end(), flat.begin());
                sadam.update(flat.data(), grad.data(), kActorTotalParams, lr, 2.0, /*ascent=*/false, 1e-5);
                std::copy(flat.begin(), flat.begin() + static_cast<std::ptrdiff_t>(kAiParamCount),
                          student.w.data.begin());
            }
            if ((ep + 1) % 10 == 0 || ep + 1 == d_epochs) {
                std::printf("  distill ep %3d/%d  mse=%.5f\n", ep + 1, d_epochs,
                            ep_loss / static_cast<double>(dataset.size()));
            }
        }
        // Zero shift outputs if --no-shift.
        if (!cfg.allow_shift) {
            const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
            const std::size_t b3_off = w3_off + kAiW3Size;
            for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) student.w.data[w3_off + i] = 0.0f;
            student.w.data[b3_off + 5] = -10.0f;
            student.w.data[b3_off + 6] = -10.0f;
        }
        print_full_report(student.w, 30.0);
        print_full_report(student.w, 60.0);
        return save_outputs(student.w) ? 0 : 1;
    }

    if (cfg.es_polish) {
        // Stage 2: deterministic antithetic ES polish directly on the 7-course + perturbed suite.
        const int pop = std::max(4, cfg.es_pop - (cfg.es_pop % 2));
        const int pairs = pop / 2;
        std::vector<std::pair<Garage, double>> suite;
        suite.push_back({eval_garages[0], 1.5});
        for (std::size_t lv = 1; lv < eval_garages.size(); ++lv) {
            const double wt = (lv == static_cast<std::size_t>(Level::OpenDeck) ||
                               lv == static_cast<std::size_t>(Level::Slalom))
                                  ? 1.5
                                  : 1.0;
            suite.push_back({eval_garages[lv], wt});
        }
        {
            Garage g = eval_garages[0];
            g.spawn_pos += Vec2{2.0, -1.0};
            g.spawn_yaw = wrap_angle(g.spawn_yaw + 0.20);
            suite.push_back({g, 0.75});
        }
        {
            Garage g = eval_garages[static_cast<std::size_t>(Level::OpenDeck)];
            g.spawn_pos += Vec2{-2.0, 1.5};
            g.spawn_yaw = wrap_angle(g.spawn_yaw - 0.20);
            suite.push_back({g, 0.75});
        }
        double total_w = 0.0;
        for (const auto& [g, wt] : suite) total_w += wt;
        auto eval_suite = [&](const PolicyWeights& w, double dur_s) -> double {
            double sum = 0.0;
            double worst_course = 1e18;
            for (std::size_t si = 0; si < suite.size(); ++si) {
                const auto& [g, wt] = suite[si];
                const AiEvalMetrics m = evaluate_policy_headless(w, g, dur_s);
                const double sc =
                    m.points_per_second +
                    35.0 * static_cast<double>(std::max(0, m.floors_visited - 1)) -
                    110.0 * static_cast<double>(m.impacts) - 220.0 * m.circle_fraction -
                    25.0 * m.steer_rms_dt;
                sum += wt * sc;
                if (si < n_levels) worst_course = std::min(worst_course, sc);
            }
            return 0.80 * (sum / total_w) + 0.20 * worst_course;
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
            const double dur_s = (gen < cfg.es_gens / 2) ? std::min(40.0, cfg.eval_seconds) : cfg.eval_seconds;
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

            if ((gen + 1) % 5 == 0 || gen + 1 == cfg.es_gens) {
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
                    if (!cfg.out_bin.empty()) write_weights_bin(cfg.out_bin, best);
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
                mean.data[j] += static_cast<float>(lr * (m_ad[j] / bc1) / (std::sqrt(v_ad[j] / bc2) + 1e-5));
            }

            if ((gen + 1) % 5 == 0 || gen + 1 == cfg.es_gens) {
                const double mf = eval_suite(mean, cfg.eval_seconds);
                if (mf > best_fit) {
                    best_fit = mf;
                    best = mean;
                    if (!cfg.out_bin.empty()) write_weights_bin(cfg.out_bin, best);
                }
                const double wall =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_es).count();
                std::array<AiEvalMetrics, 7> em{};
                eval_all_courses_and_log(best, gen + 1, cfg.es_gens, wall, "es_polish", em);
                double mean_pps = 0.0;
                int tot_imp = 0;
                for (const auto& m : em) {
                    mean_pps += m.points_per_second;
                    tot_imp += m.impacts;
                }
                mean_pps /= static_cast<double>(n_levels);
                std::printf(
                    "es gen %3d/%d [%5.1fs] sig=%.4f | fit=%6.1f | all7=%.1f/s imp=%d | "
                    "B2F=%.0f (fl%d) RF=%.0f (fl%d)\n",
                    gen + 1, cfg.es_gens, wall, sigma, best_fit, mean_pps, tot_imp,
                    em[0].total_score, em[0].floors_visited, em[1].total_score, em[1].floors_visited);
                std::fflush(stdout);
            }
        }
        print_full_report(best, 30.0);
        print_full_report(best, 60.0);
        if (jsonl_out.is_open()) {
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_es).count();
            std::array<AiEvalMetrics, 7> final_em{};
            eval_all_courses_and_log(best, cfg.es_gens, cfg.es_gens, wall, "final", final_em);
        }
        return save_outputs(best) ? 0 : 1;
    }

    // Build parallel environments & PLR level scores.
    std::vector<DriftEnv> envs(n_envs);
    std::array<double, 7> plr_td_ema{};
    plr_td_ema.fill(1.0);
    std::array<double, 7> plr_staleness{};
    plr_staleness.fill(1.0);
    std::array<double, 7> plr_probs{};
    plr_probs.fill(1.0 / 7.0);
    bool last_eval_valid = false;
    double last_eval_mean_pps = 0.0;
    std::array<double, 7> last_eval_pps{};
    std::array<int, 7> last_eval_imp{};

    auto pick_level = [&](FastRng& r, std::size_t e_idx) noexcept -> Level {
        if (cfg.mode == TrainMode::Tokyo || cfg.mode == TrainMode::Skidpad) return Level::TokyoB2;
        if (!cfg.plr) return static_cast<Level>(e_idx % n_levels);
        const double u = r.uniform01();
        double acc = 0.0;
        for (std::size_t lv = 0; lv < n_levels; ++lv) {
            acc += plr_probs[lv];
            if (u <= acc) return static_cast<Level>(lv);
        }
        return Level::OpenDeck;
    };

    for (std::size_t e = 0; e < n_envs; ++e) {
        const Level lv = (cfg.mode == TrainMode::Tokyo || cfg.mode == TrainMode::Skidpad)
                             ? Level::TokyoB2
                             : static_cast<Level>(e % n_levels);
        envs[e].init(lv, true, cfg.curriculum, cfg.jitter_pos, cfg.jitter_yaw, cfg.ep_seconds,
                     cfg.gamma, cfg.mode == TrainMode::Skidpad, cfg.seed + 1009ULL * (e + 1));
    }

    // Rollout buffers [env * horizon + t].
    std::vector<float> buf_raw_obs(total_steps * kAiObsDim, 0.0f);
    std::vector<float> buf_raw_crit(total_steps * kCritObsDim, 0.0f);
    std::vector<float> buf_obs(total_steps * kAiObsDim, 0.0f);
    std::vector<float> buf_crit(total_steps * kCritObsDim, 0.0f);
    std::vector<SampledAction> buf_act(total_steps);
    std::vector<float> buf_mir_lp(total_steps, 0.0f);
    std::vector<float> buf_rew(total_steps, 0.0f);
    std::vector<float> buf_val(total_steps, 0.0f);
    std::vector<float> buf_trunc_v(total_steps, 0.0f);
    std::vector<std::uint8_t> buf_term(total_steps, 0);
    std::vector<std::uint8_t> buf_trunc(total_steps, 0);
    std::vector<std::uint8_t> buf_lvl(total_steps, 0);
    std::vector<float> buf_adv(total_steps, 0.0f);
    std::vector<float> buf_ret(total_steps, 0.0f);
    std::vector<float> end_bootstrap(n_envs, 0.0f);

    Adam actor_adam(kActorTotalParams);
    // Exclude all biases and log_std from weight decay (fixes D6!).
    {
        std::size_t off = kAiW1Size;
        for (std::size_t i = 0; i < kAiB1Size; ++i) actor_adam.decay_mask[off + i] = 0u;
        off += kAiB1Size + kAiW2Size;
        for (std::size_t i = 0; i < kAiB2Size; ++i) actor_adam.decay_mask[off + i] = 0u;
        off += kAiB2Size + kAiW3Size;
        for (std::size_t i = 0; i < kAiB3Size + 3u; ++i) actor_adam.decay_mask[off + i] = 0u;
    }
    Adam critic_adam(kCritTotalParams);
    {
        std::size_t off = kCritW1;
        for (std::size_t i = 0; i < kCritB1 + kCritG1 + kCritN1; ++i) critic_adam.decay_mask[off + i] = 0u;
        off += kCritB1 + kCritG1 + kCritN1 + kCritW2;
        for (std::size_t i = 0; i < kCritB2 + kCritG2 + kCritN2; ++i) critic_adam.decay_mask[off + i] = 0u;
        off += kCritB2 + kCritG2 + kCritN2 + kCritW3;
        critic_adam.decay_mask[off] = 0u;
    }

    std::vector<std::vector<float>> t_actor_grad(static_cast<std::size_t>(n_threads),
                                                 std::vector<float>(kActorTotalParams, 0.0f));
    std::vector<std::vector<float>> t_critic_grad(static_cast<std::size_t>(n_threads),
                                                  std::vector<float>(kCritTotalParams, 0.0f));
    std::vector<float> actor_grad(kActorTotalParams, 0.0f);
    std::vector<float> critic_grad(kCritTotalParams, 0.0f);
    std::vector<std::size_t> perm(total_steps);
    std::iota(perm.begin(), perm.end(), 0);

    PolicyWeights best_weights = use_obs_norm ? export_folded_policy(actor, actor_rms) : actor.w;
    double best_eval_metric = -1e18;
    FastRng shuffle_rng(cfg.seed ^ 0xfeedfacecafebeefULL);
    const auto t0 = std::chrono::steady_clock::now();

    auto pack_actor = [&](std::array<float, kActorTotalParams>& flat) {
        std::copy(actor.w.data.begin(), actor.w.data.end(), flat.begin());
        for (std::size_t i = 0; i < 3; ++i) flat[kAiParamCount + i] = actor.log_std[i];
    };
    auto unpack_actor = [&](const std::array<float, kActorTotalParams>& flat) {
        std::copy(flat.begin(), flat.begin() + static_cast<std::ptrdiff_t>(kAiParamCount),
                  actor.w.data.begin());
        for (std::size_t i = 0; i < 3; ++i) {
            actor.log_std[i] = std::clamp(flat[kAiParamCount + i], kLogStdMin, kLogStdMax);
        }
    };
    std::array<float, kActorTotalParams> flat_actor{};
    double adaptive_lr = cfg.lr_start;

    for (int upd = 0; upd < cfg.updates; ++upd) {
        const double frac =
            (cfg.updates > 1) ? static_cast<double>(upd) / static_cast<double>(cfg.updates - 1) : 1.0;
        const double lr_cap = cfg.lr_start + (cfg.lr_end - cfg.lr_start) * frac;
        const double lr = std::min(adaptive_lr, lr_cap);
        const double ent_coef = cfg.ent_start + (cfg.ent_end - cfg.ent_start) * frac;

        // 1. Collect parallel rollouts across threads.
        std::atomic<std::size_t> next_env{0};
        std::atomic<int> crash_count{0};
        std::atomic<int> ramp_enter_count{0};
        std::atomic<int> floor_change_count{0};
        std::atomic<double> steer_sq_accum{0.0};
        {
            std::vector<std::thread> pool;
            pool.reserve(static_cast<std::size_t>(n_threads));
            for (int th = 0; th < n_threads; ++th) {
                pool.emplace_back([&]() {
                    ActorCache ac{};
                    ActorCache ac_m{};
                    CriticCache cc{};
                    std::array<float, kAiObsDim> raw_a{};
                    std::array<float, kAiObsDim> mir_a{};
                    std::array<float, kCritObsDim> raw_c{};
                    std::array<float, kCritObsDim> norm_c{};
                    int local_crashes = 0;
                    int local_ramps = 0;
                    int local_flchg = 0;
                    double local_steer_sq = 0.0;
                    while (true) {
                        const std::size_t e = next_env.fetch_add(1, std::memory_order_relaxed);
                        if (e >= n_envs) break;
                        DriftEnv& env = envs[e];
                        double prev_st = 0.0;
                        for (std::size_t t = 0; t < horizon; ++t) {
                            const std::size_t idx = e * horizon + t;
                            extract_observation(env.sim, env.last_pad, raw_a);
                            extract_privileged_critic_obs(env.sim, raw_a, raw_c);
                            std::copy(raw_a.begin(), raw_a.end(),
                                      buf_raw_obs.data() + idx * kAiObsDim);
                            std::copy(raw_c.begin(), raw_c.end(),
                                      buf_raw_crit.data() + idx * kCritObsDim);

                            float* obs_dst = buf_obs.data() + idx * kAiObsDim;
                            float* crit_dst = buf_crit.data() + idx * kCritObsDim;
                            if (use_obs_norm) {
                                actor_rms.normalize(raw_a.data(), obs_dst);
                                critic_rms.normalize(raw_c.data(), crit_dst);
                            } else {
                                std::copy(raw_a.begin(), raw_a.end(), obs_dst);
                                std::copy(raw_c.begin(), raw_c.end(), crit_dst);
                            }

                            actor_forward(actor, obs_dst, ac);
                            const float v_sym = critic_forward_symlog(critic, crit_dst, cc);
                            const float v_val = symexp_f(v_sym);
                            const SampledAction act =
                                sample_action(actor, ac.y, env.rng, cfg.allow_shift);
                            if (cfg.symmetry_aug) {
                                std::copy(obs_dst, obs_dst + kAiObsDim, mir_a.begin());
                                mirror_observation(mir_a);
                                actor_forward(actor, mir_a.data(), ac_m);
                                SampledAction ma = act;
                                ma.z[0] = -ma.z[0];
                                buf_mir_lp[idx] =
                                    eval_action_logprob_only(actor, ac_m.y, ma, cfg.allow_shift);
                            }

                            const double cur_st = std::tanh(static_cast<double>(act.z[0]));
                            if (t > 0) {
                                const double ds = cur_st - prev_st;
                                local_steer_sq += ds * ds;
                            }
                            prev_st = cur_st;

                            const auto sr = env.step(act);
                            buf_act[idx] = act;
                            buf_rew[idx] = sr.reward;
                            buf_val[idx] = v_val;
                            buf_term[idx] = sr.terminated ? 1u : 0u;
                            buf_trunc[idx] = sr.truncated ? 1u : 0u;
                            buf_lvl[idx] = static_cast<std::uint8_t>(env.start_level_idx);
                            buf_trunc_v[idx] = 0.0f;

                            if (sr.ramp_entered) ++local_ramps;
                            if (sr.floor_changed) ++local_flchg;

                            if (sr.truncated) {
                                extract_observation(env.sim, env.last_pad, raw_a);
                                extract_privileged_critic_obs(env.sim, raw_a, raw_c);
                                if (use_obs_norm) critic_rms.normalize(raw_c.data(), norm_c.data());
                                else norm_c = raw_c;
                                buf_trunc_v[idx] = symexp_f(critic_forward_symlog(critic, norm_c.data(), cc));
                                env.reset_with_level(pick_level(env.rng, e));
                                prev_st = 0.0;
                            } else if (sr.terminated) {
                                if (sr.crashed) ++local_crashes;
                                env.reset_with_level(pick_level(env.rng, e));
                                prev_st = 0.0;
                            }
                        }
                        extract_observation(env.sim, env.last_pad, raw_a);
                        extract_privileged_critic_obs(env.sim, raw_a, raw_c);
                        if (use_obs_norm) critic_rms.normalize(raw_c.data(), norm_c.data());
                        else norm_c = raw_c;
                        end_bootstrap[e] = symexp_f(critic_forward_symlog(critic, norm_c.data(), cc));
                    }
                    crash_count.fetch_add(local_crashes, std::memory_order_relaxed);
                    ramp_enter_count.fetch_add(local_ramps, std::memory_order_relaxed);
                    floor_change_count.fetch_add(local_flchg, std::memory_order_relaxed);
                    // Atomic add double via CAS loop.
                    double old = steer_sq_accum.load(std::memory_order_relaxed);
                    while (!steer_sq_accum.compare_exchange_weak(old, old + local_steer_sq,
                                                                 std::memory_order_relaxed)) {
                    }
                });
            }
            for (auto& th : pool) th.join();
        }

        // Update Welford RunningMeanStd after collecting rollouts (freeze during last 20% for rock-solid convergence).
        if (use_obs_norm && upd < (cfg.updates * 4) / 5) {
            actor_rms.update_batch(buf_raw_obs.data(), total_steps);
            critic_rms.update_batch(buf_raw_crit.data(), total_steps);
        }

        // 2. Compute GAE-lambda advantages, returns, Explained Variance, and PLR level TD-errors.
        const double g = cfg.gamma;
        const double lam = cfg.gae_lambda;
        std::array<double, 7> lv_td_sum{};
        std::array<int, 7> lv_td_cnt{};
        double ret_sum = 0.0;
        double ret_sq = 0.0;
        double resid_sum = 0.0;
        double resid_sq = 0.0;
        std::vector<float> ret_sorted(total_steps);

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
                const double ret_i = gae + static_cast<double>(buf_val[idx]);
                buf_adv[idx] = static_cast<float>(gae);
                buf_ret[idx] = static_cast<float>(ret_i);
                ret_sorted[idx] = static_cast<float>(ret_i);

                ret_sum += ret_i;
                ret_sq += ret_i * ret_i;
                const double res = ret_i - static_cast<double>(buf_val[idx]);
                resid_sum += res;
                resid_sq += res * res;

                const std::size_t lv = std::min<std::size_t>(buf_lvl[idx], 6u);
                lv_td_sum[lv] += std::abs(gae);
                lv_td_cnt[lv] += 1;
            }
        }
        const double ret_mean = ret_sum / static_cast<double>(total_steps);
        const double ret_var = std::max(0.0, ret_sq / static_cast<double>(total_steps) - ret_mean * ret_mean);
        const double res_mean = resid_sum / static_cast<double>(total_steps);
        const double res_var = std::max(0.0, resid_sq / static_cast<double>(total_steps) - res_mean * res_mean);
        const double explained_var = (ret_var > 1e-8) ? (1.0 - res_var / ret_var) : 0.0;
        const std::size_t p99_idx = (total_steps * 99u) / 100u;
        std::nth_element(ret_sorted.begin(), ret_sorted.begin() + static_cast<std::ptrdiff_t>(p99_idx),
                         ret_sorted.end());
        const double ret_p99 = static_cast<double>(ret_sorted[p99_idx]);

        // Prioritized Level Replay (Jiang et al., ICML 2021): score each floor by EMA |GAE| + staleness.
        if (cfg.plr && (cfg.mode == TrainMode::All || cfg.mode == TrainMode::Hybrid)) {
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                if (lv_td_cnt[lv] > 0) {
                    const double mean_td = lv_td_sum[lv] / static_cast<double>(lv_td_cnt[lv]);
                    plr_td_ema[lv] = 0.85 * plr_td_ema[lv] + 0.15 * std::max(mean_td, 0.05);
                    plr_staleness[lv] = 1.0;
                } else {
                    plr_staleness[lv] += 1.0;
                }
            }
            double score_sum = 0.0;
            double stale_sum = 0.0;
            std::array<double, 7> score_p{};
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                // Temperature beta = 0.5 (smooth prioritization without starving easy floors).
                score_p[lv] = std::pow(std::max(plr_td_ema[lv], 0.05), 1.5);
                score_sum += score_p[lv];
                stale_sum += plr_staleness[lv];
            }
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                const double p_td = (score_sum > 1e-9) ? (score_p[lv] / score_sum) : (1.0 / 7.0);
                const double p_st = (stale_sum > 1e-9) ? (plr_staleness[lv] / stale_sum) : (1.0 / 7.0);
                // Blend TD-error, staleness, and a 45% uniform/eval-deficit floor so lower-scoring
                // stories (e.g. Roof Deck downhill) are never starved by high-return climbing floors.
                plr_probs[lv] = 0.45 * (1.0 / 7.0) + 0.40 * p_td + 0.15 * p_st;
            }
            if (best_eval_metric > -1e17 && last_eval_valid) {
                double def_sum = 0.0;
                std::array<double, 7> def_w{};
                const double ref = std::max(last_eval_mean_pps, 20.0);
                for (std::size_t lv = 0; lv < n_levels; ++lv) {
                    const double gap = std::max(0.0, ref - last_eval_pps[lv]) / ref;
                    def_w[lv] = 1.0 + 2.5 * gap + 0.4 * static_cast<double>(last_eval_imp[lv]);
                    def_sum += def_w[lv];
                }
                for (std::size_t lv = 0; lv < n_levels; ++lv) {
                    plr_probs[lv] = 0.55 * plr_probs[lv] + 0.45 * (def_w[lv] / def_sum);
                }
            }
        }

        // 3. PPO minibatch SGD epochs with per-minibatch advantage norm, 2x symmetry aug,
        //    CAPS temporal smoothness, symlog critic Huber loss, and Schulman k3 target-KL early stop.
        const std::size_t mb = static_cast<std::size_t>(std::max(32, cfg.batch_size));
        const float clip_lo = static_cast<float>(1.0 - cfg.clip_eps);
        const float clip_hi = static_cast<float>(1.0 + cfg.clip_eps);
        const float ent_f = static_cast<float>(ent_coef);
        const float vf_f = static_cast<float>(cfg.vf_coef);
        const float caps_st = static_cast<float>(cfg.caps_steer);
        const float caps_pd = static_cast<float>(cfg.caps_pedal);

        double mean_ent = 0.0;
        double mean_kl = 0.0;
        double mean_clip = 0.0;
        double mean_vloss = 0.0;
        double mean_ag_norm = 0.0;
        double mean_cg_norm = 0.0;
        int grad_updates = 0;
        int grad_clips = 0;
        std::size_t stat_n = 0;
        bool kl_early_stopped = false;

        for (int ep = 0; ep < cfg.epochs && !kl_early_stopped; ++ep) {
            for (std::size_t i = total_steps - 1; i > 0; --i) {
                const std::size_t j = static_cast<std::size_t>(shuffle_rng.next_u64() % (i + 1));
                std::swap(perm[i], perm[j]);
            }

            double ep_kl_sum = 0.0;
            std::size_t ep_n = 0;

            for (std::size_t start = 0; start < total_steps; start += mb) {
                const std::size_t end = std::min(start + mb, total_steps);
                const std::size_t bsz = end - start;
                const std::size_t eff_bsz = cfg.symmetry_aug ? (bsz * 2u) : bsz;
                const float inv_bsz = 1.0f / static_cast<float>(eff_bsz);

                // Per-minibatch advantage normalization (CleanRL Detail #7).
                double mb_adv_sum = 0.0;
                double mb_adv_sq = 0.0;
                for (std::size_t k = start; k < end; ++k) {
                    const double a = static_cast<double>(buf_adv[perm[k]]);
                    mb_adv_sum += a;
                    mb_adv_sq += a * a;
                }
                const double mb_adv_mean = mb_adv_sum / static_cast<double>(bsz);
                const double mb_adv_var =
                    std::max(0.0, mb_adv_sq / static_cast<double>(bsz) - mb_adv_mean * mb_adv_mean);
                const float inv_mb_std = static_cast<float>(1.0 / (std::sqrt(mb_adv_var) + 1e-8));
                const float mb_mean_f = static_cast<float>(mb_adv_mean);

                const int use_threads = std::min<int>(n_threads, static_cast<int>(bsz / 32 + 1));
                std::vector<double> t_ent(static_cast<std::size_t>(use_threads), 0.0);
                std::vector<double> t_kl(static_cast<std::size_t>(use_threads), 0.0);
                std::vector<double> t_clip(static_cast<std::size_t>(use_threads), 0.0);
                std::vector<double> t_vloss(static_cast<std::size_t>(use_threads), 0.0);

                auto mb_worker = [&](int tid) {
                    auto& ag = t_actor_grad[static_cast<std::size_t>(tid)];
                    auto& cg = t_critic_grad[static_cast<std::size_t>(tid)];
                    std::fill(ag.begin(), ag.end(), 0.0f);
                    std::fill(cg.begin(), cg.end(), 0.0f);

                    ActorCache ac{};
                    ActorCache ac_mir{};
                    ActorCache ac_next{};
                    CriticCache cc{};
                    std::array<float, kAiObsDim> mir_obs{};
                    std::array<float, kAiObsDim> mir_next{};
                    std::array<float, kCritObsDim> mir_crit{};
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
                    double clip_acc = 0.0;
                    double vloss_acc = 0.0;

                    auto accum_sample = [&](const float* obs, const float* next_obs,
                                            const float* c_obs, const SampledAction& act, float adv,
                                            float ret_symlog, const ActorCache& ac_cur,
                                            const std::array<float, kAiActDim>* sym_target_y) {
                        float new_lp = 0.0f;
                        float ent = 0.0f;
                        eval_action_logprob_and_entropy(actor, ac_cur.y, act, cfg.allow_shift, new_lp,
                                                        ent, dlogp_dy, dlogp_dls, dent_dy, dent_dls);
                        const float log_ratio = std::clamp(new_lp - act.log_prob, -10.0f, 10.0f);
                        const float ratio = std::exp(log_ratio);
                        ent_acc += static_cast<double>(ent);
                        kl_acc += static_cast<double>((ratio - 1.0f) - log_ratio);
                        if (ratio < clip_lo || ratio > clip_hi) clip_acc += 1.0;

                        float coeff = 0.0f;
                        if ((adv >= 0.0f && ratio <= clip_hi) || (adv < 0.0f && ratio >= clip_lo)) {
                            coeff = ratio * adv;
                        }
                        for (std::size_t j = 0; j < kAiActDim; ++j) {
                            dy[j] = (coeff * dlogp_dy[j] + ent_f * dent_dy[j]) * inv_bsz;
                        }
                        // Exact Mirror Equivariance Loss (Mittal et al., ICRA 2024 Eq. 6):
                        // pulls pi(M(s)) == M(pi(s)) so augmented transitions remain on-policy.
                        if (sym_target_y != nullptr) {
                            constexpr float kSymWeight = 0.05f;
                            for (std::size_t j = 0; j < 5; ++j) {
                                dy[j] -= kSymWeight * (ac_cur.y[j] - (*sym_target_y)[j]) * inv_bsz;
                            }
                        }
                        // Soft logit saturation guard past |y| > 3.5 (prevents extreme deadzone drift).
                        for (std::size_t j = 0; j < 3; ++j) {
                            if (std::abs(ac_cur.y[j]) > 3.5f) {
                                const float excess = ac_cur.y[j] - std::copysign(3.5f, ac_cur.y[j]);
                                dy[j] -= 0.004f * excess * inv_bsz;
                            }
                        }
                        // CAPS temporal smoothness regularization (Mysore et al., ICRA 2021).
                        if (next_obs != nullptr && (caps_st > 0.0f || caps_pd > 0.0f)) {
                            actor_forward(actor, next_obs, ac_next);
                            const float a0 = std::tanh(ac_cur.y[0]);
                            const float a0_n = std::tanh(ac_next.y[0]);
                            dy[0] -= caps_st * (a0 - a0_n) * (1.0f - a0 * a0) * inv_bsz;
                            const float a1 = sigmoid_f(ac_cur.y[1]);
                            const float a1_n = sigmoid_f(ac_next.y[1]);
                            dy[1] -= caps_pd * (a1 - a1_n) * a1 * (1.0f - a1) * inv_bsz;
                            const float a2 = sigmoid_f(ac_cur.y[2]);
                            const float a2_n = sigmoid_f(ac_next.y[2]);
                            dy[2] -= caps_pd * (a2 - a2_n) * a2 * (1.0f - a2) * inv_bsz;
                        }
                        for (std::size_t j = 0; j < 3; ++j) {
                            float g_ls = (coeff * dlogp_dls[j] + ent_f * dent_dls[j]) * inv_bsz;
                            // Mask outward gradient at log_std clamp boundaries (fixes D4/D6).
                            if ((actor.log_std[j] <= kLogStdMin + 1e-4f && g_ls < 0.0f) ||
                                (actor.log_std[j] >= kLogStdMax - 1e-4f && g_ls > 0.0f)) {
                                g_ls = 0.0f;
                            }
                            dls[j] = g_ls;
                        }
                        actor_backward_add(actor, obs, ac_cur, dy, dls, ag.data());

                        // Symlog critic with Huber loss (delta = 2.0 in symlog space).
                        const float v_sym = critic_forward_symlog(critic, c_obs, cc);
                        const float err = v_sym - ret_symlog;
                        const float abs_e = std::abs(err);
                        const float huber_loss =
                            (abs_e <= 2.0f) ? (0.5f * err * err) : (2.0f * (abs_e - 1.0f));
                        vloss_acc += static_cast<double>(huber_loss);
                        const float dv = vf_f * std::clamp(err, -2.0f, 2.0f) * inv_bsz;
                        critic_backward_add(critic, c_obs, cc, dv, cg.data());
                    };

                    for (std::size_t k = i0; k < i1; ++k) {
                        const std::size_t idx = perm[k];
                        const float* obs = buf_obs.data() + idx * kAiObsDim;
                        const float* c_obs = buf_crit.data() + idx * kCritObsDim;
                        const bool has_next = ((idx + 1u) % horizon != 0u) &&
                                              (buf_term[idx] == 0u) && (buf_trunc[idx] == 0u);
                        const float* next_obs =
                            has_next ? (buf_obs.data() + (idx + 1u) * kAiObsDim) : nullptr;
                        const SampledAction& act = buf_act[idx];
                        const float adv = (buf_adv[idx] - mb_mean_f) * inv_mb_std;
                        const float ret_sym = symlog_f(buf_ret[idx]);

                        actor_forward(actor, obs, ac);
                        if (cfg.symmetry_aug) {
                            std::copy(obs, obs + kAiObsDim, mir_obs.begin());
                            mirror_observation(mir_obs);
                            std::copy(c_obs, c_obs + kCritObsDim, mir_crit.begin());
                            mirror_critic_obs(mir_crit);
                            actor_forward(actor, mir_obs.data(), ac_mir);

                            std::array<float, kAiActDim> m_of_ymir = ac_mir.y;
                            m_of_ymir[0] = -m_of_ymir[0];
                            std::array<float, kAiActDim> m_of_yorig = ac.y;
                            m_of_yorig[0] = -m_of_yorig[0];

                            accum_sample(obs, next_obs, c_obs, act, adv, ret_sym, ac, &m_of_ymir);

                            const float* mir_next_ptr = nullptr;
                            if (next_obs != nullptr) {
                                std::copy(next_obs, next_obs + kAiObsDim, mir_next.begin());
                                mirror_observation(mir_next);
                                mir_next_ptr = mir_next.data();
                            }
                            SampledAction mir_act = act;
                            mir_act.z[0] = -mir_act.z[0];
                            mir_act.log_prob = buf_mir_lp[idx];
                            accum_sample(mir_obs.data(), mir_next_ptr, mir_crit.data(), mir_act, adv,
                                         ret_sym, ac_mir, &m_of_yorig);
                        } else {
                            accum_sample(obs, next_obs, c_obs, act, adv, ret_sym, ac, nullptr);
                        }
                    }
                    t_ent[static_cast<std::size_t>(tid)] = ent_acc;
                    t_kl[static_cast<std::size_t>(tid)] = kl_acc;
                    t_clip[static_cast<std::size_t>(tid)] = clip_acc;
                    t_vloss[static_cast<std::size_t>(tid)] = vloss_acc;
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
                double mb_kl = 0.0;
                for (int tid = 0; tid < use_threads; ++tid) {
                    const auto& ag = t_actor_grad[static_cast<std::size_t>(tid)];
                    const auto& cg = t_critic_grad[static_cast<std::size_t>(tid)];
                    for (std::size_t j = 0; j < kActorTotalParams; ++j) actor_grad[j] += ag[j];
                    for (std::size_t j = 0; j < kCritTotalParams; ++j) critic_grad[j] += cg[j];
                    mean_ent += t_ent[static_cast<std::size_t>(tid)];
                    mb_kl += t_kl[static_cast<std::size_t>(tid)];
                    mean_clip += t_clip[static_cast<std::size_t>(tid)];
                    mean_vloss += t_vloss[static_cast<std::size_t>(tid)];
                }
                mean_kl += mb_kl;
                ep_kl_sum += mb_kl;
                ep_n += eff_bsz;
                stat_n += eff_bsz;

                if (upd >= cfg.critic_warmup) {
                    pack_actor(flat_actor);
                    const auto astat =
                        actor_adam.update(flat_actor.data(), actor_grad.data(), kActorTotalParams,
                                          lr, cfg.max_grad_norm, /*ascent=*/true, 1e-4);
                    unpack_actor(flat_actor);
                    mean_ag_norm += astat.grad_norm;
                    if (astat.clipped) ++grad_clips;
                    ++grad_updates;
                }

                const auto cstat = critic_adam.update(critic.data.data(), critic_grad.data(),
                                                      kCritTotalParams, lr * 1.5, cfg.max_grad_norm,
                                                      /*ascent=*/false, 1e-4);
                mean_cg_norm += cstat.grad_norm;

                // Per-minibatch KL guard (prevents within-epoch policy collapse at low sigma).
                if (upd >= cfg.critic_warmup && cfg.target_kl > 0.0 &&
                    (mb_kl / static_cast<double>(eff_bsz)) > cfg.target_kl * 2.0) {
                    kl_early_stopped = true;
                    break;
                }
            }

            if (upd >= cfg.critic_warmup && cfg.target_kl > 0.0 && ep_n > 0 &&
                (ep_kl_sum / static_cast<double>(ep_n)) > cfg.target_kl) {
                kl_early_stopped = true;
            }
        }

        // Rudin et al. (CoRL 2021 / IsaacLab) KL-adaptive learning rate schedule.
        if (upd >= cfg.critic_warmup && cfg.target_kl > 0.0 && stat_n > 0) {
            const double upd_kl = mean_kl / static_cast<double>(stat_n);
            if (upd_kl > cfg.target_kl * 1.5 || kl_early_stopped) {
                adaptive_lr = std::max(cfg.lr_end, adaptive_lr / 1.35);
            } else if (upd_kl < cfg.target_kl * 0.5) {
                adaptive_lr = std::min(cfg.lr_start, adaptive_lr * 1.15);
            }
        }

        const double wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double inv_sn = (stat_n > 0) ? (1.0 / static_cast<double>(stat_n)) : 0.0;
        const double kl_avg = mean_kl * inv_sn;
        const double clip_avg = mean_clip * inv_sn;
        const double vloss_avg = mean_vloss * inv_sn;
        const double ent_avg = mean_ent * inv_sn;
        const double ag_avg = (grad_updates > 0) ? (mean_ag_norm / static_cast<double>(grad_updates)) : 0.0;
        const double cg_avg = (grad_updates > 0) ? (mean_cg_norm / static_cast<double>(grad_updates)) : 0.0;
        const double gclip_frac = (grad_updates > 0)
                                      ? (static_cast<double>(grad_clips) / static_cast<double>(grad_updates))
                                      : 0.0;
        const double batch_steer_rms =
            std::sqrt(steer_sq_accum.load() / static_cast<double>(std::max<std::size_t>(1, total_steps - n_envs)));
        const double sim_steps_done =
            static_cast<double>(upd + 1) * static_cast<double>(total_steps * kAiControlSubsteps);
        const double sim_sps = sim_steps_done / std::max(wall, 1e-3);

        if (jsonl_out.is_open()) {
            char ubuf[768];
            std::snprintf(
                ubuf, sizeof(ubuf),
                "{\"type\":\"update\",\"upd\":%d,\"total\":%d,\"wall_s\":%.2f,\"sps\":%.0f,"
                "\"lr\":%.6f,\"ev\":%.4f,\"clip_frac\":%.4f,\"kl_k3\":%.5f,\"kl_stop\":%d,"
                "\"v_loss\":%.4f,\"ent\":%.3f,\"ag_norm\":%.3f,\"cg_norm\":%.3f,\"gclip\":%.3f,"
                "\"sig\":[%.3f,%.3f,%.3f],\"ret_mean\":%.2f,\"ret_std\":%.2f,\"ret_p99\":%.2f,"
                "\"steer_rms\":%.3f,\"crashes\":%d,\"ramps\":%d,\"fchg\":%d,"
                "\"plr\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]}\n",
                upd + 1, cfg.updates, wall, sim_sps, lr, explained_var, clip_avg, kl_avg,
                kl_early_stopped ? 1 : 0, vloss_avg, ent_avg, ag_avg, cg_avg, gclip_frac,
                std::exp(actor.log_std[0]), std::exp(actor.log_std[1]), std::exp(actor.log_std[2]),
                ret_mean, std::sqrt(ret_var), ret_p99, batch_steer_rms, crash_count.load(),
                ramp_enter_count.load(), floor_change_count.load(), plr_probs[0], plr_probs[1],
                plr_probs[2], plr_probs[3], plr_probs[4], plr_probs[5], plr_probs[6]);
            jsonl_out << ubuf;
            if ((upd + 1) % 5 == 0 || upd == 0) jsonl_out.flush();
        }

        // 4. Periodic deterministic evaluation (using exact folded PolicyWeights!) & checkpointing.
        if (upd == 0 || (upd + 1) % cfg.eval_every == 0 || upd + 1 == cfg.updates) {
            const PolicyWeights folded =
                use_obs_norm ? export_folded_policy(actor, actor_rms) : actor.w;
            std::array<AiEvalMetrics, 7> em{};
            eval_all_courses_and_log(folded, upd + 1, cfg.updates, wall, "ppo", em);

            auto clean_score = [](const AiEvalMetrics& m) noexcept {
                return m.points_per_second + 30.0 * static_cast<double>(std::max(0, m.floors_visited - 1)) -
                       45.0 * static_cast<double>(m.impacts) - 180.0 * m.circle_fraction -
                       15.0 * m.steer_rms_dt;
            };
            double metric = 0.0;
            double all7_pps = 0.0;
            int all7_imp = 0;
            if (cfg.mode == TrainMode::Tokyo || cfg.mode == TrainMode::Skidpad) {
                metric = clean_score(em[0]);
                all7_pps = em[0].points_per_second;
                all7_imp = em[0].impacts;
            } else {
                double min_cs = 1e18;
                for (std::size_t lv = 0; lv < n_levels; ++lv) {
                    const double cs = clean_score(em[lv]);
                    metric += cs;
                    min_cs = std::min(min_cs, cs);
                    all7_pps += em[lv].points_per_second;
                    all7_imp += em[lv].impacts;
                }
                metric = 0.75 * (metric / static_cast<double>(n_levels)) + 0.25 * min_cs;
                all7_pps /= static_cast<double>(n_levels);
            }
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                last_eval_pps[lv] = em[lv].points_per_second;
                last_eval_imp[lv] = em[lv].impacts;
            }
            last_eval_mean_pps = all7_pps;
            last_eval_valid = true;
            if (metric > best_eval_metric) {
                best_eval_metric = metric;
                best_weights = folded;
                if (!cfg.out_bin.empty()) write_weights_bin(cfg.out_bin, best_weights);
            }
            const auto& tm = em[0];
            const auto& rf = em[1];  // Level::OpenDeck == 1
            std::printf(
                "upd %4d/%d [%5.1fs] ev=%.2f kl=%.4f%s clp=%.2f sig=%.2f cr=%3d | "
                "B2F: %6.0f (%.1fx, fl%d, imp%d) RF: %6.0f (fl%d, imp%d) | "
                "all7=%5.1f/s imp=%d best=%.1f\n",
                upd + 1, cfg.updates, wall, explained_var, kl_avg, kl_early_stopped ? "*" : " ",
                clip_avg, std::exp(actor.log_std[0]), crash_count.load(), tm.total_score,
                tm.max_multiplier, tm.floors_visited, tm.impacts, rf.total_score, rf.floors_visited,
                rf.impacts, all7_pps, all7_imp, best_eval_metric);
            std::fflush(stdout);
        }
    }

    print_full_report(best_weights, 30.0);
    print_full_report(best_weights, 60.0);
    if (jsonl_out.is_open()) {
        const double wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::array<AiEvalMetrics, 7> final_em{};
        eval_all_courses_and_log(best_weights, cfg.updates, cfg.updates, wall, "final", final_em);
    }
    return save_outputs(best_weights) ? 0 : 1;
}
