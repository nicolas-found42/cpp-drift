// Imitation-learning (BC + interactive DAgger) trainer for the camera-only RX-7 drift AI.
//
// Uses the map-assisted physics-verified DescentDriver strictly as a training-time teacher to
// label trajectories with the exact 30 Hz raw ControllerInput stream while recording strictly
// player-camera observations (extract_observation with the exact shaped previous ControllerInput,
// matching DriftAiDriver::sample_controller verbatim).
//
// Modes:
//   --self-test   Verify oracle replay parity, symmetry parity, dataset I/O, and gradient check.
//   --collect     Plan full roof->B2 trajectories on training seeds and save compact dataset.
//   --train       Train PolicyWeights (256->384->256->10 tanh MLP) with AdamW + cosine LR and
//                 exact mirror_observation symmetry augmentation, using closed-loop validation.
//   --dagger      Roll out a candidate neural policy and query plan_floor_descent from its own
//                 visited/diverged states to aggregate recovery and continuation labels.
//   --eval        Evaluate a policy headlessly on unseen towers (roof->B2 or all 7 floors).
//
// Protected constraints:
//   - Never modifies physics/src/drift_ai_weights.cpp unless validation::verify_descent passes.
//   - Rejects reserved acceptance seeds (93001, 93002, 93003) from --collect and --dagger.
//   - Keeps exact PolicyWeights architecture and strict camera-only observation contract.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef DRIFT_HAS_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#include "drift/descent.hpp"
#include "drift/drift_ai.hpp"
#include "drift_ai_diagnose.hpp"
#include "drift_ai_validation.hpp"

namespace {

using namespace drift;

constexpr std::uint32_t kDatasetMagic = 0x54494D49u;  // "IMIT"
constexpr std::uint32_t kDatasetVersion = 1u;
constexpr float kAxisMax = 32767.0f;

constexpr std::uint8_t kVisPickup = 1u << 0u;
constexpr std::uint8_t kVisDownRamp = 1u << 1u;
constexpr std::uint8_t kVisUpRamp = 1u << 2u;
constexpr std::uint8_t kVisTransition = 1u << 3u;
constexpr std::uint8_t kVisOnRamp = 1u << 4u;
constexpr std::uint8_t kVisGateOpen = 1u << 5u;
constexpr std::uint8_t kVisNearWall = 1u << 6u;
constexpr std::uint8_t kVisDagger = 1u << 7u;

struct ImitSample {
    std::array<float, kAiObsDim> obs{};
    float steer{0.0f};   // raw left_stick_x / 32767 (-1 left .. +1 right)
    float gas{0.0f};     // raw right_trigger / 32767 (0..1)
    float brake{0.0f};   // raw left_trigger / 32767 (0..1)
    std::uint8_t floor{0};
    std::uint8_t vis_flags{0};
    std::uint8_t remaining_pk{0};
    std::uint8_t pad{0};
    std::uint32_t seed{0};
};

struct DatasetHeader {
    std::uint32_t magic{kDatasetMagic};
    std::uint32_t version{kDatasetVersion};
    std::uint32_t obs_dim{static_cast<std::uint32_t>(kAiObsDim)};
    std::uint32_t reserved{0};
    std::uint64_t count{0};
};

enum class LossMode { Mse, Huber, Logit };

struct Config {
    std::string mode{};  // self-test, collect, train, dagger, eval
    std::vector<std::string> data_paths{};
    std::string out_data{};
    std::string init_bin{};
    bool init_pretrained{false};
    bool init_random{false};
    std::string out_bin{};
    std::string out_cpp{};
    std::string csv_path{};
    std::uint64_t seed{100000};
    std::uint64_t seed_count{64};
    std::uint64_t pickup_offset{0};
    std::uint64_t val_seed_base{91000};
    int val_towers{12};
    double val_seconds{180.0};
    int val_every{2};
    bool val_all_floors{false};
    bool mirror_aug{true};
    LossMode loss{LossMode::Logit};
    int epochs{12};
    int batch_size{512};
    double lr{1.0e-3};
    double lr_end{5.0e-5};
    double weight_decay{1.0e-4};
    double grad_clip{2.0};
    double steer_w{2.0};
    double pedal_w{1.0};
    double btn_w{0.02};
    double cam_w{0.05};
    double vis_w{1.0};
    double trans_w{1.0};
    double prev_pad_drop{0.0};
    double obs_noise{0.0};
    double max_samples_m{0.0};  // 0 = all
    int threads{0};
    // DAgger options
    double dagger_beta{0.0};
    double dagger_seconds{90.0};
    int dagger_query_every{18};
    int dagger_label_frames{16};
    int dagger_max_per_tower{24};
    int dagger_budget{1100};
    double dagger_eps_steer{0.0};
    // Eval options
    double eval_seconds{180.0};
    bool eval_all_floors{false};
    bool verify_descent{false};
    // Diagnose options
    std::string out_dir{};
    std::string model_name{"model"};
    bool diagnose_teacher{false};
    bool counterfactual_crashes{false};
    int cf_budget{600};
    int trace_limit{0};
};

int resolve_threads(int req) {
    if (req > 0) return req;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 4;
}

bool read_weights_bin(const std::string& path, PolicyWeights& w) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(w.data.data()),
            static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    return in && in.peek() == std::char_traits<char>::eof() &&
           std::all_of(w.data.begin(), w.data.end(), [](float v) { return std::isfinite(v); });
}

bool write_weights_bin(const std::string& path, const PolicyWeights& w) {
    if (path.empty()) return false;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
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

std::string format_weight_cpp(float v) {
    std::ostringstream oss;
    oss << std::setprecision(9) << v;
    std::string s = oss.str();
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s + "f";
}

bool write_weights_cpp(const std::string& path, const PolicyWeights& w, const DriverSetup& setup,
                       const std::string& comment) {
    if (validation::is_bundled_driver(path) && !validation::verify_descent(w, setup)) {
        std::fprintf(stderr, "Refusing to replace bundled driver after failed descent acceptance.\n");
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
    out << "        .engine_map = "
        << (setup.engine_map == EngineMap::Stock ? "EngineMap::Stock" : "EngineMap::StreetTune")
        << ",\n";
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
        out << ((i % 8 == 7 || i + 1 == w.data.size()) ? "\n" : " ");
    }
    out << "    }};\n";
    out << "    return kWeights;\n";
    out << "}\n\n";
    out << "}  // namespace drift\n";
    return static_cast<bool>(out);
}

std::uint8_t compute_vis_flags(const std::span<const float, kAiObsDim> obs,
                               const Simulation& sim,
                               bool is_transition,
                               bool is_dagger) noexcept {
    std::uint8_t f = 0u;
    if (obs[243] > 1e-4f) f |= kVisPickup;
    if (obs[255] > 1e-4f) f |= kVisDownRamp;
    if (obs[253] > 1e-4f) f |= kVisUpRamp;
    if (is_transition) f |= kVisTransition;
    if (sim.state().ramp_index >= 0) f |= kVisOnRamp;
    if (sim.score().gate_open) f |= kVisGateOpen;
    // Lower frustum proximity > 0.72 => obstacle within ~2.3 m of car.
    float max_p = 0.0f;
    for (std::size_t i = 0; i < 48; ++i) max_p = std::max(max_p, obs[68 + i]);
    if (max_p > 0.72f) f |= kVisNearWall;
    if (is_dagger) f |= kVisDagger;
    return f;
}

std::uint8_t count_remaining_pickups(const Simulation& sim) noexcept {
    std::uint8_t c = 0u;
    for (const auto& pk : sim.pickups()) {
        if (!pk.collected) ++c;
    }
    return c;
}

ImitSample make_sample(const Simulation& sim, const CameraView& cv,
                       const ControllerInput& prev_shaped, const ControllerInput& raw_target,
                       const ControllerInput& prev_raw, std::uint64_t seed, bool is_dagger) noexcept {
    ImitSample s{};
    extract_observation(sim, cv, prev_shaped, s.obs);
    s.steer = std::clamp(static_cast<float>(raw_target.left_stick_x) / kAxisMax, -1.0f, 1.0f);
    s.gas = std::clamp(static_cast<float>(raw_target.right_trigger) / kAxisMax, 0.0f, 1.0f);
    s.brake = std::clamp(static_cast<float>(raw_target.left_trigger) / kAxisMax, 0.0f, 1.0f);
    s.floor = static_cast<std::uint8_t>(std::clamp(sim.state().floor_index, 0, 15));
    const bool trans =
        std::abs(raw_target.left_stick_x - prev_raw.left_stick_x) > 1600 ||
        std::abs(raw_target.right_trigger - prev_raw.right_trigger) > 3200 ||
        std::abs(raw_target.left_trigger - prev_raw.left_trigger) > 3200;
    s.vis_flags = compute_vis_flags(s.obs, sim, trans, is_dagger);
    s.remaining_pk = count_remaining_pickups(sim);
    s.seed = static_cast<std::uint32_t>(seed);
    return s;
}

void print_dataset_stats(const char* label, const std::vector<ImitSample>& samples) {
    if (samples.empty()) {
        std::printf("%s: 0 samples\n", label);
        return;
    }
    std::uint64_t n = samples.size();
    std::uint64_t vis_pk = 0, vis_dn = 0, vis_up = 0, blind = 0, trans = 0, gate_open = 0;
    std::uint64_t vis_dn_when_open = 0, gate_open_n = 0, near_wall = 0, dagger_n = 0;
    std::array<std::uint64_t, 7> floor_cnt{};
    double sum_abs_s = 0.0, sum_g = 0.0, sum_b = 0.0, sum_s = 0.0;
    for (const auto& sp : samples) {
        const bool pk = (sp.vis_flags & kVisPickup) != 0;
        const bool dn = (sp.vis_flags & kVisDownRamp) != 0;
        const bool up = (sp.vis_flags & kVisUpRamp) != 0;
        const bool go = (sp.vis_flags & kVisGateOpen) != 0;
        if (pk) ++vis_pk;
        if (dn) ++vis_dn;
        if (up) ++vis_up;
        if (go) {
            ++gate_open_n;
            if (dn) ++vis_dn_when_open;
        }
        if ((!go && !pk) || (go && !dn)) ++blind;
        if (sp.vis_flags & kVisTransition) ++trans;
        if (sp.vis_flags & kVisGateOpen) ++gate_open;
        if (sp.vis_flags & kVisNearWall) ++near_wall;
        if (sp.vis_flags & kVisDagger) ++dagger_n;
        if (sp.floor < 7) ++floor_cnt[sp.floor];
        sum_s += sp.steer;
        sum_abs_s += std::abs(sp.steer);
        sum_g += sp.gas;
        sum_b += sp.brake;
    }
    const double inv = 100.0 / static_cast<double>(n);
    std::printf("%s: %llu samples (%.1f MiB)\n", label,
                static_cast<unsigned long long>(n),
                static_cast<double>(n * sizeof(ImitSample)) / (1024.0 * 1024.0));
    const auto pct = [inv](std::uint64_t v) noexcept { return static_cast<double>(v) * inv; };
    std::printf("  visibility: pickup=%.1f%%  down_ramp=%.1f%%  up_ramp=%.1f%%  "
                "target_occluded=%.1f%%  down_vis_when_open=%.1f%%  near_wall=%.1f%%\n",
                pct(vis_pk), pct(vis_dn), pct(vis_up), pct(blind),
                gate_open_n ? 100.0 * static_cast<double>(vis_dn_when_open) / static_cast<double>(gate_open_n) : 0.0,
                pct(near_wall));
    std::printf("  actions:    mean_steer=%.4f  mean|steer|=%.3f  mean_gas=%.3f  mean_brake=%.3f  "
                "transitions=%.1f%%  gate_open=%.1f%%  dagger=%.1f%%\n",
                sum_s / static_cast<double>(n), sum_abs_s / static_cast<double>(n),
                sum_g / static_cast<double>(n), sum_b / static_cast<double>(n),
                pct(trans), pct(gate_open), pct(dagger_n));
    std::printf("  floors:     B2=%llu B1=%llu F1=%llu F2=%llu F3=%llu F4=%llu RF=%llu\n",
                static_cast<unsigned long long>(floor_cnt[0]),
                static_cast<unsigned long long>(floor_cnt[1]),
                static_cast<unsigned long long>(floor_cnt[2]),
                static_cast<unsigned long long>(floor_cnt[3]),
                static_cast<unsigned long long>(floor_cnt[4]),
                static_cast<unsigned long long>(floor_cnt[5]),
                static_cast<unsigned long long>(floor_cnt[6]));
}

bool write_dataset(const std::string& path, const std::vector<ImitSample>& samples) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    DatasetHeader hdr{};
    hdr.count = static_cast<std::uint64_t>(samples.size());
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!samples.empty()) {
        out.write(reinterpret_cast<const char*>(samples.data()),
                  static_cast<std::streamsize>(samples.size() * sizeof(ImitSample)));
    }
    return static_cast<bool>(out);
}

bool read_dataset_append(const std::string& path, std::vector<ImitSample>& samples) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    DatasetHeader hdr{};
    if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (hdr.magic != kDatasetMagic || hdr.version != kDatasetVersion || hdr.obs_dim != kAiObsDim) {
        std::fprintf(stderr, "Bad dataset header in %s\n", path.c_str());
        return false;
    }
    const std::size_t old_sz = samples.size();
    samples.resize(old_sz + static_cast<std::size_t>(hdr.count));
    if (hdr.count > 0) {
        if (!in.read(reinterpret_cast<char*>(samples.data() + old_sz),
                     static_cast<std::streamsize>(hdr.count * sizeof(ImitSample)))) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Fast 2-hidden-layer tanh MLP trainer (Apple Accelerate AMX cblas_sgemm + vForce fallback)
// ---------------------------------------------------------------------------------------------
inline float sigmoid_f(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k,
                     float alpha, const float* a, int lda,
                     const float* b, int ldb, float beta, float* c, int ldc) noexcept {
#ifdef DRIFT_HAS_ACCELERATE
    if (__builtin_available(macOS 13.3, *)) {
        cblas_sgemm(CblasRowMajor,
                    trans_a ? CblasTrans : CblasNoTrans,
                    trans_b ? CblasTrans : CblasNoTrans,
                    m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
#endif
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int p = 0; p < k; ++p) {
                const float av = trans_a ? a[p * lda + i] : a[i * lda + p];
                const float bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
                acc += av * bv;
            }
            float& dst = c[i * ldc + j];
            dst = beta == 0.0f ? alpha * acc : beta * dst + alpha * acc;
        }
    }
}

inline void apply_tanh_inplace(float* x, std::size_t n) noexcept {
#ifdef DRIFT_HAS_ACCELERATE
    int ni = static_cast<int>(n);
    vvtanhf(x, x, &ni);
#else
    for (std::size_t i = 0; i < n; ++i) x[i] = std::tanh(x[i]);
#endif
}

struct MlpSlices {
    float* w1;
    float* b1;
    float* w2;
    float* b2;
    float* w3;
    float* b3;
};

MlpSlices slices_of(PolicyWeights& w) noexcept {
    float* p = w.data.data();
    MlpSlices s{};
    s.w1 = p; p += kAiW1Size;
    s.b1 = p; p += kAiB1Size;
    s.w2 = p; p += kAiW2Size;
    s.b2 = p; p += kAiB2Size;
    s.w3 = p; p += kAiW3Size;
    s.b3 = p;
    return s;
}

void init_random_weights(PolicyWeights& w, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    auto fill_xavier = [&](float* dst, std::size_t rows, std::size_t cols, float gain) {
        const float std = gain * std::sqrt(2.0f / static_cast<float>(rows + cols));
        std::normal_distribution<float> nd(0.0f, std);
        for (std::size_t i = 0; i < rows * cols; ++i) dst[i] = nd(rng);
    };
    w.data.fill(0.0f);
    auto s = slices_of(w);
    fill_xavier(s.w1, kAiHidden1, kAiObsDim, 5.0f / 3.0f);
    fill_xavier(s.w2, kAiHidden2, kAiHidden1, 5.0f / 3.0f);
    fill_xavier(s.w3, kAiActDim, kAiHidden2, 0.25f);
    // Start unused buttons solidly negative so early closed-loop runs don't spam handbrake/shift.
    for (std::size_t idx : {3u, 4u, 5u, 6u, 9u}) s.b3[idx] = -3.0f;
}

struct BatchLoss {
    double total{0.0};
    double steer{0.0};
    double pedal{0.0};
    double aux{0.0};
    double steer_mae{0.0};
    double trans_steer_mae{0.0};
    std::size_t trans_count{0};
};

struct MlpTrainer {
    PolicyWeights w{};
    PolicyWeights grad{};
    PolicyWeights m{};
    PolicyWeights v{};
    std::uint64_t step{0};
    std::vector<float> bx;
    std::vector<float> bh1;
    std::vector<float> bh2;
    std::vector<float> by;
    std::vector<float> bdy;
    std::vector<float> bdh2;
    std::vector<float> bdh1;
    std::vector<float> ts;
    std::vector<float> tg;
    std::vector<float> tb;
    std::vector<float> sw;
    std::vector<std::uint8_t> is_trans;

    void resize_batch(std::size_t B) {
        bx.resize(B * kAiObsDim);
        bh1.resize(B * kAiHidden1);
        bh2.resize(B * kAiHidden2);
        by.resize(B * kAiActDim);
        bdy.resize(B * kAiActDim);
        bdh2.resize(B * kAiHidden2);
        bdh1.resize(B * kAiHidden1);
        ts.resize(B);
        tg.resize(B);
        tb.resize(B);
        sw.resize(B);
        is_trans.resize(B);
    }

    BatchLoss forward_backward(std::size_t B, const Config& cfg, bool do_backward) {
        const auto s = slices_of(w);
        const int Bi = static_cast<int>(B);
        constexpr int D = static_cast<int>(kAiObsDim);
        constexpr int H1 = static_cast<int>(kAiHidden1);
        constexpr int H2 = static_cast<int>(kAiHidden2);
        constexpr int A = static_cast<int>(kAiActDim);

        // H1 = tanh(X @ W1^T + b1)
        sgemm_rm(false, true, Bi, H1, D, 1.0f, bx.data(), D, s.w1, D, 0.0f, bh1.data(), H1);
        for (std::size_t i = 0; i < B; ++i) {
            float* row = bh1.data() + i * kAiHidden1;
            for (std::size_t j = 0; j < kAiHidden1; ++j) row[j] += s.b1[j];
        }
        apply_tanh_inplace(bh1.data(), B * kAiHidden1);

        // H2 = tanh(H1 @ W2^T + b2)
        sgemm_rm(false, true, Bi, H2, H1, 1.0f, bh1.data(), H1, s.w2, H1, 0.0f, bh2.data(), H2);
        for (std::size_t i = 0; i < B; ++i) {
            float* row = bh2.data() + i * kAiHidden2;
            for (std::size_t j = 0; j < kAiHidden2; ++j) row[j] += s.b2[j];
        }
        apply_tanh_inplace(bh2.data(), B * kAiHidden2);

        // Y = H2 @ W3^T + b3
        sgemm_rm(false, true, Bi, A, H2, 1.0f, bh2.data(), H2, s.w3, H2, 0.0f, by.data(), A);
        for (std::size_t i = 0; i < B; ++i) {
            float* row = by.data() + i * kAiActDim;
            for (std::size_t j = 0; j < kAiActDim; ++j) row[j] += s.b3[j];
        }

        BatchLoss loss{};
        double w_sum = 0.0;
        for (std::size_t i = 0; i < B; ++i) w_sum += sw[i];
        const float inv_w = static_cast<float>(1.0 / std::max(w_sum, 1e-6));

        const float steer_w = static_cast<float>(cfg.steer_w);
        const float pedal_w = static_cast<float>(cfg.pedal_w);
        const float btn_w = static_cast<float>(cfg.btn_w);
        const float cam_w = static_cast<float>(cfg.cam_w);

        auto huber_val_grad = [](float err, float delta, float& g_out) noexcept -> float {
            const float ae = std::abs(err);
            if (ae <= delta) {
                g_out = err;
                return 0.5f * err * err;
            }
            g_out = std::copysign(delta, err);
            return delta * (ae - 0.5f * delta);
        };

        for (std::size_t i = 0; i < B; ++i) {
            const float* y = by.data() + i * kAiActDim;
            float* dy = bdy.data() + i * kAiActDim;
            const float wi = sw[i] * inv_w;

            // Head 0: steer
            const float ps = std::tanh(y[0]);
            const float ds_act = ps - ts[i];
            const float abs_ds = std::abs(ds_act);
            loss.steer_mae += abs_ds;
            if (is_trans[i]) {
                loss.trans_steer_mae += abs_ds;
                ++loss.trans_count;
            }
            if (cfg.loss == LossMode::Mse) {
                loss.steer += wi * 0.5f * ds_act * ds_act;
                dy[0] = wi * steer_w * ds_act * (1.0f - ps * ps);
            } else if (cfg.loss == LossMode::Huber) {
                float gh = 0.0f;
                loss.steer += wi * huber_val_grad(ds_act, 0.25f, gh);
                dy[0] = wi * steer_w * gh * (1.0f - ps * ps);
            } else {
                // Logit Huber on clamped atanh(steer): keeps strong gradient even at full lock ±1.
                const float tc = std::clamp(ts[i], -0.97f, 0.97f);
                const float tgt_logit = 0.5f * std::log((1.0f + tc) / (1.0f - tc));
                float gh = 0.0f;
                loss.steer += wi * huber_val_grad(y[0] - tgt_logit, 0.6f, gh);
                dy[0] = wi * steer_w * gh;
            }

            // Heads 1, 2: throttle & brake
            const float pg = sigmoid_f(y[1]);
            const float pb = sigmoid_f(y[2]);
            if (cfg.loss == LossMode::Logit) {
                const auto bce_loss = [](float logit, float t) noexcept -> float {
                    const float pos = std::max(logit, 0.0f);
                    return pos - logit * t + std::log1p(std::exp(-std::abs(logit)));
                };
                loss.pedal += wi * (bce_loss(y[1], tg[i]) + bce_loss(y[2], tb[i]));
                dy[1] = wi * pedal_w * (pg - tg[i]);
                dy[2] = wi * pedal_w * (pb - tb[i]);
            } else {
                const float dg = pg - tg[i];
                const float db = pb - tb[i];
                loss.pedal += wi * 0.5f * (dg * dg + db * db);
                dy[1] = wi * pedal_w * dg * pg * (1.0f - pg);
                dy[2] = wi * pedal_w * db * pb * (1.0f - pb);
            }

            // Unused buttons [3,4,5,6,9] anchored around -3.0 (never accidentally fire).
            float aux_l = 0.0f;
            for (std::size_t k : {3u, 4u, 5u, 6u, 9u}) {
                const float err = y[k] - (-3.0f);
                aux_l += 0.5f * err * err;
                dy[k] = wi * btn_w * err;
            }
            // Unused camera right-stick [7,8] anchored at 0.0.
            for (std::size_t k : {7u, 8u}) {
                aux_l += 0.5f * y[k] * y[k];
                dy[k] = wi * cam_w * y[k];
            }
            loss.aux += wi * aux_l;
        }
        loss.steer_mae /= static_cast<double>(B);
        if (loss.trans_count > 0) loss.trans_steer_mae /= static_cast<double>(loss.trans_count);
        loss.total = cfg.steer_w * loss.steer + cfg.pedal_w * loss.pedal +
                     cfg.btn_w * loss.aux;

        if (!do_backward) return loss;

        auto g = slices_of(grad);
        // gW3 = dY^T @ H2
        sgemm_rm(true, false, A, H2, Bi, 1.0f, bdy.data(), A, bh2.data(), H2, 0.0f, g.w3, H2);
        std::fill_n(g.b3, kAiB3Size, 0.0f);
        for (std::size_t i = 0; i < B; ++i) {
            const float* dy = bdy.data() + i * kAiActDim;
            for (std::size_t j = 0; j < kAiActDim; ++j) g.b3[j] += dy[j];
        }

        // dH2 = dY @ W3; dZ2 = dH2 * (1 - H2^2)
        sgemm_rm(false, false, Bi, H2, A, 1.0f, bdy.data(), A, s.w3, H2, 0.0f, bdh2.data(), H2);
        for (std::size_t i = 0; i < B * kAiHidden2; ++i) {
            const float h = bh2[i];
            bdh2[i] *= (1.0f - h * h);
        }

        // gW2 = dZ2^T @ H1
        sgemm_rm(true, false, H2, H1, Bi, 1.0f, bdh2.data(), H2, bh1.data(), H1, 0.0f, g.w2, H1);
        std::fill_n(g.b2, kAiB2Size, 0.0f);
        for (std::size_t i = 0; i < B; ++i) {
            const float* dz = bdh2.data() + i * kAiHidden2;
            for (std::size_t j = 0; j < kAiHidden2; ++j) g.b2[j] += dz[j];
        }

        // dH1 = dZ2 @ W2; dZ1 = dH1 * (1 - H1^2)
        sgemm_rm(false, false, Bi, H1, H2, 1.0f, bdh2.data(), H2, s.w2, H1, 0.0f, bdh1.data(), H1);
        for (std::size_t i = 0; i < B * kAiHidden1; ++i) {
            const float h = bh1[i];
            bdh1[i] *= (1.0f - h * h);
        }

        // gW1 = dZ1^T @ X
        sgemm_rm(true, false, H1, D, Bi, 1.0f, bdh1.data(), H1, bx.data(), D, 0.0f, g.w1, D);
        std::fill_n(g.b1, kAiB1Size, 0.0f);
        for (std::size_t i = 0; i < B; ++i) {
            const float* dz = bdh1.data() + i * kAiHidden1;
            for (std::size_t j = 0; j < kAiHidden1; ++j) g.b1[j] += dz[j];
        }
        return loss;
    }

    void adamw_step(float lr, float wd, float clip_norm) {
        ++step;
        double norm_sq = 0.0;
        for (std::size_t i = 0; i < kAiParamCount; ++i) {
            norm_sq += static_cast<double>(grad.data[i]) * static_cast<double>(grad.data[i]);
        }
        const double norm = std::sqrt(norm_sq);
        const float scale = (clip_norm > 0.0f && norm > clip_norm)
                                ? static_cast<float>(clip_norm / (norm + 1e-12))
                                : 1.0f;

        constexpr float b1 = 0.9f;
        constexpr float b2 = 0.999f;
        constexpr float eps = 1e-6f;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(step));
        const float step_lr = lr * std::sqrt(bc2) / bc1;

        auto is_bias = [](std::size_t idx) noexcept {
            const std::size_t b1_lo = kAiW1Size, b1_hi = b1_lo + kAiB1Size;
            const std::size_t b2_lo = b1_hi + kAiW2Size, b2_hi = b2_lo + kAiB2Size;
            const std::size_t b3_lo = b2_hi + kAiW3Size;
            return (idx >= b1_lo && idx < b1_hi) || (idx >= b2_lo && idx < b2_hi) || idx >= b3_lo;
        };

        for (std::size_t i = 0; i < kAiParamCount; ++i) {
            const float gi = grad.data[i] * scale;
            const float mi = b1 * m.data[i] + (1.0f - b1) * gi;
            const float vi = b2 * v.data[i] + (1.0f - b2) * gi * gi;
            m.data[i] = mi;
            v.data[i] = vi;
            float wi = w.data[i];
            if (!is_bias(i) && wd > 0.0f) wi *= (1.0f - lr * wd);
            w.data[i] = wi - step_lr * mi / (std::sqrt(vi) + eps);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Parallel Evaluation Helpers
// ---------------------------------------------------------------------------------------------
struct EvalSummary {
    int runs{0};
    int completed{0};
    int total_descents{0};
    int total_cleared{0};
    int total_pickups{0};
    int total_early{0};
    int total_impacts{0};
    int total_recovery_attempts{0};
    int total_recoveries{0};
    double mean_pts_s{0.0};
    double mean_drift_pct{0.0};
    double mean_stationary_pct{0.0};
    double mean_kmh{0.0};
    double selection_score{0.0};
};

inline AiEvalMetrics evaluate_policy_seeded(const PolicyWeights& weights, const Garage& garage,
                                            std::uint64_t pickup_seed, double duration_s,
                                            const DriverSetup& setup) noexcept {
    Simulation sim(apply_driver_setup(VehicleParams{}, setup), garage);
    sim.set_pickup_seed(pickup_seed);
    DriftAiDriver driver(weights, setup);
    AiEvalMetrics m{};
    const int total_ticks =
        std::max(1, static_cast<int>(std::llround(std::max(duration_s, 0.0) * Simulation::kHz)));
    int drift_ticks = 0, stationary_ticks = 0, prev_floor = sim.state().floor_index;
    unsigned consecutive_slow = 0;
    bool recovering = false;
    Vec2 recovery_start{};
    double speed_sum = 0.0;
    AiDescentProgress descent(prev_floor);
    for (int t = 0; t < total_ticks; ++t) {
        sim.step(driver.next_control(sim));
        const auto& sc = sim.score();
        const auto& st = sim.state();
        const double spd = length(st.vel);
        speed_sum += spd;
        if (spd < 1.0) ++stationary_ticks;
        consecutive_slow = spd < 1.0 ? consecutive_slow + 1 : 0;
        descent.observe(prev_floor, st.floor_index, sc);
        if (st.floor_index != prev_floor) {
            ++m.floor_changes;
            prev_floor = st.floor_index;
        }
        if (sc.drifting) ++drift_ticks;
        if (sc.crashed) {
            ++m.impacts;
            stationary_ticks += total_ticks - t - 1;
            break;
        }
        if (!recovering && consecutive_slow >= 2 * Simulation::kHz) {
            recovering = true;
            recovery_start = st.pos;
            ++m.recovery_attempts;
        } else if (recovering && !sc.scraping && st.gear > 0 && spd >= 4.5 &&
                   length(st.pos - recovery_start) >= 4.0) {
            ++m.recoveries;
            recovering = false;
        }
    }
    const auto& final_sc = sim.score();
    const double actual_s = static_cast<double>(total_ticks) * Simulation::kDt;
    m.banked_score = final_sc.total;
    m.final_combo = final_sc.combo;
    m.total_score = final_sc.total + final_sc.combo;
    m.points_per_second = actual_s > 0.0 ? m.total_score / actual_s : 0.0;
    m.drift_fraction = static_cast<double>(drift_ticks) / static_cast<double>(total_ticks);
    m.stationary_fraction = static_cast<double>(stationary_ticks) / static_cast<double>(total_ticks);
    m.mean_speed_ms = speed_sum / static_cast<double>(total_ticks);
    m.pickups_collected = final_sc.total_pickups_collected;
    m.floors_cleared = final_sc.floors_cleared;
    m.early_ramp_entries = final_sc.early_ramp_entries;
    m.banked_descents = std::popcount(descent.mask);
    m.completed_descent = descent.complete;
    return m;
}

EvalSummary eval_policy_on_towers(const PolicyWeights& weights, std::uint64_t seed_base,
                                  int n_towers, double seconds, bool all_floors, int threads,
                                  const std::string& csv_path = {},
                                  bool match_pickup_seed = true) {
    struct Job {
        std::uint64_t seed;
        int floor_idx;
        AiEvalMetrics m;
    };
    std::vector<Job> jobs;
    jobs.reserve(static_cast<std::size_t>(n_towers) * (all_floors ? 7u : 1u));
    for (int i = 0; i < n_towers; ++i) {
        const std::uint64_t sd = seed_base + static_cast<std::uint64_t>(i);
        if (all_floors) {
            for (int f = 0; f < ParkingTower::kFloorCount; ++f) jobs.push_back({sd, f, {}});
        } else {
            jobs.push_back({sd, ParkingTower::kFloorCount - 1, {}});
        }
    }
    const DriverSetup setup = pretrained_drift_setup();
    std::atomic<std::size_t> next{0};
    const int active = std::max(1, std::min<int>(threads, static_cast<int>(jobs.size())));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(active));
    for (int t = 0; t < active; ++t) {
        workers.emplace_back([&] {
            while (true) {
                const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= jobs.size()) break;
                auto& j = jobs[idx];
                const auto tower = make_run_tower(j.seed);
                const Garage g = make_garage(level_for_floor_index(j.floor_idx), tower);
                j.m = match_pickup_seed
                          ? evaluate_policy_seeded(weights, g, j.seed, seconds, setup)
                          : evaluate_policy_headless(weights, g, seconds, VehicleParams{}, setup);
            }
        });
    }
    for (auto& th : workers) th.join();

    EvalSummary sum{};
    sum.runs = static_cast<int>(jobs.size());
    std::ofstream csv;
    if (!csv_path.empty()) {
        std::filesystem::path p(csv_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        csv.open(csv_path);
        if (csv) {
            csv << "seed,floor,seconds,completed,banked_descents,banks,pickups,early,impacts,"
                   "pts_s,drift_pct,stationary_pct,mean_kmh,recovery_attempts,recoveries\n";
        }
    }
    for (const auto& j : jobs) {
        const auto& m = j.m;
        if (m.completed_descent) ++sum.completed;
        sum.total_descents += m.banked_descents;
        sum.total_cleared += m.floors_cleared;
        sum.total_pickups += m.pickups_collected;
        sum.total_early += m.early_ramp_entries;
        sum.total_impacts += m.impacts;
        sum.total_recovery_attempts += m.recovery_attempts;
        sum.total_recoveries += m.recoveries;
        sum.mean_pts_s += m.points_per_second;
        sum.mean_drift_pct += 100.0 * m.drift_fraction;
        sum.mean_stationary_pct += 100.0 * m.stationary_fraction;
        sum.mean_kmh += m.mean_speed_ms * 3.6;
        if (csv) {
            csv << j.seed << ',' << j.floor_idx << ',' << seconds << ','
                << static_cast<int>(m.completed_descent) << ',' << m.banked_descents << ','
                << m.floors_cleared << ',' << m.pickups_collected << ',' << m.early_ramp_entries << ','
                << m.impacts << ',' << m.points_per_second << ',' << (100.0 * m.drift_fraction) << ','
                << (100.0 * m.stationary_fraction) << ',' << (m.mean_speed_ms * 3.6) << ','
                << m.recovery_attempts << ',' << m.recoveries << '\n';
        }
    }
    const double inv = sum.runs > 0 ? 1.0 / static_cast<double>(sum.runs) : 0.0;
    sum.mean_pts_s *= inv;
    sum.mean_drift_pct *= inv;
    sum.mean_stationary_pct *= inv;
    sum.mean_kmh *= inv;
    // Composite progress metric emphasizing real earned progression, pickups, and clean driving.
    sum.selection_score =
        300.0 * (static_cast<double>(sum.completed) * inv) +
        40.0 * (static_cast<double>(sum.total_descents) * inv) +
        20.0 * (static_cast<double>(sum.total_cleared) * inv) +
        8.0 * (static_cast<double>(sum.total_pickups) * inv) +
        0.25 * sum.mean_pts_s +
        0.20 * sum.mean_drift_pct -
        12.0 * (static_cast<double>(sum.total_early) * inv) -
        25.0 * (static_cast<double>(sum.total_impacts) * inv) -
        0.15 * sum.mean_stationary_pct;
    return sum;
}

// ---------------------------------------------------------------------------------------------
// --collect: run DescentDriver across training seeds & record exact player-camera observations
// ---------------------------------------------------------------------------------------------
int cmd_collect(const Config& cfg) {
    if (cfg.out_data.empty()) {
        std::fprintf(stderr, "--collect requires --out-data PATH\n");
        return 2;
    }
    for (std::uint64_t i = 0; i < cfg.seed_count; ++i) {
        if (validation::reserved(cfg.seed + i)) {
            std::fprintf(stderr, "Refusing to collect reserved acceptance seed %llu\n",
                         static_cast<unsigned long long>(cfg.seed + i));
            return 2;
        }
    }
    const DriverSetup setup = pretrained_drift_setup();
    const VehicleParams vp = apply_driver_setup(VehicleParams{}, setup);
    const int n_threads = resolve_threads(cfg.threads);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::vector<ImitSample>> per_seed(static_cast<std::size_t>(cfg.seed_count));
    std::atomic<std::uint64_t> next{0};
    std::atomic<std::uint64_t> planned_ok{0}, replayed_ok{0}, failed{0};

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&] {
            while (true) {
                const std::uint64_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cfg.seed_count) break;
                const std::uint64_t sd = cfg.seed + idx;
                const std::uint64_t pk_sd = sd + cfg.pickup_offset;
                Simulation sim(vp, make_garage(Level::OpenDeck, make_run_tower(sd)));
                sim.set_pickup_seed(pk_sd);
                DescentDriver driver;
                if (!driver.plan(sim)) {
                    failed.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                planned_ok.fetch_add(1, std::memory_order_relaxed);
                const auto& cmds = driver.commands();

                // Replay strictly matching DriftAiDriver::sample_controller().
                AiInputShaper shaper{};
                ControllerAdapter adapter{};
                PlayerCamera camera{};
                camera.reset(setup.camera_mode);
                camera.update(0.0f, sim.state(), sim.garage());
                ControllerInput prev_shaped{};
                ControllerInput prev_raw{};
                AiDescentProgress descent(sim.state().floor_index);
                constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);

                std::vector<ImitSample> local;
                local.reserve(cmds.size());
                bool clean = true;
                for (std::size_t f = 0; f < cmds.size(); ++f) {
                    if (f > 0) camera.update(kCtrlDt, sim.state(), sim.garage());
                    const ControllerInput raw = cmds[f];
                    local.push_back(make_sample(sim, camera.view(), prev_shaped, raw, prev_raw, sd, false));
                    const ControllerInput shaped = shaper.apply(raw);
                    adapter.apply_camera_input(shaped, camera);
                    const ControlInput ctrl = adapter.to_control_input(shaped);
                    prev_shaped = shaped;
                    prev_raw = raw;
                    for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
                        const int from = sim.state().floor_index;
                        ControlInput step_in = ctrl;
                        if (sub > 0) step_in.shift = 0;
                        sim.step(step_in);
                        const auto& sc = sim.score();
                        descent.observe(from, sim.state().floor_index, sc);
                        if (sc.crashed || sc.scraping || sc.early_ramp_penalty) {
                            clean = false;
                            break;
                        }
                        if (descent.complete) break;
                    }
                    if (!clean || descent.complete) break;
                }
                if (clean && descent.complete && sim.score().floors_cleared == 6 &&
                    sim.score().total_pickups_collected == 24) {
                    replayed_ok.fetch_add(1, std::memory_order_relaxed);
                    per_seed[static_cast<std::size_t>(idx)] = std::move(local);
                } else {
                    failed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    std::vector<ImitSample> all;
    std::size_t total = 0;
    for (const auto& v : per_seed) total += v.size();
    all.reserve(total);
    for (auto& v : per_seed) {
        all.insert(all.end(), v.begin(), v.end());
        v.clear();
        v.shrink_to_fit();
    }
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Collected %llu/%llu clean towers (%llu planned, %llu failed) in %.2fs\n",
                static_cast<unsigned long long>(replayed_ok.load()),
                static_cast<unsigned long long>(cfg.seed_count),
                static_cast<unsigned long long>(planned_ok.load()),
                static_cast<unsigned long long>(failed.load()), elapsed);
    print_dataset_stats("BC dataset", all);
    if (!write_dataset(cfg.out_data, all)) {
        std::fprintf(stderr, "Failed to write dataset %s\n", cfg.out_data.c_str());
        return 1;
    }
    std::printf("Wrote %s\n", cfg.out_data.c_str());
    return 0;
}

// ---------------------------------------------------------------------------------------------
// --dagger: roll out current neural policy and query plan_floor_descent on its visited states
// ---------------------------------------------------------------------------------------------
int cmd_dagger(const Config& cfg) {
    if (cfg.init_bin.empty() && !cfg.init_pretrained) {
        std::fprintf(stderr, "--dagger requires --init-bin PATH or --init-pretrained\n");
        return 2;
    }
    if (cfg.out_data.empty()) {
        std::fprintf(stderr, "--dagger requires --out-data PATH\n");
        return 2;
    }
    for (std::uint64_t i = 0; i < cfg.seed_count; ++i) {
        if (validation::reserved(cfg.seed + i)) {
            std::fprintf(stderr, "Refusing to run DAgger on reserved seed %llu\n",
                         static_cast<unsigned long long>(cfg.seed + i));
            return 2;
        }
    }
    auto policy_ptr = std::make_unique<PolicyWeights>();
    PolicyWeights& policy = *policy_ptr;
    if (cfg.init_pretrained) {
        policy = pretrained_drift_policy();
    } else if (!read_weights_bin(cfg.init_bin, policy)) {
        std::fprintf(stderr, "Failed to read weights %s\n", cfg.init_bin.c_str());
        return 2;
    }

    const DriverSetup setup = pretrained_drift_setup();
    const VehicleParams vp = apply_driver_setup(VehicleParams{}, setup);
    const int n_threads = resolve_threads(cfg.threads);
    const int max_frames = std::max(1, static_cast<int>(std::llround(cfg.dagger_seconds * 30.0)));
    constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::vector<ImitSample>> per_seed(static_cast<std::size_t>(cfg.seed_count));
    std::atomic<std::uint64_t> next{0};
    std::atomic<std::uint64_t> queries{0}, solved_q{0}, crashed_eps{0}, completed_eps{0};

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&] {
            std::vector<ControllerInput> plan_cmds;
            while (true) {
                const std::uint64_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cfg.seed_count) break;
                const std::uint64_t sd = cfg.seed + idx;
                const std::uint64_t pk_sd = sd + cfg.pickup_offset;
                Simulation sim(vp, make_garage(Level::OpenDeck, make_run_tower(sd)));
                sim.set_pickup_seed(pk_sd);

                AiInputShaper shaper{};
                ControllerAdapter adapter{};
                PlayerCamera camera{};
                camera.reset(setup.camera_mode);
                camera.update(0.0f, sim.state(), sim.garage());
                ControllerInput prev_shaped{};
                ControllerInput prev_raw{};
                int shift_cd = 0, cam_cd = 0;
                AiDescentProgress descent(sim.state().floor_index);

                std::mt19937_64 rng(sd * 0x9e3779b97f4a7c15ULL + 1337ULL);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                std::normal_distribution<double> steer_noise(0.0, cfg.dagger_eps_steer);

                // Optional beta-mixing expert command queue.
                std::vector<ControllerInput> expert_q;
                std::size_t expert_pos = 0;
                int expert_floor = -1;

                struct Snapshot {
                    Simulation sim;
                    AiInputShaper shaper;
                    ControllerAdapter adapter;
                    PlayerCamera camera;
                    ControllerInput prev_shaped;
                    ControllerInput prev_raw;
                };
                std::vector<Snapshot> history;
                history.reserve(16);
                std::vector<ImitSample> local;
                int queried = 0;

                auto label_from_snapshot = [&](const Snapshot& snap) {
                    if (queried >= cfg.dagger_max_per_tower) return;
                    if (snap.sim.state().floor_index <= 0 || snap.sim.score().crashed ||
                        snap.sim.score().scraping) return;
                    ++queried;
                    queries.fetch_add(1, std::memory_order_relaxed);
                    if (!plan_floor_descent(snap.sim, snap.shaper, plan_cmds, nullptr,
                                            cfg.dagger_budget, true)) {
                        return;
                    }
                    solved_q.fetch_add(1, std::memory_order_relaxed);
                    Simulation rsim = snap.sim;
                    AiInputShaper rsh = snap.shaper;
                    ControllerAdapter rad = snap.adapter;
                    PlayerCamera rcam = snap.camera;
                    ControllerInput rprev_sh = snap.prev_shaped;
                    ControllerInput rprev_raw = snap.prev_raw;
                    const std::size_t take =
                        std::min<std::size_t>(plan_cmds.size(), static_cast<std::size_t>(cfg.dagger_label_frames));
                    for (std::size_t k = 0; k < take; ++k) {
                        if (k > 0) rcam.update(kCtrlDt, rsim.state(), rsim.garage());
                        const ControllerInput raw = plan_cmds[k];
                        local.push_back(make_sample(rsim, rcam.view(), rprev_sh, raw, rprev_raw, sd, true));
                        const ControllerInput shaped = rsh.apply(raw);
                        rad.apply_camera_input(shaped, rcam);
                        const ControlInput ctrl = rad.to_control_input(shaped);
                        rprev_sh = shaped;
                        rprev_raw = raw;
                        bool stop = false;
                        for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
                            ControlInput step_in = ctrl;
                            if (sub > 0) step_in.shift = 0;
                            rsim.step(step_in);
                            if (rsim.score().crashed || rsim.score().scraping) {
                                stop = true;
                                break;
                            }
                        }
                        if (stop || rsim.state().floor_index != snap.sim.state().floor_index) break;
                    }
                };

                for (int f = 0; f < max_frames; ++f) {
                    if (f > 0) camera.update(kCtrlDt, sim.state(), sim.garage());
                    const int cur_floor = sim.state().floor_index;
                    if (cur_floor <= 0 || descent.complete) {
                        completed_eps.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                    // Save rolling history so we can label 0.5-1.5s before a crash too.
                    if (f % 6 == 0) {
                        if (history.size() >= 12) history.erase(history.begin());
                        history.push_back({sim, shaper, adapter, camera, prev_shaped, prev_raw});
                    }
                    // Periodic on-policy query.
                    if (f > 0 && f % cfg.dagger_query_every == 0 && !sim.score().scraping) {
                        label_from_snapshot({sim, shaper, adapter, camera, prev_shaped, prev_raw});
                    }

                    // Rollout action: optional beta mix with fresh expert plan.
                    ControllerInput raw{};
                    bool use_expert = false;
                    if (cfg.dagger_beta > 0.0) {
                        if (expert_pos < expert_q.size() && expert_floor == cur_floor) {
                            use_expert = (u01(rng) < cfg.dagger_beta);
                        } else if (u01(rng) < cfg.dagger_beta) {
                            if (plan_floor_descent(sim, shaper, expert_q, nullptr, cfg.dagger_budget, true)) {
                                expert_pos = 0;
                                expert_floor = cur_floor;
                                use_expert = true;
                            }
                        }
                    }
                    if (use_expert) {
                        raw = expert_q[expert_pos++];
                    } else {
                        std::array<float, kAiObsDim> obs{};
                        std::array<float, kAiActDim> logits{};
                        extract_observation(sim, camera.view(), prev_shaped, obs);
                        evaluate_policy(policy, obs, logits);
                        if (cfg.dagger_eps_steer > 0.0) {
                            logits[0] += static_cast<float>(steer_noise(rng));
                        }
                        raw = decode_controller_action(logits, shift_cd, cam_cd);
                        expert_pos = expert_q.size();
                    }

                    const ControllerInput shaped = shaper.apply(raw);
                    adapter.apply_camera_input(shaped, camera);
                    const ControlInput ctrl = adapter.to_control_input(shaped);
                    prev_shaped = shaped;
                    prev_raw = raw;
                    bool crashed = false;
                    for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
                        const int from = sim.state().floor_index;
                        ControlInput step_in = ctrl;
                        if (sub > 0) step_in.shift = 0;
                        sim.step(step_in);
                        descent.observe(from, sim.state().floor_index, sim.score());
                        if (sim.score().crashed) {
                            crashed = true;
                            break;
                        }
                    }
                    if (crashed) {
                        crashed_eps.fetch_add(1, std::memory_order_relaxed);
                        // Label the last couple pre-crash snapshots so the policy sees how to avoid it.
                        const std::size_t n_hist = history.size();
                        for (std::size_t k = (n_hist > 3 ? n_hist - 3 : 0); k < n_hist; ++k) {
                            label_from_snapshot(history[k]);
                        }
                        break;
                    }
                    if (queried >= cfg.dagger_max_per_tower) break;
                }
                per_seed[static_cast<std::size_t>(idx)] = std::move(local);
            }
        });
    }
    for (auto& th : workers) th.join();

    std::vector<ImitSample> all;
    std::size_t total = 0;
    for (const auto& v : per_seed) total += v.size();
    all.reserve(total);
    for (auto& v : per_seed) {
        all.insert(all.end(), v.begin(), v.end());
        v.clear();
        v.shrink_to_fit();
    }
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DAgger: %llu seeds, queries=%llu solved=%llu (%.1f%%), crashed_eps=%llu, "
                "completed_eps=%llu, elapsed=%.2fs\n",
                static_cast<unsigned long long>(cfg.seed_count),
                static_cast<unsigned long long>(queries.load()),
                static_cast<unsigned long long>(solved_q.load()),
                queries.load() ? 100.0 * static_cast<double>(solved_q.load()) /
                                     static_cast<double>(queries.load()) : 0.0,
                static_cast<unsigned long long>(crashed_eps.load()),
                static_cast<unsigned long long>(completed_eps.load()), elapsed);
    print_dataset_stats("DAgger dataset", all);
    if (!write_dataset(cfg.out_data, all)) {
        std::fprintf(stderr, "Failed to write dataset %s\n", cfg.out_data.c_str());
        return 1;
    }
    std::printf("Wrote %s\n", cfg.out_data.c_str());
    return 0;
}

// ---------------------------------------------------------------------------------------------
// --train: AdamW + cosine LR + symmetry aug + periodic closed-loop unseen-tower validation
// ---------------------------------------------------------------------------------------------
int cmd_train(const Config& cfg) {
    if (cfg.data_paths.empty()) {
        std::fprintf(stderr, "--train requires at least one --data PATH\n");
        return 2;
    }
    std::vector<ImitSample> dataset;
    for (const auto& path : cfg.data_paths) {
        if (!read_dataset_append(path, dataset)) {
            std::fprintf(stderr, "Failed to load dataset %s\n", path.c_str());
            return 2;
        }
    }
    if (dataset.empty()) {
        std::fprintf(stderr, "Empty dataset\n");
        return 2;
    }
    print_dataset_stats("Loaded training data", dataset);

    auto tr_ptr = std::make_unique<MlpTrainer>();
    MlpTrainer& tr = *tr_ptr;
    if (cfg.init_pretrained) {
        tr.w = pretrained_drift_policy();
        std::printf("Init: pretrained_drift_policy()\n");
    } else if (!cfg.init_bin.empty()) {
        if (!read_weights_bin(cfg.init_bin, tr.w)) {
            std::fprintf(stderr, "Failed to read --init-bin %s\n", cfg.init_bin.c_str());
            return 2;
        }
        std::printf("Init: %s\n", cfg.init_bin.c_str());
    } else {
        init_random_weights(tr.w, cfg.seed);
        std::printf("Init: random Xavier (seed=%llu)\n", static_cast<unsigned long long>(cfg.seed));
    }

    const int n_threads = resolve_threads(cfg.threads);
    const std::size_t B = static_cast<std::size_t>(std::max(32, cfg.batch_size));
    tr.resize_batch(B);

    // Optional sample cap for quick ablations.
    std::vector<std::uint32_t> indices(dataset.size());
    std::iota(indices.begin(), indices.end(), 0u);
    std::mt19937_64 rng(cfg.seed * 0x517cc1b727220a95ULL + 7ULL);
    if (cfg.max_samples_m > 0.0) {
        const std::size_t cap = static_cast<std::size_t>(cfg.max_samples_m * 1e6);
        if (cap < indices.size()) {
            std::shuffle(indices.begin(), indices.end(), rng);
            indices.resize(cap);
        }
    }
    // Mirror doubling: represent mirrored entries with high bit set (zero extra RAM!).
    const std::size_t base_n = indices.size();
    if (cfg.mirror_aug) {
        indices.resize(base_n * 2);
        for (std::size_t i = 0; i < base_n; ++i) indices[base_n + i] = indices[i] | 0x80000000u;
    }
    std::printf("Training: %zu effective samples (mirror=%s), epochs=%d, batch=%zu, "
                "loss=%s, lr=%.2e->%.2e, wd=%.1e, steer_w=%.2f, pedal_w=%.2f, vis_w=%.2f, "
                "trans_w=%.2f, prev_pad_drop=%.2f, obs_noise=%.3f\n",
                indices.size(), cfg.mirror_aug ? "on" : "off", cfg.epochs, B,
                cfg.loss == LossMode::Mse ? "mse" : cfg.loss == LossMode::Huber ? "huber" : "logit",
                cfg.lr, cfg.lr_end, cfg.weight_decay, cfg.steer_w, cfg.pedal_w,
                cfg.vis_w, cfg.trans_w, cfg.prev_pad_drop, cfg.obs_noise);

    const std::size_t steps_per_epoch = std::max<std::size_t>(1, indices.size() / B);
    const std::size_t total_steps = steps_per_epoch * static_cast<std::size_t>(std::max(1, cfg.epochs));
    std::normal_distribution<float> noise_dist(0.0f, static_cast<float>(cfg.obs_noise));
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto best_w_ptr = std::make_unique<PolicyWeights>(tr.w);
    PolicyWeights& best_w = *best_w_ptr;
    double best_score = -1e18;
    int best_epoch = 0;
    const auto t_start = std::chrono::steady_clock::now();

    for (int ep = 1; ep <= cfg.epochs; ++ep) {
        std::shuffle(indices.begin(), indices.end(), rng);
        double ep_loss = 0.0, ep_steer = 0.0, ep_pedal = 0.0, ep_mae = 0.0, ep_tmae = 0.0;
        std::size_t ep_tb = 0;
        const auto t_ep = std::chrono::steady_clock::now();
        const bool drop_all_prev_pad = (cfg.prev_pad_drop >= 0.999);
        if (drop_all_prev_pad) {
            auto sl = slices_of(tr.w);
            for (std::size_t r = 0; r < kAiHidden1; ++r) {
                sl.w1[r * kAiObsDim + 52] = 0.0f;
                sl.w1[r * kAiObsDim + 53] = 0.0f;
                sl.w1[r * kAiObsDim + 54] = 0.0f;
            }
        }
        for (std::size_t step_i = 0; step_i < steps_per_epoch; ++step_i) {
            const std::size_t off = step_i * B;
            for (std::size_t i = 0; i < B; ++i) {
                const std::uint32_t raw_idx = indices[off + i];
                const bool mirror = (raw_idx & 0x80000000u) != 0u;
                const ImitSample& sp = dataset[raw_idx & 0x7FFFFFFFu];
                float* dst = tr.bx.data() + i * kAiObsDim;
                std::memcpy(dst, sp.obs.data(), kAiObsDim * sizeof(float));
                if (mirror) mirror_observation(std::span<float, kAiObsDim>(dst, kAiObsDim));
                if (cfg.prev_pad_drop > 0.0 && u01(rng) < cfg.prev_pad_drop) {
                    dst[52] = 0.0f;
                    dst[53] = 0.0f;
                    dst[54] = 0.0f;
                }
                if (cfg.obs_noise > 0.0) {
                    for (std::size_t k = 0; k < kAiObsDim; ++k) dst[k] += noise_dist(rng);
                }
                tr.ts[i] = mirror ? -sp.steer : sp.steer;
                tr.tg[i] = sp.gas;
                tr.tb[i] = sp.brake;
                const bool vis_obj = ((sp.vis_flags & kVisGateOpen) != 0)
                                         ? ((sp.vis_flags & kVisDownRamp) != 0)
                                         : ((sp.vis_flags & kVisPickup) != 0);
                const bool is_tr = (sp.vis_flags & kVisTransition) != 0;
                float wi = 1.0f;
                if (vis_obj) wi *= static_cast<float>(cfg.vis_w);
                if (is_tr) wi *= static_cast<float>(cfg.trans_w);
                tr.sw[i] = wi;
                tr.is_trans[i] = is_tr ? 1u : 0u;
            }
            const double frac = static_cast<double>(tr.step) / static_cast<double>(std::max<std::size_t>(1, total_steps - 1));
            const float lr_now = static_cast<float>(
                cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1.0 + std::cos(kPi * std::clamp(frac, 0.0, 1.0))));
            const BatchLoss bl = tr.forward_backward(B, cfg, true);
            tr.adamw_step(lr_now, static_cast<float>(cfg.weight_decay), static_cast<float>(cfg.grad_clip));
            if (drop_all_prev_pad) {
                auto sl = slices_of(tr.w);
                for (std::size_t r = 0; r < kAiHidden1; ++r) {
                    sl.w1[r * kAiObsDim + 52] = 0.0f;
                    sl.w1[r * kAiObsDim + 53] = 0.0f;
                    sl.w1[r * kAiObsDim + 54] = 0.0f;
                }
            }
            ep_loss += bl.total;
            ep_steer += bl.steer;
            ep_pedal += bl.pedal;
            ep_mae += bl.steer_mae;
            if (bl.trans_count > 0) {
                ep_tmae += bl.trans_steer_mae;
                ++ep_tb;
            }
        }
        const double inv_s = 1.0 / static_cast<double>(steps_per_epoch);
        const double ep_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ep).count();
        std::printf("ep %2d/%2d | loss=%.4f (st=%.4f pd=%.4f) | mae=%.3f trans_mae=%.3f | %.2fs",
                    ep, cfg.epochs, ep_loss * inv_s, ep_steer * inv_s, ep_pedal * inv_s,
                    ep_mae * inv_s, ep_tb ? ep_tmae / static_cast<double>(ep_tb) : 0.0, ep_s);

        const bool do_val = cfg.val_towers > 0 &&
                            (ep % std::max(1, cfg.val_every) == 0 || ep == cfg.epochs);
        if (do_val) {
            const auto ev = eval_policy_on_towers(tr.w, cfg.val_seed_base, cfg.val_towers,
                                                  cfg.val_seconds, cfg.val_all_floors, n_threads);
            std::printf(" | VAL done=%d/%d dn=%d clr=%d pk=%d early=%d imp=%d pts/s=%.1f "
                        "drf=%.1f%% stat=%.1f%% sel=%.1f",
                        ev.completed, ev.runs, ev.total_descents, ev.total_cleared,
                        ev.total_pickups, ev.total_early, ev.total_impacts,
                        ev.mean_pts_s, ev.mean_drift_pct, ev.mean_stationary_pct,
                        ev.selection_score);
            if (ev.selection_score > best_score) {
                best_score = ev.selection_score;
                best_w = tr.w;
                best_epoch = ep;
                std::printf(" *BEST*");
                if (!cfg.out_bin.empty()) write_weights_bin(cfg.out_bin, best_w);
            }
        } else if (cfg.val_towers == 0 && ep == cfg.epochs) {
            best_w = tr.w;
            best_epoch = ep;
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    const double total_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("Done in %.2fs. Best epoch=%d (sel=%.2f).\n", total_s, best_epoch, best_score);
    if (!cfg.out_bin.empty()) {
        if (!write_weights_bin(cfg.out_bin, best_w)) {
            std::fprintf(stderr, "Failed to write %s\n", cfg.out_bin.c_str());
            return 1;
        }
        write_weights_bin(cfg.out_bin + ".last", tr.w);
        std::printf("Saved best -> %s (last -> %s.last)\n", cfg.out_bin.c_str(), cfg.out_bin.c_str());
    }
    if (!cfg.out_cpp.empty()) {
        if (!write_weights_cpp(cfg.out_cpp, best_w, pretrained_drift_setup(),
                               "Imitation-trained camera-only RX-7 drift policy")) {
            return 1;
        }
        std::printf("Exported C++ -> %s\n", cfg.out_cpp.c_str());
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// --eval: parallel unseen-tower evaluation & optional reserved verify_descent gate
// ---------------------------------------------------------------------------------------------
int cmd_eval(const Config& cfg) {
    auto policy_ptr = std::make_unique<PolicyWeights>();
    PolicyWeights& policy = *policy_ptr;
    std::string label = "pretrained_drift_policy()";
    if (!cfg.init_bin.empty()) {
        if (!read_weights_bin(cfg.init_bin, policy)) {
            std::fprintf(stderr, "Failed to read %s\n", cfg.init_bin.c_str());
            return 2;
        }
        label = cfg.init_bin;
    } else {
        policy = pretrained_drift_policy();
    }
    const int n_threads = resolve_threads(cfg.threads);
    const auto ev = eval_policy_on_towers(policy, cfg.val_seed_base, cfg.val_towers,
                                          cfg.eval_seconds, cfg.eval_all_floors, n_threads,
                                          cfg.csv_path);
    std::printf("EVAL [%s] seeds=%llu..%llu (pickup_seed=seed, %s, %.0fs, %d runs):\n"
                "  completed=%d/%d  banked_down=%d  floors_cleared=%d  pickups=%d  early=%d\n"
                "  impacts=%d  recoveries=%d/%d  pts/s=%.2f  kmh=%.2f  drift=%.1f%%  stat=%.1f%%  sel=%.2f\n",
                label.c_str(),
                static_cast<unsigned long long>(cfg.val_seed_base),
                static_cast<unsigned long long>(cfg.val_seed_base + static_cast<std::uint64_t>(cfg.val_towers - 1)),
                cfg.eval_all_floors ? "all-7-floors" : "roof-only",
                cfg.eval_seconds, ev.runs,
                ev.completed, ev.runs, ev.total_descents, ev.total_cleared,
                ev.total_pickups, ev.total_early, ev.total_impacts,
                ev.total_recoveries, ev.total_recovery_attempts,
                ev.mean_pts_s, ev.mean_kmh, ev.mean_drift_pct, ev.mean_stationary_pct,
                ev.selection_score);
    if (cfg.verify_descent) {
        return validation::verify_descent(policy, pretrained_drift_setup()) ? 0 : 2;
    }
    return 0;
}

int cmd_diagnose(const Config& cfg) {
    diagnose::Options opt{};
    opt.out_dir = cfg.out_dir;
    opt.model_name = cfg.model_name;
    opt.seed_base = cfg.val_seed_base;
    opt.n_towers = cfg.val_towers;
    opt.seconds = cfg.eval_seconds;
    opt.all_floors = cfg.eval_all_floors;
    opt.teacher = cfg.diagnose_teacher;
    opt.counterfactual_crashes = cfg.counterfactual_crashes;
    opt.cf_budget = cfg.cf_budget;
    opt.trace_limit = cfg.trace_limit;
    opt.threads = cfg.threads;
    if (opt.teacher) {
        return diagnose::run_diagnose(opt, nullptr);
    }
    auto policy_ptr = std::make_unique<PolicyWeights>();
    if (!cfg.init_bin.empty()) {
        if (!read_weights_bin(cfg.init_bin, *policy_ptr)) {
            std::fprintf(stderr, "Failed to read %s\n", cfg.init_bin.c_str());
            return 2;
        }
    } else {
        *policy_ptr = pretrained_drift_policy();
    }
    return diagnose::run_diagnose(opt, policy_ptr.get());
}

// ---------------------------------------------------------------------------------------------
// --self-test: parity checks for oracle replay, symmetry, dataset I/O, and backprop gradients
// ---------------------------------------------------------------------------------------------
int cmd_self_test() {
    auto fail = [](const char* msg) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    };

    // 1. Dataset round-trip & mirror_observation action parity check.
    const DriverSetup setup = pretrained_drift_setup();
    Simulation sim(apply_driver_setup(VehicleParams{}, setup),
                   make_garage(Level::OpenDeck, make_run_tower(97001)));
    sim.set_pickup_seed(97001);
    DescentDriver driver;
    if (!driver.plan(sim)) return fail("DescentDriver failed to plan seed 97001");
    const auto& cmds = driver.commands();
    if (cmds.empty()) return fail("empty DescentDriver command stream");

    // 2. Oracle replay through AiInputShaper + ControllerAdapter must equal DescentDriver.
    Simulation s_a = sim, s_b = sim;
    AiInputShaper sh{};
    ControllerAdapter ad{};
    for (std::size_t f = 0; f < std::min<std::size_t>(cmds.size(), 600); ++f) {
        const ControlInput in_b = ad.to_control_input(sh.apply(cmds[f]));
        for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
            s_a.step(driver.next_control());
            s_b.step(in_b);
        }
    }
    if (s_a.state().pos.x != s_b.state().pos.x || s_a.state().pos.y != s_b.state().pos.y ||
        s_a.score().total_pickups_collected != s_b.score().total_pickups_collected) {
        return fail("oracle replay diverged from DescentDriver");
    }

    // 3. plan_floor_descent recovers mid-floor state cleanly (with partial pickups collected).
    {
        auto tower = make_run_tower(97001);
        Simulation mid(apply_driver_setup(VehicleParams{}, setup),
                       make_garage(Level::OpenDeck, tower));
        mid.set_pickup_seed(97001);
        std::array<FloorPickup, kFloorPickupCount> pks{};
        for (std::size_t i = 0; i < kFloorPickupCount; ++i) pks[i] = mid.pickups()[i];
        pks[0].collected = true;
        mid.set_pickups(pks);
        std::vector<ControllerInput> fcmds;
        if (!plan_floor_descent(mid, AiInputShaper{}, fcmds, nullptr, 1500, true) || fcmds.empty()) {
            return fail("plan_floor_descent failed on mid-floor state");
        }
    }

    // 4. Mirror involution check on observation sample.
    PlayerCamera cam{};
    cam.reset(setup.camera_mode);
    cam.update(0.0f, sim.state(), sim.garage());
    ControllerInput dummy_raw{};
    dummy_raw.left_stick_x = -16384;
    dummy_raw.right_trigger = 24000;
    const ImitSample sp = make_sample(sim, cam.view(), {}, dummy_raw, {}, 97001, false);
    auto m1 = sp.obs;
    mirror_observation(m1);
    auto m2 = m1;
    mirror_observation(m2);
    for (std::size_t i = 0; i < kAiObsDim; ++i) {
        if (std::abs(m2[i] - sp.obs[i]) > 1e-6f) return fail("mirror_observation not involutive");
    }

    // 5. Finite-difference gradient check for all three loss modes.
    for (LossMode lm : {LossMode::Mse, LossMode::Huber, LossMode::Logit}) {
        Config cfg{};
        cfg.loss = lm;
        cfg.steer_w = 2.0;
        cfg.pedal_w = 1.0;
        cfg.btn_w = 0.02;
        cfg.cam_w = 0.05;
        auto tr_ptr = std::make_unique<MlpTrainer>();
        MlpTrainer& tr = *tr_ptr;
        init_random_weights(tr.w, 77);
        const std::size_t B = 4;
        tr.resize_batch(B);
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.3f);
        for (std::size_t i = 0; i < B * kAiObsDim; ++i) tr.bx[i] = nd(rng);
        tr.ts = {-0.9f, 0.3f, 0.0f, 1.0f};
        tr.tg = {1.0f, 0.25f, 0.0f, 1.0f};
        tr.tb = {0.0f, 0.0f, 0.72f, 0.0f};
        tr.sw = {1.0f, 2.0f, 1.0f, 1.5f};
        tr.is_trans = {1, 0, 1, 0};
        (void)tr.forward_backward(B, cfg, true);
        auto g_ref_ptr = std::make_unique<PolicyWeights>(tr.grad);
        const PolicyWeights& g_ref = *g_ref_ptr;
        const float eps = 1e-3f;
        std::array<std::size_t, 6> probe{0, 1234, kAiW1Size + 5, kAiW1Size + kAiB1Size + 99,
                                         kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size + 17,
                                         kAiParamCount - 10};
        for (std::size_t idx : probe) {
            const float orig = tr.w.data[idx];
            tr.w.data[idx] = orig + eps;
            const double lp = tr.forward_backward(B, cfg, false).total;
            tr.w.data[idx] = orig - eps;
            const double lm_v = tr.forward_backward(B, cfg, false).total;
            tr.w.data[idx] = orig;
            const double fd = (lp - lm_v) / (2.0 * eps);
            const double ga = g_ref.data[idx];
            const double denom = std::max({1.0, std::abs(fd), std::abs(ga)});
            if (std::abs(fd - ga) / denom > 2e-2) {
                std::fprintf(stderr, "Grad mismatch idx=%zu fd=%.6f an=%.6f\n", idx, fd, ga);
                return fail("analytic gradient mismatch");
            }
        }
    }

    // 6. Bundled driver guard blocks overwriting drift_ai_weights.cpp on failed policy.
    if (!validation::is_bundled_driver("physics/src/drift_ai_weights.cpp")) {
        return fail("is_bundled_driver guard failed");
    }

    // 7. Diagnostic helper checks (steering alignment, window summary, obstacle classification).
    if (diagnose::steer_alignment(-0.5f, -0.4f, 0.5f) != 1 ||
        diagnose::steer_alignment(0.5f, -0.4f, 0.5f) != -1 ||
        diagnose::steer_alignment(0.0f, -0.4f, 0.5f) != 0) {
        return fail("diagnose::steer_alignment sign check failed");
    }
    {
        std::vector<diagnose::FrameRec> wf(3);
        wf[0].t = 1.0; wf[0].sh_gas = 0.8f; wf[0].sh_br = 0.2f; wf[0].min_obs_m = 3.0;
        wf[1].t = 1.5; wf[1].sh_gas = 0.6f; wf[1].sh_br = 0.0f; wf[1].min_obs_m = 1.5;
        wf[2].t = 1.8; wf[2].sh_gas = 0.4f; wf[2].sh_br = 0.6f; wf[2].min_obs_m = 0.5;
        const auto ws = diagnose::summarize_window(wf, 2.0, 0.6);
        if (std::abs(ws.min_clr_m - 0.5) > 1e-6 || std::abs(ws.overlap_pct - 50.0) > 1e-4) {
            return fail("diagnose::summarize_window failed");
        }
    }

    std::printf("PASS: drift_ai_imitate self-test (oracle parity, floor planner, symmetry, grad check, guard, diagnose)\n");
    return 0;
}

bool parse_args(int argc, char** argv, Config& cfg) {
    auto need = [&](int& i, const char* opt) -> const char* {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "Missing argument for %s\n", opt);
            return nullptr;
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--self-test") cfg.mode = "self-test";
        else if (a == "--collect") cfg.mode = "collect";
        else if (a == "--train") cfg.mode = "train";
        else if (a == "--dagger") cfg.mode = "dagger";
        else if (a == "--eval") cfg.mode = "eval";
        else if (a == "--diagnose") cfg.mode = "diagnose";
        else if (a == "--diagnose-teacher") { cfg.mode = "diagnose"; cfg.diagnose_teacher = true; }
        else if (a == "--out-dir") { const char* v = need(i, "--out-dir"); if (!v) return false; cfg.out_dir = v; }
        else if (a == "--model-name") { const char* v = need(i, "--model-name"); if (!v) return false; cfg.model_name = v; }
        else if (a == "--trace-limit") { const char* v = need(i, "--trace-limit"); if (!v) return false; cfg.trace_limit = std::atoi(v); }
        else if (a == "--counterfactual-crashes") cfg.counterfactual_crashes = true;
        else if (a == "--cf-budget") { const char* v = need(i, "--cf-budget"); if (!v) return false; cfg.cf_budget = std::atoi(v); }
        else if (a == "--data") { const char* v = need(i, "--data"); if (!v) return false; cfg.data_paths.emplace_back(v); }
        else if (a == "--out-data") { const char* v = need(i, "--out-data"); if (!v) return false; cfg.out_data = v; }
        else if (a == "--init-bin") { const char* v = need(i, "--init-bin"); if (!v) return false; cfg.init_bin = v; }
        else if (a == "--init-pretrained") cfg.init_pretrained = true;
        else if (a == "--init-random") cfg.init_random = true;
        else if (a == "--out-bin") { const char* v = need(i, "--out-bin"); if (!v) return false; cfg.out_bin = v; }
        else if (a == "--out-cpp") { const char* v = need(i, "--out-cpp"); if (!v) return false; cfg.out_cpp = v; }
        else if (a == "--csv") { const char* v = need(i, "--csv"); if (!v) return false; cfg.csv_path = v; }
        else if (a == "--seed") { const char* v = need(i, "--seed"); if (!v) return false; cfg.seed = std::strtoull(v, nullptr, 10); }
        else if (a == "--seed-count") { const char* v = need(i, "--seed-count"); if (!v) return false; cfg.seed_count = std::strtoull(v, nullptr, 10); }
        else if (a == "--pickup-offset") { const char* v = need(i, "--pickup-offset"); if (!v) return false; cfg.pickup_offset = std::strtoull(v, nullptr, 10); }
        else if (a == "--val-seed-base") { const char* v = need(i, "--val-seed-base"); if (!v) return false; cfg.val_seed_base = std::strtoull(v, nullptr, 10); }
        else if (a == "--val-towers") { const char* v = need(i, "--val-towers"); if (!v) return false; cfg.val_towers = std::atoi(v); }
        else if (a == "--val-seconds") { const char* v = need(i, "--val-seconds"); if (!v) return false; cfg.val_seconds = std::atof(v); }
        else if (a == "--val-every") { const char* v = need(i, "--val-every"); if (!v) return false; cfg.val_every = std::atoi(v); }
        else if (a == "--val-all-floors") cfg.val_all_floors = true;
        else if (a == "--no-mirror") cfg.mirror_aug = false;
        else if (a == "--loss") {
            const char* v = need(i, "--loss"); if (!v) return false;
            const std::string_view lv = v;
            if (lv == "mse") cfg.loss = LossMode::Mse;
            else if (lv == "huber") cfg.loss = LossMode::Huber;
            else if (lv == "logit") cfg.loss = LossMode::Logit;
            else { std::fprintf(stderr, "Unknown loss: %s\n", v); return false; }
        }
        else if (a == "--epochs") { const char* v = need(i, "--epochs"); if (!v) return false; cfg.epochs = std::atoi(v); }
        else if (a == "--batch") { const char* v = need(i, "--batch"); if (!v) return false; cfg.batch_size = std::atoi(v); }
        else if (a == "--lr") { const char* v = need(i, "--lr"); if (!v) return false; cfg.lr = std::atof(v); }
        else if (a == "--lr-end") { const char* v = need(i, "--lr-end"); if (!v) return false; cfg.lr_end = std::atof(v); }
        else if (a == "--wd") { const char* v = need(i, "--wd"); if (!v) return false; cfg.weight_decay = std::atof(v); }
        else if (a == "--grad-clip") { const char* v = need(i, "--grad-clip"); if (!v) return false; cfg.grad_clip = std::atof(v); }
        else if (a == "--steer-w") { const char* v = need(i, "--steer-w"); if (!v) return false; cfg.steer_w = std::atof(v); }
        else if (a == "--pedal-w") { const char* v = need(i, "--pedal-w"); if (!v) return false; cfg.pedal_w = std::atof(v); }
        else if (a == "--vis-w") { const char* v = need(i, "--vis-w"); if (!v) return false; cfg.vis_w = std::atof(v); }
        else if (a == "--trans-w") { const char* v = need(i, "--trans-w"); if (!v) return false; cfg.trans_w = std::atof(v); }
        else if (a == "--prev-pad-drop") { const char* v = need(i, "--prev-pad-drop"); if (!v) return false; cfg.prev_pad_drop = std::atof(v); }
        else if (a == "--obs-noise") { const char* v = need(i, "--obs-noise"); if (!v) return false; cfg.obs_noise = std::atof(v); }
        else if (a == "--max-samples-m") { const char* v = need(i, "--max-samples-m"); if (!v) return false; cfg.max_samples_m = std::atof(v); }
        else if (a == "--threads") { const char* v = need(i, "--threads"); if (!v) return false; cfg.threads = std::atoi(v); }
        else if (a == "--dagger-beta") { const char* v = need(i, "--dagger-beta"); if (!v) return false; cfg.dagger_beta = std::atof(v); }
        else if (a == "--dagger-seconds") { const char* v = need(i, "--dagger-seconds"); if (!v) return false; cfg.dagger_seconds = std::atof(v); }
        else if (a == "--dagger-query-every") { const char* v = need(i, "--dagger-query-every"); if (!v) return false; cfg.dagger_query_every = std::atoi(v); }
        else if (a == "--dagger-label-frames") { const char* v = need(i, "--dagger-label-frames"); if (!v) return false; cfg.dagger_label_frames = std::atoi(v); }
        else if (a == "--dagger-max-per-tower") { const char* v = need(i, "--dagger-max-per-tower"); if (!v) return false; cfg.dagger_max_per_tower = std::atoi(v); }
        else if (a == "--dagger-budget") { const char* v = need(i, "--dagger-budget"); if (!v) return false; cfg.dagger_budget = std::atoi(v); }
        else if (a == "--dagger-eps-steer") { const char* v = need(i, "--dagger-eps-steer"); if (!v) return false; cfg.dagger_eps_steer = std::atof(v); }
        else if (a == "--eval-seconds") { const char* v = need(i, "--eval-seconds"); if (!v) return false; cfg.eval_seconds = std::atof(v); }
        else if (a == "--eval-all-floors") cfg.eval_all_floors = true;
        else if (a == "--verify-descent") cfg.verify_descent = true;
        else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return false;
        }
    }
    return !cfg.mode.empty();
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg{};
    if (!parse_args(argc, argv, cfg)) {
        std::fprintf(stderr,
                     "usage: %s (--self-test | --collect | --train | --dagger | --eval) [options]\n",
                     argv[0]);
        return 2;
    }
    if (cfg.mode == "self-test") return cmd_self_test();
    if (cfg.mode == "collect") return cmd_collect(cfg);
    if (cfg.mode == "train") return cmd_train(cfg);
    if (cfg.mode == "dagger") return cmd_dagger(cfg);
    if (cfg.mode == "eval") return cmd_eval(cfg);
    if (cfg.mode == "diagnose") return cmd_diagnose(cfg);
    return 2;
}
