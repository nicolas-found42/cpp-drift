#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "drift/drift_ai.hpp"

namespace drift::gpu {

inline constexpr std::size_t kObsDim = kAiObsDim;          // 256 (4 x 64)
inline constexpr std::size_t kActH1 = kAiHidden1;          // 384 (6 x 64)
inline constexpr std::size_t kActH2 = kAiHidden2;          // 256 (4 x 64)
inline constexpr std::size_t kActOut = kAiActDim;          // 10
inline constexpr std::size_t kActOutPad = 16;              // compact 16-col tile for MPP matmul2d
inline constexpr std::size_t kContActs = 5;                // steer, gas, brake, cam_x, cam_y

inline constexpr std::size_t kCritObsDim = 320;            // 256 ego + 64 privileged
inline constexpr std::size_t kPrivDim = 64;                // privileged-only tail [256..319]
inline constexpr std::size_t kCritInPad = 384;             // 320 crit + 10 act + 54 pad (6 x 64)
inline constexpr std::size_t kCritH1 = 256;                // 4 x 64 (lean HL-Gauss+LN+SiLU critic)
inline constexpr std::size_t kCritH2 = 256;                // 4 x 64
inline constexpr std::size_t kNumBins = 31;                // 31-bin Symlog HL-Gauss [-4, +9]
inline constexpr std::size_t kBinPad = 32;                 // compact 32-col tile for MPP matmul2d
inline constexpr float kHlMin = -4.0f;
inline constexpr float kHlMax = 9.0f;

// Packed per-step action struct matching CPU SampledAction layout for zero-copy GPU PPO.
struct GpuPpoAction {
    float z[kContActs]{};
    float log_prob{0.0f};
    std::uint8_t btn_a{0};
    std::uint8_t btn_x{0};
    std::uint8_t shift_cat{0};
    std::uint8_t btn_y{0};
    std::uint32_t pad{0};
};

struct GpuPpoConfig {
    int total_steps{16384};
    int n_envs{1024};
    int horizon{16};
    int epochs{3};
    int batch_size{4096};
    float lr_actor{5e-4f};
    float lr_critic{1e-3f};
    float clip_eps{0.20f};
    float ent_coef{0.008f};
    float vf_coef{0.50f};
    float max_grad_norm{0.5f};
    float caps_steer{0.03f};
    float caps_pedal{0.008f};
    float target_kl{0.015f};
    float weight_decay{1e-4f};
    bool train_actor{true};
    bool symmetry_aug{false};
    bool allow_shift{false};
    bool allow_cam_switch{false};
    std::uint64_t seed{1};
};

struct GpuPpoStats {
    double mean_kl{0.0};
    double mean_ent{0.0};
    double mean_clip{0.0};
    double mean_vloss{0.0};
    double mean_ag_norm{0.0};
    double mean_cg_norm{0.0};
    int grad_updates{0};
    bool kl_early_stopped{false};
};

struct GpuFastSacConfig {
    int replay_size{0};
    int num_critic_updates{8};
    int policy_delay{2};
    int batch_size{4096};
    float lr_actor{3e-4f};
    float lr_critic{3e-4f};
    float lr_alpha{3e-4f};
    float tau{0.02f};
    float target_entropy{-2.5f};
    float max_grad_norm{1.0f};
    float weight_decay{1e-4f};
    float smooth_steer{0.18f};
    float smooth_pedal{0.04f};
    float smooth_cam{0.08f};
    float gumbel_tau{0.50f};
    bool symmetry_aug{true};
    bool allow_shift{false};
    bool allow_cam_switch{false};
    std::uint64_t seed{1};
};

struct GpuFastSacStats {
    double critic_loss{0.0};
    double actor_q_sym{0.0};
    double mean_ent{0.0};
    double alpha{0.005};
    double q_mean_raw{0.0};
    double ag_norm{0.0};
    double cg_norm{0.0};
};

enum class MetalTrainMode : std::uint8_t {
    Ppo = 0,       // allocates only on-policy PPO critic, CPU-rollout and SGD buffers
    FastSac = 1,   // allocates only twin Q critics, replay ring and FastSAC scratch
    Both = 2,      // allocates both tracks (self-test / compatibility)
    GpuSimPpo = 3, // 100% GPU-resident RX-7 sim + obs + GAE + exact on-policy single-CB PPO!
};

struct GpuSimInitConfig {
    std::shared_ptr<const ParkingTower> tower;
    unsigned layouts{1};
    unsigned ane_every{};
    bool ane_optional{};
    DriverSetup setup{};
    int train_mode{1};  // 0=Tokyo, 1=All, 2=Hybrid, 3=Skidpad
    int n_envs{768};
    int horizon{32};
    int max_steps{1800};
    bool use_curriculum{true};
    bool use_plr{true};
    bool allow_jitter{true};
    bool allow_shift{false};
    bool allow_cam_switch{false};
    bool skidpad_stage{false};
    bool descent_reward{false};
    bool descent_curriculum{false};
    bool drift_style{false};
    float jitter_pos{2.0f};
    float jitter_yaw{0.30f};
    float gamma{0.996f};
    float gae_lambda{0.95f};
    std::uint64_t seed{42};
};

struct GpuSimPpoResult {
    bool failed{};
    unsigned ane_batches{};
    int continued{}, escaped{};
    GpuPpoStats ppo{};
    double ev{0.0};
    double ret_mean{0.0};
    double ret_std{0.0};
    int crashes{0};
    int ramps{0};
    int floor_changes{0};
    int zz_flips{0};
    double zz_frac{0.0};
    double circ_frac{0.0};
    double drift_frac{0.0};
    double mean_kmh{0.0};
    double mean_beta{0.0};
    double steer_rms{0.0};
    double act_mean[4]{0.0, 0.0, 0.0, 0.0};
    double gpu_ms{0.0};
    std::array<float, kContActs> log_std{};
    std::array<float, kObsDim> obs_sum{};
    std::array<float, kObsDim> obs_sq{};
    std::uint64_t obs_stats_count{0};
};

// Apple Metal 4 Neural Accelerator GPU Trainer (zero-copy MTLResourceStorageModeShared).
// Supports BOTH Track A (Hyper-Batched GPU PPO + 51-bin Symlog HL-Gauss) AND Track B
// (Unified-Memory GPU FastSAC + Twin LayerNorm-SiLU HL-Gauss Critics + 2x Symmetry Replay).
class MetalTrainer {
public:
    MetalTrainer();
    ~MetalTrainer();
    MetalTrainer(const MetalTrainer&) = delete;
    MetalTrainer& operator=(const MetalTrainer&) = delete;

    static bool is_supported() noexcept;

    // ppo_slots is 1 for synchronous PPO and 2 for async PPO. CPU-only PPO rollouts can
    // disable the otherwise double-buffered rollout-inference allocations.
    bool init(int max_half_envs, int max_ppo_steps, int max_batch_size, int replay_capacity,
              std::uint64_t seed, MetalTrainMode mode = MetalTrainMode::Both,
              int ppo_slots = 2, bool allocate_rollout_infer = true);
    const char* device_name() const noexcept;
    std::size_t allocated_bytes() const noexcept;
    MetalTrainMode mode() const noexcept;

    // Upload/download FP32 actor master weights + log_std (automatically syncs BF16 shadows).
    void upload_actor(const PolicyWeights& w, const std::array<float, kContActs>& log_std);
    void download_actor(PolicyWeights& w, std::array<float, kContActs>& log_std) const;
    bool save_ppo_state(const std::string& path, const PolicyWeights& w,
                        const std::array<float, kContActs>& log_std) const;
    bool load_ppo_state(const std::string& path, PolicyWeights& w,
                        std::array<float, kContActs>& log_std,
                        float* out_obs_mean_256 = nullptr,
                        float* out_obs_inv_std_256 = nullptr);
    void sync_infer_weights();  // race-free snapshot of actor weights for async infer_q
    void reset_actor_optimizer();
    void reset_critics(std::uint64_t seed);

    // Upload symmetry-aware Welford observation normalization (mean[256], inv_std[256]).
    void upload_obs_norm(const float* mean_256, const float* inv_std_256);

    // Double-buffered zero-copy async rollout actor inference (Slot 0 & Slot 1).
    float* rollout_obs_ptr(int slot) noexcept;
    float* rollout_y_ptr(int slot) noexcept;
    void launch_actor_infer(int slot, int n_envs);
    void wait_actor_infer(int slot);

    // Track A: Double-buffered zero-copy time-major PPO rollout buffers (Slot 0 & Slot 1)
    // for 100% CPU-rollout <-> GPU-SGD async pipeline overlap!
    float* ppo_obs_ptr(int slot = 0) noexcept;       // [max_ppo_steps * 256]
    float* ppo_priv_ptr(int slot = 0) noexcept;      // [max_ppo_steps * 64]
    float* ppo_old_y_ptr(int slot = 0) noexcept;
    GpuPpoAction* ppo_act_ptr(int slot = 0) noexcept;
    float* ppo_adv_ptr(int slot = 0) noexcept;
    float* ppo_ret_ptr(int slot = 0) noexcept;
    std::uint8_t* ppo_next_valid_ptr(int slot = 0) noexcept;

    // Single-CB zero-memcpy critic eval directly over ppo_obs[slot] + ppo_priv[slot]!
    void eval_ppo_critic_rollout(int slot, int total_steps, float* out_raw_values);
    // Single-CB critic eval over arbitrary (obs[count*256], priv[count*64]) pairs (bootstrap/trunc).
    void eval_ppo_critic_pairs(const float* obs_256, const float* priv_64, int count,
                               float* out_raw_values);
    // Synchronous multi-epoch PPO (with per-epoch KL early-stop) and async single-CB pipelined PPO!
    GpuPpoStats run_ppo_epochs(int slot, const GpuPpoConfig& cfg);
    void launch_ppo_epochs(int slot, const GpuPpoConfig& cfg);
    GpuPpoStats wait_ppo_epochs();

    // Track B: Zero-copy unified-memory BF16 replay ring buffer & async/sync GPU FastSAC learner.
    int replay_capacity() const noexcept;
    std::uint16_t* replay_obs_bf16() noexcept;
    std::uint16_t* replay_priv_bf16() noexcept;
    std::uint16_t* replay_nobs_bf16() noexcept;
    std::uint16_t* replay_npriv_bf16() noexcept;
    float* replay_act() noexcept;             // [capacity * 10] executed action vector
    float* replay_rew() noexcept;             // [capacity] 3-step discounted reward
    float* replay_gamma_notdone() noexcept;   // [capacity] gamma^n * (1 - terminated)

    void set_fastsac_alpha(float alpha);
    float fastsac_alpha() const noexcept;
    void launch_fastsac_updates(const GpuFastSacConfig& cfg);
    GpuFastSacStats wait_fastsac_updates();

    // Track C: Metal simulation, optional Core ML inference and on-policy PPO
    bool ane_enabled() const;
    bool init_gpu_sim(const GpuSimInitConfig& sim_cfg);
    void reset_gpu_sim(bool skidpad_stage, std::uint64_t seed);
    void update_gpu_sim_plr(const float plr_probs[7]);
    GpuSimPpoResult run_gpu_sim_ppo_update(const GpuPpoConfig& cfg, bool collect_obs_stats);
    bool run_sim_parity_test();

    // Exact GPU-vs-CPU parity & gradient self-test.
    bool run_self_test();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Fast IEEE-754 FP32 <-> BF16 conversion helpers for CPU workers writing straight into shared replay.
inline std::uint16_t float_to_bf16(float x) noexcept {
    std::uint32_t u = 0;
    __builtin_memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_to_float(std::uint16_t b) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float x = 0.0f;
    __builtin_memcpy(&x, &u, 4);
    return x;
}

}  // namespace drift::gpu
