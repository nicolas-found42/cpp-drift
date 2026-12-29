// Headless, muted multi-threaded PPO + ES trainer for the RX-7 FD3S multi-floor drift AI.
// Implements the primary-source continuous-control RL architecture documented in
// docs/drift-ai-training-research.md, accelerated with:
//   - Zero-overhead persistent ThreadPool (eliminates per-minibatch OS thread churn)
//   - Apple Accelerate AMX batched BLAS (cblas_sgemm) + vForce (vvtanhf/vvexpf) with portable
//     cache-blocked SIMD fallback on Linux/Windows (zero extra CPU cores or RAM)
//   - Lockstep batched rollout inference + single-shot post-rollout Critic & symmetry batch eval
//   - Parallel 7-course deterministic evaluation
//   - True bidirectional KL-adaptive learning rate (Rudin et al., CoRL 2021) + fast critic lock-on
//   - L1-resident ego-centric actor (80 -> 128 -> 64 -> 7, 74.5 KB) with Welford RunningMeanStd
//     folded algebraically into (W1, b1) at export (0 extra runtime FLOPs)
//   - Asymmetric privileged critic (102 -> 192 -> 192 -> 1, LayerNorm + SiLU) trained on DreamerV3
//     symlog return targets / symexp decoding to handle 629x-3200x multi-floor chain bonuses
//   - Orthogonal QR initialization, Adam eps=1e-5, zero weight decay on log_std & biases,
//     per-minibatch advantage normalization, Schulman k3 target-KL early stopping
//   - Deterministic 2-point Gauss-Hermite squashed-Normal entropy + logit-saturation guard
//   - Exact PPO minibatch left-right symmetry data augmentation (Mittal et al., ICRA 2024)
//   - CAPS temporal action-smoothness regularization (Mysore et al., ICRA 2021)
//   - Stratified 50/20/25/5 mixed-scenario curriculum + Prioritized Level Replay (Jiang et al. 2021)
//   - Dual-layer JSONL telemetry stream (--log-jsonl) for real-time motorsport pit-wall TUI
//
// Zero SDL, zero audio, zero GPU dependencies; strictly legal 30 Hz 16-bit gamepad control.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef DRIFT_HAS_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define DRIFT_HAS_NEON 1
#endif

#include "drift/drift_ai.hpp"

namespace {

using namespace drift;

enum class TrainMode { Tokyo, All, Hybrid, Skidpad };

struct Config {
    TrainMode mode{TrainMode::All};
    int updates{1200};
    int envs{70};
    int horizon{128};
    int epochs{3};
    int batch_size{768};
    int threads{0};
    int eval_every{20};
    int pretrain_skidpad{-1};  // -1 = auto (fast ~1.8s motor-skill stage when training from scratch)
    double lr_start{8.0e-4};
    double lr_end{8.0e-5};
    double lr_max{1.2e-3};
    bool lr_explicit{false};
    double gamma{0.996};
    double gae_lambda{0.95};
    double clip_eps{0.2};
    double vf_coef{0.5};
    double ent_start{0.005};
    double ent_end{0.0004};
    double target_kl{0.014};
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
    bool symmetry_aug{false};
    bool curriculum{true};
    bool plr{true};
    bool init_pretrained{false};
    bool sym_distill{false};
    bool es_polish{false};
    bool self_test{false};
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

inline void cpu_pause() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// ---------------------------------------------------------------------------------------------
// Zero-Allocation Persistent ThreadPool with Per-Worker Selective Wakeups & User-Space Spin
// ---------------------------------------------------------------------------------------------
class ThreadPool {
public:
    explicit ThreadPool(int n_threads)
        : n_threads_(std::max(1, n_threads)),
          slots_(static_cast<std::size_t>(std::max(0, n_threads_ - 1))) {
        const int workers = n_threads_ - 1;
        threads_.reserve(static_cast<std::size_t>(workers));
        for (int i = 1; i <= workers; ++i) {
            threads_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        for (auto& sl : slots_) {
            {
                std::lock_guard<std::mutex> lk(sl.mu);
                sl.stop = true;
            }
            sl.gen.fetch_add(1, std::memory_order_seq_cst);
            sl.cv.notify_one();
        }
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const noexcept { return n_threads_; }

    // Runs fn(tid, begin, end) across active workers partitioning [0, count).
    template <typename Fn>
    void parallel_chunks(std::size_t count, Fn&& fn) {
        parallel_chunks_n(count, n_threads_, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void parallel_chunks_n(std::size_t count, int max_threads, Fn&& fn) {
        if (count == 0) return;
        const int active = std::min<int>({n_threads_, std::max(1, max_threads), static_cast<int>(count)});
        if (active <= 1) {
            fn(0, std::size_t{0}, count);
            return;
        }
        std::function<void(int)> task = [&](int tid) {
            if (tid >= active) return;
            const std::size_t base = count / static_cast<std::size_t>(active);
            const std::size_t rem = count % static_cast<std::size_t>(active);
            const std::size_t t_u = static_cast<std::size_t>(tid);
            const std::size_t b = t_u * base + std::min(t_u, rem);
            const std::size_t e = b + base + (t_u < rem ? 1u : 0u);
            if (b < e) fn(tid, b, e);
        };
        dispatch(task, active);
    }

    // Dynamic work-stealing loop: runs fn(tid, item_index) for every item in [0, count).
    template <typename Fn>
    void parallel_dynamic(std::size_t count, Fn&& fn) {
        if (count == 0) return;
        const int active = std::min<int>(n_threads_, static_cast<int>(count));
        if (active <= 1) {
            for (std::size_t i = 0; i < count; ++i) fn(0, i);
            return;
        }
        std::atomic<std::size_t> next_item{0};
        std::function<void(int)> task = [&](int tid) {
            if (tid >= active) return;
            while (true) {
                const std::size_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                fn(tid, idx);
            }
        };
        dispatch(task, active);
    }

private:
    struct alignas(64) WorkerSlot {
        std::atomic<std::uint64_t> gen{0};
        std::atomic<bool> sleeping{false};
        std::mutex mu;
        std::condition_variable cv;
        bool stop{false};
    };

    void dispatch(std::function<void(int)>& task, int active) {
        const int bg_workers = active - 1;
        task_ = &task;
        pending_.store(bg_workers, std::memory_order_release);
        // Lock-free Dekker wakeup: zero mutexes/syscalls across back-to-back minibatches!
        for (int i = 0; i < bg_workers; ++i) {
            auto& sl = slots_[static_cast<std::size_t>(i)];
            sl.gen.fetch_add(1, std::memory_order_seq_cst);
            if (sl.sleeping.load(std::memory_order_seq_cst)) {
                {
                    std::lock_guard<std::mutex> lk(sl.mu);
                }
                sl.cv.notify_one();
            }
        }
        // Main thread runs slot 0 directly.
        task(0);
        int spins = 0;
        while (pending_.load(std::memory_order_acquire) > 0) {
            if (++spins < 4000) {
                cpu_pause();
            } else {
                std::unique_lock<std::mutex> lk(mu_done_);
                main_sleeping_.store(true, std::memory_order_seq_cst);
                cv_done_.wait(lk, [&]() { return pending_.load(std::memory_order_seq_cst) == 0; });
                main_sleeping_.store(false, std::memory_order_relaxed);
            }
        }
    }

    void worker_loop(int tid) {
        auto& sl = slots_[static_cast<std::size_t>(tid - 1)];
        std::uint64_t my_gen = 0;
        while (true) {
            // Brief spin absorbs inter-minibatch Adam (~15 us) without kernel sleep/wake churn.
            int spins = 0;
            while (sl.gen.load(std::memory_order_acquire) == my_gen) {
                if (++spins < 3000) {
                    cpu_pause();
                } else {
                    std::unique_lock<std::mutex> lk(sl.mu);
                    sl.sleeping.store(true, std::memory_order_seq_cst);
                    sl.cv.wait(lk, [&]() {
                        return sl.gen.load(std::memory_order_seq_cst) != my_gen || sl.stop;
                    });
                    sl.sleeping.store(false, std::memory_order_relaxed);
                    if (sl.stop) return;
                }
            }
            my_gen = sl.gen.load(std::memory_order_acquire);
            if (sl.stop) return;
            (*task_)(tid);
            if (pending_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_sleeping_.load(std::memory_order_seq_cst)) {
                    {
                        std::lock_guard<std::mutex> lk(mu_done_);
                    }
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_{1};
    std::vector<WorkerSlot> slots_;
    std::vector<std::thread> threads_;
    std::mutex mu_done_;
    std::condition_variable cv_done_;
    std::atomic<bool> main_sleeping_{false};
    std::function<void(int)>* task_{nullptr};
    std::atomic<int> pending_{0};
};

// ---------------------------------------------------------------------------------------------
// Zero-Allocation, Lock-Free Register-Blocked NEON GEMM (eliminates Apple Accelerate's
// per-call posix_memalign + global allocator lock contention across multi-threaded workers!)
// ---------------------------------------------------------------------------------------------
inline void sgemm_nt(std::size_t M, std::size_t N, std::size_t K, const float* A,
                     const float* B, float* C, float beta = 0.0f) noexcept {
    // Computes C[M x N] = A[M x K] * B^T[K x N] + beta * C[M x N]  (B stored as [N x K]).
    // Dispatch large matrices to Apple AMX (256 FMAs/cycle) while keeping small-M rollout &
    // dot-product calls on zero-malloc, lock-free NEON (eliminating posix_memalign contention!).
#ifdef DRIFT_HAS_ACCELERATE
    if (M > 16u && N > 1u && K > 16u) {
        if (__builtin_available(macOS 13.3, *)) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                        1.0f, A, static_cast<int>(K), B, static_cast<int>(K),
                        beta, C, static_cast<int>(N));
            return;
        }
    }
#endif
#ifdef DRIFT_HAS_NEON
    std::size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A + (i + 0) * K;
        const float* a1 = A + (i + 1) * K;
        const float* a2 = A + (i + 2) * K;
        const float* a3 = A + (i + 3) * K;
        float* c0 = C + (i + 0) * N;
        float* c1 = C + (i + 1) * N;
        float* c2 = C + (i + 2) * N;
        float* c3 = C + (i + 3) * N;

        std::size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const float* b0 = B + (j + 0) * K;
            const float* b1 = B + (j + 1) * K;
            const float* b2 = B + (j + 2) * K;
            const float* b3 = B + (j + 3) * K;

            float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f),
                        acc02 = vdupq_n_f32(0.0f), acc03 = vdupq_n_f32(0.0f);
            float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f),
                        acc12 = vdupq_n_f32(0.0f), acc13 = vdupq_n_f32(0.0f);
            float32x4_t acc20 = vdupq_n_f32(0.0f), acc21 = vdupq_n_f32(0.0f),
                        acc22 = vdupq_n_f32(0.0f), acc23 = vdupq_n_f32(0.0f);
            float32x4_t acc30 = vdupq_n_f32(0.0f), acc31 = vdupq_n_f32(0.0f),
                        acc32 = vdupq_n_f32(0.0f), acc33 = vdupq_n_f32(0.0f);

            std::size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t va0 = vld1q_f32(a0 + k);
                const float32x4_t va1 = vld1q_f32(a1 + k);
                const float32x4_t va2 = vld1q_f32(a2 + k);
                const float32x4_t va3 = vld1q_f32(a3 + k);
                const float32x4_t vb0 = vld1q_f32(b0 + k);
                const float32x4_t vb1 = vld1q_f32(b1 + k);
                const float32x4_t vb2 = vld1q_f32(b2 + k);
                const float32x4_t vb3 = vld1q_f32(b3 + k);

                acc00 = vfmaq_f32(acc00, va0, vb0);
                acc01 = vfmaq_f32(acc01, va0, vb1);
                acc02 = vfmaq_f32(acc02, va0, vb2);
                acc03 = vfmaq_f32(acc03, va0, vb3);
                acc10 = vfmaq_f32(acc10, va1, vb0);
                acc11 = vfmaq_f32(acc11, va1, vb1);
                acc12 = vfmaq_f32(acc12, va1, vb2);
                acc13 = vfmaq_f32(acc13, va1, vb3);
                acc20 = vfmaq_f32(acc20, va2, vb0);
                acc21 = vfmaq_f32(acc21, va2, vb1);
                acc22 = vfmaq_f32(acc22, va2, vb2);
                acc23 = vfmaq_f32(acc23, va2, vb3);
                acc30 = vfmaq_f32(acc30, va3, vb0);
                acc31 = vfmaq_f32(acc31, va3, vb1);
                acc32 = vfmaq_f32(acc32, va3, vb2);
                acc33 = vfmaq_f32(acc33, va3, vb3);
            }

            float32x4_t r0 = vpaddq_f32(vpaddq_f32(acc00, acc01), vpaddq_f32(acc02, acc03));
            float32x4_t r1 = vpaddq_f32(vpaddq_f32(acc10, acc11), vpaddq_f32(acc12, acc13));
            float32x4_t r2 = vpaddq_f32(vpaddq_f32(acc20, acc21), vpaddq_f32(acc22, acc23));
            float32x4_t r3 = vpaddq_f32(vpaddq_f32(acc30, acc31), vpaddq_f32(acc32, acc33));

            if (k < K) {
                float t0[4]{0, 0, 0, 0}, t1[4]{0, 0, 0, 0}, t2[4]{0, 0, 0, 0}, t3[4]{0, 0, 0, 0};
                for (; k < K; ++k) {
                    const float kb0 = b0[k], kb1 = b1[k], kb2 = b2[k], kb3 = b3[k];
                    const float ka0 = a0[k], ka1 = a1[k], ka2 = a2[k], ka3 = a3[k];
                    t0[0] += ka0 * kb0; t0[1] += ka0 * kb1; t0[2] += ka0 * kb2; t0[3] += ka0 * kb3;
                    t1[0] += ka1 * kb0; t1[1] += ka1 * kb1; t1[2] += ka1 * kb2; t1[3] += ka1 * kb3;
                    t2[0] += ka2 * kb0; t2[1] += ka2 * kb1; t2[2] += ka2 * kb2; t2[3] += ka2 * kb3;
                    t3[0] += ka3 * kb0; t3[1] += ka3 * kb1; t3[2] += ka3 * kb2; t3[3] += ka3 * kb3;
                }
                r0 = vaddq_f32(r0, vld1q_f32(t0));
                r1 = vaddq_f32(r1, vld1q_f32(t1));
                r2 = vaddq_f32(r2, vld1q_f32(t2));
                r3 = vaddq_f32(r3, vld1q_f32(t3));
            }
            if (beta != 0.0f) {
                r0 = vfmaq_n_f32(r0, vld1q_f32(c0 + j), beta);
                r1 = vfmaq_n_f32(r1, vld1q_f32(c1 + j), beta);
                r2 = vfmaq_n_f32(r2, vld1q_f32(c2 + j), beta);
                r3 = vfmaq_n_f32(r3, vld1q_f32(c3 + j), beta);
            }
            vst1q_f32(c0 + j, r0);
            vst1q_f32(c1 + j, r1);
            vst1q_f32(c2 + j, r2);
            vst1q_f32(c3 + j, r3);
        }
        for (; j < N; ++j) {
            const float* bj = B + j * K;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f),
                        s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            std::size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t vb = vld1q_f32(bj + k);
                s0 = vfmaq_f32(s0, vld1q_f32(a0 + k), vb);
                s1 = vfmaq_f32(s1, vld1q_f32(a1 + k), vb);
                s2 = vfmaq_f32(s2, vld1q_f32(a2 + k), vb);
                s3 = vfmaq_f32(s3, vld1q_f32(a3 + k), vb);
            }
            float v0 = vaddvq_f32(s0), v1 = vaddvq_f32(s1), v2 = vaddvq_f32(s2), v3 = vaddvq_f32(s3);
            for (; k < K; ++k) {
                const float bv = bj[k];
                v0 += a0[k] * bv; v1 += a1[k] * bv; v2 += a2[k] * bv; v3 += a3[k] * bv;
            }
            c0[j] = (beta == 0.0f) ? v0 : (beta * c0[j] + v0);
            c1[j] = (beta == 0.0f) ? v1 : (beta * c1[j] + v1);
            c2[j] = (beta == 0.0f) ? v2 : (beta * c2[j] + v2);
            c3[j] = (beta == 0.0f) ? v3 : (beta * c3[j] + v3);
        }
    }
    for (; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        std::size_t j = 0;
        for (; j + 4 <= N; j += 4) {
            const float* b0 = B + (j + 0) * K;
            const float* b1 = B + (j + 1) * K;
            const float* b2 = B + (j + 2) * K;
            const float* b3 = B + (j + 3) * K;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f),
                        s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            std::size_t k = 0;
            for (; k + 4 <= K; k += 4) {
                const float32x4_t va = vld1q_f32(ai + k);
                s0 = vfmaq_f32(s0, va, vld1q_f32(b0 + k));
                s1 = vfmaq_f32(s1, va, vld1q_f32(b1 + k));
                s2 = vfmaq_f32(s2, va, vld1q_f32(b2 + k));
                s3 = vfmaq_f32(s3, va, vld1q_f32(b3 + k));
            }
            float32x4_t r = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
            if (k < K) {
                float t[4]{0, 0, 0, 0};
                for (; k < K; ++k) {
                    const float av = ai[k];
                    t[0] += av * b0[k]; t[1] += av * b1[k]; t[2] += av * b2[k]; t[3] += av * b3[k];
                }
                r = vaddq_f32(r, vld1q_f32(t));
            }
            if (beta != 0.0f) r = vfmaq_n_f32(r, vld1q_f32(ci + j), beta);
            vst1q_f32(ci + j, r);
        }
        for (; j < N; ++j) {
            const float* bj = B + j * K;
            float32x4_t s = vdupq_n_f32(0.0f);
            std::size_t k = 0;
            for (; k + 4 <= K; k += 4) s = vfmaq_f32(s, vld1q_f32(ai + k), vld1q_f32(bj + k));
            float acc = vaddvq_f32(s);
            for (; k < K; ++k) acc += ai[k] * bj[k];
            ci[j] = (beta == 0.0f) ? acc : (beta * ci[j] + acc);
        }
    }
#else
    for (std::size_t i = 0; i < M; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            const float* b_row = B + j * K;
            float acc = 0.0f;
            for (std::size_t k = 0; k < K; ++k) acc += a_row[k] * b_row[k];
            c_row[j] = (beta == 0.0f) ? acc : (beta * c_row[j] + acc);
        }
    }
#endif
}

inline void sgemm_nn(std::size_t M, std::size_t N, std::size_t K, const float* A,
                     const float* B, float* C, float beta = 0.0f) noexcept {
    // Computes C[M x N] = A[M x K] * B[K x N] + beta * C[M x N].
#ifdef DRIFT_HAS_ACCELERATE
    if (M > 16u && N > 1u && K > 4u) {
        if (__builtin_available(macOS 13.3, *)) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                        1.0f, A, static_cast<int>(K), B, static_cast<int>(N),
                        beta, C, static_cast<int>(N));
            return;
        }
    }
#endif
#ifdef DRIFT_HAS_NEON
    std::size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A + (i + 0) * K;
        const float* a1 = A + (i + 1) * K;
        const float* a2 = A + (i + 2) * K;
        const float* a3 = A + (i + 3) * K;
        float* c0 = C + (i + 0) * N;
        float* c1 = C + (i + 1) * N;
        float* c2 = C + (i + 2) * N;
        float* c3 = C + (i + 3) * N;

        std::size_t j = 0;
        for (; j + 8 <= N; j += 8) {
            float32x4_t r00 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c0 + j), beta);
            float32x4_t r01 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c0 + j + 4), beta);
            float32x4_t r10 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c1 + j), beta);
            float32x4_t r11 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c1 + j + 4), beta);
            float32x4_t r20 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c2 + j), beta);
            float32x4_t r21 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c2 + j + 4), beta);
            float32x4_t r30 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c3 + j), beta);
            float32x4_t r31 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c3 + j + 4), beta);

            for (std::size_t k = 0; k < K; ++k) {
                const float* bk = B + k * N + j;
                const float32x4_t vb0 = vld1q_f32(bk);
                const float32x4_t vb1 = vld1q_f32(bk + 4);
                const float s0 = a0[k], s1 = a1[k], s2 = a2[k], s3 = a3[k];
                r00 = vfmaq_n_f32(r00, vb0, s0); r01 = vfmaq_n_f32(r01, vb1, s0);
                r10 = vfmaq_n_f32(r10, vb0, s1); r11 = vfmaq_n_f32(r11, vb1, s1);
                r20 = vfmaq_n_f32(r20, vb0, s2); r21 = vfmaq_n_f32(r21, vb1, s2);
                r30 = vfmaq_n_f32(r30, vb0, s3); r31 = vfmaq_n_f32(r31, vb1, s3);
            }
            vst1q_f32(c0 + j, r00); vst1q_f32(c0 + j + 4, r01);
            vst1q_f32(c1 + j, r10); vst1q_f32(c1 + j + 4, r11);
            vst1q_f32(c2 + j, r20); vst1q_f32(c2 + j + 4, r21);
            vst1q_f32(c3 + j, r30); vst1q_f32(c3 + j + 4, r31);
        }
        for (; j < N; ++j) {
            float v0 = (beta == 0.0f) ? 0.0f : (beta * c0[j]);
            float v1 = (beta == 0.0f) ? 0.0f : (beta * c1[j]);
            float v2 = (beta == 0.0f) ? 0.0f : (beta * c2[j]);
            float v3 = (beta == 0.0f) ? 0.0f : (beta * c3[j]);
            for (std::size_t k = 0; k < K; ++k) {
                const float bkj = B[k * N + j];
                v0 += a0[k] * bkj; v1 += a1[k] * bkj; v2 += a2[k] * bkj; v3 += a3[k] * bkj;
            }
            c0[j] = v0; c1[j] = v1; c2[j] = v2; c3[j] = v3;
        }
    }
    for (; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        if (beta == 0.0f) std::fill(ci, ci + N, 0.0f);
        else if (beta != 1.0f) for (std::size_t j = 0; j < N; ++j) ci[j] *= beta;
        for (std::size_t k = 0; k < K; ++k) {
            const float aik = ai[k];
            const float* bk = B + k * N;
            std::size_t j = 0;
            for (; j + 4 <= N; j += 4) {
                vst1q_f32(ci + j, vfmaq_n_f32(vld1q_f32(ci + j), vld1q_f32(bk + j), aik));
            }
            for (; j < N; ++j) ci[j] += aik * bk[j];
        }
    }
#else
    if (beta == 0.0f) {
        std::fill(C, C + M * N, 0.0f);
    } else if (beta != 1.0f) {
        for (std::size_t i = 0; i < M * N; ++i) C[i] *= beta;
    }
    for (std::size_t i = 0; i < M; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;
        for (std::size_t k = 0; k < K; ++k) {
            const float aik = a_row[k];
            const float* b_row = B + k * N;
            for (std::size_t j = 0; j < N; ++j) c_row[j] += aik * b_row[j];
        }
    }
#endif
}

inline void sgemm_tn(std::size_t M, std::size_t N, std::size_t K, const float* A,
                     const float* B, float* C, float beta = 0.0f) noexcept {
    // Computes C[M x N] = A^T[M x K] * B[K x N] + beta * C[M x N]  (A stored as [K x M]).
#ifdef DRIFT_HAS_ACCELERATE
    if (M > 1u && N > 16u && K > 16u) {
        if (__builtin_available(macOS 13.3, *)) {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                        1.0f, A, static_cast<int>(M), B, static_cast<int>(N),
                        beta, C, static_cast<int>(N));
            return;
        }
    }
#endif
#ifdef DRIFT_HAS_NEON
    std::size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        float* c0 = C + (i + 0) * N;
        float* c1 = C + (i + 1) * N;
        float* c2 = C + (i + 2) * N;
        float* c3 = C + (i + 3) * N;
        std::size_t j = 0;
        for (; j + 8 <= N; j += 8) {
            float32x4_t r00 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c0 + j), beta);
            float32x4_t r01 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c0 + j + 4), beta);
            float32x4_t r10 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c1 + j), beta);
            float32x4_t r11 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c1 + j + 4), beta);
            float32x4_t r20 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c2 + j), beta);
            float32x4_t r21 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c2 + j + 4), beta);
            float32x4_t r30 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c3 + j), beta);
            float32x4_t r31 = (beta == 0.0f) ? vdupq_n_f32(0.0f) : vmulq_n_f32(vld1q_f32(c3 + j + 4), beta);

            for (std::size_t k = 0; k < K; ++k) {
                const float* ak = A + k * M + i;
                const float* bk = B + k * N + j;
                const float32x4_t vb0 = vld1q_f32(bk);
                const float32x4_t vb1 = vld1q_f32(bk + 4);
                const float s0 = ak[0], s1 = ak[1], s2 = ak[2], s3 = ak[3];
                r00 = vfmaq_n_f32(r00, vb0, s0); r01 = vfmaq_n_f32(r01, vb1, s0);
                r10 = vfmaq_n_f32(r10, vb0, s1); r11 = vfmaq_n_f32(r11, vb1, s1);
                r20 = vfmaq_n_f32(r20, vb0, s2); r21 = vfmaq_n_f32(r21, vb1, s2);
                r30 = vfmaq_n_f32(r30, vb0, s3); r31 = vfmaq_n_f32(r31, vb1, s3);
            }
            vst1q_f32(c0 + j, r00); vst1q_f32(c0 + j + 4, r01);
            vst1q_f32(c1 + j, r10); vst1q_f32(c1 + j + 4, r11);
            vst1q_f32(c2 + j, r20); vst1q_f32(c2 + j + 4, r21);
            vst1q_f32(c3 + j, r30); vst1q_f32(c3 + j + 4, r31);
        }
        for (; j < N; ++j) {
            float v0 = (beta == 0.0f) ? 0.0f : (beta * c0[j]);
            float v1 = (beta == 0.0f) ? 0.0f : (beta * c1[j]);
            float v2 = (beta == 0.0f) ? 0.0f : (beta * c2[j]);
            float v3 = (beta == 0.0f) ? 0.0f : (beta * c3[j]);
            for (std::size_t k = 0; k < K; ++k) {
                const float* ak = A + k * M + i;
                const float bkj = B[k * N + j];
                v0 += ak[0] * bkj; v1 += ak[1] * bkj; v2 += ak[2] * bkj; v3 += ak[3] * bkj;
            }
            c0[j] = v0; c1[j] = v1; c2[j] = v2; c3[j] = v3;
        }
    }
    for (; i < M; ++i) {
        float* ci = C + i * N;
        if (beta == 0.0f) std::fill(ci, ci + N, 0.0f);
        else if (beta != 1.0f) for (std::size_t j = 0; j < N; ++j) ci[j] *= beta;
        for (std::size_t k = 0; k < K; ++k) {
            const float aki = A[k * M + i];
            const float* bk = B + k * N;
            std::size_t j = 0;
            for (; j + 4 <= N; j += 4) {
                vst1q_f32(ci + j, vfmaq_n_f32(vld1q_f32(ci + j), vld1q_f32(bk + j), aki));
            }
            for (; j < N; ++j) ci[j] += aki * bk[j];
        }
    }
#else
    if (beta == 0.0f) {
        std::fill(C, C + M * N, 0.0f);
    } else if (beta != 1.0f) {
        for (std::size_t i = 0; i < M * N; ++i) C[i] *= beta;
    }
    for (std::size_t k = 0; k < K; ++k) {
        const float* a_row = A + k * M;
        const float* b_row = B + k * N;
        for (std::size_t i = 0; i < M; ++i) {
            const float aki = a_row[i];
            float* c_row = C + i * N;
            for (std::size_t j = 0; j < N; ++j) c_row[j] += aki * b_row[j];
        }
    }
#endif
}

inline void vec_tanh(float* dst, const float* src, std::size_t n) noexcept {
#ifdef DRIFT_HAS_ACCELERATE
    int ni = static_cast<int>(n);
    vvtanhf(dst, src, &ni);
#else
    for (std::size_t i = 0; i < n; ++i) dst[i] = std::tanh(src[i]);
#endif
}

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
constexpr float kLogStdMin = -1.45f;
constexpr float kLogStdMax = -0.15f;
constexpr float kLnEps = 1e-5f;
constexpr float kLeakyAlpha = 0.1f;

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
// Actor (80 -> 128 -> 64 -> 7 + 3 log_std) and Fast Privileged Critic (102 -> 128 -> 128 -> 1)
// ---------------------------------------------------------------------------------------------
constexpr std::size_t kActorTotalParams = kAiParamCount + 3;  // + log_std[0..2]

constexpr std::size_t kPrivExtraDim = 22;
constexpr std::size_t kCritObsDim = kAiObsDim + kPrivExtraDim;  // 102
constexpr std::size_t kCritH1 = 128;
constexpr std::size_t kCritH2 = 128;
constexpr std::size_t kCritW1 = kCritH1 * kCritObsDim;
constexpr std::size_t kCritB1 = kCritH1;
constexpr std::size_t kCritG1 = kCritH1;
constexpr std::size_t kCritN1 = kCritH1;
constexpr std::size_t kCritW2 = kCritH2 * kCritH1;
constexpr std::size_t kCritB2 = kCritH2;
constexpr std::size_t kCritG2 = kCritH2;
constexpr std::size_t kCritN2 = kCritH2;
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

    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        out[kAiObsDim + static_cast<std::size_t>(f)] = (s.floor_index == f) ? 1.0f : 0.0f;
    }
    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        const bool vis = (sc.visited_floors_mask &
                          static_cast<std::uint8_t>(1u << static_cast<unsigned>(f))) != 0u;
        out[kAiObsDim + 7u + static_cast<std::size_t>(f)] = vis ? 1.0f : 0.0f;
    }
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
    m.log_std = {-0.35f, -0.55f, -0.65f};
}

void init_critic(CriticModel& c, std::uint64_t seed) noexcept {
    FastRng rng(seed);
    c.data.fill(0.0f);
    std::size_t off = 0;
    fill_orthogonal(c.data.data() + off, kCritH1, kCritObsDim, std::sqrt(2.0f), rng);
    off += kCritW1 + kCritB1;
    for (std::size_t i = 0; i < kCritG1; ++i) c.data[off + i] = 1.0f;
    off += kCritG1 + kCritN1;
    fill_orthogonal(c.data.data() + off, kCritH2, kCritH1, std::sqrt(2.0f), rng);
    off += kCritW2 + kCritB2;
    for (std::size_t i = 0; i < kCritG2; ++i) c.data[off + i] = 1.0f;
    off += kCritG2 + kCritN2;
    fill_orthogonal(c.data.data() + off, 1, kCritH2, 1.0f, rng);
}

// ---------------------------------------------------------------------------------------------
// Batched Actor & Critic Forward/Backward (Reused Compact Scratchpad, ~3.5 MB Total!)
// ---------------------------------------------------------------------------------------------
struct ActorBatchScratch {
    std::vector<float> h1;
    std::vector<float> h2;
    std::vector<float> y;
    std::vector<float> dy;
    std::vector<float> dh2;
    std::vector<float> dh1;

    void ensure(std::size_t m) {
        if (h1.size() < m * kAiHidden1) {
            h1.resize(m * kAiHidden1);
            h2.resize(m * kAiHidden2);
            y.resize(m * kAiActDim);
            dy.resize(m * kAiActDim);
            dh2.resize(m * kAiHidden2);
            dh1.resize(m * kAiHidden1);
        }
    }
};

struct CriticBatchScratch {
    std::vector<float> z1_hat;
    std::vector<float> u1;
    std::vector<float> h1;
    std::vector<float> inv_rms1;
    std::vector<float> z2_hat;
    std::vector<float> u2;
    std::vector<float> h2;
    std::vector<float> inv_rms2;
    std::vector<float> y;
    std::vector<float> dz2;
    std::vector<float> dh1;
    std::vector<float> dz1;

    void ensure(std::size_t m) {
        if (h1.size() < m * kCritH1) {
            z1_hat.resize(m * kCritH1);
            u1.resize(m * kCritH1);
            h1.resize(m * kCritH1);
            inv_rms1.resize(m);
            z2_hat.resize(m * kCritH2);
            u2.resize(m * kCritH2);
            h2.resize(m * kCritH2);
            inv_rms2.resize(m);
            y.resize(m);
            dz2.resize(m * kCritH2);
            dh1.resize(m * kCritH1);
            dz1.resize(m * kCritH1);
        }
    }
};

void actor_forward_batch(const ActorModel& m, const float* x, std::size_t M,
                         ActorBatchScratch& sc) noexcept {
    if (M == 0) return;
    sc.ensure(M);
    const float* p = m.w.data.data();
    const float* w1 = p; p += kAiW1Size;
    const float* b1 = p; p += kAiB1Size;
    const float* w2 = p; p += kAiW2Size;
    const float* b2 = p; p += kAiB2Size;
    const float* w3 = p; p += kAiW3Size;
    const float* b3 = p;

    // Layer 1: H1 = tanh(X * W1^T + b1)
    sgemm_nt(M, kAiHidden1, kAiObsDim, x, w1, sc.h1.data(), 0.0f);
    for (std::size_t r = 0; r < M; ++r) {
        float* row = sc.h1.data() + r * kAiHidden1;
        for (std::size_t j = 0; j < kAiHidden1; ++j) row[j] += b1[j];
    }
    vec_tanh(sc.h1.data(), sc.h1.data(), M * kAiHidden1);

    // Layer 2: H2 = tanh(H1 * W2^T + b2)
    sgemm_nt(M, kAiHidden2, kAiHidden1, sc.h1.data(), w2, sc.h2.data(), 0.0f);
    for (std::size_t r = 0; r < M; ++r) {
        float* row = sc.h2.data() + r * kAiHidden2;
        for (std::size_t j = 0; j < kAiHidden2; ++j) row[j] += b2[j];
    }
    vec_tanh(sc.h2.data(), sc.h2.data(), M * kAiHidden2);

    // Layer 3: Y = H2 * W3^T + b3
    sgemm_nt(M, kAiActDim, kAiHidden2, sc.h2.data(), w3, sc.y.data(), 0.0f);
    for (std::size_t r = 0; r < M; ++r) {
        float* row = sc.y.data() + r * kAiActDim;
        for (std::size_t j = 0; j < kAiActDim; ++j) row[j] += b3[j];
    }
}

void actor_backward_batch(const ActorModel& m, const float* x, std::size_t M,
                          ActorBatchScratch& sc, const std::array<float, 3>& dlog_std,
                          float* grad) noexcept {
    if (M == 0) return;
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

    std::fill(grad, grad + kActorTotalParams, 0.0f);
    for (std::size_t i = 0; i < 3; ++i) gls[i] = dlog_std[i];

    // Layer 3 backward
    sgemm_tn(kAiActDim, kAiHidden2, M, sc.dy.data(), sc.h2.data(), gw3, 0.0f);
    for (std::size_t r = 0; r < M; ++r) {
        const float* dy_r = sc.dy.data() + r * kAiActDim;
        for (std::size_t j = 0; j < kAiActDim; ++j) gb3[j] += dy_r[j];
    }
    sgemm_nn(M, kAiHidden2, kAiActDim, sc.dy.data(), w3, sc.dh2.data(), 0.0f);

    // Tanh' Layer 2: dh2 <- dh2 * (1 - h2^2)
    for (std::size_t i = 0; i < M * kAiHidden2; ++i) {
        const float h = sc.h2[i];
        sc.dh2[i] *= (1.0f - h * h);
    }

    // Layer 2 backward
    sgemm_tn(kAiHidden2, kAiHidden1, M, sc.dh2.data(), sc.h1.data(), gw2, 0.0f);
    for (std::size_t r = 0; r < M; ++r) {
        const float* d2_r = sc.dh2.data() + r * kAiHidden2;
        for (std::size_t j = 0; j < kAiHidden2; ++j) gb2[j] += d2_r[j];
    }
    sgemm_nn(M, kAiHidden1, kAiHidden2, sc.dh2.data(), w2, sc.dh1.data(), 0.0f);

    // Tanh' Layer 1: dh1 <- dh1 * (1 - h1^2)
    for (std::size_t i = 0; i < M * kAiHidden1; ++i) {
        const float h = sc.h1[i];
        sc.dh1[i] *= (1.0f - h * h);
    }

    // Layer 1 backward
    sgemm_tn(kAiHidden1, kAiObsDim, M, sc.dh1.data(), x, gw1, 0.0f);
    for (std::size_t r = 0; r < M; ++r) {
        const float* d1_r = sc.dh1.data() + r * kAiHidden1;
        for (std::size_t j = 0; j < kAiHidden1; ++j) gb1[j] += d1_r[j];
    }
}

void critic_forward_batch(const CriticModel& c, const float* obs, std::size_t M,
                          CriticBatchScratch& sc) noexcept {
    if (M == 0) return;
    sc.ensure(M);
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

    // Layer 1 GEMM + single-pass RMSNorm + branchless LeakyReLU(0.1) (zero expf!).
    sgemm_nt(M, kCritH1, kCritObsDim, obs, w1, sc.z1_hat.data(), 0.0f);
    constexpr float kInvH1 = 1.0f / static_cast<float>(kCritH1);
    for (std::size_t r = 0; r < M; ++r) {
        float* zr = sc.z1_hat.data() + r * kCritH1;
        float* ur = sc.u1.data() + r * kCritH1;
        float* hr = sc.h1.data() + r * kCritH1;
        float ms = 0.0f;
        for (std::size_t j = 0; j < kCritH1; ++j) {
            const float z = zr[j] + b1[j];
            zr[j] = z;
            ms += z * z;
        }
        const float inv_r = 1.0f / std::sqrt(ms * kInvH1 + kLnEps);
        sc.inv_rms1[r] = inv_r;
        for (std::size_t j = 0; j < kCritH1; ++j) {
            const float zh = zr[j] * inv_r;
            zr[j] = zh;
            const float u = g1[j] * zh + n1[j];
            ur[j] = u;
            hr[j] = (u > 0.0f) ? u : (kLeakyAlpha * u);
        }
    }

    // Layer 2 GEMM + single-pass RMSNorm + branchless LeakyReLU(0.1).
    sgemm_nt(M, kCritH2, kCritH1, sc.h1.data(), w2, sc.z2_hat.data(), 0.0f);
    constexpr float kInvH2 = 1.0f / static_cast<float>(kCritH2);
    for (std::size_t r = 0; r < M; ++r) {
        float* zr = sc.z2_hat.data() + r * kCritH2;
        float* ur = sc.u2.data() + r * kCritH2;
        float* hr = sc.h2.data() + r * kCritH2;
        float ms = 0.0f;
        for (std::size_t j = 0; j < kCritH2; ++j) {
            const float z = zr[j] + b2[j];
            zr[j] = z;
            ms += z * z;
        }
        const float inv_r = 1.0f / std::sqrt(ms * kInvH2 + kLnEps);
        sc.inv_rms2[r] = inv_r;
        for (std::size_t j = 0; j < kCritH2; ++j) {
            const float zh = zr[j] * inv_r;
            zr[j] = zh;
            const float u = g2[j] * zh + n2[j];
            ur[j] = u;
            hr[j] = (u > 0.0f) ? u : (kLeakyAlpha * u);
        }
    }

    // Output layer: Y[M] = H2[M x H2] * w3[H2] + b3.
    sgemm_nt(M, 1, kCritH2, sc.h2.data(), w3, sc.y.data(), 0.0f);
    const float bias3 = b3[0];
    for (std::size_t r = 0; r < M; ++r) sc.y[r] += bias3;
}

void critic_backward_batch(const CriticModel& c, const float* obs, std::size_t M,
                           const float* dy_vec, CriticBatchScratch& sc, float* grad) noexcept {
    if (M == 0) return;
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

    std::fill(grad, grad + kCritTotalParams, 0.0f);

    // Output layer backward + Layer 2 LeakyReLU & RMSNorm backward.
    sgemm_tn(1, kCritH2, M, dy_vec, sc.h2.data(), gw3, 0.0f);
    float b3_sum = 0.0f;
    for (std::size_t r = 0; r < M; ++r) b3_sum += dy_vec[r];
    gb3[0] = b3_sum;

    constexpr float kInvH2 = 1.0f / static_cast<float>(kCritH2);
    std::array<float, kCritH2> dzh2{};
    for (std::size_t r = 0; r < M; ++r) {
        const float dy = dy_vec[r];
        const float* u2_r = sc.u2.data() + r * kCritH2;
        const float* z2_r = sc.z2_hat.data() + r * kCritH2;
        float* dz2_r = sc.dz2.data() + r * kCritH2;
        float m2 = 0.0f;
        for (std::size_t j = 0; j < kCritH2; ++j) {
            const float slope = (u2_r[j] > 0.0f) ? 1.0f : kLeakyAlpha;
            const float du = dy * w3[j] * slope;
            gg2[j] += du * z2_r[j];
            gn2[j] += du;
            const float dzh = du * g2[j];
            dzh2[j] = dzh;
            m2 += dzh * z2_r[j];
        }
        m2 *= kInvH2;
        const float inv_r = sc.inv_rms2[r];
        for (std::size_t j = 0; j < kCritH2; ++j) {
            const float dz = inv_r * (dzh2[j] - z2_r[j] * m2);
            dz2_r[j] = dz;
            gb2[j] += dz;
        }
    }

    // Layer 2 GEMM backward -> dW2, dH1.
    sgemm_tn(kCritH2, kCritH1, M, sc.dz2.data(), sc.h1.data(), gw2, 0.0f);
    sgemm_nn(M, kCritH1, kCritH2, sc.dz2.data(), w2, sc.dh1.data(), 0.0f);

    // Layer 1 LeakyReLU & RMSNorm backward.
    constexpr float kInvH1 = 1.0f / static_cast<float>(kCritH1);
    std::array<float, kCritH1> dzh1{};
    for (std::size_t r = 0; r < M; ++r) {
        const float* dh1_r = sc.dh1.data() + r * kCritH1;
        const float* u1_r = sc.u1.data() + r * kCritH1;
        const float* z1_r = sc.z1_hat.data() + r * kCritH1;
        float* dz1_r = sc.dz1.data() + r * kCritH1;
        float m2 = 0.0f;
        for (std::size_t j = 0; j < kCritH1; ++j) {
            const float slope = (u1_r[j] > 0.0f) ? 1.0f : kLeakyAlpha;
            const float du = dh1_r[j] * slope;
            gg1[j] += du * z1_r[j];
            gn1[j] += du;
            const float dzh = du * g1[j];
            dzh1[j] = dzh;
            m2 += dzh * z1_r[j];
        }
        m2 *= kInvH1;
        const float inv_r = sc.inv_rms1[r];
        for (std::size_t j = 0; j < kCritH1; ++j) {
            const float dz = inv_r * (dzh1[j] - z1_r[j] * m2);
            dz1_r[j] = dz;
            gb1[j] += dz;
        }
    }

    // Layer 1 GEMM backward -> dW1.
    sgemm_tn(kCritH1, kCritObsDim, M, sc.dz1.data(), obs, gw1, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// Self-Test: Finite-Difference Verification of Batched Actor & Critic Gradients
// ---------------------------------------------------------------------------------------------
bool run_gradient_self_test() {
    FastRng rng(12345);
    ActorModel actor{};
    CriticModel critic{};
    init_actor(actor, 77);
    init_critic(critic, 88);

    constexpr std::size_t M = 8;
    std::vector<float> ax(M * kAiObsDim);
    std::vector<float> cx(M * kCritObsDim);
    for (float& v : ax) v = rng.normal() * 0.5f;
    for (float& v : cx) v = rng.normal() * 0.5f;

    ActorBatchScratch as{};
    actor_forward_batch(actor, ax.data(), M, as);
    std::vector<float> dy_target(M * kAiActDim);
    for (std::size_t i = 0; i < M * kAiActDim; ++i) {
        dy_target[i] = rng.normal();
        as.dy[i] = dy_target[i];
    }
    std::vector<float> agrad(kActorTotalParams, 0.0f);
    actor_backward_batch(actor, ax.data(), M, as, {0, 0, 0}, agrad.data());

    // First verify batched actor forward matches scalar evaluate_policy() with real init_actor().
    double max_fwd_diff = 0.0;
    for (std::size_t r = 0; r < M; ++r) {
        std::array<float, kAiActDim> ref_y{};
        evaluate_policy(actor.w, std::span<const float, kAiObsDim>(ax.data() + r * kAiObsDim, kAiObsDim),
                        ref_y);
        for (std::size_t j = 0; j < kAiActDim; ++j) {
            max_fwd_diff = std::max(max_fwd_diff,
                                    std::abs(static_cast<double>(ref_y[j] - as.y[r * kAiActDim + j])));
        }
    }

    // For float32 finite-difference gradient checks without catastrophic cancellation from
    // b3 = -4.4 / gain = 0.01, use O(1) output layer weights and zero output bias.
    fill_orthogonal(actor.w.data.data() + kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size,
                    kAiActDim, kAiHidden2, 1.0f, rng);
    for (std::size_t j = 0; j < kAiB3Size; ++j) {
        actor.w.data[kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size + kAiW3Size + j] = 0.0f;
    }
    actor_forward_batch(actor, ax.data(), M, as);
    for (std::size_t i = 0; i < M * kAiActDim; ++i) as.dy[i] = dy_target[i];
    actor_backward_batch(actor, ax.data(), M, as, {0, 0, 0}, agrad.data());

    constexpr float kEps = 5e-3f;
    auto check_actor_idx = [&](std::size_t idx, double& max_rel, std::size_t& widx,
                               double& wnum, double& wana) {
        const float orig = actor.w.data[idx];
        auto loss_fn = [&]() {
            ActorBatchScratch tmp{};
            actor_forward_batch(actor, ax.data(), M, tmp);
            double s = 0.0;
            for (std::size_t i = 0; i < M * kAiActDim; ++i) s += static_cast<double>(tmp.y[i]) * dy_target[i];
            return s;
        };
        actor.w.data[idx] = orig + kEps;
        const double lp = loss_fn();
        actor.w.data[idx] = orig - kEps;
        const double lm = loss_fn();
        actor.w.data[idx] = orig;
        const double num = (lp - lm) / (2.0 * kEps);
        const double ana = static_cast<double>(agrad[idx]);
        const double rel = std::abs(num - ana) / std::max({1e-2, std::abs(num), std::abs(ana)});
        if (rel > max_rel) {
            max_rel = rel;
            widx = idx;
            wnum = num;
            wana = ana;
        }
    };

    double max_rel_a = 0.0;
    std::size_t worst_idx_a = 0;
    double worst_num_a = 0.0, worst_ana_a = 0.0;
    // Sample every parameter block (W1, B1, W2, B2, W3, B3).
    const std::array<std::pair<std::size_t, std::size_t>, 6> a_blocks{{
        {0, kAiW1Size},
        {kAiW1Size, kAiB1Size},
        {kAiW1Size + kAiB1Size, kAiW2Size},
        {kAiW1Size + kAiB1Size + kAiW2Size, kAiB2Size},
        {kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size, kAiW3Size},
        {kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size + kAiW3Size, kAiB3Size},
    }};
    for (const auto& [base, len] : a_blocks) {
        for (int t = 0; t < 4; ++t) {
            check_actor_idx(base + static_cast<std::size_t>(rng.next_u64() % len),
                            max_rel_a, worst_idx_a, worst_num_a, worst_ana_a);
        }
    }

    CriticBatchScratch cs{};
    critic_forward_batch(critic, cx.data(), M, cs);
    std::vector<float> cdy(M);
    for (float& v : cdy) v = rng.normal();
    std::vector<float> cgrad(kCritTotalParams, 0.0f);
    critic_backward_batch(critic, cx.data(), M, cdy.data(), cs, cgrad.data());

    auto check_critic_idx = [&](std::size_t idx, double& max_rel, std::size_t& widx,
                                double& wnum, double& wana) {
        const float orig = critic.data[idx];
        constexpr float kCritEps = 4e-3f;
        CriticBatchScratch tmp_p{};
        CriticBatchScratch tmp_m{};
        critic.data[idx] = orig + kCritEps;
        critic_forward_batch(critic, cx.data(), M, tmp_p);
        double lp = 0.0;
        for (std::size_t i = 0; i < M; ++i) lp += static_cast<double>(tmp_p.y[i]) * cdy[i];

        critic.data[idx] = orig - kCritEps;
        critic_forward_batch(critic, cx.data(), M, tmp_m);
        double lm = 0.0;
        for (std::size_t i = 0; i < M; ++i) lm += static_cast<double>(tmp_m.y[i]) * cdy[i];
        critic.data[idx] = orig;

        // Skip finite-difference trials that straddle a LeakyReLU kink (u == 0).
        for (std::size_t i = 0; i < M * kCritH1; ++i) {
            if ((tmp_p.u1[i] > 0.0f) != (tmp_m.u1[i] > 0.0f)) return;
        }
        for (std::size_t i = 0; i < M * kCritH2; ++i) {
            if ((tmp_p.u2[i] > 0.0f) != (tmp_m.u2[i] > 0.0f)) return;
        }

        const double num = (lp - lm) / (2.0 * kCritEps);
        const double ana = static_cast<double>(cgrad[idx]);
        const double rel = std::abs(num - ana) / std::max({1e-2, std::abs(num), std::abs(ana)});
        if (rel > max_rel) {
            max_rel = rel;
            widx = idx;
            wnum = num;
            wana = ana;
        }
    };

    double max_rel_c = 0.0;
    std::size_t worst_idx_c = 0;
    double worst_num_c = 0.0, worst_ana_c = 0.0;
    // Sample every critic block (W1, B1, G1, N1, W2, B2, G2, N2, W3, B3).
    std::size_t off = 0;
    const std::array<std::size_t, 10> c_lens{kCritW1, kCritB1, kCritG1, kCritN1, kCritW2,
                                             kCritB2, kCritG2, kCritN2, kCritW3, kCritB3};
    for (std::size_t len : c_lens) {
        for (int t = 0; t < 4; ++t) {
            check_critic_idx(off + static_cast<std::size_t>(rng.next_u64() % len),
                             max_rel_c, worst_idx_c, worst_num_c, worst_ana_c);
        }
        off += len;
    }

    const bool ok = (max_fwd_diff < 1e-5 && max_rel_a < 1e-2 && max_rel_c < 1e-2);
    std::printf("Gradient self-test: fwd_diff=%.2e, actor max_rel=%.5f (idx=%zu num=%.6f ana=%.6f), "
                "critic max_rel=%.5f (idx=%zu num=%.6f ana=%.6f) -> %s\n",
                max_fwd_diff, max_rel_a, worst_idx_a, worst_num_a, worst_ana_a,
                max_rel_c, worst_idx_c, worst_num_c, worst_ana_c, ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------
// Policy Distributions (Squashed-Normal + Bernoulli + Softmax)
// ---------------------------------------------------------------------------------------------
struct SampledAction {
    std::array<float, 3> z{};
    std::uint8_t btn_a{0};
    std::uint8_t btn_x{0};
    std::uint8_t shift_cat{0};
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

struct PolicyStdCache {
    std::array<float, 3> ls{};
    std::array<float, 3> sd{};
    std::array<float, 3> inv_sd{};

    static PolicyStdCache from_actor(const ActorModel& m) noexcept {
        PolicyStdCache c{};
        for (std::size_t i = 0; i < 3; ++i) {
            c.ls[i] = std::clamp(m.log_std[i], kLogStdMin, kLogStdMax);
            c.sd[i] = std::exp(c.ls[i]);
            c.inv_sd[i] = 1.0f / c.sd[i];
        }
        return c;
    }
};

SampledAction sample_action(const PolicyStdCache& sc, const float* y, FastRng& rng,
                            bool allow_shift) noexcept {
    SampledAction a{};
    float lp = 0.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        const float eps = rng.normal();
        a.z[i] = y[i] + sc.sd[i] * eps;
        lp += -0.5f * eps * eps - sc.ls[i] - kHalfLog2Pi;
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

float eval_action_logprob_only(const PolicyStdCache& sc, const float* y, const SampledAction& a,
                               bool allow_shift) noexcept {
    float lp = 0.0f;
    for (std::size_t i = 0; i < 3; ++i) {
        const float u = (a.z[i] - y[i]) * sc.inv_sd[i];
        lp += -0.5f * u * u - sc.ls[i] - kHalfLog2Pi;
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

void eval_action_logprob_and_entropy(const PolicyStdCache& sc, const float* y, const SampledAction& a,
                                     bool allow_shift, float& log_prob, float& entropy,
                                     std::array<float, kAiActDim>& dlogp_dy,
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
        const float ls = sc.ls[i];
        const float sd = sc.sd[i];
        const float inv_sd = sc.inv_sd[i];
        const float u = (a.z[i] - y[i]) * inv_sd;
        log_prob += -0.5f * u * u - ls - kHalfLog2Pi;
        dlogp_dy[i] = u * inv_sd;
        dlogp_dls[i] = u * u - 1.0f;

        if (i == 0) {
            const float zp = y[0] + sd;
            const float zm = y[0] - sd;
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
        const float x = y[idx];
        const float p = sigmoid_f(x);
        const float lp1 = -softplus_f(-x);
        const float lp0 = -softplus_f(x);
        log_prob += act ? lp1 : lp0;
        const float h_btn = -(p * lp1 + (1.0f - p) * lp0);
        entropy += 0.15f * h_btn;
        dlogp_dy[idx] = static_cast<float>(act) - p;
        dent_dy[idx] = 0.15f * (-p * (1.0f - p) * x);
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
// Parallel Vector Environment with Stratified 50/20/25/5 Mixed-Scenario Curriculum & PLR
// ---------------------------------------------------------------------------------------------
struct DriftEnv {
    Level level{Level::TokyoB2};
    bool allow_jitter{true};
    bool use_curriculum{true};
    bool is_skidpad{false};
    double jitter_pos{2.0};
    double jitter_yaw{0.30};
    double gamma{0.996};
    int max_steps{1800};
    const std::array<Garage, static_cast<std::size_t>(Level::Count)>* shared_garages{nullptr};
    const Garage* open_bay_garage{nullptr};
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

    double potential(const Simulation& s) const noexcept {
        const DriftScore& sc = s.score();
        const CarState& st = s.state();
        const double speed = length(st.vel);
        const double abs_beta = std::abs(body_slip_angle(st));
        const double turn_excess = std::max(0.0, std::abs(sc.same_dir_turn_rad) - 1.10 * kPi);
        // Smooth, strictly bounded slide-initiation potential (policy-invariant PBRS) gives an
        // instant gradient from step 1 toward holding ~30-50 deg slip at 35+ km/h without
        // rewarding spinning out or replacing true drift-score maximization.
        const double slide_q = std::min(speed / 10.0, 1.0) * std::min(abs_beta / 0.55, 1.0) *
                               (1.0 - 0.45 * std::min(abs_beta / 1.45, 1.0));
        double phi = 0.35 * std::min(sc.drift_time, 24.0) +
                     0.80 * static_cast<double>(std::min(sc.floor_changes, 6)) +
                     0.65 * slide_q + 0.15 * std::min(speed / 12.0, 1.0) -
                     0.80 * sc.stale_heat - 0.45 * turn_excess;
        const ParkingTower* tower = s.tower();
        if (tower != nullptr && sc.combo > 0.0) {
            if (st.ramp_index >= 0 && st.ramp_index < static_cast<int>(tower->ramps.size())) {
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
                    phi += 1.6 + 5.0 * prog;
                }
            } else if (sc.combo > 150.0) {
                // Smooth bounded PBRS beacon toward an unvisited floor's ramp mouth (continuous
                // at portal distance = 0 -> 1.6) so all 7 floors discover multi-floor chains early.
                double best_d = 1e9;
                const int up_r = tower->up_ramp_for_floor(st.floor_index);
                const int dn_r = tower->down_ramp_for_floor(st.floor_index);
                auto consider = [&](int ridx, bool asc) {
                    if (ridx < 0) return;
                    const Ramp& r = tower->ramps[static_cast<std::size_t>(ridx)];
                    const int dest = asc ? r.upper_floor : r.lower_floor;
                    if (dest < 0 || dest >= ParkingTower::kFloorCount) return;
                    if ((ep_visited_mask &
                         static_cast<std::uint8_t>(1u << static_cast<unsigned>(dest))) != 0u) {
                        return;
                    }
                    const Vec2 portal{0.5 * (r.min_x + r.max_x), asc ? r.low_y : r.high_y};
                    best_d = std::min(best_d, length(portal - st.pos));
                };
                consider(up_r, true);
                consider(dn_r, false);
                if (best_d < 1e8) {
                    phi += 1.6 / (1.0 + best_d / 25.0);
                }
            }
        }
        return phi;
    }

    void init(Level lv, const std::array<Garage, static_cast<std::size_t>(Level::Count)>* garages_ptr,
              const Garage* open_bay_ptr, bool jitter, bool curr, double jp, double jy, double ep_s,
              double gm, bool skidpad, std::uint64_t seed) {
        level = lv;
        shared_garages = garages_ptr;
        open_bay_garage = open_bay_ptr;
        start_level_idx = static_cast<int>(lv);
        allow_jitter = jitter;
        use_curriculum = curr && !skidpad;
        is_skidpad = skidpad;
        jitter_pos = jp;
        jitter_yaw = jy;
        gamma = gm;
        const double ctrl_hz = static_cast<double>(Simulation::kHz) / kAiControlSubsteps;
        max_steps = std::max(30, static_cast<int>(std::llround(ep_s * ctrl_hz)));
        rng = FastRng(seed);
        reset_with_level(lv, false);
    }

    void reset_with_level(Level lv, bool skidpad_stage = false) {
        level = lv;
        start_level_idx = static_cast<int>(lv);
        const VehicleParams vp{};

        // Stage 1 Motor-Primitives mode (all envs on open skidpad: 50% standing, 50% rolling drift)
        // teaches pure RX-7 throttle/countersteer/anti-circle balance without mixed-lidar shortcuts.
        if (skidpad_stage && open_bay_garage != nullptr) {
            sim = Simulation(vp, *open_bay_garage);
            if (rng.uniform01() < 0.55) {
                const double yaw = (rng.uniform01() * 2.0 - 1.0) * kPi;
                CarState st = make_rest_state(vp, {0.0, 0.0}, yaw);
                const double spd = 11.5 + 6.5 * rng.uniform01();
                const double sign = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
                const double slip = sign * (0.25 + 0.35 * rng.uniform01());
                st.vel = heading_vec(yaw + slip) * spd;
                st.yaw_rate = -sign * (0.50 + 0.50 * rng.uniform01());
                st.gear = 2;
                st.engine_rpm = 5800.0;
                st.boost = 0.75;
                st.wheel_omega.fill(spd / vp.wheel_radius);
                sim.set_state(st);
            }
            adapter.reset();
            last_pad = ControllerInput{};
            shift_cooldown = 0;
            step_count = 0;
            stall_steps = 0;
            ep_visited_mask = 1u;
            entered_ramp_ep = false;
            return;
        }

        Garage g = (*shared_garages)[static_cast<std::size_t>(lv)];
        const double scenario_u = use_curriculum ? rng.uniform01() : 0.0;
        constexpr double standing_cut = 0.45;
        constexpr double rolling_cut = 0.70;
        constexpr double ramp_cut = 0.95;

        if (scenario_u < standing_cut) {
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
        } else if (scenario_u < rolling_cut) {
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
                        const double spd = 12.5 + 6.5 * rng.uniform01();
                        const double sign = (rng.uniform01() < 0.5) ? 1.0 : -1.0;
                        const double slip = sign * (0.25 + 0.35 * rng.uniform01());
                        st.vel = heading_vec(yaw + slip) * spd;
                        st.yaw_rate = -sign * (0.45 + 0.45 * rng.uniform01());
                        st.gear = 2;
                        st.engine_rpm = 5600.0;
                        st.boost = 0.65;
                        st.wheel_omega.fill(spd / vp.wheel_radius);
                        sim.set_state(st);
                        break;
                    }
                }
            }
        } else if (scenario_u < ramp_cut) {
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
                        if (!ascending && g.floor_index < ParkingTower::kFloorCount - 1) {
                            for (int k = 0; k < 12; ++k) sim.step({.throttle = 0.8, .steer = 0.3});
                        }
                    }
                }
            }
        } else {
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
            const bool combo_wiped = sc.combo_lost_to_impact;
            const bool hard_hit =
                (prev_combo == 0.0 &&
                 sim.last_impact_impulse() >
                     sim.params().mass * sim.garage().combo_crash_speed * 0.55);

            if (combo_wiped || hard_hit) {
                crashed = true;
                // Exact telescoping reward: subtract the ENTIRE wiped unbanked combo (no phantom
                // profit for reckless wall slams!) plus a clean impact penalty.
                step_reward -= (prev_combo / 50.0) + 2.0;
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
        const bool stalled = !crashed && (stall_steps >= 45);
        if (stalled) step_reward -= 2.0;

        const bool terminated = crashed || stalled;
        const double phi_after = terminated ? 0.0 : potential(sim);
        step_reward += gamma * phi_after - phi_before;

        const bool truncated = !terminated && (step_count >= max_steps);
        return {static_cast<float>(step_reward), terminated, truncated, crashed, ramp_entered,
                floor_changed};
    }
};

// Adam optimizer with eps=1e-5 (CleanRL/SB3) and selective weight-decay mask.
struct Adam {
    std::vector<float> m;
    std::vector<float> v;
    std::vector<std::uint8_t> decay_mask;
    int step_num{0};

    explicit Adam(std::size_t n) : m(n, 0.0f), v(n, 0.0f), decay_mask(n, 1u) {}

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
        const float clip_scale = static_cast<float>(clipped ? (max_norm / norm) : 1.0);

        ++step_num;
        constexpr float kB1 = 0.9f;
        constexpr float kB2 = 0.999f;
        constexpr float kEps = 1e-5f;
        const float inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(0.9, static_cast<double>(step_num))));
        const float inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(0.999, static_cast<double>(step_num))));
        const float signed_lr = static_cast<float>(ascent ? lr : -lr);
        const float lr_wd = static_cast<float>(lr * weight_decay);

        for (std::size_t i = 0; i < n; ++i) {
            const float g = grad[i] * clip_scale;
            const float mi = kB1 * m[i] + (1.0f - kB1) * g;
            const float vi = kB2 * v[i] + (1.0f - kB2) * g * g;
            m[i] = mi;
            v[i] = vi;
            const float step = (mi * inv_bc1) / (std::sqrt(vi * inv_bc2) + kEps);
            float p = params[i];
            const float wd_term = decay_mask[i] ? (lr_wd * p) : 0.0f;
            p += signed_lr * step - wd_term;
            params[i] = p;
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

void append_demo_trace_json(std::ostream& out, const PolicyWeights& w, const Garage& g,
                            double dur_s = 30.0) {
    Simulation sim(VehicleParams{}, g);
    DriftAiDriver drv(w);
    const int total_ticks = static_cast<int>(std::llround(dur_s * Simulation::kHz));
    constexpr int kSampleEvery = 40;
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

void print_full_report(const PolicyWeights& w, double eval_s, ThreadPool& pool,
                       const std::array<Garage, static_cast<std::size_t>(Level::Count)>& garages) {
    const auto n_levels = static_cast<std::size_t>(Level::Count);
    std::array<AiEvalMetrics, static_cast<std::size_t>(Level::Count)> res{};
    pool.parallel_chunks(n_levels, [&](int /*tid*/, std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) {
            res[i] = evaluate_policy_headless(w, garages[i], eval_s);
        }
    });
    std::printf("\n=== Deterministic Headless Evaluation (%.0fs, 30 Hz legal gamepad) ===\n", eval_s);
    std::printf("%-14s %8s %7s %5s %5s %5s %5s %6s %5s %5s %4s %4s %4s %5s\n", "COURSE", "SCORE",
                "PTS/S", "MULT", "DRIFT", "CLIP", "CIRC", "KM/H", "BETA", "CELLS", "FLRS", "IMP",
                "GEAR", "JITR");
    double sum_pps = 0.0;
    double sum_circ = 0.0;
    double sum_cells = 0.0;
    double sum_jitr = 0.0;
    int sum_imp = 0;
    for (std::size_t i = 0; i < n_levels; ++i) {
        const Level lv = static_cast<Level>(i);
        const AiEvalMetrics& m = res[i];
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
            cfg.lr_explicit = true;
        } else if (a == "--lr-end") {
            const char* v = need("--lr-end");
            if (!v) return false;
            cfg.lr_end = std::atof(v);
        } else if (a == "--lr-max") {
            const char* v = need("--lr-max");
            if (!v) return false;
            cfg.lr_max = std::atof(v);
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
        } else if (a == "--symmetry") {
            cfg.symmetry_aug = true;
        } else if (a == "--no-symmetry") {
            cfg.symmetry_aug = false;
        } else if (a == "--pretrain-skidpad") {
            const char* v = need("--pretrain-skidpad");
            if (!v) return false;
            cfg.pretrain_skidpad = std::atoi(v);
        } else if (a == "--no-curriculum") {
            cfg.curriculum = false;
        } else if (a == "--no-plr") {
            cfg.plr = false;
        } else if (a == "--sym-distill") {
            cfg.sym_distill = true;
        } else if (a == "--es-polish") {
            cfg.es_polish = true;
        } else if (a == "--self-test") {
            cfg.self_test = true;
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
                "  [--pretrain-skidpad N] [--lr F] [--lr-end F] [--lr-max F] [--gamma F] [--ent F]\n"
                "  [--ent-end F] [--target-kl F] [--caps-steer F] [--ep-seconds S] [--eval-seconds S]\n"
                "  [--jitter-pos M] [--jitter-yaw RAD] [--init-log-std F] [--critic-warmup N]\n"
                "  [--allow-shift|--no-shift] [--symmetry|--no-symmetry] [--no-curriculum] [--no-plr]\n"
                "  [--es-polish] [--es-gens N] [--es-pop N] [--self-test] [--seed N]\n"
                "  [--init-bin PATH] [--init-pretrained] [--out-bin PATH] [--out-cpp PATH]\n"
                "  [--log-jsonl PATH]\n");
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
#ifdef __APPLE__
    // Prevent Accelerate BLAS from spawning hidden GCD threads that contend with our ThreadPool.
    setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
#endif
    Config cfg{};
    if (!parse_args(argc, argv, cfg)) return 1;
    if (cfg.self_test) return run_gradient_self_test() ? 0 : 1;

    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    // Cap default workers to 12 P-core-friendly threads (never oversubscribes E-cores or RAM).
    const int n_threads = cfg.threads > 0 ? cfg.threads : std::min(12, hw_threads);
    const int sgd_threads = std::min(n_threads, 4);
    ThreadPool pool(n_threads);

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
#if defined(DRIFT_HAS_ACCELERATE) && defined(DRIFT_HAS_NEON)
    const char* blas_str = "AMX+NEON";
#elif defined(DRIFT_HAS_NEON)
    const char* blas_str = "NEON-GEMM";
#elif defined(DRIFT_HAS_ACCELERATE)
    const char* blas_str = "AMX-BLAS";
#else
    const char* blas_str = "SIMD-GEMM";
#endif
    std::printf(
        "drift_ai_train (PPO+%s+Symlog+AsymCritic+SymAug+CAPS+PLR): actor=%zu params (%.1f KB), "
        "critic=%zu params, updates=%d, envs=%zu, horizon=%zu (%zu steps/upd), threads=%d, "
        "mode=%s, sym=%s, curr=%s, plr=%s, shift=%s, seed=%llu\n",
        blas_str, kAiParamCount, static_cast<double>(kAiParamCount * sizeof(float)) / 1024.0,
        kCritTotalParams, cfg.updates, n_envs, horizon, total_steps, n_threads, mode_str,
        cfg.symmetry_aug ? "2x" : "off", cfg.curriculum ? "50/20/25/5" : "standing",
        cfg.plr ? "on" : "off", cfg.allow_shift ? "LB/RB" : "auto",
        static_cast<unsigned long long>(cfg.seed));

    ActorModel actor{};
    CriticModel critic{};
    init_actor(actor, cfg.seed);
    if (!cfg.allow_shift) {
        const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
        const std::size_t b3_off = w3_off + kAiW3Size;
        for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) actor.w.data[w3_off + i] = 0.0f;
        actor.w.data[b3_off + 5] = -10.0f;
        actor.w.data[b3_off + 6] = -10.0f;
    }
    init_critic(critic, cfg.seed ^ 0x123456789abcdef0ULL);

    const bool warm_start = cfg.init_pretrained || !cfg.init_bin.empty();
    if (warm_start) {
        if (cfg.init_pretrained) {
            actor.w = pretrained_drift_policy();
        } else if (!read_weights_bin(cfg.init_bin, actor.w)) {
            std::fprintf(stderr, "failed to read init weights: %s\n", cfg.init_bin.c_str());
            return 1;
        }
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
        if (!cfg.lr_explicit) {
            cfg.lr_start = 3.0e-4;
            cfg.lr_max = 6.0e-4;
        }
        if (cfg.critic_warmup == 0) cfg.critic_warmup = 10;
    }

    // Build ONE shared read-only set of 7 garages + 1 open-bay mastery pad (reused by all envs!).
    std::array<Garage, static_cast<std::size_t>(Level::Count)> eval_garages{};
    std::array<Garage, static_cast<std::size_t>(Level::Count)> env_garages{};
    Garage open_bay_garage = make_garage(Level::TokyoB2);
    open_bay_garage.walls.clear();
    open_bay_garage.obstacles.clear();
    open_bay_garage.tower.reset();
    open_bay_garage.connected_tower = false;
    open_bay_garage.surface_variation = false;
    open_bay_garage.spawn_pos = {0.0, 0.0};
    open_bay_garage.spawn_yaw = 0.0;
    for (std::size_t i = 0; i < eval_garages.size(); ++i) {
        eval_garages[i] = make_garage(static_cast<Level>(i));
        env_garages[i] = (cfg.mode == TrainMode::Skidpad) ? open_bay_garage : eval_garages[i];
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

    // Parallel 7-course deterministic evaluation (up to 7x faster periodic eval!).
    auto eval_all_courses_and_log = [&](const PolicyWeights& w, int step_idx, int total_idx,
                                        double wall_s, const char* phase_name,
                                        std::array<AiEvalMetrics, 7>& out_metrics) {
        pool.parallel_chunks(n_levels, [&](int /*tid*/, std::size_t b, std::size_t e) {
            for (std::size_t lv = b; lv < e; ++lv) {
                const Garage& g = (cfg.mode == TrainMode::Skidpad && lv == 0) ? env_garages[0] : eval_garages[lv];
                out_metrics[lv] = evaluate_policy_headless(w, g, cfg.eval_seconds);
            }
        });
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
        const PolicyWeights teacher = actor.w;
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
        std::printf("  Collected %zu ambidextrous pairs; distilling with batched %s...\n",
                    dataset.size(), blas_str);

        ActorModel student{};
        init_actor(student, cfg.seed ^ 0xabcdefULL);
        Adam sadam(kActorTotalParams);
        std::vector<std::size_t> dperm(dataset.size());
        std::iota(dperm.begin(), dperm.end(), 0);
        constexpr std::size_t kMB = 512;
        std::vector<float> bx(kMB * kAiObsDim);
        ActorBatchScratch as{};
        std::vector<float> grad(kActorTotalParams, 0.0f);
        std::array<float, kActorTotalParams> flat{};
        const int d_epochs = std::max(20, cfg.updates);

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
                for (std::size_t k = 0; k < bsz; ++k) {
                    std::memcpy(bx.data() + k * kAiObsDim, dataset[dperm[st_i + k]].obs.data(),
                                kAiObsDim * sizeof(float));
                }
                actor_forward_batch(student, bx.data(), bsz, as);
                for (std::size_t k = 0; k < bsz; ++k) {
                    const auto& ty = dataset[dperm[st_i + k]].y;
                    float* py = as.y.data() + k * kAiActDim;
                    float* pdy = as.dy.data() + k * kAiActDim;
                    for (std::size_t j = 0; j < kAiActDim; ++j) pdy[j] = 0.0f;
                    for (std::size_t j = 0; j < 5; ++j) {
                        const float w_j = (j == 0) ? 2.0f : 1.0f;
                        const float err = py[j] - ty[j];
                        ep_loss += static_cast<double>(w_j * err * err);
                        pdy[j] = w_j * err * inv_b;
                    }
                }
                actor_backward_batch(student, bx.data(), bsz, as, {0.0f, 0.0f, 0.0f}, grad.data());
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
        if (!cfg.allow_shift) {
            const std::size_t w3_off = kAiW1Size + kAiB1Size + kAiW2Size + kAiB2Size;
            const std::size_t b3_off = w3_off + kAiW3Size;
            for (std::size_t i = 5 * kAiHidden2; i < 7 * kAiHidden2; ++i) student.w.data[w3_off + i] = 0.0f;
            student.w.data[b3_off + 5] = -10.0f;
            student.w.data[b3_off + 6] = -10.0f;
        }
        print_full_report(student.w, 30.0, pool, eval_garages);
        print_full_report(student.w, 60.0, pool, eval_garages);
        return save_outputs(student.w) ? 0 : 1;
    }

    if (cfg.es_polish) {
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
        std::vector<std::vector<float>> t_eps(static_cast<std::size_t>(n_threads),
                                              std::vector<float>(kAiParamCount));
        std::vector<std::vector<double>> pg(static_cast<std::size_t>(n_threads),
                                            std::vector<double>(kAiParamCount, 0.0));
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

            const float sf = static_cast<float>(sigma);
            pool.parallel_dynamic(static_cast<std::size_t>(pairs), [&](int tid, std::size_t p) {
                auto& eps = t_eps[static_cast<std::size_t>(tid)];
                PolicyWeights cand{};
                fill_eps(p_seeds[p], eps);
                for (std::size_t j = 0; j < kAiParamCount; ++j) cand.data[j] = mean.data[j] + sf * eps[j];
                fit[2 * p] = eval_suite(cand, dur_s);
                for (std::size_t j = 0; j < kAiParamCount; ++j) cand.data[j] = mean.data[j] - sf * eps[j];
                fit[2 * p + 1] = eval_suite(cand, dur_s);
            });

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
                const int bi = ord.back();
                fill_eps(p_seeds[static_cast<std::size_t>(bi / 2)], t_eps[0]);
                const float sgn = (bi % 2 == 0) ? 1.0f : -1.0f;
                PolicyWeights elite{};
                for (std::size_t j = 0; j < kAiParamCount; ++j) {
                    elite.data[j] = mean.data[j] + sgn * sf * t_eps[0][j];
                }
                const double ef = eval_suite(elite, cfg.eval_seconds);
                if (ef > best_fit) {
                    best_fit = ef;
                    best = elite;
                    if (!cfg.out_bin.empty()) write_weights_bin(cfg.out_bin, best);
                }
            }

            for (auto& gvec : pg) std::fill(gvec.begin(), gvec.end(), 0.0);
            pool.parallel_chunks(static_cast<std::size_t>(pairs), [&](int tid, std::size_t b, std::size_t e) {
                auto& eps = t_eps[static_cast<std::size_t>(tid)];
                auto& lg = pg[static_cast<std::size_t>(tid)];
                for (std::size_t p = b; p < e; ++p) {
                    const double wd = shaped[2 * p] - shaped[2 * p + 1];
                    if (std::abs(wd) < 1e-12) continue;
                    fill_eps(p_seeds[p], eps);
                    for (std::size_t j = 0; j < kAiParamCount; ++j) lg[j] += wd * static_cast<double>(eps[j]);
                }
            });
            std::vector<double> grad(kAiParamCount, 0.0);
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
        print_full_report(best, 30.0, pool, eval_garages);
        print_full_report(best, 60.0, pool, eval_garages);
        if (jsonl_out.is_open()) {
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_es).count();
            std::array<AiEvalMetrics, 7> final_em{};
            eval_all_courses_and_log(best, cfg.es_gens, cfg.es_gens, wall, "final", final_em);
        }
        return save_outputs(best) ? 0 : 1;
    }

    // -----------------------------------------------------------------------------------------
    // PPO Main Loop (Zero-Barrier Worker-Local Rollout + 4-Way Parallel AMX/RMSNorm Minibatch SGD)
    // -----------------------------------------------------------------------------------------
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

    // Auto 2-stage Motor-Primitives -> 7-Story Tower curriculum when training from scratch:
    // Stage 1 trains on open skidpad (~1.5s) to master RX-7 opposite-lock drift & anti-circle
    // balance, then transfers via exact bias-preserving zero-lidar init straight into all 7 floors!
    int skidpad_upds = 0;
    if (cfg.mode != TrainMode::Skidpad && !warm_start && cfg.curriculum) {
        // Stage 1: slightly faster skidpad discovery (~100 updates = 1.8s).
        if (cfg.pretrain_skidpad >= 0) {
            skidpad_upds = std::min(cfg.pretrain_skidpad, std::max(0, cfg.updates - 20));
        } else if (cfg.updates >= 120) {
            skidpad_upds = std::min(100, cfg.updates / 6);
        }
    }
    int actor_warmup_until = cfg.critic_warmup;

    for (std::size_t e = 0; e < n_envs; ++e) {
        const Level lv = (cfg.mode == TrainMode::Tokyo || cfg.mode == TrainMode::Skidpad)
                             ? Level::TokyoB2
                             : static_cast<Level>(e % n_levels);
        envs[e].init(lv, &env_garages, &open_bay_garage, true, cfg.curriculum, cfg.jitter_pos,
                     cfg.jitter_yaw, cfg.ep_seconds, cfg.gamma, cfg.mode == TrainMode::Skidpad,
                     cfg.seed + 1009ULL * (e + 1));
        if (skidpad_upds > 0) {
            envs[e].reset_with_level(lv, /*skidpad_stage=*/true);
        }
    }

    // Env-major rollout buffers [e * horizon + t]: zero cross-thread false sharing during rollout,
    // adjacent next-step [idx + 1] for L1-streaming GAE & CAPS, and on-the-fly mirroring (saves 20 MB!).
    std::vector<float> buf_obs(total_steps * kAiObsDim, 0.0f);
    std::vector<float> buf_crit(total_steps * kCritObsDim, 0.0f);
    std::vector<float> buf_old_y(total_steps * kAiActDim, 0.0f);
    std::vector<float> buf_mir_old_y(cfg.symmetry_aug ? (total_steps * kAiActDim) : 0u, 0.0f);
    std::vector<SampledAction> buf_act(total_steps);
    std::vector<float> buf_mir_lp(cfg.symmetry_aug ? total_steps : 0u, 0.0f);
    std::vector<float> buf_rew(total_steps, 0.0f);
    std::vector<float> buf_val(total_steps, 0.0f);
    std::vector<float> buf_trunc_v(total_steps, 0.0f);
    std::vector<std::uint8_t> buf_term(total_steps, 0);
    std::vector<std::uint8_t> buf_trunc(total_steps, 0);
    std::vector<std::uint8_t> buf_lvl(total_steps, 0);
    std::vector<float> buf_adv(total_steps, 0.0f);
    std::vector<float> buf_ret(total_steps, 0.0f);
    std::vector<float> end_crit_obs(n_envs * kCritObsDim, 0.0f);
    std::vector<float> end_bootstrap(n_envs, 0.0f);

    // Per-thread rollout scratch (tiny L1-hot local batch + lock-free truncation list).
    struct RolloutWorkerBuf {
        std::vector<float> loc_obs;
        ActorBatchScratch ac{};
        std::vector<std::size_t> trunc_idx;
        std::vector<float> trunc_crit;
    };
    std::vector<RolloutWorkerBuf> rollout_bufs(static_cast<std::size_t>(n_threads));
    const std::size_t max_envs_per_worker =
        (n_envs + static_cast<std::size_t>(n_threads) - 1u) / static_cast<std::size_t>(n_threads);
    for (auto& rb : rollout_bufs) {
        rb.loc_obs.resize(max_envs_per_worker * kAiObsDim);
        rb.ac.ensure(max_envs_per_worker);
        rb.trunc_idx.reserve(8);
        rb.trunc_crit.reserve(8 * kCritObsDim);
    }

    Adam actor_adam(kActorTotalParams);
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

    // Per-worker data-parallel SGD scratch & gradient buffers (4 workers => < 2 MB total!).
    const std::size_t mb_cfg = static_cast<std::size_t>(std::max(32, cfg.batch_size));
    const std::size_t max_loc_orig =
        (mb_cfg + static_cast<std::size_t>(sgd_threads) - 1u) / static_cast<std::size_t>(sgd_threads);
    const std::size_t max_loc_eff = cfg.symmetry_aug ? (max_loc_orig * 2u) : max_loc_orig;
    const std::size_t eval_chunk_sz = std::max<std::size_t>(512, max_loc_eff);

    struct SgdWorkerBuf {
        ActorBatchScratch ac{};
        CriticBatchScratch cc{};
        std::vector<float> obs;
        std::vector<float> crit;
        std::vector<float> adv;
        std::vector<float> ret_sym;
        std::vector<float> cdy;
        std::vector<SampledAction> act;
        std::vector<std::size_t> orig_idx;
        std::vector<float> ag;
        std::vector<float> cg;
        double kl_sum{0.0};
        double ent_sum{0.0};
        double clip_sum{0.0};
        double vloss_sum{0.0};
    };
    std::vector<SgdWorkerBuf> sgd_bufs(static_cast<std::size_t>(sgd_threads));
    for (auto& sb : sgd_bufs) {
        sb.ac.ensure(eval_chunk_sz);
        sb.cc.ensure(eval_chunk_sz);
        sb.obs.resize(eval_chunk_sz * kAiObsDim);
        sb.crit.resize(max_loc_eff * kCritObsDim);
        sb.adv.resize(max_loc_eff);
        sb.ret_sym.resize(max_loc_eff);
        sb.cdy.resize(max_loc_eff);
        sb.act.resize(max_loc_eff);
        sb.orig_idx.resize(max_loc_orig);
        sb.ag.resize(kActorTotalParams, 0.0f);
        sb.cg.resize(kCritTotalParams, 0.0f);
    }

    std::vector<float> actor_grad(kActorTotalParams, 0.0f);
    std::vector<float> critic_grad(kCritTotalParams, 0.0f);
    std::vector<std::size_t> perm(total_steps);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<float> ret_sorted(total_steps);

    // Per-thread rollout counters (zero atomic contention during physics steps).
    std::vector<int> t_crashes(static_cast<std::size_t>(n_threads), 0);
    std::vector<int> t_ramps(static_cast<std::size_t>(n_threads), 0);
    std::vector<int> t_flchg(static_cast<std::size_t>(n_threads), 0);
    std::vector<double> t_steer_sq(static_cast<std::size_t>(n_threads), 0.0);

    PolicyWeights best_weights = actor.w;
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
        // Stage 1 -> Stage 2 exact bias-preserving transfer from open skidpad to real 7-story tower.
        if (skidpad_upds > 0 && upd == skidpad_upds) {
            // Measure exact constant skidpad sensor baseline for tower-only columns
            // ([25..53] lidar+pillars, [63..67] ramp guidance, [77..79] ramp chute alignment),
            // fold into b1 so h1 activations stay identical on transfer, then zero those W1 columns.
            Simulation open_ref(VehicleParams{}, open_bay_garage);
            std::array<float, kAiObsDim> base_o{};
            extract_observation(open_ref, ControllerInput{}, base_o);
            float* w1 = actor.w.data.data();
            float* b1 = w1 + kAiW1Size;
            auto is_tower_col = [](std::size_t col) noexcept {
                return (col >= 25u && col <= 53u) || (col >= 63u && col <= 67u) ||
                       (col >= 77u && col <= 79u);
            };
            for (std::size_t r = 0; r < kAiHidden1; ++r) {
                float bias_shift = 0.0f;
                for (std::size_t c = 0; c < kAiObsDim; ++c) {
                    if (!is_tower_col(c)) continue;
                    bias_shift += w1[r * kAiObsDim + c] * base_o[c];
                    w1[r * kAiObsDim + c] = 0.0f;
                }
                b1[r] += bias_shift;
            }
            // Reset optimizer moments, critic, and exploration std cleanly for 7-story tower stage.
            actor.log_std = {-0.50f, -0.60f, -0.70f};
            std::fill(actor_adam.m.begin(), actor_adam.m.end(), 0.0f);
            std::fill(actor_adam.v.begin(), actor_adam.v.end(), 0.0f);
            actor_adam.step_num = 0;
            init_critic(critic, cfg.seed ^ 0x55aa12345678ULL);
            std::fill(critic_adam.m.begin(), critic_adam.m.end(), 0.0f);
            std::fill(critic_adam.v.begin(), critic_adam.v.end(), 0.0f);
            critic_adam.step_num = 0;
            adaptive_lr = cfg.lr_start * 0.75;
            actor_warmup_until = upd + 5;
            for (std::size_t e = 0; e < n_envs; ++e) {
                const Level lv = (cfg.mode == TrainMode::Tokyo) ? Level::TokyoB2
                                                                : static_cast<Level>(e % n_levels);
                envs[e].reset_with_level(lv, /*skidpad_stage=*/false);
            }
            const double wall_tr =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const AiEvalMetrics sm = evaluate_policy_headless(actor.w, open_bay_garage, 30.0);
            std::printf("  [Stage 1 -> Stage 2 transfer at upd %d (%.1fs): skidpad=%.0f (%.1f/s, %.1fx) -> entering 7-story tower]\n",
                        upd, wall_tr, sm.total_score, sm.points_per_second, sm.max_multiplier);
            std::fflush(stdout);
        }

        const bool in_skidpad_stage = (upd < skidpad_upds);
        const int stage_upd = in_skidpad_stage ? upd : (upd - skidpad_upds);
        const int stage_len = in_skidpad_stage ? std::max(1, skidpad_upds)
                                               : std::max(1, cfg.updates - skidpad_upds);
        const double frac =
            (stage_len > 1) ? static_cast<double>(stage_upd) / static_cast<double>(stage_len - 1) : 1.0;
        // Bidirectional Rudin et al. (CoRL 2021) KL-adaptive LR ceiling: full adaptive range for
        // first 80% of each stage, then smooth cosine tail down to lr_end.
        const double tail_frac = std::clamp((frac - 0.70) / 0.30, 0.0, 1.0);
        const double stage_lr_max = in_skidpad_stage ? (cfg.lr_max * 1.6) : cfg.lr_max;
        const double lr_ceiling =
            cfg.lr_end + (stage_lr_max - cfg.lr_end) * 0.5 * (1.0 + std::cos(kPi * tail_frac));
        const double lr = std::clamp(adaptive_lr, cfg.lr_end, lr_ceiling);
        const double ent_coef = cfg.ent_start + (cfg.ent_end - cfg.ent_start) * frac;
        // Ramp CAPS in after the first 25% of Stage 2 so early obstacle/steering discovery stays free.
        const double caps_scale =
            in_skidpad_stage ? 0.0 : (warm_start ? 1.0 : std::clamp(frac / 0.25, 0.0, 1.0));

        // 1. ZERO-BARRIER Worker-Local Env-Major Rollout (1 OS dispatch for all horizon steps!).
        std::fill(t_crashes.begin(), t_crashes.end(), 0);
        std::fill(t_ramps.begin(), t_ramps.end(), 0);
        std::fill(t_flchg.begin(), t_flchg.end(), 0);
        std::fill(t_steer_sq.begin(), t_steer_sq.end(), 0.0);
        const PolicyStdCache roll_std = PolicyStdCache::from_actor(actor);

        pool.parallel_chunks(n_envs, [&](int tid, std::size_t eb, std::size_t ee) {
            const auto tu = static_cast<std::size_t>(tid);
            const std::size_t m_loc = ee - eb;
            RolloutWorkerBuf& rb = rollout_bufs[tu];
            rb.trunc_idx.clear();
            rb.trunc_crit.clear();

            std::array<float, kAiObsDim> raw_a{};
            std::array<float, kCritObsDim> raw_c{};
            std::vector<double> prev_st(m_loc, 0.0);

            // Step 0 obs extraction for this worker's envs.
            for (std::size_t j = 0; j < m_loc; ++j) {
                const std::size_t e = eb + j;
                const std::size_t idx0 = e * horizon;
                extract_observation(envs[e].sim, envs[e].last_pad, raw_a);
                extract_privileged_critic_obs(envs[e].sim, raw_a, raw_c);
                std::memcpy(rb.loc_obs.data() + j * kAiObsDim, raw_a.data(), kAiObsDim * sizeof(float));
                std::memcpy(buf_obs.data() + idx0 * kAiObsDim, raw_a.data(), kAiObsDim * sizeof(float));
                std::memcpy(buf_crit.data() + idx0 * kCritObsDim, raw_c.data(), kCritObsDim * sizeof(float));
            }

            // Entire horizon runs lock-free in L1 cache!
            for (std::size_t t = 0; t < horizon; ++t) {
                actor_forward_batch(actor, rb.loc_obs.data(), m_loc, rb.ac);
                const bool last_step = (t + 1 == horizon);

                for (std::size_t j = 0; j < m_loc; ++j) {
                    const std::size_t e = eb + j;
                    const std::size_t idx = e * horizon + t;
                    DriftEnv& env = envs[e];
                    const float* y_ptr = rb.ac.y.data() + j * kAiActDim;
                    std::memcpy(buf_old_y.data() + idx * kAiActDim, y_ptr, kAiActDim * sizeof(float));
                    const SampledAction act = sample_action(roll_std, y_ptr, env.rng, cfg.allow_shift);

                    const double cur_st = std::tanh(static_cast<double>(act.z[0]));
                    if (t > 0) {
                        const double ds = cur_st - prev_st[j];
                        t_steer_sq[tu] += ds * ds;
                    }
                    prev_st[j] = cur_st;

                    const auto sr = env.step(act);
                    buf_act[idx] = act;
                    buf_rew[idx] = sr.reward;
                    buf_term[idx] = sr.terminated ? 1u : 0u;
                    buf_trunc[idx] = sr.truncated ? 1u : 0u;
                    buf_lvl[idx] = static_cast<std::uint8_t>(env.start_level_idx);
                    buf_trunc_v[idx] = 0.0f;

                    if (sr.ramp_entered) ++t_ramps[tu];
                    if (sr.floor_changed) ++t_flchg[tu];

                    if (sr.truncated) {
                        extract_observation(env.sim, env.last_pad, raw_a);
                        extract_privileged_critic_obs(env.sim, raw_a, raw_c);
                        rb.trunc_idx.push_back(idx);
                        rb.trunc_crit.insert(rb.trunc_crit.end(), raw_c.begin(), raw_c.end());
                        env.reset_with_level(pick_level(env.rng, e), in_skidpad_stage);
                        prev_st[j] = 0.0;
                    } else if (sr.terminated) {
                        if (sr.crashed) ++t_crashes[tu];
                        env.reset_with_level(pick_level(env.rng, e), in_skidpad_stage);
                        prev_st[j] = 0.0;
                    }

                    extract_observation(env.sim, env.last_pad, raw_a);
                    extract_privileged_critic_obs(env.sim, raw_a, raw_c);
                    if (!last_step) {
                        const std::size_t nidx = idx + 1u;
                        std::memcpy(rb.loc_obs.data() + j * kAiObsDim, raw_a.data(), kAiObsDim * sizeof(float));
                        std::memcpy(buf_obs.data() + nidx * kAiObsDim, raw_a.data(), kAiObsDim * sizeof(float));
                        std::memcpy(buf_crit.data() + nidx * kCritObsDim, raw_c.data(), kCritObsDim * sizeof(float));
                    } else {
                        std::memcpy(end_crit_obs.data() + e * kCritObsDim, raw_c.data(),
                                    kCritObsDim * sizeof(float));
                    }
                }
            }
        });

        int crash_total = 0, ramp_total = 0, flchg_total = 0;
        double steer_sq_total = 0.0;
        for (int th = 0; th < n_threads; ++th) {
            const auto tu = static_cast<std::size_t>(th);
            crash_total += t_crashes[tu];
            ramp_total += t_ramps[tu];
            flchg_total += t_flchg[tu];
            steer_sq_total += t_steer_sq[tu];
        }

        // Parallel post-rollout Critic value + optional on-the-fly mirrored old_y & log_prob eval!
        pool.parallel_chunks_n(total_steps, sgd_threads, [&](int tid, std::size_t b, std::size_t e) {
            SgdWorkerBuf& sb = sgd_bufs[static_cast<std::size_t>(tid)];
            for (std::size_t off = b; off < e; off += eval_chunk_sz) {
                const std::size_t cnt = std::min(eval_chunk_sz, e - off);
                critic_forward_batch(critic, buf_crit.data() + off * kCritObsDim, cnt, sb.cc);
                for (std::size_t i = 0; i < cnt; ++i) buf_val[off + i] = symexp_f(sb.cc.y[i]);
                if (cfg.symmetry_aug) {
                    for (std::size_t i = 0; i < cnt; ++i) {
                        float* dst = sb.obs.data() + i * kAiObsDim;
                        std::memcpy(dst, buf_obs.data() + (off + i) * kAiObsDim, kAiObsDim * sizeof(float));
                        mirror_observation(std::span<float, kAiObsDim>(dst, kAiObsDim));
                    }
                    actor_forward_batch(actor, sb.obs.data(), cnt, sb.ac);
                    std::memcpy(buf_mir_old_y.data() + off * kAiActDim, sb.ac.y.data(),
                                cnt * kAiActDim * sizeof(float));
                    for (std::size_t i = 0; i < cnt; ++i) {
                        SampledAction ma = buf_act[off + i];
                        ma.z[0] = -ma.z[0];
                        buf_mir_lp[off + i] = eval_action_logprob_only(
                            roll_std, sb.ac.y.data() + i * kAiActDim, ma, cfg.allow_shift);
                    }
                }
            }
        });

        // Bootstrap end-of-horizon and rare truncated states.
        {
            SgdWorkerBuf& sb = sgd_bufs[0];
            critic_forward_batch(critic, end_crit_obs.data(), n_envs, sb.cc);
            for (std::size_t e = 0; e < n_envs; ++e) end_bootstrap[e] = symexp_f(sb.cc.y[e]);
            for (int th = 0; th < n_threads; ++th) {
                const auto& rb = rollout_bufs[static_cast<std::size_t>(th)];
                if (rb.trunc_idx.empty()) continue;
                critic_forward_batch(critic, rb.trunc_crit.data(), rb.trunc_idx.size(), sb.cc);
                for (std::size_t i = 0; i < rb.trunc_idx.size(); ++i) {
                    buf_trunc_v[rb.trunc_idx[i]] = symexp_f(sb.cc.y[i]);
                }
            }
        }

        // 2. Env-Major L1-Streaming GAE-lambda advantages, returns, Explained Variance, and PLR.
        const double g = cfg.gamma;
        const double lam = cfg.gae_lambda;
        std::array<double, 7> lv_td_sum{};
        std::array<int, 7> lv_td_cnt{};
        double ret_sum = 0.0;
        double ret_sq = 0.0;
        double resid_sum = 0.0;
        double resid_sq = 0.0;

        for (std::size_t e = 0; e < n_envs; ++e) {
            const std::size_t base = e * horizon;
            double gae = 0.0;
            for (std::size_t rev = 0; rev < horizon; ++rev) {
                const std::size_t t = horizon - 1 - rev;
                const std::size_t idx = base + t;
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
                    next_v = static_cast<double>(buf_val[idx + 1u]);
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
                score_p[lv] = std::pow(std::max(plr_td_ema[lv], 0.05), 1.5);
                score_sum += score_p[lv];
                stale_sum += plr_staleness[lv];
            }
            for (std::size_t lv = 0; lv < n_levels; ++lv) {
                const double p_td = (score_sum > 1e-9) ? (score_p[lv] / score_sum) : (1.0 / 7.0);
                const double p_st = (stale_sum > 1e-9) ? (plr_staleness[lv] / stale_sum) : (1.0 / 7.0);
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

        // 3. 4-Way Data-Parallel AMX+RMSNorm Minibatch PPO & Critic SGD
        const std::size_t mb = mb_cfg;
        const float clip_lo = static_cast<float>(1.0 - cfg.clip_eps);
        const float clip_hi = static_cast<float>(1.0 + cfg.clip_eps);
        const float ent_f = static_cast<float>(ent_coef);
        const float vf_f = static_cast<float>(cfg.vf_coef);
        const float caps_st = static_cast<float>(cfg.caps_steer * caps_scale);
        const float caps_pd = static_cast<float>(cfg.caps_pedal * caps_scale);
        const double critic_lr = std::clamp(lr * 1.8, 2.0e-4, 4.5e-3);

        // Rapid parallel critic lock-on when explained variance lags (< 0.5 ms on 4 P-cores!).
        if (explained_var < 0.72) {
            const int extra_c_ep = (upd < 3) ? 2 : 1;
            for (int cep = 0; cep < extra_c_ep; ++cep) {
                for (std::size_t i = total_steps - 1; i > 0; --i) {
                    std::swap(perm[i], perm[static_cast<std::size_t>(shuffle_rng.next_u64() % (i + 1))]);
                }
                for (std::size_t start = 0; start < total_steps; start += mb) {
                    const std::size_t end = std::min(start + mb, total_steps);
                    const std::size_t bsz = end - start;
                    const std::size_t eff_bsz = cfg.symmetry_aug ? (bsz * 2u) : bsz;
                    const float inv_bsz = 1.0f / static_cast<float>(eff_bsz);
                    const int active_w = std::min<int>(sgd_threads, static_cast<int>(bsz));

                    pool.parallel_chunks_n(bsz, active_w, [&](int tid, std::size_t kb, std::size_t ke) {
                        SgdWorkerBuf& sb = sgd_bufs[static_cast<std::size_t>(tid)];
                        const std::size_t m_loc = ke - kb;
                        const std::size_t eff_loc = cfg.symmetry_aug ? (m_loc * 2u) : m_loc;
                        for (std::size_t k = 0; k < m_loc; ++k) {
                            const std::size_t idx = perm[start + kb + k];
                            const float rs = symlog_f(buf_ret[idx]);
                            std::memcpy(sb.crit.data() + k * kCritObsDim,
                                        buf_crit.data() + idx * kCritObsDim, kCritObsDim * sizeof(float));
                            sb.ret_sym[k] = rs;
                            if (cfg.symmetry_aug) {
                                float* mc = sb.crit.data() + (m_loc + k) * kCritObsDim;
                                std::memcpy(mc, buf_crit.data() + idx * kCritObsDim,
                                            kCritObsDim * sizeof(float));
                                mirror_critic_obs(std::span<float, kCritObsDim>(mc, kCritObsDim));
                                sb.ret_sym[m_loc + k] = rs;
                            }
                        }
                        critic_forward_batch(critic, sb.crit.data(), eff_loc, sb.cc);
                        for (std::size_t s = 0; s < eff_loc; ++s) {
                            const float err = sb.cc.y[s] - sb.ret_sym[s];
                            sb.cdy[s] = vf_f * std::clamp(err, -2.0f, 2.0f) * inv_bsz;
                        }
                        critic_backward_batch(critic, sb.crit.data(), eff_loc, sb.cdy.data(), sb.cc,
                                              sb.cg.data());
                    });

                    std::memcpy(critic_grad.data(), sgd_bufs[0].cg.data(), kCritTotalParams * sizeof(float));
                    for (int w = 1; w < active_w; ++w) {
                        const float* src = sgd_bufs[static_cast<std::size_t>(w)].cg.data();
                        for (std::size_t p = 0; p < kCritTotalParams; ++p) critic_grad[p] += src[p];
                    }
                    critic_adam.update(critic.data.data(), critic_grad.data(), kCritTotalParams,
                                       critic_lr, cfg.max_grad_norm, /*ascent=*/false, 1e-4);
                }
            }
        }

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
        const bool use_caps = (caps_st > 0.0f || caps_pd > 0.0f);
        const bool train_actor = (upd >= actor_warmup_until);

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
                const int active_w = std::min<int>(sgd_threads, static_cast<int>(bsz));

                // Per-minibatch advantage normalization.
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
                const PolicyStdCache std_cache = PolicyStdCache::from_actor(actor);

                // Parallel pack + forward + exact PPO/Sym/CAPS/Huber + backward across active_w workers!
                pool.parallel_chunks_n(bsz, active_w, [&](int tid, std::size_t kb, std::size_t ke) {
                    SgdWorkerBuf& sb = sgd_bufs[static_cast<std::size_t>(tid)];
                    const std::size_t m_loc = ke - kb;
                    const std::size_t eff_loc = cfg.symmetry_aug ? (m_loc * 2u) : m_loc;

                    for (std::size_t k = 0; k < m_loc; ++k) {
                        const std::size_t idx = perm[start + kb + k];
                        const float adv = (buf_adv[idx] - mb_mean_f) * inv_mb_std;
                        const float rs = symlog_f(buf_ret[idx]);

                        sb.orig_idx[k] = idx;
                        std::memcpy(sb.obs.data() + k * kAiObsDim, buf_obs.data() + idx * kAiObsDim,
                                    kAiObsDim * sizeof(float));
                        std::memcpy(sb.crit.data() + k * kCritObsDim, buf_crit.data() + idx * kCritObsDim,
                                    kCritObsDim * sizeof(float));
                        sb.act[k] = buf_act[idx];
                        sb.adv[k] = adv;
                        sb.ret_sym[k] = rs;

                        if (cfg.symmetry_aug) {
                            const std::size_t mk = m_loc + k;
                            float* mo = sb.obs.data() + mk * kAiObsDim;
                            std::memcpy(mo, buf_obs.data() + idx * kAiObsDim, kAiObsDim * sizeof(float));
                            mirror_observation(std::span<float, kAiObsDim>(mo, kAiObsDim));
                            float* mc = sb.crit.data() + mk * kCritObsDim;
                            std::memcpy(mc, buf_crit.data() + idx * kCritObsDim,
                                        kCritObsDim * sizeof(float));
                            mirror_critic_obs(std::span<float, kCritObsDim>(mc, kCritObsDim));
                            SampledAction ma = buf_act[idx];
                            ma.z[0] = -ma.z[0];
                            ma.log_prob = buf_mir_lp[idx];
                            sb.act[mk] = ma;
                            sb.adv[mk] = adv;
                            sb.ret_sym[mk] = rs;
                        }
                    }

                    actor_forward_batch(actor, sb.obs.data(), eff_loc, sb.ac);
                    critic_forward_batch(critic, sb.crit.data(), eff_loc, sb.cc);

                    double w_kl = 0.0;
                    double w_ent = 0.0;
                    double w_clip = 0.0;
                    double w_vloss = 0.0;
                    std::array<float, 3> w_dls{0.0f, 0.0f, 0.0f};
                    std::array<float, kAiActDim> dlogp_dy{};
                    std::array<float, 3> dlogp_dls{};
                    std::array<float, kAiActDim> dent_dy{};
                    std::array<float, 3> dent_dls{};

                    for (std::size_t s = 0; s < eff_loc; ++s) {
                        const float* y_cur = sb.ac.y.data() + s * kAiActDim;
                        float* dy_out = sb.ac.dy.data() + s * kAiActDim;
                        const SampledAction& act = sb.act[s];
                        const float adv = sb.adv[s];

                        float new_lp = 0.0f;
                        float ent = 0.0f;
                        eval_action_logprob_and_entropy(std_cache, y_cur, act, cfg.allow_shift, new_lp, ent,
                                                        dlogp_dy, dlogp_dls, dent_dy, dent_dls);
                        const float log_ratio = std::clamp(new_lp - act.log_prob, -10.0f, 10.0f);
                        const float ratio = std::exp(log_ratio);
                        w_ent += static_cast<double>(ent);
                        w_kl += static_cast<double>((ratio - 1.0f) - log_ratio);
                        if (ratio < clip_lo || ratio > clip_hi) w_clip += 1.0;

                        float coeff = 0.0f;
                        if ((adv >= 0.0f && ratio <= clip_hi) || (adv < 0.0f && ratio >= clip_lo)) {
                            coeff = ratio * adv;
                        }
                        for (std::size_t j = 0; j < kAiActDim; ++j) {
                            dy_out[j] = (coeff * dlogp_dy[j] + ent_f * dent_dy[j]) * inv_bsz;
                        }

                        // Exact Mirror Equivariance Loss between paired local twins (k <-> m_loc + k).
                        if (cfg.symmetry_aug) {
                            const std::size_t twin = (s < m_loc) ? (s + m_loc) : (s - m_loc);
                            const float* y_twin = sb.ac.y.data() + twin * kAiActDim;
                            constexpr float kSymWeight = 0.05f;
                            dy_out[0] -= kSymWeight * (y_cur[0] + y_twin[0]) * inv_bsz;
                            for (std::size_t j = 1; j < 5; ++j) {
                                dy_out[j] -= kSymWeight * (y_cur[j] - y_twin[j]) * inv_bsz;
                            }
                        }

                        // Soft logit saturation guard past |y| > 3.5.
                        for (std::size_t j = 0; j < 3; ++j) {
                            if (std::abs(y_cur[j]) > 3.5f) {
                                const float excess = y_cur[j] - std::copysign(3.5f, y_cur[j]);
                                dy_out[j] -= 0.004f * excess * inv_bsz;
                            }
                        }

                        // Zero-extra-forward CAPS temporal smoothness against cached target old_y(t+1).
                        if (use_caps) {
                            const bool is_mir = (s >= m_loc);
                            const std::size_t idx = sb.orig_idx[is_mir ? (s - m_loc) : s];
                            const std::size_t t_step = idx % horizon;
                            if (t_step + 1u < horizon && buf_term[idx] == 0u && buf_trunc[idx] == 0u) {
                                const float* y_nxt =
                                    (is_mir ? buf_mir_old_y.data() : buf_old_y.data()) +
                                    (idx + 1u) * kAiActDim;
                                const float a0 = std::tanh(y_cur[0]);
                                const float a0_n = std::tanh(y_nxt[0]);
                                dy_out[0] -= caps_st * (a0 - a0_n) * (1.0f - a0 * a0) * inv_bsz;
                                const float a1 = sigmoid_f(y_cur[1]);
                                const float a1_n = sigmoid_f(y_nxt[1]);
                                dy_out[1] -= caps_pd * (a1 - a1_n) * a1 * (1.0f - a1) * inv_bsz;
                                const float a2 = sigmoid_f(y_cur[2]);
                                const float a2_n = sigmoid_f(y_nxt[2]);
                                dy_out[2] -= caps_pd * (a2 - a2_n) * a2 * (1.0f - a2) * inv_bsz;
                            }
                        }

                        for (std::size_t j = 0; j < 3; ++j) {
                            float g_ls = (coeff * dlogp_dls[j] + ent_f * dent_dls[j]) * inv_bsz;
                            if ((actor.log_std[j] <= kLogStdMin + 1e-4f && g_ls < 0.0f) ||
                                (actor.log_std[j] >= kLogStdMax - 1e-4f && g_ls > 0.0f)) {
                                g_ls = 0.0f;
                            }
                            w_dls[j] += g_ls;
                        }

                        // Symlog critic Huber loss (delta = 2.0).
                        const float err = sb.cc.y[s] - sb.ret_sym[s];
                        const float abs_e = std::abs(err);
                        const float huber_loss =
                            (abs_e <= 2.0f) ? (0.5f * err * err) : (2.0f * (abs_e - 1.0f));
                        w_vloss += static_cast<double>(huber_loss);
                        sb.cdy[s] = vf_f * std::clamp(err, -2.0f, 2.0f) * inv_bsz;
                    }

                    sb.kl_sum = w_kl;
                    sb.ent_sum = w_ent;
                    sb.clip_sum = w_clip;
                    sb.vloss_sum = w_vloss;

                    if (train_actor) {
                        actor_backward_batch(actor, sb.obs.data(), eff_loc, sb.ac, w_dls, sb.ag.data());
                    }
                    critic_backward_batch(critic, sb.crit.data(), eff_loc, sb.cdy.data(), sb.cc,
                                          sb.cg.data());
                });

                double mb_kl = 0.0;
                for (int w = 0; w < active_w; ++w) {
                    const auto& sb = sgd_bufs[static_cast<std::size_t>(w)];
                    mb_kl += sb.kl_sum;
                    mean_ent += sb.ent_sum;
                    mean_clip += sb.clip_sum;
                    mean_vloss += sb.vloss_sum;
                }

                if (train_actor) {
                    std::memcpy(actor_grad.data(), sgd_bufs[0].ag.data(), kActorTotalParams * sizeof(float));
                    for (int w = 1; w < active_w; ++w) {
                        const float* src = sgd_bufs[static_cast<std::size_t>(w)].ag.data();
                        for (std::size_t p = 0; p < kActorTotalParams; ++p) actor_grad[p] += src[p];
                    }
                    pack_actor(flat_actor);
                    const auto astat =
                        actor_adam.update(flat_actor.data(), actor_grad.data(), kActorTotalParams,
                                          lr, cfg.max_grad_norm, /*ascent=*/true, 1e-4);
                    unpack_actor(flat_actor);
                    mean_ag_norm += astat.grad_norm;
                    if (astat.clipped) ++grad_clips;
                    ++grad_updates;
                }

                std::memcpy(critic_grad.data(), sgd_bufs[0].cg.data(), kCritTotalParams * sizeof(float));
                for (int w = 1; w < active_w; ++w) {
                    const float* src = sgd_bufs[static_cast<std::size_t>(w)].cg.data();
                    for (std::size_t p = 0; p < kCritTotalParams; ++p) critic_grad[p] += src[p];
                }
                const auto cstat = critic_adam.update(critic.data.data(), critic_grad.data(),
                                                      kCritTotalParams, critic_lr, cfg.max_grad_norm,
                                                      /*ascent=*/false, 1e-4);
                mean_cg_norm += cstat.grad_norm;

                mean_kl += mb_kl;
                ep_kl_sum += mb_kl;
                ep_n += eff_bsz;
                stat_n += eff_bsz;

                if (train_actor && cfg.target_kl > 0.0 &&
                    (mb_kl / static_cast<double>(eff_bsz)) > cfg.target_kl * 2.5) {
                    kl_early_stopped = true;
                    break;
                }
            }

            if (train_actor && cfg.target_kl > 0.0 && ep_n > 0 &&
                (ep_kl_sum / static_cast<double>(ep_n)) > cfg.target_kl * 1.5) {
                kl_early_stopped = true;
            }
        }

        // True Bidirectional Rudin et al. (CoRL 2021 / IsaacLab) KL-adaptive LR schedule!
        if (train_actor && cfg.target_kl > 0.0 && stat_n > 0) {
            const double upd_kl = mean_kl / static_cast<double>(stat_n);
            if (upd_kl > cfg.target_kl * 1.5) {
                adaptive_lr = std::max(cfg.lr_end, adaptive_lr / 1.35);
            } else if (upd_kl < cfg.target_kl * 0.65) {
                adaptive_lr = std::min(lr_ceiling, adaptive_lr * 1.25);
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
            std::sqrt(steer_sq_total / static_cast<double>(std::max<std::size_t>(1, total_steps - n_envs)));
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
                ret_mean, std::sqrt(ret_var), ret_p99, batch_steer_rms, crash_total,
                ramp_total, flchg_total, plr_probs[0], plr_probs[1], plr_probs[2],
                plr_probs[3], plr_probs[4], plr_probs[5], plr_probs[6]);
            jsonl_out << ubuf;
            if ((upd + 1) % 5 == 0 || upd == 0) jsonl_out.flush();
        }

        // 4. Periodic parallel deterministic evaluation & checkpointing (skip during Stage 1 skidpad).
        if (!in_skidpad_stage &&
            (upd == skidpad_upds || (upd + 1) % cfg.eval_every == 0 || upd + 1 == cfg.updates)) {
            const PolicyWeights folded = actor.w;
            std::array<AiEvalMetrics, 7> em{};
            eval_all_courses_and_log(folded, upd + 1, cfg.updates, wall, "ppo", em);

            // Ratio-penalized score so a parked 0 km/h policy (0 pts, 0 imp) can NEVER beat a real
            // drifting policy, while clean 0-impact drifting still strongly dominates crashed runs.
            auto clean_score = [](const AiEvalMetrics& m) noexcept {
                const double base =
                    m.points_per_second + 35.0 * static_cast<double>(std::max(0, m.floors_visited - 1));
                if (m.points_per_second < 1.0) {
                    return m.points_per_second - 2.0 * static_cast<double>(m.impacts);
                }
                const double penalty_div =
                    1.0 + 0.55 * static_cast<double>(m.impacts) + 1.5 * m.circle_fraction;
                return base / penalty_div - 6.0 * m.steer_rms_dt;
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
            const auto& rf = em[1];
            std::printf(
                "upd %4d/%d [%5.1fs] ev=%.2f kl=%.4f%s clp=%.2f lr=%.1e sig=%.2f cr=%3d | "
                "B2F: %6.0f (%.1fx, fl%d, imp%d) RF: %6.0f (fl%d, imp%d) | "
                "all7=%5.1f/s imp=%d best=%.1f\n",
                upd + 1, cfg.updates, wall, explained_var, kl_avg, kl_early_stopped ? "*" : " ",
                clip_avg, lr, std::exp(actor.log_std[0]), crash_total, tm.total_score,
                tm.max_multiplier, tm.floors_visited, tm.impacts, rf.total_score, rf.floors_visited,
                rf.impacts, all7_pps, all7_imp, best_eval_metric);
            std::fflush(stdout);
        }
    }

    print_full_report(best_weights, 30.0, pool, eval_garages);
    print_full_report(best_weights, 60.0, pool, eval_garages);
    if (jsonl_out.is_open()) {
        const double wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::array<AiEvalMetrics, 7> final_em{};
        eval_all_courses_and_log(best_weights, cfg.updates, cfg.updates, wall, "final", final_em);
    }
    return save_outputs(best_weights) ? 0 : 1;
}
