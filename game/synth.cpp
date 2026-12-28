#include "synth.hpp"

#include <algorithm>
#include <cmath>

namespace sfx {

namespace {

constexpr float kTwoPi = 6.28318530718f;

float one_pole_block(float rate, float seconds, int n) {
    return 1.0f - std::exp(-static_cast<float>(n) / (rate * std::max(seconds, 1e-5f)));
}

float finite_or(float v, float fallback) { return std::isfinite(v) ? v : fallback; }
float unit(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; }

inline float next_noise(std::uint32_t& rng) noexcept {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return static_cast<float>(rng & 0xFFFFFFu) * (1.0f / 8388607.5f) - 1.0f;
}

inline float wrap_unit(float p) noexcept {
    if (p >= 1.0f) {
        p -= 1.0f;
        if (p >= 1.0f) p -= std::floor(p);
    }
    return p;
}

// 256-entry linear-interpolated sin(2*pi*x) table (1 KB, always L1-hot, < 7.5e-5 max error).
struct SinTable {
    static constexpr int kSize = 256;
    std::array<float, kSize + 1> val{};
    std::array<float, kSize> diff{};
    SinTable() {
        for (int i = 0; i <= kSize; ++i) {
            val[static_cast<std::size_t>(i)] =
                std::sin(kTwoPi * static_cast<float>(i) / static_cast<float>(kSize));
        }
        for (int i = 0; i < kSize; ++i) {
            diff[static_cast<std::size_t>(i)] =
                val[static_cast<std::size_t>(i + 1)] - val[static_cast<std::size_t>(i)];
        }
    }
};

inline const SinTable& sin_table() {
    static const SinTable kTab{};
    return kTab;
}

inline float fast_sin_turns(const SinTable& tab, float x) noexcept {
    const float pos = x * static_cast<float>(SinTable::kSize);
    const int idx = static_cast<int>(pos) & (SinTable::kSize - 1);
    const float frac = pos - static_cast<float>(static_cast<int>(pos));
    return tab.val[static_cast<std::size_t>(idx)] + frac * tab.diff[static_cast<std::size_t>(idx)];
}

// 256-entry linear-interpolated tanh(x) table on [0, 4.5] (< 2e-5 max error, zero divisions).
struct TanhTable {
    static constexpr int kSize = 256;
    static constexpr float kMaxX = 4.5f;
    static constexpr float kScale = static_cast<float>(kSize) / kMaxX;
    std::array<float, kSize + 1> val{};
    std::array<float, kSize + 1> diff{};
    TanhTable() {
        for (int i = 0; i <= kSize; ++i) {
            val[static_cast<std::size_t>(i)] =
                std::tanh(kMaxX * static_cast<float>(i) / static_cast<float>(kSize));
        }
        for (int i = 0; i < kSize; ++i) {
            diff[static_cast<std::size_t>(i)] =
                val[static_cast<std::size_t>(i + 1)] - val[static_cast<std::size_t>(i)];
        }
        diff[kSize] = 0.0f;
    }
};

inline const TanhTable& tanh_table() {
    static const TanhTable kTab{};
    return kTab;
}

inline float fast_tanh(const TanhTable& tab, float x) noexcept {
    const float ax = std::min(std::abs(x), TanhTable::kMaxX);
    const float pos = ax * TanhTable::kScale;
    const int idx = static_cast<int>(pos);
    const float frac = pos - static_cast<float>(idx);
    const float y = tab.val[static_cast<std::size_t>(idx)] + frac * tab.diff[static_cast<std::size_t>(idx)];
    return std::copysign(y, x);
}

#if defined(__clang__) || defined(__GNUC__)
using F4 = float __attribute__((vector_size(16)));
using U4 = std::uint32_t __attribute__((vector_size(16)));
#define RX7_HAS_VEC4 1
#else
#define RX7_HAS_VEC4 0
#endif

// State-space step coefficients for Zavalishin TPT SVF: cuts serial recurrence depth from 5
// FP ops (ic2 -> v3 -> v2 -> ic2) down to 2 FP ops per sample while producing identical states.
struct SvfFast {
    float ic1, ic2;
    float a1, a2, a3;
    float b11, b12, c1;  // ic1' = b11*ic1 + (b12*ic2 + c1*v0)
    float b21, b22, c2;  // ic2' = b22*ic2 + (b21*ic1 + c2*v0)
    float k;
    static SvfFast from(const Svf& s) noexcept {
        return {s.ic1, s.ic2, s.a1, s.a2, s.a3,
                2.0f * s.a1 - 1.0f, -2.0f * s.a2, 2.0f * s.a2,
                2.0f * s.a2, 1.0f - 2.0f * s.a3, 2.0f * s.a3,
                s.k};
    }
};

}  // namespace

void Svf::set(float fc, float q, float fs) {
    fc = std::clamp(fc, 10.0f, 0.45f * fs);
    const float g = std::tan(3.14159265f * fc / fs);
    k = 1.0f / std::max(q, 0.05f);
    a1 = 1.0f / (1.0f + g * (g + k));
    a2 = g * a1;
    a3 = g * a2;
}

void Svf::process(float v0, float& lp, float& bp, float& hp) {
    const float v3 = v0 - ic2;
    const float v1 = a1 * ic1 + a2 * v3;
    const float v2 = ic2 + a2 * ic1 + a3 * v3;
    ic1 = 2.0f * v1 - ic1;
    ic2 = 2.0f * v2 - ic2;
    lp = v2;
    bp = v1;
    hp = v0 - k * v1 - v2;
}

Synth::Synth(float sample_rate)
    : rate_(std::isfinite(sample_rate) ? std::clamp(sample_rate, 8000.0f, 192000.0f) : 48000.0f),
      delay_l_(kDelay, 0.0f),
      delay_r_(kDelay, 0.0f) {
    dt_ = 1.0f / rate_;
    k_rpm_b_ = one_pole_block(rate_, 0.025f, kBlock);
    k_thr_b_ = one_pole_block(rate_, 0.04f, kBlock);
    k_scr_up_b_ = one_pole_block(rate_, 0.03f, kBlock);
    k_scr_dn_b_ = one_pole_block(rate_, 0.12f, kBlock);
    k_gain_b_ = one_pole_block(rate_, 0.02f, kBlock);
    k_boost_b_ = one_pole_block(rate_, 0.015f, kBlock);
    k_slow_b_ = one_pole_block(rate_, 0.08f, kBlock);
    pop_decay_ = std::exp(-dt_ / 0.018f);
    bov_decay_ = std::exp(-dt_ / 0.30f);
    thud_decay_ = std::exp(-dt_ / 0.22f);
    attack_decay_ = std::exp(-dt_ / 0.00025f);
    dc_r_ = 1.0f - kTwoPi * 18.0f / rate_;  // 18 Hz DC blocker
    const float init_tau = std::clamp(0.35f / (rpm_s_ * (2.0f / 60.0f)), 0.0008f, 0.006f);
    pulse_decay_ = std::exp(-dt_ / init_tau);

    body_.set(150.0f, 1.3f, rate_);
    pipe_.set(720.0f, 2.2f, rate_);
    tone_lp_.set(700.0f + rpm_s_ * 0.25f, 0.9f, rate_);
    rasp_hp_.set(1800.0f, 0.7f, rate_);
    tire_l_.set(950.0f + 950.0f * pitch_s_, 5.5f, rate_);
    tire_r_.set(985.0f + 950.0f * pitch_s_, 5.5f, rate_);
    bov_bp_.set(3200.0f, 1.2f, rate_);
    thud_lp_.set(240.0f, 0.8f, rate_);
    road_hp_.set(1400.0f, 0.7f, rate_);
    tap_l_ = std::min<std::size_t>(kDelay - 1, static_cast<std::size_t>(0.047f * rate_));
    tap_r_ = std::min<std::size_t>(kDelay - 1, static_cast<std::size_t>(0.073f * rate_));
}

void Synth::set_engine(float rpm, float throttle, bool limiter, float boost) {
    rpm_.store(std::clamp(finite_or(rpm, 950.0f), 0.0f, 12000.0f), std::memory_order_relaxed);
    throttle_.store(unit(throttle), std::memory_order_relaxed);
    boost_in_.store(unit(boost), std::memory_order_relaxed);
    limiter_.store(limiter, std::memory_order_relaxed);
}

void Synth::set_tires(float screech, float pitch) {
    screech_.store(unit(screech), std::memory_order_relaxed);
    screech_pitch_.store(std::isfinite(pitch) ? std::clamp(pitch, 0.0f, 1.0f) : 0.5f, std::memory_order_relaxed);
}

void Synth::set_motion(float speed, float yaw_rate) {
    speed_.store(std::clamp(finite_or(std::abs(speed), 0.0f), 0.0f, 120.0f), std::memory_order_relaxed);
    yaw_rate_.store(std::clamp(finite_or(yaw_rate, 0.0f), -20.0f, 20.0f), std::memory_order_relaxed);
}

void Synth::trigger_impact(float strength) {
    if ((muted_.load(std::memory_order_relaxed) || suspended_.load(std::memory_order_relaxed)) &&
        at_silence_.load(std::memory_order_acquire)) {
        return;
    }
    impact_strength_.store(unit(strength), std::memory_order_relaxed);
    impact_seq_.fetch_add(1, std::memory_order_release);
}

float Synth::noise() { return next_noise(aux_rng_); }

void Synth::render(float* out, int frames, int channels) {
    if (out == nullptr || frames <= 0 || channels <= 0) return;
    const float rpm_t = rpm_.load(std::memory_order_relaxed);
    const float thr_t = throttle_.load(std::memory_order_relaxed);
    const float boost_t = boost_in_.load(std::memory_order_relaxed);
    const bool limiter = limiter_.load(std::memory_order_relaxed);
    const float scr_t = screech_.load(std::memory_order_relaxed);
    const float pitch_t = screech_pitch_.load(std::memory_order_relaxed);
    const float speed_t = speed_.load(std::memory_order_relaxed);
    // Tyres pan toward the side the tail swings out (opposite the yaw), never fully.
    const float pan_t = std::clamp(-0.18f * yaw_rate_.load(std::memory_order_relaxed), -0.4f, 0.4f);
    const bool silent = muted_.load(std::memory_order_relaxed) || suspended_.load(std::memory_order_relaxed);
    const float gain_t = silent ? 0.0f : 0.8f;
    const std::uint32_t seq = impact_seq_.load(std::memory_order_acquire);
    if (seq != seen_impact_) {
        seen_impact_ = seq;
        thud_env_ = std::max(thud_env_, impact_strength_.load(std::memory_order_relaxed));
        thud_phase_ = 0.0f;
    }
    if (silent && gain_ == 0.0f) {
        // Already faded out: skip the DSP while paused or muted, and let a hit heard
        // during the silence go rather than thud on resume.
        thud_env_ = 0.0f;
        at_silence_.store(true, std::memory_order_release);
        std::fill(out, out + static_cast<std::ptrdiff_t>(frames) * channels, 0.0f);
        return;
    }
    at_silence_.store(false, std::memory_order_relaxed);

    constexpr std::size_t kDelayMask = kDelay - 1;
    static_assert((kDelay & kDelayMask) == 0, "kDelay must be a power of two");

    const SinTable& stab = sin_table();
    const TanhTable& ttab = tanh_table();
    const float rate = rate_;
    const float dt = dt_;
    const float pop_decay = pop_decay_;
    const float bov_decay = bov_decay_;
    const float thud_decay = thud_decay_;
    const float attack_decay = attack_decay_;
    const float dc_r = dc_r_;
    float* const delay_l = delay_l_.data();
    float* const delay_r = delay_r_.data();
    const std::size_t tap_l = tap_l_;
    const std::size_t tap_r = tap_r_;

    alignas(16) float n_comb[kBlock];
    alignas(16) float n_rasp[kBlock];
    alignas(16) float n_hiss[kBlock];
    alignas(16) float n_road[kBlock];
    alignas(16) float buf_x[kBlock];
    alignas(16) float buf_rasp[kBlock];
    alignas(16) float buf_centre[kBlock];
    alignas(16) float buf_dry0[kBlock];
    alignas(16) float buf_dry1[kBlock];
    alignas(16) float buf_tl_in[kBlock];
    alignas(16) float buf_tr_in[kBlock];
    alignas(16) float buf_tire_sq[kBlock];

    int done = 0;
    while (done < frames) {
        const int n = std::min(frames - done, kBlock);
        const bool full = (n == kBlock);
        const float k_rpm = full ? k_rpm_b_ : one_pole_block(rate, 0.025f, n);
        const float k_thr = full ? k_thr_b_ : one_pole_block(rate, 0.04f, n);
        const float k_scr = full ? (scr_t > scr_s_ ? k_scr_up_b_ : k_scr_dn_b_)
                                 : one_pole_block(rate, scr_t > scr_s_ ? 0.03f : 0.12f, n);
        const float k_pitch = full ? k_scr_up_b_ : one_pole_block(rate, 0.03f, n);
        const float k_slow = full ? k_slow_b_ : one_pole_block(rate, 0.08f, n);
        const float k_gain = full ? k_gain_b_ : one_pole_block(rate, 0.02f, n);
        const float k_boost = full ? k_boost_b_ : one_pole_block(rate, 0.015f, n);

        // ---- Control-rate (1500 Hz) smoothers & filter coefficients ------------------------
        rpm_s_ += (rpm_t - rpm_s_) * k_rpm;
        thr_s_ += (thr_t - thr_s_) * k_thr;
        scr_s_ += (scr_t - scr_s_) * k_scr;
        pitch_s_ += (pitch_t - pitch_s_) * k_pitch;
        speed_s_ += (speed_t - speed_s_) * k_slow;
        pan_s_ += (pan_t - pan_s_) * k_slow;
        boost_ += (boost_t - boost_) * k_boost;
        boost_peak_ = std::max(boost_, boost_peak_ * (1.0f - dt * 1.8f * static_cast<float>(n)));
        if ((boost_peak_ - boost_ > 0.16f && boost_peak_ > 0.32f && thr_s_ < 0.30f) ||
            (prev_thr_ > 0.55f && thr_s_ < 0.25f && boost_ > 0.30f)) {
            bov_env_ = std::max(bov_env_, boost_peak_);
            boost_peak_ = boost_;
        }
        prev_thr_ = thr_s_;

        const float gain0 = gain_;
        float gain1 = gain0 + (gain_t - gain0) * k_gain;
        if (gain_t == 0.0f && gain1 < 1e-5f) gain1 = 0.0f;
        gain_ = gain1;
        const float gain_step = (gain1 - gain0) / static_cast<float>(n);

        const float rpm = rpm_s_;
        const float thr = thr_s_;
        const float scr = scr_s_;
        const float boost = boost_;
        const float fire_hz = std::max(rpm, 300.0f) * (2.0f / 60.0f);
        const float tau = std::clamp(0.35f / fire_hz, 0.0008f, 0.006f);
        pulse_decay_ = std::exp(-dt / tau);
        tone_lp_.set(700.0f + 4200.0f * thr + rpm * 0.25f, 0.9f, rate);
        pipe_.set(520.0f + rpm * 0.06f, 2.0f, rate);
        const bool tire_on = scr > 1e-4f;
        if (tire_on) {
            tire_l_.set(950.0f + 950.0f * pitch_s_, 5.5f, rate);
            tire_r_.set(985.0f + 950.0f * pitch_s_, 5.5f, rate);
            pan_l_ = std::sqrt(1.0f - pan_s_);
            pan_r_ = std::sqrt(1.0f + pan_s_);
        }

        // ---- Stage 1: 4-lane parallel noise generation (comb, rasp, hiss, road) ------------
        {
#if RX7_HAS_VEC4
            U4 r{rng_[0], rng_[1], rng_[2], rng_[3]};
            constexpr float kNorm = 1.0f / 8388607.5f;
            for (int i = 0; i < n; ++i) {
                r ^= r << 13;
                r ^= r >> 17;
                r ^= r << 5;
                const U4 m = r & 0xFFFFFFu;
                n_comb[i] = static_cast<float>(m[0]) * kNorm - 1.0f;
                n_rasp[i] = static_cast<float>(m[1]) * kNorm - 1.0f;
                n_hiss[i] = static_cast<float>(m[2]) * kNorm - 1.0f;
                n_road[i] = static_cast<float>(m[3]) * kNorm - 1.0f;
            }
            rng_ = {r[0], r[1], r[2], r[3]};
#else
            std::uint32_t r0 = rng_[0], r1 = rng_[1], r2 = rng_[2], r3 = rng_[3];
            constexpr float kNorm = 1.0f / 8388607.5f;
            for (int i = 0; i < n; ++i) {
                r0 ^= r0 << 13; r0 ^= r0 >> 17; r0 ^= r0 << 5;
                r1 ^= r1 << 13; r1 ^= r1 >> 17; r1 ^= r1 << 5;
                r2 ^= r2 << 13; r2 ^= r2 >> 17; r2 ^= r2 << 5;
                r3 ^= r3 << 13; r3 ^= r3 >> 17; r3 ^= r3 << 5;
                n_comb[i] = static_cast<float>(r0 & 0xFFFFFFu) * kNorm - 1.0f;
                n_rasp[i] = static_cast<float>(r1 & 0xFFFFFFu) * kNorm - 1.0f;
                n_hiss[i] = static_cast<float>(r2 & 0xFFFFFFu) * kNorm - 1.0f;
                n_road[i] = static_cast<float>(r3 & 0xFFFFFFu) * kNorm - 1.0f;
            }
            rng_ = {r0, r1, r2, r3};
#endif
        }

        // ---- Stage 2: rotary firing pulses + intake hiss + 6th-order + turbo whistle -------
        {
            const float phase_inc = fire_hz * dt;
            const float lope = 0.22f * (1.0f - std::clamp((rpm - 900.0f) * (1.0f / 2500.0f), 0.0f, 1.0f));
            const bool can_pop = thr < 0.08f && rpm > 3200.0f;
            const float x_base = 0.55f + 0.45f * thr;
            const float x_rasp = 0.18f + 0.35f * thr;
            const float pulse_decay = pulse_decay_;
            float phase = phase_;
            float pulse_env = pulse_env_;
            float attack_env = attack_env_;
            float pulse_amp = pulse_amp_;
            int rotor = rotor_;
            float pop_env = pop_env_;
            std::uint32_t aux = aux_rng_;
            float hiss_lp = hiss_lp_;
            const float hiss_gain = thr * 0.18f;
            const float ord_inc = rpm * (0.1f * dt);
            const float ord_gain = 0.045f * thr;
            float ord_p = order_phase_;
            const float wh_inc = (1800.0f + rpm * 0.55f + boost * 900.0f) * dt;
            const float wh_gain = 0.028f * boost;
            float wh_p = whine_phase_;

            for (int i = 0; i < n; ++i) {
                phase += phase_inc;
                if (phase >= 1.0f) {
                    phase -= 1.0f;
                    pulse_env = 1.0f;
                    attack_env = 1.0f;
                    rotor ^= 1;
                    pulse_amp = (rotor != 0 ? 1.0f : 0.86f) * (1.0f + lope * next_noise(aux));
                    if (can_pop && next_noise(aux) > 0.86f) {
                        pop_env = 0.5f + 0.5f * std::abs(next_noise(aux));
                    }
                } else {
                    pulse_env *= pulse_decay;
                    attack_env *= attack_decay;
                }
                const float pulse = pulse_amp * pulse_env * (1.0f - attack_env);
                buf_x[i] = pulse * (x_base + x_rasp * n_comb[i]);
                buf_rasp[i] = n_rasp[i] * pulse;

                hiss_lp += (n_hiss[i] - hiss_lp) * 0.08f;
                ord_p += ord_inc;
                if (ord_p >= 1.0f) ord_p -= 1.0f;
                wh_p += wh_inc;
                if (wh_p >= 1.0f) wh_p -= 1.0f;
                float extra = hiss_lp * hiss_gain + ord_gain * fast_sin_turns(stab, ord_p);
                if (pop_env > 1e-4f) {
                    extra += next_noise(aux) * pop_env * 0.9f;
                    pop_env *= pop_decay;
                }
                buf_centre[i] = extra;
                buf_dry0[i] = fast_sin_turns(stab, wh_p) * wh_gain;  // temp slot for turbo
            }
            if (pulse_env < 1e-12f) pulse_env = 0.0f;
            if (attack_env < 1e-7f) attack_env = 0.0f;
            phase_ = phase;
            pulse_env_ = pulse_env;
            attack_env_ = attack_env;
            pulse_amp_ = pulse_amp;
            rotor_ = rotor;
            pop_env_ = pop_env;
            aux_rng_ = aux;
            hiss_lp_ = hiss_lp;
            order_phase_ = wrap_unit(ord_p);
            whine_phase_ = wrap_unit(wh_p);
        }

        // ---- Stage 3: explicit 4-lane SIMD state-space SVFs (engine + road/tire) -----------
        const float eng_scale_base =
            (0.55f + 0.25f * std::clamp(rpm * (1.0f / 8000.0f), 0.0f, 1.0f)) * 1.1f;
        const float road_gain = std::min(speed_s_ * (1.0f / 45.0f), 1.0f) * 0.025f;
        const float pipe_g = 0.25f + 0.45f * thr;
        const float rasp_g = 0.08f * thr;

        if (tire_on) {
            std::uint32_t tl = tire_rng_[0], tr = tire_rng_[1];
            constexpr float kNorm = 1.0f / 8388607.5f;
            float vib_p = vib_phase_;
            float sq_p = squeal_phase_;
            const float vib_inc = 6.5f * dt;
            const float f_base = 760.0f + 520.0f * pitch_s_;
            for (int i = 0; i < n; ++i) {
                tl ^= tl << 13; tl ^= tl >> 17; tl ^= tl << 5;
                tr ^= tr << 13; tr ^= tr >> 17; tr ^= tr << 5;
                buf_tl_in[i] = static_cast<float>(tl & 0xFFFFFFu) * kNorm - 1.0f;
                buf_tr_in[i] = static_cast<float>(tr & 0xFFFFFFu) * kNorm - 1.0f;
                vib_p += vib_inc;
                if (vib_p >= 1.0f) vib_p -= 1.0f;
                const float f = f_base * (1.0f + 0.018f * fast_sin_turns(stab, vib_p));
                sq_p += f * dt;
                if (sq_p >= 1.0f) sq_p -= 1.0f;
                float sq2 = sq_p + sq_p;
                if (sq2 >= 1.0f) sq2 -= 1.0f;
                buf_tire_sq[i] = (fast_sin_turns(stab, sq_p) + 0.3f * fast_sin_turns(stab, sq2)) * 0.16f;
            }
            tire_rng_[0] = tl;
            tire_rng_[1] = tr;
            vib_phase_ = vib_p;
            squeal_phase_ = wrap_unit(sq_p);
        }

        {
            const SvfFast e0 = SvfFast::from(tone_lp_);
            const SvfFast e1 = SvfFast::from(body_);
            const SvfFast e2 = SvfFast::from(pipe_);
            const SvfFast e3 = SvfFast::from(rasp_hp_);
            const SvfFast r0 = SvfFast::from(road_hp_);
            const SvfFast t0 = SvfFast::from(tire_l_);
            const SvfFast t1 = SvfFast::from(tire_r_);
            const float k3 = e3.k;
            const float rk = r0.k;
            const float tire_lvl_l = tire_on ? scr * scr * 0.55f * pan_l_ : 0.0f;
            const float tire_lvl_r = tire_on ? scr * scr * 0.55f * pan_r_ : 0.0f;
            float lim_p = limiter_phase_;
            const float lim_inc = 16.0f * dt;

#if RX7_HAS_VEC4
            F4 ic1{e0.ic1, e1.ic1, e2.ic1, e3.ic1};
            F4 ic2{e0.ic2, e1.ic2, e2.ic2, e3.ic2};
            const F4 a1{e0.a1, e1.a1, e2.a1, e3.a1};
            const F4 a2{e0.a2, e1.a2, e2.a2, e3.a2};
            const F4 a3{e0.a3, e1.a3, e2.a3, e3.a3};
            const F4 b11{e0.b11, e1.b11, e2.b11, e3.b11};
            const F4 b12{e0.b12, e1.b12, e2.b12, e3.b12};
            const F4 c1{e0.c1, e1.c1, e2.c1, e3.c1};
            const F4 b21{e0.b21, e1.b21, e2.b21, e3.b21};
            const F4 b22{e0.b22, e1.b22, e2.b22, e3.b22};
            const F4 c2{e0.c2, e1.c2, e2.c2, e3.c2};

            F4 ic1b{r0.ic1, t0.ic1, t1.ic1, 0.0f};
            F4 ic2b{r0.ic2, t0.ic2, t1.ic2, 0.0f};
            const F4 a1b{r0.a1, t0.a1, t1.a1, 0.0f};
            const F4 a2b{r0.a2, t0.a2, t1.a2, 0.0f};
            const F4 a3b{r0.a3, t0.a3, t1.a3, 0.0f};
            const F4 b11b{r0.b11, t0.b11, t1.b11, 0.0f};
            const F4 b12b{r0.b12, t0.b12, t1.b12, 0.0f};
            const F4 c1b{r0.c1, t0.c1, t1.c1, 0.0f};
            const F4 b21b{r0.b21, t0.b21, t1.b21, 0.0f};
            const F4 b22b{r0.b22, t0.b22, t1.b22, 0.0f};
            const F4 c2b{r0.c2, t0.c2, t1.c2, 0.0f};

            for (int i = 0; i < n; ++i) {
                const float x = buf_x[i];
                const F4 u{x, x, x, buf_rasp[i]};
                const F4 p1 = ic1, p2 = ic2;
                const F4 v3 = u - p2;
                const F4 v1 = a1 * p1 + a2 * v3;
                const F4 v2 = p2 + a2 * p1 + a3 * v3;
                ic1 = b11 * p1 + (b12 * p2 + c1 * u);
                ic2 = b22 * p2 + (b21 * p1 + c2 * u);

                const F4 ub{n_road[i], tire_on ? buf_tl_in[i] : 0.0f,
                            tire_on ? buf_tr_in[i] : 0.0f, 0.0f};
                const F4 q1 = ic1b, q2 = ic2b;
                const F4 v3b = ub - q2;
                const F4 v1b = a1b * q1 + a2b * v3b;
                const F4 v2b = q2 + a2b * q1 + a3b * v3b;
                ic1b = b11b * q1 + (b12b * q2 + c1b * ub);
                ic2b = b22b * q2 + (b21b * q1 + c2b * ub);

                const float hp_rasp = u[3] - k3 * v1[3] - v2[3];
                const float engine = v2[0] * 0.9f + v1[1] * 0.9f + v1[2] * pipe_g + hp_rasp * rasp_g +
                                     buf_centre[i];
                float escale = eng_scale_base;
                if (limiter) {
                    lim_p += lim_inc;
                    if (lim_p >= 1.0f) lim_p -= 1.0f;
                    if (lim_p < 0.45f) escale *= 0.15f;
                }
                const float road = (ub[0] - rk * v1b[0] - v2b[0]) * road_gain;
                const float centre = engine * escale + buf_dry0[i] + road;
                if (tire_on) {
                    const float sq = buf_tire_sq[i];
                    buf_dry0[i] = centre + (v1b[1] * 1.6f + sq) * tire_lvl_l;
                    buf_dry1[i] = centre + (v1b[2] * 1.6f + sq) * tire_lvl_r;
                } else {
                    buf_dry0[i] = centre;
                    buf_dry1[i] = centre;
                }
            }
#else
            float ic1[4] = {e0.ic1, e1.ic1, e2.ic1, e3.ic1};
            float ic2[4] = {e0.ic2, e1.ic2, e2.ic2, e3.ic2};
            const float a1[4] = {e0.a1, e1.a1, e2.a1, e3.a1};
            const float a2[4] = {e0.a2, e1.a2, e2.a2, e3.a2};
            const float a3[4] = {e0.a3, e1.a3, e2.a3, e3.a3};
            const float b11[4] = {e0.b11, e1.b11, e2.b11, e3.b11};
            const float b12[4] = {e0.b12, e1.b12, e2.b12, e3.b12};
            const float c1[4] = {e0.c1, e1.c1, e2.c1, e3.c1};
            const float b21[4] = {e0.b21, e1.b21, e2.b21, e3.b21};
            const float b22[4] = {e0.b22, e1.b22, e2.b22, e3.b22};
            const float c2[4] = {e0.c2, e1.c2, e2.c2, e3.c2};

            float ic1b[4] = {r0.ic1, t0.ic1, t1.ic1, 0.0f};
            float ic2b[4] = {r0.ic2, t0.ic2, t1.ic2, 0.0f};
            const float a1b[4] = {r0.a1, t0.a1, t1.a1, 0.0f};
            const float a2b[4] = {r0.a2, t0.a2, t1.a2, 0.0f};
            const float a3b[4] = {r0.a3, t0.a3, t1.a3, 0.0f};
            const float b11b[4] = {r0.b11, t0.b11, t1.b11, 0.0f};
            const float b12b[4] = {r0.b12, t0.b12, t1.b12, 0.0f};
            const float c1b[4] = {r0.c1, t0.c1, t1.c1, 0.0f};
            const float b21b[4] = {r0.b21, t0.b21, t1.b21, 0.0f};
            const float b22b[4] = {r0.b22, t0.b22, t1.b22, 0.0f};
            const float c2b[4] = {r0.c2, t0.c2, t1.c2, 0.0f};

            for (int i = 0; i < n; ++i) {
                const float x = buf_x[i];
                const float v0[4] = {x, x, x, buf_rasp[i]};
                const float v0b[4] = {n_road[i], tire_on ? buf_tl_in[i] : 0.0f,
                                      tire_on ? buf_tr_in[i] : 0.0f, 0.0f};
                float v1[4], v2[4], v1b[4], v2b[4];
                for (int l = 0; l < 4; ++l) {
                    const float p1 = ic1[l], p2 = ic2[l];
                    const float u = v0[l];
                    v1[l] = a1[l] * p1 + a2[l] * (u - p2);
                    v2[l] = p2 + a2[l] * p1 + a3[l] * (u - p2);
                    ic1[l] = b11[l] * p1 + (b12[l] * p2 + c1[l] * u);
                    ic2[l] = b22[l] * p2 + (b21[l] * p1 + c2[l] * u);

                    const float q1 = ic1b[l], q2 = ic2b[l];
                    const float ub = v0b[l];
                    v1b[l] = a1b[l] * q1 + a2b[l] * (ub - q2);
                    v2b[l] = q2 + a2b[l] * q1 + a3b[l] * (ub - q2);
                    ic1b[l] = b11b[l] * q1 + (b12b[l] * q2 + c1b[l] * ub);
                    ic2b[l] = b22b[l] * q2 + (b21b[l] * q1 + c2b[l] * ub);
                }

                const float hp_rasp = v0[3] - k3 * v1[3] - v2[3];
                const float engine = v2[0] * 0.9f + v1[1] * 0.9f + v1[2] * pipe_g + hp_rasp * rasp_g +
                                     buf_centre[i];
                float escale = eng_scale_base;
                if (limiter) {
                    lim_p += lim_inc;
                    if (lim_p >= 1.0f) lim_p -= 1.0f;
                    if (lim_p < 0.45f) escale *= 0.15f;
                }
                const float road = (v0b[0] - rk * v1b[0] - v2b[0]) * road_gain;
                const float centre = engine * escale + buf_dry0[i] + road;
                if (tire_on) {
                    const float sq = buf_tire_sq[i];
                    buf_dry0[i] = centre + (v1b[1] * 1.6f + sq) * tire_lvl_l;
                    buf_dry1[i] = centre + (v1b[2] * 1.6f + sq) * tire_lvl_r;
                } else {
                    buf_dry0[i] = centre;
                    buf_dry1[i] = centre;
                }
            }
#endif
            limiter_phase_ = lim_p;
            tone_lp_.ic1 = ic1[0]; tone_lp_.ic2 = ic2[0];
            body_.ic1 = ic1[1];    body_.ic2 = ic2[1];
            pipe_.ic1 = ic1[2];    pipe_.ic2 = ic2[2];
            rasp_hp_.ic1 = ic1[3]; rasp_hp_.ic2 = ic2[3];
            road_hp_.ic1 = ic1b[0]; road_hp_.ic2 = ic2b[0];
            if (tire_on) {
                tire_l_.ic1 = ic1b[1]; tire_l_.ic2 = ic2b[1];
                tire_r_.ic1 = ic1b[2]; tire_r_.ic2 = ic2b[2];
            }
        }

        // Optional transient voices: BOV and impact thud (zero cost when inactive).
        if (bov_env_ > 1e-4f) {
            float ic1 = bov_bp_.ic1, ic2 = bov_bp_.ic2;
            const float a1 = bov_bp_.a1, a2 = bov_bp_.a2, a3 = bov_bp_.a3;
            float env = bov_env_;
            std::uint32_t aux = aux_rng_;
            for (int i = 0; i < n && env > 1e-4f; ++i) {
                const float v3 = next_noise(aux) - ic2;
                const float v1 = a1 * ic1 + a2 * v3;
                const float v2 = ic2 + a2 * ic1 + a3 * v3;
                ic1 = 2.0f * v1 - ic1;
                ic2 = 2.0f * v2 - ic2;
                const float add = v1 * env * 0.35f;
                buf_dry0[i] += add;
                buf_dry1[i] += add;
                env *= bov_decay;
            }
            bov_bp_.ic1 = ic1; bov_bp_.ic2 = ic2;
            bov_env_ = env;
            aux_rng_ = aux;
        }

        if (thud_env_ > 1e-4f) {
            float ic1 = thud_lp_.ic1, ic2 = thud_lp_.ic2;
            const float a1 = thud_lp_.a1, a2 = thud_lp_.a2, a3 = thud_lp_.a3;
            float env = thud_env_;
            float tp = thud_phase_;
            std::uint32_t aux = aux_rng_;
            for (int i = 0; i < n && env > 1e-4f; ++i) {
                tp = wrap_unit(tp + (42.0f + 78.0f * env) * dt);
                const float v3 = next_noise(aux) - ic2;
                const float v1 = a1 * ic1 + a2 * v3;
                const float v2 = ic2 + a2 * ic1 + a3 * v3;
                ic1 = 2.0f * v1 - ic1;
                ic2 = 2.0f * v2 - ic2;
                const float add = (fast_sin_turns(stab, tp) * 0.8f + v2 * 1.5f) * env;
                buf_dry0[i] += add;
                buf_dry1[i] += add;
                env *= thud_decay;
            }
            thud_lp_.ic1 = ic1; thud_lp_.ic2 = ic2;
            thud_env_ = env;
            thud_phase_ = tp;
            aux_rng_ = aux;
        }

        // ---- Stage 4: garage echo + DC blocker + LUT soft clip + output --------------------
        {
            std::size_t delay_pos = delay_pos_;
            float dc_x0 = dc_x_[0], dc_x1 = dc_x_[1];
            float dc_y0 = dc_y_[0], dc_y1 = dc_y_[1];
            float g = gain0;
            float* dst = out + static_cast<std::ptrdiff_t>(done) * channels;
            if (channels == 2) {
                for (int i = 0; i < n; ++i) {
                    g += gain_step;
                    const std::size_t rl = (delay_pos + kDelay - tap_l) & kDelayMask;
                    const std::size_t rr = (delay_pos + kDelay - tap_r) & kDelayMask;
                    const float echo_l = delay_r[rl];
                    const float echo_r = delay_l[rr];
                    float d0 = buf_dry0[i];
                    float d1 = buf_dry1[i];
                    delay_l[delay_pos] = d0 + 0.12f * echo_l;
                    delay_r[delay_pos] = d1 + 0.12f * echo_r;
                    delay_pos = (delay_pos + 1) & kDelayMask;
                    d0 += 0.22f * echo_l;
                    d1 += 0.22f * echo_r;

                    dc_y0 = d0 - dc_x0 + dc_r * dc_y0;
                    dc_x0 = d0;
                    dc_y1 = d1 - dc_x1 + dc_r * dc_y1;
                    dc_x1 = d1;

                    const float og = 0.75f * g;
                    dst[i * 2] = fast_tanh(ttab, dc_y0 * 1.3f) * og;
                    dst[i * 2 + 1] = fast_tanh(ttab, dc_y1 * 1.3f) * og;
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    g += gain_step;
                    const std::size_t rl = (delay_pos + kDelay - tap_l) & kDelayMask;
                    const std::size_t rr = (delay_pos + kDelay - tap_r) & kDelayMask;
                    const float echo_l = delay_r[rl];
                    const float echo_r = delay_l[rr];
                    float d0 = buf_dry0[i];
                    float d1 = buf_dry1[i];
                    delay_l[delay_pos] = d0 + 0.12f * echo_l;
                    delay_r[delay_pos] = d1 + 0.12f * echo_r;
                    delay_pos = (delay_pos + 1) & kDelayMask;
                    d0 += 0.22f * echo_l;
                    d1 += 0.22f * echo_r;

                    dc_y0 = d0 - dc_x0 + dc_r * dc_y0;
                    dc_x0 = d0;
                    dc_y1 = d1 - dc_x1 + dc_r * dc_y1;
                    dc_x1 = d1;

                    const float og = 0.75f * g;
                    const float w0 = fast_tanh(ttab, dc_y0 * 1.3f) * og;
                    const float w1 = fast_tanh(ttab, dc_y1 * 1.3f) * og;
                    if (channels == 1) {
                        dst[i] = 0.5f * (w0 + w1);
                    } else {
                        dst[i * channels] = w0;
                        dst[i * channels + 1] = w1;
                        const float mono = 0.5f * (w0 + w1);
                        for (int c = 2; c < channels; ++c) dst[i * channels + c] = mono;
                    }
                }
            }
            if (!std::isfinite(dc_y0)) dc_y0 = 0.0f;
            if (!std::isfinite(dc_y1)) dc_y1 = 0.0f;
            delay_pos_ = delay_pos;
            dc_x_[0] = dc_x0; dc_x_[1] = dc_x1;
            dc_y_[0] = dc_y0; dc_y_[1] = dc_y1;
        }

        done += n;
    }

    if (silent && gain_ == 0.0f) {
        at_silence_.store(true, std::memory_order_release);
    }
}

}  // namespace sfx
