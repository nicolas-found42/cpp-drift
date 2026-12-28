// synth.hpp — the 13B-REW / tyre / impact synthesizer, free of SDL so tests can render it.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace sfx {

/// Zavalishin TPT state-variable filter (stable under fast modulation).
struct Svf {
    float ic1{0}, ic2{0};
    float a1{0}, a2{0}, a3{0}, k{1};
    void set(float fc, float q, float fs);
    void process(float v0, float& lp, float& bp, float& hp);
};

/// Setters are called from the game thread and render() from the audio thread; every input is
/// an atomic and every value is sanitized, so NaN or out-of-range input cannot reach the DSP.
class Synth {
public:
    explicit Synth(float sample_rate = 48000.0f);

    void set_engine(float rpm, float throttle, bool limiter, float boost = 0.0f);
    void set_tires(float screech, float pitch);
    /// Car speed (m/s, road noise) and yaw rate (rad/s, stereo pan of the tyres).
    void set_motion(float speed, float yaw_rate);
    void trigger_impact(float strength);
    void set_muted(bool muted) { muted_.store(muted, std::memory_order_relaxed); }
    bool muted() const { return muted_.load(std::memory_order_relaxed); }
    /// Paused or minimised: ramps to exact silence like mute, without touching the mute key.
    void set_suspended(bool s) { suspended_.store(s, std::memory_order_relaxed); }
    bool suspended() const { return suspended_.load(std::memory_order_relaxed); }
    /// True once mute/suspend has ramped all the way to exact zero output.
    bool is_silent() const { return at_silence_.load(std::memory_order_acquire); }

    /// Interleaved float output; channels 1 or 2 (more are filled with the mono mix).
    void render(float* out, int frames, int channels);
    float sample_rate() const { return rate_; }

private:
    float noise();

    float rate_;
    std::atomic<float> rpm_{950.0f};
    std::atomic<float> throttle_{0.0f};
    std::atomic<float> boost_in_{0.0f};
    std::atomic<bool> limiter_{false};
    std::atomic<float> screech_{0.0f};
    std::atomic<float> screech_pitch_{0.5f};
    std::atomic<float> speed_{0.0f};
    std::atomic<float> yaw_rate_{0.0f};
    std::atomic<std::uint32_t> impact_seq_{0};
    std::atomic<float> impact_strength_{0.0f};
    std::atomic<bool> muted_{false};
    std::atomic<bool> suspended_{false};
    std::atomic<bool> at_silence_{true};

    // Precomputed sample-rate constants (per-sample and per-64-sample control block).
    static constexpr int kBlock = 64;
    float dt_{0.0f};
    float k_rpm_b_{0.0f}, k_thr_b_{0.0f}, k_scr_up_b_{0.0f}, k_scr_dn_b_{0.0f};
    float k_gain_b_{0.0f}, k_boost_b_{0.0f}, k_slow_b_{0.0f};
    float pop_decay_{0.0f}, bov_decay_{0.0f}, thud_decay_{0.0f}, attack_decay_{0.0f};
    float dc_r_{0.0f};

    // ---- audio-thread state ----
    std::array<std::uint32_t, 4> rng_{0x12345678u, 0x9E3779B9u, 0x7F4A7C15u, 0xD1B54A32u};
    std::array<std::uint32_t, 4> tire_rng_{0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u};
    std::uint32_t aux_rng_{0xA5A5A5A5u};
    float rpm_s_{950.0f}, thr_s_{0.0f}, scr_s_{0.0f}, pitch_s_{0.5f}, speed_s_{0.0f}, pan_s_{0.0f};
    float pan_l_{1.0f}, pan_r_{1.0f};
    float gain_{0.0f};
    float phase_{0.0f};       ///< firing phase 0..1
    float pulse_env_{1.0f};   ///< exp(-since_fire / tau)
    float attack_env_{1.0f};  ///< exp(-since_fire / 0.00025)
    float pulse_decay_{0.99f};
    float pulse_amp_{1.0f};
    int rotor_{0};
    float pop_env_{0.0f};
    float boost_{0.0f};
    float boost_peak_{0.0f};
    float bov_env_{0.0f};
    float prev_thr_{0.0f};
    float whine_phase_{0.0f};
    float order_phase_{0.0f};
    float squeal_phase_{0.0f};
    float vib_phase_{0.0f};
    float limiter_phase_{0.0f};
    float thud_env_{0.0f};
    float thud_phase_{0.0f};
    float hiss_lp_{0.0f};
    std::uint32_t seen_impact_{0};
    Svf body_, pipe_, tone_lp_, rasp_hp_, tire_l_, tire_r_, bov_bp_, thud_lp_, road_hp_;
    // Garage echo: cross-fed taps at 47 ms (left) and 73 ms (right).
    static constexpr std::size_t kDelay = 16384;
    std::vector<float> delay_l_, delay_r_;
    std::size_t delay_pos_{0};
    std::size_t tap_l_{0}, tap_r_{0};
    // DC blockers ahead of the soft clipper.
    std::array<float, 2> dc_x_{}, dc_y_{};
};

}  // namespace sfx
