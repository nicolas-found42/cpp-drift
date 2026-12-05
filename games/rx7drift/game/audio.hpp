// audio.hpp — real-time synthesized 13B-REW rotary, tyre screech and impacts via SDL2 audio.
#pragma once

#include <atomic>
#include <cstdint>

#include <SDL.h>

namespace sfx {

/// Zavalishin TPT state-variable filter (stable under fast modulation).
struct Svf {
    float ic1{0}, ic2{0};
    float a1{0}, a2{0}, a3{0}, k{1};
    void set(float fc, float q, float fs);
    void process(float v0, float& lp, float& bp, float& hp);
};

class EngineAudio {
public:
    EngineAudio() = default;
    EngineAudio(const EngineAudio&) = delete;
    EngineAudio& operator=(const EngineAudio&) = delete;
    ~EngineAudio() { close(); }

    /// Opens the default output device (SDL_INIT_AUDIO must already be initialised).
    bool open();
    void close();
    bool is_open() const { return device_ != 0; }

    // Thread-safe setters (called from the game thread every frame).
    void set_engine(float rpm, float throttle, bool limiter, float boost = 0.0f);
    void set_tires(float screech, float pitch);
    void trigger_impact(float strength);
    void set_muted(bool muted) { muted_.store(muted, std::memory_order_relaxed); }
    bool muted() const { return muted_.load(std::memory_order_relaxed); }
    void toggle_mute() { set_muted(!muted()); }

private:
    static void SDLCALL callback(void* user, Uint8* stream, int len);
    void render(float* out, int frames);
    float noise();

    SDL_AudioDeviceID device_{0};
    float rate_{48000.0f};
    int channels_{2};

    std::atomic<float> rpm_{950.0f};
    std::atomic<float> throttle_{0.0f};
    std::atomic<float> boost_in_{0.0f};
    std::atomic<bool> limiter_{false};
    std::atomic<float> screech_{0.0f};
    std::atomic<float> screech_pitch_{0.5f};
    std::atomic<std::uint32_t> impact_seq_{0};
    std::atomic<float> impact_strength_{0.0f};
    std::atomic<bool> muted_{false};

    // ---- audio-thread state ----
    std::uint32_t rng_{0x12345678u};
    float rpm_s_{950.0f}, thr_s_{0.0f}, scr_s_{0.0f}, pitch_s_{0.5f};
    float gain_{0.0f};
    float phase_{0.0f};          ///< firing phase 0..1
    float since_fire_{0.0f};     ///< seconds since the last rotor face fired
    float pulse_amp_{1.0f};
    int rotor_{0};
    float pop_env_{0.0f};
    float boost_{0.0f};
    float boost_peak_{0.0f};
    float bov_env_{0.0f};
    float prev_thr_{0.0f};
    float whine_phase_{0.0f};
    float squeal_phase_{0.0f};
    float vib_phase_{0.0f};
    float limiter_phase_{0.0f};
    float thud_env_{0.0f};
    float thud_phase_{0.0f};
    std::uint32_t seen_impact_{0};
    int coef_counter_{0};
    Svf body_, pipe_, tone_lp_, rasp_hp_, tire_bp_, bov_bp_, thud_lp_;
};

}  // namespace sfx
