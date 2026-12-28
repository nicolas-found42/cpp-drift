// audio.hpp — plays the sfx::Synth (13B-REW rotary, tyres, impacts) through an SDL2 device.
#pragma once

#include <memory>

#include <SDL.h>

#include "synth.hpp"

namespace sfx {

class EngineAudio {
public:
    EngineAudio() : synth_(std::make_unique<Synth>()) {}
    EngineAudio(const EngineAudio&) = delete;
    EngineAudio& operator=(const EngineAudio&) = delete;
    ~EngineAudio() { close(); }

    /// Opens the default output device (SDL_INIT_AUDIO must already be initialised). The device
    /// stays paused until the first set_engine() so it never plays default parameters.
    bool open();
    void close();
    bool is_open() const { return device_ != 0; }

    // Thread-safe setters (called from the game thread every frame).
    void set_engine(float rpm, float throttle, bool limiter, float boost = 0.0f);
    void set_tires(float screech, float pitch) { synth_->set_tires(screech, pitch); }
    void set_motion(float speed, float yaw_rate) { synth_->set_motion(speed, yaw_rate); }
    void trigger_impact(float strength) { synth_->trigger_impact(strength); }
    void set_muted(bool muted);
    bool muted() const { return synth_->muted(); }
    void toggle_mute() { set_muted(!muted()); }
    void set_suspended(bool s);

private:
    static void SDLCALL callback(void* user, Uint8* stream, int len);
    void sync_device_state();

    std::unique_ptr<Synth> synth_;
    SDL_AudioDeviceID device_{0};
    int channels_{2};
    bool has_engine_{false};
    bool device_paused_{true};
};

}  // namespace sfx
