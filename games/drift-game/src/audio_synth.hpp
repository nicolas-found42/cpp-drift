#pragma once

#include <atomic>
#include <cstdint>

namespace rx7 {

struct AudioTelemetry {
    float rpm = 1050.0f;
    float throttle = 0.0f;
    float boost = 0.0f;
    float bovTimer = 0.0f;
    float tireSlip = 0.0f;
    float speedKmh = 0.0f;
    float impactSpeed = 0.0f;
};

// Lock-free procedural audio engine for 13B-REW rotary engine, turbo spool/BOV,
// filtered tire screech, collision thud, and click-free mute ramping.
class AudioSynth {
public:
    explicit AudioSynth(float sampleRate = 44100.0f);

    void PushTelemetry(const AudioTelemetry& t);
    void SetMuted(bool muted);
    bool IsMuted() const { return muted_.load(std::memory_order_relaxed); }
    void ToggleMute();

    void RenderMonoFloat(float* outBuffer, unsigned int frames);

private:
    float sampleRate_ = 44100.0f;

    std::atomic<float> rpm_{1050.0f};
    std::atomic<float> throttle_{0.0f};
    std::atomic<float> boost_{0.0f};
    std::atomic<float> bovTimer_{0.0f};
    std::atomic<float> tireSlip_{0.0f};
    std::atomic<float> speedKmh_{0.0f};
    std::atomic<float> pendingImpact_{0.0f};
    std::atomic<bool>  muted_{false};

    float masterGain_ = 1.0f;
    float smoothRpm_ = 1050.0f;
    float smoothThrottle_ = 0.0f;
    float smoothSlip_ = 0.0f;

    float rotaryPhase_ = 0.0f;
    float brapPhase_ = 0.0f;
    float turboPhase_ = 0.0f;
    float bovPhase_ = 0.0f;

    float thudEnv_ = 0.0f;
    float thudPhase_ = 0.0f;

    float bp1Low_ = 0.0f, bp1Band_ = 0.0f;
    float bp2Low_ = 0.0f, bp2Band_ = 0.0f;
    float engLp_ = 0.0f;

    uint32_t noiseState_ = 0x12345678u;
    float NextNoise();
};

} // namespace rx7

