#pragma once

#include <cstdint>
#include <span>

namespace drift {

struct SoundParameters {
    float rpm{1050.0F};
    float throttle{};
    float tireSlip{};
    float speed{};
    bool muted{};
};

// Dependency-free, allocation-free PCM synthesis. One instance belongs to one
// audio callback thread; only immutable parameter snapshots cross that boundary.
class RotarySynth {
public:
    explicit RotarySynth(double sampleRate = 48000.0);
    void render(std::span<float> interleavedStereo, const SoundParameters& parameters);
private:
    double sampleRate_;
    double shaftPhase_{};
    double tirePhase_{};
    double flutterPhase_{};
    double smoothRpm_{1050.0};
    double smoothThrottle_{};
    double smoothSlip_{};
    double smoothSpeed_{};
    double gain_{};
    double exhaustNoise_{};
    double tireNoise_{};
    double previousInput_{};
    double previousOutput_{};
    std::uint32_t noiseState_{0x713bc491U};

    double noise();
};
} // namespace drift
