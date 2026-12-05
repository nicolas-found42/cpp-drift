#include "synth.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace drift {
namespace {
constexpr double tau = 2.0 * std::numbers::pi;

double bounded(float value, double low, double high) {
    const double converted = static_cast<double>(value);
    return std::isfinite(converted) ? std::clamp(converted, low, high) : low;
}

void advancePhase(double& phase, double frequency, double sampleRate) {
    phase += tau * frequency / sampleRate;
    if (phase >= tau) {
        phase -= tau * std::floor(phase / tau);
    }
}
} // namespace

RotarySynth::RotarySynth(double sampleRate)
    : sampleRate_(std::isfinite(sampleRate) ? std::clamp(sampleRate, 8000.0, 192000.0) : 48000.0) {}

double RotarySynth::noise() {
    noiseState_ ^= noiseState_ << 13U;
    noiseState_ ^= noiseState_ >> 17U;
    noiseState_ ^= noiseState_ << 5U;
    return static_cast<double>(noiseState_) / 2147483647.5 - 1.0;
}

void RotarySynth::render(std::span<float> output, const SoundParameters& parameters) {
    const double rpm = bounded(parameters.rpm, 750.0, 9500.0);
    const double throttle = bounded(parameters.throttle, 0.0, 1.0);
    const double slip = bounded(parameters.tireSlip, 0.0, 1.0);
    const double speed = bounded(parameters.speed, 0.0, 100.0);
    const double targetGain = parameters.muted ? 0.0 : 0.75;
    const double smoothing = 1.0 - std::exp(-1.0 / (0.025 * sampleRate_));
    const double gainSmoothing = 1.0 - std::exp(-1.0 / (0.009 * sampleRate_));
    const double noiseSmoothing = 1.0 - std::exp(-tau * 1400.0 / sampleRate_);
    const double tireSmoothing = 1.0 - std::exp(-tau * 2600.0 / sampleRate_);
    const std::size_t frames = output.size() / 2U;

    for (std::size_t frame = 0; frame < frames; ++frame) {
        smoothRpm_ += smoothing * (rpm - smoothRpm_);
        smoothThrottle_ += smoothing * (throttle - smoothThrottle_);
        smoothSlip_ += smoothing * (slip - smoothSlip_);
        smoothSpeed_ += smoothing * (speed - smoothSpeed_);
        gain_ += gainSmoothing * (targetGain - gain_);

        // A two-rotor Wankel produces two combustion pulses per eccentric-shaft
        // revolution. Harmonics and an uneven idle envelope make its exhaust
        // distinct from a generic sinusoidal engine tone.
        const double shaftFrequency = smoothRpm_ / 60.0;
        advancePhase(shaftPhase_, shaftFrequency, sampleRate_);
        advancePhase(flutterPhase_, 7.1 + smoothRpm_ * 0.00043, sampleRate_);
        const double idle = std::clamp((2100.0 - smoothRpm_) / 1200.0, 0.0, 1.0);
        const double firingPhase = shaftPhase_ * 2.0;
        double rotary = 0.0;
        for (int harmonic = 1; harmonic <= 9; ++harmonic) {
            const double h = static_cast<double>(harmonic);
            if (2.0 * shaftFrequency * h < sampleRate_ * 0.45) {
                rotary += std::sin(firingPhase * h + 0.12 * h) / (h * (1.0 + 0.12 * h));
            }
        }
        const double unevenIdle = 1.0 - 0.27 * idle + 0.27 * idle * std::sin(flutterPhase_);
        const double white = noise();
        exhaustNoise_ += noiseSmoothing * (white - exhaustNoise_);
        tireNoise_ += tireSmoothing * (white - tireNoise_);

        const double engine = (0.095 + 0.17 * smoothThrottle_) * unevenIdle *
            (rotary + 0.30 * std::sin(shaftPhase_));
        const double exhaust = exhaustNoise_ * (0.018 + 0.085 * smoothThrottle_);
        const double road = (white - exhaustNoise_) * std::min(smoothSpeed_ / 45.0, 1.0) * 0.025;
        advancePhase(tirePhase_, 760.0 + 370.0 * smoothSlip_ + 1.2 * smoothSpeed_, sampleRate_);
        const double squeal = smoothSlip_ * (0.075 * std::sin(tirePhase_) +
            0.040 * std::sin(tirePhase_ * 2.0 + 0.4 * std::sin(flutterPhase_)) +
            0.14 * (white - tireNoise_));
        const double combined = engine + exhaust + road + squeal;

        // DC blocker and soft limiting keep large transient parameter changes
        // bounded. Muting ramps the final gain without stopping oscillator phase.
        const double dcBlocked = combined - previousInput_ + 0.995 * previousOutput_;
        previousInput_ = combined;
        previousOutput_ = dcBlocked;
        const double sample = std::tanh(dcBlocked * 1.30) * gain_;
        const double width = 0.020 * smoothSlip_ * std::sin(tirePhase_ * 0.5) * gain_;
        output[frame * 2U] = static_cast<float>(std::clamp(sample - width, -0.95, 0.95));
        output[frame * 2U + 1U] = static_cast<float>(std::clamp(sample + width, -0.95, 0.95));
    }
    if ((output.size() % 2U) != 0U) {
        output.back() = 0.0F;
    }
}
} // namespace drift
