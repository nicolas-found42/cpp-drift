#include "drift/synth.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace drift {
namespace {
constexpr double tau = 2.0 * std::numbers::pi;

float safeValue(float value, float low, float high, float fallback) noexcept {
    return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
}

void advancePhase(double& phase, double frequency, double sampleRate) noexcept {
    phase += frequency / sampleRate;
    phase -= std::floor(phase);
}

float sine(double phase) noexcept {
    return static_cast<float>(std::sin(tau * phase));
}

float limit(float sample) noexcept {
    return 0.7F * sample / (1.0F + std::abs(sample));
}
} // namespace

Synthesizer::Synthesizer(int sampleRate) noexcept
    : sampleRate_(static_cast<double>(std::clamp(sampleRate, 8'000, 192'000))),
      delayLeft_(std::min(static_cast<std::size_t>(sampleRate_ * 0.047), delaySize - 1U)),
      delayRight_(std::min(static_cast<std::size_t>(sampleRate_ * 0.073), delaySize - 1U)) {}

float Synthesizer::noise() noexcept {
    noiseState_ ^= noiseState_ << 13U;
    noiseState_ ^= noiseState_ >> 17U;
    noiseState_ ^= noiseState_ << 5U;
    return static_cast<float>(noiseState_ & 0x00FFFFFFU) / 8'388'607.5F - 1.0F;
}

void Synthesizer::render(std::span<float> stereo, const SynthParameters& parameters) noexcept {
    const float targetRpm = safeValue(parameters.rpm, 500.0F, 12'000.0F, 950.0F);
    const float targetThrottle = safeValue(parameters.throttle, 0.0F, 1.0F, 0.0F);
    const float targetSpeed = safeValue(parameters.speed, 0.0F, 150.0F, 0.0F);
    const float targetSlip = safeValue(parameters.tireSlip, 0.0F, 1.0F, 0.0F);
    const float targetPan = safeValue(parameters.lateralPan, -0.7F, 0.7F, 0.0F);
    const float targetGain = parameters.muted || parameters.paused ? 0.0F : 0.76F;
    const float smooth = static_cast<float>(1.0 - std::exp(-1.0 / (0.025 * sampleRate_)));
    const float fade = static_cast<float>(1.0 - std::exp(-1.0 / (0.008 * sampleRate_)));
    const float exhaustCoefficient = static_cast<float>(1.0 - std::exp(-tau * 2800.0 / sampleRate_));
    const float tireLowCoefficient = static_cast<float>(1.0 - std::exp(-tau * 500.0 / sampleRate_));
    const float tireHighCoefficient = static_cast<float>(1.0 - std::exp(-tau * 3900.0 / sampleRate_));
    const float dcCoefficient = static_cast<float>(std::exp(-tau * 18.0 / sampleRate_));
    const std::size_t evenSize = stereo.size() - stereo.size() % 2U;

    for (std::size_t sampleIndex = 0; sampleIndex < evenSize; sampleIndex += 2U) {
        rpm_ += smooth * (targetRpm - rpm_);
        throttle_ += smooth * (targetThrottle - throttle_);
        speed_ += smooth * (targetSpeed - speed_);
        slip_ += smooth * (targetSlip - slip_);
        pan_ += smooth * (targetPan - pan_);
        gain_ += fade * (targetGain - gain_);
        if (targetGain == 0.0F && gain_ < 0.00001F) {
            gain_ = 0.0F;
        }

        const double shaftHz = static_cast<double>(rpm_) / 60.0;
        // A two-rotor Wankel produces two combustion events per shaft revolution.
        advancePhase(enginePhase_, shaftHz * 2.0, sampleRate_);
        advancePhase(rotorPhase_, shaftHz / 3.0, sampleRate_);
        advancePhase(whinePhase_, shaftHz * 6.0, sampleRate_);
        advancePhase(tirePhase_, 1150.0 + static_cast<double>(speed_) * 13.0
                                + 200.0 * static_cast<double>(sine(rotorPhase_)), sampleRate_);

        const float idleBlend = std::clamp((2200.0F - rpm_) / 1400.0F, 0.0F, 1.0F);
        const float brap = 1.0F + 0.32F * idleBlend * sine(rotorPhase_);
        const float harmonic = sine(enginePhase_) + 0.46F * sine(enginePhase_ * 2.0 + 0.04)
                             + 0.26F * sine(enginePhase_ * 3.0 + 0.09)
                             + 0.12F * sine(enginePhase_ * 5.0);
        const float white = noise();
        const float exhaust = harmonic * (0.18F + throttle_ * 0.27F) * brap
                            + white * (0.015F + throttle_ * 0.055F);
        exhaustFilter_ += exhaustCoefficient * (exhaust - exhaustFilter_);
        const float intake = 0.045F * throttle_ * sine(whinePhase_);

        tireLow_ += tireLowCoefficient * (white - tireLow_);
        tireHigh_ += tireHighCoefficient * (white - tireHigh_);
        const float tireBand = tireHigh_ - tireLow_;
        const float rolling = std::clamp(speed_ / 3.0F, 0.0F, 1.0F);
        const float tire = (0.34F * tireBand + 0.10F * sine(tirePhase_)) * slip_ * rolling;

        const float dry = exhaustFilter_ + intake;
        const float dc = dry - dcInput_ + dcCoefficient * dcOutput_;
        dcInput_ = dry;
        dcOutput_ = dc;
        const std::size_t leftIndex = (delayPosition_ + delaySize - delayLeft_) % delaySize;
        const std::size_t rightIndex = (delayPosition_ + delaySize - delayRight_) % delaySize;
        const float leftEcho = delay_[leftIndex];
        const float rightEcho = delay_[rightIndex];
        delay_[delayPosition_] = dc + (leftEcho + rightEcho) * 0.12F;
        delayPosition_ = (delayPosition_ + 1U) % delaySize;

        stereo[sampleIndex] = limit(dc + leftEcho * 0.19F + tire * (1.0F - pan_)) * gain_;
        stereo[sampleIndex + 1U] = limit(dc + rightEcho * 0.19F + tire * (1.0F + pan_)) * gain_;
    }
    if (evenSize < stereo.size()) {
        stereo.back() = 0.0F;
    }
}

} // namespace drift
