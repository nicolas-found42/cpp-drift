#include "audio_synth.hpp"
#include "math_types.hpp"

#include <cmath>

namespace rx7 {

AudioSynth::AudioSynth(float sampleRate)
    : sampleRate_(sampleRate > 8000.0f ? sampleRate : 44100.0f) {}

void AudioSynth::PushTelemetry(const AudioTelemetry& t) {
    rpm_.store(Clamp(t.rpm, 800.0f, 9200.0f), std::memory_order_relaxed);
    throttle_.store(Clamp(t.throttle, 0.0f, 1.0f), std::memory_order_relaxed);
    boost_.store(Clamp(t.boost, 0.0f, 1.0f), std::memory_order_relaxed);
    bovTimer_.store(Clamp(t.bovTimer, 0.0f, 1.0f), std::memory_order_relaxed);
    tireSlip_.store(Clamp(t.tireSlip, 0.0f, 1.0f), std::memory_order_relaxed);
    speedKmh_.store(Clamp(t.speedKmh, 0.0f, 220.0f), std::memory_order_relaxed);

    if (t.impactSpeed > 1.2f) {
        float prev = pendingImpact_.load(std::memory_order_relaxed);
        if (t.impactSpeed > prev) {
            pendingImpact_.store(t.impactSpeed, std::memory_order_relaxed);
        }
    }
}

void AudioSynth::SetMuted(bool muted) {
    muted_.store(muted, std::memory_order_relaxed);
}

void AudioSynth::ToggleMute() {
    bool cur = muted_.load(std::memory_order_relaxed);
    muted_.store(!cur, std::memory_order_relaxed);
}

float AudioSynth::NextNoise() {
    noiseState_ ^= noiseState_ << 13;
    noiseState_ ^= noiseState_ >> 17;
    noiseState_ ^= noiseState_ << 5;
    return (static_cast<float>(noiseState_ & 0xFFFFu) / 32767.5f) - 1.0f;
}

void AudioSynth::RenderMonoFloat(float* outBuffer, unsigned int frames) {
    if (!outBuffer || frames == 0) return;

    const float targetRpm      = rpm_.load(std::memory_order_relaxed);
    const float targetThrottle = throttle_.load(std::memory_order_relaxed);
    const float boostVal       = boost_.load(std::memory_order_relaxed);
    const float bovVal         = bovTimer_.load(std::memory_order_relaxed);
    const float targetSlip     = tireSlip_.load(std::memory_order_relaxed);
    const float speedVal       = speedKmh_.load(std::memory_order_relaxed);
    const bool  isMuted        = muted_.load(std::memory_order_relaxed);

    const float hit = pendingImpact_.exchange(0.0f, std::memory_order_relaxed);
    if (hit > 1.2f) {
        thudEnv_ = Clamp(hit / 12.0f, 0.25f, 1.0f);
        thudPhase_ = 0.0f;
    }

    const float invSr = 1.0f / sampleRate_;
    const float muteTarget = isMuted ? 0.0f : 1.0f;
    const float muteStep = 1.0f / (0.012f * sampleRate_); // 12 ms smooth fade

    for (unsigned int i = 0; i < frames; ++i) {
        masterGain_ = MoveToward(masterGain_, muteTarget, muteStep);

        smoothRpm_      += (targetRpm - smoothRpm_) * 0.0025f;
        smoothThrottle_ += (targetThrottle - smoothThrottle_) * 0.003f;
        smoothSlip_     += (targetSlip - smoothSlip_) * 0.004f;

        // 1. 13B-REW Twin-Rotor Wankel Engine
        const float firingHz = (smoothRpm_ / 60.0f) * 2.0f;
        rotaryPhase_ += firingHz * invSr;
        if (rotaryPhase_ >= 1.0f) rotaryPhase_ -= 1.0f;

        brapPhase_ += (firingHz * 0.22f) * invSr;
        if (brapPhase_ >= 1.0f) brapPhase_ -= 1.0f;
        const float idleFactor = Clamp((2200.0f - smoothRpm_) / 1200.0f, 0.0f, 1.0f);
        const float brapMod = 1.0f - idleFactor * 0.36f * (0.5f + 0.5f * std::sin(kTwoPi * brapPhase_));

        const float p = kTwoPi * rotaryPhase_;
        const float h1 = std::sin(p);
        const float h2 = std::sin(2.0f * p + 0.3f) * 0.65f;
        const float h3 = std::sin(3.0f * p + 0.7f) * (0.48f + 0.25f * smoothThrottle_);
        const float h5 = std::sin(5.0f * p) * (0.22f + 0.28f * Clamp((smoothRpm_ - 3500.0f) / 5000.0f, 0.0f, 1.0f));
        const float sawBite = (2.0f * rotaryPhase_ - 1.0f) * (0.18f + 0.22f * smoothThrottle_);

        float rawEngine = (h1 + h2 + h3 + h5 + sawBite) * 0.34f * brapMod;
        rawEngine = std::tanh(rawEngine * (1.2f + 1.1f * smoothThrottle_));
        const float lpAlpha = Clamp(0.14f + (smoothRpm_ / 9000.0f) * 0.45f + smoothThrottle_ * 0.2f, 0.1f, 0.85f);
        engLp_ += lpAlpha * (rawEngine - engLp_);
        const float engineGain = 0.22f + 0.20f * smoothThrottle_ + 0.10f * Clamp(smoothRpm_ / 8500.0f, 0.0f, 1.0f);
        float sample = engLp_ * engineGain;

        // 2. Twin-Turbo Spool Whine + Lift-Off Blow-Off Valve Flutter
        const float turboHz = 1650.0f + boostVal * 2700.0f;
        turboPhase_ += turboHz * invSr;
        if (turboPhase_ >= 1.0f) turboPhase_ -= 1.0f;
        sample += std::sin(kTwoPi * turboPhase_) * boostVal * 0.035f;

        if (bovVal > 0.01f) {
            bovPhase_ += 24.0f * invSr;
            if (bovPhase_ >= 1.0f) bovPhase_ -= 1.0f;
            const float pulse = std::max(0.0f, std::sin(kTwoPi * bovPhase_));
            sample += NextNoise() * pulse * bovVal * 0.11f;
        }

        // 3. Tire Screech on Garage Concrete (Dual Resonant Bandpass Noise)
        if (smoothSlip_ > 0.02f) {
            const float n = NextNoise();
            const float f1 = Clamp((820.0f + speedVal * 4.2f + smoothSlip_ * 160.0f) * invSr * kTwoPi, 0.05f, 0.9f);
            const float f2 = Clamp((1680.0f + speedVal * 6.5f) * invSr * kTwoPi, 0.08f, 1.1f);
            const float q1 = 0.14f;
            const float q2 = 0.18f;

            bp1Low_ += f1 * bp1Band_;
            float hp1 = n - bp1Low_ - q1 * bp1Band_;
            bp1Band_ += f1 * hp1;

            bp2Low_ += f2 * bp2Band_;
            float hp2 = n - bp2Low_ - q2 * bp2Band_;
            bp2Band_ += f2 * hp2;

            const float screech = std::tanh((bp1Band_ * 0.65f + bp2Band_ * 0.45f) * 1.4f);
            sample += screech * smoothSlip_ * 0.24f;
        }

        // 4. Concrete Wall / Pillar Impact Thud
        if (thudEnv_ > 0.001f) {
            const float thudHz = 42.0f + 78.0f * thudEnv_;
            thudPhase_ += thudHz * invSr;
            if (thudPhase_ >= 1.0f) thudPhase_ -= 1.0f;
            const float thud = (std::sin(kTwoPi * thudPhase_) * 0.78f + NextNoise() * 0.22f) * thudEnv_;
            sample += thud * 0.45f;
            thudEnv_ *= std::exp(-16.0f * invSr);
        }

        outBuffer[i] = Clamp(sample * masterGain_, -0.95f, 0.95f);
    }
}

} // namespace rx7

