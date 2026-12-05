#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace rx7::app {

namespace {

constexpr float kTwoPiF = 2.0f * std::numbers::pi_v<float>;

float nextWhiteNoise(uint32_t& state) noexcept {
  state ^= state << 13U;
  state ^= state >> 17U;
  state ^= state << 5U;
  return (static_cast<float>(state & 0x00FFFFFFU) / static_cast<float>(0x00800000U)) - 1.0f;
}

}  // namespace

RotaryAudioEngine::~RotaryAudioEngine() { shutdown(); }

bool RotaryAudioEngine::init() {
  SDL_AudioSpec desired{};
  desired.freq = 48000;
  desired.format = AUDIO_F32SYS;
  desired.channels = 2;
  desired.samples = 512;
  desired.callback = &RotaryAudioEngine::sdlCallback;
  desired.userdata = this;

  SDL_AudioSpec obtained{};
  m_deviceId = SDL_OpenAudioDevice(nullptr, 0, &desired, &obtained, 0);
  if (m_deviceId == 0) {
    return false;
  }

  m_sampleRate = (obtained.freq > 0) ? obtained.freq : 48000;
  SDL_PauseAudioDevice(m_deviceId, 0);
  return true;
}

void RotaryAudioEngine::shutdown() {
  if (m_deviceId != 0) {
    SDL_CloseAudioDevice(m_deviceId);
    m_deviceId = 0;
  }
}

void RotaryAudioEngine::updateTelemetry(float rpm,
                                        float throttle,
                                        float screech,
                                        float impactSpeed) noexcept {
  m_rpm.store(std::clamp(rpm, 900.0f, 9000.0f), std::memory_order_relaxed);
  m_throttle.store(std::clamp(throttle, 0.0f, 1.0f), std::memory_order_relaxed);
  m_screech.store(std::clamp(screech, 0.0f, 1.0f), std::memory_order_relaxed);

  if (impactSpeed > 1.2f) {
    float prev = m_pendingImpact.load(std::memory_order_relaxed);
    if (impactSpeed > prev) {
      m_pendingImpact.store(std::min(impactSpeed, 25.0f), std::memory_order_relaxed);
    }
  }
}

void RotaryAudioEngine::toggleMute() noexcept {
  const bool nowMuted = !m_muted.load(std::memory_order_relaxed);
  m_muted.store(nowMuted, std::memory_order_relaxed);
}

void RotaryAudioEngine::sdlCallback(void* userdata, Uint8* stream, int len) {
  if (userdata == nullptr || stream == nullptr || len <= 0) {
    return;
  }
  auto* engine = static_cast<RotaryAudioEngine*>(userdata);
  const std::size_t frameCount = static_cast<std::size_t>(len) / (sizeof(float) * 2U);
  engine->synthesize(reinterpret_cast<float*>(stream), frameCount);
}

void RotaryAudioEngine::synthesize(float* outStereo, std::size_t frameCount) noexcept {
  const float invSr = 1.0f / static_cast<float>(m_sampleRate);
  const float targetRpm = m_rpm.load(std::memory_order_relaxed);
  const float throttle = m_throttle.load(std::memory_order_relaxed);
  const float targetScreech = m_screech.load(std::memory_order_relaxed);
  const float targetMuteGain = m_muted.load(std::memory_order_relaxed) ? 0.0f : 1.0f;

  const float impact = m_pendingImpact.exchange(0.0f, std::memory_order_relaxed);
  if (impact > 0.0f) {
    m_thudEnv = std::clamp(impact / 14.0f, 0.18f, 1.0f);
  }

  for (std::size_t i = 0; i < frameCount; ++i) {
    m_smoothRpm += (targetRpm - m_smoothRpm) * 0.0025f;
    m_smoothScreech += (targetScreech - m_smoothScreech) * 0.003f;
    m_muteGain += (targetMuteGain - m_muteGain) * 0.0015f;

    // 13B-REW twin-rotor firing signature:
    // 2 combustion pulses per eccentric shaft revolution -> distinctive smooth high-revving buzz
    const float baseFreq = (m_smoothRpm / 60.0f) * 2.0f;
    m_phaseMain += baseFreq * invSr;
    if (m_phaseMain >= 1.0f) {
      m_phaseMain -= 1.0f;
    }

    // Idle "brap" sub-harmonic modulation
    m_phaseSub += (baseFreq * 0.5f) * invSr;
    if (m_phaseSub >= 1.0f) {
      m_phaseSub -= 1.0f;
    }

    // Twin-turbocharger spool whine above 3800 RPM
    const float turboFreq = 1400.0f + std::max(0.0f, m_smoothRpm - 3200.0f) * 0.52f;
    m_phaseTurbo += turboFreq * invSr;
    if (m_phaseTurbo >= 1.0f) {
      m_phaseTurbo -= 1.0f;
    }

    const float p1 = m_phaseMain * kTwoPiF;
    const float pSub = m_phaseSub * kTwoPiF;

    const float brapMod = 0.85f + 0.15f * std::sin(pSub);
    const float rotaryRaw =
        0.52f * std::sin(p1) +
        0.34f * std::sin(2.0f * p1 + 0.4f) +
        0.22f * std::sin(3.0f * p1) +
        0.12f * std::sin(4.0f * p1);
    const float rotaryShaped = std::tanh(rotaryRaw * (1.25f + throttle * 1.45f)) * brapMod;

    const float turboAmt = std::clamp((m_smoothRpm - 3800.0f) / 4200.0f, 0.0f, 1.0f) *
                           (0.18f + 0.82f * throttle);
    const float turboWhine = std::sin(m_phaseTurbo * kTwoPiF) * turboAmt * 0.055f;

    const float engineVol = 0.14f + 0.12f * throttle + 0.06f * ((m_smoothRpm - 950.0f) / 7600.0f);
    const float engineSample = rotaryShaped * engineVol + turboWhine;

    // Dual-resonator bandpass noise for Tokyo concrete parking garage tire screech
    const float noise = nextWhiteNoise(m_rngState);
    const float f1 = 920.0f + m_smoothScreech * 260.0f;
    const float f2 = 1480.0f + m_smoothScreech * 310.0f;
    const float w1 = kTwoPiF * f1 * invSr;
    const float w2 = kTwoPiF * f2 * invSr;
    const float r1 = 0.985f;
    const float r2 = 0.982f;

    const float bp1 = (1.0f - r1) * noise + 2.0f * r1 * std::cos(w1) * m_bp1Y1 - r1 * r1 * m_bp1Y2;
    m_bp1Y2 = m_bp1Y1;
    m_bp1Y1 = bp1;

    const float bp2 = (1.0f - r2) * noise + 2.0f * r2 * std::cos(w2) * m_bp2Y1 - r2 * r2 * m_bp2Y2;
    m_bp2Y2 = m_bp2Y1;
    m_bp2Y1 = bp2;

    const float screechSample = std::tanh((bp1 * 1.4f + bp2 * 0.9f) * 5.0f) * m_smoothScreech * 0.19f;

    // Collision thud
    float thudSample = 0.0f;
    if (m_thudEnv > 0.001f) {
      const float thudFreq = 42.0f + 78.0f * m_thudEnv;
      m_thudPhase += thudFreq * invSr;
      if (m_thudPhase >= 1.0f) {
        m_thudPhase -= 1.0f;
      }
      thudSample = (std::sin(m_thudPhase * kTwoPiF) * 0.7f + noise * 0.3f) * m_thudEnv * 0.42f;
      m_thudEnv *= std::exp(-16.0f * invSr);
    }

    const float mixed = std::clamp((engineSample + screechSample + thudSample) * m_muteGain, -0.95f, 0.95f);
    outStereo[i * 2U] = mixed;
    outStereo[i * 2U + 1U] = mixed;
  }
}

}  // namespace rx7::app
