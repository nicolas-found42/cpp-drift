#include "audio.hpp"
#include <cmath>
#include <cstdio>

namespace snd {

namespace {
struct Voices {
  float ph1 = 0, ph2 = 0, impPh = 0;
  uint32_t rng = 0x12345678u;
  float lpN = 0, bp = 0, lp = 0;
  float impactEnv = 0, muteGain = 1;
  float rpmS = 900, thrS = 0, slipS = 0;
  uint32_t lastSeq = 0;
};
Voices g_voices; // touched only on the audio thread

inline float noise(uint32_t& rng) {
  rng = rng * 1664525u + 1013904223u;
  return static_cast<float>(rng >> 8) * (1.0f / 8388608.0f) - 1.0f;
}
} // namespace

bool Audio::start() {
  SDL_AudioSpec desired{};
  desired.freq = 48000;
  desired.format = AUDIO_F32SYS;
  desired.channels = 2;
  desired.samples = 512;
  desired.callback = &Audio::callback;
  desired.userdata = this;
  SDL_AudioSpec obtained{};
  dev_ = SDL_OpenAudioDevice(nullptr, 0, &desired, &obtained, 0);
  if (dev_ == 0) {
    std::printf("audio unavailable (%s); running silent\n", SDL_GetError());
    return false;
  }
  sampleRate_ = static_cast<float>(obtained.freq);
  SDL_PauseAudioDevice(dev_, 0);
  return true;
}

void Audio::shutdown() {
  if (dev_ != 0) {
    SDL_CloseAudioDevice(dev_);
    dev_ = 0;
  }
}

void Audio::update(float rpm, float throttle, float slip, float speed) {
  state_.rpm.store(rpm, std::memory_order_relaxed);
  state_.throttle.store(throttle, std::memory_order_relaxed);
  state_.slip.store(slip, std::memory_order_relaxed);
  state_.speed.store(speed, std::memory_order_relaxed);
}

void Audio::toggleMute() {
  state_.muted.store(!state_.muted.load(std::memory_order_relaxed),
                     std::memory_order_relaxed);
}

void Audio::callback(void* userdata, Uint8* stream, int len) {
  auto* self = static_cast<Audio*>(userdata);
  const SharedState& st = self->state_;
  Voices& v = g_voices;
  const float sr = self->sampleRate_;
  const float inv = 1.0f / sr;
  const float twoPi = 6.28318530718f;
  const float amps[6] = {1.0f, 0.55f, 0.38f, 0.25f, 0.17f, 0.11f};
  const float svfF = 2.0f * std::sin(3.14159265f * 1300.0f / sr);
  const float impDecay = std::exp(-inv / 0.10f);
  auto* out = reinterpret_cast<float*>(stream);
  int frames = len / 8; // 2 channels * 4 bytes

  float rpmT = st.rpm.load(std::memory_order_relaxed);
  float thrT = st.throttle.load(std::memory_order_relaxed);
  float slipT = st.slip.load(std::memory_order_relaxed);
  uint32_t seq = st.impactSeq.load(std::memory_order_relaxed);
  float muteT = st.muted.load(std::memory_order_relaxed) ? 0.0f : 1.0f;

  for (int i = 0; i < frames; ++i) {
    v.rpmS += (rpmT - v.rpmS) * 0.0015f;
    v.thrS += (thrT - v.thrS) * 0.0015f;
    v.slipS += (slipT - v.slipS) * 0.002f;
    v.muteGain += (muteT - v.muteGain) * 0.001f;
    if (seq != v.lastSeq) { v.impactEnv = 1.0f; v.lastSeq = seq; }

    // 13B rotary: two rotor banks, half-cycle firing offset, slight detune.
    float f0 = v.rpmS / 60.0f * 2.0f;
    v.ph1 += f0 * inv;
    v.ph2 += f0 * 1.004f * inv;
    if (v.ph1 > 1.0f) v.ph1 -= 1.0f;
    if (v.ph2 > 1.0f) v.ph2 -= 1.0f;
    float eng = 0.0f;
    for (int k = 0; k < 6; ++k) {
      float fk = static_cast<float>(k + 1);
      float a = amps[k] * (k >= 2 ? (0.6f + 0.4f * v.thrS) : 1.0f);
      eng += a * std::sin(twoPi * fk * v.ph1);
      eng += a * 0.8f * std::sin(twoPi * fk * (v.ph2 + 0.5f));
    }
    eng += 0.4f * std::sin(twoPi * v.ph1 * 0.5f) * (1.0f - v.thrS * 0.5f); // idle brap

    float n = noise(v.rng);
    v.lpN += (n - v.lpN) * 0.08f;
    float intake = v.lpN * v.thrS;

    // Resonant bandpass noise = tire screech.
    float hp = n - v.lp - 0.08f * v.bp;
    v.bp += svfF * hp;
    v.lp += svfF * v.bp;
    float screech = v.bp * v.slipS * 1.4f;

    v.impactEnv *= impDecay;
    v.impPh += 65.0f * inv;
    if (v.impPh > 1.0f) v.impPh -= 1.0f;
    float impact = (std::sin(twoPi * v.impPh) * 0.7f + n * 0.5f) * v.impactEnv;

    float mix = eng * 0.20f * (0.35f + 0.65f * v.thrS) + intake * 0.18f +
                screech + impact * 0.8f;
    float s = std::tanh(mix * 1.6f) * 0.55f * v.muteGain;
    out[2 * static_cast<std::size_t>(i)] = s;
    out[2 * static_cast<std::size_t>(i) + 1] = s;
  }
}

} // namespace snd
