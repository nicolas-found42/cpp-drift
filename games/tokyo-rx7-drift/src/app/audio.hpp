#pragma once

#include <SDL.h>

#include <atomic>
#include <cstdint>

namespace rx7::app {

class RotaryAudioEngine {
 public:
  RotaryAudioEngine() = default;
  ~RotaryAudioEngine();

  RotaryAudioEngine(const RotaryAudioEngine&) = delete;
  RotaryAudioEngine& operator=(const RotaryAudioEngine&) = delete;

  bool init();
  void shutdown();

  void updateTelemetry(float rpm, float throttle, float screech, float impactSpeed) noexcept;
  void toggleMute() noexcept;
  [[nodiscard]] bool isMuted() const noexcept { return m_muted.load(std::memory_order_relaxed); }

 private:
  static void sdlCallback(void* userdata, Uint8* stream, int len);
  void synthesize(float* outStereo, std::size_t frameCount) noexcept;

  SDL_AudioDeviceID m_deviceId{0};
  int m_sampleRate{48000};

  // Lock-free telemetry atomics read by the audio thread
  std::atomic<float> m_rpm{1000.0f};
  std::atomic<float> m_throttle{0.0f};
  std::atomic<float> m_screech{0.0f};
  std::atomic<float> m_pendingImpact{0.0f};
  std::atomic<bool> m_muted{false};

  // Audio-thread synthesis state
  float m_phaseMain{0.0f};
  float m_phaseSub{0.0f};
  float m_phaseTurbo{0.0f};
  float m_smoothRpm{1000.0f};
  float m_smoothScreech{0.0f};
  float m_muteGain{1.0f};

  // Collision thud envelope
  float m_thudEnv{0.0f};
  float m_thudPhase{0.0f};

  // Dual resonant bandpass filter state for tire screech
  float m_bp1Y1{0.0f};
  float m_bp1Y2{0.0f};
  float m_bp2Y1{0.0f};
  float m_bp2Y2{0.0f};
  uint32_t m_rngState{0x9E3779B9U};
};

}  // namespace rx7::app
