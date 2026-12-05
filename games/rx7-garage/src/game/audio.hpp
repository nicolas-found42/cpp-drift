#pragma once
#include <SDL.h>
#include <atomic>
#include <cstdint>

namespace snd {

// Lock-free bridge: game thread writes atomics, SDL audio callback reads them.
struct SharedState {
  std::atomic<float> rpm{900.0f};
  std::atomic<float> throttle{0.0f};
  std::atomic<float> slip{0.0f};
  std::atomic<float> speed{0.0f};
  std::atomic<uint32_t> impactSeq{0};
  std::atomic<bool> muted{false};
};

class Audio {
public:
  bool start();
  void shutdown();
  void update(float rpm, float throttle, float slip, float speed);
  void impact() { state_.impactSeq.fetch_add(1, std::memory_order_relaxed); }
  void toggleMute();
  bool muted() const { return state_.muted.load(std::memory_order_relaxed); }

private:
  static void callback(void* userdata, Uint8* stream, int len);
  SDL_AudioDeviceID dev_ = 0;
  SharedState state_;
  float sampleRate_ = 48000.0f;
};

} // namespace snd
