#include "audio.hpp"

#include <SDL.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <span>

namespace drift {
struct Audio::Impl {
    SDL_AudioDeviceID device{};
    bool subsystem{};
    std::string errorMessage;
    RotarySynth synth{};
    std::atomic<float> rpm{1050.0F};
    std::atomic<float> throttle{};
    std::atomic<float> tireSlip{};
    std::atomic<float> speed{};
    // The device may callback before main publishes its first snapshot. Start
    // silent so --mute also covers the interval immediately after opening it.
    std::atomic<bool> muted{true};

    // All callback state is private to this thread. Main-thread telemetry uses
    // lock-free atomics; shutdown closes the SDL device before destroying state.
    static void callback(void* userdata, Uint8* bytes, int byteCount) {
        if (byteCount <= 0) {
            return;
        }
        const std::size_t count = static_cast<std::size_t>(byteCount);
        auto& self = *static_cast<Impl*>(userdata);
        if (count % (2U * sizeof(float)) != 0U) {
            std::memset(bytes, 0, count);
            return;
        }
        const SoundParameters parameters{
            self.rpm.load(std::memory_order_relaxed),
            self.throttle.load(std::memory_order_relaxed),
            self.tireSlip.load(std::memory_order_relaxed),
            self.speed.load(std::memory_order_relaxed),
            self.muted.load(std::memory_order_relaxed)
        };
        self.synth.render(std::span<float>{reinterpret_cast<float*>(bytes), count / sizeof(float)}, parameters);
    }

    Impl() {
        static_assert(std::atomic<float>::is_always_lock_free);
        static_assert(std::atomic<bool>::is_always_lock_free);
        if (SDL_InitSubSystem(SDL_INIT_AUDIO) != 0) {
            errorMessage = SDL_GetError();
            return;
        }
        subsystem = true;
        SDL_AudioSpec wanted{};
        SDL_AudioSpec obtained{};
        wanted.freq = 48000;
        wanted.format = AUDIO_F32SYS;
        wanted.channels = 2;
        wanted.samples = 512;
        wanted.callback = callback;
        wanted.userdata = this;
        device = SDL_OpenAudioDevice(nullptr, 0, &wanted, &obtained, SDL_AUDIO_ALLOW_FREQUENCY_CHANGE);
        if (device == 0U) {
            errorMessage = SDL_GetError();
            return;
        }
        if (obtained.format != AUDIO_F32SYS || obtained.channels != 2U) {
            errorMessage = "The audio device did not provide stereo floating-point PCM.";
            SDL_CloseAudioDevice(device);
            device = 0U;
            return;
        }
        synth = RotarySynth{static_cast<double>(obtained.freq)};
        SDL_PauseAudioDevice(device, 0);
    }

    ~Impl() {
        if (device != 0U) {
            SDL_CloseAudioDevice(device);
        }
        if (subsystem) {
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
        }
    }
};

Audio::Audio() : impl_(std::make_unique<Impl>()) {}
Audio::~Audio() = default;
void Audio::update(const SoundParameters& parameters) {
    impl_->rpm.store(parameters.rpm, std::memory_order_relaxed);
    impl_->throttle.store(parameters.throttle, std::memory_order_relaxed);
    impl_->tireSlip.store(parameters.tireSlip, std::memory_order_relaxed);
    impl_->speed.store(parameters.speed, std::memory_order_relaxed);
    impl_->muted.store(parameters.muted, std::memory_order_relaxed);
}
bool Audio::available() const { return impl_->device != 0U; }
const std::string& Audio::error() const { return impl_->errorMessage; }
} // namespace drift
