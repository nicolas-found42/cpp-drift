#include "audio.hpp"

#include <SDL.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <string>

namespace drift {

struct AudioSystem::Impl {
    SDL_AudioDeviceID device{};
    SynthParameters parameters{};
    Synthesizer synth{};
    std::string error;
    bool started{}; // Main thread only; the callback never reads this.

    static void SDLCALL callback(void* userData, Uint8* stream, int length) noexcept {
        if (length <= 0) {
            return;
        }
        auto& self = *static_cast<Impl*>(userData);
        const std::size_t bytes = static_cast<std::size_t>(length);
        std::memset(stream, 0, bytes);
        // Use aligned local floats and memcpy instead of assuming SDL's byte buffer alignment.
        std::array<float, 2048> samples{};
        std::size_t written{};
        constexpr std::size_t frameBytes = sizeof(float) * 2U;
        const std::size_t usefulBytes = bytes - bytes % frameBytes;
        while (written < usefulBytes) {
            const std::size_t remaining = (usefulBytes - written) / sizeof(float);
            const std::size_t count = remaining < samples.size() ? remaining : samples.size();
            self.synth.render(std::span<float>(samples.data(), count), self.parameters);
            const std::size_t chunkBytes = count * sizeof(float);
            std::memcpy(stream + written, samples.data(), chunkBytes);
            written += chunkBytes;
        }
    }

    ~Impl() {
        if (device != 0U) {
            SDL_CloseAudioDevice(device); // Joins the callback before its state is destroyed.
        }
    }
};

AudioSystem::AudioSystem() : impl_(std::make_unique<Impl>()) {
    if (SDL_InitSubSystem(SDL_INIT_AUDIO) != 0) {
        impl_->error = SDL_GetError();
        return;
    }
    SDL_AudioSpec requested{};
    requested.freq = 48'000;
    requested.format = AUDIO_F32SYS;
    requested.channels = 2U;
    requested.samples = 512U;
    requested.callback = &Impl::callback;
    requested.userdata = impl_.get();
    SDL_AudioSpec obtained{};
    impl_->device = SDL_OpenAudioDevice(nullptr, 0, &requested, &obtained, SDL_AUDIO_ALLOW_FREQUENCY_CHANGE);
    if (impl_->device == 0U) {
        impl_->error = SDL_GetError();
        return;
    }
    if (obtained.format != AUDIO_F32SYS || obtained.channels != 2U || obtained.freq < 8'000
        || obtained.freq > 192'000) {
        impl_->error = "Audio device returned an unsupported stereo float format or sample rate";
        SDL_CloseAudioDevice(impl_->device);
        impl_->device = 0U;
        return;
    }
    impl_->synth = Synthesizer(obtained.freq);
    // Leave the device paused until the first parameter update, including --mute.
}

AudioSystem::~AudioSystem() = default;

void AudioSystem::update(const SynthParameters& parameters) noexcept {
    if (impl_->device == 0U) {
        return;
    }
    SDL_LockAudioDevice(impl_->device);
    impl_->parameters = parameters;
    SDL_UnlockAudioDevice(impl_->device);
    if (!impl_->started) {
        impl_->started = true;
        SDL_PauseAudioDevice(impl_->device, 0);
    }
}

bool AudioSystem::available() const noexcept {
    return impl_->device != 0U;
}

std::string_view AudioSystem::error() const noexcept {
    return impl_->error;
}

} // namespace drift
