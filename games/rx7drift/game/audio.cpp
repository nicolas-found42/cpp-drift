#include "audio.hpp"

#include <cstdio>

namespace sfx {

bool EngineAudio::open() {
    if (device_ != 0) return true;
    SDL_AudioSpec want{};
    SDL_AudioSpec have{};
    want.freq = 48000;
    want.format = AUDIO_F32SYS;
    want.channels = 2;
    want.samples = 512;
    want.callback = &EngineAudio::callback;
    want.userdata = this;
    device_ = SDL_OpenAudioDevice(nullptr, 0, &want, &have,
                                  SDL_AUDIO_ALLOW_FREQUENCY_CHANGE | SDL_AUDIO_ALLOW_SAMPLES_CHANGE);
    if (device_ == 0) {
        std::fprintf(stderr, "audio: SDL_OpenAudioDevice failed: %s (continuing silently)\n",
                     SDL_GetError());
        return false;
    }
    channels_ = have.channels;
    if (static_cast<float>(have.freq) != synth_->sample_rate()) {
        // The callback is not running yet (the device opens paused), so swapping is safe.
        const bool was_muted = synth_->muted();
        synth_ = std::make_unique<Synth>(static_cast<float>(have.freq));
        synth_->set_muted(was_muted);
    }
    started_ = false;
    return true;
}

void EngineAudio::close() {
    if (device_ != 0) {
        SDL_CloseAudioDevice(device_);
        device_ = 0;
    }
    started_ = false;
}

void EngineAudio::set_engine(float rpm, float throttle, bool limiter, float boost) {
    synth_->set_engine(rpm, throttle, limiter, boost);
    if (device_ != 0 && !started_) {
        started_ = true;
        SDL_PauseAudioDevice(device_, 0);
    }
}

void SDLCALL EngineAudio::callback(void* user, Uint8* stream, int len) {
    auto* self = static_cast<EngineAudio*>(user);
    const int channels = self->channels_ > 0 ? self->channels_ : 2;
    const int frames = len / static_cast<int>(sizeof(float)) / channels;
    self->synth_->render(reinterpret_cast<float*>(stream), frames, channels);
}

}  // namespace sfx
