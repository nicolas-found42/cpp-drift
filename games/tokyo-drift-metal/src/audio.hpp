#pragma once

#include "drift/synth.hpp"

#include <memory>
#include <string_view>

namespace drift {

class AudioSystem {
public:
    AudioSystem();
    ~AudioSystem();
    AudioSystem(const AudioSystem&) = delete;
    AudioSystem& operator=(const AudioSystem&) = delete;
    void update(const SynthParameters& parameters) noexcept;
    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] std::string_view error() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace drift
