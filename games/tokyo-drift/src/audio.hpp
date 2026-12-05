#pragma once

#include "synth.hpp"

#include <memory>
#include <string>

namespace drift {
class Audio {
public:
    Audio();
    ~Audio();
    Audio(const Audio&) = delete;
    Audio& operator=(const Audio&) = delete;
    void update(const SoundParameters& parameters);
    bool available() const;
    const std::string& error() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace drift
