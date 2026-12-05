#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace drift {

struct SynthParameters {
    float rpm{950.0F};
    float throttle{};
    float speed{};
    float tireSlip{};
    float lateralPan{};
    bool muted{};
    bool paused{};
};

// Allocation-free stereo DSP. Only the audio callback touches this object's state.
// Parameters are copied under SDL's device lock by the platform wrapper.
class Synthesizer {
public:
    explicit Synthesizer(int sampleRate = 48'000) noexcept;
    void render(std::span<float> stereo, const SynthParameters& parameters) noexcept;

private:
    [[nodiscard]] float noise() noexcept;
    static constexpr std::size_t delaySize = 16'384;
    double sampleRate_{};
    double enginePhase_{};
    double rotorPhase_{};
    double whinePhase_{};
    double tirePhase_{};
    float rpm_{950.0F};
    float throttle_{};
    float slip_{};
    float speed_{};
    float pan_{};
    float gain_{};
    float exhaustFilter_{};
    float tireLow_{};
    float tireHigh_{};
    float dcInput_{};
    float dcOutput_{};
    std::uint32_t noiseState_{0x13BFD123U};
    std::array<float, delaySize> delay_{};
    std::size_t delayPosition_{};
    std::size_t delayLeft_{};
    std::size_t delayRight_{};
};

} // namespace drift
