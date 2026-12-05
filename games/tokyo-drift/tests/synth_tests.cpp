#include "synth.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double energy(const std::vector<float>& samples) {
    double sum = 0.0;
    for (const float sample : samples) {
        require(std::isfinite(sample), "PCM contains a nonfinite sample");
        require(std::abs(sample) <= 0.95F, "PCM exceeded the limiter");
        sum += static_cast<double>(sample) * static_cast<double>(sample);
    }
    return sum;
}
} // namespace

int main() {
    try {
        constexpr std::size_t sampleCount = 48000U;
        std::vector<float> first(sampleCount);
        std::vector<float> second(sampleCount);
        drift::RotarySynth a{};
        drift::RotarySynth b{};
        const drift::SoundParameters full{8400.0F, 1.0F, 1.0F, 45.0F, false};
        a.render(first, full);
        b.render(second, full);
        require(first == second, "The PCM generator is not deterministic");
        require(energy(first) > 10.0, "The engine and tire signals are silent");
        require(std::abs(first.front()) < 0.01F, "Audio startup did not ramp the gain");

        // A real mute request ramps an active signal to silence within 0.5 s,
        // while preserving oscillator state for the next unmute request.
        auto muted = full;
        muted.muted = true;
        a.render(second, muted);
        for (std::size_t index = second.size() - 1000U; index < second.size(); ++index) {
            require(std::abs(second[index]) < 1.0e-8F, "Mute failed to settle to silence");
        }
        a.render(second, full);
        require(energy(second) > 10.0, "Unmute did not restore audio");

        // Degenerate telemetry and partial output frames must remain bounded.
        const float nan = std::numeric_limits<float>::quiet_NaN();
        a.render(second, {nan, nan, nan, nan, false});
        require(energy(second) > 0.0, "Invalid telemetry fallback became silent");
        std::vector<float> odd(257U, 7.0F);
        a.render(odd, full);
        require(odd.back() == 0.0F, "An incomplete stereo frame was not cleared");
        require(energy(odd) > 0.0, "Odd buffer synthesis failed");
        a.render({}, full);

        // Independent sample rates exercise oscillator bounds and conversion.
        for (const double rate : {8000.0, 44100.0, 48000.0, 96000.0, 192000.0}) {
            drift::RotarySynth synth{rate};
            synth.render(second, full);
            require(energy(second) > 0.0, "A supported sample rate produced silence");
        }
        std::cout << "PASS: deterministic finite stereo PCM, output limit, mute/unmute ramps, "
                     "invalid telemetry, empty/odd buffers, and sample-rate bounds\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
