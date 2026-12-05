#include <drift/physics.hpp>
#include <drift/synth.hpp>
#include "render_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

std::size_t assertions{};
int cases{};
int failures{};

void require(bool condition, const std::string& message) {
    ++assertions;
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test(const char* name, const std::function<void()>& body) {
    ++cases;
    try {
        body();
        std::cout << "PASS " << name << '\n';
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL " << name << ": " << error.what() << '\n';
    }
}

void validateMesh(const drift::visual::Mesh& mesh, bool hud) {
    require(!mesh.empty() && mesh.size() % 3U == 0U, "mesh must contain complete triangles");
    bool finite = true;
    bool normal = true;
    bool inRange = true;
    for (const auto& vertex : mesh) {
        for (const float value : vertex.position) { finite = finite && std::isfinite(value); }
        for (const float value : vertex.normal) { finite = finite && std::isfinite(value); }
        for (const float value : vertex.color) {
            finite = finite && std::isfinite(value);
            inRange = inRange && value >= 0.0F && value <= 1.0F;
        }
        for (const float value : vertex.surface) { finite = finite && std::isfinite(value); }
        const float squared = vertex.normal[0] * vertex.normal[0]
                            + vertex.normal[1] * vertex.normal[1]
                            + vertex.normal[2] * vertex.normal[2];
        normal = normal && std::abs(squared - 1.0F) < 0.001F;
        if (hud) {
            inRange = inRange && vertex.position[0] >= -1.00001F && vertex.position[0] <= 1.00001F
                              && vertex.position[1] >= -1.00001F && vertex.position[1] <= 1.00001F;
        }
    }
    require(finite, "all vertex attributes must be finite");
    require(normal, "lighting normals must have unit length");
    require(inRange, hud ? "HUD triangles must stay inside the logical viewport" : "vertex colors must be normalized");
}

bool overlap(const drift::visual::Rect& a, const drift::visual::Rect& b) {
    return a.x < b.x + b.width && b.x < a.x + a.width
        && a.y < b.y + b.height && b.y < a.y + a.height;
}

void audioTests() {
    test("synth produces bounded, finite stereo throughout an RPM/slip sweep", [] {
        drift::Synthesizer synth;
        std::array<float, 1024> buffer{};
        float peak{};
        bool finiteAndBounded = true;
        for (int block = 0; block < 400; ++block) {
            drift::SynthParameters parameters;
            parameters.rpm = 950.0F + static_cast<float>(block) * 22.0F;
            parameters.throttle = 0.9F;
            parameters.speed = static_cast<float>(block) * 0.12F;
            parameters.tireSlip = static_cast<float>(block % 90) / 90.0F;
            parameters.lateralPan = 0.5F;
            synth.render(buffer, parameters);
            for (const float value : buffer) {
                finiteAndBounded = finiteAndBounded && std::isfinite(value) && std::abs(value) <= 1.0F;
                peak = std::max(peak, std::abs(value));
            }
        }
        require(finiteAndBounded, "DSP exceeded normalized sample bounds or produced NaN");
        require(peak > 0.05F, "running engine must generate an audible signal");
    });
    test("synth is deterministic for identical parameter and buffer sequences", [] {
        drift::Synthesizer first(44'100), second(44'100);
        std::array<float, 1024> a{}, b{};
        for (int block = 0; block < 90; ++block) {
            drift::SynthParameters parameters;
            parameters.rpm = 950.0F + static_cast<float>(block) * 60.0F;
            parameters.throttle = 0.7F;
            parameters.speed = 20.0F;
            parameters.tireSlip = 0.5F;
            first.render(a, parameters);
            second.render(b, parameters);
            require(a == b, "identical synthesizers diverged");
        }
    });
    test("startup mute is silent and mute/unmute use a short fade", [] {
        drift::Synthesizer synth;
        std::array<float, 1024> buffer{};
        drift::SynthParameters parameters;
        parameters.muted = true;
        synth.render(buffer, parameters);
        require(std::ranges::all_of(buffer, [](float value) { return value == 0.0F; }), "startup mute emitted sound");
        parameters.muted = false;
        parameters.throttle = 1.0F;
        parameters.rpm = 6500.0F;
        for (int block = 0; block < 40; ++block) { synth.render(buffer, parameters); }
        const float last = buffer[buffer.size() - 2U];
        parameters.muted = true;
        synth.render(buffer, parameters);
        require(std::abs(buffer[0] - last) < 0.15F, "mute caused a large boundary discontinuity");
        for (int block = 0; block < 45; ++block) { synth.render(buffer, parameters); }
        require(std::ranges::all_of(buffer, [](float value) { return value == 0.0F; }), "mute did not settle to exact zero");
        parameters.muted = false;
        synth.render(buffer, parameters);
        require(std::abs(buffer[0]) < 0.01F, "unmute started at full amplitude");
        parameters.paused = true;
        for (int block = 0; block < 45; ++block) { synth.render(buffer, parameters); }
        require(std::ranges::all_of(buffer, [](float value) { return value == 0.0F; }), "paused engine did not fade to silence");
    });
    test("tire slip changes the signal and produces stereo separation", [] {
        drift::Synthesizer gripping, sliding;
        std::array<float, 1024> a{}, b{};
        drift::SynthParameters parameters;
        parameters.speed = 20.0F;
        parameters.rpm = 4000.0F;
        double difference{}, stereoDifference{};
        for (int block = 0; block < 80; ++block) {
            parameters.tireSlip = 0.0F;
            gripping.render(a, parameters);
            parameters.tireSlip = 1.0F;
            parameters.lateralPan = 0.6F;
            sliding.render(b, parameters);
            for (std::size_t index = 0; index < b.size(); index += 2U) {
                difference += std::abs(static_cast<double>(a[index] - b[index]));
                stereoDifference += std::abs(static_cast<double>(b[index] - b[index + 1U]));
            }
        }
        require(difference > 10.0, "slip did not affect the generated audio");
        require(stereoDifference > 10.0, "stereo skid/echo path is silent");
    });
    test("DSP sanitizes nonfinite inputs and handles odd/empty buffers", [] {
        drift::Synthesizer synth(0);
        drift::SynthParameters parameters;
        parameters.rpm = std::numeric_limits<float>::quiet_NaN();
        parameters.throttle = std::numeric_limits<float>::infinity();
        parameters.speed = -std::numeric_limits<float>::infinity();
        parameters.tireSlip = std::numeric_limits<float>::quiet_NaN();
        parameters.lateralPan = std::numeric_limits<float>::infinity();
        std::array<float, 1025> buffer{};
        synth.render(buffer, parameters);
        require(buffer.back() == 0.0F, "odd trailing sample was not initialized");
        require(std::ranges::all_of(buffer, [](float value) { return std::isfinite(value); }), "invalid parameter poisoned DSP state");
        synth.render(std::span<float>{}, parameters);
    });
}

void geometryTests() {
    test("procedural garage geometry has finite positions, materials, and unit normals", [] {
        const auto mesh = drift::visual::makeGarageMesh(drift::makeGarage());
        require(mesh.size() > 1000U, "garage mesh is unexpectedly empty");
        validateMesh(mesh, false);
    });
    test("procedural RX-7 transforms remain finite while steering, leaning, and rotating", [] {
        auto state = drift::initialState();
        state.heading = 2.7;
        state.steering = 0.5;
        state.pitch = -0.08;
        state.roll = 0.12;
        for (auto& wheel : state.wheels) { wheel.rotationAngle = 1.2; }
        const auto mesh = drift::visual::makeCarMesh(state, {0.8, 0.4, 0.5, 0.0});
        require(mesh.size() > 1000U, "car mesh is unexpectedly empty");
        validateMesh(mesh, false);
        bool bounded = true;
        for (const auto& vertex : mesh) {
            const double dx = static_cast<double>(vertex.position[0]) - state.position.x;
            const double dz = static_cast<double>(vertex.position[2]) - state.position.z;
            bounded = bounded && std::hypot(dx, dz) < 3.5;
        }
        require(bounded, "car vertex escaped its local model transform");
    });
    test("Metal perspective maps near/far depth into the 0..1 interval", [] {
        const float nearPlane = 0.12F, farPlane = 220.0F;
        const auto matrix = drift::visual::perspective(std::numbers::pi_v<float> / 3.0F,
                                                       16.0F / 9.0F, nearPlane, farPlane);
        const auto projectedZ = [&matrix](float z) { return (matrix[10] * z + matrix[14]) / (-z); };
        require(std::abs(projectedZ(-nearPlane)) < 0.00001F, "near plane is outside Metal depth convention");
        require(std::abs(projectedZ(-farPlane) - 1.0F) < 0.00001F, "far plane is outside Metal depth convention");
        require(projectedZ(-1.0F) > 0.0F && projectedZ(-1.0F) < 1.0F, "interior depth is not visible");
        const auto view = drift::visual::lookAt({-8, 4, 0}, {0, 0, 0});
        const auto combined = drift::visual::multiply(matrix, view);
        require(std::ranges::all_of(combined, [](float value) { return std::isfinite(value); }), "camera matrix is nonfinite");
        require(std::abs(combined[12]) < 0.00001F && std::abs(combined[13]) < 0.00001F,
                "camera target does not project to viewport center");
    });
    test("short-window camera keeps the opaque car between controls and instruments", [] {
        constexpr std::array sizes{std::pair{320,360}, std::pair{380,400},
                                   std::pair{600,400}, std::pair{700,360},
                                   std::pair{700,500}, std::pair{1000,640}, std::pair{700,700}};
        const auto state = drift::initialState();
        const auto garage = drift::makeGarage();
        const auto car = drift::visual::makeCarMesh(state, {});
        for (const auto& [width, height] : sizes) {
            const auto layout = drift::visual::makeHudLayout(width, height);
            for (const int mode : {0, 1}) {
                const auto camera = drift::visual::desiredCameraPose(state, garage, mode);
                for (const int backingScale : {1, 2}) {
                    const auto matrix = drift::visual::multiply(
                        drift::visual::sceneProjection(width * backingScale, height * backingScale, height),
                        drift::visual::lookAt(camera.eye, camera.target));
                    float minimumY = static_cast<float>(height), maximumY = 0.0F;
                    float minimumX = static_cast<float>(width), maximumX = 0.0F;
                    bool visible = true;
                    for (const auto& vertex : car) {
                        if (vertex.color[3] < 0.99F) { continue; } // Contact shadow may extend under HUD.
                        const float x = vertex.position[0], y = vertex.position[1], z = vertex.position[2];
                        const float w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];
                        visible = visible && w > 0.0F;
                        const float pixelX = ((matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]) / w + 1.0F)
                                           * 0.5F * static_cast<float>(width);
                        const float pixelY = (1.0F - (matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]) / w)
                                           * 0.5F * static_cast<float>(height);
                        minimumY = std::min(minimumY, pixelY);
                        maximumY = std::max(maximumY, pixelY);
                        minimumX = std::min(minimumX, pixelX);
                        maximumX = std::max(maximumX, pixelX);
                    }
                    require(visible, "spawn camera clips the car behind its near plane");
                    require(minimumX > 0.0F && maximumX < static_cast<float>(width), "narrow viewport crops the car");
                    require(minimumY > layout.buttons[0].rect.y + layout.buttons[0].rect.height,
                            "top controls occlude the initial car");
                    require(maximumY < layout.speed.y, "speed panel occludes the initial car in a short window");
                }
            }
        }
    });
    test("HUD stays in bounds at narrow, short, wide, and Retina logical sizes", [] {
        constexpr std::array sizes{std::pair{320,360}, std::pair{380,720}, std::pair{600,400},
                                   std::pair{700,360}, std::pair{1440,900}, std::pair{2560,1440}};
        for (const auto& [width, height] : sizes) {
            const auto layout = drift::visual::makeHudLayout(width, height);
            auto state = drift::initialState();
            state.velocity = {25.0, 11.0};
            state.rpm = 8800.0;
            state.driftScore = 9999999.0;
            state.drifting = true;
            drift::FrameInfo frame;
            for (int mode = 0; mode < 4; ++mode) {
                frame.paused = mode == 1;
                frame.muted = mode == 2;
                frame.audioAvailable = mode != 3;
                const auto mesh = drift::visual::makeHudMesh(layout, state, {1,0,0.5,1}, frame);
                validateMesh(mesh, true);
            }
            for (const auto& button : layout.buttons) {
                require(button.rect.width >= 48.0F && button.rect.height >= 28.0F, "button hit target became too small");
                require(button.rect.x >= 0.0F && button.rect.x + button.rect.width <= static_cast<float>(width),
                        "button escaped window horizontally");
                require(button.rect.y >= 0.0F && button.rect.y + button.rect.height <= static_cast<float>(height),
                        "button escaped window vertically");
                const int x = static_cast<int>(button.rect.x + button.rect.width * 0.5F);
                const int y = static_cast<int>(button.rect.y + button.rect.height * 0.5F);
                require(drift::visual::hitTest(layout, x, y) == button.action, "button center hit-test returned wrong action");
                // SDL mouse positions remain logical points at both 1x and 2x.
                for (const int backingScale : {1, 2}) {
                    const int fromPixelX = (x * backingScale) / backingScale;
                    const int fromPixelY = (y * backingScale) / backingScale;
                    require(drift::visual::hitTest(layout, fromPixelX, fromPixelY) == button.action,
                            "Retina conversion changed a logical hit target");
                }
                require(!overlap(button.rect, layout.speed), "controls overlap driving readout");
                require(!overlap(button.rect, layout.header), "controls overlap title");
            }
            require(!overlap(layout.speed, layout.help), "speed readout overlaps help");
            for (std::size_t first = 0; first < layout.buttons.size(); ++first) {
                for (std::size_t second = first + 1U; second < layout.buttons.size(); ++second) {
                    require(!overlap(layout.buttons[first].rect, layout.buttons[second].rect), "button hit targets overlap");
                }
            }
            require(drift::visual::hitTest(layout, -5, -5) == drift::UiAction::None, "outside point activated a button");
        }
    });
}
} // namespace

int main() {
    audioTests();
    geometryTests();
    std::cout << cases << " presentation cases, " << assertions << " assertions, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
