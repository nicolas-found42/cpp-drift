#ifndef SDL_MAIN_HANDLED
#define SDL_MAIN_HANDLED
#endif
#include <SDL.h>
#include <SDL_metal.h>

#include <drift/physics.hpp>
#include "audio.hpp"
#include "renderer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
struct SdlSession {
    SdlSession() {
        SDL_SetMainReady();
        SDL_SetHint(SDL_HINT_VIDEO_HIGHDPI_DISABLED, "0");
        SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "0");
        if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER | SDL_INIT_GAMECONTROLLER) != 0) {
            throw std::runtime_error(std::string{"SDL initialization: "} + SDL_GetError());
        }
    }
    ~SdlSession() { SDL_Quit(); }
    SdlSession(const SdlSession&) = delete;
    SdlSession& operator=(const SdlSession&) = delete;
};

using Window = std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)>;
using Controller = std::unique_ptr<SDL_GameController, decltype(&SDL_GameControllerClose)>;

Controller openController() {
    for (int index = 0; index < SDL_NumJoysticks(); ++index) {
        if (SDL_IsGameController(index) == SDL_TRUE) {
            if (auto* device = SDL_GameControllerOpen(index)) {
                return Controller{device, SDL_GameControllerClose};
            }
        }
    }
    return Controller{nullptr, SDL_GameControllerClose};
}

double controllerAxis(SDL_GameController* controller, SDL_GameControllerAxis axis, bool trigger) {
    const double value = static_cast<double>(SDL_GameControllerGetAxis(controller, axis)) / 32767.0;
    if (trigger) {
        return std::clamp((value - 0.04) / 0.96, 0.0, 1.0);
    }
    constexpr double deadZone = 0.13;
    if (std::abs(value) <= deadZone) {
        return 0.0;
    }
    return std::copysign(std::clamp((std::abs(value) - deadZone) / (1.0 - deadZone), 0.0, 1.0), value);
}

drift::DriverInput readInput(SDL_GameController* controller) {
    const Uint8* keys = SDL_GetKeyboardState(nullptr);
    const bool left = keys[SDL_SCANCODE_A] != 0U || keys[SDL_SCANCODE_LEFT] != 0U;
    const bool right = keys[SDL_SCANCODE_D] != 0U || keys[SDL_SCANCODE_RIGHT] != 0U;
    drift::DriverInput input{};
    input.throttle = (keys[SDL_SCANCODE_W] != 0U || keys[SDL_SCANCODE_UP] != 0U) ? 1.0 : 0.0;
    input.brake = (keys[SDL_SCANCODE_S] != 0U || keys[SDL_SCANCODE_DOWN] != 0U) ? 1.0 : 0.0;
    input.steer = (right ? 1.0 : 0.0) - (left ? 1.0 : 0.0);
    input.handbrake = keys[SDL_SCANCODE_SPACE] != 0U;
    input.reverse = keys[SDL_SCANCODE_LSHIFT] != 0U || keys[SDL_SCANCODE_RSHIFT] != 0U;
    if (controller != nullptr && SDL_GameControllerGetAttached(controller) == SDL_TRUE) {
        input.throttle = std::max(input.throttle, controllerAxis(controller, SDL_CONTROLLER_AXIS_TRIGGERRIGHT, true));
        input.brake = std::max(input.brake, controllerAxis(controller, SDL_CONTROLLER_AXIS_TRIGGERLEFT, true));
        const double stick = controllerAxis(controller, SDL_CONTROLLER_AXIS_LEFTX, false);
        if (std::abs(stick) > std::abs(input.steer)) {
            input.steer = stick;
        }
        input.handbrake = input.handbrake || SDL_GameControllerGetButton(controller, SDL_CONTROLLER_BUTTON_A) != 0U;
        input.reverse = input.reverse || SDL_GameControllerGetButton(controller, SDL_CONTROLLER_BUTTON_LEFTSHOULDER) != 0U;
    }
    return input;
}

struct Score {
    double bank{};
    double chain{};
    double best{};
    double chainTime{};
    double grace{};
    std::uint64_t collisions{};

    void update(const drift::VehicleState& vehicle, double dt) {
        if (vehicle.collisionCount != collisions) {
            chain = 0.0;
            chainTime = 0.0;
            grace = 0.0;
            collisions = vehicle.collisionCount;
            return;
        }
        const double speed = drift::length(vehicle.velocity);
        const double angle = std::abs(vehicle.driftAngle) * 180.0 / std::numbers::pi;
        const double forwardSpeed = drift::dot(vehicle.velocity, drift::forward(vehicle.yaw));
        if (speed > 5.0 && angle > 10.0 && angle < 70.0 && forwardSpeed > 0.0) {
            chainTime += dt;
            const double multiplier = 1.0 + std::min(chainTime / 4.0, 4.0);
            chain += dt * speed * angle * 0.25 * multiplier;
            grace = 0.70;
            best = std::max(best, chain);
        } else if (chain > 0.0) {
            grace -= dt;
            if (grace <= 0.0) {
                bank += chain;
                chain = 0.0;
                chainTime = 0.0;
            }
        }
    }
};

struct Options {
    bool help{};
    bool muted{};
    std::filesystem::path smokeDirectory;
};

Options parseOptions(int argc, char** argv) {
    Options options{};
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument{argv[index]};
        if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument == "--mute") {
            options.muted = true;
        } else if (argument == "--smoke-test") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--smoke-test requires an output directory.");
            }
            ++index;
            options.smokeDirectory = argv[index];
        } else {
            throw std::runtime_error(std::string{"Unknown option: "} + std::string{argument});
        }
    }
    return options;
}

// This is an actual native window/Metal exercise, not a replacement renderer.
// It deliberately remains separate from the headless deterministic unit tests.
class NativeSmoke {
public:
    explicit NativeSmoke(std::filesystem::path directory) : directory_(std::move(directory)) {
        if (enabled()) {
            std::filesystem::create_directories(directory_);
            log_.open(directory_ / "native-smoke.log");
            if (!log_) {
                throw std::runtime_error("Cannot create the native smoke-test log.");
            }
            log_ << "Native Metal smoke test. Screenshots require human visual review.\n";
        }
    }
    bool enabled() const { return !directory_.empty(); }

    drift::DriverInput drive(double seconds) const {
        drift::DriverInput input{};
        if (seconds < 1.0) {
            return input;
        }
        if (seconds < 8.0) {
            input.throttle = 1.0; // Drive into the north wall along the center aisle.
        } else if (seconds < 10.0) {
            input.throttle = 1.0;
            input.reverse = true;
        } else if (seconds < 14.0) {
            input.throttle = 0.8;
            input.steer = 0.35;
            input.handbrake = seconds > 12.0 && seconds < 12.5;
        } else if (seconds < 17.0) {
            input.throttle = 0.55;
            input.steer = -0.40;
        } else if (seconds < 19.0) {
            input.brake = 1.0;
        }
        return input;
    }

    bool tick(double seconds, SDL_Window* window, drift::Renderer& renderer,
              drift::Simulation& simulation, Score& score, bool& muted) {
        observedCollisions_ = std::max(observedCollisions_, simulation.current.collisionCount);
        if (!drift::isFinite(simulation.current)) {
            throw std::runtime_error("Nonfinite physics state during native smoke test.");
        }
        struct Capture { double time; int width; int height; const char* filename; };
        constexpr std::array<Capture, 4> captures{{
            {0.3, 1280, 800, "01-wide.ppm"},
            {3.0, 420, 760, "02-narrow.ppm"},
            {6.0, 960, 600, "03-resized.ppm"},
            {14.0, 1440, 900, "04-drift.ppm"}
        }};
        if (captureIndex_ < captures.size() && seconds >= captures[captureIndex_].time) {
            const auto& capture = captures[captureIndex_];
            SDL_SetWindowSize(window, capture.width, capture.height);
            pendingCapture_ = capture.filename;
            captureAfter_ = seconds + 0.25;
            ++captureIndex_;
        }
        if (!pendingCapture_.empty() && seconds >= captureAfter_) {
            int logicalWidth{};
            int logicalHeight{};
            int drawableWidth{};
            int drawableHeight{};
            SDL_GetWindowSize(window, &logicalWidth, &logicalHeight);
            SDL_Metal_GetDrawableSize(window, &drawableWidth, &drawableHeight);
            log_ << pendingCapture_ << " logical=" << logicalWidth << 'x' << logicalHeight
                 << " drawable=" << drawableWidth << 'x' << drawableHeight << '\n';
            renderer.requestScreenshot((directory_ / pendingCapture_).string());
            pendingCapture_.clear();
        }
        if (seconds > 10.0 && !firstReset_) {
            simulation.reset();
            renderer.resetCamera();
            score = {};
            firstReset_ = true;
            log_ << "Reset 1: zero velocity=" << (drift::length(simulation.current.velocity) == 0.0) << '\n';
        }
        if (seconds > 15.0 && !muteTested_) {
            muted = true;
            muteTested_ = true;
            renderer.cycleCamera();
            log_ << "Mute enabled; camera cycled.\n";
        }
        if (seconds > 18.0 && !secondReset_) {
            simulation.reset();
            renderer.resetCamera();
            score = {};
            muted = false;
            secondReset_ = true;
            renderer.requestScreenshot((directory_ / "05-reset.ppm").string());
            log_ << "Reset 2: zero accumulator=" << (simulation.accumulator == 0.0)
                 << " zero collisions=" << (simulation.current.collisionCount == 0U) << '\n';
        }
        if (seconds > 20.0) {
            log_ << "Observed collision counter=" << observedCollisions_ << '\n';
            log_ << "All physics states finite. Native loop completed.\n";
            log_ << "UNVERIFIED by automation: audio perception, human steering feel, flicker, z-fighting, display migration.\n";
            log_.flush();
            if (observedCollisions_ == 0U) {
                throw std::runtime_error("Native smoke test did not exercise a collision; inspect the log and driving trace.");
            }
            for (const char* filename : {"01-wide.ppm", "02-narrow.ppm", "03-resized.ppm", "04-drift.ppm", "05-reset.ppm"}) {
                const auto capture = directory_ / filename;
                if (!std::filesystem::is_regular_file(capture) || std::filesystem::file_size(capture) < 1024U) {
                    throw std::runtime_error(std::string{"Native Metal capture is missing or incomplete: "} + filename);
                }
            }
            return true;
        }
        return false;
    }
private:
    std::filesystem::path directory_;
    std::ofstream log_;
    std::size_t captureIndex_{};
    std::string pendingCapture_;
    double captureAfter_{};
    bool firstReset_{};
    bool secondReset_{};
    bool muteTested_{};
    std::uint64_t observedCollisions_{};
};
} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        if (options.help) {
            std::cout << "TOKYO / NIGHT SHIFT -- procedural RX-7 drifting\n"
                         "  --mute                   Start with audio muted\n"
                         "  --smoke-test DIRECTORY   Run native 20-second driving/resize/capture exercise\n"
                         "  W/UP throttle, S/DOWN brake, A/D/arrows steer, SPACE handbrake\n"
                         "  SHIFT+W reverse, R restart, M mute, C camera, H help, P pause, ESC quit\n";
            return 0;
        }

        const SdlSession session{};
        Window window{SDL_CreateWindow("TOKYO / NIGHT SHIFT - RX-7",
            SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1280, 800,
            SDL_WINDOW_METAL | SDL_WINDOW_ALLOW_HIGHDPI | SDL_WINDOW_RESIZABLE | SDL_WINDOW_SHOWN),
            SDL_DestroyWindow};
        if (!window) {
            throw std::runtime_error(std::string{"Window creation: "} + SDL_GetError());
        }
        SDL_SetWindowMinimumSize(window.get(), 360, 420);
        drift::Simulation simulation{};
        drift::Renderer renderer{window.get(), simulation.garage, simulation.config};
        drift::Audio audio{};
        if (!audio.available()) {
            std::cerr << "Audio is unavailable: " << audio.error() << '\n';
        }
        Controller controller = openController();
        Score score{};
        NativeSmoke smoke{options.smokeDirectory};
        bool running = true;
        bool paused = false;
        bool muted = options.muted;
        bool showHelp = true;
        bool minimized = false;
        const double frequency = static_cast<double>(SDL_GetPerformanceFrequency());
        Uint64 previousCounter = SDL_GetPerformanceCounter();
        double sceneTime = 0.0;
        double fps = 60.0;

        const auto reset = [&]() {
            simulation.reset();
            renderer.resetCamera();
            const double best = score.best;
            score = {};
            score.best = best;
        };
        const auto togglePause = [&]() {
            paused = !paused;
            simulation.accumulator = 0.0;
            simulation.previous = simulation.current;
        };

        while (running) {
            SDL_Event event{};
            while (SDL_PollEvent(&event) != 0) {
                if (event.type == SDL_QUIT) {
                    running = false;
                } else if (event.type == SDL_WINDOWEVENT) {
                    if (event.window.event == SDL_WINDOWEVENT_FOCUS_LOST && !smoke.enabled()) {
                        paused = true;
                        simulation.accumulator = 0.0;
                        simulation.previous = simulation.current;
                    }
                    if (event.window.event == SDL_WINDOWEVENT_MINIMIZED) {
                        minimized = true;
                    } else if (event.window.event == SDL_WINDOWEVENT_RESTORED ||
                               event.window.event == SDL_WINDOWEVENT_SHOWN) {
                        minimized = false;
                    }
                } else if (event.type == SDL_CONTROLLERDEVICEADDED && !controller) {
                    controller = openController();
                } else if (event.type == SDL_CONTROLLERDEVICEREMOVED && controller &&
                           SDL_GameControllerGetAttached(controller.get()) != SDL_TRUE) {
                    controller = openController();
                } else if (event.type == SDL_CONTROLLERBUTTONDOWN) {
                    switch (event.cbutton.button) {
                    case SDL_CONTROLLER_BUTTON_X: reset(); break;
                    case SDL_CONTROLLER_BUTTON_Y: renderer.cycleCamera(); break;
                    case SDL_CONTROLLER_BUTTON_BACK: muted = !muted; break;
                    case SDL_CONTROLLER_BUTTON_START: togglePause(); break;
                    default: break;
                    }
                } else if (event.type == SDL_KEYDOWN && event.key.repeat == 0U) {
                    switch (event.key.keysym.scancode) {
                    case SDL_SCANCODE_ESCAPE: running = false; break;
                    case SDL_SCANCODE_R: reset(); break;
                    case SDL_SCANCODE_M: muted = !muted; break;
                    case SDL_SCANCODE_C: renderer.cycleCamera(); break;
                    case SDL_SCANCODE_H: showHelp = !showHelp; break;
                    case SDL_SCANCODE_P: togglePause(); break;
                    default: break;
                    }
                }
            }
            if (!running) {
                break;
            }
            const Uint64 counter = SDL_GetPerformanceCounter();
            const double elapsed = static_cast<double>(counter - previousCounter) / frequency;
            previousCounter = counter;
            const double frameDelta = std::clamp(elapsed, 0.0, drift::Simulation::maxFrameDelta);
            if (elapsed > 0.00001) {
                fps += (1.0 - std::exp(-frameDelta * 3.0)) * (1.0 / elapsed - fps);
            }

            drift::DriverInput input{};
            if (!paused && !minimized) {
                sceneTime += frameDelta;
                input = smoke.enabled() ? smoke.drive(sceneTime) : readInput(controller.get());
                simulation.advance(frameDelta, input,
                    [](const drift::VehicleState& vehicle, double step, void* context) {
                        static_cast<Score*>(context)->update(vehicle, step);
                    }, &score);
            } else {
                simulation.accumulator = 0.0;
                simulation.previous = simulation.current;
            }
            if (smoke.enabled() && smoke.tick(sceneTime, window.get(), renderer, simulation, score, muted)) {
                running = false;
            }
            audio.update({static_cast<float>(simulation.current.rpm),
                          static_cast<float>(input.throttle),
                          static_cast<float>(simulation.current.tireSqueal),
                          static_cast<float>(drift::length(simulation.current.velocity)),
                          muted || paused || minimized});
            if (!minimized) {
                renderer.draw({simulation.interpolated(), sceneTime, score.bank, score.chain,
                               score.best, fps, muted, paused, showHelp, audio.available()});
            } else {
                SDL_Delay(20U);
            }
            if (paused) {
                SDL_Delay(8U);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Tokyo Drift: " << error.what() << '\n';
        return 1;
    }
}
