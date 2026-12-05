#include "audio.hpp"
#include "renderer.hpp"

#include <drift/physics.hpp>
#include <SDL.h>
#include <SDL_metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

struct SdlLifetime {
    SdlLifetime() {
        SDL_SetMainReady();
        SDL_SetHint(SDL_HINT_VIDEO_HIGHDPI_DISABLED, "0");
        if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
            throw std::runtime_error(std::string("SDL initialization failed: ") + SDL_GetError());
        }
    }
    ~SdlLifetime() { SDL_Quit(); }
    SdlLifetime(const SdlLifetime&) = delete;
    SdlLifetime& operator=(const SdlLifetime&) = delete;
};

struct WindowDeleter {
    void operator()(SDL_Window* window) const noexcept { SDL_DestroyWindow(window); }
};

struct Options {
    bool muted{};
    bool smokeTest{};
    bool help{};
};

Options parseOptions(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument{argv[index]};
        if (argument == "--mute") {
            options.muted = true;
        } else if (argument == "--smoke-test") {
            options.smokeTest = true;
        } else if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument.starts_with("-psn_")) {
            // Finder may pass a process serial number to an application bundle.
        } else {
            throw std::runtime_error("Unknown option: " + std::string(argument));
        }
    }
    return options;
}

drift::Controls readControls(const drift::VehicleState& state) {
    const Uint8* keys = SDL_GetKeyboardState(nullptr);
    const auto held = [keys](SDL_Scancode key) { return keys[static_cast<int>(key)] != 0U; };
    const bool accelerate = held(SDL_SCANCODE_W) || held(SDL_SCANCODE_UP);
    const bool decelerate = held(SDL_SCANCODE_S) || held(SDL_SCANCODE_DOWN);
    const bool left = held(SDL_SCANCODE_A) || held(SDL_SCANCODE_LEFT);
    const bool right = held(SDL_SCANCODE_D) || held(SDL_SCANCODE_RIGHT);
    const double forwardSpeed = drift::dot(state.velocity, drift::forward(state.heading));
    drift::Controls controls;
    controls.steer = (right ? 1.0 : 0.0) - (left ? 1.0 : 0.0);
    controls.handbrake = held(SDL_SCANCODE_SPACE) ? 1.0 : 0.0;
    if (accelerate && decelerate) {
        controls.brake = 1.0;
    } else if (accelerate) {
        if (forwardSpeed < -1.0) {
            controls.brake = 1.0;
        } else {
            controls.throttle = 1.0;
        }
    } else if (decelerate) {
        if (forwardSpeed > 0.8) {
            controls.brake = 1.0;
        } else {
            controls.throttle = -0.45;
        }
    }
    return controls;
}

drift::SynthParameters audioParameters(const drift::VehicleState& state,
                                      const drift::Controls& controls,
                                      const drift::FrameInfo& frame) {
    double slip{};
    for (const drift::WheelState& wheel : state.wheels) {
        const double energy = std::abs(wheel.slipAngle) * 2.4 + std::abs(wheel.slipRatio) * 0.45;
        slip += std::clamp((energy - 0.14) / 0.9, 0.0, 1.0) * 0.25;
    }
    drift::SynthParameters result;
    result.rpm = static_cast<float>(state.rpm);
    result.throttle = static_cast<float>(std::abs(controls.throttle));
    result.speed = static_cast<float>(drift::speed(state));
    result.tireSlip = static_cast<float>(slip);
    result.lateralPan = static_cast<float>(std::clamp(state.yawRate * 0.3, -0.7, 0.7));
    result.muted = frame.muted;
    result.paused = frame.paused;
    return result;
}

// An optional integration run for a real Mac. It is not a substitute for human
// steering/Retina/flicker review; it exercises the actual window/render/audio loop.
class SmokeRun {
public:
    bool update(double elapsed, SDL_Window* window, drift::VehicleState& state,
                drift::VehicleState& previous, drift::FixedStepper& stepper,
                drift::Renderer& renderer, const drift::Garage& garage) {
        const int nextPhase = static_cast<int>(elapsed / 3.0);
        if (nextPhase == phase_) {
            return false;
        }
        if (phase_ == 2 && state.collisions == 0U) {
            throw std::runtime_error("Smoke test: wall impact did not register");
        }
        if (phase_ == 3 && state.collisions == 0U) {
            throw std::runtime_error("Smoke test: pillar impact did not register");
        }
        phase_ = nextPhase;
        switch (phase_) {
        case 0:
            std::cout << "Smoke test: accelerating and steering\n";
            break;
        case 1:
            SDL_SetWindowSize(window, 380, 720);
            std::cout << "Smoke test: 380 x 720 logical window\n";
            break;
        case 2:
            SDL_SetWindowSize(window, 1280, 800);
            drift::reset(state);
            state.position = {garage.halfX - 7.0, 0.0};
            state.velocity = {55.0, 0.0};
            setRollingWheels(state);
            std::cout << "Smoke test: high-speed perimeter wall impact\n";
            break;
        case 3:
            drift::reset(state);
            state.position = {-35.0, -16.0};
            state.velocity = {35.0, 0.0};
            setRollingWheels(state);
            std::cout << "Smoke test: pillar impact\n";
            break;
        case 4:
            drift::reset(state);
            if (drift::speed(state) != 0.0 || state.yawRate != 0.0 || state.tick != 0U
                || state.collisions != 0U || state.driftScore != 0.0) {
                throw std::runtime_error("Smoke test: reset invariants failed");
            }
            SDL_SetWindowSize(window, 320, 360);
            std::cout << "Smoke test: reset and 320 x 360 logical window\n";
            break;
        case 5:
            SDL_SetWindowSize(window, 1280, 800);
            std::cout << "Smoke test: restoring window; reversing and braking\n";
            break;
        default:
            return true;
        }
        previous = state;
        stepper.clear();
        renderer.resetCamera(state);
        return false;
    }

    [[nodiscard]] drift::Controls controls(double elapsed) const {
        const double localTime = elapsed - 3.0 * static_cast<double>(phase_);
        switch (phase_) {
        case 0: return {0.85, 0.0, localTime > 1.3 ? 0.5 : 0.0,
                        localTime > 1.7 && localTime < 2.0 ? 0.8 : 0.0};
        case 1: return {0.2, localTime > 1.0 ? 0.6 : 0.0, -0.45, 0.0};
        case 5: return {localTime < 1.8 ? -0.4 : 0.0, localTime >= 1.8 ? 0.7 : 0.0, 0.3, 0.0};
        default: return {};
        }
    }

private:
    static void setRollingWheels(drift::VehicleState& state) {
        const double rotation = drift::speed(state) / drift::Config{}.wheelRadius;
        for (drift::WheelState& wheel : state.wheels) {
            wheel.angularVelocity = rotation;
        }
    }
    int phase_{-1};
};

int run(const Options& options) {
    const SdlLifetime sdl;
    std::unique_ptr<SDL_Window, WindowDeleter> window(SDL_CreateWindow(
        "TOKYO ROTARY / P3 - Mazda RX-7", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1280, 800, SDL_WINDOW_METAL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI));
    if (!window) {
        throw std::runtime_error(std::string("Window creation failed: ") + SDL_GetError());
    }
    SDL_SetWindowMinimumSize(window.get(), 320, 360);
    const drift::Garage garage = drift::makeGarage();
    drift::VehicleState current = drift::initialState();
    drift::VehicleState previous = current;
    drift::FixedStepper stepper;
    drift::Renderer renderer(window.get(), garage);
    renderer.resetCamera(current);
    drift::AudioSystem audio;
    if (!audio.available()) {
        std::cerr << "Audio unavailable: " << audio.error() << '\n';
    }
    drift::FrameInfo frame;
    frame.muted = options.muted;
    frame.audioAvailable = audio.available();
    audio.update(audioParameters(current, {}, frame));
    SmokeRun smoke;
    std::uint64_t renderedFrames{};
    double elapsed{};
    bool running = true;
    Uint64 lastCounter = SDL_GetPerformanceCounter();
    const double counterFrequency = static_cast<double>(SDL_GetPerformanceFrequency());

    const auto resetCar = [&] {
        drift::reset(current);
        previous = current;
        stepper.clear();
        renderer.resetCamera(current);
    };
    const auto togglePause = [&] {
        frame.paused = !frame.paused;
        stepper.clear();
        previous = current;
    };
    const auto action = [&](drift::UiAction requested) {
        switch (requested) {
        case drift::UiAction::Reset: resetCar(); break;
        case drift::UiAction::Mute: frame.muted = !frame.muted; break;
        case drift::UiAction::Pause: togglePause(); break;
        case drift::UiAction::Camera: frame.cameraMode = (frame.cameraMode + 1) % 2; break;
        case drift::UiAction::None: break;
        }
    };

    while (running) {
        SDL_Event event{};
        while (SDL_PollEvent(&event) != 0) {
            if (event.type == SDL_QUIT) {
                running = false;
            } else if (event.type == SDL_WINDOWEVENT) {
                if (event.window.event == SDL_WINDOWEVENT_CLOSE) {
                    running = false;
                } else if (event.window.event == SDL_WINDOWEVENT_FOCUS_LOST) {
                    frame.paused = true;
                    previous = current;
                    stepper.clear();
                    SDL_ResetKeyboard();
                }
            } else if (event.type == SDL_KEYDOWN && event.key.repeat == 0U) {
                switch (event.key.keysym.sym) {
                case SDLK_r: action(drift::UiAction::Reset); break;
                case SDLK_m: action(drift::UiAction::Mute); break;
                case SDLK_p:
                case SDLK_ESCAPE: action(drift::UiAction::Pause); break;
                case SDLK_c: action(drift::UiAction::Camera); break;
                case SDLK_F1: frame.showHelp = !frame.showHelp; break;
                case SDLK_q:
                    if ((event.key.keysym.mod & (KMOD_GUI | KMOD_CTRL)) != 0) {
                        running = false;
                    }
                    break;
                default: break;
                }
            } else if (event.type == SDL_MOUSEBUTTONDOWN && event.button.button == SDL_BUTTON_LEFT) {
                action(renderer.hitTest(event.button.x, event.button.y));
            }
        }
        if (!running) {
            break;
        }

        const Uint64 counter = SDL_GetPerformanceCounter();
        const double delta = static_cast<double>(counter - lastCounter) / counterFrequency;
        lastCounter = counter;
        // FixedStepper independently clamps too, so a debugger pause never creates a backlog.
        frame.deltaSeconds = std::clamp(delta, 0.0, drift::FixedStepper::maxFrameDelta);
        elapsed += frame.deltaSeconds;
        frame.elapsedSeconds = elapsed;
        if (options.smokeTest) {
            // A foreground window is required. Do not silently claim success while paused.
            if (frame.paused) {
                throw std::runtime_error("Smoke test lost focus or was paused; rerun with the window in front");
            }
            if (smoke.update(elapsed, window.get(), current, previous, stepper, renderer, garage)) {
                renderer.finish();
                if (renderedFrames < 60U) {
                    throw std::runtime_error("Smoke test: fewer than 60 presented frames");
                }
                std::cout << "Integration smoke passed: " << renderedFrames
                          << " presented frames; steering, impacts, reset, and resize paths exercised.\n"
                          << "Visual appearance, physical Retina transitions, audio quality, and flicker still require human review.\n";
                break;
            }
        }
        const drift::Controls controls = frame.paused ? drift::Controls{}
            : options.smokeTest ? smoke.controls(elapsed) : readControls(current);
        if (frame.paused) {
            previous = current;
            stepper.clear();
        } else {
            static_cast<void>(stepper.advance(frame.deltaSeconds, previous, current, controls, garage));
        }
        const drift::VehicleState rendered = drift::interpolate(previous, current, stepper.alpha());
        audio.update(audioParameters(current, controls, frame));
        if (renderer.draw(rendered, controls, frame)) {
            ++renderedFrames;
        } else {
            SDL_Delay(8U); // Avoid spinning when minimized, occluded, or out of drawables.
        }
    }
    renderer.finish();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parseOptions(argc, argv);
        if (options.help) {
            std::cout << "TOKYO ROTARY - procedural Mazda RX-7 garage drifting\n\n"
                         "Usage: tokyo_drift [--mute] [--smoke-test] [--help]\n"
                         "W / Up      Throttle\nS / Down    Brake, then reverse\n"
                         "A,D / Arrows  Steer\nSpace       Handbrake\nR           Restart\n"
                         "M           Mute\nP / Escape  Pause\nC           Camera\n"
                         "F1          Help overlay\nCmd+Q       Quit\n\n"
                         "--smoke-test runs an 18-second foreground macOS integration check.\n";
            return 0;
        }
        return run(options);
    } catch (const std::exception& error) {
        std::cerr << "Tokyo Rotary: " << error.what() << '\n';
        return 1;
    }
}
