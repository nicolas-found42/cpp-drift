#pragma once

#include <drift/physics.hpp>
#include <memory>

struct SDL_Window;

namespace drift {

struct FrameInfo {
    double deltaSeconds{};
    double elapsedSeconds{};
    bool muted{};
    bool paused{};
    bool showHelp{true};
    bool audioAvailable{true};
    int cameraMode{};
};

enum class UiAction { None, Reset, Mute, Pause, Camera };

class Renderer final {
public:
    Renderer(SDL_Window* window, const Garage& garage);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    Renderer(Renderer&&) = delete;
    Renderer& operator=(Renderer&&) = delete;

    // False means no drawable was available (e.g. the window was minimized).
    bool draw(const VehicleState& state, const Controls& controls, const FrameInfo& frame);
    // Complete all submitted GPU work and surface asynchronous Metal errors.
    void finish();
    void resetCamera(const VehicleState& state);
    [[nodiscard]] UiAction hitTest(int logicalX, int logicalY) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace drift
