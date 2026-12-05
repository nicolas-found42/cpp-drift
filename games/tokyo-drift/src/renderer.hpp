#pragma once

#include <drift/physics.hpp>
#include <memory>
#include <string>

struct SDL_Window;

namespace drift {
struct RenderFrame {
    VehicleState vehicle{};
    double time{};
    double score{};
    double combo{};
    double bestCombo{};
    double fps{};
    bool muted{};
    bool paused{};
    bool showHelp{true};
    bool audioAvailable{true};
};

class Renderer {
public:
    Renderer(SDL_Window* window, const Garage& garage, const VehicleConfig& config);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    void draw(const RenderFrame& frame);
    void cycleCamera();
    void resetCamera();
    // Saves the next rendered frame as a binary PPM, with no image dependency.
    void requestScreenshot(std::string path);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace drift
