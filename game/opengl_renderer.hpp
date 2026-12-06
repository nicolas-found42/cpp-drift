// SDL OpenGL backend for the same game loop and meshes as Metal.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <SDL.h>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"
#include "render_frame.hpp"

namespace gfx {

struct FrameScope {};

class Renderer {
public:
    Renderer();
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    static constexpr Uint32 window_flags = SDL_WINDOW_OPENGL;
    static void prepare_window();
    static void drawable_size(SDL_Window* window, int* w, int* h) { SDL_GL_GetDrawableSize(window, w, h); }

    bool init(SDL_Window* window, const drift::Garage& garage, const drift::VehicleParams& car,
              std::string& error, bool window_readback = false);
    bool init_offscreen(const drift::Garage& garage, const drift::VehicleParams& car, std::string& error);
    void shutdown();
    bool set_garage(const drift::Garage& garage);
    void set_drawable_size(std::uint32_t width, std::uint32_t height);
    std::uint32_t sample_count() const;
    std::uint64_t gpu_errors() const;
    bool render(const RenderFrame& frame);
    bool render_window_to_ppm(const RenderFrame& frame, const std::string& path, std::string& error);
    bool render_to_ppm(const RenderFrame& frame, std::uint32_t width, std::uint32_t height,
                       const std::string& path, std::string& error);

private:
    struct Context;
    std::unique_ptr<Context> context_;
    SDL_Window* offscreen_window_{nullptr};
    bool owns_video_{false};
};

}  // namespace gfx
