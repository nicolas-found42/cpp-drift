// renderer.hpp — Metal renderer (metal-cpp) drawing into SDL2's CAMetalLayer.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"
#include "hud.hpp"
#include "mathx.hpp"
#include "meshgen.hpp"

namespace gfx {

inline constexpr int kMaxLights = 20;

/// Matches `struct FrameUniforms` in MSL (816 bytes).
struct alignas(16) FrameUniforms {
    float view_proj[16];
    float camera_pos[4];
    float fog[4];
    float head_pos[4];
    float head_dir[4];
    float params[4];
    float extra[4];
    float paint_color[4];
    float lights[kMaxLights][4];
    float light_colors[kMaxLights][4];  ///< linear rgb tint per light, w unused
};
static_assert(sizeof(FrameUniforms) == 816, "FrameUniforms must match MSL");

/// Matches `struct ObjectUniforms` in MSL (80 bytes).
struct alignas(16) ObjectUniforms {
    float model[16];
    float tint[4];
};
static_assert(sizeof(ObjectUniforms) == 80, "ObjectUniforms must match MSL");

struct HudUniforms {
    float viewport[2];
    float pad[2];
};

/// Everything the renderer needs for one frame. Pointers are borrowed for the call only.
struct RenderFrame {
    FrameUniforms frame{};
    M4 car_body{};                        ///< body transform (includes pitch/roll)
    M4 car_ground{};                      ///< ground-plane transform (shadow)
    std::array<M4, 4> wheels{};           ///< per-wheel transforms (steer + spin)
    std::array<M4, 4> calipers{};         ///< non-spinning brake caliper transforms (steer only)
    std::array<M4, 2> headlight_pods{};   ///< articulated left/right pop-up headlight pods
    const std::vector<Vertex>* skids{nullptr};
    const std::vector<Vertex>* smoke{nullptr};
    const HudBatch* hud{nullptr};
    float clear_rgb[3]{0.014f, 0.018f, 0.024f};
};

class Renderer {
public:
    Renderer() = default;
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    ~Renderer() { shutdown(); }

    /// Binds the device to SDL's CAMetalLayer, compiles the embedded MSL and uploads the
    /// mesh buffers. On failure returns false and fills `error`.
    bool init(CA::MetalLayer* layer, const drift::Garage& garage, const drift::VehicleParams& car,
              std::string& error, bool window_readback = false);
    /// Initializes Metal without a window/CAMetalLayer for headless offscreen captures.
    bool init_offscreen(const drift::Garage& garage, const drift::VehicleParams& car,
                        std::string& error);
    void shutdown();

    /// Swaps in the static mesh of another level. On failure the current mesh stays and the
    /// call returns false. Frames already queued keep the old buffer alive until they finish.
    bool set_garage(const drift::Garage& garage);

    /// Keep the layer's drawable and the depth buffer at the window's pixel size (Retina-aware;
    /// called every frame, cheap when unchanged).
    void set_drawable_size(std::uint32_t width, std::uint32_t height);
    std::uint32_t width() const { return width_; }
    std::uint32_t height() const { return height_; }
    std::uint32_t sample_count() const { return static_cast<std::uint32_t>(sample_count_); }

    /// Encodes and presents one frame; false when there was nothing to draw into (no drawable
    /// yet, a zero-sized or hidden window), so the caller can sleep instead of spinning.
    bool render(const RenderFrame& f);
    /// Presents and saves the same drawable. Requires window_readback at initialization.
    bool render_window_to_ppm(const RenderFrame& f, const std::string& path, std::string& error);
    /// Frames whose command buffer finished in error (each is logged, then rate-limited).
    std::uint64_t gpu_errors() const { return gpu_errors_; }
    /// Encodes one frame into an offscreen resolve texture and writes a binary P6 PPM image.
    bool render_to_ppm(const RenderFrame& f, std::uint32_t width, std::uint32_t height,
                       const std::string& path, std::string& error);

private:
    static constexpr int kFramesInFlight = 3;

    bool init_device_and_resources(const drift::Garage& garage, const drift::VehicleParams& car,
                                   std::string& error);
    void allocate_targets(std::uint32_t width, std::uint32_t height);
    bool encode_frame(MTL::CommandBuffer* cmd, MTL::Texture* resolve_target, const RenderFrame& f,
                      int slot);
    bool render_window(const RenderFrame& f, const std::string* path, std::string* error);
    bool commit_capture(MTL::CommandBuffer* cmd, MTL::Texture* source, CA::MetalDrawable* drawable,
                        const std::string& path, std::string& error);
    MTL::Buffer* upload_static(const std::vector<Vertex>& v, NS::UInteger& count);
    MTL::RenderPipelineState* make_pipeline(MTL::Library* lib, const char* vs, const char* fs,
                                            bool blend, std::string& error);
    bool ensure_dynamic_capacity(int slot, std::size_t bytes);
    void draw_mesh(MTL::RenderCommandEncoder* enc, MTL::Buffer* buf, NS::UInteger offset,
                   NS::UInteger count, const M4& model, float alpha = 1.0f);

    MTL::Device* device_{nullptr};
    MTL::CommandQueue* queue_{nullptr};
    CA::MetalLayer* layer_{nullptr};
    MTL::RenderPipelineState* scene_opaque_{nullptr};
    MTL::RenderPipelineState* scene_blend_{nullptr};
    MTL::RenderPipelineState* hud_pipeline_{nullptr};
    MTL::DepthStencilState* depth_write_{nullptr};
    MTL::DepthStencilState* depth_test_only_{nullptr};
    MTL::DepthStencilState* depth_off_{nullptr};
    MTL::Texture* msaa_color_{nullptr};
    MTL::Texture* depth_{nullptr};
    MTL::Texture* offscreen_color_{nullptr};
    NS::UInteger sample_count_{1};
    bool memoryless_{false};

    MTL::Buffer* garage_buf_{nullptr};
    MTL::Buffer* body_buf_{nullptr};
    MTL::Buffer* glass_buf_{nullptr};
    std::array<MTL::Buffer*, 2> pod_buf_{};
    std::array<MTL::Buffer*, 4> wheel_buf_{};
    std::array<MTL::Buffer*, 4> caliper_buf_{};
    MTL::Buffer* shadow_buf_{nullptr};
    NS::UInteger garage_count_{0}, body_count_{0}, glass_count_{0}, shadow_count_{0};
    std::array<NS::UInteger, 2> pod_count_{};
    std::array<NS::UInteger, 4> wheel_count_{};
    std::array<NS::UInteger, 4> caliper_count_{};

    std::array<MTL::Buffer*, kFramesInFlight> dynamic_{};
    std::array<std::size_t, kFramesInFlight> dynamic_capacity_{};
    std::array<MTL::CommandBuffer*, kFramesInFlight> in_flight_{};
    int slot_{0};
    std::uint64_t gpu_errors_{0};
    std::uint32_t width_{0};
    std::uint32_t height_{0};
};

}  // namespace gfx
