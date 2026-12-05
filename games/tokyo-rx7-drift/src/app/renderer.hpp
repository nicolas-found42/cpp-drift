#pragma once

#include "geometry.hpp"
#include "hud.hpp"
#include "physics/garage_map.hpp"
#include "physics/vehicle.hpp"

#include <SDL.h>

#include <array>
#include <semaphore>
#include <vector>

namespace CA {
class MetalLayer;
}
namespace MTL {
class Buffer;
class CommandQueue;
class DepthStencilState;
class Device;
class RenderPipelineState;
class Texture;
}  // namespace MTL

namespace rx7::app {

class MetalRenderer {
 public:
  static constexpr std::size_t kMaxFramesInFlight = 3;
  static constexpr std::size_t kMaxSkidVerts = 12000;
  static constexpr std::size_t kMaxHudVerts = 24000;

  MetalRenderer() = default;
  ~MetalRenderer();

  MetalRenderer(const MetalRenderer&) = delete;
  MetalRenderer& operator=(const MetalRenderer&) = delete;

  bool init(SDL_Window* window, const rx7::phys::GarageMap& map);
  void shutdown();

  void clearSkidMarks() noexcept;
  void appendSkidSegment(const rx7::phys::Vec2& p0, const rx7::phys::Vec2& p1, float intensity);

  void renderFrame(SDL_Window* window,
                   const rx7::phys::VehicleState& car,
                   const rx7::phys::Vec3& camEye,
                   const rx7::phys::Vec3& camTarget,
                   const HudTelemetry& hud,
                   float elapsedSec);

 private:
  bool createPipelines();
  void syncDrawableAndDepth(SDL_Window* window);

  SDL_MetalView m_metalView{nullptr};
  CA::MetalLayer* m_layer{nullptr};
  MTL::Device* m_device{nullptr};
  MTL::CommandQueue* m_queue{nullptr};

  MTL::RenderPipelineState* m_pso3dOpaque{nullptr};
  MTL::RenderPipelineState* m_pso3dAlpha{nullptr};
  MTL::RenderPipelineState* m_pso2dHud{nullptr};

  MTL::DepthStencilState* m_depthWriteOn{nullptr};
  MTL::DepthStencilState* m_depthWriteOff{nullptr};
  MTL::DepthStencilState* m_depthAlwaysOff{nullptr};
  MTL::Texture* m_depthTexture{nullptr};

  // Static scene buffers
  MTL::Buffer* m_garageSolidBuf{nullptr};
  MTL::Buffer* m_garageMarkBuf{nullptr};
  MTL::Buffer* m_rx7BodyBuf{nullptr};
  MTL::Buffer* m_rx7BrakeBuf{nullptr};
  MTL::Buffer* m_wheelBuf{nullptr};

  std::size_t m_garageSolidCount{0};
  std::size_t m_garageMarkCount{0};
  std::size_t m_rx7BodyCount{0};
  std::size_t m_rx7BrakeCount{0};
  std::size_t m_wheelCount{0};

  // Triple-buffered dynamic buffers (zero GPU/CPU overwrite flicker)
  std::array<MTL::Buffer*, kMaxFramesInFlight> m_skidBufs{nullptr, nullptr, nullptr};
  std::array<MTL::Buffer*, kMaxFramesInFlight> m_hudBufs{nullptr, nullptr, nullptr};
  std::counting_semaphore<kMaxFramesInFlight> m_frameSem{kMaxFramesInFlight};
  std::size_t m_frameSlot{0};

  // CPU ring buffer of persistent tire skid quads
  std::vector<Vertex3D> m_skidVerts{};
  std::vector<Vertex2D> m_hudVerts{};

  int m_drawableW{0};
  int m_drawableH{0};
};

}  // namespace rx7::app
