#pragma once
#include "mesh.hpp"
#include "sim/vehicle.hpp"
#include <SDL.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <array>
#include <cstdint>

namespace gfx {

struct HudInfo {
  float speedKmh = 0, rpm = 0, driftDeg = 0;
  int gear = 1;
  bool reverse = false, muted = false;
};

class Renderer {
public:
  Renderer(SDL_Window* window, SDL_MetalView view);
  ~Renderer();
  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  void draw(const sim::Pose& pose, float speed, bool brake, const HudInfo& hud,
            float frameDt);
  void addSkid(sim::Vec2 a, sim::Vec2 b, float alpha);
  void cycleCamera() { camMode_ = (camMode_ + 1) % 3; }

private:
  struct GpuMesh { MTL::Buffer* vb = nullptr; MTL::Buffer* ib = nullptr;
                   uint32_t indexCount = 0; };
  GpuMesh upload(const MeshData& m);
  void releaseMesh(GpuMesh& m);
  void resize(int w, int h);

  SDL_Window* window_;
  CA::MetalLayer* layer_ = nullptr;
  MTL::Device* device_ = nullptr;
  MTL::CommandQueue* queue_ = nullptr;
  MTL::RenderPipelineState* opaquePipe_ = nullptr;
  MTL::RenderPipelineState* blendPipe_ = nullptr;
  MTL::DepthStencilState* depthLess_ = nullptr;
  MTL::DepthStencilState* depthAlways_ = nullptr;
  MTL::Texture* depthTex_ = nullptr;
  MTL::Buffer* lightsBuf_ = nullptr;
  MTL::Buffer* skidBuf_ = nullptr;
  MTL::Buffer* hudBuf_ = nullptr;
  GpuMesh garage_, car_, glow_, wheel_, quad_;
  int drawW_ = 0, drawH_ = 0;
  uint32_t skidCursor_ = 0, skidCount_ = 0;
  static constexpr uint32_t kSkidVerts = 8192 * 6;
  static constexpr uint32_t kHudVerts = 96000;
  std::array<float, 3> eye_{-22.0f, 2.4f, 0.0f};
  int camMode_ = 0;
  float spinPhase_ = 0.0f, orbitT_ = 0.0f;
};

} // namespace gfx
