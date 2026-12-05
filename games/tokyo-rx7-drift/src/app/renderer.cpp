#include "renderer.hpp"
#include "shaders.hpp"

#include <CoreGraphics/CGGeometry.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace rx7::app {

namespace {

// 16-byte-aligned uniform layouts matching MSL byte-for-byte
struct alignas(16) FrameUniforms {
  std::array<float, 16> viewProj{};
  float cameraPos[4]{0.0f, 0.0f, 0.0f, 0.0f};
  float carPosDir[4]{0.0f, 0.0f, 0.0f, 1.0f};
  float carForward[4]{0.0f, 0.0f, -1.0f, 0.0f};
  float fogColor[4]{0.045f, 0.052f, 0.068f, 0.014f};
};

struct alignas(16) ObjectUniforms {
  std::array<float, 16> model{};
  float tint[4]{1.0f, 1.0f, 1.0f, 1.0f};
};

static_assert(sizeof(FrameUniforms) == 128, "FrameUniforms layout mismatch");
static_assert(sizeof(ObjectUniforms) == 80, "ObjectUniforms layout mismatch");

template <typename T>
MTL::Buffer* makeStaticBuffer(MTL::Device* device, const std::vector<T>& data) {
  if (data.empty()) {
    return nullptr;
  }
  return device->newBuffer(data.data(),
                           static_cast<NS::UInteger>(data.size() * sizeof(T)),
                           MTL::ResourceStorageModeShared);
}

}  // namespace

MetalRenderer::~MetalRenderer() { shutdown(); }

bool MetalRenderer::init(SDL_Window* window, const rx7::phys::GarageMap& map) {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

  m_metalView = SDL_Metal_CreateView(window);
  if (m_metalView == nullptr) {
    std::fprintf(stderr, "SDL_Metal_CreateView failed: %s\n", SDL_GetError());
    pool->release();
    return false;
  }

  m_layer = static_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(m_metalView));
  if (m_layer == nullptr) {
    std::fprintf(stderr, "SDL_Metal_GetLayer returned null\n");
    pool->release();
    return false;
  }

  m_device = MTL::CreateSystemDefaultDevice();
  if (m_device == nullptr) {
    std::fprintf(stderr, "MTL::CreateSystemDefaultDevice failed\n");
    pool->release();
    return false;
  }

  m_layer->setDevice(m_device);
  m_layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  m_layer->setFramebufferOnly(true);

  m_queue = m_device->newCommandQueue();
  if (m_queue == nullptr || !createPipelines()) {
    pool->release();
    return false;
  }

  const ProceduralMeshes meshes = buildAllProceduralMeshes(map);
  m_garageSolidBuf = makeStaticBuffer(m_device, meshes.garageSolid);
  m_garageMarkBuf = makeStaticBuffer(m_device, meshes.garageMarkings);
  m_rx7BodyBuf = makeStaticBuffer(m_device, meshes.rx7Body);
  m_rx7BrakeBuf = makeStaticBuffer(m_device, meshes.rx7BrakeLights);
  m_wheelBuf = makeStaticBuffer(m_device, meshes.wheel);

  m_garageSolidCount = meshes.garageSolid.size();
  m_garageMarkCount = meshes.garageMarkings.size();
  m_rx7BodyCount = meshes.rx7Body.size();
  m_rx7BrakeCount = meshes.rx7BrakeLights.size();
  m_wheelCount = meshes.wheel.size();

  for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
    m_skidBufs[i] = m_device->newBuffer(
        static_cast<NS::UInteger>(kMaxSkidVerts * sizeof(Vertex3D)),
        MTL::ResourceStorageModeShared);
    m_hudBufs[i] = m_device->newBuffer(
        static_cast<NS::UInteger>(kMaxHudVerts * sizeof(Vertex2D)),
        MTL::ResourceStorageModeShared);
  }

  m_skidVerts.reserve(kMaxSkidVerts);
  m_hudVerts.reserve(kMaxHudVerts);

  syncDrawableAndDepth(window);
  pool->release();
  return true;
}

bool MetalRenderer::createPipelines() {
  const std::string shaderStr = buildMetalShaderSource();
  NS::String* nsSrc = NS::String::string(shaderStr.c_str(), NS::UTF8StringEncoding);
  MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
  NS::Error* err = nullptr;

  MTL::Library* lib = m_device->newLibrary(nsSrc, opts, &err);
  opts->release();
  if (lib == nullptr) {
    std::fprintf(stderr, "MSL compile error: %s\n",
                 (err != nullptr) ? err->localizedDescription()->utf8String() : "unknown");
    return false;
  }

  MTL::Function* v3d = lib->newFunction(NS::String::string("vertexMain3D", NS::UTF8StringEncoding));
  MTL::Function* f3d = lib->newFunction(NS::String::string("fragmentMain3D", NS::UTF8StringEncoding));
  MTL::Function* v2d = lib->newFunction(NS::String::string("vertexMain2D", NS::UTF8StringEncoding));
  MTL::Function* f2d = lib->newFunction(NS::String::string("fragmentMain2D", NS::UTF8StringEncoding));

  // 3D VertexDescriptor
  MTL::VertexDescriptor* vd3 = MTL::VertexDescriptor::alloc()->init();
  vd3->attributes()->object(0)->setFormat(MTL::VertexFormatFloat3);
  vd3->attributes()->object(0)->setOffset(0);
  vd3->attributes()->object(0)->setBufferIndex(0);
  vd3->attributes()->object(1)->setFormat(MTL::VertexFormatFloat3);
  vd3->attributes()->object(1)->setOffset(12);
  vd3->attributes()->object(1)->setBufferIndex(0);
  vd3->attributes()->object(2)->setFormat(MTL::VertexFormatFloat4);
  vd3->attributes()->object(2)->setOffset(24);
  vd3->attributes()->object(2)->setBufferIndex(0);
  vd3->layouts()->object(0)->setStride(sizeof(Vertex3D));
  vd3->layouts()->object(0)->setStepRate(1);
  vd3->layouts()->object(0)->setStepFunction(MTL::VertexStepFunctionPerVertex);

  // 3D Opaque PSO
  MTL::RenderPipelineDescriptor* p3d = MTL::RenderPipelineDescriptor::alloc()->init();
  p3d->setVertexFunction(v3d);
  p3d->setFragmentFunction(f3d);
  p3d->setVertexDescriptor(vd3);
  p3d->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  p3d->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
  m_pso3dOpaque = m_device->newRenderPipelineState(p3d, &err);

  // 3D Alpha-Blended PSO (for skid marks & floor decals)
  auto* ca3 = p3d->colorAttachments()->object(0);
  ca3->setBlendingEnabled(true);
  ca3->setRgbBlendOperation(MTL::BlendOperationAdd);
  ca3->setAlphaBlendOperation(MTL::BlendOperationAdd);
  ca3->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
  ca3->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
  ca3->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  ca3->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  m_pso3dAlpha = m_device->newRenderPipelineState(p3d, &err);
  p3d->release();
  vd3->release();

  // 2D HUD PSO (rendered in same pass -> matches Depth32Float attachment)
  MTL::VertexDescriptor* vd2 = MTL::VertexDescriptor::alloc()->init();
  vd2->attributes()->object(0)->setFormat(MTL::VertexFormatFloat2);
  vd2->attributes()->object(0)->setOffset(0);
  vd2->attributes()->object(0)->setBufferIndex(0);
  vd2->attributes()->object(1)->setFormat(MTL::VertexFormatFloat4);
  vd2->attributes()->object(1)->setOffset(8);
  vd2->attributes()->object(1)->setBufferIndex(0);
  vd2->layouts()->object(0)->setStride(sizeof(Vertex2D));
  vd2->layouts()->object(0)->setStepRate(1);
  vd2->layouts()->object(0)->setStepFunction(MTL::VertexStepFunctionPerVertex);

  MTL::RenderPipelineDescriptor* p2d = MTL::RenderPipelineDescriptor::alloc()->init();
  p2d->setVertexFunction(v2d);
  p2d->setFragmentFunction(f2d);
  p2d->setVertexDescriptor(vd2);
  auto* ca2 = p2d->colorAttachments()->object(0);
  ca2->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  ca2->setBlendingEnabled(true);
  ca2->setRgbBlendOperation(MTL::BlendOperationAdd);
  ca2->setAlphaBlendOperation(MTL::BlendOperationAdd);
  ca2->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
  ca2->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
  ca2->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  ca2->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  p2d->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
  m_pso2dHud = m_device->newRenderPipelineState(p2d, &err);
  p2d->release();
  vd2->release();

  v3d->release();
  f3d->release();
  v2d->release();
  f2d->release();
  lib->release();

  // Depth-stencil states
  MTL::DepthStencilDescriptor* dsd = MTL::DepthStencilDescriptor::alloc()->init();
  dsd->setDepthCompareFunction(MTL::CompareFunctionLess);
  dsd->setDepthWriteEnabled(true);
  m_depthWriteOn = m_device->newDepthStencilState(dsd);

  dsd->setDepthCompareFunction(MTL::CompareFunctionLessEqual);
  dsd->setDepthWriteEnabled(false);
  m_depthWriteOff = m_device->newDepthStencilState(dsd);

  dsd->setDepthCompareFunction(MTL::CompareFunctionAlways);
  dsd->setDepthWriteEnabled(false);
  m_depthAlwaysOff = m_device->newDepthStencilState(dsd);
  dsd->release();

  return (m_pso3dOpaque != nullptr && m_pso3dAlpha != nullptr && m_pso2dHud != nullptr);
}

void MetalRenderer::syncDrawableAndDepth(SDL_Window* window) {
  int dw = 0;
  int dh = 0;
  SDL_Metal_GetDrawableSize(window, &dw, &dh);
  if (dw <= 0 || dh <= 0) {
    m_drawableW = 0;
    m_drawableH = 0;
    return;
  }

  if (dw == m_drawableW && dh == m_drawableH && m_depthTexture != nullptr) {
    return;
  }

  m_drawableW = dw;
  m_drawableH = dh;
  m_layer->setDrawableSize(CGSize{static_cast<double>(dw), static_cast<double>(dh)});

  if (m_depthTexture != nullptr) {
    m_depthTexture->release();
    m_depthTexture = nullptr;
  }

  MTL::TextureDescriptor* desc = MTL::TextureDescriptor::texture2DDescriptor(
      MTL::PixelFormatDepth32Float,
      static_cast<NS::UInteger>(dw),
      static_cast<NS::UInteger>(dh),
      false);
  desc->setUsage(MTL::TextureUsageRenderTarget);
  desc->setStorageMode(MTL::StorageModePrivate);
  m_depthTexture = m_device->newTexture(desc);
}

void MetalRenderer::clearSkidMarks() noexcept { m_skidVerts.clear(); }

void MetalRenderer::appendSkidSegment(const rx7::phys::Vec2& p0,
                                      const rx7::phys::Vec2& p1,
                                      float intensity) {
  const rx7::phys::Vec2 diff = p1 - p0;
  const double segLen = rx7::phys::length(diff);
  if (segLen < 0.08 || segLen > 4.0) {
    return;
  }

  const rx7::phys::Vec2 dir = diff / segLen;
  const rx7::phys::Vec2 perp{-dir.z * 0.13, dir.x * 0.13};
  constexpr float kSkidY = 0.025f;  // 1 cm above floor markings -> zero z-fighting
  const float shade = 0.03f;
  const float col[4] = {shade, shade, shade, 4.0f};
  (void)intensity;

  const auto makeV = [&](const rx7::phys::Vec2& pt) {
    return Vertex3D{
        {static_cast<float>(pt.x), kSkidY, static_cast<float>(pt.z)},
        {0.0f, 1.0f, 0.0f},
        {col[0], col[1], col[2], col[3]},
    };
  };

  if (m_skidVerts.size() + 6 > kMaxSkidVerts) {
    // Drop oldest 600 vertices (100 quads) to stay bounded
    m_skidVerts.erase(m_skidVerts.begin(), m_skidVerts.begin() + 600);
  }

  const Vertex3D v00 = makeV(p0 - perp);
  const Vertex3D v01 = makeV(p0 + perp);
  const Vertex3D v11 = makeV(p1 + perp);
  const Vertex3D v10 = makeV(p1 - perp);

  m_skidVerts.push_back(v00);
  m_skidVerts.push_back(v10);
  m_skidVerts.push_back(v11);
  m_skidVerts.push_back(v00);
  m_skidVerts.push_back(v11);
  m_skidVerts.push_back(v01);
}

void MetalRenderer::renderFrame(SDL_Window* window,
                                const rx7::phys::VehicleState& car,
                                const rx7::phys::Vec3& camEye,
                                const rx7::phys::Vec3& camTarget,
                                const HudTelemetry& hud,
                                float elapsedSec) {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

  syncDrawableAndDepth(window);
  if (m_drawableW <= 0 || m_drawableH <= 0 || m_depthTexture == nullptr) {
    pool->release();
    return;
  }

  // Wait for an available triple-buffered GPU slot before writing dynamic buffers
  m_frameSem.acquire();
  const std::size_t slot = m_frameSlot;
  m_frameSlot = (m_frameSlot + 1U) % kMaxFramesInFlight;

  CA::MetalDrawable* drawable = m_layer->nextDrawable();
  if (drawable == nullptr) {
    m_frameSem.release();
    pool->release();
    return;
  }

  int winW = 1;
  int winH = 1;
  SDL_GetWindowSize(window, &winW, &winH);

  // Build crisp 2D HUD in logical window coordinates (scales identically on Retina & non-Retina)
  buildHudGeometry(m_hudVerts, hud, winW, winH);
  const std::size_t hudCount = std::min(m_hudVerts.size(), kMaxHudVerts);
  if (hudCount > 0) {
    std::memcpy(m_hudBufs[slot]->contents(), m_hudVerts.data(), hudCount * sizeof(Vertex2D));
  }

  const std::size_t skidCount = std::min(m_skidVerts.size(), kMaxSkidVerts);
  if (skidCount > 0) {
    std::memcpy(m_skidBufs[slot]->contents(), m_skidVerts.data(), skidCount * sizeof(Vertex3D));
  }

  // Camera matrices
  const float aspect = static_cast<float>(m_drawableW) / static_cast<float>(m_drawableH);
  const rx7::phys::Mat4 proj = rx7::phys::perspectiveMetalRH(1.02f, aspect, 0.25f, 220.0f);
  const rx7::phys::Mat4 view = rx7::phys::lookAtRH(camEye, camTarget, {0.0f, 1.0f, 0.0f});
  const rx7::phys::Mat4 vp = rx7::phys::mul(proj, view);

  const rx7::phys::Vec2 fwd2 = rx7::phys::forwardFromYaw(car.yaw);
  FrameUniforms frameU{};
  frameU.viewProj = vp.m;
  frameU.cameraPos[0] = camEye.x;
  frameU.cameraPos[1] = camEye.y;
  frameU.cameraPos[2] = camEye.z;
  frameU.cameraPos[3] = elapsedSec;
  frameU.carPosDir[0] = static_cast<float>(car.pos.x);
  frameU.carPosDir[1] = car.braking ? 1.0f : 0.0f;
  frameU.carPosDir[2] = static_cast<float>(car.pos.z);
  frameU.carPosDir[3] = 1.0f;
  frameU.carForward[0] = static_cast<float>(fwd2.x);
  frameU.carForward[1] = 0.0f;
  frameU.carForward[2] = static_cast<float>(fwd2.z);
  frameU.carForward[3] = static_cast<float>(std::clamp(car.speedKmh / 140.0, 0.0, 1.0));

  MTL::CommandBuffer* cmd = m_queue->commandBuffer();
  cmd->addCompletedHandler([sem = &m_frameSem](MTL::CommandBuffer*) { sem->release(); });

  MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::renderPassDescriptor();
  auto* colorAtt = rpd->colorAttachments()->object(0);
  colorAtt->setTexture(drawable->texture());
  colorAtt->setLoadAction(MTL::LoadActionClear);
  colorAtt->setStoreAction(MTL::StoreActionStore);
  colorAtt->setClearColor(MTL::ClearColor::Make(0.045, 0.052, 0.068, 1.0));

  auto* depthAtt = rpd->depthAttachment();
  depthAtt->setTexture(m_depthTexture);
  depthAtt->setLoadAction(MTL::LoadActionClear);
  depthAtt->setStoreAction(MTL::StoreActionDontCare);
  depthAtt->setClearDepth(1.0);

  MTL::RenderCommandEncoder* enc = cmd->renderCommandEncoder(rpd);
  enc->setViewport(MTL::Viewport{
      0.0, 0.0, static_cast<double>(m_drawableW), static_cast<double>(m_drawableH), 0.0, 1.0});
  enc->setCullMode(MTL::CullModeBack);
  enc->setFrontFacingWinding(MTL::WindingCounterClockwise);

  enc->setVertexBytes(&frameU, sizeof(frameU), static_cast<NS::UInteger>(1));
  enc->setFragmentBytes(&frameU, sizeof(frameU), static_cast<NS::UInteger>(1));

  // 1. Opaque Garage Structure
  enc->setRenderPipelineState(m_pso3dOpaque);
  enc->setDepthStencilState(m_depthWriteOn);
  enc->setDepthBias(0.0f, 0.0f, 0.0f);

  ObjectUniforms identityU{};
  identityU.model = rx7::phys::Mat4{}.m;
  enc->setVertexBytes(&identityU, sizeof(identityU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&identityU, sizeof(identityU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_garageSolidBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_garageSolidCount));

  // 2. Floor Markings + Persistent Tire Skid Marks (alpha blended, depth bias, depth write off)
  enc->setRenderPipelineState(m_pso3dAlpha);
  enc->setDepthStencilState(m_depthWriteOff);
  enc->setDepthBias(-1.0f, -1.0f, 0.0f);

  ObjectUniforms markU{};
  markU.model = rx7::phys::Mat4{}.m;
  markU.tint[3] = 0.85f;
  enc->setVertexBytes(&markU, sizeof(markU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&markU, sizeof(markU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_garageMarkBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_garageMarkCount));

  if (skidCount > 0) {
    ObjectUniforms skidU{};
    skidU.model = rx7::phys::Mat4{}.m;
    skidU.tint[3] = 0.62f;
    enc->setVertexBytes(&skidU, sizeof(skidU), static_cast<NS::UInteger>(2));
    enc->setFragmentBytes(&skidU, sizeof(skidU), static_cast<NS::UInteger>(2));
    enc->setVertexBuffer(m_skidBufs[slot], static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                        static_cast<NS::UInteger>(0),
                        static_cast<NS::UInteger>(skidCount));
  }

  // 3. Mazda RX-7 Body (with visible pitch & roll weight transfer)
  enc->setRenderPipelineState(m_pso3dOpaque);
  enc->setDepthStencilState(m_depthWriteOn);
  enc->setDepthBias(0.0f, 0.0f, 0.0f);

  const rx7::phys::Mat4 carBase = rx7::phys::mul(
      rx7::phys::translate(static_cast<float>(car.pos.x), 0.0f, static_cast<float>(car.pos.z)),
      rx7::phys::rotateY(static_cast<float>(car.yaw)));

  const rx7::phys::Mat4 carBodyMat = rx7::phys::mul(
      carBase,
      rx7::phys::mul(rx7::phys::rotateX(static_cast<float>(car.pitchAngle)),
                     rx7::phys::rotateZ(static_cast<float>(car.rollAngle))));

  ObjectUniforms carU{};
  carU.model = carBodyMat.m;
  carU.tint[3] = 0.1f;
  enc->setVertexBytes(&carU, sizeof(carU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&carU, sizeof(carU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_rx7BodyBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_rx7BodyCount));

  // Brake / Taillights (brighten intensely on braking or handbrake)
  ObjectUniforms brakeU = carU;
  brakeU.tint[0] = car.braking ? 1.5f : 0.48f;
  brakeU.tint[1] = car.braking ? 1.0f : 0.25f;
  brakeU.tint[2] = car.braking ? 1.0f : 0.25f;
  brakeU.tint[3] = car.braking ? 1.4f : 0.0f;
  enc->setVertexBytes(&brakeU, sizeof(brakeU), static_cast<NS::UInteger>(2));
  enc->setFragmentBytes(&brakeU, sizeof(brakeU), static_cast<NS::UInteger>(2));
  enc->setVertexBuffer(m_rx7BrakeBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                      static_cast<NS::UInteger>(0),
                      static_cast<NS::UInteger>(m_rx7BrakeCount));

  // 4 Articulated Wheels (front steer + 4-wheel spin)
  constexpr std::array<std::array<float, 3>, 4> kWheelLocalPos{{
      {-0.76f, 0.315f, -1.213f},  // FL
      {0.76f, 0.315f, -1.213f},   // FR
      {-0.76f, 0.315f, 1.213f},   // RL
      {0.76f, 0.315f, 1.213f},    // RR
  }};

  enc->setVertexBuffer(m_wheelBuf, static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
  for (std::size_t i = 0; i < 4; ++i) {
    const float steer = (i < 2) ? static_cast<float>(car.steerAngle) : 0.0f;
    const float spin = -static_cast<float>(car.wheelSpin[i]);
    const rx7::phys::Mat4 wLocal = rx7::phys::mul(
        rx7::phys::translate(kWheelLocalPos[i][0], kWheelLocalPos[i][1], kWheelLocalPos[i][2]),
        rx7::phys::mul(rx7::phys::rotateY(steer), rx7::phys::rotateX(spin)));
    ObjectUniforms wu{};
    wu.model = rx7::phys::mul(carBase, wLocal).m;
    enc->setVertexBytes(&wu, sizeof(wu), static_cast<NS::UInteger>(2));
    enc->setFragmentBytes(&wu, sizeof(wu), static_cast<NS::UInteger>(2));
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                        static_cast<NS::UInteger>(0),
                        static_cast<NS::UInteger>(m_wheelCount));
  }

  // 4. Procedural 2D Vector HUD
  if (hudCount > 0) {
    enc->setRenderPipelineState(m_pso2dHud);
    enc->setDepthStencilState(m_depthAlwaysOff);
    enc->setCullMode(MTL::CullModeNone);
    enc->setVertexBuffer(m_hudBufs[slot], static_cast<NS::UInteger>(0), static_cast<NS::UInteger>(0));
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                        static_cast<NS::UInteger>(0),
                        static_cast<NS::UInteger>(hudCount));
  }

  enc->endEncoding();
  cmd->presentDrawable(drawable);
  cmd->commit();

  pool->release();
}

void MetalRenderer::shutdown() {
  // Drain all in-flight command buffers before tearing down semaphore/resources (prevents ASan UAF)
  if (m_queue != nullptr) {
    for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
      m_frameSem.acquire();
    }
    for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
      m_frameSem.release();
    }
  }

  auto releaseObj = [](auto*& ptr) {
    if (ptr != nullptr) {
      ptr->release();
      ptr = nullptr;
    }
  };

  for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
    releaseObj(m_skidBufs[i]);
    releaseObj(m_hudBufs[i]);
  }
  releaseObj(m_garageSolidBuf);
  releaseObj(m_garageMarkBuf);
  releaseObj(m_rx7BodyBuf);
  releaseObj(m_rx7BrakeBuf);
  releaseObj(m_wheelBuf);
  releaseObj(m_depthTexture);
  releaseObj(m_depthWriteOn);
  releaseObj(m_depthWriteOff);
  releaseObj(m_depthAlwaysOff);
  releaseObj(m_pso3dOpaque);
  releaseObj(m_pso3dAlpha);
  releaseObj(m_pso2dHud);
  releaseObj(m_queue);
  releaseObj(m_device);

  if (m_metalView != nullptr) {
    SDL_Metal_DestroyView(m_metalView);
    m_metalView = nullptr;
  }
  m_layer = nullptr;
}

}  // namespace rx7::app
