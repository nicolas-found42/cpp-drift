#include "renderer.hpp"
#include "shaders.hpp"
#include "font.hpp"
#include "sim/math.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gfx {

namespace {

struct GpuUniforms {
  float viewProj[16];
  float model[16];
  float tint[4];
  float mat[4]; // spec, shininess, emissiveBoost, unlit
  float camPos[4];
  float fog[4];
};
static_assert(sizeof(GpuUniforms) == 192);
struct GpuLight { float posRadius[4]; float color[4]; };
static_assert(sizeof(GpuLight) == 32);

using Mat4 = std::array<float, 16>;

Mat4 identity() {
  Mat4 m{};
  m[0] = m[5] = m[10] = m[15] = 1.0f;
  return m;
}
Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int c = 0; c < 4; ++c)
    for (int rr = 0; rr < 4; ++rr) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k)
        s += a[static_cast<std::size_t>(k * 4 + rr)] *
             b[static_cast<std::size_t>(c * 4 + k)];
      r[static_cast<std::size_t>(c * 4 + rr)] = s;
    }
  return r;
}
Mat4 translation(float x, float y, float z) {
  Mat4 m = identity();
  m[12] = x; m[13] = y; m[14] = z;
  return m;
}
Mat4 scaling(float x, float y, float z) {
  Mat4 m = identity();
  m[0] = x; m[5] = y; m[10] = z;
  return m;
}
Mat4 rotX(float a) {
  Mat4 m = identity();
  float c = std::cos(a), s = std::sin(a);
  m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
  return m;
}
Mat4 rotY(float a) {
  Mat4 m = identity();
  float c = std::cos(a), s = std::sin(a);
  m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
  return m;
}
// Sim plane (x,y) -> world (x,0,y); model +Z forward, +X right.
Mat4 carModel(const sim::Pose& p) {
  float c = std::cos(p.yaw), s = std::sin(p.yaw);
  Mat4 m{};
  m[0] = s; m[2] = -c;
  m[5] = 1.0f;
  m[8] = c; m[10] = s;
  m[12] = p.x; m[14] = p.y; m[15] = 1.0f;
  return m;
}
Mat4 perspective(float fovY, float aspect, float n, float f) {
  Mat4 m{};
  float t = 1.0f / std::tan(fovY * 0.5f);
  m[0] = t / aspect; m[5] = t;
  m[10] = f / (n - f); m[11] = -1.0f;
  m[14] = n * f / (n - f);
  return m; // RH view, Metal NDC z in [0,1]
}
Mat4 lookAt(const std::array<float, 3>& e, const std::array<float, 3>& t) {
  V3 f = norm({t[0] - e[0], t[1] - e[1], t[2] - e[2]});
  V3 s = norm(cross(f, {0, 1, 0}));
  V3 u = cross(s, f);
  Mat4 m{};
  m[0] = s.x; m[1] = u.x; m[2] = -f.x;
  m[4] = s.y; m[5] = u.y; m[6] = -f.y;
  m[8] = s.z; m[9] = u.z; m[10] = -f.z;
  m[12] = -(s.x * e[0] + s.y * e[1] + s.z * e[2]);
  m[13] = -(u.x * e[0] + u.y * e[1] + u.z * e[2]);
  m[14] = f.x * e[0] + f.y * e[1] + f.z * e[2];
  m[15] = 1.0f;
  return m;
}
Mat4 orthoHud(float w, float h) {
  Mat4 m{};
  m[0] = 2.0f / w; m[5] = -2.0f / h; m[10] = 0.5f;
  m[12] = -1.0f; m[13] = 1.0f; m[14] = 0.5f; m[15] = 1.0f;
  return m;
}

void hudQuad(std::vector<Vertex>& v, float x, float y, float w, float h,
             float r, float g, float b, float a) {
  const Vertex q[6] = {
      {{x, y, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x, y + h, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x + w, y + h, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x, y, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x + w, y + h, 0}, {0, 1, 0}, {r, g, b}, 0, a},
      {{x + w, y, 0}, {0, 1, 0}, {r, g, b}, 0, a}};
  for (const Vertex& vert : q) v.push_back(vert);
}
void hudText(std::vector<Vertex>& v, const char* text, float x, float y, float px,
             float r, float g, float b, float a) {
  float cx = x;
  for (const char* p = text; *p; ++p) {
    const Glyph* gl = findGlyph(*p);
    for (int row = 0; row < 7; ++row) {
      uint32_t bits = gl->rows[static_cast<std::size_t>(row)];
      for (int col = 0; col < 5; ++col)
        if ((bits & (1u << (4 - col))) != 0u)
          hudQuad(v, cx + static_cast<float>(col) * px,
                  y + static_cast<float>(row) * px, px, px, r, g, b, a);
    }
    cx += 6.0f * px;
  }
}

MTL::RenderPipelineState* makePipe(MTL::Device* dev, MTL::Library* lib, bool blend) {
  auto* desc = MTL::RenderPipelineDescriptor::alloc()->init();
  NS::String* vn = NS::String::string("vmain", NS::UTF8StringEncoding);
  NS::String* fn = NS::String::string("fmain", NS::UTF8StringEncoding);
  desc->setVertexFunction(lib->newFunction(vn));
  desc->setFragmentFunction(lib->newFunction(fn));
  auto* ca = desc->colorAttachments()->object(0);
  ca->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  if (blend) {
    ca->setBlendingEnabled(true);
    ca->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
    ca->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
    ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
    ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
  }
  desc->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
  auto* vd = MTL::VertexDescriptor::vertexDescriptor();
  const MTL::VertexFormat fmts[5] = {
      MTL::VertexFormatFloat3, MTL::VertexFormatFloat3, MTL::VertexFormatFloat3,
      MTL::VertexFormatFloat, MTL::VertexFormatFloat};
  const NS::UInteger offs[5] = {0, 12, 24, 36, 40};
  for (int i = 0; i < 5; ++i) {
    auto* at = vd->attributes()->object(static_cast<NS::UInteger>(i));
    at->setFormat(fmts[i]);
    at->setOffset(offs[i]);
    at->setBufferIndex(0);
  }
  vd->layouts()->object(0)->setStride(44);
  desc->setVertexDescriptor(vd);
  NS::Error* err = nullptr;
  auto* pipe = dev->newRenderPipelineState(desc, &err);
  desc->release();
  if (!pipe) {
    std::string msg = err ? err->localizedDescription()->utf8String() : "unknown";
    throw std::runtime_error("pipeline: " + msg);
  }
  return pipe;
}

MTL::DepthStencilState* makeDepth(MTL::Device* dev, bool write) {
  auto* d = MTL::DepthStencilDescriptor::alloc()->init();
  d->setDepthCompareFunction(write ? MTL::CompareFunctionLess : MTL::CompareFunctionAlways);
  d->setDepthWriteEnabled(write);
  auto* s = dev->newDepthStencilState(d);
  d->release();
  return s;
}

} // namespace

Renderer::Renderer(SDL_Window* window, SDL_MetalView view) : window_(window) {
  auto* pool = NS::AutoreleasePool::alloc()->init();
  device_ = MTL::CreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");
  // The requested bridge: SDL's layer handle cast straight to CA::MetalLayer*.
  layer_ = reinterpret_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(view));
  layer_->setDevice(device_);
  layer_->setPixelFormat(MTL::PixelFormatBGRA8Unorm);
  layer_->setDisplaySyncEnabled(true); // vsync at 60 or 120 Hz ProMotion
  queue_ = device_->newCommandQueue();

  NS::Error* err = nullptr;
  NS::String* src = NS::String::string(kMslSource, NS::UTF8StringEncoding);
  MTL::Library* lib = device_->newLibrary(src, nullptr, &err);
  if (!lib) {
    std::string msg = err ? err->localizedDescription()->utf8String() : "unknown";
    throw std::runtime_error("MSL compile: " + msg);
  }
  opaquePipe_ = makePipe(device_, lib, false);
  blendPipe_ = makePipe(device_, lib, true);
  lib->release();
  depthLess_ = makeDepth(device_, true);
  depthAlways_ = makeDepth(device_, false);

  sim::Garage layout;
  garage_ = upload(buildGarage(layout));
  car_ = upload(buildCarBody());
  glow_ = upload(buildCarGlow());
  wheel_ = upload(buildWheel());
  quad_ = upload(buildUnitQuad());
  lightsBuf_ = device_->newBuffer(16 * sizeof(GpuLight), MTL::ResourceStorageModeShared);
  skidBuf_ = device_->newBuffer(static_cast<NS::UInteger>(kSkidVerts) * sizeof(Vertex),
                                MTL::ResourceStorageModeShared); // zero-filled
  hudBuf_ = device_->newBuffer(static_cast<NS::UInteger>(kHudVerts) * sizeof(Vertex),
                               MTL::ResourceStorageModeShared);
  int w = 0, h = 0;
  SDL_Metal_GetDrawableSize(window_, &w, &h);
  resize(w, h);
  pool->release();
}

Renderer::~Renderer() {
  releaseMesh(garage_); releaseMesh(car_); releaseMesh(glow_);
  releaseMesh(wheel_); releaseMesh(quad_);
  if (lightsBuf_) lightsBuf_->release();
  if (skidBuf_) skidBuf_->release();
  if (hudBuf_) hudBuf_->release();
  if (depthTex_) depthTex_->release();
  if (depthLess_) depthLess_->release();
  if (depthAlways_) depthAlways_->release();
  if (opaquePipe_) opaquePipe_->release();
  if (blendPipe_) blendPipe_->release();
  if (queue_) queue_->release();
  if (device_) device_->release();
}

Renderer::GpuMesh Renderer::upload(const MeshData& m) {
  GpuMesh g;
  g.vb = device_->newBuffer(m.verts.data(),
                            static_cast<NS::UInteger>(m.verts.size() * sizeof(Vertex)),
                            MTL::ResourceStorageModeShared);
  g.ib = device_->newBuffer(m.idx.data(),
                            static_cast<NS::UInteger>(m.idx.size() * sizeof(uint32_t)),
                            MTL::ResourceStorageModeShared);
  g.indexCount = static_cast<uint32_t>(m.idx.size());
  return g;
}

void Renderer::releaseMesh(GpuMesh& m) {
  if (m.vb) { m.vb->release(); m.vb = nullptr; }
  if (m.ib) { m.ib->release(); m.ib = nullptr; }
}

void Renderer::resize(int w, int h) {
  if (w <= 0 || h <= 0) return;
  drawW_ = w; drawH_ = h;
  layer_->setDrawableSize(CGSize{static_cast<CGFloat>(w), static_cast<CGFloat>(h)});
  if (depthTex_) depthTex_->release();
  auto* td = MTL::TextureDescriptor::texture2DDescriptor(
      MTL::PixelFormatDepth32Float, static_cast<NS::UInteger>(w),
      static_cast<NS::UInteger>(h), false);
  td->setUsage(MTL::TextureUsageRenderTarget);
  td->setStorageMode(MTL::StorageModePrivate);
  depthTex_ = device_->newTexture(td);
}

void Renderer::addSkid(sim::Vec2 a, sim::Vec2 b, float alpha) {
  sim::Vec2 d = b - a;
  float l = sim::len(d);
  if (l < 1e-4f) return;
  sim::Vec2 p = sim::perp(d / l) * 0.12f;
  const float y = 0.016f;
  Vertex q[6];
  const sim::Vec2 corners[6] = {a - p, a + p, b + p, a - p, b + p, b - p};
  for (int i = 0; i < 6; ++i) {
    q[i] = {{corners[static_cast<std::size_t>(i)].x, y,
             corners[static_cast<std::size_t>(i)].y},
            {0, 1, 0}, {0.05f, 0.05f, 0.06f}, 0.0f, alpha};
  }
  auto* dst = static_cast<Vertex*>(skidBuf_->contents()) + skidCursor_;
  std::memcpy(dst, q, sizeof(q));
  skidBuf_->didModifyRange(NS::Range::Make(
      static_cast<NS::UInteger>(skidCursor_) * sizeof(Vertex), sizeof(q)));
  skidCursor_ = (skidCursor_ + 6) % kSkidVerts;
  if (skidCount_ < kSkidVerts) skidCount_ += 6;
}

void Renderer::draw(const sim::Pose& pose, float speed, bool brake,
                    const HudInfo& hud, float frameDt) {
  int w = 0, h = 0;
  SDL_Metal_GetDrawableSize(window_, &w, &h);
  if (w <= 0 || h <= 0) return;
  if (w != drawW_ || h != drawH_) resize(w, h);

  CA::MetalDrawable* drawable = layer_->nextDrawable();
  if (!drawable) return;

  const float fx = std::cos(pose.yaw), fz = std::sin(pose.yaw);
  const float lx = -fz, lz = fx;
  spinPhase_ += speed / 0.315f * frameDt;
  orbitT_ += frameDt * 0.4f;

  // Camera (chase / hood / orbit), clamped inside the garage.
  std::array<float, 3> target{pose.x + fx * 2.5f, 0.9f, pose.y + fz * 2.5f};
  std::array<float, 3> desired;
  if (camMode_ == 0)
    desired = {pose.x - fx * 6.2f, 2.4f, pose.y - fz * 6.2f};
  else if (camMode_ == 1) {
    desired = {pose.x + fx * 0.9f, 1.05f, pose.y + fz * 0.9f};
    target = {pose.x + fx * 12.0f, 0.8f, pose.y + fz * 12.0f};
  } else
    desired = {pose.x + std::cos(orbitT_) * 8.0f, 2.6f,
               pose.y + std::sin(orbitT_) * 8.0f};
  desired[0] = sim::clampf(desired[0], -20.5f, 20.5f);
  desired[2] = sim::clampf(desired[2], -12.5f, 12.5f);
  desired[1] = sim::clampf(desired[1], 0.4f, 3.0f);
  float k = camMode_ == 1 ? 1.0f : 1.0f - std::exp(-frameDt * 6.0f);
  for (std::size_t i = 0; i < 3; ++i) eye_[i] += (desired[i] - eye_[i]) * k;

  float fov = (62.0f + std::min(speed * 0.25f, 12.0f)) * sim::kPi / 180.0f;
  Mat4 proj = perspective(fov, static_cast<float>(w) / static_cast<float>(h), 0.1f, 150.0f);
  Mat4 view = lookAt(eye_, target);
  Mat4 vp = mul(proj, view);
  Mat4 carM = carModel(pose);

  // Lights: 12 ceiling + 2 headlights + brake glow + signage = 16.
  GpuLight lights[16];
  int li = 0;
  for (float lxx : kLightX)
    for (float lzz : kLightY) {
      lights[li++] = {{lxx, 3.1f, lzz, 14.0f}, {1.8f, 1.72f, 1.55f, 0}};
    }
  for (float s : {-1.0f, 1.0f})
    lights[li++] = {{pose.x + fx * 5.5f + lx * 0.55f * s, 0.55f,
                     pose.y + fz * 5.5f + lz * 0.55f * s, 11.0f},
                    {2.2f, 2.05f, 1.7f, 0}};
  lights[li++] = {{pose.x - fx * 2.3f, 0.6f, pose.y - fz * 2.3f, 5.0f},
                  {brake ? 2.2f : 0.35f, 0.05f, 0.05f, 0}};
  lights[li++] = {{12.0f, 2.2f, -12.4f, 8.0f}, {0.5f, 0.9f, 1.1f, 0}};
  std::memcpy(lightsBuf_->contents(), lights, sizeof(lights));
  lightsBuf_->didModifyRange(NS::Range::Make(0, sizeof(lights)));
  uint32_t lightCount = 16;

  GpuUniforms u{};
  std::memcpy(u.viewProj, vp.data(), 64);
  u.camPos[0] = eye_[0]; u.camPos[1] = eye_[1]; u.camPos[2] = eye_[2];
  u.fog[0] = 0.014f; u.fog[1] = 0.04f; u.fog[2] = 0.045f; u.fog[3] = 0.06f;
  u.tint[0] = u.tint[1] = u.tint[2] = u.tint[3] = 1.0f;

  auto* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
  auto* ca = pass->colorAttachments()->object(0);
  ca->setTexture(drawable->texture());
  ca->setLoadAction(MTL::LoadActionClear);
  ca->setClearColor(MTL::ClearColor(0.04, 0.045, 0.06, 1.0));
  ca->setStoreAction(MTL::StoreActionStore);
  auto* da = pass->depthAttachment();
  da->setTexture(depthTex_);
  da->setLoadAction(MTL::LoadActionClear);
  da->setClearDepth(1.0);
  da->setStoreAction(MTL::StoreActionDontCare);

  auto* cmd = queue_->commandBuffer();
  auto* enc = cmd->renderCommandEncoder(pass);
  enc->setFragmentBuffer(lightsBuf_, 0, 0);
  enc->setFragmentBytes(&lightCount, sizeof(lightCount), 2);
  enc->setCullMode(MTL::CullModeNone);

  auto drawMesh = [&](const GpuMesh& m, const Mat4& model, float spec, float shin,
                      float emisBoost, float unlit, float alpha) {
    std::memcpy(u.model, model.data(), 64);
    u.mat[0] = spec; u.mat[1] = shin; u.mat[2] = emisBoost; u.mat[3] = unlit;
    u.tint[3] = alpha;
    enc->setVertexBytes(&u, sizeof(u), 1);
    enc->setFragmentBytes(&u, sizeof(u), 1);
    enc->setVertexBuffer(m.vb, 0, 0);
    enc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle, m.indexCount,
                               MTL::IndexTypeUInt32, m.ib, 0);
    u.tint[3] = 1.0f;
  };

  // Opaque pass.
  enc->setRenderPipelineState(opaquePipe_);
  enc->setDepthStencilState(depthLess_);
  drawMesh(garage_, identity(), 0.08f, 8.0f, 1.0f, 0.0f, 1.0f);
  drawMesh(car_, carM, 0.9f, 48.0f, 1.0f, 0.0f, 1.0f);
  drawMesh(glow_, carM, 0.5f, 32.0f, brake ? 2.5f : 1.0f, 0.0f, 1.0f);
  const float wx[4] = {-0.76f, 0.76f, -0.76f, 0.76f};
  const float wz[4] = {1.215f, 1.215f, -1.215f, -1.215f};
  for (int i = 0; i < 4; ++i) {
    float steer = i < 2 ? pose.steer : 0.0f;
    Mat4 wm = mul(carM, mul(translation(wx[i], 0.315f, wz[i]),
                            mul(rotY(steer), rotX(spinPhase_))));
    drawMesh(wheel_, wm, 0.2f, 16.0f, 1.0f, 0.0f, 1.0f);
  }

  // Blended pass: blob shadow, skid marks, HUD (depth test on, no depth write).
  enc->setRenderPipelineState(blendPipe_);
  enc->setDepthStencilState(depthAlways_);
  drawMesh(quad_, mul(carM, scaling(2.35f, 1.0f, 1.15f)), 0, 1, 1, 1, 0.35f);
  if (skidCount_ > 0) {
    std::memcpy(u.model, identity().data(), 64);
    u.mat[0] = 0; u.mat[1] = 1; u.mat[2] = 1; u.mat[3] = 1;
    enc->setVertexBytes(&u, sizeof(u), 1);
    enc->setFragmentBytes(&u, sizeof(u), 1);
    enc->setVertexBuffer(skidBuf_, 0, 0);
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger{0}, skidCount_);
  }

  // HUD in drawable pixels; ui scale keeps proportions on Retina / resize.
  float fw = static_cast<float>(w), fh = static_cast<float>(h);
  float ui = sim::clampf(fh / 720.0f, 0.5f, 2.5f);
  std::vector<Vertex> hv;
  hv.reserve(20000);
  hudText(hv, "TOKYO PARKING  B2F", 16 * ui, 14 * ui, 3 * ui, 0.5f, 0.9f, 1, 0.9f);
  hudText(hv, "RX-7 FD3S", 16 * ui, 40 * ui, 2 * ui, 0.6f, 0.6f, 0.65f, 0.8f);
  const char* snd = hud.muted ? "MUTE" : "SOUND";
  hudText(hv, snd, fw - 16 * ui - textWidth(snd, 2 * ui), 14 * ui, 2 * ui,
          hud.muted ? 1.0f : 0.5f, hud.muted ? 0.25f : 0.6f, 0.4f, 0.9f);

  char buf[32];
  std::snprintf(buf, sizeof(buf), "%d", static_cast<int>(hud.speedKmh));
  float spx = 9 * ui;
  float sw = textWidth(buf, spx);
  hudQuad(hv, fw - 24 * ui - sw - 8 * ui, fh - 100 * ui, sw + 16 * ui, 78 * ui,
          0, 0, 0, 0.35f);
  hudText(hv, buf, fw - 20 * ui - sw, fh - 92 * ui, spx, 1, 1, 1, 0.95f);
  hudText(hv, "KM/H", fw - 20 * ui - textWidth("KM/H", 2.5f * ui), fh - 30 * ui,
          2.5f * ui, 0.6f, 0.6f, 0.65f, 0.9f);
  std::snprintf(buf, sizeof(buf), "%s%d", hud.reverse ? "R" : "G", hud.gear);
  hudText(hv, buf, fw - 44 * ui - sw - textWidth(buf, 5 * ui), fh - 84 * ui, 5 * ui,
          1.0f, 0.75f, 0.1f, 0.95f);

  // RPM bar.
  float bx = 16 * ui, by = fh - 46 * ui, bw = 260 * ui, bh = 14 * ui;
  hudQuad(hv, bx - 4 * ui, by - 4 * ui, bw + 8 * ui, bh + 8 * ui, 0, 0, 0, 0.35f);
  for (int i = 0; i < 18; ++i) {
    float frac = static_cast<float>(i) / 18.0f;
    bool on = hud.rpm / 9000.0f > frac;
    bool red = i >= 14;
    float r = on ? (red ? 1.0f : 0.3f) : 0.15f;
    float g = on ? (red ? 0.2f : 0.85f) : 0.15f;
    float b = on ? (red ? 0.15f : 1.0f) : 0.15f;
    hudQuad(hv, bx + frac * bw, by, bw / 18.0f - 2 * ui, bh, r, g, b, 0.9f);
  }
  hudText(hv, "RPM", bx, by - 20 * ui, 2 * ui, 0.6f, 0.6f, 0.65f, 0.9f);
  std::snprintf(buf, sizeof(buf), "DRIFT %d", static_cast<int>(hud.driftDeg));
  hudText(hv, buf, bx, by - 44 * ui, 3 * ui, 1.0f, 0.75f, 0.1f, 0.95f);

  const char* help = "WASD/ARROWS DRIVE  SPACE HANDBRAKE  R RESET  C CAMERA  M MUTE  ESC QUIT";
  float hpx = 2 * ui;
  float hw = textWidth(help, hpx);
  if (hw > fw - 20 * ui) hpx *= (fw - 20 * ui) / hw; // fit narrow windows
  hudText(hv, help, (fw - textWidth(help, hpx)) * 0.5f, fh - 16 * ui, hpx,
          0.55f, 0.55f, 0.6f, 0.85f);

  uint32_t hudCount = static_cast<uint32_t>(std::min<std::size_t>(hv.size(), kHudVerts));
  std::memcpy(hudBuf_->contents(), hv.data(),
              static_cast<std::size_t>(hudCount) * sizeof(Vertex));
  hudBuf_->didModifyRange(NS::Range::Make(0, static_cast<NS::UInteger>(hudCount) * sizeof(Vertex)));
  Mat4 hudVp = orthoHud(fw, fh);
  std::memcpy(u.viewProj, hudVp.data(), 64);
  std::memcpy(u.model, identity().data(), 64);
  u.mat[3] = 1.0f;
  enc->setVertexBytes(&u, sizeof(u), 1);
  enc->setFragmentBytes(&u, sizeof(u), 1);
  enc->setVertexBuffer(hudBuf_, 0, 0);
  enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger{0}, hudCount);

  enc->endEncoding();
  cmd->presentDrawable(drawable);
  cmd->commit();
}

} // namespace gfx
