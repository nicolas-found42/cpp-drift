#include "renderer.hpp"

#include <algorithm>
#include <cstring>

#include "shaders.hpp"

namespace gfx {

namespace {

constexpr MTL::PixelFormat kColorFormat = MTL::PixelFormatBGRA8Unorm_sRGB;
constexpr MTL::PixelFormat kDepthFormat = MTL::PixelFormatDepth32Float;

NS::String* ns_str(const char* s) { return NS::String::string(s, NS::UTF8StringEncoding); }

std::string describe(NS::Error* err) {
    if (err == nullptr) return "unknown error";
    NS::String* d = err->localizedDescription();
    return d != nullptr ? std::string(d->utf8String()) : std::string("unknown error");
}

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

template <class T>
void release(T*& p) {
    if (p != nullptr) {
        p->release();
        p = nullptr;
    }
}

}  // namespace

bool Renderer::init(CA::MetalLayer* layer, const drift::Garage& garage,
                    const drift::VehicleParams& car, std::string& error) {
    if (layer == nullptr) {
        error = "SDL_Metal_GetLayer returned no CAMetalLayer";
        return false;
    }
    layer_ = layer;
    device_ = MTL::CreateSystemDefaultDevice();
    if (device_ == nullptr) {
        error = "no Metal device";
        return false;
    }
    queue_ = device_->newCommandQueue();

    layer_->setDevice(device_);
    layer_->setPixelFormat(kColorFormat);
    layer_->setFramebufferOnly(true);
    // CAMetalLayer defaults to three drawables and display synchronization.

    // ---- shaders: compiled at runtime from the embedded MSL string -------------------------
    NS::Error* err = nullptr;
    MTL::Library* lib = device_->newLibrary(ns_str(kShaderSource), nullptr, &err);
    if (lib == nullptr) {
        error = "MSL compile failed: " + describe(err);
        return false;
    }
    scene_opaque_ = make_pipeline(lib, "scene_vs", "scene_fs", false, error);
    scene_blend_ = make_pipeline(lib, "scene_vs", "scene_fs", true, error);
    hud_pipeline_ = make_pipeline(lib, "hud_vs", "hud_fs", true, error);
    lib->release();
    if (scene_opaque_ == nullptr || scene_blend_ == nullptr || hud_pipeline_ == nullptr) {
        return false;
    }

    // ---- depth states: reverse-Z (clear 0, GREATER passes) ---------------------------------
    MTL::DepthStencilDescriptor* dsd = MTL::DepthStencilDescriptor::alloc()->init();
    dsd->setDepthCompareFunction(MTL::CompareFunctionGreater);
    dsd->setDepthWriteEnabled(true);
    depth_write_ = device_->newDepthStencilState(dsd);
    dsd->setDepthWriteEnabled(false);
    depth_test_only_ = device_->newDepthStencilState(dsd);
    dsd->setDepthCompareFunction(MTL::CompareFunctionAlways);
    depth_off_ = device_->newDepthStencilState(dsd);
    dsd->release();

    // ---- procedural geometry ---------------------------------------------------------------
    garage_buf_ = upload_static(build_garage(garage), garage_count_);
    body_buf_ = upload_static(build_car_body(car), body_count_);
    const float r = static_cast<float>(car.wheel_radius);
    wheel_left_buf_ = upload_static(build_wheel(r, 0.235f, false), wheel_left_count_);
    wheel_right_buf_ = upload_static(build_wheel(r, 0.235f, true), wheel_right_count_);
    shadow_buf_ = upload_static(build_shadow_quad(2.45f, 1.20f), shadow_count_);
    return garage_buf_ != nullptr && body_buf_ != nullptr;
}

void Renderer::shutdown() {
    for (MTL::CommandBuffer*& cb : in_flight_) {
        if (cb != nullptr) {
            cb->waitUntilCompleted();
            release(cb);
        }
    }
    for (MTL::Buffer*& b : dynamic_) release(b);
    release(garage_buf_);
    release(body_buf_);
    release(wheel_left_buf_);
    release(wheel_right_buf_);
    release(shadow_buf_);
    release(depth_);
    release(depth_write_);
    release(depth_test_only_);
    release(depth_off_);
    release(scene_opaque_);
    release(scene_blend_);
    release(hud_pipeline_);
    release(queue_);
    release(device_);
    layer_ = nullptr;  // owned by SDL's metal view
}

MTL::Buffer* Renderer::upload_static(const std::vector<Vertex>& v, NS::UInteger& count) {
    count = static_cast<NS::UInteger>(v.size());
    if (v.empty()) return nullptr;
    return device_->newBuffer(v.data(), static_cast<NS::UInteger>(v.size() * sizeof(Vertex)),
                              MTL::ResourceStorageModeShared);
}

MTL::RenderPipelineState* Renderer::make_pipeline(MTL::Library* lib, const char* vs,
                                                  const char* fs, bool blend, std::string& error) {
    MTL::Function* vfn = lib->newFunction(ns_str(vs));
    MTL::Function* ffn = lib->newFunction(ns_str(fs));
    if (vfn == nullptr || ffn == nullptr) {
        error = std::string("missing shader function ") + vs + "/" + fs;
        release(vfn);
        release(ffn);
        return nullptr;
    }
    MTL::RenderPipelineDescriptor* d = MTL::RenderPipelineDescriptor::alloc()->init();
    d->setVertexFunction(vfn);
    d->setFragmentFunction(ffn);
    MTL::RenderPipelineColorAttachmentDescriptor* ca = d->colorAttachments()->object(0);
    ca->setPixelFormat(kColorFormat);
    if (blend) {
        ca->setBlendingEnabled(true);
        ca->setRgbBlendOperation(MTL::BlendOperationAdd);
        ca->setAlphaBlendOperation(MTL::BlendOperationAdd);
        ca->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
        ca->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        ca->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
        ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
    }
    d->setDepthAttachmentPixelFormat(kDepthFormat);
    NS::Error* err = nullptr;
    MTL::RenderPipelineState* pso = device_->newRenderPipelineState(d, &err);
    if (pso == nullptr) error = std::string("pipeline ") + vs + ": " + describe(err);
    d->release();
    vfn->release();
    ffn->release();
    return pso;
}

void Renderer::set_drawable_size(std::uint32_t w, std::uint32_t h) {
    if (w == 0 || h == 0) return;  // minimised: keep the old buffers
    if (w == width_ && h == height_ && depth_ != nullptr) return;
    width_ = w;
    height_ = h;
    layer_->setDrawableSize(CGSize{static_cast<CGFloat>(w), static_cast<CGFloat>(h)});
    // The old depth texture may still be referenced by in-flight frames; Metal retains it for
    // them, so releasing our reference here is safe.
    release(depth_);
    MTL::TextureDescriptor* td =
        MTL::TextureDescriptor::texture2DDescriptor(kDepthFormat, w, h, false);
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(MTL::StorageModePrivate);
    depth_ = device_->newTexture(td);
}

void Renderer::ensure_dynamic_capacity(int slot, std::size_t bytes) {
    const auto s = static_cast<std::size_t>(slot);
    if (dynamic_[s] != nullptr && dynamic_capacity_[s] >= bytes) return;
    release(dynamic_[s]);
    const std::size_t cap = align_up(std::max<std::size_t>(bytes + bytes / 2, 1u << 20), 4096);
    dynamic_[s] = device_->newBuffer(static_cast<NS::UInteger>(cap), MTL::ResourceStorageModeShared);
    dynamic_capacity_[s] = cap;
}

void Renderer::draw_mesh(MTL::RenderCommandEncoder* enc, MTL::Buffer* buf, NS::UInteger offset,
                         NS::UInteger count, const M4& model, float alpha) {
    if (buf == nullptr || count == 0) return;
    ObjectUniforms ou{};
    std::memcpy(ou.model, model.m, sizeof ou.model);
    ou.tint[0] = ou.tint[1] = ou.tint[2] = 1.0f;
    ou.tint[3] = alpha;
    enc->setVertexBuffer(buf, offset, 0);
    enc->setVertexBytes(&ou, sizeof ou, 2);
    enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), count);
}

bool Renderer::render(const RenderFrame& f) {
    if (width_ == 0 || height_ == 0 || depth_ == nullptr) return false;

    // Frame pacing: at most kFramesInFlight frames queued; the slot's dynamic buffer is only
    // rewritten once the GPU has finished the frame that last used it.
    const auto s = static_cast<std::size_t>(slot_);
    if (in_flight_[s] != nullptr) {
        in_flight_[s]->waitUntilCompleted();
        release(in_flight_[s]);
    }

    CA::MetalDrawable* drawable = layer_->nextDrawable();  // autoreleased (per-frame pool)
    if (drawable == nullptr) return false;

    // ---- upload per-frame geometry: skids | smoke | HUD -----------------------------------
    const std::size_t skid_bytes = f.skids ? f.skids->size() * sizeof(Vertex) : 0;
    const std::size_t smoke_bytes = f.smoke ? f.smoke->size() * sizeof(Vertex) : 0;
    const std::size_t hud_bytes = f.hud ? f.hud->verts.size() * sizeof(HudVertex) : 0;
    const std::size_t off_smoke = align_up(skid_bytes, 256);
    const std::size_t off_hud = off_smoke + align_up(smoke_bytes, 256);
    ensure_dynamic_capacity(slot_, off_hud + hud_bytes + 256);
    auto* base = static_cast<unsigned char*>(dynamic_[s]->contents());
    if (skid_bytes) std::memcpy(base, f.skids->data(), skid_bytes);
    if (smoke_bytes) std::memcpy(base + off_smoke, f.smoke->data(), smoke_bytes);
    if (hud_bytes) std::memcpy(base + off_hud, f.hud->verts.data(), hud_bytes);

    MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* color = rpd->colorAttachments()->object(0);
    color->setTexture(drawable->texture());
    color->setLoadAction(MTL::LoadActionClear);
    color->setStoreAction(MTL::StoreActionStore);
    color->setClearColor(MTL::ClearColor::Make(f.clear_rgb[0], f.clear_rgb[1], f.clear_rgb[2], 1.0));
    MTL::RenderPassDepthAttachmentDescriptor* depth = rpd->depthAttachment();
    depth->setTexture(depth_);
    depth->setLoadAction(MTL::LoadActionClear);
    depth->setStoreAction(MTL::StoreActionDontCare);
    depth->setClearDepth(0.0);  // reverse-Z: 0 is the far plane

    MTL::CommandBuffer* cmd = queue_->commandBuffer();
    MTL::RenderCommandEncoder* enc = cmd->renderCommandEncoder(rpd);
    enc->setViewport(MTL::Viewport{0.0, 0.0, static_cast<double>(width_),
                                   static_cast<double>(height_), 0.0, 1.0});
    // Meshes are lit double-sided in the shader, so no culling: robust to winding order.
    enc->setCullMode(MTL::CullModeNone);
    enc->setVertexBytes(&f.frame, sizeof f.frame, 1);
    enc->setFragmentBytes(&f.frame, sizeof f.frame, 1);

    // ---- opaque --------------------------------------------------------------------------
    enc->setRenderPipelineState(scene_opaque_);
    enc->setDepthStencilState(depth_write_);
    draw_mesh(enc, garage_buf_, 0, garage_count_, M4{});
    draw_mesh(enc, body_buf_, 0, body_count_, f.car_body);
    for (std::size_t w = 0; w < 4; ++w) {
        const bool left = (w % 2) == 0;  // FL, RL sit on the car's left (render -Z)
        draw_mesh(enc, left ? wheel_left_buf_ : wheel_right_buf_, 0,
                  left ? wheel_left_count_ : wheel_right_count_, f.wheels[w]);
    }

    // ---- translucent decals: depth-tested, not written ---------------------------------------
    enc->setRenderPipelineState(scene_blend_);
    enc->setDepthStencilState(depth_test_only_);
    if (skid_bytes) {
        draw_mesh(enc, dynamic_[s], 0, static_cast<NS::UInteger>(f.skids->size()), M4{});
    }
    draw_mesh(enc, shadow_buf_, 0, shadow_count_, f.car_ground);
    if (smoke_bytes) {
        draw_mesh(enc, dynamic_[s], static_cast<NS::UInteger>(off_smoke),
                  static_cast<NS::UInteger>(f.smoke->size()), M4{});
    }

    // ---- HUD -------------------------------------------------------------------------------
    if (hud_bytes) {
        HudUniforms hu{{static_cast<float>(width_), static_cast<float>(height_)}, {0.0f, 0.0f}};
        enc->setRenderPipelineState(hud_pipeline_);
        enc->setDepthStencilState(depth_off_);
        enc->setVertexBuffer(dynamic_[s], static_cast<NS::UInteger>(off_hud), 0);
        enc->setVertexBytes(&hu, sizeof hu, 1);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                            static_cast<NS::UInteger>(f.hud->verts.size()));
    }

    enc->endEncoding();
    cmd->presentDrawable(drawable);
    cmd->commit();
    in_flight_[s] = cmd->retain();
    slot_ = (slot_ + 1) % kFramesInFlight;
    return true;
}

}  // namespace gfx
