#include "renderer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ppm.hpp"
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

bool Renderer::init(SDL_Window* window, const drift::Garage& garage,
                    const drift::VehicleParams& car, std::string& error, bool window_readback) {
    view_ = SDL_Metal_CreateView(window);
    if (view_ == nullptr) {
        error = SDL_GetError();
        return false;
    }
    layer_ = static_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(view_));
    if (layer_ == nullptr) {
        error = "SDL_Metal_GetLayer returned no CAMetalLayer";
        shutdown();
        return false;
    }
    if (!init_device_and_resources(garage, car, error)) {
        shutdown();
        return false;
    }
    layer_->setDevice(device_);
    layer_->setPixelFormat(kColorFormat);
    layer_->setFramebufferOnly(!window_readback);
    // CAMetalLayer defaults to three drawables and display synchronization.
    return true;
}

bool Renderer::init_offscreen(const drift::Garage& garage, const drift::VehicleParams& car,
                              std::string& error) {
    layer_ = nullptr;
    if (!init_device_and_resources(garage, car, error)) {
        shutdown();
        return false;
    }
    return true;
}

bool Renderer::init_device_and_resources(const drift::Garage& garage,
                                         const drift::VehicleParams& car, std::string& error) {
    device_ = MTL::CreateSystemDefaultDevice();
    if (device_ == nullptr) {
        error = "no Metal device";
        return false;
    }
    queue_ = device_->newCommandQueue();
    if (queue_ == nullptr) {
        error = "failed to create Metal command queue";
        return false;
    }
    sample_count_ = device_->supportsTextureSampleCount(4) ? NS::UInteger(4) : NS::UInteger(1);
    memoryless_ = device_->supportsFamily(MTL::GPUFamilyApple2);

    // ---- shaders: compiled at runtime from the embedded MSL string -------------------------
    NS::Error* err = nullptr;
    constexpr const char* metal_dialect =
        "#define RX7_CONSTANT constant\n"
        "#define RX7_LOCAL const\n"
        "#define RX7_REF(type, name) thread type& name\n"
        "#define RX7_FRAME(name) constant FrameUniforms& name\n"
        "#define RX7_LESS_EQUAL(a, b) ((a) <= (b))\n";
    const std::string shader_source = car_shape_shader_constants(false) + kMetalSceneVertex +
        metal_dialect + kSceneLighting + kMetalFragmentsAndHud;
    MTL::Library* lib = device_->newLibrary(ns_str(shader_source.c_str()), nullptr, &err);
    if (lib == nullptr) {
        error = "MSL compile failed: " + describe(err);
        return false;
    }
    if (err != nullptr) {
        std::fprintf(stderr, "MSL compile warning: %s\n", describe(err).c_str());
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
    if (depth_write_ == nullptr || depth_test_only_ == nullptr || depth_off_ == nullptr) {
        error = "failed to create Metal depth-stencil states";
        return false;
    }

    // ---- geometry ----------------------------------------------------------------------------
    garage_buf_ = upload_static(build_garage(garage), garage_count_);
    body_buf_ = upload_static(build_car_body(car), body_count_);
    glass_buf_ = upload_static(build_car_glass(car), glass_count_);
    pod_buf_[0] = upload_static(build_headlight_pod(false), pod_count_[0]);
    pod_buf_[1] = upload_static(build_headlight_pod(true), pod_count_[1]);
    const float r = static_cast<float>(car.wheel_radius);
    // Cosmetic staggered 17" Type RS / Spirit R widths: 235 mm front, 255 mm rear.
    wheel_buf_[0] = upload_static(build_wheel(r, 0.235f, false), wheel_count_[0]);
    wheel_buf_[1] = upload_static(build_wheel(r, 0.235f, true), wheel_count_[1]);
    wheel_buf_[2] = upload_static(build_wheel(r, 0.255f, false), wheel_count_[2]);
    wheel_buf_[3] = upload_static(build_wheel(r, 0.255f, true), wheel_count_[3]);
    caliper_buf_[0] = upload_static(build_brake_caliper(false, true), caliper_count_[0]);
    caliper_buf_[1] = upload_static(build_brake_caliper(true, true), caliper_count_[1]);
    caliper_buf_[2] = upload_static(build_brake_caliper(false, false), caliper_count_[2]);
    caliper_buf_[3] = upload_static(build_brake_caliper(true, false), caliper_count_[3]);
    shadow_buf_ = upload_static(build_shadow_quad(2.50f, 1.30f), shadow_count_);
    const bool meshes_ok =
        garage_buf_ != nullptr && body_buf_ != nullptr && glass_buf_ != nullptr &&
        pod_buf_[0] != nullptr && pod_buf_[1] != nullptr && wheel_buf_[0] != nullptr &&
        wheel_buf_[1] != nullptr && wheel_buf_[2] != nullptr && wheel_buf_[3] != nullptr &&
        caliper_buf_[0] != nullptr && caliper_buf_[1] != nullptr && caliper_buf_[2] != nullptr &&
        caliper_buf_[3] != nullptr && shadow_buf_ != nullptr;
    if (!meshes_ok) {
        error = "failed to upload mesh buffers to Metal";
        return false;
    }
    return true;
}

Renderer::~Renderer() {
    FrameScope scope;
    shutdown();
}

void Renderer::shutdown() {
    for (MTL::CommandBuffer*& cb : in_flight_) {
        if (cb != nullptr) {
            cb->waitUntilCompleted();
            release(cb);
        }
    }
    for (MTL::Buffer*& b : dynamic_) release(b);
    dynamic_capacity_.fill(0);
    release(garage_buf_);
    release(body_buf_);
    release(glass_buf_);
    for (MTL::Buffer*& b : pod_buf_) release(b);
    for (MTL::Buffer*& b : wheel_buf_) release(b);
    for (MTL::Buffer*& b : caliper_buf_) release(b);
    release(shadow_buf_);
    release(msaa_color_);
    release(depth_);
    release(offscreen_color_);
    release(depth_write_);
    release(depth_test_only_);
    release(depth_off_);
    release(scene_opaque_);
    release(scene_blend_);
    release(hud_pipeline_);
    release(queue_);
    release(device_);
    layer_ = nullptr;  // owned by SDL's metal view
    if (view_ != nullptr) {
        SDL_Metal_DestroyView(view_);
        view_ = nullptr;
    }
    width_ = 0;
    height_ = 0;
}

bool Renderer::set_garage(const drift::Garage& garage) {
    if (device_ == nullptr) return false;
    NS::UInteger count = 0;
    MTL::Buffer* buf = upload_static(build_garage(garage), count);
    if (buf == nullptr) return false;
    release(garage_buf_);  // queued command buffers hold their own reference
    garage_buf_ = buf;
    garage_count_ = count;
    return true;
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
    d->setRasterSampleCount(sample_count_);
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

void Renderer::allocate_targets(std::uint32_t w, std::uint32_t h) {
    width_ = 0;
    height_ = 0;
    // Older textures stay retained by any in-flight command buffers until GPU completion.
    release(depth_);
    release(msaa_color_);
    release(offscreen_color_);

    const MTL::StorageMode transient_mode =
        memoryless_ ? MTL::StorageModeMemoryless : MTL::StorageModePrivate;
    MTL::TextureDescriptor* td = MTL::TextureDescriptor::alloc()->init();
    td->setTextureType(sample_count_ > 1 ? MTL::TextureType2DMultisample : MTL::TextureType2D);
    td->setWidth(w);
    td->setHeight(h);
    td->setSampleCount(sample_count_);
    td->setUsage(MTL::TextureUsageRenderTarget);
    td->setStorageMode(transient_mode);
    td->setPixelFormat(kDepthFormat);
    depth_ = device_->newTexture(td);

    if (sample_count_ > 1) {
        td->setPixelFormat(kColorFormat);
        msaa_color_ = device_->newTexture(td);
    }
    td->release();

    if (layer_ == nullptr) {
        MTL::TextureDescriptor* od =
            MTL::TextureDescriptor::texture2DDescriptor(kColorFormat, w, h, false);
        od->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        od->setStorageMode(MTL::StorageModePrivate);
        offscreen_color_ = device_->newTexture(od);
    }

    const bool ok = depth_ != nullptr && (sample_count_ <= 1 || msaa_color_ != nullptr) &&
                    (layer_ != nullptr || offscreen_color_ != nullptr);
    if (ok) {
        width_ = w;
        height_ = h;
    } else {
        release(depth_);
        release(msaa_color_);
        release(offscreen_color_);
    }
}

void Renderer::set_drawable_size(std::uint32_t w, std::uint32_t h) {
    if (w == 0 || h == 0) return;  // minimised: keep the old buffers
    if (w == width_ && h == height_ && depth_ != nullptr &&
        (sample_count_ <= 1 || msaa_color_ != nullptr) &&
        (layer_ != nullptr || offscreen_color_ != nullptr)) {
        return;
    }
    if (layer_ != nullptr) {
        layer_->setDrawableSize(CGSize{static_cast<CGFloat>(w), static_cast<CGFloat>(h)});
    }
    allocate_targets(w, h);
}

bool Renderer::ensure_dynamic_capacity(int slot, std::size_t bytes) {
    const auto s = static_cast<std::size_t>(slot);
    if (dynamic_[s] != nullptr && dynamic_capacity_[s] >= bytes) return true;
    release(dynamic_[s]);
    dynamic_capacity_[s] = 0;
    const std::size_t cap = align_up(std::max<std::size_t>(bytes + bytes / 2, 1u << 20), 4096);
    dynamic_[s] = device_->newBuffer(static_cast<NS::UInteger>(cap), MTL::ResourceStorageModeShared);
    if (dynamic_[s] == nullptr) return false;
    dynamic_capacity_[s] = cap;
    return true;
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

bool Renderer::encode_frame(MTL::CommandBuffer* cmd, MTL::Texture* resolve_target,
                            const RenderFrame& f, int slot) {
    if (cmd == nullptr || resolve_target == nullptr || depth_ == nullptr ||
        (sample_count_ > 1 && msaa_color_ == nullptr)) {
        return false;
    }
    const auto s = static_cast<std::size_t>(slot);

    // ---- upload per-frame geometry: skids | smoke | HUD -----------------------------------
    const std::size_t skid_bytes = f.skids ? f.skids->size() * sizeof(Vertex) : 0;
    const std::size_t smoke_bytes = f.smoke ? f.smoke->size() * sizeof(Vertex) : 0;
    const std::size_t hud_bytes = f.hud ? f.hud->verts.size() * sizeof(HudVertex) : 0;
    const std::size_t off_smoke = align_up(skid_bytes, 256);
    const std::size_t off_hud = off_smoke + align_up(smoke_bytes, 256);
    if (!ensure_dynamic_capacity(slot, off_hud + hud_bytes + 256)) return false;
    auto* base = static_cast<unsigned char*>(dynamic_[s]->contents());
    if (base == nullptr) return false;
    if (skid_bytes) std::memcpy(base, f.skids->data(), skid_bytes);
    if (smoke_bytes) std::memcpy(base + off_smoke, f.smoke->data(), smoke_bytes);
    if (hud_bytes) std::memcpy(base + off_hud, f.hud->verts.data(), hud_bytes);

    MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::renderPassDescriptor();
    if (rpd == nullptr) return false;
    MTL::RenderPassColorAttachmentDescriptor* color = rpd->colorAttachments()->object(0);
    if (sample_count_ > 1 && msaa_color_ != nullptr) {
        color->setTexture(msaa_color_);
        color->setResolveTexture(resolve_target);
        color->setStoreAction(MTL::StoreActionMultisampleResolve);
    } else {
        color->setTexture(resolve_target);
        color->setStoreAction(MTL::StoreActionStore);
    }
    color->setLoadAction(MTL::LoadActionClear);
    color->setClearColor(MTL::ClearColor::Make(f.clear_rgb[0], f.clear_rgb[1], f.clear_rgb[2], 1.0));
    MTL::RenderPassDepthAttachmentDescriptor* depth = rpd->depthAttachment();
    depth->setTexture(depth_);
    depth->setLoadAction(MTL::LoadActionClear);
    depth->setStoreAction(MTL::StoreActionDontCare);
    depth->setClearDepth(0.0);  // reverse-Z: 0 is the far plane

    MTL::RenderCommandEncoder* enc = cmd->renderCommandEncoder(rpd);
    if (enc == nullptr) return false;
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
    for (std::size_t p = 0; p < 2; ++p) {
        draw_mesh(enc, pod_buf_[p], 0, pod_count_[p], f.headlight_pods[p]);
    }
    for (std::size_t w = 0; w < 4; ++w) {
        draw_mesh(enc, wheel_buf_[w], 0, wheel_count_[w], f.wheels[w]);
        draw_mesh(enc, caliper_buf_[w], 0, caliper_count_[w], f.calipers[w]);
    }

    // ---- translucent decals & tinted glass: depth-tested, not written ------------------------
    enc->setRenderPipelineState(scene_blend_);
    enc->setDepthStencilState(depth_test_only_);
    if (skid_bytes) {
        draw_mesh(enc, dynamic_[s], 0, static_cast<NS::UInteger>(f.skids->size()), M4{});
    }
    draw_mesh(enc, shadow_buf_, 0, shadow_count_, f.car_ground);
    draw_mesh(enc, glass_buf_, 0, glass_count_, f.car_body);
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
    return true;
}

bool Renderer::render(const RenderFrame& f) {
    return render_window(f, nullptr, nullptr);
}

bool Renderer::render_window_to_ppm(const RenderFrame& f, const std::string& path, std::string& error) {
    if (layer_ == nullptr || layer_->framebufferOnly()) {
        error = "window readback was not enabled";
        return false;
    }
    error = "no drawable available for window capture";
    return render_window(f, &path, &error);
}

bool Renderer::render_window(const RenderFrame& f, const std::string* path, std::string* error) {
    if (layer_ == nullptr || width_ == 0 || height_ == 0 || depth_ == nullptr) return false;

    // Frame pacing: at most kFramesInFlight frames queued; the slot's dynamic buffer is only
    // rewritten once the GPU has finished the frame that last used it.
    const auto s = static_cast<std::size_t>(slot_);
    if (in_flight_[s] != nullptr) {
        in_flight_[s]->waitUntilCompleted();
        if (in_flight_[s]->status() == MTL::CommandBufferStatusError) {
            ++gpu_errors_;
            if (gpu_errors_ <= 3 || gpu_errors_ % 600 == 0) {
                std::fprintf(stderr, "renderer: GPU error on a frame (%llu so far): %s\n",
                             static_cast<unsigned long long>(gpu_errors_),
                             describe(in_flight_[s]->error()).c_str());
            }
        }
        release(in_flight_[s]);
    }

    CA::MetalDrawable* drawable = layer_->nextDrawable();  // autoreleased (per-frame pool)
    if (drawable == nullptr) return false;

    MTL::CommandBuffer* cmd = queue_->commandBuffer();
    if (cmd == nullptr) return false;
    if (!encode_frame(cmd, drawable->texture(), f, slot_)) return false;
    if (path != nullptr) return commit_capture(cmd, drawable->texture(), drawable, *path, *error);
    cmd->presentDrawable(drawable);
    cmd->commit();
    in_flight_[s] = cmd->retain();
    slot_ = (slot_ + 1) % kFramesInFlight;
    return true;
}

bool Renderer::render_to_ppm(const RenderFrame& f, std::uint32_t w, std::uint32_t h,
                             const std::string& path, std::string& error) {
    if (device_ == nullptr || queue_ == nullptr) {
        error = "renderer not initialized";
        return false;
    }
    if (layer_ != nullptr) {
        error = "renderer initialized for windowed presentation, not offscreen capture";
        return false;
    }
    if (w == 0 || h == 0) {
        error = "invalid capture dimensions";
        return false;
    }
    set_drawable_size(w, h);
    if (offscreen_color_ == nullptr || depth_ == nullptr) {
        error = "failed to allocate offscreen render targets";
        return false;
    }

    MTL::CommandBuffer* cmd = queue_->commandBuffer();
    if (cmd == nullptr || !encode_frame(cmd, offscreen_color_, f, 0)) {
        error = "failed to encode offscreen Metal render pass";
        return false;
    }
    return commit_capture(cmd, offscreen_color_, nullptr, path, error);
}

bool Renderer::commit_capture(MTL::CommandBuffer* cmd, MTL::Texture* source, CA::MetalDrawable* drawable,
                              const std::string& path, std::string& error) {
    const auto w = static_cast<std::uint32_t>(source->width());
    const auto h = static_cast<std::uint32_t>(source->height());
    const std::size_t row_bytes = align_up(static_cast<std::size_t>(w) * 4u, 256u);
    MTL::Buffer* readback = device_->newBuffer(
        static_cast<NS::UInteger>(row_bytes * static_cast<std::size_t>(h)), MTL::ResourceStorageModeShared);
    if (readback == nullptr) {
        error = "failed to allocate readback buffer";
        return false;
    }
    MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder();
    if (blit == nullptr) {
        readback->release();
        error = "failed to create Metal blit encoder";
        return false;
    }
    blit->copyFromTexture(source, 0, 0, MTL::Origin{0, 0, 0}, MTL::Size{w, h, 1},
                          readback, 0, static_cast<NS::UInteger>(row_bytes),
                          static_cast<NS::UInteger>(row_bytes * static_cast<std::size_t>(h)));
    blit->endEncoding();
    if (drawable != nullptr) cmd->presentDrawable(drawable);
    cmd->commit();
    cmd->waitUntilCompleted();
    if (cmd->status() == MTL::CommandBufferStatusError) {
        error = "Metal capture GPU error: " + describe(cmd->error());
        readback->release();
        return false;
    }

    const auto* pixels = static_cast<const std::uint8_t*>(readback->contents());
    const bool saved = write_bgra_ppm(path, w, h, pixels, row_bytes, false, error);
    readback->release();
    return saved;
}

}  // namespace gfx
