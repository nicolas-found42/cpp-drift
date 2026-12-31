#include "renderer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "effects.hpp"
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

    // HUD SDF + material atlas (RGBA8, linear data).
    {
        std::vector<std::uint8_t> rgba;
        if (!hud_atlas::decode_atlas(rgba) ||
            rgba.size() != static_cast<std::size_t>(hud_atlas::kAtlasWidth) *
                               static_cast<std::size_t>(hud_atlas::kAtlasHeight) * 4u) {
            error = "failed to decode HUD atlas";
            return false;
        }
        MTL::TextureDescriptor* td = MTL::TextureDescriptor::texture2DDescriptor(
            MTL::PixelFormatRGBA8Unorm, static_cast<NS::UInteger>(hud_atlas::kAtlasWidth),
            static_cast<NS::UInteger>(hud_atlas::kAtlasHeight), false);
        td->setUsage(MTL::TextureUsageShaderRead);
        td->setStorageMode(MTL::StorageModeShared);
        hud_atlas_ = device_->newTexture(td);
        if (hud_atlas_ == nullptr) {
            error = "failed to allocate HUD atlas texture";
            return false;
        }
        hud_atlas_->replaceRegion(
            MTL::Region::Make2D(0, 0, static_cast<NS::UInteger>(hud_atlas::kAtlasWidth),
                                static_cast<NS::UInteger>(hud_atlas::kAtlasHeight)),
            0, rgba.data(), static_cast<NS::UInteger>(hud_atlas::kAtlasWidth) * 4u);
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

    rpd_ = MTL::RenderPassDescriptor::alloc()->init();
    if (rpd_ == nullptr) {
        error = "failed to allocate Metal render pass descriptor";
        return false;
    }
    rpd_->colorAttachments()->object(0)->setLoadAction(MTL::LoadActionClear);
    rpd_->depthAttachment()->setLoadAction(MTL::LoadActionClear);
    rpd_->depthAttachment()->setStoreAction(MTL::StoreActionDontCare);
    rpd_->depthAttachment()->setClearDepth(0.0);  // reverse-Z: 0 is the far plane

    // ---- geometry ----------------------------------------------------------------------------
    {
        const TowerMesh tm = build_garage_layout(garage);
        garage_buf_ = upload_static(tm.verts, garage_count_);
        garage_layout_ = tm.layout;
        uploaded_tower_ = garage.parking_tower();
    }
    body_buf_ = upload_indexed(build_car_body_indexed(car), body_idx_, body_count_);
    glass_buf_ = upload_indexed(build_car_glass_indexed(car), glass_idx_, glass_count_);
    pod_buf_[0] = upload_indexed(build_headlight_pod_indexed(false), pod_idx_[0], pod_count_[0]);
    pod_buf_[1] = upload_indexed(build_headlight_pod_indexed(true), pod_idx_[1], pod_count_[1]);
    const float r = kVisualWheelRadius;
    // Staggered 17" widths calibrated to the 1995 FD3S fender clearances.
    wheel_buf_[0] = upload_static(build_wheel(r, kFrontTireWidth, false), wheel_count_[0]);
    wheel_buf_[1] = upload_static(build_wheel(r, kFrontTireWidth, true), wheel_count_[1]);
    wheel_buf_[2] = upload_static(build_wheel(r, kRearTireWidth, false), wheel_count_[2]);
    wheel_buf_[3] = upload_static(build_wheel(r, kRearTireWidth, true), wheel_count_[3]);
    caliper_buf_[0] = upload_static(build_brake_caliper(false, true), caliper_count_[0]);
    caliper_buf_[1] = upload_static(build_brake_caliper(true, true), caliper_count_[1]);
    caliper_buf_[2] = upload_static(build_brake_caliper(false, false), caliper_count_[2]);
    caliper_buf_[3] = upload_static(build_brake_caliper(true, false), caliper_count_[3]);
    shadow_buf_ = upload_static(build_shadow_quad(2.50f, 1.30f), shadow_count_);
    const bool meshes_ok =
        garage_buf_ != nullptr && body_buf_ != nullptr && body_idx_ != nullptr &&
        glass_buf_ != nullptr && glass_idx_ != nullptr && pod_buf_[0] != nullptr &&
        pod_idx_[0] != nullptr && pod_buf_[1] != nullptr && pod_idx_[1] != nullptr &&
        wheel_buf_[0] != nullptr && wheel_buf_[1] != nullptr && wheel_buf_[2] != nullptr &&
        wheel_buf_[3] != nullptr && caliper_buf_[0] != nullptr && caliper_buf_[1] != nullptr &&
        caliper_buf_[2] != nullptr && caliper_buf_[3] != nullptr && shadow_buf_ != nullptr;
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

void Renderer::drain_in_flight() {
    for (std::size_t i = 0; i < kFramesInFlight; ++i) {
        if (in_flight_[i] != nullptr) {
            in_flight_[i]->waitUntilCompleted();
            if (in_flight_[i]->status() == MTL::CommandBufferStatusError) {
                ++gpu_errors_;
                if (gpu_errors_ <= 3 || gpu_errors_ % 600 == 0) {
                    std::fprintf(stderr, "renderer: GPU error on a frame (%llu so far): %s\n",
                                 static_cast<unsigned long long>(gpu_errors_),
                                 describe(in_flight_[i]->error()).c_str());
                }
            }
            release(in_flight_[i]);
        }
        release(in_flight_drawable_[i]);
    }
}

void Renderer::shutdown() {
    drain_in_flight();
    for (MTL::Buffer*& b : dynamic_) release(b);
    dynamic_capacity_.fill(0);
    for (MTL::Buffer*& b : skid_buf_) release(b);
    skid_capacity_.fill(0);
    skid_epoch_.fill(0);
    skid_writes_.fill(0);
    for (MTL::Buffer*& b : hud_static_) release(b);
    hud_static_capacity_.fill(0);
    hud_static_rev_.fill(0);
    release(garage_buf_);
    uploaded_tower_ = nullptr;
    garage_layout_ = {};
    release(body_buf_);
    release(body_idx_);
    release(glass_buf_);
    release(glass_idx_);
    for (MTL::Buffer*& b : pod_buf_) release(b);
    for (MTL::Buffer*& b : pod_idx_) release(b);
    for (MTL::Buffer*& b : wheel_buf_) release(b);
    for (MTL::Buffer*& b : caliper_buf_) release(b);
    release(shadow_buf_);
    release(rpd_);
    release(msaa_color_);
    release(depth_);
    release(offscreen_color_);
    release(depth_write_);
    release(depth_test_only_);
    release(depth_off_);
    release(scene_opaque_);
    release(scene_blend_);
    release(hud_pipeline_);
    release(hud_atlas_);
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
    const drift::ParkingTower* tw = garage.parking_tower();
    if (tw != nullptr && tw == uploaded_tower_ && garage_buf_ != nullptr) {
        return true;
    }
    NS::UInteger count = 0;
    const TowerMesh tm = build_garage_layout(garage);
    MTL::Buffer* buf = upload_static(tm.verts, count);
    if (buf == nullptr) return false;
    drain_in_flight();  // unretained command buffers may reference the previous garage buffer
    release(garage_buf_);
    garage_buf_ = buf;
    garage_count_ = count;
    garage_layout_ = tm.layout;
    uploaded_tower_ = tw;
    return true;
}

MTL::Buffer* Renderer::upload_static(const std::vector<Vertex>& v, NS::UInteger& count) {
    count = static_cast<NS::UInteger>(v.size());
    if (v.empty()) return nullptr;
    return device_->newBuffer(v.data(), static_cast<NS::UInteger>(v.size() * sizeof(Vertex)),
                              MTL::ResourceStorageModeShared);
}

MTL::Buffer* Renderer::upload_indexed(const IndexedMesh& mesh, MTL::Buffer*& idx_buf,
                                      NS::UInteger& idx_count) {
    idx_count = static_cast<NS::UInteger>(mesh.indices.size());
    idx_buf = nullptr;
    if (mesh.vertices.empty() || mesh.indices.empty()) return nullptr;
    MTL::Buffer* vb = device_->newBuffer(
        mesh.vertices.data(), static_cast<NS::UInteger>(mesh.vertices.size() * sizeof(Vertex)),
        MTL::ResourceStorageModeShared);
    if (vb == nullptr) return nullptr;
    idx_buf = device_->newBuffer(
        mesh.indices.data(), static_cast<NS::UInteger>(mesh.indices.size() * sizeof(std::uint32_t)),
        MTL::ResourceStorageModeShared);
    if (idx_buf == nullptr) {
        vb->release();
        return nullptr;
    }
    return vb;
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
    drain_in_flight();  // unretained command buffers may reference the previous render targets
    width_ = 0;
    height_ = 0;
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
        if (rpd_ != nullptr) {
            rpd_->depthAttachment()->setTexture(depth_);
            MTL::RenderPassColorAttachmentDescriptor* color = rpd_->colorAttachments()->object(0);
            if (sample_count_ > 1 && msaa_color_ != nullptr) {
                color->setTexture(msaa_color_);
                color->setStoreAction(MTL::StoreActionMultisampleResolve);
            } else {
                color->setResolveTexture(nullptr);
                color->setStoreAction(MTL::StoreActionStore);
            }
        }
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

bool Renderer::encode_frame(MTL::CommandBuffer* cmd, MTL::Texture* resolve_target,
                            const RenderFrame& f, int slot) {
    if (cmd == nullptr || rpd_ == nullptr || resolve_target == nullptr || depth_ == nullptr ||
        (sample_count_ > 1 && msaa_color_ == nullptr)) {
        return false;
    }
    const auto s = static_cast<std::size_t>(slot);

    // ---- upload per-frame geometry: uniforms | props | incremental skids | smoke | flames | dyn HUD
    const std::size_t props_bytes = f.props ? f.props->size() * sizeof(Vertex) : 0;
    const std::size_t skid_verts = f.skids ? f.skids->size() : 0;
    const std::size_t skid_bytes = skid_verts * sizeof(Vertex);
    const std::size_t smoke_bytes = f.smoke ? f.smoke->size() * sizeof(Vertex) : 0;
    const std::size_t flame_bytes = f.flames ? f.flames->size() * sizeof(Vertex) : 0;
    const std::size_t hud_pre_count = f.hud ? f.hud->pre_vertex_count() : 0;
    const std::size_t hud_static_count = f.hud ? f.hud->static_vertex_count() : 0;
    const std::size_t hud_dyn_count = f.hud ? f.hud->dynamic_vertex_count() : 0;
    const std::size_t hud_pre_bytes = hud_pre_count * sizeof(HudVertex);
    const std::size_t hud_static_bytes = hud_static_count * sizeof(HudVertex);
    const std::size_t hud_dyn_bytes = hud_dyn_count * sizeof(HudVertex);

    const bool use_retained_skids = skid_bytes > 0 && f.skid_epoch != 0;
    if (use_retained_skids) {
        constexpr std::size_t kMaxSegs = fx::SkidMarks::kMaxSegments;
        constexpr std::size_t kSegBytes = 6 * sizeof(Vertex);
        const std::size_t need_cap = std::max(skid_bytes, kMaxSegs * kSegBytes);
        if (skid_buf_[s] == nullptr || skid_capacity_[s] < need_cap) {
            release(skid_buf_[s]);
            skid_capacity_[s] = 0;
            skid_epoch_[s] = 0;
            skid_writes_[s] = 0;
            const std::size_t cap = align_up(need_cap, 4096);
            skid_buf_[s] = device_->newBuffer(static_cast<NS::UInteger>(cap),
                                              MTL::ResourceStorageModeShared);
            if (skid_buf_[s] == nullptr) return false;
            skid_capacity_[s] = cap;
        }
        auto* dst = static_cast<unsigned char*>(skid_buf_[s]->contents());
        if (dst == nullptr) return false;
        const std::size_t n_segs = skid_verts / 6;
        const bool full_copy = skid_epoch_[s] != f.skid_epoch || f.skid_writes < skid_writes_[s] ||
                               (f.skid_writes - skid_writes_[s]) >= n_segs;
        if (full_copy) {
            std::memcpy(dst, f.skids->data(), skid_bytes);
        } else if (f.skid_writes > skid_writes_[s]) {
            const std::size_t delta = static_cast<std::size_t>(f.skid_writes - skid_writes_[s]);
            const std::size_t start_seg = static_cast<std::size_t>(skid_writes_[s] % kMaxSegs);
            const std::size_t first = std::min(delta, kMaxSegs - start_seg);
            const auto* src = reinterpret_cast<const unsigned char*>(f.skids->data());
            std::memcpy(dst + start_seg * kSegBytes, src + start_seg * kSegBytes, first * kSegBytes);
            if (delta > first) {
                std::memcpy(dst, src, (delta - first) * kSegBytes);
            }
        }
        skid_epoch_[s] = f.skid_epoch;
        skid_writes_[s] = f.skid_writes;
    }

    if (hud_static_bytes > 0) {
        const std::uint64_t rev = f.hud->static_revision();
        if (hud_static_[s] == nullptr || hud_static_capacity_[s] < hud_static_bytes ||
            hud_static_rev_[s] != rev) {
            if (hud_static_[s] == nullptr || hud_static_capacity_[s] < hud_static_bytes) {
                release(hud_static_[s]);
                hud_static_capacity_[s] = 0;
                const std::size_t cap = align_up(hud_static_bytes + hud_static_bytes / 4, 4096);
                hud_static_[s] = device_->newBuffer(static_cast<NS::UInteger>(cap),
                                                    MTL::ResourceStorageModeShared);
                if (hud_static_[s] == nullptr) return false;
                hud_static_capacity_[s] = cap;
            }
            auto* dst = static_cast<unsigned char*>(hud_static_[s]->contents());
            if (dst == nullptr) return false;
            std::memcpy(dst, f.hud->verts.data() + hud_pre_count, hud_static_bytes);
            hud_static_rev_[s] = rev;
        }
    }

    // Uniforms live at the start of dynamic_[s] at 256-byte aligned offsets (macOS Metal constant
    // buffer offset requirement) so draws use setVertexBufferOffset instead of setVertexBytes.
    constexpr std::size_t kOffFrame = 0;
    constexpr std::size_t kOffObjBase = 1024;
    constexpr std::size_t kObjStride = 256;
    constexpr std::size_t kObjCount = 13;  // identity, body, 2 pods, 4 wheels, 4 calipers, shadow
    constexpr std::size_t kOffHudUniforms = kOffObjBase + kObjCount * kObjStride;
    constexpr std::size_t kOffGeomBase = kOffHudUniforms + 256;

    const std::size_t dyn_skid_bytes = use_retained_skids ? 0 : skid_bytes;
    const std::size_t off_props = kOffGeomBase;
    const std::size_t off_dyn_skid = off_props + align_up(props_bytes, 256);
    const std::size_t off_smoke = off_dyn_skid + align_up(dyn_skid_bytes, 256);
    const std::size_t off_flame = off_smoke + align_up(smoke_bytes, 256);
    const std::size_t off_hud_pre = off_flame + align_up(flame_bytes, 256);
    const std::size_t off_hud_dyn = off_hud_pre + align_up(hud_pre_bytes, 256);
    if (!ensure_dynamic_capacity(slot, off_hud_dyn + hud_dyn_bytes + 256)) return false;
    auto* base = static_cast<unsigned char*>(dynamic_[s]->contents());
    if (base == nullptr) return false;

    std::memcpy(base + kOffFrame, &f.frame, sizeof f.frame);
    auto write_obj = [&](std::size_t idx, const M4& model) {
        auto* ou = reinterpret_cast<ObjectUniforms*>(base + kOffObjBase + idx * kObjStride);
        std::memcpy(ou->model, model.m, sizeof ou->model);
        ou->tint[0] = ou->tint[1] = ou->tint[2] = ou->tint[3] = 1.0f;
    };
    write_obj(0, M4{});
    write_obj(1, f.car_body);
    write_obj(2, f.headlight_pods[0]);
    write_obj(3, f.headlight_pods[1]);
    for (std::size_t w = 0; w < 4; ++w) {
        write_obj(4 + w * 2, f.wheels[w]);
        write_obj(5 + w * 2, f.calipers[w]);
    }
    write_obj(12, f.car_ground);
    {
        auto* hu = reinterpret_cast<HudUniforms*>(base + kOffHudUniforms);
        hu->viewport[0] = static_cast<float>(width_);
        hu->viewport[1] = static_cast<float>(height_);
        hu->pad[0] = hu->pad[1] = 0.0f;
        hu->material[0] = hud_atlas::kMaterialU0;
        hu->material[1] = hud_atlas::kMaterialV0;
        hu->material[2] = hud_atlas::kMaterialU1 - hud_atlas::kMaterialU0;
        hu->material[3] = hud_atlas::kMaterialV1 - hud_atlas::kMaterialV0;
    }

    if (props_bytes) std::memcpy(base + off_props, f.props->data(), props_bytes);
    if (dyn_skid_bytes) std::memcpy(base + off_dyn_skid, f.skids->data(), dyn_skid_bytes);
    if (smoke_bytes) std::memcpy(base + off_smoke, f.smoke->data(), smoke_bytes);
    if (flame_bytes) std::memcpy(base + off_flame, f.flames->data(), flame_bytes);
    if (hud_pre_bytes) std::memcpy(base + off_hud_pre, f.hud->verts.data(), hud_pre_bytes);
    if (hud_dyn_bytes) {
        std::memcpy(base + off_hud_dyn, f.hud->verts.data() + hud_pre_count + hud_static_count,
                    hud_dyn_bytes);
    }

    MTL::RenderPassColorAttachmentDescriptor* color = rpd_->colorAttachments()->object(0);
    if (sample_count_ > 1 && msaa_color_ != nullptr) {
        color->setResolveTexture(resolve_target);
    } else {
        color->setTexture(resolve_target);
    }
    color->setClearColor(MTL::ClearColor::Make(f.clear_rgb[0], f.clear_rgb[1], f.clear_rgb[2], 1.0));

    MTL::RenderCommandEncoder* enc = cmd->renderCommandEncoder(rpd_);
    if (enc == nullptr) return false;
    enc->setViewport(MTL::Viewport{0.0, 0.0, static_cast<double>(width_),
                                   static_cast<double>(height_), 0.0, 1.0});
    // Meshes are lit double-sided in the shader, so no culling: robust to winding order.
    enc->setCullMode(MTL::CullModeNone);
    enc->setVertexBuffer(dynamic_[s], kOffFrame, 1);
    enc->setFragmentBuffer(dynamic_[s], kOffFrame, 1);
    enc->setVertexBuffer(dynamic_[s], kOffObjBase, 2);

    std::size_t bound_obj = 0;
    auto draw = [&](MTL::Buffer* buf, NS::UInteger offset, NS::UInteger count, std::size_t obj_idx) {
        if (buf == nullptr || count == 0) return;
        if (obj_idx != bound_obj) {
            enc->setVertexBufferOffset(static_cast<NS::UInteger>(kOffObjBase + obj_idx * kObjStride), 2);
            bound_obj = obj_idx;
        }
        enc->setVertexBuffer(buf, offset, 0);
        enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), count);
    };
    auto draw_indexed = [&](MTL::Buffer* buf, MTL::Buffer* idx_buf, NS::UInteger idx_count,
                            std::size_t obj_idx) {
        if (buf == nullptr || idx_buf == nullptr || idx_count == 0) return;
        if (obj_idx != bound_obj) {
            enc->setVertexBufferOffset(static_cast<NS::UInteger>(kOffObjBase + obj_idx * kObjStride), 2);
            bound_obj = obj_idx;
        }
        enc->setVertexBuffer(buf, NS::UInteger(0), 0);
        enc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle, idx_count, MTL::IndexTypeUInt32,
                                   idx_buf, NS::UInteger(0));
    };

    // ---- opaque --------------------------------------------------------------------------
    enc->setRenderPipelineState(scene_opaque_);
    enc->setDepthStencilState(depth_write_);
    {
        std::array<MeshSlice, 16> slices{};
        const std::size_t n_slices = garage_layout_.visible_slices(
            f.frame.camera_pos, static_cast<std::uint32_t>(garage_count_), slices);
        if (garage_buf_ != nullptr && n_slices > 0) {
            enc->setVertexBuffer(garage_buf_, NS::UInteger(0), 0);
            for (std::size_t si = 0; si < n_slices; ++si) {
                enc->drawPrimitives(MTL::PrimitiveTypeTriangle,
                                    static_cast<NS::UInteger>(slices[si].first),
                                    static_cast<NS::UInteger>(slices[si].count));
            }
        }
    }
    if (props_bytes) {
        draw(dynamic_[s], static_cast<NS::UInteger>(off_props),
             static_cast<NS::UInteger>(f.props->size()), 0);
    }
    draw_indexed(body_buf_, body_idx_, body_count_, 1);
    draw_indexed(pod_buf_[0], pod_idx_[0], pod_count_[0], 2);
    draw_indexed(pod_buf_[1], pod_idx_[1], pod_count_[1], 3);
    for (std::size_t w = 0; w < 4; ++w) {
        draw(wheel_buf_[w], 0, wheel_count_[w], 4 + w * 2);
        draw(caliper_buf_[w], 0, caliper_count_[w], 5 + w * 2);
    }

    // ---- translucent decals & tinted glass: depth-tested, not written ------------------------
    enc->setRenderPipelineState(scene_blend_);
    enc->setDepthStencilState(depth_test_only_);
    if (skid_bytes) {
        draw(use_retained_skids ? skid_buf_[s] : dynamic_[s],
             use_retained_skids ? NS::UInteger(0) : static_cast<NS::UInteger>(off_dyn_skid),
             static_cast<NS::UInteger>(skid_verts), 0);
    }
    draw(shadow_buf_, 0, shadow_count_, 12);
    draw_indexed(glass_buf_, glass_idx_, glass_count_, 1);
    if (smoke_bytes) {
        draw(dynamic_[s], static_cast<NS::UInteger>(off_smoke),
             static_cast<NS::UInteger>(f.smoke->size()), 0);
    }
    if (flame_bytes) {
        draw(dynamic_[s], static_cast<NS::UInteger>(off_flame),
             static_cast<NS::UInteger>(f.flames->size()), 0);
    }

    // ---- HUD -------------------------------------------------------------------------------
    if (hud_pre_count + hud_static_count + hud_dyn_count > 0) {
        enc->setRenderPipelineState(hud_pipeline_);
        enc->setDepthStencilState(depth_off_);
        enc->setVertexBufferOffset(kOffHudUniforms, 1);
        enc->setFragmentTexture(hud_atlas_, 0);
        enc->setFragmentBuffer(dynamic_[s], static_cast<NS::UInteger>(kOffHudUniforms), 1);
        if (hud_pre_count > 0) {
            enc->setVertexBuffer(dynamic_[s], static_cast<NS::UInteger>(off_hud_pre), 0);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                                static_cast<NS::UInteger>(hud_pre_count));
        }
        if (hud_static_count > 0) {
            enc->setVertexBuffer(hud_static_[s], NS::UInteger(0), 0);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                                static_cast<NS::UInteger>(hud_static_count));
        }
        if (hud_dyn_count > 0) {
            enc->setVertexBuffer(dynamic_[s], static_cast<NS::UInteger>(off_hud_dyn), 0);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                                static_cast<NS::UInteger>(hud_dyn_count));
        }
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

    // Frame pacing: at most kFramesInFlight frames queued; the slot's dynamic buffer and
    // drawable are only reused/released once the GPU has finished the frame that last used them.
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
        release(in_flight_drawable_[s]);
    }

    CA::MetalDrawable* drawable = layer_->nextDrawable();  // autoreleased (per-frame pool)
    if (drawable == nullptr) return false;

    MTL::CommandBuffer* cmd = path == nullptr ? queue_->commandBufferWithUnretainedReferences()
                                              : queue_->commandBuffer();
    if (cmd == nullptr) return false;
    if (!encode_frame(cmd, drawable->texture(), f, slot_)) return false;
    if (path != nullptr) return commit_capture(cmd, drawable->texture(), drawable, *path, *error);
    cmd->presentDrawable(drawable);
    cmd->commit();
    in_flight_[s] = cmd->retain();
    in_flight_drawable_[s] = drawable->retain();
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
