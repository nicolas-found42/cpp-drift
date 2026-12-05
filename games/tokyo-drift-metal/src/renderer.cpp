#include "renderer.hpp"
#include "render_geometry.hpp"
#include "shaders.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <SDL.h>
#include <SDL_metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace drift {
namespace {
template<class T> struct Release {
    void operator()(T* object) const noexcept { if(object!=nullptr) object->release(); }
};
template<class T> using Owned = std::unique_ptr<T,Release<T>>;
struct Pool {
    Owned<NS::AutoreleasePool> value{NS::AutoreleasePool::alloc()->init()};
};
struct Uniforms {
    visual::Matrix viewProjection{};
    std::array<float,4> eyeTime{};
    std::array<float,4> carPosition{};
    std::array<float,4> carForwardBrake{};
};
static_assert(sizeof(Uniforms)==112U);

[[nodiscard]] std::string detail(NS::Error* error) {
    if(error==nullptr) return "No diagnostic was supplied by Metal.";
    const NS::String* description=error->localizedDescription();
    const char* utf8=description!=nullptr?description->utf8String():nullptr;
    return utf8!=nullptr?utf8:"Metal returned an unknown error.";
}
NS::String* string(const char* value) { return NS::String::string(value,NS::UTF8StringEncoding); }

struct Stream {
    Owned<MTL::Buffer> buffer;
    std::size_t capacity{};
    void upload(MTL::Device* device,const visual::Mesh& vertices) {
        const std::size_t bytes=vertices.size()*sizeof(visual::Vertex);
        if(bytes==0U) return;
        if(capacity<bytes) {
            const std::size_t requested=std::max(bytes,capacity*2U);
            buffer.reset(device->newBuffer(static_cast<NS::UInteger>(requested),MTL::ResourceStorageModeShared));
            if(buffer==nullptr) throw std::runtime_error("Metal could not allocate a procedural vertex buffer.");
            capacity=requested;
        }
        std::memcpy(buffer->contents(),vertices.data(),bytes);
    }
};
struct FrameSlot {
    Stream dynamic,hud;
    Owned<MTL::CommandBuffer> submitted;
};
struct Skid {
    visual::V3 a,b;
    float opacity{};
};
} // namespace

struct Renderer::Impl {
    SDL_Window* window{};
    SDL_MetalView view{};
    CA::MetalLayer* layer{}; // Borrowed from SDL's view, never independently released.
    Garage garage;
    Owned<MTL::Device> device;
    Owned<MTL::CommandQueue> queue;
    Owned<MTL::RenderPipelineState> scenePipeline,hudPipeline;
    Owned<MTL::DepthStencilState> depthState;
    Owned<MTL::Texture> depthTexture,multisampleColor;
    Stream scenery;
    NS::UInteger sceneryCount{};
    NS::UInteger samples{1U};
    std::array<FrameSlot,3> slots;
    std::size_t slotIndex{};
    int drawableWidth{},drawableHeight{};
    visual::HudLayout layout;
    visual::V3 camera{},target{};
    bool cameraReady{};
    std::deque<Skid> skids;
    std::array<visual::V3,2> previousRear{};
    std::array<bool,2> drawingSkid{};
    std::uint64_t lastTick{};

    ~Impl() {
        Pool pool;
        // GPU use ends before any buffer, texture, SDL view, or window can die.
        for(auto& slot:slots) {
            if(slot.submitted!=nullptr) slot.submitted->waitUntilCompleted();
            slot.submitted.reset();
        }
        if(view!=nullptr) SDL_Metal_DestroyView(view);
    }

    void waitForSlot(FrameSlot& slot) {
        if(slot.submitted==nullptr) return;
        slot.submitted->waitUntilCompleted();
        const bool failed=slot.submitted->status()==MTL::CommandBufferStatusError;
        const std::string error=failed?detail(slot.submitted->error()):std::string{};
        slot.submitted.reset();
        if(failed) throw std::runtime_error("Metal command buffer failed: "+error);
    }

    Owned<MTL::RenderPipelineState> makePipeline(MTL::Library* library,const char* vertexName,
                                                 const char* fragmentName,bool scene) {
        Owned<MTL::Function> vertexFunction{library->newFunction(string(vertexName))};
        Owned<MTL::Function> fragmentFunction{library->newFunction(string(fragmentName))};
        if(vertexFunction==nullptr || fragmentFunction==nullptr)
            throw std::runtime_error("A required entry point was missing from the runtime-compiled MSL library.");
        Owned<MTL::RenderPipelineDescriptor> descriptor{MTL::RenderPipelineDescriptor::alloc()->init()};
        descriptor->setVertexFunction(vertexFunction.get());
        descriptor->setFragmentFunction(fragmentFunction.get());
        descriptor->setRasterSampleCount(scene?samples:1U);
        auto* color=descriptor->colorAttachments()->object(0U);
        color->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
        color->setBlendingEnabled(true);
        color->setRgbBlendOperation(MTL::BlendOperationAdd);
        color->setAlphaBlendOperation(MTL::BlendOperationAdd);
        color->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
        color->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        color->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
        color->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
        if(scene) descriptor->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* error=nullptr;
        Owned<MTL::RenderPipelineState> pipeline{device->newRenderPipelineState(descriptor.get(),&error)};
        if(pipeline==nullptr) throw std::runtime_error("Metal pipeline creation failed: "+detail(error));
        return pipeline;
    }

    void initialize(SDL_Window* inputWindow,const Garage& inputGarage) {
        Pool pool;
        window=inputWindow;
        garage=inputGarage;
        device.reset(MTL::CreateSystemDefaultDevice());
        if(device==nullptr) throw std::runtime_error("No Metal device is available. Run on an Apple Silicon Mac.");
        samples=device->supportsTextureSampleCount(4U)?4U:1U;
        queue.reset(device->newCommandQueue());
        if(queue==nullptr) throw std::runtime_error("Metal could not create a command queue.");
        view=SDL_Metal_CreateView(window);
        if(view==nullptr) throw std::runtime_error(std::string("SDL_Metal_CreateView: ")+SDL_GetError());
        layer=static_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(view));
        if(layer==nullptr) throw std::runtime_error("SDL_Metal_GetLayer returned no CAMetalLayer.");
        layer->setDevice(device.get());
        layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
        layer->setFramebufferOnly(true);
        layer->setMaximumDrawableCount(3U);
        layer->setDisplaySyncEnabled(true);
        layer->setAllowsNextDrawableTimeout(true);
        Owned<MTL::CompileOptions> options{MTL::CompileOptions::alloc()->init()};
        options->setLanguageVersion(MTL::LanguageVersion3_0);
        NS::Error* error=nullptr;
        Owned<MTL::Library> library{device->newLibrary(string(visual::shaderSource),options.get(),&error)};
        if(library==nullptr) throw std::runtime_error("Embedded MSL compilation failed:\n"+detail(error));
        scenePipeline=makePipeline(library.get(),"sceneVertex","sceneFragment",true);
        hudPipeline=makePipeline(library.get(),"hudVertex","hudFragment",false);
        Owned<MTL::DepthStencilDescriptor> depthDescriptor{MTL::DepthStencilDescriptor::alloc()->init()};
        depthDescriptor->setDepthCompareFunction(MTL::CompareFunctionLessEqual);
        depthDescriptor->setDepthWriteEnabled(true);
        depthState.reset(device->newDepthStencilState(depthDescriptor.get()));
        if(depthState==nullptr) throw std::runtime_error("Metal could not create the depth state.");
        const auto scene=visual::makeGarageMesh(garage);
        scenery.upload(device.get(),scene);
        sceneryCount=static_cast<NS::UInteger>(scene.size());
        int width=0,height=0;
        SDL_GetWindowSize(window,&width,&height);
        layout=visual::makeHudLayout(width,height);
    }

    void resize(int width,int height) {
        if(width==drawableWidth && height==drawableHeight && depthTexture!=nullptr) return;
        for(auto& slot:slots) waitForSlot(slot);
        Owned<MTL::TextureDescriptor> descriptor{MTL::TextureDescriptor::alloc()->init()};
        descriptor->setTextureType(samples>1U?MTL::TextureType2DMultisample:MTL::TextureType2D);
        descriptor->setWidth(static_cast<NS::UInteger>(width));
        descriptor->setHeight(static_cast<NS::UInteger>(height));
        descriptor->setSampleCount(samples);
        descriptor->setPixelFormat(MTL::PixelFormatDepth32Float);
        descriptor->setStorageMode(MTL::StorageModePrivate);
        descriptor->setUsage(MTL::TextureUsageRenderTarget);
        depthTexture.reset(device->newTexture(descriptor.get()));
        if(depthTexture==nullptr) throw std::runtime_error("Metal could not resize its depth texture.");
        if(samples>1U) {
            descriptor->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
            multisampleColor.reset(device->newTexture(descriptor.get()));
            if(multisampleColor==nullptr) throw std::runtime_error("Metal could not resize its MSAA texture.");
        }
        drawableWidth=width; drawableHeight=height;
    }

    void updateCamera(const VehicleState& state,const FrameInfo& frame) {
        const auto pose=visual::desiredCameraPose(state,garage,frame.cameraMode);
        visual::V3 wanted=pose.eye;
        // Pull the camera forward when its sight line crosses a solid pillar.
        const visual::V3 wantedTarget=pose.target;
        const auto clearLine=[this,&wantedTarget](visual::V3 eye) {
            for(const auto& pillar:garage.pillars) {
                const float px=static_cast<float>(pillar.center.x),pz=static_cast<float>(pillar.center.z);
                const float rx=static_cast<float>(pillar.halfExtents.x)+0.35F;
                const float rz=static_cast<float>(pillar.halfExtents.z)+0.35F;
                for(int sample=1;sample<=20;++sample) {
                    const visual::V3 p=wantedTarget+(eye-wantedTarget)*(static_cast<float>(sample)/20.0F);
                    if(std::abs(p.x-px)<rx && std::abs(p.z-pz)<rz) return false;
                }
            }
            return true;
        };
        for(int i=0;i<8 && !clearLine(wanted);++i) wanted=wantedTarget+(wanted-wantedTarget)*0.79F;
        const float blend=1.0F-std::exp(-static_cast<float>(std::clamp(frame.deltaSeconds,0.0,0.1))*7.5F);
        if(!cameraReady) { camera=wanted; target=wantedTarget; cameraReady=true; }
        else { camera=camera+(wanted-camera)*blend; target=target+(wantedTarget-target)*blend; }
        if(!clearLine(camera)) camera=wanted;
    }

    void addSkids(const VehicleState& state) {
        if(state.tick==lastTick) return;
        if(state.tick<lastTick) { skids.clear(); drawingSkid={false,false}; }
        lastTick=state.tick;
        const float c=static_cast<float>(std::cos(state.heading)),s=static_cast<float>(std::sin(state.heading));
        for(std::size_t i=0;i<2U;++i) {
            const float side=i==0U?-0.73F:0.73F;
            const visual::V3 p{static_cast<float>(state.position.x)-1.275F*c-side*s,0.018F,
                               static_cast<float>(state.position.z)-1.275F*s+side*c};
            const auto& wheel=state.wheels[i+2U];
            const double slip=std::abs(wheel.slipRatio)+std::abs(wheel.slipAngle)*2.0;
            const bool active=slip>0.32 && std::hypot(state.velocity.x,state.velocity.z)>2.0;
            const auto delta=p-previousRear[i];
            const float distance=std::sqrt(visual::dot(delta,delta));
            if(active && drawingSkid[i] && distance>0.10F && distance<2.5F) {
                skids.push_back({previousRear[i],p,static_cast<float>(std::clamp(slip*0.36,0.12,0.60))});
                previousRear[i]=p;
            } else if(!active || !drawingSkid[i] || distance>=2.5F) previousRear[i]=p;
            drawingSkid[i]=active;
        }
        while(skids.size()>1800U) skids.pop_front();
    }

    bool draw(const VehicleState& state,const Controls& controls,const FrameInfo& frame) {
        Pool pool; // Drains every autoreleased drawable, command, and descriptor each frame.
        if((SDL_GetWindowFlags(window)&SDL_WINDOW_MINIMIZED)!=0U) return false;
        int logicalWidth=0,logicalHeight=0,pixelWidth=0,pixelHeight=0;
        SDL_GetWindowSize(window,&logicalWidth,&logicalHeight);
        SDL_Metal_GetDrawableSize(window,&pixelWidth,&pixelHeight);
        if(logicalWidth<=0 || logicalHeight<=0 || pixelWidth<=0 || pixelHeight<=0) return false;
        layout=visual::makeHudLayout(logicalWidth,logicalHeight);
        layer->setDrawableSize(CGSize{static_cast<CGFloat>(pixelWidth),static_cast<CGFloat>(pixelHeight)});
        CA::MetalDrawable* drawable=layer->nextDrawable();
        if(drawable==nullptr) return false;
        // The drawable is authoritative if Cocoa adjusted backing scale this frame.
        const int actualWidth=static_cast<int>(drawable->texture()->width());
        const int actualHeight=static_cast<int>(drawable->texture()->height());
        if(actualWidth<=0 || actualHeight<=0) return false;
        resize(actualWidth,actualHeight);
        auto& slot=slots[slotIndex];
        waitForSlot(slot); // Never overwrite vertex memory still read by the GPU.
        updateCamera(state,frame);
        addSkids(state);
        auto dynamic=visual::makeCarMesh(state,controls);
        for(const auto& skid:skids) {
            const visual::V3 direction=visual::normalized(skid.b-skid.a);
            const visual::V3 side{-direction.z*0.115F,0,direction.x*0.115F};
            visual::quad(dynamic,skid.a-side,skid.a+side,skid.b+side,skid.b-side,
                         {0.006F,0.009F,0.010F,skid.opacity});
        }
        const auto hud=visual::makeHudMesh(layout,state,controls,frame);
        slot.dynamic.upload(device.get(),dynamic);
        slot.hud.upload(device.get(),hud);
        Uniforms uniforms;
        uniforms.viewProjection=visual::multiply(visual::sceneProjection(actualWidth,actualHeight,logicalHeight),
                                                  visual::lookAt(camera,target));
        uniforms.eyeTime={camera.x,camera.y,camera.z,static_cast<float>(frame.elapsedSeconds)};
        uniforms.carPosition={static_cast<float>(state.position.x),0,static_cast<float>(state.position.z),0};
        uniforms.carForwardBrake={static_cast<float>(std::cos(state.heading)),0,
                                   static_cast<float>(std::sin(state.heading)),static_cast<float>(controls.brake)};
        auto* command=queue->commandBuffer();
        if(command==nullptr) throw std::runtime_error("Metal could not allocate a command buffer.");
        auto* pass=MTL::RenderPassDescriptor::renderPassDescriptor();
        auto* color=pass->colorAttachments()->object(0U);
        color->setTexture(samples>1U?multisampleColor.get():drawable->texture());
        if(samples>1U) color->setResolveTexture(drawable->texture());
        color->setLoadAction(MTL::LoadActionClear);
        color->setStoreAction(samples>1U?MTL::StoreActionMultisampleResolve:MTL::StoreActionStore);
        color->setClearColor(MTL::ClearColor{0.045,0.069,0.098,1.0});
        pass->depthAttachment()->setTexture(depthTexture.get());
        pass->depthAttachment()->setClearDepth(1.0);
        pass->depthAttachment()->setLoadAction(MTL::LoadActionClear);
        pass->depthAttachment()->setStoreAction(MTL::StoreActionDontCare);
        auto* encoder=command->renderCommandEncoder(pass);
        if(encoder==nullptr) throw std::runtime_error("Metal could not begin the scene encoder.");
        const MTL::Viewport viewport{0,0,static_cast<double>(actualWidth),static_cast<double>(actualHeight),0,1};
        encoder->setViewport(viewport);
        encoder->setRenderPipelineState(scenePipeline.get());
        encoder->setDepthStencilState(depthState.get());
        encoder->setCullMode(MTL::CullModeNone);
        encoder->setVertexBytes(&uniforms,static_cast<NS::UInteger>(sizeof(uniforms)),1U);
        encoder->setFragmentBytes(&uniforms,static_cast<NS::UInteger>(sizeof(uniforms)),1U);
        encoder->setVertexBuffer(scenery.buffer.get(),0U,0U);
        encoder->drawPrimitives(MTL::PrimitiveTypeTriangle,NS::UInteger{0},sceneryCount);
        encoder->setVertexBuffer(slot.dynamic.buffer.get(),0U,0U);
        encoder->drawPrimitives(MTL::PrimitiveTypeTriangle,NS::UInteger{0},static_cast<NS::UInteger>(dynamic.size()));
        encoder->endEncoding();
        // Separate pass, no depth attachment: UI cannot flicker against 3D geometry.
        auto* hudPass=MTL::RenderPassDescriptor::renderPassDescriptor();
        hudPass->colorAttachments()->object(0U)->setTexture(drawable->texture());
        hudPass->colorAttachments()->object(0U)->setLoadAction(MTL::LoadActionLoad);
        hudPass->colorAttachments()->object(0U)->setStoreAction(MTL::StoreActionStore);
        auto* hudEncoder=command->renderCommandEncoder(hudPass);
        if(hudEncoder==nullptr) throw std::runtime_error("Metal could not begin the HUD encoder.");
        hudEncoder->setViewport(viewport);
        hudEncoder->setRenderPipelineState(hudPipeline.get());
        hudEncoder->setCullMode(MTL::CullModeNone);
        hudEncoder->setVertexBuffer(slot.hud.buffer.get(),0U,0U);
        hudEncoder->drawPrimitives(MTL::PrimitiveTypeTriangle,NS::UInteger{0},static_cast<NS::UInteger>(hud.size()));
        hudEncoder->endEncoding();
        command->presentDrawable(drawable);
        slot.submitted.reset(command->retain());
        command->commit();
        slotIndex=(slotIndex+1U)%slots.size();
        return true;
    }
};

Renderer::Renderer(SDL_Window* window,const Garage& garage):impl_(std::make_unique<Impl>()) {
    impl_->initialize(window,garage);
}
Renderer::~Renderer() {
    Pool pool;
    impl_.reset();
}
bool Renderer::draw(const VehicleState& state,const Controls& controls,const FrameInfo& frame) {
    return impl_->draw(state,controls,frame);
}
void Renderer::finish() {
    Pool pool;
    for(auto& slot:impl_->slots) impl_->waitForSlot(slot);
}
void Renderer::resetCamera(const VehicleState& state) {
    impl_->cameraReady=false;
    impl_->lastTick=state.tick;
    impl_->skids.clear();
    impl_->drawingSkid={false,false};
}
UiAction Renderer::hitTest(int logicalX,int logicalY) const {
    return visual::hitTest(impl_->layout,logicalX,logicalY);
}
} // namespace drift
