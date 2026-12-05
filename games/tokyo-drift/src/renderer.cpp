#include "renderer.hpp"
#include "geometry.hpp"

#include <SDL.h>
#include <SDL_metal.h>
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace drift {
namespace {
using gfx::V3;
using gfx::V4;
using gfx::Mat4;
using gfx::Mesh;
using gfx::Vertex;

// Owned Metal/Foundation objects follow Cocoa's new/copy/retain/release rules.
// Borrowed objects (layer, drawables, encoders) never enter this owner.
template<class T> class Owner {
public:
    Owner() = default;
    explicit Owner(T* pointer) : pointer_(pointer) {}
    ~Owner() { reset(); }
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    Owner(Owner&& other) noexcept : pointer_(std::exchange(other.pointer_,nullptr)) {}
    Owner& operator=(Owner&& other) noexcept {
        if (this!=&other) {reset(std::exchange(other.pointer_,nullptr));}
        return *this;
    }
    T* get() const {return pointer_;}
    T* operator->() const {return pointer_;}
    explicit operator bool() const {return pointer_!=nullptr;}
    void reset(T* pointer=nullptr) {
        if (pointer_!=nullptr) {pointer_->release();}
        pointer_=pointer;
    }
private:
    T* pointer_{};
};
struct FramePool {
    NS::AutoreleasePool* pool{NS::AutoreleasePool::alloc()->init()};
    ~FramePool() {pool->release();}
    FramePool() = default;
    FramePool(const FramePool&) = delete;
    FramePool& operator=(const FramePool&) = delete;
};
struct ViewOwner {
    SDL_MetalView view{};
    ~ViewOwner() {if (view!=nullptr) {SDL_Metal_DestroyView(view);}}
};
std::string metalError(NS::Error* error) {
    if (error==nullptr || error->localizedDescription()==nullptr) {return "no additional Metal error details";}
    const char* text=error->localizedDescription()->utf8String();
    return text!=nullptr?text:"no UTF-8 Metal error description";
}
NS::UInteger checkedSize(std::size_t value) {
    return static_cast<NS::UInteger>(value);
}
struct alignas(16) Uniforms {
    Mat4 viewProjection;
    Mat4 model;
    V4 cameraAndTime;
    V4 carPositionAndHeading;
    V4 carForward;
};
static_assert(sizeof(Uniforms)==176);
static_assert(offsetof(Uniforms,model)==64);
static_assert(offsetof(Uniforms,cameraAndTime)==128);

constexpr const char* shaderSource=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Vertex {float4 position;float4 normal;float4 color;float4 material;};
struct Uniforms {
    float4x4 viewProjection;float4x4 model;float4 cameraAndTime;
    float4 carPositionAndHeading;float4 carForward;
};
struct Raster {
    float4 position [[position]];float3 world;float3 normal;
    float4 color;float4 material;
};
vertex Raster sceneVertex(uint index [[vertex_id]],const device Vertex* vertices [[buffer(0)]],
                          constant Uniforms& u [[buffer(1)]]) {
    Vertex v=vertices[index];Raster out;
    float4 world=u.model*v.position;
    out.position=u.viewProjection*world;out.world=world.xyz;
    out.normal=(u.model*float4(v.normal.xyz,0)).xyz;
    out.color=v.color;out.material=v.material;return out;
}
float3 lightContribution(float3 p,float3 n,float3 v,float3 location,float3 color,
                         float3 base,float roughness,float strength) {
    float3 offset=location-p;float distance2=max(dot(offset,offset),0.01);
    float3 l=offset*rsqrt(distance2);float3 h=normalize(l+v);
    float falloff=strength/(1.0+distance2*0.18);
    float diffuse=max(dot(n,l),0.0);
    float exponent=mix(150.0,5.0,roughness*roughness);
    float specular=pow(max(dot(n,h),0.0),exponent)*(1.0-roughness)*0.65;
    return (base*diffuse+specular)*color*falloff;
}
fragment float4 sceneFragment(Raster in [[stage_in]],constant Uniforms& u [[buffer(1)]]) {
    float3 eye=u.cameraAndTime.xyz;
    float3 view=normalize(eye-in.world);
    float3 normal=normalize(in.normal);
    // Meshes intentionally render two sides (glass, painted decals, skyline cards).
    if(dot(normal,view)<0.0) normal=-normal;
    float3 base=in.color.rgb;
    float roughness=clamp(in.material.x,0.04,1.0);
    float emission=in.material.y;
    if(in.material.z>1.5) {
        float fog=1.0-exp(-length(eye-in.world)*0.006);
        return float4(mix(base,float3(0.025,0.047,0.063),fog),in.color.a);
    }
    if(in.material.z>0.5) {
        float2 grainCoordinates=in.world.xz*75.0;
        float grain=fract(sin(dot(floor(grainCoordinates),float2(12.9898,78.233)))*43758.5453);
        float2 grainFootprint=fwidth(grainCoordinates);
        float grainContrast=1.0-smoothstep(0.30,1.20,max(grainFootprint.x,grainFootprint.y));
        grain=mix(0.5,grain,grainContrast);
        base*=0.90+grain*0.19;
        // Box-filtered slab seams and distance-filtered concrete grain avoid
        // subpixel crawling as the chase camera moves across the floor.
        float2 slabCoordinates=(in.world.xz+0.015)/6.0;
        float2 seamDistance=abs(fract(slabCoordinates+0.5)-0.5);
        float2 footprint=max(fwidth(slabCoordinates),float2(0.00001));
        float2 overlap=max(float2(0.0),min(seamDistance+0.00125,footprint*0.5)
                                      -max(seamDistance-0.00125,-footprint*0.5));
        float2 coverage=clamp(overlap/footprint,0.0,1.0);
        float joint=max(coverage.x,coverage.y);
        base*=1.0-joint*0.37;
        roughness=0.36+grain*0.12;
    }
    float3 result=base*(float3(0.16,0.22,0.27)+max(normal.y,0.0)*0.12);
    float2 grid=floor((in.world.xz-float2(0,1.8))/float2(14,16));
    for(int x=0;x<2;++x) for(int z=0;z<2;++z) {
        float2 cell=(grid+float2(x,z))*float2(14,16)+float2(0,1.8);
        result+=lightContribution(in.world,normal,view,float3(cell.x,5.02,cell.y),
                                  float3(0.73,0.89,1.0),base,roughness,2.8);
    }
    result+=lightContribution(in.world,normal,view,float3(0,3.6,55),float3(0.04,1.0,0.77),base,roughness,5.0);
    result+=lightContribution(in.world,normal,view,float3(0,3.6,-55),float3(0.04,1.0,0.77),base,roughness,5.0);
    float3 car=u.carPositionAndHeading.xyz;
    float3 heading=u.carForward.xyz;
    float3 lightPos=car+heading*1.68+float3(0,0.78,0);
    float3 coneDirection=normalize(heading+float3(0,-0.12,0));
    float3 toSurface=normalize(in.world-lightPos);
    float cone=smoothstep(0.81,0.96,dot(coneDirection,toSurface));
    result+=cone*lightContribution(in.world,normal,view,lightPos,float3(1.0,0.91,0.67),base,roughness,5.0);
    result+=lightContribution(in.world,normal,view,car-heading*2.12+float3(0,0.55,0),
                              float3(0.9,0.012,0.004),base,roughness,0.75);
    result+=base*emission;
    float distance=length(eye-in.world);
    float fog=1.0-exp(-distance*0.008);
    result=mix(result,float3(0.025,0.047,0.063),fog);
    // Luminance compression preserves lamp highlights; sRGB output does the transfer.
    result=result/(float3(1.0)+result);
    return float4(result,in.color.a);
}
fragment float4 hudFragment(Raster in [[stage_in]]) {return in.color;}
)MSL";

struct DynamicBuffer {
    Owner<MTL::Buffer> buffer;
    std::size_t capacity{};
    void upload(MTL::Device* device,const Mesh& mesh) {
        const std::size_t bytes=mesh.size()*sizeof(Vertex);
        if (bytes==0) {return;}
        if (bytes>capacity) {
            capacity=std::max(bytes,capacity*2+4096);
            buffer.reset(device->newBuffer(checkedSize(capacity),MTL::ResourceStorageModeShared));
            if (!buffer) {throw std::runtime_error("Metal could not allocate a dynamic vertex buffer");}
        }
        std::memcpy(buffer->contents(),mesh.data(),bytes);
    }
};
struct FrameSlot {
    Owner<MTL::CommandBuffer> completion;
    DynamicBuffer hud;
    DynamicBuffer tracks;
    DynamicBuffer smoke;
};
struct Track {std::array<V3,4> points;float alpha;};
struct Puff {V3 position;float age;float size;};
} // namespace

struct Renderer::Impl {
    SDL_Window* window{};
    Garage garage;
    VehicleConfig config;
    ViewOwner view;
    CA::MetalLayer* layer{}; // Borrowed: the SDL Metal view owns this layer.
    Owner<MTL::Device> device;
    Owner<MTL::CommandQueue> queue;
    Owner<MTL::Library> library;
    Owner<MTL::RenderPipelineState> opaquePipeline;
    Owner<MTL::RenderPipelineState> transparentPipeline;
    Owner<MTL::RenderPipelineState> hudPipeline;
    Owner<MTL::DepthStencilState> opaqueDepth;
    Owner<MTL::DepthStencilState> transparentDepth;
    Owner<MTL::DepthStencilState> hudDepth;
    Owner<MTL::Texture> depth;
    Owner<MTL::Texture> multisampleColor;
    Owner<MTL::Buffer> garageBuffer;
    Owner<MTL::Buffer> carBuffer;
    Owner<MTL::Buffer> wheelBuffer;
    Owner<MTL::Buffer> shadowBuffer;
    std::size_t garageCount{};
    std::size_t carCount{};
    std::size_t wheelCount{};
    std::size_t shadowCount{};
    std::array<FrameSlot,3> frames;
    std::size_t frameIndex{};
    NS::UInteger samples{1};
    int drawableWidth{};
    int drawableHeight{};
    int cameraMode{};
    bool cameraInitialized{};
    V3 eye{};
    V3 target{};
    float cameraYaw{};
    double lastTime{};
    double lastTrailTime{};
    std::array<V3,2> previousRear{};
    bool trailInitialized{};
    std::deque<Track> tracks;
    std::vector<Puff> puffs;
    std::string screenshotPath;

    Impl(SDL_Window* targetWindow,const Garage& sourceGarage,const VehicleConfig& sourceConfig)
        : window(targetWindow),garage(sourceGarage),config(sourceConfig) {
        FramePool pool;
        view.view=SDL_Metal_CreateView(window);
        if (view.view==nullptr) {throw std::runtime_error(std::string("SDL_Metal_CreateView: ")+SDL_GetError());}
        layer=static_cast<CA::MetalLayer*>(SDL_Metal_GetLayer(view.view));
        if (layer==nullptr) {throw std::runtime_error("SDL did not return a CAMetalLayer");}
        device.reset(MTL::CreateSystemDefaultDevice());
        if (!device) {throw std::runtime_error("No Metal device is available");}
        layer->setDevice(device.get());
        layer->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
        // Readback uses a blit from the drawable, so framebufferOnly must be false.
        layer->setFramebufferOnly(false);
        // The pinned 15.2 wrapper exposes the core layer API only. Keep
        // CAMetalLayer's synchronized presentation and drawable-timeout defaults.
        // Our three CPU buffer slots do not require a particular drawable count.
        samples=device->supportsTextureSampleCount(4)?4U:1U;
        queue.reset(device->newCommandQueue());
        if (!queue) {throw std::runtime_error("Metal could not create a command queue");}
        NS::Error* error=nullptr;
        Owner<MTL::CompileOptions> options(MTL::CompileOptions::alloc()->init());
        options->setFastMathEnabled(false);
        library.reset(device->newLibrary(NS::String::string(shaderSource,NS::UTF8StringEncoding),options.get(),&error));
        if (!library) {throw std::runtime_error("Runtime MSL compilation failed: "+metalError(error));}
        opaquePipeline=makePipeline(false,false);
        transparentPipeline=makePipeline(true,false);
        hudPipeline=makePipeline(true,true);
        opaqueDepth=makeDepth(MTL::CompareFunctionLessEqual,true);
        transparentDepth=makeDepth(MTL::CompareFunctionLessEqual,false);
        hudDepth=makeDepth(MTL::CompareFunctionAlways,false);
        garageBuffer=uploadStatic(gfx::makeGarageMesh(garage),garageCount);
        carBuffer=uploadStatic(gfx::makeCarMesh(),carCount);
        wheelBuffer=uploadStatic(gfx::makeWheelMesh(),wheelCount);
        shadowBuffer=uploadStatic(gfx::makeCarShadow(),shadowCount);
        puffs.reserve(160);
    }
    ~Impl() {drain();}
    void drain() {
        for (auto& frame:frames) {
            if (frame.completion) {frame.completion->waitUntilCompleted();frame.completion.reset();}
        }
    }
    Owner<MTL::RenderPipelineState> makePipeline(bool blending,bool hud) {
        Owner<MTL::Function> vs(library->newFunction(NS::String::string("sceneVertex",NS::UTF8StringEncoding)));
        Owner<MTL::Function> fs(library->newFunction(NS::String::string(hud?"hudFragment":"sceneFragment",NS::UTF8StringEncoding)));
        if (!vs || !fs) {throw std::runtime_error("Embedded shader entry point was not found");}
        Owner<MTL::RenderPipelineDescriptor> descriptor(MTL::RenderPipelineDescriptor::alloc()->init());
        descriptor->setVertexFunction(vs.get()); descriptor->setFragmentFunction(fs.get());
        descriptor->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        descriptor->setRasterSampleCount(samples);
        auto* color=descriptor->colorAttachments()->object(0);
        color->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
        color->setBlendingEnabled(blending);
        if (blending) {
            color->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
            color->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
            color->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
            color->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
            color->setRgbBlendOperation(MTL::BlendOperationAdd);
            color->setAlphaBlendOperation(MTL::BlendOperationAdd);
        }
        NS::Error* error=nullptr;
        Owner<MTL::RenderPipelineState> pipeline(device->newRenderPipelineState(descriptor.get(),&error));
        if (!pipeline) {throw std::runtime_error("Metal pipeline creation failed: "+metalError(error));}
        return pipeline;
    }
    Owner<MTL::DepthStencilState> makeDepth(MTL::CompareFunction comparison,bool write) {
        Owner<MTL::DepthStencilDescriptor> descriptor(MTL::DepthStencilDescriptor::alloc()->init());
        descriptor->setDepthCompareFunction(comparison);descriptor->setDepthWriteEnabled(write);
        Owner<MTL::DepthStencilState> state(device->newDepthStencilState(descriptor.get()));
        if (!state) {throw std::runtime_error("Metal depth state allocation failed");}
        return state;
    }
    Owner<MTL::Buffer> uploadStatic(const Mesh& mesh,std::size_t& count) {
        count=mesh.size();
        Owner<MTL::Buffer> buffer(device->newBuffer(mesh.data(),checkedSize(mesh.size()*sizeof(Vertex)),MTL::ResourceStorageModeShared));
        if (!buffer) {throw std::runtime_error("Metal could not allocate procedural geometry");}
        return buffer;
    }
    void resize(int width,int height) {
        if (width==drawableWidth && height==drawableHeight) {return;}
        drain();
        drawableWidth=width;drawableHeight=height;
        layer->setDrawableSize(CGSize{static_cast<double>(width),static_cast<double>(height)});
        Owner<MTL::TextureDescriptor> descriptor(MTL::TextureDescriptor::alloc()->init());
        descriptor->setTextureType(samples>1?MTL::TextureType2DMultisample:MTL::TextureType2D);
        descriptor->setWidth(static_cast<NS::UInteger>(width));
        descriptor->setHeight(static_cast<NS::UInteger>(height));
        descriptor->setSampleCount(samples);
        descriptor->setStorageMode(MTL::StorageModePrivate);
        descriptor->setUsage(MTL::TextureUsageRenderTarget);
        descriptor->setPixelFormat(MTL::PixelFormatDepth32Float);
        depth.reset(device->newTexture(descriptor.get()));
        if (!depth) {throw std::runtime_error("Metal could not allocate the resized depth buffer");}
        if (samples>1) {
            descriptor->setPixelFormat(MTL::PixelFormatBGRA8Unorm_sRGB);
            multisampleColor.reset(device->newTexture(descriptor.get()));
            if (!multisampleColor) {throw std::runtime_error("Metal could not allocate the resized MSAA buffer");}
        }
    }
    void camera(const RenderFrame& frame,float dt) {
        const auto& car=frame.vehicle;
        const V3 position{static_cast<float>(car.position.x),0.0F,static_cast<float>(car.position.z)};
        const float yaw=static_cast<float>(car.yaw);
        if (!cameraInitialized) {cameraYaw=yaw;}
        const float difference=static_cast<float>(wrapAngle(static_cast<double>(yaw-cameraYaw)));
        cameraYaw+=difference*(1.0F-std::exp(-6.0F*dt));
        const V3 heading{std::sin(cameraYaw),0.0F,std::cos(cameraYaw)};
        V3 desiredEye=position-heading*7.5F+V3{0,3.1F,0};
        V3 desiredTarget=position+heading*2.5F+V3{0,0.6F,0};
        if (cameraMode==1) {desiredEye=position-heading*10.0F+V3{0,4.85F,0};desiredTarget=position+V3{0,0.2F,0};}
        if (cameraMode==2) {
            const V3 exactHeading{std::sin(yaw),0,std::cos(yaw)};
            desiredEye=position+exactHeading*0.72F+V3{0,1.25F,0};
            desiredTarget=desiredEye+exactHeading*15.0F+V3{0,-0.35F,0};
        }
        if (!cameraInitialized || cameraMode==2 || gfx::dot3(desiredTarget-target,desiredTarget-target)>225.0F) {
            eye=desiredEye;target=desiredTarget;cameraInitialized=true;
        } else {
            const float blend=1.0F-std::exp(-10.0F*dt);
            eye=eye+(desiredEye-eye)*blend;target=target+(desiredTarget-target)*blend;
        }
        // Clip the *smoothed* camera boom too, since smoothing can cross a pillar
        // even when both requested camera endpoints lie outside it. All obstacle
        // math lives in the headless library and shares the rendered garage.
        const Vec2 clipped=clipCameraBoom(car.position,{static_cast<double>(eye.x),static_cast<double>(eye.z)},garage,0.30);
        eye.x=static_cast<float>(clipped.x);eye.z=static_cast<float>(clipped.z);
        eye.y=std::max(eye.y,desiredEye.y);
    }
    void effects(const RenderFrame& frame,float dt,Mesh& trackMesh,Mesh& smokeMesh) {
        const auto& car=frame.vehicle;
        const Vec2 f=forward(car.yaw);const Vec2 r=right(car.yaw);
        const std::array<Vec2,2> rear{{car.position+f*(-config.wheelbase*0.5)+r*(-config.track*0.5),
                                     car.position+f*(-config.wheelbase*0.5)+r*(config.track*0.5)}};
        std::array<V3,2> now{{{static_cast<float>(rear[0].x),0.023F,static_cast<float>(rear[0].z)},
                              {static_cast<float>(rear[1].x),0.023F,static_cast<float>(rear[1].z)}}};
        if (!frame.paused && car.tireSqueal>0.20 && length(car.velocity)>2.5) {
            if (trailInitialized) {
                for (std::size_t i=0;i<2;++i) {
                    const V3 delta=now[i]-previousRear[i];
                    const float distance=std::sqrt(gfx::dot3(delta,delta));
                    if (distance>0.085F && distance<2.0F) {
                        const V3 across=gfx::normalize(V3{-delta.z,0,delta.x})*0.115F;
                        tracks.push_back({{previousRear[i]-across,previousRear[i]+across,now[i]+across,now[i]-across},
                                          static_cast<float>(std::clamp(car.tireSqueal*0.5,0.12,0.6))});
                        previousRear[i]=now[i];
                    }
                }
            } else {previousRear=now;trailInitialized=true;}
            if (frame.time-lastTrailTime>0.035 && puffs.size()<150) {
                for (const auto& point:now) {puffs.push_back({point+V3{0,0.16F,0},0.0F,0.17F});}
                lastTrailTime=frame.time;
            }
        } else {trailInitialized=false;}
        while (tracks.size()>1400) {tracks.pop_front();}
        trackMesh.reserve(tracks.size()*6);
        for (const auto& mark:tracks) {
            gfx::quad(trackMesh,mark.points[0],mark.points[1],mark.points[2],mark.points[3],
                      {0.005F,0.009F,0.012F,mark.alpha},1,0,2);
        }
        const V3 toEye=gfx::normalize(eye-target);
        const V3 billboardRight=gfx::normalize(gfx::cross({0,1,0},toEye));
        const V3 billboardUp=gfx::cross(toEye,billboardRight);
        for (auto& puff:puffs) {
            if (!frame.paused) {puff.age+=dt;puff.position.y+=dt*0.48F;puff.size+=dt*0.47F;}
            const float alpha=0.19F*std::clamp(1.0F-puff.age/1.7F,0.0F,1.0F);
            for (int i=0;i<12;++i) {
                const float a=static_cast<float>(i)*2.0F*std::numbers::pi_v<float>/12.0F;
                const float b=static_cast<float>(i+1)*2.0F*std::numbers::pi_v<float>/12.0F;
                const V3 p0=puff.position;
                const V3 p1=p0+(billboardRight*std::cos(a)+billboardUp*std::sin(a))*puff.size;
                const V3 p2=p0+(billboardRight*std::cos(b)+billboardUp*std::sin(b))*puff.size;
                smokeMesh.push_back({{p0.x,p0.y,p0.z,1},{0,1,0,0},{0.38F,0.43F,0.43F,alpha},{1,0,2,0}});
                smokeMesh.push_back({{p1.x,p1.y,p1.z,1},{0,1,0,0},{0.38F,0.43F,0.43F,0},{1,0,2,0}});
                smokeMesh.push_back({{p2.x,p2.y,p2.z,1},{0,1,0,0},{0.38F,0.43F,0.43F,0},{1,0,2,0}});
            }
        }
        std::erase_if(puffs,[](const Puff& puff){return puff.age>1.7F;});
    }
    void drawMesh(MTL::RenderCommandEncoder* encoder,MTL::Buffer* buffer,std::size_t count,const Uniforms& uniforms) {
        if (buffer==nullptr || count==0) {return;}
        encoder->setVertexBuffer(buffer,0,0);
        encoder->setVertexBytes(&uniforms,sizeof(Uniforms),1);
        encoder->setFragmentBytes(&uniforms,sizeof(Uniforms),1);
        encoder->drawPrimitives(MTL::PrimitiveTypeTriangle,NS::UInteger{0},checkedSize(count));
    }
    void saveScreenshot(MTL::Buffer* readback,std::size_t rowBytes) {
        std::ofstream output(screenshotPath,std::ios::binary);
        if (!output) {throw std::runtime_error("Cannot create screenshot: "+screenshotPath);}
        output<<"P6\n"<<drawableWidth<<' '<<drawableHeight<<"\n255\n";
        const auto* bytes=static_cast<const std::uint8_t*>(readback->contents());
        std::vector<char> row(static_cast<std::size_t>(drawableWidth)*3);
        for (int y=0;y<drawableHeight;++y) {
            const std::size_t offset=static_cast<std::size_t>(y)*rowBytes;
            for (int x=0;x<drawableWidth;++x) {
                const std::size_t pixel=static_cast<std::size_t>(x);
                row[pixel*3]=static_cast<char>(bytes[offset+pixel*4+2]);
                row[pixel*3+1]=static_cast<char>(bytes[offset+pixel*4+1]);
                row[pixel*3+2]=static_cast<char>(bytes[offset+pixel*4]);
            }
            output.write(row.data(),static_cast<std::streamsize>(row.size()));
        }
        if (!output) {throw std::runtime_error("Writing screenshot failed: "+screenshotPath);}
        screenshotPath.clear();
    }
    void draw(const RenderFrame& frame) {
        // Releases the autoreleased drawable, encoder, command buffer and descriptors
        // every frame; retained GPU work in the ring survives the pool safely.
        FramePool pool;
        int width=0;int height=0;int logicalWidth=0;int logicalHeight=0;
        SDL_GetWindowSize(window,&logicalWidth,&logicalHeight);
        SDL_Metal_GetDrawableSize(window,&width,&height);
        if (width<=0 || height<=0 || logicalWidth<=0 || logicalHeight<=0 ||
            (SDL_GetWindowFlags(window)&SDL_WINDOW_MINIMIZED)!=0U) {return;}
        resize(width,height);
        auto& slot=frames[frameIndex%frames.size()];
        if (slot.completion) {
            slot.completion->waitUntilCompleted();
            if (slot.completion->status()==MTL::CommandBufferStatusError) {
                throw std::runtime_error("Metal GPU command failed: "+metalError(slot.completion->error()));
            }
            slot.completion.reset();
        }
        auto* drawable=layer->nextDrawable();
        if (drawable==nullptr) {return;}
        const float dt=static_cast<float>(std::clamp(frame.time-lastTime,0.0,0.1));
        lastTime=frame.time;
        camera(frame,dt);
        Mesh trackMesh;Mesh smokeMesh;
        effects(frame,dt,trackMesh,smokeMesh);
        const Mesh hud=gfx::makeHud(frame,static_cast<float>(logicalWidth),static_cast<float>(logicalHeight),cameraMode);
        slot.hud.upload(device.get(),hud);slot.tracks.upload(device.get(),trackMesh);slot.smoke.upload(device.get(),smokeMesh);
        auto* command=queue->commandBuffer();
        if (command==nullptr) {throw std::runtime_error("Metal command buffer allocation failed");}
        Owner<MTL::RenderPassDescriptor> pass(MTL::RenderPassDescriptor::alloc()->init());
        auto* color=pass->colorAttachments()->object(0);
        color->setTexture(samples>1?multisampleColor.get():drawable->texture());
        if (samples>1) {color->setResolveTexture(drawable->texture());}
        color->setLoadAction(MTL::LoadActionClear);
        color->setStoreAction(samples>1?MTL::StoreActionMultisampleResolve:MTL::StoreActionStore);
        color->setClearColor(MTL::ClearColor{0.018,0.030,0.048,1.0});
        pass->depthAttachment()->setTexture(depth.get());
        pass->depthAttachment()->setLoadAction(MTL::LoadActionClear);
        pass->depthAttachment()->setStoreAction(MTL::StoreActionDontCare);
        pass->depthAttachment()->setClearDepth(1.0);
        auto* encoder=command->renderCommandEncoder(pass.get());
        if (encoder==nullptr) {throw std::runtime_error("Metal render encoder allocation failed");}
        encoder->setViewport(MTL::Viewport{0,0,static_cast<double>(width),static_cast<double>(height),0,1});
        encoder->setCullMode(MTL::CullModeNone);
        encoder->setFrontFacingWinding(MTL::WindingCounterClockwise);
        encoder->setDepthStencilState(opaqueDepth.get());
        encoder->setRenderPipelineState(opaquePipeline.get());
        const float fov=(cameraMode==1?80.0F:66.0F)*std::numbers::pi_v<float>/180.0F;
        const auto& car=frame.vehicle;
        const V3 position{static_cast<float>(car.position.x),0,static_cast<float>(car.position.z)};
        const float yaw=static_cast<float>(car.yaw);
        Uniforms uniforms{gfx::perspective(fov,static_cast<float>(width)/static_cast<float>(height),0.08F,220.0F)*
                              gfx::lookAt(eye,target,{0,1,0}),gfx::identity(),
                          {eye.x,eye.y,eye.z,static_cast<float>(frame.time)},
                          {position.x,0,position.z,yaw},{std::sin(yaw),0,std::cos(yaw),0}};
        drawMesh(encoder,garageBuffer.get(),garageCount,uniforms);
        encoder->setRenderPipelineState(transparentPipeline.get());
        encoder->setDepthStencilState(transparentDepth.get());
        drawMesh(encoder,slot.tracks.buffer.get(),trackMesh.size(),uniforms);
        const Mat4 carBase=gfx::translation(position)*gfx::rotationY(yaw);
        uniforms.model=carBase;
        drawMesh(encoder,shadowBuffer.get(),shadowCount,uniforms);
        encoder->setRenderPipelineState(opaquePipeline.get());
        encoder->setDepthStencilState(opaqueDepth.get());
        uniforms.model=carBase*gfx::translation({0,0.48F,0})*
            gfx::rotationX(static_cast<float>(car.pitch))*gfx::rotationZ(static_cast<float>(car.roll))*
            gfx::translation({0,-0.48F,0});
        drawMesh(encoder,carBuffer.get(),carCount,uniforms);
        for (std::size_t wheel=0;wheel<4;++wheel) {
            const float side=(wheel%2==0)?-1.0F:1.0F;
            const float axle=wheel<2?1.0F:-1.0F;
            const float steer=wheel<2?static_cast<float>(car.steering):0.0F;
            uniforms.model=carBase*gfx::translation({side*0.81F,0.32F,axle*static_cast<float>(config.wheelbase*0.5)})*
                           gfx::rotationY(steer)*gfx::rotationX(static_cast<float>(car.wheelAngle[wheel]));
            drawMesh(encoder,wheelBuffer.get(),wheelCount,uniforms);
        }
        uniforms.model=gfx::identity();
        encoder->setRenderPipelineState(transparentPipeline.get());
        encoder->setDepthStencilState(transparentDepth.get());
        drawMesh(encoder,slot.smoke.buffer.get(),smokeMesh.size(),uniforms);
        encoder->setRenderPipelineState(hudPipeline.get());
        encoder->setDepthStencilState(hudDepth.get());
        uniforms.viewProjection=gfx::orthographic(static_cast<float>(logicalWidth),static_cast<float>(logicalHeight));
        drawMesh(encoder,slot.hud.buffer.get(),hud.size(),uniforms);
        encoder->endEncoding();
        Owner<MTL::Buffer> screenshot;
        std::size_t rowBytes=0;
        if (!screenshotPath.empty()) {
            rowBytes=(static_cast<std::size_t>(width)*4+255U)&~std::size_t{255};
            screenshot.reset(device->newBuffer(checkedSize(rowBytes*static_cast<std::size_t>(height)),MTL::ResourceStorageModeShared));
            if (!screenshot) {throw std::runtime_error("Screenshot staging buffer allocation failed");}
            auto* blit=command->blitCommandEncoder();
            if (blit==nullptr) {throw std::runtime_error("Screenshot blit encoder allocation failed");}
            blit->copyFromTexture(drawable->texture(),0,0,MTL::Origin{0,0,0},
                MTL::Size{static_cast<NS::UInteger>(width),static_cast<NS::UInteger>(height),1},
                screenshot.get(),0,checkedSize(rowBytes),checkedSize(rowBytes*static_cast<std::size_t>(height)));
            blit->endEncoding();
        }
        // Retain before this frame's pool drains; wait on a slot before overwriting its CPU buffers.
        slot.completion.reset(command->retain());
        command->presentDrawable(drawable);
        command->commit();
        if (screenshot) {
            command->waitUntilCompleted();
            if (command->status()==MTL::CommandBufferStatusError) {
                throw std::runtime_error("Screenshot GPU work failed: "+metalError(command->error()));
            }
            saveScreenshot(screenshot.get(),rowBytes);
        }
        ++frameIndex;
    }
};

Renderer::Renderer(SDL_Window* window,const Garage& garage,const VehicleConfig& config)
    : impl_(std::make_unique<Impl>(window,garage,config)) {}
Renderer::~Renderer() = default;
void Renderer::draw(const RenderFrame& frame) {impl_->draw(frame);}
void Renderer::cycleCamera() {impl_->cameraMode=(impl_->cameraMode+1)%3;impl_->cameraInitialized=false;}
void Renderer::resetCamera() {
    impl_->cameraInitialized=false;impl_->trailInitialized=false;impl_->tracks.clear();impl_->puffs.clear();
}
void Renderer::requestScreenshot(std::string path) {impl_->screenshotPath=std::move(path);}
} // namespace drift
