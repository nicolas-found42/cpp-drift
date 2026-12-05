#pragma once

namespace drift::visual {
// Compiled at runtime. No .metal source file, build-time metallib, textures or fonts.
inline constexpr const char* shaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Vertex { float position[3]; float normal[3]; float color[4]; float surface[2]; };
struct Uniforms { float4x4 viewProjection; float4 eyeTime; float4 carPosition; float4 carForwardBrake; };
struct Varying {
    float4 position [[position]];
    float3 world;
    float3 normal;
    float4 color;
    float2 surface;
};
vertex Varying sceneVertex(uint id [[vertex_id]], const device Vertex* vertices [[buffer(0)]],
                           constant Uniforms& uniforms [[buffer(1)]]) {
    const Vertex v = vertices[id];
    Varying result;
    result.world = float3(v.position[0],v.position[1],v.position[2]);
    result.position = uniforms.viewProjection * float4(result.world,1.0);
    result.normal = float3(v.normal[0],v.normal[1],v.normal[2]);
    result.color = float4(v.color[0],v.color[1],v.color[2],v.color[3]);
    result.surface = float2(v.surface[0],v.surface[1]);
    return result;
}
float3 illuminate(float3 lightPosition, float3 lightColor, float3 world,
                  float3 normal, float3 view, float3 base, float roughness) {
    const float3 delta = lightPosition-world;
    const float d2 = max(dot(delta,delta),0.05);
    const float3 l = delta*rsqrt(d2);
    const float ndl = max(dot(normal,l),0.0);
    const float3 halfway = normalize(l+view+float3(0.00001));
    const float power = mix(145.0,8.0,roughness);
    const float specular = pow(max(dot(normal,halfway),0.0),power)*(1.0-roughness)*1.6;
    return (base*ndl+specular)*lightColor*(2.0/(1.0+d2*0.10));
}
fragment float4 sceneFragment(Varying in [[stage_in]],
                              constant Uniforms& uniforms [[buffer(1)]]) {
    float3 normal = normalize(in.normal);
    const float3 view = normalize(uniforms.eyeTime.xyz-in.world);
    // All meshes are closed solids except explicitly two-sided signs/markings.
    if(dot(normal,view)<0.0) normal=-normal;
    float3 base = in.color.rgb;
    const float roughness = in.surface.x;
    const bool floorSurface = in.world.y<0.04 && abs(normal.y)>0.95;
    if(floorSurface) {
        const float grains = sin(in.world.x*9.31)*sin(in.world.z*7.17);
        const float attenuation = 1.0/(1.0+length(fwidth(in.world.xz))*20.0);
        base *= 0.96+0.04*grains*attenuation;
    }
    float3 color = base*float3(0.16,0.20,0.25);
    const float nearestX = clamp(round((in.world.x-2.2)/12.0),-3.0,3.0);
    for(int ix=-1;ix<=1;++ix) {
        const float x = clamp(nearestX+float(ix),-3.0,3.0)*12.0+2.2;
        for(int iz=0;iz<4;++iz) {
            const float z = iz==0?-23.0:(iz==1?-8.0:(iz==2?8.0:23.0));
            const float3 lamp = int(abs(round((x-2.2)/12.0)))%2==0?
                float3(0.53,0.76,1.0):float3(1.0,0.69,0.38);
            color += illuminate(float3(x,6.03,z),lamp,in.world,normal,view,base,roughness);
        }
    }
    // Procedural headlights; no projected texture is needed.
    const float3 headOrigin = uniforms.carPosition.xyz+uniforms.carForwardBrake.xyz*1.55+float3(0,0.63,0);
    const float3 toSurface = in.world-headOrigin;
    const float lightDistance = length(toSurface);
    const float3 lightDirection = normalize(uniforms.carForwardBrake.xyz+float3(0,-0.095,0));
    const float cone = smoothstep(0.86,0.975,dot(normalize(toSurface+float3(0.0001)),lightDirection));
    color += base*float3(0.68,0.83,1.0)*cone*max(dot(normal,-normalize(toSurface+float3(0.0001))),0.0)
             *9.0/(1.0+lightDistance*lightDistance*0.055);
    if(floorSurface) {
        // Stable, analytical overhead-light reflections on the polished concrete.
        const float3 reflected = reflect(-view,normal);
        if(reflected.y>0.035) {
            const float2 roof = in.world.xz+reflected.xz*((6.0-in.world.y)/reflected.y);
            const float stripeX = abs(roof.x-(round((roof.x-2.2)/12.0)*12.0+2.2));
            const float stripeZ = min(min(abs(roof.y-8.0),abs(roof.y+8.0)),
                                      min(abs(roof.y-23.0),abs(roof.y+23.0)));
            const float aa = clamp(length(fwidth(roof)),0.06,2.0);
            const float strip = (1.0-smoothstep(1.6-aa,1.9+aa,stripeX)) *
                                (1.0-smoothstep(0.15,0.40+aa,stripeZ));
            const float fresnel = 0.05+0.25*pow(1.0-max(dot(normal,view),0.0),4.0);
            color += float3(0.45,0.69,0.78)*strip*fresnel;
        }
    }
    color += base*in.surface.y;
    const float fog = 1.0-exp(-length(uniforms.eyeTime.xyz-in.world)*0.011);
    color = mix(color,float3(0.045,0.069,0.098),fog);
    color = color/(color+float3(0.68));
    return float4(color,in.color.a);
}
struct HudVarying { float4 position [[position]]; float4 color; };
vertex HudVarying hudVertex(uint id [[vertex_id]],const device Vertex* vertices [[buffer(0)]]) {
    const Vertex v=vertices[id];
    return {float4(v.position[0],v.position[1],0.0,1.0),float4(v.color[0],v.color[1],v.color[2],v.color[3])};
}
fragment float4 hudFragment(HudVarying in [[stage_in]]) { return in.color; }
)MSL";
} // namespace drift::visual
