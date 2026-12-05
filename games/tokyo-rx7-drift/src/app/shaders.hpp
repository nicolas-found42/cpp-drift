#pragma once

#include <string>
#include <string_view>

namespace rx7::app {

// Split into <= 3500-byte chunks to avoid ISO C++ -Woverlength-strings under -Wpedantic -Werror.
[[nodiscard]] inline std::string buildMetalShaderSource() {
  constexpr std::string_view kPart1 = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
  float4x4 viewProj;
  float4 cameraPos;      // xyz = eye, w = time
  float4 carPosDir;      // xz = car pos, y = brakeGlow, w = headlightOn
  float4 carForward;     // xyz = car forward, w = speedNorm
  float4 fogColor;       // rgb = fog color, w = fogDensity
};

struct ObjectUniforms {
  float4x4 model;
  float4 tint;           // rgb = tint multiplier, w = emissive boost
};

struct Vertex3DIn {
  float3 position [[attribute(0)]];
  float3 normal   [[attribute(1)]];
  float4 color    [[attribute(2)]]; // rgb = albedo, a = materialTag (0=concrete, 1=carPaint, 2=emissive, 3=floor, 4=marking/skid)
};

struct Vertex3DOut {
  float4 clipPos [[position]];
  float3 worldPos;
  float3 worldNormal;
  float4 color;
};

vertex Vertex3DOut vertexMain3D(Vertex3DIn in [[stage_in]],
                                constant FrameUniforms& frame [[buffer(1)]],
                                constant ObjectUniforms& obj [[buffer(2)]]) {
  Vertex3DOut out;
  float4 wp = obj.model * float4(in.position, 1.0);
  out.clipPos = frame.viewProj * wp;
  out.worldPos = wp.xyz;
  float3x3 normalMat = float3x3(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);
  out.worldNormal = normalize(normalMat * in.normal);
  out.color = float4(in.color.rgb * obj.tint.rgb, in.color.a);
  return out;
}
)MSL";

  constexpr std::string_view kPart2 = R"MSL(
fragment float4 fragmentMain3D(Vertex3DOut in [[stage_in]],
                               constant FrameUniforms& frame [[buffer(1)]],
                               constant ObjectUniforms& obj [[buffer(2)]]) {
  float3 N = normalize(in.worldNormal);
  float3 V = normalize(frame.cameraPos.xyz - in.worldPos);
  float3 albedo = in.color.rgb;
  float matTag = in.color.a;

  // Emissive surfaces (fluorescent strips, headlights, brake lights)
  if (matTag > 1.5 && matTag < 2.5) {
    float boost = 1.0 + obj.tint.w;
    float3 em = pow(clamp(albedo * boost, 0.0, 1.0), float3(1.0 / 2.2));
    return float4(em, 1.0);
  }

  // Procedural epoxy-concrete floor tile micro-pattern for strong speed sense
  if (matTag > 2.5 && matTag < 3.5) {
    float2 tile = abs(fract(in.worldPos.xz * 0.25) - 0.5);
    float seam = smoothstep(0.475, 0.495, max(tile.x, tile.y));
    float micro = 0.94 + 0.06 * sin(in.worldPos.x * 1.7) * cos(in.worldPos.z * 1.7);
    albedo = mix(albedo * micro, albedo * 0.68, seam * 0.65);
  }

  // Periodic Tokyo garage ceiling fluorescent light grid (12 m x 14 m bays)
  float2 cellPos = float2(round(in.worldPos.x / 12.0) * 12.0,
                          round(in.worldPos.z / 14.0) * 14.0);
  float3 lightPos = float3(cellPos.x, 4.95, cellPos.y);
  float3 toLight = lightPos - in.worldPos;
  float distSq = dot(toLight, toLight) + 1.5;
  float3 L = normalize(toLight);
  float atten = 28.0 / distSq;

  float ndotl = max(dot(N, L), 0.0);
  float3 H = normalize(L + V);
  float specPow = (matTag > 0.5 && matTag < 1.5) ? 72.0 : ((matTag > 2.5 && matTag < 3.5) ? 28.0 : 12.0);
  float specStrength = (matTag > 0.5 && matTag < 1.5) ? 0.85 : ((matTag > 2.5 && matTag < 3.5) ? 0.35 : 0.08);
  float spec = pow(max(dot(N, H), 0.0), specPow) * specStrength;

  // Ambient + overhead cool-white fluorescent illumination
  float3 ambient = albedo * float3(0.16, 0.18, 0.22);
  float3 lit = ambient + (albedo * ndotl + float3(0.92, 0.96, 1.0) * spec) * atten;

  // RX-7 forward headlight cone cast onto floor & pillars
  float3 carOrigin = float3(frame.carPosDir.x, 0.65, frame.carPosDir.z);
  float3 carFwd = normalize(frame.carForward.xyz);
  float3 fromCar = in.worldPos - carOrigin;
  float carDist = length(fromCar);
  float3 dirCar = fromCar / max(carDist, 0.001);
  float cone = smoothstep(0.68, 0.94, dot(dirCar, carFwd));
  float headAtten = cone * (22.0 / (carDist * carDist + 4.0));
  lit += albedo * float3(1.0, 0.96, 0.86) * headAtten * max(dot(N, -dirCar), 0.18);

  // Subtle red rear taillight/brake glow on garage floor behind RX-7
  float rearCone = smoothstep(0.35, 0.85, dot(dirCar, -carFwd));
  float brakeMult = 0.35 + 1.45 * frame.carPosDir.y;
  float rearAtten = rearCone * (5.5 * brakeMult / (carDist * carDist + 2.0));
  lit += albedo * float3(1.0, 0.12, 0.08) * rearAtten;

  // Atmospheric underground garage haze
  float viewDist = length(frame.cameraPos.xyz - in.worldPos);
  float fog = 1.0 - exp(-viewDist * frame.fogColor.w);
  float3 finalLinear = mix(lit, frame.fogColor.rgb, clamp(fog, 0.0, 0.88));
  float3 toneMapped = finalLinear / (finalLinear + float3(0.85));
  float3 srgb = pow(clamp(toneMapped, 0.0, 1.0), float3(1.0 / 2.2));

  // Skid marks / floor markings alpha
  float outAlpha = (matTag > 3.5) ? clamp(obj.tint.w, 0.0, 1.0) : 1.0;
  return float4(srgb, outAlpha);
}
)MSL";

  constexpr std::string_view kPart3 = R"MSL(
struct Vertex2DIn {
  float2 position [[attribute(0)]]; // NDC [-1, +1]
  float4 color    [[attribute(1)]]; // sRGB RGBA
};

struct Vertex2DOut {
  float4 clipPos [[position]];
  float4 color;
};

vertex Vertex2DOut vertexMain2D(Vertex2DIn in [[stage_in]]) {
  Vertex2DOut out;
  out.clipPos = float4(in.position, 0.0, 1.0);
  out.color = in.color;
  return out;
}

fragment float4 fragmentMain2D(Vertex2DOut in [[stage_in]]) {
  return in.color;
}
)MSL";

  std::string out;
  out.reserve(kPart1.size() + kPart2.size() + kPart3.size() + 8);
  out.append(kPart1);
  out.append(kPart2);
  out.append(kPart3);
  return out;
}

}  // namespace rx7::app
