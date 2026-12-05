#pragma once

// Runtime-compiled MSL. No .metallib, no external shader files.
inline constexpr const char* kMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VIn {
  float3 pos   [[attribute(0)]];
  float3 nrm   [[attribute(1)]];
  float3 col   [[attribute(2)]];
  float  emis  [[attribute(3)]];
  float  alpha [[attribute(4)]];
};
struct Uniforms {
  float4x4 viewProj;
  float4x4 model;
  float4 tint;      // rgb multiplier, a = alpha multiplier
  float4 mat;       // x=spec strength, y=shininess, z=emissive boost, w=unlit flag
  float4 camPos;
  float4 fog;       // x=density, yzw=color
};
struct Light {
  float4 posRadius;
  float4 color;
};
struct VOut {
  float4 position [[position]];
  float3 worldPos;
  float3 nrm;
  float3 col;
  float  emis;
  float  alpha;
};

vertex VOut vmain(VIn in [[stage_in]], constant Uniforms& u [[buffer(1)]]) {
  float4 wp = u.model * float4(in.pos, 1.0);
  VOut o;
  o.position = u.viewProj * wp;
  o.worldPos = wp.xyz;
  o.nrm = normalize((u.model * float4(in.nrm, 0.0)).xyz);
  o.col = in.col * u.tint.rgb;
  o.emis = in.emis * u.mat.z;
  o.alpha = in.alpha * u.tint.a;
  return o;
}

fragment float4 fmain(VOut in [[stage_in]],
                      constant Uniforms& u [[buffer(1)]],
                      constant Light* lights [[buffer(0)]],
                      constant uint& lightCount [[buffer(2)]]) {
  float3 base = in.col;
  if (u.mat.w > 0.5) {
    return float4(base, in.alpha); // unlit: HUD, skids, blob shadow
  }
  float3 n = normalize(in.nrm);
  float3 v = normalize(u.camPos.xyz - in.worldPos);
  float3 amb = mix(float3(0.10, 0.11, 0.14), float3(0.22, 0.23, 0.26),
                   n.y * 0.5 + 0.5) * base;
  float3 acc = amb;
  for (uint i = 0; i < lightCount; ++i) {
    float3 d = lights[i].posRadius.xyz - in.worldPos;
    float dist = length(d);
    float3 ld = d / max(dist, 1e-4);
    float fall = pow(saturate(1.0 - pow(dist / lights[i].posRadius.w, 4.0)), 2.0);
    float att = fall / (1.0 + 0.06 * dist * dist);
    float nd = max(dot(n, ld), 0.0);
    float3 h = normalize(ld + v);
    float spec = pow(max(dot(n, h), 0.0), u.mat.y) * u.mat.x * step(0.001, nd);
    acc += (base * nd + float3(spec)) * lights[i].color.rgb * att;
  }
  acc += base * in.emis;
  float fogF = 1.0 - exp(-u.fog.x * length(u.camPos.xyz - in.worldPos));
  acc = mix(acc, u.fog.yzw, fogF);
  return float4(acc, in.alpha);
}
)MSL";
