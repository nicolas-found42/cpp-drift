// shaders.hpp — Metal Shading Language source, compiled at runtime with newLibrary(source:).
// No .metallib, no textures: concrete, paint wear, hazard stripes, environment reflections,
// smoke and contact shadows are all procedural.
#pragma once

namespace gfx {

inline constexpr const char* kShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Vertex {
    packed_float3 pos;
    packed_float3 nrm;
    packed_float3 col;
    float mat;
};

struct FrameUniforms {
    float4x4 view_proj;
    float4 camera_pos;   // xyz, w = time (s)
    float4 fog;          // rgb fog colour, a = density
    float4 head_pos;     // xyz headlight origin (nose), w = headlights on
    float4 head_dir;     // xyz forward, w = tail offset (m)
    float4 params;       // x = light count, y = brake glow, z = flicker, w = exposure
    float4 lights[16];   // xyz position, w = intensity
};

struct ObjectUniforms {
    float4x4 model;
    float4 tint;         // rgb multiplier (opaque mats), a = alpha multiplier (decals)
};

struct VOut {
    float4 position [[position]];
    float3 world;
    float3 normal;
    float3 color;
    float mat [[flat]];
    float alpha_scale [[flat]];
};

vertex VOut scene_vs(uint vid [[vertex_id]],
                     const device Vertex* verts [[buffer(0)]],
                     constant FrameUniforms& fu [[buffer(1)]],
                     constant ObjectUniforms& ou [[buffer(2)]]) {
    const device Vertex& v = verts[vid];
    const float4 wp = ou.model * float4(float3(v.pos), 1.0);
    VOut o;
    o.position = fu.view_proj * wp;
    o.world = wp.xyz;
    o.normal = (ou.model * float4(float3(v.nrm), 0.0)).xyz;
    const bool packed_uv = v.mat > 9.5 && v.mat < 12.5;  // skid / shadow / smoke carry uv in colour
    o.color = packed_uv ? float3(v.col) : float3(v.col) * ou.tint.rgb;
    o.mat = v.mat;
    o.alpha_scale = ou.tint.a;
    return o;
}

float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(float2 p) {
    const float2 i = floor(p);
    const float2 f = fract(p);
    const float a = hash21(i);
    const float b = hash21(i + float2(1.0, 0.0));
    const float c = hash21(i + float2(0.0, 1.0));
    const float d = hash21(i + float2(1.0, 1.0));
    const float2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(float2 p) {
    float s = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        s += a * vnoise(p);
        p = p * 2.03 + float2(17.1, 9.7);
        a *= 0.5;
    }
    return s;
}

// Fake reflection of the garage: dim walls, bright fluorescent tubes on the ceiling grid.
float3 environment(float3 R, float3 P) {
    float3 col = mix(float3(0.030, 0.032, 0.036), float3(0.10, 0.105, 0.11), smoothstep(-0.25, 0.35, R.y));
    if (R.y > 0.03) {
        const float t = (2.72 - P.y) / R.y;
        const float2 hit = P.xz + R.xz * t;
        const float cx = fract((hit.x + 36.0) / 8.0 + 0.5) - 0.5;
        const float cz = fract((hit.y - 9.25) / 9.75 + 0.5) - 0.5;
        const float tube = (1.0 - smoothstep(0.070, 0.080, abs(cx))) *
                           (1.0 - smoothstep(0.004, 0.011, abs(cz)));
        col += float3(2.4, 2.35, 2.2) * tube * smoothstep(0.03, 0.25, R.y) * (1.0 - smoothstep(25.0, 45.0, t));
    }
    return col;
}

float3 tonemap_aces(float3 c) {
    return saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14));
}

fragment float4 scene_fs(VOut in [[stage_in]],
                         constant FrameUniforms& fu [[buffer(1)]]) {
    const int m = int(in.mat + 0.5);
    const float3 P = in.world;
    const float dist = length(fu.camera_pos.xyz - P);
    const float3 V = (fu.camera_pos.xyz - P) / max(dist, 1e-4);
    const float time = fu.camera_pos.w;
    const float exposure = fu.params.w;

    // ---- translucent decals (blend pipeline) -----------------------------------------------
    if (m == 11) {  // contact shadow: soft rounded rectangle, uv in colour.rg
        const float2 q = abs(in.color.xy) - float2(0.62, 0.42);
        const float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        const float a = (1.0 - smoothstep(-0.30, 0.38, d)) * 0.78 * in.alpha_scale;
        return float4(0.0, 0.0, 0.0, a);
    }
    if (m == 10) {  // skid mark: colour.x = across (-1..1), colour.z = alpha
        const float edge = 1.0 - smoothstep(0.55, 1.0, abs(in.color.x));
        const float grain = 0.7 + 0.3 * vnoise(P.xz * 11.0);
        return float4(0.012, 0.012, 0.013, saturate(in.color.z * edge * grain * in.alpha_scale));
    }
    if (m == 12) {  // tyre smoke billboard: uv in colour.rg, alpha in colour.b
        const float r = length(in.color.xy);
        const float puff = 1.0 - smoothstep(0.15, 1.0, r);
        const float n = 0.65 + 0.35 * vnoise(in.color.xy * 2.5 + float2(time * 0.4, P.y));
        const float fogf = 1.0 - exp(-fu.fog.a * dist);
        float3 c = mix(float3(0.55, 0.56, 0.60) * exposure, fu.fog.rgb, fogf);
        c = tonemap_aces(c);
        return float4(c, saturate(puff * n * in.color.z * in.alpha_scale));
    }

    float3 N = normalize(in.normal);
    if (dot(N, V) < 0.0) N = -N;  // geometry is double-sided; light the side we see
    float3 base = in.color;
    float3 emissive = float3(0.0);
    float spec_strength = 0.08;
    float shininess = 16.0;
    float reflectivity = 0.0;

    if (m == 1 || m == 9) {  // concrete slab / worn floor paint
        const float n1 = fbm(P.xz * 0.35);
        const float n2 = vnoise(P.xz * 3.1);
        const float stain = smoothstep(0.58, 0.78, fbm(P.xz * 0.11 + float2(7.3, 1.9)));
        float tone = 0.78 + 0.34 * n1 + 0.12 * (n2 - 0.5);
        if (m == 9) {
            const float wear = smoothstep(0.25, 0.55, vnoise(P.xz * 7.0) * 0.6 + n1 * 0.6);
            base = mix(float3(0.42, 0.42, 0.41) * tone, base, 0.35 + 0.65 * wear);
        } else {
            base *= tone;
        }
        base *= 1.0 - 0.45 * stain;
        spec_strength = 0.18 + 0.75 * stain;  // oil-polished patches pick up the tubes
        shininess = 70.0;
        reflectivity = 0.10 * stain;
    } else if (m == 2) {  // hazard stripes
        const float s = fract((P.x + P.y + P.z) * 2.2);
        base = s < 0.5 ? float3(0.85, 0.62, 0.06) : float3(0.025, 0.025, 0.025);
        base *= 0.85 + 0.15 * vnoise(P.xy * 8.0 + P.zz);
        spec_strength = 0.15;
    } else if (m == 3) {
        emissive = base * 2.4;
    } else if (m == 13) {
        emissive = base * 2.4 * fu.params.z;
    } else if (m == 8) {  // tail lamp: dim tail light, bright when braking
        emissive = base * (0.45 + 2.2 * fu.params.y);
    } else if (m == 4) {  // car paint with clear coat
        spec_strength = 1.1;
        shininess = 110.0;
        reflectivity = 0.9;
    } else if (m == 5) {  // glass
        spec_strength = 1.6;
        shininess = 180.0;
        reflectivity = 1.4;
    } else if (m == 6) {
        spec_strength = 0.12;
        shininess = 10.0;
    } else if (m == 7) {
        spec_strength = 0.9;
        shininess = 60.0;
        reflectivity = 0.6;
    } else if (m == 14) {
        spec_strength = 0.2;
        shininess = 24.0;
    }

    float3 color;
    if (m == 3 || m == 13 || m == 8) {
        color = emissive;
    } else {
        // Hemispheric ambient plus a cheap height-based occlusion near the slab.
        const float3 hemi = mix(float3(0.050, 0.052, 0.058), float3(0.115, 0.118, 0.125), N.y * 0.5 + 0.5);
        const float occl = (N.y > 0.7) ? 1.0 : mix(0.55, 1.0, smoothstep(0.0, 0.9, P.y));
        float3 diffuse = hemi * occl;
        float3 spec = float3(0.0);
        const float3 tube_color = float3(1.0, 0.97, 0.90);
        const int count = int(fu.params.x);
        for (int i = 0; i < count; ++i) {
            const float3 Lv = fu.lights[i].xyz - P;
            const float d2 = dot(Lv, Lv);
            const float d = sqrt(d2);
            const float3 L = Lv / max(d, 1e-4);
            const float emit = 0.25 + 0.75 * saturate(L.y);  // fixtures throw light downward
            const float atten = fu.lights[i].w * emit / (1.0 + 0.11 * d2) * (1.0 - smoothstep(15.0, 24.0, d));
            const float ndl = saturate(dot(N, L));
            diffuse += tube_color * ndl * atten;
            const float3 H = normalize(L + V);
            spec += tube_color * pow(saturate(dot(N, H)), shininess) * atten * step(0.0, ndl - 1e-3);
        }
        // Headlight spot (pop-ups up) and brake-light glow behind the car.
        if (fu.head_pos.w > 0.5) {
            const float3 Lv = fu.head_pos.xyz - P;
            const float d = length(Lv);
            const float3 L = Lv / max(d, 1e-4);
            const float cone = smoothstep(0.80, 0.94, dot(-L, normalize(fu.head_dir.xyz)));
            const float a = 22.0 * cone / (1.0 + 0.06 * d * d);
            diffuse += float3(1.0, 0.95, 0.82) * saturate(dot(N, L)) * a;
            spec += float3(1.0, 0.95, 0.82) * pow(saturate(dot(N, normalize(L + V))), shininess) * a * 0.5;
        }
        if (fu.params.y > 0.01) {
            const float3 tail = fu.head_pos.xyz - normalize(fu.head_dir.xyz) * fu.head_dir.w + float3(0.0, 0.3, 0.0);
            const float3 Lv = tail - P;
            const float d2 = dot(Lv, Lv);
            const float3 L = Lv * rsqrt(max(d2, 1e-6));
            diffuse += float3(1.0, 0.05, 0.03) * saturate(dot(N, L)) * (1.4 * fu.params.y / (1.0 + 2.5 * d2));
        }
        const float fresnel = pow(1.0 - saturate(dot(N, V)), 5.0);
        const float3 R = reflect(-V, N);
        const float3 refl = environment(R, P) * reflectivity * (0.06 + 0.94 * fresnel);
        color = base * diffuse + spec * spec_strength + refl;
    }

    // Exponential distance fog (the far end of the level fades into gloom), then exposure and
    // a filmic curve. The drawable is BGRA8Unorm_sRGB, so output stays linear.
    const float fogf = 1.0 - exp(-fu.fog.a * dist);
    color = mix(color, fu.fog.rgb, fogf);
    color = tonemap_aces(color * exposure);
    color += (hash21(in.position.xy + fract(time)) - 0.5) / 255.0;  // dither away banding
    return float4(color, 1.0);
}

// ------------------------------------------------------------------------------------------
// HUD: screen-space quads in drawable pixels, colours given in sRGB.
// ------------------------------------------------------------------------------------------
struct HudVertex {
    packed_float2 pos;
    packed_float4 col;
};

struct HudUniforms {
    float2 viewport;
    float2 pad;
};

struct HudOut {
    float4 position [[position]];
    float4 col;
};

vertex HudOut hud_vs(uint vid [[vertex_id]],
                     const device HudVertex* verts [[buffer(0)]],
                     constant HudUniforms& u [[buffer(1)]]) {
    const float2 p = float2(verts[vid].pos);
    const float4 c = float4(verts[vid].col);
    HudOut o;
    o.position = float4(p.x / u.viewport.x * 2.0 - 1.0, 1.0 - p.y / u.viewport.y * 2.0, 0.0, 1.0);
    o.col = float4(pow(c.rgb, float3(2.2)), c.a);
    return o;
}

fragment float4 hud_fs(HudOut in [[stage_in]]) {
    return in.col;
}
)MSL";

}  // namespace gfx
