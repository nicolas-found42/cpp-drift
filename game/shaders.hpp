// shaders.hpp — Metal Shading Language source, compiled at runtime with newLibrary(source:).
// No .metallib, no textures: concrete, paint wear, hazard stripes, tube area lights,
// dual-lobe clearcoat automotive paint, analytical garage AO, smoke and shadows are procedural.
#pragma once

namespace gfx {

inline constexpr const char* kMetalSceneVertex = R"MSL(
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
    float4 head_pos;     // xyz headlight origin (nose), w = headlights open/on (0..1)
    float4 head_dir;     // xyz forward, w = tail offset (m)
    float4 params;       // x = light count, y = brake glow (0..1), z = flicker, w = exposure
    float4 extra;        // x = reverse glow (0..1), y = open air (0/1), z = floor_y (m), w = ceiling_h (m)
    float4 paint_color;  // rgb linear body paint base, w = base metallic (0..1)
    float4 lights[20];   // xyz position, w = intensity
    float4 light_colors[20];  // rgb tint per light, w unused
};

struct ObjectUniforms {
    float4x4 model;
    float4 tint;         // rgb multiplier (opaque mats), a = alpha multiplier (decals)
};

struct VOut {
    float4 position [[position]];
    float3 world;
    float3 local_pos;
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
    o.local_pos = float3(v.pos);
    o.normal = (ou.model * float4(float3(v.nrm), 0.0)).xyz;
    // skid / shadow / smoke / exhaust flame carry uv in colour
    const bool packed_uv = (v.mat > 9.5 && v.mat < 12.5) || (v.mat > 20.5 && v.mat < 21.5);
    o.color = packed_uv ? float3(v.col) : float3(v.col) * ou.tint.rgb;
    o.mat = v.mat;
    o.alpha_scale = ou.tint.a;
    return o;
}

)MSL";

inline constexpr const char* kSceneLighting = R"SHADER(
RX7_CONSTANT float kPi = 3.14159265359;

float hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(float2 p) {
    RX7_LOCAL float2 i = floor(p);
    RX7_LOCAL float2 f = fract(p);
    RX7_LOCAL float a = hash21(i);
    RX7_LOCAL float b = hash21(i + float2(1.0, 0.0));
    RX7_LOCAL float c = hash21(i + float2(0.0, 1.0));
    RX7_LOCAL float d = hash21(i + float2(1.0, 1.0));
    RX7_LOCAL float2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Octave-clamped FBM: fades sub-pixel octaves toward 0.5 to prevent distance shimmer.
float fbm_filtered(float2 p, float footprint) {
    float s = 0.0;
    float a = 0.5;
    float freq = 1.0;
    for (int i = 0; i < 4; ++i) {
        RX7_LOCAL float w = 1.0 - smoothstep(0.25, 0.75, footprint * freq);
        s += a * mix(0.5, vnoise(p), w);
        p = p * 2.03 + float2(17.1, 9.7);
        freq *= 2.03;
        a *= 0.5;
    }
    return s;
}

// Analytic box-filtered periodic pulse of duty cycle `duty` in (0, 1).
float filtered_pulse(float p, float duty) {
    RX7_LOCAL float w = max(fwidth(p), 1e-5);
    RX7_LOCAL float a = p + 0.5 * w;
    RX7_LOCAL float b = p - 0.5 * w;
    RX7_LOCAL float inv_d = 1.0 / duty;
    RX7_LOCAL float i = (floor(a) + min(fract(a) * inv_d, 1.0)
                   - floor(b) - min(fract(b) * inv_d, 1.0)) / (inv_d * w);
    return saturate(i);
}

// One structural column seen in a reflection. The pillar grid is the built one: rows at z = -13.5
// and +13.5 with columns at x = -30 + 12k, plus the island spine at z = 0 with x = -24 + 12k.
// A ray that crosses the row plane inside a column's silhouette is occluded by it.
void pillar_row(float3 P, float3 R, float zc, float spacing, float origin, float blur_floor,
                RX7_REF(float, t_hit), RX7_REF(float3, col)) {
    if (abs(R.z) < 2e-3) return;
    RX7_LOCAL float t = (zc - P.z) / R.z;
    if (t <= 1e-3 || t >= t_hit) return;
    RX7_LOCAL float hx = P.x + R.x * t;
    RX7_LOCAL float hy = P.y + R.y * t;
    if (hy < -0.05 || hy > 3.2) return;
    RX7_LOCAL float px = clamp(round((hx - origin) / spacing) * spacing + origin, -30.0, 30.0);
    RX7_LOCAL float half_w = 0.45 * (1.0 + abs(R.x / R.z));
    RX7_LOCAL float blur = max(t * blur_floor, 0.006);
    RX7_LOCAL float m = 1.0 - smoothstep(half_w - blur, half_w + blur, abs(hx - px));
    if (m <= 0.002) return;

    // Bare concrete column, hazard wrap to 1.2 m (stripes settle to their mean at distance), and the
    // blue level plate above.
    float3 c = float3(0.070, 0.073, 0.080);
    float stripe = step(0.5, fract((hx + hy + zc) * 2.2));
    stripe = mix(stripe, 0.5, smoothstep(0.015, 0.09, blur));
    c = mix(c, mix(float3(0.016, 0.017, 0.020), float3(0.62, 0.42, 0.030), stripe),
            1.0 - smoothstep(1.18, 1.22, hy));
    c = mix(c, float3(0.018, 0.042, 0.140), smoothstep(1.90, 1.94, hy) * (1.0 - smoothstep(2.44, 2.48, hy)));
    col = mix(col, c, m);
    t_hit = t;
}

// The roof deck as a reflection sees it: night sky graded from the city glow at the horizon, the
// tower ring with its lit windows, the parapet with its red/white band, and the dry deck. Like the
// room, every feature widens with the pixel's footprint instead of aliasing.
float3 environment_open(float3 R, float3 P, float fp) {
    RX7_LOCAL float3 horizon = float3(0.088, 0.066, 0.092);
    RX7_LOCAL float3 zenith = float3(0.007, 0.009, 0.022);
    float3 col = mix(horizon, zenith, sqrt(saturate(R.y * 1.6)));
    float t_best = 1e9;

    // Skyline: one tower per 12 degrees of azimuth, 148-196 m out, 18-88 m tall.
    if (R.y > -0.25) {
        RX7_LOCAL float az = atan2(R.z, R.x);
        RX7_LOCAL float cell = floor(az * (30.0 / (2.0 * kPi)));
        RX7_LOCAL float h = 18.0 + 62.0 * hash21(float2(cell, 3.1)) * hash21(float2(cell, 7.7));
        RX7_LOCAL float top = h / (148.0 + 48.0 * hash21(float2(cell, 1.3)));
        RX7_LOCAL float edge = max(fp, 0.002);
        RX7_LOCAL float m = 1.0 - smoothstep(top - edge, top + edge, R.y / max(length(R.xz), 1e-3));
        if (m > 0.002) {
            RX7_LOCAL float2 g = float2(az * 520.0, R.y * 260.0);
            RX7_LOCAL float lit = step(0.66, hash21(floor(g)));
            RX7_LOCAL float blur = saturate(fp * 400.0);
            RX7_LOCAL float win = mix(lit, 0.34, blur);
            RX7_LOCAL float3 c = float3(0.012, 0.013, 0.018) + float3(0.34, 0.27, 0.17) * win * 0.6;
            col = mix(col, c, m);
        }
    }

    // Parapets (x = +-50, z = +-44), 1.1 m high, coping on top, red/white band at 0.44-0.66 m.
    {
        RX7_LOCAL float tx = (50.0 - abs(P.x)) / max(abs(R.x), 1e-4);
        RX7_LOCAL float tz = (44.0 - abs(P.z)) / max(abs(R.z), 1e-4);
        RX7_LOCAL float t = min(tx, tz);
        RX7_LOCAL float hy = P.y + R.y * t;
        if (hy > 0.0 && hy < 1.2) {
            RX7_LOCAL float w = 0.010 + t * fp;
            RX7_LOCAL float s = tx < tz ? P.z + R.z * t : P.x + R.x * t;
            RX7_LOCAL float k = fract((s + 100.0) * 0.125);
            RX7_LOCAL float red = mix(step(0.5, k), 0.5, saturate(t * fp * 2.0));
            RX7_LOCAL float band = smoothstep(0.44 - w, 0.44 + w, hy) * (1.0 - smoothstep(0.66 - w, 0.66 + w, hy));
            float3 c = float3(0.050, 0.052, 0.056);
            c = mix(c, mix(float3(0.16, 0.16, 0.15), float3(0.12, 0.018, 0.018), red), band);
            c = mix(c, float3(0.070, 0.072, 0.075), smoothstep(1.1 - w, 1.1 + w, hy));
            col = c;
            t_best = t;
        }
    }

    // Deck: dry broom-finished concrete under the lamps.
    if (R.y < -2.5e-3) {
        RX7_LOCAL float t = -P.y / R.y;
        if (t < t_best) col = float3(0.036, 0.037, 0.040);
    }
    return col;
}

// The room as a reflection sees it: concrete floor with its lane paint, the ceiling slab and its
// beams, the twin-tube troffers at their built coordinates, the dadoed perimeter walls and the
// pillar grid. Distances are real, so a highlight in the paint lands on the fixture that made it,
// and every feature is widened by the pixel's footprint at that depth instead of aliasing.
float3 environment(float3 R, float3 P_world, float perceptual_roughness, bool open_air,
                   float floor_y, float ceil_h) {
    // Shift into active-floor local height so reflections work on every floor of the tower.
    RX7_LOCAL float3 P = float3(P_world.x, P_world.y - floor_y, P_world.z);
    // Angular size of one pixel, plus the blur the surface's own lobe adds to the image. A GGX lobe
    // is about alpha = roughness^2 wide, not roughness, and getting that wrong smears every fixture
    // into one continuous ribbon.
    RX7_LOCAL float fp = 0.5 * length(fwidth(R)) + 1.5 * perceptual_roughness * perceptual_roughness;
    if (open_air) return environment_open(R, P, fp);

    float3 col = float3(0.017, 0.019, 0.023);
    float t_best = 1e9;

    // ---- perimeter walls (x = +-50, z = +-44): grey field, teal dado, amber stripe, sign band ----
    {
        RX7_LOCAL float tx = (50.0 - abs(P.x)) / max(abs(R.x), 1e-4);
        RX7_LOCAL float tz = (44.0 - abs(P.z)) / max(abs(R.z), 1e-4);
        RX7_LOCAL float t = min(tx, tz);
        RX7_LOCAL float hy = P.y + R.y * t;
        if (hy > 0.0 && hy < ceil_h) {
            // A band 10 cm tall seen from 30 m is a couple of pixels; widen it with the footprint so
            // the dado does not strobe as the camera moves.
            RX7_LOCAL float w = 0.010 + t * fp;
            float3 c = float3(0.052, 0.055, 0.060);
            c = mix(c, float3(0.010, 0.028, 0.034), 1.0 - smoothstep(1.09 - w, 1.09 + w, hy));
            c = mix(c, float3(0.190, 0.125, 0.010),
                    smoothstep(1.09 - w, 1.09 + w, hy) * (1.0 - smoothstep(1.17 - w, 1.17 + w, hy)));
            c = mix(c, float3(0.012, 0.014, 0.017),
                    smoothstep(1.47 - w, 1.47 + w, hy) * (1.0 - smoothstep(2.11 - w, 2.11 + w, hy)));
            col = c;
            t_best = t;
        }
    }

    // ---- ceiling: slab, cross beams, soffits on the pillar rows, tube troffers ----
    if (R.y > 2.5e-3) {
        RX7_LOCAL float tube_h = max(ceil_h - 0.47, 2.73);
        RX7_LOCAL float t = (tube_h - P.y) / R.y;
        if (t > 0.0 && t < t_best) {
            RX7_LOCAL float2 hit = P.xz + R.xz * t;
            RX7_LOCAL float blur = max(t * fp, 0.004);
            float3 c = mix(float3(0.014, 0.016, 0.019), float3(0.023, 0.024, 0.026),
                           saturate(blur * 2.5));
            RX7_LOCAL float beam_x = abs(hit.x - round(hit.x / 6.0) * 6.0);
            RX7_LOCAL float beam_z = abs(hit.y - round(hit.y / 13.5) * 13.5);
            RX7_LOCAL float m_x = 1.0 - smoothstep(0.20 - blur, 0.24 + blur, beam_x);
            RX7_LOCAL float m_z = 1.0 - smoothstep(0.23 - blur, 0.27 + blur, beam_z);
            c = mix(c, float3(0.042, 0.044, 0.050), saturate(max(m_x, m_z)));

            RX7_LOCAL float lx = clamp(round(hit.x / 8.0), -9.0, 9.0) * 8.0;
            RX7_LOCAL float az = abs(hit.y);
            RX7_LOCAL float row = abs(az - 9.25) < abs(az - 19.0) ? 9.25 : (abs(az - 19.0) < abs(az - 38.0) ? 19.0 : 48.0);
            RX7_LOCAL float dx = max(abs(hit.x - lx) - 0.595, 0.0);
            RX7_LOCAL float dy = abs(abs(az - row) - 0.048);
            RX7_LOCAL float d_tube = length(float2(dx, dy));
            RX7_LOCAL float lit = 1.0 - smoothstep(0.017, 0.017 + blur + 0.030, d_tube);
            RX7_LOCAL float pan = (1.0 - smoothstep(0.60, 0.635 + blur, max(abs(hit.x - lx) - 0.595, 0.0)))
                            * (1.0 - smoothstep(0.070, 0.105 + blur, abs(az - row)));
            RX7_LOCAL float fade = 1.0 - smoothstep(26.0, 46.0, t);
            c = mix(c, float3(0.46, 0.47, 0.49), pan * 0.75 * fade);
            RX7_LOCAL float tube_energy = saturate(2.0 * 0.017 / (0.017 + blur));
            c += float3(7.6, 7.9, 8.1) * (lit * fade) * tube_energy;
            col = c;
            t_best = t;
        }
    }

    // ---- floor: epoxy slab, 0.15 m yellow spine line, white stall edges ----
    if (R.y < -2.5e-3) {
        RX7_LOCAL float t = -P.y / R.y;
        if (t > 0.0 && t < t_best) {
            RX7_LOCAL float2 hit = P.xz + R.xz * t;
            RX7_LOCAL float blur = max(t * fp, 0.004);
            float3 c = float3(0.028, 0.031, 0.035);
            RX7_LOCAL float lane = 1.0 - smoothstep(0.075, 0.075 + blur + 0.012, abs(hit.y));
            c = mix(c, float3(0.235, 0.175, 0.030), lane * 0.9 * saturate(2.0 * 0.075 / (0.075 + blur)));
            RX7_LOCAL float stall_x = abs(hit.x - round(hit.x / 2.5) * 2.5);
            RX7_LOCAL float stall = (1.0 - smoothstep(0.030, 0.030 + blur + 0.008, stall_x))
                              * smoothstep(4.9, 5.1, abs(hit.y)) * (1.0 - smoothstep(20.0, 22.0, abs(hit.y)));
            c = mix(c, float3(0.180, 0.180, 0.165), stall * 0.55 * saturate(2.0 * 0.030 / (0.030 + blur)));
            col = c;
            t_best = t;
        }
    }

    // ---- the column grid, when one stands between the panel and the wall ----
    pillar_row(P, R, -13.5, 12.0, -30.0, fp, t_best, col);
    pillar_row(P, R, 0.0, 12.0, -24.0, fp, t_best, col);
    pillar_row(P, R, 13.5, 12.0, -30.0, fp, t_best, col);
    return col;
}

// Analytical self-occlusion for the FD3S body in car-local space (grounds wing, arches & rocker).
float fd3s_car_ao(float3 p, float3 N) {
    float ao = 1.0;
    RX7_LOCAL float az = abs(p.z);
    // 1) Under-wing shadow cast softly onto the rear decklid beneath the wing blade.
    if (p.x < -1.68 && p.y > 0.78 && p.y < 0.97 && az < 0.66) {
        RX7_LOCAL float wx = 1.0 - smoothstep(0.06, 0.22, abs(p.x + 1.93));
        RX7_LOCAL float wz = 1.0 - smoothstep(0.50, 0.66, az);
        RX7_LOCAL float wy = smoothstep(0.78, 0.86, p.y) * (1.0 - smoothstep(0.91, 0.96, p.y));
        ao *= 1.0 - 0.44 * wx * wz * wy * saturate(N.y * 0.8 + 0.2);
    }
    // 2) Wheel-arch cavity & rolled fender-lip return darkening around all 4 wheel wells.
    RX7_LOCAL float d_af = length(p.xy - float2(1.2125, 0.320));
    RX7_LOCAL float d_ar = length(p.xy - float2(-1.2125, 0.320));
    RX7_LOCAL float d_arch = min(d_af, d_ar);
    RX7_LOCAL float arch_in = (1.0 - smoothstep(0.345, 0.395, d_arch)) * (1.0 - smoothstep(0.81, 0.865, az));
    ao *= 1.0 - 0.58 * arch_in;
    // 3) Soft lower rocker undercut & tucked bumper apron bounce darkening.
    ao *= mix(0.62, 1.0, smoothstep(0.12, 0.34, p.y));
    return ao;
}

// Khronos PBR Neutral tone mapper (zero hue shift on saturated Vintage Red & brake lamps).
float3 tonemap_pbr_neutral(float3 color) {
    RX7_LOCAL float start_compression = 0.8 - 0.04;
    RX7_LOCAL float desaturation = 0.15;
    RX7_LOCAL float x = min(color.r, min(color.g, color.b));
    RX7_LOCAL float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    RX7_LOCAL float peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) return saturate(color);
    RX7_LOCAL float d = 1.0 - start_compression;
    RX7_LOCAL float new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;
    RX7_LOCAL float g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return saturate(mix(color, float3(new_peak), g));
}

// IEC 61966-2-1 sRGB helpers for accurate 1-LSB sRGB-space dithering.
float3 linear_to_srgb(float3 c) {
    RX7_LOCAL float3 lo = c * 12.92;
    RX7_LOCAL float3 hi = 1.055 * pow(max(c, float3(0.0)), float3(1.0 / 2.4)) - 0.055;
    return select(hi, lo, RX7_LESS_EQUAL(c, float3(0.0031308)));
}

float3 srgb_to_linear(float3 c) {
    RX7_LOCAL float3 lo = c / 12.92;
    RX7_LOCAL float3 hi = pow(max((c + 0.055) / 1.055, float3(0.0)), float3(2.4));
    return select(hi, lo, RX7_LESS_EQUAL(c, float3(0.04045)));
}

// Filament GGX microfacet functions.
float d_ggx(float ndh, float a) {
    RX7_LOCAL float a2 = a * a;
    RX7_LOCAL float denom = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * denom * denom, 1e-6);
}

float v_smith_ggx_correlated(float ndv, float ndl, float a) {
    RX7_LOCAL float a2 = a * a;
    RX7_LOCAL float gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
    RX7_LOCAL float gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

float3 f_schlick(float u, float3 f0) {
    RX7_LOCAL float f = pow(saturate(1.0 - u), 5.0);
    return f0 + (1.0 - f0) * f;
}

float f_schlick_scalar(float u, float f0) {
    return f0 + (1.0 - f0) * pow(saturate(1.0 - u), 5.0);
}

// Closed-form analytical crevice AO for the multi-story parking structure.
float garage_ao(float3 P, float3 N, bool open_air, float floor_y, float ceil_h) {
    if (abs(P.x) > 51.0 || abs(P.z) > 45.0) return 1.0;  // surrounding city skyline
    RX7_LOCAL float d_wall = min(min(P.x + 50.0, 50.0 - P.x), min(P.z + 44.0, 44.0 - P.z));
    RX7_LOCAL float local_y = P.y - floor_y;
    RX7_LOCAL float d_floor = max(local_y, 0.0);
    if (open_air) {
        float ao = mix(0.52, 1.0, smoothstep(0.0, 1.0, max(d_wall, d_floor)));
        if (N.y < 0.65) ao *= mix(0.70, 1.0, smoothstep(0.0, 0.6, d_floor));
        return ao;
    }
    RX7_LOCAL float d_ceil = max(ceil_h - local_y, 0.0);
    float ao = 1.0;
    ao *= mix(0.46, 1.0, smoothstep(0.0, 1.25, max(d_wall, d_floor)));
    ao *= mix(0.55, 1.0, smoothstep(0.0, 0.95, max(d_wall, d_ceil)));
    if (N.y < 0.65 && N.y > -0.65) {
        // Vertical faces darken gently near floor and ceiling slab.
        ao *= mix(0.58, 1.0, smoothstep(0.0, 0.75, d_floor));
        ao *= mix(0.68, 1.0, smoothstep(0.0, 0.55, d_ceil));
    }
    return ao;
}

// Karis 2013 UE4 representative-point tube light (1.2 m fluorescent along X, r = 0.06 m).
void eval_tube_light(float3 P, float3 N, float3 V, float3 R,
                     float3 light_center, float intensity, float3 light_color,
                     float3 c_diff, float3 f0, float alpha, float clearcoat, float cc_alpha,
                     RX7_REF(float3, accum_diff), RX7_REF(float3, accum_spec)) {
    RX7_LOCAL float3 L_center = light_center - P;
    // Triangle inequality: 0.5 * (|L0| + |L1|) >= |L_center|, so > 24.5^2 always early-outs.
    if (dot(L_center, L_center) > 600.25) return;
    RX7_LOCAL float3 L0 = light_center + float3(-0.60, 0.0, 0.0) - P;
    RX7_LOCAL float3 L1 = light_center + float3(0.60, 0.0, 0.0) - P;
    RX7_LOCAL float d0 = length(L0);
    RX7_LOCAL float d1 = length(L1);
    RX7_LOCAL float d_mid = 0.5 * (d0 + d1);
    if (d_mid > 24.5) return;

    RX7_LOCAL float window = 1.0 - smoothstep(15.5, 24.0, d_mid);
    RX7_LOCAL float3 L_mid = 0.5 * (L0 + L1);
    RX7_LOCAL float3 L_mid_n = L_mid / max(length(L_mid), 1e-4);
    // Industrial reflector troffers direct light mostly downward, with soft side spill.
    RX7_LOCAL float troffer = 0.30 + 0.70 * saturate(L_mid_n.y);

    // Line-segment diffuse irradiance (Karis Eq. 15-16).
    RX7_LOCAL float ndl0 = dot(N, L0) / max(d0, 1e-4);
    RX7_LOCAL float ndl1 = dot(N, L1) / max(d1, 1e-4);
    RX7_LOCAL float e_diff = 2.0 * saturate(0.5 * (ndl0 + ndl1)) /
                         max(d0 * d1 + dot(L0, L1) + 2.2, 1.0);
    RX7_LOCAL float3 rad = light_color * (intensity * troffer * window);
    accum_diff += (c_diff / kPi) * rad * e_diff;

    // Representative point on the tube segment closest to reflection ray R (Karis v2 Eq. 19 + 11).
    RX7_LOCAL float3 Ld = L1 - L0;
    RX7_LOCAL float r_dot_l0 = dot(R, L0);
    RX7_LOCAL float r_dot_ld = dot(R, Ld);
    RX7_LOCAL float l0_dot_ld = dot(L0, Ld);
    RX7_LOCAL float ld_len2 = dot(Ld, Ld);
    RX7_LOCAL float denom = max(ld_len2 - r_dot_ld * r_dot_ld, 1e-4);
    RX7_LOCAL float t = saturate((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom);
    RX7_LOCAL float3 L_seg = L0 + t * Ld;

    // Tube radius shift toward ray R (v2 sign-corrected: (L.r)*r - L).
    RX7_LOCAL float tube_r = 0.06;
    RX7_LOCAL float3 center_to_ray = dot(L_seg, R) * R - L_seg;
    RX7_LOCAL float ctr_len = length(center_to_ray);
    RX7_LOCAL float3 L_rep = L_seg + center_to_ray * saturate(tube_r / max(ctr_len, 1e-4));

    RX7_LOCAL float d_rep = max(length(L_rep), 0.15);
    RX7_LOCAL float3 L = L_rep / d_rep;
    RX7_LOCAL float ndl = saturate(dot(N, L));
    if (ndl <= 1e-4) return;

    RX7_LOCAL float ndv = max(dot(N, V), 1e-4);
    RX7_LOCAL float3 H = normalize(L + V);
    RX7_LOCAL float ndh = saturate(dot(N, H));
    RX7_LOCAL float ldh = max(dot(L, H), 1e-4);

    // Distance attenuation + roughness-widening energy normalization (Karis Eq. 10/14).
    RX7_LOCAL float atten = 1.0 / (d_rep * d_rep + 1.4);
    RX7_LOCAL float a_prime = saturate(alpha + tube_r / (3.0 * d_rep));
    RX7_LOCAL float norm_base = (alpha / a_prime) * (alpha / a_prime);
    RX7_LOCAL float D = d_ggx(ndh, a_prime);
    RX7_LOCAL float Vis = v_smith_ggx_correlated(ndv, ndl, alpha);
    RX7_LOCAL float3 F = f_schlick(ldh, f0);
    float3 spec_lobe = (D * Vis * norm_base) * F;

    if (clearcoat > 0.001) {
        RX7_LOCAL float cc_a_prime = saturate(cc_alpha + tube_r / (3.0 * d_rep));
        RX7_LOCAL float cc_norm = (cc_alpha / cc_a_prime) * (cc_alpha / cc_a_prime);
        RX7_LOCAL float Dc = d_ggx(ndh, cc_a_prime);
        RX7_LOCAL float Vc = 0.25 / max(ldh * ldh, 1e-3);
        RX7_LOCAL float Fc = f_schlick_scalar(ldh, 0.04) * clearcoat;
        spec_lobe = spec_lobe * (1.0 - Fc) + float3(Dc * Vc * Fc * cc_norm);
    }

    accum_spec += spec_lobe * rad * (atten * ndl * 0.95);
}

float4 shade_scene(VOut surface, RX7_FRAME(fu)) {
    RX7_LOCAL int m = int(surface.mat + 0.5);
    RX7_LOCAL float3 P = surface.world;
    RX7_LOCAL float dist = length(fu.camera_pos.xyz - P);
    RX7_LOCAL float3 V = (fu.camera_pos.xyz - P) / max(dist, 1e-4);
    RX7_LOCAL float time = fu.camera_pos.w;
    RX7_LOCAL float exposure = fu.params.w;
    RX7_LOCAL bool open_air = fu.extra.y > 0.5;
    RX7_LOCAL float floor_y = fu.extra.z;
    RX7_LOCAL float ceil_h = max(fu.extra.w, 3.2);

    // ---- translucent decals (blend pipeline) -----------------------------------------------
    if (m == 11) {  // multi-lobe car underbody + 4-tire contact shadow (uv in colour.rg)
        RX7_LOCAL float2 uv = surface.color.xy;
        // Wide ambient penumbra + tight deep sill core matching 4.285 x 1.760 m on 5.0 x 2.6 m quad.
        RX7_LOCAL float2 q_wide = abs(uv) - float2(0.76, 0.56);
        RX7_LOCAL float d_wide = length(max(q_wide, 0.0)) + min(max(q_wide.x, q_wide.y), 0.0);
        RX7_LOCAL float a_wide = (1.0 - smoothstep(-0.10, 0.34, d_wide)) * 0.52;

        RX7_LOCAL float2 q_core = abs(uv) - float2(0.72, 0.52);
        RX7_LOCAL float d_core = length(max(q_core, 0.0)) + min(max(q_core.x, q_core.y), 0.0);
        RX7_LOCAL float a_core = (1.0 - smoothstep(-0.05, 0.13, d_core)) * 0.70;

        // The loaded tyre's footprint: 195 mm across the tread and 73 mm fore-aft at 2.2 bar
        // (Spirit R kerb weight, 50:50, 320 kg a corner), inside a load halo. Without this the car
        // reads as hovering a few millimetres above the floor.
        RX7_LOCAL float2 dp = (abs(uv) - float2(0.485, 0.5615)) / float2(0.0146, 0.0750);
        RX7_LOCAL float r_tire = length(dp);
        RX7_LOCAL float a_patch = (1.0 - smoothstep(0.55, 1.10, r_tire)) * 0.94;
        RX7_LOCAL float a_halo = (1.0 - smoothstep(0.40, 2.30, r_tire)) * 0.34;

        RX7_LOCAL float a = min(1.0 - (1.0 - a_wide) * (1.0 - a_core) * (1.0 - a_patch) * (1.0 - a_halo),
                            0.96) * surface.alpha_scale;
        return float4(0.0, 0.0, 0.0, a);
    }
    if (m == 10) {  // skid mark: colour.x = across (-1..1), colour.z = alpha
        RX7_LOCAL float edge = 1.0 - smoothstep(0.52, 1.0, abs(surface.color.x));
        RX7_LOCAL float grain = 0.72 + 0.28 * vnoise(P.xz * 12.0);
        return float4(0.008, 0.009, 0.010, saturate(surface.color.z * edge * grain * surface.alpha_scale));
    }
    if (m == 12) {  // tyre smoke billboard: uv in colour.rg, alpha in colour.b
        RX7_LOCAL float r = length(surface.color.xy);
        RX7_LOCAL float puff = 1.0 - smoothstep(0.15, 1.0, r);
        RX7_LOCAL float n = 0.65 + 0.35 * vnoise(surface.color.xy * 2.5 + float2(time * 0.4, P.y));
        RX7_LOCAL float floor_fade = smoothstep(0.0, 0.40, P.y - floor_y);
        RX7_LOCAL float fogf = 1.0 - exp(-fu.fog.a * dist);
        float3 c = mix(float3(0.40, 0.43, 0.47) * exposure, fu.fog.rgb, fogf);
        c = tonemap_pbr_neutral(c);
        return float4(c, saturate(puff * n * floor_fade * surface.color.z * surface.alpha_scale));
    }
    if (m == 21) {  // exhaust flame billboard: uv in colour.rg, heat in colour.b
        RX7_LOCAL float r = length(surface.color.xy);
        RX7_LOCAL float core = 1.0 - smoothstep(0.0, 0.55, r);
        RX7_LOCAL float glow = 1.0 - smoothstep(0.15, 1.0, r);
        RX7_LOCAL float n = 0.70 + 0.30 * vnoise(surface.color.xy * 3.0 + float2(time * 31.0, P.x * 9.0));
        RX7_LOCAL float h = sqrt(saturate(surface.color.z));
        RX7_LOCAL float3 c = mix(float3(1.0, 0.42, 0.06), float3(1.0, 0.93, 0.72), core * h);
        return float4(c, saturate(glow * n * h * 2.4 * surface.alpha_scale));
    }

    float3 N = normalize(surface.normal);
    if (dot(N, V) < 0.0) N = -N;  // geometry is double-sided; light the side we see
    RX7_LOCAL float ndv = max(dot(N, V), 1e-4);

    float3 base = surface.color;
    float3 emissive = float3(0.0);
    float metallic = 0.0;
    float roughness = 0.78;
    float clearcoat = 0.0;
    float cc_roughness = 0.08;
    float env_scale = 0.35;
    float out_alpha = surface.alpha_scale;
    bool is_garage = false;
    bool pure_emissive = false;

    float car_ao_mul = 1.0;
    float direct_ao = 1.0;

    if (m == 1 || m == 9) {  // epoxy-sealed concrete slab / worn floor paint
        is_garage = true;
        RX7_LOCAL float fp = max(length(fwidth(P.xz)), 1e-4);
        RX7_LOCAL float n1 = fbm_filtered(P.xz * 0.32, fp * 0.32);
        RX7_LOCAL float n2 = mix(0.5, vnoise(P.xz * 2.8), 1.0 - smoothstep(0.25, 0.85, fp * 2.8));
        // The roof deck is dry (its grip is uniform in physics too): no damp sheen patches.
        RX7_LOCAL float puddle = open_air ? 0.0
            : smoothstep(0.50, 0.82, fbm_filtered(P.xz * 0.12 + float2(7.3, 1.9), fp * 0.12));
        RX7_LOCAL float tone = 0.84 + 0.32 * n1 + 0.10 * (n2 - 0.5);
        // Analytic X + Z 6 m x 6 m sawn expansion joints (zero shimmer at grazing angles).
        RX7_LOCAL float jx = filtered_pulse(P.x / 6.0 + 0.5, 0.007);
        RX7_LOCAL float jz = filtered_pulse(P.z / 6.0 + 0.5, 0.007);
        RX7_LOCAL float joint = max(jx, jz);
        if (m == 9) {
            RX7_LOCAL float wear = smoothstep(0.22, 0.58, n2 * 0.55 + n1 * 0.55);
            base = mix(float3(0.145, 0.152, 0.162) * tone, base, 0.48 + 0.52 * wear);
            roughness = mix(0.60, 0.32, puddle * 0.6);
        } else {
            base *= tone;
            base *= 1.0 - 0.46 * joint;
            roughness = mix(0.56, 0.22, puddle);
        }
        base *= 1.0 - 0.26 * puddle;
        env_scale = mix(0.26, 0.62, puddle);
    } else if (m == 19) {  // flush galvanized drainage trench grate (JIS A 5372)
        is_garage = true;
        RX7_LOCAL float bar_z = filtered_pulse(P.z * 28.0, 0.38);
        RX7_LOCAL float bar_x = filtered_pulse(P.x * 12.0, 0.22);
        RX7_LOCAL float metal_mask = max(bar_z, bar_x);
        base = mix(float3(0.012, 0.014, 0.016), float3(0.46, 0.49, 0.52), metal_mask);
        metallic = mix(0.0, 0.88, metal_mask);
        roughness = mix(0.90, 0.34, metal_mask);
        env_scale = mix(0.05, 0.85, metal_mask);
    } else if (m == 2) {  // antialiased diagonal pillar hazard stripes
        is_garage = true;
        RX7_LOCAL float stripe = filtered_pulse((P.x + P.y + P.z) * 2.2, 0.5);
        RX7_LOCAL float fp = max(length(fwidth(P.xy + P.zz)), 1e-4);
        RX7_LOCAL float scuff = 0.84 + 0.16 * mix(0.5, vnoise(P.xy * 7.5 + P.zz), 1.0 - smoothstep(0.25, 0.8, fp * 7.5));
        RX7_LOCAL float bumper_rub = 1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.18, abs(P.y - 0.48)));
        base = mix(float3(0.018, 0.019, 0.022), float3(0.84, 0.58, 0.045), stripe) * scuff * bumper_rub;
        roughness = mix(0.75, 0.52, stripe);
        env_scale = 0.25;
    } else if (m == 0) {  // painted concrete walls, pillars, ceiling beams, signs
        is_garage = true;
        RX7_LOCAL float fp = max(length(fwidth(P.xy + P.zy)), 1e-4);
        RX7_LOCAL float grain = 0.92 + 0.16 * fbm_filtered(P.xy * 0.45 + P.zy * 0.35, fp * 0.45);
        base *= grain;
        roughness = 0.82;
        env_scale = 0.15;
    } else if (m == 3) {  // always-on emissive (fluorescent tubes, exit signs)
        emissive = base * 2.2;
        pure_emissive = true;
    } else if (m == 13) {  // flickering tube #13 (warmer failing ballast tint)
        RX7_LOCAL float fl = fu.params.z;
        emissive = mix(base * float3(1.0, 0.88, 0.72), base, fl) * (2.2 * fl);
        pure_emissive = true;
    } else if (m == 8) {  // smoked kouki tail lamps (y >= 0.55) + ruby rear side markers (y < 0.55)
        RX7_LOCAL float hl = fu.head_pos.w;
        if (surface.local_pos.y < 0.55) {
            // 1995 rear quarter ruby-red prismatic side-marker reflector with tapered black rubber
            // perimeter gasket and recessed mounting screw eyelets (`rx7_95_189.jpg`).
            RX7_LOCAL float lx = surface.local_pos.x;
            RX7_LOCAL float ly = surface.local_pos.y;
            RX7_LOCAL float y_top = 0.4825 - 0.022 * (lx + 1.7845);
            RX7_LOCAL float y_bot = 0.445 + 0.014 * (1.0 - smoothstep(-1.853, -1.730, lx));
            RX7_LOCAL float y_mid = 0.5 * (y_top + y_bot);
            RX7_LOCAL float y_hlf = max(0.5 * (y_top - y_bot), 0.008);
            RX7_LOCAL float ux = (lx + 1.7845) / 0.0685;
            RX7_LOCAL float uy = (ly - y_mid) / y_hlf;
            RX7_LOCAL float rim_d = length(float2(max(0.0, abs(ux) - 0.68) / 0.32, uy));
            RX7_LOCAL float gasket = smoothstep(0.76, 0.92, max(abs(uy), rim_d));
            RX7_LOCAL float screw_l = 1.0 - smoothstep(0.0030, 0.0052, length(float2(lx + 1.832, ly - (y_mid + 0.001))));
            RX7_LOCAL float screw_r = 1.0 - smoothstep(0.0030, 0.0052, length(float2(lx + 1.735, ly - (y_mid - 0.001))));
            RX7_LOCAL float screw = max(screw_l, screw_r);
            RX7_LOCAL float fp_m = max(length(fwidth(surface.local_pos.xy * 560.0)), 1e-3);
            RX7_LOCAL float prism = mix(
                0.5,
                0.5 + 0.5 * sin((lx + ly) * 560.0) * cos((lx - ly) * 560.0),
                1.0 - smoothstep(0.25, 0.85, fp_m));
            RX7_LOCAL float3 ruby_raw = mix(float3(0.32, 0.010, 0.006), float3(0.96, 0.036, 0.012),
                                            0.28 + 0.72 * prism);
            RX7_LOCAL float3 ruby = mix(ruby_raw, float3(0.04, 0.02, 0.02), screw * 0.78);
            base = mix(ruby, float3(0.012, 0.013, 0.015), gasket);
            metallic = mix(0.30, 0.0, gasket);
            roughness = mix(0.060, 0.58, gasket);
            clearcoat = 1.0 - gasket;
            cc_roughness = 0.028;
            env_scale = mix(1.60, 0.20, gasket);
            emissive = float3(0.92, 0.014, 0.005) * (0.28 * hl * (1.0 - gasket) * (1.0 - 0.7 * screw));
        } else {
            RX7_LOCAL float brk = fu.params.y;
            RX7_LOCAL float az = abs(surface.local_pos.z);
            // Nearest of the round lamps measured from the baked cluster (kTailLampY/Z/R).
            int near = 0;
            for (int i = 1; i < kTailLampCount; ++i) {
                if (length(float2(az - kTailLampZ[i], surface.local_pos.y - kTailLampY[i])) <
                    length(float2(az - kTailLampZ[near], surface.local_pos.y - kTailLampY[near]))) {
                    near = i;
                }
            }
            RX7_LOCAL float2 d = float2(az - kTailLampZ[near], surface.local_pos.y - kTailLampY[near]);
            RX7_LOCAL float r_m = length(d) / kTailLampR[near];
            // Fine 4.2 mm rectangular pillow-grid + concentric Kouki Fresnel rings (`rx7_95_196.jpg`).
            RX7_LOCAL float fp_p = max(length(fwidth(d * 235.0)), 1e-3);
            RX7_LOCAL float grid_w = 1.0 - smoothstep(0.25, 0.85, fp_p);
            RX7_LOCAL float pillow =
                mix(0.76, 0.48 + 0.52 * (0.5 + 0.5 * cos(d.x * 1450.0)) * (0.5 + 0.5 * cos(d.y * 1450.0)),
                    grid_w);
            RX7_LOCAL float rings = mix(0.92, 0.82 + 0.18 * cos(r_m * 28.0), grid_w);
            RX7_LOCAL float disc = 1.0 - smoothstep(0.84, 0.97, r_m);
            RX7_LOCAL float rim = smoothstep(0.82, 0.96, r_m) * (1.0 - smoothstep(0.97, 1.08, r_m));
            RX7_LOCAL float core = 0.62 + 0.38 * (1.0 - smoothstep(0.0, 0.85, r_m));

            // Smoked surround with vivid cherry-red round optics; pure spectral red emissive stays
            // saturated crimson (never desaturating to salmon-pink under PBR Neutral tonemapping).
            base = mix(float3(0.0065, 0.0045, 0.0048),
                       float3(0.24, 0.0085, 0.0058) * pillow * rings, disc);
            roughness = mix(0.038, 0.064, disc);
            clearcoat = 1.0;
            cc_roughness = 0.028;
            env_scale = mix(1.90, 1.35, disc);
            RX7_LOCAL float3 ruby_run = float3(0.92, 0.0020, 0.0008);
            RX7_LOCAL float3 crimson_brk = float3(1.0, 0.0012, 0.0004);
            RX7_LOCAL float3 lamp_col = mix(ruby_run, crimson_brk, brk);
            RX7_LOCAL float drive = 0.05 + 0.34 * hl + 1.38 * brk;
            emissive = lamp_col * (disc * (0.64 + 0.36 * pillow) * rings * core * drive +
                                   rim * (0.04 * hl + 0.24 * brk));
        }
    } else if (m == 17) {  // center CHMSL brake strip
        RX7_LOCAL float brk = fu.params.y;
        if (brk > 0.02) {
            emissive = float3(1.0, 0.0015, 0.0005) * (1.28 * brk);
            pure_emissive = true;
        } else {
            base = float3(0.14, 0.008, 0.006);
            roughness = 0.14;
            clearcoat = 0.85;
            cc_roughness = 0.06;
            env_scale = 0.85;
        }
    } else if (m == 16) {  // lower-bumper red reflector + white reverse pod & license plate lamps
        RX7_LOCAL float rev = fu.extra.x;
        RX7_LOCAL float hl = fu.head_pos.w;
        RX7_LOCAL float az = abs(surface.local_pos.z);
        if (az < 0.25) {
            // Dual rear license plate lamps tucked at top of plate recess: softly lit at night.
            if (hl > 0.05) {
                emissive = float3(1.0, 0.92, 0.76) * (1.35 * hl);
                pure_emissive = true;
            } else {
                base = float3(0.28, 0.30, 0.32);
                roughness = 0.18;
                clearcoat = 0.6;
                env_scale = 0.6;
            }
        } else {
            // Authentic 1995 FD3S lower-bumper pod (`rx7_95_195.jpg`, `rx7_95_199.jpg`): outer 2/3
            // sparkling ruby-red diamond retroreflector + crisp black outer gasket + bright silver-
            // white grid-fluted inner reverse lens + outer recessed mounting screw.
            RX7_LOCAL float ry = surface.local_pos.y;
            RX7_LOCAL float y_top = 0.5035 - 0.0045 * smoothstep(0.54, 0.648, az);
            RX7_LOCAL float y_bot = 0.451 + 0.012 * smoothstep(0.52, 0.648, az);
            RX7_LOCAL float y_mid = 0.5 * (y_top + y_bot);
            RX7_LOCAL float y_hlf = max(0.5 * (y_top - y_bot), 0.014);
            RX7_LOCAL float uz = (az - 0.533) / 0.115;
            RX7_LOCAL float uy = (ry - y_mid) / y_hlf;
            RX7_LOCAL float cap_d = length(float2(max(0.0, abs(uz) - 0.74) / 0.26, uy));
            RX7_LOCAL float pod_edge = smoothstep(0.78, 0.93, max(abs(uy), cap_d));

            // Inner 1/3 clear fluted reverse window + crisp thin dark inner divider seam.
            RX7_LOCAL float2 ruv = float2((az - 0.472) / 0.034, (ry - 0.478) / 0.0155);
            RX7_LOCAL float rev_sdf = length(max(abs(ruv) - float2(0.46, 0.36), float2(0.0)));
            RX7_LOCAL float is_rev = 1.0 - smoothstep(0.42, 0.52, rev_sdf);
            RX7_LOCAL float rev_bezel =
                smoothstep(0.40, 0.50, rev_sdf) * (1.0 - smoothstep(0.55, 0.68, rev_sdf));

            // Recessed Philips screw eyelet near the tapered outer tip.
            RX7_LOCAL float screw =
                1.0 - smoothstep(0.0032, 0.0056, length(float2(az - 0.620, ry - 0.481)));

            RX7_LOCAL float fp_p = max(length(fwidth(surface.local_pos.yz * 540.0)), 1e-3);
            RX7_LOCAL float prism = mix(
                0.5,
                0.5 + 0.5 * sin((az + ry) * 540.0) * cos((az - ry) * 540.0),
                1.0 - smoothstep(0.25, 0.85, fp_p));
            RX7_LOCAL float fp_g = max(length(fwidth(surface.local_pos.yz * 640.0)), 1e-3);
            RX7_LOCAL float rev_grid = mix(
                0.65,
                0.45 + 0.55 * (0.5 + 0.5 * sin(az * 640.0)) * (0.65 + 0.35 * cos(ry * 480.0)),
                1.0 - smoothstep(0.25, 0.85, fp_g));

            RX7_LOCAL float3 red_raw = mix(float3(0.36, 0.012, 0.006), float3(0.98, 0.048, 0.014),
                                           0.28 + 0.72 * prism);
            RX7_LOCAL float3 red_refl = mix(red_raw, float3(0.03, 0.012, 0.012), screw * 0.82);
            RX7_LOCAL float3 clear_rev = mix(float3(0.68, 0.72, 0.76), float3(0.96, 0.98, 1.0),
                                             0.30 + 0.70 * rev_grid);
            RX7_LOCAL float3 pod_raw = mix(red_refl, clear_rev, is_rev);
            RX7_LOCAL float3 pod_base = mix(pod_raw, float3(0.035, 0.012, 0.014), rev_bezel * 0.78);
            base = mix(pod_base, float3(0.012, 0.013, 0.016), pod_edge);
            metallic = mix(0.32, 0.76, is_rev) * (1.0 - pod_edge);
            roughness = mix(0.058, 0.56, pod_edge);
            clearcoat = 1.0 - pod_edge;
            cc_roughness = 0.026;
            env_scale = mix(1.55, 0.20, pod_edge);
            if (rev > 0.02 && is_rev > 0.05) {
                emissive = float3(1.0, 0.98, 0.94) * (2.6 * rev * is_rev * (0.76 + 0.24 * rev_grid));
            }
        }
    } else if (m == 18) {  // pop-up fluted glass headlamp (Koito rounded-rect ribbed optics)
        RX7_LOCAL float hl = fu.head_pos.w;
        // Procedural vertical Fresnel glass lens fluting + horizontal beam prism band + warm core.
        RX7_LOCAL float fp_fl = max(fwidth(surface.local_pos.z * 320.0), 1e-3);
        RX7_LOCAL float flutes = mix(0.5, 0.5 + 0.5 * sin(surface.local_pos.z * 320.0),
                                 1.0 - smoothstep(0.25, 0.85, fp_fl));
        RX7_LOCAL float h_rib_fp = max(fwidth(surface.local_pos.y * 180.0), 1e-3);
        RX7_LOCAL float h_ribs = mix(0.5, 0.5 + 0.5 * sin(surface.local_pos.y * 180.0),
                                 1.0 - smoothstep(0.25, 0.85, h_rib_fp));
        // Lens rect measured from the baked pod (kHeadlampLensCenter/Half: hinge-local y, z).
        RX7_LOCAL float2 luv = float2((surface.local_pos.z - kHeadlampLensCenter.y) / kHeadlampLensHalf.y,
                                  (surface.local_pos.y - kHeadlampLensCenter.x) / kHeadlampLensHalf.x);
        RX7_LOCAL float radial = saturate(1.0 - length(luv));
        RX7_LOCAL float center_band = 1.0 - smoothstep(0.18, 0.65, abs(luv.y));
        RX7_LOCAL float glass_tex = 0.52 + 0.34 * flutes + 0.14 * h_ribs;
        if (hl > 0.05) {
            RX7_LOCAL float beam = (0.28 + 0.45 * center_band + 1.35 * radial * radial) * glass_tex;
            RX7_LOCAL float3 warm_halo = mix(float3(0.76, 0.83, 0.90), float3(1.0, 0.94, 0.76), radial);
            emissive = warm_halo * (1.35 * beam * hl);
            base = float3(0.58, 0.64, 0.70) * glass_tex;
            metallic = 0.48;
            roughness = 0.07;
            clearcoat = 1.0;
            cc_roughness = 0.04;
            env_scale = 1.45;
        } else {
            base = mix(float3(0.38, 0.42, 0.48), float3(0.84, 0.88, 0.92), 0.30 + 0.50 * flutes);
            roughness = 0.08 + 0.08 * (1.0 - flutes);
            metallic = 0.78;
            clearcoat = 1.0;
            cc_roughness = 0.04;
            env_scale = 1.50;
        }
    } else if (m == 24) {  // 1995 front clear/amber combination lamp + amber fender side marker
        RX7_LOCAL float hl = fu.head_pos.w;
        if (surface.local_pos.x > 1.80) {
            // 1995 Series 6 front combination lamp (`rx7_95_161.jpg`): sloped clear outer acrylic
            // over silvered inboard parking bay, crisp vertical optical divider seams, vertically-
            // fluted translucent amber turn-signal core, and silvered outer tip with screw eyelet.
            RX7_LOCAL float az = abs(surface.local_pos.z);
            RX7_LOCAL float y_mid = 0.400 + 0.017 * clamp((az - 0.45) / 0.23, 0.0, 1.0);
            RX7_LOCAL float ly = (surface.local_pos.y - y_mid) / 0.0255;
            RX7_LOCAL float fp_v = max(fwidth(surface.local_pos.z * 540.0), 1e-3);
            RX7_LOCAL float flute = mix(0.55, 0.5 + 0.5 * sin(surface.local_pos.z * 540.0),
                                        1.0 - smoothstep(0.25, 0.85, fp_v));
            RX7_LOCAL float amber_zone =
                smoothstep(0.506, 0.520, az) * (1.0 - smoothstep(0.646, 0.660, az)) *
                (1.0 - smoothstep(0.74, 0.92, abs(ly)));
            RX7_LOCAL float seam_in = 1.0 - smoothstep(0.0015, 0.0042, abs(az - 0.511));
            RX7_LOCAL float seam_out = 1.0 - smoothstep(0.0015, 0.0040, abs(az - 0.654));
            RX7_LOCAL float divider = max(seam_in, seam_out) * (1.0 - smoothstep(0.78, 0.95, abs(ly)));
            RX7_LOCAL float gasket = max(
                smoothstep(0.78, 0.94, abs(ly)),
                max(1.0 - smoothstep(0.427, 0.445, az), smoothstep(0.684, 0.699, az)));
            RX7_LOCAL float screw =
                1.0 - smoothstep(0.0028, 0.0052, length(float2(az - 0.678, surface.local_pos.y - y_mid)));
            // Inboard circular clear parking-lamp bulb bay.
            RX7_LOCAL float bulb_d = length(float2((az - 0.478) / 0.023, ly * 1.05));
            RX7_LOCAL float bulb = 1.0 - smoothstep(0.35, 0.95, bulb_d);
            RX7_LOCAL float3 clear_refl =
                mix(float3(0.52, 0.55, 0.58), float3(0.92, 0.94, 0.96), 0.30 + 0.70 * flute);
            RX7_LOCAL float3 amber_core =
                mix(float3(0.46, 0.12, 0.005), float3(0.98, 0.40, 0.014), 0.30 + 0.70 * flute);
            RX7_LOCAL float3 lamp_raw = mix(clear_refl, amber_core, amber_zone);
            RX7_LOCAL float3 lamp_base =
                mix(lamp_raw, float3(0.06, 0.06, 0.07), max(divider * 0.65, screw * 0.75));
            base = mix(lamp_base, float3(0.014, 0.016, 0.019), gasket);
            metallic = mix(0.78, 0.32, amber_zone) * (1.0 - gasket);
            roughness = mix(0.050 + 0.045 * (1.0 - flute), 0.55, gasket);
            clearcoat = 1.0 - gasket;
            cc_roughness = 0.024;
            env_scale = mix(1.75, 0.20, gasket);
            if (hl > 0.05) {
                emissive = (float3(1.0, 0.86, 0.56) * (0.95 * bulb) +
                            float3(0.96, 0.42, 0.04) * (0.28 * amber_zone)) * hl * (1.0 - gasket);
            }
        } else {
            // Front fender amber diamond-prism side-marker reflector with tapered dark rubber rim.
            RX7_LOCAL float lx = surface.local_pos.x;
            RX7_LOCAL float ly = surface.local_pos.y;
            RX7_LOCAL float y_top = 0.3965 - 0.016 * (lx - 1.667);
            RX7_LOCAL float y_bot = 0.358 + 0.011 * smoothstep(1.650, 1.729, lx);
            RX7_LOCAL float y_mid = 0.5 * (y_top + y_bot);
            RX7_LOCAL float y_hlf = max(0.5 * (y_top - y_bot), 0.008);
            RX7_LOCAL float ux = (lx - 1.667) / 0.062;
            RX7_LOCAL float uy = (ly - y_mid) / y_hlf;
            RX7_LOCAL float rim_d = length(float2(max(0.0, abs(ux) - 0.66) / 0.34, uy));
            RX7_LOCAL float gasket = smoothstep(0.76, 0.92, max(abs(uy), rim_d));
            RX7_LOCAL float fp_f = max(length(fwidth(surface.local_pos.xy * 560.0)), 1e-3);
            RX7_LOCAL float facet = mix(
                0.5,
                0.5 + 0.5 * sin((lx + ly) * 560.0) * cos((lx - ly) * 560.0),
                1.0 - smoothstep(0.25, 0.85, fp_f));
            RX7_LOCAL float3 amber_refl =
                mix(float3(0.46, 0.13, 0.005), float3(1.0, 0.46, 0.016), 0.28 + 0.72 * facet);
            base = mix(amber_refl, float3(0.012, 0.014, 0.017), gasket);
            metallic = 0.32 * (1.0 - gasket);
            roughness = mix(0.060, 0.58, gasket);
            clearcoat = 1.0 - gasket;
            cc_roughness = 0.026;
            env_scale = mix(1.60, 0.20, gasket);
            emissive = float3(0.95, 0.38, 0.012) * (0.28 * hl * (1.0 - gasket));
        }
    } else if (m == 25) {  // curved acrylic lamp cover (clear front almond vs smoked rear Kouki)
        RX7_LOCAL bool is_smoked = surface.color.r < 0.5;
        base = is_smoked ? float3(0.012, 0.010, 0.014) : float3(0.06, 0.07, 0.08);
        roughness = 0.03;
        clearcoat = 1.0;
        cc_roughness = 0.03;
        env_scale = is_smoked ? 1.85 : 1.75;
        RX7_LOCAL float f_lens = f_schlick_scalar(ndv, 0.055);
        out_alpha = is_smoked
                        ? clamp(mix(0.36, 0.88, f_lens) * surface.alpha_scale, 0.34, 0.90)
                        : clamp(mix(0.14, 0.72, f_lens) * surface.alpha_scale, 0.12, 0.76);
    } else if (m == 4) {  // FD3S dual-lobe clearcoat paint w/ panel shut lines, bevels, flop & mica flake
        RX7_LOCAL float3 dpx_l = dfdx(surface.local_pos);
        RX7_LOCAL float3 dpy_l = dfdy(surface.local_pos);
        RX7_LOCAL bool is_main_body = (surface.local_pos.y > 0.11);
        RX7_LOCAL float flop = mix(0.66, 1.12, pow(ndv, 0.56));
        base = fu.paint_color.rgb * surface.color * flop;
        metallic = fu.paint_color.w;
        roughness = mix(0.24, 0.29, metallic);
        clearcoat = 1.0;
        cc_roughness = 0.042;
        env_scale = 1.65;

        // Anti-aliased triplanar micro-flake sparkle (visible up close on metallic/mica finishes).
        if (metallic > 0.08) {
            RX7_LOCAL float3 fp_cell = surface.local_pos * 1550.0;
            RX7_LOCAL float foot = length(dpx_l * 1550.0) + length(dpy_l * 1550.0);
            RX7_LOCAL float flake_vis = (1.0 - smoothstep(0.45, 1.35, foot)) * saturate(metallic * 1.4);
            if (flake_vis > 0.01) {
                RX7_LOCAL float3 cell = floor(fp_cell);
                RX7_LOCAL float h1 = hash21(cell.xy + cell.z * 37.1);
                RX7_LOCAL float h2 = hash21(cell.yz + cell.x * 53.7);
                RX7_LOCAL float sparkle = smoothstep(0.72, 0.98, h1);
                base *= 1.0 + 0.13 * sparkle * flake_vis;
                N = normalize(N + float3(h1 - 0.5, h2 - 0.5, (h1 + h2) * 0.5 - 0.5) *
                                      (0.06 * flake_vis));
            }
        }

        if (is_main_body) {
            car_ao_mul = fd3s_car_ao(surface.local_pos, N);
        }

        // Orange peel: a factory clearcoat is never optically flat. 6-10 mm waves tilt the
        // reflection just enough to ripple the edge of a strip light, which is the cue that
        // separates paint from polished plastic.
        {
            RX7_LOCAL float2 peel_p = surface.local_pos.xy * 40.0 + float2(surface.local_pos.z * 17.0);
            RX7_LOCAL float peel0 = vnoise(peel_p);
            RX7_LOCAL float peel_x = vnoise(peel_p + float2(0.7, 0.0)) - peel0;
            RX7_LOCAL float peel_y = vnoise(peel_p + float2(0.0, 0.7)) - peel0;
            RX7_LOCAL float3 tx = dpx_l / max(length(dpx_l), 1e-6);
            RX7_LOCAL float3 ty = dpy_l / max(length(dpy_l), 1e-6);
            N = normalize(N + (tx * peel_x + ty * peel_y) * 0.025);
        }
    } else if (m == 5) {  // JDM Fresnel-tinted automotive glass w/ black ceramic frit & rear defroster
        RX7_LOCAL float edge_d = surface.color.r;       // 0 at the pane's border -> 1 at 48 mm inward
        RX7_LOCAL float is_hatch = surface.color.g;     // 1 on the fastback rear hatch
        RX7_LOCAL float is_windshield = surface.color.b;
        // Solid black ceramic frit border (0..15 mm) fading via fine dot-matrix (15..30 mm).
        RX7_LOCAL float frit_solid = 1.0 - smoothstep(0.27, 0.36, edge_d);
        RX7_LOCAL float dot_grid =
            0.5 + 0.5 * sin(surface.local_pos.x * 620.0) * sin((surface.local_pos.y + surface.local_pos.z) * 620.0);
        RX7_LOCAL float frit_dots =
            (1.0 - smoothstep(0.34, 0.62, edge_d)) * smoothstep(0.38, 0.78, dot_grid);
        RX7_LOCAL float frit = saturate(max(frit_solid, frit_dots * 0.75));

        // Subtle upper windshield sun-visor shade band behind rearview mirror.
        RX7_LOCAL float visor = is_windshield * smoothstep(1.05, 1.12, surface.local_pos.y) * 0.38;

        // 12 fine horizontal copper-brown rear-hatch defroster filaments + twin vertical busbars.
        RX7_LOCAL float def_line =
            is_hatch * step(0.45, edge_d) * step(abs(surface.local_pos.z), 0.46) *
            filtered_pulse(surface.local_pos.x * 16.5, 0.036);
        RX7_LOCAL float def_bus =
            is_hatch * step(0.40, edge_d) *
            (1.0 - smoothstep(0.002, 0.006, abs(abs(surface.local_pos.z) - 0.455)));
        RX7_LOCAL float defroster = max(def_line, def_bus);

        // Ceramic frit sits under the smooth outer glass surface; because out_alpha jumps to 0.96
        // on the opaque frit band under non-premultiplied alpha blending, damp direct specular and
        // env_scale on the frit so the A-pillar and hatch border stay jet black (`rx7_95_177.jpg`).
        base = mix(float3(0.010, 0.019, 0.017), float3(0.0025, 0.0030, 0.0035), max(frit, visor));
        base = mix(base, float3(0.28, 0.14, 0.05), defroster * 0.75);
        roughness = mix(0.020, 0.10, frit);
        clearcoat = 0.0;
        direct_ao = mix(1.0, 0.16, frit);
        env_scale = mix(1.85, 0.12, frit);
        RX7_LOCAL float f_glass = f_schlick_scalar(ndv, 0.05);
        // Crystal-clear JDM automotive glazing revealing red Recaros, Kevlar backs & RHD Nardi cabin!
        RX7_LOCAL float clear_alpha = mix(0.17, 0.92, f_glass);
        out_alpha = clamp(max(max(clear_alpha, frit * 0.96), max(visor * 0.65, defroster * 0.55)) *
                              surface.alpha_scale,
                          0.15, 0.97);
    } else if (m == 6) {  // vulcanized rubber (Potenza tires with tread/sidewall detail, pillar guards)
        RX7_LOCAL float r_wheel = length(surface.local_pos.xy);
        RX7_LOCAL float az = abs(surface.local_pos.z);
        // Tire meshes live in wheel-local space (r in [0.21, 0.325], |z| < 0.14); garage guards live at large P.
        if (r_wheel > 0.20 && r_wheel < 0.335 && az < 0.145) {
            RX7_LOCAL float is_tread = smoothstep(0.296, 0.312, r_wheel);
            // Four circumferential rain channels + angled directional shoulder sipes.
            RX7_LOCAL float groove =
                max(filtered_pulse((surface.local_pos.z + 0.072) / 0.048, 0.20),
                    filtered_pulse((surface.local_pos.z + 0.024) / 0.048, 0.20)) *
                step(az, 0.095);
            RX7_LOCAL float theta = atan2(surface.local_pos.y, surface.local_pos.x);
            RX7_LOCAL float sipe_phase = theta * (56.0 / (2.0 * kPi)) + az * 14.0;
            RX7_LOCAL float sipe = filtered_pulse(sipe_phase, 0.16) * smoothstep(0.025, 0.085, az);
            RX7_LOCAL float tread_cut = max(groove, sipe * 0.65) * is_tread;

            // Subtle Bridgestone Potenza sidewall shoulder blocks, styling rings & lettering band.
            RX7_LOCAL float shoulder_lug =
                filtered_pulse(theta * (64.0 / (2.0 * kPi)), 0.42) *
                smoothstep(0.284, 0.302, r_wheel) * (1.0 - smoothstep(0.304, 0.314, r_wheel));
            RX7_LOCAL float ring1 = 1.0 - smoothstep(0.001, 0.0045, abs(r_wheel - 0.232));
            RX7_LOCAL float ring2 = 1.0 - smoothstep(0.001, 0.0045, abs(r_wheel - 0.280));
            RX7_LOCAL float letter_band =
                smoothstep(0.242, 0.248, r_wheel) * (1.0 - smoothstep(0.270, 0.276, r_wheel));
            RX7_LOCAL float rib = filtered_pulse(theta * (132.0 / (2.0 * kPi)), 0.48) * letter_band * 0.28;
            RX7_LOCAL float sidewall_mod =
                (1.0 - is_tread) * (0.28 * max(ring1, ring2) + rib + 0.35 * shoulder_lug);

            RX7_LOCAL float3 rubber_base = mix(float3(0.056, 0.060, 0.066), float3(0.044, 0.046, 0.051), is_tread);
            base = rubber_base * (1.0 - 0.58 * tread_cut) + float3(0.022, 0.024, 0.027) * sidewall_mod;
            roughness = mix(0.66, 0.78, is_tread) + 0.12 * tread_cut;
            env_scale = mix(0.20, 0.14, is_tread);
            // The fender arch overhangs the upper tire tread, shielding it from overhead tubes.
            RX7_LOCAL float arch_occl =
                smoothstep(0.36, 0.56, P.y - floor_y) * smoothstep(0.05, 0.55, N.y);
            car_ao_mul *= 1.0 - 0.80 * arch_occl;
            direct_ao *= 1.0 - 0.86 * arch_occl;
            env_scale *= 1.0 - 0.85 * arch_occl;
        } else {
            roughness = 0.84;
            env_scale = 0.18;
        }
    } else if (m == 7) {  // forged alloy wheels (BBS hyper-silver), exhaust, ducts, convex mirrors
        // Forged spokes are machined flat, not mirror-polished: at 0.18 the faceted spokes flashed
        // one pixel at a time and read as glitter. The wheel mesh lives in wheel-local space.
        RX7_LOCAL bool is_wheel = length(surface.local_pos.xy) < 0.5;
        metallic = 0.92;
        roughness = is_wheel ? 0.27 : 0.13;
        env_scale = is_wheel ? 1.18 : 1.30;
    } else if (m == 22) {  // Spirit R 314 mm cross-drilled ventilated cast-iron brake rotor
        RX7_LOCAL float r_rot = length(surface.local_pos.xy);
        RX7_LOCAL float theta = atan2(surface.local_pos.y, surface.local_pos.x);
        RX7_LOCAL float rot_fw = max(length(fwidth(surface.local_pos.xy)), 0.00075);
        // Fine concentric lathe / pad-sweep score lines.
        RX7_LOCAL float fp_r = max(fwidth(r_rot * 360.0), 1e-3);
        RX7_LOCAL float sweep = mix(0.5, 0.5 + 0.5 * sin(r_rot * 360.0), 1.0 - smoothstep(0.25, 0.85, fp_r));
        // 10 curved arcs x 3 cross-drilled cooling holes with bright machined chamfered rims.
        float hole = 0.0;
        float hole_rim = 0.0;
        if (r_rot > 0.092 && r_rot < 0.152) {
            RX7_LOCAL float sector = 2.0 * kPi / 10.0;
            RX7_LOCAL float curved_a = theta + (r_rot - 0.105) * 4.2;
            RX7_LOCAL float a_cell = fract(curved_a / sector + 0.5) * sector - 0.5 * sector;
            for (int k = 0; k < 3; ++k) {
                RX7_LOCAL float r_h = 0.105 + 0.0175 * float(k);
                RX7_LOCAL float d_h = length(float2(r_rot - r_h, a_cell * r_h));
                hole = max(hole, 1.0 - smoothstep(0.0024 - rot_fw, 0.0024 + rot_fw, d_h));
                hole_rim = max(hole_rim, smoothstep(0.0022, 0.0029, d_h) *
                                             (1.0 - smoothstep(0.0032, 0.0044, d_h)));
            }
        }
        // Subtle lathe-turned radial anisotropic "bowtie" highlight modulation across rotor face.
        RX7_LOCAL float aniso = 0.88 + 0.24 * pow(abs(sin(theta * 2.0 + 0.55)), 1.6);
        RX7_LOCAL float3 iron = base * ((0.84 + 0.26 * sweep) * aniso + 0.22 * hole_rim);
        base = mix(iron, float3(0.016, 0.018, 0.022), hole);
        metallic = mix(0.92, 0.10, hole);
        roughness = mix(0.22 + 0.09 * (1.0 - sweep), 0.85, hole);
        env_scale = mix(1.20, 0.10, hole);
    } else if (m == 23) {  // mirror-polished chrome / diamond-cut rim lip / badges / exhaust tips
        metallic = 0.98;
        roughness = 0.07;
        env_scale = 1.55;
    } else if (m == 14) {  // satin black automotive trim (lip, skirts, grilles, arch liners)
        roughness = 0.46;
        env_scale = 0.30;
        if (surface.local_pos.y > 0.11) {
            car_ao_mul = fd3s_car_ao(surface.local_pos, N);
        }
        // Inner wheelhouse splash liners are recessed and matte, never reflecting floor stripes.
        RX7_LOCAL float well_x = abs(abs(surface.local_pos.x) - 1.2125);
        RX7_LOCAL float well_z = abs(surface.local_pos.z);
        if (well_x < 0.35 && surface.local_pos.y > 0.12 && surface.local_pos.y < 0.63 &&
            well_z > 0.38 && well_z < 0.83) {
            roughness = 0.84;
            env_scale = 0.04;
            car_ao_mul *= 0.25;
            direct_ao *= 0.25;
        } else if (surface.local_pos.y > 0.76 && well_z < 0.72) {
            // Above-beltline EPDM window weatherstripping & textured vinyl dash top stay matte black.
            roughness = 0.66;
            env_scale = 0.10;
            direct_ao *= 0.55;
        }
    } else if (m == 15) {  // glossy smoked acrylic (tail fascia garnish, mirror lens, glass frit)
        if (surface.local_pos.y > 0.79 && surface.local_pos.x > -1.78 &&
            abs(surface.local_pos.z) < 0.70) {
            // Windshield & rear-hatch black ceramic glass frit border (`rx7_95_177.jpg`): keep
            // jet-black under grazing overhead tubes instead of flaring into a silver band.
            base = float3(0.0022, 0.0026, 0.0032);
            roughness = 0.09;
            clearcoat = 0.0;
            direct_ao *= 0.20;
            env_scale = 0.16;
        } else {
            roughness = 0.12;
            clearcoat = 0.85;
            cc_roughness = 0.06;
            env_scale = 1.15;
        }
    } else if (m == 20) {  // painted Spirit R brake caliper
        metallic = 0.10;
        roughness = 0.28;
        clearcoat = 0.90;
        cc_roughness = 0.08;
        env_scale = 0.95;
    }

    float3 color;
    if (pure_emissive) {
        color = emissive;
    } else {
        RX7_LOCAL float alpha = max(roughness * roughness, 0.045);
        RX7_LOCAL float cc_alpha = max(cc_roughness * cc_roughness, 0.045);
        RX7_LOCAL float3 f0 = mix(float3(0.04), base, metallic);
        RX7_LOCAL float3 c_diff = base * (1.0 - metallic);

        // Recompute reflection vector after the micro-flake normal tweak.
        RX7_LOCAL float3 R_surf = reflect(-V, N);
        RX7_LOCAL float ndv_s = max(dot(N, V), 1e-4);

        // Hemispheric garage bounce ambient + closed-form analytical crevice AO.
        RX7_LOCAL float3 hemi = open_air
            ? mix(float3(0.060, 0.058, 0.066), float3(0.085, 0.088, 0.108), N.y * 0.5 + 0.5)
            : mix(float3(0.095, 0.103, 0.114), float3(0.125, 0.132, 0.142), N.y * 0.5 + 0.5);
        RX7_LOCAL float ao = is_garage ? garage_ao(P, N, open_air, floor_y, ceil_h)
            : (mix(0.68, 1.0, smoothstep(0.08, 0.55, P.y - floor_y)) * car_ao_mul);
        RX7_LOCAL float3 amb_acc = (c_diff / kPi) * (hemi * ao * 2.9);
        float3 diff_acc = float3(0.0);
        float3 spec_acc = float3(0.0);

        // 20 nearest 1.2 m tube area lights, each with its own tint (see light_rgb in main.cpp).
        RX7_LOCAL int count = clamp(int(fu.params.x + 0.5), 0, 20);
        for (int i = 0; i < count; ++i) {
            eval_tube_light(P, N, V, R_surf, fu.lights[i].xyz, fu.lights[i].w, fu.light_colors[i].rgb,
                            c_diff, f0, alpha, clearcoat, cc_alpha, diff_acc, spec_acc);
        }
        diff_acc = amb_acc + diff_acc * direct_ao;
        spec_acc *= direct_ao;

        // Forward headlight beam (dual-lamp spread from nose; never back-lights the nose itself).
        if (fu.head_pos.w > 0.05) {
            RX7_LOCAL float3 hd = normalize(fu.head_dir.xyz);
            RX7_LOCAL float3 to_p = P - fu.head_pos.xyz;
            RX7_LOCAL float fwd_proj = dot(to_p, hd);
            if (fwd_proj > 0.05) {
                RX7_LOCAL float d = length(to_p);
                RX7_LOCAL float3 L = -to_p / max(d, 1e-4);
                RX7_LOCAL float cone = smoothstep(0.76, 0.94, dot(-L, hd));
                RX7_LOCAL float att = (24.0 * fu.head_pos.w) * cone / (1.0 + 0.055 * d * d);
                RX7_LOCAL float ndl = saturate(dot(N, L));
                RX7_LOCAL float3 head_rgb = float3(1.0, 0.94, 0.78);
                diff_acc += (c_diff / kPi) * head_rgb * (ndl * att);
                RX7_LOCAL float3 H = normalize(L + V);
                RX7_LOCAL float D = d_ggx(saturate(dot(N, H)), alpha);
                RX7_LOCAL float Vis = v_smith_ggx_correlated(ndv_s, max(ndl, 1e-4), alpha);
                RX7_LOCAL float head_spec_scale = is_garage ? 0.18 : 0.40;
                spec_acc += (D * Vis) * f_schlick(max(dot(L, H), 1e-4), f0) * head_rgb * (ndl * att * head_spec_scale);
            }
        }

        // Atmospheric red taillight/brake ground bounce + white reverse-lamp bounce behind the car.
        {
            RX7_LOCAL float2 fwd_xz = fu.head_dir.xz;
            RX7_LOCAL float fwd_len = max(length(fwd_xz), 1e-4);
            RX7_LOCAL float3 fwd_h = float3(fwd_xz.x / fwd_len, 0.0, fwd_xz.y / fwd_len);
            RX7_LOCAL float3 tail = fu.head_pos.xyz - fwd_h * fu.head_dir.w + float3(0.0, 0.08, 0.0);
            RX7_LOCAL float3 Lv = tail - P;
            RX7_LOCAL float d2 = dot(Lv, Lv);
            if (d2 < 36.0) {
                RX7_LOCAL float3 rear_aim = normalize(-fwd_h + float3(0.0, -0.22, 0.0));
                RX7_LOCAL float3 L = Lv * rsqrt(max(d2, 1e-5));
                RX7_LOCAL float rear_cone = smoothstep(0.05, 0.70, dot(-L, rear_aim));
                RX7_LOCAL float ndl = saturate(dot(N, L));
                RX7_LOCAL float tail_power = 0.95 + 3.8 * fu.params.y;
                diff_acc += (c_diff / kPi) * float3(1.0, 0.04, 0.025) *
                            (ndl * rear_cone * tail_power / (0.55 + 1.45 * d2));
                if (fu.extra.x > 0.02) {
                    diff_acc += (c_diff / kPi) * float3(0.95, 0.97, 1.0) *
                                (ndl * rear_cone * (3.2 * fu.extra.x) / (0.55 + 1.35 * d2));
                }
            }
        }

        // Dual-lobe environment reflection (roughness-blurred base + crisp clearcoat).
        RX7_LOCAL float3 f_env = f_schlick(ndv_s, f0);
        float3 refl = environment(R_surf, P, roughness, open_air, floor_y, ceil_h) * f_env * env_scale;
        if (clearcoat > 0.001) {
            RX7_LOCAL float fc_env = f_schlick_scalar(ndv_s, 0.04) * clearcoat;
            refl = refl * (1.0 - fc_env) +
                   environment(R_surf, P, cc_roughness, open_air, floor_y, ceil_h) * (fc_env * env_scale * 1.15);
        }
        color = diff_acc + spec_acc + refl * mix(0.45, 1.0, ao) + emissive;
    }

    // Subtle cool underground haze, exposure, Khronos PBR Neutral, and 1-LSB sRGB-space dither.
    RX7_LOCAL float fogf = 1.0 - exp(-fu.fog.a * dist);
    color = mix(color, fu.fog.rgb, fogf);
    color = tonemap_pbr_neutral(color * exposure);
    RX7_LOCAL float n1 = hash21(surface.position.xy + fract(time));
    RX7_LOCAL float n2 = hash21(surface.position.xy + float2(17.3, 41.7) + fract(time));
    RX7_LOCAL float tri_dither = (n1 - n2) / 255.0;  // triangular PDF in [-1/255, +1/255]
    color = srgb_to_linear(saturate(linear_to_srgb(color) + tri_dither));
    return float4(color, out_alpha);
}

// ------------------------------------------------------------------------------------------
// HUD: screen-space quads in drawable pixels, colours given in sRGB.
// ------------------------------------------------------------------------------------------
)SHADER";

inline constexpr const char* kMetalFragmentsAndHud = R"MSL(
fragment float4 scene_fs(VOut surface [[stage_in]], constant FrameUniforms& fu [[buffer(1)]]) {
    return shade_scene(surface, fu);
}

struct HudVertex {
    packed_float2 pos;
    packed_float4 col;
    packed_float2 uv;
    float mode;
};

struct HudUniforms {
    float2 viewport;
    float2 pad;
    float4 material;
};

struct HudOut {
    float4 position [[position]];
    float4 col;
    float2 uv;
    float mode;
};

vertex HudOut hud_vs(uint vid [[vertex_id]],
                     const device HudVertex* verts [[buffer(0)]],
                     constant HudUniforms& u [[buffer(1)]]) {
    const float2 p = float2(verts[vid].pos);
    const float4 c = float4(verts[vid].col);
    HudOut o;
    o.position = float4(p.x / u.viewport.x * 2.0 - 1.0, 1.0 - p.y / u.viewport.y * 2.0, 0.0, 1.0);
    o.col = float4(pow(c.rgb, float3(2.2)), c.a);
    o.uv = float2(verts[vid].uv);
    o.mode = verts[vid].mode;
    return o;
}

fragment float4 hud_fs(HudOut in [[stage_in]],
                       texture2d<float> atlas [[texture(0)]],
                       constant HudUniforms& u [[buffer(1)]]) {
    constexpr sampler hud_sampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float4 col = in.col;
    if (in.mode < 0.5) {
        const float d = atlas.sample(hud_sampler, in.uv).a;
        // Match the nine-texel SDF range in the OpenGL path.
        const float2 texels = fwidth(in.uv) * float2(atlas.get_width(), atlas.get_height());
        const float fw = clamp(max(texels.x, texels.y) / 9.0, 0.001, 1.0);
        col.a *= clamp((d - 0.5) / fw + 0.5, 0.0, 1.0);
    } else {
        const float2 muv = u.material.xy + fract(in.uv) * u.material.zw;
        col.rgb *= atlas.sample(hud_sampler, muv).rgb;
    }
    return col;
}
)MSL";

}  // namespace gfx
