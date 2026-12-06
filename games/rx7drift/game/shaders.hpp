// shaders.hpp — Metal Shading Language source, compiled at runtime with newLibrary(source:).
// No .metallib, no textures: concrete, paint wear, hazard stripes, tube area lights,
// dual-lobe clearcoat automotive paint, analytical garage AO, smoke and shadows are procedural.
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
    float4 head_pos;     // xyz headlight origin (nose), w = headlights open/on (0..1)
    float4 head_dir;     // xyz forward, w = tail offset (m)
    float4 params;       // x = light count, y = brake glow (0..1), z = flicker, w = exposure
    float4 extra;        // x = reverse glow (0..1), y = reserved, z = reserved, w = reserved
    float4 paint_color;  // rgb linear body paint base, w = base metallic (0..1)
    float4 lights[20];   // xyz position, w = intensity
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

constant float kPi = 3.14159265359;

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

// Octave-clamped FBM: fades sub-pixel octaves toward 0.5 to prevent distance shimmer.
float fbm_filtered(float2 p, float footprint) {
    float s = 0.0;
    float a = 0.5;
    float freq = 1.0;
    for (int i = 0; i < 4; ++i) {
        const float w = 1.0 - smoothstep(0.25, 0.75, footprint * freq);
        s += a * mix(0.5, vnoise(p), w);
        p = p * 2.03 + float2(17.1, 9.7);
        freq *= 2.03;
        a *= 0.5;
    }
    return s;
}

// Analytic box-filtered periodic pulse of duty cycle `duty` in (0, 1).
float filtered_pulse(float p, float duty) {
    const float w = max(fwidth(p), 1e-5);
    const float a = p + 0.5 * w;
    const float b = p - 0.5 * w;
    const float inv_d = 1.0 / duty;
    const float i = (floor(a) + min(fract(a) * inv_d, 1.0)
                   - floor(b) - min(fract(b) * inv_d, 1.0)) / (inv_d * w);
    return saturate(i);
}

// Procedural garage reflection matching the actual B2F architecture:
// floor bounce -> teal dado + yellow safety stripe -> concrete wall -> dark cross-beams &
// 1.2 m fluorescent tube rows (x = -36 + 8*ix, z in {-19.0, -9.25, +9.25, +19.0}).
float3 environment(float3 R, float3 P, float perceptual_roughness) {
    const float r2 = perceptual_roughness * perceptual_roughness;
    // Lower concrete floor bounce -> horizon dado band (teal + thin amber safety line) -> ceiling.
    float3 col = mix(float3(0.020, 0.024, 0.030), float3(0.024, 0.058, 0.066),
                     smoothstep(-0.34, -0.02, R.y));
    // Crisp illuminated garage wall & amber stripe right at the horizon (classic car-paint reflection).
    const float stripe_band = exp(-pow((R.y - 0.015) / (0.022 + 0.14 * r2), 2.0));
    col += float3(0.11, 0.095, 0.035) * (stripe_band * (1.0 - 0.65 * r2));
    col = mix(col, float3(0.075, 0.082, 0.090), smoothstep(0.01, 0.12, R.y));
    col = mix(col, float3(0.022, 0.026, 0.033), smoothstep(0.15, 0.42, R.y));

    if (R.y > 0.015) {
        const float t = (2.73 - P.y) / R.y;
        if (t > 0.0) {
            const float2 hit = P.xz + R.xz * t;
            // Rhythmic structural concrete cross-beams every 6 m along X modulate ceiling reflection.
            const float beam_dx = abs(hit.x - round(hit.x / 6.0) * 6.0);
            const float beam_mask = 1.0 - smoothstep(0.18, 0.42 + r2 * 1.4, beam_dx);
            col *= (1.0 - 0.48 * beam_mask * smoothstep(0.06, 0.24, R.y));

            // Nearest ceiling light along X (10 fixtures at -36..+36 step 8).
            const float lx = clamp(round((hit.x + 36.0) / 8.0), 0.0, 9.0) * 8.0 - 36.0;
            const float dx = abs(hit.x - lx);
            // Nearest ceiling fixture row along Z: exact rows at +/-9.25 and +/-19.0.
            const float az = abs(hit.y);
            const float dz = min(abs(az - 9.25), abs(az - 19.0));

            const float bx = 0.04 + r2 * 2.0;
            const float bz = 0.035 + r2 * 1.4;
            const float sx = 1.0 - smoothstep(max(0.60 - bx * 0.25, 0.0), 0.60 + bx, dx);
            const float sz = 1.0 - smoothstep(max(0.075 - bz * 0.25, 0.0), 0.075 + bz, dz);
            const float energy = 1.0 / ((1.0 + r2 * 5.2) * (1.0 + r2 * 3.6));
            const float dist_fade = (1.0 - smoothstep(26.0, 50.0, t)) * smoothstep(0.015, 0.12, R.y);
            const float3 tube_rgb = float3(3.6, 3.85, 3.95);
            col += tube_rgb * (sx * sz * energy * dist_fade);
        }
    }
    return col;
}

// Car-local position -> the body's design grid: undoes gfx::body_fit, then gfx::overhang_x
// (constants and tables are prepended by gfx::car_shape_msl_constants), so shut lines and AO
// below stay in design coordinates.
float overhang_offset_m(float d, float k) {
    const float w = kOverhangBlend;
    if (d >= w) return w * (1.0 + 0.5 * (k - 1.0)) + (d - w) * k;
    const float u = d / w;
    return w * (u + (k - 1.0) * (u * u * u - 0.5 * u * u * u * u));
}
float overhang_offset_inverse_m(float e, float k) {
    if (e <= 0.0) return e;
    const float w = kOverhangBlend;
    const float e_w = w * (1.0 + 0.5 * (k - 1.0));
    if (e >= e_w) return w + (e - e_w) / k;
    float d = e;
    for (int i = 0; i < 8; ++i) {
        const float u = d / w;
        d -= (overhang_offset_m(d, k) - e) / (1.0 + (k - 1.0) * u * u * (3.0 - 2.0 * u));
    }
    return d;
}
// Uniform cubic B-spline over the fit's control grids (mirrors gfx::fit_lookup in car_mesh.cpp).
float4 fit_bspline_w(float t) {
    const float t2 = t * t, t3 = t2 * t;
    return float4((1.0 - t) * (1.0 - t) * (1.0 - t), 3.0 * t3 - 6.0 * t2 + 4.0,
                  -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) / 6.0;
}
float fit_lookup_w(float x, float y) {
    const float fx = clamp((x - kFitX[0]) / (kFitX[1] - kFitX[0]), -2.0, 23.0);
    const float fy = clamp((y - kFitY[0]) / (kFitY[1] - kFitY[0]), -2.0, 12.0);
    const int ix = int(floor(fx)), iy = int(floor(fy));
    const float4 wx = fit_bspline_w(fx - float(ix)), wy = fit_bspline_w(fy - float(iy));
    float sum = 0.0;
    for (int a = 0; a < 4; ++a) {
        const int i = clamp(ix + a - 1, 0, 21);
        for (int b = 0; b < 4; ++b)
            sum += kFitWidthScale[i][clamp(iy + b - 1, 0, 10)] * wx[a] * wy[b];
    }
    return sum;
}
float fit_lookup_h(float x, float az) {
    const float fx = clamp((x - kFitX[0]) / (kFitX[1] - kFitX[0]), -2.0, 23.0);
    const float fz = clamp((az - kFitZ[0]) / (kFitZ[1] - kFitZ[0]), -2.0, 10.0);
    const int ix = int(floor(fx)), iz = int(floor(fz));
    const float4 wx = fit_bspline_w(fx - float(ix)), wz = fit_bspline_w(fz - float(iz));
    float sum = 0.0;
    for (int a = 0; a < 4; ++a) {
        const int i = clamp(ix + a - 1, 0, 21);
        for (int b = 0; b < 4; ++b)
            sum += kFitHeightOffset[i][clamp(iz + b - 1, 0, 8)] * wx[a] * wz[b];
    }
    return sum;
}
float3 body_design_pos(float3 p) {
    const float lift = fit_lookup_h(p.x, abs(p.z));
    const float span = kFitLiftFull - kFitLiftFrom;
    float y = p.y;
    for (int i = 0; i < 6; ++i) {
        const float t = clamp((y - kFitLiftFrom) / span, 0.0, 1.0);
        y -= (y + lift * t * t * (3.0 - 2.0 * t) - p.y) / (1.0 + lift * 6.0 * t * (1.0 - t) / span);
    }
    p.z /= fit_lookup_w(p.x, y);
    p.y = y;
    if (p.x > kOverhangFrontStart)
        p.x = kOverhangFrontStart +
              overhang_offset_inverse_m(p.x - kOverhangFrontStart, kOverhangFrontScale);
    else if (p.x < -kOverhangRearStart)
        p.x = -kOverhangRearStart -
              overhang_offset_inverse_m(-kOverhangRearStart - p.x, kOverhangRearScale);
    return p;
}

// FD3S body shut lines and the left-only round fuel door in car-local space.
// Returns float4(signed distance in m, local gradient) so gaps can be filtered and edges bevelled.
float4 eval_fd3s_panel_seam(float3 p) {
    float best_d = 10.0;
    float3 best_g = float3(1.0, 0.0, 0.0);
    const float az = abs(p.z);
    const float sz = (p.z < 0.0) ? -1.0 : 1.0;

    // 1) Front hood nose transverse seam connecting the two pop-up headlight lids (|z| <= 0.405).
    if (p.y > 0.56 && az <= 0.415 && p.x > 1.66 && p.x < 1.92) {
        const float u = az / 0.405;
        const float x_curve = 1.805 - 0.048 * u * u;
        const float d = p.x - x_curve;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = normalize(float3(1.0, 0.0, 0.096 * u * sz / 0.405));
        }
    }
    // 2) Signature FD3S wrap-around clamshell hood side seams (x in 0.52..1.44, y > 0.72).
    if (p.y > 0.72 && p.x >= 0.52 && p.x <= 1.45 && az > 0.34 && az < 0.72) {
        const float t = saturate((p.x - 0.52) / (1.44 - 0.52));
        const float z_hood = mix(0.650, 0.398, smoothstep(0.0, 1.0, t));
        const float d = az - z_hood;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = normalize(float3(0.26, 0.0, sz));
        }
    }
    // 3) Front bumper-to-fender joint sweeping from pop-up outer corner down to front wheel arch.
    if (az > 0.60 && p.x > 1.48 && p.x < 1.84 && p.y > 0.44 && p.y < 0.65) {
        const float d = (p.x - 1.545) * 0.58 - (p.y - 0.465) * 0.815;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = float3(0.58, -0.815, 0.0);
        }
    }
    // 4) Front door shut line dropping behind the fender D-scoop & Spirit R badge (y in 0.16..0.815).
    if (az > 0.66 && p.y >= 0.16 && p.y <= 0.815 && p.x > 0.36 && p.x < 0.58) {
        const float yn = (p.y - 0.48) / 0.33;
        const float x_fd = 0.468 + 0.016 * yn * yn + 0.008 * yn;
        const float d = p.x - x_fd;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = normalize(float3(1.0, -0.10 * yn, 0.0));
        }
    }
    // 5) Iconic FD3S forward-sweeping rear door shut line (belt -0.835 -> rocker sill -0.495).
    if (az > 0.66 && p.y >= 0.205 && p.y <= 0.875 && p.x > -0.94 && p.x < -0.42) {
        const float t = saturate((0.70 - p.y) / 0.495);
        const float x_rd = -0.835 + 0.340 * pow(t, 1.85);
        const float d = p.x - x_rd;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = normalize(float3(1.0, 1.15 * pow(max(t, 1e-3), 0.85), 0.0));
        }
    }
    // 6) Door lower sill horizontal cut along rocker (y = 0.212, x in [-0.495, +0.470]).
    if (az > 0.66 && p.x >= -0.495 && p.x <= 0.470 && p.y > 0.16 && p.y < 0.27) {
        const float d = p.y - 0.212;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = float3(0.0, 1.0, 0.0);
        }
    }
    // 7) Round fuel filler door, left (-Z) rear quarter only.
    if (p.z < -0.70 && p.x < -1.52 && p.x > -1.82 && p.y > 0.52 && p.y < 0.82) {
        const float2 delta = p.xy - float2(-1.665, 0.668);
        const float r = length(delta);
        const float d = r - 0.072;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            const float2 gr = delta / max(r, 1e-4);
            best_g = float3(gr.x, gr.y, 0.0);
        }
    }
    // 8) Rear bumper-to-quarter horizontal/swept joint below outer Kouki taillight corner.
    if (az > 0.64 && p.x < -1.50 && p.x > -1.96 && p.y > 0.46 && p.y < 0.72) {
        const float t = saturate((-1.54 - p.x) / 0.36);
        const float y_rb = mix(0.495, 0.680, smoothstep(0.0, 1.0, t));
        const float d = p.y - y_rb;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = normalize(float3(0.45, 1.0, 0.0));
        }
    }
    // 9) Rear hatch liftback outer seam on upper deck flanking the bubble rear glass.
    if (p.y > 0.80 && p.x < -1.58 && p.x > -1.98 && az > 0.46 && az < 0.62) {
        const float d = az - 0.545;
        if (abs(d) < abs(best_d)) {
            best_d = d;
            best_g = float3(0.0, 0.0, sz);
        }
    }
    return float4(best_d, best_g);
}

// Analytical self-occlusion for the FD3S body in car-local space (grounds wing, arches & scoop).
float fd3s_car_ao(float3 p, float3 N) {
    float ao = 1.0;
    const float az = abs(p.z);
    // 1) Under-wing shadow cast softly onto the rear decklid beneath the Series 8 airfoil blade.
    if (p.x < -1.68 && p.y > 0.78 && p.y < 0.97 && az < 0.66) {
        const float wx = 1.0 - smoothstep(0.06, 0.22, abs(p.x + 1.93));
        const float wz = 1.0 - smoothstep(0.50, 0.66, az);
        const float wy = smoothstep(0.78, 0.86, p.y) * (1.0 - smoothstep(0.91, 0.96, p.y));
        ao *= 1.0 - 0.44 * wx * wz * wy * saturate(N.y * 0.8 + 0.2);
    }
    // 2) Wheel-arch cavity & rolled fender-lip return darkening around all 4 wheel wells.
    const float d_af = length(p.xy - float2(1.2125, 0.320));
    const float d_ar = length(p.xy - float2(-1.2125, 0.320));
    const float d_arch = min(d_af, d_ar);
    const float arch_in = (1.0 - smoothstep(0.345, 0.395, d_arch)) * (1.0 - smoothstep(0.81, 0.865, az));
    ao *= 1.0 - 0.58 * arch_in;
    // 3) Stamped front fender extraction D-scoop depth darkening (x in 0.52..0.79, y in 0.20..0.50).
    if (p.x > 0.52 && p.x < 0.79 && p.y > 0.20 && p.y < 0.50 && az > 0.76) {
        const float sx = 1.0 - smoothstep(0.06, 0.14, abs(p.x - 0.68));
        const float sy = 1.0 - smoothstep(0.07, 0.15, abs(p.y - 0.345));
        const float depth = 1.0 - smoothstep(0.785, 0.842, az);
        ao *= 1.0 - 0.52 * sx * sy * depth;
    }
    // 4) Soft lower rocker undercut & tucked bumper apron bounce darkening.
    ao *= mix(0.62, 1.0, smoothstep(0.12, 0.34, p.y));
    return ao;
}

// Khronos PBR Neutral tone mapper (zero hue shift on saturated Vintage Red & brake lamps).
float3 tonemap_pbr_neutral(float3 color) {
    const float start_compression = 0.8 - 0.04;
    const float desaturation = 0.15;
    const float x = min(color.r, min(color.g, color.b));
    const float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    const float peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) return saturate(color);
    const float d = 1.0 - start_compression;
    const float new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / peak;
    const float g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return saturate(mix(color, float3(new_peak), g));
}

// IEC 61966-2-1 sRGB helpers for accurate 1-LSB sRGB-space dithering.
float3 linear_to_srgb(float3 c) {
    const float3 lo = c * 12.92;
    const float3 hi = 1.055 * pow(max(c, float3(0.0)), float3(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= float3(0.0031308));
}

float3 srgb_to_linear(float3 c) {
    const float3 lo = c / 12.92;
    const float3 hi = pow(max((c + 0.055) / 1.055, float3(0.0)), float3(2.4));
    return select(hi, lo, c <= float3(0.04045));
}

// Filament GGX microfacet functions.
float d_ggx(float ndh, float a) {
    const float a2 = a * a;
    const float denom = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * denom * denom, 1e-6);
}

float v_smith_ggx_correlated(float ndv, float ndl, float a) {
    const float a2 = a * a;
    const float gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
    const float gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

float3 f_schlick(float u, float3 f0) {
    const float f = pow(saturate(1.0 - u), 5.0);
    return f0 + (1.0 - f0) * f;
}

float f_schlick_scalar(float u, float f0) {
    return f0 + (1.0 - f0) * pow(saturate(1.0 - u), 5.0);
}

// Closed-form analytical crevice AO for the Tokyo B2F garage geometry.
float garage_ao(float3 P, float3 N) {
    // Wall-floor and wall-ceiling junctions.
    const float d_wall = min(min(P.x + 42.0, 42.0 - P.x), min(P.z + 26.0, 26.0 - P.z));
    const float d_floor = max(P.y, 0.0);
    const float d_ceil = max(3.2 - P.y, 0.0);
    float ao = 1.0;
    ao *= mix(0.46, 1.0, smoothstep(0.0, 1.25, max(d_wall, d_floor)));
    ao *= mix(0.55, 1.0, smoothstep(0.0, 0.95, max(d_wall, d_ceil)));

    // 17-pillar lattice (exact coordinates from physics/src/garage.cpp).
    const float px_outer = clamp(round((P.x - 6.0) / 12.0), -3.0, 2.0) * 12.0 + 6.0;
    const float pz_outer = P.z < 0.0 ? -13.5 : 13.5;
    const float2 q_outer = abs(P.xz - float2(px_outer, pz_outer)) - float2(0.45);
    const float d_outer = length(max(q_outer, 0.0));

    const float px_mid = clamp(round(P.x / 12.0), -2.0, 2.0) * 12.0;
    const float2 q_mid = abs(P.xz - float2(px_mid, 0.0)) - float2(0.45);
    const float d_mid = length(max(q_mid, 0.0));

    const float d_pillar = min(d_outer, d_mid);
    if (N.y > 0.65) {
        // Floor contact shadow around every pillar base and corner jersey barrier.
        ao *= mix(0.34, 1.0, smoothstep(0.0, 1.15, d_pillar));
        const float2 corner_d = abs(abs(P.xz) - float2(39.4, 23.4));
        const float d_barrier = max(abs(corner_d.x + corner_d.y) * 0.7071 - 0.35,
                                    abs(corner_d.x - corner_d.y) * 0.7071 - 1.65);
        ao *= mix(0.42, 1.0, smoothstep(0.0, 0.85, max(d_barrier, 0.0)));
    } else if (N.y < -0.65) {
        // Ceiling slab crevice darkening next to longitudinal and cross beams.
        const float dz_beam = min(abs(P.z), abs(abs(P.z) - 13.5));
        const float dx_beam = abs(P.x - clamp(round(P.x / 6.0), -5.0, 5.0) * 6.0);
        const float d_beam = min(max(dz_beam - 0.25, 0.0), max(dx_beam - 0.22, 0.0));
        ao *= mix(0.55, 1.0, smoothstep(0.0, 0.75, d_beam));
    } else {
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
                     thread float3& accum_diff, thread float3& accum_spec) {
    const float3 L0 = light_center + float3(-0.60, 0.0, 0.0) - P;
    const float3 L1 = light_center + float3(0.60, 0.0, 0.0) - P;
    const float d0 = length(L0);
    const float d1 = length(L1);
    const float d_mid = 0.5 * (d0 + d1);
    if (d_mid > 24.5) return;

    const float window = 1.0 - smoothstep(15.5, 24.0, d_mid);
    const float3 L_mid = 0.5 * (L0 + L1);
    const float3 L_mid_n = L_mid / max(length(L_mid), 1e-4);
    // Industrial reflector troffers direct light mostly downward, with soft side spill.
    const float troffer = 0.30 + 0.70 * saturate(L_mid_n.y);

    // Line-segment diffuse irradiance (Karis Eq. 15-16).
    const float ndl0 = dot(N, L0) / max(d0, 1e-4);
    const float ndl1 = dot(N, L1) / max(d1, 1e-4);
    const float e_diff = 2.0 * saturate(0.5 * (ndl0 + ndl1)) /
                         max(d0 * d1 + dot(L0, L1) + 2.2, 1.0);
    const float3 rad = light_color * (intensity * troffer * window);
    accum_diff += (c_diff / kPi) * rad * e_diff;

    // Representative point on the tube segment closest to reflection ray R (Karis v2 Eq. 19 + 11).
    const float3 Ld = L1 - L0;
    const float r_dot_l0 = dot(R, L0);
    const float r_dot_ld = dot(R, Ld);
    const float l0_dot_ld = dot(L0, Ld);
    const float ld_len2 = dot(Ld, Ld);
    const float denom = max(ld_len2 - r_dot_ld * r_dot_ld, 1e-4);
    const float t = saturate((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom);
    const float3 L_seg = L0 + t * Ld;

    // Tube radius shift toward ray R (v2 sign-corrected: (L.r)*r - L).
    const float tube_r = 0.06;
    const float3 center_to_ray = dot(L_seg, R) * R - L_seg;
    const float ctr_len = length(center_to_ray);
    const float3 L_rep = L_seg + center_to_ray * saturate(tube_r / max(ctr_len, 1e-4));

    const float d_rep = max(length(L_rep), 0.15);
    const float3 L = L_rep / d_rep;
    const float ndl = saturate(dot(N, L));
    if (ndl <= 1e-4) return;

    const float ndv = max(dot(N, V), 1e-4);
    const float3 H = normalize(L + V);
    const float ndh = saturate(dot(N, H));
    const float ldh = max(dot(L, H), 1e-4);

    // Distance attenuation + roughness-widening energy normalization (Karis Eq. 10/14).
    const float atten = 1.0 / (d_rep * d_rep + 1.4);
    const float a_prime = saturate(alpha + tube_r / (3.0 * d_rep));
    const float norm_base = (alpha / a_prime) * (alpha / a_prime);
    const float D = d_ggx(ndh, a_prime);
    const float Vis = v_smith_ggx_correlated(ndv, ndl, alpha);
    const float3 F = f_schlick(ldh, f0);
    float3 spec_lobe = (D * Vis * norm_base) * F;

    if (clearcoat > 0.001) {
        const float cc_a_prime = saturate(cc_alpha + tube_r / (3.0 * d_rep));
        const float cc_norm = (cc_alpha / cc_a_prime) * (cc_alpha / cc_a_prime);
        const float Dc = d_ggx(ndh, cc_a_prime);
        const float Vc = 0.25 / max(ldh * ldh, 1e-3);
        const float Fc = f_schlick_scalar(ldh, 0.04) * clearcoat;
        spec_lobe = spec_lobe * (1.0 - Fc) + float3(Dc * Vc * Fc * cc_norm);
    }

    accum_spec += spec_lobe * rad * (atten * ndl * 0.95);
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
    if (m == 11) {  // multi-lobe car underbody + 4-tire contact shadow (uv in colour.rg)
        const float2 uv = in.color.xy;
        // Wide ambient penumbra + tight deep sill core matching 4.285 x 1.760 m on 5.0 x 2.6 m quad.
        const float2 q_wide = abs(uv) - float2(0.76, 0.56);
        const float d_wide = length(max(q_wide, 0.0)) + min(max(q_wide.x, q_wide.y), 0.0);
        const float a_wide = (1.0 - smoothstep(-0.08, 0.30, d_wide)) * 0.56;

        const float2 q_core = abs(uv) - float2(0.73, 0.53);
        const float d_core = length(max(q_core, 0.0)) + min(max(q_core.x, q_core.y), 0.0);
        const float a_core = (1.0 - smoothstep(-0.06, 0.14, d_core)) * 0.72;

        // Four tight dark tire-contact ellipses at (+/-1.2125/2.50, +/-0.73/1.30).
        const float2 tire_delta = (abs(uv) - float2(0.485, 0.562)) / float2(0.165, 0.145);
        const float a_tire = (1.0 - smoothstep(0.35, 1.15, length(tire_delta))) * 0.82;

        const float a = min(1.0 - (1.0 - a_wide) * (1.0 - a_core) * (1.0 - a_tire), 0.90) * in.alpha_scale;
        return float4(0.0, 0.0, 0.0, a);
    }
    if (m == 10) {  // skid mark: colour.x = across (-1..1), colour.z = alpha
        const float edge = 1.0 - smoothstep(0.52, 1.0, abs(in.color.x));
        const float grain = 0.72 + 0.28 * vnoise(P.xz * 12.0);
        return float4(0.008, 0.009, 0.010, saturate(in.color.z * edge * grain * in.alpha_scale));
    }
    if (m == 12) {  // tyre smoke billboard: uv in colour.rg, alpha in colour.b
        const float r = length(in.color.xy);
        const float puff = 1.0 - smoothstep(0.15, 1.0, r);
        const float n = 0.65 + 0.35 * vnoise(in.color.xy * 2.5 + float2(time * 0.4, P.y));
        const float floor_fade = smoothstep(0.0, 0.40, P.y);
        const float fogf = 1.0 - exp(-fu.fog.a * dist);
        float3 c = mix(float3(0.40, 0.43, 0.47) * exposure, fu.fog.rgb, fogf);
        c = tonemap_pbr_neutral(c);
        return float4(c, saturate(puff * n * floor_fade * in.color.z * in.alpha_scale));
    }
    if (m == 21) {  // exhaust flame billboard: uv in colour.rg, heat in colour.b
        const float r = length(in.color.xy);
        const float core = 1.0 - smoothstep(0.0, 0.55, r);
        const float glow = 1.0 - smoothstep(0.15, 1.0, r);
        const float n = 0.70 + 0.30 * vnoise(in.color.xy * 3.0 + float2(time * 31.0, P.x * 9.0));
        const float h = sqrt(saturate(in.color.z));
        const float3 c = mix(float3(1.0, 0.42, 0.06), float3(1.0, 0.93, 0.72), core * h);
        return float4(c, saturate(glow * n * h * 2.4 * in.alpha_scale));
    }

    float3 N = normalize(in.normal);
    if (dot(N, V) < 0.0) N = -N;  // geometry is double-sided; light the side we see
    const float ndv = max(dot(N, V), 1e-4);

    float3 base = in.color;
    float3 emissive = float3(0.0);
    float metallic = 0.0;
    float roughness = 0.78;
    float clearcoat = 0.0;
    float cc_roughness = 0.08;
    float env_scale = 0.35;
    float out_alpha = in.alpha_scale;
    bool is_garage = false;
    bool pure_emissive = false;

    float car_ao_mul = 1.0;

    if (m == 1 || m == 9) {  // epoxy-sealed concrete slab / worn floor paint
        is_garage = true;
        const float fp = max(length(fwidth(P.xz)), 1e-4);
        const float n1 = fbm_filtered(P.xz * 0.32, fp * 0.32);
        const float n2 = mix(0.5, vnoise(P.xz * 2.8), 1.0 - smoothstep(0.25, 0.85, fp * 2.8));
        const float puddle = smoothstep(0.50, 0.82, fbm_filtered(P.xz * 0.12 + float2(7.3, 1.9), fp * 0.12));
        const float tone = 0.84 + 0.32 * n1 + 0.10 * (n2 - 0.5);
        // Analytic X + Z 6 m x 6 m sawn expansion joints (zero shimmer at grazing angles).
        const float jx = filtered_pulse(P.x / 6.0 + 0.5, 0.007);
        const float jz = filtered_pulse(P.z / 6.0 + 0.5, 0.007);
        const float joint = max(jx, jz);
        if (m == 9) {
            const float wear = smoothstep(0.22, 0.58, n2 * 0.55 + n1 * 0.55);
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
        const float bar_z = filtered_pulse(P.z * 28.0, 0.38);
        const float bar_x = filtered_pulse(P.x * 12.0, 0.22);
        const float metal_mask = max(bar_z, bar_x);
        base = mix(float3(0.012, 0.014, 0.016), float3(0.46, 0.49, 0.52), metal_mask);
        metallic = mix(0.0, 0.88, metal_mask);
        roughness = mix(0.90, 0.34, metal_mask);
        env_scale = mix(0.05, 0.85, metal_mask);
    } else if (m == 2) {  // antialiased diagonal pillar hazard stripes
        is_garage = true;
        const float stripe = filtered_pulse((P.x + P.y + P.z) * 2.2, 0.5);
        const float fp = max(length(fwidth(P.xy + P.zz)), 1e-4);
        const float scuff = 0.84 + 0.16 * mix(0.5, vnoise(P.xy * 7.5 + P.zz), 1.0 - smoothstep(0.25, 0.8, fp * 7.5));
        const float bumper_rub = 1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.18, abs(P.y - 0.48)));
        base = mix(float3(0.018, 0.019, 0.022), float3(0.84, 0.58, 0.045), stripe) * scuff * bumper_rub;
        roughness = mix(0.75, 0.52, stripe);
        env_scale = 0.25;
    } else if (m == 0) {  // painted concrete walls, pillars, ceiling beams, signs
        is_garage = true;
        const float fp = max(length(fwidth(P.xy + P.zy)), 1e-4);
        const float grain = 0.92 + 0.16 * fbm_filtered(P.xy * 0.45 + P.zy * 0.35, fp * 0.45);
        base *= grain;
        roughness = 0.82;
        env_scale = 0.15;
    } else if (m == 3) {  // always-on emissive (fluorescent tubes, exit signs)
        emissive = base * 2.2;
        pure_emissive = true;
    } else if (m == 13) {  // flickering tube #13 (warmer failing ballast tint)
        const float fl = fu.params.z;
        emissive = mix(base * float3(1.0, 0.88, 0.72), base, fl) * (2.2 * fl);
        pure_emissive = true;
    } else if (m == 8) {  // Kouki KOITO 220-61859 circular red pillow-grid Fresnel tail/brake optics
        const float brk = fu.params.y;
        const float3 tp = body_design_pos(in.local_pos);
        const float az = abs(tp.z);
        // Nearest circular crimson Kouki reflector center (|z| in {0.445, 0.540}, y = 0.764).
        const float cz = (az < 0.492) ? 0.445 : 0.540;
        const float2 d = float2(az - cz, tp.y - 0.764);
        const float r_norm = saturate(length(d) / 0.039);
        // Fine 4.2 mm rectangular pillow-grid micro-lens optics + concentric Fresnel rings (spirit_r_8).
        const float fp_p = max(length(fwidth(d * 235.0)), 1e-3);
        const float grid_w = 1.0 - smoothstep(0.25, 0.85, fp_p);
        const float pillow =
            mix(0.65, 0.45 + 0.55 * (0.5 + 0.5 * cos(d.x * 1450.0)) * (0.5 + 0.5 * cos(d.y * 1450.0)),
                grid_w);
        const float ring = 0.78 + 0.22 * cos(r_norm * 18.0);
        const float core = exp(-r_norm * r_norm * 2.2);
        const float rim = 1.0 - 0.48 * smoothstep(0.76, 1.0, r_norm);
        const float optic = (0.48 + 0.85 * core) * pillow * ring * rim;
        const float3 crimson = mix(float3(0.78, 0.015, 0.010), float3(1.0, 0.14, 0.03), core * (0.25 + 0.55 * brk));
        base = float3(0.45, 0.012, 0.008) * pillow;
        roughness = 0.10;
        clearcoat = 1.0;
        cc_roughness = 0.04;
        env_scale = 1.15;
        emissive = crimson * (0.62 + 2.25 * brk) * optic;
    } else if (m == 17) {  // center CHMSL brake strip
        const float brk = fu.params.y;
        if (brk > 0.02) {
            emissive = float3(1.0, 0.025, 0.015) * (2.4 * brk);
            pure_emissive = true;
        } else {
            base = float3(0.10, 0.012, 0.010);
            roughness = 0.15;
            clearcoat = 0.8;
            cc_roughness = 0.08;
            env_scale = 0.8;
        }
    } else if (m == 16) {  // lower-bumper white reverse lamp
        const float rev = fu.extra.x;
        if (rev > 0.02) {
            emissive = float3(0.95, 0.97, 1.0) * (2.6 * rev);
            pure_emissive = true;
        } else {
            base = float3(0.32, 0.34, 0.36);
            roughness = 0.14;
            clearcoat = 0.7;
            cc_roughness = 0.08;
            env_scale = 0.8;
        }
    } else if (m == 18) {  // pop-up fluted glass headlamp (Koito rounded-rect ribbed optics)
        const float hl = fu.head_pos.w;
        // Procedural vertical Fresnel glass lens fluting + horizontal beam prism band + warm core.
        const float fp_fl = max(fwidth(in.local_pos.z * 320.0), 1e-3);
        const float flutes = mix(0.5, 0.5 + 0.5 * sin(in.local_pos.z * 320.0),
                                 1.0 - smoothstep(0.25, 0.85, fp_fl));
        const float h_rib_fp = max(fwidth(in.local_pos.y * 180.0), 1e-3);
        const float h_ribs = mix(0.5, 0.5 + 0.5 * sin(in.local_pos.y * 180.0),
                                 1.0 - smoothstep(0.25, 0.85, h_rib_fp));
        // Local headlamp lens center is face_c = (0.258, -0.180, 0.0), half-extents (0.079, 0.042).
        const float2 luv = float2(in.local_pos.z / 0.079, (in.local_pos.y + 0.180) / 0.042);
        const float radial = saturate(1.0 - length(luv));
        const float center_band = 1.0 - smoothstep(0.18, 0.65, abs(luv.y));
        const float glass_tex = 0.52 + 0.34 * flutes + 0.14 * h_ribs;
        if (hl > 0.05) {
            const float beam = (0.28 + 0.45 * center_band + 1.35 * radial * radial) * glass_tex;
            const float3 warm_halo = mix(float3(0.76, 0.83, 0.90), float3(1.0, 0.94, 0.76), radial);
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
    } else if (m == 24) {  // faceted deep amber turn-signal multi-reflector (Series 8 combo / Kouki)
        const float facet = 0.5 + 0.5 * sin(in.local_pos.y * 440.0) * cos(in.local_pos.z * 440.0);
        const float hl = fu.head_pos.w;
        base = mix(float3(0.76, 0.24, 0.006), float3(1.0, 0.46, 0.016), 0.32 + 0.58 * facet);
        metallic = 0.56;
        roughness = 0.12 + 0.08 * (1.0 - facet);
        clearcoat = 1.0;
        cc_roughness = 0.04;
        env_scale = 1.40;
        if (in.local_pos.x > 1.0 && hl > 0.05) {
            emissive = float3(1.0, 0.42, 0.015) * (0.42 * hl * (0.65 + 0.55 * facet));
        }
    } else if (m == 25) {  // curved acrylic lamp cover (clear front almond vs smoked rear Kouki)
        const bool is_smoked = in.color.r < 0.5;
        base = is_smoked ? float3(0.012, 0.010, 0.014) : float3(0.06, 0.07, 0.08);
        roughness = 0.03;
        clearcoat = 1.0;
        cc_roughness = 0.03;
        env_scale = is_smoked ? 1.85 : 1.75;
        const float f_lens = f_schlick_scalar(ndv, 0.055);
        out_alpha = is_smoked
                        ? clamp(mix(0.36, 0.88, f_lens) * in.alpha_scale, 0.34, 0.90)
                        : clamp(mix(0.14, 0.72, f_lens) * in.alpha_scale, 0.12, 0.76);
    } else if (m == 4) {  // FD3S dual-lobe clearcoat paint w/ panel shut lines, bevels, flop & mica flake
        const float3 dpx_l = dfdx(in.local_pos);
        const float3 dpy_l = dfdy(in.local_pos);
        const bool is_main_body = (in.local_pos.y > 0.11);
        const float flop = mix(0.66, 1.12, pow(ndv, 0.56));
        base = fu.paint_color.rgb * in.color * flop;
        metallic = fu.paint_color.w;
        roughness = mix(0.24, 0.29, metallic);
        clearcoat = 1.0;
        cc_roughness = 0.042;
        env_scale = 1.65;

        // Anti-aliased triplanar micro-flake sparkle (visible up close on metallic/mica finishes).
        if (metallic > 0.08) {
            const float3 fp_cell = in.local_pos * 1550.0;
            const float foot = length(dpx_l * 1550.0) + length(dpy_l * 1550.0);
            const float flake_vis = (1.0 - smoothstep(0.45, 1.35, foot)) * saturate(metallic * 1.4);
            if (flake_vis > 0.01) {
                const float3 cell = floor(fp_cell);
                const float h1 = hash21(cell.xy + cell.z * 37.1);
                const float h2 = hash21(cell.yz + cell.x * 53.7);
                const float sparkle = smoothstep(0.72, 0.98, h1);
                base *= 1.0 + 0.24 * sparkle * flake_vis;
                N = normalize(N + float3(h1 - 0.5, h2 - 0.5, (h1 + h2) * 0.5 - 0.5) *
                                      (0.06 * flake_vis));
            }
        }

        if (is_main_body) {
            car_ao_mul = fd3s_car_ao(body_design_pos(in.local_pos), N);
            // Shut lines filtered by their analytic screen footprint, with a world-space micro-bevel.
            const float4 seam = eval_fd3s_panel_seam(body_design_pos(in.local_pos));
            const float sd = seam.x;
            const float ad = abs(sd);
            if (ad < 0.018) {
                const float fw = max(abs(dot(dpx_l, seam.yzw)) + abs(dot(dpy_l, seam.yzw)), 0.00055);
                const float gap = 1.0 - smoothstep(0.0010 - fw, 0.0016 + fw, ad);
                const float seam_ao = 1.0 - 0.34 * (1.0 - smoothstep(0.0014, 0.013, ad));
                // Transform analytical seam gradient into world space via car forward vector.
                const float2 fwd_xz = fu.head_dir.xz;
                const float fwd_len = max(length(fwd_xz), 1e-4);
                const float3 fwd_w = float3(fwd_xz.x / fwd_len, 0.0, fwd_xz.y / fwd_len);
                const float3 right_w = float3(-fwd_w.z, 0.0, fwd_w.x);
                const float3 g_w =
                    fwd_w * seam.y + float3(0.0, 1.0, 0.0) * seam.z + right_w * seam.w;
                const float3 g_t = g_w - N * dot(g_w, N);
                const float gt_len = length(g_t);
                if (gt_len > 1e-4) {
                    const float bev_zone =
                        smoothstep(0.0012, 0.0025, ad) * (1.0 - smoothstep(0.0025, 0.0078, ad));
                    const float bev_atten = 1.0 - smoothstep(0.0025, 0.0095, fw);
                    const float sgn = (sd >= 0.0) ? -1.0 : 1.0;
                    N = normalize(N + (g_t / gt_len) * (sgn * 0.22 * bev_zone * bev_atten));
                }
                base = mix(base * seam_ao, float3(0.004, 0.005, 0.006), gap);
                clearcoat *= (1.0 - gap);
                roughness = mix(roughness, 0.85, gap);
            }
        }
    } else if (m == 5) {  // JDM Fresnel-tinted automotive glass w/ black ceramic frit & rear defroster
        const float edge_d = in.color.r;       // 0 at black weatherstrip -> 1 at 48 mm inward
        const float is_hatch = in.color.g;     // 1 on compound-curved bubble rear hatch
        const float is_windshield = in.color.b;
        const float3 gp = body_design_pos(in.local_pos);  // visor/defroster on the design grid
        // Solid black ceramic frit border (0..18 mm) fading via fine dot-matrix (18..32 mm).
        const float frit_solid = 1.0 - smoothstep(0.32, 0.42, edge_d);
        const float dot_grid =
            0.5 + 0.5 * sin(in.local_pos.x * 460.0) * sin((in.local_pos.y + in.local_pos.z) * 460.0);
        const float frit_dots =
            (1.0 - smoothstep(0.40, 0.72, edge_d)) * smoothstep(0.38, 0.78, dot_grid);
        const float frit = saturate(max(frit_solid, frit_dots * 0.75));

        // Subtle upper windshield sun-visor shade band behind rearview mirror.
        const float visor = is_windshield * smoothstep(1.09, 1.155, gp.y) * 0.38;

        // 12 fine horizontal copper-brown rear-hatch defroster filaments + twin vertical busbars.
        const float def_line =
            is_hatch * step(0.45, edge_d) * step(abs(gp.z), 0.46) *
            filtered_pulse(gp.x * 16.5, 0.036);
        const float def_bus =
            is_hatch * step(0.40, edge_d) *
            (1.0 - smoothstep(0.002, 0.006, abs(abs(gp.z) - 0.455)));
        const float defroster = max(def_line, def_bus);

        base = mix(float3(0.014, 0.030, 0.028), float3(0.006, 0.007, 0.008), max(frit, visor));
        base = mix(base, float3(0.28, 0.14, 0.05), defroster * 0.75);
        roughness = mix(0.04, 0.22, frit);
        clearcoat = 0.0;
        env_scale = mix(1.65, 0.55, frit);
        const float f_glass = f_schlick_scalar(ndv, 0.05);
        // Crystal-clear JDM automotive glazing revealing red Recaros, Kevlar backs & RHD Nardi cabin!
        const float clear_alpha = mix(0.25, 0.90, f_glass);
        out_alpha = clamp(max(max(clear_alpha, frit * 0.96), max(visor * 0.65, defroster * 0.55)) *
                              in.alpha_scale,
                          0.22, 0.97);
    } else if (m == 6) {  // vulcanized rubber (Potenza tires with tread/sidewall detail, pillar guards)
        const float r_wheel = length(in.local_pos.xy);
        const float az = abs(in.local_pos.z);
        // Tire meshes live in wheel-local space (r in [0.21, 0.325], |z| < 0.14); garage guards live at large P.
        if (r_wheel > 0.20 && r_wheel < 0.335 && az < 0.145) {
            const float is_tread = smoothstep(0.296, 0.312, r_wheel);
            // Four circumferential rain channels + angled directional shoulder sipes.
            const float groove =
                max(filtered_pulse((in.local_pos.z + 0.072) / 0.048, 0.20),
                    filtered_pulse((in.local_pos.z + 0.024) / 0.048, 0.20)) *
                step(az, 0.095);
            const float theta = atan2(in.local_pos.y, in.local_pos.x);
            const float sipe_phase = theta * (56.0 / (2.0 * kPi)) + az * 14.0;
            const float sipe = filtered_pulse(sipe_phase, 0.16) * smoothstep(0.025, 0.085, az);
            const float tread_cut = max(groove, sipe * 0.65) * is_tread;

            // Subtle Bridgestone Potenza sidewall shoulder blocks, styling rings & lettering band.
            const float shoulder_lug =
                filtered_pulse(theta * (64.0 / (2.0 * kPi)), 0.42) *
                smoothstep(0.284, 0.302, r_wheel) * (1.0 - smoothstep(0.304, 0.314, r_wheel));
            const float ring1 = 1.0 - smoothstep(0.001, 0.0045, abs(r_wheel - 0.232));
            const float ring2 = 1.0 - smoothstep(0.001, 0.0045, abs(r_wheel - 0.280));
            const float letter_band =
                smoothstep(0.242, 0.248, r_wheel) * (1.0 - smoothstep(0.270, 0.276, r_wheel));
            const float rib = filtered_pulse(theta * (132.0 / (2.0 * kPi)), 0.48) * letter_band * 0.28;
            const float sidewall_mod =
                (1.0 - is_tread) * (0.28 * max(ring1, ring2) + rib + 0.35 * shoulder_lug);

            const float3 rubber_base = mix(float3(0.056, 0.060, 0.066), float3(0.044, 0.046, 0.051), is_tread);
            base = rubber_base * (1.0 - 0.58 * tread_cut) + float3(0.022, 0.024, 0.027) * sidewall_mod;
            roughness = mix(0.54, 0.72, is_tread) + 0.14 * tread_cut;
            env_scale = mix(0.46, 0.24, is_tread);
        } else {
            roughness = 0.84;
            env_scale = 0.18;
        }
    } else if (m == 7) {  // forged alloy wheels (BBS hyper-silver), exhaust, ducts, convex mirrors
        metallic = 0.92;
        roughness = 0.18;
        env_scale = 1.25;
    } else if (m == 22) {  // Spirit R 314 mm cross-drilled ventilated cast-iron brake rotor
        const float r_rot = length(in.local_pos.xy);
        const float theta = atan2(in.local_pos.y, in.local_pos.x);
        const float rot_fw = max(length(fwidth(in.local_pos.xy)), 0.00075);
        // Fine concentric lathe / pad-sweep score lines.
        const float fp_r = max(fwidth(r_rot * 360.0), 1e-3);
        const float sweep = mix(0.5, 0.5 + 0.5 * sin(r_rot * 360.0), 1.0 - smoothstep(0.25, 0.85, fp_r));
        // 10 curved arcs x 3 cross-drilled cooling holes with bright machined chamfered rims.
        float hole = 0.0;
        float hole_rim = 0.0;
        if (r_rot > 0.092 && r_rot < 0.152) {
            const float sector = 2.0 * kPi / 10.0;
            const float curved_a = theta + (r_rot - 0.105) * 4.2;
            const float a_cell = fract(curved_a / sector + 0.5) * sector - 0.5 * sector;
            for (int k = 0; k < 3; ++k) {
                const float r_h = 0.105 + 0.0175 * float(k);
                const float d_h = length(float2(r_rot - r_h, a_cell * r_h));
                hole = max(hole, 1.0 - smoothstep(0.0024 - rot_fw, 0.0024 + rot_fw, d_h));
                hole_rim = max(hole_rim, smoothstep(0.0022, 0.0029, d_h) *
                                             (1.0 - smoothstep(0.0032, 0.0044, d_h)));
            }
        }
        // Subtle lathe-turned radial anisotropic "bowtie" highlight modulation across rotor face.
        const float aniso = 0.88 + 0.24 * pow(abs(sin(theta * 2.0 + 0.55)), 1.6);
        const float3 iron = base * ((0.84 + 0.26 * sweep) * aniso + 0.22 * hole_rim);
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
        const float3 design_pos = body_design_pos(in.local_pos);
        if (in.local_pos.y > 0.11 && abs(design_pos.x) < 2.20) {
            car_ao_mul = fd3s_car_ao(design_pos, N);
        }
    } else if (m == 15) {  // glossy smoked acrylic (tail fascia garnish, mirror lens)
        roughness = 0.12;
        clearcoat = 0.85;
        cc_roughness = 0.06;
        env_scale = 1.15;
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
        const float alpha = max(roughness * roughness, 0.045);
        const float cc_alpha = max(cc_roughness * cc_roughness, 0.045);
        const float3 f0 = mix(float3(0.04), base, metallic);
        const float3 c_diff = base * (1.0 - metallic);

        // Recompute reflection vector after any procedural seam bevel or micro-flake normal tweak.
        const float3 R_surf = reflect(-V, N);
        const float ndv_s = max(dot(N, V), 1e-4);

        // Hemispheric garage bounce ambient + closed-form analytical crevice AO.
        const float3 hemi = mix(float3(0.095, 0.103, 0.114), float3(0.125, 0.132, 0.142), N.y * 0.5 + 0.5);
        const float ao = is_garage ? garage_ao(P, N) : (mix(0.68, 1.0, smoothstep(0.08, 0.55, P.y)) * car_ao_mul);
        float3 diff_acc = (c_diff / kPi) * (hemi * ao * 2.9);
        float3 spec_acc = float3(0.0);

        // 20 nearest 1.2 m fluorescent tube area lights (cooler ~4600K commercial tint).
        const float3 tube_color = float3(0.92, 0.98, 1.00);
        const int count = clamp(int(fu.params.x + 0.5), 0, 20);
        for (int i = 0; i < count; ++i) {
            eval_tube_light(P, N, V, R_surf, fu.lights[i].xyz, fu.lights[i].w, tube_color,
                            c_diff, f0, alpha, clearcoat, cc_alpha, diff_acc, spec_acc);
        }

        // Forward headlight beam (dual-lamp spread from nose; never back-lights the nose itself).
        if (fu.head_pos.w > 0.05) {
            const float3 hd = normalize(fu.head_dir.xyz);
            const float3 to_p = P - fu.head_pos.xyz;
            const float fwd_proj = dot(to_p, hd);
            if (fwd_proj > 0.05) {
                const float d = length(to_p);
                const float3 L = -to_p / max(d, 1e-4);
                const float cone = smoothstep(0.76, 0.94, dot(-L, hd));
                const float att = (24.0 * fu.head_pos.w) * cone / (1.0 + 0.055 * d * d);
                const float ndl = saturate(dot(N, L));
                const float3 head_rgb = float3(1.0, 0.94, 0.78);
                diff_acc += (c_diff / kPi) * head_rgb * (ndl * att);
                const float3 H = normalize(L + V);
                const float D = d_ggx(saturate(dot(N, H)), alpha);
                const float Vis = v_smith_ggx_correlated(ndv_s, max(ndl, 1e-4), alpha);
                const float head_spec_scale = is_garage ? 0.18 : 0.40;
                spec_acc += (D * Vis) * f_schlick(max(dot(L, H), 1e-4), f0) * head_rgb * (ndl * att * head_spec_scale);
            }
        }

        // Atmospheric red taillight/brake ground bounce + white reverse-lamp bounce behind the car.
        {
            const float2 fwd_xz = fu.head_dir.xz;
            const float fwd_len = max(length(fwd_xz), 1e-4);
            const float3 fwd_h = float3(fwd_xz.x / fwd_len, 0.0, fwd_xz.y / fwd_len);
            const float3 tail = fu.head_pos.xyz - fwd_h * fu.head_dir.w + float3(0.0, 0.08, 0.0);
            const float3 rear_aim = normalize(-fwd_h + float3(0.0, -0.22, 0.0));
            const float3 Lv = tail - P;
            const float d2 = dot(Lv, Lv);
            if (d2 < 36.0) {
                const float3 L = Lv * rsqrt(max(d2, 1e-5));
                const float rear_cone = smoothstep(0.05, 0.70, dot(-L, rear_aim));
                const float ndl = saturate(dot(N, L));
                const float tail_power = 0.95 + 3.8 * fu.params.y;
                diff_acc += (c_diff / kPi) * float3(1.0, 0.04, 0.025) *
                            (ndl * rear_cone * tail_power / (0.55 + 1.45 * d2));
                if (fu.extra.x > 0.02) {
                    diff_acc += (c_diff / kPi) * float3(0.95, 0.97, 1.0) *
                                (ndl * rear_cone * (3.2 * fu.extra.x) / (0.55 + 1.35 * d2));
                }
            }
        }

        // Dual-lobe environment reflection (roughness-blurred base + crisp clearcoat).
        const float3 f_env = f_schlick(ndv_s, f0);
        float3 refl = environment(R_surf, P, roughness) * f_env * env_scale;
        if (clearcoat > 0.001) {
            const float fc_env = f_schlick_scalar(ndv_s, 0.04) * clearcoat;
            refl = refl * (1.0 - fc_env) + environment(R_surf, P, cc_roughness) * (fc_env * env_scale * 1.15);
        }
        color = diff_acc + spec_acc + refl * mix(0.45, 1.0, ao) + emissive;
    }

    // Subtle cool underground haze, exposure, Khronos PBR Neutral, and 1-LSB sRGB-space dither.
    const float fogf = 1.0 - exp(-fu.fog.a * dist);
    color = mix(color, fu.fog.rgb, fogf);
    color = tonemap_pbr_neutral(color * exposure);
    const float n1 = hash21(in.position.xy + fract(time));
    const float n2 = hash21(in.position.xy + float2(17.3, 41.7) + fract(time));
    const float tri_dither = (n1 - n2) / 255.0;  // triangular PDF in [-1/255, +1/255]
    color = srgb_to_linear(saturate(linear_to_srgb(color) + tri_dither));
    return float4(color, out_alpha);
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
