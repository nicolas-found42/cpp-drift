// drift_drone_render.cpp — Offscreen Metal 4x MSAA top-down drone renderer for the RX-7 Drift TUI.
// Reuses the game's own baked FD3S RX-7 model, 7-story Tokyo parking tower geometry, materials,
// and PBR lighting, upgraded for straight-down overhead drone cinematography: ceiling cutaway with
// solid pillar/wall caps, analytical pillar shadow casting, dramatic overhead light pools, weathered
// concrete with ghost rubber marks, painted ramp arrows, persistent dark rubber tire marks,
// domain-warped light-catching tire smoke, and selective background motion blur + vignette + grain.
//
// Modes:
//   drift_drone_render --still OUT.ppm --width W --height H --fl F --x X --y Y --yaw YAW ...
//   drift_drone_render --serve   (persistent stdin/stdout worker writing RGB24 to POSIX shm_open)

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "drift/garage.hpp"
#include "drift/vehicle.hpp"
#include "mathx.hpp"
#include "meshgen.hpp"
#include "ppm.hpp"
#include "shaders.hpp"

namespace {

using gfx::Color;
using gfx::M4;
using gfx::V3;
using gfx::Vertex;

constexpr std::size_t kMaxLights = 20;
constexpr std::size_t kMaxObstacles = 80;
constexpr float kCutHeight = 2.25f;

// ---------------------------------------------------------------------------
// GPU Uniform Structs (exact 16-byte Metal alignment)
// ---------------------------------------------------------------------------
struct alignas(16) DroneFrameUniforms {
    float view_proj[16];
    float camera_pos[4];       // xyz, w = time (s)
    float fog[4];              // rgb, a = density
    float head_pos_l[4];       // xyz left headlamp, w = headlight intensity
    float head_pos_r[4];       // xyz right headlamp, w = brake glow (0..1)
    float head_dir[4];         // xyz forward, w = tail offset
    float params[4];           // x = light count, y = brake glow, z = flicker, w = exposure
    float extra[4];            // x = reverse glow, y = open air, z = floor_y, w = ceil_h
    float paint_color[4];      // rgb linear body paint base, w = metallic
    float lights[kMaxLights][4];
    float light_colors[kMaxLights][4];
    float obs_count[4];        // x = obstacle count, y = car_mask_flag, z = floor_index, w = unused
};

struct alignas(16) DroneObjectUniforms {
    float model[16];
    float tint[4];  // rgb tint, a = alpha scale; for opaque car objects, bit encoded via extra
    float flags[4]; // x = 1.0 if car object (masked sharp from background motion blur), y = 0
};

struct alignas(16) ObstacleBoxGpu {
    float cx, cz, hx, hz;
    float cos_a, sin_a, h_top, is_pillar;
};

struct alignas(16) PostUniforms {
    float blur_uv[2];     // screen-space background motion blur vector (UV units)
    float resolution[2];  // width, height
    float params[4];      // x = time_s, y = vignette_strength, z = grain_strength, w = reduced_motion
};

// ---------------------------------------------------------------------------
// Embedded Metal Shaders (reusing game's PBR constants + car shape constants)
// ---------------------------------------------------------------------------
constexpr const char* kDroneShadersPrefix = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Vertex {
    packed_float3 pos;
    packed_float3 nrm;
    packed_float3 col;
    float mat;
};

struct DroneFrame {
    float4x4 view_proj;
    float4 camera_pos;
    float4 fog;
    float4 head_pos_l;
    float4 head_pos_r;
    float4 head_dir;
    float4 params;
    float4 extra;
    float4 paint_color;
    float4 lights[20];
    float4 light_colors[20];
    float4 obs_count;
};

struct DroneObject {
    float4x4 model;
    float4 tint;
    float4 flags;
};

struct ObstacleBox {
    float cx, cz, hx, hz;
    float cos_a, sin_a, h_top, is_pillar;
};

struct PostUniforms {
    float2 blur_uv;
    float2 resolution;
    float4 params;
};

struct VOut {
    float4 position [[position]];
    float3 world;
    float3 local_pos;
    float3 normal;
    float3 color;
    float mat [[flat]];
    float alpha_scale [[flat]];
    float car_mask [[flat]];
};

vertex VOut drone_vs(uint vid [[vertex_id]],
                     const device Vertex* verts [[buffer(0)]],
                     constant DroneFrame& fu [[buffer(1)]],
                     constant DroneObject& ou [[buffer(2)]]) {
    const device Vertex& v = verts[vid];
    const float4 wp = ou.model * float4(float3(v.pos), 1.0);
    VOut o;
    o.position = fu.view_proj * wp;
    o.world = wp.xyz;
    o.local_pos = float3(v.pos);
    o.normal = (ou.model * float4(float3(v.nrm), 0.0)).xyz;
    const bool packed_uv = (v.mat > 9.5 && v.mat < 12.5) || (v.mat > 20.5 && v.mat < 21.5);
    o.color = packed_uv ? float3(v.col) : float3(v.col) * ou.tint.rgb;
    o.mat = v.mat;
    o.alpha_scale = ou.tint.a;
    o.car_mask = ou.flags.x;
    return o;
}
)MSL";

constexpr const char* kDroneShadersBody = R"MSL(
constant float kPi = 3.14159265359f;

float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float a = hash21(i);
    float b = hash21(i + float2(1.0f, 0.0f));
    float c = hash21(i + float2(0.0f, 1.0f));
    float d = hash21(i + float2(1.0f, 1.0f));
    float2 u = f * f * (3.0f - 2.0f * f);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm4(float2 p) {
    float s = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        s += a * vnoise(p);
        p = p * 2.04f + float2(17.1f, 9.7f);
        a *= 0.5f;
    }
    return s;
}

float fbm_filtered(float2 p, float footprint) {
    float s = 0.0f;
    float a = 0.5f;
    float freq = 1.0f;
    for (int i = 0; i < 4; ++i) {
        float w = 1.0f - smoothstep(0.25f, 0.75f, footprint * freq);
        s += a * mix(0.5f, vnoise(p), w);
        p = p * 2.03f + float2(17.1f, 9.7f);
        freq *= 2.03f;
        a *= 0.5f;
    }
    return s;
}

float filtered_pulse(float p, float duty) {
    float w = max(fwidth(p), 1e-5f);
    float a = p + 0.5f * w;
    float b = p - 0.5f * w;
    float inv_d = 1.0f / duty;
    float val = (floor(a) + min(fract(a) * inv_d, 1.0f)
               - floor(b) - min(fract(b) * inv_d, 1.0f)) / (inv_d * w);
    return saturate(val);
}

float d_ggx(float ndh, float a) {
    float a2 = a * a;
    float denom = (ndh * ndh) * (a2 - 1.0f) + 1.0f;
    return a2 / max(kPi * denom * denom, 1e-6f);
}

float v_smith_ggx_correlated(float ndv, float ndl, float a) {
    float a2 = a * a;
    float gv = ndl * sqrt(ndv * ndv * (1.0f - a2) + a2);
    float gl = ndv * sqrt(ndl * ndl * (1.0f - a2) + a2);
    return 0.5f / max(gv + gl, 1e-5f);
}

float3 f_schlick(float u, float3 f0) {
    float f = pow(saturate(1.0f - u), 5.0f);
    return f0 + (1.0f - f0) * f;
}

float f_schlick_scalar(float u, float f0) {
    return f0 + (1.0f - f0) * pow(saturate(1.0f - u), 5.0f);
}

// Analytical 2D soft ray-vs-OBB occlusion from floor point P toward light position L.
// Gives real directional shadows radiating off every concrete pillar, barrier, and ramp wall!
float obstacle_shadow(float3 P, float3 Lpos, float floor_y, constant ObstacleBox* obs, int n_obs) {
    float2 o = P.xz;
    float2 d = Lpos.xz - o;
    float seg_len2 = dot(d, d);
    if (seg_len2 < 0.04f) return 1.0f;
    float seg_len = sqrt(seg_len2);
    float2 dir = d / seg_len;
    float local_y = P.y - floor_y;
    float vis = 1.0f;

    for (int i = 0; i < n_obs; ++i) {
        ObstacleBox b = obs[i];
        // Never self-shadow the top cap or upper wall of an obstacle above its own cutaway top
        if (local_y >= b.h_top - 0.35f) continue;
        float2 rel = o - float2(b.cx, b.cz);
        // Fast radial cull before OBB slab test
        float r_bound = b.hx + b.hz + 1.2f;
        float proj = dot(-rel, dir);
        if (proj < -r_bound || proj > seg_len + r_bound) continue;
        float2 perp = rel + dir * clamp(proj, 0.0f, seg_len);
        if (dot(perp, perp) > r_bound * r_bound) continue;

        // Transform segment into OBB local coordinates
        float2 lo = float2(rel.x * b.cos_a + rel.y * b.sin_a,
                           -rel.x * b.sin_a + rel.y * b.cos_a);
        // Skip if query point is already inside this obstacle's own footprint (pillar side/cap)
        if (abs(lo.x) < b.hx + 0.06f && abs(lo.y) < b.hz + 0.06f && local_y > 0.15f) continue;
        float2 ld = float2(dir.x * b.cos_a + dir.y * b.sin_a,
                           -dir.x * b.sin_a + dir.y * b.cos_a);

        // Slab test against expanded soft-penumbra box
        float soft = 0.24f + 0.050f * max(proj, 0.0f);
        float2 half_s = float2(b.hx, b.hz) + float2(soft);
        float2 inv_d = float2(abs(ld.x) > 1e-5f ? 1.0f / ld.x : 1e6f,
                              abs(ld.y) > 1e-5f ? 1.0f / ld.y : 1e6f);
        float2 t0 = (-half_s - lo) * inv_d;
        float2 t1 = ( half_s - lo) * inv_d;
        float2 tmin_v = min(t0, t1);
        float2 tmax_v = max(t0, t1);
        float t_enter = max(tmin_v.x, tmin_v.y);
        float t_exit  = min(tmax_v.x, tmax_v.y);

        if (t_exit > 0.08f && t_enter < seg_len - 0.15f && t_exit > t_enter) {
            float t_mid = clamp(0.5f * (t_enter + t_exit), 0.08f, seg_len);
            float2 q = abs(lo + ld * t_mid) - float2(b.hx, b.hz);
            float sdf = length(max(q, 0.0f)) + min(max(q.x, q.y), 0.0f);
            float occ = 1.0f - smoothstep(-0.08f, soft, sdf);
            float dist_fade = 1.0f - smoothstep(0.6f, 13.0f, t_enter);
            vis *= 1.0f - occ * dist_fade * 0.86f;
            if (vis < 0.06f) return 0.06f;
        }
    }
    return vis;
}

// Analytical floor & crevice ambient occlusion around every real pillar, barrier, and outer wall.
float drone_garage_ao(float3 P, float3 N, bool open_air, float floor_y,
                      constant ObstacleBox* obs, int n_obs) {
    float local_y = P.y - floor_y;
    float d_wall = min(min(P.x + 50.0f, 50.0f - P.x), min(P.z + 44.0f, 44.0f - P.z));
    float d_floor = max(local_y, 0.0f);
    float ao = (local_y < 1.2f) ? mix(0.46f, 1.0f, smoothstep(0.0f, 1.35f, max(d_wall, d_floor))) : 1.0f;
    // Only apply floor-base contact AO on the concrete slab itself (never darken elevated pillar caps!)
    if (N.y > 0.65f && local_y < 0.75f) {
        float min_d = 10.0f;
        for (int i = 0; i < n_obs; ++i) {
            ObstacleBox b = obs[i];
            float2 rel = P.xz - float2(b.cx, b.cz);
            if (abs(rel.x) > b.hx + 2.2f || abs(rel.y) > b.hz + 2.2f) continue;
            float2 lp = float2(rel.x * b.cos_a + rel.y * b.sin_a,
                               -rel.x * b.sin_a + rel.y * b.cos_a);
            float2 q = abs(lp) - float2(b.hx, b.hz);
            float d = length(max(q, 0.0f));
            min_d = min(min_d, d);
        }
        ao *= mix(0.32f, 1.0f, smoothstep(0.0f, 1.30f, min_d));
    } else if (N.y > -0.5f && local_y < 1.2f) {
        ao *= mix(0.58f, 1.0f, smoothstep(0.0f, 0.65f, d_floor));
    }
    if (open_air) ao = mix(ao, 1.0f, 0.15f);
    return ao;
}

// Overhead garage reflections for the car's metallic clearcoat & glass (shifts naturally as car turns!)
float3 drone_env_reflection(float3 R, float3 P_world, float rough, bool open_air, float floor_y, float ceil_h,
                            constant DroneFrame& fu) {
    float3 P = float3(P_world.x, P_world.y - floor_y, P_world.z);
    float fp = 0.45f * length(fwidth(R)) + 1.15f * rough * rough;
    if (open_air) {
        float3 horizon = float3(0.095f, 0.085f, 0.115f);
        float3 zenith  = float3(0.022f, 0.030f, 0.056f);
        float3 col = mix(horizon, zenith, sqrt(saturate(R.y * 1.4f)));
        if (R.y > 0.04f) {
            float t = (6.4f - P.y) / max(R.y, 0.04f);
            float2 hit = P.xz + R.xz * t;
            float2 gx = abs(hit - round(hit / 14.0f) * 14.0f);
            float lamp = 1.0f - smoothstep(0.30f, 0.95f + t * fp, length(gx));
            col += float3(4.2f, 3.3f, 2.2f) * lamp * (1.0f - smoothstep(16.0f, 48.0f, t));
        }
        return col;
    }

    float3 col = float3(0.030f, 0.034f, 0.042f);
    if (R.y > 0.02f) {
        float tube_h = max(ceil_h - 0.38f, 2.85f);
        float t = (tube_h - P.y) / R.y;
        if (t > 0.0f) {
            float2 hit = P.xz + R.xz * t;
            float blur = max(t * fp, 0.012f);
            float3 c = float3(0.032f, 0.037f, 0.045f);
            // Concrete ceiling structural beams
            float bx = abs(hit.x - round(hit.x / 6.0f) * 6.0f);
            float bz = abs(hit.y - round(hit.y / 12.0f) * 12.0f);
            c = mix(c, float3(0.075f, 0.082f, 0.094f),
                    max(1.0f - smoothstep(0.18f, 0.30f + blur, bx),
                        1.0f - smoothstep(0.22f, 0.34f + blur, bz)));
            // Nearest overhead troffer tubes reflected cleanly across hood, roof & glass
            int count = clamp(int(fu.params.x + 0.5f), 0, 8);
            for (int i = 0; i < count; ++i) {
                float2 lp = fu.lights[i].xz;
                float2 d = abs(hit - lp);
                float dx = max(d.x - 1.15f, 0.0f);
                float dy = max(d.y - 0.14f, 0.0f);
                float dtube = length(float2(dx, dy));
                float lit = 1.0f - smoothstep(0.04f, 0.14f + blur * 1.4f, dtube);
                if (lit > 0.002f) {
                    float energy = saturate(0.28f / (0.14f + blur));
                    c += fu.light_colors[i].rgb * (lit * 5.8f * energy);
                }
            }
            // Subtle secondary continuous bay strip reflection so turning car always catches glossy bands
            float2 cell = abs(hit - round(hit / float2(10.0f, 10.0f)) * float2(10.0f, 10.0f));
            float strip_d = length(float2(max(cell.x - 1.3f, 0.0f), max(cell.y - 0.12f, 0.0f)));
            float strip_lit = 1.0f - smoothstep(0.05f, 0.18f + blur * 1.5f, strip_d);
            float fade = 1.0f - smoothstep(18.0f, 42.0f, t);
            c += float3(2.4f, 2.55f, 2.75f) * (strip_lit * fade * saturate(0.24f / (0.14f + blur)));
            col = c;
        }
    }
    return col;
}

// Karis tube area light with directional troffer pool + real obstacle shadows on the garage floor.
void eval_drone_tube_light(float3 P, float3 N, float3 V, float3 R,
                           float3 light_center, float intensity, float3 light_color,
                           float3 c_diff, float3 f0, float alpha, float clearcoat, float cc_alpha,
                           bool cast_shadow, float floor_y, constant ObstacleBox* obs, int n_obs,
                           thread float3& accum_diff, thread float3& accum_spec) {
    float3 L_center = light_center - P;
    float d2_c = dot(L_center, L_center);
    if (d2_c > 625.0f) return;  // 25 m reach for distinct bright pools & shaded gaps
    float3 L0 = light_center + float3(-0.78f, 0.0f, 0.0f) - P;
    float3 L1 = light_center + float3( 0.78f, 0.0f, 0.0f) - P;
    float d0 = length(L0);
    float d1 = length(L1);
    float d_mid = 0.5f * (d0 + d1);
    if (d_mid > 25.0f) return;

    // Distinct overhead fluorescent troffer pools with richer shaded gaps between fixtures
    float window = 1.0f - smoothstep(10.0f, 23.5f, d_mid);
    float3 L_mid = 0.5f * (L0 + L1);
    float3 L_mid_n = L_mid / max(length(L_mid), 1e-4f);
    float troffer = 0.11f + 0.89f * pow(saturate(L_mid_n.y), 1.65f);

    float sh = cast_shadow ? obstacle_shadow(P, light_center, floor_y, obs, n_obs) : 1.0f;
    if (sh <= 0.02f) return;

    float ndl0 = dot(N, L0) / max(d0, 1e-4f);
    float ndl1 = dot(N, L1) / max(d1, 1e-4f);
    float e_diff = 2.0f * saturate(0.5f * (ndl0 + ndl1)) /
                   max(d0 * d1 + dot(L0, L1) + 1.4f, 0.8f);
    float3 rad = light_color * (intensity * troffer * window * sh);
    accum_diff += (c_diff / kPi) * rad * e_diff;

    // Specular representative point on the tube
    float3 Ld = L1 - L0;
    float r_dot_l0 = dot(R, L0);
    float r_dot_ld = dot(R, Ld);
    float l0_dot_ld = dot(L0, Ld);
    float ld_len2 = dot(Ld, Ld);
    float denom = max(ld_len2 - r_dot_ld * r_dot_ld, 1e-4f);
    float t = saturate((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom);
    float3 L_seg = L0 + t * Ld;

    float tube_r = 0.075f;
    float3 c2r = dot(L_seg, R) * R - L_seg;
    float ctr_len = length(c2r);
    float3 L_rep = L_seg + c2r * saturate(tube_r / max(ctr_len, 1e-4f));

    float d_rep = max(length(L_rep), 0.15f);
    float3 L = L_rep / d_rep;
    float ndl = saturate(dot(N, L));
    if (ndl <= 1e-4f) return;

    float ndv = max(dot(N, V), 1e-4f);
    float3 H = normalize(L + V);
    float ndh = saturate(dot(N, H));
    float ldh = max(dot(L, H), 1e-4f);

    float atten = 1.0f / (d_rep * d_rep + 1.25f);
    float a_prime = saturate(alpha + tube_r / (3.0f * d_rep));
    float norm_base = (alpha / a_prime) * (alpha / a_prime);
    float D = d_ggx(ndh, a_prime);
    float Vis = v_smith_ggx_correlated(ndv, ndl, alpha);
    float3 F = f_schlick(ldh, f0);
    float3 spec_lobe = (D * Vis * norm_base) * F;

    if (clearcoat > 0.001f) {
        float cc_a_prime = saturate(cc_alpha + tube_r / (3.0f * d_rep));
        float cc_norm = (cc_alpha / cc_a_prime) * (cc_alpha / cc_a_prime);
        float Dc = d_ggx(ndh, cc_a_prime);
        float Vc = 0.25f / max(ldh * ldh, 1e-3f);
        float Fc = f_schlick_scalar(ldh, 0.04f) * clearcoat;
        spec_lobe = spec_lobe * (1.0f - Fc) + float3(Dc * Vc * Fc * cc_norm);
    }

    accum_spec += spec_lobe * rad * (atten * ndl * 0.92f);
}

// Dual halogen headlamp V-beams projecting softly from each popped-up pod without clipping concrete!
void eval_dual_headlamps(float3 P, float3 N, float3 V, float3 c_diff, float3 f0, float alpha,
                         bool is_garage, float floor_y, constant DroneFrame& fu, constant ObstacleBox* obs, int n_obs,
                         thread float3& diff_acc, thread float3& spec_acc) {
    float hl = fu.head_pos_l.w;
    if (hl <= 0.05f) return;
    float3 hd = normalize(fu.head_dir.xyz);
    float2 hd_xz = normalize(hd.xz);
    float ndv_s = max(dot(N, V), 1e-4f);
    float3 head_rgb = float3(1.0f, 0.90f, 0.72f);  // warm 4000K FD3S halogen tint
    float3 lamps[2] = {fu.head_pos_l.xyz, fu.head_pos_r.xyz};

    for (int li = 0; li < 2; ++li) {
        float3 to_p = P - lamps[li];
        float fwd_proj = dot(to_p.xz, hd_xz);
        if (fwd_proj <= -0.15f || fwd_proj > 21.0f) continue;
        float horiz_d = max(length(to_p.xz), 0.12f);
        float cos_h = fwd_proj / horiz_d;
        // Soft natural halogen low-beam feather: wide flood merges smoothly ahead of bumper, zero hard edges!
        float near_ramp = smoothstep(-0.08f, 0.55f, fwd_proj);
        float core = smoothstep(0.84f, 0.985f, cos_h) * 0.52f;
        float wide = smoothstep(0.42f, 0.92f, cos_h) * 0.48f;
        float far_fade = 1.0f - smoothstep(9.5f, 20.5f, fwd_proj);
        float cone = near_ramp * far_fade * (core + wide);
        if (cone <= 0.004f) continue;

        float d = max(length(to_p), 0.45f);
        float3 L = -to_p / d;
        float sh = is_garage ? obstacle_shadow(P, lamps[li], floor_y, obs, n_obs) : 1.0f;
        float floor_ndl = is_garage ? mix(saturate(dot(N, L)), 0.34f, 0.50f) : saturate(dot(N, L));
        // Balanced intensity so concrete grain, joints & stripes stay crisp inside the beam!
        float att = (6.8f * hl * sh) * cone / (1.35f + 0.082f * d * d);
        diff_acc += (c_diff / kPi) * head_rgb * (floor_ndl * att);
        float3 H = normalize(L + V);
        float D = d_ggx(saturate(dot(N, H)), alpha);
        float Vis = v_smith_ggx_correlated(ndv_s, max(floor_ndl, 1e-4f), alpha);
        float sp_s = is_garage ? 0.10f : 0.28f;
        spec_acc += (D * Vis) * f_schlick(max(dot(L, H), 1e-4f), f0) * head_rgb * (floor_ndl * att * sp_s);
    }
}

// Scene fragment shader outputting linear HDR RGB + car_mask in alpha (for opaque pass).
fragment float4 drone_opaque_fs(VOut surface [[stage_in]],
                                constant DroneFrame& fu [[buffer(1)]],
                                constant ObstacleBox* obs [[buffer(3)]]) {
    int m = int(surface.mat + 0.5f);
    float3 P = surface.world;
    float dist = length(fu.camera_pos.xyz - P);
    float3 V = (fu.camera_pos.xyz - P) / max(dist, 1e-4f);
    float exposure = fu.params.w;
    bool open_air = fu.extra.y > 0.5f;
    float floor_y = fu.extra.z;
    float ceil_h = max(fu.extra.w, 3.2f);
    int n_obs = int(fu.obs_count.x + 0.5f);

    float3 N = normalize(surface.normal);
    if (dot(N, V) < 0.0f) N = -N;
    float ndv = max(dot(N, V), 1e-4f);

    float3 base = surface.color;
    float3 emissive = float3(0.0f);
    float metallic = 0.0f;
    float roughness = 0.78f;
    float clearcoat = 0.0f;
    float cc_roughness = 0.08f;
    float env_scale = 0.30f;
    bool is_garage = false;
    bool pure_emissive = false;

    if (m == 1 || m == 9) {  // authentic troweled garage concrete slabs & worn floor paint
        is_garage = true;
        float fp = max(length(fwidth(P.xz)), 1e-4f);
        float n_macro = fbm_filtered(P.xz * 0.055f + float2(3.1f, 5.7f), fp * 0.055f);
        float n1 = fbm_filtered(P.xz * 0.26f, fp * 0.26f);
        float n2 = fbm_filtered(P.xz * 1.45f + float2(4.2f, 1.8f), fp * 1.45f);
        float n_fine = mix(0.5f, vnoise(P.xz * 14.0f), 1.0f - smoothstep(0.25f, 0.85f, fp * 14.0f));
        float n_grit = mix(0.5f, vnoise(P.xz * 34.0f), 1.0f - smoothstep(0.25f, 0.85f, fp * 34.0f));

        // Authentic per-pour 6 m x 6 m slab batch tint + subtle moisture variation (NO polka-dot spots!)
        float2 slab_id = floor(P.xz / 6.0f + 0.5f);
        float slab_var = (hash21(slab_id) - 0.5f) * 0.085f;
        float broad_wear = smoothstep(0.40f, 0.78f, fbm_filtered(P.xz * 0.11f + float2(11.3f, 4.7f), fp * 0.11f));
        // Subtle parked-car engine-drip smudges strictly near perimeter parking stalls (|z| > 55 m)
        float in_bay = smoothstep(54.5f, 56.5f, abs(P.z)) * (1.0f - smoothstep(60.5f, 61.5f, abs(P.z)));
        float bay_drip = in_bay * smoothstep(0.58f, 0.84f, n2) * 0.24f;
        float sheen = open_air ? 0.0f
            : smoothstep(0.42f, 0.82f, fbm_filtered(P.xz * 0.12f + float2(7.3f, 1.9f), fp * 0.12f));

        // Faint realistic ghost rubber drift arcs along main driving aisles (not across ramp)
        bool on_ramp = abs(N.z) > 0.03f;
        float lane_band = on_ramp ? 0.0f : (smoothstep(3.0f, 10.0f, abs(P.z)) * (1.0f - smoothstep(49.0f, 55.0f, abs(P.z))));
        float swirl_u = P.x * 0.18f + sin(P.z * 0.20f) * 2.6f;
        float ghost_scuff = smoothstep(0.56f, 0.84f, fbm_filtered(float2(swirl_u * 1.15f, P.z * 0.42f), fp * 0.75f))
                          * lane_band * 0.24f;

        // Crisp concrete trowel & fine aggregate micro-normal bump (breaks up overhead specular naturally!)
        float gx = vnoise(P.xz * 14.5f + float2(0.32f, 0.0f)) - n_fine;
        float gz = vnoise(P.xz * 14.5f + float2(0.0f, 0.32f)) - n_fine;
        float ramp_rib = on_ramp ? (sin(P.z * 28.0f) * 0.075f) : 0.0f;
        N = normalize(N + float3(gx * 0.105f, 0.0f, gz * 0.105f + ramp_rib));

        float tone = 0.82f + slab_var + 0.24f * (n1 - 0.5f) + 0.16f * (n_macro - 0.5f)
                   + 0.12f * (n2 - 0.5f) + 0.09f * (n_fine - 0.5f) + 0.06f * (n_grit - 0.5f);
        // Sawn 6 m x 6 m control joints with organic concrete edge wear
        float jx = filtered_pulse(P.x / 6.0f + 0.5f, 0.0055f);
        float jz = filtered_pulse(P.z / 6.0f + 0.5f, 0.0055f);
        float joint = max(jx, jz) * (0.48f + 0.52f * n2);

        float3 concrete_albedo = mix(float3(0.240f, 0.248f, 0.260f), float3(0.275f, 0.272f, 0.264f), n_macro);
        if (m == 9) {  // worn painted parking stripes, wheel stops & brushed concrete ramp arrows
            float wear = smoothstep(0.16f, 0.65f, n2 * 0.60f + n1 * 0.40f);
            float3 slab_col = concrete_albedo * tone;
            base = mix(slab_col, base * (0.78f + 0.18f * n1), 0.40f + 0.56f * wear);
            base *= 1.0f - 0.30f * ghost_scuff - 0.14f * broad_wear;
            roughness = mix(0.74f, 0.52f, sheen * 0.45f);
        } else {
            base = mix(concrete_albedo, base * 1.65f, 0.32f) * tone;
            base *= 1.0f - 0.34f * joint;
            base *= 1.0f - 0.16f * broad_wear - bay_drip;
            base *= 1.0f - 0.32f * ghost_scuff;
            roughness = mix(0.78f, 0.50f, sheen * 0.65f);
        }
        base *= 1.0f - 0.10f * sheen;
        env_scale = mix(0.12f, 0.28f, sheen);
    } else if (m == 19) {  // galvanized drainage trench grate
        is_garage = true;
        float bar_z = filtered_pulse(P.z * 28.0f, 0.38f);
        float bar_x = filtered_pulse(P.x * 12.0f, 0.22f);
        float metal_mask = max(bar_z, bar_x);
        base = mix(float3(0.012f, 0.014f, 0.016f), float3(0.46f, 0.49f, 0.52f), metal_mask);
        metallic = mix(0.0f, 0.88f, metal_mask);
        roughness = mix(0.90f, 0.34f, metal_mask);
        env_scale = mix(0.05f, 0.80f, metal_mask);
    } else if (m == 2) {  // pillar hazard stripes
        is_garage = true;
        float stripe = filtered_pulse((P.x + P.y + P.z) * 2.2f, 0.5f);
        base = mix(float3(0.018f, 0.019f, 0.022f), float3(0.84f, 0.58f, 0.045f), stripe);
        roughness = mix(0.75f, 0.52f, stripe);
        env_scale = 0.22f;
    } else if (m == 0) {  // concrete walls, pillars, cutaway caps, barriers
        is_garage = true;
        float fp = max(length(fwidth(P.xz + P.yy)), 1e-4f);
        float grain = 0.88f + 0.20f * fbm_filtered(P.xz * 0.65f + P.xy * 0.4f, fp * 0.65f);
        base *= grain;
        roughness = 0.84f;
        env_scale = 0.12f;
    } else if (m == 3 || m == 13) {  // emissive signs / fixtures
        emissive = base * 1.8f;
        pure_emissive = true;
    } else if (m == 8) {  // FD3S smoked kouki tail lights
        float brk = fu.params.y;
        float az = abs(surface.local_pos.z);
        int near_i = 0;
        for (int i = 1; i < kTailLampCount; ++i) {
            if (length(float2(az - kTailLampZ[i], surface.local_pos.y - kTailLampY[i])) <
                length(float2(az - kTailLampZ[near_i], surface.local_pos.y - kTailLampY[near_i]))) {
                near_i = i;
            }
        }
        float2 d = float2(az - kTailLampZ[near_i], surface.local_pos.y - kTailLampY[near_i]);
        float r_m = length(d) / kTailLampR[near_i];
        float disc = 1.0f - smoothstep(0.82f, 0.98f, r_m);
        base = mix(float3(0.010f, 0.006f, 0.006f), float3(0.11f, 0.008f, 0.006f), disc);
        roughness = 0.05f;
        clearcoat = 1.0f;
        cc_roughness = 0.03f;
        env_scale = 1.5f;
        // Night running lights crisply lit from above; braking flares intensely!
        float3 crimson = mix(float3(0.88f, 0.025f, 0.012f), float3(1.0f, 0.14f, 0.025f), 0.35f + 0.65f * brk);
        emissive = crimson * (disc * (0.95f + 4.4f * brk) + 0.14f);
    } else if (m == 17) {  // CHMSL brake bar
        float brk = fu.params.y;
        if (brk > 0.04f) {
            emissive = float3(1.0f, 0.03f, 0.015f) * (3.2f * brk);
            pure_emissive = true;
        } else {
            base = float3(0.14f, 0.015f, 0.012f);
            roughness = 0.15f;
            clearcoat = 0.8f;
            env_scale = 0.8f;
        }
    } else if (m == 18) {  // pop-up fluted glass headlamps
        float hl = fu.head_pos_l.w;
        base = float3(0.70f, 0.75f, 0.82f);
        emissive = float3(1.0f, 0.95f, 0.82f) * (2.4f * hl);
        metallic = 0.45f;
        roughness = 0.07f;
        clearcoat = 1.0f;
        env_scale = 1.4f;
    } else if (m == 24) {  // amber bumper lamps
        base = float3(0.68f, 0.24f, 0.01f);
        emissive = float3(0.55f, 0.18f, 0.008f);
        roughness = 0.08f;
        clearcoat = 1.0f;
        env_scale = 1.4f;
    } else if (m == 4) {  // FD3S dual-lobe metallic clearcoat automotive paint
        float flop = mix(0.76f, 1.24f, pow(ndv, 0.48f));
        base = fu.paint_color.rgb * surface.color * flop;
        metallic = fu.paint_color.w;
        roughness = mix(0.18f, 0.25f, metallic);
        clearcoat = 1.0f;
        cc_roughness = 0.032f;
        env_scale = 2.15f;
        // Subtle panel shutline & micro orange-peel normal ripple
        float2 peel_p = surface.local_pos.xz * 36.0f + float2(surface.local_pos.y * 15.0f);
        float p0 = vnoise(peel_p);
        float px = vnoise(peel_p + float2(0.7f, 0.0f)) - p0;
        float pz = vnoise(peel_p + float2(0.0f, 0.7f)) - p0;
        N = normalize(N + float3(px, 0.0f, pz) * 0.018f);
        // Crisp overhead catchlight along the raised rear spoiler blade + shadow underneath on the rear deck
        if (surface.local_pos.x < -1.52f && surface.local_pos.x > -2.08f && abs(surface.local_pos.z) < 0.80f) {
            if (surface.local_pos.y < 0.93f) {
                base *= 0.56f;
            } else {
                base *= 1.14f;
                env_scale = 2.55f;
            }
        }
    } else if (m == 6) {  // Potenza tires & rubber guards (readable dark charcoal tread against grey concrete)
        base = float3(0.068f, 0.072f, 0.078f);
        roughness = 0.64f;
        env_scale = 0.26f;
    } else if (m == 7 || m == 22) {  // alloy wheels & rotors
        metallic = 0.90f;
        roughness = 0.26f;
        env_scale = 1.15f;
    } else if (m == 23) {  // chrome / exhaust tips
        metallic = 0.98f;
        roughness = 0.07f;
        env_scale = 1.55f;
    } else if (m == 14) {  // satin black trim (lip, skirts, wiper cowl, wing uprights)
        roughness = 0.45f;
        env_scale = 0.28f;
    } else if (m == 15) {  // smoked acrylic fascia
        roughness = 0.12f;
        clearcoat = 0.85f;
        env_scale = 1.15f;
    } else if (m == 20) {  // brake caliper
        metallic = 0.10f;
        roughness = 0.28f;
        clearcoat = 0.90f;
        env_scale = 0.90f;
    }

    float3 color;
    if (pure_emissive) {
        color = emissive;
    } else {
        float alpha = max(roughness * roughness, 0.045f);
        float cc_alpha = max(cc_roughness * cc_roughness, 0.045f);
        float3 f0 = mix(float3(0.04f), base, metallic);
        float3 c_diff = base * (1.0f - metallic);
        float3 R_surf = reflect(-V, N);
        float ndv_s = max(dot(N, V), 1e-4f);

        // Balanced night-garage ambient bounce (shaded bays stay cool dark slate, never pure black void!)
        float3 hemi = open_air
            ? mix(float3(0.095f, 0.105f, 0.132f), float3(0.145f, 0.162f, 0.210f), N.y * 0.5f + 0.5f)
            : mix(float3(0.088f, 0.098f, 0.118f), float3(0.135f, 0.148f, 0.172f), N.y * 0.5f + 0.5f);
        float ao = is_garage ? drone_garage_ao(P, N, open_air, floor_y, obs, n_obs)
                             : mix(0.74f, 1.0f, smoothstep(0.08f, 0.55f, P.y - floor_y));
        float3 diff_acc = (c_diff / kPi) * (hemi * ao * 2.45f);
        float3 spec_acc = float3(0.0f);

        int count = clamp(int(fu.params.x + 0.5f), 0, 12);
        for (int i = 0; i < count; ++i) {
            eval_drone_tube_light(P, N, V, R_surf, fu.lights[i].xyz, fu.lights[i].w,
                                  fu.light_colors[i].rgb, c_diff, f0, alpha, clearcoat, cc_alpha,
                                  is_garage, floor_y, obs, n_obs, diff_acc, spec_acc);
        }

        // Dual warm headlight beams across the garage floor (shadowed by pillars)
        eval_dual_headlamps(P, N, V, c_diff, f0, alpha, is_garage, floor_y, fu, obs, n_obs, diff_acc, spec_acc);

        // Red taillight & brake ground bounce behind the tail
        {
            float3 hd = normalize(fu.head_dir.xyz);
            float3 nose_mid = 0.5f * (fu.head_pos_l.xyz + fu.head_pos_r.xyz);
            float3 tail = nose_mid - hd * fu.head_dir.w + float3(0.0f, 0.08f, 0.0f);
            float3 Lv = tail - P;
            float d2 = dot(Lv, Lv);
            if (d2 < 32.0f) {
                float3 rear_aim = normalize(-hd + float3(0.0f, -0.24f, 0.0f));
                float3 L = Lv * rsqrt(max(d2, 1e-5f));
                float rear_cone = smoothstep(0.05f, 0.68f, dot(-L, rear_aim));
                float ndl = saturate(dot(N, L));
                float tail_power = 1.45f + 5.8f * fu.params.y;
                diff_acc += (c_diff / kPi) * float3(1.0f, 0.045f, 0.025f) *
                            (ndl * rear_cone * tail_power / (0.50f + 1.35f * d2));
            }
        }

        // Reflections on car paint, glass & troweled concrete
        float3 f_env = f_schlick(ndv_s, f0);
        float3 refl = drone_env_reflection(R_surf, P, roughness, open_air, floor_y, ceil_h, fu) * f_env * env_scale;
        if (clearcoat > 0.001f) {
            float fc_env = f_schlick_scalar(ndv_s, 0.04f) * clearcoat;
            refl = refl * (1.0f - fc_env) +
                   drone_env_reflection(R_surf, P, cc_roughness, open_air, floor_y, ceil_h, fu) * (fc_env * env_scale * 1.45f);
        }
        color = (diff_acc + spec_acc + refl * mix(0.42f, 1.0f, ao) + emissive) * exposure;
    }

    // Store linear HDR RGB + car_mask (1.0 for car meshes, 0.0 for garage) in alpha!
    return float4(max(color, float3(0.0f)), surface.car_mask);
}

// Translucent pass: contact shadow, dark variable-slip rubber skids, glass, domain-warped smoke!
fragment float4 drone_blend_fs(VOut surface [[stage_in]],
                               constant DroneFrame& fu [[buffer(1)]],
                               constant ObstacleBox* obs [[buffer(3)]]) {
    int m = int(surface.mat + 0.5f);
    float3 P = surface.world;
    float dist = length(fu.camera_pos.xyz - P);
    float3 V = (fu.camera_pos.xyz - P) / max(dist, 1e-4f);
    float time = fu.camera_pos.w;
    float exposure = fu.params.w;
    bool open_air = fu.extra.y > 0.5f;
    float floor_y = fu.extra.z;
    float ceil_h = max(fu.extra.w, 3.2f);

    if (m == 25) {  // crisp unlit AI Vision HUD overlay (camera frustum sight rays, hit dots, slip cone, visible pillar halos, ramp beacon)
        float alpha = saturate(surface.normal.x * surface.alpha_scale);
        return float4(surface.color * 1.45f, alpha);
    }

    if (m == 11) {  // grounded car underbody + 4-tire contact shadow
        float2 uv = surface.color.xy;
        float2 q_wide = abs(uv) - float2(0.76f, 0.56f);
        float d_wide = length(max(q_wide, 0.0f)) + min(max(q_wide.x, q_wide.y), 0.0f);
        float a_wide = (1.0f - smoothstep(-0.10f, 0.36f, d_wide)) * 0.58f;
        float2 q_core = abs(uv) - float2(0.72f, 0.52f);
        float d_core = length(max(q_core, 0.0f)) + min(max(q_core.x, q_core.y), 0.0f);
        float a_core = (1.0f - smoothstep(-0.05f, 0.14f, d_core)) * 0.78f;
        float2 dp = (abs(uv) - float2(0.485f, 0.5615f)) / float2(0.015f, 0.076f);
        float r_tire = length(dp);
        float a_patch = (1.0f - smoothstep(0.55f, 1.12f, r_tire)) * 0.94f;
        float a = min(1.0f - (1.0f - a_wide) * (1.0f - a_core) * (1.0f - a_patch), 0.96f);
        return float4(0.0f, 0.0f, 0.0f, a);
    }

    if (m == 10) {  // rich vulcanized dark rubber skid mark (colour.x = across -1..1, colour.z = slip opacity)
        float across = abs(surface.color.x);
        float edge = 1.0f - smoothstep(0.46f, 1.0f, across);
        // Tire tread grooves + concrete pore breakup so rubber grips into the concrete texture
        float ribs = 0.80f + 0.20f * cos(across * 18.0f);
        float grain = 0.74f + 0.26f * vnoise(P.xz * 16.0f);
        float a = saturate(surface.color.z * edge * ribs * grain * surface.alpha_scale * 1.48f);
        return float4(0.010f, 0.011f, 0.013f, a);
    }

    if (m == 12) {  // sculptural swirling gray-white tire smoke catching overhead light pools!
        // surface.color.xy = quad UV (-1..1), surface.color.z = puff alpha, surface.normal.xy = seed/age
        float2 uv = surface.color.xy;
        float r2 = dot(uv, uv);
        if (r2 >= 1.0f) discard_fragment();

        float seed = surface.normal.x;
        float age_t = surface.normal.y;
        // Fast 3-octave curled domain-warped FBM: sculpted billowing vortex curls & wispy tendrils!
        float2 q = uv * (1.65f + 0.62f * age_t) + float2(seed * 9.7f, seed * 15.3f);
        float w1 = vnoise(q + float2(1.7f, 9.2f) + time * 0.18f) * 0.65f
                 + vnoise(q * 2.15f + float2(5.1f, 3.4f)) * 0.35f;
        float w2 = vnoise(q + float2(8.3f, 2.8f) - time * 0.15f) * 0.65f
                 + vnoise(q * 2.15f + float2(2.7f, 7.9f)) * 0.35f;
        float2 q_w = q + float2(w1 - 0.5f, w2 - 0.5f) * 1.72f;
        float wisp = vnoise(q_w) * 0.52f + vnoise(q_w * 2.08f + float2(11.3f, 4.1f)) * 0.32f
                   + vnoise(q_w * 4.25f + float2(3.7f, 9.8f)) * 0.16f;

        // Soft feathered edge with stronger internal swirling curl variation (creamy cores + translucent edges)
        float radial = pow(saturate(1.0f - r2), 1.65f);
        float billow = smoothstep(0.22f, 0.82f, wisp);
        float young_core = mix(1.22f, 0.85f, smoothstep(0.0f, 0.45f, age_t));
        float alpha = saturate(radial * (0.14f + 0.86f * billow) * surface.color.z * 1.58f * young_core);
        if (alpha < 0.003f) discard_fragment();

        // Overhead pool lighting + subtle taillight crimson scatter + sculptural billow crest shading
        float3 lit = open_air ? float3(0.150f, 0.160f, 0.185f) : float3(0.135f, 0.148f, 0.172f);
        int count = clamp(int(fu.params.x + 0.5f), 0, 6);
        for (int i = 0; i < count; ++i) {
            float3 L = fu.lights[i].xyz - P;
            float d2 = dot(L, L);
            if (d2 > 289.0f) continue;
            float d = sqrt(d2);
            float down = 0.24f + 0.76f * saturate(L.y / max(d, 0.1f));
            float att = fu.lights[i].w * down / (d2 + 5.0f);
            lit += fu.light_colors[i].rgb * (att * 0.125f);
        }
        // Subtle crimson glow scattering directly behind the RX-7's glowing taillights
        float3 hd = normalize(fu.head_dir.xyz);
        float3 tail = 0.5f * (fu.head_pos_l.xyz + fu.head_pos_r.xyz) - hd * fu.head_dir.w;
        float td2 = dot(P - tail, P - tail);
        if (td2 < 18.0f) {
            lit += float3(1.0f, 0.08f, 0.04f) * ((0.20f + 0.68f * fu.params.y) / (td2 + 1.35f));
        }
        // Real 3D billow contrast: bright crests catching overhead light, cool smoky shadow folds
        float3 cool_tint = float3(0.91f, 0.94f, 0.99f);
        float3 smoke_rgb = lit * cool_tint * mix(0.56f, 1.24f, billow) * exposure;
        return float4(smoke_rgb, alpha);
    }

    if (m == 5 || m == 25) {  // sleek dark smoked automotive glass & lamp covers
        float3 N = normalize(surface.normal);
        if (dot(N, V) < 0.0f) N = -N;
        float ndv = max(dot(N, V), 1e-4f);
        float3 R_surf = reflect(-V, N);
        float edge_d = surface.color.r;
        float frit = (m == 5) ? (1.0f - smoothstep(0.24f, 0.42f, edge_d)) : 0.0f;
        float3 base = mix(float3(0.008f, 0.011f, 0.015f), float3(0.004f, 0.005f, 0.007f), frit);
        float3 refl = drone_env_reflection(R_surf, P, mix(0.018f, 0.22f, frit), open_air, floor_y, ceil_h, fu);
        float f_glass = f_schlick_scalar(ndv, 0.06f);
        float3 col = (base * 0.45f + refl * (f_glass * 1.75f + 0.18f)) * exposure;
        float a = clamp(max(mix(0.84f, 0.97f, f_glass), frit * 0.98f), 0.80f, 0.98f);
        return float4(col, a);
    }

    return float4(0.0f);
}

// ---------------------------------------------------------------------------
// Fullscreen Post-Process: Selective Background Motion Blur (Car Stays Sharp),
// Khronos PBR Neutral + Natural Contrast, Optical Vignette, Light Sensor Grain
// ---------------------------------------------------------------------------
struct PostVOut {
    float4 position [[position]];
    float2 uv;
};

vertex PostVOut post_vs(uint vid [[vertex_id]]) {
    PostVOut o;
    float2 uv = float2(vid == 1 ? 2.0f : 0.0f, vid == 2 ? 2.0f : 0.0f);
    o.uv = float2(uv.x, 1.0f - uv.y);
    o.position = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    return o;
}

float3 tonemap_pbr_neutral(float3 color) {
    float start_c = 0.76f;
    float desat = 0.16f;
    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08f ? x - 6.25f * x * x : 0.04f;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak < start_c) return saturate(color);
    float d = 1.0f - start_c;
    float new_peak = 1.0f - d * d / (peak + d - start_c);
    color *= new_peak / peak;
    float g = 1.0f - 1.0f / (desat * (peak - new_peak) + 1.0f);
    return saturate(mix(color, float3(new_peak), g));
}

float3 linear_to_srgb(float3 c) {
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= float3(0.0031308f));
}

fragment float4 post_fs(PostVOut in [[stage_in]],
                        texture2d<float> hdr_tex [[texture(0)]],
                        constant PostUniforms& pu [[buffer(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 center = hdr_tex.sample(s, in.uv);
    float3 hdr = center.rgb;
    float is_car = center.a;

    // Light directional shutter motion blur ONLY on moving background (car stays 100% razor sharp!)
    float blur_len = length(pu.blur_uv);
    if (is_car < 0.5f && blur_len > 1e-4f && pu.params.w < 0.5f) {
        float3 acc = hdr * 1.4f;
        float wsum = 1.4f;
        for (int k = -2; k <= 2; ++k) {
            if (k == 0) continue;
            float t = float(k) / 2.0f;
            float4 tap = hdr_tex.sample(s, in.uv + pu.blur_uv * t);
            // Never bleed car pixels into background or vice-versa
            if (tap.a < 0.5f) {
                float w = 1.0f - 0.25f * abs(t);
                acc += tap.rgb * w;
                wsum += w;
            }
        }
        hdr = acc / wsum;
    }

    // Tone mapping + subtle photographic S-curve contrast
    float3 ldr = tonemap_pbr_neutral(hdr);
    float3 srgb = linear_to_srgb(ldr);
    // Gentle cinema S-curve (keeps shadow detail without washing out blacks)
    srgb = mix(srgb, srgb * srgb * (3.0f - 2.0f * srgb), 0.16f);

    // Subtle drone camera lens vignette
    float2 q = (in.uv - 0.5f) * float2(pu.resolution.x / max(pu.resolution.y, 1.0f), 1.0f);
    float vig = 1.0f - pu.params.y * dot(q, q);
    srgb *= saturate(vig);

    // Very light natural sensor film grain
    float2 px_coord = in.uv * pu.resolution;
    float g1 = hash21(px_coord + fract(pu.params.x * 13.7f));
    float g2 = hash21(px_coord + float2(31.7f, 17.3f) + fract(pu.params.x * 19.1f));
    float grain = (g1 - g2) * pu.params.z;
    srgb = saturate(srgb + float3(grain));

    return float4(srgb, 1.0f);
}
)MSL";

// ---------------------------------------------------------------------------
// Drone-Specific Floor Geometry Builder (reuses game meshes, cuts away ceiling,
// caps cut pillars/walls solidly, paints real white arrows on concrete ramps)
// ---------------------------------------------------------------------------
struct FloorGpuData {
    MTL::Buffer* vbuf{nullptr};
    NS::UInteger vcount{0};
    std::vector<ObstacleBoxGpu> obstacles;
};

void append_painted_ramp_arrow(gfx::MeshBuilder& mb, const drift::Ramp& r, bool going_up,
                               float frac) {
    const double cx = 0.5 * (r.min_x + r.max_x);
    const double dir = (r.high_y > r.low_y ? 1.0 : -1.0) * (going_up ? 1.0 : -1.0);
    const double y_mid = r.low_y + (r.high_y - r.low_y) * frac;
    const double y_tail = y_mid - dir * 3.0;
    const double y_neck = y_mid + dir * 0.9;
    const double y_tip = y_mid + dir * 3.1;

    auto pt = [&](double px, double py) -> V3 {
        double rz = 0.0, slope = 0.0;
        r.sample(py, rz, slope);
        return gfx::from_plan(px, py, static_cast<float>(rz) + 0.022f);
    };
    const Color paint_white{0.84f, 0.85f, 0.82f};
    const V3 n{0.0f, 1.0f, 0.0f};
    // Shaft quad
    const float sw = 0.48f;
    const V3 s0 = pt(cx - sw, y_tail), s1 = pt(cx + sw, y_tail);
    const V3 s2 = pt(cx + sw, y_neck), s3 = pt(cx - sw, y_neck);
    if (dir > 0.0) {
        mb.quad(s0, s1, s2, s3, paint_white, gfx::mat::FloorPaint);
    } else {
        mb.quad(s3, s2, s1, s0, paint_white, gfx::mat::FloorPaint);
    }
    // Arrowhead triangle
    const float hw = 1.45f;
    const V3 h0 = pt(cx - hw, y_neck), h1 = pt(cx + hw, y_neck), h2 = pt(cx, y_tip);
    if (dir > 0.0) {
        mb.tri(h0, h1, h2, n, paint_white, gfx::mat::FloorPaint);
    } else {
        mb.tri(h1, h0, h2, n, paint_white, gfx::mat::FloorPaint);
    }
}

std::vector<Vertex> build_drone_floor_verts(const drift::ParkingTower& tower, int fidx) {
    const drift::Garage& fl = tower.floor(fidx);
    const float base_y = static_cast<float>(fl.base_z);
    const float cut_y = fl.open_air ? (base_y + 3.4f) : (base_y + kCutHeight);

    // 1. Start from the game's EXACT floor mesh (walls, pillars, barriers, planters, paint, grates!)
    std::vector<Vertex> raw = gfx::build_single_floor(fl);
    std::vector<Vertex> out;
    out.reserve(raw.size() + 8192);

    auto keep_and_clip = [&](const std::vector<Vertex>& src, float y_min_keep, float y_cut) {
        for (std::size_t i = 0; i + 2 < src.size(); i += 3) {
            Vertex a = src[i], b = src[i + 1], c = src[i + 2];
            const float min_y = std::min({a.py, b.py, c.py});
            const float max_y = std::max({a.py, b.py, c.py});
            // Drop ceiling slabs, overhead beams, pipes, troffers, hanging signs, and sky dome
            if (min_y >= y_cut - 0.02f) continue;
            if (max_y < y_min_keep) continue;
            // Drop downward-facing ceiling slabs
            if (!fl.open_air && a.ny < -0.5f && b.ny < -0.5f && c.ny < -0.5f && min_y > base_y + 1.5f) {
                continue;
            }
            // Drop distant exterior skyline ring to keep drone view clean on Roof Deck
            if (std::abs(a.px) > 58.0f || std::abs(a.pz) > 52.0f) continue;
            // Clamp tall vertical walls/pillars cleanly to the cutaway plane
            a.py = std::min(a.py, y_cut);
            b.py = std::min(b.py, y_cut);
            c.py = std::min(c.py, y_cut);
            out.push_back(a);
            out.push_back(b);
            out.push_back(c);
        }
    };
    keep_and_clip(raw, base_y - 1.0f, cut_y);

    // 2. Add solid architectural concrete cutaway top caps for pillars, barriers & perimeter walls
    gfx::MeshBuilder caps;
    const Color cap_col{0.31f, 0.33f, 0.36f};
    const Color cap_rim{0.44f, 0.46f, 0.49f};
    for (const drift::Obstacle& o : fl.obstacles) {
        if (o.kind == drift::ObstacleKind::Pillar) {
            const float top = fl.open_air ? (base_y + 0.96f) : cut_y;
            const V3 c = gfx::from_plan(o.box.center.x, o.box.center.y, top);
            const M4 xf = gfx::translate(c) * gfx::rotate_y(static_cast<float>(o.box.angle));
            const float hx = static_cast<float>(o.box.half.x);
            const float hz = static_cast<float>(o.box.half.y);
            caps.box({0, -0.02f, 0}, {hx + 0.01f, 0.025f, hz + 0.01f}, cap_rim, gfx::mat::Matte, xf);
            caps.box({0, 0.005f, 0}, {std::max(0.05f, hx - 0.05f), 0.008f, std::max(0.05f, hz - 0.05f)},
                     cap_col, gfx::mat::Matte, xf);
        }
    }
    // Perimeter wall top coping caps
    const float x0 = static_cast<float>(fl.min_x), x1 = static_cast<float>(fl.max_x);
    const float zN = static_cast<float>(-fl.max_y), zS = static_cast<float>(-fl.min_y);
    const float wall_top = fl.open_air ? (base_y + 1.15f) : (fl.parapet_height > 0.0 ? base_y + static_cast<float>(fl.parapet_height) : cut_y);
    const float wt = 0.45f;
    caps.box({0.5f * (x0 + x1), wall_top, zN - wt}, {0.5f * (x1 - x0) + wt * 2.0f, 0.04f, wt}, cap_col, gfx::mat::Matte);
    caps.box({0.5f * (x0 + x1), wall_top, zS + wt}, {0.5f * (x1 - x0) + wt * 2.0f, 0.04f, wt}, cap_col, gfx::mat::Matte);
    caps.box({x0 - wt, wall_top, 0.5f * (zN + zS)}, {wt, 0.04f, 0.5f * (zS - zN)}, cap_col, gfx::mat::Matte);
    caps.box({x1 + wt, wall_top, 0.5f * (zN + zS)}, {wt, 0.04f, 0.5f * (zS - zN)}, cap_col, gfx::mat::Matte);

    // 3. Add concrete ramp slabs touching this floor + painted directional arrows (NO chevrons/labels!)
    for (const drift::Ramp& r : tower.ramps) {
        if (r.lower_floor != fidx && r.upper_floor != fidx) continue;
        const bool is_up = (r.lower_floor == fidx);
        constexpr int kSegs = 20;
        const float rx0 = static_cast<float>(r.min_x);
        const float rx1 = static_cast<float>(r.max_x);
        const float dir_y = r.high_y > r.low_y ? 1.0f : -1.0f;
        const float road_col_v = 0.26f;
        const Color road_col{road_col_v, road_col_v + 0.008f, road_col_v + 0.016f};
        const Color amber{0.84f, 0.58f, 0.045f};
        const Color white{0.84f, 0.85f, 0.82f};
        const Color curb_col{0.34f, 0.36f, 0.39f};

        for (int i = 0; i < kSegs; ++i) {
            const double t0 = static_cast<double>(i) / kSegs;
            const double t1 = static_cast<double>(i + 1) / kSegs;
            const double py0 = r.low_y + (r.high_y - r.low_y) * t0;
            const double py1 = r.low_y + (r.high_y - r.low_y) * t1;
            double rz0 = 0.0, rz1 = 0.0, s0 = 0.0, s1 = 0.0;
            r.sample(py0, rz0, s0);
            r.sample(py1, rz1, s1);
            const float y0 = static_cast<float>(rz0);
            const float y1 = static_cast<float>(rz1);
            const float z0 = static_cast<float>(-py0);
            const float z1 = static_cast<float>(-py1);
            const V3 a0{rx0, y0, z0}, b0{rx1, y0, z0}, b1{rx1, y1, z1}, a1{rx0, y1, z1};
            if (dir_y > 0.0f) {
                caps.quad(a0, b0, b1, a1, road_col, gfx::mat::Concrete);
            } else {
                caps.quad(a1, b1, b0, a0, road_col, gfx::mat::Concrete);
            }
            // Concrete side curb parapets framing the ramp chute
            const float cw = 0.32f;
            const float ch = 0.35f;
            auto curb = [&](float cx_side) {
                const V3 q0{cx_side - cw, y0 + ch, z0}, q1{cx_side + cw, y0 + ch, z0};
                const V3 q2{cx_side + cw, y1 + ch, z1}, q3{cx_side - cw, y1 + ch, z1};
                if (dir_y > 0.0f) caps.quad(q0, q1, q2, q3, curb_col, gfx::mat::Matte);
                else caps.quad(q3, q2, q1, q0, curb_col, gfx::mat::Matte);
            };
            curb(rx0 - 0.16f);
            curb(rx1 + 0.16f);
            // Painted side lane edge lines
            const V3 up_n{0.0f, 0.015f, 0.0f};
            auto stripe = [&](float sx, float hw, Color col) {
                const V3 p0{sx - hw, y0, z0}, p1{sx + hw, y0, z0}, p2{sx + hw, y1, z1}, p3{sx - hw, y1, z1};
                if (dir_y > 0.0f) caps.quad(p0 + up_n, p1 + up_n, p2 + up_n, p3 + up_n, col, gfx::mat::FloorPaint);
                else caps.quad(p3 + up_n, p2 + up_n, p1 + up_n, p0 + up_n, col, gfx::mat::FloorPaint);
            };
            stripe(rx0 + 0.55f, 0.10f, white);
            stripe(rx1 - 0.55f, 0.10f, white);
            if (i % 2 == 0) stripe(0.5f * (rx0 + rx1), 0.09f, amber);
        }
        // Real painted concrete directional arrows on the ramp (pointing UP or DOWN)
        for (const float frac : {0.20f, 0.50f, 0.80f}) {
            append_painted_ramp_arrow(caps, r, is_up, frac);
        }
    }

    out.insert(out.end(), caps.verts.begin(), caps.verts.end());
    return out;
}

std::vector<ObstacleBoxGpu> collect_floor_obstacles(const drift::Garage& fl) {
    std::vector<ObstacleBoxGpu> res;
    res.reserve(std::min(fl.obstacles.size(), kMaxObstacles));
    for (const drift::Obstacle& o : fl.obstacles) {
        if (res.size() >= kMaxObstacles) break;
        const float ca = static_cast<float>(std::cos(o.box.angle));
        const float sa = static_cast<float>(std::sin(o.box.angle));
        res.push_back({
            static_cast<float>(o.box.center.x),
            static_cast<float>(-o.box.center.y),  // render Z = -plan_y
            static_cast<float>(o.box.half.x),
            static_cast<float>(o.box.half.y),
            ca,
            -sa,  // rotation sign flips with Z = -Y
            o.kind == drift::ObstacleKind::Pillar ? kCutHeight : 1.15f,
            o.kind == drift::ObstacleKind::Pillar ? 1.0f : 0.0f,
        });
    }
    return res;
}

// ---------------------------------------------------------------------------
// Whole-Floor Persistent Dark Rubber Skids + Volumetric Swirling Smoke
// ---------------------------------------------------------------------------
class DroneSkids {
public:
    static constexpr std::size_t kMaxSegs = 16384;

    void clear() {
        verts_.clear();
        head_ = 0;
        active_.fill(false);
    }

    void update(const std::array<V3, 4>& contacts, const std::array<float, 4>& slip_alpha,
                V3 road_normal) {
        const V3 lift = road_normal * 0.016f;
        for (std::size_t w = 0; w < 4; ++w) {
            const float a = slip_alpha[w];
            const V3 p = contacts[w] + lift;
            if (a > 0.06f) {
                if (!active_[w]) {
                    active_[w] = true;
                    last_[w] = p;
                } else {
                    const V3 diff = p - last_[w];
                    const float d2 = gfx::dot(diff, diff);
                    if (d2 > 0.12f * 0.12f && d2 < 25.0f) {
                        const float half_w = (w >= 2) ? 0.155f : 0.115f;
                        add(last_[w], p, road_normal, half_w, a);
                        last_[w] = p;
                    } else if (d2 >= 25.0f) {
                        last_[w] = p;
                    }
                }
            } else if (a < 0.03f) {
                active_[w] = false;
            }
        }
    }

    const std::vector<Vertex>& vertices() const { return verts_; }

private:
    void add(V3 a, V3 b, V3 n, float half_w, float alpha) {
        const V3 d = gfx::normalize(b - a);
        const V3 side = gfx::normalize(gfx::cross(d, n)) * half_w;
        const float m = gfx::mat::Skid;
        Vertex* dst = nullptr;
        if (verts_.size() < kMaxSegs * 6) {
            const std::size_t at = verts_.size();
            verts_.resize(at + 6);
            dst = verts_.data() + at;
        } else {
            dst = verts_.data() + head_ * 6;
            head_ = (head_ + 1) % kMaxSegs;
        }
        dst[0] = {a.x - side.x, a.y, a.z - side.z, n.x, n.y, n.z, -1.0f, 0.0f, alpha, m};
        dst[1] = {a.x + side.x, a.y, a.z + side.z, n.x, n.y, n.z,  1.0f, 0.0f, alpha, m};
        dst[2] = {b.x + side.x, b.y, b.z + side.z, n.x, n.y, n.z,  1.0f, 0.0f, alpha, m};
        dst[3] = dst[0];
        dst[4] = dst[2];
        dst[5] = {b.x - side.x, b.y, b.z - side.z, n.x, n.y, n.z, -1.0f, 0.0f, alpha, m};
    }

    std::vector<Vertex> verts_;
    std::size_t head_{0};
    std::array<bool, 4> active_{};
    std::array<V3, 4> last_{};
};

class DroneSmoke {
public:
    void clear() {
        puffs_.clear();
        verts_.clear();
        spawn_acc_.fill(0.0f);
        has_prev_ = false;
    }

    void update(float dt, const std::array<V3, 4>& contacts, const std::array<float, 4>& intensity,
                V3 car_vel, float yaw_rate_hint, float floor_y, float quality, bool reduced_motion) {
        if (reduced_motion) {
            clear();
            return;
        }
        const std::size_t max_puffs = static_cast<std::size_t>(std::clamp(165.0f * quality, 35.0f, 165.0f));
        if (dt > 0.0f && dt < 0.25f) {
            for (std::size_t w = 2; w < 4; ++w) {
                const float k = intensity[w];
                const V3 p_cur = contacts[w];
                const V3 p_prev = has_prev_ ? prev_contacts_[w] : p_cur;
                const float move_d = gfx::length(p_cur - p_prev);
                const bool jump = move_d > 4.0f;
                // Continuous sub-stepped emission along tire sweep (ultra-fast GPU overdraw + rich swirling curls!)
                spawn_acc_[w] += dt * (27.0f * quality) * (0.35f + 0.65f * k) * k;
                const int to_spawn = static_cast<int>(spawn_acc_[w]);
                spawn_acc_[w] -= static_cast<float>(to_spawn);
                for (int s = 0; s < to_spawn; ++s) {
                    if (puffs_.size() >= max_puffs) puffs_.erase(puffs_.begin());
                    const float frac = (to_spawn > 1 && !jump)
                        ? (static_cast<float>(s) + next01() * 0.5f) / static_cast<float>(to_spawn)
                        : 1.0f;
                    const V3 emit_p = jump ? p_cur : (p_prev + (p_cur - p_prev) * frac);
                    Puff p{};
                    p.seed = next01();
                    p.rot = next01() * 6.28318f;
                    p.spin = (next01() - 0.5f) * 1.45f + yaw_rate_hint * 0.45f;
                    p.pos = emit_p + V3{range(-0.20f, 0.20f), 0.15f + next01() * 0.10f, range(-0.20f, 0.20f)};
                    // Wake curls cleanly outward from the sliding rear wheel arches into swirling eddies
                    const V3 spread{range(-1.85f, 1.85f), range(0.18f, 0.50f), range(-1.85f, 1.85f)};
                    p.vel = car_vel * 0.14f + spread;
                    p.life = range(2.15f, 3.35f);
                    p.size0 = range(0.54f, 0.80f);
                    p.size_grow = range(2.10f, 3.35f);
                    p.alpha = (0.095f + 0.165f * k);
                    puffs_.push_back(p);
                }
            }
            prev_contacts_ = contacts;
            has_prev_ = true;

            const float drag = std::exp(-1.40f * dt);
            for (Puff& p : puffs_) {
                p.age += dt;
                p.rot += p.spin * dt;
                // Broad curling vortex drift as the smoke expands and thins out
                const float swirl_a = p.seed * 6.28318f + p.age * 1.15f;
                p.vel = p.vel * drag + V3{std::cos(swirl_a) * 0.55f * dt, 0.06f * dt, std::sin(swirl_a) * 0.55f * dt};
                p.pos += p.vel * dt;
                p.pos.y = std::min(p.pos.y, floor_y + 1.85f);
            }
            puffs_.erase(std::remove_if(puffs_.begin(), puffs_.end(),
                                        [](const Puff& p) { return p.age >= p.life; }),
                         puffs_.end());
        }
    }

    void build() {
        verts_.clear();
        if (puffs_.empty()) return;
        verts_.reserve(puffs_.size() * 6);
        const float m = gfx::mat::Smoke;
        for (const Puff& p : puffs_) {
            const float t = std::clamp(p.age / p.life, 0.0f, 1.0f);
            const float fade_in = std::min(1.0f, t * 8.5f);
            const float fade_out = std::pow(1.0f - t, 1.85f);
            const float a = p.alpha * fade_in * fade_out;
            if (a < 0.003f) continue;
            const float sz = p.size0 + p.size_grow * std::pow(t, 0.62f);
            const float cr = std::cos(p.rot) * sz;
            const float sr = std::sin(p.rot) * sz;
            const V3 r{cr, 0.0f, sr};
            const V3 u{-sr, 0.0f, cr};
            const V3 c0 = p.pos - r - u;
            const V3 c1 = p.pos + r - u;
            const V3 c2 = p.pos + r + u;
            const V3 c3 = p.pos - r + u;
            verts_.push_back({c0.x, c0.y, c0.z, p.seed, t, 1.0f, -1.0f, -1.0f, a, m});
            verts_.push_back({c1.x, c1.y, c1.z, p.seed, t, 1.0f,  1.0f, -1.0f, a, m});
            verts_.push_back({c2.x, c2.y, c2.z, p.seed, t, 1.0f,  1.0f,  1.0f, a, m});
            verts_.push_back({c0.x, c0.y, c0.z, p.seed, t, 1.0f, -1.0f, -1.0f, a, m});
            verts_.push_back({c2.x, c2.y, c2.z, p.seed, t, 1.0f,  1.0f,  1.0f, a, m});
            verts_.push_back({c3.x, c3.y, c3.z, p.seed, t, 1.0f, -1.0f,  1.0f, a, m});
        }
    }

    const std::vector<Vertex>& vertices() const { return verts_; }

private:
    struct Puff {
        V3 pos, vel;
        float age{0}, life{2.8f}, size0{0.7f}, size_grow{2.8f}, alpha{0.18f}, seed{0}, rot{0}, spin{0};
    };
    float next01() {
        rng_ = rng_ * 1664525u + 1013904223u;
        return static_cast<float>(rng_ >> 8) / 16777216.0f;
    }
    float range(float a, float b) { return a + (b - a) * next01(); }

    std::vector<Puff> puffs_;
    std::vector<Vertex> verts_;
    std::array<float, 4> spawn_acc_{};
    std::array<V3, 4> prev_contacts_{};
    bool has_prev_{false};
    std::uint32_t rng_{0x51A7F00Du};
};

// ---------------------------------------------------------------------------
// Frame Input Parameters (from stdin or CLI)
// ---------------------------------------------------------------------------
struct DroneFrameInput {
    int floor_idx{0};
    float x{-33.0f}, y{-19.0f}, z{0.0f};
    float yaw{0.0f}, pitch{0.0f}, roll{0.0f};
    float steer_stick{0.0f};  // -1 left .. +1 right
    float wheel_spin{0.0f};
    float brake{0.0f};
    int drifting{0};
    int handbrake{0};
    float speed_ms{0.0f};
    float beta_deg{0.0f};
    float ax_g{0.0f}, ay_g{0.0f};
    std::array<float, 4> util{0, 0, 0, 0};
    float cam_x{-33.0f}, cam_y{-19.0f};
    float cam_vx{0.0f}, cam_vy{0.0f};
    float time_s{0.0f};
    float dt{1.0f / 60.0f};
    float span_m{27.0f};
    std::uint32_t width{1024}, height{680};
    float smoke_q{1.0f};
    int reduced_motion{0};
    int paint_idx{0};
    int ai_vision{0};
    unsigned visited_mask{0};
    float ai_cam_ex{0.0f}, ai_cam_ey{0.0f};
    float ai_cam_lx{0.0f}, ai_cam_ly{0.0f};
    float ai_cam_fov{1.38f};
    int has_ai_cam{0};
};

// ---------------------------------------------------------------------------
// Real-Pixel AI Vision Overlay (strict player-camera frustum, unoccluded sight rays,
// visible-only pillars & open ramp portals — zero 360-deg x-ray or through-wall GPS!)
// ---------------------------------------------------------------------------
class DroneAiVision {
public:
    void clear() { verts_.clear(); }
    const std::vector<Vertex>& vertices() const { return verts_; }

    void build(const drift::Garage& fl, const drift::ParkingTower* tower,
               const drift::VehicleParams& vp, const DroneFrameInput& in, double car_z) {
        verts_.clear();
        if (in.ai_vision == 0 || in.paint_idx < 0) return;

        const float y_hud = static_cast<float>(car_z) + 0.085f;
        const double cy = std::cos(in.yaw);
        const double sy = std::sin(in.yaw);
        const double max_ray = fl.open_air ? 42.0 : 34.0;

        // Reconstruct active player camera eye, look direction, and exact 16:9 horizontal FOV.
        double eye_x = static_cast<double>(in.x) - cy * 8.5;
        double eye_y = static_cast<double>(in.y) - sy * 8.5;
        double look_x = static_cast<double>(in.x);
        double look_y = static_cast<double>(in.y);
        double fov_y = 1.38;
        if (in.has_ai_cam != 0) {
            eye_x = static_cast<double>(in.ai_cam_ex);
            eye_y = static_cast<double>(in.ai_cam_ey);
            look_x = static_cast<double>(in.ai_cam_lx);
            look_y = static_cast<double>(in.ai_cam_ly);
            fov_y = std::clamp(static_cast<double>(in.ai_cam_fov), 0.85, 1.42);
        }
        double fx = look_x - eye_x;
        double fy = look_y - eye_y;
        const double flen = std::hypot(fx, fy);
        if (flen > 1e-4) {
            fx /= flen;
            fy /= flen;
        } else {
            fx = cy;
            fy = sy;
        }
        const double rx_dir = fy;
        const double ry_dir = -fx;
        const double tan_half_x = std::tan(0.5 * fov_y) * (16.0 / 9.0);

        auto cast_ray = [&](double dx, double dy, int& hit_obs_idx) -> double {
            double best = max_ray;
            hit_obs_idx = -1;
            for (const drift::Wall& w : fl.walls) {
                const double denom = w.normal.x * dx + w.normal.y * dy;
                if (denom >= -1e-6) continue;
                const double dist_n = (w.normal.x * eye_x + w.normal.y * eye_y) - w.offset;
                if (dist_n <= 0.0) { best = 0.0; return 0.0; }
                const double t = dist_n / (-denom);
                if (t > 0.0 && t < best) best = t;
            }
            for (std::size_t oi = 0; oi < fl.obstacles.size(); ++oi) {
                const drift::Obstacle& o = fl.obstacles[oi];
                const double rx = eye_x - o.box.center.x;
                const double ry = eye_y - o.box.center.y;
                const double rbound = o.box.bounding_radius();
                const double proj = rx * dx + ry * dy;
                if (proj > rbound) continue;
                if (rx * rx + ry * ry > (best + rbound) * (best + rbound)) continue;
                const double ca = std::cos(o.box.angle);
                const double sa = std::sin(o.box.angle);
                const double lox = rx * ca + ry * sa;
                const double loy = -rx * sa + ry * ca;
                const double ldx = dx * ca + dy * sa;
                const double ldy = -dx * sa + dy * ca;
                double tmin = 0.0;
                double tmax = best;
                auto slab = [&](double p, double d, double h) -> bool {
                    if (std::abs(d) < 1e-8) return std::abs(p) <= h;
                    const double inv = 1.0 / d;
                    double t0 = (-h - p) * inv;
                    double t1 = (h - p) * inv;
                    if (t0 > t1) std::swap(t0, t1);
                    tmin = std::max(tmin, t0);
                    tmax = std::min(tmax, t1);
                    return tmin <= tmax;
                };
                if (slab(lox, ldx, o.box.half.x) && slab(loy, ldy, o.box.half.y)) {
                    if (tmin > 0.0 && tmin < best) {
                        best = tmin;
                        hit_obs_idx = static_cast<int>(oi);
                    }
                }
            }
            return best;
        };

        auto push_quad = [&](float ax, float ay_p, float bx, float by_p, float half_w,
                             float r, float g, float b, float a) {
            const float vx = bx - ax;
            const float vy = by_p - ay_p;
            const float len = std::hypot(vx, vy);
            if (len < 1e-4f) return;
            const float nx = (-vy / len) * half_w;
            const float ny = (vx / len) * half_w;
            const V3 p0 = gfx::from_plan(ax + nx, ay_p + ny, y_hud);
            const V3 p1 = gfx::from_plan(ax - nx, ay_p - ny, y_hud);
            const V3 p2 = gfx::from_plan(bx - nx, by_p - ny, y_hud);
            const V3 p3 = gfx::from_plan(bx + nx, by_p + ny, y_hud);
            constexpr float kMat = 25.0f;
            verts_.push_back({p0.x, p0.y, p0.z, a, 1.0f, 0.0f, r, g, b, kMat});
            verts_.push_back({p1.x, p1.y, p1.z, a, 1.0f, 0.0f, r, g, b, kMat});
            verts_.push_back({p2.x, p2.y, p2.z, a, 1.0f, 0.0f, r, g, b, kMat});
            verts_.push_back({p0.x, p0.y, p0.z, a, 1.0f, 0.0f, r, g, b, kMat});
            verts_.push_back({p2.x, p2.y, p2.z, a, 1.0f, 0.0f, r, g, b, kMat});
            verts_.push_back({p3.x, p3.y, p3.z, a, 1.0f, 0.0f, r, g, b, kMat});
        };

        auto push_dot = [&](float cx, float cy_p, float rad, float r, float g, float b, float a) {
            constexpr int kSeg = 8;
            constexpr float kMat = 25.0f;
            const V3 ctr = gfx::from_plan(cx, cy_p, y_hud + 0.01f);
            for (int i = 0; i < kSeg; ++i) {
                const float a0 = static_cast<float>(i) * (6.2831853f / kSeg);
                const float a1 = static_cast<float>(i + 1) * (6.2831853f / kSeg);
                const V3 q0 = gfx::from_plan(cx + std::cos(a0) * rad, cy_p + std::sin(a0) * rad, y_hud + 0.01f);
                const V3 q1 = gfx::from_plan(cx + std::cos(a1) * rad, cy_p + std::sin(a1) * rad, y_hud + 0.01f);
                verts_.push_back({ctr.x, ctr.y, ctr.z, a, 1.0f, 0.0f, r, g, b, kMat});
                verts_.push_back({q0.x, q0.y, q0.z, a * 0.45f, 1.0f, 0.0f, r, g, b, kMat});
                verts_.push_back({q1.x, q1.y, q1.z, a * 0.45f, 1.0f, 0.0f, r, g, b, kMat});
            }
        };

        auto push_ring = [&](float cx, float cy_p, float rad, float thick, float r, float g, float b, float a) {
            constexpr int kSeg = 20;
            for (int i = 0; i < kSeg; ++i) {
                const float a0 = static_cast<float>(i) * (6.2831853f / kSeg);
                const float a1 = static_cast<float>(i + 1) * (6.2831853f / kSeg);
                push_quad(cx + std::cos(a0) * rad, cy_p + std::sin(a0) * rad,
                          cx + std::cos(a1) * rad, cy_p + std::sin(a1) * rad,
                          thick * 0.5f, r, g, b, a);
            }
        };

        // 1. Strict Player-Camera FOV Cone + 24 Unoccluded Sight Rays from camera eye!
        constexpr int kRays = 24;
        std::array<float, kRays> hit_x{};
        std::array<float, kRays> hit_y{};
        std::vector<int> visible_pillars;
        bool visible_up_ramp = false;
        bool visible_dn_ramp = false;
        const int up_r = (tower != nullptr) ? tower->up_ramp_for_floor(fl.floor_index) : -1;
        const int dn_r = (tower != nullptr) ? tower->down_ramp_for_floor(fl.floor_index) : -1;

        for (int i = 0; i < kRays; ++i) {
            const double u = -1.0 + 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(kRays);
            const double ux = u * tan_half_x;
            const double rdx = fx + ux * rx_dir;
            const double rdy = fy + ux * ry_dir;
            const double inv = 1.0 / std::hypot(rdx, rdy);
            const double dx = rdx * inv;
            const double dy = rdy * inv;
            int hit_oi = -1;
            const double raw_d = cast_ray(dx, dy, hit_oi);
            const double draw_d = std::min(raw_d, 22.0);
            const float ex = static_cast<float>(eye_x + dx * draw_d);
            const float ey_p = static_cast<float>(eye_y + dy * draw_d);
            hit_x[static_cast<std::size_t>(i)] = ex;
            hit_y[static_cast<std::size_t>(i)] = ey_p;

            if (hit_oi >= 0 && fl.obstacles[static_cast<std::size_t>(hit_oi)].kind == drift::ObstacleKind::Pillar) {
                if (std::find(visible_pillars.begin(), visible_pillars.end(), hit_oi) == visible_pillars.end()) {
                    visible_pillars.push_back(hit_oi);
                }
            }

            // Check if this unoccluded camera ray sees directly into an open ramp portal.
            auto check_ramp_ray = [&](int ridx, bool is_up) {
                if (ridx < 0 || tower == nullptr) return;
                const drift::Ramp& r = tower->ramps[static_cast<std::size_t>(ridx)];
                const double py = is_up ? r.low_y : r.high_y;
                const double edir = is_up ? ((r.high_y > r.low_y) ? 1.0 : -1.0)
                                          : ((r.low_y > r.high_y) ? 1.0 : -1.0);
                if (dy * edir <= 1e-6 || (eye_y - py) * edir > 0.5) return;
                const double tp = (py - eye_y) / dy;
                if (tp <= 0.25 || tp >= raw_d - 0.05) return;
                const double hx = eye_x + tp * dx;
                if (hx >= r.min_x + 0.2 && hx <= r.max_x - 0.2) {
                    if (is_up) visible_up_ramp = true;
                    else visible_dn_ramp = true;
                }
            };
            check_ramp_ray(up_r, true);
            check_ramp_ray(dn_r, false);

            // Distance from the car to the hit point colors threat proximity accurately.
            const double hit_car_d = std::hypot((eye_x + dx * raw_d) - in.x, (eye_y + dy * raw_d) - in.y);
            float cr, cg, cb, ca, w_beam;
            if (hit_car_d < 5.5) {
                cr = 0.98f; cg = 0.28f; cb = 0.28f; ca = 0.62f; w_beam = 0.050f;
            } else if (hit_car_d < 10.5) {
                cr = 0.98f; cg = 0.72f; cb = 0.16f; ca = 0.36f; w_beam = 0.038f;
            } else {
                cr = 0.26f; cg = 0.78f; cb = 0.96f; ca = 0.18f; w_beam = 0.028f;
            }
            push_quad(static_cast<float>(eye_x), static_cast<float>(eye_y), ex, ey_p,
                      w_beam, cr, cg, cb, ca);
            if (raw_d < 21.8) {
                push_dot(static_cast<float>(eye_x + dx * raw_d), static_cast<float>(eye_y + dy * raw_d),
                         hit_car_d < 5.5 ? 0.24f : 0.16f, cr, cg, cb, std::min(0.90f, ca + 0.25f));
            }
        }

        // Translucent light cone fill inside camera FOV so blind spots behind the camera stand out!
        {
            constexpr float kMat = 25.0f;
            const V3 ctr = gfx::from_plan(eye_x, eye_y, y_hud - 0.01f);
            for (int i = 0; i + 1 < kRays; ++i) {
                const V3 p0 = gfx::from_plan(hit_x[static_cast<std::size_t>(i)],
                                             hit_y[static_cast<std::size_t>(i)], y_hud - 0.01f);
                const V3 p1 = gfx::from_plan(hit_x[static_cast<std::size_t>(i + 1)],
                                             hit_y[static_cast<std::size_t>(i + 1)], y_hud - 0.01f);
                verts_.push_back({ctr.x, ctr.y, ctr.z, 0.11f, 1.0f, 0.0f, 0.28f, 0.76f, 0.98f, kMat});
                verts_.push_back({p0.x, p0.y, p0.z, 0.03f, 1.0f, 0.0f, 0.28f, 0.76f, 0.98f, kMat});
                verts_.push_back({p1.x, p1.y, p1.z, 0.03f, 1.0f, 0.0f, 0.28f, 0.76f, 0.98f, kMat});
            }
            // Crisp left & right frustum edge rays + active camera eye marker!
            push_quad(static_cast<float>(eye_x), static_cast<float>(eye_y),
                      hit_x[0], hit_y[0], 0.06f, 0.42f, 0.86f, 1.0f, 0.78f);
            push_quad(static_cast<float>(eye_x), static_cast<float>(eye_y),
                      hit_x[kRays - 1], hit_y[kRays - 1], 0.06f, 0.42f, 0.86f, 1.0f, 0.78f);
            push_ring(static_cast<float>(eye_x), static_cast<float>(eye_y), 0.55f, 0.12f,
                      0.45f, 0.88f, 1.0f, 0.92f);
            push_dot(static_cast<float>(eye_x), static_cast<float>(eye_y), 0.26f,
                     1.0f, 1.0f, 1.0f, 0.95f);
        }

        // 2. Nose heading vs travel velocity vector + translucent drift-slip wedge
        const float beta_rad = in.beta_deg * (3.14159265f / 180.0f);
        const float vel_yaw = in.yaw + beta_rad;
        const float nose_len = 4.4f;
        const float vel_len = std::clamp(in.speed_ms * 0.40f, 2.2f, 6.8f);
        const float nx_end = in.x + std::cos(in.yaw) * nose_len;
        const float ny_end = in.y + std::sin(in.yaw) * nose_len;
        const float vx_end = in.x + std::cos(vel_yaw) * vel_len;
        const float vy_end = in.y + std::sin(vel_yaw) * vel_len;

        if (std::abs(in.beta_deg) > 6.0f && in.speed_ms > 2.5f) {
            constexpr int kWedge = 8;
            constexpr float kMat = 25.0f;
            const V3 ctr = gfx::from_plan(in.x, in.y, y_hud + 0.005f);
            const float wr = in.drifting ? 0.20f : 0.30f;
            const float wg = in.drifting ? 0.90f : 0.76f;
            const float wb = in.drifting ? 0.54f : 0.98f;
            const float wa = in.drifting ? 0.28f : 0.16f;
            for (int i = 0; i < kWedge; ++i) {
                const float a0 = in.yaw + beta_rad * (static_cast<float>(i) / kWedge);
                const float a1 = in.yaw + beta_rad * (static_cast<float>(i + 1) / kWedge);
                const V3 p0 = gfx::from_plan(in.x + std::cos(a0) * 4.0f, in.y + std::sin(a0) * 4.0f, y_hud + 0.005f);
                const V3 p1 = gfx::from_plan(in.x + std::cos(a1) * 4.0f, in.y + std::sin(a1) * 4.0f, y_hud + 0.005f);
                verts_.push_back({ctr.x, ctr.y, ctr.z, wa * 0.8f, 1.0f, 0.0f, wr, wg, wb, kMat});
                verts_.push_back({p0.x, p0.y, p0.z, wa * 0.35f, 1.0f, 0.0f, wr, wg, wb, kMat});
                verts_.push_back({p1.x, p1.y, p1.z, wa * 0.35f, 1.0f, 0.0f, wr, wg, wb, kMat});
            }
        }
        push_quad(in.x + std::cos(in.yaw) * 2.15f, in.y + std::sin(in.yaw) * 2.15f,
                  nx_end, ny_end, 0.045f, 0.92f, 0.95f, 1.0f, 0.72f);
        if (in.speed_ms > 2.0f) {
            const float vr = in.drifting ? 0.24f : 0.34f;
            const float vg = in.drifting ? 0.96f : 0.80f;
            const float vb = in.drifting ? 0.56f : 1.00f;
            push_quad(in.x, in.y, vx_end, vy_end, 0.065f, vr, vg, vb, 0.82f);
            const float a_l = vel_yaw + 2.55f;
            const float a_r = vel_yaw - 2.55f;
            push_quad(vx_end, vy_end, vx_end + std::cos(a_l) * 0.75f, vy_end + std::sin(a_l) * 0.75f,
                      0.06f, vr, vg, vb, 0.85f);
            push_quad(vx_end, vy_end, vx_end + std::cos(a_r) * 0.75f, vy_end + std::sin(a_r) * 0.75f,
                      0.06f, vr, vg, vb, 0.85f);
        }

        // 3. Highlight ONLY pillars actually visible & unoccluded inside the camera frustum!
        for (int oi : visible_pillars) {
            const drift::Obstacle& o = fl.obstacles[static_cast<std::size_t>(oi)];
            const double dist = std::hypot(o.box.center.x - in.x, o.box.center.y - in.y);
            const double rad = std::max(o.box.half.x, o.box.half.y);
            const bool clip = dist < (rad + 3.2);
            const float pr = clip ? 0.28f : 0.34f;
            const float pg = clip ? 0.96f : 0.78f;
            const float pb = clip ? 0.56f : 1.00f;
            push_ring(static_cast<float>(o.box.center.x), static_cast<float>(o.box.center.y),
                      static_cast<float>(rad + 0.65), clip ? 0.14f : 0.09f,
                      pr, pg, pb, clip ? 0.78f : 0.45f);
        }

        // 4. Highlight open ramp threshold bar ONLY when directly visible in the camera frustum!
        auto draw_visible_portal = [&](int ridx, bool is_up) {
            if (ridx < 0 || tower == nullptr) return;
            const drift::Ramp& r = tower->ramps[static_cast<std::size_t>(ridx)];
            const float ry = static_cast<float>(is_up ? r.low_y : r.high_y);
            const float cr = is_up ? 0.24f : 0.36f;
            const float cg = is_up ? 0.95f : 0.78f;
            const float cb = is_up ? 0.60f : 1.00f;
            push_quad(static_cast<float>(r.min_x + 0.4), ry,
                      static_cast<float>(r.max_x - 0.4), ry, 0.18f, cr, cg, cb, 0.78f);
        };
        if (visible_up_ramp) draw_visible_portal(up_r, true);
        if (visible_dn_ramp) draw_visible_portal(dn_r, false);
        (void)vp;
    }

private:
    std::vector<Vertex> verts_;
};

// ---------------------------------------------------------------------------
// Metal Offscreen Drone Renderer
// ---------------------------------------------------------------------------
class DroneRenderer {
public:
    ~DroneRenderer() { shutdown(); }

    bool init(std::string& error) {
        device_ = MTL::CreateSystemDefaultDevice();
        if (!device_) { error = "no Metal device"; return false; }
        queue_ = device_->newCommandQueue();
        if (!queue_) { error = "no Metal command queue"; return false; }
        samples_ = device_->supportsTextureSampleCount(4) ? NS::UInteger(4) : NS::UInteger(1);

        // Compile MSL shaders (reusing exact kTailLamp/kHeadlamp constants from car_mesh.cpp!)
        const std::string src =
            std::string(kDroneShadersPrefix) + gfx::car_shape_shader_constants(false) + kDroneShadersBody;
        NS::Error* err = nullptr;
        MTL::Library* lib = device_->newLibrary(
            NS::String::string(src.c_str(), NS::UTF8StringEncoding), nullptr, &err);
        if (!lib) {
            error = std::string("MSL compile failed: ") +
                    (err ? err->localizedDescription()->utf8String() : "unknown");
            return false;
        }
        opaque_pso_ = make_scene_pso(lib, "drone_vs", "drone_opaque_fs", false, error);
        blend_pso_ = make_scene_pso(lib, "drone_vs", "drone_blend_fs", true, error);
        post_pso_ = make_post_pso(lib, "post_vs", "post_fs", error);
        lib->release();
        if (!opaque_pso_ || !blend_pso_ || !post_pso_) return false;

        MTL::DepthStencilDescriptor* dsd = MTL::DepthStencilDescriptor::alloc()->init();
        dsd->setDepthCompareFunction(MTL::CompareFunctionGreater);
        dsd->setDepthWriteEnabled(true);
        depth_write_ = device_->newDepthStencilState(dsd);
        dsd->setDepthWriteEnabled(false);
        depth_read_ = device_->newDepthStencilState(dsd);
        dsd->release();

        // Build all 7 floors from the real shared_parking_tower()!
        tower_ = drift::shared_parking_tower();
        for (int f = 0; f < drift::ParkingTower::kFloorCount; ++f) {
            auto verts = build_drone_floor_verts(*tower_, f);
            floors_[static_cast<std::size_t>(f)].vbuf = upload_static(verts, floors_[static_cast<std::size_t>(f)].vcount);
            floors_[static_cast<std::size_t>(f)].obstacles = collect_floor_obstacles(tower_->floor(f));
        }

        // Upload real baked FD3S RX-7 meshes
        const drift::VehicleParams vp{};
        body_buf_ = upload_indexed(gfx::build_car_body_indexed(vp), body_idx_, body_count_);
        glass_buf_ = upload_indexed(gfx::build_car_glass_indexed(vp), glass_idx_, glass_count_);
        pod_buf_[0] = upload_indexed(gfx::build_headlight_pod_indexed(false), pod_idx_[0], pod_count_[0]);
        pod_buf_[1] = upload_indexed(gfx::build_headlight_pod_indexed(true), pod_idx_[1], pod_count_[1]);
        const float r = gfx::kVisualWheelRadius;
        wheel_buf_[0] = upload_static(gfx::build_wheel(r, gfx::kFrontTireWidth, false), wheel_count_[0]);
        wheel_buf_[1] = upload_static(gfx::build_wheel(r, gfx::kFrontTireWidth, true), wheel_count_[1]);
        wheel_buf_[2] = upload_static(gfx::build_wheel(r, gfx::kRearTireWidth, false), wheel_count_[2]);
        wheel_buf_[3] = upload_static(gfx::build_wheel(r, gfx::kRearTireWidth, true), wheel_count_[3]);
        caliper_buf_[0] = upload_static(gfx::build_brake_caliper(false, true), caliper_count_[0]);
        caliper_buf_[1] = upload_static(gfx::build_brake_caliper(true, true), caliper_count_[1]);
        caliper_buf_[2] = upload_static(gfx::build_brake_caliper(false, false), caliper_count_[2]);
        caliper_buf_[3] = upload_static(gfx::build_brake_caliper(true, false), caliper_count_[3]);
        shadow_buf_ = upload_static(gfx::build_shadow_quad(2.50f, 1.30f), shadow_count_);

        obs_buf_ = device_->newBuffer(kMaxObstacles * sizeof(ObstacleBoxGpu), MTL::ResourceStorageModeShared);
        return true;
    }

    void reset_effects() {
        skids_.clear();
        smoke_.clear();
        last_floor_ = -1;
    }

    bool render(const DroneFrameInput& in, std::vector<std::uint8_t>& out_rgb24, double& out_ms,
                bool convert_rgb24 = true, const char* direct_shm32 = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

        const int fl_idx = std::clamp(in.floor_idx, 0, drift::ParkingTower::kFloorCount - 1);
        const drift::Garage& fl = tower_->floor(fl_idx);
        const drift::VehicleParams vp{};

        // Clear per-floor skids & smoke when moving to a new floor (skids persist for whole floor visit!)
        if (in.paint_idx >= 0) {
            if (last_floor_ >= 0 && last_floor_ != fl_idx) {
                skids_.clear();
                smoke_.clear();
            }
            last_floor_ = fl_idx;
        }

        if (in.width != width_ || in.height != height_) {
            allocate_targets(in.width, in.height);
        }

        // Compute exact ramp elevation & road pitch if car is on a ramp touching this floor
        double car_z = fl.base_z;
        double road_pitch = 0.0;
        for (const drift::Ramp& r : tower_->ramps) {
            if (r.lower_floor != fl_idx && r.upper_floor != fl_idx) continue;
            if (r.contains_xy({in.x, in.y})) {
                double rz = 0.0, slope = 0.0;
                r.sample(in.y, rz, slope);
                car_z = rz;
                const double fwd_y = std::sin(in.yaw);
                road_pitch = std::atan(slope * fwd_y);
                break;
            }
        }
        if (std::abs(in.z) > 1e-4f) car_z = static_cast<double>(in.z);

        // Subtle body pitch & roll from real G-force data, matching the main game pose limits
        const float body_pitch = std::clamp(in.ax_g * 9.81f * gfx::kCarPitchGain,
                                            -gfx::kCarMaxVisualPitch, gfx::kCarMaxVisualPitch);
        const float body_roll = std::clamp(-in.ay_g * 9.81f * gfx::kCarRollGain,
                                           -gfx::kCarMaxVisualRoll, gfx::kCarMaxVisualRoll);

        const M4 car_ground =
            gfx::translate(gfx::from_plan(in.x, in.y, static_cast<float>(car_z))) *
            gfx::rotate_y(in.yaw) *
            gfx::rotate_z(static_cast<float>(road_pitch));
        const M4 car_body =
            car_ground * gfx::translate({0.0f, gfx::kCarRollPivotY + gfx::kCarRideHeightOffset, 0.0f}) *
            gfx::rotate_x(body_roll) * gfx::rotate_z(body_pitch) *
            gfx::translate({0.0f, -gfx::kCarRollPivotY, 0.0f});

        // Compute actual 4 wheel contact points & slip intensities from replay data
        std::array<V3, 4> wheel_contacts{};
        std::array<float, 4> skid_alpha{};
        std::array<float, 4> smoke_int{};
        const float abs_beta = std::abs(in.beta_deg);
        const float drift_scale = std::clamp((abs_beta - 8.0f) / 28.0f, 0.0f, 1.0f) *
                                  std::clamp(in.speed_ms / 13.0f, 0.15f, 1.15f);
        for (std::size_t w = 0; w < 4; ++w) {
            const drift::Vec2 off = vp.wheel_offset(w);
            wheel_contacts[w] = car_ground.transform_point(
                {static_cast<float>(off.x), 0.0f, static_cast<float>(-off.y)});
            const float u_excess = std::clamp((in.util[w] - 0.78f) / 0.22f, 0.0f, 1.0f);
            if (w >= 2) {
                const float k = std::max(u_excess * (in.drifting ? 0.95f : 0.45f),
                                         in.drifting ? (0.35f + 0.65f * drift_scale) : (in.handbrake ? 0.70f : 0.0f));
                skid_alpha[w] = std::clamp(k * 0.72f, 0.0f, 0.74f);
                smoke_int[w] = (in.drifting || (in.handbrake && in.speed_ms > 3.0f)) ? std::clamp(k, 0.0f, 1.0f) : 0.0f;
            } else {
                skid_alpha[w] = (in.drifting && u_excess > 0.4f) ? u_excess * 0.28f : 0.0f;
                smoke_int[w] = 0.0f;
            }
        }
        if (in.paint_idx >= 0) {
            const V3 road_n = gfx::normalize(car_ground.transform_dir({0.0f, 1.0f, 0.0f}));
            const V3 car_vel_render{in.cam_vx, 0.0f, -in.cam_vy};
            skids_.update(wheel_contacts, skid_alpha, road_n);
            smoke_.update(in.dt, wheel_contacts, smoke_int, car_vel_render,
                          in.beta_deg * 0.03f, static_cast<float>(fl.base_z), in.smoke_q,
                          in.reduced_motion != 0);
            smoke_.build();
            vision_.build(fl, tower_.get(), vp, in, car_z);
        } else {
            vision_.clear();
        }

        // Straight-down drone camera (fixed North-up orientation, ~27 m horizontal span)
        const float aspect = static_cast<float>(width_) / static_cast<float>(height_);
        constexpr float kFovy = 0.628318f;  // 36 deg vertical FOV (~35 mm drone cinema lens)
        const float half_h = (0.5f * in.span_m) / aspect;
        const float altitude = half_h / std::tan(0.5f * kFovy);
        const float cam_base_y = static_cast<float>(fl.base_z);
        const V3 eye{in.cam_x, cam_base_y + altitude, -in.cam_y};
        const V3 target{in.cam_x, cam_base_y + 0.35f, -in.cam_y};
        const M4 view = gfx::look_at(eye, target, {0.0f, 0.0f, -1.0f});
        const M4 proj = gfx::perspective_reverse_z(kFovy, aspect, gfx::kSceneNearPlane);
        const M4 vp_mat = proj * view;

        // Populate DroneFrameUniforms with the 20 nearest real overhead lights on this floor
        DroneFrameUniforms fu{};
        std::memcpy(fu.view_proj, vp_mat.m, sizeof(fu.view_proj));
        fu.camera_pos[0] = eye.x; fu.camera_pos[1] = eye.y; fu.camera_pos[2] = eye.z; fu.camera_pos[3] = in.time_s;
        fu.fog[0] = 0.014f; fu.fog[1] = 0.017f; fu.fog[2] = 0.022f; fu.fog[3] = 0.004f;

        const V3 hl_l = car_body.transform_point({gfx::kCarNoseX, 0.64f, -0.58f});
        const V3 hl_r = car_body.transform_point({gfx::kCarNoseX, 0.64f,  0.58f});
        const V3 fwd = gfx::normalize(car_ground.transform_dir({1.0f, 0.0f, 0.0f}));
        fu.head_pos_l[0] = hl_l.x; fu.head_pos_l[1] = hl_l.y; fu.head_pos_l[2] = hl_l.z; fu.head_pos_l[3] = 1.0f;
        fu.head_pos_r[0] = hl_r.x; fu.head_pos_r[1] = hl_r.y; fu.head_pos_r[2] = hl_r.z; fu.head_pos_r[3] = in.brake;
        fu.head_dir[0] = fwd.x; fu.head_dir[1] = fwd.y; fu.head_dir[2] = fwd.z;
        fu.head_dir[3] = gfx::kCarNoseX - gfx::kCarTailX;

        // Sort active floor lights nearest to the drone view center
        struct Lc { float d2; V3 p; float power; drift::LightTone tone; };
        std::vector<Lc> cands;
        cands.reserve(fl.lights.size() + 8);
        const V3 focus = gfx::from_plan(in.cam_x, in.cam_y, static_cast<float>(fl.base_z + fl.light_height));
        const float ly = static_cast<float>(fl.base_z + fl.light_height);
        for (std::size_t i = 0; i < fl.lights.size(); ++i) {
            const V3 lp = gfx::from_plan(fl.lights[i].x, fl.lights[i].y, ly);
            const V3 dd = lp - focus;
            const auto tone = drift::light_tone(fl, i);
            float base_i = fl.open_air ? 42.0f : (std::abs(fl.lights[i].y) < 12.0 ? 52.0f : 42.0f);
            if (tone == drift::LightTone::Neon) base_i = 20.0f;
            cands.push_back({gfx::dot(dd, dd), lp, base_i * static_cast<float>(fl.light_power), tone});
        }
        // Inject overhead tube fixtures along any ramp touching this floor so ramps have real light pools!
        for (const drift::Ramp& r : tower_->ramps) {
            if (r.lower_floor != fl_idx && r.upper_floor != fl_idx) continue;
            const double cx = 0.5 * (r.min_x + r.max_x);
            for (const double frac : {0.10, 0.36, 0.64, 0.90}) {
                const double py = r.low_y + (r.high_y - r.low_y) * frac;
                double rz = 0.0, sl = 0.0;
                r.sample(py, rz, sl);
                const V3 lp = gfx::from_plan(cx, py, static_cast<float>(rz) + 3.55f);
                const V3 dd = lp - focus;
                cands.push_back({gfx::dot(dd, dd), lp, 46.0f, drift::LightTone::Cool});
            }
        }
        const std::size_t n_lights = std::min<std::size_t>(cands.size(), 12);
        if (cands.size() > n_lights) {
            std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(n_lights), cands.end(),
                             [](const Lc& a, const Lc& b) { return a.d2 < b.d2; });
        }
        // Sort the 12 nearest lights by distance so smoke/reflections always sample the closest fixtures first!
        std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(n_lights),
                  [](const Lc& a, const Lc& b) { return a.d2 < b.d2; });
        for (std::size_t i = 0; i < n_lights; ++i) {
            fu.lights[i][0] = cands[i].p.x;
            fu.lights[i][1] = cands[i].p.y;
            fu.lights[i][2] = cands[i].p.z;
            fu.lights[i][3] = cands[i].power;
            const Color c = gfx::light_rgb(cands[i].tone);
            fu.light_colors[i][0] = c.r; fu.light_colors[i][1] = c.g; fu.light_colors[i][2] = c.b;
        }
        fu.params[0] = static_cast<float>(n_lights);
        fu.params[1] = in.brake;
        fu.params[2] = 1.0f;
        fu.params[3] = fl.open_air ? 1.38f : 1.52f;  // balanced cinema night exposure
        fu.extra[0] = 0.0f;
        fu.extra[1] = fl.open_air ? 1.0f : 0.0f;
        fu.extra[2] = static_cast<float>(fl.base_z);
        fu.extra[3] = static_cast<float>(fl.ceiling_height);

        // Factory FD3S paint presets (default: Vintage Red)
        constexpr float kPaints[][4] = {
            {0.68f, 0.034f, 0.024f, 0.24f},  // Vintage Red (iconic FD3S, gleams against concrete & smoke!)
            {0.85f, 0.590f, 0.018f, 0.26f},  // Competition Yellow
            {0.028f, 0.175f, 0.58f, 0.34f},  // Innocent Blue
            {0.80f, 0.810f, 0.79f, 0.08f},   // Chaste White
        };
        const bool show_car = in.paint_idx >= 0;
        const auto pi = static_cast<std::size_t>(std::clamp(in.paint_idx, 0, 3));
        std::memcpy(fu.paint_color, kPaints[pi], sizeof(fu.paint_color));
        if (!show_car) {
            fu.head_pos_l[3] = 0.0f;  // turn off car headlamp spill when inspecting an empty floor
        }

        const auto& obs_vec = floors_[static_cast<std::size_t>(fl_idx)].obstacles;
        const float cull_r = std::max(34.0f, in.span_m * 0.95f);
        const float cam_rz = -in.cam_y;
        auto* obs_dst = static_cast<ObstacleBoxGpu*>(obs_buf_->contents());
        std::size_t vis_obs = 0;
        for (const ObstacleBoxGpu& ob : obs_vec) {
            if (std::abs(ob.cx - in.cam_x) <= cull_r + ob.hx &&
                std::abs(ob.cz - cam_rz) <= cull_r + ob.hz) {
                obs_dst[vis_obs++] = ob;
            }
        }
        fu.obs_count[0] = static_cast<float>(vis_obs);

        // Upload dynamic skid, smoke & AI vision vertices
        const auto& skid_v = skids_.vertices();
        const auto& smoke_v = smoke_.vertices();
        const auto& vis_v = vision_.vertices();
        const std::size_t dyn_bytes = std::max<std::size_t>(
            1024, (skid_v.size() + smoke_v.size() + vis_v.size()) * sizeof(Vertex));
        ensure_dyn_buf(dyn_bytes);
        auto* dyn_dst = static_cast<unsigned char*>(dyn_buf_->contents());
        if (!skid_v.empty()) std::memcpy(dyn_dst, skid_v.data(), skid_v.size() * sizeof(Vertex));
        const std::size_t smoke_off = skid_v.size() * sizeof(Vertex);
        if (!smoke_v.empty()) std::memcpy(dyn_dst + smoke_off, smoke_v.data(), smoke_v.size() * sizeof(Vertex));
        const std::size_t vis_off = smoke_off + smoke_v.size() * sizeof(Vertex);
        if (!vis_v.empty()) std::memcpy(dyn_dst + vis_off, vis_v.data(), vis_v.size() * sizeof(Vertex));

        // ---- Encode Pass 1: 4x MSAA Linear HDR Scene + Car Mask ----
        MTL::CommandBuffer* cmd = queue_->commandBuffer();
        MTL::RenderPassDescriptor* rpd = MTL::RenderPassDescriptor::alloc()->init();
        auto* ca = rpd->colorAttachments()->object(0);
        ca->setClearColor(MTL::ClearColor::Make(0.008, 0.010, 0.014, 0.0));
        ca->setLoadAction(MTL::LoadActionClear);
        if (samples_ > 1) {
            ca->setTexture(msaa_hdr_);
            ca->setResolveTexture(hdr_color_);
            ca->setStoreAction(MTL::StoreActionMultisampleResolve);
        } else {
            ca->setTexture(hdr_color_);
            ca->setStoreAction(MTL::StoreActionStore);
        }
        auto* da = rpd->depthAttachment();
        da->setTexture(depth_);
        da->setClearDepth(0.0);
        da->setLoadAction(MTL::LoadActionClear);
        da->setStoreAction(MTL::StoreActionDontCare);

        MTL::RenderCommandEncoder* enc = cmd->renderCommandEncoder(rpd);
        enc->setViewport({0.0, 0.0, static_cast<double>(width_), static_cast<double>(height_), 0.0, 1.0});
        enc->setRenderPipelineState(opaque_pso_);
        enc->setDepthStencilState(depth_write_);
        enc->setVertexBytes(&fu, sizeof(fu), 1);
        enc->setFragmentBytes(&fu, sizeof(fu), 1);
        enc->setFragmentBuffer(obs_buf_, 0, 3);

        auto draw_obj = [&](MTL::Buffer* vb, MTL::Buffer* ib, NS::UInteger cnt, const M4& model,
                            bool is_car) {
            if (!vb || cnt == 0) return;
            DroneObjectUniforms ou{};
            std::memcpy(ou.model, model.m, sizeof(ou.model));
            ou.tint[0] = ou.tint[1] = ou.tint[2] = ou.tint[3] = 1.0f;
            ou.flags[0] = is_car ? 1.0f : 0.0f;
            enc->setVertexBuffer(vb, 0, 0);
            enc->setVertexBytes(&ou, sizeof(ou), 2);
            if (ib) {
                enc->drawIndexedPrimitives(MTL::PrimitiveTypeTriangle, cnt, MTL::IndexTypeUInt32, ib, 0);
            } else {
                enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), cnt);
            }
        };

        // 1. Real garage floor + walls + pillars + ramps (car_mask = 0)
        const auto& fl_gpu = floors_[static_cast<std::size_t>(fl_idx)];
        draw_obj(fl_gpu.vbuf, nullptr, fl_gpu.vcount, M4::identity(), false);

        // 2. Real baked FD3S RX-7 body, exact fender-hinged popped headlights, turning front wheels & calipers (car_mask = 1!)
        if (show_car) {
            draw_obj(body_buf_, body_idx_, body_count_, car_body, true);
            const M4 pod_l = car_body *
                             gfx::translate({gfx::kHeadlightHingeX, gfx::kHeadlightHingeY, -gfx::kHeadlightHingeZ}) *
                             gfx::rotate_z(gfx::kHeadlightOpenRad);
            const M4 pod_r = car_body *
                             gfx::translate({gfx::kHeadlightHingeX, gfx::kHeadlightHingeY, gfx::kHeadlightHingeZ}) *
                             gfx::rotate_z(gfx::kHeadlightOpenRad);
            draw_obj(pod_buf_[0], pod_idx_[0], pod_count_[0], pod_l, true);
            draw_obj(pod_buf_[1], pod_idx_[1], pod_count_[1], pod_r, true);

            // Front wheels visibly steer with steering input + countersteer assist (-steer_stick * max_steer)
            const float max_s = static_cast<float>(vp.max_steer);
            const float beta_rad = in.beta_deg * (3.14159265f / 180.0f);
            const float base_steer = std::clamp(-in.steer_stick * max_s + 0.18f * beta_rad, -max_s, max_s);
            for (std::size_t w = 0; w < 4; ++w) {
                const bool front = w < 2;
                const float sa = front ? base_steer : 0.0f;
                const M4 hub = car_ground * gfx::translate(gfx::visual_wheel_hub(vp, w)) *
                               gfx::rotate_y(sa);
                draw_obj(wheel_buf_[w], nullptr, wheel_count_[w], hub * gfx::rotate_z(-in.wheel_spin), true);
                draw_obj(caliper_buf_[w], nullptr, caliper_count_[w], hub, true);
            }
        }

        // 3. Translucent pass: dark rubber skids -> AI vision overlay -> car contact shadow -> car glass -> swirling smoke
        enc->setRenderPipelineState(blend_pso_);
        enc->setDepthStencilState(depth_read_);
        if (show_car && !skid_v.empty()) {
            DroneObjectUniforms ou{};
            std::memcpy(ou.model, M4::identity().m, sizeof(ou.model));
            ou.tint[0] = ou.tint[1] = ou.tint[2] = ou.tint[3] = 1.0f;
            enc->setVertexBuffer(dyn_buf_, 0, 0);
            enc->setVertexBytes(&ou, sizeof(ou), 2);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                                static_cast<NS::UInteger>(skid_v.size()));
        }
        if (show_car && !vis_v.empty()) {
            DroneObjectUniforms ou{};
            std::memcpy(ou.model, M4::identity().m, sizeof(ou.model));
            ou.tint[0] = ou.tint[1] = ou.tint[2] = ou.tint[3] = 1.0f;
            enc->setVertexBuffer(dyn_buf_, vis_off, 0);
            enc->setVertexBytes(&ou, sizeof(ou), 2);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                                static_cast<NS::UInteger>(vis_v.size()));
        }
        if (show_car) {
            draw_obj(shadow_buf_, nullptr, shadow_count_, car_ground, false);
            draw_obj(glass_buf_, glass_idx_, glass_count_, car_body, true);
        }
        if (show_car && !smoke_v.empty()) {
            DroneObjectUniforms ou{};
            std::memcpy(ou.model, M4::identity().m, sizeof(ou.model));
            ou.tint[0] = ou.tint[1] = ou.tint[2] = ou.tint[3] = 1.0f;
            enc->setVertexBuffer(dyn_buf_, smoke_off, 0);
            enc->setVertexBytes(&ou, sizeof(ou), 2);
            enc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0),
                                static_cast<NS::UInteger>(smoke_v.size()));
        }

        enc->endEncoding();
        rpd->release();

        // ---- Encode Pass 2: Fullscreen Post-Process (Motion Blur + Tone Map + Vignette + Grain) ----
        MTL::RenderPassDescriptor* prpd = MTL::RenderPassDescriptor::alloc()->init();
        auto* pca = prpd->colorAttachments()->object(0);
        pca->setTexture(ldr_out_);
        pca->setLoadAction(MTL::LoadActionDontCare);
        pca->setStoreAction(MTL::StoreActionStore);

        PostUniforms pu{};
        // Convert world camera velocity (m/s) into crisp 1/190 s cinema drone shutter UV blur
        const float shutter_s = 0.0052f;
        const float vw_m = in.span_m;
        const float vh_m = in.span_m / aspect;
        pu.blur_uv[0] = std::clamp((-in.cam_vx * shutter_s) / vw_m, -0.011f, 0.011f);
        pu.blur_uv[1] = std::clamp((in.cam_vy * shutter_s) / vh_m, -0.011f, 0.011f);
        pu.resolution[0] = static_cast<float>(width_);
        pu.resolution[1] = static_cast<float>(height_);
        pu.params[0] = in.time_s;
        pu.params[1] = 0.24f;   // subtle drone optical lens vignette
        pu.params[2] = 0.010f;  // very light camera film grain
        pu.params[3] = static_cast<float>(in.reduced_motion);

        MTL::RenderCommandEncoder* penc = cmd->renderCommandEncoder(prpd);
        penc->setViewport({0.0, 0.0, static_cast<double>(width_), static_cast<double>(height_), 0.0, 1.0});
        penc->setRenderPipelineState(post_pso_);
        penc->setFragmentTexture(hdr_color_, 0);
        penc->setFragmentBytes(&pu, sizeof(pu), 0);
        penc->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger(0), NS::UInteger(3));
        penc->endEncoding();
        prpd->release();

        // Blit LDR RGBA8 texture to unified shared readback buffer
        const std::size_t row_bytes = static_cast<std::size_t>(width_) * 4;
        MTL::BlitCommandEncoder* blit = cmd->blitCommandEncoder();
        blit->copyFromTexture(ldr_out_, 0, 0, MTL::Origin::Make(0, 0, 0),
                              MTL::Size::Make(width_, height_, 1),
                              readback_buf_, 0, row_bytes, row_bytes * height_);
        blit->endEncoding();

        cmd->commit();

        // Overlap POSIX shm_open + ftruncate + mmap with Metal GPU execution (hides kernel syscall cost!)
        int shm_fd = -1;
        void* shm_ptr = MAP_FAILED;
        const std::size_t total_rgba = static_cast<std::size_t>(width_) * height_ * 4;
        if (direct_shm32 && direct_shm32[0] != '\0') {
            shm_fd = shm_open(direct_shm32, O_CREAT | O_RDWR, 0600);
            if (shm_fd >= 0) {
                if (ftruncate(shm_fd, static_cast<off_t>(total_rgba)) == 0) {
                    shm_ptr = mmap(nullptr, total_rgba, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
                    // Pre-touch pages on CPU while GPU is still busy so final memcpy hits hot resident RAM!
                    if (shm_ptr != MAP_FAILED) {
                        auto* p = static_cast<volatile std::uint8_t*>(shm_ptr);
                        for (std::size_t off = 0; off < total_rgba; off += 16384) p[off] = 0;
                    }
                }
            }
        }

        cmd->waitUntilCompleted();
        bool ok = cmd->status() == MTL::CommandBufferStatusCompleted;
        if (direct_shm32 && direct_shm32[0] != '\0') {
            if (ok && shm_ptr != MAP_FAILED) {
                std::memcpy(shm_ptr, readback_buf_->contents(), total_rgba);
            } else {
                ok = false;
            }
            if (shm_ptr != MAP_FAILED) munmap(shm_ptr, total_rgba);
            if (shm_fd >= 0) close(shm_fd);
            if (!ok) shm_unlink(direct_shm32);
        } else if (ok && convert_rgb24) {
            const auto* src_rgba = static_cast<const std::uint8_t*>(readback_buf_->contents());
            const std::size_t n_px = static_cast<std::size_t>(width_) * height_;
            out_rgb24.resize(n_px * 3);
            std::uint8_t* dst = out_rgb24.data();
            for (std::size_t i = 0; i < n_px; ++i) {
                dst[i * 3 + 0] = src_rgba[i * 4 + 0];
                dst[i * 3 + 1] = src_rgba[i * 4 + 1];
                dst[i * 3 + 2] = src_rgba[i * 4 + 2];
            }
        }
        pool->release();
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

    const void* rgba_ptr() const { return readback_buf_ ? readback_buf_->contents() : nullptr; }
    std::size_t rgba_bytes() const { return static_cast<std::size_t>(width_) * height_ * 4; }

private:
    template <class T>
    static void rel(T*& p) { if (p) { p->release(); p = nullptr; } }

    void shutdown() {
        for (auto& f : floors_) rel(f.vbuf);
        rel(body_buf_); rel(body_idx_); rel(glass_buf_); rel(glass_idx_);
        for (auto*& b : pod_buf_) rel(b);
        for (auto*& b : pod_idx_) rel(b);
        for (auto*& b : wheel_buf_) rel(b);
        for (auto*& b : caliper_buf_) rel(b);
        rel(shadow_buf_); rel(obs_buf_); rel(dyn_buf_); rel(readback_buf_);
        rel(msaa_hdr_); rel(hdr_color_); rel(depth_); rel(ldr_out_);
        rel(opaque_pso_); rel(blend_pso_); rel(post_pso_);
        rel(depth_write_); rel(depth_read_);
        rel(queue_); rel(device_);
    }

    MTL::Buffer* upload_static(const std::vector<Vertex>& v, NS::UInteger& cnt) {
        cnt = static_cast<NS::UInteger>(v.size());
        if (v.empty()) return nullptr;
        return device_->newBuffer(v.data(), cnt * sizeof(Vertex), MTL::ResourceStorageModeShared);
    }

    MTL::Buffer* upload_indexed(const gfx::IndexedMesh& m, MTL::Buffer*& ib, NS::UInteger& cnt) {
        cnt = static_cast<NS::UInteger>(m.indices.size());
        ib = nullptr;
        if (m.vertices.empty() || m.indices.empty()) return nullptr;
        MTL::Buffer* vb = device_->newBuffer(m.vertices.data(), m.vertices.size() * sizeof(Vertex),
                                             MTL::ResourceStorageModeShared);
        ib = device_->newBuffer(m.indices.data(), m.indices.size() * sizeof(std::uint32_t),
                                MTL::ResourceStorageModeShared);
        return vb;
    }

    MTL::RenderPipelineState* make_scene_pso(MTL::Library* lib, const char* vs, const char* fs,
                                             bool blend, std::string& error) {
        auto* vf = lib->newFunction(NS::String::string(vs, NS::UTF8StringEncoding));
        auto* ff = lib->newFunction(NS::String::string(fs, NS::UTF8StringEncoding));
        auto* d = MTL::RenderPipelineDescriptor::alloc()->init();
        d->setVertexFunction(vf);
        d->setFragmentFunction(ff);
        d->setRasterSampleCount(samples_);
        auto* ca = d->colorAttachments()->object(0);
        ca->setPixelFormat(MTL::PixelFormatRGBA16Float);
        if (blend) {
            ca->setBlendingEnabled(true);
            ca->setRgbBlendOperation(MTL::BlendOperationAdd);
            ca->setAlphaBlendOperation(MTL::BlendOperationAdd);
            ca->setSourceRGBBlendFactor(MTL::BlendFactorSourceAlpha);
            ca->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceAlpha);
            // Preserve car_mask in destination alpha (do not let smoke erase car mask!)
            ca->setSourceAlphaBlendFactor(MTL::BlendFactorZero);
            ca->setDestinationAlphaBlendFactor(MTL::BlendFactorOne);
        }
        d->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float);
        NS::Error* err = nullptr;
        auto* pso = device_->newRenderPipelineState(d, &err);
        if (!pso) error = err ? err->localizedDescription()->utf8String() : "scene pso failed";
        d->release(); vf->release(); ff->release();
        return pso;
    }

    MTL::RenderPipelineState* make_post_pso(MTL::Library* lib, const char* vs, const char* fs,
                                            std::string& error) {
        auto* vf = lib->newFunction(NS::String::string(vs, NS::UTF8StringEncoding));
        auto* ff = lib->newFunction(NS::String::string(fs, NS::UTF8StringEncoding));
        auto* d = MTL::RenderPipelineDescriptor::alloc()->init();
        d->setVertexFunction(vf);
        d->setFragmentFunction(ff);
        d->colorAttachments()->object(0)->setPixelFormat(MTL::PixelFormatRGBA8Unorm);
        NS::Error* err = nullptr;
        auto* pso = device_->newRenderPipelineState(d, &err);
        if (!pso) error = err ? err->localizedDescription()->utf8String() : "post pso failed";
        d->release(); vf->release(); ff->release();
        return pso;
    }

    void allocate_targets(std::uint32_t w, std::uint32_t h) {
        rel(msaa_hdr_); rel(hdr_color_); rel(depth_); rel(ldr_out_); rel(readback_buf_);
        width_ = w; height_ = h;

        auto* dtd = MTL::TextureDescriptor::alloc()->init();
        dtd->setTextureType(samples_ > 1 ? MTL::TextureType2DMultisample : MTL::TextureType2D);
        dtd->setWidth(w); dtd->setHeight(h); dtd->setSampleCount(samples_);
        dtd->setUsage(MTL::TextureUsageRenderTarget);
        dtd->setStorageMode(MTL::StorageModeMemoryless);
        dtd->setPixelFormat(MTL::PixelFormatDepth32Float);
        depth_ = device_->newTexture(dtd);
        if (samples_ > 1) {
            dtd->setPixelFormat(MTL::PixelFormatRGBA16Float);
            msaa_hdr_ = device_->newTexture(dtd);
        }
        dtd->release();

        auto* htd = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA16Float, w, h, false);
        htd->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        htd->setStorageMode(MTL::StorageModePrivate);
        hdr_color_ = device_->newTexture(htd);

        auto* ltd = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA8Unorm, w, h, false);
        ltd->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
        ltd->setStorageMode(MTL::StorageModePrivate);
        ldr_out_ = device_->newTexture(ltd);

        readback_buf_ = device_->newBuffer(static_cast<NS::UInteger>(w) * h * 4, MTL::ResourceStorageModeShared);
    }

    void ensure_dyn_buf(std::size_t bytes) {
        if (dyn_buf_ && dyn_cap_ >= bytes) return;
        rel(dyn_buf_);
        dyn_cap_ = std::max(bytes + bytes / 2, std::size_t{256 * 1024});
        dyn_buf_ = device_->newBuffer(static_cast<NS::UInteger>(dyn_cap_), MTL::ResourceStorageModeShared);
    }

    MTL::Device* device_{nullptr};
    MTL::CommandQueue* queue_{nullptr};
    NS::UInteger samples_{1};
    MTL::RenderPipelineState* opaque_pso_{nullptr};
    MTL::RenderPipelineState* blend_pso_{nullptr};
    MTL::RenderPipelineState* post_pso_{nullptr};
    MTL::DepthStencilState* depth_write_{nullptr};
    MTL::DepthStencilState* depth_read_{nullptr};

    std::shared_ptr<const drift::ParkingTower> tower_;
    std::array<FloorGpuData, drift::ParkingTower::kFloorCount> floors_{};
    MTL::Buffer* body_buf_{nullptr}; MTL::Buffer* body_idx_{nullptr}; NS::UInteger body_count_{0};
    MTL::Buffer* glass_buf_{nullptr}; MTL::Buffer* glass_idx_{nullptr}; NS::UInteger glass_count_{0};
    std::array<MTL::Buffer*, 2> pod_buf_{}; std::array<MTL::Buffer*, 2> pod_idx_{}; std::array<NS::UInteger, 2> pod_count_{};
    std::array<MTL::Buffer*, 4> wheel_buf_{}; std::array<NS::UInteger, 4> wheel_count_{};
    std::array<MTL::Buffer*, 4> caliper_buf_{}; std::array<NS::UInteger, 4> caliper_count_{};
    MTL::Buffer* shadow_buf_{nullptr}; NS::UInteger shadow_count_{0};
    MTL::Buffer* obs_buf_{nullptr};
    MTL::Buffer* dyn_buf_{nullptr}; std::size_t dyn_cap_{0};
    MTL::Buffer* readback_buf_{nullptr};

    MTL::Texture* msaa_hdr_{nullptr};
    MTL::Texture* hdr_color_{nullptr};
    MTL::Texture* depth_{nullptr};
    MTL::Texture* ldr_out_{nullptr};
    std::uint32_t width_{0}, height_{0};

    DroneSkids skids_;
    DroneSmoke smoke_;
    DroneAiVision vision_;
    int last_floor_{-1};
};

bool write_rgb24_ppm(const std::string& path, std::uint32_t w, std::uint32_t h,
                     const std::vector<std::uint8_t>& rgb) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    std::fprintf(fp, "P6\n%u %u\n255\n", w, h);
    const bool ok = std::fwrite(rgb.data(), 1, rgb.size(), fp) == rgb.size();
    std::fclose(fp);
    return ok;
}

bool write_rgb24_shm_or_file(const std::string& target, const std::vector<std::uint8_t>& rgb) {
    if (target.rfind("file:", 0) == 0) {
        const std::string path = target.substr(5);
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        const bool ok = std::fwrite(rgb.data(), 1, rgb.size(), fp) == rgb.size();
        std::fclose(fp);
        return ok;
    }
    if (target.rfind("ppm:", 0) == 0) {
        return false;
    }
    // POSIX shared memory for Kitty graphics t=s
    const int fd = shm_open(target.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd < 0) return false;
    if (ftruncate(fd, static_cast<off_t>(rgb.size())) != 0) {
        close(fd);
        shm_unlink(target.c_str());
        return false;
    }
    void* ptr = mmap(nullptr, rgb.size(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        shm_unlink(target.c_str());
        return false;
    }
    std::memcpy(ptr, rgb.data(), rgb.size());
    munmap(ptr, rgb.size());
    close(fd);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool serve = false;
    std::string still_path;
    DroneFrameInput single{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto next_f = [&]() -> float { return (i + 1 < argc) ? std::strtof(argv[++i], nullptr) : 0.0f; };
        auto next_i = [&]() -> int { return (i + 1 < argc) ? std::atoi(argv[++i]) : 0; };
        if (a == "--serve") serve = true;
        else if (a == "--still" && i + 1 < argc) still_path = argv[++i];
        else if (a == "--width") single.width = static_cast<std::uint32_t>(std::max(64, next_i()));
        else if (a == "--height") single.height = static_cast<std::uint32_t>(std::max(64, next_i()));
        else if (a == "--fl") single.floor_idx = next_i();
        else if (a == "--x") { single.x = next_f(); single.cam_x = single.x; }
        else if (a == "--y") { single.y = next_f(); single.cam_y = single.y; }
        else if (a == "--yaw") single.yaw = next_f();
        else if (a == "--steer") single.steer_stick = next_f();
        else if (a == "--brake") single.brake = next_f();
        else if (a == "--span") single.span_m = next_f();
        else if (a == "--paint") single.paint_idx = next_i();
        else if (a == "--ai-vision") single.ai_vision = next_i();
    }

    DroneRenderer renderer;
    std::string err;
    if (!renderer.init(err)) {
        std::fprintf(stderr, "drift_drone_render init failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<std::uint8_t> rgb;
    if (!serve) {
        double ms = 0.0;
        if (!renderer.render(single, rgb, ms)) {
            std::fprintf(stderr, "render failed\n");
            return 1;
        }
        if (!still_path.empty() && !write_rgb24_ppm(still_path, single.width, single.height, rgb)) {
            std::fprintf(stderr, "failed writing %s\n", still_path.c_str());
            return 1;
        }
        std::printf("OK %.2f\n", ms);
        return 0;
    }

    // Persistent 60+ fps worker loop reading commands from stdin
    char line[1024];
    while (std::fgets(line, sizeof(line), stdin) != nullptr) {
        if (std::strncmp(line, "QUIT", 4) == 0) break;
        if (std::strncmp(line, "RESET", 5) == 0) {
            renderer.reset_effects();
            std::printf("OK 0.00\n");
            std::fflush(stdout);
            continue;
        }
        if (line[0] == 'F' && line[1] == ' ') {
            DroneFrameInput in{};
            char target[256]{};
            unsigned w = 0, h = 0;
            const int got = std::sscanf(
                line + 2,
                "%d %f %f %f %f %f %f %f %f %f %d %d %f %f %f %f %f %f %f %f %f %f %f %f %f %f %f %u %u %f %d %d %255s %d %u %f %f %f %f %f",
                &in.floor_idx, &in.x, &in.y, &in.z, &in.yaw, &in.pitch, &in.roll,
                &in.steer_stick, &in.wheel_spin, &in.brake, &in.drifting, &in.handbrake,
                &in.speed_ms, &in.beta_deg, &in.ax_g, &in.ay_g,
                &in.util[0], &in.util[1], &in.util[2], &in.util[3],
                &in.cam_x, &in.cam_y, &in.cam_vx, &in.cam_vy,
                &in.time_s, &in.dt, &in.span_m, &w, &h, &in.smoke_q, &in.reduced_motion, &in.paint_idx,
                target, &in.ai_vision, &in.visited_mask,
                &in.ai_cam_ex, &in.ai_cam_ey, &in.ai_cam_lx, &in.ai_cam_ly, &in.ai_cam_fov);
            if (got >= 40) in.has_ai_cam = 1;
            if (got < 33 || w < 32 || h < 32) {
                std::printf("ERR parse %d\n", got);
                std::fflush(stdout);
                continue;
            }
            in.width = w;
            in.height = h;
            double ms = 0.0;
            const bool is_shm32 = (std::strncmp(target, "shm32:", 6) == 0);
            const bool is_null = (std::strcmp(target, "file:/dev/null") == 0);
            if (!renderer.render(in, rgb, ms, !(is_shm32 || is_null), is_shm32 ? (target + 6) : nullptr)) {
                std::printf("ERR gpu\n");
                std::fflush(stdout);
                continue;
            }
            bool wrote = false;
            if (is_null || is_shm32) {
                wrote = true;
            } else if (std::strncmp(target, "ppm:", 4) == 0) {
                wrote = write_rgb24_ppm(target + 4, in.width, in.height, rgb);
            } else {
                wrote = write_rgb24_shm_or_file(target, rgb);
            }
            if (!wrote) {
                std::printf("ERR io\n");
            } else {
                std::printf("OK %.2f\n", ms);
            }
            std::fflush(stdout);
        }
    }
    return 0;
}
