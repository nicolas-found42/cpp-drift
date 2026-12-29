#pragma once

namespace gfx {

#if defined(__EMSCRIPTEN__)
inline constexpr const char* kGlVersion = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
#else
inline constexpr const char* kGlVersion = "#version 330 core\n";
#endif

inline constexpr const char* kGlFrameBlock = R"GLSL(
struct FrameUniforms {
    mat4 view_proj;
    vec4 camera_pos;
    vec4 fog;
    vec4 head_pos;
    vec4 head_dir;
    vec4 params;
    vec4 extra;
    vec4 paint_color;
    vec4 lights[20];
    vec4 light_colors[20];
};
layout(std140) uniform FrameData {
    FrameUniforms fu;
};
)GLSL";

inline constexpr const char* kGlSceneVertex = R"GLSL(
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;
layout(location = 3) in float a_material;
uniform mat4 model;
out vec3 v_world;
out vec3 v_local;
out vec3 v_normal;
out vec3 v_color;
flat out float v_material;

void main() {
    vec4 world = model * vec4(a_position, 1.0);
    vec4 clip = fu.view_proj * world;
    gl_Position = vec4(clip.xy, clip.z * 2.0 - clip.w, clip.w);
    v_world = world.xyz;
    v_local = a_position;
    v_normal = (model * vec4(a_normal, 0.0)).xyz;
    v_color = a_color;
    v_material = a_material;
}
)GLSL";

inline constexpr const char* kGlDialect = R"GLSL(
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define dfdx dFdx
#define dfdy dFdy
#define rsqrt inversesqrt
#define atan2 atan
#define select mix
#define RX7_LESS_EQUAL(a, b) lessThanEqual(a, b)
#define RX7_CONSTANT const
#define RX7_LOCAL
#define RX7_REF(type, name) inout type name
#define RX7_FRAME(name) FrameUniforms name
float saturate(float v) { return clamp(v, 0.0, 1.0); }
vec3 saturate(vec3 v) { return clamp(v, 0.0, 1.0); }

struct VOut {
    vec4 position;
    vec3 world;
    vec3 local_pos;
    vec3 normal;
    vec3 color;
    float mat;
    float alpha_scale;
};
)GLSL";

inline constexpr const char* kGlSceneFragment = R"GLSL(
in vec3 v_world;
in vec3 v_local;
in vec3 v_normal;
in vec3 v_color;
flat in float v_material;
uniform float viewport_height;
uniform float near_plane;
out vec4 frag_color;

void main() {
    vec4 pixel = vec4(gl_FragCoord.x, viewport_height - gl_FragCoord.y, gl_FragCoord.zw);
    frag_color = shade_scene(VOut(pixel, v_world, v_local, v_normal, v_color, v_material, 1.0), fu);
    // Restore near/w directly to the float depth buffer. Converting the already
    // rounded GL clip-space depth back to [0,1] would lose distant decal precision.
    gl_FragDepth = near_plane * gl_FragCoord.w;
}
)GLSL";

inline constexpr const char* kGlHudVertex = R"GLSL(
layout(location = 0) in vec2 a_position;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in float a_mode;
uniform vec2 viewport;
out vec4 v_color;
out vec2 v_uv;
out float v_mode;
void main() {
    gl_Position = vec4(a_position / viewport * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0);
    // The UI palette uses display colours. Match Metal before linear blending.
    v_color = vec4(pow(a_color.rgb, vec3(2.2)), a_color.a);
    v_uv = a_uv;
    v_mode = a_mode;
}
)GLSL";

inline constexpr const char* kGlHudFragment = R"GLSL(
in vec4 v_color;
in vec2 v_uv;
in float v_mode;
uniform sampler2D hud_atlas;
uniform vec4 material_rect;
out vec4 frag_color;
void main() {
    vec4 col = v_color;
    if (v_mode < 0.5) {
        float d = texture(hud_atlas, v_uv).a;
        // SDF range is 9 atlas texels. Differentiating coverage itself loses
        // thin strokes when both sample points land on the same side.
        vec2 texels = fwidth(v_uv) * vec2(textureSize(hud_atlas, 0));
        float fw = clamp(max(texels.x, texels.y) / 9.0, 0.001, 1.0);
        col.a *= clamp((d - 0.5) / fw + 0.5, 0.0, 1.0);
    } else {
        vec2 uv = material_rect.xy + fract(v_uv) * material_rect.zw;
        col.rgb *= texture(hud_atlas, uv).rgb;
    }
    frag_color = col;
}
)GLSL";

#if defined(__EMSCRIPTEN__)
inline constexpr const char* kWebPresentVertex = R"GLSL(
out vec2 uv;
void main() {
    uv = vec2(gl_VertexID == 1 ? 2.0 : 0.0, gl_VertexID == 2 ? 2.0 : 0.0);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)GLSL";

inline constexpr const char* kWebPresentFragment = R"GLSL(
in vec2 uv;
uniform sampler2D resolved_frame;
out vec4 frag_color;
void main() {
    vec3 linear = texture(resolved_frame, uv).rgb;
    vec3 srgb = mix(12.92 * linear, 1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055,
                    greaterThan(linear, vec3(0.0031308)));
    frag_color = vec4(srgb, 1.0);
}
)GLSL";
#endif

}  // namespace gfx
