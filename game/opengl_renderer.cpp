#include "opengl_renderer.hpp"

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#include <emscripten.h>
#define DRIFT_CLEAR_DEPTH(X) X(ClearDepthf)
#define DRIFT_WEB_FUNCTIONS(X) X(FramebufferTexture2D)
#else
#define GL_GLEXT_PROTOTYPES
#include <SDL_opengl.h>
#define DRIFT_CLEAR_DEPTH(X) X(ClearDepth)
#define DRIFT_WEB_FUNCTIONS(X)
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

#include "effects.hpp"
#include "opengl_shaders.hpp"
#include "ppm.hpp"
#include "shaders.hpp"

#if defined(__EMSCRIPTEN__)
// WebGL masks GL_RENDERER to "WebKit WebGL" in Chrome; inspect the unmasked renderer string to
// detect CPU software rasterizers (SwiftShader / llvmpipe) without triggering a GL error.
EM_JS(int, drift_is_software_webgl, (), {
    try {
        const canvas = (typeof Module !== 'undefined' && Module.canvas) || document.getElementById('canvas');
        const gl = canvas ? canvas.getContext('webgl2') : null;
        if (!gl) return 0;
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const name = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
        return /swiftshader|llvmpipe|software|basic render/i.test(name) ? 1 : 0;
    } catch (e) {
        return 0;
    }
});
#endif

namespace gfx {
namespace {

// SDL loads these from the current context, including post-1.1 entry points on Windows.
#define DRIFT_GL_FUNCTIONS(X) \
    X(AttachShader) X(BindBuffer) X(BindBufferBase) X(BindFramebuffer) X(BindRenderbuffer) \
    X(BindVertexArray) X(BlendFuncSeparate) X(BlitFramebuffer) X(BufferData) X(BufferSubData) \
    X(ActiveTexture) X(BindTexture) X(CheckFramebufferStatus) X(Clear) X(ClearColor) DRIFT_CLEAR_DEPTH(X) \
    X(CompileShader) X(CreateProgram) X(CreateShader) X(DeleteBuffers) X(DeleteProgram) X(DeleteShader) \
    X(DeleteFramebuffers) X(DeleteRenderbuffers) X(DeleteTextures) X(DeleteVertexArrays) X(DepthFunc) \
    X(DepthMask) X(Disable) X(DrawArrays) X(DrawElements) X(Enable) X(EnableVertexAttribArray) \
    X(FramebufferRenderbuffer) X(GenBuffers) X(GenFramebuffers) X(GenRenderbuffers) X(GenTextures) \
    X(GenVertexArrays) X(GetError) X(GetIntegerv) X(GetProgramInfoLog) X(GetProgramiv) \
    X(GetShaderInfoLog) X(GetShaderiv) X(GetUniformBlockIndex) X(GetUniformLocation) X(LinkProgram) \
    X(ReadPixels) X(RenderbufferStorage) X(RenderbufferStorageMultisample) X(ShaderSource) \
    X(TexImage2D) X(TexParameteri) X(Uniform1f) X(Uniform1i) X(Uniform2f) X(Uniform4f) \
    X(UniformBlockBinding) X(UniformMatrix4fv) X(UseProgram) X(VertexAttribPointer) X(Viewport) \
    DRIFT_WEB_FUNCTIONS(X)

struct Gl {
#define DECLARE(name) decltype(&::gl##name) name{};
    DRIFT_GL_FUNCTIONS(DECLARE)
#undef DECLARE

    bool load([[maybe_unused]] std::string& error) {
#if defined(__EMSCRIPTEN__)
#define LOAD(name) name = &::gl##name;
#else
#define LOAD(name) \
        name = reinterpret_cast<decltype(name)>(SDL_GL_GetProcAddress("gl" #name)); \
        if (name == nullptr) { error = "missing OpenGL function gl" #name; return false; }
#endif
        DRIFT_GL_FUNCTIONS(LOAD)
#undef LOAD
        return true;
    }
};
#undef DRIFT_GL_FUNCTIONS
#undef DRIFT_CLEAR_DEPTH
#undef DRIFT_WEB_FUNCTIONS

struct Mesh {
    GLuint vao{};
    GLuint buffer{};
    GLuint index_buffer{};
    GLsizei count{};
};

GLuint compile(const Gl& gl, GLenum stage, const std::string& source, std::string& error) {
    const GLuint shader = gl.CreateShader(stage);
    const GLchar* text = source.c_str();
    gl.ShaderSource(shader, 1, &text, nullptr);
    gl.CompileShader(shader);
    GLint ok = 0;
    gl.GetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != 0) return shader;
    std::array<char, 8192> log{};
    gl.GetShaderInfoLog(shader, static_cast<GLsizei>(log.size()), nullptr, log.data());
    error = std::string("OpenGL shader compilation: ") + log.data();
    gl.DeleteShader(shader);
    return 0;
}

GLuint link(const Gl& gl, const std::string& vertex, const std::string& fragment, std::string& error) {
    const GLuint vs = compile(gl, GL_VERTEX_SHADER, vertex, error);
    if (vs == 0) return 0;
    const GLuint fs = compile(gl, GL_FRAGMENT_SHADER, fragment, error);
    GLuint program = 0;
    if (fs != 0) {
        program = gl.CreateProgram();
        gl.AttachShader(program, vs);
        gl.AttachShader(program, fs);
        gl.LinkProgram(program);
        gl.DeleteShader(fs);
        GLint ok = 0;
        gl.GetProgramiv(program, GL_LINK_STATUS, &ok);
        if (ok == 0) {
            std::array<char, 8192> log{};
            gl.GetProgramInfoLog(program, static_cast<GLsizei>(log.size()), nullptr, log.data());
            error = std::string("OpenGL program link: ") + log.data();
            gl.DeleteProgram(program);
            program = 0;
        }
    }
    gl.DeleteShader(vs);
    return program;
}

}  // namespace

struct Renderer::Context {
    SDL_Window* window{};
    SDL_GLContext handle{};
    Gl gl{};
    bool loaded{};
    GLuint scene{}, hud{}, frame_buffer{}, fx_buf{}, fx_vao{}, hud_static_buf{}, hud_static_vao{},
        hud_dyn_buf{}, hud_dyn_vao{}, skid_buf{}, skid_vao{}, hud_atlas_texture{};
    std::size_t fx_cap{}, hud_static_cap{}, hud_dyn_cap{}, skid_cap{};
    std::uint64_t hud_static_rev{}, skid_epoch{}, skid_writes{}, frame_count{};
    GLint model{}, viewport_height{}, near_plane{}, hud_viewport{}, hud_atlas_sampler{},
        hud_material_rect{};
    GLuint scene_fbo{}, resolve_fbo{}, color{}, depth{}, resolved_color{};
#if defined(__EMSCRIPTEN__)
    GLuint presentation{};
    GLuint present_vao{};
    bool software_renderer{};
#endif
    GLsizei width{}, height{}, max_size{}, samples{1};
    std::uint64_t errors{};
    Mesh garage{}, body{}, glass{}, shadow{};
    const drift::ParkingTower* uploaded_tower{};
    TowerDrawLayout garage_layout{};
    std::array<Mesh, 2> pods{};
    std::array<Mesh, 4> wheels{}, calipers{};

    ~Context() {
        if (handle == nullptr) return;
        if (loaded && SDL_GL_MakeCurrent(window, handle) == 0) {
            gl.DeleteProgram(scene);
            gl.DeleteProgram(hud);
            const GLuint arrays[]{
                fx_vao, hud_static_vao, hud_dyn_vao, skid_vao, garage.vao, body.vao, glass.vao, shadow.vao,
                pods[0].vao, pods[1].vao, wheels[0].vao, wheels[1].vao, wheels[2].vao, wheels[3].vao,
                calipers[0].vao, calipers[1].vao, calipers[2].vao, calipers[3].vao};
            gl.DeleteVertexArrays(static_cast<GLsizei>(std::size(arrays)), arrays);
            const GLuint buffers[]{
                frame_buffer, fx_buf, hud_static_buf, hud_dyn_buf, skid_buf, garage.buffer, body.buffer,
                body.index_buffer, glass.buffer, glass.index_buffer, shadow.buffer, pods[0].buffer,
                pods[0].index_buffer, pods[1].buffer, pods[1].index_buffer, wheels[0].buffer,
                wheels[1].buffer, wheels[2].buffer, wheels[3].buffer, calipers[0].buffer,
                calipers[1].buffer, calipers[2].buffer, calipers[3].buffer};
            gl.DeleteBuffers(static_cast<GLsizei>(std::size(buffers)), buffers);
            const GLuint fbos[]{scene_fbo, resolve_fbo};
            const GLuint attachments[]{color, depth};
            gl.DeleteFramebuffers(2, fbos);
            gl.DeleteRenderbuffers(2, attachments);
            if (hud_atlas_texture != 0) gl.DeleteTextures(1, &hud_atlas_texture);
#if defined(__EMSCRIPTEN__)
            gl.DeleteProgram(presentation);
            gl.DeleteVertexArrays(1, &present_vao);
            gl.DeleteTextures(1, &resolved_color);
#else
            gl.DeleteRenderbuffers(1, &resolved_color);
#endif
        }
        SDL_GL_DeleteContext(handle);
    }

    bool check_error() {
        bool ok = true;
        for (GLenum err = gl.GetError(); err != GL_NO_ERROR; err = gl.GetError()) {
            ++errors;
            if (errors <= 3 || errors % 600 == 0) {
                std::fprintf(stderr, "renderer: OpenGL error 0x%x\n", err);
            }
            ok = false;
        }
        return ok;
    }

    bool init(SDL_Window* target, const drift::Garage& layout, const drift::VehicleParams& car,
              std::string& error) {
        window = target;
        handle = SDL_GL_CreateContext(window);
        if (handle == nullptr) {
            error = SDL_GetError();
            return false;
        }
        if (!gl.load(error)) return false;
        loaded = true;
#if !defined(__EMSCRIPTEN__)
        SDL_GL_SetSwapInterval(1);
#endif
        GLint max_samples = 1;
        gl.GetIntegerv(GL_MAX_SAMPLES, &max_samples);
        gl.GetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &max_size);
        samples = max_samples >= 4 ? 4 : 1;
#if defined(__EMSCRIPTEN__)
        software_renderer = drift_is_software_webgl() != 0;
        if (software_renderer) samples = 1;
#endif

        const std::string frame_source = std::string(kGlVersion) + kGlFrameBlock;
        scene = link(gl, frame_source + kGlSceneVertex, frame_source + kGlDialect +
            car_shape_shader_constants(true) + kSceneLighting + kGlSceneFragment, error);
        if (scene == 0) return false;
        hud = link(gl, std::string(kGlVersion) + kGlHudVertex, std::string(kGlVersion) + kGlHudFragment, error);
        if (hud == 0) return false;
        gl.UniformBlockBinding(scene, gl.GetUniformBlockIndex(scene, "FrameData"), 0);
        model = gl.GetUniformLocation(scene, "model");
        near_plane = gl.GetUniformLocation(scene, "near_plane");
        viewport_height = gl.GetUniformLocation(scene, "viewport_height");
        hud_viewport = gl.GetUniformLocation(hud, "viewport");
        hud_atlas_sampler = gl.GetUniformLocation(hud, "hud_atlas");
        hud_material_rect = gl.GetUniformLocation(hud, "material_rect");
        gl.UseProgram(hud);
        gl.Uniform1i(hud_atlas_sampler, 0);
        gl.Uniform4f(hud_material_rect, hud_atlas::kMaterialU0, hud_atlas::kMaterialV0,
                     hud_atlas::kMaterialU1 - hud_atlas::kMaterialU0,
                     hud_atlas::kMaterialV1 - hud_atlas::kMaterialV0);
        {
            std::vector<std::uint8_t> rgba;
            if (!hud_atlas::decode_atlas(rgba) ||
                rgba.size() != static_cast<std::size_t>(hud_atlas::kAtlasWidth) *
                                   static_cast<std::size_t>(hud_atlas::kAtlasHeight) * 4u) {
                error = "failed to decode HUD atlas";
                return false;
            }
            gl.GenTextures(1, &hud_atlas_texture);
            gl.ActiveTexture(GL_TEXTURE0);
            gl.BindTexture(GL_TEXTURE_2D, hud_atlas_texture);
            gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, hud_atlas::kAtlasWidth, hud_atlas::kAtlasHeight, 0,
                          GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
            gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            gl.BindTexture(GL_TEXTURE_2D, 0);
        }
        gl.UseProgram(scene);
        gl.Uniform1f(near_plane, kSceneNearPlane);

        gl.GenBuffers(1, &frame_buffer);
        gl.BindBuffer(GL_UNIFORM_BUFFER, frame_buffer);
        gl.BufferData(GL_UNIFORM_BUFFER, sizeof(FrameUniforms), nullptr, GL_DYNAMIC_DRAW);
        gl.BindBufferBase(GL_UNIFORM_BUFFER, 0, frame_buffer);

        auto init_scene_stream = [this](GLuint& vao, GLuint& buf) {
            gl.GenVertexArrays(1, &vao);
            gl.GenBuffers(1, &buf);
            gl.BindVertexArray(vao);
            gl.BindBuffer(GL_ARRAY_BUFFER, buf);
            bind_scene_attributes();
        };
        auto init_hud_stream = [this](GLuint& vao, GLuint& buf) {
            gl.GenVertexArrays(1, &vao);
            gl.GenBuffers(1, &buf);
            gl.BindVertexArray(vao);
            gl.BindBuffer(GL_ARRAY_BUFFER, buf);
            bind_hud_attributes();
        };
        init_scene_stream(fx_vao, fx_buf);
        init_scene_stream(skid_vao, skid_buf);
        init_hud_stream(hud_static_vao, hud_static_buf);
        init_hud_stream(hud_dyn_vao, hud_dyn_buf);
        gl.BindVertexArray(0);

        gl.GenFramebuffers(1, &scene_fbo);
        gl.GenFramebuffers(1, &resolve_fbo);
        gl.GenRenderbuffers(1, &color);
        gl.GenRenderbuffers(1, &depth);
#if defined(__EMSCRIPTEN__)
        // WebGL presents to an RGBA8 canvas. Encode linear lighting to sRGB on output.
        presentation = link(gl, std::string(kGlVersion) + kWebPresentVertex,
                           std::string(kGlVersion) + kWebPresentFragment, error);
        if (presentation == 0) return false;
        gl.GenVertexArrays(1, &present_vao);
        gl.GenTextures(1, &resolved_color);
#else
        gl.GenRenderbuffers(1, &resolved_color);
#endif

        {
            const TowerMesh tm = build_garage_layout(layout);
            garage = upload(tm.verts);
            garage_layout = tm.layout;
            uploaded_tower = layout.parking_tower();
        }
        body = upload_indexed(build_car_body_indexed(car));
        glass = upload_indexed(build_car_glass_indexed(car));
        shadow = upload(build_shadow_quad(2.50f, 1.30f));
        for (std::size_t i = 0; i < pods.size(); ++i) pods[i] = upload_indexed(build_headlight_pod_indexed(i == 1));
        for (std::size_t i = 0; i < wheels.size(); ++i) {
            const bool front = i < 2;
            const bool right = i % 2 != 0;
            wheels[i] = upload(build_wheel(kVisualWheelRadius, front ? kFrontTireWidth : kRearTireWidth, right));
            calipers[i] = upload(build_brake_caliper(right, front));
        }
        if (check_error()) return true;
        error = "failed to allocate OpenGL geometry or framebuffers";
        return false;
    }

    void bind_scene_attributes() {
        attribute(0, 3, sizeof(Vertex), offsetof(Vertex, px));
        attribute(1, 3, sizeof(Vertex), offsetof(Vertex, nx));
        attribute(2, 3, sizeof(Vertex), offsetof(Vertex, r));
        attribute(3, 1, sizeof(Vertex), offsetof(Vertex, mat));
    }

    void bind_hud_attributes() {
        attribute(0, 2, sizeof(HudVertex), offsetof(HudVertex, x));
        attribute(1, 4, sizeof(HudVertex), offsetof(HudVertex, r));
        attribute(2, 2, sizeof(HudVertex), offsetof(HudVertex, u));
        attribute(3, 1, sizeof(HudVertex), offsetof(HudVertex, mode));
    }

    Mesh upload(const std::vector<Vertex>& vertices) {
        Mesh mesh{};
        gl.GenVertexArrays(1, &mesh.vao);
        gl.GenBuffers(1, &mesh.buffer);
        gl.BindVertexArray(mesh.vao);
        gl.BindBuffer(GL_ARRAY_BUFFER, mesh.buffer);
        gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
                      vertices.data(), GL_STATIC_DRAW);
        bind_scene_attributes();
        gl.BindVertexArray(0);
        mesh.count = static_cast<GLsizei>(vertices.size());
        return mesh;
    }

    Mesh upload_indexed(const IndexedMesh& indexed) {
        Mesh mesh{};
        gl.GenVertexArrays(1, &mesh.vao);
        gl.GenBuffers(1, &mesh.buffer);
        gl.GenBuffers(1, &mesh.index_buffer);
        gl.BindVertexArray(mesh.vao);
        gl.BindBuffer(GL_ARRAY_BUFFER, mesh.buffer);
        gl.BufferData(GL_ARRAY_BUFFER,
                      static_cast<GLsizeiptr>(indexed.vertices.size() * sizeof(Vertex)),
                      indexed.vertices.data(), GL_STATIC_DRAW);
        bind_scene_attributes();
        gl.BindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.index_buffer);
        gl.BufferData(GL_ELEMENT_ARRAY_BUFFER,
                      static_cast<GLsizeiptr>(indexed.indices.size() * sizeof(std::uint32_t)),
                      indexed.indices.data(), GL_STATIC_DRAW);
        gl.BindVertexArray(0);
        mesh.count = static_cast<GLsizei>(indexed.indices.size());
        return mesh;
    }

    void resize(std::uint32_t w, std::uint32_t h) {
        if (w == 0 || h == 0 || w > static_cast<std::uint32_t>(max_size) ||
            h > static_cast<std::uint32_t>(max_size)) {
            width = height = 0;
            return;
        }
        if (width == static_cast<GLsizei>(w) && height == static_cast<GLsizei>(h)) return;
        width = static_cast<GLsizei>(w);
        height = static_cast<GLsizei>(h);

        gl.BindFramebuffer(GL_FRAMEBUFFER, scene_fbo);
        auto attach = [this](GLuint buffer, GLenum format, GLenum attachment) {
            gl.BindRenderbuffer(GL_RENDERBUFFER, buffer);
            if (samples > 1) {
                gl.RenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, width, height);
            } else {
                gl.RenderbufferStorage(GL_RENDERBUFFER, format, width, height);
            }
            gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER, buffer);
        };
#if defined(__EMSCRIPTEN__)
        gl.ActiveTexture(GL_TEXTURE0);
        gl.BindTexture(GL_TEXTURE_2D, resolved_color);
        gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        gl.BindTexture(GL_TEXTURE_2D, 0);
        bool resolve_ok = true;
        if (samples > 1) {
            attach(color, GL_RGBA8, GL_COLOR_ATTACHMENT0);
            attach(depth, GL_DEPTH_COMPONENT32F, GL_DEPTH_ATTACHMENT);
            const bool msaa_ok = gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
            gl.BindFramebuffer(GL_FRAMEBUFFER, resolve_fbo);
            gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resolved_color, 0);
            resolve_ok = msaa_ok && gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        } else {
            // Single-sample WebGL2 path: render directly into resolved_color (no MSAA resolve blit).
            gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resolved_color, 0);
            attach(depth, GL_DEPTH_COMPONENT32F, GL_DEPTH_ATTACHMENT);
            resolve_ok = gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        }
        const bool scene_ok = resolve_ok;
#else
        attach(color, GL_SRGB8_ALPHA8, GL_COLOR_ATTACHMENT0);
        attach(depth, GL_DEPTH_COMPONENT32F, GL_DEPTH_ATTACHMENT);
        const bool scene_ok = gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;

        gl.BindFramebuffer(GL_FRAMEBUFFER, resolve_fbo);
        gl.BindRenderbuffer(GL_RENDERBUFFER, resolved_color);
        gl.RenderbufferStorage(GL_RENDERBUFFER, GL_SRGB8_ALPHA8, width, height);
        gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, resolved_color);
        const bool resolve_ok = gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
#endif
        if (!check_error() || !scene_ok || !resolve_ok) {
            width = height = 0;
            return;
        }
        gl.UseProgram(scene);
        gl.Uniform1f(viewport_height, static_cast<float>(height));
        gl.UseProgram(hud);
        gl.Uniform2f(hud_viewport, static_cast<float>(width), static_cast<float>(height));
    }

    void attribute(GLuint index, GLint count, GLsizei stride, std::size_t offset) {
        gl.EnableVertexAttribArray(index);
        gl.VertexAttribPointer(index, count, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(offset));
    }

    void draw(Mesh mesh, const M4& transform) {
        gl.BindVertexArray(mesh.vao);
        gl.UniformMatrix4fv(model, 1, GL_FALSE, transform.m);
        if (mesh.index_buffer != 0) {
            gl.DrawElements(GL_TRIANGLES, mesh.count, GL_UNSIGNED_INT, nullptr);
        } else {
            gl.DrawArrays(GL_TRIANGLES, 0, mesh.count);
        }
    }

    void sync_retained_skids(const RenderFrame& frame) {
        if (frame.skids == nullptr || frame.skids->empty() || frame.skid_epoch == 0) return;
        const std::size_t verts = frame.skids->size();
        const std::size_t bytes = verts * sizeof(Vertex);
        constexpr std::size_t kMaxSegs = fx::SkidMarks::kMaxSegments;
        constexpr std::size_t kSegBytes = 6 * sizeof(Vertex);
        const std::size_t need_cap = std::max(bytes, kMaxSegs * kSegBytes);
        gl.BindBuffer(GL_ARRAY_BUFFER, skid_buf);
        if (skid_cap < need_cap) {
            gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(need_cap), nullptr, GL_DYNAMIC_DRAW);
            skid_cap = need_cap;
            skid_epoch = 0;
            skid_writes = 0;
        }
        const std::size_t n_segs = verts / 6;
        const bool full_copy = skid_epoch != frame.skid_epoch || frame.skid_writes < skid_writes ||
                               (frame.skid_writes - skid_writes) >= n_segs;
        if (full_copy) {
            gl.BufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes), frame.skids->data());
        } else if (frame.skid_writes > skid_writes) {
            const std::size_t delta = static_cast<std::size_t>(frame.skid_writes - skid_writes);
            const std::size_t start_seg = static_cast<std::size_t>(skid_writes % kMaxSegs);
            const std::size_t first = std::min(delta, kMaxSegs - start_seg);
            const auto* src = reinterpret_cast<const unsigned char*>(frame.skids->data());
            gl.BufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(start_seg * kSegBytes),
                             static_cast<GLsizeiptr>(first * kSegBytes), src + start_seg * kSegBytes);
            if (delta > first) {
                gl.BufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>((delta - first) * kSegBytes), src);
            }
        }
        skid_epoch = frame.skid_epoch;
        skid_writes = frame.skid_writes;
    }

    bool render(const RenderFrame& frame, bool present, const std::string* path, std::string* error) {
        if (width == 0 || height == 0) {
            if (error != nullptr) *error = "no OpenGL render target at this size";
            return false;
        }
        const M4 identity{};
        gl.BindFramebuffer(GL_FRAMEBUFFER, scene_fbo);
        gl.Viewport(0, 0, width, height);
#if !defined(__EMSCRIPTEN__)
        gl.Enable(GL_FRAMEBUFFER_SRGB);
#endif
        gl.Enable(GL_DEPTH_TEST);
        gl.DepthFunc(GL_GREATER);
        gl.DepthMask(GL_TRUE);
        gl.Disable(GL_BLEND);
        gl.ClearColor(frame.clear_rgb[0], frame.clear_rgb[1], frame.clear_rgb[2], 1.0f);
#if defined(__EMSCRIPTEN__)
        gl.ClearDepthf(0.0f);
#else
        gl.ClearDepth(0.0);
#endif
        gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        gl.UseProgram(scene);
        gl.BindBuffer(GL_UNIFORM_BUFFER, frame_buffer);
#if defined(__EMSCRIPTEN__)
        constexpr std::size_t kSoftMaxLights = 6;
        const int light_n = std::clamp(static_cast<int>(frame.frame.params[0] + 0.5f), 0,
                                       static_cast<int>(kMaxLights));
        if (software_renderer && static_cast<std::size_t>(light_n) > kSoftMaxLights) {
            FrameUniforms soft_fu = frame.frame;
            const float fx = 0.5f * (soft_fu.camera_pos[0] + soft_fu.head_pos[0]);
            const float fy = 0.5f * (soft_fu.camera_pos[1] + soft_fu.head_pos[1]);
            const float fz = 0.5f * (soft_fu.camera_pos[2] + soft_fu.head_pos[2]);
            std::array<std::size_t, kMaxLights> order{};
            for (int i = 0; i < light_n; ++i) order[static_cast<std::size_t>(i)] = static_cast<std::size_t>(i);
            auto dist2 = [&](std::size_t i) {
                const float dx = soft_fu.lights[i][0] - fx;
                const float dy = soft_fu.lights[i][1] - fy;
                const float dz = soft_fu.lights[i][2] - fz;
                return dx * dx + dy * dy + dz * dz;
            };
            std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kSoftMaxLights),
                             order.begin() + static_cast<std::ptrdiff_t>(light_n),
                             [&](std::size_t a, std::size_t b) { return dist2(a) < dist2(b); });
            for (std::size_t i = 0; i < kSoftMaxLights; ++i) {
                std::memcpy(soft_fu.lights[i], frame.frame.lights[order[i]], sizeof(soft_fu.lights[i]));
                std::memcpy(soft_fu.light_colors[i], frame.frame.light_colors[order[i]],
                            sizeof(soft_fu.light_colors[i]));
            }
            soft_fu.params[0] = static_cast<float>(kSoftMaxLights);
            gl.BufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(soft_fu), &soft_fu);
        } else {
            gl.BufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(frame.frame), &frame.frame);
        }
#else
        gl.BufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(frame.frame), &frame.frame);
#endif

        {
            std::array<MeshSlice, 16> slices{};
            const std::size_t n_slices = garage_layout.visible_slices(
                frame.frame.camera_pos, static_cast<std::uint32_t>(garage.count), slices);
            if (garage.vao != 0 && n_slices > 0) {
                gl.BindVertexArray(garage.vao);
                gl.UniformMatrix4fv(model, 1, GL_FALSE, identity.m);
                for (std::size_t si = 0; si < n_slices; ++si) {
                    gl.DrawArrays(GL_TRIANGLES, static_cast<GLint>(slices[si].first),
                                  static_cast<GLsizei>(slices[si].count));
                }
            }
        }
        const std::size_t props_n = frame.props ? frame.props->size() : 0;
        const std::size_t skid_n = frame.skids ? frame.skids->size() : 0;
        const bool retained_skids = skid_n > 0 && frame.skid_epoch != 0;
        const std::size_t fallback_skid_n = retained_skids ? 0 : skid_n;
        const std::size_t smoke_n = frame.smoke ? frame.smoke->size() : 0;
        const std::size_t flame_n = frame.flames ? frame.flames->size() : 0;
        const std::size_t fx_total = props_n + fallback_skid_n + smoke_n + flame_n;
        if (fx_total > 0) {
            const std::size_t need = fx_total * sizeof(Vertex);
            gl.BindBuffer(GL_ARRAY_BUFFER, fx_buf);
            if (fx_cap < need) {
                fx_cap = std::max(need + need / 2, std::size_t{65536});
            }
            gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(fx_cap), nullptr, GL_STREAM_DRAW);
            std::size_t byte_off = 0;
            if (props_n > 0) {
                const std::size_t b = props_n * sizeof(Vertex);
                gl.BufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(byte_off),
                                 static_cast<GLsizeiptr>(b), frame.props->data());
                byte_off += b;
            }
            if (fallback_skid_n > 0) {
                const std::size_t b = fallback_skid_n * sizeof(Vertex);
                gl.BufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(byte_off),
                                 static_cast<GLsizeiptr>(b), frame.skids->data());
                byte_off += b;
            }
            if (smoke_n > 0) {
                const std::size_t b = smoke_n * sizeof(Vertex);
                gl.BufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(byte_off),
                                 static_cast<GLsizeiptr>(b), frame.smoke->data());
                byte_off += b;
            }
            if (flame_n > 0) {
                const std::size_t b = flame_n * sizeof(Vertex);
                gl.BufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(byte_off),
                                 static_cast<GLsizeiptr>(b), frame.flames->data());
            }
        }
        if (props_n > 0) {
            gl.BindVertexArray(fx_vao);
            gl.UniformMatrix4fv(model, 1, GL_FALSE, identity.m);
            gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(props_n));
        }
        draw(body, frame.car_body);
        for (std::size_t i = 0; i < pods.size(); ++i) draw(pods[i], frame.headlight_pods[i]);
        for (std::size_t i = 0; i < wheels.size(); ++i) {
            draw(wheels[i], frame.wheels[i]);
            draw(calipers[i], frame.calipers[i]);
        }
        gl.DepthMask(GL_FALSE);
        gl.Enable(GL_BLEND);
        gl.BlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

        if (retained_skids) {
            sync_retained_skids(frame);
            gl.BindVertexArray(skid_vao);
            gl.UniformMatrix4fv(model, 1, GL_FALSE, identity.m);
            gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(skid_n));
        } else if (fallback_skid_n > 0) {
            gl.BindVertexArray(fx_vao);
            gl.UniformMatrix4fv(model, 1, GL_FALSE, identity.m);
            gl.DrawArrays(GL_TRIANGLES, static_cast<GLint>(props_n),
                          static_cast<GLsizei>(fallback_skid_n));
        }
        draw(shadow, frame.car_ground);
        draw(glass, frame.car_body);
        if (smoke_n + flame_n > 0) {
            gl.BindVertexArray(fx_vao);
            gl.UniformMatrix4fv(model, 1, GL_FALSE, identity.m);
            gl.DrawArrays(GL_TRIANGLES, static_cast<GLint>(props_n + fallback_skid_n),
                          static_cast<GLsizei>(smoke_n + flame_n));
        }
        if (frame.hud != nullptr && !frame.hud->verts.empty()) {
            const auto& vertices = frame.hud->verts;
            const std::size_t pre_n = frame.hud->pre_vertex_count();
            const std::size_t static_n = frame.hud->static_vertex_count();
            const std::size_t dyn_n = frame.hud->dynamic_vertex_count();
            gl.Disable(GL_DEPTH_TEST);
            gl.UseProgram(hud);
            gl.ActiveTexture(GL_TEXTURE0);
            gl.BindTexture(GL_TEXTURE_2D, hud_atlas_texture);
            if (pre_n + dyn_n > 0) {
                const std::size_t need = (pre_n + dyn_n) * sizeof(HudVertex);
                gl.BindBuffer(GL_ARRAY_BUFFER, hud_dyn_buf);
                if (hud_dyn_cap < need) {
                    hud_dyn_cap = std::max(need + need / 2, std::size_t{65536});
                }
                gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(hud_dyn_cap), nullptr, GL_STREAM_DRAW);
                if (pre_n > 0) {
                    gl.BufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(pre_n * sizeof(HudVertex)),
                                     vertices.data());
                }
                if (dyn_n > 0) {
                    gl.BufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(pre_n * sizeof(HudVertex)),
                                     static_cast<GLsizeiptr>(dyn_n * sizeof(HudVertex)),
                                     vertices.data() + pre_n + static_n);
                }
            }
            if (pre_n > 0) {
                gl.BindVertexArray(hud_dyn_vao);
                gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(pre_n));
            }
            if (static_n > 0) {
                const std::size_t bytes = static_n * sizeof(HudVertex);
                const std::uint64_t rev = frame.hud->static_revision();
                if (rev != hud_static_rev || hud_static_cap < bytes) {
                    gl.BindBuffer(GL_ARRAY_BUFFER, hud_static_buf);
                    if (hud_static_cap < bytes) {
                        gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes),
                                      vertices.data() + pre_n, GL_STATIC_DRAW);
                        hud_static_cap = bytes;
                    } else {
                        gl.BufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes),
                                         vertices.data() + pre_n);
                    }
                    hud_static_rev = rev;
                }
                gl.BindVertexArray(hud_static_vao);
                gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(static_n));
            }
            if (dyn_n > 0) {
                gl.BindVertexArray(hud_dyn_vao);
                gl.DrawArrays(GL_TRIANGLES, static_cast<GLint>(pre_n), static_cast<GLsizei>(dyn_n));
            }
        }

#if !defined(__EMSCRIPTEN__)
        gl.Disable(GL_FRAMEBUFFER_SRGB);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, scene_fbo);
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, resolve_fbo);
        gl.BlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, resolve_fbo);
        if (present) {
            gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            gl.BlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            SDL_GL_SwapWindow(window);
        }
#else
        if (samples > 1) {
            gl.BindFramebuffer(GL_READ_FRAMEBUFFER, scene_fbo);
            gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, resolve_fbo);
            gl.BlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        if (present) {
            gl.BindFramebuffer(GL_FRAMEBUFFER, 0);
            gl.Disable(GL_DEPTH_TEST);
            gl.Disable(GL_BLEND);
            gl.UseProgram(presentation);
            gl.BindVertexArray(present_vao);
            gl.ActiveTexture(GL_TEXTURE0);
            gl.BindTexture(GL_TEXTURE_2D, resolved_color);
            gl.DrawArrays(GL_TRIANGLES, 0, 3);
            gl.BindTexture(GL_TEXTURE_2D, 0);
            SDL_GL_SwapWindow(window);
        }
        if (path != nullptr) {
            gl.BindFramebuffer(GL_READ_FRAMEBUFFER, samples > 1 ? resolve_fbo : scene_fbo);
        }
#endif
        const bool should_check = path != nullptr || frame_count == 0 || (frame_count % 60 == 0);
        ++frame_count;
        if (should_check && !check_error()) {
            if (error != nullptr) *error = "OpenGL failed to draw or resolve the frame";
            return false;
        }
        if (path == nullptr) return true;

        const auto w = static_cast<std::uint32_t>(width);
        const auto h = static_cast<std::uint32_t>(height);
        const auto stride = static_cast<std::size_t>(w) * 4;
        std::vector<std::uint8_t> pixels(stride * h);
#if defined(__EMSCRIPTEN__)
        gl.ReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        for (std::size_t i = 0; i < pixels.size(); i += 4) std::swap(pixels[i], pixels[i + 2]);
#else
        gl.ReadPixels(0, 0, width, height, GL_BGRA, GL_UNSIGNED_BYTE, pixels.data());
#endif
        if (!check_error()) {
            *error = "OpenGL failed to read the rendered pixels";
            return false;
        }
        return write_bgra_ppm(*path, w, h, pixels.data(), stride, true, *error);
    }
};

Renderer::Renderer() = default;
Renderer::~Renderer() { shutdown(); }

void Renderer::prepare_window() {
#if defined(__EMSCRIPTEN__)
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
#else
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
#if defined(__APPLE__)
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
#else
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
#endif
#endif
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
}

bool Renderer::init(SDL_Window* window, const drift::Garage& garage, const drift::VehicleParams& car,
                    std::string& error, bool /*window_readback*/) {
    context_ = std::make_unique<Context>();
    return context_->init(window, garage, car, error);
}

bool Renderer::init_offscreen(const drift::Garage& garage, const drift::VehicleParams& car,
                              std::string& error) {
    SDL_SetMainReady();
    if (SDL_InitSubSystem(SDL_INIT_VIDEO) != 0) {
        error = SDL_GetError();
        return false;
    }
    owns_video_ = true;
    prepare_window();
    offscreen_window_ = SDL_CreateWindow("RX-7 reference capture", SDL_WINDOWPOS_UNDEFINED,
                                         SDL_WINDOWPOS_UNDEFINED, 1, 1, window_flags | SDL_WINDOW_HIDDEN);
    if (offscreen_window_ == nullptr) {
        error = SDL_GetError();
        return false;
    }
    return init(offscreen_window_, garage, car, error);
}

void Renderer::shutdown() {
    context_.reset();
    if (offscreen_window_ != nullptr) SDL_DestroyWindow(offscreen_window_);
    if (owns_video_) SDL_QuitSubSystem(SDL_INIT_VIDEO);
    offscreen_window_ = nullptr;
    owns_video_ = false;
}

bool Renderer::set_garage(const drift::Garage& garage) {
    const drift::ParkingTower* tw = garage.parking_tower();
    if (tw != nullptr && tw == context_->uploaded_tower && context_->garage.buffer != 0) {
        return true;
    }
    const TowerMesh tm = build_garage_layout(garage);
    const Mesh mesh = context_->upload(tm.verts);
    if (!context_->check_error()) {
        context_->gl.DeleteVertexArrays(1, &mesh.vao);
        context_->gl.DeleteBuffers(1, &mesh.buffer);
        return false;
    }
    context_->gl.DeleteVertexArrays(1, &context_->garage.vao);
    context_->gl.DeleteBuffers(1, &context_->garage.buffer);
    context_->garage = mesh;
    context_->garage_layout = tm.layout;
    context_->uploaded_tower = tw;
    return true;
}

void Renderer::set_drawable_size(std::uint32_t width, std::uint32_t height) { context_->resize(width, height); }
std::uint32_t Renderer::sample_count() const { return static_cast<std::uint32_t>(context_ ? context_->samples : 1); }
std::uint64_t Renderer::gpu_errors() const { return context_ ? context_->errors : 0; }

bool Renderer::render(const RenderFrame& frame) {
    return context_->render(frame, true, nullptr, nullptr);
}

bool Renderer::render_window_to_ppm(const RenderFrame& frame, const std::string& path, std::string& error) {
    return context_->render(frame, true, &path, &error);
}

bool Renderer::render_to_ppm(const RenderFrame& frame, std::uint32_t width, std::uint32_t height,
                             const std::string& path, std::string& error) {
    set_drawable_size(width, height);
    return context_->render(frame, false, &path, &error);
}

}  // namespace gfx
