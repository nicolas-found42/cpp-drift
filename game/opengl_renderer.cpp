#include "opengl_renderer.hpp"

#if defined(__EMSCRIPTEN__)
#include <GLES3/gl3.h>
#define DRIFT_CLEAR_DEPTH(X) X(ClearDepthf)
#define DRIFT_WEB_FUNCTIONS(X) X(ActiveTexture) X(BindTexture) X(DeleteTextures) X(FramebufferTexture2D) \
    X(GenTextures) X(TexImage2D) X(TexParameteri)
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
#include <vector>

#include "opengl_shaders.hpp"
#include "ppm.hpp"
#include "shaders.hpp"

namespace gfx {
namespace {

// SDL loads these from the current context, including post-1.1 entry points on Windows.
#define DRIFT_GL_FUNCTIONS(X) \
    X(AttachShader) X(BindBuffer) X(BindBufferBase) X(BindFramebuffer) X(BindRenderbuffer) \
    X(BindVertexArray) X(BlendFuncSeparate) X(BlitFramebuffer) X(BufferData) \
    X(CheckFramebufferStatus) X(Clear) X(ClearColor) DRIFT_CLEAR_DEPTH(X) X(CompileShader) \
    X(CreateProgram) X(CreateShader) X(DeleteBuffers) X(DeleteProgram) X(DeleteShader) \
    X(DeleteFramebuffers) X(DeleteRenderbuffers) X(DeleteVertexArrays) X(DepthFunc) X(DepthMask) \
    X(Disable) X(DrawArrays) X(Enable) X(EnableVertexAttribArray) X(FramebufferRenderbuffer) \
    X(GenBuffers) X(GenFramebuffers) X(GenRenderbuffers) X(GenVertexArrays) X(GetError) \
    X(GetIntegerv) X(GetProgramInfoLog) X(GetProgramiv) X(GetShaderInfoLog) X(GetShaderiv) \
    X(GetUniformBlockIndex) X(GetUniformLocation) X(LinkProgram) X(ReadPixels) \
    X(RenderbufferStorage) X(RenderbufferStorageMultisample) X(ShaderSource) X(Uniform1f) \
    X(Uniform2f) X(UniformBlockBinding) X(UniformMatrix4fv) X(UseProgram) X(VertexAttribPointer) X(Viewport) \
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
    GLuint buffer{};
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
    GLuint scene{}, hud{}, scene_vao{}, hud_vao{}, frame_buffer{}, scratch{};
    GLint model{}, viewport_height{}, near_plane{}, hud_viewport{};
    GLuint scene_fbo{}, resolve_fbo{}, color{}, depth{}, resolved_color{};
#if defined(__EMSCRIPTEN__)
    GLuint presentation{};
#endif
    GLsizei width{}, height{}, max_size{}, samples{1};
    std::uint64_t errors{};
    Mesh garage{}, body{}, glass{}, shadow{};
    std::array<Mesh, 2> pods{};
    std::array<Mesh, 4> wheels{}, calipers{};

    ~Context() {
        if (handle == nullptr) return;
        if (loaded && SDL_GL_MakeCurrent(window, handle) == 0) {
            gl.DeleteProgram(scene);
            gl.DeleteProgram(hud);
            const GLuint arrays[]{scene_vao, hud_vao};
            gl.DeleteVertexArrays(2, arrays);
            const GLuint buffers[]{
                frame_buffer, scratch, garage.buffer, body.buffer, glass.buffer, shadow.buffer,
                pods[0].buffer, pods[1].buffer, wheels[0].buffer, wheels[1].buffer, wheels[2].buffer,
                wheels[3].buffer, calipers[0].buffer, calipers[1].buffer, calipers[2].buffer, calipers[3].buffer};
            gl.DeleteBuffers(static_cast<GLsizei>(std::size(buffers)), buffers);
            const GLuint fbos[]{scene_fbo, resolve_fbo};
            const GLuint attachments[]{color, depth};
            gl.DeleteFramebuffers(2, fbos);
            gl.DeleteRenderbuffers(2, attachments);
#if defined(__EMSCRIPTEN__)
            gl.DeleteProgram(presentation);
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
        gl.GenVertexArrays(1, &scene_vao);
        gl.GenVertexArrays(1, &hud_vao);
        gl.GenBuffers(1, &frame_buffer);
        gl.GenBuffers(1, &scratch);
        gl.GenFramebuffers(1, &scene_fbo);
        gl.GenFramebuffers(1, &resolve_fbo);
        gl.GenRenderbuffers(1, &color);
        gl.GenRenderbuffers(1, &depth);
#if defined(__EMSCRIPTEN__)
        // WebGL presents to an RGBA8 canvas. Encode linear lighting to sRGB on output.
        presentation = link(gl, std::string(kGlVersion) + kWebPresentVertex,
                           std::string(kGlVersion) + kWebPresentFragment, error);
        if (presentation == 0) return false;
        gl.GenTextures(1, &resolved_color);
#else
        gl.GenRenderbuffers(1, &resolved_color);
#endif

        garage = upload(build_garage(layout));
        body = upload(build_car_body(car));
        glass = upload(build_car_glass(car));
        shadow = upload(build_shadow_quad(2.50f, 1.30f));
        for (std::size_t i = 0; i < pods.size(); ++i) pods[i] = upload(build_headlight_pod(i == 1));
        for (std::size_t i = 0; i < wheels.size(); ++i) {
            const bool front = i < 2;
            const bool right = i % 2 != 0;
            wheels[i] = upload(build_wheel(static_cast<float>(car.wheel_radius), front ? 0.235f : 0.255f, right));
            calipers[i] = upload(build_brake_caliper(right, front));
        }
        if (check_error()) return true;
        error = "failed to allocate OpenGL geometry or framebuffers";
        return false;
    }

    Mesh upload(const std::vector<Vertex>& vertices) {
        Mesh mesh{};
        gl.GenBuffers(1, &mesh.buffer);
        gl.BindBuffer(GL_ARRAY_BUFFER, mesh.buffer);
        gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
                      vertices.data(), GL_STATIC_DRAW);
        mesh.count = static_cast<GLsizei>(vertices.size());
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
            gl.RenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, width, height);
            gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER, buffer);
        };
#if defined(__EMSCRIPTEN__)
        attach(color, GL_RGBA8, GL_COLOR_ATTACHMENT0);
#else
        attach(color, GL_SRGB8_ALPHA8, GL_COLOR_ATTACHMENT0);
#endif
        attach(depth, GL_DEPTH_COMPONENT32F, GL_DEPTH_ATTACHMENT);
        const bool scene_ok = gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;

        gl.BindFramebuffer(GL_FRAMEBUFFER, resolve_fbo);
#if defined(__EMSCRIPTEN__)
        gl.ActiveTexture(GL_TEXTURE0);
        gl.BindTexture(GL_TEXTURE_2D, resolved_color);
        gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        gl.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, resolved_color, 0);
#else
        gl.BindRenderbuffer(GL_RENDERBUFFER, resolved_color);
        gl.RenderbufferStorage(GL_RENDERBUFFER, GL_SRGB8_ALPHA8, width, height);
        gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, resolved_color);
#endif
        const bool resolve_ok = gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (!check_error() || !scene_ok || !resolve_ok) width = height = 0;
    }

    void attribute(GLuint index, GLint count, GLsizei stride, std::size_t offset) {
        gl.EnableVertexAttribArray(index);
        gl.VertexAttribPointer(index, count, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<const void*>(offset));
    }

    void draw(Mesh mesh, const M4& transform) {
        gl.BindBuffer(GL_ARRAY_BUFFER, mesh.buffer);
        attribute(0, 3, sizeof(Vertex), offsetof(Vertex, px));
        attribute(1, 3, sizeof(Vertex), offsetof(Vertex, nx));
        attribute(2, 3, sizeof(Vertex), offsetof(Vertex, r));
        attribute(3, 1, sizeof(Vertex), offsetof(Vertex, mat));
        gl.UniformMatrix4fv(model, 1, GL_FALSE, transform.m);
        gl.DrawArrays(GL_TRIANGLES, 0, mesh.count);
    }

    void effects(const std::vector<Vertex>* vertices) {
        if (vertices == nullptr || vertices->empty()) return;
        gl.BindBuffer(GL_ARRAY_BUFFER, scratch);
        gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices->size() * sizeof(Vertex)),
                      vertices->data(), GL_STREAM_DRAW);
        draw({scratch, static_cast<GLsizei>(vertices->size())}, M4{});
    }

    bool render(const RenderFrame& frame, bool present, const std::string* path, std::string* error) {
        if (width == 0 || height == 0) {
            if (error != nullptr) *error = "no OpenGL render target at this size";
            return false;
        }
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
        gl.BindVertexArray(scene_vao);
        gl.Uniform1f(near_plane, kSceneNearPlane);
        gl.Uniform1f(viewport_height, static_cast<float>(height));
        gl.BindBuffer(GL_UNIFORM_BUFFER, frame_buffer);
        gl.BufferData(GL_UNIFORM_BUFFER, sizeof(frame.frame), &frame.frame, GL_STREAM_DRAW);
        gl.BindBufferBase(GL_UNIFORM_BUFFER, 0, frame_buffer);

        draw(garage, M4{});
        draw(body, frame.car_body);
        for (std::size_t i = 0; i < pods.size(); ++i) draw(pods[i], frame.headlight_pods[i]);
        for (std::size_t i = 0; i < wheels.size(); ++i) {
            draw(wheels[i], frame.wheels[i]);
            draw(calipers[i], frame.calipers[i]);
        }
        gl.DepthMask(GL_FALSE);
        gl.Enable(GL_BLEND);
        gl.BlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        effects(frame.skids);
        draw(shadow, frame.car_ground);
        draw(glass, frame.car_body);
        effects(frame.smoke);
        if (frame.hud != nullptr && !frame.hud->verts.empty()) {
            const auto& vertices = frame.hud->verts;
            gl.Disable(GL_DEPTH_TEST);
            gl.UseProgram(hud);
            gl.BindVertexArray(hud_vao);
            gl.Uniform2f(hud_viewport, static_cast<float>(width), static_cast<float>(height));
            gl.BindBuffer(GL_ARRAY_BUFFER, scratch);
            gl.BufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(HudVertex)),
                          vertices.data(), GL_STREAM_DRAW);
            attribute(0, 2, sizeof(HudVertex), offsetof(HudVertex, x));
            attribute(1, 4, sizeof(HudVertex), offsetof(HudVertex, r));
            gl.DrawArrays(GL_TRIANGLES, 0, static_cast<GLsizei>(vertices.size()));
        }

#if !defined(__EMSCRIPTEN__)
        gl.Disable(GL_FRAMEBUFFER_SRGB);
#endif
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, scene_fbo);
        gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, resolve_fbo);
        gl.BlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        gl.BindFramebuffer(GL_READ_FRAMEBUFFER, resolve_fbo);
        if (present) {
            gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
#if defined(__EMSCRIPTEN__)
            gl.Disable(GL_DEPTH_TEST);
            gl.Disable(GL_BLEND);
            gl.UseProgram(presentation);
            gl.BindVertexArray(0);
            gl.ActiveTexture(GL_TEXTURE0);
            gl.BindTexture(GL_TEXTURE_2D, resolved_color);
            gl.DrawArrays(GL_TRIANGLES, 0, 3);
#else
            gl.BlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
#endif
            SDL_GL_SwapWindow(window);
        }
        if (!check_error()) {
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
    const Mesh mesh = context_->upload(build_garage(garage));
    if (!context_->check_error()) {
        context_->gl.DeleteBuffers(1, &mesh.buffer);
        return false;
    }
    context_->gl.DeleteBuffers(1, &context_->garage.buffer);
    context_->garage = mesh;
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
