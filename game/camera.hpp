// camera.hpp — the player's camera rig (thin render-space wrapper over drift::PlayerCamera).
// No SDL or Metal, so the test suite can drive it and the AI shares the exact same camera math.
#pragma once

#include "drift/camera.hpp"
#include "mathx.hpp"

namespace gfx {

class CameraRig {
public:
    enum Mode { Chase = 0, Low = 1, Wide = 2, Bonnet = 3, Tv = 4, Orbit = 5, ModeCount = 6 };

    static constexpr double kSightPad = drift::PlayerCamera::kSightPad;
    /// Display-side look-around response (1/s) selected only for `--ai` rendering: slower than
    /// the deterministic 30 Hz AI camera's 8.5/s so its small camera-stick chatter reads as a
    /// calm pan instead of ~11 Hz shake. Human play keeps the canonical 8.5/s default.
    static constexpr float kRenderLookResponse = 2.0f;

    void cycle() { cam_.cycle(); }
    void cycle_driving_mode() { cam_.cycle_driving_mode(); }
    void snap() { cam_.snap(); }
    void reset(Mode m = Chase) { cam_.reset(static_cast<drift::CameraMode>(m)); }
    const char* name() const { return cam_.name(); }
    Mode mode() const { return static_cast<Mode>(cam_.mode()); }
    void set_mode(Mode m) { cam_.set_mode(static_cast<drift::CameraMode>(m)); }
    void set_user_control(float look_x, float zoom_y) { cam_.set_user_control(look_x, zoom_y); }
    float look_yaw() const { return cam_.look_yaw(); }
    float zoom() const { return cam_.zoom(); }
    void add_shake(float s) { cam_.add_shake(s); }

    void update(float dt, const drift::CarState& c, const drift::Garage& g) {
        cam_.update(dt, c, g);
    }

    V3 eye() const { return to_render(cam_.eye()); }
    V3 look() const { return to_render(cam_.look()); }
    float fov() const { return cam_.fov(); }

    drift::CameraView view(float aspect = 16.0f / 9.0f) const { return cam_.view(aspect); }
    const drift::PlayerCamera& physics_camera() const { return cam_; }
    drift::PlayerCamera& physics_camera() { return cam_; }

    static float sight_fraction(const drift::Garage& g, V3 from, V3 to, double pad) {
        return drift::PlayerCamera::sight_fraction(g, {from.x, -from.z}, {to.x, -to.z}, pad);
    }

    static bool view_blocked(const drift::Garage& g, V3 from, V3 to) {
        return drift::PlayerCamera::view_blocked(g, {from.x, -from.z}, {to.x, -to.z});
    }

private:
    static V3 to_render(drift::Vec3f p) noexcept { return {p.x, p.z, -p.y}; }

    drift::PlayerCamera cam_{};
};

}  // namespace gfx
