#pragma once

#include "car_physics.hpp"
#include "garage.hpp"
#include "hud_layout.hpp"

#include "raylib.h"

namespace rx7 {

enum class CameraMode {
    Chase = 0,
    LowDrift = 1,
    Hood = 2
};

class GameRenderer {
public:
    GameRenderer();

    void ResetCamera(const CarState& car);
    void CycleCameraMode();
    CameraMode CurrentCameraMode() const { return camMode_; }

    void UpdateCamera(float dt, const CarState& car, const TokyoGarage& garage);
    void DrawWorld(const Rx7Simulation& sim, const TokyoGarage& garage);
    void DrawHud(const Rx7Simulation& sim, const HudLayout& layout, bool isMuted);

private:
    void DrawGarageEnvironment(const TokyoGarage& garage);
    void DrawRx7Model(const CarState& car);
    void DrawSkidsAndSmoke(const Rx7Simulation& sim);

    Camera3D camera_{};
    CameraMode camMode_ = CameraMode::Chase;
    float smoothCamYaw_ = 0.0f;
    Vector3 smoothCamPos_{0.0f, 2.5f, 0.0f};
    Vector3 smoothCamTarget_{0.0f, 0.8f, 0.0f};
};

} // namespace rx7

