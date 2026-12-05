#include "renderer.hpp"

#include "rlgl.h"
#include <cmath>
#include <cstdio>

namespace rx7 {

namespace {

Color WithAlpha(Color c, unsigned char a) {
    return Color{c.r, c.g, c.b, a};
}

void DrawWheelAssembly(float x, float y, float z, float steerDeg, float spinDeg, bool isFront) {
    rlPushMatrix();
    rlTranslatef(x, y, z);
    if (isFront) {
        rlRotatef(steerDeg, 0.0f, 1.0f, 0.0f);
    }
    rlRotatef(spinDeg, 0.0f, 0.0f, 1.0f);

    rlPushMatrix();
    rlRotatef(90.0f, 1.0f, 0.0f, 0.0f);
    DrawCylinder(Vector3{0.0f, -0.14f, 0.0f}, 0.315f, 0.315f, 0.28f, 16, Color{24, 25, 29, 255});
    DrawCylinder(Vector3{0.0f, -0.148f, 0.0f}, 0.21f, 0.21f, 0.296f, 12, Color{192, 152, 82, 255});
    rlPopMatrix();

    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.36f, 0.055f, 0.305f, Color{42, 44, 52, 255});
    rlPopMatrix();
}

} // namespace

GameRenderer::GameRenderer() {
    camera_.up = Vector3{0.0f, 1.0f, 0.0f};
    camera_.fovy = 56.0f;
    camera_.projection = CAMERA_PERSPECTIVE;
}

void GameRenderer::CycleCameraMode() {
    int next = (static_cast<int>(camMode_) + 1) % 3;
    camMode_ = static_cast<CameraMode>(next);
}

void GameRenderer::ResetCamera(const CarState& car) {
    smoothCamYaw_ = car.yaw;
    const float c = std::cos(car.yaw);
    const float s = std::sin(car.yaw);
    smoothCamPos_ = Vector3{car.pos.x - c * 7.2f, 2.35f, car.pos.y - s * 7.2f};
    smoothCamTarget_ = Vector3{car.pos.x + c * 2.5f, 0.85f, car.pos.y + s * 2.5f};
    camera_.position = smoothCamPos_;
    camera_.target = smoothCamTarget_;
}

void GameRenderer::UpdateCamera(float dt, const CarState& car, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);

    float targetYaw = car.yaw;
    if (car.speedMs > 4.5f && !car.reversing) {
        const float velYaw = std::atan2(car.vel.y, car.vel.x);
        const float diff = WrapAngle(velYaw - car.yaw);
        targetYaw = WrapAngle(car.yaw + diff * 0.45f);
    }

    const float yawDiff = WrapAngle(targetYaw - smoothCamYaw_);
    smoothCamYaw_ = WrapAngle(smoothCamYaw_ + yawDiff * Clamp(dt * 6.5f, 0.0f, 1.0f));

    const float c = std::cos(smoothCamYaw_);
    const float s = std::sin(smoothCamYaw_);
    const float carC = std::cos(car.yaw);
    const float carS = std::sin(car.yaw);

    Vector3 desiredPos{};
    Vector3 desiredTarget{};

    if (camMode_ == CameraMode::Chase) {
        const float dist = 6.9f + Clamp(car.speedKmh / 140.0f, 0.0f, 1.1f);
        desiredPos = Vector3{car.pos.x - c * dist, 2.25f, car.pos.y - s * dist};
        desiredTarget = Vector3{car.pos.x + c * 3.2f, 0.88f, car.pos.y + s * 3.2f};
        camera_.fovy = Lerp(camera_.fovy, 55.0f + Clamp(car.speedKmh * 0.08f, 0.0f, 11.0f), Clamp(dt * 6.0f, 0.0f, 1.0f));
    } else if (camMode_ == CameraMode::LowDrift) {
        const float dist = 5.4f;
        desiredPos = Vector3{car.pos.x - c * dist, 1.38f, car.pos.y - s * dist};
        desiredTarget = Vector3{car.pos.x + c * 4.0f, 0.72f, car.pos.y + s * 4.0f};
        camera_.fovy = Lerp(camera_.fovy, 62.0f, Clamp(dt * 6.0f, 0.0f, 1.0f));
    } else {
        desiredPos = Vector3{car.pos.x + carC * 0.55f, 1.18f, car.pos.y + carS * 0.55f};
        desiredTarget = Vector3{car.pos.x + carC * 12.0f, 0.92f, car.pos.y + carS * 12.0f};
        camera_.fovy = Lerp(camera_.fovy, 64.0f, Clamp(dt * 8.0f, 0.0f, 1.0f));
    }

    const float margin = 0.85f;
    desiredPos.x = Clamp(desiredPos.x, -garage.HalfWidth() + margin, garage.HalfWidth() - margin);
    desiredPos.z = Clamp(desiredPos.z, -garage.HalfLength() + margin, garage.HalfLength() - margin);
    desiredPos.y = Clamp(desiredPos.y, 0.55f, GarageLayers::kCeilingY - 0.65f);

    const float posSmooth = (camMode_ == CameraMode::Hood) ? 28.0f : 10.5f;
    const float t = Clamp(dt * posSmooth, 0.0f, 1.0f);
    smoothCamPos_.x = Lerp(smoothCamPos_.x, desiredPos.x, t);
    smoothCamPos_.y = Lerp(smoothCamPos_.y, desiredPos.y, t);
    smoothCamPos_.z = Lerp(smoothCamPos_.z, desiredPos.z, t);

    smoothCamTarget_.x = Lerp(smoothCamTarget_.x, desiredTarget.x, t);
    smoothCamTarget_.y = Lerp(smoothCamTarget_.y, desiredTarget.y, t);
    smoothCamTarget_.z = Lerp(smoothCamTarget_.z, desiredTarget.z, t);

    float shakeX = 0.0f;
    float shakeY = 0.0f;
    if (car.cameraShake > 0.005f) {
        const float timeNow = static_cast<float>(GetTime());
        shakeX = std::sin(timeNow * 68.0f) * car.cameraShake;
        shakeY = std::cos(timeNow * 83.0f) * car.cameraShake * 0.7f;
    }

    camera_.position = Vector3{smoothCamPos_.x + shakeX, smoothCamPos_.y + shakeY, smoothCamPos_.z};
    camera_.target = smoothCamTarget_;
}

void GameRenderer::DrawWorld(const Rx7Simulation& sim, const TokyoGarage& garage) {
    // Tighten near/far depth clip planes before 3D mode to eliminate distant z-fighting
    rlSetClipPlanes(GarageLayers::kClipNear, GarageLayers::kClipFar);

    ClearBackground(Color{11, 14, 24, 255}); // Midnight Tokyo skyline backdrop

    BeginMode3D(camera_);
    DrawGarageEnvironment(garage);
    DrawSkidsAndSmoke(sim);
    DrawRx7Model(sim.State());
    EndMode3D();
}

void GameRenderer::DrawGarageEnvironment(const TokyoGarage& garage) {
    const float w = garage.HalfWidth() * 2.0f;
    const float l = garage.HalfLength() * 2.0f;

    // 1. Concrete deck floor (strictly at kFloorY = 0.000)
    DrawPlane(Vector3{0.0f, GarageLayers::kFloorY, 0.0f}, Vector2{w, l}, Color{45, 48, 54, 255});

    const Color jointCol{37, 40, 46, 255};
    for (float x = -garage.HalfWidth() + 4.0f; x < garage.HalfWidth(); x += 8.0f) {
        DrawLine3D(Vector3{x, 0.006f, -garage.HalfLength()}, Vector3{x, 0.006f, garage.HalfLength()}, jointCol);
    }
    for (float z = -garage.HalfLength() + 4.0f; z < garage.HalfLength(); z += 8.0f) {
        DrawLine3D(Vector3{-garage.HalfWidth(), 0.006f, z}, Vector3{garage.HalfWidth(), 0.006f, z}, jointCol);
    }

    // 2. Painted Japanese parking markings & drift lanes (strictly at kMarkingY = 0.014)
    for (const ParkingMarking& m : garage.Markings()) {
        const Color col = m.isAccentYellow ? Color{226, 178, 44, 255} : Color{186, 192, 202, 255};
        DrawCube(Vector3{m.center.x, GarageLayers::kMarkingY, m.center.y}, m.size.x, 0.006f, m.size.y, col);
    }

    // 3. Perimeter concrete parapets with non-coplanar red/white safety stripes
    const float hw = garage.HalfWidth();
    const float hl = garage.HalfLength();
    const float wh = GarageLayers::kWallHeight;
    const float wallThick = 0.65f;
    const Color wallCol{64, 68, 76, 255};
    const Color wallTopCol{84, 88, 96, 255};

    DrawCube(Vector3{0.0f, wh * 0.5f, -hl - wallThick * 0.5f}, w + wallThick * 2.0f, wh, wallThick, wallCol);
    DrawCube(Vector3{0.0f, wh * 0.5f,  hl + wallThick * 0.5f}, w + wallThick * 2.0f, wh, wallThick, wallCol);
    DrawCube(Vector3{-hw - wallThick * 0.5f, wh * 0.5f, 0.0f}, wallThick, wh, l, wallCol);
    DrawCube(Vector3{ hw + wallThick * 0.5f, wh * 0.5f, 0.0f}, wallThick, wh, l, wallCol);

    DrawCube(Vector3{0.0f, wh + 0.05f, -hl - wallThick * 0.5f}, w + wallThick * 2.0f, 0.10f, wallThick + 0.08f, wallTopCol);
    DrawCube(Vector3{0.0f, wh + 0.05f,  hl + wallThick * 0.5f}, w + wallThick * 2.0f, 0.10f, wallThick + 0.08f, wallTopCol);
    DrawCube(Vector3{-hw - wallThick * 0.5f, wh + 0.05f, 0.0f}, wallThick + 0.08f, 0.10f, l, wallTopCol);
    DrawCube(Vector3{ hw + wallThick * 0.5f, wh + 0.05f, 0.0f}, wallThick + 0.08f, 0.10f, l, wallTopCol);

    const float so = GarageLayers::kStripeOutset;
    for (float x = -hw + 2.0f; x < hw - 1.5f; x += 4.0f) {
        const Color stripe = (static_cast<int>(std::floor((x + 100.0f) / 4.0f)) % 2 == 0)
            ? Color{208, 48, 56, 255} : Color{225, 228, 232, 255};
        DrawCube(Vector3{x, 0.55f, -hl + so}, 3.6f, 0.22f, 0.02f, stripe);
        DrawCube(Vector3{x, 0.55f,  hl - so}, 3.6f, 0.22f, 0.02f, stripe);
    }
    for (float z = -hl + 2.0f; z < hl - 1.5f; z += 4.0f) {
        const Color stripe = (static_cast<int>(std::floor((z + 100.0f) / 4.0f)) % 2 == 0)
            ? Color{208, 48, 56, 255} : Color{225, 228, 232, 255};
        DrawCube(Vector3{-hw + so, 0.55f, z}, 0.02f, 0.22f, 3.6f, stripe);
        DrawCube(Vector3{ hw - so, 0.55f, z}, 0.02f, 0.22f, 3.6f, stripe);
    }

    // Distant Tokyo skyline neon towers visible above the open parking deck parapet
    const struct Tower { float x, z, w, h; Color c; } towers[] = {
        {-65.0f, -58.0f, 10.0f, 38.0f, Color{24, 30, 52, 255}},
        {-32.0f, -64.0f, 14.0f, 52.0f, Color{28, 26, 48, 255}},
        {  8.0f, -62.0f, 12.0f, 44.0f, Color{20, 34, 54, 255}},
        { 46.0f, -60.0f, 15.0f, 58.0f, Color{30, 24, 46, 255}},
        { 72.0f,  -8.0f, 12.0f, 48.0f, Color{22, 30, 50, 255}},
        { 74.0f,  26.0f, 11.0f, 36.0f, Color{26, 26, 44, 255}},
        {-74.0f,  10.0f, 13.0f, 46.0f, Color{24, 28, 48, 255}},
    };
    for (const auto& t : towers) {
        DrawCube(Vector3{t.x, t.h * 0.5f - 8.0f, t.z}, t.w, t.h, t.w, t.c);
        DrawCube(Vector3{t.x, t.h - 8.5f, t.z}, t.w + 0.3f, 0.65f, t.w + 0.3f, Color{235, 58, 96, 255});
    }

    // 4. Concrete structural pillars & median islands (with non-coplanar hazard collars)
    for (const BoxObstacle& obs : garage.Obstacles()) {
        const float sx = obs.halfSize.x * 2.0f;
        const float sz = obs.halfSize.y * 2.0f;

        if (obs.isPillar) {
            DrawCube(Vector3{obs.center.x, GarageLayers::kCurbHeight * 0.5f, obs.center.y},
                     sx + 0.32f, GarageLayers::kCurbHeight, sz + 0.32f, Color{92, 96, 104, 255});
            DrawCube(Vector3{obs.center.x, obs.height * 0.5f, obs.center.y},
                     sx, obs.height, sz, Color{78, 82, 90, 255});

            const float bx = sx + GarageLayers::kStripeOutset * 2.0f;
            const float bz = sz + GarageLayers::kStripeOutset * 2.0f;
            DrawCube(Vector3{obs.center.x, 0.95f, obs.center.y}, bx, 0.55f, bz, Color{234, 184, 34, 255});
            DrawCube(Vector3{obs.center.x, 1.32f, obs.center.y}, bx + 0.01f, 0.16f, bz + 0.01f, Color{30, 32, 36, 255});
            DrawCube(Vector3{obs.center.x, 0.58f, obs.center.y}, bx + 0.01f, 0.16f, bz + 0.01f, Color{30, 32, 36, 255});

            DrawCube(Vector3{obs.center.x, obs.height - 0.28f, obs.center.y},
                     sx + 0.45f, 0.48f, sz + 0.45f, Color{62, 66, 74, 255});
        } else {
            DrawCube(Vector3{obs.center.x, obs.height * 0.5f, obs.center.y},
                     sx, obs.height, sz, Color{88, 92, 98, 255});
            DrawCube(Vector3{obs.center.x, obs.height + 0.02f, obs.center.y},
                     sx - 0.12f, 0.04f, sz - 0.12f, Color{226, 176, 36, 255});
        }
    }

    // 5. Overhead concrete ceiling slab, ribs, and fluorescent strip fixtures
    DrawCube(Vector3{0.0f, GarageLayers::kCeilingY + 0.22f, 0.0f}, w + 1.0f, 0.36f, l + 1.0f, Color{36, 39, 46, 255});

    for (float x = -32.0f; x <= 32.0f; x += 16.0f) {
        DrawCube(Vector3{x, GarageLayers::kCeilingY - 0.16f, 0.0f}, 0.65f, 0.34f, l, Color{52, 56, 64, 255});
    }

    for (const CeilingLight& light : garage.Lights()) {
        const Color tubeCol = light.warmTint ? Color{255, 244, 224, 255} : Color{216, 242, 255, 255};
        DrawCube(Vector3{light.pos.x, GarageLayers::kCeilingY - 0.06f, light.pos.y},
                 light.length + 0.2f, 0.08f, 0.36f, Color{48, 52, 60, 255});
        DrawCube(Vector3{light.pos.x, GarageLayers::kCeilingY - 0.13f, light.pos.y},
                 light.length, 0.05f, 0.22f, tubeCol);
    }
}

void GameRenderer::DrawSkidsAndSmoke(const Rx7Simulation& sim) {
    for (const SkidSegment& seg : sim.Skids()) {
        const unsigned char a = static_cast<unsigned char>(Clamp(seg.alpha * 195.0f, 20.0f, 200.0f));
        const Color col{14, 15, 18, a};
        const Vec2 dir = seg.end - seg.start;
        const float len = Length(dir);
        if (len < 0.02f) continue;

        const Vec2 mid = (seg.start + seg.end) * 0.5f;
        const float angleDeg = -std::atan2(dir.y, dir.x) * kRadToDeg;

        rlPushMatrix();
        rlTranslatef(mid.x, GarageLayers::kSkidY, mid.y);
        rlRotatef(angleDeg, 0.0f, 1.0f, 0.0f);
        DrawCube(Vector3{0.0f, 0.0f, 0.0f}, len + 0.06f, 0.004f, 0.24f, col);
        rlPopMatrix();
    }

    for (const SmokePuff& p : sim.Smoke()) {
        const float frac = Clamp(p.life / p.maxLife, 0.0f, 1.0f);
        const unsigned char a = static_cast<unsigned char>(frac * 115.0f);
        DrawSphere(Vector3{p.pos.x, p.pos.y, p.pos.z}, p.radius, Color{215, 222, 232, a});
    }
}

void GameRenderer::DrawRx7Model(const CarState& car) {
    rlPushMatrix();
    rlTranslatef(car.pos.x, 0.001f, car.pos.y);
    rlRotatef(-car.yaw * kRadToDeg, 0.0f, 1.0f, 0.0f);

    // Subtle dark underbody shadow cleanly above skidmarks
    DrawCube(Vector3{0.0f, 0.032f, 0.0f}, 4.18f, 0.004f, 1.72f, Color{8, 9, 12, 165});

    // Wheels stay grounded while chassis pitches & rolls above them
    const float halfWb = Rx7Simulation::kWheelbase * 0.50f;
    const float halfTr = Rx7Simulation::kTrackWidth * 0.50f;
    const float steerDeg = -car.steerAngle * kRadToDeg;
    const float spinDeg = -car.wheelSpin * kRadToDeg;

    DrawWheelAssembly( halfWb, 0.315f, -halfTr, steerDeg, spinDeg, true);
    DrawWheelAssembly( halfWb, 0.315f,  halfTr, steerDeg, spinDeg, true);
    DrawWheelAssembly(-halfWb, 0.315f, -halfTr, 0.0f,     spinDeg, false);
    DrawWheelAssembly(-halfWb, 0.315f,  halfTr, 0.0f,     spinDeg, false);

    // Suspended Mazda RX-7 (FD3S) Body — tilts with live weight transfer pitch & roll
    rlPushMatrix();
    rlTranslatef(0.0f, 0.42f, 0.0f);
    rlRotatef(car.pitchRad * kRadToDeg, 0.0f, 0.0f, 1.0f);
    rlRotatef(car.rollRad * kRadToDeg,  1.0f, 0.0f, 0.0f);

    const bool hitFlash = car.impactFlashTimer > 0.05f;
    const Color bodyMain   = hitFlash ? Color{245, 92, 68, 255}  : Color{244, 198, 28, 255};
    const Color bodyShade  = hitFlash ? Color{198, 62, 46, 255}  : Color{206, 160, 18, 255};
    const Color carbonDark = Color{24, 26, 32, 255};
    const Color glassTint  = Color{26, 36, 48, 235};

    DrawCube(Vector3{0.0f, 0.16f, 0.0f}, 4.18f, 0.42f, 1.72f, bodyMain);
    DrawCube(Vector3{ 2.02f, -0.05f, 0.0f}, 0.32f, 0.07f, 1.74f, carbonDark);
    DrawCube(Vector3{ 0.00f, -0.05f, 0.0f}, 2.45f, 0.06f, 1.76f, carbonDark);
    DrawCube(Vector3{-1.98f, -0.02f, 0.0f}, 0.28f, 0.14f, 1.56f, carbonDark);

    // Sculpted low FD wedge hood + twin vents
    rlPushMatrix();
    rlTranslatef(1.08f, 0.38f, 0.0f);
    rlRotatef(-6.5f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 1.78f, 0.20f, 1.56f, bodyMain);
    DrawCube(Vector3{0.10f, 0.108f, -0.34f}, 0.46f, 0.02f, 0.24f, carbonDark);
    DrawCube(Vector3{0.10f, 0.108f,  0.34f}, 0.46f, 0.02f, 0.24f, carbonDark);
    rlPopMatrix();

    // Signature FD3S Pop-Up Headlights
    for (float side : {-0.54f, 0.54f}) {
        DrawCube(Vector3{1.62f, 0.44f, side}, 0.30f, 0.18f, 0.34f, bodyShade);
        DrawCube(Vector3{1.78f, 0.44f, side}, 0.04f, 0.12f, 0.26f, Color{245, 250, 255, 255});
    }
    DrawCube(Vector3{2.10f, 0.15f, -0.58f}, 0.03f, 0.08f, 0.30f, Color{255, 198, 72, 255});
    DrawCube(Vector3{2.10f, 0.15f,  0.58f}, 0.03f, 0.08f, 0.30f, Color{255, 198, 72, 255});
    DrawCube(Vector3{2.10f, 0.08f, 0.0f}, 0.04f, 0.18f, 0.78f, Color{20, 22, 26, 255});

    // Double-bubble curved cabin greenhouse
    DrawCube(Vector3{-0.22f, 0.62f, 0.0f}, 1.65f, 0.44f, 1.32f, glassTint);
    DrawCube(Vector3{-0.26f, 0.85f, 0.0f}, 1.18f, 0.07f, 1.24f, bodyMain);
    rlPushMatrix();
    rlTranslatef(0.56f, 0.61f, 0.0f);
    rlRotatef(-34.0f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.72f, 0.06f, 1.28f, glassTint);
    rlPopMatrix();
    rlPushMatrix();
    rlTranslatef(-1.12f, 0.60f, 0.0f);
    rlRotatef(26.0f, 0.0f, 0.0f, 1.0f);
    DrawCube(Vector3{0.0f, 0.0f, 0.0f}, 0.96f, 0.06f, 1.28f, glassTint);
    rlPopMatrix();

    // Signature FD3S rear wing
    DrawCube(Vector3{-1.82f, 0.60f, -0.66f}, 0.24f, 0.34f, 0.08f, bodyShade);
    DrawCube(Vector3{-1.82f, 0.60f,  0.66f}, 0.24f, 0.34f, 0.08f, bodyShade);
    DrawCube(Vector3{-1.88f, 0.76f,  0.00f}, 0.30f, 0.07f, 1.66f, bodyMain);

    // Smoked FD3S rear taillight bar & brake lights
    DrawCube(Vector3{-2.10f, 0.25f, 0.0f}, 0.04f, 0.16f, 1.54f, Color{34, 16, 20, 255});
    const Color tailGlow = car.brakeLightsOn ? Color{255, 36, 36, 255} : Color{175, 24, 30, 255};
    DrawCube(Vector3{-2.125f, 0.25f, -0.52f}, 0.02f, 0.11f, 0.38f, tailGlow);
    DrawCube(Vector3{-2.125f, 0.25f,  0.52f}, 0.02f, 0.11f, 0.38f, tailGlow);

    // Titanium exhaust + lift-off rotary backfire flame
    DrawCube(Vector3{-2.14f, -0.02f, 0.44f}, 0.22f, 0.11f, 0.12f, Color{155, 164, 178, 255});
    if (car.backfireTimer > 0.02f) {
        const float flameLen = 0.38f + car.backfireTimer * 1.4f;
        DrawCube(Vector3{-2.28f - flameLen * 0.5f, -0.02f, 0.44f}, flameLen, 0.14f, 0.14f, Color{255, 138, 36, 230});
        DrawCube(Vector3{-2.24f - flameLen * 0.25f, -0.02f, 0.44f}, flameLen * 0.5f, 0.09f, 0.09f, Color{110, 196, 255, 245});
    }

    rlPopMatrix();
    rlPopMatrix();
}

void GameRenderer::DrawHud(const Rx7Simulation& sim, const HudLayout& layout, bool isMuted) {
    const CarState& car = sim.State();
    const Color panelBg{12, 16, 24, 208};
    const Color panelBorder{74, 88, 114, 210};
    const Color accentYellow{244, 198, 28, 255};
    const Color accentCyan{78, 214, 242, 255};
    const Color accentRed{242, 68, 76, 255};

    auto drawPanel = [&](const RectF& r, Color border) {
        if (r.w <= 1.0f || r.h <= 1.0f) return;
        DrawRectangleRounded(Rectangle{r.x, r.y, r.w, r.h}, 0.14f, 6, panelBg);
        DrawRectangleRoundedLinesEx(Rectangle{r.x, r.y, r.w, r.h}, 0.14f, 6, 1.5f, border);
    };

    // 1. Score Panel (Top-Left)
    drawPanel(layout.scorePanel, car.isDrifting ? accentYellow : panelBorder);
    {
        const float x = layout.scorePanel.x + 10.0f * layout.scale;
        const float y = layout.scorePanel.y + 8.0f * layout.scale;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "SCORE  %.0f", car.totalScore);
        DrawText(buf, static_cast<int>(x), static_cast<int>(y), layout.fontBody, RAYWHITE);

        std::snprintf(buf, sizeof(buf), "BEST   %.0f", car.bestDriftScore);
        DrawText(buf, static_cast<int>(x), static_cast<int>(y + layout.fontBody + 4), layout.fontSmall, Color{176, 186, 204, 255});

        const char* camLabel = (camMode_ == CameraMode::Chase) ? "CAM: CHASE"
                             : (camMode_ == CameraMode::LowDrift) ? "CAM: DRIFT" : "CAM: HOOD";
        DrawText(camLabel, static_cast<int>(x), static_cast<int>(y + layout.fontBody + layout.fontSmall + 10), layout.fontSmall, accentCyan);
    }

    // 2. Clickable Mute Pill (Top-Right)
    const Color muteBorder = isMuted ? accentRed : accentCyan;
    drawPanel(layout.muteButton, muteBorder);
    {
        const char* txt = isMuted ? "[M] MUTED" : "[M] AUDIO ON";
        const int tw = MeasureText(txt, layout.fontSmall);
        const int tx = static_cast<int>(layout.muteButton.x + (layout.muteButton.w - tw) * 0.5f);
        const int ty = static_cast<int>(layout.muteButton.y + (layout.muteButton.h - layout.fontSmall) * 0.5f);
        DrawText(txt, tx, ty, layout.fontSmall, isMuted ? accentRed : RAYWHITE);
    }

    // 3. Active Drift Combo Banner (Center-Top)
    if ((car.isDrifting || car.currentDriftScore > 1.0f) && layout.driftBanner.w > 1.0f) {
        drawPanel(layout.driftBanner, car.pillarProximityActive ? accentCyan : accentYellow);
        char buf[80];
        if (car.pillarProximityActive) {
            std::snprintf(buf, sizeof(buf), "+%.0f  x%.1f  PILLAR CLIP!", car.currentDriftScore, car.comboMultiplier);
        } else {
            std::snprintf(buf, sizeof(buf), "DRIFT +%.0f  x%.1f  (%.0f deg)",
                          car.currentDriftScore, car.comboMultiplier, std::fabs(car.slipAngleDeg));
        }
        const int tw = MeasureText(buf, layout.fontSmall);
        const int tx = static_cast<int>(layout.driftBanner.x + (layout.driftBanner.w - tw) * 0.5f);
        const int ty = static_cast<int>(layout.driftBanner.y + (layout.driftBanner.h - layout.fontSmall) * 0.5f);
        DrawText(buf, tx, ty, layout.fontSmall, car.pillarProximityActive ? accentCyan : accentYellow);
    }

    // 4. Telemetry Panel (Bottom-Right): Speed, Gear, 13B-REW Tach, Weight G-Ball
    drawPanel(layout.telemetryPanel, panelBorder);
    {
        const float px = layout.telemetryPanel.x + 12.0f * layout.scale;
        const float py = layout.telemetryPanel.y + 10.0f * layout.scale;

        char speedBuf[32];
        std::snprintf(speedBuf, sizeof(speedBuf), "%3.0f km/h", car.speedKmh);
        DrawText(speedBuf, static_cast<int>(px), static_cast<int>(py), layout.fontTitle, RAYWHITE);

        char gearBuf[24];
        if (car.gear < 0) std::snprintf(gearBuf, sizeof(gearBuf), "GEAR R");
        else              std::snprintf(gearBuf, sizeof(gearBuf), "GEAR %d", car.gear);
        DrawText(gearBuf, static_cast<int>(px), static_cast<int>(py + layout.fontTitle + 4), layout.fontSmall, accentYellow);

        const float barW = layout.showWeightBall
            ? (layout.telemetryPanel.w - 94.0f * layout.scale)
            : (layout.telemetryPanel.w - 24.0f * layout.scale);
        const float barH = std::max(8.0f, 12.0f * layout.scale);
        const float barY = layout.telemetryPanel.Bottom() - barH - 12.0f * layout.scale;
        const float rpmFrac = Clamp(car.rpm / 8600.0f, 0.0f, 1.0f);

        DrawRectangle(static_cast<int>(px), static_cast<int>(barY), static_cast<int>(barW), static_cast<int>(barH), Color{34, 38, 48, 255});
        const Color rpmCol = (car.rpm > 7400.0f) ? accentRed : (car.rpm > 5600.0f ? accentYellow : accentCyan);
        DrawRectangle(static_cast<int>(px), static_cast<int>(barY), static_cast<int>(barW * rpmFrac), static_cast<int>(barH), rpmCol);

        char rpmTxt[32];
        std::snprintf(rpmTxt, sizeof(rpmTxt), "13B-REW  %.0f RPM", car.rpm);
        DrawText(rpmTxt, static_cast<int>(px), static_cast<int>(barY - layout.fontSmall - 3), layout.fontSmall, Color{190, 200, 215, 255});

        if (layout.showWeightBall) {
            const float radius = Clamp(26.0f * layout.scale, 18.0f, 34.0f);
            const float cx = layout.telemetryPanel.Right() - radius - 14.0f * layout.scale;
            const float cy = layout.telemetryPanel.y + layout.telemetryPanel.h * 0.50f;

            DrawCircleLines(static_cast<int>(cx), static_cast<int>(cy), radius, Color{95, 108, 132, 220});
            DrawLine(static_cast<int>(cx - radius), static_cast<int>(cy), static_cast<int>(cx + radius), static_cast<int>(cy), Color{64, 72, 92, 180});
            DrawLine(static_cast<int>(cx), static_cast<int>(cy - radius), static_cast<int>(cx), static_cast<int>(cy + radius), Color{64, 72, 92, 180});

            const float gx = Clamp((car.rightLoadFrac - 0.50f) / 0.28f, -1.0f, 1.0f);
            const float gy = Clamp(-(car.frontLoadFrac - 0.50f) / 0.24f, -1.0f, 1.0f);
            DrawCircle(static_cast<int>(cx + gx * (radius - 4.0f)),
                       static_cast<int>(cy + gy * (radius - 4.0f)),
                       std::max(3.5f, 4.5f * layout.scale),
                       accentYellow);
            DrawText("WT", static_cast<int>(cx - 8), static_cast<int>(cy - radius - layout.fontSmall - 1), layout.fontSmall, Color{150, 162, 182, 255});
        }
    }

    // 5. Responsive Controls Legend
    if (layout.showControlsPanel && layout.controlsPanel.w > 1.0f) {
        drawPanel(layout.controlsPanel, WithAlpha(panelBorder, 175));
        const float x = layout.controlsPanel.x + 10.0f * layout.scale;
        const float y = layout.controlsPanel.y + 8.0f * layout.scale;

        if (layout.narrowMode) {
            DrawText("WASD/Arr: Drive | Space: Drift | R: Reset | C: Cam | M: Mute",
                     static_cast<int>(x),
                     static_cast<int>(layout.controlsPanel.y + (layout.controlsPanel.h - layout.fontSmall) * 0.5f),
                     layout.fontSmall,
                     Color{208, 216, 228, 255});
        } else {
            DrawText("W/S or Up/Down : Throttle / Brake", static_cast<int>(x), static_cast<int>(y), layout.fontSmall, RAYWHITE);
            DrawText("A/D or Left/Right : Steer  |  Space : Handbrake", static_cast<int>(x), static_cast<int>(y + layout.fontSmall + 4), layout.fontSmall, RAYWHITE);
            DrawText("R : Restart  |  C : Camera  |  M : Mute Audio", static_cast<int>(x), static_cast<int>(y + (layout.fontSmall + 4) * 2), layout.fontSmall, accentCyan);
        }
    }
}

} // namespace rx7

