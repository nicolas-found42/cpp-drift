#pragma once

#include "garage.hpp"
#include "math_types.hpp"
#include <deque>
#include <vector>

namespace rx7 {

struct ControlInput {
    float throttle = 0.0f;   // 0..1
    float brake = 0.0f;      // 0..1 (also acts as reverse when nearly stopped)
    float steer = 0.0f;      // -1 (left) .. +1 (right)
    bool handbrake = false;
};

struct SkidSegment {
    Vec2 start;
    Vec2 end;
    float alpha = 0.0f; // 0..1 intensity
};

struct SmokePuff {
    Vec3 pos;
    Vec3 vel;
    float radius = 0.25f;
    float life = 0.0f;
    float maxLife = 1.0f;
};

struct CarState {
    // Kinematics (world XZ plane; +X is yaw=0, +Z is right at yaw=0)
    Vec2 pos{0.0f, 0.0f};
    Vec2 vel{0.0f, 0.0f};
    float yaw = 0.0f;
    float yawRate = 0.0f;
    float steerAngle = 0.0f; // Front wheel steering angle (radians)
    float wheelSpin = 0.0f;  // Cumulative visual wheel rotation (radians)

    // Weight transfer & suspension attitude
    float longAccel = 0.0f;      // Local forward acceleration (m/s^2)
    float latAccel = 0.0f;       // Local lateral acceleration (m/s^2)
    float frontLoadFrac = 0.50f; // 0.26..0.74 (0.50 = 50:50 static RX-7 balance)
    float rightLoadFrac = 0.50f; // 0.22..0.78 (lateral load transfer)
    float pitchRad = 0.0f;       // Positive = nose up (squat), negative = nose dive
    float pitchVel = 0.0f;
    float rollRad = 0.0f;        // Body roll angle
    float rollVel = 0.0f;

    // Drivetrain (13B-REW Sequential Twin-Turbo Rotary)
    float rpm = 1050.0f;
    int gear = 1;                // -1 = R, 1..5 = forward gears
    float boost = 0.0f;          // 0..1 turbo boost pressure
    float bovTimer = 0.0f;       // Blow-off valve flutter trigger timer
    float backfireTimer = 0.0f;  // Exhaust flash on lift-off
    float prevThrottle = 0.0f;

    // Telemetry & drift scoring
    float speedMs = 0.0f;
    float speedKmh = 0.0f;
    float slipAngleDeg = 0.0f;   // Chassis drift angle in degrees
    float rearTireSlip = 0.0f;   // 0..1 normalized tire screech/smoke intensity
    bool isDrifting = false;
    bool brakeLightsOn = false;
    bool reversing = false;

    float currentDriftScore = 0.0f;
    float totalScore = 0.0f;
    float bestDriftScore = 0.0f;
    float comboMultiplier = 1.0f;
    float driftGraceTimer = 0.0f;
    bool pillarProximityActive = false;

    // Collision feedback
    float lastImpactSpeed = 0.0f;
    float impactFlashTimer = 0.0f;
    float cameraShake = 0.0f;
};

class Rx7Simulation {
public:
    static constexpr float kHalfLength = 2.14f; // RX-7 FD3S ~4.28m long
    static constexpr float kHalfWidth  = 0.88f; // RX-7 FD3S ~1.76m wide
    static constexpr float kWheelbase  = 2.426f;
    static constexpr float kTrackWidth = 1.46f;
    static constexpr float kCgHeight   = 0.46f;
    static constexpr float kMassKg     = 1280.0f;
    static constexpr float kGravity    = 9.81f;

    Rx7Simulation();

    void Reset(const TokyoGarage& garage);
    void Step(float dt, const ControlInput& input, const TokyoGarage& garage);

    const CarState& State() const { return state_; }
    const std::deque<SkidSegment>& Skids() const { return skids_; }
    const std::vector<SmokePuff>& Smoke() const { return smoke_; }

    CarState& MutableStateForTests() { return state_; }

private:
    void UpdateWeightTransfer(float dt);
    void UpdateDrivetrain(float dt, float localVx, const ControlInput& input);
    void UpdateDriftScoring(float dt, const TokyoGarage& garage);
    void UpdateEffects(float dt, float localVx);

    CarState state_;
    std::deque<SkidSegment> skids_;
    std::vector<SmokePuff> smoke_;

    Vec2 prevRearLeft_{0.0f, 0.0f};
    Vec2 prevRearRight_{0.0f, 0.0f};
    bool hasPrevSkidPos_ = false;
    float smokeAccum_ = 0.0f;
    unsigned int rngState_ = 0x9E3779B9u;

    float NextRand01();
};

} // namespace rx7

