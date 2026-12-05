#include "car_physics.hpp"

#include <algorithm>
#include <cmath>

namespace rx7 {

namespace {

// Smooth Pacejka-inspired lateral friction curve:
// Peaks around 11-14 deg slip and drops gradually so drifts remain wide and controllable.
float TireLateralForce(float slipAngleRad, float normalLoadN, float peakMu, float slideMu) {
    const float absSlip = std::fabs(slipAngleRad);
    const float stiffness = 7.4f;
    const float shape = 1.42f;
    const float raw = std::sin(shape * std::atan(stiffness * absSlip));
    const float slideBlend = Clamp((absSlip - 0.24f) / 0.55f, 0.0f, 1.0f);
    const float effectiveMu = Lerp(peakMu, slideMu, slideBlend);
    const float sign = (slipAngleRad >= 0.0f) ? 1.0f : -1.0f;
    return -sign * effectiveMu * normalLoadN * raw;
}

} // namespace

Rx7Simulation::Rx7Simulation() {
    smoke_.reserve(200);
}

float Rx7Simulation::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0xFFFFu) / 65535.0f;
}

void Rx7Simulation::Reset(const TokyoGarage& garage) {
    state_ = CarState{};
    state_.pos = garage.SpawnPosition();
    state_.yaw = garage.SpawnYaw();
    state_.frontLoadFrac = 0.50f;
    state_.rightLoadFrac = 0.50f;
    state_.rpm = 1050.0f;
    state_.gear = 1;

    skids_.clear();
    smoke_.clear();
    hasPrevSkidPos_ = false;
    smokeAccum_ = 0.0f;
}

void Rx7Simulation::Step(float dt, const ControlInput& input, const TokyoGarage& garage) {
    dt = Clamp(dt, 0.0005f, 0.05f);
    state_.lastImpactSpeed = 0.0f;

    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const float localVx = Dot(state_.vel, fwd);
    const float localVy = Dot(state_.vel, right);
    const float speed = Length(state_.vel);
    const float prevLocalVx = localVx;
    const float prevLocalVy = localVy;

    // 1. Speed-sensitive steering + subtle pneumatic-trail self-aligning caster when drifting
    const float maxSteer = 0.84f; // ~48 deg drift-spec FD knuckle lock for crisp countersteer
    const float speedFactor = 1.0f / (1.0f + speed * 0.020f);
    float desiredSteer = Clamp(input.steer, -1.0f, 1.0f) * maxSteer * Lerp(0.68f, 1.0f, speedFactor);

    if (speed > 4.0f && std::fabs(localVy) > 1.0f && std::fabs(input.steer) < 0.05f) {
        const float velSlip = std::atan2(localVy, std::max(std::fabs(localVx), 2.0f));
        desiredSteer = Clamp(velSlip * 0.55f, -0.48f, 0.48f);
    }

    const float steerRate = (std::fabs(desiredSteer) > std::fabs(state_.steerAngle)) ? 5.8f : 7.6f;
    state_.steerAngle = MoveToward(state_.steerAngle, desiredSteer, steerRate * dt);

    // 2. Normal loads from dynamic weight transfer (50:50 static RX-7 distribution)
    const float totalWeightN = kMassKg * kGravity;
    const float frontLoadN = totalWeightN * state_.frontLoadFrac;
    const float rearLoadN  = totalWeightN * (1.0f - state_.frontLoadFrac);

    // 3. Longitudinal propulsion / braking / reverse
    const float aDist = kWheelbase * 0.50f;
    const float bDist = kWheelbase * 0.50f;

    float driveForce = 0.0f;
    state_.brakeLightsOn = (input.brake > 0.08f) || input.handbrake;
    state_.reversing = false;

    if (input.throttle > 0.02f) {
        const float powerCurve = Lerp(1.10f, 0.72f, Clamp(speed / 44.0f, 0.0f, 1.0f));
        driveForce += input.throttle * 9400.0f * powerCurve;
    }

    if (input.brake > 0.02f) {
        if (localVx > 0.9f) {
            driveForce -= input.brake * 13800.0f;
        } else {
            state_.reversing = true;
            driveForce -= input.brake * 4400.0f;
        }
    }

    if (input.handbrake) {
        const float hbSign = (localVx >= 0.0f) ? 1.0f : -1.0f;
        if (std::fabs(localVx) > 0.25f) {
            driveForce -= hbSign * 3800.0f;
        }
    }

    const float aeroDrag = -0.38f * localVx * std::fabs(localVx);
    const float rollingDrag = -165.0f * (std::fabs(localVx) > 0.05f ? (localVx > 0.0f ? 1.0f : -1.0f) : localVx * 20.0f);
    float totalLongForce = driveForce + aeroDrag + rollingDrag;

    // 4. Axle slip angles & Pacejka lateral tire forces
    if (speed > 0.35f || std::fabs(state_.yawRate) > 0.05f) {
        const float vxSafe = std::max(std::fabs(localVx), 1.4f);
        const float dirSign = (localVx >= -0.1f) ? 1.0f : -1.0f;

        const float alphaFront = std::atan2(localVy + state_.yawRate * aDist, vxSafe) - state_.steerAngle * dirSign;
        const float alphaRear  = std::atan2(localVy - state_.yawRate * bDist, vxSafe);

        // Front bites eagerly under trail-braking weight transfer;
        // Rear loses lateral capacity via traction-circle wheelspin under throttle or handbrake.
        const float frontPeakMu  = 1.32f;
        const float frontSlideMu = 1.12f;

        const float slipSoFar = std::fabs(std::atan2(localVy, vxSafe));
        const float wheelspinFactor = input.throttle * Clamp(speed / 6.5f, 0.0f, 1.0f);
        const float powerSlideLoss = wheelspinFactor * (0.36f + 0.24f * Clamp(slipSoFar / 0.35f, 0.0f, 1.0f));
        float rearPeakMu  = Clamp(1.06f - powerSlideLoss, 0.38f, 1.06f);
        float rearSlideMu = Clamp(0.76f - powerSlideLoss * 0.65f, 0.30f, 0.76f);

        if (input.handbrake) {
            rearPeakMu  = 0.16f;
            rearSlideMu = 0.14f;
        }

        const float frontLatForce = TireLateralForce(alphaFront, frontLoadN, frontPeakMu, frontSlideMu);
        const float rearLatForce  = TireLateralForce(alphaRear,  rearLoadN,  rearPeakMu,  rearSlideMu);

        const float frontLatX = -frontLatForce * std::sin(state_.steerAngle);
        const float frontLatY =  frontLatForce * std::cos(state_.steerAngle);
        totalLongForce += frontLatX;

        const float lateralTotal = frontLatY + rearLatForce;

        const float bodySlip = std::atan2(localVy, vxSafe);
        const float excessSlip = std::max(0.0f, std::fabs(bodySlip) - 0.62f); // > ~35.5 deg
        const float antiSpinTorque = (bodySlip >= 0.0f ? 1.0f : -1.0f) * excessSlip * 10500.0f;
        const float driftDamping = -480.0f * state_.yawRate * (1.0f + 0.85f * std::fabs(bodySlip));
        const float yawTorque = aDist * frontLatY - bDist * rearLatForce + driftDamping + antiSpinTorque;

        // Integrate world velocity directly in inertial frame
        const float axLocal = totalLongForce / kMassKg;
        const float ayLocal = lateralTotal / kMassKg;
        const Vec2 worldAccel = fwd * axLocal + right * ayLocal;
        state_.vel += worldAccel * dt;

        const float inertiaZ = 1520.0f; // kg*m^2 (compact mid-front rotary mass centralization)
        state_.yawRate += (yawTorque / inertiaZ) * dt;
        state_.yawRate = Clamp(state_.yawRate, -2.6f, 2.6f);

        const float slipMag = std::fabs(alphaRear) * Clamp(speed / 5.0f, 0.0f, 1.2f);
        const float hbSlip = input.handbrake && speed > 2.0f ? 0.85f : 0.0f;
        const float wheelSpinSlip = (input.throttle > 0.7f && std::fabs(alphaRear) > 0.16f) ? 0.35f : 0.0f;
        state_.rearTireSlip = Clamp((slipMag - 0.12f) * 1.45f + hbSlip + wheelSpinSlip, 0.0f, 1.0f);
    } else {
        const float newLocalVx = localVx + (totalLongForce / kMassKg) * dt;
        const float dampedVx = (std::fabs(input.throttle) < 0.02f && std::fabs(input.brake) < 0.02f && std::fabs(newLocalVx) < 0.25f)
            ? 0.0f : newLocalVx;
        state_.vel = fwd * dampedVx + right * (localVy * std::exp(-12.0f * dt));
        state_.yawRate *= std::exp(-14.0f * dt);
        state_.rearTireSlip = 0.0f;
    }

    // 5. Integrate pose
    state_.yaw = WrapAngle(state_.yaw + state_.yawRate * dt);
    state_.pos += state_.vel * dt;

    // 6. Measure local accelerations for weight transfer before collision impulses
    const float nc = std::cos(state_.yaw);
    const float ns = std::sin(state_.yaw);
    const Vec2 newFwd{nc, ns};
    const Vec2 newRight{-ns, nc};
    const float postVx = Dot(state_.vel, newFwd);
    const float postVy = Dot(state_.vel, newRight);

    const float rawAx = Clamp((postVx - prevLocalVx) / dt - state_.yawRate * postVy, -18.0f, 18.0f);
    const float rawAy = Clamp((postVy - prevLocalVy) / dt + state_.yawRate * postVx, -18.0f, 18.0f);
    state_.longAccel = Lerp(state_.longAccel, rawAx, Clamp(dt * 12.0f, 0.0f, 1.0f));
    state_.latAccel  = Lerp(state_.latAccel,  rawAy, Clamp(dt * 12.0f, 0.0f, 1.0f));

    // 7. Garage pillar & perimeter wall collisions
    CollisionResult col = garage.ResolveCarFootprint(state_.pos, state_.yaw, kHalfLength, kHalfWidth);
    if (col.hit) {
        const float vn = Dot(state_.vel, col.normal);
        if (vn < 0.0f) {
            const float impactSpeed = -vn;
            state_.lastImpactSpeed = impactSpeed;

            const float restitution = 0.22f;
            const Vec2 normalVel = col.normal * vn;
            const Vec2 tangentVel = state_.vel - normalVel;
            state_.vel = tangentVel * 0.86f - normalVel * restitution;

            const Vec2 arm = col.contactPoint - state_.pos;
            const float cross = arm.x * col.normal.y - arm.y * col.normal.x;
            state_.yawRate += Clamp(cross * impactSpeed * 0.14f, -1.6f, 1.6f);

            if (impactSpeed > 1.8f) {
                state_.cameraShake = Clamp(state_.cameraShake + impactSpeed * 0.035f, 0.0f, 0.45f);
            }
            if (impactSpeed > 4.2f) {
                state_.currentDriftScore = 0.0f;
                state_.comboMultiplier = 1.0f;
                state_.isDrifting = false;
                state_.impactFlashTimer = 0.45f;
            }
        }
    }

    // 8. Derived speed, slip angle, weight transfer springs, rotary RPM, drift score, FX
    state_.speedMs = Length(state_.vel);
    state_.speedKmh = state_.speedMs * 3.6f;

    const float finalVx = Dot(state_.vel, newFwd);
    const float finalVy = Dot(state_.vel, newRight);
    state_.wheelSpin += (finalVx / 0.315f) * dt;

    if (state_.speedMs > 1.5f) {
        state_.slipAngleDeg = std::atan2(finalVy, std::max(std::fabs(finalVx), 0.5f)) * kRadToDeg;
    } else {
        state_.slipAngleDeg = 0.0f;
    }

    UpdateWeightTransfer(dt);
    UpdateDrivetrain(dt, finalVx, input);
    UpdateDriftScoring(dt, garage);
    UpdateEffects(dt, finalVx);

    state_.impactFlashTimer = std::max(0.0f, state_.impactFlashTimer - dt);
    state_.cameraShake = std::max(0.0f, state_.cameraShake - dt * 1.4f);
}

void Rx7Simulation::UpdateWeightTransfer(float dt) {
    const float dFront = Clamp(-(state_.longAccel * kCgHeight) / (kGravity * kWheelbase), -0.24f, 0.24f);
    const float dRight = Clamp((state_.latAccel * kCgHeight) / (kGravity * kTrackWidth), -0.28f, 0.28f);

    state_.frontLoadFrac = Clamp(0.50f + dFront, 0.26f, 0.74f);
    state_.rightLoadFrac = Clamp(0.50f + dRight, 0.22f, 0.78f);

    const float targetPitch = Clamp(state_.longAccel * 0.0052f, -0.065f, 0.055f);
    const float targetRoll  = Clamp(-state_.latAccel * 0.0085f, -0.105f, 0.105f);

    const float omega = 11.5f;
    const float zeta  = 0.72f;

    const float pitchAccel = omega * omega * (targetPitch - state_.pitchRad) - 2.0f * zeta * omega * state_.pitchVel;
    state_.pitchVel += pitchAccel * dt;
    state_.pitchRad += state_.pitchVel * dt;

    const float rollAccel = omega * omega * (targetRoll - state_.rollRad) - 2.0f * zeta * omega * state_.rollVel;
    state_.rollVel += rollAccel * dt;
    state_.rollRad += state_.rollVel * dt;
}

void Rx7Simulation::UpdateDrivetrain(float dt, float localVx, const ControlInput& input) {
    static constexpr float kGearSpeeds[6] = {0.0f, 15.0f, 25.0f, 36.0f, 48.0f, 64.0f};
    const float absVx = std::fabs(localVx);

    if (state_.reversing) {
        state_.gear = -1;
    } else {
        if (state_.gear < 1) state_.gear = 1;
        while (state_.gear < 5 && absVx > kGearSpeeds[state_.gear] * 0.92f) {
            ++state_.gear;
        }
        while (state_.gear > 1 && absVx < kGearSpeeds[state_.gear - 1] * 0.72f) {
            --state_.gear;
        }
    }

    const float gearTop = (state_.gear < 1) ? 14.0f : kGearSpeeds[state_.gear];
    const float gearBase = (state_.gear <= 1) ? 0.0f : kGearSpeeds[state_.gear - 1] * 0.55f;
    const float wheelRatio = Clamp((absVx - gearBase) / std::max(gearTop - gearBase, 4.0f), 0.0f, 1.05f);

    const float slipRevBoost = state_.rearTireSlip * input.throttle * 1450.0f;
    const float freeRev = (absVx < 1.2f) ? input.throttle * 4800.0f : 0.0f;
    const float targetRpm = Clamp(1050.0f + wheelRatio * 7250.0f + slipRevBoost + freeRev, 1000.0f, 8650.0f);

    const float rpmRate = (targetRpm > state_.rpm) ? 10.0f : 6.5f;
    state_.rpm = Lerp(state_.rpm, targetRpm, Clamp(dt * rpmRate, 0.0f, 1.0f));

    const float targetBoost = (input.throttle > 0.25f && state_.rpm > 2800.0f)
        ? Clamp((state_.rpm - 2400.0f) / 4800.0f * input.throttle, 0.0f, 1.0f)
        : 0.0f;

    if (state_.prevThrottle > 0.55f && input.throttle < 0.15f && state_.boost > 0.45f) {
        state_.bovTimer = 0.42f;
        state_.backfireTimer = 0.18f;
    }

    state_.boost = Lerp(state_.boost, targetBoost, Clamp(dt * (targetBoost > state_.boost ? 4.2f : 9.0f), 0.0f, 1.0f));
    state_.bovTimer = std::max(0.0f, state_.bovTimer - dt);
    state_.backfireTimer = std::max(0.0f, state_.backfireTimer - dt);
    state_.prevThrottle = input.throttle;
}

void Rx7Simulation::UpdateDriftScoring(float dt, const TokyoGarage& garage) {
    const float absSlip = std::fabs(state_.slipAngleDeg);
    const bool validDrift = (state_.speedMs > 5.0f && absSlip >= 11.0f && absSlip <= 78.0f && !state_.reversing);

    const float pillarDist = garage.NearestPillarClearance(state_.pos, 1.15f);
    state_.pillarProximityActive = validDrift && (pillarDist < 2.6f);

    if (validDrift) {
        state_.isDrifting = true;
        state_.driftGraceTimer = 0.75f;
        const float angleFactor = Clamp((absSlip - 8.0f) / 38.0f, 0.2f, 1.8f);
        const float speedFactor = Clamp(state_.speedKmh / 48.0f, 0.4f, 2.2f);
        const float proximityBonus = state_.pillarProximityActive ? 1.65f : 1.0f;

        state_.comboMultiplier = Clamp(state_.comboMultiplier + dt * 0.28f * proximityBonus, 1.0f, 5.0f);
        state_.currentDriftScore += dt * 160.0f * angleFactor * speedFactor * state_.comboMultiplier * proximityBonus;
    } else if (state_.isDrifting) {
        state_.driftGraceTimer -= dt;
        if (state_.driftGraceTimer <= 0.0f) {
            state_.totalScore += state_.currentDriftScore;
            if (state_.currentDriftScore > state_.bestDriftScore) {
                state_.bestDriftScore = state_.currentDriftScore;
            }
            state_.currentDriftScore = 0.0f;
            state_.comboMultiplier = 1.0f;
            state_.isDrifting = false;
        }
    }
}

void Rx7Simulation::UpdateEffects(float dt, float /*localVx*/) {
    const float c = std::cos(state_.yaw);
    const float s = std::sin(state_.yaw);
    const Vec2 fwd{c, s};
    const Vec2 right{-s, c};

    const Vec2 rearCenter = state_.pos - fwd * (kWheelbase * 0.50f);
    const Vec2 rearLeft  = rearCenter - right * (kTrackWidth * 0.50f);
    const Vec2 rearRight = rearCenter + right * (kTrackWidth * 0.50f);

    if (state_.rearTireSlip > 0.16f && state_.speedMs > 2.2f) {
        if (hasPrevSkidPos_) {
            const float distSq = LengthSq(rearLeft - prevRearLeft_);
            if (distSq > 0.06f && distSq < 6.0f) {
                const float alpha = Clamp(state_.rearTireSlip * 0.85f, 0.15f, 0.85f);
                skids_.push_back({prevRearLeft_, rearLeft, alpha});
                skids_.push_back({prevRearRight_, rearRight, alpha});
                while (skids_.size() > 640) {
                    skids_.pop_front();
                }
                prevRearLeft_ = rearLeft;
                prevRearRight_ = rearRight;
            }
        } else {
            prevRearLeft_ = rearLeft;
            prevRearRight_ = rearRight;
            hasPrevSkidPos_ = true;
        }

        smokeAccum_ += dt * (18.0f + 34.0f * state_.rearTireSlip);
        while (smokeAccum_ >= 1.0f) {
            smokeAccum_ -= 1.0f;
            const Vec2& wheelPos = (NextRand01() > 0.5f) ? rearLeft : rearRight;
            SmokePuff p;
            p.pos = {wheelPos.x, 0.18f, wheelPos.y};
            p.vel = {
                state_.vel.x * 0.18f + (NextRand01() - 0.5f) * 1.1f,
                0.75f + NextRand01() * 0.85f,
                state_.vel.y * 0.18f + (NextRand01() - 0.5f) * 1.1f
            };
            p.radius = 0.24f + NextRand01() * 0.14f;
            p.maxLife = 0.75f + NextRand01() * 0.45f;
            p.life = p.maxLife;
            if (smoke_.size() < 180) {
                smoke_.push_back(p);
            }
        }
    } else {
        hasPrevSkidPos_ = false;
    }

    for (std::size_t i = 0; i < smoke_.size(); ) {
        SmokePuff& p = smoke_[i];
        p.life -= dt;
        if (p.life <= 0.0f) {
            smoke_[i] = smoke_.back();
            smoke_.pop_back();
        } else {
            p.pos = p.pos + p.vel * dt;
            p.vel = p.vel * std::exp(-2.2f * dt);
            p.radius += dt * 0.65f;
            ++i;
        }
    }
}

} // namespace rx7

