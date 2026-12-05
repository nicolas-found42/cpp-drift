# Vehicle model and deterministic stepping

The headless `drift_physics` library models a rear-wheel-drive car on a flat
garage floor. It has no rendering, window, audio, random-number, or asset
dependency. The same implementation supplies the native game and CTest runner.
All public distances are metres, speeds metres/second, angles radians, masses
kilograms, forces newtons, and torques newton-metres. World `+X` is right and
`+Z` is forward. Positive steering and yaw turn right. Wheel order is front
left, front right, rear left, rear right.

## Time and determinism

`Simulation::advance` is the only simulation clock. It consumes a maximum of
0.1 seconds per frame, advances in 1/120-second ticks, and allows at most 12
ticks per frame. Excess wall time is discarded rather than creating a backlog.
Rendering interpolates the previous/current poses using the remaining
accumulator fraction; yaw and wheel angles interpolate through the shortest
wrapped arc. Reset sets both poses to the same spawn state and clears the
accumulator, tick count, all forces, wheel spin, and collision count.

Inputs held for the same simulation ticks produce the same result regardless
of whether rendering runs at 60 or 120 Hz. This means deterministic replay for
the same binary and floating-point environment, rather than a promise of
bit-identical floating-point results on every compiler or processor. A new
input delivered between ticks takes effect on the next tick.

An optional allocation-free tick observer supplies the completed state to
scoring/telemetry once per fixed step. The game's score therefore uses the same
simulation cadence as the vehicle, including when one rendered frame contains
several physics steps.

Each fixed tick contains smaller tire/collision integration steps. These run
at least at 480 Hz, with extra steps when necessary to keep translation plus
rotating-corner travel below approximately 0.20 m. The 16,384-substep emergency
limit is far beyond normal driving speeds; the model is intended for finite
car-scale inputs, not arbitrarily large artificial velocities.

## Normal load and body motion

The nominal car is 1,270 kg, with a 2.425 m wheelbase, 1.46 m track, 0.46 m
centre-of-gravity height, and 51% static front load. These are tuning values
for this game, not a claim of a manufacturer-validated RX-7 simulator.

Longitudinal load shift is `mass * acceleration * cgHeight / wheelbase`.
Positive acceleration transfers load rearward; braking transfers it forward.
Lateral transfer is `mass * lateralAcceleration * cgHeight / track`, distributed
between the axles in proportion to their current normal load. A right turn
loads the left wheels. Axle totals and side transfer are clamped before
constructing the four loads, so every load stays nonnegative and the total is
always `mass * gravity`. Nonfinite acceleration arguments are treated as zero.

Suspension response filters the measured body accelerations before the next
load calculation. Visual pitch and roll follow the resulting acceleration
with separate response times. The body rises at the nose during acceleration,
dips during braking, and leans toward the outside of a turn. Vertical wheel
travel, suspension geometry, airborne motion, and chassis deformation are not
simulated; load conservation assumes a flat floor and continuing ground contact.

## Tires, drive, and steering

All four tires see their own contact-point velocity, including yaw motion and
front steering. For longitudinal speed `v`, lateral speed `u`, and wheel
surface speed `s`, the tire model uses:

```
denominator = sqrt(v*v + 0.75*0.75)
slipRatio   = clamp((s - v) / denominator, -8, 8)
slipAngle   = atan2(u, denominator)
q           = hypot(slipRatio / 0.12, (u / denominator) / 0.16)
grip        = sin(1.45 * atan(1.8 * q))
```

The regularized denominator keeps all slip calculations continuous at zero
vehicle speed. Force follows the direction of combined longitudinal/lateral
slip, bounded by `normalLoad * friction`. Grip peaks near 12.6% longitudinal
slip or 9.5 degrees of lateral slip, then falls smoothly toward roughly 76%
of peak. Acceleration and cornering therefore share the same friction budget;
power or handbrake use can reduce rear cornering force and initiate oversteer.

Wheel rotation uses a deterministic implicit solve against tire reaction
torque. Coulomb brake torque can hold the wheel exactly stationary instead of
flipping its sign each integration step. Rear wheels receive equal drive
torque from a rotary-style torque curve, a five-speed automatic gearbox,
4.1 final drive, and redline limiter. Foot brakes have a front bias; the
handbrake acts only at the rear. Closed-throttle engine braking, rolling
resistance, and aerodynamic drag let the car settle naturally.

Steering has a finite rack response and approximately 40 degrees of available
countersteer at typical garage speed. This deliberate drift-oriented range
makes keyboard correction possible. Grip recovery still depends on driver
inputs; holding throttle and steering into a slide can spin the car.

## Collision response

The body uses a 0.88 m by 2.14 m half-extent oriented rectangle. Pillars use
axis-aligned rectangles shared with the renderer. Four separating axes
produce an outward minimum translation vector, including containment cases.
Perimeter checks project the oriented car onto each wall normal rather than
testing only the car centre.

Every collision integration step separates overlapping shapes, applies an
impulse at the contact point using mass and yaw inertia, and applies bounded
tangential friction. Low restitution reduces repeated rebounds while retaining
deflection and glancing slides. Contacts are recomputed for corner and multiple
obstacle cases. Adaptive integration prevents a high-speed car from traversing
a whole pillar or wall between contact checks; this is bounded motion
substepping, not an exact continuous time-of-impact solver.

Camera obstruction also lives in the headless library. `clipCameraBoom` clips
the segment from the car centre to the smoothed camera eye against inflated
pillar rectangles, then returns a safe eye point before the closest hit.
The endpoint stays inside the perimeter with the same clearance. The renderer
applies this after smoothing so the camera cannot interpolate through a pillar.

## Reproducible drift recovery scenario

In an empty, sufficiently large test garage, start from reset and run at 120 Hz:

1. For three seconds, use 0.85 throttle and zero steering.
2. For one second, use 0.35 throttle and 0.65 steering; apply the handbrake only
   from 3.6 through 3.9 seconds.
3. From four seconds, release the handbrake and countersteer with
   `clamp(2 * driftAngle, -1, 1)`, holding 0.35 throttle.

The current tuning enters a substantial slide, peaks around 36 degrees, and
recovers below one degree while retaining forward motion. The unit suite checks
recovery behavior and remaining speed, rather than relying on those approximate
observations as exact expected values.
