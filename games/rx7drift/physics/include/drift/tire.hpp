// drift/tire.hpp — slip computation and a combined-slip normalized Pacejka tire.
#pragma once

#include "drift/math.hpp"

namespace drift {

struct TireParams {
    double mu{1.05};          ///< peak friction coefficient
    double shape_c{1.35};     ///< Pacejka C: sliding/peak ratio = sin(C*pi/2) ~= 0.85
    double kappa_peak{0.11};  ///< longitudinal slip ratio at peak force
    double tan_alpha_peak{0.15}; ///< tan(slip angle) at peak lateral force (~8.5 deg)
    double v_low{2.5};        ///< m/s: low-speed regularization of slip denominators
};

/// Pacejka B chosen so that the normalized curve peaks at exactly s = 1.
inline double magic_b(const TireParams& p) noexcept {
    return std::tan(kPi / (2.0 * p.shape_c));
}

/// Normalized magic formula: 0 at s = 0, exactly 1 at s = 1, tends to sin(C*pi/2) as s -> inf.
/// Defined (odd-symmetric) for negative s.
double magic_formula(double s, const TireParams& p) noexcept;

/// Ratio of fully-sliding to peak force.
inline double sliding_ratio(const TireParams& p) noexcept {
    return std::sin(p.shape_c * kPi * 0.5);
}

struct Slip {
    double kappa{0.0};      ///< longitudinal slip ratio (wheel faster than ground -> positive)
    double tan_alpha{0.0};  ///< lateral slip, tan of slip angle (positive -> contact patch sliding left)
    double denom{1.0};      ///< regularized denominator actually used (>= v_low)
};

/// Slip from contact-patch velocity expressed in the wheel frame (vx forward, vy left) and the
/// wheel's surface speed (omega * radius). Never divides by anything smaller than p.v_low, so it is
/// finite and smooth through zero velocity.
Slip compute_slip(double vx, double vy, double wheel_surface_speed, const TireParams& p) noexcept;

struct TireForce {
    double fx{0.0};           ///< longitudinal force in wheel frame (N)
    double fy{0.0};           ///< lateral force in wheel frame (N)
    double combined_slip{0.0};///< normalized combined slip magnitude (1 == peak)
    double utilization{0.0};  ///< |F| / (mu * Fz), in [0, 1]
    double kx_secant{0.0};    ///< dFx/dkappa secant stiffness (N per unit slip ratio), > 0
};

/// Combined-slip force: the normalized slip vector (kappa/kappa_peak, tan_alpha/tan_alpha_peak)
/// drives one magic-formula curve, so |F| <= mu*Fz always (friction circle) and longitudinal
/// wheelspin steals lateral grip — the mechanism behind power oversteer.
TireForce compute_tire_force(const Slip& slip, double fz, const TireParams& p,
                             double grip_scale = 1.0) noexcept;

}  // namespace drift
