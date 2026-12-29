// drift/tire.hpp — slip computation and a combined-slip normalized Pacejka tire.
#pragma once

#include "drift/math.hpp"

namespace drift {

struct TireParams {
    double mu{0.98};                  ///< nominal peak lateral friction at nominal_load (B2F concrete)
    double mu_long_scale{1.05};       ///< longitudinal-to-lateral peak friction ratio (friction ellipse)
    double shape_c{1.36};             ///< Pacejka C: sliding/peak ratio = sin(C*pi/2) ~= 0.84
    double shape_e{-0.50};            ///< Pacejka E (<= 1): progressive breakaway curvature
    double kappa_peak{0.11};          ///< longitudinal slip ratio at peak force
    double tan_alpha_peak{0.15};      ///< nominal tan(slip angle) at peak lateral force (~8.5 deg)
    double nominal_load{3188.25};     ///< N, reference load (1/4 static FD3S weight)
    double load_sensitivity{0.14};    ///< -p_D2: fractional mu drop per +100% load above nominal
    double mu_load_floor{0.60};       ///< min load-sensitivity multiplier under extreme overload
    double mu_load_ceil{1.15};        ///< max load-sensitivity multiplier under light load
    double peak_slip_load_gain{0.14}; ///< tan_alpha_peak shift per +100% load (sub-linear C_alpha)
    double relax_length_y{0.18};      ///< m, 17" 40/45-series lateral relaxation length (SAE 950311)
    double pneumatic_trail{0.036};    ///< m, contact-patch pneumatic trail at zero slip angle
    double v_low{0.6};                ///< m/s: low-speed regularization of slip denominators
};

/// Pacejka B solved so that the normalized curve (including curvature E) peaks at exactly s = 1.
double magic_b(const TireParams& p) noexcept;

/// Normalized magic formula: 0 at s = 0, exactly 1 at s = 1, tends to sin(C*pi/2) as s -> inf.
/// Defined (odd-symmetric) for negative s.
double magic_formula(double s, const TireParams& p) noexcept;

/// Load-sensitive peak lateral friction mu(Fz), decreasing with normal load (Pacejka p_D2).
double effective_mu(double fz, const TireParams& p) noexcept;

/// Load-sensitive peak lateral slip tan(alpha_peak)(Fz), broadening slightly under heavy load.
double effective_tan_alpha_peak(double fz, const TireParams& p) noexcept;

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
    double fx{0.0};               ///< longitudinal force in wheel frame (N)
    double fy{0.0};               ///< lateral force in wheel frame (N)
    double mz{0.0};               ///< tire pneumatic self-aligning torque (-t_p * fy, N m)
    double pneumatic_trail_m{0.0};///< active pneumatic trail t_p(alpha) (m), collapses near peak slip
    double combined_slip{0.0};    ///< normalized combined slip magnitude (1 == peak)
    double utilization{0.0};      ///< |F| / (mu * Fz), in [0, 1]
    double kx_secant{0.0};        ///< dFx/dkappa secant stiffness (N per unit slip ratio), > 0
};

/// Combined-slip force: the normalized slip vector (kappa/kappa_peak, tan_alpha/tan_alpha_peak)
/// drives one magic-formula curve, so |F| <= mu*Fz always (friction circle) and longitudinal
/// wheelspin steals lateral grip — the mechanism behind power oversteer.
TireForce compute_tire_force(const Slip& slip, double fz, const TireParams& p,
                             double grip_scale = 1.0) noexcept;

/// Longitudinal secant stiffness kx_secant alone (skips pneumatic trail & force projection for
/// the implicit wheel-spin predictor step). Matches compute_tire_force().kx_secant identically.
double compute_tire_kx_secant(const Slip& slip, double fz, const TireParams& p,
                              double grip_scale = 1.0) noexcept;

/// Precomputed per-wheel tire envelope shared between predictor kx_secant and final force step.
struct PreparedTireWheel {
    bool valid{false};
    double max_fx{0.0};
    double max_fy{0.0};
    double ta_peak{0.15};
    double kappa_peak{0.11};
    double pneumatic_trail{0.036};
    double c{1.36};
    double e{-0.50};
    double b{0.0};
};

PreparedTireWheel prepare_tire_wheel(double fz, const TireParams& p, double grip_scale = 1.0) noexcept;
double compute_tire_kx_secant_prepared(const Slip& slip, const PreparedTireWheel& w) noexcept;
TireForce compute_tire_force_prepared(const Slip& slip, const PreparedTireWheel& w) noexcept;

}  // namespace drift
