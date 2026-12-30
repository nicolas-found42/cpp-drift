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

/// Exact IEEE-754 double constants for standard FD3S front/rear Pacejka B (avoids cross-TU calls
/// and static initialization guards in hot 240 Hz loops).
inline constexpr double kStdFrontMagicB = 0x1.dea7bf740fe7cp+0;
inline constexpr double kStdRearMagicB = 0x1.bd78ee30cbe1ap+0;

inline double magic_b_fast(const TireParams& p) noexcept {
    if (p.shape_c == 1.36 && p.shape_e == -0.50) return kStdFrontMagicB;
    if (p.shape_c == 1.39 && p.shape_e == -0.55) return kStdRearMagicB;
    return magic_b(p);
}

inline PreparedTireWheel prepare_tire_wheel_inline(double fz, const TireParams& p,
                                                   double grip_scale = 1.0) noexcept {
    PreparedTireWheel w{};
    if (!(fz > 0.0) || !std::isfinite(fz) || !std::isfinite(grip_scale)) return w;
    const double fz0 = std::max(p.nominal_load, 1.0);
    const double dfz = (fz - fz0) / fz0;
    const double mu_mult =
        std::clamp(1.0 - p.load_sensitivity * dfz, p.mu_load_floor, p.mu_load_ceil);
    const double mu_lat = std::max(0.0, p.mu * mu_mult) * std::max(0.0, grip_scale);
    const double mu_long = mu_lat * std::max(p.mu_long_scale, 0.1);
    const double ta_mult = std::clamp(1.0 + p.peak_slip_load_gain * dfz, 0.75, 1.50);
    w.valid = true;
    w.max_fy = mu_lat * fz;
    w.max_fx = mu_long * fz;
    w.ta_peak = std::max(p.tan_alpha_peak * ta_mult, 1e-3);
    w.kappa_peak = p.kappa_peak;
    w.pneumatic_trail = p.pneumatic_trail;
    w.c = std::clamp(p.shape_c, 1.01, 1.99);
    w.e = std::min(p.shape_e, 0.99);
    w.b = magic_b_fast(p);
    return w;
}

inline double compute_tire_kx_secant_prepared_inline(const Slip& slip,
                                                     const PreparedTireWheel& w) noexcept {
    if (!w.valid || !std::isfinite(slip.kappa) || !std::isfinite(slip.tan_alpha)) return 0.0;
    const double sx = slip.kappa / w.kappa_peak;
    const double sy = slip.tan_alpha / w.ta_peak;
    const double s = std::sqrt(sx * sx + sy * sy);
    double mf_over_s = w.c * w.b;
    if (s >= 1e-6) {
        const double bs = w.b * s;
        const double shaped = bs - w.e * (bs - std::atan(bs));
        mf_over_s = std::sin(w.c * std::atan(shaped)) / s;
    }
    return std::max(w.max_fx * mf_over_s / w.kappa_peak, 1e-6);
}

inline TireForce compute_tire_force_prepared_inline(const Slip& slip,
                                                    const PreparedTireWheel& w) noexcept {
    TireForce f{};
    if (!w.valid || !std::isfinite(slip.kappa) || !std::isfinite(slip.tan_alpha)) return f;
    const double sx = slip.kappa / w.kappa_peak;
    const double sy = slip.tan_alpha / w.ta_peak;
    const double s = std::sqrt(sx * sx + sy * sy);
    const double slope0 = w.c * w.b;
    double mf_over_s = 0.0;
    double mf = 0.0;
    if (s < 1e-6) {
        mf_over_s = slope0;
        mf = slope0 * s;
    } else {
        const double bs = w.b * s;
        const double shaped = bs - w.e * (bs - std::atan(bs));
        mf = std::sin(w.c * std::atan(shaped));
        mf_over_s = mf / s;
    }
    f.fx = w.max_fx * mf_over_s * sx;
    f.fy = -w.max_fy * mf_over_s * sy;
    const double u_t = std::abs(slip.tan_alpha) / w.ta_peak;
    f.pneumatic_trail_m =
        w.pneumatic_trail * std::cos(1.75 * std::atan(1.15 * u_t)) * std::exp(-0.75 * u_t);
    f.mz = -f.pneumatic_trail_m * f.fy;
    f.combined_slip = s;
    f.utilization = std::clamp(mf, 0.0, 1.0);
    f.kx_secant = std::max(w.max_fx * mf_over_s / w.kappa_peak, 1e-6);
    return f;
}

}  // namespace drift
