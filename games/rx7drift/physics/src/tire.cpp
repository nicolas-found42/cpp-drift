#include "drift/tire.hpp"

#include <algorithm>
#include <cmath>

namespace drift {

double magic_formula(double s, const TireParams& p) noexcept {
    if (!std::isfinite(s)) return 0.0;
    const double b = magic_b(p);
    return std::sin(p.shape_c * std::atan(b * s));
}

Slip compute_slip(double vx, double vy, double wheel_surface_speed, const TireParams& p) noexcept {
    Slip out{};
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(wheel_surface_speed)) {
        return out;
    }
    const double v_low = std::max(p.v_low, 1e-3);
    // Regularized denominator: |vx| at speed, smoothly approaching v_low near standstill
    // (sqrt(vx^2 + v_low^2) is C-infinity and never smaller than v_low).
    out.denom = std::sqrt(vx * vx + v_low * v_low);
    out.kappa = (wheel_surface_speed - vx) / out.denom;
    out.tan_alpha = vy / out.denom;
    return out;
}

TireForce compute_tire_force(const Slip& slip, double fz, const TireParams& p,
                             double grip_scale) noexcept {
    TireForce f{};
    if (!(fz > 0.0) || !std::isfinite(fz) || !std::isfinite(slip.kappa) ||
        !std::isfinite(slip.tan_alpha)) {
        return f;
    }
    const double max_force = std::max(0.0, p.mu * grip_scale) * fz;
    const double sx = slip.kappa / p.kappa_peak;
    const double sy = slip.tan_alpha / p.tan_alpha_peak;
    const double s = std::hypot(sx, sy);
    const double slope0 = p.shape_c * magic_b(p);  // d(MF)/ds at s = 0

    // F(s)/s, evaluated without dividing by ~0 near the origin.
    double f_over_s = 0.0;
    double mf = 0.0;
    if (s < 1e-6) {
        f_over_s = max_force * slope0;
        mf = slope0 * s;
    } else {
        mf = magic_formula(s, p);
        f_over_s = max_force * mf / s;
    }
    f.fx = f_over_s * sx;
    f.fy = -f_over_s * sy;  // lateral force opposes sliding
    f.combined_slip = s;
    f.utilization = std::clamp(mf, 0.0, 1.0);
    f.kx_secant = std::max(f_over_s / p.kappa_peak, 1e-6);
    return f;
}

}  // namespace drift
