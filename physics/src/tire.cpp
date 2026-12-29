#include "drift/tire.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace drift {

namespace {

double solve_magic_b(double c, double e) noexcept {
    const double y_star = std::tan(kPi / (2.0 * c));
    if (std::abs(e) < 1e-12) return y_star;
    // Solve g(B) = B - E * (B - atan(B)) = y_star; g'(B) = (1 - E) + E/(1 + B^2) > 0 for all B >= 0.
    double b = y_star / std::max(1.0 - e, 0.25);
    for (int i = 0; i < 10; ++i) {
        const double g = b - e * (b - std::atan(b));
        const double dg = (1.0 - e) + e / (1.0 + b * b);
        b = std::max(0.0, b - (g - y_star) / dg);
    }
    return b;
}

}  // namespace

double magic_b(const TireParams& p) noexcept {
    const double c = std::clamp(p.shape_c, 1.01, 1.99);
    const double e = std::min(p.shape_e, 0.99);
    // Fast-path exact constants for the standard FD3S front/rear tires (avoids TLS lookup in
    // hot 240 Hz physics loops while remaining bit-identical for all custom tire params).
    static const double kStdFrontB = solve_magic_b(1.36, -0.50);
    static const double kStdRearB = solve_magic_b(1.39, -0.55);
    if (c == 1.36 && e == -0.50) return kStdFrontB;
    if (c == 1.39 && e == -0.55) return kStdRearB;
    // Keep a small 4-entry cache so alternating custom front and rear tire params hit every step.
    struct Solved {
        double c{0.0};
        double e{0.0};
        double b{0.0};
    };
    thread_local std::array<Solved, 4> cache{};
    thread_local std::size_t next_slot{0};
    for (const Solved& entry : cache) {
        if (entry.c == c && entry.e == e) return entry.b;
    }
    const double b = solve_magic_b(c, e);
    cache[next_slot] = {c, e, b};
    next_slot = (next_slot + 1) & 3u;
    return b;
}

double magic_formula(double s, const TireParams& p) noexcept {
    if (!std::isfinite(s)) return 0.0;
    const double c = std::clamp(p.shape_c, 1.01, 1.99);
    const double e = std::min(p.shape_e, 0.99);
    const double b = magic_b(p);
    const double bs = b * s;
    const double shaped = bs - e * (bs - std::atan(bs));
    return std::sin(c * std::atan(shaped));
}

double effective_mu(double fz, const TireParams& p) noexcept {
    if (!(fz > 0.0) || !std::isfinite(fz)) return 0.0;
    const double fz0 = std::max(p.nominal_load, 1.0);
    const double dfz = (fz - fz0) / fz0;
    const double mult =
        std::clamp(1.0 - p.load_sensitivity * dfz, p.mu_load_floor, p.mu_load_ceil);
    return std::max(0.0, p.mu * mult);
}

double effective_tan_alpha_peak(double fz, const TireParams& p) noexcept {
    const double fz0 = std::max(p.nominal_load, 1.0);
    const double dfz = (std::isfinite(fz) && fz > 0.0) ? (fz - fz0) / fz0 : 0.0;
    const double mult = std::clamp(1.0 + p.peak_slip_load_gain * dfz, 0.75, 1.50);
    return std::max(p.tan_alpha_peak * mult, 1e-3);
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
        !std::isfinite(slip.tan_alpha) || !std::isfinite(grip_scale)) {
        return f;
    }
    const double mu_lat = effective_mu(fz, p) * std::max(0.0, grip_scale);
    const double mu_long = mu_lat * std::max(p.mu_long_scale, 0.1);
    const double max_fy = mu_lat * fz;
    const double max_fx = mu_long * fz;
    const double ta_peak = effective_tan_alpha_peak(fz, p);
    const double sx = slip.kappa / p.kappa_peak;
    const double sy = slip.tan_alpha / ta_peak;
    const double s = length(Vec2{sx, sy});
    const double c = std::clamp(p.shape_c, 1.01, 1.99);
    const double e = std::min(p.shape_e, 0.99);
    const double b = magic_b(p);
    const double slope0 = c * b;  // d(MF)/ds at s = 0 (independent of E)

    // MF(s)/s evaluated without dividing by ~0 near the origin.
    double mf_over_s = 0.0;
    double mf = 0.0;
    if (s < 1e-6) {
        mf_over_s = slope0;
        mf = slope0 * s;
    } else {
        const double bs = b * s;
        const double shaped = bs - e * (bs - std::atan(bs));
        mf = std::sin(c * std::atan(shaped));
        mf_over_s = mf / s;
    }
    f.fx = max_fx * mf_over_s * sx;
    f.fy = -max_fy * mf_over_s * sy;  // lateral force opposes sliding
    // Pacejka pneumatic trail peaks at t_p0 at 0 deg, crosses zero near peak lateral slip, and
    // decays smoothly toward zero at full slide (never reversing to -t_p0).
    const double u_t = std::abs(slip.tan_alpha) / ta_peak;
    f.pneumatic_trail_m =
        p.pneumatic_trail * std::cos(1.75 * std::atan(1.15 * u_t)) * std::exp(-0.75 * u_t);
    f.mz = -f.pneumatic_trail_m * f.fy;
    f.combined_slip = s;
    f.utilization = std::clamp(mf, 0.0, 1.0);
    f.kx_secant = std::max(max_fx * mf_over_s / p.kappa_peak, 1e-6);
    return f;
}

double compute_tire_kx_secant(const Slip& slip, double fz, const TireParams& p,
                              double grip_scale) noexcept {
    if (!(fz > 0.0) || !std::isfinite(fz) || !std::isfinite(slip.kappa) ||
        !std::isfinite(slip.tan_alpha) || !std::isfinite(grip_scale)) {
        return 0.0;
    }
    const double mu_lat = effective_mu(fz, p) * std::max(0.0, grip_scale);
    const double mu_long = mu_lat * std::max(p.mu_long_scale, 0.1);
    const double max_fx = mu_long * fz;
    const double ta_peak = effective_tan_alpha_peak(fz, p);
    const double sx = slip.kappa / p.kappa_peak;
    const double sy = slip.tan_alpha / ta_peak;
    const double s = length(Vec2{sx, sy});
    const double c = std::clamp(p.shape_c, 1.01, 1.99);
    const double e = std::min(p.shape_e, 0.99);
    const double b = magic_b(p);
    double mf_over_s = c * b;
    if (s >= 1e-6) {
        const double bs = b * s;
        const double shaped = bs - e * (bs - std::atan(bs));
        mf_over_s = std::sin(c * std::atan(shaped)) / s;
    }
    return std::max(max_fx * mf_over_s / p.kappa_peak, 1e-6);
}

PreparedTireWheel prepare_tire_wheel(double fz, const TireParams& p, double grip_scale) noexcept {
    PreparedTireWheel w{};
    if (!(fz > 0.0) || !std::isfinite(fz) || !std::isfinite(grip_scale)) return w;
    const double mu_lat = effective_mu(fz, p) * std::max(0.0, grip_scale);
    const double mu_long = mu_lat * std::max(p.mu_long_scale, 0.1);
    w.valid = true;
    w.max_fy = mu_lat * fz;
    w.max_fx = mu_long * fz;
    w.ta_peak = effective_tan_alpha_peak(fz, p);
    w.kappa_peak = p.kappa_peak;
    w.pneumatic_trail = p.pneumatic_trail;
    w.c = std::clamp(p.shape_c, 1.01, 1.99);
    w.e = std::min(p.shape_e, 0.99);
    w.b = magic_b(p);
    return w;
}

double compute_tire_kx_secant_prepared(const Slip& slip, const PreparedTireWheel& w) noexcept {
    if (!w.valid || !std::isfinite(slip.kappa) || !std::isfinite(slip.tan_alpha)) return 0.0;
    const double sx = slip.kappa / w.kappa_peak;
    const double sy = slip.tan_alpha / w.ta_peak;
    const double s = length(Vec2{sx, sy});
    double mf_over_s = w.c * w.b;
    if (s >= 1e-6) {
        const double bs = w.b * s;
        const double shaped = bs - w.e * (bs - std::atan(bs));
        mf_over_s = std::sin(w.c * std::atan(shaped)) / s;
    }
    return std::max(w.max_fx * mf_over_s / w.kappa_peak, 1e-6);
}

TireForce compute_tire_force_prepared(const Slip& slip, const PreparedTireWheel& w) noexcept {
    TireForce f{};
    if (!w.valid || !std::isfinite(slip.kappa) || !std::isfinite(slip.tan_alpha)) return f;
    const double sx = slip.kappa / w.kappa_peak;
    const double sy = slip.tan_alpha / w.ta_peak;
    const double s = length(Vec2{sx, sy});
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
