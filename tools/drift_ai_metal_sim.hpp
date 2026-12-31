#pragma once

// tools/drift_ai_metal_sim.hpp — Shared host/device structs and Metal Shading Language (MSL)
// kernels for the 100% GPU-resident 240 Hz RX-7 FD3S simulator, ObstacleGrid collision,
// PlayerCamera, 48-thread-parallel camera-frustum observation extraction, privileged critic
// observation extraction, DriftEnv PBRS reward / curriculum / PLR reset, and GPU-side GAE.
//
// Strictly matches physics/src/{vehicle,tire,collision,garage,simulation,drift_ai}.cpp and
// physics/include/drift/camera.hpp in IEEE-754 float32. Verified by automated GPU-vs-CPU parity
// tests in drift_ai_train --self-test. Deterministic evaluation and libdrift_physics.a remain
// 100% IEEE-754 FP64 on CPU.

#include <cstdint>

namespace drift::gpu {

inline constexpr std::uint32_t kGpuMaxFloors = 8u;       // 0..6 tower floors + 7 open skidpad
inline constexpr std::uint32_t kGpuMaxRamps = 6u;
inline constexpr std::uint32_t kGpuMaxWallsPerFloor = 4u;
inline constexpr std::uint32_t kGpuMaxObsPerFloor = 64u;
inline constexpr std::uint32_t kGpuGridNx = 20u;
inline constexpr std::uint32_t kGpuGridNy = 18u;
inline constexpr std::uint32_t kGpuGridCells = kGpuGridNx * kGpuGridNy;  // 360
inline constexpr std::uint32_t kGpuMaxGridIndices = 512u;
inline constexpr std::uint32_t kGpuMaxTruncPerUpd = 512u;
inline constexpr std::uint32_t kGpuGripTexW = 512u;
inline constexpr std::uint32_t kGpuGripTexH = 448u;

inline constexpr std::uint32_t kGpuObsFlagPillar = 1u << 0u;
inline constexpr std::uint32_t kGpuObsFlagBlocksUpperHigh = 1u << 1u;
inline constexpr std::uint32_t kGpuObsFlagRotated = 1u << 2u;

struct alignas(16) GpuWall {
    float nx;
    float ny;
    float offset;
    float pad;
};

struct alignas(16) GpuObstacle {
    float cx;
    float cy;
    float hx;
    float hy;
    float angle;
    float cos_a;
    float sin_a;
    std::uint32_t flags;
};

struct alignas(16) GpuRamp {
    std::int32_t lower_floor;
    std::int32_t upper_floor;
    std::int32_t on_east;
    std::int32_t pad0;
    float min_x;
    float max_x;
    float low_y;
    float high_y;
    float low_z;
    float high_z;
    float inv_span;
    float pad1;
};

struct alignas(16) GpuFloorMeta {
    std::int32_t floor_index;
    std::uint32_t n_walls;
    std::uint32_t n_obs;
    std::uint32_t flags;  // bit0=connected_tower, bit1=open_air, bit2=surface_variation, bit3=has_grid
    std::int32_t up_ramp;
    std::int32_t down_ramp;
    float base_z;
    float combo_crash_speed;
    float min_x;
    float max_x;
    float min_y;
    float max_y;
    float spawn_x;
    float spawn_y;
    float spawn_yaw;
    float inv_cell_x;
    float inv_cell_y;
    float pad0;
    float pad1;
    float pad2;
};

struct alignas(16) GpuTowerData {
    GpuFloorMeta floors[kGpuMaxFloors];
    GpuWall walls[kGpuMaxFloors * kGpuMaxWallsPerFloor];
    GpuObstacle obstacles[kGpuMaxFloors * kGpuMaxObsPerFloor];
    std::uint32_t bounds[kGpuMaxFloors][4][100][2];
    std::uint16_t pillar_offsets[kGpuMaxFloors * (kGpuGridCells + 1u)];
    std::uint32_t pillars[kGpuMaxFloors][2];
    std::uint16_t grid_pil_indices[kGpuMaxFloors * kGpuMaxGridIndices];
    GpuRamp ramps[kGpuMaxRamps];
    std::int32_t level_to_floor[8];
};

struct alignas(16) GpuTireParams {
    float mu;
    float mu_long_scale;
    float shape_c;
    float shape_e;
    float magic_b;
    float kappa_peak;
    float tan_alpha_peak;
    float nominal_load;
    float load_sensitivity;
    float mu_load_floor;
    float mu_load_ceil;
    float peak_slip_load_gain;
    float relax_length_y;
    float pneumatic_trail;
    float v_low;
    float pad;
};

struct alignas(16) GpuSimConfig {
    // VehicleParams
    float mass;
    float yaw_inertia;
    float wheelbase;
    float cg_to_front;
    float cg_height;
    float track_front;
    float track_rear;
    float front_roll_share;
    float rc_height_front;
    float rc_height_rear;
    float roll_omega;
    float roll_zeta;
    float pitch_omega;
    float pitch_zeta;
    float wheel_radius;
    float front_wheel_inertia;
    float rear_wheel_inertia;
    float max_steer;
    float steer_rate;
    float ackermann_factor;
    float caster_trail;
    float high_speed_steer_scale;
    float countersteer_assist;
    float stability_assist;
    float brake_front_nm;
    float brake_rear_nm;
    float handbrake_nm;
    float drag_coeff;
    float rolling_resistance;
    float half_length;
    float half_width;
    float box_center_x;

    GpuTireParams tire_front;
    GpuTireParams tire_rear;

    // EngineParams
    float idle_rpm;
    float launch_rpm;
    float redline_rpm;
    float limiter_rpm;
    float limiter_cut_time;
    float limiter_cut_scale;
    float limiter_full_cut_rpm;
    float upshift_rpm;
    float downshift_rpm;
    float shift_time;
    float engine_inertia;
    float clutch_torque_nm;
    float engine_brake_nm;
    float free_rev_drag_nm;
    float free_rev_drag_per_rpm;
    float drivetrain_efficiency;
    float boost_spool_low;
    float boost_spool_high;
    float boost_bov_tau;
    float reverse_gear;
    float final_drive;
    float gears[5];
    float curve_rpm[10];
    float curve_nm[10];
    float curve_na_nm[10];
    std::uint32_t engine_map;  // 0 = StreetTune, 1 = Stock
    std::uint32_t abs_enabled;

    // DiffParams
    std::uint32_t diff_type;  // 0..4 matching DiffType
    float diff_preload_nm;
    float diff_accel_lock;
    float diff_decel_lock;
    float diff_torsen_tbr;
    float diff_norm_obs;

    // AiInputShaperConfig
    float sh_steer_wind_rate;
    float sh_steer_return_rate;
    float sh_steer_ema_alpha;
    float sh_throttle_on_rate;
    float sh_throttle_off_rate;
    float sh_brake_on_rate;
    float sh_brake_off_rate;
    float sh_pedal_ema_alpha;
    float sh_pedal_deadband;
    float sh_handbrake_min_on;
    float sh_handbrake_min_off;
    float sh_camera_rate;
    float sh_camera_ema_alpha;

    // DriverSetup & Environment Config
    std::uint32_t camera_mode;
    std::uint32_t manual_transmission;
    std::uint32_t allow_shift;
    std::uint32_t allow_cam_switch;
    std::uint32_t train_mode;  // 0=Tokyo, 1=All, 2=Hybrid, 3=Skidpad
    std::uint32_t use_curriculum;
    std::uint32_t use_plr;
    std::uint32_t allow_jitter;
    std::uint32_t skidpad_stage;
    std::uint32_t n_envs;
    std::uint32_t horizon;
    std::int32_t max_steps;
    float jitter_pos;
    float jitter_yaw;
    float gamma;
    float gae_lambda;
    float plr_probs[7];
    std::uint32_t layout_count, descent_reward, descent_curriculum, drift_style;
};

struct alignas(16) GpuEnvState {
    // CarState
    float pos_x, pos_y, yaw, vel_x;
    float vel_y, yaw_rate, steer_angle, front_steer[2];
    float wheel_omega[4];
    float wheel_angle[4];
    float load[4];
    float slip_ratio[4];
    float slip_angle[4];
    float utilization[4];
    float combined_slip[4];
    float tire_deflection_y[4];
    float accel_long, accel_lat, accel_long_rate, accel_lat_rate;
    float inst_accel_lat, sat_nm, engine_rpm, clutch_rpm;
    float boost, clutch_engage, diff_lock_nm, limiter_cut_timer;
    float throttle, brake, handbrake, shift_timer;
    float pos_z, road_pitch, road_roll, last_impact;
    std::int32_t gear, manual, floor_index, ramp_index;
    std::int32_t layout_id;  // 0..6 tower floor, 7 open skidpad (detached from tower)
    std::int32_t pad_car0, pad_car1, pad_car2;

    // Shaped ControlInput
    float sh_in_throttle, sh_in_brake, sh_in_steer, sh_in_handbrake;
    float sh_in_clutch;
    std::int32_t sh_in_analog_steer, pad_shi0, pad_shi1;

    // DriftScore
    float sc_combo, sc_multiplier, sc_total, sc_best_combo;
    float sc_drift_time, sc_idle_time, sc_angle_deg, sc_circle_penalty_rate;
    float sc_same_dir_turn_rad, sc_same_dir_drift_time, sc_zigzag_heat, sc_stale_heat;
    float sc_last_track_x, sc_last_track_y, sc_same_pillar_time, sc_pillar_away_time;
    float sc_trail_sample_timer;
    std::int32_t sc_links, sc_floor_changes, sc_rapid_flips;
    std::int32_t sc_turn_sign, sc_last_floor, sc_last_pillar_id, sc_flags;
    // sc_flags: bit0=drifting, bit1=near_pillar, bit2=scraping, bit3=circling,
    //           bit4=zigzagging, bit5=combo_lost_to_impact, bit6=has_track_pos
    std::uint32_t sc_visited_mask, sc_trail_head, sc_trail_count, layout_idx;
    float sc_floor_cooldown[7];
    float sc_pad_cd;

    // PlayerCamera
    float cam_pos_x, cam_pos_y, cam_pos_z, cam_fov;
    float cam_look_x, cam_look_y, cam_look_z, cam_shake;
    float cam_time, cam_orbit_angle, cam_look_yaw, cam_look_yaw_target;
    float cam_zoom, cam_zoom_target;
    std::uint32_t cam_mode, cam_snap;  // also tv_spot packed if needed (driving modes 0..3 only)

    // AiInputShaper + ControllerAdapter + last_pad
    float aish_steer_goal, aish_steer_out, aish_throttle, aish_brake;
    float aish_gas_ema, aish_brake_ema, aish_gas_cmd, aish_brake_cmd;
    float aish_cam_goal_x, aish_cam_goal_y, aish_cam_x, aish_cam_y;
    float aish_hb_on, aish_hb_off;
    std::uint32_t aish_hb, adp_flags;  // adp_flags: bit0=prev_lb, bit1=prev_rb, bit2=prev_y

    std::int32_t pad_lx, pad_rt, pad_lt, pad_rx;
    std::int32_t pad_ry;
    std::uint32_t pad_btns;  // bit0=a, bit1=x, bit2=lb, bit3=rb, bit4=y
    std::int32_t shift_cooldown, cam_cooldown;

    // DriftEnv episode counters
    std::int32_t trans_synced, step_count, stall_steps, clutch_hold_steps;
    std::int32_t hb_hold_steps, cruise_steps, start_level_idx, entered_ramp_ep;
    std::uint32_t ep_visited_mask, rng_s0, rng_s1;
    float prev_shaped_steer;
    // Floor pickups & ramp-gate banking state (64 bytes, 16-byte aligned)
    float pk_x[4];
    float pk_y[4];
    std::uint32_t pk_collected_mask;
    std::int32_t pk_total;
    std::int32_t pk_collected;
    std::int32_t sc_floors_cleared;
    std::uint32_t pk_seed;
    std::uint32_t pk_visit_nonce;
    std::int32_t sc_early_ramps;
    std::uint32_t pk_flags;  // bit0=gate_open, bit1=pickup_tick, bit2=gate_bank_tick, bit3=early_ramp_tick, bit4=assisted, bit5=follow-through
    std::int32_t recovery_steps;
    float recovery_x, recovery_y;
};

struct alignas(16) GpuTrailRing {
    float x[32];
    float y[32];
    std::int32_t floor[32];
};

struct alignas(16) GpuStepRuntime {
    std::uint32_t step_t;
    std::uint32_t is_last;
    std::uint32_t step_seed;
    std::uint32_t sample_mode;  // 0=Metal PPO, 1=deterministic self-test, 2=Core ML PPO
    std::uint32_t obs_row_offset;
    std::uint32_t collect_obs_stats;
    std::uint32_t disable_auto_reset;  // 1 in parity self-test
    std::uint32_t pad0;
};

static_assert(sizeof(GpuWall) == 16);
static_assert(sizeof(GpuObstacle) == 32);
static_assert(sizeof(GpuRamp) == 48);
static_assert(sizeof(GpuFloorMeta) == 80);
static_assert(sizeof(GpuTireParams) == 64);
static_assert(sizeof(GpuSimConfig) == 672);
static_assert(offsetof(GpuSimConfig, drift_style) + 4 == sizeof(GpuSimConfig));
static_assert(sizeof(GpuEnvState) == 736);
static_assert(offsetof(GpuEnvState, recovery_y) + 4 == sizeof(GpuEnvState));
static_assert(sizeof(GpuTrailRing) == 384);
static_assert(sizeof(GpuStepRuntime) == 32);

// Metal Shading Language source for the GPU-resident RX-7 simulator + 48-thread frustum obs + GAE
// (split into ISO-compliant chunks <= 65536 bytes each).
inline constexpr const char* kMetalSimShaderParts[] = {
R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kGpuMaxFloors = 8u;
constant uint kGpuMaxRamps = 6u;
constant uint kGpuMaxWallsPerFloor = 4u;
constant uint kGpuMaxObsPerFloor = 64u;
constant uint kGpuGridNx = 20u;
constant uint kGpuGridNy = 18u;
constant uint kGpuGridCells = 360u;
constant uint kGpuMaxGridIndices = 512u;
constant uint kGpuMaxTruncPerUpd = 512u;

constant uint kGpuObsFlagPillar = 1u;
constant uint kGpuObsFlagBlocksUpperHigh = 2u;
constant uint kGpuObsFlagRotated = 4u;

constant uint kObsDimS = 256u;
constant uint kPrivDimS = 64u;
constant uint kActOutS = 10u;
constant uint kActOutPadS = 16u;
constant uint kCritInPadS = 320u;
constant uint kFrustumCols = 48u;
constant uint kRampBins = 24u;
constant uint kContIdxS[5] = {0u, 1u, 2u, 7u, 8u};

constant float kPi = 3.14159265358979323846f;
constant float kTau = 6.28318530717958647692f;
constant float kGravity = 9.81f;
constant float kRadPerSecToRpm = 60.0f / kTau;
constant float kDt = 1.0f / 240.0f;
constant float kCtrlDt = 8.0f / 240.0f;
constant float kAxisMax = 32767.0f;
constant float kHalfLog2PiS = 0.9189385332f;
constant float kTowerHalfX = 50.0f;
constant float kTowerHalfY = 44.0f;
constant float kRampInnerEdgeX = 41.5f;
constant float kPillarClipGap = 1.5f;
constant float kPillarClipBonus = 1.65f;
constant float kFloorChangeBonus = 1000.0f;
constant float kFloorMultiplierBoost = 0.5f;
constant float kMaxTowerMultiplier = 8.0f;
constant float kRampGraceSeconds = 4.5f;
constant float kPickupRadius = 3.2f;
constant float kPickupBasePoints = 600.0f;
constant float kFloorClearGateBonus = 1500.0f;
constant float kEarlyRampComboKeep = 0.50f;
constant float kMaxSweepStep = 0.15f;
constant float kRestitution = 0.25f;
constant float kWallFriction = 0.30f;

struct GpuWall {
    float nx, ny, offset, pad;
};

struct GpuObstacle {
    float cx, cy, hx, hy, angle, cos_a, sin_a;
    uint flags;
};

struct GpuRamp {
    int lower_floor, upper_floor, on_east, pad0;
    float min_x, max_x, low_y, high_y, low_z, high_z, inv_span, pad1;
};

struct GpuFloorMeta {
    int floor_index;
    uint n_walls, n_obs, flags;
    int up_ramp, down_ramp;
    float base_z, combo_crash_speed;
    float min_x, max_x, min_y, max_y;
    float spawn_x, spawn_y, spawn_yaw, inv_cell_x;
    float inv_cell_y, pad0, pad1, pad2;
};

struct GpuTowerData {
    GpuFloorMeta floors[kGpuMaxFloors];
    GpuWall walls[kGpuMaxFloors * kGpuMaxWallsPerFloor];
    GpuObstacle obstacles[kGpuMaxFloors * kGpuMaxObsPerFloor];
    uint bounds[kGpuMaxFloors][4][100][2];
    ushort pillar_offsets[kGpuMaxFloors * (kGpuGridCells + 1u)];
    uint pillars[kGpuMaxFloors][2];
    ushort grid_pil_indices[kGpuMaxFloors * kGpuMaxGridIndices];
    GpuRamp ramps[kGpuMaxRamps];
    int level_to_floor[8];
};

struct GpuTireParams {
    float mu, mu_long_scale, shape_c, shape_e;
    float magic_b, kappa_peak, tan_alpha_peak, nominal_load;
    float load_sensitivity, mu_load_floor, mu_load_ceil, peak_slip_load_gain;
    float relax_length_y, pneumatic_trail, v_low, pad;
};

struct GpuSimConfig {
    float mass, yaw_inertia, wheelbase, cg_to_front;
    float cg_height, track_front, track_rear, front_roll_share;
    float rc_height_front, rc_height_rear, roll_omega, roll_zeta;
    float pitch_omega, pitch_zeta, wheel_radius, front_wheel_inertia;
    float rear_wheel_inertia, max_steer, steer_rate, ackermann_factor;
    float caster_trail, high_speed_steer_scale, countersteer_assist, stability_assist;
    float brake_front_nm, brake_rear_nm, handbrake_nm, drag_coeff;
    float rolling_resistance, half_length, half_width, box_center_x;

    GpuTireParams tire_front;
    GpuTireParams tire_rear;

    float idle_rpm, launch_rpm, redline_rpm, limiter_rpm;
    float limiter_cut_time, limiter_cut_scale, limiter_full_cut_rpm, upshift_rpm;
    float downshift_rpm, shift_time, engine_inertia, clutch_torque_nm;
    float engine_brake_nm, free_rev_drag_nm, free_rev_drag_per_rpm, drivetrain_efficiency;
    float boost_spool_low, boost_spool_high, boost_bov_tau, reverse_gear;
    float final_drive;
    float gears[5];
    float curve_rpm[10];
    float curve_nm[10];
    float curve_na_nm[10];
    uint engine_map;
    uint abs_enabled;

    uint diff_type;
    float diff_preload_nm, diff_accel_lock, diff_decel_lock, diff_torsen_tbr, diff_norm_obs;

    float sh_steer_wind_rate, sh_steer_return_rate, sh_steer_ema_alpha;
    float sh_throttle_on_rate, sh_throttle_off_rate, sh_brake_on_rate, sh_brake_off_rate;
    float sh_pedal_ema_alpha, sh_pedal_deadband, sh_handbrake_min_on, sh_handbrake_min_off;
    float sh_camera_rate, sh_camera_ema_alpha;

    uint camera_mode, manual_transmission, allow_shift, allow_cam_switch;
    uint train_mode, use_curriculum, use_plr, allow_jitter;
    uint skidpad_stage, n_envs, horizon;
    int max_steps;
    float jitter_pos, jitter_yaw, gamma, gae_lambda;
    float plr_probs[7];
    uint layout_count, descent_reward, descent_curriculum, drift_style;
};

struct GpuEnvState {
    float pos_x, pos_y, yaw, vel_x;
    float vel_y, yaw_rate, steer_angle, front_steer[2];
    float wheel_omega[4];
    float wheel_angle[4];
    float load[4];
    float slip_ratio[4];
    float slip_angle[4];
    float utilization[4];
    float combined_slip[4];
    float tire_deflection_y[4];
    float accel_long, accel_lat, accel_long_rate, accel_lat_rate;
    float inst_accel_lat, sat_nm, engine_rpm, clutch_rpm;
    float boost, clutch_engage, diff_lock_nm, limiter_cut_timer;
    float throttle, brake, handbrake, shift_timer;
    float pos_z, road_pitch, road_roll, last_impact;
    int gear, manual, floor_index, ramp_index;
    int layout_id;
    int pad_car0, pad_car1, pad_car2;

    float sh_in_throttle, sh_in_brake, sh_in_steer, sh_in_handbrake;
    float sh_in_clutch;
    int sh_in_analog_steer, pad_shi0, pad_shi1;

    float sc_combo, sc_multiplier, sc_total, sc_best_combo;
    float sc_drift_time, sc_idle_time, sc_angle_deg, sc_circle_penalty_rate;
    float sc_same_dir_turn_rad, sc_same_dir_drift_time, sc_zigzag_heat, sc_stale_heat;
    float sc_last_track_x, sc_last_track_y, sc_same_pillar_time, sc_pillar_away_time;
    float sc_trail_sample_timer;
    int sc_links, sc_floor_changes, sc_rapid_flips;
    int sc_turn_sign, sc_last_floor, sc_last_pillar_id, sc_flags;
    uint sc_visited_mask, sc_trail_head, sc_trail_count, layout_idx;
    float sc_floor_cooldown[7];
    float sc_pad_cd;

    float cam_pos_x, cam_pos_y, cam_pos_z, cam_fov;
    float cam_look_x, cam_look_y, cam_look_z, cam_shake;
    float cam_time, cam_orbit_angle, cam_look_yaw, cam_look_yaw_target;
    float cam_zoom, cam_zoom_target;
    uint cam_mode, cam_snap;

    float aish_steer_goal, aish_steer_out, aish_throttle, aish_brake;
    float aish_gas_ema, aish_brake_ema, aish_gas_cmd, aish_brake_cmd;
    float aish_cam_goal_x, aish_cam_goal_y, aish_cam_x, aish_cam_y;
    float aish_hb_on, aish_hb_off;
    uint aish_hb, adp_flags;

    int pad_lx, pad_rt, pad_lt, pad_rx;
    int pad_ry;
    uint pad_btns;
    int shift_cooldown, cam_cooldown;

    int trans_synced, step_count, stall_steps, clutch_hold_steps;
    int hb_hold_steps, cruise_steps, start_level_idx, entered_ramp_ep;
    uint ep_visited_mask, rng_s0, rng_s1;
    float prev_shaped_steer;
    float pk_x[4];
    float pk_y[4];
    uint pk_collected_mask;
    int pk_total;
    int pk_collected;
    int sc_floors_cleared;
    uint pk_seed;
    uint pk_visit_nonce;
    int sc_early_ramps;
    uint pk_flags;
    int recovery_steps;
    float recovery_x, recovery_y;
};

struct GpuTrailRing {
    float x[32];
    float y[32];
    int floor[32];
};

struct GpuStepRuntime {
    uint step_t;
    uint is_last;
    uint step_seed;
    uint sample_mode;
    uint obs_row_offset;
    uint collect_obs_stats;
    uint disable_auto_reset;
    uint pad0;
};

struct GpuPpoActionSim {
    float z[5];
    float log_prob;
    uchar btn_a;
    uchar btn_x;
    uchar shift_cat;
    uchar btn_y;
    uint pad;
};

// ---------------- Math & PRNG Helpers ----------------
inline uint sim_rng_u32(thread uint& s0, thread uint& s1) {
    // Xoshiro-like / LCG-hash mix (pure 32-bit, fast on Apple GPU ALUs)
    s0 = s0 * 1664525u + 1013904223u;
    s1 ^= s1 << 13u;
    s1 ^= s1 >> 17u;
    s1 ^= s1 << 5u;
    uint x = s0 ^ s1;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    return x;
}

inline float sim_rng_u01(thread uint& s0, thread uint& s1) {
    return (float(sim_rng_u32(s0, s1) >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

inline float sim_rng_normal(thread uint& s0, thread uint& s1) {
    float u1 = max(sim_rng_u01(s0, s1), 1e-7f);
    float u2 = sim_rng_u01(s0, s1);
    return sqrt(-2.0f * log(u1)) * cos(kTau * u2);
}

inline float clamp01(float v) { return clamp(v, 0.0f, 1.0f); }
inline float safe_clamp(float v, float lo, float hi) { return isfinite(v) ? clamp(v, lo, hi) : 0.0f; }
inline float approach_f(float v, float target, float max_d) {
    return (v < target) ? min(v + max_d, target) : max(v - max_d, target);
}
inline float wrap_angle(float a) {
    if (a > -kPi && a <= kPi) return a;
    if (!isfinite(a)) return 0.0f;
    a = fmod(a + kPi, kTau);
    if (a < 0.0f) a += kTau;
    a -= kPi;
    if (a <= -kPi) a += kTau;
    return a;
}
inline float sigmoid_s(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
}
inline float softplus_s(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}
inline float cross2(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }
inline float2 perp2(float2 v) { return float2(-v.y, v.x); }
inline float2 cross_w(float w, float2 r) { return float2(-w * r.y, w * r.x); }
inline float2 rot2(float2 v, float ang) {
    float c = cos(ang), s = sin(ang);
    return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}
inline float3 rotz3(float3 v, float rad) {
    if (rad == 0.0f) return v;
    float c = cos(rad), s = sin(rad);
    return float3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}
inline float3 norm3_s(float3 v) {
    float l = length(v);
    return (l > 1e-8f) ? (v / l) : float3(1.0f, 0.0f, 0.0f);
}
inline int quant_signed(float v) {
    float c = isfinite(v) ? clamp(v, -1.0f, 1.0f) : 0.0f;
    return int(rint(c * kAxisMax));
}
inline int quant_trigger(float v) {
    float c = isfinite(v) ? clamp(v, 0.0f, 1.0f) : 0.0f;
    return int(rint(c * kAxisMax));
}
inline float apply_dz(float v, float dz) {
    if (!isfinite(v) || fabs(v) < dz) return 0.0f;
    return (v - copysign(dz, v)) / (1.0f - dz);
}

inline int active_floor_slot(thread const GpuEnvState& e) {
    return (e.layout_id == 7) ? 7 : clamp(e.floor_index, 0, 6);
}
inline bool is_tower_connected(thread const GpuEnvState& e) {
    return e.layout_id != 7;
}
inline float body_slip_angle_s(float2 vel, float yaw) {
    float spd = length(vel);
    if (!(spd > 0.5f)) return 0.0f;
    float cy = cos(yaw), sy = sin(yaw);
    float vx = cy * vel.x + sy * vel.y;
    float vy = -sy * vel.x + cy * vel.y;
    return atan2(vy, vx);
}

// ---------------- Ramp & Surface Helpers ----------------
inline float ramp_progress(constant GpuRamp& r, float y) {
    return (y - r.low_y) * r.inv_span;
}
inline void ramp_sample(constant GpuRamp& r, float y, thread float& z_out, thread float& dz_dy_out) {
    float t = (y - r.low_y) * r.inv_span;
    if (t <= 0.0f) { z_out = r.low_z; dz_dy_out = 0.0f; return; }
    if (t >= 1.0f) { z_out = r.high_z; dz_dy_out = 0.0f; return; }
    const float e = 0.125f;
    const float sm = 1.0f / (1.0f - e);
    float s, ds_dt;
    if (t < e) {
        s = 0.5f * sm * t * t / e;
        ds_dt = sm * (t / e);
    } else if (t <= 1.0f - e) {
        s = 0.5f * sm * e + sm * (t - e);
        ds_dt = sm;
    } else {
        float u = 1.0f - t;
        s = 1.0f - 0.5f * sm * u * u / e;
        ds_dt = sm * (u / e);
    }
    float dz = r.high_z - r.low_z;
    z_out = r.low_z + dz * s;
    dz_dy_out = dz * ds_dt * r.inv_span;
}
inline bool ramp_contains_xy(constant GpuRamp& r, float2 p) {
    float ylo = min(r.low_y, r.high_y), yhi = max(r.low_y, r.high_y);
    return p.x >= r.min_x && p.x <= r.max_x && p.y >= ylo && p.y <= yhi;
}
inline void sync_surface_gpu(thread GpuEnvState& e, constant GpuTowerData& tw) {
    if (!is_tower_connected(e)) {
        e.pos_z = tw.floors[7].base_z;
        e.road_pitch = 0.0f;
        e.road_roll = 0.0f;
        return;
    }
    float z = tw.floors[clamp(e.floor_index, 0, 6)].base_z;
    float dz_dy = 0.0f;
    if (e.ramp_index >= 0 && e.ramp_index < int(kGpuMaxRamps)) {
        ramp_sample(tw.ramps[e.ramp_index], e.pos_y, z, dz_dy);
    }
    e.pos_z = z;
    float cy = cos(e.yaw), sy = sin(e.yaw);
    e.road_pitch = atan(dz_dy * sy);
    e.road_roll = atan(dz_dy * cy);
}
inline void advance_surface_mode_gpu(float2 pos, bool connected, constant GpuTowerData& tw,
                                     thread int& fl_idx, thread int& rmp_idx) {
    if (!connected) return;
    if (rmp_idx < 0) {
        int fl = clamp(fl_idx, 0, 6);
        int up_r = tw.floors[fl].up_ramp;
        if (up_r >= 0) {
            constant GpuRamp& r = tw.ramps[up_r];
            if (ramp_contains_xy(r, pos) && ramp_progress(r, pos.y) < 0.5f) {
                rmp_idx = up_r;
                return;
            }
        }
        int dn_r = tw.floors[fl].down_ramp;
        if (dn_r >= 0) {
            constant GpuRamp& r = tw.ramps[dn_r];
            if (ramp_contains_xy(r, pos) && ramp_progress(r, pos.y) > 0.5f) {
                rmp_idx = dn_r;
                return;
            }
        }
    } else if (rmp_idx < int(kGpuMaxRamps)) {
        constant GpuRamp& r = tw.ramps[rmp_idx];
        float prog = ramp_progress(r, pos.y);
        if (prog >= 1.0f) { fl_idx = r.upper_floor; rmp_idx = -1; }
        else if (prog <= 0.0f) { fl_idx = r.lower_floor; rmp_idx = -1; }
    }
}

// ---------------- B2F Surface Grip (Hardware Bilinear Texture LUT) ----------------
// Pre-baked once on CPU from exact IEEE-754 FP64 surface_grip_at(x, y) over [-50,50]x[-44,44].
// Eliminates 4-octave Perlin fBM ALU loops and warp divergence across all 7 floors (~1 cycle TMU).
inline float surface_grip_at_gpu(float2 pt, texture2d<float, access::sample> grip_tex) {
    constexpr sampler kGripSamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = float2((pt.x + 50.0f) * 0.01f, (pt.y + 44.0f) * (1.0f / 88.0f));
    return grip_tex.sample(kGripSamp, uv).x;
}

// ---------------- OBB Collision & Box2D Contact Impulse ----------------
struct GpuContact {
    bool hit;
    float2 normal;
    float depth;
    float2 point;
};

struct GpuObb {
    float2 center;
    float2 half_ext;
    float2 ax;
    float2 ay;
};

inline GpuObb make_car_obb(float2 pos, float yaw, constant GpuSimConfig& cfg) {
    float c = cos(yaw), s = sin(yaw);
    GpuObb b;
    b.center = pos + float2(c * cfg.box_center_x, s * cfg.box_center_x);
    b.half_ext = float2(cfg.half_length, cfg.half_width);
    b.ax = float2(c, s);
    b.ay = float2(-s, c);
    return b;
}

inline int clip_seg_plane(float2 p0, float2 p1, float2 n, float max_d, thread float2 out[2]) {
    float d0 = dot(p0, n) - max_d;
    float d1 = dot(p1, n) - max_d;
    int cnt = 0;
    if (d0 <= 0.0f) out[cnt++] = p0;
    if (d1 <= 0.0f) out[cnt++] = p1;
    if ((d0 < 0.0f && d1 > 0.0f) || (d0 > 0.0f && d1 < 0.0f)) {
        float t = clamp(d0 / (d0 - d1), 0.0f, 1.0f);
        out[cnt++] = mix(p0, p1, t);
    }
    return cnt;
}

inline float2 clipped_contact_pt(GpuObb ref_b, float2 ref_n, GpuObb inc_b) {
    bool use_x = fabs(dot(ref_n, ref_b.ax)) > 0.5f;
    float ref_ext = use_x ? ref_b.half_ext.x : ref_b.half_ext.y;
    float2 side_ax = use_x ? ref_b.ay : ref_b.ax;
    float side_ext = use_x ? ref_b.half_ext.y : ref_b.half_ext.x;
    float ref_plane = dot(ref_b.center, ref_n) + ref_ext;
    float side_ctr = dot(ref_b.center, side_ax);

    float d0 = dot(inc_b.ax, -ref_n);
    float d1 = dot(inc_b.ay, -ref_n);
    float2 fc, fh;
    if (fabs(d0) >= fabs(d1)) {
        float2 in_n = (d0 >= 0.0f) ? inc_b.ax : -inc_b.ax;
        fc = inc_b.center + in_n * inc_b.half_ext.x;
        fh = inc_b.ay * inc_b.half_ext.y;
    } else {
        float2 in_n = (d1 >= 0.0f) ? inc_b.ay : -inc_b.ay;
        fc = inc_b.center + in_n * inc_b.half_ext.y;
        fh = inc_b.ax * inc_b.half_ext.x;
    }
    float2 c1[2];
    int n1 = clip_seg_plane(fc - fh, fc + fh, side_ax, side_ctr + side_ext, c1);
    if (n1 < 2) return (n1 == 1) ? c1[0] : fc;
    float2 c2[2];
    int n2 = clip_seg_plane(c1[0], c1[1], -side_ax, -side_ctr + side_ext, c2);
    if (n2 == 0) return fc;
    if (n2 == 1) return c2[0];
    float2 sum = float2(0.0f);
    int kept = 0;
    for (int i = 0; i < n2; ++i) {
        if (dot(c2[i], ref_n) <= ref_plane + 1e-5f) {
            sum += c2[i];
            ++kept;
        }
    }
    if (kept > 0) return sum / float(kept);
    return (dot(c2[0], ref_n) <= dot(c2[1], ref_n)) ? c2[0] : c2[1];
}

inline GpuContact collide_obb_obb_gpu(GpuObb car, constant GpuObstacle& obs) {
    GpuContact c;
    c.hit = false;
    c.normal = float2(0.0f);
    c.depth = 0.0f;
    c.point = float2(0.0f);

    float2 d = car.center - float2(obs.cx, obs.cy);
    float reach = car.half_ext.x + car.half_ext.y + obs.hx + obs.hy;
    if (fabs(d.x) > reach || fabs(d.y) > reach) return c;
    float br = length(car.half_ext) + length(float2(obs.hx, obs.hy));
    if (dot(d, d) > br * br) return c;

    GpuObb ob;
    ob.center = float2(obs.cx, obs.cy);
    ob.half_ext = float2(obs.hx, obs.hy);
    ob.ax = float2(obs.cos_a, obs.sin_a);
    ob.ay = float2(-obs.sin_a, obs.cos_a);

    float2 c_ex = car.ax * car.half_ext.x, c_ey = car.ay * car.half_ext.y;
    float2 cp[4] = {car.center + c_ex + c_ey, car.center - c_ex + c_ey,
                    car.center - c_ex - c_ey, car.center + c_ex - c_ey};
    float2 o_ex = ob.ax * ob.half_ext.x, o_ey = ob.ay * ob.half_ext.y;
    float2 op[4] = {ob.center + o_ex + o_ey, ob.center - o_ex + o_ey,
                    ob.center - o_ex - o_ey, ob.center + o_ex - o_ey};
    float2 axes[4] = {ob.ax, ob.ay, car.ax, car.ay};

    float best_d = 1e30f;
    float2 best_ax = float2(1.0f, 0.0f);
    int best_i = 0;
    for (int i = 0; i < 4; ++i) {
        float2 ax = axes[i];
        float alo = 1e30f, ahi = -1e30f, blo = 1e30f, bhi = -1e30f;
        for (int k = 0; k < 4; ++k) {
            float pa = dot(cp[k], ax);
            alo = min(alo, pa); ahi = max(ahi, pa);
            float pb = dot(op[k], ax);
            blo = min(blo, pb); bhi = max(bhi, pb);
        }
        float pneg = ahi - blo;
        float ppos = bhi - alo;
        if (pneg <= 0.0f || ppos <= 0.0f) return c;
        bool pos_dir = (ppos < pneg) || (ppos == pneg && dot(ax, d) >= 0.0f);
        float dep = pos_dir ? ppos : pneg;
        if (dep < best_d) {
            best_d = dep;
            best_ax = pos_dir ? ax : -ax;
            best_i = i;
        }
    }
    c.hit = true;
    c.depth = best_d;
    c.normal = best_ax;
    c.point = (best_i < 2) ? clipped_contact_pt(ob, c.normal, car)
                           : clipped_contact_pt(car, -c.normal, ob);
    return c;
}

inline GpuContact collide_obb_wall_gpu(GpuObb car, float2 wn, float woff) {
    GpuContact c;
    c.hit = false;
    c.normal = float2(0.0f);
    c.depth = 0.0f;
    c.point = float2(0.0f);
    float reach = car.half_ext.x + car.half_ext.y;
    if (dot(wn, car.center) - woff > reach) return c;

    float2 ex = car.ax * car.half_ext.x, ey = car.ay * car.half_ext.y;
    float2 pts[4] = {car.center + ex + ey, car.center - ex + ey,
                     car.center - ex - ey, car.center + ex - ey};
    float min_d = 1e30f;
    float ds[4];
    for (int k = 0; k < 4; ++k) {
        ds[k] = dot(wn, pts[k]) - woff;
        min_d = min(min_d, ds[k]);
    }
    if (min_d >= 0.0f) return c;
    float2 sum = float2(0.0f);
    int cnt = 0;
    for (int k = 0; k < 4; ++k) {
        if (fabs(ds[k] - min_d) <= 0.02f) { sum += pts[k]; ++cnt; }
    }
    c.hit = true;
    c.depth = -min_d;
    c.normal = wn;
    c.point = (cnt > 0) ? (sum / float(cnt)) : pts[0];
    return c;
}

// Intersect four conservative half-plane masks. One bit per obstacle, in original
// order, so a sweep never visits the same diagonal wall twice or changes a tie.
inline uint2 nearby_gpu(GpuObb car, int slot, float margin, constant GpuTowerData& tw) {
    float2 reach = fabs(car.ax) * car.half_ext.x + fabs(car.ay) * car.half_ext.y + margin;
    int2 lo = int2(clamp(car.center - reach + 50.0f, 0.0f, 99.0f));
    int2 hi = int2(clamp(car.center + reach + 50.0f, 0.0f, 99.0f));
    constant auto& mask = tw.bounds[slot];
    return uint2(mask[0][hi.x][0], mask[0][hi.x][1]) & uint2(mask[1][lo.x][0], mask[1][lo.x][1]) &
           uint2(mask[2][hi.y][0], mask[2][hi.y][1]) & uint2(mask[3][lo.y][0], mask[3][lo.y][1]);
}

inline uint pop_candidate(thread uint2& bits) {
    uint word = bits.x == 0u ? 1u : 0u;
    uint i = ctz(bits[word]);
    bits[word] &= bits[word] - 1u;
    return word * 32u + i;
}

inline GpuContact probe_contact_gpu(GpuObb car, int floor_slot, int ramp_idx, bool connected,
                                    constant GpuTowerData& tw) {
    GpuContact best;
    best.hit = false;
    best.normal = float2(0.0f);
    best.depth = 0.0f;
    best.point = float2(0.0f);

    if (connected && ramp_idx >= 0 && ramp_idx < int(kGpuMaxRamps)) {
        constant GpuRamp& r = tw.ramps[ramp_idx];
        GpuContact c0 = collide_obb_wall_gpu(car, float2(1.0f, 0.0f), r.min_x);
        if (c0.hit) best = c0;
        GpuContact c1 = collide_obb_wall_gpu(car, float2(-1.0f, 0.0f), -r.max_x);
        if (c1.hit && (!best.hit || c1.depth > best.depth)) best = c1;
        return best;
    }

    constant GpuFloorMeta& fl = tw.floors[floor_slot];
    uint w_base = uint(floor_slot) * kGpuMaxWallsPerFloor;
    for (uint wi = 0; wi < fl.n_walls; ++wi) {
        constant GpuWall& w = tw.walls[w_base + wi];
        GpuContact c = collide_obb_wall_gpu(car, float2(w.nx, w.ny), w.offset);
        if (c.hit && (!best.hit || c.depth > best.depth)) best = c;
    }
    if (fl.n_obs == 0u) return best;

    uint o_base = uint(floor_slot) * kGpuMaxObsPerFloor;
    // Match deepest_contact's grid tie break. An obstacle wins against a
    // boundary at equal depth, then the first obstacle in index order wins.
    bool boundary = (fl.flags & 8u) != 0u;
    uint2 bits = nearby_gpu(car, floor_slot, 0.0f, tw);
    while (any(bits != 0u)) {
        uint oi = pop_candidate(bits);
        GpuContact c = collide_obb_obb_gpu(car, tw.obstacles[o_base + oi]);
        if (c.hit && (!best.hit || c.depth > best.depth || (boundary && c.depth == best.depth))) {
            best = c;
            boundary = false;
        }
    }
    return best;
}

inline float point_obs_dist(float2 p, constant GpuObstacle& b) {
    float2 d = p - float2(b.cx, b.cy);
    float2 l = ((b.flags & kGpuObsFlagRotated) != 0u)
                   ? float2(b.cos_a * d.x + b.sin_a * d.y, -b.sin_a * d.x + b.cos_a * d.y)
                   : d;
    float dx = max(fabs(l.x) - b.hx, 0.0f);
    float dy = max(fabs(l.y) - b.hy, 0.0f);
    return sqrt(dx * dx + dy * dy);
}

inline void pillar_clearance_gpu(GpuObb car, int floor_slot, float within, constant GpuTowerData& tw,
                                 thread float& out_gap, thread int& out_pid) {
    out_gap = 1e30f;
    out_pid = -1;
    constant GpuFloorMeta& fl = tw.floors[floor_slot];
    uint2 bits = nearby_gpu(car, floor_slot, within, tw) &
                 uint2(tw.pillars[floor_slot][0], tw.pillars[floor_slot][1]);
    uint o_base = uint(floor_slot) * kGpuMaxObsPerFloor;
    bool have_pts = false;
    float2 cp[4];
    while (any(bits != 0u)) {
        uint oi = pop_candidate(bits);
        constant GpuObstacle& o = tw.obstacles[o_base + oi];
        int pid = fl.floor_index * 1024 + int(oi);
        if (collide_obb_obb_gpu(car, o).hit) {
            out_gap = 0.0f;
            out_pid = pid;
            return;
        }
        if (!have_pts) {
            float2 ex = car.ax * car.half_ext.x, ey = car.ay * car.half_ext.y;
            cp[0] = car.center + ex + ey; cp[1] = car.center - ex + ey;
            cp[2] = car.center - ex - ey; cp[3] = car.center + ex - ey;
            have_pts = true;
        }
        float dist_o = 1e30f;
        for (int i = 0; i < 4; ++i) dist_o = min(dist_o, point_obs_dist(cp[i], o));
        float2 oex = float2(o.cos_a * o.hx, o.sin_a * o.hx);
        float2 oey = float2(-o.sin_a * o.hy, o.cos_a * o.hy);
        float2 oc = float2(o.cx, o.cy);
        float2 op[4] = {oc + oex + oey, oc - oex + oey, oc - oex - oey, oc + oex - oey};
        for (int i = 0; i < 4; ++i) {
            float2 dd = op[i] - car.center;
            float lx = dot(dd, car.ax);
            float ly = dot(dd, car.ay);
            float dx = max(fabs(lx) - car.half_ext.x, 0.0f);
            float dy = max(fabs(ly) - car.half_ext.y, 0.0f);
            dist_o = min(dist_o, sqrt(dx * dx + dy * dy));
        }
        if (dist_o < out_gap || (dist_o == out_gap && pid < out_pid)) {
            out_gap = dist_o;
            out_pid = pid;
        }
    }
}

// ---------------- Vehicle Physics (240 Hz Exact RX-7 FD3S) ----------------
inline float gear_ratio_gpu(constant GpuSimConfig& cfg, int g) {
    if (g < 0) return -cfg.reverse_gear * cfg.final_drive;
    if (g == 0) return 0.0f;
    return cfg.gears[clamp(g, 1, 5) - 1] * cfg.final_drive;
}

inline float2 wheel_offset_gpu(constant GpuSimConfig& cfg, int w) {
    float x = (w < 2) ? cfg.cg_to_front : -(cfg.wheelbase - cfg.cg_to_front);
    float tr = (w < 2) ? cfg.track_front : cfg.track_rear;
    float y = ((w & 1) == 0) ? (0.5f * tr) : (-0.5f * tr);
    return float2(x, y);
}

inline float solve_wheel_1(float w0, float inertia, float r, float td, float tb,
                           float k, float vx, float denom, float dt) {
    float sum_kv = k * vx / denom;
    float sum_k = k / denom;
    float h = dt * r * r * sum_k / inertia;
    float free_w = (w0 + (dt / inertia) * (td + r * sum_kv)) / (1.0f + h);
    float brk_dw = dt * max(tb, 0.0f) / (inertia * (1.0f + h));
    if (free_w > 0.0f) return max(0.0f, free_w - brk_dw);
    if (free_w < 0.0f) return min(0.0f, free_w + brk_dw);
    return 0.0f;
}

inline float solve_wheel_2(float w0, float inertia, float r, float td, float tb,
                           float kl, float vxl, float dl, float kr, float vxr, float dr, float dt) {
    float sum_kv = kl * vxl / dl + kr * vxr / dr;
    float sum_k = kl / dl + kr / dr;
    float h = dt * r * r * sum_k / inertia;
    float free_w = (w0 + (dt / inertia) * (td + r * sum_kv)) / (1.0f + h);
    float brk_dw = dt * max(tb, 0.0f) / (inertia * (1.0f + h));
    if (free_w > 0.0f) return max(0.0f, free_w - brk_dw);
    if (free_w < 0.0f) return min(0.0f, free_w + brk_dw);
    return 0.0f;
}

inline float2 solve_rear_pair_gpu(float wl0, float wr0, float iw, float iref, float r,
                                  float tl, float tr, float brk,
                                  float kl, float vxl, float dl, float kr, float vxr, float dr, float dt) {
    float md = iw + 0.25f * iref;
    float mo = 0.25f * iref;
    float hl = dt * r * r * kl / dl;
    float hr = dt * r * r * kr / dr;
    float a = md + hl, d = md + hr, b = mo;
    float det = a * d - b * b;
    if (!(det > 1e-12f)) return float2(0.0f);
    float rl = md * wl0 + mo * wr0 + dt * (tl + r * kl * vxl / dl);
    float rr = mo * wl0 + md * wr0 + dt * (tr + r * kr * vxr / dr);
    float wl = (d * rl - b * rr) / det;
    float wr = (-b * rl + a * rr) / det;
    float bp = max(brk, 0.0f);
    if (bp > 0.0f) {
        float dwl = dt * bp / a, dwr = dt * bp / d;
        if (wl > 0.0f) wl = max(0.0f, wl - dwl);
        else if (wl < 0.0f) wl = min(0.0f, wl + dwl);
        if (wr > 0.0f) wr = max(0.0f, wr - dwr);
        else if (wr < 0.0f) wr = min(0.0f, wr + dwr);
    }
    return float2(isfinite(wl) ? wl : 0.0f, isfinite(wr) ? wr : 0.0f);
}

inline float abs_floor_gpu(float w, float w_free, float vx, float denom, float kp, float wrad,
                           float brake, uint abs_en) {
    if (abs_en == 0u || brake <= 0.0f || fabs(vx) < 0.5f) return w;
    float lim = 1.10f * kp;
    float sgn = (vx > 0.0f) ? 1.0f : -1.0f;
    float w_abs = (vx - sgn * lim * denom) / wrad;
    if (sgn > 0.0f) return clamp(w, min(w_abs, w_free), w_free);
    return clamp(w, w_free, max(w_abs, w_free));
}

inline void step_vehicle_gpu(constant GpuSimConfig& cfg, thread GpuEnvState& s,
                             float in_thr, float in_brk, float in_hb, float in_cl, float in_st,
                             int in_shift, bool in_toggle_auto, float4 grip, float2 grade_accel) {
    float throttle = clamp01(in_thr);
    float brake = clamp01(in_brk);
    float handbrake = clamp01(in_hb);
    float clutch_in = clamp01(in_cl);
    float steer_in = clamp(in_st, -1.0f, 1.0f);

    float cy = cos(s.yaw), sy = sin(s.yaw);
    float2 vel = float2(s.vel_x, s.vel_y);
    float2 vl = float2(cy * vel.x + sy * vel.y, -sy * vel.x + cy * vel.y);
    float speed = length(vel);

    // Gearbox
    if (in_toggle_auto) s.manual = (s.manual != 0) ? 0 : 1;
    if (in_shift != 0 && s.shift_timer <= 0.0f) {
        s.manual = 1;
        int g = s.gear + (in_shift > 0 ? 1 : -1);
        if (g == 0) g = (in_shift > 0) ? 1 : (vl.x < 1.0f ? -1 : 1);
        g = clamp(g, -1, 5);
        if (g != s.gear) { s.gear = g; s.shift_timer = cfg.shift_time; }
    }
    if (s.manual == 0) {
        if (s.gear > 0 && brake > 0.1f && throttle < 0.05f && vl.x < 0.3f && speed < 0.6f) {
            s.gear = -1;
        } else if (s.gear < 0 && throttle > 0.1f && brake < 0.05f && vl.x > -0.3f && speed < 0.6f) {
            s.gear = 1;
        }
        if (s.gear < 0) { float tmp = throttle; throttle = brake; brake = tmp; }
    }

    float omega_axle = 0.5f * (s.wheel_omega[2] + s.wheel_omega[3]);
    float rear_slip = 0.5f * (fabs(s.slip_ratio[2]) + fabs(s.slip_ratio[3]));
    float rear_comb = 0.5f * (s.combined_slip[2] + s.combined_slip[3]);
    float beta = (speed > 0.5f) ? atan2(vl.y, vl.x) : 0.0f;
    if (s.manual == 0 && s.gear > 0 && s.shift_timer <= 0.0f) {
        float sr = omega_axle * gear_ratio_gpu(cfg, s.gear) * kRadPerSecToRpm;
        bool steady = (rear_slip < 0.3f && rear_comb < 1.15f && fabs(beta) < 0.15f && s.limiter_cut_timer <= 0.0f);
        if (s.gear < 5 && sr > cfg.upshift_rpm && steady) {
            s.gear += 1;
            s.shift_timer = cfg.shift_time;
        } else if (s.gear > 1 && sr < cfg.downshift_rpm) {
            float lower = omega_axle * gear_ratio_gpu(cfg, s.gear - 1) * kRadPerSecToRpm;
            if (lower < cfg.upshift_rpm - 900.0f) {
                s.gear -= 1;
                s.shift_timer = cfg.shift_time;
            }
        }
    }

    // Engine & Twin Turbo
    float ratio = gear_ratio_gpu(cfg, s.gear);
    float shaft_rpm = omega_axle * ratio * kRadPerSecToRpm;
    float hb_t = clamp01((handbrake - 0.10f) / 0.20f);
    float hb_eng = 1.0f - hb_t * hb_t * (3.0f - 2.0f * hb_t);
    float ped_eng = (s.shift_timer > 0.0f) ? 0.0f : hb_eng * (1.0f - clutch_in);

    float auto_eng = 1.0f;
    if (throttle <= 0.05f) {
        auto_eng = clamp01((shaft_rpm - (cfg.idle_rpm - 150.0f)) / 500.0f);
    } else if (shaft_rpm < 2200.0f) {
        float rt = clamp01((s.engine_rpm - 1500.0f) / max(cfg.launch_rpm - 1500.0f, 500.0f));
        auto_eng = max(rt * rt, clamp01((shaft_rpm - 600.0f) / 1600.0f));
    }
    float targ_eng = ped_eng * auto_eng;
    s.clutch_engage = (targ_eng < s.clutch_engage)
                          ? targ_eng
                          : approach_f(s.clutch_engage, targ_eng, 16.0f * kDt);

    float sp_r = clamp01((s.engine_rpm - 1200.0f) / 1400.0f);
    float base_env = sp_r * sp_r * (3.0f - 2.0f * sp_r);
    float d45 = (s.engine_rpm - 4500.0f) / 360.0f;
    float seq_dip = 1.0f - 0.13f * exp(-d45 * d45);
    float boost_targ = (s.shift_timer > 0.0f) ? 0.0f : clamp01(throttle / 0.65f) * base_env * seq_dip;
    float tau_sp = mix(cfg.boost_spool_low, cfg.boost_spool_high, clamp01((s.engine_rpm - 2200.0f) / 3000.0f));
    float tau_b = (boost_targ > s.boost) ? tau_sp : cfg.boost_bov_tau;
    s.boost = clamp01(boost_targ + (s.boost - boost_targ) * exp(-kDt / max(tau_b, 1e-4f)));

    bool full_cut = (s.engine_rpm >= cfg.limiter_rpm + max(cfg.limiter_full_cut_rpm, 0.0f));
    if (full_cut) s.limiter_cut_timer = max(s.limiter_cut_timer, max(cfg.limiter_cut_time, kDt));
    else if (s.limiter_cut_timer > 0.0f) s.limiter_cut_timer = max(0.0f, s.limiter_cut_timer - kDt);
    else if (s.engine_rpm >= cfg.limiter_rpm) s.limiter_cut_timer = max(cfg.limiter_cut_time, kDt);

    float t_na = cfg.curve_na_nm[0], t_wot = cfg.curve_nm[0];
    if (s.engine_rpm >= cfg.curve_rpm[9]) {
        t_na = cfg.curve_na_nm[9]; t_wot = cfg.curve_nm[9];
    } else if (s.engine_rpm > cfg.curve_rpm[0]) {
        // Uniform 1000 RPM grid [0..9000]
        int idx = clamp(int(s.engine_rpm * 0.001f), 0, 8);
        float tt = (s.engine_rpm - cfg.curve_rpm[idx]) / (cfg.curve_rpm[idx + 1] - cfg.curve_rpm[idx]);
        t_na = mix(cfg.curve_na_nm[idx], cfg.curve_na_nm[idx + 1], tt);
        t_wot = mix(cfg.curve_nm[idx], cfg.curve_nm[idx + 1], tt);
    }
    float t_full = t_na + s.boost * max(0.0f, t_wot - t_na);
    float eng_tq = 0.0f, closed_drag = 0.0f;
    bool shifting = (s.shift_timer > 0.0f);
    if (shifting) {
        s.shift_timer = max(0.0f, s.shift_timer - kDt);
        closed_drag = 0.45f * cfg.engine_brake_nm * (s.engine_rpm / cfg.redline_rpm);
        eng_tq = -closed_drag;
    } else {
        float cs = full_cut ? 0.0f : ((s.limiter_cut_timer > 0.0f) ? cfg.limiter_cut_scale : 1.0f);
        eng_tq = t_full * throttle * cs;
        if (s.engine_rpm > cfg.idle_rpm + 250.0f) {
            float ds = full_cut ? max(0.6f, 1.0f - throttle) : (1.0f - throttle);
            closed_drag = cfg.engine_brake_nm * ds * (s.engine_rpm / cfg.redline_rpm);
            eng_tq -= closed_drag;
        }
    }

    // Dynamic Wheel Loads
    {
        float total = cfg.mass * kGravity;
        float L = cfg.wheelbase, a = cfg.cg_to_front, b = L - a;
        float f_st = 0.5f * total * b / L, r_st = 0.5f * total * a / L;
        float max_a = 4.0f * kGravity;
        float ax = clamp(s.accel_long, -max_a, max_a);
        float ays = clamp(s.accel_lat, -max_a, max_a);
        float ayi = clamp(s.inst_accel_lat, -max_a, max_a);
        float d_long = cfg.mass * ax * cfg.cg_height / L;
        float hrcf = clamp(cfg.rc_height_front, 0.0f, cfg.cg_height);
        float hrcr = clamp(cfg.rc_height_rear, 0.0f, cfg.cg_height);
        float h_arm = max(0.0f, cfg.cg_height - ((b / L) * hrcf + (a / L) * hrcr));
        float df = (cfg.mass * (b / L) * ayi * hrcf + cfg.front_roll_share * cfg.mass * ays * h_arm) / cfg.track_front;
        float dr = (cfg.mass * (a / L) * ayi * hrcr + (1.0f - cfg.front_roll_share) * cfg.mass * ays * h_arm) / cfg.track_rear;
        float l0 = max(0.0f, f_st - 0.5f * d_long - df);
        float l1 = max(0.0f, f_st - 0.5f * d_long + df);
        float l2 = max(0.0f, r_st + 0.5f * d_long - dr);
        float l3 = max(0.0f, r_st + 0.5f * d_long + dr);
        float lsum = l0 + l1 + l2 + l3;
        if (lsum > 1e-6f) {
            float sc = total / lsum;
            s.load[0] = l0 * sc; s.load[1] = l1 * sc; s.load[2] = l2 * sc; s.load[3] = l3 * sc;
        } else {
            s.load[0] = f_st; s.load[1] = f_st; s.load[2] = r_st; s.load[3] = r_st;
        }
    }

    // Steering + SAT + Ackermann
    float st_sc = mix(1.0f, cfg.high_speed_steer_scale, clamp01((speed - 8.0f) / 27.0f));
    float st_targ = steer_in * cfg.max_steer * st_sc;
    float spdt = clamp01((speed - 1.5f) / 3.0f);
    float spd_g = spdt * spdt * (3.0f - 2.0f * spdt);
    float fwdt = clamp01((2.53f - fabs(beta)) / (2.53f - 1.83f));
    float fwd_g = (s.gear > 0) ? (fwdt * fwdt * (3.0f - 2.0f * fwdt)) : 0.0f;
    float stat_f = cfg.mass * kGravity * (cfg.wheelbase - cfg.cg_to_front) / cfg.wheelbase;
    float flr = (s.load[0] + s.load[1]) / max(stat_f, 1.0f);
    float fgrip = 0.5f * (grip.x + grip.y);
    float sat_w = clamp(0.75f + 0.25f * flr, 0.60f, 1.18f) * clamp(fgrip, 0.70f, 1.10f);
    st_targ = clamp(st_targ + cfg.countersteer_assist * sat_w * spd_g * fwd_g * beta, -cfg.max_steer, cfg.max_steer);
    s.steer_angle = approach_f(s.steer_angle, st_targ, cfg.steer_rate * kDt);

    float k_ack = clamp(cfg.ackermann_factor, 0.0f, 1.0f);
    if (k_ack > 1e-6f && fabs(s.steer_angle) > 1e-7f) {
        float td = tan(s.steer_angle);
        float hkt = 0.5f * k_ack * cfg.track_front;
        s.front_steer[0] = clamp(atan(cfg.wheelbase * td / max(0.25f * cfg.wheelbase, cfg.wheelbase - hkt * td)), -cfg.max_steer, cfg.max_steer);
        s.front_steer[1] = clamp(atan(cfg.wheelbase * td / max(0.25f * cfg.wheelbase, cfg.wheelbase + hkt * td)), -cfg.max_steer, cfg.max_steer);
    } else {
        s.front_steer[0] = s.steer_angle;
        s.front_steer[1] = s.steer_angle;
    }

    // Wheel kinematics & tire envelopes
    float2 v_wheel[4];
    float c_k[4], c_vx[4], c_den[4], rel_ta[4];
    float tp_max_fx[4], tp_max_fy[4], tp_tap[4];
    float cos_d[2] = {cos(s.front_steer[0]), cos(s.front_steer[1])};
    float sin_d[2] = {sin(s.front_steer[0]), sin(s.front_steer[1])};
    float grip_a[4] = {grip.x, grip.y, grip.z, grip.w};

    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        float2 ro = wheel_offset_gpu(cfg, w);
        float2 vb = vl + cross_w(s.yaw_rate, ro);
        if (w < 2) {
            v_wheel[w] = float2(cos_d[w] * vb.x + sin_d[w] * vb.y, -sin_d[w] * vb.x + cos_d[w] * vb.y);
        } else {
            v_wheel[w] = vb;
        }
        constant GpuTireParams& tp = (w < 2) ? cfg.tire_front : cfg.tire_rear;
        float fz = s.load[w];
        float dfz = (fz - tp.nominal_load) / tp.nominal_load;
        float mu_lat = max(0.0f, tp.mu * clamp(1.0f - tp.load_sensitivity * dfz, tp.mu_load_floor, tp.mu_load_ceil)) * max(0.0f, grip_a[w]);
        tp_max_fy[w] = mu_lat * fz;
        tp_max_fx[w] = mu_lat * tp.mu_long_scale * fz;
        tp_tap[w] = max(tp.tan_alpha_peak * clamp(1.0f + tp.peak_slip_load_gain * dfz, 0.75f, 1.50f), 1e-3f);

        float sig_y = tp.relax_length_y;
        float v_eff = sqrt(v_wheel[w].x * v_wheel[w].x + tp.v_low * tp.v_low);
        float e_rel = exp(-(v_eff / sig_y) * kDt);
        float u_ss = -sig_y * v_wheel[w].y / v_eff;
        float u_y = clamp(u_ss + (s.tire_deflection_y[w] - u_ss) * e_rel, -sig_y * 12.0f, sig_y * 12.0f);
        s.tire_deflection_y[w] = u_y;
        rel_ta[w] = -u_y / sig_y;

        float kap0 = (s.wheel_omega[w] * cfg.wheel_radius - v_wheel[w].x) / v_eff;
        float kx = 0.0f;
        if (fz > 0.0f) {
            float sx = kap0 / tp.kappa_peak, sy_s = rel_ta[w] / tp_tap[w];
            float smag = sqrt(sx * sx + sy_s * sy_s);
            float mfs = tp.shape_c * tp.magic_b;
            if (smag >= 1e-6f) {
                float bs = tp.magic_b * smag;
                float sh = bs - tp.shape_e * (bs - atan(bs));
                mfs = sin(tp.shape_c * atan(sh)) / smag;
            }
            kx = max(tp_max_fx[w] * mfs / tp.kappa_peak, 1e-6f);
        }
        c_k[w] = kx; c_vx[w] = v_wheel[w].x; c_den[w] = v_eff;
    }

    // Front wheel spin + ABS
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        float w0 = s.wheel_omega[w];
        float wf = solve_wheel_1(w0, cfg.front_wheel_inertia, cfg.wheel_radius, 0.0f, 0.0f,
                                 c_k[w], c_vx[w], c_den[w], kDt);
        if (brake <= 0.0f) {
            s.wheel_omega[w] = wf;
        } else {
            float wb = solve_wheel_1(w0, cfg.front_wheel_inertia, cfg.wheel_radius, 0.0f,
                                     cfg.brake_front_nm * brake, c_k[w], c_vx[w], c_den[w], kDt);
            s.wheel_omega[w] = abs_floor_gpu(wb, wf, c_vx[w], c_den[w], cfg.tire_front.kappa_peak, cfg.wheel_radius, brake, cfg.abs_enabled);
        }
    }

    // Coupled clutch + 2x2 LSD rear axle
    {
        float wl0 = s.wheel_omega[2], wr0 = s.wheel_omega[3];
        float wc0 = 0.5f * (wl0 + wr0);
        float iw = max(cfg.rear_wheel_inertia, 0.2f);
        float ie = max(cfg.engine_inertia, 0.02f);
        float eta = cfg.drivetrain_efficiency;
        float brk_pw = cfg.brake_rear_nm * brake + 0.5f * cfg.handbrake_nm * handbrake;
        float brk_tot = 2.0f * brk_pw;

        float we0 = s.engine_rpm / kRadPerSecToRpm;
        float idle_w = cfg.idle_rpm / kRadPerSecToRpm;
        float max_w = (cfg.limiter_rpm + 250.0f) / kRadPerSecToRpm;
        float tcl_cap = s.clutch_engage * cfg.clutch_torque_nm;

        bool cl_stuck = false;
        float ax_tq = 0.0f, iref = 0.0f, w_lock = wc0, we1 = we0;
        if (tcl_cap > 1e-6f && fabs(ratio) > 1e-6f) {
            float iref_f = eta * ie * ratio * ratio;
            float teff = eta * ratio * (eng_tq + ie * (we0 - ratio * wc0) / kDt);
            float w_c = solve_wheel_2(wc0, 2.0f * iw + iref_f, cfg.wheel_radius, teff, brk_tot,
                                      c_k[2], c_vx[2], c_den[2], c_k[3], c_vx[3], c_den[3], kDt);
            float tcl_req = eng_tq - ie * (ratio * w_c - we0) / kDt;
            if (fabs(tcl_req) <= tcl_cap && ratio * w_c >= idle_w * 0.9f) {
                cl_stuck = true;
                iref = iref_f;
                ax_tq = tcl_req * ratio * eta;
                w_lock = w_c;
                we1 = ratio * w_c;
            } else {
                float tcl = clamp(tcl_req, -tcl_cap, tcl_cap);
                ax_tq = tcl * ratio * eta;
                w_lock = solve_wheel_2(wc0, 2.0f * iw, cfg.wheel_radius, ax_tq, brk_tot,
                                       c_k[2], c_vx[2], c_den[2], c_k[3], c_vx[3], c_den[3], kDt);
                we1 = we0 + (kDt / ie) * (eng_tq - tcl);
            }
        } else {
            w_lock = solve_wheel_2(wc0, 2.0f * iw, cfg.wheel_radius, 0.0f, brk_tot,
                                   c_k[2], c_vx[2], c_den[2], c_k[3], c_vx[3], c_den[3], kDt);
            float tidle = (we0 < idle_w && throttle <= 0.05f) ? ((idle_w - we0) * (ie * 8.0f)) : 0.0f;
            float ftq = eng_tq;
            if (shifting && throttle <= 0.05f && we0 > idle_w) {
                ftq -= cfg.engine_brake_nm * 0.6f * (s.engine_rpm / cfg.redline_rpm);
            } else if (!shifting && throttle <= 0.05f) {
                float rmp = clamp01((s.engine_rpm - cfg.idle_rpm) / 250.0f);
                float drg = cfg.free_rev_drag_nm + cfg.free_rev_drag_per_rpm * max(s.engine_rpm, 0.0f);
                ftq += closed_drag - rmp * max(drg, 0.0f);
            }
            we1 = we0 + (kDt / ie) * (ftq + tidle);
        }

        float t_lock_cap = 0.0f;
        if (cfg.diff_type == 3u) {
            t_lock_cap = 1e9f;
        } else if (cfg.diff_type == 0u || cfg.diff_type == 1u) {
            float rmp = (ax_tq * ratio >= 0.0f) ? cfg.diff_accel_lock : cfg.diff_decel_lock;
            t_lock_cap = max(0.0f, cfg.diff_preload_nm) + max(0.0f, rmp) * fabs(ax_tq);
        } else if (cfg.diff_type == 2u) {
            float tbr = max(cfg.diff_torsen_tbr, 1.0f);
            float kt = (tbr - 1.0f) / (2.0f * (tbr + 1.0f));
            float tcap = 0.5f * (tbr - 1.0f) * min(tp_max_fx[2], tp_max_fx[3]) * cfg.wheel_radius;
            t_lock_cap = min(kt * fabs(ax_tq), tcap);
        }

        float ttl = cfg.wheel_radius * c_k[2] * (w_lock * cfg.wheel_radius - c_vx[2]) / c_den[2];
        float ttr = cfg.wheel_radius * c_k[3] * (w_lock * cfg.wheel_radius - c_vx[3]) / c_den[3];
        float t_lreq = 0.5f * ((ttr - ttl) + (iw / kDt) * (wl0 - wr0));

        float wl = w_lock, wr = w_lock;
        if (fabs(t_lreq) <= t_lock_cap) {
            s.diff_lock_nm = t_lreq;
        } else {
            float tlk = clamp(t_lreq, -t_lock_cap, t_lock_cap);
            s.diff_lock_nm = tlk;
            float tde = cl_stuck ? eta * ratio * (eng_tq + ie * (we0 - ratio * wc0) / kDt) : ax_tq;
            float2 ws = solve_rear_pair_gpu(wl0, wr0, iw, iref, cfg.wheel_radius,
                                            0.5f * tde - tlk, 0.5f * tde + tlk, brk_pw,
                                            c_k[2], c_vx[2], c_den[2], c_k[3], c_vx[3], c_den[3], kDt);
            wl = ws.x; wr = ws.y;
            if (cl_stuck) we1 = ratio * 0.5f * (wl + wr);
        }
        if (handbrake < 0.05f && brake > 0.0f) {
            float tde = cl_stuck ? eta * ratio * (eng_tq + ie * (we0 - ratio * wc0) / kDt) : ax_tq;
            float2 wf = solve_rear_pair_gpu(wl0, wr0, iw, iref, cfg.wheel_radius,
                                            0.5f * tde - s.diff_lock_nm, 0.5f * tde + s.diff_lock_nm, 0.0f,
                                            c_k[2], c_vx[2], c_den[2], c_k[3], c_vx[3], c_den[3], kDt);
            wl = abs_floor_gpu(wl, wf.x, c_vx[2], c_den[2], cfg.tire_rear.kappa_peak, cfg.wheel_radius, brake, cfg.abs_enabled);
            wr = abs_floor_gpu(wr, wf.y, c_vx[3], c_den[3], cfg.tire_rear.kappa_peak, cfg.wheel_radius, brake, cfg.abs_enabled);
            if (cl_stuck) we1 = ratio * 0.5f * (wl + wr);
        }
        s.wheel_omega[2] = wl;
        s.wheel_omega[3] = wr;
        s.engine_rpm = clamp(we1, idle_w, max_w) * kRadPerSecToRpm;
        s.clutch_rpm = s.engine_rpm;
    }

    // Final tire forces & yaw moment
    float2 fb_tot = float2(0.0f);
    float ym = 0.0f, front_sat = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        constant GpuTireParams& tp = (w < 2) ? cfg.tire_front : cfg.tire_rear;
        float kap = (s.wheel_omega[w] * cfg.wheel_radius - v_wheel[w].x) / c_den[w];
        float ta = rel_ta[w];
        float fx = 0.0f, fy = 0.0f, mz = 0.0f, util = 0.0f, cs = 0.0f;
        if (s.load[w] > 0.0f) {
            float sx = kap / tp.kappa_peak, sy_s = ta / tp_tap[w];
            float smag = sqrt(sx * sx + sy_s * sy_s);
            float mf = 0.0f, mfs = 0.0f;
            if (smag < 1e-6f) { mfs = tp.shape_c * tp.magic_b; mf = mfs * smag; }
            else {
                float bs = tp.magic_b * smag;
                float sh = bs - tp.shape_e * (bs - atan(bs));
                mf = sin(tp.shape_c * atan(sh));
                mfs = mf / smag;
            }
            fx = tp_max_fx[w] * mfs * sx;
            fy = -tp_max_fy[w] * mfs * sy_s;
            float ut = fabs(ta) / tp_tap[w];
            float pt = tp.pneumatic_trail * cos(1.75f * atan(1.15f * ut)) * exp(-0.75f * ut);
            mz = -pt * fy;
            cs = smag;
            util = clamp01(mf);
        }
        float dvx = 1.0f - clamp01(fabs(v_wheel[w].x) / 2.0f);
        float dvy = 1.0f - clamp01(fabs(v_wheel[w].y) / 1.5f);
        float ld = dvx * dvx * dvy;
        if (ld > 0.0f && s.load[w] > 0.0f) {
            float fyd = -5.0f * s.load[w] * ld * v_wheel[w].y;
            fy = clamp(fy + fyd, -tp_max_fy[w], tp_max_fy[w]);
        }
        float2 fb = (w < 2) ? float2(cos_d[w] * fx - sin_d[w] * fy, sin_d[w] * fx + cos_d[w] * fy)
                            : float2(fx, fy);
        fb_tot += fb;
        ym += cross2(wheel_offset_gpu(cfg, w), fb) + mz;
        if (w < 2) front_sat += mz - cfg.caster_trail * fy;
        s.slip_ratio[w] = kap;
        s.slip_angle[w] = atan(ta);
        s.utilization[w] = util;
        s.combined_slip[w] = cs;
        s.wheel_angle[w] = wrap_angle(s.wheel_angle[w] + s.wheel_omega[w] * kDt);
    }
    s.sat_nm = front_sat;

    fb_tot.x -= cfg.rolling_resistance * cfg.mass * kGravity * precise::tanh(vl.x / 0.3f);
    float2 drag_w = vel * (-cfg.drag_coeff * speed);
    float2 fw = float2(cy * fb_tot.x - sy * fb_tot.y + drag_w.x,
                       sy * fb_tot.x + cy * fb_tot.y + drag_w.y);
    float2 acc = fw / cfg.mass + grade_accel;
    float2 acc_b = float2(cy * acc.x + sy * acc.y, -sy * acc.x + cy * acc.y);

    vel += acc * kDt;
    s.vel_x = vel.x; s.vel_y = vel.y;
    s.yaw_rate += (ym / cfg.yaw_inertia) * kDt;
    s.pos_x += vel.x * kDt;
    s.pos_y += vel.y * kDt;
    s.yaw = wrap_angle(s.yaw + s.yaw_rate * kDt);

    float max_oa = 4.0f * kGravity;
    float ax_t = clamp(acc_b.x, -max_oa, max_oa);
    float ay_t = clamp(acc_b.y, -max_oa, max_oa);
    float wp = cfg.pitch_omega, zp = cfg.pitch_zeta, wr = cfg.roll_omega, zr = cfg.roll_zeta;
    s.accel_long_rate += (wp * wp * (ax_t - s.accel_long) - 2.0f * zp * wp * s.accel_long_rate) * kDt;
    s.accel_long += s.accel_long_rate * kDt;
    s.accel_lat_rate += (wr * wr * (ay_t - s.accel_lat) - 2.0f * zr * wr * s.accel_lat_rate) * kDt;
    s.accel_lat += s.accel_lat_rate * kDt;
    s.inst_accel_lat = ay_t;
    s.throttle = throttle;
    s.brake = brake;
    s.handbrake = handbrake;
}

// ---------------- DriftScore Update (Exact simulation.cpp Parity) ----------------
)MSL",
R"MSL(
inline void reset_combo_gpu(thread GpuEnvState& e) {
    e.sc_combo = 0.0f;
    e.sc_multiplier = 1.0f;
    e.sc_drift_time = 0.0f;
    e.sc_idle_time = 0.0f;
    e.sc_links = 0;
    e.sc_floor_changes = e.sc_floors_cleared;
    e.sc_visited_mask = 0u;
    e.sc_flags &= ~(8 | 16);  // clear circling, zigzagging
    e.sc_circle_penalty_rate = 0.0f;
    e.sc_same_dir_turn_rad = 0.0f;
    e.sc_same_dir_drift_time = 0.0f;
    e.sc_turn_sign = 0;
}

inline uint pickup_hash32_gpu(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

inline bool pickup_point_clear_gpu(int fl_slot, float2 p, float obs_clr, float wall_clr,
                                   constant GpuTowerData& tw) {
    constant GpuFloorMeta& fl = tw.floors[fl_slot];
    if ((fl.flags & 1u) != 0u && fabs(p.x) > kRampInnerEdgeX - 3.5f) return false;
    uint wb = uint(fl_slot) * kGpuMaxWallsPerFloor;
    for (uint wi = 0u; wi < fl.n_walls; ++wi) {
        constant GpuWall& w = tw.walls[wb + wi];
        if (w.nx * p.x + w.ny * p.y - w.offset < wall_clr) return false;
    }
    float r2 = obs_clr * obs_clr;
    uint ob = uint(fl_slot) * kGpuMaxObsPerFloor;
    for (uint oi = 0u; oi < fl.n_obs; ++oi) {
        constant GpuObstacle& o = tw.obstacles[ob + oi];
        float2 d = p - float2(o.cx, o.cy);
        float lx = d.x, ly = d.y;
        if ((o.flags & kGpuObsFlagRotated) != 0u) {
            lx = o.cos_a * d.x + o.sin_a * d.y;
            ly = -o.sin_a * d.x + o.cos_a * d.y;
        }
        float qx = max(fabs(lx) - o.hx, 0.0f);
        float qy = max(fabs(ly) - o.hy, 0.0f);
        if (qx * qx + qy * qy < r2) return false;
    }
    return true;
}

inline void spawn_floor_pickups_gpu(thread GpuEnvState& e, int fl_slot, float2 avoid_pos,
                                    constant GpuTowerData& tw) {
    e.pk_collected_mask = 0u;
    e.pk_collected = 0;
    e.pk_flags &= ~1u;
    constant GpuFloorMeta& fl = tw.floors[fl_slot];
    if ((fl.flags & 1u) == 0u) {
        e.pk_total = 0;
        for (int i = 0; i < 4; ++i) { e.pk_x[i] = 0.0f; e.pk_y[i] = 0.0f; }
        return;
    }
    uint nonce = e.pk_visit_nonce;
    e.pk_visit_nonce += 1u;
    uint seed_lo = e.pk_seed;
    uint fl_u = uint(max(fl.floor_index, 0));
    float2 sp = float2(fl.spawn_x, fl.spawn_y);
    int placed = 0;
    for (uint q = 0u; q < 4u; ++q) {
        float sx = ((q & 1u) != 0u) ? 1.0f : -1.0f;
        float sy = ((q & 2u) != 0u) ? 1.0f : -1.0f;
        bool ok = false;
        float2 chosen = float2(0.0f);
        for (uint att = 0u; att < 48u; ++att) {
            uint key = seed_lo ^ (fl_u * 0x9e3779b1u) ^ (nonce * 0x85ebca6bu) ^
                       (q * 0xc2b2ae35u) ^ (att * 0x27d4eb2fu);
            uint h0 = pickup_hash32_gpu(key);
            uint h1 = pickup_hash32_gpu(h0 ^ 0x165667b1u);
            float u = float(h0 & 0xFFFFu) * (1.0f / 65536.0f);
            float v = float(h1 & 0xFFFFu) * (1.0f / 65536.0f);
            float2 cand = float2(sx * (4.0f + u * 31.0f), sy * (4.0f + v * 33.0f));
            float2 da = cand - avoid_pos;
            if (dot(da, da) < 72.25f) continue;
            if (nonce == 0u) {
                float2 ds = cand - sp;
                if (dot(ds, ds) < 72.25f) continue;
            }
            bool spaced = true;
            for (int k = 0; k < placed; ++k) {
                float2 dp = cand - float2(e.pk_x[k], e.pk_y[k]);
                if (dot(dp, dp) < 324.0f) { spaced = false; break; }
            }
            if (!spaced) continue;
            if (!pickup_point_clear_gpu(fl_slot, cand, 2.8f, 3.2f, tw)) continue;
            chosen = cand; ok = true; break;
        }
        if (!ok) {
            for (int ix = 0; ix < 16 && !ok; ++ix) {
                for (int iy = 0; iy < 16 && !ok; ++iy) {
                    float2 cand = float2(sx * (5.0f + float(ix) * 2.0f), sy * (5.0f + float(iy) * 2.0f));
                    float2 da = cand - avoid_pos;
                    if (dot(da, da) < 25.0f) continue;
                    if (!pickup_point_clear_gpu(fl_slot, cand, 2.8f, 3.2f, tw)) continue;
                    chosen = cand; ok = true;
                }
            }
        }
        if (ok) {
            e.pk_x[placed] = chosen.x;
            e.pk_y[placed] = chosen.y;
            ++placed;
        }
    }
    e.pk_total = placed;
}

inline float get_floor_cd_gpu(thread const GpuEnvState& e, int f) {
    if (f == 0) return e.sc_floor_cooldown[0];
    if (f == 1) return e.sc_floor_cooldown[1];
    if (f == 2) return e.sc_floor_cooldown[2];
    if (f == 3) return e.sc_floor_cooldown[3];
    if (f == 4) return e.sc_floor_cooldown[4];
    if (f == 5) return e.sc_floor_cooldown[5];
    if (f == 6) return e.sc_floor_cooldown[6];
    return 0.0f;
}

inline void set_floor_cd_gpu(thread GpuEnvState& e, int f, float v) {
    if (f == 0) e.sc_floor_cooldown[0] = v;
    else if (f == 1) e.sc_floor_cooldown[1] = v;
    else if (f == 2) e.sc_floor_cooldown[2] = v;
    else if (f == 3) e.sc_floor_cooldown[3] = v;
    else if (f == 4) e.sc_floor_cooldown[4] = v;
    else if (f == 5) e.sc_floor_cooldown[5] = v;
    else if (f == 6) e.sc_floor_cooldown[6] = v;
}

inline void update_drift_score_gpu(thread GpuEnvState& e, device GpuTrailRing& trail,
                                   bool impact, float pillar_gap, bool contact, int pillar_id) {
    float2 vel = float2(e.vel_x, e.vel_y);
    float beta = body_slip_angle_s(vel, e.yaw);
    float beta_deg = fabs(beta) * (180.0f / kPi);
    float speed = length(vel);
    e.sc_angle_deg = (speed > 1.0f && e.gear > 0 && beta_deg < 135.0f) ? beta_deg : 0.0f;
    e.sc_flags &= ~32;  // clear combo_lost_to_impact
    e.pk_flags &= ~(2u | 4u | 8u);  // clear per-tick pickup, gate_bank, early_ramp flags

    if ((e.sc_flags & 64) == 0) {
        e.sc_last_track_x = e.pos_x; e.sc_last_track_y = e.pos_y;
        e.sc_flags |= 64;
        e.sc_last_floor = e.floor_index;
    } else {
        float2 dp = float2(e.pos_x - e.sc_last_track_x, e.pos_y - e.sc_last_track_y);
        if (length(dp) < 1e-6f && speed > 1.0f) {
            e.sc_last_track_x += vel.x * kDt;
            e.sc_last_track_y += vel.y * kDt;
        } else {
            e.sc_last_track_x = e.pos_x;
            e.sc_last_track_y = e.pos_y;
        }
    }

    #pragma unroll
    for (int f = 0; f < 7; ++f) e.sc_floor_cooldown[f] = max(0.0f, e.sc_floor_cooldown[f] - kDt);

    if (e.ramp_index < 0 && e.floor_index != e.sc_last_floor) {
        int prev_fl = e.sc_last_floor;
        e.sc_last_floor = e.floor_index;
        e.sc_stale_heat = 0.0f;
        e.sc_same_dir_turn_rad = 0.0f;
        e.sc_same_dir_drift_time = 0.0f;
        e.sc_turn_sign = 0;
        e.sc_same_pillar_time = 0.0f;
        e.sc_last_pillar_id = -1;
        bool clean_climb = (e.sc_zigzag_heat < 0.35f);
        if (prev_fl >= 0 && prev_fl < 7) set_floor_cd_gpu(e, prev_fl, 25.0f);
        if (e.pk_total > 0) {
            if (!impact && ((e.pk_flags & 1u) != 0u) && clean_climb) {
                float mult = max(e.sc_multiplier, 1.0f);
                float csc = 1.0f + 0.25f * float(min(e.sc_floors_cleared, 6));
                float gbon = kFloorClearGateBonus * mult * csc;
                float banked = e.sc_combo + gbon;
                e.sc_total += banked;
                e.sc_best_combo = max(e.sc_best_combo, banked);
                e.pk_flags |= 4u;  // gate_banked_this_tick
                e.sc_floors_cleared += 1;
                if (e.floor_index >= 0 && e.floor_index < 7) set_floor_cd_gpu(e, e.floor_index, 25.0f);
                reset_combo_gpu(e);
                e.sc_floor_changes = e.sc_floors_cleared;
                e.sc_visited_mask = (e.floor_index >= 0 && e.floor_index < 8) ? (1u << uint(e.floor_index)) : 0u;
            }
        } else {
            bool real_chain = (e.sc_combo >= 100.0f || e.sc_drift_time >= 1.0f);
            if (!impact && real_chain && clean_climb) {
                if (e.sc_visited_mask == 0u && prev_fl >= 0 && prev_fl < 8) e.sc_visited_mask = 1u << uint(prev_fl);
                uint dbit = (e.floor_index >= 0 && e.floor_index < 8) ? (1u << uint(e.floor_index)) : 0u;
                bool off_cd = (e.floor_index >= 0 && e.floor_index < 7 && get_floor_cd_gpu(e, e.floor_index) <= 0.0f);
                if ((e.sc_visited_mask & dbit) == 0u && off_cd) {
                    e.sc_visited_mask |= dbit;
                    set_floor_cd_gpu(e, e.floor_index, 25.0f);
                    e.sc_floor_changes += 1;
                    e.sc_drift_time += 2.5f;
                    float mcap = min(kMaxTowerMultiplier, 5.0f + kFloorMultiplierBoost * float(max(e.sc_floor_changes, e.sc_floors_cleared)));
                    e.sc_multiplier = min(mcap, 1.0f + 0.5f * floor(e.sc_drift_time * 0.5f));
                    float csc = 1.0f + 0.5f * float(e.sc_floor_changes - 1);
                    e.sc_combo += kFloorChangeBonus * e.sc_multiplier * csc;
                }
                e.sc_idle_time = 0.0f;
            }
        }
    }

    if (speed > 2.0f) {
        e.sc_trail_sample_timer += kDt;
        if (e.sc_trail_sample_timer >= 0.5f) {
            e.sc_trail_sample_timer -= 0.5f;
            uint h = e.sc_trail_head & 31u;
            trail.x[h] = e.sc_last_track_x;
            trail.y[h] = e.sc_last_track_y;
            trail.floor[h] = e.floor_index;
            e.sc_trail_head = (h + 1u) & 31u;
            if (e.sc_trail_count < 32u) e.sc_trail_count += 1u;
        }
    }

    if (impact) {
        if (e.sc_combo > 0.0f) e.sc_flags |= 32;
        reset_combo_gpu(e);
        e.sc_flags &= ~(1 | 2);  // clear drifting, near_pillar
        if (contact) e.sc_flags |= 4; else e.sc_flags &= ~4;
        e.sc_stale_heat = 0.0f;
        e.sc_zigzag_heat = 0.0f;
        e.sc_same_pillar_time = 0.0f;
        e.sc_last_pillar_id = -1;
        return;
    }

    bool was_drifting = (e.sc_flags & 1) != 0;
    float min_ang = was_drifting ? 10.0f : 12.0f;
    bool drifting = (e.gear > 0 && speed > 4.5f && beta_deg > min_ang && beta_deg < 115.0f);
    if (drifting) e.sc_flags |= 1; else e.sc_flags &= ~1;
    if (contact) e.sc_flags |= 4; else e.sc_flags &= ~4;
    bool raw_np = drifting && !contact && pillar_gap <= kPillarClipGap;

    float pil_fresh = 1.0f, pil_pen = 0.0f;
    if (raw_np && pillar_id >= 0) {
        e.sc_pillar_away_time = 0.0f;
        if (pillar_id == e.sc_last_pillar_id) e.sc_same_pillar_time += kDt;
        else { e.sc_last_pillar_id = pillar_id; e.sc_same_pillar_time = kDt; }
        if (e.sc_same_pillar_time > 1.5f) pil_fresh = clamp01(1.0f - (e.sc_same_pillar_time - 1.5f));
        if (e.sc_same_pillar_time > 2.5f) pil_pen = clamp01(e.sc_same_pillar_time - 2.5f);
    } else if (!contact) {
        e.sc_pillar_away_time += kDt;
        if (e.sc_pillar_away_time >= 2.0f) {
            e.sc_same_pillar_time = 0.0f;
            e.sc_last_pillar_id = -1;
        }
    }

    float turn_pen = 0.0f;
    if (drifting && !contact) {
        int csign = (beta < 0.0f) ? 1 : -1;
        if (e.sc_turn_sign != 0 && csign != e.sc_turn_sign && beta_deg > 12.0f) {
            float lt = e.sc_same_dir_drift_time;
            float lturn = fabs(e.sc_same_dir_turn_rad);
            if (e.ramp_index >= 0) {
                e.sc_zigzag_heat = min(1.0f, e.sc_zigzag_heat + 0.95f);
                e.sc_rapid_flips += 1;
            } else if (lt < 1.55f || lturn < 0.55f) {
                float sev = max(clamp01((1.55f - lt) / 0.85f), clamp01((0.55f - lturn) / 0.40f));
                e.sc_zigzag_heat = min(1.0f, e.sc_zigzag_heat + 0.30f + 0.14f * sev);
                e.sc_rapid_flips += 1;
            }
            e.sc_same_dir_turn_rad = 0.0f;
            e.sc_same_dir_drift_time = 0.0f;
        }
        e.sc_turn_sign = csign;
        e.sc_same_dir_drift_time += kDt;
        e.sc_same_dir_turn_rad += e.yaw_rate * kDt;
        float abst = fabs(e.sc_same_dir_turn_rad);
        if (abst > 1.35f * kPi) turn_pen = clamp01((abst - 1.35f * kPi) / (0.50f * kPi));
        if (e.sc_same_dir_drift_time >= 1.25f && abst >= 0.50f) e.sc_zigzag_heat = max(0.0f, e.sc_zigzag_heat - 0.55f * kDt);
        else e.sc_zigzag_heat = max(0.0f, e.sc_zigzag_heat - 0.05f * kDt);
    } else if (!drifting && !contact && speed > 2.0f) {
        if (e.sc_idle_time > 0.35f) {
            float dec = speed * kDt * 0.15f;
            if (fabs(e.sc_same_dir_turn_rad) <= dec) e.sc_same_dir_turn_rad = 0.0f;
            else e.sc_same_dir_turn_rad -= copysign(dec, e.sc_same_dir_turn_rad);
        }
        if (e.sc_idle_time > 0.90f) { e.sc_turn_sign = 0; e.sc_same_dir_drift_time = 0.0f; }
        e.sc_zigzag_heat = max(0.0f, e.sc_zigzag_heat - 0.15f * kDt);
    }

    if (!contact && e.sc_trail_count >= 8u) {
        int rev_hits = 0;
        uint n = e.sc_trail_count;
        float2 ltp = float2(e.sc_last_track_x, e.sc_last_track_y);
        for (uint age = 6u; age < n; ++age) {
            uint idx = (e.sc_trail_head + 31u - age) & 31u;
            if (trail.floor[idx] != e.floor_index) continue;
            float2 d = ltp - float2(trail.x[idx], trail.y[idx]);
            if (dot(d, d) < 256.0f) ++rev_hits;
        }
        bool tight = false;
        if (n >= 12u) {
            float2 ctr = float2(0.0f);
            int sfn = 0;
            for (uint age = 0u; age < 12u; ++age) {
                uint idx = (e.sc_trail_head + 31u - age) & 31u;
                if (trail.floor[idx] == e.floor_index) {
                    ctr += float2(trail.x[idx], trail.y[idx]);
                    ++sfn;
                }
            }
            if (sfn == 12) {
                ctr /= 12.0f;
                float mr2 = 0.0f;
                for (uint age = 0u; age < 12u; ++age) {
                    uint idx = (e.sc_trail_head + 31u - age) & 31u;
                    float2 d = float2(trail.x[idx], trail.y[idx]) - ctr;
                    mr2 = max(mr2, dot(d, d));
                }
                tight = (mr2 < 144.0f);
            }
        }
        if (rev_hits >= 3 || tight) e.sc_stale_heat = min(1.0f, e.sc_stale_heat + 0.85f * kDt);
        else e.sc_stale_heat = max(0.0f, e.sc_stale_heat - 0.55f * kDt);
    } else if (!contact) {
        e.sc_stale_heat = max(0.0f, e.sc_stale_heat - 0.4f * kDt);
    }

    float cpen = max(turn_pen, max(e.sc_stale_heat, pil_pen));
    float zpen = clamp01((e.sc_zigzag_heat - 0.52f) / 0.42f);
    float bpen = max(cpen, zpen);
    e.sc_circle_penalty_rate = drifting ? bpen : 0.0f;
    bool circ = drifting && !contact && cpen > 0.35f;
    bool zz = drifting && !contact && zpen > 0.35f;
    bool np = raw_np && pil_fresh > 0.25f && !circ && !zz;
    e.sc_flags = (e.sc_flags & ~(2 | 8 | 16)) | (np ? 2 : 0) | (circ ? 8 : 0) | (zz ? 16 : 0);

    float mcap = min(kMaxTowerMultiplier, 5.0f + kFloorMultiplierBoost * float(max(e.sc_floor_changes, e.sc_floors_cleared)));
    if (drifting) {
        if (!was_drifting && e.sc_combo > 0.0f) e.sc_links += 1;
        e.sc_idle_time = 0.0f;
        if (!contact) {
            float fresh = clamp01(1.0f - bpen);
            if (fresh > 0.0f) {
                if (e.sc_visited_mask == 0u && e.floor_index >= 0 && e.floor_index < 8) {
                    e.sc_visited_mask = 1u << uint(e.floor_index);
                }
                float rbon = raw_np ? (1.0f + (kPillarClipBonus - 1.0f) * pil_fresh) : 1.0f;
                float bon = 1.0f + (rbon - 1.0f) * fresh;
                e.sc_drift_time += kDt * bon * fresh;
                e.sc_multiplier = min(mcap, 1.0f + 0.5f * floor(e.sc_drift_time * 0.5f));
                e.sc_combo += beta_deg * speed * 0.1f * e.sc_multiplier * bon * fresh * kDt;
            }
            if (bpen > 0.5f) {
                float ex = (bpen - 0.5f) * 2.0f;
                e.sc_drift_time = max(0.0f, e.sc_drift_time - 3.5f * ex * kDt);
                e.sc_multiplier = min(mcap, 1.0f + 0.5f * floor(e.sc_drift_time * 0.5f));
                e.sc_combo = max(0.0f, e.sc_combo - (260.0f + 0.22f * e.sc_combo) * ex * kDt);
            }
        }
    } else if (e.sc_combo > 0.0f) {
        float gr = (e.ramp_index >= 0) ? kRampGraceSeconds : 1.2f;
        e.sc_idle_time += kDt;
        if (e.sc_idle_time > gr) {
            e.sc_total += e.sc_combo;
            e.sc_best_combo = max(e.sc_best_combo, e.sc_combo);
            reset_combo_gpu(e);
        }
    } else {
        e.sc_drift_time = 0.0f;
        e.sc_multiplier = 1.0f;
        e.sc_links = 0;
        e.sc_floor_changes = e.sc_floors_cleared;
        e.sc_visited_mask = 0u;
    }
}

// ---------------- PlayerCamera Update (Exact camera.hpp Parity) ----------------
inline float cam_sight_fraction_gpu(int floor_slot, float2 a, float2 b, float pad, constant GpuTowerData& tw) {
    constant GpuFloorMeta& fl = tw.floors[floor_slot];
    if (fl.n_obs == 0u) return 1.0f;
    float sminx = min(a.x, b.x), smaxx = max(a.x, b.x);
    float sminy = min(a.y, b.y), smaxy = max(a.y, b.y);
    float best = 1.0f;
    uint o_base = uint(floor_slot) * kGpuMaxObsPerFloor;

    // Use pillar grid when available (identical result, ~8x faster!)
    if ((fl.flags & 8u) != 0u) {
        int x0 = clamp(int(floor((sminx - pad - 0.1f - fl.min_x) * fl.inv_cell_x)), 0, int(kGpuGridNx) - 1);
        int x1 = clamp(int(floor((smaxx + pad + 0.1f - fl.min_x) * fl.inv_cell_x)), 0, int(kGpuGridNx) - 1);
        int y0 = clamp(int(floor((sminy - pad - 0.1f - fl.min_y) * fl.inv_cell_y)), 0, int(kGpuGridNy) - 1);
        int y1 = clamp(int(floor((smaxy + pad + 0.1f - fl.min_y) * fl.inv_cell_y)), 0, int(kGpuGridNy) - 1);
        uint seen0 = 0u, seen1 = 0u;
        uint off_base = uint(floor_slot) * (kGpuGridCells + 1u);
        uint idx_base = uint(floor_slot) * kGpuMaxGridIndices;
        for (int cy = y0; cy <= y1; ++cy) {
            int rb = cy * int(kGpuGridNx);
            for (int cx = x0; cx <= x1; ++cx) {
                uint cell = uint(rb + cx);
                ushort beg = tw.pillar_offsets[off_base + cell];
                ushort end = tw.pillar_offsets[off_base + cell + 1u];
                for (ushort k = beg; k < end; ++k) {
                    uint oi = uint(tw.grid_pil_indices[idx_base + k]);
                    if (oi < 32u) {
                        uint bit = 1u << oi;
                        if ((seen0 & bit) != 0u) continue;
                        seen0 |= bit;
                    } else {
                        uint bit = 1u << (oi - 32u);
                        if ((seen1 & bit) != 0u) continue;
                        seen1 |= bit;
                    }
                    constant GpuObstacle& o = tw.obstacles[o_base + oi];
                    float r = o.hx + o.hy + pad;
                    if (o.cx + r < sminx || o.cx - r > smaxx || o.cy + r < sminy || o.cy - r > smaxy) continue;
                    float2 la = a - float2(o.cx, o.cy);
                    float2 d = b - a;
                    if ((o.flags & kGpuObsFlagRotated) != 0u) {
                        la = float2(o.cos_a * la.x + o.sin_a * la.y, -o.sin_a * la.x + o.cos_a * la.y);
                        d = float2(o.cos_a * d.x + o.sin_a * d.y, -o.sin_a * d.x + o.cos_a * d.y);
                    }
                    float t0 = 0.0f, t1 = 1.0f;
                    bool hit = true;
                    float hx = o.hx + pad, hy = o.hy + pad;
                    if (fabs(d.x) < 1e-6f) hit = (fabs(la.x) < hx);
                    else {
                        float iv = 1.0f / d.x;
                        float ta = (-hx - la.x) * iv, tb = (hx - la.x) * iv;
                        t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb));
                    }
                    if (hit) {
                        if (fabs(d.y) < 1e-6f) hit = (fabs(la.y) < hy);
                        else {
                            float iv = 1.0f / d.y;
                            float ta = (-hy - la.y) * iv, tb = (hy - la.y) * iv;
                            t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb));
                        }
                    }
                    if (!hit || t0 > t1) continue;
                    if (!(fabs(la.x) < hx && fabs(la.y) < hy)) best = min(best, t0);
                }
            }
        }
        return best;
    }
    return 1.0f;
}

inline void update_camera_gpu(thread GpuEnvState& e, float dt, constant GpuTowerData& tw) {
    float max_yaw = (e.cam_mode == 3u) ? 1.15f : 1.85f;
    e.cam_look_yaw_target = clamp(e.cam_look_yaw_target, -max_yaw, max_yaw);
    e.cam_zoom_target = clamp(e.cam_zoom_target, -1.0f, 1.0f);
    if (e.cam_snap != 0u) {
        e.cam_look_yaw = e.cam_look_yaw_target;
        e.cam_zoom = e.cam_zoom_target;
    } else {
        e.cam_look_yaw += (e.cam_look_yaw_target - e.cam_look_yaw) * (1.0f - exp(-8.5f * dt));
        e.cam_zoom += (e.cam_zoom_target - e.cam_zoom) * (1.0f - exp(-6.0f * dt));
    }

    float3 car = float3(e.pos_x, e.pos_y, e.pos_z);
    float cp = cos(e.road_pitch), sp = sin(e.road_pitch);
    float3 fwd = float3(cos(e.yaw) * cp, sin(e.yaw) * cp, sp);
    float speed = length(float2(e.vel_x, e.vel_y));
    float3 travel = fwd;
    if (speed > 2.0f) {
        float rvz = 0.0f;
        if (is_tower_connected(e) && e.ramp_index >= 0 && e.ramp_index < int(kGpuMaxRamps)) {
            float ztmp, dzdy;
            ramp_sample(tw.ramps[e.ramp_index], e.pos_y, ztmp, dzdy);
            rvz = dzdy * e.vel_y;
        }
        travel = norm3_s(float3(e.vel_x, e.vel_y, rvz));
        if (dot(travel, fwd) < -0.2f) travel = fwd;
    }

    float zdd = (e.cam_zoom >= 0.0f) ? (-e.cam_zoom * 0.80f) : (-e.cam_zoom * 1.00f);
    float3 des_p, des_l;
    float kp = 7.0f, kl = 12.0f;
    if (e.cam_mode == 0u) {
        float bl = clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.6f;
        float3 dir = rotz3(norm3_s(mix(fwd, travel, bl)), e.cam_look_yaw);
        float3 lf = rotz3(fwd, e.cam_look_yaw);
        float back = clamp(6.0f + clamp(speed * 3.6f / 140.0f, 0.0f, 1.1f) + zdd, 3.80f, 9.50f);
        des_p = car - dir * back + float3(0.0f, 0.0f, 2.0f);
        des_l = car + lf * 1.2f + float3(0.0f, 0.0f, 0.8f);
    } else if (e.cam_mode == 1u) {
        float bl = clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.45f;
        float3 dir = rotz3(norm3_s(mix(fwd, travel, bl)), e.cam_look_yaw);
        float3 lf = rotz3(fwd, e.cam_look_yaw);
        float back = clamp(5.4f + zdd, 3.80f, 9.50f);
        des_p = car - dir * back + float3(0.0f, 0.0f, 1.38f);
        des_l = car + lf * 4.0f + float3(0.0f, 0.0f, 0.72f);
        kp = 10.5f;
    } else if (e.cam_mode == 2u) {
        float bl = clamp((speed - 2.0f) / 6.0f, 0.0f, 1.0f) * 0.6f;
        float3 dir = rotz3(norm3_s(mix(fwd, travel, bl)), e.cam_look_yaw);
        float back = clamp(9.0f + zdd, 3.80f, 9.50f);
        des_p = car - dir * back + float3(0.0f, 0.0f, 2.5f);
        des_l = car + float3(0.0f, 0.0f, 0.2f);
        kp = 6.0f;
    } else {
        float3 lf = rotz3(fwd, e.cam_look_yaw);
        des_p = car + fwd * 0.35f + float3(0.0f, 0.0f, 1.12f);
        des_l = car + lf * 12.0f + float3(0.0f, 0.0f, 0.85f);
        kp = kl = 1e4f;
    }

    float3 pos = float3(e.cam_pos_x, e.cam_pos_y, e.cam_pos_z);
    float3 look = float3(e.cam_look_x, e.cam_look_y, e.cam_look_z);
    if (e.cam_snap != 0u) {
        pos = des_p; look = des_l; e.cam_snap = 0u;
    } else {
        pos = mix(pos, des_p, 1.0f - exp(-kp * dt));
        look = mix(look, des_l, 1.0f - exp(-kl * dt));
    }

    int fl_slot = active_floor_slot(e);
    constant GpuFloorMeta& fl = tw.floors[fl_slot];
    if (is_tower_connected(e) && e.ramp_index >= 0 && e.ramp_index < int(kGpuMaxRamps)) {
        constant GpuRamp& r = tw.ramps[e.ramp_index];
        pos.x = clamp(pos.x, r.min_x + 0.35f, r.max_x - 0.35f);
        pos.y = clamp(pos.y, fl.min_y + 0.35f, fl.max_y - 0.35f);
        float rz, dz;
        ramp_sample(r, pos.y, rz, dz);
        pos.z = clamp(pos.z, rz + 0.45f, rz + 2.60f);
    } else {
        pos.z = clamp(pos.z, fl.base_z + 0.45f, fl.base_z + 2.60f);
        pos.x = clamp(pos.x, fl.min_x + 0.35f, fl.max_x - 0.35f);
        pos.y = clamp(pos.y, fl.min_y + 0.35f, fl.max_y - 0.35f);
        if (fl.n_obs > 0u && (fl.flags & 8u) != 0u) {
            int cx0 = clamp(int(floor((pos.x - 0.35f - fl.min_x) * fl.inv_cell_x)), 0, int(kGpuGridNx) - 1);
            int cx1 = clamp(int(floor((pos.x + 0.35f - fl.min_x) * fl.inv_cell_x)), 0, int(kGpuGridNx) - 1);
            int cy0 = clamp(int(floor((pos.y - 0.35f - fl.min_y) * fl.inv_cell_y)), 0, int(kGpuGridNy) - 1);
            int cy1 = clamp(int(floor((pos.y + 0.35f - fl.min_y) * fl.inv_cell_y)), 0, int(kGpuGridNy) - 1);
            uint seen0 = 0u, seen1 = 0u;
            uint off_base = uint(fl_slot) * (kGpuGridCells + 1u);
            uint idx_base = uint(fl_slot) * kGpuMaxGridIndices;
            uint o_base = uint(fl_slot) * kGpuMaxObsPerFloor;
            for (int cy = cy0; cy <= cy1; ++cy) {
                int rb = cy * int(kGpuGridNx);
                for (int cx = cx0; cx <= cx1; ++cx) {
                    uint cell = uint(rb + cx);
                    ushort beg = tw.pillar_offsets[off_base + cell];
                    ushort end = tw.pillar_offsets[off_base + cell + 1u];
                    for (ushort k = beg; k < end; ++k) {
                        uint oi = uint(tw.grid_pil_indices[idx_base + k]);
                        if (oi < 32u) {
                            uint bit = 1u << oi;
                            if ((seen0 & bit) != 0u) continue;
                            seen0 |= bit;
                        } else {
                            uint bit = 1u << (oi - 32u);
                            if ((seen1 & bit) != 0u) continue;
                            seen1 |= bit;
                        }
                        constant GpuObstacle& o = tw.obstacles[o_base + oi];
                        float h = o.hx + 0.3f;
                        float dx = pos.x - o.cx, dy = pos.y - o.cy;
                        if (fabs(dx) < h && fabs(dy) < h) {
                            if (h - fabs(dx) < h - fabs(dy)) pos.x = o.cx + (dx < 0.0f ? -h : h);
                            else pos.y = o.cy + (dy < 0.0f ? -h : h);
                        }
                    }
                }
            }
        }
        if (e.cam_mode <= 2u && e.ramp_index < 0) {
            float f = cam_sight_fraction_gpu(fl_slot, look.xy, pos.xy, 0.35f, tw);
            if (f < 1.0f) {
                float len = length(pos.xy - look.xy);
                float k = max(0.0f, f - 0.02f / max(len, 1e-3f));
                pos.xy = look.xy + (pos.xy - look.xy) * k;
            }
        }
    }

    e.cam_pos_x = pos.x; e.cam_pos_y = pos.y; e.cam_pos_z = pos.z;
    e.cam_look_x = look.x; e.cam_look_y = look.y; e.cam_look_z = look.z;
    e.cam_shake *= exp(-6.0f * dt);
    e.cam_time += dt;
    float ft = 1.08f + 0.18f * clamp(speed / 30.0f, 0.0f, 1.0f);
    e.cam_fov += (ft - e.cam_fov) * (1.0f - exp(-3.0f * dt));
}

inline float cam_fov_gpu(thread const GpuEnvState& e) {
    float base = e.cam_fov;
    if (e.cam_mode == 3u) base += 0.12f;
    else if (e.cam_mode == 1u) base += 0.06f;
    else if (e.cam_mode == 2u) base += 0.30f;
    return clamp(base - e.cam_zoom * 0.08f, 0.85f, 1.42f);
}

// ---------------- Potential Function (Exact DriftEnv::potential Parity) ----------------
inline float env_potential_gpu(thread const GpuEnvState& e, constant GpuTowerData& tw,
                               constant GpuSimConfig& cfg) {
    float2 vel = float2(e.vel_x, e.vel_y);
    float speed = length(vel);
    float abs_beta = fabs(body_slip_angle_s(vel, e.yaw));
    float turn_ex = max(0.0f, fabs(e.sc_same_dir_turn_rad) - 1.10f * kPi);
    float slide_q = min(speed / 10.0f, 1.0f) * min(abs_beta / 0.55f, 1.0f) *
                    (1.0f - 0.45f * min(abs_beta / 1.45f, 1.0f));
    float glim = (e.ramp_index >= 0) ? kRampGraceSeconds : 1.2f;
    bool drifting = (e.sc_flags & 1) != 0;
    float idle_f = (e.sc_combo > 0.0f && !drifting) ? clamp01(e.sc_idle_time / glim) : 0.0f;
    float cr = clamp01(e.sc_drift_time / 4.0f);
    float phi = 0.45f * min(e.sc_drift_time, 32.0f) +
                18.50f * float(min(e.sc_floors_cleared, 6)) +
                0.65f * slide_q + 0.15f * min(speed / 12.0f, 1.0f) -
                2.20f * idle_f * (0.4f + 0.6f * cr) -
                0.80f * e.sc_stale_heat - 1.80f * e.sc_zigzag_heat - 0.45f * turn_ex;
    if (is_tower_connected(e) && e.pk_total > 0) {
        bool gate_open = (e.pk_flags & 1u) != 0u;
        if (!gate_open) {
            phi += 2.2f * float(e.pk_collected);
            if (e.ramp_index < 0) {
                float best_pk_d = 1e9f;
                for (int i = 0; i < e.pk_total; ++i) {
                    if ((e.pk_collected_mask & (1u << uint(i))) != 0u) continue;
                    best_pk_d = min(best_pk_d, length(float2(e.pk_x[i] - e.pos_x, e.pk_y[i] - e.pos_y)));
                }
                if (best_pk_d < 1e8f) {
                    phi += 3.0f / (1.0f + best_pk_d / 16.0f);
                }
            }
        } else {
            phi += 2.2f * float(e.pk_total);
            if (e.ramp_index >= 0 && e.ramp_index < int(kGpuMaxRamps)) {
                constant GpuRamp& r = tw.ramps[e.ramp_index];
                bool asc = (e.floor_index == r.lower_floor);
                float rp = clamp01(ramp_progress(r, e.pos_y));
                float prog = asc ? rp : (1.0f - rp);
                phi += 3.2f + 6.5f * prog;
            } else {
                int fl = clamp(e.floor_index, 0, 6);
                float best_d = 1e9f;
                float best_any = 1e9f;
                int up_r = tw.floors[fl].up_ramp;
                int dn_r = tw.floors[fl].down_ramp;
                bool prefer_down = (cfg.descent_reward != 0u) && (dn_r >= 0);
                if (!prefer_down && up_r >= 0) {
                    constant GpuRamp& r = tw.ramps[up_r];
                    float d = length(float2(0.5f * (r.min_x + r.max_x) - e.pos_x, r.low_y - e.pos_y));
                    best_any = min(best_any, d);
                    if (r.upper_floor >= 0 && r.upper_floor < 7 && (e.ep_visited_mask & (1u << uint(r.upper_floor))) == 0u) {
                        best_d = min(best_d, d);
                    }
                }
                if (dn_r >= 0) {
                    constant GpuRamp& r = tw.ramps[dn_r];
                    float d = length(float2(0.5f * (r.min_x + r.max_x) - e.pos_x, r.high_y - e.pos_y));
                    best_any = min(best_any, d);
                    if (prefer_down || (r.lower_floor >= 0 && r.lower_floor < 7 && (e.ep_visited_mask & (1u << uint(r.lower_floor))) == 0u)) {
                        best_d = min(best_d, d);
                    }
                }
                float use_d = (best_d < 1e8f) ? best_d : best_any;
                if (use_d < 1e8f) phi += 3.2f / (1.0f + use_d / 20.0f);
            }
        }
    }
    return phi;
}

// ---------------- Reset / Curriculum Spawn (Exact DriftEnv::reset_with_level Parity) ----------------
inline int pick_level_gpu(constant GpuSimConfig& cfg, uint env_idx, thread uint& s0, thread uint& s1) {
    if (cfg.train_mode == 0u || cfg.train_mode == 3u) return 0;
    if (cfg.use_plr == 0u) return int(env_idx % 7u);
    float u = sim_rng_u01(s0, s1);
    float acc = 0.0f;
    for (int lv = 0; lv < 7; ++lv) {
        acc += cfg.plr_probs[lv];
        if (u <= acc) return lv;
    }
    return 1;
}

inline void reset_env_state_gpu(thread GpuEnvState& e, int lv, bool skidpad_stage,
                                constant GpuSimConfig& cfg, constant GpuTowerData& tw) {
    uint s0 = e.rng_s0, s1 = e.rng_s1;
    // Zero dynamic fields cleanly
    e.vel_x = 0.0f; e.vel_y = 0.0f; e.yaw_rate = 0.0f;
    e.steer_angle = 0.0f; e.front_steer[0] = 0.0f; e.front_steer[1] = 0.0f;
    for (int w = 0; w < 4; ++w) {
        e.wheel_omega[w] = 0.0f; e.wheel_angle[w] = 0.0f;
        e.slip_ratio[w] = 0.0f; e.slip_angle[w] = 0.0f;
        e.utilization[w] = 0.0f; e.combined_slip[w] = 0.0f; e.tire_deflection_y[w] = 0.0f;
    }
    float total = cfg.mass * kGravity;
    float f_st = 0.5f * total * (cfg.wheelbase - cfg.cg_to_front) / cfg.wheelbase;
    float r_st = 0.5f * total * cfg.cg_to_front / cfg.wheelbase;
    e.load[0] = f_st; e.load[1] = f_st; e.load[2] = r_st; e.load[3] = r_st;
    e.accel_long = 0.0f; e.accel_lat = 0.0f; e.accel_long_rate = 0.0f; e.accel_lat_rate = 0.0f;
    e.inst_accel_lat = 0.0f; e.sat_nm = 0.0f;
    e.engine_rpm = cfg.idle_rpm; e.clutch_rpm = cfg.idle_rpm;
    e.boost = 0.0f; e.clutch_engage = 1.0f; e.diff_lock_nm = 0.0f; e.limiter_cut_timer = 0.0f;
    e.throttle = 0.0f; e.brake = 0.0f; e.handbrake = 0.0f; e.shift_timer = 0.0f;
    e.last_impact = 0.0f; e.gear = 1; e.manual = 0; e.ramp_index = -1;

    e.sh_in_throttle = 0.0f; e.sh_in_brake = 0.0f; e.sh_in_steer = 0.0f;
    e.sh_in_handbrake = 0.0f; e.sh_in_clutch = 0.0f; e.sh_in_analog_steer = 0;

    e.sc_combo = 0.0f; e.sc_multiplier = 1.0f; e.sc_total = 0.0f; e.sc_best_combo = 0.0f;
    e.sc_drift_time = 0.0f; e.sc_idle_time = 0.0f; e.sc_angle_deg = 0.0f; e.sc_circle_penalty_rate = 0.0f;
    e.sc_same_dir_turn_rad = 0.0f; e.sc_same_dir_drift_time = 0.0f; e.sc_zigzag_heat = 0.0f; e.sc_stale_heat = 0.0f;
    e.sc_last_track_x = 0.0f; e.sc_last_track_y = 0.0f; e.sc_same_pillar_time = 0.0f; e.sc_pillar_away_time = 0.0f;
    e.sc_trail_sample_timer = 0.0f;
    e.sc_links = 0; e.sc_floor_changes = 0; e.sc_rapid_flips = 0;
    e.sc_turn_sign = 0; e.sc_last_pillar_id = -1; e.sc_flags = 0;
    e.sc_visited_mask = 0u; e.sc_trail_head = 0u; e.sc_trail_count = 0u;
    for (int f = 0; f < 7; ++f) e.sc_floor_cooldown[f] = 0.0f;

    e.aish_steer_goal = 0.0f; e.aish_steer_out = 0.0f; e.aish_throttle = 0.0f; e.aish_brake = 0.0f;
    e.aish_gas_ema = 0.0f; e.aish_brake_ema = 0.0f; e.aish_gas_cmd = 0.0f; e.aish_brake_cmd = 0.0f;
    e.aish_cam_goal_x = 0.0f; e.aish_cam_goal_y = 0.0f; e.aish_cam_x = 0.0f; e.aish_cam_y = 0.0f;
    e.aish_hb_on = 0.0f; e.aish_hb_off = max(0.0f, cfg.sh_handbrake_min_off);
    e.aish_hb = 0u; e.adp_flags = 0u;
    e.pad_lx = 0; e.pad_rt = 0; e.pad_lt = 0; e.pad_rx = 0; e.pad_ry = 0; e.pad_btns = 0u;
    e.shift_cooldown = 0; e.cam_cooldown = 0;
    e.trans_synced = 0; e.step_count = 0; e.stall_steps = 0; e.clutch_hold_steps = 0;
    e.hb_hold_steps = 0; e.cruise_steps = 0; e.start_level_idx = lv; e.entered_ramp_ep = 0;
    e.prev_shaped_steer = 0.0f;
    e.pk_collected_mask = 0u; e.pk_total = 0; e.pk_collected = 0; e.sc_floors_cleared = 0;
    e.recovery_steps = 0;
    e.recovery_x = 0.0f; e.recovery_y = 0.0f;
    e.pk_seed = sim_rng_u32(s0, s1); e.pk_visit_nonce = 0u; e.sc_early_ramps = 0; e.pk_flags = 0u;
    for (int i = 0; i < 4; ++i) { e.pk_x[i] = 0.0f; e.pk_y[i] = 0.0f; }

    bool use_skid = skidpad_stage || (cfg.train_mode == 3u);
    if (use_skid) {
        e.layout_id = 7;
        e.floor_index = 0;
        e.pos_x = 0.0f; e.pos_y = 0.0f; e.yaw = 0.0f;
        if (!skidpad_stage && cfg.allow_jitter != 0u && (cfg.jitter_pos > 0.0f || cfg.jitter_yaw > 0.0f)) {
            e.pos_x = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * cfg.jitter_pos;
            e.pos_y = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * cfg.jitter_pos;
            e.yaw = wrap_angle((sim_rng_u01(s0, s1) * 2.0f - 1.0f) * cfg.jitter_yaw);
        } else if (skidpad_stage && sim_rng_u01(s0, s1) < 0.55f) {
            float yaw = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * kPi;
            float spd = 11.5f + 6.5f * sim_rng_u01(s0, s1);
            float sgn = (sim_rng_u01(s0, s1) < 0.5f) ? 1.0f : -1.0f;
            float slip = sgn * (0.25f + 0.35f * sim_rng_u01(s0, s1));
            e.yaw = wrap_angle(yaw);
            e.vel_x = cos(yaw + slip) * spd;
            e.vel_y = sin(yaw + slip) * spd;
            e.yaw_rate = -sgn * (0.50f + 0.50f * sim_rng_u01(s0, s1));
            e.gear = 2;
            e.engine_rpm = 5800.0f; e.clutch_rpm = 5800.0f;
            e.boost = 0.75f;
            float wo = spd / cfg.wheel_radius;
            for (int w = 0; w < 4; ++w) e.wheel_omega[w] = wo;
        }
        e.sc_last_floor = 0;
        e.ep_visited_mask = 1u;
    } else {
        int fl_idx = tw.level_to_floor[clamp(lv, 0, 6)];
        e.layout_id = fl_idx;
        e.floor_index = fl_idx;
        constant GpuFloorMeta& fl = tw.floors[fl_idx];
        e.pos_x = fl.spawn_x; e.pos_y = fl.spawn_y; e.yaw = wrap_angle(fl.spawn_yaw);

        float su = (cfg.use_curriculum != 0u) ? sim_rng_u01(s0, s1) : 0.0f;
        bool tower_drill = cfg.use_curriculum != 0u && (fl.flags & 1u) != 0u;
        if (tower_drill && su < 0.12f && fl.n_obs > 0u) {
            // Match curriculum::drill_box, including two metres of backing space.
            for (int att = 0; att < 12; ++att) {
                uint oi = sim_rng_u32(s0, s1) % fl.n_obs;
                constant GpuObstacle& o = tw.obstacles[uint(fl_idx) * kGpuMaxObsPerFloor + oi];
                uint face = sim_rng_u32(s0, s1) & 3u;
                float gap = 0.2f + 0.6f * sim_rng_u01(s0, s1);
                float yaw = wrap_angle(o.angle + float(face) * (kPi * 0.5f));
                float2 fwd = float2(cos(yaw), sin(yaw));
                float extent = (face & 1u) != 0u ? o.hy : o.hx;
                float2 pos = float2(o.cx, o.cy) - fwd * (extent + cfg.half_length + gap + cfg.box_center_x);
                GpuObb box = make_car_obb(pos, yaw, cfg);
                box.center -= fwd;
                box.half_ext.x += 1.0f;
                if (fabs(box.center.x) + box.half_ext.x + box.half_ext.y >= kRampInnerEdgeX ||
                    probe_contact_gpu(box, fl_idx, -1, true, tw).hit) continue;
                e.pos_x = pos.x; e.pos_y = pos.y; e.yaw = yaw;
                e.recovery_steps = 120; e.recovery_x = pos.x; e.recovery_y = pos.y;
                break;
            }
        } else if (su < 0.45f) {
            if (cfg.allow_jitter != 0u && (cfg.jitter_pos > 0.0f || cfg.jitter_yaw > 0.0f)) {
                for (int att = 0; att < 8; ++att) {
                    float px = fl.spawn_x + (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * cfg.jitter_pos;
                    float py = fl.spawn_y + (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * cfg.jitter_pos;
                    float yaw = wrap_angle(fl.spawn_yaw + (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * cfg.jitter_yaw);
                    GpuObb b = make_car_obb(float2(px, py), yaw, cfg);
                    b.half_ext += float2(0.5f, 0.5f);
                    if (!probe_contact_gpu(b, fl_idx, -1, true, tw).hit) {
                        e.pos_x = px; e.pos_y = py; e.yaw = yaw;
                        break;
                    }
                }
            }
        } else if (su < 0.70f) {
            for (int att = 0; att < 16; ++att) {
                float px = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * (kRampInnerEdgeX - 5.5f);
                float py = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * (kTowerHalfY - 6.0f);
                float yaw = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * kPi;
                GpuObb b = make_car_obb(float2(px, py), yaw, cfg);
                b.half_ext += float2(2.5f, 2.5f);
                if (!probe_contact_gpu(b, fl_idx, -1, true, tw).hit) {
                    float spd = 12.5f + 6.5f * sim_rng_u01(s0, s1);
                    float sgn = (sim_rng_u01(s0, s1) < 0.5f) ? 1.0f : -1.0f;
                    float slip = sgn * (0.25f + 0.35f * sim_rng_u01(s0, s1));
                    e.pos_x = px; e.pos_y = py; e.yaw = wrap_angle(yaw);
                    e.vel_x = cos(yaw + slip) * spd; e.vel_y = sin(yaw + slip) * spd;
                    e.yaw_rate = -sgn * (0.45f + 0.45f * sim_rng_u01(s0, s1));
                    e.gear = 2; e.engine_rpm = 5600.0f; e.clutch_rpm = 5600.0f; e.boost = 0.65f;
                    float wo = spd / cfg.wheel_radius;
                    for (int w = 0; w < 4; ++w) e.wheel_omega[w] = wo;
                    break;
                }
            }
        } else if (su < 0.95f) {
            int up_r = fl.up_ramp, dn_r = fl.down_ramp;
            bool asc = true;
            int ridx = up_r;
            float dn_prob = (cfg.descent_curriculum != 0u) ? 0.85f : 0.45f;
            if (up_r < 0 || (dn_r >= 0 && sim_rng_u01(s0, s1) < dn_prob)) { ridx = dn_r; asc = false; }
            if (ridx >= 0) {
                constant GpuRamp& r = tw.ramps[ridx];
                float portal_y = asc ? r.low_y : r.high_y;
                float rdir = (r.high_y > r.low_y) ? 1.0f : -1.0f;
                float edir = asc ? rdir : -rdir;
                float ld = 13.0f + 9.0f * sim_rng_u01(s0, s1);
                float px = 0.5f * (r.min_x + r.max_x) + (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * 3.0f;
                float py = clamp(portal_y - edir * ld, -(kTowerHalfY - 5.5f), kTowerHalfY - 5.5f);
                float tyaw = (edir > 0.0f) ? (0.5f * kPi) : (-0.5f * kPi);
                float yaw = wrap_angle(tyaw + (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * 0.25f);
                GpuObb b = make_car_obb(float2(px, py), yaw, cfg);
                b.half_ext += float2(1.8f, 1.8f);
                if (!probe_contact_gpu(b, fl_idx, -1, true, tw).hit) {
                    float spd = 13.5f + 5.5f * sim_rng_u01(s0, s1);
                    float sgn = (sim_rng_u01(s0, s1) < 0.5f) ? 1.0f : -1.0f;
                    float slip = sgn * (0.35f + 0.25f * sim_rng_u01(s0, s1));
                    e.pos_x = px; e.pos_y = py; e.yaw = yaw;
                    e.vel_x = cos(yaw + slip) * spd; e.vel_y = sin(yaw + slip) * spd;
                    e.yaw_rate = -sgn * (0.35f + 0.30f * sim_rng_u01(s0, s1));
                    e.gear = 2; e.engine_rpm = 5600.0f; e.clutch_rpm = 5600.0f; e.boost = 0.70f;
                    float wo = spd / cfg.wheel_radius;
                    for (int w = 0; w < 4; ++w) e.wheel_omega[w] = wo;
                }
            }
        } else {
            for (int att = 0; att < 16; ++att) {
                float px = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * (kRampInnerEdgeX - 6.5f);
                float py = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * (kTowerHalfY - 7.0f);
                float yaw = (sim_rng_u01(s0, s1) * 2.0f - 1.0f) * kPi;
                GpuObb b = make_car_obb(float2(px, py), yaw, cfg);
                b.half_ext += float2(3.0f, 3.0f);
                if (!probe_contact_gpu(b, fl_idx, -1, true, tw).hit) {
                    float spd = 12.0f + 5.0f * sim_rng_u01(s0, s1);
                    float sgn = (sim_rng_u01(s0, s1) < 0.5f) ? 1.0f : -1.0f;
                    float slip = sgn * (0.85f + 0.45f * sim_rng_u01(s0, s1));
                    e.pos_x = px; e.pos_y = py; e.yaw = wrap_angle(yaw);
                    e.vel_x = cos(yaw + slip) * spd; e.vel_y = sin(yaw + slip) * spd;
                    e.yaw_rate = -sgn * (1.2f + 0.8f * sim_rng_u01(s0, s1));
                    e.gear = 2; e.engine_rpm = 6000.0f; e.clutch_rpm = 6000.0f; e.boost = 0.70f;
                    float wo = spd / cfg.wheel_radius;
                    for (int w = 0; w < 4; ++w) e.wheel_omega[w] = wo;
                    break;
                }
            }
        }
        float rec_prob = (cfg.descent_curriculum != 0u) ? 1.0f : 0.25f;
        if (tower_drill && e.recovery_steps == 0 && sim_rng_u01(s0, s1) < rec_prob)
            e.recovery_steps = -1;
        e.sc_last_floor = fl_idx;
        e.ep_visited_mask = 1u << uint(clamp(fl_idx, 0, 7));
        spawn_floor_pickups_gpu(e, fl_idx, float2(e.pos_x, e.pos_y), tw);
        float free_gate_prob = (cfg.descent_curriculum != 0u) ? 0.30f : 0.75f;
        if (cfg.use_curriculum != 0u && su >= 0.70f && su < 0.95f && e.pk_total > 0) {
            if (sim_rng_u01(s0, s1) < free_gate_prob) {
                e.pk_collected_mask = (1u << uint(e.pk_total)) - 1u;
                e.pk_collected = e.pk_total;
                e.pk_flags |= 1u | 16u;
                e.sc_drift_time = 6.0f;
                e.sc_multiplier = 2.5f;
                e.sc_combo = 2400.0f;
                e.sc_visited_mask = 1u << uint(clamp(fl_idx, 0, 7));
            }
        }
    }

    sync_surface_gpu(e, tw);
    e.cam_mode = cfg.camera_mode;
    e.cam_snap = 1u;
    e.cam_pos_x = 0.0f; e.cam_pos_y = 0.0f; e.cam_pos_z = 0.0f;
    e.cam_look_x = 0.0f; e.cam_look_y = 0.0f; e.cam_look_z = 0.0f;
    e.cam_shake = 0.0f; e.cam_time = 0.0f; e.cam_fov = 1.08f; e.cam_orbit_angle = 0.0f;
    e.cam_look_yaw = 0.0f; e.cam_look_yaw_target = 0.0f; e.cam_zoom = 0.0f; e.cam_zoom_target = 0.0f;
    update_camera_gpu(e, 0.0f, tw);
    e.rng_s0 = s0; e.rng_s1 = s1;
}

// ---------------- Kernel 0: Initialize / Reset All Environments ----------------
)MSL",
R"MSL(
kernel void gpu_sim_reset_all(device GpuEnvState* envs   [[buffer(0)]],
                              constant GpuSimConfig& cfg [[buffer(1)]],
                              constant GpuTowerData* towers  [[buffer(2)]],
                              constant uint4& p          [[buffer(3)]], // n_envs, seed_lo, seed_hi, skidpad
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.x) return;
    GpuEnvState e;
    uint s0 = p.y ^ ((gid + 1u) * 747796405u + 2891336453u);
    uint s1 = p.z ^ ((gid + 1u) * 2654435761u + 1337u);
    if (s1 == 0u) s1 = 0x12345678u;
    e.rng_s0 = s0;
    e.rng_s1 = s1;
    // Group neighboring lanes on the same geometry, with all floors in each group.
    uint scaled = gid * cfg.layout_count;
    e.layout_idx = scaled / p.x;
    int lv = (cfg.train_mode == 0u || cfg.train_mode == 3u)
                 ? 0
                 : min(int(((scaled % p.x) * 7u) / p.x), 6);
    reset_env_state_gpu(e, lv, (p.w != 0u), cfg, towers[e.layout_idx]);
    envs[gid] = e;
}

// ---------------- Shared 64-Thread-Per-Env Frustum Obs + Priv Helper ----------------
// Shared identically by gpu_extract_obs_priv and gpu_extract_trunc_obs_priv so truncated
// bootstrap states match exact full frustum + privileged observation channels with zero drift.
inline void compute_obs_priv_tg(device const GpuEnvState& e,
                                constant GpuSimConfig& cfg,
                                constant GpuTowerData& tw,
                                texture2d<float, access::sample> grip_tex,
                                threadgroup float* tg_obs,
                                threadgroup float* tg_priv,
                                threadgroup float* tg_lo_d,
                                threadgroup float* tg_pil_d,
                                threadgroup float* tg_col_u,
                                threadgroup float* tg_ramp_col,
                                threadgroup uint*  tg_pil_vis,
                                uint tid) {
    int fl_slot = (e.layout_id == 7) ? 7 : clamp(e.floor_index, 0, 6);
    bool connected = (e.layout_id != 7);
    constant GpuFloorMeta& fl = tw.floors[fl_slot];

    float yaw = e.yaw;
    float cy = cos(yaw), sy = sin(yaw);
    float2 car_pos = float2(e.pos_x, e.pos_y);
    float2 vel = float2(e.vel_x, e.vel_y);
    float speed = length(vel);
    float v_long = cy * vel.x + sy * vel.y;
    float v_lat = -sy * vel.x + cy * vel.y;
    float beta = (speed > 0.5f) ? atan2(v_lat, v_long) : 0.0f;

    float road_z = e.pos_z;
    float shake_s = e.cam_shake * 0.12f;
    float3 eye = float3(e.cam_pos_x + shake_s * sin(e.cam_time * 61.0f),
                        e.cam_pos_y - shake_s * sin(e.cam_time * 53.0f + 2.0f),
                        e.cam_pos_z + shake_s * sin(e.cam_time * 47.0f + 1.0f));
    float3 look = float3(e.cam_look_x, e.cam_look_y, e.cam_look_z);
    float3 rf = look - eye;
    float3 cam_fwd = (length(rf) > 1e-5f) ? normalize(rf) : float3(cy, sy, 0.0f);
    float3 cr = cross(cam_fwd, float3(0.0f, 0.0f, 1.0f));
    float3 cam_right = (length(cr) > 1e-5f) ? normalize(cr) : float3(sy, -cy, 0.0f);
    float3 cam_up = normalize(cross(cam_right, cam_fwd));

    float fxy_l = length(cam_fwd.xy);
    float2 fwd_xy = (fxy_l > 1e-5f) ? (cam_fwd.xy / fxy_l) : float2(cy, sy);
    float2 right_xy = float2(fwd_xy.y, -fwd_xy.x);

    float base_fov = e.cam_fov;
    if (e.cam_mode == 3u) base_fov += 0.12f;
    else if (e.cam_mode == 1u) base_fov += 0.06f;
    else if (e.cam_mode == 2u) base_fov += 0.30f;
    float fovy = clamp(base_fov - e.cam_zoom * 0.08f, 0.85f, 1.42f);
    float aspect = 16.0f / 9.0f;
    float tan_hy = tan(0.5f * fovy);
    float tan_hx = tan_hy * aspect;
    float max_vis = ((fl.flags & 2u) != 0u) ? 65.0f : 52.0f;
    bool low_eye = (eye.z <= road_z + 1.15f);
    bool on_ramp = connected && (e.ramp_index >= 0) && (e.ramp_index < int(kGpuMaxRamps));

    // A. Threads 0..47: Parallel 48-column camera frustum raycast!
    if (tid < kFrustumCols) {
        float u = -1.0f + 2.0f * (float(tid) + 0.5f) / float(kFrustumCols);
        tg_col_u[tid] = u;
        float2 dir = normalize(fwd_xy + (u * tan_hx) * right_xy);
        float2 eye_xy = eye.xy;

        float lo_d = max_vis, up_d = max_vis;
        uint lo_k = 0u, up_k = 0u;

        if (on_ramp) {
            constant GpuRamp& r = tw.ramps[e.ramp_index];
            float2 wn[4] = {float2(1,0), float2(-1,0), float2(0,1), float2(0,-1)};
            float wo[4] = {r.min_x, -r.max_x, -kTowerHalfY, -kTowerHalfY};
            float best = max_vis;
            for (int wi = 0; wi < 4; ++wi) {
                float sd = dot(wn[wi], eye_xy) - wo[wi];
                if (sd <= 0.0f) { best = 0.0f; break; }
                float dn = dot(wn[wi], dir);
                if (dn < -1e-6f) best = min(best, sd / (-dn));
            }
            lo_d = best; up_d = best;
        } else {
            uint wb = uint(fl_slot) * kGpuMaxWallsPerFloor;
            float best_w = max_vis;
            for (uint wi = 0; wi < fl.n_walls; ++wi) {
                constant GpuWall& w = tw.walls[wb + wi];
                float sd = w.nx * eye_xy.x + w.ny * eye_xy.y - w.offset;
                if (sd <= 0.0f) { best_w = 0.0f; break; }
                float dn = w.nx * dir.x + w.ny * dir.y;
                if (dn < -1e-6f) best_w = min(best_w, sd / (-dn));
            }
            lo_d = best_w; up_d = best_w;

            uint ob = uint(fl_slot) * kGpuMaxObsPerFloor;
            for (uint oi = 0; oi < fl.n_obs; ++oi) {
                constant GpuObstacle& o = tw.obstacles[ob + oi];
                float2 to = float2(o.cx, o.cy) - eye_xy;
                float r = o.hx + o.hy;
                float proj = dot(to, dir);
                bool blk_up = low_eye || ((o.flags & kGpuObsFlagBlocksUpperHigh) != 0u);
                float max_need = blk_up ? up_d : lo_d;
                if (proj < -r || proj - r >= max_need) continue;
                float perp_d = fabs(to.x * dir.y - to.y * dir.x);
                if (perp_d > r) continue;

                float2 ro = -to;
                float2 rd = dir;
                if ((o.flags & kGpuObsFlagRotated) != 0u) {
                    ro = float2(o.cos_a * ro.x + o.sin_a * ro.y, -o.sin_a * ro.x + o.cos_a * ro.y);
                    rd = float2(o.cos_a * rd.x + o.sin_a * rd.y, -o.sin_a * rd.x + o.cos_a * rd.y);
                }
                float tmin = -1e30f, tmax = 1e30f;
                bool ok = true;
                if (fabs(rd.x) < 1e-6f) { if (fabs(ro.x) > o.hx) ok = false; }
                else {
                    float iv = 1.0f / rd.x;
                    float t1 = (-o.hx - ro.x) * iv, t2 = (o.hx - ro.x) * iv;
                    tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2));
                    if (tmax < tmin) ok = false;
                }
                if (ok) {
                    if (fabs(rd.y) < 1e-6f) { if (fabs(ro.y) > o.hy) ok = false; }
                    else {
                        float iv = 1.0f / rd.y;
                        float t1 = (-o.hy - ro.y) * iv, t2 = (o.hy - ro.y) * iv;
                        tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2));
                        if (tmax < tmin) ok = false;
                    }
                }
                if (ok && tmax >= 0.0f) {
                    float t = max(tmin, 0.0f);
                    uint k = ((o.flags & kGpuObsFlagPillar) != 0u) ? 1u : 2u;
                    if (t < lo_d) { lo_d = t; lo_k = k; }
                    if (blk_up && t < up_d) { up_d = t; up_k = k; }
                }
            }
        }

        // Ramp portal visibility along ray `tid`
        float rval = 0.0f;
        if (connected) {
            float best_rt = lo_d;
            auto check_portal = [&](int ridx, float portal_y, float req_dy, float sgn_v, bool req_entry) {
                constant GpuRamp& r = tw.ramps[ridx];
                if (dir.y * req_dy <= 1e-6f) return;
                if (req_entry && (eye_xy.y - portal_y) * req_dy > 0.5f) return;
                float t = (portal_y - eye_xy.y) / dir.y;
                if (t <= 0.25f || t >= best_rt || t >= max_vis) return;
                float hx = eye_xy.x + t * dir.x;
                if (hx < r.min_x + 0.20f || hx > r.max_x - 0.20f) return;
                float3 dlo = float3(hx - eye.x, portal_y - eye.y, (road_z + 0.15f) - eye.z);
                float3 dhi = float3(hx - eye.x, portal_y - eye.y, (road_z + 2.30f) - eye.z);
                float zlo = dot(dlo, cam_fwd), zhi = dot(dhi, cam_fwd);
                if (zlo <= 0.05f && zhi <= 0.05f) return;
                float vlo = (zlo > 0.05f) ? (dot(dlo, cam_up) / (zlo * tan_hy)) : -2.0f;
                float vhi = (zhi > 0.05f) ? (dot(dhi, cam_up) / (zhi * tan_hy)) : 2.0f;
                if (max(vlo, vhi) < -1.0f || min(vlo, vhi) > 1.0f) return;
                best_rt = t;
                float dcar = length(float2(hx - car_pos.x, portal_y - car_pos.y));
                rval = sgn_v / (1.0f + dcar / 14.0f);
            };
            if (on_ramp) {
                constant GpuRamp& r = tw.ramps[e.ramp_index];
                bool asc = (e.floor_index == r.lower_floor);
                float ey = asc ? r.high_y : r.low_y;
                float oy = asc ? r.low_y : r.high_y;
                check_portal(e.ramp_index, ey, (ey > oy) ? 1.0f : -1.0f, asc ? 1.0f : -1.0f, false);
            } else {
                if (fl.up_ramp >= 0) {
                    constant GpuRamp& r = tw.ramps[fl.up_ramp];
                    check_portal(fl.up_ramp, r.low_y, (r.high_y > r.low_y) ? 1.0f : -1.0f, 1.0f, true);
                }
                if (fl.down_ramp >= 0) {
                    constant GpuRamp& r = tw.ramps[fl.down_ramp];
                    check_portal(fl.down_ramp, r.high_y, (r.low_y > r.high_y) ? 1.0f : -1.0f, -1.0f, true);
                }
            }
        }
        tg_ramp_col[tid] = rval;

        float d_car_lo = (lo_d >= max_vis) ? max_vis : min(max_vis, length((eye_xy + dir * lo_d) - car_pos));
        float d_car_up = (up_d >= max_vis) ? max_vis : min(max_vis, length((eye_xy + dir * up_d) - car_pos));
        tg_lo_d[tid] = d_car_lo;

        tg_obs[68u + tid] = 1.0f / (1.0f + d_car_lo / 6.0f);
        tg_obs[116u + tid] = 1.0f / (1.0f + d_car_up / 6.0f);

        float ssig = 0.0f;
        float pd = max_vis + 1.0f;
        uint pvis = 0u;
        if (lo_k == 2u && lo_d < up_d - 0.05f) {
            ssig = -(1.0f / (1.0f + d_car_lo / 6.0f));
        } else if (up_k == 1u) {
            ssig = 1.0f / (1.0f + d_car_up / 6.0f);
            pd = d_car_up;
            pvis = 1u;
        } else if (lo_k == 2u) {
            ssig = -(1.0f / (1.0f + d_car_lo / 6.0f));
        }
        tg_obs[164u + tid] = ssig;
        tg_pil_d[tid] = pd;
        tg_pil_vis[tid] = pvis;
    }

    // B. Thread 48: Compute scalar actor channels [0..67] concurrently with raycasting!
    if (tid == 48u) {
        float beta_deg = fabs(beta) * (180.0f / kPi);
        tg_obs[0] = safe_clamp(speed / 25.0f, 0.0f, 2.0f);
        tg_obs[1] = safe_clamp(v_long / 25.0f, -2.0f, 2.0f);
        tg_obs[2] = safe_clamp(v_lat / 25.0f, -2.0f, 2.0f);
        tg_obs[3] = safe_clamp(sin(beta), -1.0f, 1.0f);
        tg_obs[4] = safe_clamp(cos(beta), -1.0f, 1.0f);
        tg_obs[5] = safe_clamp(beta_deg / 115.0f, 0.0f, 1.5f);
        tg_obs[6] = safe_clamp(e.yaw_rate / 4.0f, -2.0f, 2.0f);
        tg_obs[7] = safe_clamp(e.steer_angle / max(cfg.max_steer, 1e-3f), -1.0f, 1.0f);
        tg_obs[8] = safe_clamp((e.engine_rpm - 4500.0f) / 4000.0f, -1.5f, 1.5f);
        tg_obs[9] = safe_clamp(e.boost, 0.0f, 1.0f);
        tg_obs[10] = safe_clamp(float(e.gear) / 5.0f, -0.2f, 1.0f);
        tg_obs[11] = (e.engine_rpm > cfg.redline_rpm) ? 1.0f : 0.0f;
        tg_obs[12] = safe_clamp(e.accel_long / (1.2f * kGravity), -2.0f, 2.0f);
        tg_obs[13] = safe_clamp(e.accel_lat / (1.2f * kGravity), -2.0f, 2.0f);
        tg_obs[14] = (e.manual != 0) ? 1.0f : 0.0f;
        tg_obs[15] = (e.handbrake > 0.5f) ? 1.0f : 0.0f;

        float st_deg = e.steer_angle * (180.0f / kPi);
        bool hud_ctr = (e.steer_angle * e.yaw_rate * v_long < 0.0f) &&
                       fabs(st_deg) > 1.0f && fabs(e.yaw_rate) > 0.05f && fabs(v_long) > 1.0f;
        bool drifting = (e.sc_flags & 1) != 0;
        tg_obs[16] = drifting ? 1.0f : 0.0f;
        tg_obs[17] = ((e.sc_flags & 2) != 0) ? 1.0f : 0.0f;
        tg_obs[18] = ((e.sc_flags & 4) != 0) ? 1.0f : 0.0f;
        tg_obs[19] = ((e.sc_flags & 8) != 0) ? 1.0f : 0.0f;
        tg_obs[20] = ((e.sc_flags & 16) != 0) ? 1.0f : 0.0f;
        tg_obs[21] = (e.sc_combo > 0.0f && !drifting) ? 1.0f : 0.0f;
        tg_obs[22] = safe_clamp(e.sc_multiplier / kMaxTowerMultiplier, 0.0f, 1.2f);
        tg_obs[23] = safe_clamp(log(1.0f + max(0.0f, e.sc_combo)) / 11.0f, 0.0f, 1.5f);
        tg_obs[24] = safe_clamp(log(1.0f + max(0.0f, e.sc_total)) / 11.0f, 0.0f, 1.5f);
        tg_obs[25] = safe_clamp(float(e.sc_links) / 10.0f, 0.0f, 1.5f);
        tg_obs[26] = safe_clamp(float(e.sc_floor_changes) / 6.0f, 0.0f, 1.2f);
        tg_obs[27] = (e.ramp_index >= 0) ? 1.0f : 0.0f;
        tg_obs[28] = safe_clamp(float(e.floor_index) / 6.0f, 0.0f, 1.0f);
        tg_obs[29] = ((fl.flags & 2u) != 0u) ? 1.0f : 0.0f;
        tg_obs[30] = ((e.sc_flags & 32) != 0) ? 1.0f : 0.0f;
        tg_obs[31] = hud_ctr ? 1.0f : 0.0f;

        float nom_l = max(0.25f * cfg.mass * kGravity, 100.0f);
        for (uint w = 0; w < 4u; ++w) {
            uint wb = 32u + w * 4u;
            tg_obs[wb + 0] = safe_clamp(e.load[w] / nom_l, 0.0f, 2.5f);
            tg_obs[wb + 1] = safe_clamp(e.utilization[w], 0.0f, 1.0f);
            tg_obs[wb + 2] = (e.combined_slip[w] > 1.0f) ? 1.0f : 0.0f;
            tg_obs[wb + 3] = safe_clamp(fabs(e.slip_angle[w]) / 1.5f, 0.0f, 1.2f);
        }
        float fls = max(e.load[0] + e.load[1], 100.0f);
        float rls = max(e.load[2] + e.load[3], 100.0f);
        float tls = max(fls + rls, 100.0f);
        tg_obs[48] = safe_clamp(fabs(e.diff_lock_nm) / 400.0f, 0.0f, 1.5f);
        tg_obs[49] = safe_clamp((rls - fls) / tls, -1.0f, 1.0f);
        tg_obs[50] = safe_clamp((e.load[3] - e.load[2]) / rls, -1.0f, 1.0f);
        tg_obs[51] = safe_clamp((e.load[1] - e.load[0]) / fls, -1.0f, 1.0f);

        float cam_yaw = atan2(fwd_xy.y, fwd_xy.x);
        float cam_rel_yaw = wrap_angle(cam_yaw - yaw);
        float cam_dist = length(eye.xy - car_pos);
        float fov_h = 2.0f * atan(tan_hx);
        tg_obs[52] = safe_clamp(float(e.pad_lx) / kAxisMax, -1.0f, 1.0f);
        tg_obs[53] = safe_clamp(float(e.pad_rt) / kAxisMax, 0.0f, 1.0f);
        tg_obs[54] = safe_clamp(float(e.pad_lt) / kAxisMax, 0.0f, 1.0f);
        tg_obs[55] = ((e.pad_btns & 1u) != 0u) ? 1.0f : 0.0f;
        tg_obs[56] = ((e.pad_btns & 2u) != 0u) ? 1.0f : 0.0f;
        tg_obs[57] = safe_clamp(float(e.pad_rx) / kAxisMax, -1.0f, 1.0f);
        tg_obs[58] = safe_clamp(float(e.pad_ry) / kAxisMax, -1.0f, 1.0f);
        tg_obs[59] = safe_clamp(e.cam_look_yaw / 1.85f, -1.0f, 1.0f);
        tg_obs[60] = safe_clamp(e.cam_zoom, -1.0f, 1.0f);
        tg_obs[61] = safe_clamp(sin(cam_rel_yaw), -1.0f, 1.0f);
        tg_obs[62] = safe_clamp(cos(cam_rel_yaw), -1.0f, 1.0f);
        tg_obs[63] = safe_clamp(cam_dist / 10.0f, 0.0f, 1.2f);
        tg_obs[64] = safe_clamp(fov_h / 2.2f, 0.0f, 1.2f);
        tg_obs[65] = safe_clamp((eye.z - road_z) / 3.0f, 0.0f, 1.2f);
        tg_obs[66] = cfg.diff_norm_obs;
        tg_obs[67] = (cfg.engine_map == 0u) ? 1.0f : 0.0f;
    }

    // C. Thread 49: Compute 64-dim privileged critic tail concurrently with raycasting!
    if (tid == 49u) {
        for (int f = 0; f < 7; ++f) {
            tg_priv[f] = (e.floor_index == f) ? 1.0f : 0.0f;
            tg_priv[7 + f] = ((e.sc_visited_mask & (1u << uint(f))) != 0u) ? 1.0f : 0.0f;
        }
        {
            float best_d = 1e9f;
            float2 best_v = float2(0.0f);
            for (int i = 0; i < e.pk_total; ++i) {
                if ((e.pk_collected_mask & (1u << uint(i))) != 0u) continue;
                float2 dv = float2(e.pk_x[i] - car_pos.x, e.pk_y[i] - car_pos.y);
                float d = length(dv);
                if (d < best_d) { best_d = d; best_v = dv; }
            }
            if (best_d < 1e8f && e.ramp_index < 0) {
                float inv_d = 1.0f / max(best_d, 1e-4f);
                float2 udir = best_v * inv_d;
                tg_priv[14] = 1.0f / (1.0f + best_d / 16.0f);
                tg_priv[15] = udir.x * cy + udir.y * sy;
                tg_priv[16] = -udir.x * sy + udir.y * cy;
            } else {
                tg_priv[14] = 0.0f; tg_priv[15] = 0.0f; tg_priv[16] = 0.0f;
            }
            tg_priv[17] = clamp(float(e.sc_floors_cleared) / 6.0f, 0.0f, 1.5f);
            tg_priv[18] = ((e.pk_flags & 1u) != 0u) ? 1.0f : 0.0f;
            tg_priv[19] = (e.pk_total > 0) ? clamp(float(e.pk_total - e.pk_collected) / 4.0f, 0.0f, 1.0f) : 0.0f;
            tg_priv[20] = clamp(float(e.sc_early_ramps) / 4.0f, 0.0f, 1.5f);
        }
        for (uint ri = 0; ri < 6u; ++ri) {
            float rp = 0.0f, ru = 0.0f;
            if (connected) {
                constant GpuRamp& r = tw.ramps[ri];
                if (e.floor_index == r.lower_floor || e.floor_index == r.upper_floor) {
                    bool asc = (e.floor_index == r.lower_floor);
                    float2 pt = float2(0.5f * (r.min_x + r.max_x), asc ? r.low_y : r.high_y);
                    rp = 1.0f / (1.0f + length(pt - car_pos) / 25.0f);
                    int dest = asc ? r.upper_floor : r.lower_floor;
                    if (dest >= 0 && dest < 7 &&
                        (e.sc_visited_mask & (1u << uint(dest))) == 0u &&
                        e.sc_floor_cooldown[dest] <= 0.0f) {
                        ru = 1.0f;
                    }
                }
            }
            tg_priv[21u + ri] = rp;
            tg_priv[27u + ri] = ru;
        }
        float wds[4] = {60.0f, 60.0f, 60.0f, 60.0f};
        uint wb = uint(fl_slot) * kGpuMaxWallsPerFloor;
        for (uint wi = 0; wi < fl.n_walls; ++wi) {
            constant GpuWall& w = tw.walls[wb + wi];
            float d = max(0.0f, w.nx * car_pos.x + w.ny * car_pos.y - w.offset);
            if (d < wds[3]) {
                wds[3] = d;
                for (int k = 3; k > 0 && wds[k] < wds[k - 1]; --k) {
                    float t = wds[k]; wds[k] = wds[k - 1]; wds[k - 1] = t;
                }
            }
        }
        for (uint k = 0; k < 4u; ++k) tg_priv[33u + k] = clamp(wds[k] / 40.0f, 0.0f, 1.5f);

        float pd1 = 90.0f, pd2 = 90.0f, bd1 = 90.0f, bd2 = 90.0f;
        uint ob = uint(fl_slot) * kGpuMaxObsPerFloor;
        for (uint oi = 0; oi < fl.n_obs; ++oi) {
            constant GpuObstacle& o = tw.obstacles[ob + oi];
            float2 d = float2(o.cx, o.cy) - car_pos;
            float dsq = dot(d, d);
            float br = length(float2(o.hx, o.hy));
            if ((o.flags & kGpuObsFlagPillar) != 0u) {
                float lim = pd2 + br;
                if (dsq >= lim * lim) continue;
                float dist = max(0.0f, sqrt(dsq) - br);
                if (dist < pd1) { pd2 = pd1; pd1 = dist; } else if (dist < pd2) pd2 = dist;
            } else {
                float lim = bd2 + br;
                if (dsq >= lim * lim) continue;
                float dist = max(0.0f, sqrt(dsq) - br);
                if (dist < bd1) { bd2 = bd1; bd1 = dist; } else if (dist < bd2) bd2 = dist;
            }
        }
        tg_priv[37] = 1.0f / (1.0f + pd1 / 4.0f);
        tg_priv[38] = 1.0f / (1.0f + pd2 / 4.0f);
        tg_priv[39] = 1.0f / (1.0f + bd1 / 4.0f);
        tg_priv[40] = 1.0f / (1.0f + bd2 / 4.0f);

        float mcap = min(kMaxTowerMultiplier, 5.0f + kFloorMultiplierBoost * float(max(e.sc_floor_changes, e.sc_floors_cleared)));
        int ua = 0, ub = 0;
        for (int f = 0; f < 7; ++f) {
            if ((e.sc_visited_mask & (1u << uint(f))) != 0u) continue;
            if (f > e.floor_index) ++ua; else if (f < e.floor_index) ++ub;
        }
        bool drifting = (e.sc_flags & 1) != 0;
        float srate = drifting ? (e.sc_angle_deg * speed * 0.1f * e.sc_multiplier / 400.0f) : 0.0f;
        tg_priv[41] = mcap / kMaxTowerMultiplier;
        tg_priv[42] = fl.combo_crash_speed / 4.2f;
        tg_priv[43] = float(ua) / 6.0f;
        tg_priv[44] = float(ub) / 6.0f;
        tg_priv[45] = log(1.0f + max(0.0f, e.sc_best_combo)) / 11.0f;
        tg_priv[46] = clamp(srate, 0.0f, 2.0f);
        tg_priv[47] = clamp(e.pos_z / 30.0f, 0.0f, 1.5f);
        tg_priv[48] = ((fl.flags & 2u) != 0u) ? 1.0f : 0.0f;

        float max_u = 0.0f, min_u = 2.0f, max_l = 0.0f, min_l = 10.0f;
        float max_sr = 0.0f, max_sa = 0.0f, max_df = 0.0f;
        float nom_l = max(0.25f * cfg.mass * kGravity, 100.0f);
        for (int w = 0; w < 4; ++w) {
            max_u = max(max_u, e.utilization[w]);
            min_u = min(min_u, e.utilization[w]);
            float ln = e.load[w] / nom_l;
            max_l = max(max_l, ln); min_l = min(min_l, ln);
            max_sr = max(max_sr, fabs(e.slip_ratio[w]));
            max_sa = max(max_sa, fabs(e.slip_angle[w]));
            max_df = max(max_df, fabs(e.tire_deflection_y[w]) / 0.06f);
        }
        float mu_m = 1.0f;
        if ((fl.flags & 4u) != 0u) {
            float s_mu = 0.0f;
            for (int w = 0; w < 4; ++w) {
                float2 off = wheel_offset_gpu(cfg, w);
                float2 wp = float2(car_pos.x + cy * off.x - sy * off.y, car_pos.y + sy * off.x + cy * off.y);
                s_mu += surface_grip_at_gpu(wp, grip_tex);
            }
            mu_m = 0.25f * s_mu;
        }
        tg_priv[49] = clamp(max_u, 0.0f, 1.5f);
        tg_priv[50] = clamp(min_u, 0.0f, 1.5f);
        tg_priv[51] = clamp(max_l, 0.0f, 2.5f);
        tg_priv[52] = clamp(min_l, 0.0f, 2.5f);
        tg_priv[53] = clamp(max_sr, 0.0f, 2.0f);
        tg_priv[54] = clamp(max_sa, 0.0f, 1.5f);
        tg_priv[55] = clamp(max_df, 0.0f, 2.0f);
        tg_priv[56] = clamp(mu_m, 0.4f, 1.3f);

        tg_priv[57] = float(e.sc_trail_count) / 32.0f;
        tg_priv[58] = clamp01(e.sc_stale_heat);
        tg_priv[59] = clamp01(e.sc_zigzag_heat);
        tg_priv[60] = clamp(e.sc_same_pillar_time / 3.0f, 0.0f, 1.5f);
        tg_priv[61] = clamp(e.sc_same_dir_drift_time / 2.0f, 0.0f, 1.5f);
        tg_priv[62] = clamp(float(e.sc_rapid_flips) / 10.0f, 0.0f, 2.0f);
        tg_priv[63] = clamp(float(e.sc_links) / 10.0f, 0.0f, 2.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // D. Finish frustum summary channels [116..163, 212..255]
    if (tid < kRampBins) {
        float r0 = tg_ramp_col[tid * 2u], r1 = tg_ramp_col[tid * 2u + 1u];
        tg_obs[212u + tid] = (fabs(r1) > fabs(r0)) ? r1 : r0;
    } else if (tid >= 24u && tid < 28u) {
        uint st = tid - 24u;
        float md = max_vis;
        for (uint k = 0; k < 12u; ++k) md = min(md, tg_lo_d[st * 12u + k]);
        tg_obs[236u + st] = 1.0f / (1.0f + md / 5.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint b = 0u; b < kRampBins; ++b) {
            tg_obs[116u + b] = max(tg_obs[116u + b * 2u], tg_obs[116u + b * 2u + 1u]);
        }
        for (uint b = 0u; b < kRampBins; ++b) tg_obs[140u + b] = 0.0f;
        float best_pk_prox = 0.0f;
        float best_pk_u = 0.0f;
        if (!on_ramp && e.pk_total > 0) {
            float2 eye_xy = eye.xy;
            uint wb = uint(fl_slot) * kGpuMaxWallsPerFloor;
            uint ob = uint(fl_slot) * kGpuMaxObsPerFloor;
            for (int pi = 0; pi < e.pk_total; ++pi) {
                if ((e.pk_collected_mask & (1u << uint(pi))) != 0u) continue;
                float2 pk_pos = float2(e.pk_x[pi], e.pk_y[pi]);
                float2 dp = pk_pos - eye_xy;
                float d_eye = length(dp);
                if (d_eye < 0.25f || d_eye >= max_vis) continue;
                float zf = dot(dp, fwd_xy);
                if (zf <= 0.25f) continue;
                float xr = dot(dp, right_xy);
                float u = xr / (zf * tan_hx);
                if (fabs(u) > 1.0f) continue;

                float3 dlo = float3(pk_pos.x - eye.x, pk_pos.y - eye.y, (road_z + 0.10f) - eye.z);
                float3 dhi = float3(pk_pos.x - eye.x, pk_pos.y - eye.y, (road_z + 2.40f) - eye.z);
                float zlo = dot(dlo, cam_fwd), zhi = dot(dhi, cam_fwd);
                if (zlo <= 0.05f && zhi <= 0.05f) continue;
                float vlo = (zlo > 0.05f) ? (dot(dlo, cam_up) / (zlo * tan_hy)) : -2.0f;
                float vhi = (zhi > 0.05f) ? (dot(dhi, cam_up) / (zhi * tan_hy)) : 2.0f;
                if (max(vlo, vhi) < -1.0f || min(vlo, vhi) > 1.0f) continue;

                float2 dir = dp / d_eye;
                float occ_lim = d_eye - 0.15f;
                bool occluded = false;
                for (uint wi = 0u; wi < fl.n_walls; ++wi) {
                    constant GpuWall& w = tw.walls[wb + wi];
                    float dn = w.nx * dir.x + w.ny * dir.y;
                    if (dn >= -1e-6f) continue;
                    float sd = w.nx * eye_xy.x + w.ny * eye_xy.y - w.offset;
                    float t = -sd / dn;
                    if (t > 0.0f && t < occ_lim) { occluded = true; break; }
                }
                if (!occluded) {
                    for (uint oi = 0u; oi < fl.n_obs; ++oi) {
                        constant GpuObstacle& o = tw.obstacles[ob + oi];
                        bool blk_up = low_eye || ((o.flags & kGpuObsFlagBlocksUpperHigh) != 0u);
                        if (!blk_up) continue;
                        float2 to = float2(o.cx, o.cy) - eye_xy;
                        float r = o.hx + o.hy;
                        float proj = dot(to, dir);
                        if (proj + r <= 0.0f || proj - r >= occ_lim) continue;
                        if (fabs(to.x * dir.y - to.y * dir.x) > r) continue;
                        float2 ro = -to;
                        float2 rd = dir;
                        if ((o.flags & kGpuObsFlagRotated) != 0u) {
                            ro = float2(o.cos_a * ro.x + o.sin_a * ro.y, -o.sin_a * ro.x + o.cos_a * ro.y);
                            rd = float2(o.cos_a * rd.x + o.sin_a * rd.y, -o.sin_a * rd.x + o.cos_a * rd.y);
                        }
                        float tmin = -1e30f, tmax = 1e30f;
                        bool ok = true;
                        if (fabs(rd.x) < 1e-6f) { if (fabs(ro.x) > o.hx) ok = false; }
                        else {
                            float iv = 1.0f / rd.x;
                            float t1 = (-o.hx - ro.x) * iv, t2 = (o.hx - ro.x) * iv;
                            tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2));
                            if (tmax < tmin) ok = false;
                        }
                        if (ok) {
                            if (fabs(rd.y) < 1e-6f) { if (fabs(ro.y) > o.hy) ok = false; }
                            else {
                                float iv = 1.0f / rd.y;
                                float t1 = (-o.hy - ro.y) * iv, t2 = (o.hy - ro.y) * iv;
                                tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2));
                                if (tmax < tmin) ok = false;
                            }
                        }
                        if (ok && tmax >= 0.0f && max(tmin, 0.0f) < occ_lim) {
                            occluded = true; break;
                        }
                    }
                }
                if (occluded) continue;
                float d_car = length(pk_pos - car_pos);
                float prox = 1.0f / (1.0f + d_car / 14.0f);
                uint bin = uint(clamp(int(floor((u + 1.0f) * 0.5f * 24.0f)), 0, 23));
                tg_obs[140u + bin] = max(tg_obs[140u + bin], prox);
                if (prox > best_pk_prox) { best_pk_prox = prox; best_pk_u = u; }
            }
        }
        tg_obs[240] = (e.pk_total > 0) ? safe_clamp(float(e.pk_collected) / float(e.pk_total), 0.0f, 1.0f) : 0.0f;
        tg_obs[241] = (e.pk_total > 0 && ((e.pk_flags & 1u) != 0u)) ? 1.0f : 0.0f;
        tg_obs[242] = safe_clamp(best_pk_u, -1.0f, 1.0f);
        tg_obs[243] = safe_clamp(best_pk_prox, 0.0f, 1.0f);
        float ls = 0.0f, rs = 0.0f, cs = 0.0f;
        for (uint i = 0; i < 24u; ++i) ls += tg_lo_d[i];
        for (uint i = 24u; i < 48u; ++i) rs += tg_lo_d[i];
        for (uint i = 20u; i < 28u; ++i) cs += tg_lo_d[i];
        tg_obs[244] = safe_clamp((ls / 24.0f) / max_vis, 0.0f, 1.0f);
        tg_obs[245] = safe_clamp((rs / 24.0f) / max_vis, 0.0f, 1.0f);
        tg_obs[246] = safe_clamp((cs / 8.0f) / max_vis, 0.0f, 1.0f);

        float2 vu = (speed > 0.5f) ? (vel / speed) : float2(cy, sy);
        float vf = dot(vu, fwd_xy), vr = dot(vu, right_xy);
        float vvc = 0.0f;
        if (vf > 0.05f) {
            float uvel = vr / (vf * tan_hx);
            if (fabs(uvel) <= 1.0f) {
                float fi = clamp((uvel + 1.0f) * 0.5f * 48.0f - 0.5f, 0.0f, 47.0f);
                uint i0 = uint(floor(fi)), i1 = min(i0 + 1u, 47u);
                float di = mix(tg_lo_d[i0], tg_lo_d[i1], fi - float(i0));
                vvc = 1.0f / (1.0f + di / 6.0f);
            }
        }
        tg_obs[247] = vvc;

        float best_pd = max_vis + 1.0f;
        uint pvis_tot = 0u;
        for (uint i = 0; i < 48u; ++i) {
            pvis_tot += tg_pil_vis[i];
            best_pd = min(best_pd, tg_pil_d[i]);
        }
        if (best_pd <= max_vis) {
            float pus = 0.0f; int puc = 0;
            for (uint i = 0; i < 48u; ++i) {
                if (tg_pil_d[i] <= best_pd + 0.35f) { pus += tg_col_u[i]; ++puc; }
            }
            tg_obs[248] = (puc > 0) ? safe_clamp(pus / float(puc), -1.0f, 1.0f) : 0.0f;
            tg_obs[249] = 1.0f / (1.0f + best_pd / 6.0f);
        } else {
            tg_obs[248] = 0.0f; tg_obs[249] = 0.0f;
        }
        tg_obs[250] = float(pvis_tot) / 48.0f;

        int rbins_vis = 0;
        float up_u = 0.0f, up_w = 0.0f, up_p = 0.0f;
        float dn_u = 0.0f, dn_w = 0.0f, dn_p = 0.0f;
        for (uint b = 0; b < 24u; ++b) {
            float rv = tg_obs[212u + b];
            float ub = -1.0f + 2.0f * (float(b) + 0.5f) / 24.0f;
            if (rv > 1e-6f) {
                ++rbins_vis; up_u += ub * rv; up_w += rv; up_p = max(up_p, rv);
            } else if (rv < -1e-6f) {
                ++rbins_vis; float mag = -rv; dn_u += ub * mag; dn_w += mag; dn_p = max(dn_p, mag);
            }
        }
        tg_obs[251] = float(rbins_vis) / 24.0f;
        tg_obs[252] = (up_w > 1e-6f) ? safe_clamp(up_u / up_w, -1.0f, 1.0f) : 0.0f;
        tg_obs[253] = safe_clamp(up_p, 0.0f, 1.0f);
        tg_obs[254] = (dn_w > 1e-6f) ? safe_clamp(dn_u / dn_w, -1.0f, 1.0f) : 0.0f;
        tg_obs[255] = safe_clamp(dn_p, 0.0f, 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
)MSL",
R"MSL(
// ---------------- Kernel 1: 64-Thread-Per-Env Parallel Frustum Obs + Priv Extraction ----------------
kernel void gpu_extract_obs_priv(device const GpuEnvState* envs  [[buffer(0)]],
                                 constant GpuSimConfig& cfg      [[buffer(1)]],
                                 constant GpuTowerData* towers       [[buffer(2)]],
                                 device const float* obs_mean    [[buffer(3)]],
                                 device const float* obs_inv_s   [[buffer(4)]],
                                 device bfloat* out_obs_bf16     [[buffer(5)]],
                                 device bfloat* out_priv_bf16    [[buffer(6)]],
                                 device atomic_float* obs_sum    [[buffer(7)]],
                                 device atomic_float* obs_sq     [[buffer(8)]],
                                 device float* out_raw_debug     [[buffer(9)]],
                                 constant GpuStepRuntime& rt     [[buffer(10)]],
                                 texture2d<float, access::sample> grip_tex [[texture(0)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint tid  [[thread_index_in_threadgroup]]) {
    uint env_idx = tgid;
    if (env_idx >= cfg.n_envs) return;
    constant GpuTowerData& tw = towers[envs[env_idx].layout_idx];

    threadgroup float tg_obs[256];
    threadgroup float tg_priv[64];
    threadgroup float tg_lo_d[48];
    threadgroup float tg_pil_d[48];
    threadgroup float tg_col_u[48];
    threadgroup float tg_ramp_col[48];
    threadgroup uint  tg_pil_vis[48];

    compute_obs_priv_tg(envs[env_idx], cfg, tw, grip_tex, tg_obs, tg_priv, tg_lo_d, tg_pil_d,
                        tg_col_u, tg_ramp_col, tg_pil_vis, tid);

    uint row = rt.obs_row_offset + env_idx;
    uint ob_base = row * kObsDimS;
    uint pr_base = row * kPrivDimS;

    for (uint k = 0; k < 4u; ++k) {
        uint c = tid + k * 64u;
        float raw = tg_obs[c];
        float norm = clamp((raw - obs_mean[c]) * obs_inv_s[c], -10.0f, 10.0f);
        out_obs_bf16[ob_base + c] = bfloat(norm);
        if (rt.sample_mode == 2u)
            reinterpret_cast<device half*>(out_raw_debug)[env_idx * kObsDimS + c] = half(bfloat(norm));
        if (rt.collect_obs_stats != 0u) {
            atomic_fetch_add_explicit(&obs_sum[c], raw, memory_order_relaxed);
            atomic_fetch_add_explicit(&obs_sq[c], raw * raw, memory_order_relaxed);
        }
        if (rt.sample_mode == 1u) {
            out_raw_debug[env_idx * 320u + c] = raw;
        }
    }
    float pv = tg_priv[tid];
    out_priv_bf16[pr_base + tid] = bfloat(pv);
    if (rt.sample_mode == 1u) {
        out_raw_debug[env_idx * 320u + 256u + tid] = pv;
    }
}

// Extract exact terminal obs+priv for truncated environments saved during rollout.
kernel void gpu_extract_trunc_obs_priv(device const GpuEnvState* trunc_envs [[buffer(0)]],
                                       device const uint* trunc_count       [[buffer(1)]],
                                       constant GpuSimConfig& cfg           [[buffer(2)]],
                                       constant GpuTowerData* towers            [[buffer(3)]],
                                       device const float* obs_mean         [[buffer(4)]],
                                       device const float* obs_inv_s        [[buffer(5)]],
                                       device bfloat* out_crit_bf16         [[buffer(6)]],
                                       texture2d<float, access::sample> grip_tex [[texture(0)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       uint tid  [[thread_index_in_threadgroup]]) {
    uint cnt = min(trunc_count[0], kGpuMaxTruncPerUpd);
    if (tgid >= cnt) {
        for (uint k = 0; k < 5u; ++k) out_crit_bf16[tgid * kCritInPadS + tid + k * 64u] = bfloat(0.0f);
        return;
    }

    threadgroup float tg_obs[256];
    threadgroup float tg_priv[64];
    threadgroup float tg_lo_d[48];
    threadgroup float tg_pil_d[48];
    threadgroup float tg_col_u[48];
    threadgroup float tg_ramp_col[48];
    threadgroup uint  tg_pil_vis[48];

    // A compacted timeout belongs to the outgoing episode, even after auto-reset.
    constant GpuTowerData& tw = towers[trunc_envs[tgid].layout_idx];
    compute_obs_priv_tg(trunc_envs[tgid], cfg, tw, grip_tex, tg_obs, tg_priv, tg_lo_d, tg_pil_d,
                        tg_col_u, tg_ramp_col, tg_pil_vis, tid);

    for (uint k = 0; k < 4u; ++k) {
        uint c = tid + k * 64u;
        float norm = clamp((tg_obs[c] - obs_mean[c]) * obs_inv_s[c], -10.0f, 10.0f);
        out_crit_bf16[tgid * kCritInPadS + c] = bfloat(norm);
    }
    out_crit_bf16[tgid * kCritInPadS + 256u + tid] = bfloat(tg_priv[tid]);
}

// ---------------- Kernel 2: Sample Action + Shaper + 8x240Hz RX-7 Step + Camera + Reward + Reset ----------------
kernel void gpu_step_envs(device GpuEnvState* envs          [[buffer(0)]],
                          constant GpuSimConfig& cfg        [[buffer(1)]],
                          constant GpuTowerData* towers         [[buffer(2)]],
                          device const float* actor_z3      [[buffer(3)]], // [N_pad * 64]
                          device const float* actor_b3      [[buffer(4)]], // [64]
                          device const float* log_std_buf   [[buffer(5)]], // [5]
                          device float* ppo_old_y           [[buffer(6)]], // [total_steps * 10]
                          device GpuPpoActionSim* ppo_act   [[buffer(7)]], // [total_steps]
                          device float* buf_rew             [[buffer(8)]], // [total_steps]
                          device uchar* buf_term            [[buffer(9)]], // [total_steps]
                          device uchar* buf_trunc           [[buffer(10)]],// [total_steps]
                          device uchar* ppo_nv              [[buffer(11)]],// [total_steps]
                          device GpuEnvState* trunc_states  [[buffer(12)]],// [kGpuMaxTruncPerUpd]
                          device uint* trunc_step_idx       [[buffer(13)]],// [kGpuMaxTruncPerUpd]
                          device atomic_uint* trunc_cnt     [[buffer(14)]],// [1]
                          device atomic_float* roll_stats   [[buffer(15)]],// [16]
                          constant GpuStepRuntime& rt       [[buffer(16)]],
                          device GpuTrailRing* trails       [[buffer(17)]],// [N_envs]
                          texture2d<float, access::sample> grip_tex [[texture(0)]],
                          uint env_idx [[thread_position_in_grid]]) {
    if (env_idx >= cfg.n_envs) return;

    GpuEnvState e = envs[env_idx];
    constant GpuTowerData& tw = towers[e.layout_idx];
    device GpuTrailRing& trail = trails[env_idx];
    uint s0 = e.rng_s0, s1 = e.rng_s1;
    uint step_idx = rt.step_t * cfg.n_envs + env_idx;

    // 1. Read actor logits y[0..9] and sample action (or deterministic decode in self-test)
    float y[10];
    uint ab = env_idx * kActOutPadS;
    for (uint j = 0; j < 10u; ++j) {
        y[j] = actor_z3[ab + j] + actor_b3[j];
        ppo_old_y[step_idx * 10u + j] = y[j];
    }

    GpuPpoActionSim ga;
    ga.pad = 0u;
    if (rt.sample_mode == 1u) {
        for (uint i = 0; i < 5u; ++i) ga.z[i] = y[kContIdxS[i]];
        ga.log_prob = 0.0f;
        ga.btn_a = (y[3] > 0.0f) ? 1u : 0u;
        ga.btn_x = (y[4] > 0.0f) ? 1u : 0u;
        ga.shift_cat = (cfg.allow_shift != 0u && (y[5] > 0.0f || y[6] > 0.0f)) ? ((y[5] >= y[6]) ? 1u : 2u) : 0u;
        ga.btn_y = (cfg.allow_cam_switch != 0u && y[9] > 0.0f) ? 1u : 0u;
    } else {
        float lp = 0.0f;
        for (uint i = 0; i < 5u; ++i) {
            float ls = clamp(log_std_buf[i], -1.45f, -0.15f);
            float sd = exp(ls);
            float eps = sim_rng_normal(s0, s1);
            ga.z[i] = y[kContIdxS[i]] + sd * eps;
            lp += -0.5f * eps * eps - ls - kHalfLog2PiS;
        }
        float pa = sigmoid_s(y[3]);
        ga.btn_a = (sim_rng_u01(s0, s1) < pa) ? 1u : 0u;
        lp += (ga.btn_a != 0u) ? -softplus_s(-y[3]) : -softplus_s(y[3]);
        float px = sigmoid_s(y[4]);
        ga.btn_x = (sim_rng_u01(s0, s1) < px) ? 1u : 0u;
        lp += (ga.btn_x != 0u) ? -softplus_s(-y[4]) : -softplus_s(y[4]);
        if (cfg.allow_shift != 0u) {
            float m = max(0.0f, max(y[5], y[6]));
            float e0 = exp(-m), e1 = exp(y[5] - m), e2 = exp(y[6] - m);
            float iv = 1.0f / (e0 + e1 + e2);
            float q0 = e0 * iv, q1 = e1 * iv, q2 = e2 * iv;
            float u = sim_rng_u01(s0, s1);
            if (u < q0) { ga.shift_cat = 0u; lp += log(max(q0, 1e-8f)); }
            else if (u < q0 + q1) { ga.shift_cat = 1u; lp += log(max(q1, 1e-8f)); }
            else { ga.shift_cat = 2u; lp += log(max(q2, 1e-8f)); }
        } else {
            ga.shift_cat = 0u;
        }
        if (cfg.allow_cam_switch != 0u) {
            float py = sigmoid_s(y[9]);
            ga.btn_y = (sim_rng_u01(s0, s1) < py) ? 1u : 0u;
            lp += (ga.btn_y != 0u) ? -softplus_s(-y[9]) : -softplus_s(y[9]);
        } else {
            ga.btn_y = 0u;
        }
        ga.log_prob = lp;
    }
    ppo_act[step_idx] = ga;

    // 2. action_to_controller + AiInputShaper::apply + ControllerAdapter
    float phi_before = env_potential_gpu(e, tw, cfg);

    int raw_lx = quant_signed(precise::tanh(ga.z[0]));
    int raw_rt = quant_trigger(sigmoid_s(ga.z[1]));
    int raw_lt = quant_trigger(sigmoid_s(ga.z[2]));
    bool raw_ba = (ga.btn_a != 0u);
    bool raw_bx = (ga.btn_x != 0u);
    bool raw_rb = false, raw_lb = false;
    if (e.shift_cooldown > 0) e.shift_cooldown -= 1;
    else if (ga.shift_cat == 1u) { raw_rb = true; e.shift_cooldown = 7; }
    else if (ga.shift_cat == 2u) { raw_lb = true; e.shift_cooldown = 7; }
    int raw_rx = quant_signed(precise::tanh(ga.z[3]));
    int raw_ry = quant_signed(precise::tanh(ga.z[4]));
    bool raw_by = false;
    if (e.cam_cooldown > 0) e.cam_cooldown -= 1;
    else if (ga.btn_y != 0u) { raw_by = true; e.cam_cooldown = 30; }

    // AiInputShaper
    float raw_st = safe_clamp(float(raw_lx) / kAxisMax, -1.0f, 1.0f);
    bool returning = (raw_st * e.aish_steer_goal < 0.0f) || (fabs(raw_st) < fabs(e.aish_steer_goal));
    float st_step = (returning ? cfg.sh_steer_return_rate : cfg.sh_steer_wind_rate) * kCtrlDt;
    e.aish_steer_goal = clamp(approach_f(e.aish_steer_goal, raw_st, st_step), -1.0f, 1.0f);
    e.aish_steer_out = (cfg.sh_steer_ema_alpha > 0.0f)
                           ? clamp(e.aish_steer_out + cfg.sh_steer_ema_alpha * (e.aish_steer_goal - e.aish_steer_out), -1.0f, 1.0f)
                           : e.aish_steer_goal;

    float rgas = safe_clamp(float(raw_rt) / kAxisMax, 0.0f, 1.0f);
    float rbrk = safe_clamp(float(raw_lt) / kAxisMax, 0.0f, 1.0f);
    if (cfg.sh_pedal_deadband > 0.0f) {
        if (fabs(rgas - e.aish_gas_cmd) > cfg.sh_pedal_deadband) e.aish_gas_cmd = rgas;
        if (fabs(rbrk - e.aish_brake_cmd) > cfg.sh_pedal_deadband) e.aish_brake_cmd = rbrk;
        rgas = e.aish_gas_cmd; rbrk = e.aish_brake_cmd;
    } else { e.aish_gas_cmd = rgas; e.aish_brake_cmd = rbrk; }
    if (cfg.sh_pedal_ema_alpha > 0.0f) {
        e.aish_gas_ema += cfg.sh_pedal_ema_alpha * (rgas - e.aish_gas_ema);
        e.aish_brake_ema += cfg.sh_pedal_ema_alpha * (rbrk - e.aish_brake_ema);
        rgas = e.aish_gas_ema; rbrk = e.aish_brake_ema;
    } else { e.aish_gas_ema = rgas; e.aish_brake_ema = rbrk; }
    e.aish_throttle = (rgas > e.aish_throttle) ? min(rgas, e.aish_throttle + cfg.sh_throttle_on_rate * kCtrlDt)
                                               : max(rgas, e.aish_throttle - cfg.sh_throttle_off_rate * kCtrlDt);
    e.aish_brake = (rbrk > e.aish_brake) ? min(rbrk, e.aish_brake + cfg.sh_brake_on_rate * kCtrlDt)
                                         : max(rbrk, e.aish_brake - cfg.sh_brake_off_rate * kCtrlDt);

    bool prev_hb = (e.aish_hb != 0u);
    float prev_st = float(e.pad_lx) / kAxisMax;
    bool hb = prev_hb;
    if (raw_ba != hb) {
        if (raw_ba) {
            if (e.aish_hb_off + 1e-5f >= max(0.0f, cfg.sh_handbrake_min_off)) { hb = true; e.aish_hb_on = 0.0f; }
        } else if (e.aish_hb_on + 1e-5f >= max(0.0f, cfg.sh_handbrake_min_on)) {
            hb = false; e.aish_hb_off = 0.0f;
        }
    }
    e.aish_hb = hb ? 1u : 0u;
    bool hb_toggled = (hb != prev_hb);
    if (hb) e.aish_hb_on = min(e.aish_hb_on + kCtrlDt, 10.0f);
    else e.aish_hb_off = min(e.aish_hb_off + kCtrlDt, 10.0f);

    float rcx = safe_clamp(float(raw_rx) / kAxisMax, -1.0f, 1.0f);
    float rcy = safe_clamp(float(raw_ry) / kAxisMax, -1.0f, 1.0f);
    float cstep = cfg.sh_camera_rate * kCtrlDt;
    e.aish_cam_goal_x = clamp(approach_f(e.aish_cam_goal_x, rcx, cstep), -1.0f, 1.0f);
    e.aish_cam_goal_y = clamp(approach_f(e.aish_cam_goal_y, rcy, cstep), -1.0f, 1.0f);
    e.aish_cam_x = (cfg.sh_camera_ema_alpha > 0.0f) ? clamp(e.aish_cam_x + cfg.sh_camera_ema_alpha * (e.aish_cam_goal_x - e.aish_cam_x), -1.0f, 1.0f) : e.aish_cam_goal_x;
    e.aish_cam_y = (cfg.sh_camera_ema_alpha > 0.0f) ? clamp(e.aish_cam_y + cfg.sh_camera_ema_alpha * (e.aish_cam_goal_y - e.aish_cam_y), -1.0f, 1.0f) : e.aish_cam_goal_y;

    e.pad_lx = quant_signed(e.aish_steer_out);
    e.pad_rt = quant_trigger(e.aish_throttle);
    e.pad_lt = quant_trigger(e.aish_brake);
    e.pad_rx = quant_signed(e.aish_cam_x);
    e.pad_ry = quant_signed(e.aish_cam_y);
    e.pad_btns = (hb ? 1u : 0u) | (raw_bx ? 2u : 0u) | (raw_lb ? 4u : 0u) | (raw_rb ? 8u : 0u) | (raw_by ? 16u : 0u);

    // ControllerAdapter::apply_camera_input
    float crx = apply_dz(float(e.pad_rx) / kAxisMax, 0.12f);
    float cry = apply_dz(float(e.pad_ry) / kAxisMax, 0.12f);
    bool prev_y = (e.adp_flags & 4u) != 0u;
    bool y_edge = raw_by && !prev_y;
    if (y_edge) { e.cam_mode = (e.cam_mode + 1u) & 3u; e.cam_snap = 1u; }
    float max_cy = (e.cam_mode == 3u) ? 1.15f : 1.85f;
    e.cam_look_yaw_target = -crx * max_cy;
    e.cam_zoom_target = cry;

    // ControllerAdapter::to_control_input
    float csx = apply_dz(float(e.pad_lx) / kAxisMax, 0.12f);
    float ctrl_steer = (fabs(csx) > 0.0f) ? clamp(-csx, -1.0f, 1.0f) : 0.0f;
    bool ctrl_analog = (fabs(csx) > 0.0f);
    float ctrl_thr = clamp01(apply_dz(float(max(e.pad_rt, 0)) / kAxisMax, 0.05f));
    float ctrl_brk = clamp01(apply_dz(float(max(e.pad_lt, 0)) / kAxisMax, 0.05f));
    float ctrl_hb = hb ? 1.0f : 0.0f;
    float ctrl_cl = raw_bx ? 1.0f : 0.0f;
    bool prev_lb = (e.adp_flags & 1u) != 0u;
    bool prev_rb = (e.adp_flags & 2u) != 0u;
    int ctrl_shift = ((raw_rb && !prev_rb) && !(raw_lb && !prev_lb)) ? 1 : (((raw_lb && !prev_lb) && !(raw_rb && !prev_rb)) ? -1 : 0);
    e.adp_flags = (raw_lb ? 1u : 0u) | (raw_rb ? 2u : 0u) | (raw_by ? 4u : 0u);

    bool ctrl_toggle_auto = false;
    if (e.trans_synced == 0) {
        e.trans_synced = 1;
        if (int(cfg.manual_transmission) != e.manual) ctrl_toggle_auto = true;
    }

    // 3. 8 x 240 Hz substeps!
    float step_reward = 0.0f;
    bool crashed = false, ramp_entered = false, floor_changed = false;
    int new_flips = 0;
    bool connected = is_tower_connected(e);

    for (int sub = 0; sub < 8; ++sub) {
        float prev_combo = e.sc_combo;
        float prev_mult = e.sc_multiplier;
        float prev_pts = e.sc_total + prev_combo;
        int prev_rmp = e.ramp_index;
        int prev_fl = e.floor_index;
        int prev_flips = e.sc_rapid_flips;

        // shape_input
        e.sh_in_throttle = approach_f(e.sh_in_throttle, ctrl_thr, 7.0f * kDt);
        e.sh_in_brake = approach_f(e.sh_in_brake, ctrl_brk, 9.0f * kDt);
        e.sh_in_handbrake = approach_f(e.sh_in_handbrake, ctrl_hb, 20.0f * kDt);
        e.sh_in_clutch = approach_f(e.sh_in_clutch, ctrl_cl, 25.0f * kDt);
        if (ctrl_analog) {
            e.sh_in_steer = clamp(0.65f * ctrl_steer + 0.35f * ctrl_steer * ctrl_steer * ctrl_steer, -1.0f, 1.0f);
            e.sh_in_analog_steer = 1;
        } else {
            bool ret = (fabs(ctrl_steer) < fabs(e.sh_in_steer)) || (ctrl_steer * e.sh_in_steer < 0.0f);
            e.sh_in_steer = approach_f(e.sh_in_steer, ctrl_steer, (ret ? 9.0f : 5.0f) * kDt);
            e.sh_in_analog_steer = 0;
        }

        // Surface grip & slope gravity
        int fl_slot = active_floor_slot(e);
        float4 wgrip = float4(1.0f);
        if (e.ramp_index < 0 && (tw.floors[fl_slot].flags & 4u) != 0u) {
            float cy = cos(e.yaw), sy = sin(e.yaw);
            float2 o0 = wheel_offset_gpu(cfg, 0), o1 = wheel_offset_gpu(cfg, 1);
            float2 o2 = wheel_offset_gpu(cfg, 2), o3 = wheel_offset_gpu(cfg, 3);
            wgrip = float4(
                surface_grip_at_gpu(float2(e.pos_x + cy * o0.x - sy * o0.y, e.pos_y + sy * o0.x + cy * o0.y), grip_tex),
                surface_grip_at_gpu(float2(e.pos_x + cy * o1.x - sy * o1.y, e.pos_y + sy * o1.x + cy * o1.y), grip_tex),
                surface_grip_at_gpu(float2(e.pos_x + cy * o2.x - sy * o2.y, e.pos_y + sy * o2.x + cy * o2.y), grip_tex),
                surface_grip_at_gpu(float2(e.pos_x + cy * o3.x - sy * o3.y, e.pos_y + sy * o3.x + cy * o3.y), grip_tex));
        }
        float2 grade_acc = float2(0.0f);
        if (connected && e.ramp_index >= 0 && e.ramp_index < int(kGpuMaxRamps)) {
            float zt, dzdy;
            ramp_sample(tw.ramps[e.ramp_index], e.pos_y, zt, dzdy);
            grade_acc = float2(0.0f, -kGravity * dzdy / (1.0f + dzdy * dzdy));
        }

        float prev_px = e.pos_x, prev_py = e.pos_y, prev_yaw = e.yaw;
        int prev_f_sw = e.floor_index, prev_r_sw = e.ramp_index;

        step_vehicle_gpu(cfg, e, e.sh_in_throttle, e.sh_in_brake, e.sh_in_handbrake, e.sh_in_clutch,
                         e.sh_in_steer, (sub == 0) ? ctrl_shift : 0, (sub == 0) ? ctrl_toggle_auto : false,
                         wgrip, grade_acc);

        // Anti-tunneling sweep
        float hx_r = cfg.half_length + fabs(cfg.box_center_x);
        float rad = sqrt(hx_r * hx_r + cfg.half_width * cfg.half_width);
        float dyaw = wrap_angle(e.yaw - prev_yaw);
        float travel = length(float2(e.pos_x - prev_px, e.pos_y - prev_py)) + fabs(dyaw) * rad;
        int n_sw = clamp(int(ceil(travel / kMaxSweepStep)), 1, 64);
        int pfl = prev_f_sw, prmp = prev_r_sw;
        GpuContact sw_c;
        sw_c.hit = false; sw_c.normal = float2(0.0f); sw_c.depth = 0.0f; sw_c.point = float2(0.0f);
        for (int k = 1; k <= n_sw; ++k) {
            float tf = float(k) / float(n_sw);
            float2 pp = (k == n_sw) ? float2(e.pos_x, e.pos_y) : mix(float2(prev_px, prev_py), float2(e.pos_x, e.pos_y), tf);
            float pyaw = (k == n_sw) ? e.yaw : wrap_angle(prev_yaw + dyaw * tf);
            advance_surface_mode_gpu(pp, connected, tw, pfl, prmp);
            int pslot = connected ? clamp(pfl, 0, 6) : 7;
            GpuContact h = probe_contact_gpu(make_car_obb(pp, pyaw, cfg), pslot, prmp, connected, tw);
            if (h.hit) {
                e.pos_x = pp.x; e.pos_y = pp.y; e.yaw = pyaw;
                e.floor_index = pfl; e.ramp_index = prmp;
                sw_c = h;
                break;
            }
        }
        if (!sw_c.hit) { e.floor_index = pfl; e.ramp_index = prmp; }

        // Resolve up to 8 contacts
        bool touched = false;
        float max_imp = 0.0f, max_spd = 0.0f;
        float inv_m = 1.0f / cfg.mass, inv_i = 1.0f / cfg.yaw_inertia;
        for (int iter = 0; iter < 8; ++iter) {
            int cslot = active_floor_slot(e);
            GpuContact c = (iter == 0) ? sw_c : probe_contact_gpu(make_car_obb(float2(e.pos_x, e.pos_y), e.yaw, cfg), cslot, e.ramp_index, connected, tw);
            if (!c.hit) break;
            touched = true;
            float2 r = c.point - float2(e.pos_x, e.pos_y);
            float2 vc = float2(e.vel_x, e.vel_y) + cross_w(e.yaw_rate, r);
            float vn = dot(vc, c.normal);
            if (vn < 0.0f) {
                float rn = cross2(r, c.normal);
                float kn = inv_m + rn * rn * inv_i;
                if (kn > 0.0f) {
                    float rs = clamp((-vn - 1.0f) / 1.5f, 0.0f, 1.0f);
                    float jn = -(1.0f + kRestitution * rs) * vn / kn;
                    e.vel_x += c.normal.x * (jn * inv_m);
                    e.vel_y += c.normal.y * (jn * inv_m);
                    e.yaw_rate += rn * jn * inv_i;
                    float nimp = jn;
                    max_spd = max(max_spd, -vn);

                    float2 t = perp2(c.normal);
                    float2 v2 = float2(e.vel_x, e.vel_y) + cross_w(e.yaw_rate, r);
                    float vt = dot(v2, t);
                    float rt_c = cross2(r, t);
                    float kt = inv_m + rt_c * rt_c * inv_i;
                    if (kt > 0.0f) {
                        float lim = kWallFriction * jn;
                        float jt = clamp(-vt / kt, -lim, lim);
                        e.vel_x += t.x * (jt * inv_m);
                        e.vel_y += t.y * (jt * inv_m);
                        e.yaw_rate += rt_c * jt * inv_i;
                    }
                    float vna = dot(float2(e.vel_x, e.vel_y) + cross_w(e.yaw_rate, r), c.normal);
                    if (vna < 0.0f) {
                        float jc = -vna / kn;
                        e.vel_x += c.normal.x * (jc * inv_m);
                        e.vel_y += c.normal.y * (jc * inv_m);
                        e.yaw_rate += rn * jc * inv_i;
                        nimp += jc;
                    }
                    max_imp = max(max_imp, nimp);
                }
            }
            e.pos_x += c.normal.x * (c.depth + 1e-4f);
            e.pos_y += c.normal.y * (c.depth + 1e-4f);
        }

        advance_surface_mode_gpu(float2(e.pos_x, e.pos_y), connected, tw, e.floor_index, e.ramp_index);
        sync_surface_gpu(e, tw);
        e.last_impact = max_imp;

        int post_slot = active_floor_slot(e);
        float ccs = tw.floors[post_slot].combo_crash_speed;
        bool combo_crash = (max_spd > ccs);
        float pgap = 1e30f;
        int pid = -1;
        if (!combo_crash && !touched && e.ramp_index < 0 && e.gear > 0 &&
            (e.vel_x * e.vel_x + e.vel_y * e.vel_y) > 20.25f) {
            pillar_clearance_gpu(make_car_obb(float2(e.pos_x, e.pos_y), e.yaw, cfg), post_slot, kPillarClipGap, tw, pgap, pid);
        }
        update_drift_score_gpu(e, trail, combo_crash, pgap, touched, pid);

        if (prev_rmp < 0 && e.ramp_index >= 0 && e.pk_total > 0 && ((e.pk_flags & 1u) == 0u)) {
            e.pk_flags |= 8u;
            e.sc_early_ramps += 1;
            if (!combo_crash && e.sc_combo > 0.0f) {
                e.sc_combo *= kEarlyRampComboKeep;
                e.sc_drift_time *= kEarlyRampComboKeep;
                float mcap_e = min(kMaxTowerMultiplier, 5.0f + kFloorMultiplierBoost * float(max(e.sc_floor_changes, e.sc_floors_cleared)));
                e.sc_multiplier = min(mcap_e, 1.0f + 0.5f * floor(e.sc_drift_time * 0.5f));
            }
        }

        if (e.ramp_index < 0 && e.floor_index != prev_fl && connected) {
            spawn_floor_pickups_gpu(e, active_floor_slot(e), float2(e.pos_x, e.pos_y), tw);
        }

        if (!combo_crash && e.ramp_index < 0 && e.pk_total > 0) {
            float r2 = kPickupRadius * kPickupRadius;
            for (int pi = 0; pi < e.pk_total; ++pi) {
                if ((e.pk_collected_mask & (1u << uint(pi))) != 0u) continue;
                float2 dp = float2(e.pos_x - e.pk_x[pi], e.pos_y - e.pk_y[pi]);
                if (dot(dp, dp) <= r2) {
                    e.pk_collected_mask |= (1u << uint(pi));
                    e.pk_collected += 1;
                    e.pk_flags |= 2u;
                    bool dr_now = (e.sc_flags & 1) != 0;
                    float mult = max(e.sc_multiplier, 1.0f);
                    float dsc = dr_now ? 1.5f : 1.0f;
                    e.sc_combo += kPickupBasePoints * mult * dsc;
                    e.sc_idle_time = 0.0f;
                    if (dr_now) {
                        e.sc_drift_time += 1.0f;
                        float mcap_p = min(kMaxTowerMultiplier, 5.0f + kFloorMultiplierBoost * float(max(e.sc_floor_changes, e.sc_floors_cleared)));
                        e.sc_multiplier = min(mcap_p, 1.0f + 0.5f * floor(e.sc_drift_time * 0.5f));
                    }
                    if (e.sc_visited_mask == 0u && e.floor_index >= 0 && e.floor_index < 8) {
                        e.sc_visited_mask = 1u << uint(e.floor_index);
                    }
                    if (e.pk_collected >= e.pk_total) e.pk_flags |= 1u;
                }
            }
        }

        // DriftEnv per-substep reward
        if (prev_rmp < 0 && e.ramp_index >= 0) { ramp_entered = true; e.entered_ramp_ep = 1; }
        bool went_up_bank = false;
        if (e.floor_index != prev_fl) {
            // A free ramp drill or a back-and-forth bank cannot earn the descent chain.
            bool earned = (e.pk_flags & (4u | 16u)) == 4u && e.floor_index < prev_fl &&
                          (e.ep_visited_mask & (1u << uint(e.floor_index))) == 0u;
            went_up_bank = (e.pk_flags & 4u) != 0u && e.floor_index > prev_fl;
            e.pk_flags &= ~(16u | 32u);
            if (earned) e.pk_flags |= 32u;
            floor_changed = true;
            e.ep_visited_mask |= (1u << uint(clamp(e.floor_index, 0, 7)));
        }
        float now_pts = e.sc_total + e.sc_combo;
        float hth = cfg.mass * ccs * 0.55f;
        if (combo_crash) {
            crashed = true;
            float crash_pen = (cfg.descent_reward != 0u) ? 36.0f : 18.0f;
            step_reward -= (prev_combo / 50.0f) + crash_pen;
            break;
        }
        if (max_imp > 50.0f) step_reward -= 0.60f * min(max_imp / max(hth, 1.0f), 1.0f);
        float score_div = (cfg.descent_reward != 0u) ? 250.0f : 50.0f;
        step_reward += (now_pts - prev_pts) / score_div;
        float dn_bank_bon = (cfg.descent_reward != 0u) ? 96.0f : 48.0f;
        if (cfg.drift_style != 0u) {
            float ms = clamp((prev_mult - 1.0f) * 0.5f, 0.0f, 1.0f);
            dn_bank_bon = 24.0f + 72.0f * ms;
        }
        float up_bank_pen = (cfg.descent_reward != 0u) ? 36.0f : 24.0f;
        if ((e.pk_flags & 4u) != 0u) step_reward += (e.pk_flags & 32u) != 0u ? dn_bank_bon : 8.0f;
        if (went_up_bank) step_reward -= up_bank_pen;
        if ((e.pk_flags & 2u) != 0u) {
            if (cfg.drift_style != 0u) {
                step_reward += ((e.sc_flags & 1) != 0) ? 6.0f : 0.5f;
            } else {
                step_reward += ((e.sc_flags & 1) != 0) ? 2.5f : 1.5f;
            }
            if ((e.pk_flags & 1u) != 0u) step_reward += 6.0f;
            if ((e.pk_flags & 32u) != 0u) step_reward += 12.0f;
            e.pk_flags &= ~32u;
        }
        if ((e.pk_flags & 8u) != 0u) step_reward -= 18.0f;
        if (e.sc_rapid_flips > prev_flips) {
            int df = e.sc_rapid_flips - prev_flips;
            new_flips += df;
            step_reward -= ((e.sc_zigzag_heat > 0.50f || e.ramp_index >= 0) ? 4.5f : 2.8f) * float(df);
        }
        if ((e.sc_flags & 8) != 0) step_reward -= 0.025f;
        if ((e.sc_flags & 16) != 0) step_reward -= 0.120f;
        if ((e.sc_flags & 4) != 0) step_reward -= 0.040f;
    }

    // 4. Camera update, stall/anti-exploit penalties & PBRS
    if (hb_toggled) step_reward -= 0.18f;
    if (e.step_count > 0) {
        float dst_abs = fabs(float(e.pad_lx) / kAxisMax - prev_st);
        if (dst_abs > 0.14f) step_reward -= 1.8f * (dst_abs - 0.14f);
    }
    e.step_count += 1;
    update_camera_gpu(e, kCtrlDt, tw);
    float speed = length(float2(e.vel_x, e.vel_y));
    bool drifting = (e.sc_flags & 1) != 0;
    if (!crashed) {
        if (speed < 4.5f && !drifting) e.stall_steps += (speed < 1.8f) ? 2 : 1;
        else e.stall_steps = 0;
    }
    bool stalled = !crashed && (e.stall_steps >= 45);
    if (!crashed && e.stall_steps > 12) step_reward -= 0.05f;
    if (stalled && e.recovery_steps <= 0) step_reward -= 10.0f;

    if (hb) {
        e.hb_hold_steps += 1;
        if (e.hb_hold_steps > 15 || speed < 5.0f) step_reward -= 0.10f;
    } else e.hb_hold_steps = 0;
    if (raw_bx && e.shift_timer <= 0.0f) {
        e.clutch_hold_steps += 1;
        if (e.clutch_hold_steps > 10) step_reward -= 0.06f;
    } else e.clutch_hold_steps = 0;
    if (!crashed && !drifting && e.sc_combo <= 0.0f && e.ramp_index < 0) {
        e.cruise_steps += 1;
        if (e.cruise_steps > 75) step_reward -= 0.025f;
    } else e.cruise_steps = 0;

    // Match curriculum::Recovery. Keep the physical state, action history and
    // PPO bootstrap intact during the single bounded recovery window.
    bool terminated = crashed || stalled;
    bool continued = e.recovery_steps < 0 && stalled;
    bool escaped = false;
    if (continued) {
        e.recovery_steps = 120;
        e.recovery_x = e.pos_x; e.recovery_y = e.pos_y;
        terminated = false;
    } else if (e.recovery_steps > 0 && !crashed) {
        float2 delta = float2(e.pos_x - e.recovery_x, e.pos_y - e.recovery_y);
        escaped = (e.sc_flags & 4) == 0 && e.gear > 0 && speed >= 4.5f && dot(delta, delta) >= 16.0f;
        if (escaped) {
            step_reward += drifting ? 3.0f : 1.5f;
            e.recovery_steps = 0;
            terminated = false;
        } else {
            terminated = --e.recovery_steps == 0;
            if (terminated) step_reward -= 10.0f;
        }
    }
    if (!crashed && cfg.descent_reward != 0u && speed < 1.0f && !drifting && e.step_count > 30) {
        step_reward -= 0.04f;
    }
    if (!crashed && cfg.drift_style != 0u && drifting && speed >= 5.0f && (e.sc_flags & (4 | 8 | 16)) == 0) {
        float ab_deg = fabs(body_slip_angle_s(float2(e.vel_x, e.vel_y), e.yaw)) * (180.0f / kPi);
        if (ab_deg >= 15.0f && ab_deg <= 60.0f) step_reward += 0.06f;
    }
    float phi_after = terminated ? 0.0f : env_potential_gpu(e, tw, cfg);
    step_reward += cfg.gamma * phi_after - phi_before;
    bool truncated = !terminated && (e.step_count >= cfg.max_steps);

    float shaped_st = float(e.pad_lx) / kAxisMax;
    float dst_sq = (rt.step_t > 0u) ? ((shaped_st - e.prev_shaped_steer) * (shaped_st - e.prev_shaped_steer)) : 0.0f;
    e.prev_shaped_steer = shaped_st;

    bool recorded_trunc = false;
    if (rt.disable_auto_reset == 0u && truncated) {
        uint tslot = atomic_fetch_add_explicit(trunc_cnt, 1u, memory_order_relaxed);
        if (tslot < kGpuMaxTruncPerUpd) {
            trunc_states[tslot] = e;
            trunc_step_idx[tslot] = step_idx;
            recorded_trunc = true;
        }
    }

    buf_rew[step_idx] = step_reward;
    buf_term[step_idx] = (terminated || (truncated && !recorded_trunc && rt.disable_auto_reset == 0u)) ? 1u : 0u;
    buf_trunc[step_idx] = recorded_trunc ? 1u : 0u;
    ppo_nv[step_idx] = (rt.is_last == 0u && !terminated && !truncated) ? 1u : 0u;

    // Telemetry accumulation (SIMD-reduced before atomic add -> minimal contention!)
    float st_cr = simd_sum(crashed ? 1.0f : 0.0f);
    float st_rmp = simd_sum(ramp_entered ? 1.0f : 0.0f);
    float st_fl = simd_sum(floor_changed ? 1.0f : 0.0f);
    float st_zz = simd_sum(float(new_flips));
    float st_zzs = simd_sum(((e.sc_flags & 16) != 0) ? 1.0f : 0.0f);
    float st_cs = simd_sum(((e.sc_flags & 8) != 0) ? 1.0f : 0.0f);
    float st_dr = simd_sum(drifting ? 1.0f : 0.0f);
    float st_kmh = simd_sum(speed * 3.6f);
    float st_beta = simd_sum(drifting ? e.sc_angle_deg : 0.0f);
    float st_stsq = simd_sum(dst_sq);
    float st_ast = simd_sum(fabs(precise::tanh(ga.z[0])));
    float st_ath = simd_sum(sigmoid_s(ga.z[1]));
    float st_abr = simd_sum(sigmoid_s(ga.z[2]));
    float st_ahb = simd_sum(hb ? 1.0f : 0.0f);
    float st_cont = simd_sum(continued ? 1.0f : 0.0f);
    float st_escape = simd_sum(escaped ? 1.0f : 0.0f);
    if (simd_is_first()) {
        if (st_cont != 0.0f) atomic_fetch_add_explicit(&roll_stats[14], st_cont, memory_order_relaxed);
        if (st_escape != 0.0f) atomic_fetch_add_explicit(&roll_stats[15], st_escape, memory_order_relaxed);
        if (st_cr != 0.0f) atomic_fetch_add_explicit(&roll_stats[0], st_cr, memory_order_relaxed);
        if (st_rmp != 0.0f) atomic_fetch_add_explicit(&roll_stats[1], st_rmp, memory_order_relaxed);
        if (st_fl != 0.0f) atomic_fetch_add_explicit(&roll_stats[2], st_fl, memory_order_relaxed);
        if (st_zz != 0.0f) atomic_fetch_add_explicit(&roll_stats[3], st_zz, memory_order_relaxed);
        if (st_zzs != 0.0f) atomic_fetch_add_explicit(&roll_stats[4], st_zzs, memory_order_relaxed);
        if (st_cs != 0.0f) atomic_fetch_add_explicit(&roll_stats[5], st_cs, memory_order_relaxed);
        if (st_dr != 0.0f) atomic_fetch_add_explicit(&roll_stats[6], st_dr, memory_order_relaxed);
        atomic_fetch_add_explicit(&roll_stats[7], st_kmh, memory_order_relaxed);
        if (st_beta != 0.0f) atomic_fetch_add_explicit(&roll_stats[8], st_beta, memory_order_relaxed);
        if (st_stsq != 0.0f) atomic_fetch_add_explicit(&roll_stats[9], st_stsq, memory_order_relaxed);
        atomic_fetch_add_explicit(&roll_stats[10], st_ast, memory_order_relaxed);
        atomic_fetch_add_explicit(&roll_stats[11], st_ath, memory_order_relaxed);
        atomic_fetch_add_explicit(&roll_stats[12], st_abr, memory_order_relaxed);
        if (st_ahb != 0.0f) atomic_fetch_add_explicit(&roll_stats[13], st_ahb, memory_order_relaxed);
    }

    e.rng_s0 = s0; e.rng_s1 = s1;
    if (rt.disable_auto_reset == 0u && (terminated || truncated)) {
        int nlv = pick_level_gpu(cfg, env_idx, e.rng_s0, e.rng_s1);
        if (++e.layout_idx == cfg.layout_count) e.layout_idx = 0u;
        reset_env_state_gpu(e, nlv, (cfg.skidpad_stage != 0u), cfg, towers[e.layout_idx]);
    }
    envs[env_idx] = e;
}

// ---------------- Kernel 3: Scatter Truncated Bootstrap Values + Reverse-Time GPU GAE ----------------
kernel void gpu_scatter_trunc_vals(device const uint* trunc_step_idx [[buffer(0)]],
                                   device const uint* trunc_cnt      [[buffer(1)]],
                                   device const float* trunc_v_in    [[buffer(2)]],
                                   device float* buf_trunc_v         [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    uint cnt = min(trunc_cnt[0], kGpuMaxTruncPerUpd);
    if (gid >= cnt) return;
    buf_trunc_v[trunc_step_idx[gid]] = trunc_v_in[gid];
}

// Packs pre-normalized BF16 obs[256] + BF16 priv[64] -> crit_bf16[320] using vectorized bfloat4!
kernel void pack_bf16_crit_in(device const bfloat4* obs_bf16  [[buffer(0)]],
                              device const bfloat4* priv_bf16 [[buffer(1)]],
                              device bfloat4* crit_bf16       [[buffer(2)]],
                              constant uint4& dims            [[buffer(3)]], // n_valid, n_pad, row_offset, 0
                              uint gid [[thread_position_in_grid]]) {
    constexpr uint kCols4 = kCritInPadS >> 2u; // 80 bfloat4 per row
    uint total = dims.y * kCols4;
    if (gid >= total) return;
    uint r = gid / kCols4;
    uint c4 = gid % kCols4;
    if (r >= dims.x) {
        crit_bf16[gid] = bfloat4(float4(0.0f));
        return;
    }
    uint sr = dims.z + r;
    crit_bf16[gid] = (c4 < 64u) ? obs_bf16[sr * 64u + c4] : priv_bf16[sr * 16u + (c4 - 64u)];
}

// Computes reverse-time GAE for all envs on GPU + reduces adv_sum, adv_sq, ret_sum, ret_sq, res_sum, res_sq!
kernel void gpu_gae_compute(device const float* buf_rew     [[buffer(0)]],
                            device const float* buf_val     [[buffer(1)]], // [total_steps + n_envs]
                            device const float* buf_trunc_v [[buffer(2)]], // [total_steps]
                            device const uchar* buf_term    [[buffer(3)]],
                            device const uchar* buf_trunc   [[buffer(4)]],
                            device float* out_adv           [[buffer(5)]],
                            device float* out_ret           [[buffer(6)]],
                            device atomic_float* gae_stats  [[buffer(7)]], // [8]: asum,asq,rsum,rsq,esum,esq
                            constant uint4& dims            [[buffer(8)]], // n_envs, horizon, total_steps, 0
                            constant float2& gl             [[buffer(9)]], // gamma, gae_lambda
                            uint e [[thread_position_in_grid]]) {
    if (e >= dims.x) return;
    uint n_envs = dims.x, horizon = dims.y, total_steps = dims.z;
    float gm = gl.x, lam = gl.y;
    float gae = 0.0f;
    float l_asum = 0.0f, l_asq = 0.0f;
    float l_rsum = 0.0f, l_rsq = 0.0f;
    float l_esum = 0.0f, l_esq = 0.0f;

    for (uint rev = 0u; rev < horizon; ++rev) {
        uint t = horizon - 1u - rev;
        uint idx = t * n_envs + e;
        float nv = 0.0f, msk = 1.0f;
        if (buf_term[idx] != 0u) { nv = 0.0f; msk = 0.0f; }
        else if (buf_trunc[idx] != 0u) { nv = buf_trunc_v[idx]; msk = 0.0f; }
        else if (t + 1u == horizon) { nv = buf_val[total_steps + e]; }
        else { nv = buf_val[idx + n_envs]; }
        float vi = buf_val[idx];
        float delta = buf_rew[idx] + gm * nv - vi;
        gae = delta + gm * lam * msk * gae;
        float ri = gae + vi;
        out_adv[idx] = gae;
        out_ret[idx] = ri;
        l_asum += gae; l_asq += gae * gae;
        l_rsum += ri;  l_rsq += ri * ri;
        float rs = ri - vi;
        l_esum += rs;  l_esq += rs * rs;
    }

    float s0 = simd_sum(l_asum), s1 = simd_sum(l_asq);
    float s2 = simd_sum(l_rsum), s3 = simd_sum(l_rsq);
    float s4 = simd_sum(l_esum), s5 = simd_sum(l_esq);
    if (simd_is_first()) {
        atomic_fetch_add_explicit(&gae_stats[0], s0, memory_order_relaxed);
        atomic_fetch_add_explicit(&gae_stats[1], s1, memory_order_relaxed);
        atomic_fetch_add_explicit(&gae_stats[2], s2, memory_order_relaxed);
        atomic_fetch_add_explicit(&gae_stats[3], s3, memory_order_relaxed);
        atomic_fetch_add_explicit(&gae_stats[4], s4, memory_order_relaxed);
        atomic_fetch_add_explicit(&gae_stats[5], s5, memory_order_relaxed);
    }
}

// Finalizes [adv_mean, inv_adv_std, ret_mean, ret_var, ev] in gae_norm[8] on GPU (1 thread)!
kernel void gpu_finalize_gae_norm(device const float* gae_stats [[buffer(0)]],
                                  device float* gae_norm        [[buffer(1)]],
                                  constant uint& total_steps    [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    float inv_n = 1.0f / float(max(total_steps, 1u));
    float am = gae_stats[0] * inv_n;
    float av = max(0.0f, gae_stats[1] * inv_n - am * am);
    float rm = gae_stats[2] * inv_n;
    float rv = max(0.0f, gae_stats[3] * inv_n - rm * rm);
    float em = gae_stats[4] * inv_n;
    float evar = max(0.0f, gae_stats[5] * inv_n - em * em);
    gae_norm[0] = am;
    gae_norm[1] = 1.0f / (sqrt(av) + 1e-8f);
    gae_norm[2] = rm;
    gae_norm[3] = rv;
    gae_norm[4] = (rv > 1e-8f) ? (1.0f - evar / rv) : 0.0f;
}
)MSL"
};

}  // namespace drift::gpu
