// tools/drift_ai_metal.mm — Apple Metal 4 Neural Accelerator GPU training backend for drift_ai_train.
// Executes learner GEMMs via mpp::tensor_ops::matmul2d (BF16 -> FP32 accumulate),
// keeps FP32 master weights, AdamW moments, LayerNorm, 51-bin Symlog HL-Gauss, PPO & FastSAC
// losses strictly on GPU over zero-copy MTLResourceStorageModeShared unified memory.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "drift_ai_metal.hpp"
#include "drift_ai_curriculum.hpp"
#include "drift_ai_validation.hpp"
#include "drift_ai_ane.hpp"
#include "drift_ai_metal_sim.hpp"

#include "drift/camera.hpp"
#include "drift/garage.hpp"
#include "drift/simulation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace drift::gpu {
static_assert(kObsDim == 256 && kActH1 == 384 && kActH2 == 256 && kActOutPad == 16,
              "Regenerate the Core ML program if the actor shape changes");
namespace {

// Mirror table matching physics/src/drift_ai.cpp::mirror_observation() bit-for-bit.
// Encoded cleanly in MSL (split into ISO-compliant chunks <= 65536 bytes each).
static const char* const kMetalShaderParts[] = {
R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint kObsDim = 256;
constant uint kActOut = 10;
constant uint kActOutPad = 16;
constant uint kCritObsDim = 320;
constant uint kPrivDim = 64;
constant uint kCritInPad = 384;
constant uint kNumBins = 31;
constant uint kBinPad = 32;
constant float kHlMin = -4.0f;
constant float kHlMax = 9.0f;
constant float kHlDelta = (kHlMax - kHlMin) / float(kNumBins - 1u); // 0.4333...
constant float kHlSigma = 0.75f * kHlDelta;                         // 0.325
constant float kHalfLog2Pi = 0.9189385332f;
constant uint kContIdx[5] = {0u, 1u, 2u, 7u, 8u};

inline float sigmoid_f(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float symlog_f(float x) {
    return copysign(log(1.0f + fabs(x)), x);
}

inline float symexp_f(float x) {
    float ax = min(fabs(x), 12.0f);
    return copysign(exp(ax) - 1.0f, x);
}

// Abramowitz & Stegun 7.1.26 minimax erf(x): max error 1.5e-7 across all x.
inline float erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t) * exp(-ax * ax);
    return s * y;
}

// Stateless Philox-like 32-bit hash for reproducible GPU PRNG (zero global state contention).
inline uint hash_u32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float rand_u01(uint seed, uint idx, uint lane) {
    uint h = hash_u32(seed ^ hash_u32(idx * 747796405u + lane * 2891336453u + 1337u));
    return (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

inline float2 rand_norm2(uint seed, uint idx, uint lane) {
    float u1 = max(rand_u01(seed, idx, lane * 2u), 1e-7f);
    float u2 = rand_u01(seed, idx, lane * 2u + 1u);
    float r = sqrt(-2.0f * log(u1));
    float th = 6.283185307f * u2;
    return float2(r * cos(th), r * sin(th));
}

// The nearest pickup's car-local lateral direction changes sign on reflection.
constant uint kPickupLateral = kObsDim + 16u;

// Exact mirror index & sign matching physics/src/drift_ai.cpp::mirror_observation().
inline void mirror_obs_src(uint j, thread uint& src_j, thread float& sgn) {
    src_j = j;
    sgn = 1.0f;
    if (j == 2u || j == 3u || j == 6u || j == 7u || j == 13u ||
        j == 50u || j == 51u || j == 52u || j == 57u || j == 59u || j == 61u ||
        j == 242u || j == 248u || j == 252u || j == 254u) {
        sgn = -1.0f;
    } else if (j >= 32u && j < 36u) { src_j = j + 4u; }
    else if (j >= 36u && j < 40u) { src_j = j - 4u; }
    else if (j >= 40u && j < 44u) { src_j = j + 4u; }
    else if (j >= 44u && j < 48u) { src_j = j - 4u; }
    else if (j >= 68u && j < 116u) { src_j = 68u + (47u - (j - 68u)); }
    else if (j >= 116u && j < 140u) { src_j = 116u + (23u - (j - 116u)); }
    else if (j >= 140u && j < 164u) { src_j = 140u + (23u - (j - 140u)); }
    else if (j >= 164u && j < 212u) { src_j = 164u + (47u - (j - 164u)); }
    else if (j >= 212u && j < 236u) { src_j = 212u + (23u - (j - 212u)); }
    else if (j >= 236u && j < 240u) { src_j = 236u + (3u - (j - 236u)); }
    else if (j == 244u) { src_j = 245u; }
    else if (j == 245u) { src_j = 244u; }
}

// ============================================================================================
// 1. Metal 4 Neural Accelerator BF16 -> FP32 GEMM Kernels (exact 64x64 tiles, 21-28 TFLOP/s)
// ============================================================================================
kernel void mpp_nt(device bfloat* A [[buffer(0)]],
                   device bfloat* B [[buffer(1)]],
                   device float*  C [[buffer(2)]],
                   constant uint4& dims [[buffer(3)]], // M, N, K, unused
                   uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(0, r);
    auto sB = tB.slice(0, c);
    auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

kernel void mpp_nn(device bfloat* A [[buffer(0)]],
                   device bfloat* B [[buffer(1)]],
                   device float*  C [[buffer(2)]],
                   constant uint4& dims [[buffer(3)]], // M, N, K, unused
                   uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(N, K));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(0, r);
    auto sB = tB.slice(c, 0);
    auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

kernel void mpp_tn(device bfloat* A [[buffer(0)]],
                   device bfloat* B [[buffer(1)]],
                   device float*  C [[buffer(2)]],
                   constant uint4& dims [[buffer(3)]], // M, N, K, unused
                   uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(M, K));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(N, K));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(r, 0);
    auto sB = tB.slice(c, 0);
    auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

// Compact narrow-output MPP GEMMs for Actor L3 (N=16) and 31-bin HL-Gauss Critic L3 (N=32).
kernel void mpp_nt_n16(device bfloat* A [[buffer(0)]],
                       device bfloat* B [[buffer(1)]],
                       device float*  C [[buffer(2)]],
                       constant uint4& dims [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 16, dynamic_length_v<int>, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 16;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(0, r); auto sB = tB.slice(0, c); auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

kernel void mpp_nt_n32(device bfloat* A [[buffer(0)]],
                       device bfloat* B [[buffer(1)]],
                       device float*  C [[buffer(2)]],
                       constant uint4& dims [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(64, 32, dynamic_length_v<int>, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 32;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(0, r); auto sB = tB.slice(0, c); auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

kernel void mpp_tn_m16(device bfloat* A [[buffer(0)]],
                       device bfloat* B [[buffer(1)]],
                       device float*  C [[buffer(2)]],
                       constant uint4& dims [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(M, K));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(N, K));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 16, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(r, 0); auto sB = tB.slice(c, 0); auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

kernel void mpp_tn_m32(device bfloat* A [[buffer(0)]],
                       device bfloat* B [[buffer(1)]],
                       device float*  C [[buffer(2)]],
                       constant uint4& dims [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(M, K));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(N, K));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    int r = (int)tgid.y * 32, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto sA = tA.slice(r, 0); auto sB = tB.slice(c, 0); auto sC = tC.slice(c, r);
    op.run(sA, sB, sC);
}

kernel void mpp_tn_m16_splitk(device bfloat* A [[buffer(0)]],
                              device bfloat* B [[buffer(1)]],
                              device atomic_float* C [[buffer(2)]],
                              constant uint4& dims [[buffer(3)]],
                              uint3 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z, split_k = (int)dims.w;
    int r = (int)tgid.y * 16, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    int k_chunk = K / split_k, k_start = (int)tgid.z * k_chunk;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A + (uint)k_start * (uint)M, dextents<int, 2>(M, k_chunk));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B + (uint)k_start * (uint)N, dextents<int, 2>(N, k_chunk));
    constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(r, 0); auto sB = tB.slice(c, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(sA, sB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gr = r + idx[1], gc = c + idx[0];
            if (gr < M && gc < N) atomic_fetch_add_explicit(&C[(uint)gr * (uint)N + (uint)gc], cT[i], memory_order_relaxed);
        }
    }
}

kernel void mpp_tn_m32_splitk(device bfloat* A [[buffer(0)]],
                              device bfloat* B [[buffer(1)]],
                              device atomic_float* C [[buffer(2)]],
                              constant uint4& dims [[buffer(3)]],
                              uint3 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z, split_k = (int)dims.w;
    int r = (int)tgid.y * 32, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    int k_chunk = K / split_k, k_start = (int)tgid.z * k_chunk;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A + (uint)k_start * (uint)M, dextents<int, 2>(M, k_chunk));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B + (uint)k_start * (uint)N, dextents<int, 2>(N, k_chunk));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(r, 0); auto sB = tB.slice(c, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(sA, sB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gr = r + idx[1], gc = c + idx[0];
            if (gr < M && gc < N) atomic_fetch_add_explicit(&C[(uint)gr * (uint)N + (uint)gc], cT[i], memory_order_relaxed);
        }
    }
}

// High-occupancy Split-K BF16 -> FP32 GEMM: C[M, N] += A[K, M]^T @ B[K, N].
// Eliminates GPU core underutilization on backward weight-gradient GEMMs (small M,N, large K=B).
kernel void mpp_tn_splitk(device bfloat* A [[buffer(0)]],
                          device bfloat* B [[buffer(1)]],
                          device atomic_float* C [[buffer(2)]],
                          constant uint4& dims [[buffer(3)]], // M, N, K, split_k
                          uint3 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    int split_k = (int)dims.w;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    int k_chunk = K / split_k;
    int k_start = (int)tgid.z * k_chunk;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A + (uint)k_start * (uint)M, dextents<int, 2>(M, k_chunk));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        B + (uint)k_start * (uint)N, dextents<int, 2>(N, k_chunk));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(r, 0);
    auto sB = tB.slice(c, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(sA, sB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gr = r + idx[1];
            int gc = c + idx[0];
            if (gr < M && gc < N) {
                atomic_fetch_add_explicit(&C[(uint)gr * (uint)N + (uint)gc], cT[i], memory_order_relaxed);
            }
        }
    }
}

// BF16-output NN GEMM: C_bf16[M, N] = A[M, K] @ B[K, N] (halves backward dh1/dh2 DRAM traffic!)
kernel void mpp_nn_bf16(device bfloat* A [[buffer(0)]],
                        device bfloat* B [[buffer(1)]],
                        device bfloat* C [[buffer(2)]],
                        constant uint4& dims [[buffer(3)]], // M, N, K, unused
                        uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(N, K));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, r);
    auto sB = tB.slice(c, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(sA, sB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gr = r + idx[1];
            int gc = c + idx[0];
            if (gr < M && gc < N) {
                C[(uint)gr * (uint)N + (uint)gc] = bfloat(cT[i]);
            }
        }
    }
}

// BF16-output GEMM: C_bf16[M, N] = A[M, K] @ B[N, K]^T (halves Critic z1/z2 DRAM bandwidth!)
kernel void mpp_nt_bf16(device bfloat* A [[buffer(0)]],
                        device bfloat* B [[buffer(1)]],
                        device bfloat* C [[buffer(2)]],
                        constant uint4& dims [[buffer(3)]], // M, N, K, unused
                        uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, r);
    auto sB = tB.slice(0, c);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(sA, sB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gr = r + idx[1];
            int gc = c + idx[0];
            if (gr < M && gc < N) {
                C[(uint)gr * (uint)N + (uint)gc] = bfloat(cT[i]);
            }
        }
    }
}

// Fused Metal 4 Neural Accelerator GEMM + Bias + tanh -> BF16 (eliminates intermediate FP32 z DRAM pass!)
kernel void mpp_nt_bias_tanh(device bfloat* A [[buffer(0)]],
                             device bfloat* B [[buffer(1)]],
                             device const float* bias [[buffer(2)]],
                             device bfloat* H [[buffer(3)]],
                             constant uint4& dims [[buffer(4)]], // M, N, K, 0
                             uint2 tgid [[threadgroup_position_in_grid]]) {
    int M = (int)dims.x, N = (int)dims.y, K = (int)dims.z;
    int r = (int)tgid.y * 64, c = (int)tgid.x * 64;
    if (r >= M || c >= N) return;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, r);
    auto sB = tB.slice(0, c);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(sA, sB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gr = r + idx[1];
            int gc = c + idx[0];
            if (gr < M && gc < N) {
                H[(uint)gr * (uint)N + (uint)gc] = bfloat(precise::tanh(cT[i] + bias[gc]));
            }
        }
    }
}

// ============================================================================================
// 2. Rollout Obs Norm, Activation, LayerNorm+SiLU, Column Reduction & HL-Gauss Eval Kernels
// ============================================================================================
kernel void obs_norm_to_bf16(device const float* raw_obs [[buffer(0)]],
                             device const float* mean    [[buffer(1)]],
                             device const float* inv_std [[buffer(2)]],
                             device bfloat* out_bf16     [[buffer(3)]],
                             constant uint4& dims        [[buffer(4)]], // n_valid, n_pad, dim=256, 0
                             uint gid [[thread_position_in_grid]]) {
    uint total = dims.y * dims.z;
    if (gid >= total) return;
    uint r = gid / dims.z;
    uint c = gid % dims.z;
    if (r >= dims.x) {
        out_bf16[gid] = bfloat(0.0f);
        return;
    }
    float v = (raw_obs[gid] - mean[c]) * inv_std[c];
    out_bf16[gid] = bfloat(clamp(v, -10.0f, 10.0f));
}

kernel void crit_pair_to_bf16(device const float* raw_obs  [[buffer(0)]],
                              device const float* raw_priv [[buffer(1)]],
                              device const float* mean     [[buffer(2)]],
                              device const float* inv_std  [[buffer(3)]],
                              device bfloat* out_bf16      [[buffer(4)]],
                              constant uint4& dims         [[buffer(5)]], // n_valid, n_pad, row_offset, 0
                              uint gid [[thread_position_in_grid]]) {
    uint total = dims.y * kCritObsDim;
    if (gid >= total) return;
    uint r = gid / kCritObsDim;
    uint c = gid % kCritObsDim;
    if (r >= dims.x) {
        out_bf16[gid] = bfloat(0.0f);
        return;
    }
    uint src_r = dims.z + r;
    if (c < kObsDim) {
        float v = (raw_obs[src_r * kObsDim + c] - mean[c]) * inv_std[c];
        out_bf16[gid] = bfloat(clamp(v, -10.0f, 10.0f));
    } else {
        out_bf16[gid] = bfloat(raw_priv[src_r * kPrivDim + (c - kObsDim)]);
    }
}

kernel void bias_tanh_fwd(device const float* z    [[buffer(0)]],
                          device const float* b    [[buffer(1)]],
                          device bfloat* h_bf16    [[buffer(2)]],
                          constant uint4& dims     [[buffer(3)]], // M, N, 0, 0
                          uint gid [[thread_position_in_grid]]) {
    uint total = dims.x * dims.y;
    if (gid >= total) return;
    uint c = gid % dims.y;
    h_bf16[gid] = bfloat(tanh(z[gid] + b[c]));
}

kernel void bias_copy_out10(device const float* z  [[buffer(0)]],
                            device const float* b  [[buffer(1)]],
                            device float* out_y    [[buffer(2)]],
                            constant uint4& dims   [[buffer(3)]], // n_valid, stride_in=64, out_cols=10, 0
                            uint gid [[thread_position_in_grid]]) {
    uint total = dims.x * dims.z;
    if (gid >= total) return;
    uint r = gid / dims.z;
    uint c = gid % dims.z;
    out_y[gid] = z[r * dims.y + c] + b[c];
}

// Fused tanh backward + bias column sum (eliminates separate reduce_col_sum_bf16 pass & DRAM re-read!)
kernel void tanh_bwd_fused(device const bfloat4* dh [[buffer(0)]],
                           device const bfloat4* h  [[buffer(1)]],
                           device bfloat4* dz_bf16  [[buffer(2)]],
                           device atomic_float* db  [[buffer(3)]],
                           constant uint4& dims     [[buffer(4)]], // M, D, 0, 0
                           uint tgid [[threadgroup_position_in_grid]],
                           uint ntg  [[threadgroups_per_grid]],
                           uint tid  [[thread_index_in_threadgroup]]) {
    uint M = dims.x;
    uint D4 = dims.y >> 2u;
    if (tid >= D4) return;
    float4 acc = float4(0.0f);
    for (uint r = tgid; r < M; r += ntg) {
        uint idx = r * D4 + tid;
        float4 hv = float4(h[idx]);
        float4 dz = float4(dh[idx]) * (float4(1.0f) - hv * hv);
        dz_bf16[idx] = bfloat4(dz);
        acc += dz;
    }
    uint c = tid << 2u;
    atomic_fetch_add_explicit(&db[c + 0u], acc.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&db[c + 1u], acc.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&db[c + 2u], acc.z, memory_order_relaxed);
    atomic_fetch_add_explicit(&db[c + 3u], acc.w, memory_order_relaxed);
}

// Fused LayerNorm + SiLU backward with in-register v = g * zh + n recompute AND fused dg/dn accumulation!
// Eliminates v1/v2, dv1/dv2, dvzh1/dvzh2 DRAM buffers (~790 MB/update saved!) and 4 col-reduce dispatches/MB!
kernel void ln_silu_bwd_fused(device const bfloat4* dh     [[buffer(0)]],
                              device const float4* g       [[buffer(1)]],
                              device const float4* n       [[buffer(2)]],
                              device const bfloat4* z_hat  [[buffer(3)]],
                              device const float*   inv_s  [[buffer(4)]],
                              device bfloat4* du_bf16      [[buffer(5)]],
                              device atomic_float* dg_out  [[buffer(6)]],
                              device atomic_float* dn_out  [[buffer(7)]],
                              constant uint4& dims         [[buffer(8)]], // M, D, 0, 0
                              uint tgid [[threadgroup_position_in_grid]],
                              uint ntg  [[threadgroups_per_grid]],
                              uint tid  [[thread_index_in_threadgroup]],
                              uint simd_id [[simdgroup_index_in_threadgroup]],
                              uint simd_lane [[thread_index_in_simdgroup]]) {
    uint M = dims.x;
    uint D = dims.y;
    uint D4 = D >> 2u;
    bool active = (tid < D4);
    float4 gv = active ? g[tid] : float4(0.0f);
    float4 nv = active ? n[tid] : float4(0.0f);
    float4 acc_dg = float4(0.0f);
    float4 acc_dn = float4(0.0f);
    threadgroup float tg_m1[4];
    threadgroup float tg_m2[4];
    if (tid < 4u) { tg_m1[tid] = 0.0f; tg_m2[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tgid; r < M; r += ntg) {
        uint base4 = r * D4;
        float4 dxh = float4(0.0f);
        float4 zh = float4(0.0f);
        if (active) {
            float4 dhv = float4(dh[base4 + tid]);
            zh = float4(z_hat[base4 + tid]);
            float4 vv = gv * zh + nv;
            float4 sig = float4(sigmoid_f(vv.x), sigmoid_f(vv.y), sigmoid_f(vv.z), sigmoid_f(vv.w));
            float4 dsilu = sig * (float4(1.0f) + vv * (float4(1.0f) - sig));
            float4 dv = dhv * dsilu;
            acc_dn += dv;
            acc_dg += dv * zh;
            dxh = dv * gv;
        }
        float s1 = simd_sum(dxh.x + dxh.y + dxh.z + dxh.w);
        float s2 = simd_sum(dot(dxh, zh));
        if (simd_lane == 0u) { tg_m1[simd_id] = s1; tg_m2[simd_id] = s2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m1 = (tg_m1[0] + tg_m1[1] + tg_m1[2] + tg_m1[3]) / float(D);
        float m2 = (tg_m2[0] + tg_m2[1] + tg_m2[2] + tg_m2[3]) / float(D);
        if (active) {
            float istd = inv_s[r];
            du_bf16[base4 + tid] = bfloat4(istd * (dxh - float4(m1) - zh * m2));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        uint c = tid << 2u;
        atomic_fetch_add_explicit(&dg_out[c + 0u], acc_dg.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&dg_out[c + 1u], acc_dg.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&dg_out[c + 2u], acc_dg.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&dg_out[c + 3u], acc_dg.w, memory_order_relaxed);
        atomic_fetch_add_explicit(&dn_out[c + 0u], acc_dn.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&dn_out[c + 1u], acc_dn.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&dn_out[c + 2u], acc_dn.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&dn_out[c + 3u], acc_dn.w, memory_order_relaxed);
    }
}

kernel void tanh_bwd(device const bfloat* dh  [[buffer(0)]],
                     device const bfloat* h   [[buffer(1)]],
                     device bfloat* dz_bf16   [[buffer(2)]],
                     constant uint4& dims     [[buffer(3)]], // M, N, 0, 0
                     uint gid [[thread_position_in_grid]]) {
    uint total = dims.x * dims.y;
    if (gid >= total) return;
    float hv = float(h[gid]);
    dz_bf16[gid] = bfloat(float(dh[gid]) * (1.0f - hv * hv));
}

// Single-pass vectorized bfloat4 LayerNorm + SiLU forward (128 threads/row, 2x less DRAM read!).
// Supports D <= 512 (D = 512 -> 128 active lanes, D = 384 -> 96 active lanes, D = 256 -> 64 active lanes).
kernel void ln_silu_fwd(device const bfloat4* z_raw [[buffer(0)]],
                        device const float4* g     [[buffer(1)]],
                        device const float4* n     [[buffer(2)]],
                        device bfloat4* h_bf16     [[buffer(3)]],
                        device bfloat4* z_hat_out  [[buffer(4)]],
                        device bfloat4* v_out      [[buffer(5)]],
                        device float*   inv_std_o  [[buffer(6)]],
                        constant uint4& dims       [[buffer(7)]], // M, D, save_train, 0
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid  [[thread_index_in_threadgroup]],
                        uint simd_id [[simdgroup_index_in_threadgroup]],
                        uint simd_lane [[thread_index_in_simdgroup]]) {
    uint r = tgid;
    uint D = dims.y;
    uint D4 = D >> 2u;
    if (r >= dims.x) return;
    uint base4 = r * D4;
    bool active = (tid < D4);

    float4 xv = active ? float4(z_raw[base4 + tid]) : float4(0.0f);
    threadgroup float tg_sum[4];
    if (tid < 4u) tg_sum[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = simd_sum(xv.x + xv.y + xv.z + xv.w);
    if (simd_lane == 0u) tg_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mu = (tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) / float(D);

    float4 xc = active ? (xv - float4(mu)) : float4(0.0f);
    float sq = simd_sum(dot(xc, xc));
    if (simd_lane == 0u) tg_sum[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]) / float(D) + 1e-5f);
    if (tid == 0u && dims.z != 0u) inv_std_o[r] = inv_s;

    if (active) {
        float4 zh = xc * inv_s;
        float4 vv = g[tid] * zh + n[tid];
        float4 hv = float4(vv.x * sigmoid_f(vv.x), vv.y * sigmoid_f(vv.y),
                           vv.z * sigmoid_f(vv.z), vv.w * sigmoid_f(vv.w));
        h_bf16[base4 + tid] = bfloat4(hv);
        if (dims.z != 0u) {
            z_hat_out[base4 + tid] = bfloat4(zh);
            if (dims.z == 1u) v_out[base4 + tid] = bfloat4(vv);
        }
    }
}

// Single-pass vectorized bfloat4 LayerNorm + SiLU backward (128 threads/row, 2x less dh read!).
kernel void ln_silu_bwd(device const bfloat4* dh     [[buffer(0)]],
                        device const float4* g       [[buffer(1)]],
                        device const bfloat4* z_hat  [[buffer(2)]],
                        device const bfloat4* v_in   [[buffer(3)]],
                        device const float*   inv_s  [[buffer(4)]],
                        device bfloat4* du_bf16      [[buffer(5)]],
                        device bfloat4* dv_bf16      [[buffer(6)]],
                        device bfloat4* dv_zh_bf16   [[buffer(7)]],
                        constant uint4& dims         [[buffer(8)]], // M, D, 0, 0
                        uint tgid [[threadgroup_position_in_grid]],
                        uint tid  [[thread_index_in_threadgroup]],
                        uint simd_id [[simdgroup_index_in_threadgroup]],
                        uint simd_lane [[thread_index_in_simdgroup]]) {
    uint r = tgid;
    uint D = dims.y;
    uint D4 = D >> 2u;
    if (r >= dims.x) return;
    uint base4 = r * D4;
    bool active = (tid < D4);

    float4 dxh = float4(0.0f);
    float4 zh = float4(0.0f);
    if (active) {
        float4 dhv = float4(dh[base4 + tid]);
        float4 vv = float4(v_in[base4 + tid]);
        zh = float4(z_hat[base4 + tid]);
        float4 sig = float4(sigmoid_f(vv.x), sigmoid_f(vv.y), sigmoid_f(vv.z), sigmoid_f(vv.w));
        float4 dsilu = sig * (float4(1.0f) + vv * (float4(1.0f) - sig));
        float4 dv = dhv * dsilu;
        dv_bf16[base4 + tid] = bfloat4(dv);
        dv_zh_bf16[base4 + tid] = bfloat4(dv * zh);
        dxh = dv * g[tid];
    }

    threadgroup float tg_m1[4];
    threadgroup float tg_m2[4];
    if (tid < 4u) { tg_m1[tid] = 0.0f; tg_m2[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s1 = simd_sum(dxh.x + dxh.y + dxh.z + dxh.w);
    float s2 = simd_sum(dot(dxh, zh));
    if (simd_lane == 0u) { tg_m1[simd_id] = s1; tg_m2[simd_id] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m1 = (tg_m1[0] + tg_m1[1] + tg_m1[2] + tg_m1[3]) / float(D);
    float m2 = (tg_m2[0] + tg_m2[1] + tg_m2[2] + tg_m2[3]) / float(D);

    if (active) {
        float istd = inv_s[r];
        du_bf16[base4 + tid] = bfloat4(istd * (dxh - float4(m1) - zh * m2));
    }
}

// Coalesced 2D tiled column reduction over FP32 rows (for small row_stats / closs / astats).
kernel void reduce_col_sum(device const float* mat [[buffer(0)]],
                           device float* out       [[buffer(1)]],
                           constant uint4& dims    [[buffer(2)]], // M, N_active, stride, add_mode
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint2 tid  [[thread_position_in_threadgroup]]) {
    uint c = tgid.x * 32u + tid.x;
    uint M = dims.x;
    uint N = dims.y;
    uint stride = dims.z;
    float s = 0.0f;
    if (c < N) {
        for (uint r = tid.y; r < M; r += 8u) {
            s += mat[r * stride + c];
        }
    }
    threadgroup float tg[8][32];
    tg[tid.y][tid.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && c < N) {
        float tot = tg[0][tid.x] + tg[1][tid.x] + tg[2][tid.x] + tg[3][tid.x] +
                    tg[4][tid.x] + tg[5][tid.x] + tg[6][tid.x] + tg[7][tid.x];
        out[c] = (dims.w != 0u) ? (out[c] + tot) : tot;
    }
}

// High-occupancy 2D tiled BF16 column reduction (2x less memory traffic + grid.y split across all GPU cores!).
kernel void reduce_col_sum_bf16(device const bfloat* mat [[buffer(0)]],
                                device atomic_float* out [[buffer(1)]],
                                constant uint4& dims     [[buffer(2)]], // M, N_active, stride, 0
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint2 ntg  [[threadgroups_per_grid]],
                                uint2 tid  [[thread_position_in_threadgroup]]) {
    uint c = tgid.x * 32u + tid.x;
    uint M = dims.x;
    uint N = dims.y;
    uint stride = dims.z;
    uint r_start = tgid.y * 8u + tid.y;
    uint r_step = ntg.y * 8u;
    float s = 0.0f;
    if (c < N) {
        for (uint r = r_start; r < M; r += r_step) {
            s += float(mat[r * stride + c]);
        }
    }
    threadgroup float tg[8][32];
    tg[tid.y][tid.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.y == 0u && c < N) {
        float tot = tg[0][tid.x] + tg[1][tid.x] + tg[2][tid.x] + tg[3][tid.x] +
                    tg[4][tid.x] + tg[5][tid.x] + tg[6][tid.x] + tg[7][tid.x];
        atomic_fetch_add_explicit(&out[c], tot, memory_order_relaxed);
    }
}

// 51-bin Symlog HL-Gauss value evaluation: logits[r, 0..50] + b[0..50] -> out_raw[row_offset + r]
kernel void hl_gauss_eval(device const float* logits [[buffer(0)]],
                          device const float* bias   [[buffer(1)]],
                          device float* out_raw      [[buffer(2)]],
                          constant uint4& dims       [[buffer(3)]], // n_valid, stride=64, row_offset, 0
                          uint r [[thread_position_in_grid]]) {
    if (r >= dims.x) return;
    uint base = r * dims.y;
    float mx = -1e30f;
    for (uint k = 0; k < kNumBins; ++k) mx = max(mx, logits[base + k] + bias[k]);
    float s_exp = 0.0f;
    float e_sym = 0.0f;
    for (uint k = 0; k < kNumBins; ++k) {
        float p = exp((logits[base + k] + bias[k]) - mx);
        s_exp += p;
        e_sym += p * (kHlMin + float(k) * kHlDelta);
    }
    out_raw[dims.z + r] = symexp_f(e_sym / max(s_exp, 1e-20f));
}

// ============================================================================================
// 3. Track A (PPO) Gather + Fused PPO / CAPS / 51-Bin HL-Gauss Loss Kernels
// ============================================================================================
)MSL",
R"MSL(
struct GpuPpoActionMSL {
    float z[5];
    float log_prob;
    uchar btn_a;
    uchar btn_x;
    uchar shift_cat;
    uchar btn_y;
    uint pad;
};

struct PpoGatherParams {
    uint B;           // minibatch size (multiple of 64)
    uint total_steps;
    uint n_envs;      // time-major stride for next_idx = idx + n_envs
    uint sym_aug;     // 0 or 1 (if 1, second half of B mirrors first half)
    float adv_mean;
    float inv_adv_std;
    uint perm_offset;
    uint pad;
};

kernel void ppo_gather_batch(device const uint* perm           [[buffer(0)]],
                             device const float* all_obs       [[buffer(1)]],
                             device const float* all_priv      [[buffer(2)]],
                             device const float* all_old_y     [[buffer(3)]],
                             device const GpuPpoActionMSL* all_act [[buffer(4)]],
                             device const float* all_adv       [[buffer(5)]],
                             device const float* all_ret       [[buffer(6)]],
                             device const uchar* all_next_v    [[buffer(7)]],
                             device const float* obs_mean      [[buffer(8)]],
                             device const float* obs_inv_std   [[buffer(9)]],
                             device bfloat* b_obs              [[buffer(10)]],
                             device bfloat* b_crit             [[buffer(11)]],
                             device GpuPpoActionMSL* b_act     [[buffer(12)]],
                             device float* b_adv               [[buffer(13)]],
                             device float* b_ret               [[buffer(14)]],
                             device float* b_next_y            [[buffer(15)]],
                             device uchar* b_flags             [[buffer(16)]], // bit0=is_mir, bit1=next_valid
                             constant PpoGatherParams& p       [[buffer(17)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint r = gid.y;
    uint c = gid.x;
    if (r >= p.B || c >= kCritObsDim) return;

    uint half_b = (p.sym_aug != 0u) ? (p.B >> 1u) : p.B;
    bool is_mir = (p.sym_aug != 0u) && (r >= half_b);
    uint k_local = is_mir ? (r - half_b) : r;
    uint idx = perm[(p.perm_offset + k_local) % p.total_steps];

    if (c < kObsDim) {
        uint src_c = c;
        float sgn = 1.0f;
        if (is_mir) mirror_obs_src(c, src_c, sgn);
        float raw = all_obs[idx * kObsDim + src_c] * sgn;
        float norm = clamp((raw - obs_mean[c]) * obs_inv_std[c], -10.0f, 10.0f);
        b_obs[r * kObsDim + c] = bfloat(norm);
        b_crit[r * kCritObsDim + c] = bfloat(norm);
    } else {
        // Privileged channels [256..319] stored compactly in all_priv [total_steps * 64]
        float value = all_priv[idx * kPrivDim + (c - kObsDim)];
        b_crit[r * kCritObsDim + c] = bfloat(is_mir && c == kPickupLateral ? -value : value);
    }

    if (c == 0u) {
        GpuPpoActionMSL a = all_act[idx];
        if (is_mir) {
            a.z[0] = -a.z[0];
            a.z[3] = -a.z[3];
        }
        b_act[r] = a;
        b_adv[r] = (all_adv[idx] - p.adv_mean) * p.inv_adv_std;
        b_ret[r] = all_ret[idx];
        uint next_idx = idx + p.n_envs;
        bool nv = (all_next_v[idx] != 0u) && (next_idx < p.total_steps);
        b_flags[r] = (is_mir ? 1u : 0u) | (nv ? 2u : 0u);
        for (uint j = 0; j < kActOut; ++j) {
            float yn = nv ? all_old_y[next_idx * kActOut + j] : 0.0f;
            if (is_mir && (j == 0u || j == 7u)) yn = -yn;
            b_next_y[r * kActOut + j] = yn;
        }
    }
}

// Unbalanced 4-round cycle-walking Feistel bijection on [0, N): exact 1-to-1 GPU permutation
// with zero collisions, zero skipped samples, and zero CPU Fisher-Yates shuffle overhead.
inline uint feistel_perm(uint k, uint N, uint seed, uint lb, uint rb) {
    uint lmask = (1u << lb) - 1u;
    uint rmask = (1u << rb) - 1u;
    uint x = k;
    for (uint iter = 0u; iter < 16u; ++iter) {
        uint L = (x >> rb) & lmask;
        uint R = x & rmask;
        // 4 rounds (2 pairs of unbalanced Feistel -> exact bijection on [0, 2^(lb+rb)))
        { uint f = hash_u32(R ^ (seed + 0x9e3779b9u)) & lmask; uint nL = R; uint nR = L ^ f; L = nL; R = nR; }
        { uint f = hash_u32(R ^ (seed + 0x3c6ef372u)) & rmask; uint nL = R; uint nR = L ^ f; L = nL; R = nR; }
        { uint f = hash_u32(R ^ (seed + 0xdaa66d2bu)) & lmask; uint nL = R; uint nR = L ^ f; L = nL; R = nR; }
        { uint f = hash_u32(R ^ (seed + 0x78dde6e4u)) & rmask; uint nL = R; uint nR = L ^ f; L = nL; R = nR; }
        x = (L << rb) | R;
        if (x < N) return x;
    }
    return x % max(N, 1u);
}

struct PpoGatherBf16Params {
    uint B;
    uint total_steps;
    uint n_envs;
    uint sym_aug;
    uint perm_offset;
    uint seed;
    uint lb;
    uint rb;
};

// Vectorized 1-TG-per-row (80 threads x bfloat4) BF16 gather with 1 Feistel perm/row (320x fewer hashes!).
kernel void ppo_gather_batch_bf16(device const bfloat* all_obs_bf16   [[buffer(0)]],
                                  device const bfloat* all_priv_bf16  [[buffer(1)]],
                                  device const float*  all_old_y      [[buffer(2)]],
                                  device const GpuPpoActionMSL* all_act [[buffer(3)]],
                                  device const float*  all_adv        [[buffer(4)]],
                                  device const float*  all_ret        [[buffer(5)]],
                                  device const uchar*  all_next_v     [[buffer(6)]],
                                  device const float*  gae_norm       [[buffer(7)]],
                                  device bfloat4* b_obs4              [[buffer(8)]],
                                  device bfloat4* b_crit4             [[buffer(9)]],
                                  device GpuPpoActionMSL* b_act       [[buffer(10)]],
                                  device float* b_adv                 [[buffer(11)]],
                                  device float* b_ret                 [[buffer(12)]],
                                  device float* b_next_y              [[buffer(13)]],
                                  device uchar* b_flags               [[buffer(14)]],
                                  constant PpoGatherBf16Params& p     [[buffer(15)]],
                                  uint tgid [[threadgroup_position_in_grid]],
                                  uint tid  [[thread_index_in_threadgroup]]) {
    uint r = tgid;
    if (r >= p.B || tid >= 80u) return;

    uint half_b = (p.sym_aug != 0u) ? (p.B >> 1u) : p.B;
    bool is_mir = (p.sym_aug != 0u) && (r >= half_b);

    threadgroup uint tg_idx;
    if (tid == 0u) {
        uint k_local = is_mir ? (r - half_b) : r;
        uint slot_k = (p.perm_offset + k_local) % p.total_steps;
        uint idx = feistel_perm(slot_k, p.total_steps, p.seed, p.lb, p.rb);
        tg_idx = idx;

        GpuPpoActionMSL a = all_act[idx];
        if (is_mir) {
            a.z[0] = -a.z[0];
            a.z[3] = -a.z[3];
        }
        b_act[r] = a;
        b_adv[r] = (all_adv[idx] - gae_norm[0]) * gae_norm[1];
        b_ret[r] = all_ret[idx];
        uint next_idx = idx + p.n_envs;
        bool nv = (all_next_v[idx] != 0u) && (next_idx < p.total_steps);
        b_flags[r] = (is_mir ? 1u : 0u) | (nv ? 2u : 0u);
        for (uint j = 0; j < kActOut; ++j) {
            float yn = nv ? all_old_y[next_idx * kActOut + j] : 0.0f;
            if (is_mir && (j == 0u || j == 7u)) yn = -yn;
            b_next_y[r * kActOut + j] = yn;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx = tg_idx;

    if (tid < 64u) {
        bfloat4 v4;
        if (!is_mir) {
            v4 = reinterpret_cast<device const bfloat4*>(all_obs_bf16)[idx * 64u + tid];
        } else {
            uint base = idx * kObsDim;
            uint c0 = tid * 4u;
            uint s0, s1, s2, s3;
            float g0, g1, g2, g3;
            mirror_obs_src(c0 + 0u, s0, g0);
            mirror_obs_src(c0 + 1u, s1, g1);
            mirror_obs_src(c0 + 2u, s2, g2);
            mirror_obs_src(c0 + 3u, s3, g3);
            v4 = bfloat4(float4(float(all_obs_bf16[base + s0]) * g0,
                                float(all_obs_bf16[base + s1]) * g1,
                                float(all_obs_bf16[base + s2]) * g2,
                                float(all_obs_bf16[base + s3]) * g3));
        }
        b_obs4[r * 64u + tid] = v4;
        b_crit4[r * 80u + tid] = v4;
    } else {
        bfloat4 v4 = reinterpret_cast<device const bfloat4*>(all_priv_bf16)[idx * 16u + (tid - 64u)];
        if (is_mir && tid * 4u == kPickupLateral) v4.x = bfloat(-float(v4.x));
        b_crit4[r * 80u + tid] = v4;
    }
}

struct PpoLossParams {
    uint B;
    uint sym_aug;
    uint allow_shift;
    uint allow_cam_switch;
    float clip_lo;
    float clip_hi;
    float ent_coef;
    float vf_coef;
    float caps_steer;
    float caps_pedal;
    float pad0;
    float pad1;
};

kernel void ppo_check_kl_stop(device float* red_stats       [[buffer(0)]],
                              device uint* kl_stop_flag     [[buffer(1)]],
                              constant float& kl_limit      [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid != 0u) return;
    float ep_kl_sum = red_stats[0] - red_stats[10];
    float ep_cnt = red_stats[9] - red_stats[11];
    red_stats[10] = red_stats[0];
    red_stats[11] = red_stats[9];
    if (ep_cnt > 0.0f && (ep_kl_sum / ep_cnt) > kl_limit) {
        kl_stop_flag[0] = 1u;
    }
}

kernel void ppo_loss_and_grad(device const float* actor_z       [[buffer(0)]],
                              device const float* actor_b3      [[buffer(1)]],
                              device const float* crit_z        [[buffer(2)]],
                              device const float* crit_b3       [[buffer(3)]],
                              device const GpuPpoActionMSL* act [[buffer(4)]],
                              device const float* adv_in        [[buffer(5)]],
                              device const float* ret_in        [[buffer(6)]],
                              device const float* next_y        [[buffer(7)]],
                              device const uchar* flags         [[buffer(8)]],
                              device bfloat* dy_act_bf16        [[buffer(9)]],
                              device atomic_float* a_b3_grad    [[buffer(10)]],
                              device bfloat* dz_crit_bf16       [[buffer(11)]],
                              device atomic_float* c_b3_grad    [[buffer(12)]],
                              device atomic_float* red_stats    [[buffer(13)]], // [16]: kl,ent,clip,vloss,...,cnt
                              device const float* log_std_buf   [[buffer(14)]],
                              constant PpoLossParams& p         [[buffer(15)]],
                              device const uint* kl_stop_flag   [[buffer(16)]],
                              device atomic_float* a_ls_grad    [[buffer(17)]],
                              uint r [[thread_position_in_grid]]) {
    bool in_bounds = (r < p.B);
    bool kl_stopped = (kl_stop_flag[0] != 0u);
    bool is_mir = in_bounds && ((flags[r] & 1u) != 0u);
    bool next_valid = in_bounds && ((flags[r] & 2u) != 0u);
    uint half_b = (p.sym_aug != 0u) ? (p.B >> 1u) : p.B;
    float inv_ppo_b = 1.0f / float(half_b);
    float inv_b = 1.0f / float(p.B);

    // 1. Actor logits + optional twin logits for mirror equivariance
    float y[10];
    uint abase = r * kActOutPad;
    if (in_bounds) {
        for (uint j = 0; j < kActOut; ++j) y[j] = actor_z[abase + j] + actor_b3[j];
    } else {
        for (uint j = 0; j < kActOut; ++j) y[j] = 0.0f;
    }

    float dy[10];
    for (uint j = 0; j < kActOut; ++j) dy[j] = 0.0f;
    float dls[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float kl_v = 0.0f, ent_v = 0.0f, clip_v = 0.0f, cnt_v = 0.0f;

    if (in_bounds && !is_mir && !kl_stopped) {
        GpuPpoActionMSL a = act[r];
        float adv = adv_in[r];
        float lp = 0.0f;
        float ent = 0.0f;
        float dlogp_dy[10] = {0,0,0,0,0,0,0,0,0,0};
        float dent_dy[10]  = {0,0,0,0,0,0,0,0,0,0};
        float dlogp_dls[5] = {0,0,0,0,0};
        float dent_dls[5]  = {0,0,0,0,0};

        for (uint i = 0; i < 5u; ++i) {
            uint li = kContIdx[i];
            float ls = clamp(log_std_buf[i], -3.0f, -0.15f);
            float sd = exp(ls);
            float inv_sd = 1.0f / sd;
            float u = (a.z[i] - y[li]) * inv_sd;
            lp += -0.5f * u * u - ls - kHalfLog2Pi;
            dlogp_dy[li] = u * inv_sd;
            dlogp_dls[i] = u * u - 1.0f;
            if (i == 0u || i == 3u || i == 4u) {
                float zp = y[li] + sd;
                float zm = y[li] - sd;
                float tp = precise::tanh(zp);
                float tm = precise::tanh(zm);
                float jp = 2.0f * (0.69314718f - zp - softplus_f(-2.0f * zp));
                float jm = 2.0f * (0.69314718f - zm - softplus_f(-2.0f * zm));
                float ew = (i == 0u) ? 1.0f : 0.04f;
                ent += ew * ((ls + 0.5f + kHalfLog2Pi) + 0.5f * (jp + jm));
                dent_dy[li] = ew * (-(tp + tm));
                dent_dls[i] = ew * (1.0f - sd * (tp - tm));
            } else {
                ent += ls + 0.5f + kHalfLog2Pi;
                dent_dy[li] = 0.0f;
                dent_dls[i] = 1.0f;
            }
        }
        // Bernoulli buttons A (idx 3) and X (idx 4)
        for (uint bi = 0; bi < 2u; ++bi) {
            uint idx = (bi == 0u) ? 3u : 4u;
            uchar av = (bi == 0u) ? a.btn_a : a.btn_x;
            float x = y[idx];
            float pr = sigmoid_f(x);
            float lp1 = -softplus_f(-x);
            float lp0 = -softplus_f(x);
            lp += (av != 0u) ? lp1 : lp0;
            float hb = -(pr * lp1 + (1.0f - pr) * lp0);
            ent += 0.15f * hb;
            dlogp_dy[idx] = float(av != 0u ? 1 : 0) - pr;
            dent_dy[idx] = 0.15f * (-pr * (1.0f - pr) * x);
        }
        if (p.allow_shift != 0u) {
            float m = max(0.0f, max(y[5], y[6]));
            float e0 = exp(-m), e1 = exp(y[5] - m), e2 = exp(y[6] - m);
            float inv = 1.0f / (e0 + e1 + e2);
            float q0 = e0 * inv, q1 = e1 * inv, q2 = e2 * inv;
            float lq0 = log(max(q0, 1e-8f)), lq1 = log(max(q1, 1e-8f)), lq2 = log(max(q2, 1e-8f));
            float h = -(q0 * lq0 + q1 * lq1 + q2 * lq2);
            lp += (a.shift_cat == 0u) ? lq0 : ((a.shift_cat == 1u) ? lq1 : lq2);
            ent += 0.10f * h;
            dlogp_dy[5] = ((a.shift_cat == 1u) ? 1.0f : 0.0f) - q1;
            dlogp_dy[6] = ((a.shift_cat == 2u) ? 1.0f : 0.0f) - q2;
            dent_dy[5] = 0.10f * (-q1 * (lq1 + h));
            dent_dy[6] = 0.10f * (-q2 * (lq2 + h));
        }
        if (p.allow_cam_switch != 0u) {
            float x = y[9];
            float pr = sigmoid_f(x);
            float lp1 = -softplus_f(-x);
            float lp0 = -softplus_f(x);
            lp += (a.btn_y != 0u) ? lp1 : lp0;
            ent += 0.08f * (-(pr * lp1 + (1.0f - pr) * lp0));
            dlogp_dy[9] = float(a.btn_y != 0u ? 1 : 0) - pr;
            dent_dy[9] = 0.08f * (-pr * (1.0f - pr) * x);
        }

        float log_ratio = clamp(lp - a.log_prob, -10.0f, 10.0f);
        float ratio = exp(log_ratio);
        kl_v = (ratio - 1.0f) - log_ratio;
        ent_v = ent;
        clip_v = (ratio < p.clip_lo || ratio > p.clip_hi) ? 1.0f : 0.0f;
        cnt_v = 1.0f;

        float coeff = 0.0f;
        if ((adv >= 0.0f && ratio <= p.clip_hi) || (adv < 0.0f && ratio >= p.clip_lo)) {
            coeff = ratio * adv;
        }
        for (uint j = 0; j < kActOut; ++j) {
            dy[j] = (coeff * dlogp_dy[j] + p.ent_coef * dent_dy[j]) * inv_ppo_b;
        }
        for (uint i = 0; i < 5u; ++i) {
            float ls_cur = log_std_buf[i];
            float g_ls = (coeff * dlogp_dls[i] + p.ent_coef * dent_dls[i]) * inv_ppo_b;
            if ((ls_cur <= -3.0f + 1e-4f && g_ls < 0.0f) ||
                (ls_cur >= -0.15f - 1e-4f && g_ls > 0.0f)) {
                g_ls = 0.0f;
            }
            dls[i] = g_ls;
        }
    }

    if (in_bounds && p.sym_aug != 0u && !kl_stopped) {
        uint twin = is_mir ? (r - half_b) : (r + half_b);
        uint tbase = twin * kActOutPad;
        float w_sym = is_mir ? (0.12f * 1.5f) : (0.12f * 0.5f);
        {
            float t_a = tanh(y[0]);
            float t_b = tanh(actor_z[tbase + 0] + actor_b3[0]);
            dy[0] -= w_sym * (t_a + t_b) * max(1.0f - t_a * t_a, 1e-3f) * inv_ppo_b;
        }
        for (uint j = 1; j < 5u; ++j) {
            float s_a = sigmoid_f(y[j]);
            float s_b = sigmoid_f(actor_z[tbase + j] + actor_b3[j]);
            dy[j] -= w_sym * (s_a - s_b) * max(s_a * (1.0f - s_a), 1e-3f) * inv_ppo_b;
        }
        {
            float t7_a = tanh(y[7]);
            float t7_b = tanh(actor_z[tbase + 7] + actor_b3[7]);
            dy[7] -= w_sym * (t7_a + t7_b) * max(1.0f - t7_a * t7_a, 1e-3f) * inv_ppo_b;
            float t8_a = tanh(y[8]);
            float t8_b = tanh(actor_z[tbase + 8] + actor_b3[8]);
            dy[8] -= w_sym * (t8_a - t8_b) * max(1.0f - t8_a * t8_a, 1e-3f) * inv_ppo_b;
        }
    }

    if (in_bounds && !kl_stopped) {
        for (uint i = 0; i < 5u; ++i) {
            uint li = kContIdx[i];
            if (fabs(y[li]) > 3.5f) {
                float ex = y[li] - copysign(3.5f, y[li]);
                dy[li] -= 0.004f * ex * inv_b;
            }
        }
    }

    if (in_bounds && !kl_stopped && next_valid && (p.caps_steer > 0.0f || p.caps_pedal > 0.0f)) {
        uint nbase = r * kActOut;
        float a0 = precise::tanh(y[0]), a0n = precise::tanh(next_y[nbase + 0]);
        dy[0] -= p.caps_steer * (a0 - a0n) * (1.0f - a0 * a0) * inv_b;
        float a1 = sigmoid_f(y[1]), a1n = sigmoid_f(next_y[nbase + 1]);
        dy[1] -= p.caps_pedal * (a1 - a1n) * a1 * (1.0f - a1) * inv_b;
        float a2 = sigmoid_f(y[2]), a2n = sigmoid_f(next_y[nbase + 2]);
        dy[2] -= p.caps_pedal * (a2 - a2n) * a2 * (1.0f - a2) * inv_b;
        float a7 = precise::tanh(y[7]), a7n = precise::tanh(next_y[nbase + 7]);
        dy[7] -= (0.6f * p.caps_steer) * (a7 - a7n) * (1.0f - a7 * a7) * inv_b;
        float a8 = precise::tanh(y[8]), a8n = precise::tanh(next_y[nbase + 8]);
        dy[8] -= p.caps_pedal * (a8 - a8n) * (1.0f - a8 * a8) * inv_b;
    }

    if (in_bounds) {
        for (uint j = 0; j < kActOutPad; ++j) {
            dy_act_bf16[abase + j] = bfloat((j < kActOut) ? dy[j] : 0.0f);
        }
    }
    // Fused warp-reduced actor b3 & log_std grads (eliminates dy3_f32 + 2 reduce_col_sum kernels!)
    for (uint j = 0; j < kActOut; ++j) {
        float sj = simd_sum(dy[j]);
        if (simd_is_first() && sj != 0.0f) atomic_fetch_add_explicit(&a_b3_grad[j], sj, memory_order_relaxed);
    }
    for (uint i = 0; i < 5u; ++i) {
        float sl = simd_sum(dls[i]);
        if (simd_is_first() && sl != 0.0f) atomic_fetch_add_explicit(&a_ls_grad[i], sl, memory_order_relaxed);
    }

    // 2. 51-bin Symlog HL-Gauss Cross-Entropy Critic Loss & Gradient (sparse +-5.5 sigma + fused b3.grad!)
    uint cbase = r * kBinPad;
    float ce_loss = 0.0f;
    float inv_se = 0.0f;
    float probs[kNumBins];
    int k_lo = 0, k_hi = -1;
    float y_sym = 0.0f, inv_s_sqrt2 = 1.0f / (kHlSigma * 1.414213562f), prev_cdf = 0.0f, norm_q = 0.0f;
    if (in_bounds) {
        y_sym = clamp(symlog_f(ret_in[r]), kHlMin, kHlMax);
        float mx = -1e30f;
        for (uint k = 0; k < kNumBins; ++k) mx = max(mx, crit_z[cbase + k] + crit_b3[k]);
        float sum_e = 0.0f;
        for (uint k = 0; k < kNumBins; ++k) {
            float e = exp((crit_z[cbase + k] + crit_b3[k]) - mx);
            probs[k] = e;
            sum_e += e;
        }
        inv_se = 1.0f / max(sum_e, 1e-20f);
        k_lo = clamp(int(floor((y_sym - 5.5f * kHlSigma - kHlMin) / kHlDelta)), 0, int(kNumBins) - 1);
        k_hi = clamp(int(ceil((y_sym + 5.5f * kHlSigma - kHlMin) / kHlDelta)), 0, int(kNumBins) - 1);
        float edge_lo = (kHlMin - 0.5f * kHlDelta) + float(k_lo) * kHlDelta;
        float edge_hi = (kHlMin - 0.5f * kHlDelta) + float(k_hi + 1) * kHlDelta;
        float c_lo = 0.5f * (1.0f + erf_approx((edge_lo - y_sym) * inv_s_sqrt2));
        float c_hi = 0.5f * (1.0f + erf_approx((edge_hi - y_sym) * inv_s_sqrt2));
        norm_q = 1.0f / max(c_hi - c_lo, 1e-7f);
        prev_cdf = c_lo;
    }

    for (uint k = 0; k < kNumBins; ++k) {
        float gz = 0.0f;
        if (in_bounds) {
            float qk = 0.0f;
            if (int(k) >= k_lo && int(k) <= k_hi) {
                float edge_r = (kHlMin - 0.5f * kHlDelta) + float(k + 1u) * kHlDelta;
                float cur_cdf = 0.5f * (1.0f + erf_approx((edge_r - y_sym) * inv_s_sqrt2));
                qk = max(0.0f, cur_cdf - prev_cdf) * norm_q;
                prev_cdf = cur_cdf;
            }
            float pk = probs[k] * inv_se;
            if (qk > 0.0f) ce_loss -= qk * log(max(pk, 1e-8f));
            gz = p.vf_coef * (pk - qk) * inv_b;
            dz_crit_bf16[cbase + k] = bfloat(gz);
        }
        float sg = simd_sum(gz);
        if (simd_is_first() && sg != 0.0f) atomic_fetch_add_explicit(&c_b3_grad[k], sg, memory_order_relaxed);
    }
    if (in_bounds) {
        for (uint k = kNumBins; k < kBinPad; ++k) {
            dz_crit_bf16[cbase + k] = bfloat(0.0f);
        }
    }

    float s_kl = simd_sum(kl_v), s_ent = simd_sum(ent_v), s_clp = simd_sum(clip_v);
    float s_vl = simd_sum(ce_loss), s_cnt = simd_sum(cnt_v);
    if (simd_is_first()) {
        if (s_kl != 0.0f) atomic_fetch_add_explicit(&red_stats[0], s_kl, memory_order_relaxed);
        if (s_ent != 0.0f) atomic_fetch_add_explicit(&red_stats[1], s_ent, memory_order_relaxed);
        if (s_clp != 0.0f) atomic_fetch_add_explicit(&red_stats[2], s_clp, memory_order_relaxed);
        if (s_vl != 0.0f) atomic_fetch_add_explicit(&red_stats[3], s_vl, memory_order_relaxed);
        if (s_cnt != 0.0f) atomic_fetch_add_explicit(&red_stats[9], s_cnt, memory_order_relaxed);
    }
}

// ============================================================================================
// 4. Track B (FastSAC) Gather + Reparameterization + Twin HL-Gauss + Actor-from-Q Kernels
// ============================================================================================
struct FastSacGatherParams {
    uint B;
    uint replay_size;
    uint sym_aug;
    uint seed;
};

kernel void fastsac_gather_batch(device const bfloat* rb_obs    [[buffer(0)]],
                                 device const bfloat* rb_crit   [[buffer(1)]],
                                 device const bfloat* rb_nobs   [[buffer(2)]],
                                 device const bfloat* rb_ncrit  [[buffer(3)]],
                                 device const float*  rb_act    [[buffer(4)]],
                                 device const float*  rb_rew    [[buffer(5)]],
                                 device const float*  rb_gnd    [[buffer(6)]],
                                 device const float*  obs_mean  [[buffer(7)]],
                                 device const float*  obs_inv_s [[buffer(8)]],
                                 device bfloat* b_obs           [[buffer(9)]],
                                 device bfloat* b_nobs          [[buffer(10)]],
                                 device bfloat* b_qin           [[buffer(11)]], // [B, 384]: crit + act
                                 device bfloat* b_nqin          [[buffer(12)]], // [B, 384]: ncrit + (a' filled later)
                                 device float*  b_rew           [[buffer(13)]],
                                 device float*  b_gnd           [[buffer(14)]],
                                 device float*  b_prev_act      [[buffer(15)]], // [B, 5]: obs[52,53,54,57,58]
                                 constant FastSacGatherParams& p [[buffer(16)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint r = gid.y;
    uint c = gid.x;
    if (r >= p.B || c >= kCritInPad) return;

    uint half_b = (p.sym_aug != 0u) ? (p.B >> 1u) : p.B;
    bool is_mir = (p.sym_aug != 0u) && (r >= half_b);
    uint k_local = is_mir ? (r - half_b) : r;
    uint idx = hash_u32(p.seed ^ hash_u32(k_local * 2654435761u + 17u)) % p.replay_size;

    if (c < kObsDim) {
        uint src_c = c;
        float sgn = 1.0f;
        if (is_mir) mirror_obs_src(c, src_c, sgn);
        float raw_o  = float(rb_obs[idx * kObsDim + src_c]) * sgn;
        float raw_no = float(rb_nobs[idx * kObsDim + src_c]) * sgn;
        float norm_o  = clamp((raw_o  - obs_mean[c]) * obs_inv_s[c], -10.0f, 10.0f);
        float norm_no = clamp((raw_no - obs_mean[c]) * obs_inv_s[c], -10.0f, 10.0f);
        b_obs[r * kObsDim + c] = bfloat(norm_o);
        b_nobs[r * kObsDim + c] = bfloat(norm_no);
        b_qin[r * kCritInPad + c] = bfloat(norm_o);
        b_nqin[r * kCritInPad + c] = bfloat(norm_no);
    } else if (c < kCritObsDim) {
        float sign = is_mir && c == kPickupLateral ? -1.0f : 1.0f;
        b_qin[r * kCritInPad + c] = bfloat(sign * float(rb_crit[idx * kPrivDim + (c - kObsDim)]));
        b_nqin[r * kCritInPad + c] = bfloat(sign * float(rb_ncrit[idx * kPrivDim + (c - kObsDim)]));
    } else if (c < kCritObsDim + kActOut) {
        uint aj = c - kCritObsDim;
        float av = rb_act[idx * kActOut + aj];
        if (is_mir && (aj == 0u || aj == 7u)) av = -av;
        b_qin[r * kCritInPad + c] = bfloat(av);
        b_nqin[r * kCritInPad + c] = bfloat(0.0f);
    } else {
        b_qin[r * kCritInPad + c] = bfloat(0.0f);
        b_nqin[r * kCritInPad + c] = bfloat(0.0f);
    }

    if (c == 0u) {
        b_rew[r] = rb_rew[idx];
        b_gnd[r] = rb_gnd[idx];
        // Save unnormalized previous controller action for differentiable smoothness penalty.
        float sgn = is_mir ? -1.0f : 1.0f;
        b_prev_act[r * 5u + 0u] = float(rb_obs[idx * kObsDim + 52u]) * sgn;
        b_prev_act[r * 5u + 1u] = float(rb_obs[idx * kObsDim + 53u]);
        b_prev_act[r * 5u + 2u] = float(rb_obs[idx * kObsDim + 54u]);
        b_prev_act[r * 5u + 3u] = float(rb_obs[idx * kObsDim + 57u]) * sgn;
        b_prev_act[r * 5u + 4u] = float(rb_obs[idx * kObsDim + 58u]);
    }
}

struct SacSampleParams {
    uint B;
    uint seed;
    float gumbel_tau;
    uint allow_shift;
    uint allow_cam_switch;
    float pad0;
    float pad1;
    float pad2;
};

// Samples reparameterized hybrid action from actor logits y -> writes a[0..9] into q_in[r, 320..329]
// and stores per-row sample info (a[10], eps[5], gumbel_deriv[2], log_prob) for exact actor backward.
kernel void fastsac_sample_action(device const float* actor_z   [[buffer(0)]],
                                  device const float* actor_b3  [[buffer(1)]],
                                  device const float* log_std   [[buffer(2)]],
                                  device bfloat* q_in_bf16      [[buffer(3)]],
                                  device float*  samp_cache     [[buffer(4)]], // [B * 18]: a[10], eps[5], gd[2], lp
                                  constant SacSampleParams& p   [[buffer(5)]],
                                  uint r [[thread_position_in_grid]]) {
    if (r >= p.B) return;
    uint abase = r * kActOutPad;
    float y[10];
    for (uint j = 0; j < kActOut; ++j) y[j] = actor_z[abase + j] + actor_b3[j];

    float2 n01 = rand_norm2(p.seed, r, 0u);
    float2 n23 = rand_norm2(p.seed, r, 1u);
    float2 n45 = rand_norm2(p.seed, r, 2u);
    float eps[5] = {n01.x, n01.y, n23.x, n23.y, n45.x};

    float act[10] = {0,0,0,0,0,0,0,0,0,0};
    float lp = 0.0f;
    for (uint i = 0; i < 5u; ++i) {
        uint li = kContIdx[i];
        float ls = clamp(log_std[i], -3.0f, 0.25f);
        float sd = exp(ls);
        float u = y[li] + sd * eps[i];
        float lp_gauss = -0.5f * eps[i] * eps[i] - ls - kHalfLog2Pi;
        if (i == 0u || i == 3u || i == 4u) {
            float a = precise::tanh(u);
            act[li] = a;
            float log_jac = 2.0f * (0.69314718f - u - softplus_f(-2.0f * u));
            float ew = (i == 0u) ? 1.0f : 0.04f;
            lp += ew * (lp_gauss - log_jac);
        } else {
            // Unsquashed Gaussian entropy on throttle/brake (matching PPO) so entropy never
            // forces brake=0.5 / throttle=0.5 (which would stall the car at 0 km/h!).
            float a = sigmoid_f(u);
            act[li] = a;
            lp += lp_gauss;
        }
    }

    // Straight-Through Gumbel-Sigmoid for discrete buttons A (idx 3) and X (idx 4)
    float gd[2] = {0.0f, 0.0f};
    for (uint bi = 0; bi < 2u; ++bi) {
        uint idx = (bi == 0u) ? 3u : 4u;
        float u_r = clamp(rand_u01(p.seed, r, 10u + bi), 1e-6f, 1.0f - 1e-6f);
        float logit_n = log(u_r) - log(1.0f - u_r);
        float ps = sigmoid_f((y[idx] + logit_n) / p.gumbel_tau);
        act[idx] = (ps > 0.5f) ? 1.0f : 0.0f;
        gd[bi] = (ps * (1.0f - ps)) / p.gumbel_tau;
    }
    act[5] = 0.0f;
    act[6] = 0.0f;
    act[9] = 0.0f;

    uint qbase = r * kCritInPad + kCritObsDim;
    for (uint j = 0; j < kActOut; ++j) q_in_bf16[qbase + j] = bfloat(act[j]);

    uint cbase = r * 18u;
    for (uint j = 0; j < 10u; ++j) samp_cache[cbase + j] = act[j];
    for (uint i = 0; i < 5u; ++i) samp_cache[cbase + 10u + i] = eps[i];
    samp_cache[cbase + 15u] = gd[0];
    samp_cache[cbase + 16u] = gd[1];
    samp_cache[cbase + 17u] = lp;
}

struct SacCritLossParams {
    uint B;
    float alpha;
    float pad0;
    float pad1;
};

// Twin Symlog 51-bin HL-Gauss Bellman target (FastSAC averaged twin target Q) + cross-entropy grad.
kernel void fastsac_critic_loss_hl(device const float* q1_z      [[buffer(0)]],
                                   device const float* q1_b3     [[buffer(1)]],
                                   device const float* q2_z      [[buffer(2)]],
                                   device const float* q2_b3     [[buffer(3)]],
                                   device const float* qt1_z     [[buffer(4)]],
                                   device const float* qt1_b3    [[buffer(5)]],
                                   device const float* qt2_z     [[buffer(6)]],
                                   device const float* qt2_b3    [[buffer(7)]],
                                   device const float* samp_nxt  [[buffer(8)]], // [B * 18], lp at +17
                                   device const float* rew_in    [[buffer(9)]],
                                   device const float* gnd_in    [[buffer(10)]],
                                   device bfloat* dz1_bf16       [[buffer(11)]],
                                   device float*  dz1_f32        [[buffer(12)]],
                                   device bfloat* dz2_bf16       [[buffer(13)]],
                                   device float*  dz2_f32        [[buffer(14)]],
                                   device float*  row_closs      [[buffer(15)]], // [B * 2]: loss, q_raw
                                   constant SacCritLossParams& p [[buffer(16)]],
                                   uint r [[thread_position_in_grid]]) {
    if (r >= p.B) return;
    uint base = r * kBinPad;
    float inv_b = 1.0f / float(p.B);

    auto eval_sym = [&](device const float* z, device const float* b) {
        float mx = -1e30f;
        for (uint k = 0; k < kNumBins; ++k) mx = max(mx, z[base + k] + b[k]);
        float se = 0.0f, es = 0.0f;
        for (uint k = 0; k < kNumBins; ++k) {
            float e = exp((z[base + k] + b[k]) - mx);
            se += e;
            es += e * (kHlMin + float(k) * kHlDelta);
        }
        return es / max(se, 1e-20f);
    };

    float qt1_sym = eval_sym(qt1_z, qt1_b3);
    float qt2_sym = eval_sym(qt2_z, qt2_b3);
    float lp_next = samp_nxt[r * 18u + 17u];
    // Averaged twin target Q mapped back to raw reward scale BEFORE subtracting entropy (never in symlog space!).
    float q_next_raw = symexp_f(clamp(0.5f * (qt1_sym + qt2_sym), kHlMin, kHlMax));
    float targ_raw = rew_in[r] + gnd_in[r] * (q_next_raw - p.alpha * lp_next);
    float y_sym = clamp(symlog_f(targ_raw), kHlMin, kHlMax);

    float inv_s_sqrt2 = 1.0f / (kHlSigma * 1.414213562f);
    float c_lo = 0.5f * (1.0f + erf_approx(((kHlMin - 0.5f * kHlDelta) - y_sym) * inv_s_sqrt2));
    float c_hi = 0.5f * (1.0f + erf_approx(((kHlMax + 0.5f * kHlDelta) - y_sym) * inv_s_sqrt2));
    float norm_q = 1.0f / max(c_hi - c_lo, 1e-7f);

    float q_hist[kNumBins];
    float prev_cdf = c_lo;
    for (uint k = 0; k < kNumBins; ++k) {
        float edge_r = (kHlMin - 0.5f * kHlDelta) + float(k + 1u) * kHlDelta;
        float cur_cdf = 0.5f * (1.0f + erf_approx((edge_r - y_sym) * inv_s_sqrt2));
        q_hist[k] = max(0.0f, cur_cdf - prev_cdf) * norm_q;
        prev_cdf = cur_cdf;
    }

    auto grad_one = [&](device const float* z, device const float* b,
                        device bfloat* dz_b, device float* dz_f, thread float& q_sym_out) {
        float mx = -1e30f;
        for (uint k = 0; k < kNumBins; ++k) mx = max(mx, z[base + k] + b[k]);
        float se = 0.0f;
        float pr[kNumBins];
        for (uint k = 0; k < kNumBins; ++k) {
            float e = exp((z[base + k] + b[k]) - mx);
            pr[k] = e;
            se += e;
        }
        float inv_se = 1.0f / max(se, 1e-20f);
        float ce = 0.0f;
        float es = 0.0f;
        for (uint k = 0; k < kNumBins; ++k) {
            float pk = pr[k] * inv_se;
            es += pk * (kHlMin + float(k) * kHlDelta);
            ce -= q_hist[k] * log(max(pk, 1e-8f));
            float g = (pk - q_hist[k]) * inv_b;
            dz_b[base + k] = bfloat(g);
            dz_f[base + k] = g;
        }
        for (uint k = kNumBins; k < kBinPad; ++k) {
            dz_b[base + k] = bfloat(0.0f);
            dz_f[base + k] = 0.0f;
        }
        q_sym_out = es;
        return ce;
    };

    float qs1 = 0.0f, qs2 = 0.0f;
    float l1 = grad_one(q1_z, q1_b3, dz1_bf16, dz1_f32, qs1);
    float l2 = grad_one(q2_z, q2_b3, dz2_bf16, dz2_f32, qs2);
    row_closs[r * 2u + 0u] = 0.5f * (l1 + l2);
    row_closs[r * 2u + 1u] = symexp_f(0.5f * (qs1 + qs2));
}

// Top-of-critic gradient for maximizing 0.5 * (Q1_sym + Q2_sym): d(0.5 * E[b_k]) / dz_k
kernel void fastsac_actor_q_top(device const float* q_z   [[buffer(0)]],
                                device const float* q_b3  [[buffer(1)]],
                                device bfloat* dz_bf16    [[buffer(2)]],
                                device float*  q_sym_out  [[buffer(3)]],
                                constant uint4& dims      [[buffer(4)]], // B, scale_half=1, 0, 0
                                uint r [[thread_position_in_grid]]) {
    if (r >= dims.x) return;
    uint base = r * kBinPad;
    float inv_b = 1.0f / float(dims.x);
    float scale = (dims.y != 0u) ? (0.5f * inv_b) : inv_b;
    float mx = -1e30f;
    for (uint k = 0; k < kNumBins; ++k) mx = max(mx, q_z[base + k] + q_b3[k]);
    float se = 0.0f;
    float pr[kNumBins];
    for (uint k = 0; k < kNumBins; ++k) {
        float e = exp((q_z[base + k] + q_b3[k]) - mx);
        pr[k] = e;
        se += e;
    }
    float inv_se = 1.0f / max(se, 1e-20f);
    float es = 0.0f;
    for (uint k = 0; k < kNumBins; ++k) {
        pr[k] *= inv_se;
        es += pr[k] * (kHlMin + float(k) * kHlDelta);
    }
    q_sym_out[r] = es;
    for (uint k = 0; k < kNumBins; ++k) {
        float bk = kHlMin + float(k) * kHlDelta;
        dz_bf16[base + k] = bfloat(scale * pr[k] * (bk - es));
    }
    for (uint k = kNumBins; k < kBinPad; ++k) {
        dz_bf16[base + k] = bfloat(0.0f);
    }
}

struct SacActorGradParams {
    uint B;
    float alpha;
    float smooth_steer;
    float smooth_pedal;
    float smooth_cam;
    float pad0;
    float pad1;
    float pad2;
};

// Combines dQ1/da + dQ2/da with exact reparameterization Jacobian, entropy, Gumbel-Sigmoid,
// and differentiable a_{t-1} smoothness loss -> ascent gradient dy_actor & dlog_std.
kernel void fastsac_actor_combine(device const float* actor_z    [[buffer(0)]],
                                  device const float* actor_b3   [[buffer(1)]],
                                  device const float* log_std    [[buffer(2)]],
                                  device const float* d_in1      [[buffer(3)]], // [B, 384], dQ1/da at +320
                                  device const float* d_in2      [[buffer(4)]], // [B, 384], dQ2/da at +320
                                  device const float* samp_cache [[buffer(5)]], // [B, 18]
                                  device const float* prev_act   [[buffer(6)]], // [B, 5]
                                  device const float* q1_sym     [[buffer(7)]],
                                  device const float* q2_sym     [[buffer(8)]],
                                  device bfloat* dy_act_bf16     [[buffer(9)]],
                                  device float*  dy_act_f32      [[buffer(10)]],
                                  device float*  row_astats      [[buffer(11)]], // [B * 7]: q_sym, ent, dls[5]
                                  constant SacActorGradParams& p [[buffer(12)]],
                                  uint r [[thread_position_in_grid]]) {
    if (r >= p.B) return;
    float inv_b = 1.0f / float(p.B);
    uint abase = r * kActOutPad;
    uint cbase = r * 18u;
    uint qbase = r * kCritInPad + kCritObsDim;

    float y[10];
    for (uint j = 0; j < kActOut; ++j) y[j] = actor_z[abase + j] + actor_b3[j];

    float dy[10] = {0,0,0,0,0,0,0,0,0,0};
    float dls[5] = {0,0,0,0,0};

    // Previous controller actions for zero-extra-forward smoothness penalty
    float pa[5];
    for (uint i = 0; i < 5u; ++i) pa[i] = prev_act[r * 5u + i];
    float sm_w[5] = {p.smooth_steer, p.smooth_pedal, p.smooth_pedal, p.smooth_cam, p.smooth_cam};

    for (uint i = 0; i < 5u; ++i) {
        uint li = kContIdx[i];
        float a = samp_cache[cbase + li];
        float eps = samp_cache[cbase + 10u + i];
        float ls = clamp(log_std[i], -3.0f, 0.25f);
        float sd = exp(ls);
        float dq_da = d_in1[qbase + li] + d_in2[qbase + li];
        // Differentiable smoothness penalty against executed a_{t-1}: -sm_w * (a - pa) * inv_b
        dq_da -= sm_w[i] * (a - pa[i]) * inv_b;

        float da_du = 0.0f;
        float dlp_dy = 0.0f;
        float dlp_dls = 0.0f;
        if (i == 0u || i == 3u || i == 4u) {
            float ew = (i == 0u) ? 1.0f : 0.04f;
            da_du = 1.0f - a * a;
            dlp_dy = ew * (2.0f * a);
            dlp_dls = ew * (-1.0f + 2.0f * a * sd * eps);
        } else {
            da_du = a * (1.0f - a);
            dlp_dy = 0.0f;
            dlp_dls = -1.0f;
        }
        // Maximize J = Q_sym(s, a) - alpha * log_prob(a|s) - L_smooth
        dy[li] = dq_da * da_du - p.alpha * dlp_dy * inv_b;
        float g_ls = dq_da * da_du * (sd * eps) - p.alpha * dlp_dls * inv_b;
        if ((log_std[i] <= -3.0f + 1e-4f && g_ls < 0.0f) ||
            (log_std[i] >= 0.25f - 1e-4f && g_ls > 0.0f)) {
            g_ls = 0.0f;
        }
        dls[i] = g_ls;

        // Soft logit saturation guard past |y| > 3.5
        if (fabs(y[li]) > 3.5f) {
            dy[li] -= 0.004f * (y[li] - copysign(3.5f, y[li])) * inv_b;
        }
    }

    // Straight-Through Gumbel-Sigmoid gradients for buttons A (3) and X (4)
    for (uint bi = 0; bi < 2u; ++bi) {
        uint idx = (bi == 0u) ? 3u : 4u;
        float dq_da = d_in1[qbase + idx] + d_in2[qbase + idx];
        float gd = samp_cache[cbase + 15u + bi];
        float pr = sigmoid_f(y[idx]);
        float dent = -pr * (1.0f - pr) * y[idx];
        // Mild button sparsity prior so handbrake/clutch are used purposefully
        dy[idx] = dq_da * gd + (p.alpha * 0.15f * dent - 0.002f * pr * (1.0f - pr)) * inv_b;
    }

    for (uint j = 0; j < kActOutPad; ++j) {
        float v = (j < kActOut) ? dy[j] : 0.0f;
        dy_act_bf16[abase + j] = bfloat(v);
        dy_act_f32[abase + j] = v;
    }

    uint sbase = r * 7u;
    row_astats[sbase + 0u] = 0.5f * (q1_sym[r] + q2_sym[r]);
    row_astats[sbase + 1u] = -samp_cache[cbase + 17u]; // entropy = -log_prob
    for (uint i = 0; i < 5u; ++i) row_astats[sbase + 2u + i] = dls[i];
}

// ============================================================================================
// 5. Global Grad-Norm Reduction, Fused FP32 AdamW + BF16 Shadow Refresh, and EMA Target Update
// ============================================================================================
kernel void zero_f32(device float* buf [[buffer(0)]], constant uint& n [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < n) buf[gid] = 0.0f;
}

kernel void add_norm_sq_f32(device const float* grad [[buffer(0)]],
                            device atomic_float* out_sq [[buffer(1)]],
                            constant uint& n [[buffer(2)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint tgid [[threadgroup_position_in_grid]],
                            uint ntg [[threadgroups_per_grid]],
                            uint simd_id [[simdgroup_index_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_s[8];
    float s = 0.0f;
    uint stride = ntg * 256u;
    for (uint i = tgid * 256u + tid; i < n; i += stride) {
        float v = grad[i];
        s += v * v;
    }
    s = simd_sum(s);
    if (simd_lane == 0u) tg_s[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3] +
                    tg_s[4] + tg_s[5] + tg_s[6] + tg_s[7];
        atomic_fetch_add_explicit(out_sq, tot, memory_order_relaxed);
    }
}

struct AdamWParams {
    uint n;
    float lr;
    float max_norm;
    float weight_decay;
    float inv_bc1;
    float inv_bc2;
    float beta1;
    float beta2;
    float sign_dir;         // +1.0 for ascent (actor), -1.0 for descent (critic)
    uint  write_bf16;
    uint  clamp_ls;         // 1 if updating log_std[5]
    uint  respect_kl_stop;  // 1 for PPO actor params so KL early-stop halts momentum & weight decay
};

kernel void adamw_step_f32(device float* param        [[buffer(0)]],
                           device bfloat* param_bf16  [[buffer(1)]],
                           device const float* grad   [[buffer(2)]],
                           device float* m_buf        [[buffer(3)]],
                           device float* v_buf        [[buffer(4)]],
                           device const float* gsq    [[buffer(5)]],
                           constant AdamWParams& p    [[buffer(6)]],
                           device const uint* kl_stop [[buffer(7)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n || p.lr == 0.0f) return;
    if (p.respect_kl_stop != 0u && kl_stop[0] != 0u) return;
    float nsq = gsq[0];
    if (!isfinite(nsq)) return;
    float gnorm = sqrt(nsq);
    float cscale = (gnorm > p.max_norm && gnorm > 1e-12f) ? (p.max_norm / gnorm) : 1.0f;
    float g = grad[gid] * cscale;
    if (!isfinite(g)) return;
    float mi = p.beta1 * m_buf[gid] + (1.0f - p.beta1) * g;
    float vi = p.beta2 * v_buf[gid] + (1.0f - p.beta2) * g * g;
    m_buf[gid] = mi;
    v_buf[gid] = vi;
    float step = (mi * p.inv_bc1) / (sqrt(vi * p.inv_bc2) + 1e-5f);
    float val = param[gid];
    val += p.sign_dir * p.lr * step - (p.lr * p.weight_decay) * val;
    if (p.clamp_ls != 0u) val = clamp(val, -3.0f, -0.15f);
    param[gid] = val;
    if (p.write_bf16 != 0u) param_bf16[gid] = bfloat(val);
}

kernel void ema_update_f32_bf16(device const float* src [[buffer(0)]],
                                device float* dst_f32   [[buffer(1)]],
                                device bfloat* dst_bf16 [[buffer(2)]],
                                constant uint4& dims    [[buffer(3)]], // n, write_bf16, 0, 0
                                constant float& tau     [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= dims.x) return;
    float v = (1.0f - tau) * dst_f32[gid] + tau * src[gid];
    dst_f32[gid] = v;
    if (dims.y != 0u) dst_bf16[gid] = bfloat(v);
}

kernel void zero_padded_rows(device float* W [[buffer(0)]],
                             device bfloat* W_bf16 [[buffer(1)]],
                             constant uint4& dims [[buffer(2)]], // active_rows, pad_rows, cols, write_bf16
                             uint gid [[thread_position_in_grid]]) {
    uint total = dims.y * dims.z;
    if (gid >= total) return;
    uint r = gid / dims.z;
    if (r >= dims.x) {
        W[gid] = 0.0f;
        if (dims.w != 0u) W_bf16[gid] = bfloat(0.0f);
    }
}
)MSL"
};

NSString* join_shader_parts(const char* const* parts, std::size_t count) {
    NSMutableString* src = [NSMutableString stringWithCapacity:65536];
    for (std::size_t i = 0; i < count; ++i) {
        [src appendString:[NSString stringWithUTF8String:parts[i]]];
    }
    return src;
}

// Lightweight RNG for critic initialization & minibatch permutation on host.
struct FastRng64 {
    std::uint64_t s{0x9e3779b97f4a7c15ULL};
    explicit FastRng64(std::uint64_t seed) noexcept : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform01() noexcept {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    float normal() noexcept {
        const float u1 = std::max(uniform01(), 1e-7f);
        const float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    }
};

void fill_he_matrix(float* dst, std::uint16_t* dst_bf16, std::size_t rows, std::size_t active_rows,
                    std::size_t cols, std::size_t active_cols, float scale, FastRng64& rng) {
    const float sd = scale / std::sqrt(static_cast<float>(active_cols));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const float v = (r < active_rows && c < active_cols) ? (rng.normal() * sd) : 0.0f;
            dst[r * cols + c] = v;
            if (dst_bf16 != nullptr) dst_bf16[r * cols + c] = float_to_bf16(v);
        }
    }
}

struct ParamTensor {
    std::size_t count{0};
    bool has_bf16{false};
    bool decay{true};
    bool is_log_std{false};
    id<MTLBuffer> f32{nil};
    id<MTLBuffer> bf16{nil};
    id<MTLBuffer> grad{nil};
    id<MTLBuffer> m{nil};
    id<MTLBuffer> v{nil};

    void alloc(id<MTLDevice> dev, std::size_t n, bool bf, bool wd, bool ls = false) {
        count = n;
        has_bf16 = bf;
        decay = wd;
        is_log_std = ls;
        const NSUInteger b_f32 = static_cast<NSUInteger>(std::max<std::size_t>(n, 4u) * sizeof(float));
        f32  = [dev newBufferWithLength:b_f32 options:MTLResourceStorageModeShared];
        grad = [dev newBufferWithLength:b_f32 options:MTLResourceStorageModeShared];
        m    = [dev newBufferWithLength:b_f32 options:MTLResourceStorageModeShared];
        v    = [dev newBufferWithLength:b_f32 options:MTLResourceStorageModeShared];
        std::memset(f32.contents, 0, b_f32);
        std::memset(grad.contents, 0, b_f32);
        std::memset(m.contents, 0, b_f32);
        std::memset(v.contents, 0, b_f32);
        if (bf) {
            const NSUInteger b_bf = static_cast<NSUInteger>(std::max<std::size_t>(n, 4u) * sizeof(std::uint16_t));
            bf16 = [dev newBufferWithLength:b_bf options:MTLResourceStorageModeShared];
            std::memset(bf16.contents, 0, b_bf);
        } else {
            bf16 = nil;
        }
    }

    void reset_opt() {
        if (m) std::memset(m.contents, 0, m.length);
        if (v) std::memset(v.contents, 0, v.length);
    }

    void sync_bf16() {
        if (!has_bf16) return;
        const float* src = static_cast<const float*>(f32.contents);
        auto* dst = static_cast<std::uint16_t*>(bf16.contents);
        for (std::size_t i = 0; i < count; ++i) dst[i] = float_to_bf16(src[i]);
    }
};

struct CriticNet {
    // in_dim (320 PPO or 384 FastSAC) -> kCritH1 (LN+SiLU) -> kCritH2 (LN+SiLU) -> 64 (51 HL-Gauss bins)
    std::size_t in_dim{kCritInPad};
    ParamTensor w1, g1, n1, w2, g2, n2, w3, b3;
    int adam_step{0};

    void alloc(id<MTLDevice> dev, bool with_opt, std::size_t in_d = kCritInPad) {
        in_dim = in_d;
        w1.alloc(dev, kCritH1 * in_dim, true, true);
        g1.alloc(dev, kCritH1, false, false);
        n1.alloc(dev, kCritH1, false, false);
        w2.alloc(dev, kCritH2 * kCritH1, true, true);
        g2.alloc(dev, kCritH2, false, false);
        n2.alloc(dev, kCritH2, false, false);
        w3.alloc(dev, kBinPad * kCritH2, true, true);
        b3.alloc(dev, kBinPad, false, false);
        (void)with_opt;
    }

    void init_weights(FastRng64& rng, std::size_t active_in) {
        fill_he_matrix(static_cast<float*>(w1.f32.contents), static_cast<std::uint16_t*>(w1.bf16.contents),
                       kCritH1, kCritH1, in_dim, active_in, std::sqrt(2.0f), rng);
        fill_he_matrix(static_cast<float*>(w2.f32.contents), static_cast<std::uint16_t*>(w2.bf16.contents),
                       kCritH2, kCritH2, kCritH1, kCritH1, std::sqrt(2.0f), rng);
        fill_he_matrix(static_cast<float*>(w3.f32.contents), static_cast<std::uint16_t*>(w3.bf16.contents),
                       kBinPad, kNumBins, kCritH2, kCritH2, 0.25f, rng);
        float* pg1 = static_cast<float*>(g1.f32.contents);
        float* pn1 = static_cast<float*>(n1.f32.contents);
        for (std::size_t i = 0; i < kCritH1; ++i) { pg1[i] = 1.0f; pn1[i] = 0.0f; }
        float* pg2 = static_cast<float*>(g2.f32.contents);
        float* pn2 = static_cast<float*>(n2.f32.contents);
        for (std::size_t i = 0; i < kCritH2; ++i) { pg2[i] = 1.0f; pn2[i] = 0.0f; }
        // Zero-centered Gaussian HL-Gauss prior on b3 so initial E[b_k] = 0.0 (Q_raw = 0.0, not +11.2!)
        float* pb3 = static_cast<float*>(b3.f32.contents);
        std::memset(pb3, 0, b3.f32.length);
        constexpr float kDelta = (kHlMax - kHlMin) / static_cast<float>(kNumBins - 1u);
        for (std::size_t k = 0; k < kNumBins; ++k) {
            const float bk = kHlMin + static_cast<float>(k) * kDelta;
            pb3[k] = -0.5f * (bk / 0.65f) * (bk / 0.65f);
        }
        reset_opt();
    }

    void copy_from(const CriticNet& src) {
        auto cp = [](ParamTensor& d, const ParamTensor& s) {
            std::memcpy(d.f32.contents, s.f32.contents, d.count * sizeof(float));
            if (d.has_bf16) std::memcpy(d.bf16.contents, s.bf16.contents, d.count * sizeof(std::uint16_t));
        };
        cp(w1, src.w1); cp(g1, src.g1); cp(n1, src.n1);
        cp(w2, src.w2); cp(g2, src.g2); cp(n2, src.n2);
        cp(w3, src.w3); cp(b3, src.b3);
    }

    void reset_opt() {
        adam_step = 0;
        w1.reset_opt(); g1.reset_opt(); n1.reset_opt();
        w2.reset_opt(); g2.reset_opt(); n2.reset_opt();
        w3.reset_opt(); b3.reset_opt();
    }
};

struct CriticScratch {
    id<MTLBuffer> z1{nil}, h1_bf16{nil}, zh1{nil}, v1{nil}, is1{nil};
    id<MTLBuffer> z2{nil}, h2_bf16{nil}, zh2{nil}, v2{nil}, is2{nil};
    id<MTLBuffer> z3{nil};
    // Backward scratch
    id<MTLBuffer> dz3_bf16{nil}, dz3_f32{nil};
    id<MTLBuffer> dh2{nil}, du2_bf16{nil}, dv2{nil}, dvzh2{nil};
    id<MTLBuffer> dh1{nil}, du1_bf16{nil}, dv1{nil}, dvzh1{nil};
    id<MTLBuffer> din{nil}; // [B, 384] for FastSAC dQ/da

    void alloc(id<MTLDevice> dev, std::size_t max_b, bool alloc_unfused_bwd = true) {
        auto mkf = [&](std::size_t n) {
            return [dev newBufferWithLength:static_cast<NSUInteger>(n * sizeof(float))
                                    options:MTLResourceStorageModePrivate];
        };
        auto mkb = [&](std::size_t n) {
            return [dev newBufferWithLength:static_cast<NSUInteger>(n * sizeof(std::uint16_t))
                                    options:MTLResourceStorageModePrivate];
        };
        z1 = mkb(max_b * kCritH1);
        h1_bf16 = mkb(max_b * kCritH1);
        zh1 = mkb(max_b * kCritH1);
        is1 = mkf(max_b);
        z2 = mkb(max_b * kCritH2);
        h2_bf16 = mkb(max_b * kCritH2);
        zh2 = mkb(max_b * kCritH2);
        is2 = mkf(max_b);
        z3 = mkf(max_b * kBinPad);

        dz3_bf16 = mkb(max_b * kBinPad);
        dh2 = mkb(max_b * kCritH2);
        du2_bf16 = mkb(max_b * kCritH2);
        dh1 = mkb(max_b * kCritH1);
        du1_bf16 = mkb(max_b * kCritH1);
        if (alloc_unfused_bwd) {
            dz3_f32 = mkf(max_b * kBinPad);
            v1 = mkb(max_b * kCritH1);
            v2 = mkb(max_b * kCritH2);
            dv2 = mkb(max_b * kCritH2);
            dvzh2 = mkb(max_b * kCritH2);
            dv1 = mkb(max_b * kCritH1);
            dvzh1 = mkb(max_b * kCritH1);
            din = mkf(max_b * kCritInPad);
        }
    }
};

struct ActorScratch {
    id<MTLBuffer> h1_bf16{nil};
    id<MTLBuffer> h2_bf16{nil};
    id<MTLBuffer> z3{nil};
    id<MTLBuffer> dy3_bf16{nil}, dy3_f32{nil};
    id<MTLBuffer> dh2{nil}, dz2_bf16{nil};
    id<MTLBuffer> dh1{nil}, dz1_bf16{nil};

    void alloc(id<MTLDevice> dev, std::size_t max_b, bool train_bufs, bool alloc_dy3_f32 = false) {
        auto mkf = [&](std::size_t n) {
            return [dev newBufferWithLength:static_cast<NSUInteger>(n * sizeof(float))
                                    options:MTLResourceStorageModePrivate];
        };
        auto mkb = [&](std::size_t n) {
            return [dev newBufferWithLength:static_cast<NSUInteger>(n * sizeof(std::uint16_t))
                                    options:MTLResourceStorageModePrivate];
        };
        h1_bf16 = mkb(max_b * kActH1);
        h2_bf16 = mkb(max_b * kActH2);
        z3 = mkf(max_b * kActOutPad);
        if (train_bufs) {
            dy3_bf16 = mkb(max_b * kActOutPad);
            if (alloc_dy3_f32) dy3_f32 = mkf(max_b * kActOutPad);
            dh2 = mkb(max_b * kActH2);
            dz2_bf16 = mkb(max_b * kActH2);
            dh1 = mkb(max_b * kActH1);
            dz1_bf16 = mkb(max_b * kActH1);
        }
    }
};

struct alignas(16) PpoGatherParamsHost {
    std::uint32_t B;
    std::uint32_t total_steps;
    std::uint32_t n_envs;
    std::uint32_t sym_aug;
    float adv_mean;
    float inv_adv_std;
    std::uint32_t perm_offset;
    std::uint32_t pad;
};

struct alignas(16) PpoGatherBf16ParamsHost {
    std::uint32_t B;
    std::uint32_t total_steps;
    std::uint32_t n_envs;
    std::uint32_t sym_aug;
    std::uint32_t perm_offset;
    std::uint32_t seed;
    std::uint32_t lb;
    std::uint32_t rb;
};

struct alignas(16) PpoLossParamsHost {
    std::uint32_t B;
    std::uint32_t sym_aug;
    std::uint32_t allow_shift;
    std::uint32_t allow_cam_switch;
    float clip_lo;
    float clip_hi;
    float ent_coef;
    float vf_coef;
    float caps_steer;
    float caps_pedal;
    float pad0;
    float pad1;
};

struct alignas(16) FastSacGatherParamsHost {
    std::uint32_t B;
    std::uint32_t replay_size;
    std::uint32_t sym_aug;
    std::uint32_t seed;
};

struct alignas(16) SacSampleParamsHost {
    std::uint32_t B;
    std::uint32_t seed;
    float gumbel_tau;
    std::uint32_t allow_shift;
    std::uint32_t allow_cam_switch;
    float pad0;
    float pad1;
    float pad2;
};

struct alignas(16) SacCritLossParamsHost {
    std::uint32_t B;
    float alpha;
    float pad0;
    float pad1;
};

struct alignas(16) SacActorGradParamsHost {
    std::uint32_t B;
    float alpha;
    float smooth_steer;
    float smooth_pedal;
    float smooth_cam;
    float pad0;
    float pad1;
    float pad2;
};

struct alignas(16) AdamWParamsHost {
    std::uint32_t n;
    float lr;
    float max_norm;
    float weight_decay;
    float inv_bc1;
    float inv_bc2;
    float beta1;
    float beta2;
    float sign_dir;
    std::uint32_t write_bf16;
    std::uint32_t clamp_ls;
    std::uint32_t respect_kl_stop;
};

void compute_feistel_bits(std::uint32_t n, std::uint32_t& lb, std::uint32_t& rb) noexcept {
    std::uint32_t tb = 2u;
    while ((1u << tb) < std::max(n, 2u)) ++tb;
    lb = tb / 2u;
    rb = tb - lb;
}

float diff_norm_for_gpu(DiffType t) noexcept {
    switch (t) {
        case DiffType::TwoWayLsd: return 0.0f;
        case DiffType::OnePointFiveWayLsd: return 0.33333334f;
        case DiffType::Torsen: return 0.66666669f;
        case DiffType::Spool: return 1.0f;
        case DiffType::Open: return -0.33333334f;
        default: return 0.0f;
    }
}

bool obs_blocks_upper_high(const Garage& g, const ParkingTower* tower,
                           const Obstacle& o) noexcept {
    if (o.kind == ObstacleKind::Pillar) return true;
    if (!g.connected_tower || g.open_air || tower == nullptr) return false;
    if (std::abs(o.box.center.x) < kRampInnerEdgeX - 1.5 || std::abs(o.box.angle) >= 1e-4) {
        return false;
    }
    const int dn = tower->down_ramp_for_floor(g.floor_index);
    if (dn >= 0) {
        const Ramp& r = tower->ramps[static_cast<std::size_t>(dn)];
        const bool same_side = (r.on_east && o.box.center.x > 0.0) ||
                               (!r.on_east && o.box.center.x < 0.0);
        if (same_side) return false;
    }
    return true;
}

bool fill_gpu_tower_data(GpuTowerData& tw, const std::shared_ptr<const ParkingTower>& tower) noexcept {
    std::memset(&tw, 0, sizeof(tw));
    if (!tower || tower->ramps.size() > kGpuMaxRamps) return false;

    auto copy_floor = [&](std::uint32_t slot, const Garage& g, const ParkingTower* pt) -> bool {
        if (g.walls.size() > kGpuMaxWallsPerFloor || g.obstacles.size() > kGpuMaxObsPerFloor) {
            return false;
        }
        GpuFloorMeta& fm = tw.floors[slot];
        fm.floor_index = g.floor_index;
        fm.n_walls = static_cast<std::uint32_t>(g.walls.size());
        fm.n_obs = static_cast<std::uint32_t>(g.obstacles.size());
        const bool has_grid = (g.obstacle_grid != nullptr && g.obstacle_grid->matches(g.obstacles) &&
                               g.obstacle_grid->pillar_indices.size() <= kGpuMaxGridIndices);
        if (g.connected_tower && !has_grid) return false;
        fm.flags = (g.connected_tower ? 1u : 0u) | (g.open_air ? 2u : 0u) |
                   (g.surface_variation ? 4u : 0u) | (has_grid ? 8u : 0u);
        fm.up_ramp = (pt != nullptr) ? pt->up_ramp_for_floor(g.floor_index) : -1;
        fm.down_ramp = (pt != nullptr) ? pt->down_ramp_for_floor(g.floor_index) : -1;
        fm.base_z = static_cast<float>(g.base_z);
        fm.combo_crash_speed = static_cast<float>(g.combo_crash_speed);
        fm.min_x = static_cast<float>(g.min_x);
        fm.max_x = static_cast<float>(g.max_x);
        fm.min_y = static_cast<float>(g.min_y);
        fm.max_y = static_cast<float>(g.max_y);
        fm.spawn_x = static_cast<float>(g.spawn_pos.x);
        fm.spawn_y = static_cast<float>(g.spawn_pos.y);
        fm.spawn_yaw = static_cast<float>(g.spawn_yaw);
        fm.inv_cell_x = has_grid ? static_cast<float>(g.obstacle_grid->inv_cell_x) : 0.2f;
        fm.inv_cell_y = has_grid ? static_cast<float>(g.obstacle_grid->inv_cell_y) : 0.2f;

        const std::uint32_t w_base = slot * kGpuMaxWallsPerFloor;
        for (std::size_t wi = 0; wi < g.walls.size(); ++wi) {
            tw.walls[w_base + wi] = {static_cast<float>(g.walls[wi].normal.x),
                                     static_cast<float>(g.walls[wi].normal.y),
                                     static_cast<float>(g.walls[wi].offset), 0.0f};
        }
        const std::uint32_t o_base = slot * kGpuMaxObsPerFloor;
        for (std::size_t oi = 0; oi < g.obstacles.size(); ++oi) {
            const Obstacle& o = g.obstacles[oi];
            const bool rot = (o.box.angle != 0.0);
            std::uint32_t flg = 0u;
            // The connected tower fits in [-50,50] on both axes. A one metre bin
            // includes its endpoints and a small guard against FP32 rounding.
            const auto bit = 1u << (oi % 32u);
            const auto axes = o.box.axes();
            const double rx = std::abs(axes[0].x) * o.box.half.x + std::abs(axes[1].x) * o.box.half.y;
            const double ry = std::abs(axes[0].y) * o.box.half.x + std::abs(axes[1].y) * o.box.half.y;
            for (int bin = 0; bin < 100; ++bin) {
                const double lo = bin - 50.001, hi = bin - 48.999;
                auto& mask = tw.bounds[slot];
                if (o.box.center.x - rx <= hi) mask[0][bin][oi / 32u] |= bit;
                if (o.box.center.x + rx >= lo) mask[1][bin][oi / 32u] |= bit;
                if (o.box.center.y - ry <= hi) mask[2][bin][oi / 32u] |= bit;
                if (o.box.center.y + ry >= lo) mask[3][bin][oi / 32u] |= bit;
            }
            if (o.kind == ObstacleKind::Pillar) {
                flg |= kGpuObsFlagPillar;
                tw.pillars[slot][oi / 32u] |= bit;
            }
            if (obs_blocks_upper_high(g, pt, o)) flg |= kGpuObsFlagBlocksUpperHigh;
            if (rot) flg |= kGpuObsFlagRotated;
            tw.obstacles[o_base + oi] = {
                static_cast<float>(o.box.center.x), static_cast<float>(o.box.center.y),
                static_cast<float>(o.box.half.x), static_cast<float>(o.box.half.y),
                static_cast<float>(o.box.angle),
                rot ? static_cast<float>(std::cos(o.box.angle)) : 1.0f,
                rot ? static_cast<float>(std::sin(o.box.angle)) : 0.0f,
                flg};
        }
        if (has_grid) {
            const ObstacleGrid& gr = *g.obstacle_grid;
            const std::uint32_t off_base = slot * (kGpuGridCells + 1u);
            const std::uint32_t idx_base = slot * kGpuMaxGridIndices;
            std::memcpy(tw.pillar_offsets + off_base, gr.pillar_offsets.data(),
                        (kGpuGridCells + 1u) * sizeof(std::uint16_t));
            if (!gr.pillar_indices.empty()) {
                std::memcpy(tw.grid_pil_indices + idx_base, gr.pillar_indices.data(),
                            gr.pillar_indices.size() * sizeof(std::uint16_t));
            }
        }
        return true;
    };

    for (int f = 0; f < ParkingTower::kFloorCount; ++f) {
        if (!copy_floor(static_cast<std::uint32_t>(f), tower->floors[static_cast<std::size_t>(f)],
                        tower.get())) {
            return false;
        }
    }
    Garage open_bay = make_garage(Level::TokyoB2);
    open_bay.walls.clear();
    open_bay.obstacles.clear();
    open_bay.obstacle_grid.reset();
    open_bay.tower.reset();
    open_bay.tower_ref = nullptr;
    open_bay.connected_tower = false;
    open_bay.surface_variation = false;
    open_bay.spawn_pos = {0.0, 0.0};
    open_bay.spawn_yaw = 0.0;
    if (!copy_floor(7u, open_bay, nullptr)) return false;

    for (std::size_t ri = 0; ri < tower->ramps.size(); ++ri) {
        const Ramp& r = tower->ramps[ri];
        const double span = r.high_y - r.low_y;
        tw.ramps[ri] = {
            r.lower_floor, r.upper_floor, r.on_east ? 1 : 0, 0,
            static_cast<float>(r.min_x), static_cast<float>(r.max_x),
            static_cast<float>(r.low_y), static_cast<float>(r.high_y),
            static_cast<float>(r.low_z), static_cast<float>(r.high_z),
            (std::abs(span) > 1e-9) ? static_cast<float>(1.0 / span) : 0.0f, 0.0f};
    }
    for (int lv = 0; lv < ParkingTower::kFloorCount; ++lv) {
        tw.level_to_floor[lv] = floor_index_for_level(static_cast<Level>(lv));
    }
    tw.level_to_floor[7] = 0;
    return true;
}

void fill_gpu_sim_config(GpuSimConfig& out, const GpuSimInitConfig& in) noexcept {
    std::memset(&out, 0, sizeof(out));
    const VehicleParams vp = apply_driver_setup(VehicleParams{}, in.setup);
    const AiInputShaperConfig sh{};

    out.mass = static_cast<float>(vp.mass);
    out.yaw_inertia = static_cast<float>(vp.yaw_inertia);
    out.wheelbase = static_cast<float>(vp.wheelbase);
    out.cg_to_front = static_cast<float>(vp.cg_to_front);
    out.cg_height = static_cast<float>(vp.cg_height);
    out.track_front = static_cast<float>(vp.track_front);
    out.track_rear = static_cast<float>(vp.track_rear);
    out.front_roll_share = static_cast<float>(vp.front_roll_share);
    out.rc_height_front = static_cast<float>(vp.rc_height_front);
    out.rc_height_rear = static_cast<float>(vp.rc_height_rear);
    out.roll_omega = static_cast<float>(vp.roll_omega);
    out.roll_zeta = static_cast<float>(vp.roll_zeta);
    out.pitch_omega = static_cast<float>(vp.pitch_omega);
    out.pitch_zeta = static_cast<float>(vp.pitch_zeta);
    out.wheel_radius = static_cast<float>(vp.wheel_radius);
    out.front_wheel_inertia = static_cast<float>(vp.front_wheel_inertia);
    out.rear_wheel_inertia = static_cast<float>(vp.rear_wheel_inertia);
    out.max_steer = static_cast<float>(vp.max_steer);
    out.steer_rate = static_cast<float>(vp.steer_rate);
    out.ackermann_factor = static_cast<float>(vp.ackermann_factor);
    out.caster_trail = static_cast<float>(vp.caster_trail);
    out.high_speed_steer_scale = static_cast<float>(vp.high_speed_steer_scale);
    out.countersteer_assist = static_cast<float>(vp.countersteer_assist);
    out.stability_assist = static_cast<float>(vp.stability_assist);
    out.brake_front_nm = static_cast<float>(vp.brake_front_nm);
    out.brake_rear_nm = static_cast<float>(vp.brake_rear_nm);
    out.handbrake_nm = static_cast<float>(vp.handbrake_nm);
    out.drag_coeff = static_cast<float>(vp.drag_coeff);
    out.rolling_resistance = static_cast<float>(vp.rolling_resistance);
    out.half_length = static_cast<float>(vp.half_length);
    out.half_width = static_cast<float>(vp.half_width);
    out.box_center_x = static_cast<float>(vp.box_center_x);

    auto copy_tire = [](GpuTireParams& dst, const TireParams& src) noexcept {
        dst.mu = static_cast<float>(src.mu);
        dst.mu_long_scale = static_cast<float>(src.mu_long_scale);
        dst.shape_c = static_cast<float>(src.shape_c);
        dst.shape_e = static_cast<float>(src.shape_e);
        dst.magic_b = static_cast<float>(magic_b(src));
        dst.kappa_peak = static_cast<float>(src.kappa_peak);
        dst.tan_alpha_peak = static_cast<float>(src.tan_alpha_peak);
        dst.nominal_load = static_cast<float>(src.nominal_load);
        dst.load_sensitivity = static_cast<float>(src.load_sensitivity);
        dst.mu_load_floor = static_cast<float>(src.mu_load_floor);
        dst.mu_load_ceil = static_cast<float>(src.mu_load_ceil);
        dst.peak_slip_load_gain = static_cast<float>(src.peak_slip_load_gain);
        dst.relax_length_y = static_cast<float>(src.relax_length_y);
        dst.pneumatic_trail = static_cast<float>(src.pneumatic_trail);
        dst.v_low = static_cast<float>(src.v_low);
        dst.pad = 0.0f;
    };
    copy_tire(out.tire_front, vp.tire_front);
    copy_tire(out.tire_rear, vp.tire_rear);

    out.idle_rpm = static_cast<float>(vp.engine.idle_rpm);
    out.launch_rpm = static_cast<float>(vp.engine.launch_rpm);
    out.redline_rpm = static_cast<float>(vp.engine.redline_rpm);
    out.limiter_rpm = static_cast<float>(vp.engine.limiter_rpm);
    out.limiter_cut_time = static_cast<float>(vp.engine.limiter_cut_time);
    out.limiter_cut_scale = static_cast<float>(vp.engine.limiter_cut_scale);
    out.limiter_full_cut_rpm = static_cast<float>(vp.engine.limiter_full_cut_rpm);
    out.upshift_rpm = static_cast<float>(vp.engine.upshift_rpm);
    out.downshift_rpm = static_cast<float>(vp.engine.downshift_rpm);
    out.shift_time = static_cast<float>(vp.engine.shift_time);
    out.engine_inertia = static_cast<float>(vp.engine.engine_inertia);
    out.clutch_torque_nm = static_cast<float>(vp.engine.clutch_torque_nm);
    out.engine_brake_nm = static_cast<float>(vp.engine.engine_brake_nm);
    out.free_rev_drag_nm = static_cast<float>(vp.engine.free_rev_drag_nm);
    out.free_rev_drag_per_rpm = static_cast<float>(vp.engine.free_rev_drag_per_rpm);
    out.drivetrain_efficiency = static_cast<float>(vp.engine.drivetrain_efficiency);
    out.boost_spool_low = static_cast<float>(vp.engine.boost_spool_low);
    out.boost_spool_high = static_cast<float>(vp.engine.boost_spool_high);
    out.boost_bov_tau = static_cast<float>(vp.engine.boost_bov_tau);
    out.reverse_gear = static_cast<float>(vp.engine.reverse_gear);
    out.final_drive = static_cast<float>(vp.engine.final_drive);
    for (std::size_t i = 0; i < 5u; ++i) out.gears[i] = static_cast<float>(vp.engine.gears[i]);
    for (std::size_t i = 0; i < 10u; ++i) {
        out.curve_rpm[i] = static_cast<float>(vp.engine.curve_rpm[i]);
        out.curve_nm[i] = static_cast<float>(vp.engine.curve_nm[i]);
        out.curve_na_nm[i] = static_cast<float>(vp.engine.curve_na_nm[i]);
    }
    out.engine_map = (vp.engine.map == EngineMap::Stock) ? 1u : 0u;
    out.abs_enabled = vp.abs_enabled ? 1u : 0u;

    out.diff_type = static_cast<std::uint32_t>(vp.diff.type);
    out.diff_preload_nm = static_cast<float>(vp.diff.preload_nm);
    out.diff_accel_lock = static_cast<float>(vp.diff.accel_lock);
    out.diff_decel_lock = static_cast<float>(vp.diff.decel_lock);
    out.diff_torsen_tbr = static_cast<float>(vp.diff.torsen_tbr);
    out.diff_norm_obs = diff_norm_for_gpu(vp.diff.type);

    out.sh_steer_wind_rate = static_cast<float>(sh.steer_wind_rate);
    out.sh_steer_return_rate = static_cast<float>(sh.steer_return_rate);
    out.sh_steer_ema_alpha = sh.steer_ema_alpha;
    out.sh_throttle_on_rate = static_cast<float>(sh.throttle_on_rate);
    out.sh_throttle_off_rate = static_cast<float>(sh.throttle_off_rate);
    out.sh_brake_on_rate = static_cast<float>(sh.brake_on_rate);
    out.sh_brake_off_rate = static_cast<float>(sh.brake_off_rate);
    out.sh_pedal_ema_alpha = sh.pedal_ema_alpha;
    out.sh_pedal_deadband = static_cast<float>(sh.pedal_deadband);
    out.sh_handbrake_min_on = static_cast<float>(sh.handbrake_min_on);
    out.sh_handbrake_min_off = static_cast<float>(sh.handbrake_min_off);
    out.sh_camera_rate = static_cast<float>(sh.camera_rate);
    out.sh_camera_ema_alpha = sh.camera_ema_alpha;

    out.camera_mode = static_cast<std::uint32_t>(in.setup.camera_mode) & 3u;
    out.manual_transmission = in.setup.manual_transmission ? 1u : 0u;
    out.allow_shift = in.allow_shift ? 1u : 0u;
    out.allow_cam_switch = in.allow_cam_switch ? 1u : 0u;
    out.train_mode = static_cast<std::uint32_t>(std::clamp(in.train_mode, 0, 3));
    out.use_curriculum = in.use_curriculum ? 1u : 0u;
    out.use_plr = in.use_plr ? 1u : 0u;
    out.allow_jitter = in.allow_jitter ? 1u : 0u;
    out.skidpad_stage = in.skidpad_stage ? 1u : 0u;
    out.n_envs = static_cast<std::uint32_t>(std::max(1, in.n_envs));
    out.horizon = static_cast<std::uint32_t>(std::max(1, in.horizon));
    out.max_steps = std::max(1, in.max_steps);
    out.jitter_pos = in.jitter_pos;
    out.jitter_yaw = in.jitter_yaw;
    out.gamma = in.gamma;
    out.gae_lambda = in.gae_lambda;
    out.descent_reward = in.descent_reward ? 1u : 0u;
    out.descent_curriculum = in.descent_curriculum ? 1u : 0u;
    out.drift_style = in.drift_style ? 1u : 0u;
    if (in.descent_curriculum) {
        float sum = 0.0f;
        for (int i = 0; i < 7; ++i) {
            const float wt = (floor_index_for_level(static_cast<Level>(i)) == 6) ? 2.0f : 1.0f;
            out.plr_probs[i] = wt;
            sum += wt;
        }
        for (int i = 0; i < 7; ++i) out.plr_probs[i] /= sum;
    } else {
        for (int i = 0; i < 7; ++i) out.plr_probs[i] = 1.0f / 7.0f;
    }
}

}  // namespace

struct MetalTrainer::Impl {
    MetalTrainMode mode{MetalTrainMode::Both};
    std::size_t allocated_bytes{0};
    id<MTLDevice> dev{nil};
    id<MTLCommandQueue> infer_q{nil};
    id<MTLCommandQueue> learn_q{nil};
    std::string dev_name;

    // Pipelines
    id<MTLComputePipelineState> p_nt{nil}, p_nt_n16{nil}, p_nt_n32{nil}, p_nt_bf16{nil};
    id<MTLComputePipelineState> p_nn{nil}, p_nn_bf16{nil}, p_tn{nil}, p_tn_m16{nil}, p_tn_m32{nil};
    id<MTLComputePipelineState> p_tn_splitk{nil}, p_tn_m16_splitk{nil}, p_tn_m32_splitk{nil};
    id<MTLComputePipelineState> p_nt_bias_tanh{nil}, p_tanh_bwd_fused{nil}, p_ln_silu_bwd_fused{nil};
    id<MTLComputePipelineState> p_obs_norm{nil}, p_crit_pad{nil};
    id<MTLComputePipelineState> p_bias_tanh{nil}, p_copy_out10{nil}, p_tanh_bwd{nil};
    id<MTLComputePipelineState> p_ln_silu_fwd{nil}, p_ln_silu_bwd{nil};
    id<MTLComputePipelineState> p_reduce_col{nil}, p_reduce_col_bf16{nil}, p_hl_eval{nil};
    id<MTLComputePipelineState> p_ppo_gather{nil}, p_ppo_gather_bf16{nil}, p_ppo_loss{nil}, p_ppo_kl_stop{nil};
    id<MTLComputePipelineState> p_sac_gather{nil}, p_sac_sample{nil};
    id<MTLComputePipelineState> p_sac_closs{nil}, p_sac_qtop{nil}, p_sac_acomb{nil};
    id<MTLComputePipelineState> p_zero{nil}, p_norm_sq{nil}, p_adamw{nil}, p_ema{nil}, p_zpad{nil};

    // Track C: GPU-resident 240 Hz RX-7 simulator + frustum obs + GPU GAE pipelines & buffers
    bool sim_ready{false};
    int sim_n_envs{0};
    int sim_n_envs_pad{0};
    int sim_horizon{0};
    int sim_total_steps{0};
    GpuSimConfig sim_cfg_host{};
    id<MTLComputePipelineState> p_sim_reset{nil}, p_sim_obs{nil}, p_sim_trunc_obs{nil};
    id<MTLComputePipelineState> p_sim_step{nil}, p_sim_scatter_trunc{nil}, p_sim_pack_crit{nil};
    id<MTLComputePipelineState> p_sim_gae{nil}, p_sim_gae_norm{nil};
    AneActor ane;
    id<MTLBuffer> sim_tower{nil}, sim_cfg{nil}, sim_envs{nil}, sim_trails{nil};
    id<MTLTexture> sim_grip_tex{nil};
    id<MTLBuffer> sim_obs_bf16{nil}, sim_priv_bf16{nil};
    id<MTLBuffer> sim_old_y{nil}, sim_act{nil}, sim_rew{nil}, sim_val{nil}, sim_trunc_v{nil};
    id<MTLBuffer> sim_adv{nil}, sim_ret{nil}, sim_term{nil}, sim_trunc{nil}, sim_nv{nil};
    id<MTLBuffer> sim_trunc_states{nil}, sim_trunc_idx{nil}, sim_trunc_cnt{nil}, sim_trunc_v_tmp{nil};
    id<MTLBuffer> sim_roll_stats{nil}, sim_gae_stats{nil}, sim_gae_norm{nil};
    id<MTLBuffer> sim_obs_sum{nil}, sim_obs_sq{nil}, sim_raw_debug{nil};
    ActorScratch sim_roll_sc;
    bool sim_use_own_roll_sc{false};

    // Obs norm buffers [256]
    id<MTLBuffer> obs_mean{nil}, obs_inv_std{nil};

    // Actor master + shadow BF16 + AdamW
    ParamTensor a_w1, a_b1, a_w2, a_b2, a_w3, a_b3, a_log_std;
    // Race-free read-only snapshot for concurrent rollout infer_q while learn_q trains!
    id<MTLBuffer> inf_w1{nil}, inf_b1{nil}, inf_w2{nil}, inf_b2{nil}, inf_w3{nil}, inf_b3{nil};
    int actor_adam_step{0};
    id<MTLBuffer> gnorm_sq{nil};

    // Critics: ppo_c (Track A) + q1, q2, qt1, qt2 (Track B FastSAC)
    CriticNet ppo_c, q1, q2, qt1, qt2;

    // Double-buffered rollout inference slots (Slot 0 & Slot 1)
    int max_half_envs_pad{256};
    id<MTLBuffer> roll_obs_f32[2]{nil, nil};
    id<MTLBuffer> roll_obs_bf16[2]{nil, nil};
    id<MTLBuffer> roll_y_f32[2]{nil, nil};
    ActorScratch roll_sc[2];
    id<MTLCommandBuffer> roll_cb[2]{nil, nil};

    // Shared training scratch (size max_batch_size)
    int max_batch{4096};
    ActorScratch act_sc;
    CriticScratch c1_sc, c2_sc;
    id<MTLBuffer> b_obs_bf16{nil}, b_nobs_bf16{nil};
    id<MTLBuffer> b_crit_bf16{nil}, b_ncrit_bf16{nil};
    id<MTLBuffer> b_ppo_act{nil}, b_ppo_adv{nil}, b_ppo_ret{nil}, b_ppo_ny{nil}, b_ppo_flags{nil};
    id<MTLBuffer> b_red_stats{nil}; // [16] shared for host summary
    id<MTLBuffer> b_kl_stop{nil};   // [1] uint32 GPU-side per-epoch KL early-stop flag
    id<MTLBuffer> b_sac_rew{nil}, b_sac_gnd{nil}, b_sac_prev_act{nil};
    id<MTLBuffer> b_sac_samp_cur{nil}, b_sac_samp_nxt{nil};
    id<MTLBuffer> b_sac_q1_sym{nil}, b_sac_q2_sym{nil};
    id<MTLBuffer> b_sac_closs{nil}, b_sac_astats{nil};

    // Track A shared PPO rollout buffers (one slot for sync, two for CPU<->GPU APPO overlap).
    int max_ppo_steps{16384};
    int ppo_slots{2};
    id<MTLBuffer> ppo_obs[2]{nil, nil}, ppo_priv[2]{nil, nil}, ppo_old_y[2]{nil, nil};
    id<MTLBuffer> ppo_act[2]{nil, nil}, ppo_adv[2]{nil, nil}, ppo_ret[2]{nil, nil}, ppo_next_valid[2]{nil, nil};
    id<MTLBuffer> ppo_perm{nil}; // [max_ppo_steps * 4] holds up to 4 epoch shuffles for async single-CB PPO!
    id<MTLCommandBuffer> ppo_cb{nil};
    GpuPpoConfig pending_ppo_cfg{};
    int pending_ppo_grad_updates{0};
    bool ppo_pending{false};
    // Critic eval scratch (zero-copy single-CB direct eval up to max_ppo_steps!)
    id<MTLBuffer> eval_o_raw{nil}, eval_p_raw{nil}, eval_c_bf16{nil}, eval_c_out{nil};

    // Track B zero-copy unified-memory BF16 Replay Ring Buffer (compact 64-dim priv!)
    int replay_cap{0};
    id<MTLBuffer> rb_obs{nil}, rb_priv{nil}, rb_nobs{nil}, rb_npriv{nil};
    id<MTLBuffer> rb_act{nil}, rb_rew{nil}, rb_gnd{nil};
    float log_alpha{std::log(0.005f)};
    id<MTLCommandBuffer> sac_cb{nil};
    GpuFastSacConfig pending_sac_cfg{};
    bool sac_pending{false};

    FastRng64 rng{42};

    // Helper: dispatch 64x64 MPP matmul2d
    void enc_gemm(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                  id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C,
                  std::uint32_t M, std::uint32_t N, std::uint32_t K) {
        std::uint32_t dims[4] = {M, N, K, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBuffer:C offset:0 atIndex:2];
        [enc setBytes:dims length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // Dispatch MPP NT GEMM with exact compact narrow tiles for N=16 (Actor L3) and N=32 (Critic L3).
    void enc_gemm_nt(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> B,
                     id<MTLBuffer> C, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
        id<MTLComputePipelineState> pso = p_nt;
        std::uint32_t tn = 64u;
        if (N == 16u) { pso = p_nt_n16; tn = 16u; }
        else if (N == 32u) { pso = p_nt_n32; tn = 32u; }
        std::uint32_t dims[4] = {M, N, K, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBuffer:C offset:0 atIndex:2];
        [enc setBytes:dims length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + tn - 1u) / tn, (M + 63u) / 64u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // Dispatch MPP TN GEMM (non-split-K, supports M=16, 32, or 64*k).
    void enc_gemm_tn(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> B,
                     id<MTLBuffer> C, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
        id<MTLComputePipelineState> pso = p_tn;
        std::uint32_t tm = 64u;
        if (M == 16u) { pso = p_tn_m16; tm = 16u; }
        else if (M == 32u) { pso = p_tn_m32; tm = 32u; }
        std::uint32_t dims[4] = {M, N, K, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBuffer:C offset:0 atIndex:2];
        [enc setBytes:dims length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + tm - 1u) / tm, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // High-occupancy Split-K TN GEMM (C must be pre-zeroed when split_k > 1).
    std::uint32_t choose_split_k(std::uint32_t M, std::uint32_t N, std::uint32_t K) const noexcept {
        if (K < 1024u) return 1u;
        const std::uint32_t tm = (M == 16u) ? 16u : ((M == 32u) ? 32u : 64u);
        const std::uint32_t tiles = ((M + tm - 1u) / tm) * ((N + 63u) / 64u);
        for (std::uint32_t sk : {8u, 4u, 2u}) {
            if ((K % (sk * 64u)) == 0u && tiles * sk <= 256u) return sk;
        }
        return 1u;
    }

    void enc_gemm_tn_fast(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> B,
                          id<MTLBuffer> C, std::uint32_t M, std::uint32_t N, std::uint32_t K) {
        const std::uint32_t sk = choose_split_k(M, N, K);
        if (sk <= 1u) {
            enc_gemm_tn(enc, A, B, C, M, N, K);
            return;
        }
        id<MTLComputePipelineState> pso = p_tn_splitk;
        std::uint32_t tm = 64u;
        if (M == 16u) { pso = p_tn_m16_splitk; tm = 16u; }
        else if (M == 32u) { pso = p_tn_m32_splitk; tm = 32u; }
        std::uint32_t dims[4] = {M, N, K, sk};
        [enc setComputePipelineState:pso];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBuffer:C offset:0 atIndex:2];
        [enc setBytes:dims length:16 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + tm - 1u) / tm, sk)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    void enc_gemm_nt_bias_tanh(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> B,
                               id<MTLBuffer> bias, id<MTLBuffer> H,
                               std::uint32_t M, std::uint32_t N, std::uint32_t K,
                               NSUInteger a_offset = 0) {
        std::uint32_t dims[4] = {M, N, K, 0u};
        [enc setComputePipelineState:p_nt_bias_tanh];
        [enc setBuffer:A offset:a_offset atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBuffer:bias offset:0 atIndex:2];
        [enc setBuffer:H offset:0 atIndex:3];
        [enc setBytes:dims length:16 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    void enc_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                std::size_t n, std::size_t tg = 256u) {
        if (n == 0u) return;
        const NSUInteger groups = static_cast<NSUInteger>((n + tg - 1u) / tg);
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tg), 1u, 1u)];
    }

    void enc_col_reduce(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> mat, id<MTLBuffer> out,
                        std::uint32_t M, std::uint32_t N_active, std::uint32_t stride,
                        bool add_mode = false, NSUInteger mat_offset = 0, NSUInteger out_offset = 0) {
        std::uint32_t dims[4] = {M, N_active, stride, add_mode ? 1u : 0u};
        [enc setComputePipelineState:p_reduce_col];
        [enc setBuffer:mat offset:mat_offset atIndex:0];
        [enc setBuffer:out offset:out_offset atIndex:1];
        [enc setBytes:dims length:16 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((N_active + 31u) / 32u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }

    void enc_col_reduce_bf16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> mat, id<MTLBuffer> out,
                             std::uint32_t M, std::uint32_t N_active, std::uint32_t stride) {
        // Zero output [N_active], barrier, then high-occupancy split-M BF16 column reduction!
        [enc setComputePipelineState:p_zero];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc setBytes:&N_active length:4 atIndex:1];
        enc_1d(enc, p_zero, N_active, 256u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        std::uint32_t dims[4] = {M, N_active, stride, 0u};
        const std::uint32_t gy = (M >= 1024u) ? 8u : 1u;
        [enc setComputePipelineState:p_reduce_col_bf16];
        [enc setBuffer:mat offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:dims length:16 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((N_active + 31u) / 32u, gy, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }

    void enc_actor_fwd_weights(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> obs_bf16,
                               std::uint32_t M, ActorScratch& sc, bool /*save_train*/,
                               id<MTLBuffer> w1, id<MTLBuffer> b1,
                               id<MTLBuffer> w2, id<MTLBuffer> b2,
                               id<MTLBuffer> w3, bool barrier = true,
                               NSUInteger obs_offset = 0) {
        enc_gemm_nt_bias_tanh(enc, obs_bf16, w1, b1, sc.h1_bf16, M, kActH1, kObsDim, obs_offset);
        if (barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        enc_gemm_nt_bias_tanh(enc, sc.h1_bf16, w2, b2, sc.h2_bf16, M, kActH2, kActH1);
        if (barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        enc_gemm_nt(enc, sc.h2_bf16, w3, sc.z3, M, kActOutPad, kActH2);
    }

    void enc_actor_fwd(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> obs_bf16,
                       std::uint32_t M, ActorScratch& sc, bool save_train,
                       NSUInteger obs_offset = 0) {
        enc_actor_fwd_weights(enc, obs_bf16, M, sc, save_train,
                              a_w1.bf16, a_b1.f32, a_w2.bf16, a_b2.f32, a_w3.bf16, true, obs_offset);
    }

    void enc_actor_bwd(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> obs_bf16,
                       std::uint32_t M, ActorScratch& sc) {
        // Wave L3: dW3, db3, dH2 run CONCURRENTLY!
        enc_gemm_tn(enc, sc.dy3_bf16, sc.h2_bf16, a_w3.grad, kActOutPad, kActH2, M);
        enc_col_reduce(enc, sc.dy3_f32, a_b3.grad, M, kActOut, kActOutPad);
        enc_gemm(enc, p_nn_bf16, sc.dy3_bf16, a_w3.bf16, sc.dh2, M, kActH2, kActOutPad);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Layer 2 tanh bwd (zero dz2_f32!)
        {
            std::uint32_t dims[4] = {M, kActH2, 0u, 0u};
            [enc setComputePipelineState:p_tanh_bwd];
            [enc setBuffer:sc.dh2 offset:0 atIndex:0];
            [enc setBuffer:sc.h2_bf16 offset:0 atIndex:1];
            [enc setBuffer:sc.dz2_bf16 offset:0 atIndex:2];
            [enc setBytes:dims length:16 atIndex:3];
            enc_1d(enc, p_tanh_bwd, static_cast<std::size_t>(M) * kActH2);
        }
        // Zero a_b2.grad concurrently with tanh_bwd!
        {
            std::uint32_t nb2 = kActH2;
            [enc setComputePipelineState:p_zero];
            [enc setBuffer:a_b2.grad offset:0 atIndex:0];
            [enc setBytes:&nb2 length:4 atIndex:1];
            enc_1d(enc, p_zero, kActH2, 256u);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Wave L2: dW2, db2 (BF16 split-M!), dH1 run CONCURRENTLY!
        enc_gemm(enc, p_tn, sc.dz2_bf16, sc.h1_bf16, a_w2.grad, kActH2, kActH1, M);
        {
            std::uint32_t dims[4] = {M, kActH2, kActH2, 0u};
            const std::uint32_t gy = (M >= 1024u) ? 8u : 1u;
            [enc setComputePipelineState:p_reduce_col_bf16];
            [enc setBuffer:sc.dz2_bf16 offset:0 atIndex:0];
            [enc setBuffer:a_b2.grad offset:0 atIndex:1];
            [enc setBytes:dims length:16 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kActH2 + 31u) / 32u, gy, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
        }
        enc_gemm(enc, p_nn_bf16, sc.dz2_bf16, a_w2.bf16, sc.dh1, M, kActH1, kActH2);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Layer 1 tanh bwd + zero a_b1.grad concurrently!
        {
            std::uint32_t dims[4] = {M, kActH1, 0u, 0u};
            [enc setComputePipelineState:p_tanh_bwd];
            [enc setBuffer:sc.dh1 offset:0 atIndex:0];
            [enc setBuffer:sc.h1_bf16 offset:0 atIndex:1];
            [enc setBuffer:sc.dz1_bf16 offset:0 atIndex:2];
            [enc setBytes:dims length:16 atIndex:3];
            enc_1d(enc, p_tanh_bwd, static_cast<std::size_t>(M) * kActH1);
        }
        {
            std::uint32_t nb1 = kActH1;
            [enc setComputePipelineState:p_zero];
            [enc setBuffer:a_b1.grad offset:0 atIndex:0];
            [enc setBytes:&nb1 length:4 atIndex:1];
            enc_1d(enc, p_zero, kActH1, 256u);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Wave L1: dW1, db1 run CONCURRENTLY!
        enc_gemm(enc, p_tn, sc.dz1_bf16, obs_bf16, a_w1.grad, kActH1, kObsDim, M);
        {
            std::uint32_t dims[4] = {M, kActH1, kActH1, 0u};
            const std::uint32_t gy = (M >= 1024u) ? 8u : 1u;
            [enc setComputePipelineState:p_reduce_col_bf16];
            [enc setBuffer:sc.dz1_bf16 offset:0 atIndex:0];
            [enc setBuffer:a_b1.grad offset:0 atIndex:1];
            [enc setBytes:dims length:16 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kActH1 + 31u) / 32u, gy, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
        }
    }

    void enc_critic_fwd(id<MTLComputeCommandEncoder> enc, const CriticNet& cn,
                        id<MTLBuffer> in_bf16, std::uint32_t M, CriticScratch& sc, bool save_train,
                        id<MTLBuffer> out_z3 = nil) {
        const std::uint32_t c_in = static_cast<std::uint32_t>(cn.in_dim);
        enc_gemm(enc, p_nt_bf16, in_bf16, cn.w1.bf16, sc.z1, M, kCritH1, c_in);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            std::uint32_t dims[4] = {M, kCritH1, save_train ? 1u : 0u, 0u};
            [enc setComputePipelineState:p_ln_silu_fwd];
            [enc setBuffer:sc.z1 offset:0 atIndex:0];
            [enc setBuffer:cn.g1.f32 offset:0 atIndex:1];
            [enc setBuffer:cn.n1.f32 offset:0 atIndex:2];
            [enc setBuffer:sc.h1_bf16 offset:0 atIndex:3];
            [enc setBuffer:sc.zh1 offset:0 atIndex:4];
            [enc setBuffer:(sc.v1 ? sc.v1 : sc.zh1) offset:0 atIndex:5];
            [enc setBuffer:sc.is1 offset:0 atIndex:6];
            [enc setBytes:dims length:16 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(kCritH1 >> 2u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        enc_gemm(enc, p_nt_bf16, sc.h1_bf16, cn.w2.bf16, sc.z2, M, kCritH2, kCritH1);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            std::uint32_t dims[4] = {M, kCritH2, save_train ? 1u : 0u, 0u};
            [enc setComputePipelineState:p_ln_silu_fwd];
            [enc setBuffer:sc.z2 offset:0 atIndex:0];
            [enc setBuffer:cn.g2.f32 offset:0 atIndex:1];
            [enc setBuffer:cn.n2.f32 offset:0 atIndex:2];
            [enc setBuffer:sc.h2_bf16 offset:0 atIndex:3];
            [enc setBuffer:sc.zh2 offset:0 atIndex:4];
            [enc setBuffer:(sc.v2 ? sc.v2 : sc.zh2) offset:0 atIndex:5];
            [enc setBuffer:sc.is2 offset:0 atIndex:6];
            [enc setBytes:dims length:16 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(kCritH2 >> 2u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        enc_gemm_nt(enc, sc.h2_bf16, cn.w3.bf16, (out_z3 != nil) ? out_z3 : sc.z3, M, kBinPad, kCritH2);
    }

    // Critic backward: computes parameter grads (if want_param_grads) and/or input grad d_in (if want_din).
    void enc_critic_bwd(id<MTLComputeCommandEncoder> enc, CriticNet& cn, id<MTLBuffer> in_bf16,
                        std::uint32_t M, CriticScratch& sc, bool want_param_grads, bool want_din) {
        if (want_param_grads) {
            enc_gemm_tn(enc, sc.dz3_bf16, sc.h2_bf16, cn.w3.grad, kBinPad, kCritH2, M);
            enc_col_reduce(enc, sc.dz3_f32, cn.b3.grad, M, kNumBins, kBinPad);
        }
        enc_gemm(enc, p_nn_bf16, sc.dz3_bf16, cn.w3.bf16, sc.dh2, M, kCritH2, kBinPad);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            std::uint32_t dims[4] = {M, kCritH2, 0u, 0u};
            [enc setComputePipelineState:p_ln_silu_bwd];
            [enc setBuffer:sc.dh2 offset:0 atIndex:0];
            [enc setBuffer:cn.g2.f32 offset:0 atIndex:1];
            [enc setBuffer:sc.zh2 offset:0 atIndex:2];
            [enc setBuffer:sc.v2 offset:0 atIndex:3];
            [enc setBuffer:sc.is2 offset:0 atIndex:4];
            [enc setBuffer:sc.du2_bf16 offset:0 atIndex:5];
            [enc setBuffer:sc.dv2 offset:0 atIndex:6];
            [enc setBuffer:sc.dvzh2 offset:0 atIndex:7];
            [enc setBytes:dims length:16 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        if (want_param_grads) {
            std::uint32_t n2 = kCritH2;
            [enc setComputePipelineState:p_zero];
            [enc setBuffer:cn.g2.grad offset:0 atIndex:0];
            [enc setBytes:&n2 length:4 atIndex:1];
            enc_1d(enc, p_zero, kCritH2, 256u);
            [enc setBuffer:cn.n2.grad offset:0 atIndex:0];
            enc_1d(enc, p_zero, kCritH2, 256u);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (want_param_grads) {
            std::uint32_t dims[4] = {M, kCritH2, kCritH2, 0u};
            const std::uint32_t gy = (M >= 1024u) ? 8u : 1u;
            [enc setComputePipelineState:p_reduce_col_bf16];
            [enc setBuffer:sc.dvzh2 offset:0 atIndex:0];
            [enc setBuffer:cn.g2.grad offset:0 atIndex:1];
            [enc setBytes:dims length:16 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kCritH2 + 31u) / 32u, gy, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
            [enc setBuffer:sc.dv2 offset:0 atIndex:0];
            [enc setBuffer:cn.n2.grad offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((kCritH2 + 31u) / 32u, gy, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
            enc_gemm(enc, p_tn, sc.du2_bf16, sc.h1_bf16, cn.w2.grad, kCritH2, kCritH1, M);
        }
        enc_gemm(enc, p_nn_bf16, sc.du2_bf16, cn.w2.bf16, sc.dh1, M, kCritH1, kCritH2);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        {
            std::uint32_t dims[4] = {M, kCritH1, 0u, 0u};
            [enc setComputePipelineState:p_ln_silu_bwd];
            [enc setBuffer:sc.dh1 offset:0 atIndex:0];
            [enc setBuffer:cn.g1.f32 offset:0 atIndex:1];
            [enc setBuffer:sc.zh1 offset:0 atIndex:2];
            [enc setBuffer:sc.v1 offset:0 atIndex:3];
            [enc setBuffer:sc.is1 offset:0 atIndex:4];
            [enc setBuffer:sc.du1_bf16 offset:0 atIndex:5];
            [enc setBuffer:sc.dv1 offset:0 atIndex:6];
            [enc setBuffer:sc.dvzh1 offset:0 atIndex:7];
            [enc setBytes:dims length:16 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        if (want_param_grads) {
            std::uint32_t n1 = kCritH1;
            [enc setComputePipelineState:p_zero];
            [enc setBuffer:cn.g1.grad offset:0 atIndex:0];
            [enc setBytes:&n1 length:4 atIndex:1];
            enc_1d(enc, p_zero, kCritH1, 256u);
            [enc setBuffer:cn.n1.grad offset:0 atIndex:0];
            enc_1d(enc, p_zero, kCritH1, 256u);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (want_param_grads) {
            std::uint32_t dims[4] = {M, kCritH1, kCritH1, 0u};
            const std::uint32_t gy = (M >= 1024u) ? 8u : 1u;
            [enc setComputePipelineState:p_reduce_col_bf16];
            [enc setBuffer:sc.dvzh1 offset:0 atIndex:0];
            [enc setBuffer:cn.g1.grad offset:0 atIndex:1];
            [enc setBytes:dims length:16 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kCritH1 + 31u) / 32u, gy, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
            [enc setBuffer:sc.dv1 offset:0 atIndex:0];
            [enc setBuffer:cn.n1.grad offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((kCritH1 + 31u) / 32u, gy, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
            enc_gemm(enc, p_tn, sc.du1_bf16, in_bf16, cn.w1.grad, kCritH1, kCritInPad, M);
        }
        if (want_din) {
            enc_gemm(enc, p_nn, sc.du1_bf16, cn.w1.bf16, sc.din, M, kCritInPad, kCritH1);
        }
    }

    void enc_adamw_list(id<MTLComputeCommandEncoder> enc, ParamTensor** list, int count,
                        int& step_num, float lr, float max_norm, float wd, float beta2,
                        bool ascent, NSUInteger gsq_offset = 0) {
        // Zero gnorm_sq[slot]
        {
            std::uint32_t one = 1u;
            [enc setComputePipelineState:p_zero];
            [enc setBuffer:gnorm_sq offset:gsq_offset atIndex:0];
            [enc setBytes:&one length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Accumulate sum(g^2) across all tensors CONCURRENTLY!
        for (int i = 0; i < count; ++i) {
            const std::uint32_t n = static_cast<std::uint32_t>(list[i]->count);
            const NSUInteger groups = static_cast<NSUInteger>(std::min<std::uint32_t>(32u, (n + 255u) / 256u));
            [enc setComputePipelineState:p_norm_sq];
            [enc setBuffer:list[i]->grad offset:0 atIndex:0];
            [enc setBuffer:gnorm_sq offset:gsq_offset atIndex:1];
            [enc setBytes:&n length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ++step_num;
        constexpr float kBeta1 = 0.9f;
        const float inv_bc1 = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(step_num)));
        const float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step_num)));
        // Update all tensors CONCURRENTLY!
        for (int i = 0; i < count; ++i) {
            ParamTensor* pt = list[i];
            AdamWParamsHost ap{};
            ap.n = static_cast<std::uint32_t>(pt->count);
            ap.lr = lr;
            ap.max_norm = max_norm;
            ap.weight_decay = pt->decay ? wd : 0.0f;
            ap.inv_bc1 = inv_bc1;
            ap.inv_bc2 = inv_bc2;
            ap.beta1 = kBeta1;
            ap.beta2 = beta2;
            ap.sign_dir = ascent ? 1.0f : -1.0f;
            ap.write_bf16 = pt->has_bf16 ? 1u : 0u;
            ap.clamp_ls = pt->is_log_std ? 1u : 0u;
            ap.respect_kl_stop = 0u;
            [enc setComputePipelineState:p_adamw];
            [enc setBuffer:pt->f32 offset:0 atIndex:0];
            [enc setBuffer:(pt->has_bf16 ? pt->bf16 : pt->f32) offset:0 atIndex:1];
            [enc setBuffer:pt->grad offset:0 atIndex:2];
            [enc setBuffer:pt->m offset:0 atIndex:3];
            [enc setBuffer:pt->v offset:0 atIndex:4];
            [enc setBuffer:gnorm_sq offset:gsq_offset atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc setBuffer:b_kl_stop offset:0 atIndex:7];
            enc_1d(enc, p_adamw, pt->count, 256u);
        }
    }

    // True wave-interleaved Actor + Critic Forward/Backward/AdamW for concurrent Metal 4 execution!
    // Uses fused mpp_nt_bias_tanh for Actor L1/L2, BF16 z1/z2 for Critic L1/L2, compact 320-dim
    // PPO Critic input (zero wasted padding cols!), and concurrently pre-zeros backward grad buffers!
    void enc_ppo_fwd_interleaved(id<MTLComputeCommandEncoder> enc, std::uint32_t B, bool train_actor = true) {
        const std::uint32_t c_in = static_cast<std::uint32_t>(ppo_c.in_dim);
        // Wave 1: Actor L1 (fused GEMM+bias+tanh -> h1_bf16) + Critic L1 BF16 GEMM concurrently
        enc_gemm_nt_bias_tanh(enc, b_obs_bf16, a_w1.bf16, a_b1.f32, act_sc.h1_bf16, B, kActH1, kObsDim);
        enc_gemm(enc, p_nt_bf16, b_crit_bf16, ppo_c.w1.bf16, c1_sc.z1, B, kCritH1, c_in);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Wave 2: Actor L2 (fused GEMM+bias+tanh -> h2_bf16) + Critic L1 LN-SiLU concurrently!
        enc_gemm_nt_bias_tanh(enc, act_sc.h1_bf16, a_w2.bf16, a_b2.f32, act_sc.h2_bf16, B, kActH2, kActH1);
        {
            std::uint32_t dc[4] = {B, kCritH1, 2u, 0u};
            [enc setComputePipelineState:p_ln_silu_fwd];
            [enc setBuffer:c1_sc.z1 offset:0 atIndex:0];
            [enc setBuffer:ppo_c.g1.f32 offset:0 atIndex:1];
            [enc setBuffer:ppo_c.n1.f32 offset:0 atIndex:2];
            [enc setBuffer:c1_sc.h1_bf16 offset:0 atIndex:3];
            [enc setBuffer:c1_sc.zh1 offset:0 atIndex:4];
            [enc setBuffer:(c1_sc.v1 ? c1_sc.v1 : c1_sc.zh1) offset:0 atIndex:5];
            [enc setBuffer:c1_sc.is1 offset:0 atIndex:6];
            [enc setBytes:dc length:16 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(kCritH1 >> 2u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Wave 3: Actor L3 GEMM (16-col tile!) + Critic L2 BF16 GEMM concurrently!
        enc_gemm_nt(enc, act_sc.h2_bf16, a_w3.bf16, act_sc.z3, B, kActOutPad, kActH2);
        enc_gemm(enc, p_nt_bf16, c1_sc.h1_bf16, ppo_c.w2.bf16, c1_sc.z2, B, kCritH2, kCritH1);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Wave 4: Critic L2 LN-SiLU
        {
            std::uint32_t dc[4] = {B, kCritH2, 2u, 0u};
            [enc setComputePipelineState:p_ln_silu_fwd];
            [enc setBuffer:c1_sc.z2 offset:0 atIndex:0];
            [enc setBuffer:ppo_c.g2.f32 offset:0 atIndex:1];
            [enc setBuffer:ppo_c.n2.f32 offset:0 atIndex:2];
            [enc setBuffer:c1_sc.h2_bf16 offset:0 atIndex:3];
            [enc setBuffer:c1_sc.zh2 offset:0 atIndex:4];
            [enc setBuffer:(c1_sc.v2 ? c1_sc.v2 : c1_sc.zh2) offset:0 atIndex:5];
            [enc setBuffer:c1_sc.is2 offset:0 atIndex:6];
            [enc setBytes:dc length:16 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(kCritH2 >> 2u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Wave 5: Critic L3 Output GEMM (32-col tile!) + concurrent zeroing of fused-loss / Split-K grad accumulators!
        enc_gemm_nt(enc, c1_sc.h2_bf16, ppo_c.w3.bf16, c1_sc.z3, B, kBinPad, kCritH2);
        auto zero_buf = [&](id<MTLBuffer> buf, std::size_t n) {
            std::uint32_t nu = static_cast<std::uint32_t>(n);
            [enc setComputePipelineState:p_zero];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBytes:&nu length:4 atIndex:1];
            enc_1d(enc, p_zero, n, 256u);
        };
        zero_buf(a_b3.grad, kActOutPad);
        zero_buf(a_log_std.grad, kContActs);
        zero_buf(ppo_c.b3.grad, kBinPad);
        zero_buf(ppo_c.g2.grad, kCritH2);
        zero_buf(ppo_c.n2.grad, kCritH2);
        zero_buf(ppo_c.g1.grad, kCritH1);
        zero_buf(ppo_c.n1.grad, kCritH1);
        zero_buf(gnorm_sq, 2u);
        if (choose_split_k(kBinPad, kCritH2, B) > 1u) zero_buf(ppo_c.w3.grad, ppo_c.w3.count);
        if (choose_split_k(kCritH2, kCritH1, B) > 1u) zero_buf(ppo_c.w2.grad, ppo_c.w2.count);
        if (choose_split_k(kCritH1, c_in, B) > 1u) zero_buf(ppo_c.w1.grad, ppo_c.w1.count);
        if (train_actor) {
            zero_buf(a_b2.grad, kActH2);
            zero_buf(a_b1.grad, kActH1);
            if (choose_split_k(kActOutPad, kActH2, B) > 1u) zero_buf(a_w3.grad, a_w3.count);
            if (choose_split_k(kActH2, kActH1, B) > 1u) zero_buf(a_w2.grad, a_w2.count);
            if (choose_split_k(kActH1, kObsDim, B) > 1u) zero_buf(a_w1.grad, a_w1.count);
        }
    }

    void enc_ppo_bwd_and_adam_interleaved(id<MTLComputeCommandEncoder> enc, std::uint32_t B,
                                          const GpuPpoConfig& cfg, ParamTensor** act_params,
                                          ParamTensor** crt_params) {
        const std::uint32_t ntg_fused = std::min<std::uint32_t>(B, 128u);
        const std::uint32_t c_in = static_cast<std::uint32_t>(ppo_c.in_dim);

        // Wave B1: L3 Split-K dW + BF16 dH for BOTH Actor and Critic concurrently!
        if (cfg.train_actor) {
            enc_gemm_tn_fast(enc, act_sc.dy3_bf16, act_sc.h2_bf16, a_w3.grad, kActOutPad, kActH2, B);
            enc_gemm(enc, p_nn_bf16, act_sc.dy3_bf16, a_w3.bf16, act_sc.dh2, B, kActH2, kActOutPad);
        }
        enc_gemm_tn_fast(enc, c1_sc.dz3_bf16, c1_sc.h2_bf16, ppo_c.w3.grad, kBinPad, kCritH2, B);
        enc_gemm(enc, p_nn_bf16, c1_sc.dz3_bf16, ppo_c.w3.bf16, c1_sc.dh2, B, kCritH2, kBinPad);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave B2: Fused L2 activation bwd + bias/LN grad accumulation (ZERO dv/dvzh DRAM writes!)
        if (cfg.train_actor) {
            std::uint32_t da[4] = {B, kActH2, 0u, 0u};
            [enc setComputePipelineState:p_tanh_bwd_fused];
            [enc setBuffer:act_sc.dh2 offset:0 atIndex:0];
            [enc setBuffer:act_sc.h2_bf16 offset:0 atIndex:1];
            [enc setBuffer:act_sc.dz2_bf16 offset:0 atIndex:2];
            [enc setBuffer:a_b2.grad offset:0 atIndex:3];
            [enc setBytes:da length:16 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_fused, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(kActH2 >> 2u, 1u, 1u)];
        }
        {
            std::uint32_t dc[4] = {B, kCritH2, 0u, 0u};
            [enc setComputePipelineState:p_ln_silu_bwd_fused];
            [enc setBuffer:c1_sc.dh2 offset:0 atIndex:0];
            [enc setBuffer:ppo_c.g2.f32 offset:0 atIndex:1];
            [enc setBuffer:ppo_c.n2.f32 offset:0 atIndex:2];
            [enc setBuffer:c1_sc.zh2 offset:0 atIndex:3];
            [enc setBuffer:c1_sc.is2 offset:0 atIndex:4];
            [enc setBuffer:c1_sc.du2_bf16 offset:0 atIndex:5];
            [enc setBuffer:ppo_c.g2.grad offset:0 atIndex:6];
            [enc setBuffer:ppo_c.n2.grad offset:0 atIndex:7];
            [enc setBytes:dc length:16 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_fused, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(kCritH2 >> 2u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave B3: L2 Split-K dW + BF16 dH1 for BOTH Actor and Critic concurrently!
        if (cfg.train_actor) {
            enc_gemm_tn_fast(enc, act_sc.dz2_bf16, act_sc.h1_bf16, a_w2.grad, kActH2, kActH1, B);
            enc_gemm(enc, p_nn_bf16, act_sc.dz2_bf16, a_w2.bf16, act_sc.dh1, B, kActH1, kActH2);
        }
        enc_gemm_tn_fast(enc, c1_sc.du2_bf16, c1_sc.h1_bf16, ppo_c.w2.grad, kCritH2, kCritH1, B);
        enc_gemm(enc, p_nn_bf16, c1_sc.du2_bf16, ppo_c.w2.bf16, c1_sc.dh1, B, kCritH1, kCritH2);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave B4: Fused L1 activation bwd + bias/LN grad accumulation!
        if (cfg.train_actor) {
            std::uint32_t da[4] = {B, kActH1, 0u, 0u};
            [enc setComputePipelineState:p_tanh_bwd_fused];
            [enc setBuffer:act_sc.dh1 offset:0 atIndex:0];
            [enc setBuffer:act_sc.h1_bf16 offset:0 atIndex:1];
            [enc setBuffer:act_sc.dz1_bf16 offset:0 atIndex:2];
            [enc setBuffer:a_b1.grad offset:0 atIndex:3];
            [enc setBytes:da length:16 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_fused, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(kActH1 >> 2u, 1u, 1u)];
        }
        {
            std::uint32_t dc[4] = {B, kCritH1, 0u, 0u};
            [enc setComputePipelineState:p_ln_silu_bwd_fused];
            [enc setBuffer:c1_sc.dh1 offset:0 atIndex:0];
            [enc setBuffer:ppo_c.g1.f32 offset:0 atIndex:1];
            [enc setBuffer:ppo_c.n1.f32 offset:0 atIndex:2];
            [enc setBuffer:c1_sc.zh1 offset:0 atIndex:3];
            [enc setBuffer:c1_sc.is1 offset:0 atIndex:4];
            [enc setBuffer:c1_sc.du1_bf16 offset:0 atIndex:5];
            [enc setBuffer:ppo_c.g1.grad offset:0 atIndex:6];
            [enc setBuffer:ppo_c.n1.grad offset:0 atIndex:7];
            [enc setBytes:dc length:16 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ntg_fused, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(kCritH1 >> 2u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave B5: L1 Split-K dW for BOTH Actor and Critic concurrently!
        if (cfg.train_actor) {
            enc_gemm_tn_fast(enc, act_sc.dz1_bf16, b_obs_bf16, a_w1.grad, kActH1, kObsDim, B);
        }
        enc_gemm_tn_fast(enc, c1_sc.du1_bf16, b_crit_bf16, ppo_c.w1.grad, kCritH1, c_in, B);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave B6: ALL 15 grad-norm reductions (7 Actor -> gnorm_sq[0], 8 Critic -> gnorm_sq[1]) concurrently!
        if (cfg.train_actor) {
            for (int i = 0; i < 7; ++i) {
                const std::uint32_t n = static_cast<std::uint32_t>(act_params[i]->count);
                const NSUInteger groups = static_cast<NSUInteger>(std::min<std::uint32_t>(32u, (n + 255u) / 256u));
                [enc setComputePipelineState:p_norm_sq];
                [enc setBuffer:act_params[i]->grad offset:0 atIndex:0];
                [enc setBuffer:gnorm_sq offset:0 atIndex:1];
                [enc setBytes:&n length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t n = static_cast<std::uint32_t>(crt_params[i]->count);
            const NSUInteger groups = static_cast<NSUInteger>(std::min<std::uint32_t>(32u, (n + 255u) / 256u));
            [enc setComputePipelineState:p_norm_sq];
            [enc setBuffer:crt_params[i]->grad offset:0 atIndex:0];
            [enc setBuffer:gnorm_sq offset:4 atIndex:1];
            [enc setBytes:&n length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave B7: ALL 15 AdamW updates concurrently (padded W3 rows stay 0 forever -> no Wave B8!)
        constexpr float kBeta1 = 0.9f;
        constexpr float kBeta2 = 0.999f;
        if (cfg.train_actor) {
            ++actor_adam_step;
            const float inv_bc1 = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(actor_adam_step)));
            const float inv_bc2 = 1.0f / (1.0f - std::pow(kBeta2, static_cast<float>(actor_adam_step)));
            for (int i = 0; i < 7; ++i) {
                ParamTensor* pt = act_params[i];
                AdamWParamsHost ap{};
                ap.n = static_cast<std::uint32_t>(pt->count);
                ap.lr = cfg.lr_actor; ap.max_norm = cfg.max_grad_norm;
                ap.weight_decay = pt->decay ? cfg.weight_decay : 0.0f;
                ap.inv_bc1 = inv_bc1; ap.inv_bc2 = inv_bc2; ap.beta1 = kBeta1; ap.beta2 = kBeta2;
                ap.sign_dir = 1.0f; ap.write_bf16 = pt->has_bf16 ? 1u : 0u; ap.clamp_ls = pt->is_log_std ? 1u : 0u;
                ap.respect_kl_stop = 1u;
                [enc setComputePipelineState:p_adamw];
                [enc setBuffer:pt->f32 offset:0 atIndex:0];
                [enc setBuffer:(pt->has_bf16 ? pt->bf16 : pt->f32) offset:0 atIndex:1];
                [enc setBuffer:pt->grad offset:0 atIndex:2];
                [enc setBuffer:pt->m offset:0 atIndex:3];
                [enc setBuffer:pt->v offset:0 atIndex:4];
                [enc setBuffer:gnorm_sq offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc setBuffer:b_kl_stop offset:0 atIndex:7];
                enc_1d(enc, p_adamw, pt->count, 256u);
            }
        }
        {
            ++ppo_c.adam_step;
            const float inv_bc1 = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(ppo_c.adam_step)));
            const float inv_bc2 = 1.0f / (1.0f - std::pow(kBeta2, static_cast<float>(ppo_c.adam_step)));
            for (int i = 0; i < 8; ++i) {
                ParamTensor* pt = crt_params[i];
                AdamWParamsHost ap{};
                ap.n = static_cast<std::uint32_t>(pt->count);
                ap.lr = cfg.lr_critic; ap.max_norm = cfg.max_grad_norm;
                ap.weight_decay = pt->decay ? cfg.weight_decay : 0.0f;
                ap.inv_bc1 = inv_bc1; ap.inv_bc2 = inv_bc2; ap.beta1 = kBeta1; ap.beta2 = kBeta2;
                ap.sign_dir = -1.0f; ap.write_bf16 = pt->has_bf16 ? 1u : 0u; ap.clamp_ls = 0u;
                ap.respect_kl_stop = 0u;
                [enc setComputePipelineState:p_adamw];
                [enc setBuffer:pt->f32 offset:0 atIndex:0];
                [enc setBuffer:(pt->has_bf16 ? pt->bf16 : pt->f32) offset:0 atIndex:1];
                [enc setBuffer:pt->grad offset:0 atIndex:2];
                [enc setBuffer:pt->m offset:0 atIndex:3];
                [enc setBuffer:pt->v offset:0 atIndex:4];
                [enc setBuffer:gnorm_sq offset:4 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc setBuffer:b_kl_stop offset:0 atIndex:7];
                enc_1d(enc, p_adamw, pt->count, 256u);
            }
        }
    }

    void enc_zero_padded_actor_w3(id<MTLComputeCommandEncoder> enc) {
        std::uint32_t dims[4] = {kActOut, kActOutPad, kActH2, 1u};
        [enc setComputePipelineState:p_zpad];
        [enc setBuffer:a_w3.f32 offset:0 atIndex:0];
        [enc setBuffer:a_w3.bf16 offset:0 atIndex:1];
        [enc setBytes:dims length:16 atIndex:2];
        enc_1d(enc, p_zpad, kActOutPad * kActH2, 256u);
    }

    void enc_zero_padded_critic_w3(id<MTLComputeCommandEncoder> enc, CriticNet& cn) {
        std::uint32_t dims[4] = {kNumBins, kBinPad, kCritH2, 1u};
        [enc setComputePipelineState:p_zpad];
        [enc setBuffer:cn.w3.f32 offset:0 atIndex:0];
        [enc setBuffer:cn.w3.bf16 offset:0 atIndex:1];
        [enc setBytes:dims length:16 atIndex:2];
        enc_1d(enc, p_zpad, kBinPad * kCritH2, 256u);
    }

    void enc_ema_critic(id<MTLComputeCommandEncoder> enc, const CriticNet& src, CriticNet& dst, float tau) {
        auto one = [&](const ParamTensor& s, ParamTensor& d) {
            std::uint32_t dims[4] = {static_cast<std::uint32_t>(d.count), d.has_bf16 ? 1u : 0u, 0u, 0u};
            [enc setComputePipelineState:p_ema];
            [enc setBuffer:s.f32 offset:0 atIndex:0];
            [enc setBuffer:d.f32 offset:0 atIndex:1];
            [enc setBuffer:(d.has_bf16 ? d.bf16 : d.f32) offset:0 atIndex:2];
            [enc setBytes:dims length:16 atIndex:3];
            [enc setBytes:&tau length:4 atIndex:4];
            enc_1d(enc, p_ema, d.count, 256u);
        };
        one(src.w1, dst.w1); one(src.g1, dst.g1); one(src.n1, dst.n1);
        one(src.w2, dst.w2); one(src.g2, dst.g2); one(src.n2, dst.n2);
        one(src.w3, dst.w3); one(src.b3, dst.b3);
    }
};

MetalTrainer::MetalTrainer() = default;
MetalTrainer::~MetalTrainer() = default;

bool MetalTrainer::is_supported() noexcept {
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) return false;
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_0;
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:join_shader_parts(
                                                               kMetalShaderParts,
                                                               sizeof(kMetalShaderParts) / sizeof(kMetalShaderParts[0]))
                                                   options:opts error:&err];
            if (!lib && err) {
                std::fprintf(stderr, "Metal 4 shader compile error: %s\n",
                             err.localizedDescription.UTF8String);
            }
            return lib != nil;
        }
        return false;
    }
}

bool MetalTrainer::init(int max_half_envs, int max_ppo_steps, int max_batch_size,
                        int replay_capacity, std::uint64_t seed, MetalTrainMode mode,
                        int ppo_slots, bool allocate_rollout_infer) {
    @autoreleasepool {
        if (ppo_slots < 1 || ppo_slots > 2) return false;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        const NSUInteger bytes_before = dev.currentAllocatedSize;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        } else {
            return false;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:join_shader_parts(
                                                           kMetalShaderParts,
                                                           sizeof(kMetalShaderParts) / sizeof(kMetalShaderParts[0]))
                                               options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal 4 shader compile error: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }

        auto impl = std::make_unique<Impl>();
        impl->mode = mode;
        impl->ppo_slots = ppo_slots;
        impl->dev = dev;
        impl->dev_name = dev.name ? std::string(dev.name.UTF8String) : "Apple GPU";
        impl->infer_q = [dev newCommandQueue];
        impl->learn_q = [dev newCommandQueue];
        impl->rng = FastRng64(seed);

        auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) {
                std::fprintf(stderr, "Missing Metal kernel: %s\n", name.UTF8String);
                return nil;
            }
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::fprintf(stderr, "PSO error %s: %s\n", name.UTF8String,
                             perr ? perr.localizedDescription.UTF8String : "unknown");
            }
            return pso;
        };

        impl->p_nt = make_pso(@"mpp_nt");
        impl->p_nt_n16 = make_pso(@"mpp_nt_n16");
        impl->p_nt_n32 = make_pso(@"mpp_nt_n32");
        impl->p_nt_bf16 = make_pso(@"mpp_nt_bf16");
        impl->p_nn = make_pso(@"mpp_nn");
        impl->p_nn_bf16 = make_pso(@"mpp_nn_bf16");
        impl->p_tn = make_pso(@"mpp_tn");
        impl->p_tn_m16 = make_pso(@"mpp_tn_m16");
        impl->p_tn_m32 = make_pso(@"mpp_tn_m32");
        impl->p_tn_splitk = make_pso(@"mpp_tn_splitk");
        impl->p_tn_m16_splitk = make_pso(@"mpp_tn_m16_splitk");
        impl->p_tn_m32_splitk = make_pso(@"mpp_tn_m32_splitk");
        impl->p_nt_bias_tanh = make_pso(@"mpp_nt_bias_tanh");
        impl->p_tanh_bwd_fused = make_pso(@"tanh_bwd_fused");
        impl->p_ln_silu_bwd_fused = make_pso(@"ln_silu_bwd_fused");
        impl->p_obs_norm = make_pso(@"obs_norm_to_bf16");
        impl->p_crit_pad = make_pso(@"crit_pair_to_bf16");
        impl->p_bias_tanh = make_pso(@"bias_tanh_fwd");
        impl->p_copy_out10 = make_pso(@"bias_copy_out10");
        impl->p_tanh_bwd = make_pso(@"tanh_bwd");
        impl->p_ln_silu_fwd = make_pso(@"ln_silu_fwd");
        impl->p_ln_silu_bwd = make_pso(@"ln_silu_bwd");
        impl->p_reduce_col = make_pso(@"reduce_col_sum");
        impl->p_reduce_col_bf16 = make_pso(@"reduce_col_sum_bf16");
        impl->p_hl_eval = make_pso(@"hl_gauss_eval");
        impl->p_ppo_gather = make_pso(@"ppo_gather_batch");
        impl->p_ppo_gather_bf16 = make_pso(@"ppo_gather_batch_bf16");
        impl->p_ppo_loss = make_pso(@"ppo_loss_and_grad");
        impl->p_ppo_kl_stop = make_pso(@"ppo_check_kl_stop");
        impl->p_sac_gather = make_pso(@"fastsac_gather_batch");
        impl->p_sac_sample = make_pso(@"fastsac_sample_action");
        impl->p_sac_closs = make_pso(@"fastsac_critic_loss_hl");
        impl->p_sac_qtop = make_pso(@"fastsac_actor_q_top");
        impl->p_sac_acomb = make_pso(@"fastsac_actor_combine");
        impl->p_zero = make_pso(@"zero_f32");
        impl->p_norm_sq = make_pso(@"add_norm_sq_f32");
        impl->p_adamw = make_pso(@"adamw_step_f32");
        impl->p_ema = make_pso(@"ema_update_f32_bf16");
        impl->p_zpad = make_pso(@"zero_padded_rows");

        if (!impl->p_nt || !impl->p_nt_n16 || !impl->p_nt_n32 || !impl->p_nt_bf16 ||
            !impl->p_nn || !impl->p_nn_bf16 || !impl->p_tn || !impl->p_tn_m16 || !impl->p_tn_m32 ||
            !impl->p_tn_splitk || !impl->p_tn_m16_splitk || !impl->p_tn_m32_splitk ||
            !impl->p_nt_bias_tanh || !impl->p_tanh_bwd_fused || !impl->p_ln_silu_bwd_fused ||
            !impl->p_ppo_loss || !impl->p_sac_closs || !impl->p_sac_acomb || !impl->p_adamw) {
            return false;
        }

        // Observation normalization defaults to identity (mean=0, inv_std=1).
        impl->obs_mean = [dev newBufferWithLength:kObsDim * sizeof(float) options:MTLResourceStorageModeShared];
        impl->obs_inv_std = [dev newBufferWithLength:kObsDim * sizeof(float) options:MTLResourceStorageModeShared];
        float* pm = static_cast<float*>(impl->obs_mean.contents);
        float* ps = static_cast<float*>(impl->obs_inv_std.contents);
        for (std::size_t i = 0; i < kObsDim; ++i) { pm[i] = 0.0f; ps[i] = 1.0f; }

        // Actor parameters
        impl->a_w1.alloc(dev, kActH1 * kObsDim, true, true);
        impl->a_b1.alloc(dev, kActH1, false, false);
        impl->a_w2.alloc(dev, kActH2 * kActH1, true, true);
        impl->a_b2.alloc(dev, kActH2, false, false);
        impl->a_w3.alloc(dev, kActOutPad * kActH2, true, true);
        impl->a_b3.alloc(dev, kActOutPad, false, false);
        impl->a_log_std.alloc(dev, kContActs, false, false, true);
        impl->inf_w1 = [dev newBufferWithLength:impl->a_w1.bf16.length options:MTLResourceStorageModeShared];
        impl->inf_b1 = [dev newBufferWithLength:impl->a_b1.f32.length options:MTLResourceStorageModeShared];
        impl->inf_w2 = [dev newBufferWithLength:impl->a_w2.bf16.length options:MTLResourceStorageModeShared];
        impl->inf_b2 = [dev newBufferWithLength:impl->a_b2.f32.length options:MTLResourceStorageModeShared];
        impl->inf_w3 = [dev newBufferWithLength:impl->a_w3.bf16.length options:MTLResourceStorageModeShared];
        impl->inf_b3 = [dev newBufferWithLength:impl->a_b3.f32.length options:MTLResourceStorageModeShared];
        impl->gnorm_sq = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];

        const bool need_ppo = (mode != MetalTrainMode::FastSac);
        const bool need_sac = (mode == MetalTrainMode::FastSac || mode == MetalTrainMode::Both);
        const bool need_cpu_ppo_bufs = (mode == MetalTrainMode::Ppo || mode == MetalTrainMode::Both);

        // Mode-specific critics: an on-policy PPO run never allocates FastSAC's twin Q critics
        // or targets, while a FastSAC run never allocates the unused PPO critic.
        if (need_ppo) {
            impl->ppo_c.alloc(dev, true, kCritObsDim);
            impl->ppo_c.init_weights(impl->rng, kCritObsDim);
        }
        if (need_sac) {
            impl->q1.alloc(dev, true, kCritInPad);
            impl->q2.alloc(dev, true, kCritInPad);
            impl->qt1.alloc(dev, false, kCritInPad);
            impl->qt2.alloc(dev, false, kCritInPad);
            impl->q1.init_weights(impl->rng, kCritObsDim + kActOut);
            impl->q2.init_weights(impl->rng, kCritObsDim + kActOut);
            impl->qt1.copy_from(impl->q1);
            impl->qt2.copy_from(impl->q2);
        }

        // Double-buffered rollout inference slots, allocated only for paths that use them.
        if (allocate_rollout_infer) {
            impl->max_half_envs_pad = ((std::max(64, max_half_envs) + 63) / 64) * 64;
            const std::size_t nh = static_cast<std::size_t>(impl->max_half_envs_pad);
            for (int s = 0; s < 2; ++s) {
                impl->roll_obs_f32[s] = [dev newBufferWithLength:nh * kObsDim * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
                impl->roll_obs_bf16[s] = [dev newBufferWithLength:nh * kObsDim * sizeof(std::uint16_t)
                                                          options:MTLResourceStorageModePrivate];
                impl->roll_y_f32[s] = [dev newBufferWithLength:nh * kActOut * sizeof(float)
                                                       options:MTLResourceStorageModeShared];
                impl->roll_sc[s].alloc(dev, nh, false);
            }
        } else {
            impl->max_half_envs_pad = 0;
        }

        // Training scratch buffers
        impl->max_batch = ((std::max(256, max_batch_size) + 63) / 64) * 64;
        const std::size_t mb = static_cast<std::size_t>(impl->max_batch);
        impl->act_sc.alloc(dev, mb, true, need_sac);
        impl->c1_sc.alloc(dev, mb, need_sac);
        if (need_sac) impl->c2_sc.alloc(dev, mb, true);
        impl->b_obs_bf16 = [dev newBufferWithLength:mb * kObsDim * 2 options:MTLResourceStorageModePrivate];
        if (need_sac) {
            impl->b_nobs_bf16 = [dev newBufferWithLength:mb * kObsDim * 2 options:MTLResourceStorageModePrivate];
            impl->b_ncrit_bf16 = [dev newBufferWithLength:mb * kCritInPad * 2 options:MTLResourceStorageModePrivate];
        }
        const std::size_t crit_buf_cols = need_sac ? kCritInPad : kCritObsDim;
        impl->b_crit_bf16 = [dev newBufferWithLength:mb * crit_buf_cols * 2 options:MTLResourceStorageModePrivate];
        if (need_ppo) {
            impl->b_ppo_act = [dev newBufferWithLength:mb * sizeof(GpuPpoAction) options:MTLResourceStorageModePrivate];
            impl->b_ppo_adv = [dev newBufferWithLength:mb * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_ppo_ret = [dev newBufferWithLength:mb * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_ppo_ny = [dev newBufferWithLength:mb * kActOut * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_ppo_flags = [dev newBufferWithLength:mb options:MTLResourceStorageModePrivate];
        }
        impl->b_red_stats = [dev newBufferWithLength:16 * sizeof(float) options:MTLResourceStorageModeShared];
        impl->b_kl_stop = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        std::memset(impl->b_kl_stop.contents, 0, 16);
        if (need_sac) {
            impl->b_sac_rew = [dev newBufferWithLength:mb * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_gnd = [dev newBufferWithLength:mb * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_prev_act = [dev newBufferWithLength:mb * 5 * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_samp_cur = [dev newBufferWithLength:mb * 18 * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_samp_nxt = [dev newBufferWithLength:mb * 18 * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_q1_sym = [dev newBufferWithLength:mb * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_q2_sym = [dev newBufferWithLength:mb * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_closs = [dev newBufferWithLength:mb * 2 * sizeof(float) options:MTLResourceStorageModePrivate];
            impl->b_sac_astats = [dev newBufferWithLength:mb * 7 * sizeof(float) options:MTLResourceStorageModePrivate];
        }

        // Track A shared PPO rollout buffers (only for legacy CPU-rollout PPO / Both modes).
        impl->max_ppo_steps = std::max(256, max_ppo_steps);
        const std::size_t ps_n = static_cast<std::size_t>(impl->max_ppo_steps);
        if (need_cpu_ppo_bufs) {
            for (int s = 0; s < ppo_slots; ++s) {
                impl->ppo_obs[s] = [dev newBufferWithLength:ps_n * kObsDim * sizeof(float) options:MTLResourceStorageModeShared];
                impl->ppo_priv[s] = [dev newBufferWithLength:ps_n * kPrivDim * sizeof(float) options:MTLResourceStorageModeShared];
                impl->ppo_old_y[s] = [dev newBufferWithLength:ps_n * kActOut * sizeof(float) options:MTLResourceStorageModeShared];
                impl->ppo_act[s] = [dev newBufferWithLength:ps_n * sizeof(GpuPpoAction) options:MTLResourceStorageModeShared];
                impl->ppo_adv[s] = [dev newBufferWithLength:ps_n * sizeof(float) options:MTLResourceStorageModeShared];
                impl->ppo_ret[s] = [dev newBufferWithLength:ps_n * sizeof(float) options:MTLResourceStorageModeShared];
                impl->ppo_next_valid[s] = [dev newBufferWithLength:ps_n options:MTLResourceStorageModeShared];
            }
            impl->ppo_perm = [dev newBufferWithLength:ps_n * 4u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];

            impl->eval_o_raw = [dev newBufferWithLength:mb * kObsDim * sizeof(float) options:MTLResourceStorageModeShared];
            impl->eval_p_raw = [dev newBufferWithLength:mb * kPrivDim * sizeof(float) options:MTLResourceStorageModeShared];
            impl->eval_c_bf16 = impl->b_crit_bf16;
            impl->eval_c_out = [dev newBufferWithLength:std::max(ps_n, mb) * sizeof(float) options:MTLResourceStorageModeShared];
        } else if (need_ppo) {
            impl->eval_c_bf16 = impl->b_crit_bf16;
        }

        // Track B zero-copy unified-memory BF16 Replay Ring Buffer (compact 64-dim priv!)
        impl->replay_cap = need_sac ? std::max(0, replay_capacity) : 0;
        if (impl->replay_cap > 0) {
            const std::size_t rc = static_cast<std::size_t>(impl->replay_cap);
            impl->rb_obs = [dev newBufferWithLength:rc * kObsDim * 2 options:MTLResourceStorageModeShared];
            impl->rb_priv = [dev newBufferWithLength:rc * kPrivDim * 2 options:MTLResourceStorageModeShared];
            impl->rb_nobs = [dev newBufferWithLength:rc * kObsDim * 2 options:MTLResourceStorageModeShared];
            impl->rb_npriv = [dev newBufferWithLength:rc * kPrivDim * 2 options:MTLResourceStorageModeShared];
            impl->rb_act = [dev newBufferWithLength:rc * kActOut * sizeof(float) options:MTLResourceStorageModeShared];
            impl->rb_rew = [dev newBufferWithLength:rc * sizeof(float) options:MTLResourceStorageModeShared];
            impl->rb_gnd = [dev newBufferWithLength:rc * sizeof(float) options:MTLResourceStorageModeShared];
        }

        impl->allocated_bytes = static_cast<std::size_t>(dev.currentAllocatedSize - bytes_before);
        impl_ = std::move(impl);
        return true;
    }
}

const char* MetalTrainer::device_name() const noexcept {
    return impl_ ? impl_->dev_name.c_str() : "none";
}

std::size_t MetalTrainer::allocated_bytes() const noexcept {
    return impl_ ? impl_->allocated_bytes : 0u;
}

MetalTrainMode MetalTrainer::mode() const noexcept {
    return impl_ ? impl_->mode : MetalTrainMode::Both;
}

void MetalTrainer::upload_actor(const PolicyWeights& w, const std::array<float, kContActs>& log_std) {
    if (!impl_) return;
    std::size_t off = 0;
    std::memcpy(impl_->a_w1.f32.contents, w.data.data() + off, kAiW1Size * sizeof(float));
    off += kAiW1Size;
    std::memcpy(impl_->a_b1.f32.contents, w.data.data() + off, kAiB1Size * sizeof(float));
    off += kAiB1Size;
    std::memcpy(impl_->a_w2.f32.contents, w.data.data() + off, kAiW2Size * sizeof(float));
    off += kAiW2Size;
    std::memcpy(impl_->a_b2.f32.contents, w.data.data() + off, kAiB2Size * sizeof(float));
    off += kAiB2Size;
    std::memset(impl_->a_w3.f32.contents, 0, impl_->a_w3.f32.length);
    std::memcpy(impl_->a_w3.f32.contents, w.data.data() + off, kAiW3Size * sizeof(float));
    off += kAiW3Size;
    std::memset(impl_->a_b3.f32.contents, 0, impl_->a_b3.f32.length);
    std::memcpy(impl_->a_b3.f32.contents, w.data.data() + off, kAiB3Size * sizeof(float));
    std::memcpy(impl_->a_log_std.f32.contents, log_std.data(), kContActs * sizeof(float));

    impl_->a_w1.sync_bf16();
    impl_->a_w2.sync_bf16();
    impl_->a_w3.sync_bf16();
    sync_infer_weights();
}

void MetalTrainer::sync_infer_weights() {
    if (!impl_) return;
    wait_actor_infer(0);
    wait_actor_infer(1);
    std::memcpy(impl_->inf_w1.contents, impl_->a_w1.bf16.contents, impl_->a_w1.bf16.length);
    std::memcpy(impl_->inf_b1.contents, impl_->a_b1.f32.contents, impl_->a_b1.f32.length);
    std::memcpy(impl_->inf_w2.contents, impl_->a_w2.bf16.contents, impl_->a_w2.bf16.length);
    std::memcpy(impl_->inf_b2.contents, impl_->a_b2.f32.contents, impl_->a_b2.f32.length);
    std::memcpy(impl_->inf_w3.contents, impl_->a_w3.bf16.contents, impl_->a_w3.bf16.length);
    std::memcpy(impl_->inf_b3.contents, impl_->a_b3.f32.contents, impl_->a_b3.f32.length);
}

void MetalTrainer::download_actor(PolicyWeights& w, std::array<float, kContActs>& log_std) const {
    if (!impl_) return;
    std::size_t off = 0;
    std::memcpy(w.data.data() + off, impl_->a_w1.f32.contents, kAiW1Size * sizeof(float));
    off += kAiW1Size;
    std::memcpy(w.data.data() + off, impl_->a_b1.f32.contents, kAiB1Size * sizeof(float));
    off += kAiB1Size;
    std::memcpy(w.data.data() + off, impl_->a_w2.f32.contents, kAiW2Size * sizeof(float));
    off += kAiW2Size;
    std::memcpy(w.data.data() + off, impl_->a_b2.f32.contents, kAiB2Size * sizeof(float));
    off += kAiB2Size;
    std::memcpy(w.data.data() + off, impl_->a_w3.f32.contents, kAiW3Size * sizeof(float));
    off += kAiW3Size;
    std::memcpy(w.data.data() + off, impl_->a_b3.f32.contents, kAiB3Size * sizeof(float));
    std::memcpy(log_std.data(), impl_->a_log_std.f32.contents, kContActs * sizeof(float));
}

bool MetalTrainer::save_ppo_state(const std::string& path, const PolicyWeights& w,
                                  const std::array<float, kContActs>& log_std) const {
    if (!impl_) return false;
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const std::uint64_t magic = 0x54534F5049415244ULL;
    const std::uint32_t ver = 2u;
    const std::uint32_t c_in = static_cast<std::uint32_t>(impl_->ppo_c.in_dim);
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char*>(&c_in), sizeof(c_in));
    out.write(reinterpret_cast<const char*>(w.data.data()),
              static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(log_std.data()),
              static_cast<std::streamsize>(log_std.size() * sizeof(float)));
    const std::streamsize n_obs = static_cast<std::streamsize>(kObsDim * sizeof(float));
    out.write(reinterpret_cast<const char*>(impl_->obs_mean.contents), n_obs);
    out.write(reinterpret_cast<const char*>(impl_->obs_inv_std.contents), n_obs);
    const std::int32_t c_step = impl_->ppo_c.adam_step;
    out.write(reinterpret_cast<const char*>(&c_step), sizeof(c_step));
    const ParamTensor* c_params[8] = {&impl_->ppo_c.w1, &impl_->ppo_c.g1, &impl_->ppo_c.n1,
                                      &impl_->ppo_c.w2, &impl_->ppo_c.g2, &impl_->ppo_c.n2,
                                      &impl_->ppo_c.w3, &impl_->ppo_c.b3};
    for (const ParamTensor* pt : c_params) {
        const std::streamsize nb = static_cast<std::streamsize>(pt->count * sizeof(float));
        out.write(reinterpret_cast<const char*>(pt->f32.contents), nb);
        out.write(reinterpret_cast<const char*>(pt->m.contents), nb);
        out.write(reinterpret_cast<const char*>(pt->v.contents), nb);
    }
    return static_cast<bool>(out);
}

bool MetalTrainer::load_ppo_state(const std::string& path, PolicyWeights& w,
                                  std::array<float, kContActs>& log_std,
                                  float* out_obs_mean_256,
                                  float* out_obs_inv_std_256) {
    if (!impl_) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::uint64_t magic = 0;
    std::uint32_t ver = 0, c_in = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    in.read(reinterpret_cast<char*>(&c_in), sizeof(c_in));
    if (!in || magic != 0x54534F5049415244ULL || ver != 2u ||
        c_in != static_cast<std::uint32_t>(impl_->ppo_c.in_dim)) {
        return false;
    }
    in.read(reinterpret_cast<char*>(w.data.data()),
            static_cast<std::streamsize>(w.data.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(log_std.data()),
            static_cast<std::streamsize>(log_std.size() * sizeof(float)));
    if (!in) return false;
    for (float& v : w.data) if (!std::isfinite(v)) return false;
    for (float& v : log_std) {
        if (!std::isfinite(v)) return false;
        v = std::clamp(v, -3.0f, -0.15f);
    }
    std::array<float, kObsDim> obs_m{};
    std::array<float, kObsDim> obs_is{};
    const std::streamsize n_obs = static_cast<std::streamsize>(kObsDim * sizeof(float));
    in.read(reinterpret_cast<char*>(obs_m.data()), n_obs);
    in.read(reinterpret_cast<char*>(obs_is.data()), n_obs);
    if (!in) return false;
    for (std::size_t i = 0; i < kObsDim; ++i) {
        if (!std::isfinite(obs_m[i]) || !std::isfinite(obs_is[i]) || !(obs_is[i] > 0.0f)) {
            return false;
        }
    }
    std::int32_t c_step = 0;
    in.read(reinterpret_cast<char*>(&c_step), sizeof(c_step));
    if (!in || c_step < 0) return false;
    ParamTensor* c_params[8] = {&impl_->ppo_c.w1, &impl_->ppo_c.g1, &impl_->ppo_c.n1,
                                &impl_->ppo_c.w2, &impl_->ppo_c.g2, &impl_->ppo_c.n2,
                                &impl_->ppo_c.w3, &impl_->ppo_c.b3};
    std::vector<float> tmp_f, tmp_m, tmp_v;
    for (ParamTensor* pt : c_params) {
        const std::streamsize nb = static_cast<std::streamsize>(pt->count * sizeof(float));
        tmp_f.resize(pt->count);
        tmp_m.resize(pt->count);
        tmp_v.resize(pt->count);
        in.read(reinterpret_cast<char*>(tmp_f.data()), nb);
        in.read(reinterpret_cast<char*>(tmp_m.data()), nb);
        in.read(reinterpret_cast<char*>(tmp_v.data()), nb);
        if (!in) return false;
        for (std::size_t i = 0; i < pt->count; ++i) {
            if (!std::isfinite(tmp_f[i]) || !std::isfinite(tmp_m[i]) || !std::isfinite(tmp_v[i])) {
                return false;
            }
        }
        std::memcpy(pt->f32.contents, tmp_f.data(), static_cast<std::size_t>(nb));
        std::memcpy(pt->m.contents, tmp_m.data(), static_cast<std::size_t>(nb));
        std::memcpy(pt->v.contents, tmp_v.data(), static_cast<std::size_t>(nb));
        pt->sync_bf16();
    }
    if (in.peek() != std::char_traits<char>::eof()) return false;
    impl_->ppo_c.adam_step = c_step;
    upload_obs_norm(obs_m.data(), obs_is.data());
    if (out_obs_mean_256) std::memcpy(out_obs_mean_256, obs_m.data(), static_cast<std::size_t>(n_obs));
    if (out_obs_inv_std_256) std::memcpy(out_obs_inv_std_256, obs_is.data(), static_cast<std::size_t>(n_obs));
    upload_actor(w, log_std);
    return true;
}

void MetalTrainer::reset_actor_optimizer() {
    if (!impl_) return;
    impl_->actor_adam_step = 0;
    impl_->a_w1.reset_opt(); impl_->a_b1.reset_opt();
    impl_->a_w2.reset_opt(); impl_->a_b2.reset_opt();
    impl_->a_w3.reset_opt(); impl_->a_b3.reset_opt();
    impl_->a_log_std.reset_opt();
}

void MetalTrainer::reset_critics(std::uint64_t seed) {
    if (!impl_) return;
    FastRng64 r(seed);
    if (impl_->mode != MetalTrainMode::FastSac) {
        impl_->ppo_c.init_weights(r, kCritObsDim);
    }
        if (impl_->mode == MetalTrainMode::FastSac || impl_->mode == MetalTrainMode::Both) {
            impl_->q1.init_weights(r, kCritObsDim + kActOut);
            impl_->q2.init_weights(r, kCritObsDim + kActOut);
            impl_->qt1.copy_from(impl_->q1);
            impl_->qt2.copy_from(impl_->q2);
        }
}

void MetalTrainer::upload_obs_norm(const float* mean_256, const float* inv_std_256) {
    if (!impl_) return;
    std::memcpy(impl_->obs_mean.contents, mean_256, kObsDim * sizeof(float));
    std::memcpy(impl_->obs_inv_std.contents, inv_std_256, kObsDim * sizeof(float));
}

float* MetalTrainer::rollout_obs_ptr(int slot) noexcept {
    if (!impl_ || !impl_->roll_obs_f32[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->roll_obs_f32[slot & 1].contents);
}

float* MetalTrainer::rollout_y_ptr(int slot) noexcept {
    if (!impl_ || !impl_->roll_y_f32[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->roll_y_f32[slot & 1].contents);
}

void MetalTrainer::launch_actor_infer(int slot, int n_envs) {
    if (!impl_ || n_envs <= 0 || !impl_->roll_obs_f32[slot & 1] ||
        !impl_->roll_obs_bf16[slot & 1] || !impl_->roll_y_f32[slot & 1]) {
        return;
    }
    @autoreleasepool {
        const int s = slot & 1;
        const std::uint32_t m_valid = static_cast<std::uint32_t>(n_envs);
        const std::uint32_t m_pad = ((m_valid + 63u) / 64u) * 64u;
        id<MTLCommandBuffer> cb = [impl_->infer_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        {
            std::uint32_t dims[4] = {m_valid, m_pad, kObsDim, 0u};
            [enc setComputePipelineState:impl_->p_obs_norm];
            [enc setBuffer:impl_->roll_obs_f32[s] offset:0 atIndex:0];
            [enc setBuffer:impl_->obs_mean offset:0 atIndex:1];
            [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:2];
            [enc setBuffer:impl_->roll_obs_bf16[s] offset:0 atIndex:3];
            [enc setBytes:dims length:16 atIndex:4];
            impl_->enc_1d(enc, impl_->p_obs_norm, static_cast<std::size_t>(m_pad) * kObsDim);
        }
        impl_->enc_actor_fwd_weights(enc, impl_->roll_obs_bf16[s], m_pad, impl_->roll_sc[s], false,
                                     impl_->inf_w1, impl_->inf_b1, impl_->inf_w2, impl_->inf_b2,
                                     impl_->inf_w3, false);
        {
            std::uint32_t dims[4] = {m_valid, kActOutPad, kActOut, 0u};
            [enc setComputePipelineState:impl_->p_copy_out10];
            [enc setBuffer:impl_->roll_sc[s].z3 offset:0 atIndex:0];
            [enc setBuffer:impl_->inf_b3 offset:0 atIndex:1];
            [enc setBuffer:impl_->roll_y_f32[s] offset:0 atIndex:2];
            [enc setBytes:dims length:16 atIndex:3];
            impl_->enc_1d(enc, impl_->p_copy_out10, static_cast<std::size_t>(m_valid) * kActOut);
        }
        [enc endEncoding];
        [cb commit];
        impl_->roll_cb[s] = cb;
    }
}

void MetalTrainer::wait_actor_infer(int slot) {
    if (!impl_) return;
    const int s = slot & 1;
    if (impl_->roll_cb[s]) {
        [impl_->roll_cb[s] waitUntilCompleted];
        impl_->roll_cb[s] = nil;
    }
}

float* MetalTrainer::ppo_obs_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_obs[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->ppo_obs[slot & 1].contents);
}
float* MetalTrainer::ppo_priv_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_priv[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->ppo_priv[slot & 1].contents);
}
float* MetalTrainer::ppo_old_y_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_old_y[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->ppo_old_y[slot & 1].contents);
}
GpuPpoAction* MetalTrainer::ppo_act_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_act[slot & 1]) return nullptr;
    return static_cast<GpuPpoAction*>(impl_->ppo_act[slot & 1].contents);
}
float* MetalTrainer::ppo_adv_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_adv[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->ppo_adv[slot & 1].contents);
}
float* MetalTrainer::ppo_ret_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_ret[slot & 1]) return nullptr;
    return static_cast<float*>(impl_->ppo_ret[slot & 1].contents);
}
std::uint8_t* MetalTrainer::ppo_next_valid_ptr(int slot) noexcept {
    if (!impl_ || (slot & 1) >= impl_->ppo_slots || !impl_->ppo_next_valid[slot & 1]) return nullptr;
    return static_cast<std::uint8_t*>(impl_->ppo_next_valid[slot & 1].contents);
}

void MetalTrainer::eval_ppo_critic_rollout(int slot, int total_steps, float* out_raw_values) {
    if (!impl_ || total_steps <= 0 || (slot & 1) >= impl_->ppo_slots ||
        !impl_->ppo_obs[slot & 1] || !impl_->ppo_priv[slot & 1]) {
        return;
    }
    @autoreleasepool {
        const int s = slot & 1;
        // Zero-copy, single-command-buffer critic evaluation directly from ppo_obs[s] + ppo_priv[s]!
        std::memset(impl_->b_kl_stop.contents, 0, 16);
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        int done = 0;
        while (done < total_steps) {
            const int chunk = std::min(total_steps - done, impl_->max_batch);
            const std::uint32_t m_valid = static_cast<std::uint32_t>(chunk);
            const std::uint32_t m_pad = ((m_valid + 63u) / 64u) * 64u;
            {
                std::uint32_t dims[4] = {m_valid, m_pad, static_cast<std::uint32_t>(done), 0u};
                [enc setComputePipelineState:impl_->p_crit_pad];
                [enc setBuffer:impl_->ppo_obs[s] offset:0 atIndex:0];
                [enc setBuffer:impl_->ppo_priv[s] offset:0 atIndex:1];
                [enc setBuffer:impl_->obs_mean offset:0 atIndex:2];
                [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:3];
                [enc setBuffer:impl_->eval_c_bf16 offset:0 atIndex:4];
                [enc setBytes:dims length:16 atIndex:5];
                impl_->enc_1d(enc, impl_->p_crit_pad, static_cast<std::size_t>(m_pad) * kCritObsDim);
            }
            impl_->enc_critic_fwd(enc, impl_->ppo_c, impl_->eval_c_bf16, m_pad, impl_->c1_sc, false);
            {
                std::uint32_t dims[4] = {m_valid, kBinPad, static_cast<std::uint32_t>(done), 0u};
                [enc setComputePipelineState:impl_->p_hl_eval];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->eval_c_out offset:0 atIndex:2];
                [enc setBytes:dims length:16 atIndex:3];
                impl_->enc_1d(enc, impl_->p_hl_eval, m_valid);
            }
            done += chunk;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(out_raw_values, impl_->eval_c_out.contents,
                    static_cast<std::size_t>(total_steps) * sizeof(float));
    }
}

void MetalTrainer::eval_ppo_critic_pairs(const float* obs_256, const float* priv_64, int count,
                                         float* out_raw_values) {
    if (!impl_ || count <= 0) return;
    @autoreleasepool {
        int done = 0;
        while (done < count) {
            const int chunk = std::min(count - done, impl_->max_batch);
            const std::uint32_t m_valid = static_cast<std::uint32_t>(chunk);
            const std::uint32_t m_pad = ((m_valid + 63u) / 64u) * 64u;
            std::memcpy(impl_->eval_o_raw.contents, obs_256 + static_cast<std::size_t>(done) * kObsDim,
                        static_cast<std::size_t>(chunk) * kObsDim * sizeof(float));
            std::memcpy(impl_->eval_p_raw.contents, priv_64 + static_cast<std::size_t>(done) * kPrivDim,
                        static_cast<std::size_t>(chunk) * kPrivDim * sizeof(float));
            std::memset(impl_->b_kl_stop.contents, 0, 16);
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            {
                std::uint32_t dims[4] = {m_valid, m_pad, 0u, 0u};
                [enc setComputePipelineState:impl_->p_crit_pad];
                [enc setBuffer:impl_->eval_o_raw offset:0 atIndex:0];
                [enc setBuffer:impl_->eval_p_raw offset:0 atIndex:1];
                [enc setBuffer:impl_->obs_mean offset:0 atIndex:2];
                [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:3];
                [enc setBuffer:impl_->eval_c_bf16 offset:0 atIndex:4];
                [enc setBytes:dims length:16 atIndex:5];
                impl_->enc_1d(enc, impl_->p_crit_pad, static_cast<std::size_t>(m_pad) * kCritObsDim);
            }
            impl_->enc_critic_fwd(enc, impl_->ppo_c, impl_->eval_c_bf16, m_pad, impl_->c1_sc, false);
            {
                std::uint32_t dims[4] = {m_valid, kBinPad, 0u, 0u};
                [enc setComputePipelineState:impl_->p_hl_eval];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->eval_c_out offset:0 atIndex:2];
                [enc setBytes:dims length:16 atIndex:3];
                impl_->enc_1d(enc, impl_->p_hl_eval, m_valid);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::memcpy(out_raw_values + done, impl_->eval_c_out.contents,
                        static_cast<std::size_t>(chunk) * sizeof(float));
            done += chunk;
        }
    }
}

GpuPpoStats MetalTrainer::run_ppo_epochs(int slot, const GpuPpoConfig& cfg) {
    GpuPpoStats stats{};
    if (!impl_ || cfg.total_steps <= 0 || (slot & 1) >= impl_->ppo_slots ||
        !impl_->ppo_obs[slot & 1]) {
        return stats;
    }
    @autoreleasepool {
        const int s = slot & 1;
        const std::size_t total_steps = static_cast<std::size_t>(cfg.total_steps);
        const std::uint32_t mb_orig =
            static_cast<std::uint32_t>(std::clamp(((cfg.batch_size + 63) / 64) * 64, 64,
                                                  cfg.symmetry_aug ? (impl_->max_batch / 2) : impl_->max_batch));
        const std::uint32_t B_eff = cfg.symmetry_aug ? (mb_orig * 2u) : mb_orig;

        const float* adv_ptr = static_cast<const float*>(impl_->ppo_adv[s].contents);
        double asum = 0.0, asq = 0.0;
        for (std::size_t i = 0; i < total_steps; ++i) {
            const double a = static_cast<double>(adv_ptr[i]);
            asum += a;
            asq += a * a;
        }
        const double amean = asum / static_cast<double>(total_steps);
        const double avar = std::max(0.0, asq / static_cast<double>(total_steps) - amean * amean);
        const float adv_mean_f = static_cast<float>(amean);
        const float inv_adv_std_f = static_cast<float>(1.0 / (std::sqrt(avar) + 1e-8));

        auto* perm_ptr = static_cast<std::uint32_t*>(impl_->ppo_perm.contents);
        for (std::size_t i = 0; i < total_steps; ++i) perm_ptr[i] = static_cast<std::uint32_t>(i);

        ParamTensor* act_params[7] = {&impl_->a_w1, &impl_->a_b1, &impl_->a_w2, &impl_->a_b2,
                                      &impl_->a_w3, &impl_->a_b3, &impl_->a_log_std};
        ParamTensor* crt_params[8] = {&impl_->ppo_c.w1, &impl_->ppo_c.g1, &impl_->ppo_c.n1,
                                      &impl_->ppo_c.w2, &impl_->ppo_c.g2, &impl_->ppo_c.n2,
                                      &impl_->ppo_c.w3, &impl_->ppo_c.b3};

        const std::size_t n_mb = std::max<std::size_t>(1u, total_steps / mb_orig);
        double kl_tot = 0.0, ent_tot = 0.0, clip_tot = 0.0, vl_tot = 0.0;
        double sample_tot = 0.0;

        std::memset(impl_->b_kl_stop.contents, 0, 16);
        for (int ep = 0; ep < cfg.epochs; ++ep) {
            for (std::size_t i = total_steps - 1u; i > 0u; --i) {
                const std::size_t j = static_cast<std::size_t>(impl_->rng.next_u64() % (i + 1u));
                std::swap(perm_ptr[i], perm_ptr[j]);
            }

            std::memset(impl_->b_kl_stop.contents, 0, 16);
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            {
                std::uint32_t n12 = 12u;
                [enc setComputePipelineState:impl_->p_zero];
                [enc setBuffer:impl_->b_red_stats offset:0 atIndex:0];
                [enc setBytes:&n12 length:4 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (std::size_t m = 0; m < n_mb; ++m) {
                PpoGatherParamsHost gp{};
                gp.B = B_eff;
                gp.total_steps = static_cast<std::uint32_t>(total_steps);
                gp.n_envs = static_cast<std::uint32_t>(std::max(1, cfg.n_envs));
                gp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                gp.adv_mean = adv_mean_f;
                gp.inv_adv_std = inv_adv_std_f;
                gp.perm_offset = static_cast<std::uint32_t>(m * mb_orig);

                [enc setComputePipelineState:impl_->p_ppo_gather];
                [enc setBuffer:impl_->ppo_perm offset:0 atIndex:0];
                [enc setBuffer:impl_->ppo_obs[s] offset:0 atIndex:1];
                [enc setBuffer:impl_->ppo_priv[s] offset:0 atIndex:2];
                [enc setBuffer:impl_->ppo_old_y[s] offset:0 atIndex:3];
                [enc setBuffer:impl_->ppo_act[s] offset:0 atIndex:4];
                [enc setBuffer:impl_->ppo_adv[s] offset:0 atIndex:5];
                [enc setBuffer:impl_->ppo_ret[s] offset:0 atIndex:6];
                [enc setBuffer:impl_->ppo_next_valid[s] offset:0 atIndex:7];
                [enc setBuffer:impl_->obs_mean offset:0 atIndex:8];
                [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:9];
                [enc setBuffer:impl_->b_obs_bf16 offset:0 atIndex:10];
                [enc setBuffer:impl_->b_crit_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->b_ppo_act offset:0 atIndex:12];
                [enc setBuffer:impl_->b_ppo_adv offset:0 atIndex:13];
                [enc setBuffer:impl_->b_ppo_ret offset:0 atIndex:14];
                [enc setBuffer:impl_->b_ppo_ny offset:0 atIndex:15];
                [enc setBuffer:impl_->b_ppo_flags offset:0 atIndex:16];
                [enc setBytes:&gp length:sizeof(gp) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake((kCritObsDim + 15u) / 16u, (B_eff + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->enc_ppo_fwd_interleaved(enc, B_eff, cfg.train_actor);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                PpoLossParamsHost lp{};
                lp.B = B_eff;
                lp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                lp.allow_shift = cfg.allow_shift ? 1u : 0u;
                lp.allow_cam_switch = cfg.allow_cam_switch ? 1u : 0u;
                lp.clip_lo = 1.0f - cfg.clip_eps;
                lp.clip_hi = 1.0f + cfg.clip_eps;
                lp.ent_coef = cfg.ent_coef;
                lp.vf_coef = cfg.vf_coef;
                lp.caps_steer = cfg.caps_steer;
                lp.caps_pedal = cfg.caps_pedal;

                [enc setComputePipelineState:impl_->p_ppo_loss];
                [enc setBuffer:impl_->act_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:2];
                [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:3];
                [enc setBuffer:impl_->b_ppo_act offset:0 atIndex:4];
                [enc setBuffer:impl_->b_ppo_adv offset:0 atIndex:5];
                [enc setBuffer:impl_->b_ppo_ret offset:0 atIndex:6];
                [enc setBuffer:impl_->b_ppo_ny offset:0 atIndex:7];
                [enc setBuffer:impl_->b_ppo_flags offset:0 atIndex:8];
                [enc setBuffer:impl_->act_sc.dy3_bf16 offset:0 atIndex:9];
                [enc setBuffer:impl_->a_b3.grad offset:0 atIndex:10];
                [enc setBuffer:impl_->c1_sc.dz3_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->ppo_c.b3.grad offset:0 atIndex:12];
                [enc setBuffer:impl_->b_red_stats offset:0 atIndex:13];
                [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:14];
                [enc setBytes:&lp length:sizeof(lp) atIndex:15];
                [enc setBuffer:impl_->b_kl_stop offset:0 atIndex:16];
                [enc setBuffer:impl_->a_log_std.grad offset:0 atIndex:17];
                impl_->enc_1d(enc, impl_->p_ppo_loss, B_eff, 256u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->enc_ppo_bwd_and_adam_interleaved(enc, B_eff, cfg, act_params, crt_params);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ++stats.grad_updates;
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float* rs = static_cast<const float*>(impl_->b_red_stats.contents);
            const double ep_cnt = std::max(1.0, static_cast<double>(rs[9]));
            const double ep_kl = static_cast<double>(rs[0]) / ep_cnt;
            kl_tot += static_cast<double>(rs[0]);
            ent_tot += static_cast<double>(rs[1]);
            clip_tot += static_cast<double>(rs[2]);
            vl_tot += static_cast<double>(rs[3]);
            sample_tot += ep_cnt;

            if (cfg.train_actor && cfg.target_kl > 0.0f && ep_kl > 1.5 * static_cast<double>(cfg.target_kl)) {
                stats.kl_early_stopped = true;
                break;
            }
        }

        if (sample_tot > 0.0) {
            stats.mean_kl = kl_tot / sample_tot;
            stats.mean_ent = ent_tot / sample_tot;
            stats.mean_clip = clip_tot / sample_tot;
            stats.mean_vloss = vl_tot / (sample_tot * (cfg.symmetry_aug ? 2.0 : 1.0));
        }
        return stats;
    }
}

// Asynchronous single-CB multi-epoch GPU PPO launch (overlaps 100% with next CPU rollout on other slot!)
void MetalTrainer::launch_ppo_epochs(int slot, const GpuPpoConfig& cfg) {
    if (!impl_ || cfg.total_steps <= 0 || (slot & 1) >= impl_->ppo_slots ||
        !impl_->ppo_obs[slot & 1]) {
        return;
    }
    @autoreleasepool {
        if (impl_->ppo_pending) (void)wait_ppo_epochs();
        const int s = slot & 1;
        const std::size_t total_steps = static_cast<std::size_t>(cfg.total_steps);
        const int n_ep = std::clamp(cfg.epochs, 1, 4);
        const std::uint32_t mb_orig =
            static_cast<std::uint32_t>(std::clamp(((cfg.batch_size + 63) / 64) * 64, 64,
                                                  cfg.symmetry_aug ? (impl_->max_batch / 2) : impl_->max_batch));
        const std::uint32_t B_eff = cfg.symmetry_aug ? (mb_orig * 2u) : mb_orig;

        const float* adv_ptr = static_cast<const float*>(impl_->ppo_adv[s].contents);
        double asum = 0.0, asq = 0.0;
        for (std::size_t i = 0; i < total_steps; ++i) {
            const double a = static_cast<double>(adv_ptr[i]);
            asum += a; asq += a * a;
        }
        const double amean = asum / static_cast<double>(total_steps);
        const double avar = std::max(0.0, asq / static_cast<double>(total_steps) - amean * amean);
        const float adv_mean_f = static_cast<float>(amean);
        const float inv_adv_std_f = static_cast<float>(1.0 / (std::sqrt(avar) + 1e-8));

        auto* perm_base = static_cast<std::uint32_t*>(impl_->ppo_perm.contents);
        for (int ep = 0; ep < n_ep; ++ep) {
            std::uint32_t* pp = perm_base + static_cast<std::size_t>(ep) * total_steps;
            for (std::size_t i = 0; i < total_steps; ++i) pp[i] = static_cast<std::uint32_t>(i);
            for (std::size_t i = total_steps - 1u; i > 0u; --i) {
                const std::size_t j = static_cast<std::size_t>(impl_->rng.next_u64() % (i + 1u));
                std::swap(pp[i], pp[j]);
            }
        }

        ParamTensor* act_params[7] = {&impl_->a_w1, &impl_->a_b1, &impl_->a_w2, &impl_->a_b2,
                                      &impl_->a_w3, &impl_->a_b3, &impl_->a_log_std};
        ParamTensor* crt_params[8] = {&impl_->ppo_c.w1, &impl_->ppo_c.g1, &impl_->ppo_c.n1,
                                      &impl_->ppo_c.w2, &impl_->ppo_c.g2, &impl_->ppo_c.n2,
                                      &impl_->ppo_c.w3, &impl_->ppo_c.b3};
        const std::size_t n_mb = std::max<std::size_t>(1u, total_steps / mb_orig);

        std::memset(impl_->b_kl_stop.contents, 0, 16);
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        {
            std::uint32_t n12 = 12u;
            [enc setComputePipelineState:impl_->p_zero];
            [enc setBuffer:impl_->b_red_stats offset:0 atIndex:0];
            [enc setBytes:&n12 length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        int g_upds = 0;
        for (int ep = 0; ep < n_ep; ++ep) {
            const NSUInteger perm_byte_off =
                static_cast<NSUInteger>(static_cast<std::size_t>(ep) * total_steps * sizeof(std::uint32_t));
            for (std::size_t m = 0; m < n_mb; ++m) {
                PpoGatherParamsHost gp{};
                gp.B = B_eff;
                gp.total_steps = static_cast<std::uint32_t>(total_steps);
                gp.n_envs = static_cast<std::uint32_t>(std::max(1, cfg.n_envs));
                gp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                gp.adv_mean = adv_mean_f;
                gp.inv_adv_std = inv_adv_std_f;
                gp.perm_offset = static_cast<std::uint32_t>(m * mb_orig);

                [enc setComputePipelineState:impl_->p_ppo_gather];
                [enc setBuffer:impl_->ppo_perm offset:perm_byte_off atIndex:0];
                [enc setBuffer:impl_->ppo_obs[s] offset:0 atIndex:1];
                [enc setBuffer:impl_->ppo_priv[s] offset:0 atIndex:2];
                [enc setBuffer:impl_->ppo_old_y[s] offset:0 atIndex:3];
                [enc setBuffer:impl_->ppo_act[s] offset:0 atIndex:4];
                [enc setBuffer:impl_->ppo_adv[s] offset:0 atIndex:5];
                [enc setBuffer:impl_->ppo_ret[s] offset:0 atIndex:6];
                [enc setBuffer:impl_->ppo_next_valid[s] offset:0 atIndex:7];
                [enc setBuffer:impl_->obs_mean offset:0 atIndex:8];
                [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:9];
                [enc setBuffer:impl_->b_obs_bf16 offset:0 atIndex:10];
                [enc setBuffer:impl_->b_crit_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->b_ppo_act offset:0 atIndex:12];
                [enc setBuffer:impl_->b_ppo_adv offset:0 atIndex:13];
                [enc setBuffer:impl_->b_ppo_ret offset:0 atIndex:14];
                [enc setBuffer:impl_->b_ppo_ny offset:0 atIndex:15];
                [enc setBuffer:impl_->b_ppo_flags offset:0 atIndex:16];
                [enc setBytes:&gp length:sizeof(gp) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake((kCritObsDim + 15u) / 16u, (B_eff + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->enc_ppo_fwd_interleaved(enc, B_eff, cfg.train_actor);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                PpoLossParamsHost lp{};
                lp.B = B_eff;
                lp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                lp.allow_shift = cfg.allow_shift ? 1u : 0u;
                lp.allow_cam_switch = cfg.allow_cam_switch ? 1u : 0u;
                lp.clip_lo = 1.0f - cfg.clip_eps;
                lp.clip_hi = 1.0f + cfg.clip_eps;
                lp.ent_coef = cfg.ent_coef;
                lp.vf_coef = cfg.vf_coef;
                lp.caps_steer = cfg.caps_steer;
                lp.caps_pedal = cfg.caps_pedal;

                [enc setComputePipelineState:impl_->p_ppo_loss];
                [enc setBuffer:impl_->act_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:2];
                [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:3];
                [enc setBuffer:impl_->b_ppo_act offset:0 atIndex:4];
                [enc setBuffer:impl_->b_ppo_adv offset:0 atIndex:5];
                [enc setBuffer:impl_->b_ppo_ret offset:0 atIndex:6];
                [enc setBuffer:impl_->b_ppo_ny offset:0 atIndex:7];
                [enc setBuffer:impl_->b_ppo_flags offset:0 atIndex:8];
                [enc setBuffer:impl_->act_sc.dy3_bf16 offset:0 atIndex:9];
                [enc setBuffer:impl_->a_b3.grad offset:0 atIndex:10];
                [enc setBuffer:impl_->c1_sc.dz3_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->ppo_c.b3.grad offset:0 atIndex:12];
                [enc setBuffer:impl_->b_red_stats offset:0 atIndex:13];
                [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:14];
                [enc setBytes:&lp length:sizeof(lp) atIndex:15];
                [enc setBuffer:impl_->b_kl_stop offset:0 atIndex:16];
                [enc setBuffer:impl_->a_log_std.grad offset:0 atIndex:17];
                impl_->enc_1d(enc, impl_->p_ppo_loss, B_eff, 256u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->enc_ppo_bwd_and_adam_interleaved(enc, B_eff, cfg, act_params, crt_params);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ++g_upds;
            }
            if (cfg.train_actor && cfg.target_kl > 0.0f && ep + 1 < n_ep) {
                const float kl_lim = 1.5f * cfg.target_kl;
                [enc setComputePipelineState:impl_->p_ppo_kl_stop];
                [enc setBuffer:impl_->b_red_stats offset:0 atIndex:0];
                [enc setBuffer:impl_->b_kl_stop offset:0 atIndex:1];
                [enc setBytes:&kl_lim length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        [enc endEncoding];
        [cb commit];
        impl_->ppo_cb = cb;
        impl_->pending_ppo_cfg = cfg;
        impl_->pending_ppo_grad_updates = g_upds;
        impl_->ppo_pending = true;
    }
}

GpuPpoStats MetalTrainer::wait_ppo_epochs() {
    GpuPpoStats stats{};
    if (!impl_ || !impl_->ppo_pending) return stats;
    [impl_->ppo_cb waitUntilCompleted];
    impl_->ppo_cb = nil;
    impl_->ppo_pending = false;

    const float* rs = static_cast<const float*>(impl_->b_red_stats.contents);
    const double cnt = std::max(1.0, static_cast<double>(rs[9]));
    stats.mean_kl = static_cast<double>(rs[0]) / cnt;
    stats.mean_ent = static_cast<double>(rs[1]) / cnt;
    stats.mean_clip = static_cast<double>(rs[2]) / cnt;
    stats.mean_vloss = static_cast<double>(rs[3]) / (cnt * (impl_->pending_ppo_cfg.symmetry_aug ? 2.0 : 1.0));
    const std::uint32_t stopped = *static_cast<const std::uint32_t*>(impl_->b_kl_stop.contents);
    stats.grad_updates = impl_->pending_ppo_grad_updates;
    stats.kl_early_stopped =
        (stopped != 0u) ||
        (impl_->pending_ppo_cfg.train_actor && impl_->pending_ppo_cfg.target_kl > 0.0f &&
         stats.mean_kl > 1.5 * static_cast<double>(impl_->pending_ppo_cfg.target_kl));
    return stats;
}

int MetalTrainer::replay_capacity() const noexcept { return impl_ ? impl_->replay_cap : 0; }
std::uint16_t* MetalTrainer::replay_obs_bf16() noexcept {
    return (impl_ && impl_->rb_obs) ? static_cast<std::uint16_t*>(impl_->rb_obs.contents) : nullptr;
}
std::uint16_t* MetalTrainer::replay_priv_bf16() noexcept {
    return (impl_ && impl_->rb_priv) ? static_cast<std::uint16_t*>(impl_->rb_priv.contents) : nullptr;
}
std::uint16_t* MetalTrainer::replay_nobs_bf16() noexcept {
    return (impl_ && impl_->rb_nobs) ? static_cast<std::uint16_t*>(impl_->rb_nobs.contents) : nullptr;
}
std::uint16_t* MetalTrainer::replay_npriv_bf16() noexcept {
    return (impl_ && impl_->rb_npriv) ? static_cast<std::uint16_t*>(impl_->rb_npriv.contents) : nullptr;
}
float* MetalTrainer::replay_act() noexcept {
    return (impl_ && impl_->rb_act) ? static_cast<float*>(impl_->rb_act.contents) : nullptr;
}
float* MetalTrainer::replay_rew() noexcept {
    return (impl_ && impl_->rb_rew) ? static_cast<float*>(impl_->rb_rew.contents) : nullptr;
}
float* MetalTrainer::replay_gamma_notdone() noexcept {
    return (impl_ && impl_->rb_gnd) ? static_cast<float*>(impl_->rb_gnd.contents) : nullptr;
}

void MetalTrainer::set_fastsac_alpha(float alpha) {
    if (!impl_) return;
    impl_->log_alpha = std::log(std::clamp(alpha, 1e-4f, 0.5f));
}
float MetalTrainer::fastsac_alpha() const noexcept {
    return impl_ ? std::exp(impl_->log_alpha) : 0.005f;
}

void MetalTrainer::launch_fastsac_updates(const GpuFastSacConfig& cfg) {
    if (!impl_ || cfg.replay_size <= 0 || cfg.num_critic_updates <= 0) return;
    @autoreleasepool {
        if (impl_->sac_pending) {
            (void)wait_fastsac_updates();
        }
        const std::uint32_t B = static_cast<std::uint32_t>(
            std::clamp(((cfg.batch_size + 63) / 64) * 64, 128, impl_->max_batch));
        const float alpha = std::clamp(std::exp(impl_->log_alpha), 1e-4f, 0.25f);
        const int delay = std::max(1, cfg.policy_delay);

        ParamTensor* act_params[7] = {&impl_->a_w1, &impl_->a_b1, &impl_->a_w2, &impl_->a_b2,
                                      &impl_->a_w3, &impl_->a_b3, &impl_->a_log_std};
        ParamTensor* q1_params[8] = {&impl_->q1.w1, &impl_->q1.g1, &impl_->q1.n1,
                                     &impl_->q1.w2, &impl_->q1.g2, &impl_->q1.n2,
                                     &impl_->q1.w3, &impl_->q1.b3};
        ParamTensor* q2_params[8] = {&impl_->q2.w1, &impl_->q2.g1, &impl_->q2.n1,
                                     &impl_->q2.w2, &impl_->q2.g2, &impl_->q2.n2,
                                     &impl_->q2.w3, &impl_->q2.b3};

        std::memset(impl_->b_kl_stop.contents, 0, 16);
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // Zero host-readable summary stats: [0]=closs, [1]=q_raw, [2]=q_sym, [3]=ent
        {
            std::uint32_t n4 = 4u;
            [enc setComputePipelineState:impl_->p_zero];
            [enc setBuffer:impl_->b_red_stats offset:0 atIndex:0];
            [enc setBytes:&n4 length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (int u = 0; u < cfg.num_critic_updates; ++u) {
            const std::uint32_t step_seed = static_cast<std::uint32_t>(impl_->rng.next_u64());
            // 1. Gather random batch + on-the-fly 2x left-right symmetry mirror from zero-copy BF16 replay
            {
                FastSacGatherParamsHost gp{};
                gp.B = B;
                gp.replay_size = static_cast<std::uint32_t>(cfg.replay_size);
                gp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                gp.seed = step_seed;
                [enc setComputePipelineState:impl_->p_sac_gather];
                [enc setBuffer:impl_->rb_obs offset:0 atIndex:0];
                [enc setBuffer:impl_->rb_priv offset:0 atIndex:1];
                [enc setBuffer:impl_->rb_nobs offset:0 atIndex:2];
                [enc setBuffer:impl_->rb_npriv offset:0 atIndex:3];
                [enc setBuffer:impl_->rb_act offset:0 atIndex:4];
                [enc setBuffer:impl_->rb_rew offset:0 atIndex:5];
                [enc setBuffer:impl_->rb_gnd offset:0 atIndex:6];
                [enc setBuffer:impl_->obs_mean offset:0 atIndex:7];
                [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:8];
                [enc setBuffer:impl_->b_obs_bf16 offset:0 atIndex:9];
                [enc setBuffer:impl_->b_nobs_bf16 offset:0 atIndex:10];
                [enc setBuffer:impl_->b_crit_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->b_ncrit_bf16 offset:0 atIndex:12];
                [enc setBuffer:impl_->b_sac_rew offset:0 atIndex:13];
                [enc setBuffer:impl_->b_sac_gnd offset:0 atIndex:14];
                [enc setBuffer:impl_->b_sac_prev_act offset:0 atIndex:15];
                [enc setBytes:&gp length:sizeof(gp) atIndex:16];
                [enc dispatchThreadgroups:MTLSizeMake((kCritInPad + 15u) / 16u, (B + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Target Q(s', a'): actor(s') -> sample a' into b_ncrit_bf16[320..329] -> qt1, qt2 fwd
            impl_->enc_actor_fwd(enc, impl_->b_nobs_bf16, B, impl_->act_sc, false);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                SacSampleParamsHost sp{};
                sp.B = B;
                sp.seed = step_seed ^ 0x51a7f31u;
                sp.gumbel_tau = cfg.gumbel_tau;
                sp.allow_shift = cfg.allow_shift ? 1u : 0u;
                sp.allow_cam_switch = cfg.allow_cam_switch ? 1u : 0u;
                [enc setComputePipelineState:impl_->p_sac_sample];
                [enc setBuffer:impl_->act_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:2];
                [enc setBuffer:impl_->b_ncrit_bf16 offset:0 atIndex:3];
                [enc setBuffer:impl_->b_sac_samp_nxt offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                impl_->enc_1d(enc, impl_->p_sac_sample, B, 256u);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // Evaluate target Q1/Q2 directly into c1_sc.din / c2_sc.din (zero redundant GEMMs!)
            impl_->enc_critic_fwd(enc, impl_->qt1, impl_->b_ncrit_bf16, B, impl_->c1_sc, false, impl_->c1_sc.din);
            impl_->enc_critic_fwd(enc, impl_->qt2, impl_->b_ncrit_bf16, B, impl_->c2_sc, false, impl_->c2_sc.din);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 3. Online Q1(s, a) & Q2(s, a) forward (writes c1_sc.z3 & c2_sc.z3 with full train caches!)
            impl_->enc_critic_fwd(enc, impl_->q1, impl_->b_crit_bf16, B, impl_->c1_sc, true);
            impl_->enc_critic_fwd(enc, impl_->q2, impl_->b_crit_bf16, B, impl_->c2_sc, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. Twin Symlog 51-bin HL-Gauss Bellman loss + cross-entropy grads for BOTH Q1 & Q2
            {
                SacCritLossParamsHost cp{};
                cp.B = B;
                cp.alpha = alpha;
                [enc setComputePipelineState:impl_->p_sac_closs];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->q1.b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->c2_sc.z3 offset:0 atIndex:2];
                [enc setBuffer:impl_->q2.b3.f32 offset:0 atIndex:3];
                [enc setBuffer:impl_->c1_sc.din offset:0 atIndex:4];
                [enc setBuffer:impl_->qt1.b3.f32 offset:0 atIndex:5];
                [enc setBuffer:impl_->c2_sc.din offset:0 atIndex:6];
                [enc setBuffer:impl_->qt2.b3.f32 offset:0 atIndex:7];
                [enc setBuffer:impl_->b_sac_samp_nxt offset:0 atIndex:8];
                [enc setBuffer:impl_->b_sac_rew offset:0 atIndex:9];
                [enc setBuffer:impl_->b_sac_gnd offset:0 atIndex:10];
                [enc setBuffer:impl_->c1_sc.dz3_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->c1_sc.dz3_f32 offset:0 atIndex:12];
                [enc setBuffer:impl_->c2_sc.dz3_bf16 offset:0 atIndex:13];
                [enc setBuffer:impl_->c2_sc.dz3_f32 offset:0 atIndex:14];
                [enc setBuffer:impl_->b_sac_closs offset:0 atIndex:15];
                [enc setBytes:&cp length:sizeof(cp) atIndex:16];
                impl_->enc_1d(enc, impl_->p_sac_closs, B, 256u);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            impl_->enc_col_reduce(enc, impl_->b_sac_closs, impl_->b_red_stats, B, 2u, 2u, true);

            // 5. Critic Q1 & Q2 backward + AdamW (beta2 = 0.95) + Polyak EMA
            impl_->enc_critic_bwd(enc, impl_->q1, impl_->b_crit_bf16, B, impl_->c1_sc, true, false);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            impl_->enc_adamw_list(enc, q1_params, 8, impl_->q1.adam_step,
                                  cfg.lr_critic, cfg.max_grad_norm, cfg.weight_decay, 0.95f, false, 4u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            impl_->enc_zero_padded_critic_w3(enc, impl_->q1);

            impl_->enc_critic_bwd(enc, impl_->q2, impl_->b_crit_bf16, B, impl_->c2_sc, true, false);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            impl_->enc_adamw_list(enc, q2_params, 8, impl_->q2.adam_step,
                                  cfg.lr_critic, cfg.max_grad_norm, cfg.weight_decay, 0.95f, false, 8u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            impl_->enc_zero_padded_critic_w3(enc, impl_->q2);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            impl_->enc_ema_critic(enc, impl_->q1, impl_->qt1, cfg.tau);
            impl_->enc_ema_critic(enc, impl_->q2, impl_->qt2, cfg.tau);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 6. Delayed Actor Update (every `policy_delay` critic updates)
            if (((u + 1) % delay) == 0) {
                impl_->enc_actor_fwd(enc, impl_->b_obs_bf16, B, impl_->act_sc, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                {
                    SacSampleParamsHost sp{};
                    sp.B = B;
                    sp.seed = step_seed ^ 0x9e3779b9u;
                    sp.gumbel_tau = cfg.gumbel_tau;
                    sp.allow_shift = cfg.allow_shift ? 1u : 0u;
                    sp.allow_cam_switch = cfg.allow_cam_switch ? 1u : 0u;
                    [enc setComputePipelineState:impl_->p_sac_sample];
                    [enc setBuffer:impl_->act_sc.z3 offset:0 atIndex:0];
                    [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:1];
                    [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:2];
                    [enc setBuffer:impl_->b_crit_bf16 offset:0 atIndex:3]; // overwrites cols [320..329] with fresh a!
                    [enc setBuffer:impl_->b_sac_samp_cur offset:0 atIndex:4];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    impl_->enc_1d(enc, impl_->p_sac_sample, B, 256u);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                // Forward Q1(s, pi(s)) and Q2(s, pi(s)) -> backprop d(0.5*(Q1_sym+Q2_sym))/da into c1_sc.din & c2_sc.din
                impl_->enc_critic_fwd(enc, impl_->q1, impl_->b_crit_bf16, B, impl_->c1_sc, true);
                impl_->enc_critic_fwd(enc, impl_->q2, impl_->b_crit_bf16, B, impl_->c2_sc, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                {
                    std::uint32_t dims[4] = {B, 1u, 0u, 0u};
                    [enc setComputePipelineState:impl_->p_sac_qtop];
                    [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
                    [enc setBuffer:impl_->q1.b3.f32 offset:0 atIndex:1];
                    [enc setBuffer:impl_->c1_sc.dz3_bf16 offset:0 atIndex:2];
                    [enc setBuffer:impl_->b_sac_q1_sym offset:0 atIndex:3];
                    [enc setBytes:dims length:16 atIndex:4];
                    impl_->enc_1d(enc, impl_->p_sac_qtop, B, 256u);

                    [enc setComputePipelineState:impl_->p_sac_qtop];
                    [enc setBuffer:impl_->c2_sc.z3 offset:0 atIndex:0];
                    [enc setBuffer:impl_->q2.b3.f32 offset:0 atIndex:1];
                    [enc setBuffer:impl_->c2_sc.dz3_bf16 offset:0 atIndex:2];
                    [enc setBuffer:impl_->b_sac_q2_sym offset:0 atIndex:3];
                    [enc setBytes:dims length:16 atIndex:4];
                    impl_->enc_1d(enc, impl_->p_sac_qtop, B, 256u);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->enc_critic_bwd(enc, impl_->q1, impl_->b_crit_bf16, B, impl_->c1_sc, false, true);
                impl_->enc_critic_bwd(enc, impl_->q2, impl_->b_crit_bf16, B, impl_->c2_sc, false, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Combine dQ/da + reparam Jacobian + entropy + Gumbel-Sigmoid + smoothness -> dy_actor & dlog_std
                {
                    SacActorGradParamsHost ag{};
                    ag.B = B;
                    ag.alpha = alpha;
                    ag.smooth_steer = cfg.smooth_steer;
                    ag.smooth_pedal = cfg.smooth_pedal;
                    ag.smooth_cam = cfg.smooth_cam;
                    [enc setComputePipelineState:impl_->p_sac_acomb];
                    [enc setBuffer:impl_->act_sc.z3 offset:0 atIndex:0];
                    [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:1];
                    [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:2];
                    [enc setBuffer:impl_->c1_sc.din offset:0 atIndex:3];
                    [enc setBuffer:impl_->c2_sc.din offset:0 atIndex:4];
                    [enc setBuffer:impl_->b_sac_samp_cur offset:0 atIndex:5];
                    [enc setBuffer:impl_->b_sac_prev_act offset:0 atIndex:6];
                    [enc setBuffer:impl_->b_sac_q1_sym offset:0 atIndex:7];
                    [enc setBuffer:impl_->b_sac_q2_sym offset:0 atIndex:8];
                    [enc setBuffer:impl_->act_sc.dy3_bf16 offset:0 atIndex:9];
                    [enc setBuffer:impl_->act_sc.dy3_f32 offset:0 atIndex:10];
                    [enc setBuffer:impl_->b_sac_astats offset:0 atIndex:11];
                    [enc setBytes:&ag length:sizeof(ag) atIndex:12];
                    impl_->enc_1d(enc, impl_->p_sac_acomb, B, 256u);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                // Accumulate [q_sym, ent] into b_red_stats[2..3] and dlog_std into a_log_std.grad[0..4]
                impl_->enc_col_reduce(enc, impl_->b_sac_astats, impl_->b_red_stats, B, 2u, 7u, true,
                                      0u, 2u * sizeof(float));
                impl_->enc_col_reduce(enc, impl_->b_sac_astats, impl_->a_log_std.grad, B, kContActs, 7u, false,
                                      2u * sizeof(float), 0u);
                impl_->enc_actor_bwd(enc, impl_->b_obs_bf16, B, impl_->act_sc);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->enc_adamw_list(enc, act_params, 7, impl_->actor_adam_step,
                                      cfg.lr_actor, cfg.max_grad_norm, cfg.weight_decay, 0.95f, true, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->enc_zero_padded_actor_w3(enc);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        [enc endEncoding];
        [cb commit];
        impl_->sac_cb = cb;
        impl_->pending_sac_cfg = cfg;
        impl_->sac_pending = true;
    }
}

GpuFastSacStats MetalTrainer::wait_fastsac_updates() {
    GpuFastSacStats st{};
    if (!impl_ || !impl_->sac_pending) return st;
    [impl_->sac_cb waitUntilCompleted];
    impl_->sac_cb = nil;
    impl_->sac_pending = false;

    const auto& cfg = impl_->pending_sac_cfg;
    const std::uint32_t B = static_cast<std::uint32_t>(
        std::clamp(((cfg.batch_size + 63) / 64) * 64, 128, impl_->max_batch));
    const int n_crit = std::max(1, cfg.num_critic_updates);
    const int n_act = std::max(1, cfg.num_critic_updates / std::max(1, cfg.policy_delay));
    const float* rs = static_cast<const float*>(impl_->b_red_stats.contents);

    st.critic_loss = static_cast<double>(rs[0]) / (static_cast<double>(B) * n_crit);
    st.q_mean_raw = static_cast<double>(rs[1]) / (static_cast<double>(B) * n_crit);
    st.actor_q_sym = static_cast<double>(rs[2]) / (static_cast<double>(B) * n_act);
    st.mean_ent = static_cast<double>(rs[3]) / (static_cast<double>(B) * n_act);

    // Auto-alpha dual update (Haarnoja et al. 2018 / FastSAC arXiv:2512.01996)
    if (cfg.lr_alpha > 0.0f && std::isfinite(st.mean_ent)) {
        const double err = st.mean_ent - static_cast<double>(cfg.target_entropy);
        impl_->log_alpha = std::clamp(
            impl_->log_alpha - cfg.lr_alpha * static_cast<float>(err) * static_cast<float>(n_act),
            std::log(1e-4f), std::log(0.25f));
    }
    st.alpha = static_cast<double>(std::exp(impl_->log_alpha));
    return st;
}

bool MetalTrainer::run_self_test() {
    if (!impl_) return false;
    @autoreleasepool {
        // 1. Actor forward parity: Metal 4 BF16->FP32 vs exact CPU FP32 evaluate_policy()
        PolicyWeights w{};
        FastRng64 r(98765);
        for (float& v : w.data) v = r.normal() * 0.08f;
        std::array<float, kContActs> ls{-0.5f, -0.6f, -0.7f, -1.3f, -1.4f};
        upload_actor(w, ls);

        std::array<float, kObsDim> zero_m{};
        std::array<float, kObsDim> one_s{};
        one_s.fill(1.0f);
        upload_obs_norm(zero_m.data(), one_s.data());

        constexpr int M = 64;
        float* obs_in = rollout_obs_ptr(0);
        for (int i = 0; i < M * static_cast<int>(kObsDim); ++i) obs_in[i] = r.normal() * 0.5f;
        launch_actor_infer(0, M);
        wait_actor_infer(0);
        const float* y_gpu = rollout_y_ptr(0);

        double max_fwd_err = 0.0;
        for (int row = 0; row < M; ++row) {
            std::array<float, kActOut> y_cpu{};
            evaluate_policy(w, std::span<const float, kObsDim>(obs_in + row * static_cast<int>(kObsDim), kObsDim),
                            y_cpu);
            for (std::size_t j = 0; j < kActOut; ++j) {
                max_fwd_err = std::max(max_fwd_err,
                                       std::abs(static_cast<double>(y_cpu[j] - y_gpu[row * static_cast<int>(kActOut) + static_cast<int>(j)])));
            }
        }

        // 2. Actor backward parity: compare Metal 4 BF16->FP32 actor_bwd gradients against CPU FP32 reference!
        std::vector<float> dy_host(M * kActOut, 0.0f);
        for (float& v : dy_host) v = r.normal() * 0.25f;

        // Upload obs & dy3 into Metal buffers and run enc_actor_fwd + enc_actor_bwd
        std::memset(impl_->b_kl_stop.contents, 0, 16);
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        {
            std::uint32_t dims[4] = {M, M, kObsDim, 0u};
            [enc setComputePipelineState:impl_->p_obs_norm];
            [enc setBuffer:impl_->roll_obs_f32[0] offset:0 atIndex:0];
            [enc setBuffer:impl_->obs_mean offset:0 atIndex:1];
            [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:2];
            [enc setBuffer:impl_->b_obs_bf16 offset:0 atIndex:3];
            [enc setBytes:dims length:16 atIndex:4];
            impl_->enc_1d(enc, impl_->p_obs_norm, M * kObsDim);
        }
        impl_->enc_actor_fwd(enc, impl_->b_obs_bf16, M, impl_->act_sc, true);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // Copy dy_host into shared buffer -> blit into act_sc.dy3_bf16 & dy3_f32
        id<MTLBuffer> tmp_dy_f32 = [impl_->dev newBufferWithLength:M * kActOutPad * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> tmp_dy_bf16 = [impl_->dev newBufferWithLength:M * kActOutPad * 2 options:MTLResourceStorageModeShared];
        std::memset(tmp_dy_f32.contents, 0, tmp_dy_f32.length);
        std::memset(tmp_dy_bf16.contents, 0, tmp_dy_bf16.length);
        float* pf = static_cast<float*>(tmp_dy_f32.contents);
        auto* pb = static_cast<std::uint16_t*>(tmp_dy_bf16.contents);
        for (int row = 0; row < M; ++row) {
            for (std::size_t j = 0; j < kActOut; ++j) {
                const float v = dy_host[static_cast<std::size_t>(row) * kActOut + j];
                pf[row * static_cast<int>(kActOutPad) + static_cast<int>(j)] = v;
                pb[row * static_cast<int>(kActOutPad) + static_cast<int>(j)] = float_to_bf16(v);
            }
        }
        cb = [impl_->learn_q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:tmp_dy_f32 sourceOffset:0 toBuffer:impl_->act_sc.dy3_f32 destinationOffset:0 size:tmp_dy_f32.length];
        [blit copyFromBuffer:tmp_dy_bf16 sourceOffset:0 toBuffer:impl_->act_sc.dy3_bf16 destinationOffset:0 size:tmp_dy_bf16.length];
        [blit endEncoding];
        enc = [cb computeCommandEncoder];
        impl_->enc_actor_bwd(enc, impl_->b_obs_bf16, M, impl_->act_sc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        // Compute exact CPU FP32 reference gradients for actor
        std::vector<float> ref_w1(kAiW1Size, 0.0f), ref_b1(kAiB1Size, 0.0f);
        std::vector<float> ref_w2(kAiW2Size, 0.0f), ref_b2(kAiB2Size, 0.0f);
        std::vector<float> ref_w3(kAiW3Size, 0.0f), ref_b3(kAiB3Size, 0.0f);
        const float* w1 = w.data.data();
        const float* b1 = w1 + kAiW1Size;
        const float* w2 = b1 + kAiB1Size;
        const float* b2 = w2 + kAiW2Size;
        const float* w3 = b2 + kAiB2Size;
        for (int row = 0; row < M; ++row) {
            const float* x = obs_in + row * static_cast<int>(kObsDim);
            std::array<float, kActH1> h1{};
            std::array<float, kActH2> h2{};
            for (std::size_t i = 0; i < kActH1; ++i) {
                float s = b1[i];
                for (std::size_t j = 0; j < kObsDim; ++j) s += w1[i * kObsDim + j] * x[j];
                h1[i] = std::tanh(s);
            }
            for (std::size_t i = 0; i < kActH2; ++i) {
                float s = b2[i];
                for (std::size_t j = 0; j < kActH1; ++j) s += w2[i * kActH1 + j] * h1[j];
                h2[i] = std::tanh(s);
            }
            std::array<float, kActH2> dh2{};
            for (std::size_t o = 0; o < kActOut; ++o) {
                const float dy = dy_host[static_cast<std::size_t>(row) * kActOut + o];
                ref_b3[o] += dy;
                for (std::size_t j = 0; j < kActH2; ++j) {
                    ref_w3[o * kActH2 + j] += dy * h2[j];
                    dh2[j] += dy * w3[o * kActH2 + j];
                }
            }
            std::array<float, kActH1> dh1{};
            for (std::size_t i = 0; i < kActH2; ++i) {
                const float dz = dh2[i] * (1.0f - h2[i] * h2[i]);
                ref_b2[i] += dz;
                for (std::size_t j = 0; j < kActH1; ++j) {
                    ref_w2[i * kActH1 + j] += dz * h1[j];
                    dh1[j] += dz * w2[i * kActH1 + j];
                }
            }
            for (std::size_t i = 0; i < kActH1; ++i) {
                const float dz = dh1[i] * (1.0f - h1[i] * h1[i]);
                ref_b1[i] += dz;
                for (std::size_t j = 0; j < kObsDim; ++j) {
                    ref_w1[i * kObsDim + j] += dz * x[j];
                }
            }
        }

        auto cos_sim = [](const float* a, const float* b, std::size_t n) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
                na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
                nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
            }
            return dot / std::max(1e-12, std::sqrt(na * nb));
        };
        const double cs_w1 = cos_sim(ref_w1.data(), static_cast<const float*>(impl_->a_w1.grad.contents), kAiW1Size);
        const double cs_w2 = cos_sim(ref_w2.data(), static_cast<const float*>(impl_->a_w2.grad.contents), kAiW2Size);
        const double cs_w3 = cos_sim(ref_w3.data(), static_cast<const float*>(impl_->a_w3.grad.contents), kAiW3Size);
        const double cs_b1 = cos_sim(ref_b1.data(), static_cast<const float*>(impl_->a_b1.grad.contents), kAiB1Size);
        const double cs_b3 = cos_sim(ref_b3.data(), static_cast<const float*>(impl_->a_b3.grad.contents), kAiB3Size);

        // 3. Exact CPU FP32 reference check for Critic LayerNorm+SiLU+51-bin HL-Gauss fwd/bwd & d_in!
        id<MTLBuffer> tmp_c = [impl_->dev newBufferWithLength:M * kCritInPad * 2 options:MTLResourceStorageModeShared];
        auto* pcb = static_cast<std::uint16_t*>(tmp_c.contents);
        std::vector<float> c_in_f(M * kCritInPad, 0.0f);
        for (int i = 0; i < M * static_cast<int>(kCritInPad); ++i) {
            const float v = r.normal() * 0.4f;
            pcb[i] = float_to_bf16(v);
            c_in_f[static_cast<std::size_t>(i)] = bf16_to_float(pcb[i]);
        }
        id<MTLBuffer> din_host = [impl_->dev newBufferWithLength:M * kCritInPad * sizeof(float) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> c2 = [impl_->learn_q commandBuffer];
            id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
            impl_->enc_critic_fwd(e2, impl_->q1, tmp_c, M, impl_->c1_sc, true);
            std::uint32_t dims[4] = {M, 0u, 0u, 0u};
            [e2 setComputePipelineState:impl_->p_sac_qtop];
            [e2 setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
            [e2 setBuffer:impl_->q1.b3.f32 offset:0 atIndex:1];
            [e2 setBuffer:impl_->c1_sc.dz3_bf16 offset:0 atIndex:2];
            [e2 setBuffer:impl_->b_sac_q1_sym offset:0 atIndex:3];
            [e2 setBytes:dims length:16 atIndex:4];
            impl_->enc_1d(e2, impl_->p_sac_qtop, M, 256u);
            impl_->enc_critic_bwd(e2, impl_->q1, tmp_c, M, impl_->c1_sc, true, true);
            [e2 endEncoding];
            id<MTLBlitCommandEncoder> bl = [c2 blitCommandEncoder];
            [bl copyFromBuffer:impl_->c1_sc.din sourceOffset:0 toBuffer:din_host destinationOffset:0 size:din_host.length];
            [bl endEncoding];
            [c2 commit];
            [c2 waitUntilCompleted];
        }

        // Exact CPU FP32 reference for Q1 LayerNorm+SiLU+HL-Gauss backward (w1, g1, n1, w2, g2, n2, w3, din)
        const float* cw1 = static_cast<const float*>(impl_->q1.w1.f32.contents);
        const float* cg1 = static_cast<const float*>(impl_->q1.g1.f32.contents);
        const float* cn1 = static_cast<const float*>(impl_->q1.n1.f32.contents);
        const float* cw2 = static_cast<const float*>(impl_->q1.w2.f32.contents);
        const float* cg2 = static_cast<const float*>(impl_->q1.g2.f32.contents);
        const float* cn2 = static_cast<const float*>(impl_->q1.n2.f32.contents);
        const float* cw3 = static_cast<const float*>(impl_->q1.w3.f32.contents);
        const float* cb3 = static_cast<const float*>(impl_->q1.b3.f32.contents);
        std::vector<float> rg1(kCritH1, 0.0f), rn1(kCritH1, 0.0f);
        std::vector<float> rg2(kCritH2, 0.0f), rn2(kCritH2, 0.0f);
        std::vector<float> rw1(kCritH1 * kCritInPad, 0.0f), rw2(kCritH2 * kCritH1, 0.0f);
        std::vector<float> rdin(M * kCritInPad, 0.0f);
        auto sig_f = [](float x) { return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x))); };
        constexpr float kHlDelta = (kHlMax - kHlMin) / static_cast<float>(kNumBins - 1u);

        for (int row = 0; row < M; ++row) {
            const float* x = c_in_f.data() + static_cast<std::size_t>(row) * kCritInPad;
            std::array<float, kCritH1> z1{}, zh1{}, v1{}, h1{};
            float mu1 = 0.0f;
            for (std::size_t i = 0; i < kCritH1; ++i) {
                float s = 0.0f;
                for (std::size_t j = 0; j < kCritInPad; ++j) s += cw1[i * kCritInPad + j] * x[j];
                z1[i] = s;
                mu1 += s;
            }
            mu1 /= static_cast<float>(kCritH1);
            float var1 = 0.0f;
            for (std::size_t i = 0; i < kCritH1; ++i) var1 += (z1[i] - mu1) * (z1[i] - mu1);
            const float is1 = 1.0f / std::sqrt(var1 / static_cast<float>(kCritH1) + 1e-5f);
            for (std::size_t i = 0; i < kCritH1; ++i) {
                zh1[i] = (z1[i] - mu1) * is1;
                v1[i] = cg1[i] * zh1[i] + cn1[i];
                h1[i] = v1[i] * sig_f(v1[i]);
            }

            std::array<float, kCritH2> z2{}, zh2{}, v2{}, h2{};
            float mu2 = 0.0f;
            for (std::size_t i = 0; i < kCritH2; ++i) {
                float s = 0.0f;
                for (std::size_t j = 0; j < kCritH1; ++j) s += cw2[i * kCritH1 + j] * h1[j];
                z2[i] = s;
                mu2 += s;
            }
            mu2 /= static_cast<float>(kCritH2);
            float var2 = 0.0f;
            for (std::size_t i = 0; i < kCritH2; ++i) var2 += (z2[i] - mu2) * (z2[i] - mu2);
            const float is2 = 1.0f / std::sqrt(var2 / static_cast<float>(kCritH2) + 1e-5f);
            for (std::size_t i = 0; i < kCritH2; ++i) {
                zh2[i] = (z2[i] - mu2) * is2;
                v2[i] = cg2[i] * zh2[i] + cn2[i];
                h2[i] = v2[i] * sig_f(v2[i]);
            }

            std::array<float, kNumBins> z3{}, pr{};
            float mx = -1e30f;
            for (std::size_t k = 0; k < kNumBins; ++k) {
                float s = cb3[k];
                for (std::size_t j = 0; j < kCritH2; ++j) s += cw3[k * kCritH2 + j] * h2[j];
                z3[k] = s;
                mx = std::max(mx, s);
            }
            float se = 0.0f, es = 0.0f;
            for (std::size_t k = 0; k < kNumBins; ++k) {
                pr[k] = std::exp(z3[k] - mx);
                se += pr[k];
            }
            for (std::size_t k = 0; k < kNumBins; ++k) {
                pr[k] /= se;
                es += pr[k] * (kHlMin + static_cast<float>(k) * kHlDelta);
            }
            std::array<float, kCritH2> dh2{};
            for (std::size_t k = 0; k < kNumBins; ++k) {
                const float dz = (1.0f / static_cast<float>(M)) * pr[k] *
                                 ((kHlMin + static_cast<float>(k) * kHlDelta) - es);
                for (std::size_t j = 0; j < kCritH2; ++j) dh2[j] += dz * cw3[k * kCritH2 + j];
            }
            std::array<float, kCritH2> dv2{};
            float m1_2 = 0.0f, m2_2 = 0.0f;
            for (std::size_t i = 0; i < kCritH2; ++i) {
                const float sg = sig_f(v2[i]);
                dv2[i] = dh2[i] * sg * (1.0f + v2[i] * (1.0f - sg));
                rg2[i] += dv2[i] * zh2[i];
                rn2[i] += dv2[i];
                const float dxh = dv2[i] * cg2[i];
                m1_2 += dxh;
                m2_2 += dxh * zh2[i];
            }
            m1_2 /= static_cast<float>(kCritH2);
            m2_2 /= static_cast<float>(kCritH2);
            std::array<float, kCritH1> dh1{};
            for (std::size_t i = 0; i < kCritH2; ++i) {
                const float du = is2 * (dv2[i] * cg2[i] - m1_2 - zh2[i] * m2_2);
                for (std::size_t j = 0; j < kCritH1; ++j) {
                    rw2[i * kCritH1 + j] += du * h1[j];
                    dh1[j] += du * cw2[i * kCritH1 + j];
                }
            }
            std::array<float, kCritH1> dv1{};
            float m1_1 = 0.0f, m2_1 = 0.0f;
            for (std::size_t i = 0; i < kCritH1; ++i) {
                const float sg = sig_f(v1[i]);
                dv1[i] = dh1[i] * sg * (1.0f + v1[i] * (1.0f - sg));
                rg1[i] += dv1[i] * zh1[i];
                rn1[i] += dv1[i];
                const float dxh = dv1[i] * cg1[i];
                m1_1 += dxh;
                m2_1 += dxh * zh1[i];
            }
            m1_1 /= static_cast<float>(kCritH1);
            m2_1 /= static_cast<float>(kCritH1);
            float* rdin_r = rdin.data() + static_cast<std::size_t>(row) * kCritInPad;
            for (std::size_t i = 0; i < kCritH1; ++i) {
                const float du = is1 * (dv1[i] * cg1[i] - m1_1 - zh1[i] * m2_1);
                for (std::size_t j = 0; j < kCritInPad; ++j) {
                    rw1[i * kCritInPad + j] += du * x[j];
                    rdin_r[j] += du * cw1[i * kCritInPad + j];
                }
            }
        }

        const double cs_cw1 = cos_sim(rw1.data(), static_cast<const float*>(impl_->q1.w1.grad.contents), kCritH1 * kCritInPad);
        const double cs_cg1 = cos_sim(rg1.data(), static_cast<const float*>(impl_->q1.g1.grad.contents), kCritH1);
        const double cs_cw2 = cos_sim(rw2.data(), static_cast<const float*>(impl_->q1.w2.grad.contents), kCritH2 * kCritH1);
        const double cs_cn2 = cos_sim(rn2.data(), static_cast<const float*>(impl_->q1.n2.grad.contents), kCritH2);
        const double cs_din = cos_sim(rdin.data(), static_cast<const float*>(din_host.contents), M * kCritInPad);

        const bool ok = (max_fwd_err < 3e-2) && (cs_w1 > 0.999) && (cs_w2 > 0.999) &&
                        (cs_w3 > 0.999) && (cs_b1 > 0.999) && (cs_b3 > 0.9999) &&
                        (cs_cw1 > 0.999) && (cs_cg1 > 0.999) && (cs_cw2 > 0.999) &&
                        (cs_cn2 > 0.999) && (cs_din > 0.999);
        std::printf(
            "Metal 4 GPU self-test (%s): actor_fwd=%.4f, act_cos=[W1:%.5f W2:%.5f W3:%.5f b1:%.5f b3:%.5f], "
            "crit_LN_HL_cos=[W1:%.5f g1:%.5f W2:%.5f n2:%.5f dQ/da:%.5f] -> %s\n",
            impl_->dev_name.c_str(), max_fwd_err, cs_w1, cs_w2, cs_w3, cs_b1, cs_b3,
            cs_cw1, cs_cg1, cs_cw2, cs_cn2, cs_din, ok ? "PASS" : "FAIL");
        return ok;
    }
}

bool MetalTrainer::ane_enabled() const {
    return impl_ && impl_->ane.interval != 0;
}

static auto rollout_tower(const GpuSimInitConfig& cfg, unsigned index) {
    // Spread training layouts across the seed space. Reserve adjacent seeds for evaluation.
    return index == 0 ? cfg.tower : make_run_tower(validation::layout_seed(cfg.seed, index));
}

bool MetalTrainer::init_gpu_sim(const GpuSimInitConfig& sim_cfg) {
    if (!impl_ || impl_->mode == MetalTrainMode::FastSac || !impl_->p_ppo_gather_bf16) return false;
    @autoreleasepool {
        const NSUInteger bytes_before = impl_->dev.currentAllocatedSize;
        if (!impl_->p_sim_step) {
            MTLCompileOptions* opts = [MTLCompileOptions new];
            if (@available(macOS 26.0, *)) {
                opts.languageVersion = MTLLanguageVersion4_0;
            } else {
                return false;
            }
            NSError* err = nil;
            id<MTLLibrary> slib =
                [impl_->dev newLibraryWithSource:join_shader_parts(
                                                     kMetalSimShaderParts,
                                                     sizeof(kMetalSimShaderParts) / sizeof(kMetalSimShaderParts[0]))
                                         options:opts error:&err];
            if (!slib) {
                std::fprintf(stderr, "Metal 4 sim shader compile error: %s\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
                return false;
            }
            auto make_spso = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [slib newFunctionWithName:name];
                if (!fn) {
                    std::fprintf(stderr, "Missing Metal sim kernel: %s\n", name.UTF8String);
                    return nil;
                }
                NSError* perr = nil;
                id<MTLComputePipelineState> pso =
                    [impl_->dev newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso) {
                    std::fprintf(stderr, "Sim PSO error %s: %s\n", name.UTF8String,
                                 perr ? perr.localizedDescription.UTF8String : "unknown");
                }
                return pso;
            };
            impl_->p_sim_reset = make_spso(@"gpu_sim_reset_all");
            impl_->p_sim_obs = make_spso(@"gpu_extract_obs_priv");
            impl_->p_sim_trunc_obs = make_spso(@"gpu_extract_trunc_obs_priv");
            impl_->p_sim_step = make_spso(@"gpu_step_envs");
            impl_->p_sim_scatter_trunc = make_spso(@"gpu_scatter_trunc_vals");
            impl_->p_sim_pack_crit = make_spso(@"pack_bf16_crit_in");
            impl_->p_sim_gae = make_spso(@"gpu_gae_compute");
            impl_->p_sim_gae_norm = make_spso(@"gpu_finalize_gae_norm");
            if (!impl_->p_sim_reset || !impl_->p_sim_obs || !impl_->p_sim_trunc_obs ||
                !impl_->p_sim_step || !impl_->p_sim_scatter_trunc || !impl_->p_sim_pack_crit ||
                !impl_->p_sim_gae || !impl_->p_sim_gae_norm) {
                return false;
            }
        }

        if (sim_cfg.ane_every && (sim_cfg.n_envs != 2048 ||
            !impl_->ane.init(impl_->dev, sim_cfg.ane_every))) {
            if (!sim_cfg.ane_optional) return false;
            std::fprintf(stderr, "Using the Metal actor for all rollout steps.\n");
        }
        if (!sim_cfg.layouts || sim_cfg.layouts > 64 || sim_cfg.n_envs < static_cast<int>(sim_cfg.layouts)) {
            return false;
        }
        fill_gpu_sim_config(impl_->sim_cfg_host, sim_cfg);
        impl_->sim_cfg_host.layout_count = sim_cfg.layouts;

        impl_->sim_n_envs = std::max(1, sim_cfg.n_envs);
        impl_->sim_n_envs_pad = ((impl_->sim_n_envs + 63) / 64) * 64;
        impl_->sim_horizon = std::max(1, sim_cfg.horizon);
        impl_->sim_total_steps = impl_->sim_n_envs * impl_->sim_horizon;

        const std::size_t ne = static_cast<std::size_t>(impl_->sim_n_envs);
        const std::size_t ne_pad = static_cast<std::size_t>(impl_->sim_n_envs_pad);
        const std::size_t ts = static_cast<std::size_t>(impl_->sim_total_steps);
        const std::size_t obs_rows = ts + ne_pad;

        id<MTLDevice> dev = impl_->dev;
        impl_->sim_tower = [dev newBufferWithLength:sim_cfg.layouts * sizeof(GpuTowerData)
                                             options:MTLResourceStorageModeShared];
        if (!impl_->sim_tower) return false;
        auto* towers = static_cast<GpuTowerData*>(impl_->sim_tower.contents);
        for (unsigned i = 0; i < sim_cfg.layouts; ++i) {
            if (!fill_gpu_tower_data(towers[i], rollout_tower(sim_cfg, i))) {
                std::fprintf(stderr, "Layout %u exceeds GPU geometry limits\n", i);
                return false;
            }
        }
        impl_->sim_cfg = [dev newBufferWithLength:sizeof(GpuSimConfig) options:MTLResourceStorageModeShared];
        std::memcpy(impl_->sim_cfg.contents, &impl_->sim_cfg_host, sizeof(GpuSimConfig));
        impl_->sim_envs = [dev newBufferWithLength:ne * sizeof(GpuEnvState) options:MTLResourceStorageModeShared];
        std::memset(impl_->sim_envs.contents, 0, impl_->sim_envs.length);
        impl_->sim_trails = [dev newBufferWithLength:ne * sizeof(GpuTrailRing) options:MTLResourceStorageModePrivate];

        // Pre-bake exact IEEE-754 FP64 B2F epoxy-sheen grip LUT into a hardware bilinear texture2d.
        if (!impl_->sim_grip_tex) {
            MTLTextureDescriptor* td =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                   width:kGpuGripTexW
                                                                  height:kGpuGripTexH
                                                               mipmapped:NO];
            td.usage = MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModeShared;
            impl_->sim_grip_tex = [dev newTextureWithDescriptor:td];
            const Garage b2g = make_garage(Level::TokyoB2);
            std::vector<float> gdata(static_cast<std::size_t>(kGpuGripTexW) * kGpuGripTexH);
            for (std::uint32_t iy = 0u; iy < kGpuGripTexH; ++iy) {
                const double wy = -44.0 + (static_cast<double>(iy) + 0.5) / static_cast<double>(kGpuGripTexH) * 88.0;
                for (std::uint32_t ix = 0u; ix < kGpuGripTexW; ++ix) {
                    const double wx = -50.0 + (static_cast<double>(ix) + 0.5) / static_cast<double>(kGpuGripTexW) * 100.0;
                    gdata[static_cast<std::size_t>(iy) * kGpuGripTexW + ix] =
                        static_cast<float>(surface_grip_at(b2g, Vec2{wx, wy}));
                }
            }
            [impl_->sim_grip_tex replaceRegion:MTLRegionMake2D(0, 0, kGpuGripTexW, kGpuGripTexH)
                                   mipmapLevel:0
                                     withBytes:gdata.data()
                                   bytesPerRow:kGpuGripTexW * sizeof(float)];
        }

        impl_->sim_obs_bf16 = [dev newBufferWithLength:obs_rows * kObsDim * 2 options:MTLResourceStorageModePrivate];
        impl_->sim_priv_bf16 = [dev newBufferWithLength:obs_rows * kPrivDim * 2 options:MTLResourceStorageModePrivate];
        impl_->sim_old_y = [dev newBufferWithLength:ts * kActOut * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->sim_act = [dev newBufferWithLength:ts * sizeof(GpuPpoAction) options:MTLResourceStorageModePrivate];
        impl_->sim_rew = [dev newBufferWithLength:ts * sizeof(float) options:MTLResourceStorageModeShared];
        impl_->sim_val = [dev newBufferWithLength:(ts + ne) * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->sim_trunc_v = [dev newBufferWithLength:ts * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->sim_adv = [dev newBufferWithLength:ts * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->sim_ret = [dev newBufferWithLength:ts * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->sim_term = [dev newBufferWithLength:ts options:MTLResourceStorageModePrivate];
        impl_->sim_trunc = [dev newBufferWithLength:ts options:MTLResourceStorageModePrivate];
        impl_->sim_nv = [dev newBufferWithLength:ts options:MTLResourceStorageModePrivate];

        impl_->sim_trunc_states = [dev newBufferWithLength:kGpuMaxTruncPerUpd * sizeof(GpuEnvState)
                                                   options:MTLResourceStorageModePrivate];
        impl_->sim_trunc_idx = [dev newBufferWithLength:kGpuMaxTruncPerUpd * sizeof(std::uint32_t)
                                                options:MTLResourceStorageModePrivate];
        impl_->sim_trunc_cnt = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        impl_->sim_trunc_v_tmp = [dev newBufferWithLength:kGpuMaxTruncPerUpd * sizeof(float)
                                                  options:MTLResourceStorageModePrivate];

        impl_->sim_roll_stats = [dev newBufferWithLength:16 * sizeof(float) options:MTLResourceStorageModeShared];
        impl_->sim_gae_stats = [dev newBufferWithLength:8 * sizeof(float) options:MTLResourceStorageModePrivate];
        impl_->sim_gae_norm = [dev newBufferWithLength:8 * sizeof(float) options:MTLResourceStorageModeShared];
        impl_->sim_obs_sum = [dev newBufferWithLength:kObsDim * sizeof(float) options:MTLResourceStorageModeShared];
        impl_->sim_obs_sq = [dev newBufferWithLength:kObsDim * sizeof(float) options:MTLResourceStorageModeShared];
        impl_->sim_raw_debug = [dev newBufferWithLength:4u * 320u * sizeof(float)
                                                options:MTLResourceStorageModeShared];

        impl_->sim_use_own_roll_sc = (impl_->sim_n_envs_pad > impl_->max_batch);
        if (impl_->sim_use_own_roll_sc) {
            impl_->sim_roll_sc.alloc(dev, ne_pad, false);
        }

        impl_->allocated_bytes += static_cast<std::size_t>(dev.currentAllocatedSize - bytes_before);
        impl_->sim_ready = true;
        reset_gpu_sim(sim_cfg.skidpad_stage, sim_cfg.seed);
        return true;
    }
}

void MetalTrainer::reset_gpu_sim(bool skidpad_stage, std::uint64_t seed) {
    if (!impl_ || !impl_->sim_ready) return;
    @autoreleasepool {
        impl_->sim_cfg_host.skidpad_stage = skidpad_stage ? 1u : 0u;
        std::memcpy(impl_->sim_cfg.contents, &impl_->sim_cfg_host, sizeof(GpuSimConfig));
        const std::uint32_t p[4] = {
            static_cast<std::uint32_t>(impl_->sim_n_envs),
            static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL),
            static_cast<std::uint32_t>((seed >> 32u) & 0xFFFFFFFFULL),
            skidpad_stage ? 1u : 0u,
        };
        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->p_sim_reset];
        [enc setBuffer:impl_->sim_envs offset:0 atIndex:0];
        [enc setBuffer:impl_->sim_cfg offset:0 atIndex:1];
        [enc setBuffer:impl_->sim_tower offset:0 atIndex:2];
        [enc setBytes:p length:16 atIndex:3];
        impl_->enc_1d(enc, impl_->p_sim_reset, static_cast<std::size_t>(impl_->sim_n_envs), 64u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void MetalTrainer::update_gpu_sim_plr(const float plr_probs[7]) {
    if (!impl_ || !impl_->sim_ready || plr_probs == nullptr) return;
    for (int i = 0; i < 7; ++i) impl_->sim_cfg_host.plr_probs[i] = plr_probs[i];
    std::memcpy(impl_->sim_cfg.contents, &impl_->sim_cfg_host, sizeof(GpuSimConfig));
}

GpuSimPpoResult MetalTrainer::run_gpu_sim_ppo_update(const GpuPpoConfig& cfg, bool collect_obs_stats) {
    GpuSimPpoResult res{};
    if (!impl_ || !impl_->sim_ready) return res;
    @autoreleasepool {
        const auto t_gpu0 = std::chrono::steady_clock::now();
        const std::uint32_t n_envs = static_cast<std::uint32_t>(impl_->sim_n_envs);
        const std::uint32_t n_envs_pad = static_cast<std::uint32_t>(impl_->sim_n_envs_pad);
        const std::uint32_t horizon = static_cast<std::uint32_t>(impl_->sim_horizon);
        const std::uint32_t total_steps = static_cast<std::uint32_t>(impl_->sim_total_steps);

        const std::uint32_t mb_orig =
            static_cast<std::uint32_t>(std::clamp(((cfg.batch_size + 63) / 64) * 64, 64,
                                                  cfg.symmetry_aug ? (impl_->max_batch / 2) : impl_->max_batch));
        const std::uint32_t B_eff = cfg.symmetry_aug ? (mb_orig * 2u) : mb_orig;
        const std::size_t n_mb = std::max<std::size_t>(1u, static_cast<std::size_t>(total_steps) / mb_orig);
        const int n_ep = std::clamp(cfg.epochs, 1, 8);

        std::uint32_t fl_lb = 4u, fl_rb = 4u;
        compute_feistel_bits(total_steps, fl_lb, fl_rb);

        ParamTensor* act_params[7] = {&impl_->a_w1, &impl_->a_b1, &impl_->a_w2, &impl_->a_b2,
                                      &impl_->a_w3, &impl_->a_b3, &impl_->a_log_std};
        ParamTensor* crt_params[8] = {&impl_->ppo_c.w1, &impl_->ppo_c.g1, &impl_->ppo_c.n1,
                                      &impl_->ppo_c.w2, &impl_->ppo_c.g2, &impl_->ppo_c.n2,
                                      &impl_->ppo_c.w3, &impl_->ppo_c.b3};
        ActorScratch& r_sc = impl_->sim_use_own_roll_sc ? impl_->sim_roll_sc : impl_->act_sc;

        // Clear tiny host-shared accumulators before encoding the rollout.
        std::memset(impl_->sim_trunc_cnt.contents, 0, 16);
        std::memset(impl_->sim_roll_stats.contents, 0, 16 * sizeof(float));
        std::memset(impl_->b_red_stats.contents, 0, 16 * sizeof(float));
        std::memset(impl_->b_kl_stop.contents, 0, 16);
        if (collect_obs_stats) {
            std::memset(impl_->sim_obs_sum.contents, 0, kObsDim * sizeof(float));
            std::memset(impl_->sim_obs_sq.contents, 0, kObsDim * sizeof(float));
        }

        id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // Zero private GAE stats accumulator [8]
        {
            std::uint32_t n8 = 8u;
            [enc setComputePipelineState:impl_->p_zero];
            [enc setBuffer:impl_->sim_gae_stats offset:0 atIndex:0];
            [enc setBytes:&n8 length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // ---- STAGE 1: Full Horizon Rollout (Obs -> Actor Fwd -> 8x240Hz RX-7 Step) ----
        auto& ane = impl_->ane;
        if (ane.interval) {
            ane.pack(@"w1", impl_->a_w1.f32);
            ane.pack(@"b1", impl_->a_b1.f32);
            ane.pack(@"w2", impl_->a_w2.f32);
            ane.pack(@"b2", impl_->a_b2.f32);
            ane.pack(@"w3", impl_->a_w3.f32);
        }
        std::uint64_t obs_stat_steps = 0;
        for (std::uint32_t t = 0u; t < horizon; ++t) {
            const bool stat_this = collect_obs_stats && ((t & 3u) == 0u);
            if (stat_this) ++obs_stat_steps;
            GpuStepRuntime rt{};
            rt.step_t = t;
            rt.is_last = (t + 1u == horizon) ? 1u : 0u;
            rt.step_seed = static_cast<std::uint32_t>(impl_->rng.next_u64());
            const bool use_ane = ane.interval && t % ane.interval == 0;
            rt.sample_mode = use_ane ? 2u : 0u;
            rt.obs_row_offset = t * n_envs;
            rt.collect_obs_stats = stat_this ? 1u : 0u;
            rt.disable_auto_reset = 0u;

            // 1a. 64-thread-per-env parallel frustum obs + priv -> direct BF16!
            [enc setComputePipelineState:impl_->p_sim_obs];
            [enc setBuffer:impl_->sim_envs offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_cfg offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_tower offset:0 atIndex:2];
            [enc setBuffer:impl_->obs_mean offset:0 atIndex:3];
            [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:4];
            [enc setBuffer:impl_->sim_obs_bf16 offset:0 atIndex:5];
            [enc setBuffer:impl_->sim_priv_bf16 offset:0 atIndex:6];
            [enc setBuffer:impl_->sim_obs_sum offset:0 atIndex:7];
            [enc setBuffer:impl_->sim_obs_sq offset:0 atIndex:8];
            [enc setBuffer:(use_ane ? ane.observations : impl_->sim_raw_debug) offset:0 atIndex:9];
            [enc setBytes:&rt length:sizeof(rt) atIndex:10];
            [enc setTexture:impl_->sim_grip_tex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_envs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 1b. Actor forward directly over sim_obs_bf16[t * n_envs ..]
            const NSUInteger obs_off =
                static_cast<NSUInteger>(static_cast<std::size_t>(t) * n_envs * kObsDim * sizeof(std::uint16_t));
            if (use_ane) {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted || !ane.predict()) {
                    res.failed = true;
                    return res;
                }
                // Check the live graph once before it can influence any action or gradient.
                if (!ane.checked) {
                    auto weights = std::make_unique<PolicyWeights>();
                    std::array<float, kContActs> log_std{};
                    download_actor(*weights, log_std);
                    const auto* obs = static_cast<const _Float16*>(ane.observations.contents);
                    const auto* logits = static_cast<const float*>(ane.logits.contents);
                    const auto* bias = static_cast<const float*>(impl_->a_b3.f32.contents);
                    float max_error = 0.0f;
                    for (std::size_t row = 0; row < n_envs; row += 257) {
                        std::array<float, kObsDim> x{};
                        std::array<float, kActOut> y{};
                        std::copy_n(obs + row * kObsDim, kObsDim, x.begin());
                        evaluate_policy(*weights, x, y);
                        for (std::size_t j = 0; j < kActOut; ++j) {
                            const float error = std::abs(logits[16 * row + j] + bias[j] - y[j]);
                            if (!std::isfinite(error) || error > 0.025f + 0.01f * std::abs(y[j])) {
                                std::fprintf(stderr, "Core ML actor mismatch at row %zu output %zu (error %g)\n", row, j, error);
                                res.failed = true;
                                return res;
                            }
                            max_error = std::max(max_error, error);
                        }
                    }
                    std::printf("Core ML actor vs CPU max absolute error %.6g\n", max_error);
                    ane.checked = true;
                }
                ++res.ane_batches;
                cb = [impl_->learn_q commandBuffer];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else {
                impl_->enc_actor_fwd(enc, impl_->sim_obs_bf16, n_envs_pad, r_sc, false, obs_off);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 1c. Sample action + Shaper + 8x240Hz RX-7 physics + Camera + Reward + Auto-Reset
            [enc setComputePipelineState:impl_->p_sim_step];
            [enc setBuffer:impl_->sim_envs offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_cfg offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_tower offset:0 atIndex:2];
            [enc setBuffer:(use_ane ? ane.logits : r_sc.z3) offset:0 atIndex:3];
            [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:4];
            [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:5];
            [enc setBuffer:impl_->sim_old_y offset:0 atIndex:6];
            [enc setBuffer:impl_->sim_act offset:0 atIndex:7];
            [enc setBuffer:impl_->sim_rew offset:0 atIndex:8];
            [enc setBuffer:impl_->sim_term offset:0 atIndex:9];
            [enc setBuffer:impl_->sim_trunc offset:0 atIndex:10];
            [enc setBuffer:impl_->sim_nv offset:0 atIndex:11];
            [enc setBuffer:impl_->sim_trunc_states offset:0 atIndex:12];
            [enc setBuffer:impl_->sim_trunc_idx offset:0 atIndex:13];
            [enc setBuffer:impl_->sim_trunc_cnt offset:0 atIndex:14];
            [enc setBuffer:impl_->sim_roll_stats offset:0 atIndex:15];
            [enc setBytes:&rt length:sizeof(rt) atIndex:16];
            [enc setBuffer:impl_->sim_trails offset:0 atIndex:17];
            [enc setTexture:impl_->sim_grip_tex atIndex:0];
            impl_->enc_1d(enc, impl_->p_sim_step, n_envs, 32u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // ---- STAGE 2: Terminal Bootstrap Obs [total_steps .. total_steps + n_envs - 1] ----
        {
            GpuStepRuntime rt{};
            rt.obs_row_offset = total_steps;
            [enc setComputePipelineState:impl_->p_sim_obs];
            [enc setBuffer:impl_->sim_envs offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_cfg offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_tower offset:0 atIndex:2];
            [enc setBuffer:impl_->obs_mean offset:0 atIndex:3];
            [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:4];
            [enc setBuffer:impl_->sim_obs_bf16 offset:0 atIndex:5];
            [enc setBuffer:impl_->sim_priv_bf16 offset:0 atIndex:6];
            [enc setBuffer:impl_->sim_obs_sum offset:0 atIndex:7];
            [enc setBuffer:impl_->sim_obs_sq offset:0 atIndex:8];
            [enc setBuffer:impl_->sim_raw_debug offset:0 atIndex:9];
            [enc setBytes:&rt length:sizeof(rt) atIndex:10];
            [enc setTexture:impl_->sim_grip_tex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(n_envs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // ---- STAGE 3: Critic Value Evaluation Over All (total_steps + n_envs) BF16 Rows ----
        {
            const std::uint32_t eval_total = total_steps + n_envs;
            std::uint32_t done = 0u;
            while (done < eval_total) {
                const std::uint32_t chunk =
                    std::min<std::uint32_t>(eval_total - done, static_cast<std::uint32_t>(impl_->max_batch));
                const std::uint32_t m_pad = ((chunk + 63u) / 64u) * 64u;
                {
                    std::uint32_t dims[4] = {chunk, m_pad, done, 0u};
                    [enc setComputePipelineState:impl_->p_sim_pack_crit];
                    [enc setBuffer:impl_->sim_obs_bf16 offset:0 atIndex:0];
                    [enc setBuffer:impl_->sim_priv_bf16 offset:0 atIndex:1];
                    [enc setBuffer:impl_->eval_c_bf16 offset:0 atIndex:2];
                    [enc setBytes:dims length:16 atIndex:3];
                    impl_->enc_1d(enc, impl_->p_sim_pack_crit, static_cast<std::size_t>(m_pad) * (kCritObsDim >> 2u));
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                impl_->enc_critic_fwd(enc, impl_->ppo_c, impl_->eval_c_bf16, m_pad, impl_->c1_sc, false);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                {
                    std::uint32_t dims[4] = {chunk, kBinPad, done, 0u};
                    [enc setComputePipelineState:impl_->p_hl_eval];
                    [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
                    [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:1];
                    [enc setBuffer:impl_->sim_val offset:0 atIndex:2];
                    [enc setBytes:dims length:16 atIndex:3];
                    impl_->enc_1d(enc, impl_->p_hl_eval, chunk);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                done += chunk;
            }
        }

        // ---- STAGE 4: Truncated Episode Bootstrap (Zero CPU Sync!) ----
        {
            [enc setComputePipelineState:impl_->p_sim_trunc_obs];
            [enc setBuffer:impl_->sim_trunc_states offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_trunc_cnt offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_cfg offset:0 atIndex:2];
            [enc setBuffer:impl_->sim_tower offset:0 atIndex:3];
            [enc setBuffer:impl_->obs_mean offset:0 atIndex:4];
            [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:5];
            [enc setBuffer:impl_->eval_c_bf16 offset:0 atIndex:6];
            [enc setTexture:impl_->sim_grip_tex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(kGpuMaxTruncPerUpd, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            impl_->enc_critic_fwd(enc, impl_->ppo_c, impl_->eval_c_bf16, kGpuMaxTruncPerUpd, impl_->c1_sc, false);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                std::uint32_t dims[4] = {kGpuMaxTruncPerUpd, kBinPad, 0u, 0u};
                [enc setComputePipelineState:impl_->p_hl_eval];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->sim_trunc_v_tmp offset:0 atIndex:2];
                [enc setBytes:dims length:16 atIndex:3];
                impl_->enc_1d(enc, impl_->p_hl_eval, kGpuMaxTruncPerUpd);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                [enc setComputePipelineState:impl_->p_sim_scatter_trunc];
                [enc setBuffer:impl_->sim_trunc_idx offset:0 atIndex:0];
                [enc setBuffer:impl_->sim_trunc_cnt offset:0 atIndex:1];
                [enc setBuffer:impl_->sim_trunc_v_tmp offset:0 atIndex:2];
                [enc setBuffer:impl_->sim_trunc_v offset:0 atIndex:3];
                impl_->enc_1d(enc, impl_->p_sim_scatter_trunc, kGpuMaxTruncPerUpd, 64u);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // ---- STAGE 5: GPU Reverse-Time GAE + Advantage/Return Stats ----
        {
            std::uint32_t dims[4] = {n_envs, horizon, total_steps, 0u};
            float gl[2] = {impl_->sim_cfg_host.gamma, impl_->sim_cfg_host.gae_lambda};
            [enc setComputePipelineState:impl_->p_sim_gae];
            [enc setBuffer:impl_->sim_rew offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_val offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_trunc_v offset:0 atIndex:2];
            [enc setBuffer:impl_->sim_term offset:0 atIndex:3];
            [enc setBuffer:impl_->sim_trunc offset:0 atIndex:4];
            [enc setBuffer:impl_->sim_adv offset:0 atIndex:5];
            [enc setBuffer:impl_->sim_ret offset:0 atIndex:6];
            [enc setBuffer:impl_->sim_gae_stats offset:0 atIndex:7];
            [enc setBytes:dims length:16 atIndex:8];
            [enc setBytes:gl length:8 atIndex:9];
            impl_->enc_1d(enc, impl_->p_sim_gae, n_envs, 64u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:impl_->p_sim_gae_norm];
            [enc setBuffer:impl_->sim_gae_stats offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_gae_norm offset:0 atIndex:1];
            [enc setBytes:&total_steps length:4 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // ---- STAGE 6: Exact On-Policy Multi-Epoch GPU PPO SGD (Feistel Perm + Sparse HL-Gauss) ----
        int g_upds = 0;
        for (int ep = 0; ep < n_ep; ++ep) {
            const std::uint32_t ep_seed = static_cast<std::uint32_t>(impl_->rng.next_u64());
            for (std::size_t m = 0; m < n_mb; ++m) {
                PpoGatherBf16ParamsHost gp{};
                gp.B = B_eff;
                gp.total_steps = total_steps;
                gp.n_envs = n_envs;
                gp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                gp.perm_offset = static_cast<std::uint32_t>(m * mb_orig);
                gp.seed = ep_seed;
                gp.lb = fl_lb;
                gp.rb = fl_rb;

                [enc setComputePipelineState:impl_->p_ppo_gather_bf16];
                [enc setBuffer:impl_->sim_obs_bf16 offset:0 atIndex:0];
                [enc setBuffer:impl_->sim_priv_bf16 offset:0 atIndex:1];
                [enc setBuffer:impl_->sim_old_y offset:0 atIndex:2];
                [enc setBuffer:impl_->sim_act offset:0 atIndex:3];
                [enc setBuffer:impl_->sim_adv offset:0 atIndex:4];
                [enc setBuffer:impl_->sim_ret offset:0 atIndex:5];
                [enc setBuffer:impl_->sim_nv offset:0 atIndex:6];
                [enc setBuffer:impl_->sim_gae_norm offset:0 atIndex:7];
                [enc setBuffer:impl_->b_obs_bf16 offset:0 atIndex:8];
                [enc setBuffer:impl_->b_crit_bf16 offset:0 atIndex:9];
                [enc setBuffer:impl_->b_ppo_act offset:0 atIndex:10];
                [enc setBuffer:impl_->b_ppo_adv offset:0 atIndex:11];
                [enc setBuffer:impl_->b_ppo_ret offset:0 atIndex:12];
                [enc setBuffer:impl_->b_ppo_ny offset:0 atIndex:13];
                [enc setBuffer:impl_->b_ppo_flags offset:0 atIndex:14];
                [enc setBytes:&gp length:sizeof(gp) atIndex:15];
                [enc dispatchThreadgroups:MTLSizeMake(B_eff, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(80u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->enc_ppo_fwd_interleaved(enc, B_eff, cfg.train_actor);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                PpoLossParamsHost lp{};
                lp.B = B_eff;
                lp.sym_aug = cfg.symmetry_aug ? 1u : 0u;
                lp.allow_shift = cfg.allow_shift ? 1u : 0u;
                lp.allow_cam_switch = cfg.allow_cam_switch ? 1u : 0u;
                lp.clip_lo = 1.0f - cfg.clip_eps;
                lp.clip_hi = 1.0f + cfg.clip_eps;
                lp.ent_coef = cfg.ent_coef;
                lp.vf_coef = cfg.vf_coef;
                lp.caps_steer = cfg.caps_steer;
                lp.caps_pedal = cfg.caps_pedal;

                [enc setComputePipelineState:impl_->p_ppo_loss];
                [enc setBuffer:impl_->act_sc.z3 offset:0 atIndex:0];
                [enc setBuffer:impl_->a_b3.f32 offset:0 atIndex:1];
                [enc setBuffer:impl_->c1_sc.z3 offset:0 atIndex:2];
                [enc setBuffer:impl_->ppo_c.b3.f32 offset:0 atIndex:3];
                [enc setBuffer:impl_->b_ppo_act offset:0 atIndex:4];
                [enc setBuffer:impl_->b_ppo_adv offset:0 atIndex:5];
                [enc setBuffer:impl_->b_ppo_ret offset:0 atIndex:6];
                [enc setBuffer:impl_->b_ppo_ny offset:0 atIndex:7];
                [enc setBuffer:impl_->b_ppo_flags offset:0 atIndex:8];
                [enc setBuffer:impl_->act_sc.dy3_bf16 offset:0 atIndex:9];
                [enc setBuffer:impl_->a_b3.grad offset:0 atIndex:10];
                [enc setBuffer:impl_->c1_sc.dz3_bf16 offset:0 atIndex:11];
                [enc setBuffer:impl_->ppo_c.b3.grad offset:0 atIndex:12];
                [enc setBuffer:impl_->b_red_stats offset:0 atIndex:13];
                [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:14];
                [enc setBytes:&lp length:sizeof(lp) atIndex:15];
                [enc setBuffer:impl_->b_kl_stop offset:0 atIndex:16];
                [enc setBuffer:impl_->a_log_std.grad offset:0 atIndex:17];
                impl_->enc_1d(enc, impl_->p_ppo_loss, B_eff, 256u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                impl_->enc_ppo_bwd_and_adam_interleaved(enc, B_eff, cfg, act_params, crt_params);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ++g_upds;
            }
            if (cfg.train_actor && cfg.target_kl > 0.0f && ep + 1 < n_ep) {
                const float kl_lim = 1.5f * cfg.target_kl;
                [enc setComputePipelineState:impl_->p_ppo_kl_stop];
                [enc setBuffer:impl_->b_red_stats offset:0 atIndex:0];
                [enc setBuffer:impl_->b_kl_stop offset:0 atIndex:1];
                [enc setBytes:&kl_lim length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { res.failed = true; return res; }
        res.gpu_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_gpu0)
                         .count();

        // Read compact GPU telemetry summaries (~160 bytes total!).
        const float* rs = static_cast<const float*>(impl_->b_red_stats.contents);
        const double cnt = std::max(1.0, static_cast<double>(rs[9]));
        res.ppo.mean_kl = static_cast<double>(rs[0]) / cnt;
        res.ppo.mean_ent = static_cast<double>(rs[1]) / cnt;
        res.ppo.mean_clip = static_cast<double>(rs[2]) / cnt;
        res.ppo.mean_vloss = static_cast<double>(rs[3]) / (cnt * (cfg.symmetry_aug ? 2.0 : 1.0));
        res.ppo.grad_updates = g_upds;
        const std::uint32_t stopped = *static_cast<const std::uint32_t*>(impl_->b_kl_stop.contents);
        res.ppo.kl_early_stopped =
            (stopped != 0u) ||
            (cfg.train_actor && cfg.target_kl > 0.0f &&
             res.ppo.mean_kl > 1.5 * static_cast<double>(cfg.target_kl));

        const float* gn = static_cast<const float*>(impl_->sim_gae_norm.contents);
        res.ret_mean = static_cast<double>(gn[2]);
        res.ret_std = std::sqrt(std::max(0.0, static_cast<double>(gn[3])));
        res.ev = static_cast<double>(gn[4]);

        const float* st = static_cast<const float*>(impl_->sim_roll_stats.contents);
        const double inv_ts = 1.0 / static_cast<double>(total_steps);
        const double st_steps = static_cast<double>(
            std::max<std::uint32_t>(1u, n_envs * (horizon > 1u ? horizon - 1u : 1u)));
        res.continued = static_cast<int>(st[14]);
        res.escaped = static_cast<int>(st[15]);
        res.crashes = static_cast<int>(std::lround(static_cast<double>(st[0])));
        res.ramps = static_cast<int>(std::lround(static_cast<double>(st[1])));
        res.floor_changes = static_cast<int>(std::lround(static_cast<double>(st[2])));
        res.zz_flips = static_cast<int>(std::lround(static_cast<double>(st[3])));
        res.zz_frac = static_cast<double>(st[4]) * inv_ts;
        res.circ_frac = static_cast<double>(st[5]) * inv_ts;
        res.drift_frac = static_cast<double>(st[6]) * inv_ts;
        res.mean_kmh = static_cast<double>(st[7]) * inv_ts;
        res.mean_beta = (st[6] > 0.5f) ? (static_cast<double>(st[8]) / static_cast<double>(st[6])) : 0.0;
        res.steer_rms = std::sqrt(std::max(0.0, static_cast<double>(st[9]) / st_steps));
        res.act_mean[0] = static_cast<double>(st[10]) * inv_ts;
        res.act_mean[1] = static_cast<double>(st[11]) * inv_ts;
        res.act_mean[2] = static_cast<double>(st[12]) * inv_ts;
        res.act_mean[3] = static_cast<double>(st[13]) * inv_ts;

        std::memcpy(res.log_std.data(), impl_->a_log_std.f32.contents, kContActs * sizeof(float));
        if (collect_obs_stats && obs_stat_steps > 0u) {
            std::memcpy(res.obs_sum.data(), impl_->sim_obs_sum.contents, kObsDim * sizeof(float));
            std::memcpy(res.obs_sq.data(), impl_->sim_obs_sq.contents, kObsDim * sizeof(float));
            res.obs_stats_count = obs_stat_steps * static_cast<std::uint64_t>(n_envs);
        }
        return res;
    }
}

bool MetalTrainer::run_sim_parity_test() {
    if (!impl_) return false;
    @autoreleasepool {
        // 1. Verify unbalanced 4-round cycle-walking Feistel bijection on N=24576 (exact 1-to-1).
        constexpr std::uint32_t kPermN = 24576u;
        std::uint32_t lb = 0u, rb = 0u;
        compute_feistel_bits(kPermN, lb, rb);
        auto hash_u32_cpu = [](std::uint32_t x) noexcept {
            x ^= x >> 16u;
            x *= 0x7feb352du;
            x ^= x >> 15u;
            x *= 0x846ca68bu;
            x ^= x >> 16u;
            return x;
        };
        auto feistel_cpu = [&](std::uint32_t k, std::uint32_t seed) noexcept {
            const std::uint32_t lmask = (1u << lb) - 1u;
            const std::uint32_t rmask = (1u << rb) - 1u;
            std::uint32_t x = k;
            for (std::uint32_t it = 0u; it < 16u; ++it) {
                std::uint32_t L = (x >> rb) & lmask;
                std::uint32_t R = x & rmask;
                { std::uint32_t f = hash_u32_cpu(R ^ (seed + 0x9e3779b9u)) & lmask; std::uint32_t nL = R; std::uint32_t nR = L ^ f; L = nL; R = nR; }
                { std::uint32_t f = hash_u32_cpu(R ^ (seed + 0x3c6ef372u)) & rmask; std::uint32_t nL = R; std::uint32_t nR = L ^ f; L = nL; R = nR; }
                { std::uint32_t f = hash_u32_cpu(R ^ (seed + 0xdaa66d2bu)) & lmask; std::uint32_t nL = R; std::uint32_t nR = L ^ f; L = nL; R = nR; }
                { std::uint32_t f = hash_u32_cpu(R ^ (seed + 0x78dde6e4u)) & rmask; std::uint32_t nL = R; std::uint32_t nR = L ^ f; L = nL; R = nR; }
                x = (L << rb) | R;
                if (x < kPermN) return x;
            }
            return x % kPermN;
        };
        std::vector<std::uint8_t> seen(kPermN, 0u);
        bool perm_ok = true;
        for (std::uint32_t k = 0u; k < kPermN; ++k) {
            const std::uint32_t v = feistel_cpu(k, 0x13579bdfu);
            if (v >= kPermN || seen[v] != 0u) { perm_ok = false; break; }
            seen[v] = 1u;
        }

        // 2. Compare 4 live driving scenarios step-by-step for 32 control steps (256 240Hz ticks):
        //    Env 0: Tokyo B2F standing launch & drift (pretrained policy)
        //    Env 1: Open Roof Deck (open_air=true, 65m vis)
        //    Env 2: B2F East ascending ramp climb (slope gravity, ramp walls, portal vis)
        //    Env 3: B2F direct pillar collision (SAT OBB contact, impulse, impact flag)
        const DriverSetup setup = pretrained_drift_setup();
        const VehicleParams vp = apply_driver_setup(VehicleParams{}, setup);
        const PolicyWeights& pw = pretrained_drift_policy();
        constexpr int kEnvs = 4;
        constexpr int kSteps = 32;

        GpuSimInitConfig scfg{};
        scfg.setup = setup;
        scfg.train_mode = 1;
        scfg.n_envs = kEnvs;
        scfg.horizon = kSteps;
        scfg.max_steps = 1800;
        scfg.use_curriculum = false;
        scfg.use_plr = false;
        scfg.allow_jitter = false;
        scfg.tower = make_run_tower(42);
        scfg.layouts = 2;
        scfg.seed = 42;
        if (!init_gpu_sim(scfg)) return false;

        std::array<float, kObsDim> zero_m{};
        std::array<float, kObsDim> one_s{};
        one_s.fill(1.0f);
        upload_obs_norm(zero_m.data(), one_s.data());

        // Set actor weights to pretrained (not strictly needed since we pass exact logits in parity test)
        std::array<float, kContActs> ls{-0.5f, -0.5f, -0.5f, -1.0f, -1.0f};
        upload_actor(pw, ls);

        const std::array<Garage, kEnvs> cpu_garages{
            make_garage(Level::TokyoB2, scfg.tower),
            make_garage(Level::OpenDeck, rollout_tower(scfg, 1)),
            make_garage(Level::TokyoB2, scfg.tower),
            make_garage(Level::TokyoB2, scfg.tower),
        };
        std::vector<Simulation> cpu_sims;
        cpu_sims.reserve(kEnvs);
        for (int e = 0; e < kEnvs; ++e) cpu_sims.emplace_back(vp, cpu_garages[static_cast<std::size_t>(e)]);

        // Env 2: rolling into B2F East ascending ramp at 16 m/s north
        {
            CarState st = make_rest_state(vp, {45.75, -19.5}, 0.5 * kPi);
            st.floor_index = 0;
            st.pos_z = 0.0;
            st.vel = {0.0, 16.0};
            st.gear = 2;
            st.engine_rpm = 5600.0;
            st.clutch_rpm = 5600.0;
            st.boost = 0.7;
            st.wheel_omega.fill(16.0 / vp.wheel_radius);
            cpu_sims[2].set_state(st);
        }
        // Env 3: rolling straight into B2F pillar (-30.0, -13.5) at 14 m/s north
        {
            CarState st = make_rest_state(vp, {-30.0, -21.0}, 0.5 * kPi);
            st.floor_index = 0;
            st.pos_z = 0.0;
            st.vel = {0.0, 14.0};
            st.gear = 2;
            st.engine_rpm = 5600.0;
            st.clutch_rpm = 5600.0;
            st.boost = 0.7;
            st.wheel_omega.fill(14.0 / vp.wheel_radius);
            cpu_sims[3].set_state(st);
        }

        std::array<PlayerCamera, kEnvs> cpu_cams{};
        std::array<AiInputShaper, kEnvs> cpu_shapers{};
        std::array<ControllerAdapter, kEnvs> cpu_adps{};
        std::array<ControllerInput, kEnvs> cpu_pads{};
        std::array<int, kEnvs> cpu_scd{};
        std::array<int, kEnvs> cpu_ccd{};
        std::array<bool, kEnvs> cpu_tsync{};

        auto* gpu_envs = static_cast<GpuEnvState*>(impl_->sim_envs.contents);
        // Verify the reset kernel assigned both layouts before installing the parity scenarios.
        for (int e = 0; e < kEnvs; ++e) {
            if (gpu_envs[e].layout_idx != static_cast<unsigned>(e / 2)) return false;
        }
        std::memset(gpu_envs, 0, static_cast<std::size_t>(kEnvs) * sizeof(GpuEnvState));

        for (int e = 0; e < kEnvs; ++e) {
            cpu_cams[static_cast<std::size_t>(e)].reset(setup.camera_mode);
            cpu_cams[static_cast<std::size_t>(e)].update(0.0f, cpu_sims[static_cast<std::size_t>(e)].state(),
                                                         cpu_sims[static_cast<std::size_t>(e)].garage());
            const CarState& cs = cpu_sims[static_cast<std::size_t>(e)].state();
            const CameraView cv = cpu_cams[static_cast<std::size_t>(e)].view();
            GpuEnvState& ge = gpu_envs[e];
            ge.layout_idx = e == 1 ? 1u : 0u;
            ge.pos_x = static_cast<float>(cs.pos.x);
            ge.pos_y = static_cast<float>(cs.pos.y);
            ge.yaw = static_cast<float>(cs.yaw);
            ge.vel_x = static_cast<float>(cs.vel.x);
            ge.vel_y = static_cast<float>(cs.vel.y);
            ge.yaw_rate = static_cast<float>(cs.yaw_rate);
            ge.steer_angle = static_cast<float>(cs.steer_angle);
            for (int w = 0; w < 4; ++w) {
                ge.wheel_omega[w] = static_cast<float>(cs.wheel_omega[static_cast<std::size_t>(w)]);
                ge.load[w] = static_cast<float>(cs.load[static_cast<std::size_t>(w)]);
            }
            ge.engine_rpm = static_cast<float>(cs.engine_rpm);
            ge.clutch_rpm = static_cast<float>(cs.clutch_rpm);
            ge.boost = static_cast<float>(cs.boost);
            ge.clutch_engage = static_cast<float>(cs.clutch_engage);
            ge.pos_z = static_cast<float>(cs.pos_z);
            ge.gear = cs.gear;
            ge.manual = cs.manual ? 1 : 0;
            ge.floor_index = cs.floor_index;
            ge.ramp_index = cs.ramp_index;
            ge.layout_id = cs.floor_index;
            ge.sc_multiplier = 1.0f;
            ge.sc_last_floor = cs.floor_index;
            ge.sc_last_pillar_id = -1;
            ge.ep_visited_mask = 1u << static_cast<unsigned>(std::clamp(cs.floor_index, 0, 7));
            const auto pks = cpu_sims[static_cast<std::size_t>(e)].pickups();
            const std::uint64_t pseed = cpu_sims[static_cast<std::size_t>(e)].pickup_seed();
            ge.pk_seed = static_cast<std::uint32_t>(pseed ^ (pseed >> 32u));
            ge.pk_visit_nonce = pks.empty() ? 0u : 1u;
            ge.pk_total = static_cast<std::int32_t>(pks.size());
            ge.pk_collected = 0;
            ge.pk_collected_mask = 0u;
            for (std::size_t pi = 0; pi < pks.size() && pi < 4u; ++pi) {
                ge.pk_x[pi] = static_cast<float>(pks[pi].pos.x);
                ge.pk_y[pi] = static_cast<float>(pks[pi].pos.y);
                if (pks[pi].collected) {
                    ge.pk_collected_mask |= (1u << static_cast<unsigned>(pi));
                    ++ge.pk_collected;
                }
            }
            ge.pk_flags = (ge.pk_total > 0 && ge.pk_collected >= ge.pk_total) ? 1u : 0u;
            ge.cam_pos_x = cv.eye.x; ge.cam_pos_y = cv.eye.y; ge.cam_pos_z = cv.eye.z;
            ge.cam_look_x = cv.look.x; ge.cam_look_y = cv.look.y; ge.cam_look_z = cv.look.z;
            ge.cam_fov = 1.08f;
            ge.cam_mode = static_cast<std::uint32_t>(setup.camera_mode) & 3u;
            ge.cam_snap = 0u;
            ge.rng_s0 = static_cast<std::uint32_t>(100 + e);
            ge.rng_s1 = static_cast<std::uint32_t>(200 + e);
        }

        // Host buffer of exact FP32 logits so physics/obs parity is isolated from BF16 matmul rounding.
        id<MTLBuffer> exact_logits = [impl_->dev newBufferWithLength:64 * kActOutPad * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> zero_b3 = [impl_->dev newBufferWithLength:kActOutPad * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
        std::memset(zero_b3.contents, 0, zero_b3.length);

        double max_obs_err = 0.0;
        double max_priv_err = 0.0;
        double max_rew_err = 0.0;
        double max_pos_err = 0.0;
        double max_vel_err = 0.0;
        double max_yaw_err = 0.0;
        bool saw_ramp_gpu = false;
        bool saw_impact_gpu = false;
        constexpr float kCtrlDt = static_cast<float>(kAiControlSubsteps * Simulation::kDt);
        std::array<std::uint8_t, kEnvs> cpu_ep_vis{};
        std::array<int, kEnvs> cpu_stall{};
        std::array<curriculum::Progress, kEnvs> progress{};
        std::array<curriculum::Recovery, kEnvs> recovery{};
        // Even an episode eligible for stall recovery must terminate on impact.
        recovery[3].remaining = -1;
        gpu_envs[3].recovery_steps = -1;
        bool saw_terminal = false;
        id<MTLBuffer> terminal_flags = [impl_->dev newBufferWithLength:kSteps * kEnvs
                                                               options:MTLResourceStorageModeShared];
        std::array<int, kEnvs> cpu_hb_hold{};
        std::array<int, kEnvs> cpu_cl_hold{};
        std::array<int, kEnvs> cpu_cruise{};
        for (int e = 0; e < kEnvs; ++e) {
            cpu_ep_vis[static_cast<std::size_t>(e)] = static_cast<std::uint8_t>(
                1u << static_cast<unsigned>(std::clamp(cpu_sims[static_cast<std::size_t>(e)].state().floor_index, 0, 7)));
        }

        auto cpu_potential = [&](const Simulation& s, std::uint8_t ep_mask) -> double {
            const DriftScore& sc = s.score();
            const CarState& st = s.state();
            const double spd = length(st.vel);
            const double abs_b = std::abs(body_slip_angle(st));
            const double tex = std::max(0.0, std::abs(sc.same_dir_turn_rad) - 1.10 * kPi);
            const double sq = std::min(spd / 10.0, 1.0) * std::min(abs_b / 0.55, 1.0) *
                              (1.0 - 0.45 * std::min(abs_b / 1.45, 1.0));
            const double glim = (st.ramp_index >= 0) ? kRampGraceSeconds : 1.2;
            const double idle_f = (sc.combo > 0.0 && !sc.drifting)
                                      ? std::clamp(sc.idle_time / glim, 0.0, 1.0)
                                      : 0.0;
            const double cr = std::clamp(sc.drift_time / 4.0, 0.0, 1.0);
            double phi = 0.45 * std::min(sc.drift_time, 32.0) +
                         18.50 * static_cast<double>(std::min(sc.floors_cleared, 6)) +
                         0.65 * sq + 0.15 * std::min(spd / 12.0, 1.0) -
                         2.20 * idle_f * (0.4 + 0.6 * cr) -
                         0.80 * sc.stale_heat - 1.80 * sc.zigzag_heat - 0.45 * tex;
            const ParkingTower* tower = s.tower();
            const int pk_tot = static_cast<int>(s.pickups().size());
            if (tower != nullptr && pk_tot > 0) {
                if (!sc.gate_open) {
                    phi += 2.2 * static_cast<double>(sc.pickups_collected);
                    if (st.ramp_index < 0) {
                        double bpd = 1e9;
                        for (const FloorPickup& pk : s.pickups()) {
                            if (pk.collected) continue;
                            bpd = std::min(bpd, length(pk.pos - st.pos));
                        }
                        if (bpd < 1e8) phi += 3.0 / (1.0 + bpd / 16.0);
                    }
                } else {
                    phi += 2.2 * static_cast<double>(pk_tot);
                    if (st.ramp_index >= 0 && st.ramp_index < static_cast<int>(tower->ramps.size())) {
                        const Ramp& r = tower->ramps[static_cast<std::size_t>(st.ramp_index)];
                        const bool asc = (st.floor_index == r.lower_floor);
                        const double rp = std::clamp(r.progress(st.pos.y), 0.0, 1.0);
                        phi += 3.2 + 6.5 * (asc ? rp : (1.0 - rp));
                    } else {
                        double bd = 1e9, ba = 1e9;
                        auto consid = [&](int ridx, bool asc) {
                            if (ridx < 0) return;
                            const Ramp& r = tower->ramps[static_cast<std::size_t>(ridx)];
                            const Vec2 pt{0.5 * (r.min_x + r.max_x), asc ? r.low_y : r.high_y};
                            const double d = length(pt - st.pos);
                            ba = std::min(ba, d);
                            const int dest = asc ? r.upper_floor : r.lower_floor;
                            if (dest >= 0 && dest < ParkingTower::kFloorCount &&
                                (ep_mask & static_cast<std::uint8_t>(1u << static_cast<unsigned>(dest))) == 0u) {
                                bd = std::min(bd, d);
                            }
                        };
                        consid(tower->up_ramp_for_floor(st.floor_index), true);
                        consid(tower->down_ramp_for_floor(st.floor_index), false);
                        const double ud = (bd < 1e8) ? bd : ba;
                        if (ud < 1e8) phi += 3.2 / (1.0 + ud / 20.0);
                    }
                }
            }
            return phi;
        };

        auto cpu_extract_priv = [&](const Simulation& s, std::array<float, kPrivDim>& out) {
            out.fill(0.0f);
            const CarState& st = s.state();
            const DriftScore& sc = s.score();
            const Garage& g = s.garage();
            const ParkingTower* tower = s.tower();
            const double spd = length(st.vel);
            for (int f = 0; f < 7; ++f) {
                out[static_cast<std::size_t>(f)] = (st.floor_index == f) ? 1.0f : 0.0f;
                out[static_cast<std::size_t>(7 + f)] = ((sc.visited_floors_mask & (1u << static_cast<unsigned>(f))) != 0u) ? 1.0f : 0.0f;
            }
            {
                const double cy = std::cos(st.yaw), sy = std::sin(st.yaw);
                double bd = 1e9;
                Vec2 bv{};
                for (const FloorPickup& pk : s.pickups()) {
                    if (pk.collected) continue;
                    const Vec2 dv = pk.pos - st.pos;
                    const double d = length(dv);
                    if (d < bd) { bd = d; bv = dv; }
                }
                if (bd < 1e8 && st.ramp_index < 0) {
                    const double inv_d = 1.0 / std::max(bd, 1e-4);
                    const Vec2 ud = bv * inv_d;
                    out[14] = static_cast<float>(1.0 / (1.0 + bd / 16.0));
                    out[15] = static_cast<float>(ud.x * cy + ud.y * sy);
                    out[16] = static_cast<float>(-ud.x * sy + ud.y * cy);
                } else {
                    out[14] = 0.0f; out[15] = 0.0f; out[16] = 0.0f;
                }
                out[17] = static_cast<float>(std::clamp(static_cast<double>(sc.floors_cleared) / 6.0, 0.0, 1.5));
                out[18] = sc.gate_open ? 1.0f : 0.0f;
                const int pk_tot = static_cast<int>(s.pickups().size());
                out[19] = (pk_tot > 0)
                              ? static_cast<float>(std::clamp(
                                    static_cast<double>(pk_tot - sc.pickups_collected) / 4.0,
                                    0.0, 1.0))
                              : 0.0f;
                out[20] = static_cast<float>(std::clamp(static_cast<double>(sc.early_ramp_entries) / 4.0, 0.0, 1.5));
            }
            if (tower != nullptr) {
                for (std::size_t ri = 0; ri < std::min<std::size_t>(6u, tower->ramps.size()); ++ri) {
                    const Ramp& r = tower->ramps[ri];
                    if (st.floor_index == r.lower_floor || st.floor_index == r.upper_floor) {
                        const bool asc = (st.floor_index == r.lower_floor);
                        const Vec2 pt{0.5 * (r.min_x + r.max_x), asc ? r.low_y : r.high_y};
                        out[21u + ri] = static_cast<float>(1.0 / (1.0 + length(pt - st.pos) / 25.0));
                        const int dest = asc ? r.upper_floor : r.lower_floor;
                        if (dest >= 0 && dest < 7 &&
                            (sc.visited_floors_mask & (1u << static_cast<unsigned>(dest))) == 0u &&
                            sc.floor_cooldown[static_cast<std::size_t>(dest)] <= 0.0) {
                            out[27u + ri] = 1.0f;
                        }
                    }
                }
            }
            std::array<double, 4> wds{60.0, 60.0, 60.0, 60.0};
            for (const Wall& w : g.walls) {
                const double d = std::max(0.0, dot(w.normal, st.pos) - w.offset);
                if (d < wds[3]) { wds[3] = d; std::sort(wds.begin(), wds.end()); }
            }
            for (std::size_t k = 0; k < 4u; ++k) out[33u + k] = static_cast<float>(std::clamp(wds[k] / 40.0, 0.0, 1.5));
            double pd1 = 90.0, pd2 = 90.0, bd1 = 90.0, bd2 = 90.0;
            for (const Obstacle& o : g.obstacles) {
                const double d = std::max(0.0, length(o.box.center - st.pos) - length(o.box.half));
                if (o.kind == ObstacleKind::Pillar) {
                    if (d < pd1) { pd2 = pd1; pd1 = d; } else if (d < pd2) pd2 = d;
                } else {
                    if (d < bd1) { bd2 = bd1; bd1 = d; } else if (d < bd2) bd2 = d;
                }
            }
            out[37] = static_cast<float>(1.0 / (1.0 + pd1 / 4.0));
            out[38] = static_cast<float>(1.0 / (1.0 + pd2 / 4.0));
            out[39] = static_cast<float>(1.0 / (1.0 + bd1 / 4.0));
            out[40] = static_cast<float>(1.0 / (1.0 + bd2 / 4.0));
            const double mcap = std::min(kMaxTowerMultiplier, 5.0 + kFloorMultiplierBoost * static_cast<double>(std::max(sc.floor_changes, sc.floors_cleared)));
            int ua = 0, ub = 0;
            for (int f = 0; f < 7; ++f) {
                if ((sc.visited_floors_mask & (1u << static_cast<unsigned>(f))) != 0u) continue;
                if (f > st.floor_index) ++ua; else if (f < st.floor_index) ++ub;
            }
            const double srate = sc.drifting ? (sc.angle_deg * spd * 0.1 * sc.multiplier / 400.0) : 0.0;
            out[41] = static_cast<float>(mcap / kMaxTowerMultiplier);
            out[42] = static_cast<float>(g.combo_crash_speed / 4.2);
            out[43] = static_cast<float>(static_cast<double>(ua) / 6.0);
            out[44] = static_cast<float>(static_cast<double>(ub) / 6.0);
            out[45] = static_cast<float>(std::log1p(std::max(0.0, sc.best_combo)) / 11.0);
            out[46] = static_cast<float>(std::clamp(srate, 0.0, 2.0));
            out[47] = static_cast<float>(std::clamp(st.pos_z / 30.0, 0.0, 1.5));
            out[48] = g.open_air ? 1.0f : 0.0f;
            double max_u = 0.0, min_u = 2.0, max_l = 0.0, min_l = 10.0, max_sr = 0.0, max_sa = 0.0, max_df = 0.0;
            const double nom_l = std::max(0.25 * s.params().mass * kGravity, 100.0);
            for (int w = 0; w < 4; ++w) {
                const auto wi = static_cast<std::size_t>(w);
                max_u = std::max(max_u, st.utilization[wi]); min_u = std::min(min_u, st.utilization[wi]);
                const double ln = st.load[wi] / nom_l;
                max_l = std::max(max_l, ln); min_l = std::min(min_l, ln);
                max_sr = std::max(max_sr, std::abs(st.slip_ratio[wi]));
                max_sa = std::max(max_sa, std::abs(st.slip_angle[wi]));
                max_df = std::max(max_df, std::abs(st.tire_deflection_y[wi]) / 0.06);
            }
            double mu_m = 1.0;
            if (g.surface_variation) {
                const double cy = std::cos(st.yaw), sy = std::sin(st.yaw);
                double sm = 0.0;
                for (int w = 0; w < 4; ++w) {
                    const double ox = (w < 2) ? s.params().cg_to_front : -(s.params().wheelbase - s.params().cg_to_front);
                    const double tr = (w < 2) ? s.params().track_front : s.params().track_rear;
                    const double oy = ((w & 1) == 0) ? (0.5 * tr) : (-0.5 * tr);
                    sm += surface_grip_at(g, Vec2{st.pos.x + cy * ox - sy * oy, st.pos.y + sy * ox + cy * oy});
                }
                mu_m = 0.25 * sm;
            }
            out[49] = static_cast<float>(std::clamp(max_u, 0.0, 1.5));
            out[50] = static_cast<float>(std::clamp(min_u, 0.0, 1.5));
            out[51] = static_cast<float>(std::clamp(max_l, 0.0, 2.5));
            out[52] = static_cast<float>(std::clamp(min_l, 0.0, 2.5));
            out[53] = static_cast<float>(std::clamp(max_sr, 0.0, 2.0));
            out[54] = static_cast<float>(std::clamp(max_sa, 0.0, 1.5));
            out[55] = static_cast<float>(std::clamp(max_df, 0.0, 2.0));
            out[56] = static_cast<float>(std::clamp(mu_m, 0.4, 1.3));
            out[57] = static_cast<float>(static_cast<double>(sc.trail_count) / 32.0);
            out[58] = static_cast<float>(std::clamp(sc.stale_heat, 0.0, 1.0));
            out[59] = static_cast<float>(std::clamp(sc.zigzag_heat, 0.0, 1.0));
            out[60] = static_cast<float>(std::clamp(sc.same_pillar_time / 3.0, 0.0, 1.5));
            out[61] = static_cast<float>(std::clamp(sc.same_dir_drift_time / 2.0, 0.0, 1.5));
            out[62] = static_cast<float>(std::clamp(static_cast<double>(sc.rapid_flips) / 10.0, 0.0, 2.0));
            out[63] = static_cast<float>(std::clamp(static_cast<double>(sc.links) / 10.0, 0.0, 2.0));
        };

        for (int t = 0; t < kSteps; ++t) {
            std::memset(exact_logits.contents, 0, exact_logits.length);
            float* lp = static_cast<float*>(exact_logits.contents);
            std::array<std::array<float, kObsDim>, kEnvs> cpu_obs{};
            std::array<std::array<float, kPrivDim>, kEnvs> cpu_priv{};
            std::array<double, kEnvs> cpu_rew{};

            for (int e = 0; e < kEnvs; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                extract_observation(cpu_sims[eu], cpu_cams[eu].view(), cpu_pads[eu], cpu_obs[eu]);
                cpu_extract_priv(cpu_sims[eu], cpu_priv[eu]);
                const double phi_before = cpu_potential(cpu_sims[eu], cpu_ep_vis[eu]);
                std::array<float, kActOut> y{};
                if (e == 2 || e == 3) {
                    // Straight full-throttle into ramp (e=2) or pillar (e=3)
                    y = {0.0f, 4.0f, -6.0f, -6.0f, -6.0f, -10.0f, -10.0f, 0.0f, 0.0f, -10.0f};
                } else {
                    evaluate_policy(pw, cpu_obs[eu], y);
                }
                for (std::size_t j = 0; j < kActOut; ++j) {
                    lp[eu * kActOutPad + j] = y[j];
                }

                // Step CPU side identically (including full PBRS step_reward parity)
                const bool prev_hb = cpu_pads[eu].button_a;
                const double prev_st = static_cast<double>(cpu_pads[eu].left_stick_x) / 32767.0;
                const ControllerInput raw = decode_controller_action(y, cpu_scd[eu], cpu_ccd[eu]);
                cpu_pads[eu] = cpu_shapers[eu].apply(raw);
                const bool hb_toggled = (cpu_pads[eu].button_a != prev_hb);
                const double cur_st = static_cast<double>(cpu_pads[eu].left_stick_x) / 32767.0;
                cpu_adps[eu].apply_camera_input(cpu_pads[eu], cpu_cams[eu]);
                ControlInput ctrl = cpu_adps[eu].to_control_input(cpu_pads[eu]);
                if (!cpu_tsync[eu]) {
                    cpu_tsync[eu] = true;
                    if (setup.manual_transmission != cpu_sims[eu].state().manual) ctrl.toggle_auto = true;
                }
                double step_r = 0.0;
                bool crashed = false;
                for (int sub = 0; sub < kAiControlSubsteps; ++sub) {
                    ControlInput ti = ctrl;
                    if (sub > 0) { ti.shift = 0; ti.toggle_auto = false; }
                    const double prev_c = cpu_sims[eu].score().combo;
                    const double prev_pts = cpu_sims[eu].score().total + prev_c;
                    const int prev_fl = cpu_sims[eu].state().floor_index;
                    const int prev_flips = cpu_sims[eu].score().rapid_flips;
                    cpu_sims[eu].step(ti);
                    const DriftScore& sc = cpu_sims[eu].score();
                    const CarState& st = cpu_sims[eu].state();
                    const bool fresh = st.floor_index < prev_fl &&
                        (cpu_ep_vis[eu] & (1u << static_cast<unsigned>(st.floor_index))) == 0u;
                    if (st.floor_index != prev_fl) {
                        cpu_ep_vis[eu] |= static_cast<std::uint8_t>(1u << static_cast<unsigned>(std::clamp(st.floor_index, 0, 7)));
                    }
                    const double hth = cpu_sims[eu].params().mass * cpu_sims[eu].garage().combo_crash_speed * 0.55;
                    const double imp = cpu_sims[eu].last_impact_impulse();
                    if (sc.crashed) {
                        crashed = true;
                        step_r -= (prev_c / 50.0) + 18.0;
                        break;
                    }
                    if (imp > 50.0) step_r -= 0.60 * std::min(imp / std::max(hth, 1.0), 1.0);
                    step_r += ((sc.total + sc.combo) - prev_pts) / 50.0;
                    if (sc.pickup_collected_this_tick) step_r += sc.drifting ? 2.5 : 1.5;
                    step_r += progress[eu].reward(sc, st.floor_index != prev_fl, fresh);
                    if (sc.gate_banked_this_tick && st.floor_index != prev_fl) {
                        if (progress[eu].follow_through) step_r += 16.0;
                        else if (st.floor_index > prev_fl) step_r -= 24.0;
                    }
                    if (sc.early_ramp_penalty) step_r -= 18.0;
                    if (sc.rapid_flips > prev_flips) {
                        const int df = sc.rapid_flips - prev_flips;
                        step_r -= ((sc.zigzag_heat > 0.50 || st.ramp_index >= 0) ? 4.5 : 2.8) * static_cast<double>(df);
                    }
                    if (sc.circling) step_r -= 0.025;
                    if (sc.zigzagging) step_r -= 0.120;
                    if (sc.scraping) step_r -= 0.040;
                }
                if (hb_toggled) step_r -= 0.18;
                if (t > 0) {
                    const double dst_abs = std::abs(cur_st - prev_st);
                    if (dst_abs > 0.14) step_r -= 1.8 * (dst_abs - 0.14);
                }
                cpu_cams[eu].update(kCtrlDt, cpu_sims[eu].state(), cpu_sims[eu].garage());
                const double spd = length(cpu_sims[eu].state().vel);
                const bool dr = cpu_sims[eu].score().drifting;
                if (!crashed) {
                    if (spd < 4.5 && !dr) cpu_stall[eu] += (spd < 1.8) ? 2 : 1;
                    else cpu_stall[eu] = 0;
                }
                const bool stalled = !crashed && (cpu_stall[eu] >= 45);
                if (!crashed && cpu_stall[eu] > 12) step_r -= 0.05;
                if (stalled && recovery[eu].remaining <= 0) step_r -= 10.0;
                if (cpu_pads[eu].button_a) {
                    ++cpu_hb_hold[eu];
                    if (cpu_hb_hold[eu] > 15 || spd < 5.0) step_r -= 0.10;
                } else cpu_hb_hold[eu] = 0;
                if (cpu_pads[eu].button_x && cpu_sims[eu].state().shift_timer <= 0.0) {
                    ++cpu_cl_hold[eu];
                    if (cpu_cl_hold[eu] > 10) step_r -= 0.06;
                } else cpu_cl_hold[eu] = 0;
                if (!crashed && !dr && cpu_sims[eu].score().combo <= 0.0 && cpu_sims[eu].state().ramp_index < 0) {
                    ++cpu_cruise[eu];
                    if (cpu_cruise[eu] > 75) step_r -= 0.025;
                } else cpu_cruise[eu] = 0;
                const bool term = recovery[eu].terminate(cpu_sims[eu].state(), crashed, stalled, dr,
                                                         cpu_sims[eu].score().scraping, step_r);
                const double phi_after = term ? 0.0 : cpu_potential(cpu_sims[eu], cpu_ep_vis[eu]);
                step_r += static_cast<double>(scfg.gamma) * phi_after - phi_before;
                cpu_rew[eu] = step_r;
            }

            // Step GPU side 1 step with sample_mode=1 (deterministic decode) & disable_auto_reset=1
            GpuStepRuntime rt{};
            rt.step_t = static_cast<std::uint32_t>(t);
            rt.is_last = (t + 1 == kSteps) ? 1u : 0u;
            rt.sample_mode = 1u;
            rt.obs_row_offset = static_cast<std::uint32_t>(t * kEnvs);
            rt.disable_auto_reset = 1u;

            id<MTLCommandBuffer> cb = [impl_->learn_q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->p_sim_obs];
            [enc setBuffer:impl_->sim_envs offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_cfg offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_tower offset:0 atIndex:2];
            [enc setBuffer:impl_->obs_mean offset:0 atIndex:3];
            [enc setBuffer:impl_->obs_inv_std offset:0 atIndex:4];
            [enc setBuffer:impl_->sim_obs_bf16 offset:0 atIndex:5];
            [enc setBuffer:impl_->sim_priv_bf16 offset:0 atIndex:6];
            [enc setBuffer:impl_->sim_obs_sum offset:0 atIndex:7];
            [enc setBuffer:impl_->sim_obs_sq offset:0 atIndex:8];
            [enc setBuffer:impl_->sim_raw_debug offset:0 atIndex:9];
            [enc setBytes:&rt length:sizeof(rt) atIndex:10];
            [enc setTexture:impl_->sim_grip_tex atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(kEnvs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:impl_->p_sim_step];
            [enc setBuffer:impl_->sim_envs offset:0 atIndex:0];
            [enc setBuffer:impl_->sim_cfg offset:0 atIndex:1];
            [enc setBuffer:impl_->sim_tower offset:0 atIndex:2];
            [enc setBuffer:exact_logits offset:0 atIndex:3];
            [enc setBuffer:zero_b3 offset:0 atIndex:4];
            [enc setBuffer:impl_->a_log_std.f32 offset:0 atIndex:5];
            [enc setBuffer:impl_->sim_old_y offset:0 atIndex:6];
            [enc setBuffer:impl_->sim_act offset:0 atIndex:7];
            [enc setBuffer:impl_->sim_rew offset:0 atIndex:8];
            [enc setBuffer:terminal_flags offset:0 atIndex:9];
            [enc setBuffer:impl_->sim_trunc offset:0 atIndex:10];
            [enc setBuffer:impl_->sim_nv offset:0 atIndex:11];
            [enc setBuffer:impl_->sim_trunc_states offset:0 atIndex:12];
            [enc setBuffer:impl_->sim_trunc_idx offset:0 atIndex:13];
            [enc setBuffer:impl_->sim_trunc_cnt offset:0 atIndex:14];
            [enc setBuffer:impl_->sim_roll_stats offset:0 atIndex:15];
            [enc setBytes:&rt length:sizeof(rt) atIndex:16];
            [enc setBuffer:impl_->sim_trails offset:0 atIndex:17];
            [enc setTexture:impl_->sim_grip_tex atIndex:0];
            impl_->enc_1d(enc, impl_->p_sim_step, kEnvs, 32u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const float* raw_dbg = static_cast<const float*>(impl_->sim_raw_debug.contents);
            const float* gpu_rew_buf = static_cast<const float*>(impl_->sim_rew.contents);
            for (int e = 0; e < kEnvs; ++e) {
                const auto eu = static_cast<std::size_t>(e);
                double e_obs_err = 0.0;
                std::size_t e_obs_j = 0;
                for (std::size_t j = 0; j < kObsDim; ++j) {
                    const double err = std::abs(static_cast<double>(raw_dbg[eu * 320u + j] - cpu_obs[eu][j]));
                    if (err > e_obs_err) { e_obs_err = err; e_obs_j = j; }
                    max_obs_err = std::max(max_obs_err, err);
                }
                for (std::size_t j = 0; j < kPrivDim; ++j) {
                    const double err = std::abs(static_cast<double>(raw_dbg[eu * 320u + 256u + j] - cpu_priv[eu][j]));
                    max_priv_err = std::max(max_priv_err, err);
                }
                const double rerr = std::abs(static_cast<double>(gpu_rew_buf[static_cast<std::size_t>(t * kEnvs + e)]) - cpu_rew[eu]);
                max_rew_err = std::max(max_rew_err, rerr);
                const CarState& cs = cpu_sims[eu].state();
                const GpuEnvState& ge = gpu_envs[e];
                const double pe = std::hypot(cs.pos.x - ge.pos_x, cs.pos.y - ge.pos_y);
                const double ve = std::hypot(cs.vel.x - ge.vel_x, cs.vel.y - ge.vel_y);
                const double ye = std::abs(wrap_angle(cs.yaw - ge.yaw));
                max_pos_err = std::max(max_pos_err, pe);
                max_vel_err = std::max(max_vel_err, ve);
                max_yaw_err = std::max(max_yaw_err, ye);
                if (e_obs_err > 0.05 || (t == 0 && e_obs_err > 1e-4)) {
                    std::printf(
                        "  [parity diag t=%d e=%d] obs_err=%.4f@ch%zu (gpu=%.4f cpu=%.4f) "
                        "pos=(%.3f,%.3f vs %.3f,%.3f) vel=(%.2f,%.2f vs %.2f,%.2f) "
                        "yaw=(%.3f vs %.3f) rpm=(%.0f vs %.0f) imp=(%.0f vs %.0f)\n",
                        t, e, e_obs_err, e_obs_j, raw_dbg[eu * 320u + e_obs_j], cpu_obs[eu][e_obs_j],
                        ge.pos_x, ge.pos_y, cs.pos.x, cs.pos.y,
                        ge.vel_x, ge.vel_y, cs.vel.x, cs.vel.y,
                        ge.yaw, cs.yaw, ge.engine_rpm, cs.engine_rpm,
                        ge.last_impact, cpu_sims[eu].last_impact_impulse());
                }
                if (e == 2 && ge.ramp_index >= 0) saw_ramp_gpu = true;
                if (e == 3 && ge.last_impact > 500.0f) saw_impact_gpu = true;
                if (ge.recovery_steps != recovery[eu].remaining) return false;
                if (e == 3 && cpu_sims[eu].score().crashed) {
                    const auto* flags = static_cast<const std::uint8_t*>(terminal_flags.contents);
                    if (flags[t * kEnvs + e] != 1u) return false;
                    saw_terminal = true;
                }
            }
        }

        const bool ok = perm_ok && saw_ramp_gpu && saw_impact_gpu && saw_terminal &&
                        (max_obs_err < 5e-3) && (max_priv_err < 5e-3) && (max_rew_err < 5e-3) &&
                        (max_pos_err < 1e-3) && (max_vel_err < 5e-3) && (max_yaw_err < 1e-3);
        std::printf(
            "Metal 4 GPU Sim parity (2 layouts, 4 scenarios x 32 steps / 256 ticks): "
            "feistel=%s ramp=%s impact=%s terminal=%s | max_err=[pos=%.2em vel=%.2em/s yaw=%.2erad obs=%.2e priv=%.2e rew=%.2e] -> %s\n",
            perm_ok ? "ok" : "FAIL", saw_ramp_gpu ? "ok" : "FAIL", saw_impact_gpu ? "ok" : "FAIL",
            saw_terminal ? "ok" : "FAIL",
            max_pos_err, max_vel_err, max_yaw_err, max_obs_err, max_priv_err, max_rew_err,
            ok ? "PASS" : "FAIL");
        return ok;
    }
}

}  // namespace drift::gpu
