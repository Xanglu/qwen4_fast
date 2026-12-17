#pragma once
// Minimal device helper subset needed by kernels_moe_stile.cuh.
// Kept in sync with kernels_iq_sm86.cuh / kernels_iq_w4.cuh definitions so
// kernels_moe.cu can compile without pulling in the rest of the CUDA kernels.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace q4iq {

__host__ __device__ static inline float exp_neg_bitexact_f32(float x) {
    float t = -x;
    if (t < -87.33654475f) return 0.0f;
    if (t >  88.72283935f) return 3.40282347e38f;
    constexpr float INV_LN2 = 1.44269504088896341f;
    constexpr float LN2_HI  = 0.693145751953125f;
    constexpr float LN2_LO  = 1.428606765330187045e-6f;
    float kf = floorf(fmaf(t, INV_LN2, 0.5f));
    int   k  = (int)kf;
    float r  = fmaf(-kf, LN2_LO, fmaf(-kf, LN2_HI, t));
    float p  = 0.0013888889f;
    p = fmaf(p, r, 0.0083333338f);
    p = fmaf(p, r, 0.0416666679f);
    p = fmaf(p, r, 0.1666666716f);
    p = fmaf(p, r, 0.5000000000f);
    p = fmaf(p, r, 1.0000000000f);
    p = fmaf(p, r, 1.0000000000f);
    int k1 = (k >= -126) ? k : -126;
    uint32_t eb1 = (uint32_t)(k1 + 127) << 23;
    float s1;
#ifdef __CUDA_ARCH__
    s1 = __uint_as_float(eb1);
#else
    memcpy(&s1, &eb1, 4);
#endif
    float res = p * s1;
    if (k < -126) {
        uint32_t eb2 = (uint32_t)((k + 126) + 127) << 23;
        float s2;
#ifdef __CUDA_ARCH__
        s2 = __uint_as_float(eb2);
#else
        memcpy(&s2, &eb2, 4);
#endif
        res *= s2;
    }
    return res;
}

__host__ __device__ static inline float silu_bitexact_f32(float x) {
    float denom = 1.0f + exp_neg_bitexact_f32(x);
#ifdef __CUDA_ARCH__
    return __fdiv_rn(x, denom);
#else
    return x / denom;
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ void get_scale_min_k4_u32(
    int j, uint32_t w0, uint32_t w1, uint32_t w2, int& sc, int& mn
) {
    if (j < 4) {
        sc = (int)((w0 >> (8 * j)) & 63u);
        mn = (int)((w1 >> (8 * j)) & 63u);
    } else {
        int k = j - 4;
        uint32_t b0 = (w0 >> (8 * k)) & 0xFFu;
        uint32_t b1 = (w1 >> (8 * k)) & 0xFFu;
        uint32_t b2 = (w2 >> (8 * k)) & 0xFFu;
        sc = (int)((b2 & 0x0Fu) | ((b0 >> 6) << 4));
        mn = (int)((b2 >> 4)    | ((b1 >> 6) << 4));
    }
}

struct alignas(16) s8tc_stile_iq4_xs {
    half     d[16];
    uint16_t sh[16];
    uint32_t sl[16];
    uint2    q[8][32];
};
static_assert(sizeof(s8tc_stile_iq4_xs) == 16 * sizeof(block_iq4_xs), "s8tc_stile_iq4_xs size");

struct alignas(16) s8tc_stile_q4_K {
    half2    dm[16];
    uint32_t sc0[16];
    uint32_t sc1[16];
    uint32_t sc2[16];
    uint2    q[8][32];
};
static_assert(sizeof(s8tc_stile_q4_K) == 16 * sizeof(block_q4_K), "s8tc_stile_q4_K size");

struct alignas(16) s8tc_stile_iq3_xxs {
    half     d[16];
    uint32_t aux[8][16];
    uint32_t q[8][32];
};
static_assert(sizeof(s8tc_stile_iq3_xxs) == 16 * sizeof(block_iq3_xxs), "s8tc_stile_iq3_xxs size");

struct alignas(16) s8tc_stile_iq3_s {
    half     d[16];
    uint32_t sc[16];
    uint8_t  qh[8][16];
    uint32_t signs[8][16];
    uint32_t q[8][32];
};
static_assert(sizeof(s8tc_stile_iq3_s) == 16 * sizeof(block_iq3_s), "s8tc_stile_iq3_s size");

struct alignas(16) s8tc_stile_iq2_s {
    half     d[16];
    uint8_t  sc[8][16];
    uint8_t  qh[8][16];
    uint32_t signs[8][16];
    uint32_t q[8][16];
};
static_assert(sizeof(s8tc_stile_iq2_s) == 16 * sizeof(block_iq2_s), "s8tc_stile_iq2_s size");

struct alignas(16) s8tc_stile_iq2_xs {
    half     d[16];
    uint8_t  sc[8][16];
    uint64_t q[8][16];
};
static_assert(sizeof(s8tc_stile_iq2_xs) == 16 * sizeof(block_iq2_xs), "s8tc_stile_iq2_xs size");

struct alignas(16) s8tc_stile_iq1_s {
    half     d[16];
    uint16_t qh[8][16];
    uint32_t qs[8][16];
};
static_assert(sizeof(s8tc_stile_iq1_s) == 16 * sizeof(block_iq1_s), "s8tc_stile_iq1_s size");

struct alignas(16) s8tc_stile_iq1_m {
    uint16_t sc[4][16];
    uint16_t qh[8][16];
    uint32_t qs[8][16];
};
static_assert(sizeof(s8tc_stile_iq1_m) == 16 * sizeof(block_iq1_m), "s8tc_stile_iq1_m size");

struct alignas(16) s8tc_stile_iq2_xxs {
    half     d[16];
    uint32_t aux[8][16];
    uint32_t q[8][16];
};
static_assert(sizeof(s8tc_stile_iq2_xxs) == 16 * sizeof(block_iq2_xxs), "s8tc_stile_iq2_xxs size");


// Decode-hot transformed IQ3_S stile layout (same 1760 bytes): groups four
// sub8 weight words per lane into uint4 loads, packs per-row sign pairs and
// qh bytes to cut global-load instruction count.
struct alignas(16) s8tc_stile_iq3_s_hot {
    half     d[16];
    uint32_t sc[16];
    uint16_t qh2[8][8];
    uint2    signs2[8][8];
    uint4    q4[2][32];
};
static_assert(sizeof(s8tc_stile_iq3_s_hot) == sizeof(s8tc_stile_iq3_s), "hot stile size");

} // namespace q4iq
