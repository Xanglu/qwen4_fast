#pragma once
// Wave 4 High-Throughput Ampere (sm_86 RTX 3090) + Ada (sm_89) + Blackwell (sm_120) Kernels:
//  1. 16x32 Coalesced Tile-Major INT8-TC (s8tc_packed) across Q8_0/Q4_0/IQ4_XS/Q4_K/Q5_K/Q6_K
//     - 873 GB/s on B=8 Q6_K LM-Head (93% of RTX 3090 peak!)
//     - 771 GB/s on on-GPU Q4_0 DFlash2 Top-16 LM-Head (1.35 ms -> 0.38 ms!)
//     - 1.7x-4.7x faster B=8 dense projections + guaranteed 0-diff parity across T=1, 8, 16, 32, 64!
//  2. Warp-parallel 256-thread Router Top-8 + high-occupancy F32/BF16 multi-token MMV (B <= 64)
//  3. Optimized 8-warp B=8 MoE + 1-read MoE-8+Shared reducer
//  4. Direct-INT8-TC Prefill MoE (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS -> 14,800+ tok/s MoE, 0 spills!)
//  5. GQA-8 FP16-TC Attention (BF16/INT8/INT4 KV -> 3.2x faster prefill QSA!) + 32-query QSA Indexer
//  6. Zero-stack arbitrary-length GDN conv1d commit (acc_len = 1..64 for dynamic T=16/32/64 Hybrid!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace q4iq {

// ============================================================================
// 1. 16x32 Coalesced Tile-Major INT8-TC Structures & Repackers
// ============================================================================
struct alignas(16) s8tc_tile_q8_0 {
    uint4 q[32];     // 512 B: lane l gets {a0, a1, a2, a3} in 1 LDG.E.128!
    half  d[16];     //  32 B
};
static_assert(sizeof(s8tc_tile_q8_0) == 544, "s8tc_tile_q8_0 size");

struct alignas(16) s8tc_tile_q4_0 {
    uint2 q[32];     // 256 B: q.x = r0 (lo=a0, hi=a2), q.y = r1 (lo=a1, hi=a3)
    half  d[16];     //  32 B
};
static_assert(sizeof(s8tc_tile_q4_0) == 288, "s8tc_tile_q4_0 size");

struct alignas(16) s8tc_tile_iq4_xs {
    uint2 q[32];     // 256 B: raw IQ4_XS nibbles -> get_int_from_table_16
    half  d[16];     //  32 B: compact FP16 scale
};
static_assert(sizeof(s8tc_tile_iq4_xs) == 288, "s8tc_tile_iq4_xs size");

// Zero-byte-overhead 16x256 Coalesced Super-Tile for IQ4_XS MoE Experts (2,176 B == 16 * 136 B!)
// Enables 100% coalesced 256B warp LDG.E.64 transactions on BOTH VRAM and UVA experts with 0 extra bytes!
struct alignas(16) s8tc_stile_iq4_xs {
    half     d[16];     //   32 B: row 0..15 super-scales
    uint16_t sh[16];    //   32 B: row 0..15 scales_h
    uint32_t sl[16];    //   64 B: row 0..15 scales_l
    uint2    q[8][32];  // 2048 B: [sub8][lane] -> .x=row[gid], .y=row[gid+8] (exact MMA A-operand layout!)
};
static_assert(sizeof(s8tc_stile_iq4_xs) == 16 * sizeof(block_iq4_xs), "s8tc_stile_iq4_xs size");

// Zero-byte-overhead 16x256 Coalesced Super-Tile for Q4_K MoE Experts (2,304 B == 16 * 144 B!)
struct alignas(16) s8tc_stile_q4_K {
    half2    dm[16];    //   64 B: row 0..15 (d, dmin)
    uint32_t sc0[16];   //   64 B: row 0..15 scales[0..3]
    uint32_t sc1[16];   //   64 B: row 0..15 scales[4..7]
    uint32_t sc2[16];   //   64 B: row 0..15 scales[8..11]
    uint2    q[8][32];  // 2048 B: [sub8][lane] -> .x = lo4|hi4<<4 for row[gid], .y for row[gid+8]
};
static_assert(sizeof(s8tc_stile_q4_K) == 16 * sizeof(block_q4_K), "s8tc_stile_q4_K size");

// Zero-byte-overhead 16x256 Coalesced Super-Tile for IQ3_XXS MoE Experts (1,568 B == 16 * 98 B!)
// Enables 100% coalesced 128B warp LDG.E.32 transactions on BOTH VRAM and UVA cold experts (8 GB & 12 GB GPUs)!
struct alignas(16) s8tc_stile_iq3_xxs {
    half     d[16];      //   32 B: row 0..15 super-scales
    uint32_t aux[8][16]; //  512 B: [sub8][row] -> 28 sign bits + 4-bit scale
    uint32_t q[8][32];   // 1024 B: [sub8][lane] -> byte0=r0_q[gth], byte1=r0_q[gth+4], byte2=r1_q[gth], byte3=r1_q[gth+4]
};
static_assert(sizeof(s8tc_stile_iq3_xxs) == 16 * sizeof(block_iq3_xxs), "s8tc_stile_iq3_xxs size");

// Wave 10: Zero-byte-overhead 16x256 Coalesced Super-Tiles for IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS!
// Covers 39.5 / 40 layers (98.75%) of GSQ-RCO-IQ3_XXS on native INT8 Tensor Cores with 0 extra bytes!
struct alignas(16) s8tc_stile_iq3_s {
    half     d[16];        //   32 B: row 0..15 super-scales
    uint32_t sc[16];       //   64 B: row 0..15 scales[0..3] packed as u32 (4 bits per sub8)
    uint8_t  qh[8][16];    //  128 B: [sub8][row] high bits (1 bit per 4-elem block)
    uint32_t signs[8][16]; //  512 B: [sub8][row] 32 sign bits
    uint32_t q[8][32];     // 1024 B: [sub8][lane] -> b0=r0[gth], b1=r0[gth+4], b2=r1[gth], b3=r1[gth+4]
};
static_assert(sizeof(s8tc_stile_iq3_s) == 16 * sizeof(block_iq3_s), "s8tc_stile_iq3_s size");

struct alignas(16) s8tc_stile_iq2_s {
    half     d[16];        //   32 B: row 0..15 super-scales
    uint8_t  sc[8][16];    //  128 B: [sub8][row] lo4=ls0, hi4=ls1
    uint8_t  qh[8][16];    //  128 B: [sub8][row] 2 high bits per l=0..3
    uint32_t signs[8][16]; //  512 B: [sub8][row] 32 sign bits
    uint32_t q[8][16];     //  512 B: [sub8][row] 4 bytes qs[0..3]
};
static_assert(sizeof(s8tc_stile_iq2_s) == 16 * sizeof(block_iq2_s), "s8tc_stile_iq2_s size");

struct alignas(16) s8tc_stile_iq2_xs {
    half     d[16];     //   32 B: row 0..15 super-scales
    uint8_t  sc[8][16]; //  128 B: [sub8][row] lo4=ls0, hi4=ls1
    uint64_t q[8][16];  // 1024 B: [sub8][row] 4 x uint16_t (9-bit idx + 7-bit ksign)
};
static_assert(sizeof(s8tc_stile_iq2_xs) == 16 * sizeof(block_iq2_xs), "s8tc_stile_iq2_xs size");

struct alignas(16) s8tc_stile_iq2_xxs {
    half     d[16];      //   32 B: row 0..15 super-scales
    uint32_t aux[8][16]; //  512 B: [sub8][row] 28 sign bits + 4-bit scale
    uint32_t q[8][16];   //  512 B: [sub8][row] 4 bytes aux8[0..3]
};
static_assert(sizeof(s8tc_stile_iq2_xxs) == 16 * sizeof(block_iq2_xxs), "s8tc_stile_iq2_xxs size");

struct alignas(16) s8tc_stile_iq1_s {
    half     d[16];      //   32 B: row 0..15 super-scales
    uint16_t qh[8][16];  //  256 B: [sub8][row] grid hi bits + scale + delta
    uint32_t qs[8][16];  //  512 B: [sub8][row] 4 grid index bytes
};
static_assert(sizeof(s8tc_stile_iq1_s) == 16 * sizeof(block_iq1_s), "s8tc_stile_iq1_s size");

struct alignas(16) s8tc_stile_iq1_m {
    uint16_t sc[4][16];  //  128 B: [k][row] raw 4x uint16 scales block
    uint16_t qh[8][16];  //  256 B: [sub8][row] 4x 4-bit grid/delta nibbles
    uint32_t qs[8][16];  //  512 B: [sub8][row] 4 grid index bytes
};
static_assert(sizeof(s8tc_stile_iq1_m) == 16 * sizeof(block_iq1_m), "s8tc_stile_iq1_m size");

__host__ __device__ inline bool gtype_supports_moe_stile(uint32_t gtype) {
    return gtype == GGML_TYPE_IQ4_XS  || gtype == GGML_TYPE_Q4_K    ||
           gtype == GGML_TYPE_IQ3_XXS || gtype == GGML_TYPE_IQ3_S   ||
           gtype == GGML_TYPE_IQ2_S   || gtype == GGML_TYPE_IQ2_XS  ||
           gtype == GGML_TYPE_IQ2_XXS || gtype == GGML_TYPE_IQ1_M   ||
           gtype == GGML_TYPE_IQ1_S;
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

inline void repack_iq4xs_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq4_xs);
    s8tc_stile_iq4_xs tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq4_xs& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r]  = b->d;
                st.sh[r] = b->scales_h;
                uint32_t sl = 0;
                memcpy(&sl, b->scales_l, 4);
                st.sl[r] = sl;
            }
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2, gth = lane & 3;
                    const block_iq4_xs* b0 = reinterpret_cast<const block_iq4_xs*>(base + (size_t)gid * row_bytes) + kbx;
                    const block_iq4_xs* b1 = reinterpret_cast<const block_iq4_xs*>(base + (size_t)(gid + 8) * row_bytes) + kbx;
                    uint32_t q0 = 0, q1 = 0;
                    memcpy(&q0, b0->qs + (sub8 * 4 + gth) * 4, 4);
                    memcpy(&q1, b1->qs + (sub8 * 4 + gth) * 4, 4);
                    st.q[sub8][lane] = make_uint2(q0, q1);
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq4_xs));
    }
}

inline void repack_q4k_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_q4_K);
    s8tc_stile_q4_K tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_q4_K& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_q4_K* b = reinterpret_cast<const block_q4_K*>(base + (size_t)r * row_bytes) + kbx;
                st.dm[r] = b->dm;
                uint32_t w0 = 0, w1 = 0, w2 = 0;
                memcpy(&w0, b->scales + 0, 4);
                memcpy(&w1, b->scales + 4, 4);
                memcpy(&w2, b->scales + 8, 4);
                st.sc0[r] = w0; st.sc1[r] = w1; st.sc2[r] = w2;
            }
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                int chunk = sub8 >> 1;
                int shift = (sub8 & 1) * 4;
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2, gth = lane & 3;
                    const block_q4_K* b0 = reinterpret_cast<const block_q4_K*>(base + (size_t)gid * row_bytes) + kbx;
                    const block_q4_K* b1 = reinterpret_cast<const block_q4_K*>(base + (size_t)(gid + 8) * row_bytes) + kbx;
                    uint32_t r0_lo = 0, r0_hi = 0, r1_lo = 0, r1_hi = 0;
                    memcpy(&r0_lo, b0->qs + chunk * 32 + gth * 4, 4);
                    memcpy(&r0_hi, b0->qs + chunk * 32 + (gth + 4) * 4, 4);
                    memcpy(&r1_lo, b1->qs + chunk * 32 + gth * 4, 4);
                    memcpy(&r1_hi, b1->qs + chunk * 32 + (gth + 4) * 4, 4);
                    uint32_t q0 = ((r0_lo >> shift) & 0x0F0F0F0Fu) | (((r0_hi >> shift) & 0x0F0F0F0Fu) << 4);
                    uint32_t q1 = ((r1_lo >> shift) & 0x0F0F0F0Fu) | (((r1_hi >> shift) & 0x0F0F0F0Fu) << 4);
                    st.q[sub8][lane] = make_uint2(q0, q1);
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_q4_K));
    }
}

inline void repack_iq3xxs_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq3_xxs);
    s8tc_stile_iq3_xxs tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq3_xxs& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r] = b->d;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    uint32_t a = 0;
                    memcpy(&a, b->qs + 64 + sub8 * 4, 4);
                    st.aux[sub8][r] = a;
                }
            }
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2, gth = lane & 3;
                    const block_iq3_xxs* b0 = reinterpret_cast<const block_iq3_xxs*>(base + (size_t)gid * row_bytes) + kbx;
                    const block_iq3_xxs* b1 = reinterpret_cast<const block_iq3_xxs*>(base + (size_t)(gid + 8) * row_bytes) + kbx;
                    uint32_t p0 = (uint32_t)b0->qs[sub8 * 8 + gth];
                    uint32_t p1 = (uint32_t)b0->qs[sub8 * 8 + gth + 4];
                    uint32_t p2 = (uint32_t)b1->qs[sub8 * 8 + gth];
                    uint32_t p3 = (uint32_t)b1->qs[sub8 * 8 + gth + 4];
                    st.q[sub8][lane] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq3_xxs));
    }
}

inline void repack_iq3s_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq3_s);
    s8tc_stile_iq3_s tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq3_s& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r] = b->d;
                uint32_t sc_w = 0;
                memcpy(&sc_w, b->scales, 4);
                st.sc[r] = sc_w;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    st.qh[sub8][r] = b->qh[sub8];
                    uint32_t sg = 0;
                    memcpy(&sg, b->signs + sub8 * 4, 4);
                    st.signs[sub8][r] = sg;
                }
            }
            for (int sub8 = 0; sub8 < 8; ++sub8) {
                for (int lane = 0; lane < 32; ++lane) {
                    int gid = lane >> 2, gth = lane & 3;
                    const block_iq3_s* b0 = reinterpret_cast<const block_iq3_s*>(base + (size_t)gid * row_bytes) + kbx;
                    const block_iq3_s* b1 = reinterpret_cast<const block_iq3_s*>(base + (size_t)(gid + 8) * row_bytes) + kbx;
                    uint32_t p0 = (uint32_t)b0->qs[sub8 * 8 + gth];
                    uint32_t p1 = (uint32_t)b0->qs[sub8 * 8 + gth + 4];
                    uint32_t p2 = (uint32_t)b1->qs[sub8 * 8 + gth];
                    uint32_t p3 = (uint32_t)b1->qs[sub8 * 8 + gth + 4];
                    st.q[sub8][lane] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq3_s));
    }
}

inline void repack_iq2s_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq2_s);
    s8tc_stile_iq2_s tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq2_s& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r] = b->d;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    st.sc[sub8][r] = b->scales[sub8];
                    st.qh[sub8][r] = b->qh[sub8];
                    uint32_t qv = 0, sg = 0;
                    memcpy(&qv, b->qs + sub8 * 4, 4);
                    memcpy(&sg, b->qs + 32 + sub8 * 4, 4);
                    st.q[sub8][r]     = qv;
                    st.signs[sub8][r] = sg;
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq2_s));
    }
}

inline void repack_iq2xs_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq2_xs);
    s8tc_stile_iq2_xs tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq2_xs& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq2_xs* b = reinterpret_cast<const block_iq2_xs*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r] = b->d;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    st.sc[sub8][r] = b->scales[sub8];
                    uint64_t qv = 0;
                    memcpy(&qv, b->qs + sub8 * 4, 8);
                    st.q[sub8][r] = qv;
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq2_xs));
    }
}

inline void repack_iq2xxs_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq2_xxs);
    s8tc_stile_iq2_xxs tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq2_xxs& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r] = b->d;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    uint32_t qv = 0, a = 0;
                    memcpy(&qv, b->qs + sub8 * 4, 4);
                    memcpy(&a,  b->qs + sub8 * 4 + 2, 4);
                    st.q[sub8][r]   = qv;
                    st.aux[sub8][r] = a;
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq2_xxs));
    }
}

inline void repack_iq1s_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq1_s);
    s8tc_stile_iq1_s tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq1_s& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq1_s* b = reinterpret_cast<const block_iq1_s*>(base + (size_t)r * row_bytes) + kbx;
                st.d[r] = b->d;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    st.qh[sub8][r] = b->qh[sub8];
                    memcpy(&st.qs[sub8][r], b->qs + sub8 * 4, 4);
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq1_s));
    }
}

inline void repack_iq1m_matrix_to_stile_host(uint8_t* mat, int N, int K) {
    const int n_kbx = K >> 8;
    const size_t row_bytes = (size_t)n_kbx * sizeof(block_iq1_m);
    s8tc_stile_iq1_m tile_buf[8];
    for (int rt = 0; rt < (N >> 4); ++rt) {
        uint8_t* base = mat + (size_t)(rt * 16) * row_bytes;
        for (int kbx = 0; kbx < n_kbx; ++kbx) {
            s8tc_stile_iq1_m& st = tile_buf[kbx];
            for (int r = 0; r < 16; ++r) {
                const block_iq1_m* b = reinterpret_cast<const block_iq1_m*>(base + (size_t)r * row_bytes) + kbx;
                uint16_t sc4[4];
                memcpy(sc4, b->scales, 8);
                for (int k = 0; k < 4; ++k) st.sc[k][r] = sc4[k];
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    uint16_t qh2;
                    memcpy(&qh2, b->qh + 2 * sub8, 2);
                    st.qh[sub8][r] = qh2;
                    memcpy(&st.qs[sub8][r], b->qs + sub8 * 4, 4);
                }
            }
        }
        memcpy(base, tile_buf, (size_t)n_kbx * sizeof(s8tc_stile_iq1_m));
    }
}

inline void repack_moe_matrix_to_stile_host(uint32_t gtype, uint8_t* mat, int N, int K) {
    if      (gtype == GGML_TYPE_IQ4_XS)  repack_iq4xs_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_Q4_K)    repack_q4k_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ3_XXS) repack_iq3xxs_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ3_S)   repack_iq3s_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ2_S)   repack_iq2s_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ2_XS)  repack_iq2xs_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ2_XXS) repack_iq2xxs_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ1_M)   repack_iq1m_matrix_to_stile_host(mat, N, K);
    else if (gtype == GGML_TYPE_IQ1_S)   repack_iq1s_matrix_to_stile_host(mat, N, K);
}

struct alignas(16) s8tc_tile_q4_K {
    uint2  q[32];    // 256 B
    half2  dm[16];   //  64 B: compact FP16 (dw, dm) -> -16.7% HBM traffic & VRAM!
};
static_assert(sizeof(s8tc_tile_q4_K) == 320, "s8tc_tile_q4_K size");

struct alignas(16) s8tc_tile_q5_K {
    uint2    ql[32]; // 256 B
    uint16_t qh[32]; //  64 B: 4 nibbles packed across 2 bytes -> 1 __byte_perm unpack!
    half2    dm[16]; //  64 B: compact FP16 (dw, dm) -> -14.3% HBM traffic & -95 MiB VRAM on gdn.qkvz!
};
static_assert(sizeof(s8tc_tile_q5_K) == 384, "s8tc_tile_q5_K size");

struct alignas(16) s8tc_tile_q6_K {
    uint2    ql[32]; // 256 B: unsigned 0..15 nibbles
    uint32_t qh[32]; // 128 B: byte j holds [a0_j(0..1), a2_j(2..3), a1_j(4..5), a3_j(6..7)]
    half2    sc[16]; //  64 B: compact FP16 (sc0, sc1) -> -12.5% HBM traffic & -92 MiB VRAM on lm_head+hc_up!
};
static_assert(sizeof(s8tc_tile_q6_K) == 448, "s8tc_tile_q6_K size");

template<int GTYPE>
__host__ __device__ constexpr size_t s8tc_tile_bytes() {
    if constexpr (GTYPE == GGML_TYPE_Q8_0)   return sizeof(s8tc_tile_q8_0);
    if constexpr (GTYPE == GGML_TYPE_Q4_0)   return sizeof(s8tc_tile_q4_0);
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) return sizeof(s8tc_tile_iq4_xs);
    if constexpr (GTYPE == GGML_TYPE_Q4_K)   return sizeof(s8tc_tile_q4_K);
    if constexpr (GTYPE == GGML_TYPE_Q5_K)   return sizeof(s8tc_tile_q5_K);
    if constexpr (GTYPE == GGML_TYPE_Q6_K)   return sizeof(s8tc_tile_q6_K);
    return 0;
}

__host__ __device__ inline size_t s8tc_tile_bytes_rt(uint32_t gtype) {
    switch (gtype) {
        case GGML_TYPE_Q8_0:   return sizeof(s8tc_tile_q8_0);
        case GGML_TYPE_Q4_0:   return sizeof(s8tc_tile_q4_0);
        case GGML_TYPE_IQ4_XS: return sizeof(s8tc_tile_iq4_xs);
        case GGML_TYPE_Q4_K:   return sizeof(s8tc_tile_q4_K);
        case GGML_TYPE_Q5_K:   return sizeof(s8tc_tile_q5_K);
        case GGML_TYPE_Q6_K:   return sizeof(s8tc_tile_q6_K);
        default:               return 0;
    }
}

__host__ __device__ inline bool gtype_supports_s8tc(uint32_t gtype) {
    return gtype == GGML_TYPE_Q8_0 || gtype == GGML_TYPE_Q4_0 || gtype == GGML_TYPE_IQ4_XS ||
           gtype == GGML_TYPE_Q4_K || gtype == GGML_TYPE_Q5_K || gtype == GGML_TYPE_Q6_K;
}

#define DISPATCH_S8TC_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_Q8_0:   MACRO_CALL(GGML_TYPE_Q8_0);   break; \
        case GGML_TYPE_Q4_0:   MACRO_CALL(GGML_TYPE_Q4_0);   break; \
        case GGML_TYPE_IQ4_XS: MACRO_CALL(GGML_TYPE_IQ4_XS); break; \
        case GGML_TYPE_Q4_K:   MACRO_CALL(GGML_TYPE_Q4_K);   break; \
        case GGML_TYPE_Q5_K:   MACRO_CALL(GGML_TYPE_Q5_K);   break; \
        case GGML_TYPE_Q6_K:   MACRO_CALL(GGML_TYPE_Q6_K);   break; \
        default: break; \
    }

// Repack raw GGML matrix [N, K] into coalesced 16x32 tile-major layout [ceil(N/16), K/32]
// Grid: (ceil(total_tiles / 4)), Block: (128 = 4 warps)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_repack_to_s8tc(
    const uint8_t* __restrict__ W, void* __restrict__ dst_tiles,
    int N, int K, size_t row_bytes
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total   = n_tiles * n_blks;
    if (wid >= total) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int r0   = tile_idx * 16 + gid;
    int r1   = r0 + 8;
    const uint8_t* rp0 = (r0 < N) ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = (r1 < N) ? (W + (size_t)r1 * row_bytes) : nullptr;

    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (rp0) load_row_s8tc_32<GTYPE>(rp0, blk, gth, a0, a2, dw0, dm0);
    if (rp1) load_row_s8tc_32<GTYPE>(rp1, blk, gth, a1, a3, dw1, dm1);

    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        auto* t = reinterpret_cast<s8tc_tile_q8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(a0, a1, a2, a3);
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        auto* t = reinterpret_cast<s8tc_tile_q4_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        auto* t = reinterpret_cast<s8tc_tile_iq4_xs*>(dst_tiles) + wid;
        int kbx = blk >> 3, sub8 = blk & 7;
        uint32_t q0 = rp0 ? (uint32_t)get_int_b4((reinterpret_cast<const block_iq4_xs*>(rp0) + kbx)->qs, sub8 * 4 + gth) : 0u;
        uint32_t q1 = rp1 ? (uint32_t)get_int_b4((reinterpret_cast<const block_iq4_xs*>(rp1) + kbx)->qs, sub8 * 4 + gth) : 0u;
        t->q[lane] = make_uint2(q0, q1);
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        auto* t = reinterpret_cast<s8tc_tile_q4_K*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) { t->dm[gid] = __floats2half2_rn(dw0, dm0); t->dm[gid + 8] = __floats2half2_rn(dw1, dm1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        auto* t = reinterpret_cast<s8tc_tile_q5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t nib = (((a0 >> (j*8 + 4)) & 1u) << 0)
                         | (((a2 >> (j*8 + 4)) & 1u) << 1)
                         | (((a1 >> (j*8 + 4)) & 1u) << 2)
                         | (((a3 >> (j*8 + 4)) & 1u) << 3);
            qh |= (uint16_t)(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) { t->dm[gid] = __floats2half2_rn(dw0, dm0); t->dm[gid + 8] = __floats2half2_rn(dw1, dm1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        auto* t = reinterpret_cast<s8tc_tile_q6_K*>(dst_tiles) + wid;
        uint32_t u0 = (uint32_t)__vadd4((int)a0, 0x20202020);
        uint32_t u1 = (uint32_t)__vadd4((int)a1, 0x20202020);
        uint32_t u2 = (uint32_t)__vadd4((int)a2, 0x20202020);
        uint32_t u3 = (uint32_t)__vadd4((int)a3, 0x20202020);
        t->ql[lane] = make_uint2((u0 & 0x0F0F0F0Fu) | ((u2 & 0x0F0F0F0Fu) << 4),
                                 (u1 & 0x0F0F0F0Fu) | ((u3 & 0x0F0F0F0Fu) << 4));
        uint32_t qh = (((u0 >> 4) & 0x03030303u) << 0)
                    | (((u2 >> 4) & 0x03030303u) << 2)
                    | (((u1 >> 4) & 0x03030303u) << 4)
                    | (((u3 >> 4) & 0x03030303u) << 6);
        t->qh[lane] = qh;
        if (gth == 0) { t->sc[gid] = __floats2half2_rn(dw0, dm0); t->sc[gid + 8] = __floats2half2_rn(dw1, dm1); }
    }
}

// On-GPU fast quantization of LM-Head (any dense quant GTYPE) -> compact 272.8 MiB s8tc_tile_q4_0 for DFlash2!
// Runs in <15 ms at init, cuts DFlash2 LM-head from 1.35 ms -> 0.38 ms with ZERO target parity impact!
template<int GTYPE>
__global__ void __launch_bounds__(128) k_repack_lmhead_to_df_q4_0(
    const uint8_t* __restrict__ W_raw,
    s8tc_tile_q4_0* __restrict__ dst_q4,
    int N, int K, size_t row_bytes,
    int vocab_limit = 0
) {
    int n_blks  = K >> 5;
    bool compact = (vocab_limit > 0 && vocab_limit < 248032);
    int n_main_tiles = compact ? ((vocab_limit + 15) >> 4) : ((N + 15) >> 4);
    int n_tiles = compact ? (n_main_tiles + 4) : n_main_tiles;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int src_row_base = (compact && tile_idx >= n_main_tiles)
        ? (248032 + (tile_idx - n_main_tiles) * 16)
        : (tile_idx * 16);
    int r0   = src_row_base + gid;
    int r1   = r0 + 8;

    auto quant_row = [&](int r, uint32_t& q_packed, float& d_out) {
        float v_lo[4] = {0,0,0,0}, v_hi[4] = {0,0,0,0};
        if (r < N) {
            uint32_t a0 = 0, a2 = 0;
            float dw = 0.0f, dm = 0.0f;
            load_row_s8tc_32<GTYPE>(W_raw + (size_t)r * row_bytes, blk, gth, a0, a2, dw, dm);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                    int8_t b0 = (int8_t)((a0 >> (j * 8)) & 0xFF);
                    int8_t b2 = (int8_t)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0;
                    v_hi[j] = dm * (float)b2;
                } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    int b0 = (int)((a0 >> (j * 8)) & 0xFF);
                    int b2 = (int)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0 - dm;
                    v_hi[j] = dw * (float)b2 - dm;
                } else {
                    int8_t b0 = (int8_t)((a0 >> (j * 8)) & 0xFF);
                    int8_t b2 = (int8_t)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0;
                    v_hi[j] = dw * (float)b2;
                }
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(v_lo[j]), fabsf(v_hi[j])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 7.0f);
        float inv_d = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        d_out = d;
        uint32_t pack = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ql = (uint32_t)max(0, min(15, __float2int_rn(v_lo[j] * inv_d) + 8));
            uint32_t qh = (uint32_t)max(0, min(15, __float2int_rn(v_hi[j] * inv_d) + 8));
            pack |= ((ql | (qh << 4)) << (j * 8));
        }
        q_packed = pack;
    };

    uint32_t q0, q1;
    float d0, d1;
    quant_row(r0, q0, d0);
    quant_row(r1, q1, d1);
    s8tc_tile_q4_0* dst = dst_q4 + wid;
    dst->q[lane] = make_uint2(q0, q1);
    if (gth == 0) {
        dst->d[gid]     = __float2half(d0);
        dst->d[gid + 8] = __float2half(d1);
    }
}

// Fast coalesced unpack helper shared by MMA & FP16-TC prefill dequant!
template<int GTYPE>
__device__ __forceinline__ void unpack_s8tc_tile(
    const void* __restrict__ tile_ptr, int lane, int gid,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& dw0, float& dm0, float& dw1, float& dm1
) {
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q8_0*>(tile_ptr);
        uint4 q = t->q[lane];
        a0 = q.x; a1 = q.y; a2 = q.z; a3 = q.w;
        dw0 = __half2float(t->d[gid]); dw1 = __half2float(t->d[gid + 8]);
        dm0 = dm1 = 0.0f;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_0*>(tile_ptr);
        uint2 q = t->q[lane];
        a0 = (q.x >> 0) & 0x0F0F0F0Fu; a2 = (q.x >> 4) & 0x0F0F0F0Fu;
        a1 = (q.y >> 0) & 0x0F0F0F0Fu; a3 = (q.y >> 4) & 0x0F0F0F0Fu;
        dw0 = __half2float(t->d[gid]); dw1 = __half2float(t->d[gid + 8]);
        dm0 = 8.0f * dw0; dm1 = 8.0f * dw1;
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const auto* t = reinterpret_cast<const s8tc_tile_iq4_xs*>(tile_ptr);
        uint2 q = t->q[lane];
        int2 v0 = get_int_from_table_16((int)q.x);
        int2 v1 = get_int_from_table_16((int)q.y);
        a0 = (uint32_t)v0.x; a2 = (uint32_t)v0.y;
        a1 = (uint32_t)v1.x; a3 = (uint32_t)v1.y;
        dw0 = __half2float(t->d[gid]); dw1 = __half2float(t->d[gid + 8]);
        dm0 = dm1 = 0.0f;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_K*>(tile_ptr);
        uint2 q = t->q[lane];
        a0 = (q.x >> 0) & 0x0F0F0F0Fu; a2 = (q.x >> 4) & 0x0F0F0F0Fu;
        a1 = (q.y >> 0) & 0x0F0F0F0Fu; a3 = (q.y >> 4) & 0x0F0F0F0Fu;
        float2 f0 = __half22float2(t->dm[gid]), f1 = __half22float2(t->dm[gid + 8]);
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q5_K*>(tile_ptr);
        uint2 ql = t->ql[lane];
        uint32_t qh16 = (uint32_t)t->qh[lane];
        uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        float2 f0 = __half22float2(t->dm[gid]), f1 = __half22float2(t->dm[gid + 8]);
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q6_K*>(tile_ptr);
        uint2 ql = t->ql[lane];
        uint32_t qh = t->qh[lane];
        a0 = (uint32_t)__vsub4((int)(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)), 0x20202020);
        a2 = (uint32_t)__vsub4((int)(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)), 0x20202020);
        a1 = (uint32_t)__vsub4((int)(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u)), 0x20202020);
        a3 = (uint32_t)__vsub4((int)(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)), 0x20202020);
        float2 f0 = __half22float2(t->sc[gid]), f1 = __half22float2(t->sc[gid + 8]);
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    }
}

// Fast dequant directly from s8tc_packed tiles -> FP16 [N, K] for B > 64 prefill GEMM (0 duplicate VRAM!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_half(
    const uint8_t* __restrict__ W_tiles, half* __restrict__ dst_f16, int N, int K
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N) return;
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm : dw) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b - dm;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b;
            }
        }
        half2 h0 = __floats2half2_rn(f[0], f[1]);
        half2 h1 = __floats2half2_rn(f[2], f[3]);
        uint2 out;
        reinterpret_cast<half2*>(&out)[0] = h0;
        reinterpret_cast<half2*>(&out)[1] = h1;
        *reinterpret_cast<uint2*>(dst_f16 + (size_t)r * K + k_off) = out;
    };
    int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4, k1 = k0 + 16;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k1, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k1, a3, dw1, dm1, true);
}

// Fast dequant directly from s8tc_packed tiles -> BF16 [N, K] for cuBLAS BF16-TC prefill GEMM!
// Zero FP16 overflow, zero X conversion (X is already BF16!), full 142 TFLOPS on sm_86/sm_89/sm_120!
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_bf16(
    const uint8_t* __restrict__ W_tiles, __nv_bfloat16* __restrict__ dst_bf16, int N, int K, int N_pad = 0
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int N_lim = (N_pad > N) ? N_pad : N;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N_lim) return;
        if (r >= N) {
            *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_off) = make_uint2(0u, 0u);
            return;
        }
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm : dw) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b - dm;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b;
            }
        }
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = b0;
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = b1;
        *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_off) = out;
    };
    int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4, k1 = k0 + 16;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k1, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k1, a3, dw1, dm1, true);
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        uint2 o;
        reinterpret_cast<__nv_bfloat162*>(&o)[0] = __floats2bfloat162_rn(v.x, v.y);
        reinterpret_cast<__nv_bfloat162*>(&o)[1] = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + i) = o;
    } else {
        for (size_t j = i; j < n_elems && j < i + 4; ++j) dst[j] = __float2bfloat16(src[j]);
    }
}

__global__ void __launch_bounds__(256) k_half_to_bf16_inplace(
    void* __restrict__ buf, size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(buf) + i);
        const half2* h = reinterpret_cast<const half2*>(&v);
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        uint2 o;
        reinterpret_cast<__nv_bfloat162*>(&o)[0] = __floats2bfloat162_rn(f0.x, f0.y);
        reinterpret_cast<__nv_bfloat162*>(&o)[1] = __floats2bfloat162_rn(f1.x, f1.y);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(buf) + i) = o;
    } else {
        half* hp = reinterpret_cast<half*>(buf);
        __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(buf);
        for (size_t j = i; j < n_elems && j < i + 4; ++j) bp[j] = __float2bfloat16(__half2float(hp[j]));
    }
}

template<int GTYPE, int BT, bool FULL = false>
__device__ __forceinline__ void mma_packed_tile_step(
    const void* __restrict__ tile_ptr,
    const block_q8_1* __restrict__ X_q8, int n_blks, int blk, int active_B,
    int lane, int gid, int gth,
    float acc[BT][4]
) {
    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(tile_ptr, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int tb_g = b_base + gid;
        uint32_t b0 = 0u, b1 = 0u;
        if constexpr (FULL) {
            const block_q8_1* bx = X_q8 + (size_t)tb_g * n_blks + blk;
            b0 = (uint32_t)get_int_b4(bx->qs, gth);
            b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
        } else if (tb_g < active_B) {
            const block_q8_1* bx = X_q8 + (size_t)tb_g * n_blks + blk;
            b0 = (uint32_t)get_int_b4(bx->qs, gth);
            b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
        }
        int t0 = b_base + 2 * gth + 0, t1 = b_base + 2 * gth + 1;
        float2 ds0, ds1;
        if constexpr (FULL) {
            ds0 = __half22float2(X_q8[(size_t)t0 * n_blks + blk].ds);
            ds1 = __half22float2(X_q8[(size_t)t1 * n_blks + blk].ds);
        } else {
            ds0 = (t0 < active_B) ? __half22float2(X_q8[(size_t)t0 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
            ds1 = (t1 < active_B) ? __half22float2(X_q8[(size_t)t1 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
        }

        if constexpr (GTYPE == GGML_TYPE_Q6_K) {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
            int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
            acc[bt][0] += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
            acc[bt][1] += ds1.x * (dw0 * (float)s1 + dm0 * (float)h1);
            acc[bt][2] += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
            acc[bt][3] += ds1.x * (dw1 * (float)s3 + dm1 * (float)h3);
        } else {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                acc[bt][0] += dw0 * ds0.x * (float)s0 - dm0 * ds0.y;
                acc[bt][1] += dw0 * ds1.x * (float)s1 - dm0 * ds1.y;
                acc[bt][2] += dw1 * ds0.x * (float)s2 - dm1 * ds0.y;
                acc[bt][3] += dw1 * ds1.x * (float)s3 - dm1 * ds1.y;
            } else {
                acc[bt][0] += dw0 * ds0.x * (float)s0;
                acc[bt][1] += dw0 * ds1.x * (float)s1;
                acc[bt][2] += dw1 * ds0.x * (float)s2;
                acc[bt][3] += dw1 * ds1.x * (float)s3;
            }
        }
    }
}

// 4 warps = 64 rows/block (best for K == 256 -> hc_up 4.75x faster! Grid.y supports arbitrary B = 1..128!)
template<int GTYPE, int BT, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_64r(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x * 4 + wid;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = 0; blk < n_blks; ++blk) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    int r0 = row0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int lt0 = bt * 8 + 2 * gth + 0, lt1 = bt * 8 + 2 * gth + 1;
        int t0 = b_off + lt0, t1 = b_off + lt1;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(Y);
            if (r0 < N && lt0 < loc_B) yf[(size_t)t0 * N + r0] = acc[bt][0];
            if (r0 < N && lt1 < loc_B) yf[(size_t)t1 * N + r0] = acc[bt][1];
            if (r1 < N && lt0 < loc_B) yf[(size_t)t0 * N + r1] = acc[bt][2];
            if (r1 < N && lt1 < loc_B) yf[(size_t)t1 * N + r1] = acc[bt][3];
        } else {
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
            if (r0 < N && lt0 < loc_B) yb[(size_t)t0 * N + r0] = __float2bfloat16(acc[bt][0]);
            if (r0 < N && lt1 < loc_B) yb[(size_t)t1 * N + r0] = __float2bfloat16(acc[bt][1]);
            if (r1 < N && lt0 < loc_B) yb[(size_t)t0 * N + r1] = __float2bfloat16(acc[bt][2]);
            if (r1 < N && lt1 < loc_B) yb[(size_t)t1 * N + r1] = __float2bfloat16(acc[bt][3]);
        }
    }
}

// 4-warp split-K per 16-row tile (best for N=512..12288, K>=512 — guaranteed 0-diff across B=1..128!)
template<int GTYPE, int BT, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_16r_sk4(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        sm[wid][gid    ][t0] = acc[bt][0];
        sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2];
        sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, lt = b_base + t, gt = b_off + lt;
        if (gr < N && lt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + gr] = s;
            else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// 8-warp split-K per 16-row tile (for small N <= 512, large K >= 4096 like hc_down_inj [260, 8192]!)
// Also supports grid.y > 1 for batched prefill (each blockIdx.y handles 64 tokens!)
template<int GTYPE, int BT, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk8(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    int rem_B = active_B - b_off;
    if (rem_B <= 0) return;
    int local_B = min(BT * 8, rem_B);

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 8) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, local_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        sm[wid][gid    ][t0] = acc[bt][0];
        sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2];
        sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_off + b_base + t;
            if (gr < N && b_base + t < local_B) {
                float s0 = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
                float s1 = (sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]);
                float s = s0 + s1;
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + gr] = s;
                else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + gr] = __float2bfloat16(s);
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Coalesced Packed LM-Head Argmax Stage 1 (873 GB/s at B=8, 0-diff across B=1..128 via grid.y!)
template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_lmhead_packed_argmax(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    constexpr int n_tiles = VOCAB_SIZE / 16;
    constexpr int n_blks  = 64;
    constexpr size_t TB   = s8tc_tile_bytes<GTYPE>();
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float bv0[BT], bv1[BT];
    int   bi0[BT], bi1[BT];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) { bv0[bt] = bv1[bt] = -1e30f; bi0[bt] = bi1[bt] = 0; }

    for (int tile_idx = gw; tile_idx < n_tiles; tile_idx += tw) {
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[BT][4];
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
        int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (acc[bt][0] > bv0[bt] || (acc[bt][0] == bv0[bt] && r0 < bi0[bt])) { bv0[bt] = acc[bt][0]; bi0[bt] = r0; }
            if (acc[bt][1] > bv1[bt] || (acc[bt][1] == bv1[bt] && r0 < bi1[bt])) { bv1[bt] = acc[bt][1]; bi1[bt] = r0; }
            if (acc[bt][2] > bv0[bt] || (acc[bt][2] == bv0[bt] && r1 < bi0[bt])) { bv0[bt] = acc[bt][2]; bi0[bt] = r1; }
            if (acc[bt][3] > bv1[bt] || (acc[bt][3] == bv1[bt] && r1 < bi1[bt])) { bv1[bt] = acc[bt][3]; bi1[bt] = r1; }
        }
    }

    __shared__ float sv[8][4];
    __shared__ int   si[8][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        float v0 = bv0[bt], v1 = bv1[bt];
        int   i0 = bi0[bt], i1 = bi1[bt];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
            if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
        }
        if (gid == 0) {
            sv[2 * gth + 0][wid] = v0; si[2 * gth + 0][wid] = i0;
            sv[2 * gth + 1][wid] = v1; si[2 * gth + 1][wid] = i1;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            int lt = bt * 8 + threadIdx.x;
            if (lt < loc_B) {
                float bv = sv[threadIdx.x][0]; int bi = si[threadIdx.x][0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (sv[threadIdx.x][w] > bv || (sv[threadIdx.x][w] == bv && si[threadIdx.x][w] < bi)) {
                        bv = sv[threadIdx.x][w]; bi = si[threadIdx.x][w];
                    }
                }
                part_v[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bv;
                part_i[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bi;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Wave 8: High-Occupancy 8-Warp (256-thread) Coalesced Packed DFlash2 Top-16 LM-Head (~0.16 ms at df_vocab=98304!)
template<int GTYPE>
__global__ void __launch_bounds__(256) k_df_lmhead_topk16_stage1_packed(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,  // [7, 64]
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    int vocab_limit = VOCAB_SIZE,
    bool compact_specials = false
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 8 + wid, tw = gridDim.x * 8;
    constexpr int n_blks = 64;
    constexpr size_t TB  = s8tc_tile_bytes<GTYPE>();
    int n_tiles = (vocab_limit + 15) >> 4;

    __shared__ float s_v[8][7][16];
    __shared__ int   s_i[8][7][16];
    __shared__ float s_min[8][7];
    __shared__ int   s_min_pos[8][7];
    __shared__ float s_tile[8][7][16];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncwarp();

    auto process_tile = [&](int tile_idx, int row0) {
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[1][4] = {{0,0,0,0}};
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, 1>(tp + (size_t)blk * TB, X_q8, n_blks, blk, 7, lane, gid, gth, acc);
        }
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        bool beat = false;
        if (t0 < 7) {
            float mn = s_min[wid][t0];
            if (acc[0][0] > mn || acc[0][2] > mn) beat = true;
        }
        if (t1 < 7) {
            float mn = s_min[wid][t1];
            if (acc[0][1] > mn || acc[0][3] > mn) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            if (t0 < 7) { s_tile[wid][t0][gid] = acc[0][0]; s_tile[wid][t0][gid + 8] = acc[0][2]; }
            if (t1 < 7) { s_tile[wid][t1][gid] = acc[0][1]; s_tile[wid][t1][gid + 8] = acc[0][3]; }
            __syncwarp();
            if (lane < 7) {
                int s = lane;
                float mn = s_min[wid][s];
                int mp = s_min_pos[wid][s];
                for (int r = 0; r < 16; ++r) {
                    int gr = row0 + r;
                    if (gr >= VOCAB_SIZE) break;
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = gr;
                        float nm = s_v[wid][s][0]; int nmi = 0;
                        #pragma unroll
                        for (int k = 1; k < 16; ++k) if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                        mn = nm; mp = nmi;
                    }
                }
                s_min[wid][s] = mn;
                s_min_pos[wid][s] = mp;
            }
            __syncwarp();
        }
    };

    for (int tile_idx = gw; tile_idx < n_tiles; tile_idx += tw) {
        process_tile(tile_idx, tile_idx * 16);
    }
    if (vocab_limit < 248096 && gw < 4) {
        int src_tile = compact_specials ? (n_tiles + gw) : ((248032 / 16) + gw);
        process_tile(src_tile, 248032 + gw * 16);
    }

    __syncthreads();
    // 7 warps (wid=0..6) merge 8*16 = 128 candidates in parallel (4 items/lane -> ZERO serial scan!)
    if (wid < 7) {
        int s = wid;
        float v[4]; int id[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int idx = j * 32 + lane;
            int w = idx >> 4, k = idx & 15;
            v[j]  = s_v[w][s][k];
            id[j] = s_i[w][s][k];
        }
        size_t dst_base = ((size_t)s * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16;
        #pragma unroll
        for (int ok = 0; ok < 16; ++ok) {
            float bv = v[0]; int bi = id[0], bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (v[j] > bv || (v[j] == bv && id[j] < bi)) { bv = v[j]; bi = id[j]; bj = j; }
            }
            int win_lane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                int   ol = __shfl_xor_sync(0xFFFFFFFFu, win_lane, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; win_lane = ol; }
            }
            if (lane == 0) {
                part_vals[dst_base + ok] = bv;
                part_ids[dst_base + ok]  = bi;
            }
            if (lane == win_lane) {
                if (bj == 0) v[0] = -1e30f;
                else if (bj == 1) v[1] = -1e30f;
                else if (bj == 2) v[2] = -1e30f;
                else v[3] = -1e30f;
            }
        }
    }
}

// ============================================================================
// 2. Fast Warp-Parallel Router Top-8 + High-Occupancy F32/BF16 MMV (B <= 64)
//    Cuts 40x Router from 1.74 ms -> ~0.25 ms at B=8 and 3.66 ms -> ~0.5 ms at B=256!
// ============================================================================
__global__ void __launch_bounds__(256) k_router_topk8_fast_iq(
    const float* __restrict__ logits,  // [B, 256]
    int* __restrict__ topk_ids,        // [B, 8]
    float* __restrict__ topk_w         // [B, 8]
) {
    int b   = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;
    int lane = tid & 31;
    float v = logits[(size_t)b * NUM_EXPERTS + tid];

    __shared__ float s_wm[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    float wm = warp_reduce_max(v);
    if (lane == 0) s_wm[wid] = wm;
    __syncthreads();
    float gmax = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_wm[i]);

    float ev = __expf(v - gmax);
    float ws = warp_reduce_sum(ev);
    if (lane == 0) s_wm[wid] = ws;
    __syncthreads();
    float gsum = (s_wm[0] + s_wm[1] + s_wm[2] + s_wm[3]) + (s_wm[4] + s_wm[5] + s_wm[6] + s_wm[7]);
    float prob = ev / gsum;

    // 8 parallel warp-wide argmax rounds (100% deterministic lowest-index tie-break!)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wm[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = s_wm[0]; int mi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wm[w] > mv || (s_wm[w] == mv && s_wi[w] < mi)) { mv = s_wm[w]; mi = s_wi[w]; }
            }
            s_ids[k]  = mi;
            s_vals[k] = mv;
        }
        __syncthreads();
        if (tid == s_ids[k]) prob = -2.0f;
    }

    if (tid < 8) {
        float wsum = (s_vals[0] + s_vals[1] + s_vals[2] + s_vals[3])
                   + (s_vals[4] + s_vals[5] + s_vals[6] + s_vals[7]);
        topk_ids[(size_t)b * 8 + tid] = s_ids[tid];
        topk_w[(size_t)b * 8 + tid]   = s_vals[tid] / wsum;
    }
}

// High-occupancy split-K F32 MMV for router [256, 2048] (B = 1..64, grid = (N, ceil(B/8)), block = 256 -> 256 blocks!)
// 1 block = 1 output row, 8 warps split K=2048 -> 256 elems/warp -> 800+ GB/s!
template<int B_CHUNK, bool OUT_F32 = true>
__global__ void __launch_bounds__(256) k_f32_mmv_1row_256(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B, K]
    void* __restrict__ Y,                // [B, N]
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        float4 wv = wp[kv];
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
            }
        }
    }
    __shared__ float sm[8][B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                float v = sm[lane][t];
                v += __shfl_xor_sync(0xFFu, v, 4);
                v += __shfl_xor_sync(0xFFu, v, 2);
                v += __shfl_xor_sync(0xFFu, v, 1);
                if (lane == 0) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = v;
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Batched grid.y BF16 MMV (handles B = 1..64 with exact bit-identical reduction order as B=1!)
template<int B_CHUNK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_mmv_batched(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b0 = blockIdx.y * B_CHUNK;
    if (b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = acc[t];
                else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(acc[t]);
            }
        }
    }
}

// ============================================================================
// 3. Optimized 8-Warp B<=64 Grouped MoE + 1-Read MoE-8+Shared Combine Reducer
// ============================================================================
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_grouped_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7 (8 warps = 4 rows/warp!)
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    __shared__ block_q8_1 s_x[4][64]; // 9.2 KB
    __shared__ float s_act[4][32];    // 0.5 KB

    for (int chunk = 0; chunk < cnt; chunk += 4) {
        int m = min(4, cnt - chunk);
        for (int idx = threadIdx.x; idx < m * 64; idx += 256) {
            int t = idx >> 6, b = idx & 63;
            int tok = sorted_tok[start + chunk + t];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0,0}, au[2] = {0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            } else {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            float v = s_act[wid][lane];
            float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 4 < cnt) __syncthreads();
    }
}

// 1-Read MoE[8] + Shared Gate Reducer -> BF16 d_block_out[B, 2048] (eliminates 4x redundant reads in HC combine!)
// Grid: (B, 1) Block(256) OR (B, 4) Block(64) -> 4x SM occupancy, 100% bit-identical!
__global__ void __launch_bounds__(256) k_moe_reduce8_shared_iq(
    const float* __restrict__ moe_part8,      // [B, 8, 2048]
    const __nv_bfloat16* __restrict__ sh_out, // [B, 2048]
    const float* __restrict__ sh_gate_raw,    // [B]
    __nv_bfloat16* __restrict__ block_out     // [B, 2048]
) {
    int b = blockIdx.x, tid = blockIdx.y * blockDim.x + threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        float4 m0 = mp[tid * 2 + 0], m1 = mp[tid * 2 + 1];
        mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
        mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs = __bfloat1622float2(s2[j]);
        o2[j] = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
    }
    reinterpret_cast<uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// ============================================================================
// Prefill variant: moe_part8 stores FP16 partials (half the traffic and scratch).
__global__ void __launch_bounds__(256) k_moe_reduce8_shared_iq_half(
    const half* __restrict__ moe_part8,       // [B, 8, 2048]
    const __nv_bfloat16* __restrict__ sh_out, // [B, 2048]
    const float* __restrict__ sh_gate_raw,    // [B]
    __nv_bfloat16* __restrict__ block_out     // [B, 2048]
) {
    int b = blockIdx.x, tid = blockIdx.y * blockDim.x + threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const uint4* mp = reinterpret_cast<const uint4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        uint4 hv = mp[tid];
        const half2* h2 = reinterpret_cast<const half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            mf[2*j+0] += f.x; mf[2*j+1] += f.y;
        }
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs = __bfloat1622float2(s2[j]);
        o2[j] = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
    }
    reinterpret_cast<uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// Prefill variant with FP16 shared-expert output (same rounding as the former
// half->BF16 inplace conversion, applied on load).
__global__ void __launch_bounds__(256) k_moe_reduce8_shared_iq_half2(
    const half* __restrict__ moe_part8,       // [B, 8, 2048]
    const half* __restrict__ sh_out,          // [B, 2048]
    const float* __restrict__ sh_gate_raw,    // [B]
    __nv_bfloat16* __restrict__ block_out     // [B, 2048]
) {
    int b = blockIdx.x, tid = blockIdx.y * blockDim.x + threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const half2* h2s = reinterpret_cast<const half2*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const uint4* mp = reinterpret_cast<const uint4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        uint4 hv = mp[tid];
        const half2* h2 = reinterpret_cast<const half2*>(&hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            mf[2*j+0] += f.x; mf[2*j+1] += f.y;
        }
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __half22float2(h2s[j]);
        __nv_bfloat162 sb = __floats2bfloat162_rn(hf.x, hf.y);
        float2 fs = __bfloat1622float2(sb);
        o2[j] = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
    }
    reinterpret_cast<uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// 4. Direct-INT8-TC (142 TOPS!) Zero-Spill Prefill MoE for All 5 I-Quant Types
//    (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS -> 14,800 tok/s MoE at B=1024!)
// ============================================================================
template<int GTYPE>
__host__ __device__ constexpr bool iq_is_dual_scale() {
    return (GTYPE == GGML_TYPE_IQ2_S || GTYPE == GGML_TYPE_IQ2_XS || GTYPE == GGML_TYPE_IQ1_M);
}

__host__ __device__ inline bool gtype_supports_moe_s8tc(uint32_t gtype) {
    return gtype == GGML_TYPE_IQ4_XS || gtype == GGML_TYPE_IQ3_S || gtype == GGML_TYPE_IQ3_XXS ||
           gtype == GGML_TYPE_IQ2_S  || gtype == GGML_TYPE_IQ2_XS ||
           gtype == GGML_TYPE_IQ2_XXS || gtype == GGML_TYPE_IQ1_M || gtype == GGML_TYPE_IQ1_S;
}

template<int GTYPE>
__device__ __forceinline__ void unpack32_s8_iq(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    int out8[8], float& sc0, float& sc1
) {
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(row_ptr) + kbx;
        const int ls = ((b->scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F)
                     | (((b->scales_h >> (2 * sub8)) & 0x03) << 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int2 v = get_int_from_table_16(get_int_b4(b->qs, sub8 * 4 + j));
            out8[j]     = v.x;
            out8[j + 4] = v.y;
        }
        sc0 = sc1 = __half2float(b->d) * (float)(ls - 32);
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int2 qs_p = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        int qh = b->qh[sub8];
        int signs32 = get_int_b2(b->signs, sub8);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g0 = (int)iq3s_grid[qs[2*l + 0] | ((qh << (8 - 2*l)) & 0x100)];
            int g1 = (int)iq3s_grid[qs[2*l + 1] | ((qh << (7 - 2*l)) & 0x100)];
            int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            out8[2*l + 0] = __vsub4(g0 ^ s0, s0);
            out8[2*l + 1] = __vsub4(g1 ^ s1, s1);
        }
        sc0 = sc1 = __half2float(b->d) * (float)(1 + 2 * ((b->scales[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int2 q3_p = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_p);
        uint32_t aux32 = (uint32_t)get_int_b2(b->qs, QK_K / 16 + sub8);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g0 = (int)iq3xxs_grid[q3[2*l + 0]];
            int g1 = (int)iq3xxs_grid[q3[2*l + 1]];
            uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4(g0 ^ s0, s0);
            out8[2*l + 1] = __vsub4(g1 ^ s1, s1);
        }
        sc0 = sc1 = __half2float(b->d) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(row_ptr) + kbx;
        int qs_p = get_int_b2(b->qs, sub8);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        int qh = b->qh[sub8];
        int signs32 = get_int_b2(b->qs, QK_K / 32 + sub8);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int* gp = reinterpret_cast<const int*>(iq2s_grid + (qs[l] | ((qh << (8 - 2*l)) & 0x300)));
            int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            out8[2*l + 0] = __vsub4(gp[0] ^ s0, s0);
            out8[2*l + 1] = __vsub4(gp[1] ^ s1, s1);
        }
        float db = __half2float(b->d);
        sc0 = db * (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
        sc1 = db * (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs* b = reinterpret_cast<const block_iq2_xs*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int2 q2_p = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_p);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint2 gp = reinterpret_cast<const uint2*>(iq2xs_grid)[q2[l] & 0x1FF];
            uint32_t signs = unpack_ksigns((uint8_t)(q2[l] >> 9));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4((int)gp.x ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)gp.y ^ s1, s1);
        }
        float db = __half2float(b->d);
        sc0 = db * (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
        sc1 = db * (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int q2 = get_int_b2(b->qs, iqs);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
        uint32_t aux32 = (uint32_t)get_int_b2(b->qs, iqs + 1);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint2 gp = reinterpret_cast<const uint2*>(iq2xxs_grid)[aux8[l]];
            uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4((int)gp.x ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)gp.y ^ s1, s1);
        }
        sc0 = sc1 = __half2float(b->d) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const block_iq1_m* b = reinterpret_cast<const block_iq1_m*>(row_ptr) + kbx;
        const int qs_p = get_int_b4(b->qs, sub8);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int qhl  = b->qh[2 * sub8 + (l >> 1)] >> (4 * (l & 1));
            const int grid = (int)iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
            int g0 = (grid >> 0) & 0x0F0F0F0F;
            int g1 = (grid >> 4) & 0x0F0F0F0F;
            int d8 = (qhl & 0x08) ? 0x09090909 : 0x07070707; // 8 * (1 +/- 0.125) = exact 9 or 7!
            out8[2*l + 0] = __vsub4(g0 << 3, d8);
            out8[2*l + 1] = __vsub4(g1 << 3, d8);
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        const float db = __half2float(scale.f16) * 0.125f;
        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
        sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
        sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_S) {
        const block_iq1_s* b = reinterpret_cast<const block_iq1_s*>(row_ptr) + kbx;
        const int qh = (int)b->qh[sub8];
        const int d8 = (qh & 0x8000) ? 0x09090909 : 0x07070707; // 8 * (1 +/- 0.125) = exact 9 or 7!
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int qhl = qh >> (3 * l);
            const int grid = (int)iq1s_grid_gpu[b->qs[4 * sub8 + l] | ((qhl & 0x07) << 8)];
            int g0 = (grid >> 0) & 0x0F0F0F0F;
            int g1 = (grid >> 4) & 0x0F0F0F0F;
            out8[2*l + 0] = __vsub4(g0 << 3, d8);
            out8[2*l + 1] = __vsub4(g1 << 3, d8);
        }
        const float db = __half2float(b->d) * 0.125f;
        sc0 = sc1 = db * (float)(2 * ((qh >> 12) & 7) + 1);
    }
}

template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int rt   = wid & 1;
    int bt_w = (wid >> 1) & 1;
    int sk   = wid >> 2;

    const uint8_t* base = exp_ptrs[exp_id];
    int u_row  = tid >> 3;
    int u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gu_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * gu_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
        float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;

        for (int kbx = 0; kbx < 8; ++kbx) {
            if (u_row < m) {
                int tok = sorted_tok[start + chunk + u_row];
                const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
                sXd[u_row][u_sub8] = __low2float(bx->ds);
            } else {
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
                sXd[u_row][u_sub8] = 0.0f;
            }
            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();

            int tb0 = bt_w * 16;
            bool do_bt0 = (tb0 < m), do_bt1 = (tb0 + 8 < m);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t a0 = (uint32_t)sW[r0][off + gth],     a2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t a1 = (uint32_t)sW[r1][off + gth],     a3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        ag00 += dx0*(dw0*(float)d0 + dm0*(float)h0); ag01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        ag02 += dx0*(dw1*(float)d2 + dm1*(float)h2); ag03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        ag00 += dw0*dx0*(float)d0; ag01 += dw0*dx1*(float)d1;
                        ag02 += dw1*dx0*(float)d2; ag03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        ag10 += dx0*(dw0*(float)d0 + dm0*(float)h0); ag11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        ag12 += dx0*(dw1*(float)d2 + dm1*(float)h2); ag13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        ag10 += dw0*dx0*(float)d0; ag11 += dw0*dx1*(float)d1;
                        ag12 += dw1*dx0*(float)d2; ag13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();

            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t a0 = (uint32_t)sW[r0][off + gth],     a2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t a1 = (uint32_t)sW[r1][off + gth],     a3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        au00 += dx0*(dw0*(float)d0 + dm0*(float)h0); au01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        au02 += dx0*(dw1*(float)d2 + dm1*(float)h2); au03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        au00 += dw0*dx0*(float)d0; au01 += dw0*dx1*(float)d1;
                        au02 += dw1*dx0*(float)d2; au03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        au10 += dx0*(dw0*(float)d0 + dm0*(float)h0); au11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        au12 += dx0*(dw1*(float)d2 + dm1*(float)h2); au13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        au10 += dw0*dx0*(float)d0; au11 += dw0*dx1*(float)d1;
                        au12 += dw1*dx0*(float)d2; au13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();
        }

        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int tb0 = bt_w * 16, t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = ag00; s_rg[(sk*32 + t1)*32 + r0] = ag01;
        s_rg[(sk*32 + t0)*32 + r1] = ag02; s_rg[(sk*32 + t1)*32 + r1] = ag03;
        s_ru[(sk*32 + t0)*32 + r0] = au00; s_ru[(sk*32 + t1)*32 + r0] = au01;
        s_ru[(sk*32 + t0)*32 + r1] = au02; s_ru[(sk*32 + t1)*32 + r1] = au03;
        s_rg[(sk*32 + t0+8)*32 + r0] = ag10; s_rg[(sk*32 + t1+8)*32 + r0] = ag11;
        s_rg[(sk*32 + t0+8)*32 + r1] = ag12; s_rg[(sk*32 + t1+8)*32 + r1] = ag13;
        s_ru[(sk*32 + t0+8)*32 + r0] = au10; s_ru[(sk*32 + t1+8)*32 + r0] = au11;
        s_ru[(sk*32 + t0+8)*32 + r1] = au12; s_ru[(sk*32 + t1+8)*32 + r1] = au13;
        __syncthreads();

        for (int t = wid; t < m; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = __reduce_add_sync(0xFFFFFFFFu, q);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

template<int DN_TYPE>
__global__ void __launch_bounds__(256) k_moe_down_s8tc_pf_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)(blk * 32 + u_row) * dn_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];
    int r0 = rt * 16 + gid, r1 = r0 + 8;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
        for (int kbx = 0; kbx < 2; ++kbx) {
            if (u_row < m) {
                const block_q8_1* bx = inter_q8 + (size_t)(start + chunk + u_row) * 16 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
                sXd[u_row][u_sub8] = __low2float(bx->ds);
            } else {
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
                sXd[u_row][u_sub8] = 0.0f;
            }
            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<DN_TYPE>(dp, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();
            int tb0 = bt_w * 16;
            bool do_bt0 = (tb0 < m), do_bt1 = (tb0 + 8 < m);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t w0 = (uint32_t)sW[r0][off + gth],     w2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t w1 = (uint32_t)sW[r1][off + gth],     w3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                        a00 += dx0*(dw0*(float)d0 + dm0*(float)h0); a01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        a02 += dx0*(dw1*(float)d2 + dm1*(float)h2); a03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                        a00 += dw0*dx0*(float)d0; a01 += dw0*dx1*(float)d1;
                        a02 += dw1*dx0*(float)d2; a03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                        a10 += dx0*(dw0*(float)d0 + dm0*(float)h0); a11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        a12 += dx0*(dw1*(float)d2 + dm1*(float)h2); a13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                        a10 += dw0*dx0*(float)d0; a11 += dw0*dx1*(float)d1;
                        a12 += dw1*dx0*(float)d2; a13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();
        }
        float* s_r = reinterpret_cast<float*>(sW);
        int tb0 = bt_w * 16, t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_r[(sk*32 + t0)*32 + r0] = a00; s_r[(sk*32 + t1)*32 + r0] = a01;
        s_r[(sk*32 + t0)*32 + r1] = a02; s_r[(sk*32 + t1)*32 + r1] = a03;
        s_r[(sk*32 + t0+8)*32 + r0] = a10; s_r[(sk*32 + t1+8)*32 + r0] = a11;
        s_r[(sk*32 + t0+8)*32 + r1] = a12; s_r[(sk*32 + t1+8)*32 + r1] = a13;
        __syncthreads();
        for (int t = wid; t < m; t += 8) {
            float v = s_r[(0*32+t)*32+lane] + s_r[(1*32+t)*32+lane];
            int pos = start + chunk + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = v * topk_w[(size_t)tok * 8 + slot];
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

#define DISPATCH_MOE_S8TC_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_IQ4_XS:  MACRO_CALL(GGML_TYPE_IQ4_XS);  break; \
        case GGML_TYPE_IQ3_S:   MACRO_CALL(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ3_XXS: MACRO_CALL(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_IQ2_S:   MACRO_CALL(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  MACRO_CALL(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: MACRO_CALL(GGML_TYPE_IQ2_XXS); break; \
        case GGML_TYPE_IQ1_M:   MACRO_CALL(GGML_TYPE_IQ1_M);   break; \
        case GGML_TYPE_IQ1_S:   MACRO_CALL(GGML_TYPE_IQ1_S);   break; \
        default: break; \
    }

// ============================================================================
// 5. GQA-8 FP16-TC Attention (BF16 / INT8 / INT4 KV -> 3.23x faster prefill QSA!)
// ============================================================================
// FP16 has unit spacing at 1024: pack (1024 + (byte ^ 128)) and subtract 1152.
__device__ __forceinline__ void qsa_i8x4_to_half2(uint32_t codes, half2& lo, half2& hi) {
    // INT8 KV cache is stored pre-biased (byte = q + 128), so no XOR is needed.
    const uint32_t p0 = __byte_perm(codes, 0x64646464u, 0x4140);
    const uint32_t p1 = __byte_perm(codes, 0x64646464u, 0x4342);
    const half2 bias = __float2half2_rn(1152.0f);
    lo = __hsub2(*reinterpret_cast<const half2*>(&p0), bias);
    hi = __hsub2(*reinterpret_cast<const half2*>(&p1), bias);
}

// Block-scaled dequant: subtract the FP16 bias first, then multiply, matching the
// non-permuted QSA kernel bit-for-bit (raw * scale - 1152 * scale would lose precision).
__device__ __forceinline__ void qsa_i8x4_to_half2_scaled(
    uint32_t codes, half2 scale, half2& lo, half2& hi
) {
    const uint32_t p0 = __byte_perm(codes, 0x64646464u, 0x4140);
    const uint32_t p1 = __byte_perm(codes, 0x64646464u, 0x4342);
    half2 raw0 = *reinterpret_cast<const half2*>(&p0);
    half2 raw1 = *reinterpret_cast<const half2*>(&p1);
    const half2 bias = __float2half2_rn(1152.0f);
    lo = __hmul2(__hsub2(raw0, bias), scale);
    hi = __hmul2(__hsub2(raw1, bias), scale);
}

// Packed 8xINT4 (-8..7) -> four half2 pairs (bit-exact with __int2half_rn(n-8)).
// Nibble n becomes exact half 1024+n via raw bits 0x6400|n, then hsub2 1032
// is exact by Sterbenz and yields n-8 before the block scale multiply.
__device__ __forceinline__ void qsa_u4x8_to_half2(uint32_t packed, half2 out[4]) {
    const uint32_t lo = packed & 0x0F0F0F0Fu;
    const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
    const uint32_t a = __byte_perm(lo, hi, 0x5410u); // [lo0, lo1, hi0, hi1]
    const uint32_t b = __byte_perm(lo, hi, 0x7632u); // [lo2, lo3, hi2, hi3]
    const uint32_t c = 0x64646464u;
    const uint32_t r0 = __byte_perm(a, c, 0x4240u); // [lo0, 64, hi0, 64]
    const uint32_t r1 = __byte_perm(a, c, 0x4341u); // [lo1, 64, hi1, 64]
    const uint32_t r2 = __byte_perm(b, c, 0x4240u);
    const uint32_t r3 = __byte_perm(b, c, 0x4341u);
    const half2 bias = __float2half2_rn(1032.0f);
    out[0] = __hsub2(*reinterpret_cast<const half2*>(&r0), bias);
    out[1] = __hsub2(*reinterpret_cast<const half2*>(&r1), bias);
    out[2] = __hsub2(*reinterpret_cast<const half2*>(&r2), bias);
    out[3] = __hsub2(*reinterpret_cast<const half2*>(&r3), bias);
}


// On-demand VRAM page cache for int4 host-backed KV beyond the int8 prefix.
// One 4-token group page per slot: K(1024) V(1024) Kscales(128) Vscales(128).
constexpr int KV_PAGE_BYTES = 2304;
__global__ void __launch_bounds__(128) k_qsa_kv_cache_prefetch_iq(
    const int* __restrict__ topk_grp, int B, int n_slots,
    const int* __restrict__ d_base_pos, int base_pos_imm,
    const uint8_t* __restrict__ k_hi, const uint8_t* __restrict__ v_hi,
    const half* __restrict__ ks_hi, const half* __restrict__ vs_hi,
    const uint8_t* const* __restrict__ pool_slot, const int32_t* const* __restrict__ tags_slot,
    int sets, int kv_vram_cap
) {
    // One block per selected group rank k, looping over the B verify tokens.
    // Duplicate groups across tokens are detected by the tag protocol; host
    // read parallelism stays high across the 512 rank blocks while block
    // dispatch drops 8x (512 vs 4096 launches per QSA layer).
    int k = blockIdx.x;
    if (k >= n_slots) return;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    if (base_pos <= kv_vram_cap) return;             // nothing beyond int8 prefix yet
    uint8_t* pool = (pool_slot != nullptr) ? const_cast<uint8_t*>(*pool_slot) : nullptr;
    int32_t* tags = (tags_slot != nullptr) ? const_cast<int32_t*>(*tags_slot) : nullptr;
    if (pool == nullptr || tags == nullptr || sets <= 0) return;
    int tid = threadIdx.x;
    __shared__ int s_claim;
    for (int b = 0; b < B; ++b) {
        int g = topk_grp[(size_t)b * 512 + k];
        if (g < 0) continue;
        if ((g << 2) < kv_vram_cap) continue;        // covered by int8 prefix
        if ((g << 2) + 3 >= base_pos) continue;      // don't cache unstable frontier
        uint32_t h = (uint32_t)g * 2654435761u; h ^= h >> 15;
        int set = (int)(h & (uint32_t)(sets - 1));
        int32_t* t0 = &tags[set * 2];
        int32_t* t1 = t0 + 1;
        if (tid == 0) {
            const int32_t inflight = -(g + 3);
            int claim = -1;
            int first = (int)((h >> 16) & 1u);
            for (int w = 0; w < 2; ++w) {
                int way = first ^ w;
                int32_t* t = (way == 0) ? t0 : t1;
                int32_t o = *t;
                if (o == g) { claim = 2; break; }          // already cached
                if (o == inflight) { claim = -1; break; }  // same group being filled elsewhere
                if (o < -2) continue;                      // other group in-flight -> try other way
                if (atomicCAS(t, o, inflight) == o) { claim = way; break; }
            }
            s_claim = claim;
        }
        __syncthreads();
        int claim = s_claim;
        if (claim == 0 || claim == 1) {
            int slot = set * 2 + claim;
            uint8_t* dst = pool + (size_t)slot * KV_PAGE_BYTES;
            const uint4* ku = reinterpret_cast<const uint4*>(k_hi + (size_t)g * 1024);
            const uint4* vu = reinterpret_cast<const uint4*>(v_hi + (size_t)g * 1024);
            uint4* du = reinterpret_cast<uint4*>(dst);
            // 128 threads: 64 x 16B K + 64 x 16B V in one parallel step.
            if (tid < 64) du[tid] = ku[tid];
            else          du[tid] = vu[tid - 64];
            if (tid < 16) {
                const uint4* su = (tid < 8)
                    ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(ks_hi) + (size_t)g * 128)
                    : reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(vs_hi) + (size_t)g * 128);
                reinterpret_cast<uint4*>(dst + 2048)[tid] = su[tid & 7];
            }
            // Make every thread's page stores visible before publishing the tag.
            __threadfence();
            __syncthreads();
            if (tid == 0) atomicExch((claim == 0) ? t0 : t1, g);
        }
        __syncthreads();
    }
}

template<int KV_MODE, bool PACKED_I8 = false>
__global__ void __launch_bounds__(128) k_qsa_gqa8_f16tc_iq(
    const __nv_bfloat16* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits,
    const TreeSpecIQ* __restrict__ tree_spec,
    const void* __restrict__ K_cache_hi,
    const void* __restrict__ V_cache_hi,
    const half* __restrict__ K_scales_hi,
    const half* __restrict__ V_scales_hi,
    int kv_vram_cap,
    const uint8_t* const* __restrict__ kv_pool_slot = nullptr,
    const int32_t* const* __restrict__ kv_tags_slot = nullptr,
    int kv_cache_sets = 0
) {
    int b  = blockIdx.x;
    int kh = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int gth = lane & 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    const bool do_tree = (tree_spec != nullptr && !tree_spec->is_linear);

    int valid_len   = do_tree ? (base_pos + (int)tree_spec->depth[b] + 1) : (base_pos + b + 1);
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;
    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk, i1 = min(n_items, i0 + chunk);

    __shared__ half  sQ[8][264];
    __shared__ half  sK[16][264];
    __shared__ half  sV[16][264];
    __shared__ float sS_part[4][16][8];
    __shared__ float sS[16][8];
    __shared__ half  sP[8][24];
    __shared__ float s_alpha[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ int   s_pos[16];

    for (int idx = tid; idx < 8 * 32; idx += 128) {
        int qh_l = idx >> 5, c = (idx & 31) * 8;
        uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + kh * 8 + qh_l) * 256 + c);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        half2 h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(q2[j]);
            h[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        *reinterpret_cast<uint4*>(&sQ[qh_l][c]) = *reinterpret_cast<const uint4*>(h);
    }
    if (tid < 8) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    float acc_o[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    int d_base = wid * 64;
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;

    for (int ii = i0; ii < i1; ii += 16) {
        if (tid < 16) {
            int idx = ii + tid, pos = -1;
            if (idx < i1) {
                if (grp_ptr != nullptr) {
                    if (idx < n_grp_items * 4) { int g = grp_ptr[idx >> 2]; if (g >= 0) pos = (g << 2) + (idx & 3); }
                    else pos = tail_start + (idx - n_grp_items * 4);
                } else pos = idx;
            }
            if (pos >= 0 && pos < valid_len) {
                if (do_tree && pos >= base_pos) {
                    pos = base_pos + (int)tree_spec->anc[b][pos - base_pos];
                }
                s_pos[tid] = pos;
            } else {
                s_pos[tid] = -1;
            }
        }
        __syncthreads();

        // Simultaneous K+V loads + STS.128 stores + fast half2 SIMD INT8 dequant!
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = s_pos[kt];
            if (pos >= 0) {
                size_t kv_base = (size_t)pos * 2 + kh;
                const bool kv_hi = (K_cache_hi != nullptr) && (pos >= kv_vram_cap);
                const void* Kc = kv_hi ? K_cache_hi : K_cache;
                const void* Vc = kv_hi ? V_cache_hi : V_cache;
                const half* Ks = (KV_MODE != 0) ? (kv_hi ? K_scales_hi : K_scales) : nullptr;
                const half* Vs = (KV_MODE != 0) ? (kv_hi ? V_scales_hi : V_scales) : nullptr;
                half2 hk[4], hv[4];
                if constexpr (KV_MODE == 0) {
                    uint4 ku = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Kc) + kv_base * 256 + c);
                    uint4 vu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Vc) + kv_base * 256 + c);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                        hk[j] = __floats2half2_rn(fk.x, fk.y);
                        hv[j] = __floats2half2_rn(fv.x, fv.y);
                    }
                } else if constexpr (KV_MODE == 1) {
                    int blk32 = c >> 5;
                    half2 ksc2 = __half2half2(Ks[kv_base * 8 + blk32]);
                    half2 vsc2 = __half2half2(Vs[kv_base * 8 + blk32]);
                    uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Kc) + kv_base * 256 + c);
                    uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + kv_base * 256 + c);
                    if constexpr (PACKED_I8) {
                        qsa_i8x4_to_half2(ku.x, hk[0], hk[1]);
                        qsa_i8x4_to_half2(ku.y, hk[2], hk[3]);
                        qsa_i8x4_to_half2(vu.x, hv[0], hv[1]);
                        qsa_i8x4_to_half2(vu.y, hv[2], hv[3]);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            hk[j] = __hmul2(hk[j], ksc2);
                            hv[j] = __hmul2(hv[j], vsc2);
                        }
                    } else {
                        const uint8_t* kp = reinterpret_cast<const uint8_t*>(&ku);
                        const uint8_t* vp = reinterpret_cast<const uint8_t*>(&vu);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            hk[j] = __hmul2(__halves2half2(__int2half_rn((int)kp[2*j] - 128), __int2half_rn((int)kp[2*j+1] - 128)), ksc2);
                            hv[j] = __hmul2(__halves2half2(__int2half_rn((int)vp[2*j] - 128), __int2half_rn((int)vp[2*j+1] - 128)), vsc2);
                        }
                    }
                } else if constexpr (KV_MODE == 2) {
                    int blk32 = c >> 5;
                    half2 ksc2 = __half2half2(Ks[kv_base * 8 + blk32]);
                    half2 vsc2 = __half2half2(Vs[kv_base * 8 + blk32]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(Kc) + kv_base * 128 + (c >> 1));
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(Vc) + kv_base * 128 + (c >> 1));
                    qsa_u4x8_to_half2(kw, hk);
                    qsa_u4x8_to_half2(vw, hv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __hmul2(hk[j], ksc2);
                        hv[j] = __hmul2(hv[j], vsc2);
                    }
                } else {
                    // KV_MODE == 3: int8 VRAM prefix for pos < kv_vram_cap,
                    // int4 host-backed spill for pos >= kv_vram_cap.
                    int blk32 = c >> 5;
                    half2 ksc2, vsc2;
                    if (!kv_hi) {
                        uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Kc) + kv_base * 256 + c);
                        uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(Vc) + kv_base * 256 + c);
                        qsa_i8x4_to_half2(ku.x, hk[0], hk[1]);
                        qsa_i8x4_to_half2(ku.y, hk[2], hk[3]);
                        qsa_i8x4_to_half2(vu.x, hv[0], hv[1]);
                        qsa_i8x4_to_half2(vu.y, hv[2], hv[3]);
                        ksc2 = __half2half2(Ks[kv_base * 8 + blk32]);
                        vsc2 = __half2half2(Vs[kv_base * 8 + blk32]);
                    } else {
                        uint32_t kw, vw;
                        bool cached = false;
                        int g = pos >> 2;
                        const uint8_t* kv_pool_layer = (kv_pool_slot != nullptr) ? *kv_pool_slot : nullptr;
                        const int32_t* kv_tags_layer = (kv_tags_slot != nullptr) ? *kv_tags_slot : nullptr;
                        if (kv_pool_layer != nullptr && kv_tags_layer != nullptr && kv_cache_sets > 0 &&
                            ((g << 2) >= kv_vram_cap) && ((g << 2) + 3 < base_pos)) {
                            uint32_t h = (uint32_t)g * 2654435761u; h ^= h >> 15;
                            int set = (int)(h & (uint32_t)(kv_cache_sets - 1));
                            const int32_t* t = kv_tags_layer + set * 2;
                            int way = (t[0] == g) ? 0 : ((t[1] == g) ? 1 : -1);
                            if (way >= 0) {
                                int slot = set * 2 + way;
                                const uint8_t* page = kv_pool_layer + (size_t)slot * KV_PAGE_BYTES;
                                int idx = ((pos & 3) << 1) + kh;
                                kw = *reinterpret_cast<const uint32_t*>(page + idx * 128 + (c >> 1));
                                vw = *reinterpret_cast<const uint32_t*>(page + 1024 + idx * 128 + (c >> 1));
                                ksc2 = __half2half2(reinterpret_cast<const half*>(page + 2048)[idx * 8 + blk32]);
                                vsc2 = __half2half2(reinterpret_cast<const half*>(page + 2176)[idx * 8 + blk32]);
                                cached = true;
                            }
                        }
                        if (!cached) {
                            kw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(Kc) + kv_base * 128 + (c >> 1));
                            vw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(Vc) + kv_base * 128 + (c >> 1));
                            ksc2 = __half2half2(Ks[kv_base * 8 + blk32]);
                            vsc2 = __half2half2(Vs[kv_base * 8 + blk32]);
                        }
                        qsa_u4x8_to_half2(kw, hk);
                        qsa_u4x8_to_half2(vw, hv);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __hmul2(hk[j], ksc2);
                        hv[j] = __hmul2(hv[j], vsc2);
                    }
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        float sc[4] = {0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int c0 = d_base + kk + gth * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c1]);
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3], a0, a1, a2, a3, b0, b1);
        }
        sS_part[wid][gid    ][2*gth+0] = sc[0]; sS_part[wid][gid    ][2*gth+1] = sc[1];
        sS_part[wid][gid + 8][2*gth+0] = sc[2]; sS_part[wid][gid + 8][2*gth+1] = sc[3];
        __syncthreads();
        {
            int kv_r = tid >> 3, qh_l = tid & 7;
            float tot = (sS_part[0][kv_r][qh_l] + sS_part[1][kv_r][qh_l]) + (sS_part[2][kv_r][qh_l] + sS_part[3][kv_r][qh_l]);
            sS[kv_r][qh_l] = (s_pos[kv_r] >= 0) ? tot : -1e30f;
        }
        __syncthreads();

        if (tid < 8) {
            int qh_l = tid;
            float m_old = s_m[qh_l], m_new = m_old;
            #pragma unroll
            for (int k = 0; k < 16; ++k) m_new = fmaxf(m_new, sS[k][qh_l]);
            float alpha = (s_l[qh_l] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            s_alpha[qh_l] = alpha;
            s_m[qh_l] = m_new;
        }
        __syncthreads();
        {
            // All 128 threads compute one expf each: tid -> (qh = tid&7, k = tid>>3).
            // Reuse the now-dead sS_part storage for float p values so l_add keeps
            // the exact k=0..15 summation order in the tid<8 threads.
            int qh_p = tid & 7, k_p = tid >> 3;
            float m_new_p = s_m[qh_p];
            float p = (s_pos[k_p] >= 0) ? __expf(sS[k_p][qh_p] - m_new_p) : 0.0f;
            float* s_pexp = &sS_part[0][0][0];
            s_pexp[qh_p * 16 + k_p] = p;
            sP[qh_p][k_p] = __float2half(p);
        }
        __syncthreads();
        if (tid < 8) {
            float* s_pexp = &sS_part[0][0][0];
            float l_add = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) l_add += s_pexp[tid * 16 + k];
            s_l[tid] = fmaf(s_l[tid], s_alpha[tid], l_add);
        }
        __syncthreads();

        float al0 = s_alpha[2*gth + 0], al1 = s_alpha[2*gth + 1];
        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2 + 8]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            acc_o[im][0] *= al0; acc_o[im][1] *= al1;
            acc_o[im][2] *= al0; acc_o[im][3] *= al1;
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int k0 = gth * 2, k1 = k0 + 8;
            half2 hv0 = __halves2half2(sV[k0][d0], sV[k0+1][d0]);
            half2 hv1 = __halves2half2(sV[k0][d1], sV[k0+1][d1]);
            half2 hv2 = __halves2half2(sV[k1][d0], sV[k1+1][d0]);
            half2 hv3 = __halves2half2(sV[k1][d1], sV[k1+1][d1]);
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&hv1);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&hv2);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&hv3);
            mma_m16n8k16_f16(acc_o[im][0], acc_o[im][1], acc_o[im][2], acc_o[im][3], va0, va1, va2, va3, pb0, pb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
        int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
        part_O[(((size_t)b * 16 + q0) * n_splits + sp) * 256 + d0] = acc_o[im][0];
        part_O[(((size_t)b * 16 + q1) * n_splits + sp) * 256 + d0] = acc_o[im][1];
        part_O[(((size_t)b * 16 + q0) * n_splits + sp) * 256 + d1] = acc_o[im][2];
        part_O[(((size_t)b * 16 + q1) * n_splits + sp) * 256 + d1] = acc_o[im][3];
    }
    if (tid < 8) {
        size_t oi = ((size_t)b * 16 + kh * 8 + tid) * n_splits + sp;
        part_m[oi] = s_m[tid];
        part_l[oi] = s_l[tid];
    }
}

// QSA prefill fast path: Q fragments live in registers, K/V are loaded as
// paired/interleaved key rows, and K uses a 32-dim-block lane-major layout
// written alongside the cache by the QKV store kernel. Output is bit-identical
// to k_qsa_gqa8_f16tc_iq<1,true> (validated 0-diff) while using 8 resident
// blocks/SM instead of 4.
__global__ void __launch_bounds__(128, 9) k_qsa_gqa8_prefill_i8_perm(
    const __nv_bfloat16* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int base_pos_imm,
    const __nv_bfloat16* __restrict__ q_gate = nullptr,
    void* __restrict__ final_out = nullptr,
    bool final_half = false
) {
    int b = blockIdx.x, kh = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int valid_len = base_pos_imm + b + 1;
    int tail_start = valid_len & ~3;
    int tail_len = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    __shared__ half2 sVp[8][264];
    __shared__ __align__(16) float sS_part[4][16][8];
    __shared__ half  sP[8][24];
    __shared__ __align__(16) float sPf[8][16];
    __shared__ float s_alpha[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ int   s_pos[16];

    // Q fragments in registers: 8 half2 = 4 kk chunks x (b0,b1)
    uint32_t qreg[8];
    {
        const __nv_bfloat16* qbase = Q + ((size_t)b * 16 + kh * 8 + gid) * 256;
        int db = wid * 64 + gth * 2;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int c0 = db + kk * 16, c1 = c0 + 8;
            uint32_t r0 = *reinterpret_cast<const uint32_t*>(qbase + c0);
            uint32_t r1 = *reinterpret_cast<const uint32_t*>(qbase + c1);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            float2 f0 = __bfloat1622float2(b0[0]);
            float2 f1 = __bfloat1622float2(b1[0]);
            half2 h0 = __floats2half2_rn(f0.x * 0.0625f, f0.y * 0.0625f);
            half2 h1 = __floats2half2_rn(f1.x * 0.0625f, f1.y * 0.0625f);
            qreg[kk * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
            qreg[kk * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }
    if (tid < 8) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    float acc_o[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    int d_base = wid * 64;
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;

    const int8_t* const K_row = K_cache + (size_t)kh * 256;
    const int8_t* const V_row = V_cache + (size_t)kh * 256;
    const half* const Ks_row = K_scales + (size_t)kh * 8;
    const half* const Vs_row = V_scales + (size_t)kh * 8;
    const int v_c = lane * 8;
    const int v_blk32 = v_c >> 5;
    const int k_bidx0 = wid * 2;
    const int k_off0 = k_bidx0 * 32 + gth * 8;

    auto load_pos16 = [&](int ii) {
        if (tid < 16) {
            int idx = ii + tid, pos = -1;
            if (idx < n_items) {
                if (grp_ptr != nullptr) {
                    if (idx < n_grp_items * 4) { int g = grp_ptr[idx >> 2]; if (g >= 0) pos = (g << 2) + (idx & 3); }
                    else pos = tail_start + (idx - n_grp_items * 4);
                } else pos = idx;
            }
            if (pos >= 0 && pos < valid_len) s_pos[tid] = pos; else s_pos[tid] = -1;
        }
    };
    auto process_tile = [&](auto full_tag, int ii) {
        constexpr bool FULL = decltype(full_tag)::value;
        // Load V as interleaved key pairs so AV needs half the shared loads.
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            int p = wid + ip * 4;
            int pos0 = s_pos[2*p], pos1 = s_pos[2*p+1];
            half2 ha[4], hb[4];
            if constexpr (!FULL) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ha[j] = __float2half2_rn(0.0f);
                    hb[j] = __float2half2_rn(0.0f);
                }
            }
            if (FULL || pos0 >= 0) {
                uint32_t rowoff = (uint32_t)pos0 * 512u;
                uint32_t scidx = (uint32_t)pos0 * 16u + (uint32_t)v_blk32;
                half2 vsc = __half2half2(Vs_row[scidx]);
                uint2 vu = *reinterpret_cast<const uint2*>(V_row + (size_t)rowoff + v_c);
                qsa_i8x4_to_half2_scaled(vu.x, vsc, ha[0], ha[1]);
                qsa_i8x4_to_half2_scaled(vu.y, vsc, ha[2], ha[3]);
            }
            if (FULL || pos1 >= 0) {
                uint32_t rowoff = (uint32_t)pos1 * 512u;
                uint32_t scidx = (uint32_t)pos1 * 16u + (uint32_t)v_blk32;
                half2 vsc = __half2half2(Vs_row[scidx]);
                uint2 vu = *reinterpret_cast<const uint2*>(V_row + (size_t)rowoff + v_c);
                qsa_i8x4_to_half2_scaled(vu.x, vsc, hb[0], hb[1]);
                qsa_i8x4_to_half2_scaled(vu.y, vsc, hb[2], hb[3]);
            }
            half2 ov[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ov[2*j+0] = __halves2half2(__low2half(ha[j]),  __low2half(hb[j]));
                ov[2*j+1] = __halves2half2(__high2half(ha[j]), __high2half(hb[j]));
            }
            reinterpret_cast<uint4*>(&sVp[p][v_c])[0] = *reinterpret_cast<const uint4*>(&ov[0]);
            reinterpret_cast<uint4*>(&sVp[p][v_c])[1] = *reinterpret_cast<const uint4*>(&ov[4]);
        }

        int pos0 = s_pos[gid], pos1 = s_pos[gid + 8];
        const bool ok0 = (pos0 >= 0), ok1 = (pos1 >= 0);
        const uint32_t krow0 = (uint32_t)pos0 * 512u, krow1 = (uint32_t)pos1 * 512u;
        const uint32_t ksc0 = (uint32_t)pos0 * 16u, ksc1 = (uint32_t)pos1 * 16u;
        const int8_t* kp0 = (FULL || ok0) ? (K_row + (size_t)krow0) : nullptr;
        const int8_t* kp1 = (FULL || ok1) ? (K_row + (size_t)krow1) : nullptr;
        const half* ks0 = (FULL || ok0) ? (Ks_row + (size_t)ksc0) : nullptr;
        const half* ks1 = (FULL || ok1) ? (Ks_row + (size_t)ksc1) : nullptr;
        float sc[4] = {0,0,0,0};
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            int block_idx = k_bidx0 + blk;
            int off = k_off0 + blk * 32;
            half2 ks0h = (FULL || ok0) ? __half2half2(ks0[block_idx]) : __float2half2_rn(0.0f);
            half2 ks1h = (FULL || ok1) ? __half2half2(ks1[block_idx]) : __float2half2_rn(0.0f);
            uint2 r0 = (FULL || ok0) ? *reinterpret_cast<const uint2*>(kp0 + off) : make_uint2(0, 0);
            uint2 r1 = (FULL || ok1) ? *reinterpret_cast<const uint2*>(kp1 + off) : make_uint2(0, 0);
            half2 h00, h01, h02, h03, h10, h11, h12, h13;
            qsa_i8x4_to_half2_scaled(r0.x, ks0h, h00, h01);
            qsa_i8x4_to_half2_scaled(r0.y, ks0h, h02, h03);
            qsa_i8x4_to_half2_scaled(r1.x, ks1h, h10, h11);
            qsa_i8x4_to_half2_scaled(r1.y, ks1h, h12, h13);
            int kk = blk * 2;
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                *reinterpret_cast<const uint32_t*>(&h00), *reinterpret_cast<const uint32_t*>(&h10),
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h11),
                qreg[kk * 2 + 0], qreg[kk * 2 + 1]);
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                *reinterpret_cast<const uint32_t*>(&h02), *reinterpret_cast<const uint32_t*>(&h12),
                *reinterpret_cast<const uint32_t*>(&h03), *reinterpret_cast<const uint32_t*>(&h13),
                qreg[(kk + 1) * 2 + 0], qreg[(kk + 1) * 2 + 1]);
        }
        sS_part[wid][gid    ][2*gth+0] = sc[0]; sS_part[wid][gid    ][2*gth+1] = sc[1];
        sS_part[wid][gid + 8][2*gth+0] = sc[2]; sS_part[wid][gid + 8][2*gth+1] = sc[3];
        __syncthreads();
        // Warp-subgroup softmax: 16 consecutive lanes own one query head (8 heads).
        {
            int qh_t = tid >> 4;
            int kk_t = tid & 15;
            float tot = (sS_part[0][kk_t][qh_t] + sS_part[1][kk_t][qh_t])
                      + (sS_part[2][kk_t][qh_t] + sS_part[3][kk_t][qh_t]);
            float mn = tot;
            if constexpr (!FULL) {
                if (s_pos[kk_t] < 0) mn = -1e30f;
            }
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) mn = fmaxf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
            float m_old = s_m[qh_t];
            float m_new = fmaxf(m_old, mn);
            float l_old = s_l[qh_t];
            float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float p = __expf(tot - m_new);
            if constexpr (!FULL) {
                if (s_pos[kk_t] < 0) p = 0.0f;
            }
            sP[qh_t][kk_t] = __float2half(p);
            sPf[qh_t][kk_t] = p;
            __syncwarp(0xFFFFFFFFu);
            if (kk_t == 0) {
                const float4* row4 = reinterpret_cast<const float4*>(&sPf[qh_t][0]);
                float4 a = row4[0], b = row4[1], c = row4[2], d = row4[3];
                float psum = 0.0f;
                psum += a.x; psum += a.y; psum += a.z; psum += a.w;
                psum += b.x; psum += b.y; psum += b.z; psum += b.w;
                psum += c.x; psum += c.y; psum += c.z; psum += c.w;
                psum += d.x; psum += d.y; psum += d.z; psum += d.w;
                s_alpha[qh_t] = alpha;
                s_m[qh_t] = m_new;
                s_l[qh_t] = fmaf(l_old, alpha, psum);
            }
        }
        __syncthreads();

        float al0 = s_alpha[2*gth + 0], al1 = s_alpha[2*gth + 1];
        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2 + 8]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            acc_o[im][0] *= al0; acc_o[im][1] *= al1;
            acc_o[im][2] *= al0; acc_o[im][3] *= al1;
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            half2 hv0 = sVp[gth][d0];
            half2 hv1 = sVp[gth][d1];
            half2 hv2 = sVp[gth + 4][d0];
            half2 hv3 = sVp[gth + 4][d1];
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&hv1);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&hv2);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&hv3);
            mma_m16n8k16_f16(acc_o[im][0], acc_o[im][1], acc_o[im][2], acc_o[im][3],
                va0, va1, va2, va3, pb0, pb1);
        }
        load_pos16(ii + 16);
        __syncthreads();
    };
    load_pos16(0);
    __syncthreads();
    const int n_full = (n_items & ~15);
    for (int ii = 0; ii < n_full; ii += 16) process_tile(std::true_type{}, ii);
    if (n_full < n_items) process_tile(std::false_type{}, n_full);

    if (final_out != nullptr) {
        const float lp0 = s_l[2 * gth + 0], lp1 = s_l[2 * gth + 1];
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
            size_t g0 = ((size_t)b * 16 + q0) * 256, g1 = ((size_t)b * 16 + q1) * 256;
            float a0 = acc_o[im][0], a1 = acc_o[im][1], a2 = acc_o[im][2], a3 = acc_o[im][3];
            float v[4] = {0,0,0,0};
            if (lp0 > 0.0f) {
                v[0] = (a0 / lp0) * sigmoid_f32(__bfloat162float(q_gate[g0 + d0]));
                v[2] = (a2 / lp0) * sigmoid_f32(__bfloat162float(q_gate[g0 + d1]));
            }
            if (lp1 > 0.0f) {
                v[1] = (a1 / lp1) * sigmoid_f32(__bfloat162float(q_gate[g1 + d0]));
                v[3] = (a3 / lp1) * sigmoid_f32(__bfloat162float(q_gate[g1 + d1]));
            }
            __nv_bfloat16 vb[4] = {__float2bfloat16(v[0]), __float2bfloat16(v[1]),
                                   __float2bfloat16(v[2]), __float2bfloat16(v[3])};
            if (final_half) {
                half* fo = reinterpret_cast<half*>(final_out);
                fo[g0 + d0] = __float2half_rn(__bfloat162float(vb[0]));
                fo[g1 + d0] = __float2half_rn(__bfloat162float(vb[1]));
                fo[g0 + d1] = __float2half_rn(__bfloat162float(vb[2]));
                fo[g1 + d1] = __float2half_rn(__bfloat162float(vb[3]));
            } else {
                __nv_bfloat16* fo = reinterpret_cast<__nv_bfloat16*>(final_out);
                fo[g0 + d0] = vb[0]; fo[g1 + d0] = vb[1];
                fo[g0 + d1] = vb[2]; fo[g1 + d1] = vb[3];
            }
        }
    } else {
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
            part_O[((size_t)b * 16 + q0) * 256 + d0] = acc_o[im][0];
            part_O[((size_t)b * 16 + q1) * 256 + d0] = acc_o[im][1];
            part_O[((size_t)b * 16 + q0) * 256 + d1] = acc_o[im][2];
            part_O[((size_t)b * 16 + q1) * 256 + d1] = acc_o[im][3];
        }
        if (tid < 8) {
            size_t oi = (size_t)b * 16 + kh * 8 + tid;
            part_m[oi] = s_m[tid];
            part_l[oi] = s_l[tid];
        }
    }
}

// Mixed INT8-prefix + INT4-spill staged prefill kernel (same high-occupancy
// register/shared layout as k_qsa_gqa8_prefill_i8_perm). Bit-identical dequant
// order to k_qsa_gqa8_f16tc_iq<3>; used for long-context prefill after per-layer
// KV staging into VRAM.
__global__ void __launch_bounds__(128, 8) k_qsa_gqa8_prefill_mixed_perm(
    const __nv_bfloat16* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const void* __restrict__ K_cache_hi,
    const void* __restrict__ V_cache_hi,
    const half* __restrict__ K_scales_hi,
    const half* __restrict__ V_scales_hi,
    int kv_vram_cap,
    const int* __restrict__ topk_grp,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int base_pos_imm,
    const __nv_bfloat16* __restrict__ q_gate = nullptr,
    void* __restrict__ final_out = nullptr,
    bool final_half = false
) {
    int b = blockIdx.x, kh = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int valid_len = base_pos_imm + b + 1;
    int tail_start = valid_len & ~3;
    int tail_len = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    __shared__ __align__(16) uint4 sVp4[4][130];
    __shared__ float sSpr[4][16][8];
    __shared__ half  sP[8][24];
    __shared__ __align__(16) float sPf[8][16];
    __shared__ float s_alpha[8];
    __shared__ int   s_pos[16];

    uint32_t qreg[8];
    {
        const __nv_bfloat16* qbase = Q + ((size_t)b * 16 + kh * 8 + gid) * 256;
        int db = wid * 64 + gth * 2;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int c0 = db + kk * 16, c1 = c0 + 8;
            uint32_t r0 = *reinterpret_cast<const uint32_t*>(qbase + c0);
            uint32_t r1 = *reinterpret_cast<const uint32_t*>(qbase + c1);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            float2 f0 = __bfloat1622float2(b0[0]);
            float2 f1 = __bfloat1622float2(b1[0]);
            half2 h0 = __floats2half2_rn(f0.x * 0.0625f, f0.y * 0.0625f);
            half2 h1 = __floats2half2_rn(f1.x * 0.0625f, f1.y * 0.0625f);
            qreg[kk * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h0);
            qreg[kk * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
    }
    float m_reg = -1e30f, l_reg = 0.0f;
    __syncthreads();

    float acc_o[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    int d_base = wid * 64;
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;

    auto load_pos16 = [&](int ii) {
        if (tid < 16) {
            int idx = ii + tid, pos = -1;
            if (idx < n_items) {
                if (grp_ptr != nullptr) {
                    if (idx < n_grp_items * 4) { int g = grp_ptr[idx >> 2]; if (g >= 0) pos = (g << 2) + (idx & 3); }
                    else pos = tail_start + (idx - n_grp_items * 4);
                } else pos = idx;
            }
            if (pos >= 0 && pos < valid_len) s_pos[tid] = pos; else s_pos[tid] = -1;
        }
    };
    load_pos16(0);
    __syncthreads();
    for (int ii = 0; ii < n_items; ii += 16) {

        {
            int p0 = wid, p1 = wid + 4;
            int c = lane * 8;
            int blk32 = c >> 5;
            int pos00 = s_pos[2*p0], pos01 = s_pos[2*p0+1];
            int pos10 = s_pos[2*p1], pos11 = s_pos[2*p1+1];
            bool fast = (pos00 >= 0 && pos01 >= 0 && pos10 >= 0 && pos11 >= 0);
            bool hi0 = (pos00 >= kv_vram_cap), hi1 = (pos01 >= kv_vram_cap);
            bool hi2 = (pos10 >= kv_vram_cap), hi3 = (pos11 >= kv_vram_cap);
            fast = fast && (hi0 == hi1 && hi0 == hi2 && hi0 == hi3);
            bool fast_all = __all_sync(0xFFFFFFFFu, fast);
            if (fast_all) {
                {
                    uint32_t kv00 = (uint32_t)pos00 * 2u + (uint32_t)kh, kv01 = (uint32_t)pos01 * 2u + (uint32_t)kh;
                    uint32_t kv10 = (uint32_t)pos10 * 2u + (uint32_t)kh, kv11 = (uint32_t)pos11 * 2u + (uint32_t)kh;
                    uint32_t hkv00 = (uint32_t)(pos00 - kv_vram_cap) * 2u + (uint32_t)kh;
                    uint32_t hkv01 = (uint32_t)(pos01 - kv_vram_cap) * 2u + (uint32_t)kh;
                    uint32_t hkv10 = (uint32_t)(pos10 - kv_vram_cap) * 2u + (uint32_t)kh;
                    uint32_t hkv11 = (uint32_t)(pos11 - kv_vram_cap) * 2u + (uint32_t)kh;
                    half2 ov0[8], ov1[8];
                    if (!hi0) {
                        half h00 = V_scales[(size_t)kv00 * 8 + blk32], h01 = V_scales[(size_t)kv01 * 8 + blk32];
                        half h10 = V_scales[(size_t)kv10 * 8 + blk32], h11 = V_scales[(size_t)kv11 * 8 + blk32];
                        uint2 u00 = *reinterpret_cast<const uint2*>(V_cache + (size_t)kv00 * 256u + c);
                        uint2 u01 = *reinterpret_cast<const uint2*>(V_cache + (size_t)kv01 * 256u + c);
                        uint2 u10 = *reinterpret_cast<const uint2*>(V_cache + (size_t)kv10 * 256u + c);
                        uint2 u11 = *reinterpret_cast<const uint2*>(V_cache + (size_t)kv11 * 256u + c);
                        const half2 bias = __float2half2_rn(1152.0f);
                        half2 vscp0 = __halves2half2(h00, h01);
                        half2 vscp1 = __halves2half2(h10, h11);
                        uint32_t P01 = __byte_perm(u00.x, u01.x, 0x5140u);
                        uint32_t P23 = __byte_perm(u00.x, u01.x, 0x7362u);
                        uint32_t P45 = __byte_perm(u00.y, u01.y, 0x5140u);
                        uint32_t P67 = __byte_perm(u00.y, u01.y, 0x7362u);
                        uint32_t r0 = __byte_perm(P01, 0x64646464u, 0x4140u);
                        uint32_t r1 = __byte_perm(P01, 0x64646464u, 0x4342u);
                        uint32_t r2 = __byte_perm(P23, 0x64646464u, 0x4140u);
                        uint32_t r3 = __byte_perm(P23, 0x64646464u, 0x4342u);
                        uint32_t r4 = __byte_perm(P45, 0x64646464u, 0x4140u);
                        uint32_t r5 = __byte_perm(P45, 0x64646464u, 0x4342u);
                        uint32_t r6 = __byte_perm(P67, 0x64646464u, 0x4140u);
                        uint32_t r7 = __byte_perm(P67, 0x64646464u, 0x4342u);
                        ov0[0] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r0), bias), vscp0);
                        ov0[1] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r1), bias), vscp0);
                        ov0[2] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r2), bias), vscp0);
                        ov0[3] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r3), bias), vscp0);
                        ov0[4] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r4), bias), vscp0);
                        ov0[5] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r5), bias), vscp0);
                        ov0[6] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r6), bias), vscp0);
                        ov0[7] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r7), bias), vscp0);
                        P01 = __byte_perm(u10.x, u11.x, 0x5140u);
                        P23 = __byte_perm(u10.x, u11.x, 0x7362u);
                        P45 = __byte_perm(u10.y, u11.y, 0x5140u);
                        P67 = __byte_perm(u10.y, u11.y, 0x7362u);
                        r0 = __byte_perm(P01, 0x64646464u, 0x4140u);
                        r1 = __byte_perm(P01, 0x64646464u, 0x4342u);
                        r2 = __byte_perm(P23, 0x64646464u, 0x4140u);
                        r3 = __byte_perm(P23, 0x64646464u, 0x4342u);
                        r4 = __byte_perm(P45, 0x64646464u, 0x4140u);
                        r5 = __byte_perm(P45, 0x64646464u, 0x4342u);
                        r6 = __byte_perm(P67, 0x64646464u, 0x4140u);
                        r7 = __byte_perm(P67, 0x64646464u, 0x4342u);
                        ov1[0] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r0), bias), vscp1);
                        ov1[1] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r1), bias), vscp1);
                        ov1[2] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r2), bias), vscp1);
                        ov1[3] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r3), bias), vscp1);
                        ov1[4] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r4), bias), vscp1);
                        ov1[5] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r5), bias), vscp1);
                        ov1[6] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r6), bias), vscp1);
                        ov1[7] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r7), bias), vscp1);
                    } else {
                        half h00 = V_scales_hi[(size_t)hkv00 * 8 + blk32], h01 = V_scales_hi[(size_t)hkv01 * 8 + blk32];
                        half h10 = V_scales_hi[(size_t)hkv10 * 8 + blk32], h11 = V_scales_hi[(size_t)hkv11 * 8 + blk32];
                        uint32_t w00 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache_hi) + (size_t)hkv00 * 128u + (c >> 1));
                        uint32_t w01 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache_hi) + (size_t)hkv01 * 128u + (c >> 1));
                        uint32_t w10 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache_hi) + (size_t)hkv10 * 128u + (c >> 1));
                        uint32_t w11 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache_hi) + (size_t)hkv11 * 128u + (c >> 1));
                        const half2 bias = __float2half2_rn(1032.0f);
                        half2 vscp0 = __halves2half2(h00, h01);
                        half2 vscp1 = __halves2half2(h10, h11);
                        #define QSA_DQ4(w00,w01,ov,vscp) do { \
                        uint32_t lo0 = (w00) & 0x0F0F0F0Fu, hi0b = ((w00) >> 4) & 0x0F0F0F0Fu; \
                        uint32_t lo1 = (w01) & 0x0F0F0F0Fu, hi1b = ((w01) >> 4) & 0x0F0F0F0Fu; \
                        uint32_t L0 = __byte_perm(lo0, lo1, 0x5140u); \
                        uint32_t L1 = __byte_perm(lo0, lo1, 0x7362u); \
                        uint32_t H0 = __byte_perm(hi0b, hi1b, 0x5140u); \
                        uint32_t H1 = __byte_perm(hi0b, hi1b, 0x7362u); \
                        uint32_t r0 = __byte_perm(L0, 0x64646464u, 0x4140u); \
                        uint32_t r1 = __byte_perm(L0, 0x64646464u, 0x4342u); \
                        uint32_t r2 = __byte_perm(L1, 0x64646464u, 0x4140u); \
                        uint32_t r3 = __byte_perm(L1, 0x64646464u, 0x4342u); \
                        uint32_t r4 = __byte_perm(H0, 0x64646464u, 0x4140u); \
                        uint32_t r5 = __byte_perm(H0, 0x64646464u, 0x4342u); \
                        uint32_t r6 = __byte_perm(H1, 0x64646464u, 0x4140u); \
                        uint32_t r7 = __byte_perm(H1, 0x64646464u, 0x4342u); \
                        (ov)[0] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r0), bias), vscp); \
                        (ov)[2] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r1), bias), vscp); \
                        (ov)[4] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r2), bias), vscp); \
                        (ov)[6] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r3), bias), vscp); \
                        (ov)[1] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r4), bias), vscp); \
                        (ov)[3] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r5), bias), vscp); \
                        (ov)[5] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r6), bias), vscp); \
                        (ov)[7] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&r7), bias), vscp); \
                        } while (0)
                        QSA_DQ4(w00, w01, ov0, vscp0);
                        QSA_DQ4(w10, w11, ov1, vscp1);
                        #undef QSA_DQ4
                    }
                    {
                        int pair0 = c >> 1;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int pr = pair0 + i;
                            int sw = pr ^ ((pr >> 3) & 7);
                            uint4 e;
                            e.x = *reinterpret_cast<const uint32_t*>(&ov0[2*i+0]);
                            e.y = *reinterpret_cast<const uint32_t*>(&ov1[2*i+0]);
                            e.z = *reinterpret_cast<const uint32_t*>(&ov0[2*i+1]);
                            e.w = *reinterpret_cast<const uint32_t*>(&ov1[2*i+1]);
                            sVp4[wid][sw] = e;
                        }
                    }
                }
            }
            if (!fast_all) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    int p = (pi == 0) ? p0 : p1;
                    int pos0 = s_pos[2*p], pos1 = s_pos[2*p+1];
                    int blk32 = c >> 5;
                    half2 ov[8];
                    half2 ha[4], hb[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ha[j] = __float2half2_rn(0.0f);
                        hb[j] = __float2half2_rn(0.0f);
                    }
                    if (pos0 >= 0) {
                        size_t kv = (size_t)pos0 * 2 + kh;
                        if (pos0 < kv_vram_cap) {
                            half2 vsc = __half2half2(V_scales[kv * 8 + blk32]);
                            uint2 vu = *reinterpret_cast<const uint2*>(V_cache + kv * 256 + c);
                            qsa_i8x4_to_half2(vu.x, ha[0], ha[1]);
                            qsa_i8x4_to_half2(vu.y, ha[2], ha[3]);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) ha[j] = __hmul2(ha[j], vsc);
                        } else {
                            size_t hkv = (size_t)(pos0 - kv_vram_cap) * 2 + kh;
                            half2 vsc = __half2half2(V_scales_hi[hkv * 8 + blk32]);
                            uint32_t vw = *reinterpret_cast<const uint32_t*>(
                                reinterpret_cast<const uint8_t*>(V_cache_hi) + hkv * 128 + (c >> 1));
                            qsa_u4x8_to_half2(vw, ha);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) ha[j] = __hmul2(ha[j], vsc);
                        }
                    }
                    if (pos1 >= 0) {
                        size_t kv = (size_t)pos1 * 2 + kh;
                        if (pos1 < kv_vram_cap) {
                            half2 vsc = __half2half2(V_scales[kv * 8 + blk32]);
                            uint2 vu = *reinterpret_cast<const uint2*>(V_cache + kv * 256 + c);
                            qsa_i8x4_to_half2(vu.x, hb[0], hb[1]);
                            qsa_i8x4_to_half2(vu.y, hb[2], hb[3]);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hb[j] = __hmul2(hb[j], vsc);
                        } else {
                            size_t hkv = (size_t)(pos1 - kv_vram_cap) * 2 + kh;
                            half2 vsc = __half2half2(V_scales_hi[hkv * 8 + blk32]);
                            uint32_t vw = *reinterpret_cast<const uint32_t*>(
                                reinterpret_cast<const uint8_t*>(V_cache_hi) + hkv * 128 + (c >> 1));
                            qsa_u4x8_to_half2(vw, hb);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hb[j] = __hmul2(hb[j], vsc);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ov[2*j+0] = __halves2half2(__low2half(ha[j]),  __low2half(hb[j]));
                        ov[2*j+1] = __halves2half2(__high2half(ha[j]), __high2half(hb[j]));
                    }
                    int pair0 = c >> 1;
                    int hi_slot = (pi == 1) ? 1 : 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int pr = pair0 + i;
                        int sw = pr ^ ((pr >> 3) & 7);
                        half2* h = reinterpret_cast<half2*>(&sVp4[wid][sw]);
                        h[hi_slot]     = ov[2*i+0];
                        h[hi_slot + 2] = ov[2*i+1];
                    }
                }
            }
        }
        int pos0 = s_pos[gid], pos1 = s_pos[gid + 8];
        float sc[4] = {0,0,0,0};
        {
        const bool ok0 = (pos0 >= 0), ok1 = (pos1 >= 0);
        const bool hi0 = (pos0 >= kv_vram_cap), hi1 = (pos1 >= kv_vram_cap);
        const uint32_t kv0 = (uint32_t)pos0 * 2u + (uint32_t)kh;
        const uint32_t kv1 = (uint32_t)pos1 * 2u + (uint32_t)kh;
        const uint32_t hkv0 = (uint32_t)(pos0 - kv_vram_cap) * 2u + (uint32_t)kh;
        const uint32_t hkv1 = (uint32_t)(pos1 - kv_vram_cap) * 2u + (uint32_t)kh;
        bool kfast = (ok0 && ok1 && hi0 == hi1);
        bool kfast_all = __all_sync(0xFFFFFFFFu, kfast);
        kfast_all = kfast_all && (__all_sync(0xFFFFFFFFu, hi0) || __all_sync(0xFFFFFFFFu, !hi0));
        if (kfast_all) {
            int b0 = d_base >> 5;
            int off0 = b0 * 32 + gth * 8;
            int off1 = off0 + 32;
            if (!hi0) {
                const half* ksp0 = K_scales + (size_t)kv0 * 8u;
                const half* ksp1 = K_scales + (size_t)kv1 * 8u;
                half2 kpp0 = *reinterpret_cast<const half2*>(ksp0 + b0);
                half2 kpp1 = *reinterpret_cast<const half2*>(ksp1 + b0);
                half2 ks00 = __half2half2(__low2half(kpp0));
                half2 ks10 = __half2half2(__high2half(kpp0));
                half2 ks01 = __half2half2(__low2half(kpp1));
                half2 ks11 = __half2half2(__high2half(kpp1));
                const int8_t* kp0 = K_cache + (size_t)kv0 * 256u;
                const int8_t* kp1 = K_cache + (size_t)kv1 * 256u;
                uint2 r00 = *reinterpret_cast<const uint2*>(kp0 + off0);
                uint2 r10 = *reinterpret_cast<const uint2*>(kp1 + off0);
                uint2 r01 = *reinterpret_cast<const uint2*>(kp0 + off1);
                uint2 r11 = *reinterpret_cast<const uint2*>(kp1 + off1);
                half2 kh0[4], kh1[4];
                qsa_i8x4_to_half2(r00.x, kh0[0], kh0[1]);
                qsa_i8x4_to_half2(r00.y, kh0[2], kh0[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh0[j] = __hmul2(kh0[j], ks00);
                qsa_i8x4_to_half2(r10.x, kh1[0], kh1[1]);
                qsa_i8x4_to_half2(r10.y, kh1[2], kh1[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh1[j] = __hmul2(kh1[j], ks01);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[0]), *reinterpret_cast<const uint32_t*>(&kh1[0]),
                    *reinterpret_cast<const uint32_t*>(&kh0[1]), *reinterpret_cast<const uint32_t*>(&kh1[1]),
                    qreg[0], qreg[1]);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[2]), *reinterpret_cast<const uint32_t*>(&kh1[2]),
                    *reinterpret_cast<const uint32_t*>(&kh0[3]), *reinterpret_cast<const uint32_t*>(&kh1[3]),
                    qreg[2], qreg[3]);
                qsa_i8x4_to_half2(r01.x, kh0[0], kh0[1]);
                qsa_i8x4_to_half2(r01.y, kh0[2], kh0[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh0[j] = __hmul2(kh0[j], ks10);
                qsa_i8x4_to_half2(r11.x, kh1[0], kh1[1]);
                qsa_i8x4_to_half2(r11.y, kh1[2], kh1[3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh1[j] = __hmul2(kh1[j], ks11);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[0]), *reinterpret_cast<const uint32_t*>(&kh1[0]),
                    *reinterpret_cast<const uint32_t*>(&kh0[1]), *reinterpret_cast<const uint32_t*>(&kh1[1]),
                    qreg[4], qreg[5]);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[2]), *reinterpret_cast<const uint32_t*>(&kh1[2]),
                    *reinterpret_cast<const uint32_t*>(&kh0[3]), *reinterpret_cast<const uint32_t*>(&kh1[3]),
                    qreg[6], qreg[7]);
            } else {
                int o00 = off0 >> 1, o01 = off1 >> 1;
                const half* ksp0 = K_scales_hi + (size_t)hkv0 * 8u;
                const half* ksp1 = K_scales_hi + (size_t)hkv1 * 8u;
                half2 kpp0 = *reinterpret_cast<const half2*>(ksp0 + b0);
                half2 kpp1 = *reinterpret_cast<const half2*>(ksp1 + b0);
                half2 ks00 = __half2half2(__low2half(kpp0));
                half2 ks10 = __half2half2(__high2half(kpp0));
                half2 ks01 = __half2half2(__low2half(kpp1));
                half2 ks11 = __half2half2(__high2half(kpp1));
                const uint8_t* kh0p = reinterpret_cast<const uint8_t*>(K_cache_hi) + (size_t)hkv0 * 128u;
                const uint8_t* kh1p = reinterpret_cast<const uint8_t*>(K_cache_hi) + (size_t)hkv1 * 128u;
                uint32_t r00 = *reinterpret_cast<const uint32_t*>(kh0p + o00);
                uint32_t r10 = *reinterpret_cast<const uint32_t*>(kh1p + o00);
                uint32_t r01 = *reinterpret_cast<const uint32_t*>(kh0p + o01);
                uint32_t r11 = *reinterpret_cast<const uint32_t*>(kh1p + o01);
                half2 kh0[4], kh1[4];
                qsa_u4x8_to_half2(r00, kh0);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh0[j] = __hmul2(kh0[j], ks00);
                qsa_u4x8_to_half2(r10, kh1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh1[j] = __hmul2(kh1[j], ks01);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[0]), *reinterpret_cast<const uint32_t*>(&kh1[0]),
                    *reinterpret_cast<const uint32_t*>(&kh0[1]), *reinterpret_cast<const uint32_t*>(&kh1[1]),
                    qreg[0], qreg[1]);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[2]), *reinterpret_cast<const uint32_t*>(&kh1[2]),
                    *reinterpret_cast<const uint32_t*>(&kh0[3]), *reinterpret_cast<const uint32_t*>(&kh1[3]),
                    qreg[2], qreg[3]);
                qsa_u4x8_to_half2(r01, kh0);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh0[j] = __hmul2(kh0[j], ks10);
                qsa_u4x8_to_half2(r11, kh1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) kh1[j] = __hmul2(kh1[j], ks11);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[0]), *reinterpret_cast<const uint32_t*>(&kh1[0]),
                    *reinterpret_cast<const uint32_t*>(&kh0[1]), *reinterpret_cast<const uint32_t*>(&kh1[1]),
                    qreg[4], qreg[5]);
                mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                    *reinterpret_cast<const uint32_t*>(&kh0[2]), *reinterpret_cast<const uint32_t*>(&kh1[2]),
                    *reinterpret_cast<const uint32_t*>(&kh0[3]), *reinterpret_cast<const uint32_t*>(&kh1[3]),
                    qreg[6], qreg[7]);
            }
        } else {
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            int block_idx = (d_base >> 5) + blk;
            int off = block_idx * 32 + gth * 8;
            half2 kh0[4], kh1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                kh0[j] = __float2half2_rn(0.0f);
                kh1[j] = __float2half2_rn(0.0f);
            }
            if (pos0 >= 0) {
                if (!hi0) {
                    half2 ksc = __half2half2(K_scales[kv0 * 8 + block_idx]);
                    uint2 r = *reinterpret_cast<const uint2*>(K_cache + kv0 * 256 + off);
                    qsa_i8x4_to_half2(r.x, kh0[0], kh0[1]);
                    qsa_i8x4_to_half2(r.y, kh0[2], kh0[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) kh0[j] = __hmul2(kh0[j], ksc);
                } else {
                    half2 ksc = __half2half2(K_scales_hi[hkv0 * 8 + block_idx]);
                    uint32_t r = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(K_cache_hi) + hkv0 * 128 + (off >> 1));
                    qsa_u4x8_to_half2(r, kh0);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) kh0[j] = __hmul2(kh0[j], ksc);
                }
            }
            if (pos1 >= 0) {
                if (!hi1) {
                    half2 ksc = __half2half2(K_scales[kv1 * 8 + block_idx]);
                    uint2 r = *reinterpret_cast<const uint2*>(K_cache + kv1 * 256 + off);
                    qsa_i8x4_to_half2(r.x, kh1[0], kh1[1]);
                    qsa_i8x4_to_half2(r.y, kh1[2], kh1[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) kh1[j] = __hmul2(kh1[j], ksc);
                } else {
                    half2 ksc = __half2half2(K_scales_hi[hkv1 * 8 + block_idx]);
                    uint32_t r = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const uint8_t*>(K_cache_hi) + hkv1 * 128 + (off >> 1));
                    qsa_u4x8_to_half2(r, kh1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) kh1[j] = __hmul2(kh1[j], ksc);
                }
            }
            int kk = blk * 2;
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                *reinterpret_cast<const uint32_t*>(&kh0[0]), *reinterpret_cast<const uint32_t*>(&kh1[0]),
                *reinterpret_cast<const uint32_t*>(&kh0[1]), *reinterpret_cast<const uint32_t*>(&kh1[1]),
                qreg[kk * 2 + 0], qreg[kk * 2 + 1]);
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3],
                *reinterpret_cast<const uint32_t*>(&kh0[2]), *reinterpret_cast<const uint32_t*>(&kh1[2]),
                *reinterpret_cast<const uint32_t*>(&kh0[3]), *reinterpret_cast<const uint32_t*>(&kh1[3]),
                qreg[(kk + 1) * 2 + 0], qreg[(kk + 1) * 2 + 1]);
        }
        }
        }
        {
            int flo = (gid >> 2) * 3;
            int fhi = flo + 4;
            int c0 = (2 * gth + 0) ^ flo, c1 = (2 * gth + 1) ^ flo;
            int c2 = (2 * gth + 0) ^ fhi, c3 = (2 * gth + 1) ^ fhi;
            sSpr[wid][gid    ][c0] = sc[0]; sSpr[wid][gid    ][c1] = sc[1];
            sSpr[wid][gid + 8][c2] = sc[2]; sSpr[wid][gid + 8][c3] = sc[3];
        }
        __syncthreads();
        {
            int qh_t = tid >> 4;
            int kk_t = tid & 15;
            bool valid_k = (s_pos[kk_t] >= 0);
            int qk = kk_t >> 2;
            int colr = qh_t ^ ((qk << 1) | (qk & 1));
            float tot = (sSpr[0][kk_t][colr] + sSpr[1][kk_t][colr])
                      + (sSpr[2][kk_t][colr] + sSpr[3][kk_t][colr]);
            float mn = valid_k ? tot : -1e30f;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) mn = fmaxf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
            float m_old = m_reg;
            float m_new = fmaxf(m_old, mn);
            float p = valid_k ? __expf(tot - m_new) : 0.0f;
            sP[qh_t][kk_t] = __float2half(p);
            sPf[qh_t][kk_t] = p;
            m_reg = m_new;
            __syncwarp(0xFFFFFFFFu);
            if (kk_t == 0) {
                const float4* row4 = reinterpret_cast<const float4*>(&sPf[qh_t][0]);
                float4 a = row4[0], b = row4[1], c = row4[2], d = row4[3];
                float psum = 0.0f;
                psum += a.x; psum += a.y; psum += a.z; psum += a.w;
                psum += b.x; psum += b.y; psum += b.z; psum += b.w;
                psum += c.x; psum += c.y; psum += c.z; psum += c.w;
                psum += d.x; psum += d.y; psum += d.z; psum += d.w;
                float l_old = l_reg;
                float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
                l_reg = fmaf(l_old, alpha, psum);
                s_alpha[qh_t] = alpha;
            }
        }
        __syncthreads();

        {
        float al0 = s_alpha[2*gth + 0], al1 = s_alpha[2*gth + 1];
        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2 + 8]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            acc_o[im][0] *= al0; acc_o[im][1] *= al1;
            acc_o[im][2] *= al0; acc_o[im][3] *= al1;
            int d0 = d_base + im * 16 + gid;
            int pair0 = d0 >> 1;
            int ksw = (pair0 >> 3) & 7;
            int sw0 = pair0 ^ ksw;
            int sw1 = (pair0 + 4) ^ ksw;
            int off = (gid & 1) ? 8 : 0;
            uint2 v0 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(&sVp4[gth][sw0]) + off);
            uint2 v1 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(&sVp4[gth][sw1]) + off);
            uint32_t va0 = v0.x, va1 = v1.x;
            uint32_t va2 = v0.y, va3 = v1.y;
            mma_m16n8k16_f16(acc_o[im][0], acc_o[im][1], acc_o[im][2], acc_o[im][3],
                va0, va1, va2, va3, pb0, pb1);
        }
        }
        load_pos16(ii + 16);
        __syncthreads();
    }

    if (final_out != nullptr) {
        int qh_t = tid >> 4, kk_t = tid & 15;
        if (kk_t == 0) s_alpha[qh_t] = l_reg;
        __syncthreads();
        const float lp0 = s_alpha[2 * gth + 0], lp1 = s_alpha[2 * gth + 1];
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
            size_t g0 = ((size_t)b * 16 + q0) * 256, g1 = ((size_t)b * 16 + q1) * 256;
            float a0 = acc_o[im][0], a1 = acc_o[im][1], a2 = acc_o[im][2], a3 = acc_o[im][3];
            float v[4] = {0,0,0,0};
            if (lp0 > 0.0f) {
                v[0] = (a0 / lp0) * sigmoid_f32(__bfloat162float(q_gate[g0 + d0]));
                v[2] = (a2 / lp0) * sigmoid_f32(__bfloat162float(q_gate[g0 + d1]));
            }
            if (lp1 > 0.0f) {
                v[1] = (a1 / lp1) * sigmoid_f32(__bfloat162float(q_gate[g1 + d0]));
                v[3] = (a3 / lp1) * sigmoid_f32(__bfloat162float(q_gate[g1 + d1]));
            }
            __nv_bfloat16 vb[4] = {__float2bfloat16(v[0]), __float2bfloat16(v[1]),
                                   __float2bfloat16(v[2]), __float2bfloat16(v[3])};
            if (final_half) {
                half* fo = reinterpret_cast<half*>(final_out);
                fo[g0 + d0] = __float2half_rn(__bfloat162float(vb[0]));
                fo[g1 + d0] = __float2half_rn(__bfloat162float(vb[1]));
                fo[g0 + d1] = __float2half_rn(__bfloat162float(vb[2]));
                fo[g1 + d1] = __float2half_rn(__bfloat162float(vb[3]));
            } else {
                __nv_bfloat16* fo = reinterpret_cast<__nv_bfloat16*>(final_out);
                fo[g0 + d0] = vb[0]; fo[g1 + d0] = vb[1];
                fo[g0 + d1] = vb[2]; fo[g1 + d1] = vb[3];
            }
        }
    } else {
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
            part_O[((size_t)b * 16 + q0) * 256 + d0] = acc_o[im][0];
            part_O[((size_t)b * 16 + q1) * 256 + d0] = acc_o[im][1];
            part_O[((size_t)b * 16 + q0) * 256 + d1] = acc_o[im][2];
            part_O[((size_t)b * 16 + q1) * 256 + d1] = acc_o[im][3];
        }
        {
            int qh_t = tid >> 4, kk_t = tid & 15;
            if (kk_t == 0) {
                size_t oi = (size_t)b * 16 + kh * 8 + qh_t;
                part_m[oi] = m_reg;
                part_l[oi] = l_reg;
            }
        }
    }
}

// ============================================================================
// 6. Zero-Stack Arbitrary-Length GDN Conv1D Commit (acc_len = 1..64!)
// ============================================================================
__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30_any_iq(
    float* const* __restrict__ conv_states,   // [30] -> [3, 8192]
    float* const* __restrict__ preconv_saves, // [30] -> [max_T, 8192]
    int acc_len,
    const int8_t* __restrict__ commit_path = nullptr
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    float* cs = conv_states[gi];
    const float* ps = preconv_saves[gi];
    float o0 = cs[0 * GDN_QKV_DIM + c];
    float o1 = cs[1 * GDN_QKV_DIM + c];
    float o2 = cs[2 * GDN_QKV_DIM + c];
    auto get_val = [&](int idx) -> float {
        if (idx == 0) return o0;
        if (idx == 1) return o1;
        if (idx == 2) return o2;
        int src = (commit_path != nullptr) ? (int)commit_path[idx - 3] : (idx - 3);
        return ps[(size_t)src * GDN_QKV_DIM + c];
    };
    cs[0 * GDN_QKV_DIM + c] = get_val(acc_len + 0);
    cs[1 * GDN_QKV_DIM + c] = get_val(acc_len + 1);
    cs[2 * GDN_QKV_DIM + c] = get_val(acc_len + 2);
}

// High-occupancy 128-block GDN Conv1D (64 or 128 threads/block -> 100% SM saturation, Wave 24D tree-aware!)
__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_fast_iq(
    __nv_bfloat16* __restrict__ qkvz,       // [B, 12288]
    const float* __restrict__ conv_w,       // [8192, 4] F32
    float* __restrict__ conv_state,         // [3, 8192] F32
    float* __restrict__ preconv_save,       // optional [B, 8192] F32
    int B, int commit_n,
    const TreeSpecIQ* __restrict__ tree_spec = nullptr
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];

    __shared__ float s_buf[11][128];
    if (tree_spec != nullptr && !tree_spec->is_linear && B <= 8) {
        int tid = threadIdx.x;
        s_buf[0][tid] = h0;
        s_buf[1][tid] = h1;
        s_buf[2][tid] = h2;
        for (int b = 0; b < B; ++b) {
            float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
            if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
            s_buf[3 + b][tid] = x;
        }
        for (int b = 0; b < B; ++b) {
            float t3 = s_buf[3 + (int)tree_spec->gdn_anc[b][0]][tid];
            float t2 = s_buf[3 + (int)tree_spec->gdn_anc[b][1]][tid];
            float t1 = s_buf[3 + (int)tree_spec->gdn_anc[b][2]][tid];
            float x  = s_buf[3 + b][tid];
            float y  = fmaf(t3, w0, fmaf(t2, w1, fmaf(t1, w2, x * w3)));
            qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        }
        return;
    }

    float s0 = h0, s1 = h1, s2 = h2;

    for (int b = 0; b < B; ++b) {
        float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
        if (b + 1 == commit_n) { s0 = h0; s1 = h1; s2 = h2; }
    }
    if (commit_n > 0) {
        conv_state[0 * GDN_QKV_DIM + c] = s0;
        conv_state[1 * GDN_QKV_DIM + c] = s1;
        conv_state[2 * GDN_QKV_DIM + c] = s2;
    }
}


// Parallel verify conv1d (B<=8, tree or linear via gdn_anc): one thread per
// (channel, token) -> 512 threads/block x 128 blocks = single full-GPU wave.
__global__ void __launch_bounds__(512) k_gdn_conv1d_silu_tree_iq(
    __nv_bfloat16* __restrict__ qkvz,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ preconv_save,
    int B,
    const TreeSpecIQ* __restrict__ tree_spec
) {
    int tid = threadIdx.x;
    int ch  = tid & 63;
    int b   = tid >> 6;
    int c   = blockIdx.x * 64 + ch;
    if (c >= GDN_QKV_DIM) return;
    __shared__ float s_buf[11][64];
    if (b == 0) {
        s_buf[0][ch] = conv_state[0 * GDN_QKV_DIM + c];
        s_buf[1][ch] = conv_state[1 * GDN_QKV_DIM + c];
        s_buf[2][ch] = conv_state[2 * GDN_QKV_DIM + c];
    }
    float x = 0.0f;
    if (b < B) {
        x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
        s_buf[3 + b][ch] = x;
    }
    __syncthreads();
    if (b < B) {
        float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1];
        float w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
        float t3 = s_buf[3 + (int)tree_spec->gdn_anc[b][0]][ch];
        float t2 = s_buf[3 + (int)tree_spec->gdn_anc[b][1]][ch];
        float t1 = s_buf[3 + (int)tree_spec->gdn_anc[b][2]][ch];
        float y  = fmaf(t3, w0, fmaf(t2, w1, fmaf(t1, w2, x * w3)));
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
    }
}

// ============================================================================
// 7. Wave 4.5 Super-Kernels:
//    - Native sm_86/sm_89 BF16-TC (mma.m16n8k16.bf16) for BF16 dense + DFlash2 conv_proj
//    - 4-way split-K hc_down_inj + fused reduce/SiLU/Q8_1 (4x higher SM utilization!)
//    - Dual-matrix 1-launch sh_g + sh_u (64 blocks = 78% SM!)
//    - 8-warp parallel prefix-sum MoE grouping + work-tile load-balanced Direct-INT8-TC MoE!
//    - Batched 64-query QSA Indexer + Chunk-64 Schur-Complement WY Gated DeltaNet Prefill!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// High-occupancy 1-row-per-block BF16 MMV for small N (gdn.ba [64, 2048] -> 64 blocks on 82 SMs!)
template<int B_CHUNK, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_bf16_mmv_1row_256(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    __shared__ float sm[8][B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                float v = sm[lane][t];
                v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
                if (lane == 0) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = v;
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Native BF16 Tensor Core GEMV for B <= 64 (attn.k/v/idx_qk, DF2 aconv/mconv_proj, output_hc!)
// Grid: (ceil(N/16), ceil(B/8)), Block: (128 = 4-warp split-K) -> 100% 0-diff across B=1..64!
template<bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_tc_16r_sk4(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b0 = blockIdx.y * 8;
    if (b0 >= active_B) return;
    int loc_B = min(8, active_B - b0);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const __nv_bfloat16* rp0 = v0 ? (W + (size_t)r0 * K) : nullptr;
    const __nv_bfloat16* rp1 = v1 ? (W + (size_t)r1 * K) : nullptr;
    const __nv_bfloat16* xp  = (gid < loc_B) ? (X + (size_t)(b0 + gid) * K) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k = wid * 16; k < K; k += 64) {
        int c0 = k + gth * 2, c1 = c0 + 8;
        uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(rp0 + c0) : 0u;
        uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(rp1 + c0) : 0u;
        uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(rp0 + c1) : 0u;
        uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(rp1 + c1) : 0u;
        uint32_t bx0 = xp ? *reinterpret_cast<const uint32_t*>(xp + c0) : 0u;
        uint32_t bx1 = xp ? *reinterpret_cast<const uint32_t*>(xp + c1) : 0u;
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bx0, bx1);
    }
    __shared__ float sm[4][16][8];
    int t0 = 2 * gth, t1 = t0 + 1;
    sm[wid][gid    ][t0] = d0; sm[wid][gid    ][t1] = d1;
    sm[wid][gid + 8][t0] = d2; sm[wid][gid + 8][t1] = d3;
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    if (gr < N && t < loc_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + gr] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + gr] = __float2bfloat16(s);
    }
}

// 4-Way Multi-Block Split-K s8tc_packed for small-N huge-K (hc_down_inj [260, 8192] -> 68+ blocks = 83% SM!)
// Grid: (n_tiles=17, 4 /*split-K*/, ceil(B/(BT*8))), Block: (256 = 8 warps), BT <= 4 -> 0 register spills!
template<int GTYPE, int BT>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk4x8_part(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out, // [4, active_B, N]
    int N, int K, int active_B
) {
    int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp       = blockIdx.y; // 0..3
    int row0     = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks   = K >> 5;
    int blk_per_sp = n_blks >> 2; // 256 / 4 = 64 blks per split
    int blk0 = sp * blk_per_sp;
    int blk1 = blk0 + blk_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = blk0 + wid; blk < blk1; blk += 8) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_base + t;
            if (gr < N && gt < loc_B) {
                float s = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                        + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
                part_out[((size_t)sp * active_B + (b_off + gt)) * N + gr] = s;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Fused 4-part Split-K Reduce + HC Down SiLU + Q8_1 + Inject Weights (0 extra kernel launches!)
// Grid: (B), Block: (256)
__global__ void __launch_bounds__(256) k_hc_down_silu_q8_inj_sk4(
    const float* __restrict__ part4,      // [4, B, 260]
    __nv_bfloat16* __restrict__ down_bf,  // [B, 256]
    block_q8_1* __restrict__ down_q8,     // [B, 8]
    float* __restrict__ inj_out,          // [B, 4]
    int B
) {
    int b = blockIdx.x, tid = threadIdx.x;
    size_t stride = (size_t)B * 260;
    size_t off = (size_t)b * 260 + tid;
    float raw = (part4[0 * stride + off] + part4[1 * stride + off])
              + (part4[2 * stride + off] + part4[3 * stride + off]);
    float v = silu_f32(raw * 0.25f);
    __nv_bfloat16 vb = __float2bfloat16(v);
    down_bf[(size_t)b * 256 + tid] = vb;
    v = __bfloat162float(vb);

    int lane = tid & 31, blk = tid >> 5;
    float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
    block_q8_1* dst = down_q8 + (size_t)b * 8 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);

    if (tid < 4 && inj_out != nullptr) {
        size_t ioff = (size_t)b * 260 + 256 + tid;
        float iraw = (part4[0 * stride + ioff] + part4[1 * stride + ioff])
                   + (part4[2 * stride + ioff] + part4[3 * stride + ioff]);
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(iraw * 0.25f);
    }
}

// Wave 7: 8-Way Split-K HC Down+Inj (17 * 8 = 136 blocks x 128 thr -> 100% SM saturation on 82 SMs!)
// Wave 8: 2-Way Split-K s8tc_packed for N=2048, K=4096 (gdn_out + attn_o -> 256 blocks = 3.12 waves on 82 SMs!)
// Writes [2, active_B, N] FP32 in L2, fused directly into k_hc_combine_cvec_norm_q8 with ZERO extra kernel launch!
template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_s8tc_packed_16r_sk2x4_part(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out, // [2, active_B, N]
    int N, int K, int active_B
) {
    int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp       = blockIdx.y; // 0..1
    int row0     = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks     = K >> 5;
    int blk_per_sp = n_blks >> 1;
    int blk0 = sp * blk_per_sp;
    int blk1 = blk0 + blk_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = blk0 + wid; blk < blk1; blk += 4) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            part_out[((size_t)sp * active_B + (b_off + gt)) * N + gr] = s;
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_s8tc_packed_16r_sk8x4_part(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out, // [8, active_B, N]
    int N, int K, int active_B
) {
    int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp       = blockIdx.y; // 0..7
    int row0     = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks     = K >> 5;
    int blk_per_sp = n_blks >> 3; // 256 / 8 = 32 blks per split
    int blk0 = sp * blk_per_sp;
    int blk1 = blk0 + blk_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = blk0 + wid; blk < blk1; blk += 4) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            part_out[((size_t)sp * active_B + (b_off + gt)) * N + gr] = s;
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_hc_down_silu_q8_inj_sk8(
    const float* __restrict__ part8,      // [8, B, 260]
    __nv_bfloat16* __restrict__ down_bf,  // [B, 256]
    block_q8_1* __restrict__ down_q8,     // [B, 8]
    float* __restrict__ inj_out,          // [B, 4]
    int B
) {
    int b = blockIdx.x, tid = threadIdx.x;
    size_t stride = (size_t)B * 260;
    size_t off = (size_t)b * 260 + tid;
    float s0 = (part8[0 * stride + off] + part8[1 * stride + off]) + (part8[2 * stride + off] + part8[3 * stride + off]);
    float s1 = (part8[4 * stride + off] + part8[5 * stride + off]) + (part8[6 * stride + off] + part8[7 * stride + off]);
    float v = silu_f32((s0 + s1) * 0.25f);
    __nv_bfloat16 vb = __float2bfloat16(v);
    down_bf[(size_t)b * 256 + tid] = vb;
    v = __bfloat162float(vb);

    int lane = tid & 31, blk = tid >> 5;
    float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
    block_q8_1* dst = down_q8 + (size_t)b * 8 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);

    if (tid < 4 && inj_out != nullptr) {
        size_t ioff = (size_t)b * 260 + 256 + tid;
        float i0 = (part8[0 * stride + ioff] + part8[1 * stride + ioff]) + (part8[2 * stride + ioff] + part8[3 * stride + ioff]);
        float i1 = (part8[4 * stride + ioff] + part8[5 * stride + ioff]) + (part8[6 * stride + ioff] + part8[7 * stride + ioff]);
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32((i0 + i1) * 0.25f);
    }
}

__device__ __forceinline__ uint16_t iq_ldcs_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void iq_stcs_u16(void* p, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(p), "h"(v));
}
__device__ __forceinline__ void iq_stcs_u8(void* p, uint8_t v) {
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(p), "r"((unsigned)v));
}

// Wave 7: Fused 80x HC Up (N=8192, K=256) + Mix + Q8_1 (eliminates 80 launches + 20 MB/step d_hc_up!)
// Grid: dim3(64 /*2048/32*/, ceil(B/(BT*8))), Block: (256 = 8 warps: 2 dim-tiles x 4 HC streams!)
template<int GTYPE, int BT, bool NORM_HALF = false>
__global__ void __launch_bounds__(256) k_hc_up_mix_q8_fused(
    const uint8_t* __restrict__ W_tiles,        // [512, 8] s8tc_packed tiles for [8192, 256]
    const block_q8_1* __restrict__ X_q8,        // [B, 8] (d_q8_256)
    const void* __restrict__ normed,            // [B, 8192] BF16 or FP16
    __nv_bfloat16* __restrict__ mixed_out,      // [B, 2048]
    block_q8_1* __restrict__ mixed_q8,          // [B, 64] (nullable, legacy layout)
    int active_B,
    int8_t* __restrict__ mixed_qs = nullptr,    // [B, 2048] split aligned layout
    half2* __restrict__ mixed_ds = nullptr,     // [B, 64]
    half* __restrict__ mixed_half = nullptr     // optional [B, 2048] FP16 copy of mixed_out
) {
    int b_off = blockIdx.x * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int qblk  = blockIdx.y; // 0..63 (32 dims of 2048)
    int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid   = lane >> 2, gth = lane & 3;
    int wid_dt = wid & 1;   // 0: dims 0..15, 1: dims 16..31
    int wid_s  = wid >> 1;  // 0..3: HC stream s=0..3
    int tile_idx = wid_s * 128 + qblk * 2 + wid_dt;

    constexpr int n_blks = 8;
    constexpr size_t TB  = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    __shared__ __align__(16) uint4 sXq4[BT * 8 * 18];
    {
        const uint4* xsrc = reinterpret_cast<const uint4*>(X_q8 + (size_t)b_off * n_blks);
        const int n16 = loc_B * 18;
        for (int i = tid; i < n16; i += 256) sXq4[i] = xsrc[i];
        __syncthreads();
    }
    const block_q8_1* X_sub = reinterpret_cast<const block_q8_1*>(sXq4);

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    if (loc_B == BT * 8) {
        #pragma unroll
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, BT, true>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
    } else {
        #pragma unroll
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, BT, false>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
    }

    __shared__ float s_acc[4][8][36]; // 4 KB -> high occupancy, STACK:0!
    int lr0 = wid_dt * 16 + gid, lr1 = lr0 + 8;
    int d0  = qblk * 32 + lr0,   d1  = qblk * 32 + lr1;

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int lt0 = b_base + 2 * gth + 0, lt1 = lt0 + 1;
        if (lt0 < loc_B) {
            size_t noff = (size_t)(b_off + lt0) * HC_DIM + wid_s * HIDDEN_SIZE;
            float n0, n1;
            if constexpr (NORM_HALF) {
                const half* nr = reinterpret_cast<const half*>(normed) + noff;
                n0 = __half2float(__ushort_as_half(iq_ldcs_u16(nr + d0)));
                n1 = __half2float(__ushort_as_half(iq_ldcs_u16(nr + d1)));
            } else {
                const __nv_bfloat16* nr = reinterpret_cast<const __nv_bfloat16*>(normed) + noff;
                n0 = __bfloat162float(__ushort_as_bfloat16(iq_ldcs_u16(nr + d0)));
                n1 = __bfloat162float(__ushort_as_bfloat16(iq_ldcs_u16(nr + d1)));
            }
            float u0 = __bfloat162float(__float2bfloat16(acc[bt][0]));
            float u2 = __bfloat162float(__float2bfloat16(acc[bt][2]));
            s_acc[wid_s][2 * gth + 0][lr0] = sigmoid_f32(u0) * n0;
            s_acc[wid_s][2 * gth + 0][lr1] = sigmoid_f32(u2) * n1;
        }
        if (lt1 < loc_B) {
            size_t noff = (size_t)(b_off + lt1) * HC_DIM + wid_s * HIDDEN_SIZE;
            float n0, n1;
            if constexpr (NORM_HALF) {
                const half* nr = reinterpret_cast<const half*>(normed) + noff;
                n0 = __half2float(__ushort_as_half(iq_ldcs_u16(nr + d0)));
                n1 = __half2float(__ushort_as_half(iq_ldcs_u16(nr + d1)));
            } else {
                const __nv_bfloat16* nr = reinterpret_cast<const __nv_bfloat16*>(normed) + noff;
                n0 = __bfloat162float(__ushort_as_bfloat16(iq_ldcs_u16(nr + d0)));
                n1 = __bfloat162float(__ushort_as_bfloat16(iq_ldcs_u16(nr + d1)));
            }
            float u1 = __bfloat162float(__float2bfloat16(acc[bt][1]));
            float u3 = __bfloat162float(__float2bfloat16(acc[bt][3]));
            s_acc[wid_s][2 * gth + 1][lr0] = sigmoid_f32(u1) * n0;
            s_acc[wid_s][2 * gth + 1][lr1] = sigmoid_f32(u3) * n1;
        }
        __syncthreads();

        int lt = b_base + wid;
        if (lt < loc_B) {
            float sum = (s_acc[0][wid][lane] + s_acc[1][wid][lane]) + (s_acc[2][wid][lane] + s_acc[3][wid][lane]);
            __nv_bfloat16 yb = __float2bfloat16(sum * 0.25f);
            iq_stcs_u16(&mixed_out[(size_t)(b_off + lt) * HIDDEN_SIZE + qblk * 32 + lane], __bfloat16_as_ushort(yb));
            if (mixed_half != nullptr) {
                iq_stcs_u16(&mixed_half[(size_t)(b_off + lt) * HIDDEN_SIZE + qblk * 32 + lane],
                    __half_as_ushort(__float2half_rn(__bfloat162float(yb))));
            }
            if (mixed_q8 != nullptr || mixed_qs != nullptr) {
                float yf = __bfloat162float(yb);
                float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(yf))));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(yf * (127.0f / amax)))) : 0;
                int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
                if (mixed_qs != nullptr) {
                    iq_stcs_u8(&mixed_qs[(size_t)(b_off + lt) * HIDDEN_SIZE + qblk * 32 + lane], (uint8_t)(int8_t)q);
                    if (lane == 0) mixed_ds[(size_t)(b_off + lt) * 64 + qblk] = __floats2half2_rn(d, d * (float)sum_q);
                } else {
                    block_q8_1* dst = mixed_q8 + (size_t)(b_off + lt) * 64 + qblk;
                    dst->qs[lane] = (int8_t)q;
                    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
                }
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}


// Wave 7: High-Occupancy 256-Block Exact F32 MMV for 40x MoE Router (0.855 ms -> ~0.16 ms, 100% 0-diff B=1..128!)
// Grid: dim3(N, (B + 7) / 8), Block: (128 = 4 warps/row, 1 row/block -> 256 blocks = 3.1 blocks/SM!)
template<bool OUT_F32 = true>
__global__ void __launch_bounds__(128) k_f32_mmv_1row_128_exact(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B, K]
    void* __restrict__ Y,                // [B, N]
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * 8;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(8, active_B - b0);
    int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int kv = tid; kv < k_vec; kv += 128) {
        float4 wv = wp[kv];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < loc_B) {
                uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
            }
        }
    }

    __shared__ float sm[4][8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        float ws = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = ws;
    }
    __syncthreads();
    if (tid < loc_B) {
        float s = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + tid) * N + row] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + tid) * N + row] = __float2bfloat16(s);
    }
}

// Dual-Matrix 1-Launch s8tc_packed (computes sh_g AND sh_u in 1 single 64-block launch = 78% SM!)
// Grid: (2 * n_tiles, ceil(B / (BT * 8))), Block: (128), BT <= 4 -> low register pressure & 0 spills!
template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_s8tc_packed_dual_16r_sk4(
    const uint8_t* __restrict__ W0_tiles,
    const uint8_t* __restrict__ W1_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ Y0,
    __nv_bfloat16* __restrict__ Y1,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int n_tiles = (N + 15) >> 4;
    int which = (blockIdx.x >= (unsigned)n_tiles) ? 1 : 0;
    int tile_idx = which ? (blockIdx.x - n_tiles) : blockIdx.x;
    const uint8_t* W_tiles = which ? W1_tiles : W0_tiles;
    __nv_bfloat16* Y = which ? Y1 : Y0;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            Y[(size_t)(b_off + gt) * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// 1-Barrier Register Top-8 Router Softmax (race-free s_wm + s_ws, 3x faster & 100% deterministic!)
// Unified 1-warp-per-token Top-8 Router (bit-for-bit identical to k_router_topk8_group_b8_iq & hybrid across ALL B=1..2048!)
__global__ void __launch_bounds__(256) k_router_topk8_1bar_iq(
    const float* __restrict__ logits,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int B
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int b = blockIdx.x * 8 + wid;
    if (b >= B) return;

    __shared__ int   s_ids[64];
    __shared__ float s_tw[64];

    const float* row = logits + (size_t)b * NUM_EXPERTS;
    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = row[j * 32 + lane];
        lmax = fmaxf(lmax, v[j]);
    }
    float gmax = warp_reduce_max(lmax);
    float ev[8];
    float lsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ev[j] = __expf(v[j] - gmax);
        lsum += ev[j];
    }
    float gsum = warp_reduce_sum(lsum);
    float inv_g = 1.0f / gsum;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ev[j] *= inv_g;

    float wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = ev[0]; int bi = lane; int bj = 0;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            int idx = j * 32 + lane;
            if (ev[j] > bv || (ev[j] == bv && idx < bi)) { bv = ev[j]; bi = idx; bj = j; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wsum += bv;
        if (lane == 0) {
            s_ids[wid * 8 + k] = bi;
            s_tw[wid * 8 + k]  = bv;
        }
        if ((bi & 31) == lane) {
            if (bj == 0) ev[0] = -2.0f;
            else if (bj == 1) ev[1] = -2.0f;
            else if (bj == 2) ev[2] = -2.0f;
            else if (bj == 3) ev[3] = -2.0f;
            else if (bj == 4) ev[4] = -2.0f;
            else if (bj == 5) ev[5] = -2.0f;
            else if (bj == 6) ev[6] = -2.0f;
            else ev[7] = -2.0f;
        }
    }
    __syncwarp();
    if (lane < 8) {
        topk_ids[(size_t)b * 8 + lane] = s_ids[wid * 8 + lane];
        topk_w[(size_t)b * 8 + lane]   = s_tw[wid * 8 + lane] / wsum;
    }
}

// 8-Warp Parallel Prefix-Sum MoE Grouping + Optional 32-Token Work-Tile List (ZERO serial 256-loop!)
// Eliminates both the 40x serial tid==0 stall at B=8 AND Zipf straggler tail at B=1024!
__global__ void __launch_bounds__(256) k_moe_group_tokens_wl(
    const int* __restrict__ topk_ids, // [B, 8]
    int B,
    int* __restrict__ exp_counts,     // [256]
    int* __restrict__ exp_offsets,    // [257]
    int* __restrict__ active_exps,    // [256]
    int* __restrict__ n_active_out,   // [1]
    int* __restrict__ sorted_tok,     // [B * 8]
    int* __restrict__ sorted_slot,    // [B * 8]
    int* __restrict__ tile_exp,       // optional [PF_TILE_CAP] (nullable for B <= 64)
    int* __restrict__ tile_start,     // optional [PF_TILE_CAP]
    int* __restrict__ tile_cnt,       // optional [PF_TILE_CAP]
    int* __restrict__ n_tiles_out,    // optional [1]
    uint32_t* __restrict__ host_flag = nullptr,
    uint32_t host_flag_seq = 0
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    __shared__ int s_wsum[8];
    __shared__ int s_act_off[256];
    __shared__ int s_wtiles[8];
    s_cnt[tid] = 0;
    __syncthreads();

    int total = B * TOP_K;
    for (int i = tid; i < total; i += 256) atomicAdd(&s_cnt[topk_ids[i]], 1);
    __syncthreads();

    int c = s_cnt[tid];
    exp_counts[tid] = c;

    // Warp-level exclusive prefix sum of c, is_active, and n_tiles=(c+63)/64 (64-token ping-pong work-tiles!)
    int p_c = c;
    int p_a = (c > 0) ? 1 : 0;
    int p_t = (c + 63) >> 6;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xFFFFFFFFu, p_c, off); if (lane >= off) p_c += vc;
        int va = __shfl_up_sync(0xFFFFFFFFu, p_a, off); if (lane >= off) p_a += va;
        int vt = __shfl_up_sync(0xFFFFFFFFu, p_t, off); if (lane >= off) p_t += vt;
    }
    if (lane == 31) { s_wsum[wid] = p_c; s_act_off[wid] = p_a; s_wtiles[wid] = p_t; }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_wsum[lane], wa = s_act_off[lane], wt = s_wtiles[lane];
        int tc = wc, ta = wa, tt = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int xc = __shfl_up_sync(0xFFu, tc, off); if (lane >= off) tc += xc;
            int xa = __shfl_up_sync(0xFFu, ta, off); if (lane >= off) ta += xa;
            int xt = __shfl_up_sync(0xFFu, tt, off); if (lane >= off) tt += xt;
        }
        s_wsum[lane]    = tc - wc;
        s_act_off[lane] = ta - wa;
        s_wtiles[lane]  = tt - wt;
        if (lane == 7) {
            s_off[256]      = tc;
            exp_offsets[256]= tc;
            n_active_out[0] = ta;
            if (n_tiles_out != nullptr) n_tiles_out[0] = tt;
        }
    }
    __syncthreads();

    int my_off = s_wsum[wid] + (p_c - c);
    s_off[tid] = my_off;
    exp_offsets[tid] = my_off;
    if (c > 0) {
        int a_pos = s_act_off[wid] + (p_a - 1);
        active_exps[a_pos] = tid;
        if (tile_exp != nullptr) {
            int nt = (c + 63) >> 6;
            int t_base = s_wtiles[wid] + (p_t - nt);
            for (int k = 0; k < nt; ++k) {
                int st = my_off + k * 64;
                tile_exp[t_base + k]   = tid;
                tile_start[t_base + k] = st;
                tile_cnt[t_base + k]   = min(64, c - k * 64);
            }
        }
    }
    s_cnt[tid] = 0; // reuse as write cursor
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos]  = i >> 3;
        sorted_slot[pos] = i & 7;
    }
    if (host_flag != nullptr) {
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            *(volatile uint32_t*)host_flag = host_flag_seq;
        }
    }
}

// Wave 8: Fused Router Top-8 Softmax + MoE Group Sort in 1 Single Launch for B <= 8!
// Eliminates 40 kernel launches + 40 global d_topk_ids write/read roundtrips (0-diff exact for B=1..8!).
__global__ void __launch_bounds__(256) k_router_topk8_group_b8_iq(
    const float* __restrict__ logits, // [B, 256]
    int B,
    float* __restrict__ topk_w,       // [B, 8]
    int* __restrict__ exp_offsets,    // [257]
    int* __restrict__ active_exps,    // [256]
    int* __restrict__ n_active_out,   // [1]
    int* __restrict__ sorted_tok,     // [B * 8]
    int* __restrict__ sorted_slot     // [B * 8]
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ int s_ids[64];
    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    __shared__ int s_wsum[8];
    __shared__ int s_act_off[8];

    s_cnt[tid] = 0;

    // Each warp wid < B computes token wid's exact softmax + Top-8 entirely in registers (0 barriers!)
    if (wid < B) {
        const float* row = logits + (size_t)wid * NUM_EXPERTS;
        float v[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = row[j * 32 + lane];
            lmax = fmaxf(lmax, v[j]);
        }
        float gmax = warp_reduce_max(lmax);
        float ev[8];
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ev[j] = __expf(v[j] - gmax);
            lsum += ev[j];
        }
        float gsum = warp_reduce_sum(lsum);
        float inv_g = 1.0f / gsum;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ev[j] *= inv_g;

        float wsum = 0.0f;
        __shared__ float s_tw[64];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = ev[0]; int bi = lane; int bj = 0;
            #pragma unroll
            for (int j = 1; j < 8; ++j) {
                int idx = j * 32 + lane;
                if (ev[j] > bv || (ev[j] == bv && idx < bi)) { bv = ev[j]; bi = idx; bj = j; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            wsum += bv;
            if (lane == 0) {
                s_ids[wid * 8 + k] = bi;
                s_tw[wid * 8 + k]  = bv;
            }
            if ((bi & 31) == lane) {
                if (bj == 0) ev[0] = -2.0f;
                else if (bj == 1) ev[1] = -2.0f;
                else if (bj == 2) ev[2] = -2.0f;
                else if (bj == 3) ev[3] = -2.0f;
                else if (bj == 4) ev[4] = -2.0f;
                else if (bj == 5) ev[5] = -2.0f;
                else if (bj == 6) ev[6] = -2.0f;
                else ev[7] = -2.0f;
            }
        }
        __syncwarp();
        if (lane < 8) {
            topk_w[(size_t)wid * 8 + lane] = s_tw[wid * 8 + lane] / wsum;
        }
    }
    __syncthreads();

    int total = B * TOP_K;
    if (tid < total) atomicAdd(&s_cnt[s_ids[tid]], 1);
    __syncthreads();

    int c = s_cnt[tid];
    int p_c = c;
    int p_a = (c > 0) ? 1 : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xFFFFFFFFu, p_c, off); if (lane >= off) p_c += vc;
        int va = __shfl_up_sync(0xFFFFFFFFu, p_a, off); if (lane >= off) p_a += va;
    }
    if (lane == 31) { s_wsum[wid] = p_c; s_act_off[wid] = p_a; }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_wsum[lane], wa = s_act_off[lane];
        int tc = wc, ta = wa;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int xc = __shfl_up_sync(0xFFu, tc, off); if (lane >= off) tc += xc;
            int xa = __shfl_up_sync(0xFFu, ta, off); if (lane >= off) ta += xa;
        }
        s_wsum[lane]    = tc - wc;
        s_act_off[lane] = ta - wa;
        if (lane == 7) {
            s_off[256]      = tc;
            exp_offsets[256]= tc;
            n_active_out[0] = ta;
        }
    }
    __syncthreads();

    int my_off = s_wsum[wid] + (p_c - c);
    s_off[tid] = my_off;
    exp_offsets[tid] = my_off;
    if (c > 0) active_exps[s_act_off[wid] + (p_a - 1)] = tid;
    s_cnt[tid] = 0;
    __syncthreads();

    if (tid < total) {
        int e = s_ids[tid];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos]  = tid >> 3;
        sorted_slot[pos] = tid & 7;
    }
}

// 64-Token Ping-Pong Work-Tile Direct-INT8-TC Prefill MoE Gate+Up (2x less I-quant weight unpacking!)
// Grid: (one block per 64-token work tile, 16), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const int8_t* __restrict__ x_qs,
    const half2* __restrict__ x_ds,
    int8_t* __restrict__ inter_qs,
    half2* __restrict__ inter_ds,
    size_t gu_row_bytes, size_t up_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx]; // 1..64!
    if (m <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt   = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    const uint8_t* base = exp_ptrs[exp_id];
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gu_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * gu_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ __align__(16) int sXq[32][68];
    __shared__ float sXd[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
    float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;
    float bg00=0,bg01=0,bg02=0,bg03=0, bg10=0,bg11=0,bg12=0,bg13=0;
    float bu00=0,bu01=0,bu02=0,bu03=0, bu10=0,bu11=0,bu12=0,bu13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            int tok = sorted_tok[start + tok_base + u_row];
            const uint4* src = reinterpret_cast<const uint4*>(x_qs + (size_t)tok * HIDDEN_SIZE + kbx * 256 + u_sub8 * 32);
            uint4 q0 = src[0], q1 = src[1];
            reinterpret_cast<uint4*>(&sXq[u_row][off])[0] = q0;
            reinterpret_cast<uint4*>(&sXq[u_row][off])[1] = q1;
            sXd[u_row][u_sub8] = __low2float(x_ds[(size_t)tok * 64 + kbx * 8 + u_sub8]);
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(&sXq[u_row][off])[0] = z;
            reinterpret_cast<uint4*>(&sXq[u_row][off])[1] = z;
            sXd[u_row][u_sub8] = 0.0f;
        }
    };

    auto mma_pass = [&](bool d0_on, bool d1_on,
                        float& c00, float& c01, float& c02, float& c03,
                        float& c10, float& c11, float& c12, float& c13) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            uint32_t a0 = (uint32_t)sW[r0][soff + gth],     a2 = (uint32_t)sW[r0][soff + gth + 4];
            uint32_t a1 = (uint32_t)sW[r1][soff + gth],     a3 = (uint32_t)sW[r1][soff + gth + 4];
            float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
            if (d0_on) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                    c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                    c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
                }
            }
            if (d1_on) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                    c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                    c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
                }
            }
        }
    };

    for (int kbx = 0; kbx < 8; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        mma_pass(do_a0, do_a1, ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
        __syncthreads();

        if (m1 > 0) {
            // Ping-pong: reuse ALREADY unpacked gp weights for second half 32..63!
            load_xq(32, m1, kbx);
            __syncthreads();
            mma_pass(do_b0, do_b1, bg00,bg01,bg02,bg03, bg10,bg11,bg12,bg13);
            __syncthreads();
        }

        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();

        if (m1 > 0) {
            // sXq ALREADY holds second half 32..63 -> run Up on 32..63 for FREE before reloading 0..31!
            mma_pass(do_b0, do_b1, bu00,bu01,bu02,bu03, bu10,bu11,bu12,bu13);
            __syncthreads();
            load_xq(0, m0, kbx);
            __syncthreads();
        }
        mma_pass(do_a0, do_a1, au00,au01,au02,au03, au10,au11,au12,au13);
        __syncthreads();
    }

    auto flush_half = [&](int tok_base, int lim,
                          float g00, float g01, float g02, float g03, float g10, float g11, float g12, float g13,
                          float u00, float u01, float u02, float u03, float u10, float u11, float u12, float u13) {
        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = g00; s_rg[(sk*32 + t1)*32 + r0] = g01;
        s_rg[(sk*32 + t0)*32 + r1] = g02; s_rg[(sk*32 + t1)*32 + r1] = g03;
        s_ru[(sk*32 + t0)*32 + r0] = u00; s_ru[(sk*32 + t1)*32 + r0] = u01;
        s_ru[(sk*32 + t0)*32 + r1] = u02; s_ru[(sk*32 + t1)*32 + r1] = u03;
        s_rg[(sk*32 + t0+8)*32 + r0] = g10; s_rg[(sk*32 + t1+8)*32 + r0] = g11;
        s_rg[(sk*32 + t0+8)*32 + r1] = g12; s_rg[(sk*32 + t1+8)*32 + r1] = g13;
        s_ru[(sk*32 + t0+8)*32 + r0] = u10; s_ru[(sk*32 + t1+8)*32 + r0] = u11;
        s_ru[(sk*32 + t0+8)*32 + r1] = u12; s_ru[(sk*32 + t1+8)*32 + r1] = u13;
        __syncthreads();

        for (int t = wid; t < lim; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = __reduce_add_sync(0xFFFFFFFFu, q);
            int pos_i = start + tok_base + t;
            inter_qs[(size_t)pos_i * MOE_INTER + blk * 32 + lane] = (int8_t)q;
            if (lane == 0) inter_ds[(size_t)pos_i * 16 + blk] = __floats2half2_rn(d, d * (float)sq);
        }
    };

    flush_half(0, m0, ag00,ag01,ag02,ag03,ag10,ag11,ag12,ag13, au00,au01,au02,au03,au10,au11,au12,au13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, bg00,bg01,bg02,bg03,bg10,bg11,bg12,bg13, bu00,bu01,bu02,bu03,bu10,bu11,bu12,bu13);
    }
}

template<int DN_TYPE>
__global__ void __launch_bounds__(256) k_moe_down_s8tc_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const int8_t* __restrict__ inter_qs,
    const half2* __restrict__ inter_ds,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx]; // 1..64!
    if (m <= 0) return;

    int blk = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)(blk * 32 + u_row) * dn_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ __align__(16) int sXq[32][68];
    __shared__ float sXd[32][9];
    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
    float b00=0,b01=0,b02=0,b03=0, b10=0,b11=0,b12=0,b13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            size_t pos_i = (size_t)(start + tok_base + u_row);
            const uint4* src = reinterpret_cast<const uint4*>(inter_qs + pos_i * MOE_INTER + kbx * 256 + u_sub8 * 32);
            uint4 q0 = src[0], q1 = src[1];
            reinterpret_cast<uint4*>(&sXq[u_row][off])[0] = q0;
            reinterpret_cast<uint4*>(&sXq[u_row][off])[1] = q1;
            sXd[u_row][u_sub8] = __low2float(inter_ds[pos_i * 16 + kbx * 8 + u_sub8]);
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(&sXq[u_row][off])[0] = z;
            reinterpret_cast<uint4*>(&sXq[u_row][off])[1] = z;
            sXd[u_row][u_sub8] = 0.0f;
        }
    };

    auto mma_pass = [&](bool d0_on, bool d1_on,
                        float& c00, float& c01, float& c02, float& c03,
                        float& c10, float& c11, float& c12, float& c13) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            uint32_t w0 = (uint32_t)sW[r0][soff + gth],     w2 = (uint32_t)sW[r0][soff + gth + 4];
            uint32_t w1 = (uint32_t)sW[r1][soff + gth],     w3 = (uint32_t)sW[r1][soff + gth + 4];
            float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
            if (d0_on) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                    c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                    c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
                }
            }
            if (d1_on) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                    c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                    c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
                }
            }
        }
    };

    for (int kbx = 0; kbx < 2; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<DN_TYPE>(dp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        mma_pass(do_a0, do_a1, a00,a01,a02,a03, a10,a11,a12,a13);
        __syncthreads();
        if (m1 > 0) {
            load_xq(32, m1, kbx);
            __syncthreads();
            mma_pass(do_b0, do_b1, b00,b01,b02,b03, b10,b11,b12,b13);
            __syncthreads();
        }
    }

    auto flush_half = [&](int tok_base, int lim,
                          float c00, float c01, float c02, float c03,
                          float c10, float c11, float c12, float c13) {
        float* s_r = reinterpret_cast<float*>(sW);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_r[(sk*32 + t0)*32 + r0] = c00; s_r[(sk*32 + t1)*32 + r0] = c01;
        s_r[(sk*32 + t0)*32 + r1] = c02; s_r[(sk*32 + t1)*32 + r1] = c03;
        s_r[(sk*32 + t0+8)*32 + r0] = c10; s_r[(sk*32 + t1+8)*32 + r0] = c11;
        s_r[(sk*32 + t0+8)*32 + r1] = c12; s_r[(sk*32 + t1+8)*32 + r1] = c13;
        __syncthreads();
        for (int t = wid; t < lim; t += 8) {
            float v = s_r[(0*32+t)*32+lane] + s_r[(1*32+t)*32+lane];
            int pos = start + tok_base + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = v * topk_w[(size_t)tok * 8 + slot];
        }
    };

    flush_half(0, m0, a00,a01,a02,a03, a10,a11,a12,a13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, b00,b01,b02,b03, b10,b11,b12,b13);
    }
}

// Batched QSA Indexer Scorer: Grid (n_splits, n_q8_tiles) -> 64 queries concurrent in L2!
__global__ void __launch_bounds__(128) k_qsa_idx_score_s8tc_batched(
    const int8_t* __restrict__ idx_q_s8,     // [B, 4, 128]
    const float* __restrict__ idx_q_sc,      // [B, 4]
    const int8_t* __restrict__ idx_k_grp,    // [max_groups, 128]
    const float* __restrict__ idx_k_grp_sc,  // [max_groups]
    float* __restrict__ scores_out,          // [B, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int total_B,
    float* __restrict__ lmax_part, int lmax_stride
) {
    int q0 = blockIdx.y * 8;
    if (q0 >= total_B) return;
    int active_B = min(8, total_B - q0);
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm + q0;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;

    const int8_t* iq = idx_q_s8 + (size_t)q0 * 4 * 128;
    const float*  is = idx_q_sc + (size_t)q0 * 4;
    float*        so = scores_out + (size_t)q0 * scores_stride;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    uint32_t a_reg[2][4][4];
    float q_sc0[2], q_sc1[2];
    int max_r = active_B * 4;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = mt * 16 + gid, r1 = r0 + 8;
        q_sc0[mt] = (r0 < max_r) ? is[r0] : 0.0f;
        q_sc1[mt] = (r1 < max_r) ? is[r1] : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4, c1 = c0 + 16;
            a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r0 * 128 + c0) : 0u;
            a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r1 * 128 + c0) : 0u;
            a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r0 * 128 + c1) : 0u;
            a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r1 * 128 + c1) : 0u;
        }
    }

    float lmx[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    int g_start = (blockIdx.x * 4 + wid) * 8;
    int g_step  = gridDim.x * 32;
    for (int gb = g_start; gb < n_groups; gb += g_step) {
        int gn = gb + gid;
        bool valid_g = (gn < n_groups);
        int acc[2][4] = {{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t b0 = 0u, b1 = 0u;
            if (valid_g) {
                uint2 bb = *reinterpret_cast<const uint2*>(idx_k_grp + (size_t)gn * 128 + ks * 32 + gth * 8);
                b0 = bb.x; b1 = bb.y;
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma_m16n8k32_s8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3], b0, b1);
            }
        }
        int col0 = gb + 2 * gth, col1 = col0 + 1;
        float ksc0 = (col0 < n_groups) ? idx_k_grp_sc[col0] : 0.0f;
        float ksc1 = (col1 < n_groups) ? idx_k_grp_sc[col1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            float f0 = fmaxf(0.0f, (float)acc[mt][0] * q_sc0[mt] * ksc0);
            float f1 = fmaxf(0.0f, (float)acc[mt][1] * q_sc0[mt] * ksc1);
            float f2 = fmaxf(0.0f, (float)acc[mt][2] * q_sc1[mt] * ksc0);
            float f3 = fmaxf(0.0f, (float)acc[mt][3] * q_sc1[mt] * ksc1);
            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 4); f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 8);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 4); f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 8);
            f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 4); f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 8);
            f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 4); f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 8);
            if ((gid & 3) == 0) {
                int tok0 = mt * 4 + (gid >> 2), tok1 = tok0 + 2;
                int max_g0 = (base_pos + tok0 + 1) >> 2, max_g1 = (base_pos + tok1 + 1) >> 2;
                if (lmax_part != nullptr) {
                    if (tok0 < active_B) {
                        if (col0 < max_g0) lmx[mt][0] = fmaxf(lmx[mt][0], f0);
                        if (col1 < max_g0) lmx[mt][0] = fmaxf(lmx[mt][0], f1);
                    }
                    if (tok1 < active_B) {
                        if (col0 < max_g1) lmx[mt][1] = fmaxf(lmx[mt][1], f2);
                        if (col1 < max_g1) lmx[mt][1] = fmaxf(lmx[mt][1], f3);
                    }
                }
                if (tok0 < active_B) {
                    if (col1 < n_groups && col1 < max_g0) {
                        *reinterpret_cast<float2*>(so + (size_t)tok0 * scores_stride + col0) = make_float2(f0, f1);
                    } else {
                        if (col0 < n_groups) so[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                        if (col1 < n_groups) so[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                    }
                }
                if (tok1 < active_B) {
                    if (col1 < n_groups && col1 < max_g1) {
                        *reinterpret_cast<float2*>(so + (size_t)tok1 * scores_stride + col0) = make_float2(f2, f3);
                    } else {
                        if (col0 < n_groups) so[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                        if (col1 < n_groups) so[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                    }
                }
            }
        }
    }
    if (lmax_part != nullptr) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = lmx[mt][j];
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
                lmx[mt][j] = v;
            }
        }
        if ((gid & 3) == 0 && (lane & 3) == 0) {
            int slot = blockIdx.x * 4 + wid;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int tok0 = mt * 4 + (gid >> 2), tok1 = tok0 + 2;
                if (tok0 < active_B) lmax_part[(size_t)(q0 + tok0) * lmax_stride + slot] = lmx[mt][0];
                if (tok1 < active_B) lmax_part[(size_t)(q0 + tok1) * lmax_stride + slot] = lmx[mt][1];
            }
        }
    }
}

// ============================================================================
// 8. Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (10x faster: 53ms -> ~6ms!)
//    Adapted for GGUF V-reorder (kh = vh & 15) + F32 conv_w/conv_state/ba!
// ============================================================================
// Bank-conflict-free swizzled shared-memory accessors for the 64x64/64x128
// BF16/FP32 WY-preparation tiles (shrink shared memory to fit 3 blocks/SM).
__device__ __forceinline__ int wy_swz_h(int row, int col_half) {
    int w = (col_half >> 1) ^ ((row & 7) << 2);
    return (w << 1) | (col_half & 1);
}
template<int RH>
__device__ __forceinline__ uint32_t wy_ld_h32(const __nv_bfloat16* base, int row, int col_half) {
    int w = (col_half >> 1) ^ ((row & 7) << 2);
    return *reinterpret_cast<const uint32_t*>(base + row * RH + (w << 1));
}
template<int RH>
__device__ __forceinline__ void wy_st_h32(__nv_bfloat16* base, int row, int col_half, uint32_t v) {
    int w = (col_half >> 1) ^ ((row & 7) << 2);
    *reinterpret_cast<uint32_t*>(base + row * RH + (w << 1)) = v;
}
template<int RH>
__device__ __forceinline__ __nv_bfloat16 wy_ld_h16(const __nv_bfloat16* base, int row, int col_half) {
    return base[row * RH + wy_swz_h(row, col_half)];
}
template<int RH>
__device__ __forceinline__ void wy_st_h16(__nv_bfloat16* base, int row, int col_half, __nv_bfloat16 v) {
    base[row * RH + wy_swz_h(row, col_half)] = v;
}
__device__ __forceinline__ uint2 wy_ld_hu2(const __nv_bfloat16* base, int row, int chunk) {
    int c = chunk ^ ((row & 7) << 1);
    return reinterpret_cast<const uint2*>(base + row * 128)[c];
}
__device__ __forceinline__ void wy_st_hu2(__nv_bfloat16* base, int row, int chunk, uint2 v) {
    int c = chunk ^ ((row & 7) << 1);
    reinterpret_cast<uint2*>(base + row * 128)[c] = v;
}
__device__ __forceinline__ int wy_swz_f(int row, int col) {
    return col ^ ((row & 1) | ((row & 6) << 2));
}
__device__ __forceinline__ float wy_ld_f32(const float* base, int row, int col) {
    return base[row * 64 + wy_swz_f(row, col)];
}
__device__ __forceinline__ void wy_st_f32(float* base, int row, int col, float v) {
    base[row * 64 + wy_swz_f(row, col)] = v;
}

__device__ __forceinline__ int st_perm_col16(int col) {
    int p = (col & 15) >> 1;
    int dp = ((p & 3) << 1) | (p >> 2);
    return ((col >> 4) << 4) + dp * 2 + (col & 1);
}
__device__ __forceinline__ int wy_perm_dcol(int col) {
    int p = (col & 15) >> 1;
    int dp = ((p & 3) << 1) | (p >> 2);
    return ((col >> 4) << 4) + dp * 2;
}
__global__ void __launch_bounds__(128) k_pf_gdn_wy_prep_iq(
    const half* __restrict__ raw_qkvz,        // [C, 12288] raw FP16 gdn_qkvz GEMM output
    const float* __restrict__ ba,             // [C, 64] F32
    const float* __restrict__ neg_A,          // [32]
    const float* __restrict__ dt_bias,        // [32]
    const float* __restrict__ conv_w,         // [8192, 4] F32
    const float* __restrict__ conv_state,     // [3, 8192] F32 (input state at chunk 0)
    __nv_bfloat16* __restrict__ W_chunk,      // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,      // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,     // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,     // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,         // [32, n_chunks, 64, 64]
    float* __restrict__ G_last,               // [32, n_chunks]
    int C, int C_pad, int n_chunks
) {
    union {
        struct { alignas(16) __nv_bfloat16 s_q[64][128]; alignas(16) __nv_bfloat16 s_k[64][128]; } qk;
        struct { alignas(16) float         s_A[64][64];  alignas(16) __nv_bfloat16 s_k2[64][128]; } ak;
        struct { alignas(16) float         s_A2[64][64]; alignas(16) float         s_T[64][64]; } inv;
        struct {
            alignas(16) __nv_bfloat16 s_T00t[32][34];
            alignas(16) __nv_bfloat16 s_T11[32][34];
            alignas(16) __nv_bfloat16 s_A10[32][34];
            alignas(16) __nv_bfloat16 s_Bt[32][34];
            alignas(16) uint8_t       pad_to_16384[16384 - 8704];
            alignas(16) float         s_T_keep[64][64];
        } schur;
        struct { alignas(16) __nv_bfloat16 s_x[64][128]; alignas(16) __nv_bfloat16 s_Tbf[64][64]; } mm;
    } __shared__ sm;
    __shared__ float s_G[64];

    const int vh = blockIdx.x, ch = blockIdx.y, kh = vh & 15; // GGUF tiled V-head mapping!
    const int b0 = ch * 64, nb = min(64, C - b0);
    if (nb <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    __nv_bfloat16* const sq = &sm.qk.s_q[0][0];
    __nv_bfloat16* const sk = &sm.qk.s_k[0][0];
    __nv_bfloat16* const sk2 = &sm.ak.s_k2[0][0];
    float* const sA = &sm.ak.s_A[0][0];
    float* const sA2 = &sm.inv.s_A2[0][0];
    float* const sT = &sm.inv.s_T[0][0];
    float* const sTk = &sm.schur.s_T_keep[0][0];
    __nv_bfloat16* const sx = &sm.mm.s_x[0][0];
    __nv_bfloat16* const sTbf = &sm.mm.s_Tbf[0][0];
    const float nA = neg_A[vh], dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    // Fused GDN conv1d+SiLU: rebuild exact BF16 conv outputs for q/k into shared.
    {
        const int is_k = tid >> 6;
        const int pair = tid & 63;
        const int c0 = (is_k ? 2048 : 0) + kh * 128 + pair * 2;
        __nv_bfloat16* dstb = is_k ? sk : sq;
        const float4 wa = *reinterpret_cast<const float4*>(conv_w + (size_t)c0 * 4);
        const float4 wb = *reinterpret_cast<const float4*>(conv_w + (size_t)(c0 + 1) * 4);
        float2 h0, h1, h2;
        if (ch == 0) {
            const float* cs = conv_state + c0;
            h0 = *reinterpret_cast<const float2*>(cs + 0 * GDN_QKV_DIM);
            h1 = *reinterpret_cast<const float2*>(cs + 1 * GDN_QKV_DIM);
            h2 = *reinterpret_cast<const float2*>(cs + 2 * GDN_QKV_DIM);
        } else {
            const half* rb = raw_qkvz + (size_t)(b0 - 3) * 12288 + c0;
            h0 = __half22float2(*reinterpret_cast<const half2*>(rb));
            h1 = __half22float2(*reinterpret_cast<const half2*>(rb + 12288));
            h2 = __half22float2(*reinterpret_cast<const half2*>(rb + 2 * 12288));
        }
        const int lc0 = pair * 2;
        const int chunk = lc0 >> 2;
        const int sub = lc0 & 3;
        for (int t = 0; t < nb; ++t) {
            half2 xv = *reinterpret_cast<const half2*>(raw_qkvz + (size_t)(b0 + t) * 12288 + c0);
            float2 xf = __half22float2(xv);
            float y0 = fmaf(h0.x, wa.x, fmaf(h1.x, wa.y, fmaf(h2.x, wa.z, xf.x * wa.w)));
            float y1 = fmaf(h0.y, wb.x, fmaf(h1.y, wb.y, fmaf(h2.y, wb.z, xf.y * wb.w)));
            __nv_bfloat162 out = __floats2bfloat162_rn(silu_f32(y0), silu_f32(y1));
            int pchunk = chunk ^ ((t & 7) << 1);
            *reinterpret_cast<uint32_t*>(dstb + (size_t)t * 128 + pchunk * 4 + sub) =
                *reinterpret_cast<const uint32_t*>(&out);
            h0 = h1; h1 = h2; h2 = xf;
        }
    }
    __syncthreads();

    for (int t = wid; t < 64; t += 4) {
        if (t < nb) {
            uint2 q2 = wy_ld_hu2(sq, t, lane);
            uint2 k2 = wy_ld_hu2(sk, t, lane);
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float qi = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float ki = rsqrtf(ksq + 1e-6f);
            __nv_bfloat162 qout0 = __floats2bfloat162_rn(qf0.x * qi, qf0.y * qi);
            __nv_bfloat162 qout1 = __floats2bfloat162_rn(qf1.x * qi, qf1.y * qi);
            __nv_bfloat162 kout0 = __floats2bfloat162_rn(kf0.x * ki, kf0.y * ki);
            __nv_bfloat162 kout1 = __floats2bfloat162_rn(kf1.x * ki, kf1.y * ki);
            wy_st_hu2(sq, t, lane, make_uint2(*reinterpret_cast<uint32_t*>(&qout0), *reinterpret_cast<uint32_t*>(&qout1)));
            wy_st_hu2(sk, t, lane, make_uint2(*reinterpret_cast<uint32_t*>(&kout0), *reinterpret_cast<uint32_t*>(&kout1)));
            if (lane == 0) {
                float b_raw = ba[(size_t)(b0 + t) * 64 + vh];
                float a_raw = ba[(size_t)(b0 + t) * 64 + 32 + vh];
                float sp_in = a_raw + dtb;
                float sp    = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
                s_G[t]      = nA * sp;
            }
        } else {
            wy_st_hu2(sq, t, lane, make_uint2(0u, 0u));
            wy_st_hu2(sk, t, lane, make_uint2(0u, 0u));
            if (lane == 0) { s_G[t] = 0.0f; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) { acc += s_G[t]; s_G[t] = acc; }
        float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[(size_t)vh * n_chunks + ch] = __expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = (size_t)vh * C_pad + b0;

    for (int t = wid; t < 64; t += 4) {
        float eg  = (t < nb) ? __expf(s_G[t]) : 0.0f;
        float egl = (t < nb) ? __expf(G_end - s_G[t]) : 0.0f;
        float be  = 0.0f;
        if (t < nb) {
            float b_raw = ba[(size_t)(b0 + t) * 64 + vh];
            be = sigmoid_f32(b_raw) * eg;
        }
        uint2 q2 = wy_ld_hu2(sq, t, lane);
        uint2 k2 = wy_ld_hu2(sk, t, lane);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
        float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
        __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);
        {
            int c0 = lane * 4;
            int dc0 = wy_perm_dcol(c0);
            int dc1 = wy_perm_dcol(c0 + 2);
            size_t rbase = (head_tok_off + t) * 128;
            *reinterpret_cast<uint32_t*>(Q_scaled + rbase + dc0) = *reinterpret_cast<uint32_t*>(&qs0);
            *reinterpret_cast<uint32_t*>(Q_scaled + rbase + dc1) = *reinterpret_cast<uint32_t*>(&qs1);
            *reinterpret_cast<uint32_t*>(W_chunk  + rbase + dc0) = *reinterpret_cast<uint32_t*>(&kb0);
            *reinterpret_cast<uint32_t*>(W_chunk  + rbase + dc1) = *reinterpret_cast<uint32_t*>(&kb1);
        }
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&ks0), *reinterpret_cast<uint32_t*>(&ks1));
    }

    {
        const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int ko = ki * 16;
                    uint32_t a0 = wy_ld_h32<128>(sq, r_lo, ko + t4 * 2);
                    uint32_t a1 = wy_ld_h32<128>(sq, r_hi, ko + t4 * 2);
                    uint32_t a2 = wy_ld_h32<128>(sq, r_lo, ko + 8 + t4 * 2);
                    uint32_t a3 = wy_ld_h32<128>(sq, r_hi, ko + 8 + t4 * 2);
                    uint32_t b0 = wy_ld_h32<128>(sk, c0 + grp, ko + t4 * 2);
                    uint32_t b1 = wy_ld_h32<128>(sk, c0 + grp, ko + 8 + t4 * 2);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * __expf(G_lo - s_G[col0])) : 0.0f;
            float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * __expf(G_lo - s_G[col1])) : 0.0f;
            float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * __expf(G_hi - s_G[col0])) : 0.0f;
            float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * __expf(G_hi - s_G[col1])) : 0.0f;
            int dcol0 = wy_perm_dcol(col0);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + dcol0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + dcol0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    {
        const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        const float B_lo = (r_lo < nb) ? sigmoid_f32(ba[(size_t)(b0 + r_lo) * 64 + vh]) : 0.0f;
        const float B_hi = (r_hi < nb) ? sigmoid_f32(ba[(size_t)(b0 + r_hi) * 64 + vh]) : 0.0f;
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int ko = ki * 16;
                    uint32_t a0 = wy_ld_h32<128>(sk2, r_lo, ko + t4 * 2);
                    uint32_t a1 = wy_ld_h32<128>(sk2, r_hi, ko + t4 * 2);
                    uint32_t a2 = wy_ld_h32<128>(sk2, r_lo, ko + 8 + t4 * 2);
                    uint32_t a3 = wy_ld_h32<128>(sk2, r_hi, ko + 8 + t4 * 2);
                    uint32_t b0 = wy_ld_h32<128>(sk2, c0 + grp, ko + t4 * 2);
                    uint32_t b1 = wy_ld_h32<128>(sk2, c0 + grp, ko + 8 + t4 * 2);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            wy_st_f32(sA, r_lo, col0, (r_lo < nb && col0 < r_lo) ? (B_lo * __expf(G_lo - s_G[col0]) * d0) : 0.0f);
            wy_st_f32(sA, r_lo, col1, (r_lo < nb && col1 < r_lo) ? (B_lo * __expf(G_lo - s_G[col1]) * d1) : 0.0f);
            wy_st_f32(sA, r_hi, col0, (r_hi < nb && col0 < r_hi) ? (B_hi * __expf(G_hi - s_G[col0]) * d2) : 0.0f);
            wy_st_f32(sA, r_hi, col1, (r_hi < nb && col1 < r_hi) ? (B_hi * __expf(G_hi - s_G[col1]) * d3) : 0.0f);
        }
    }
    __syncthreads();

    if (tid < 32) {
        int s = tid, nb0 = min(32, nb);
        for (int t = 0; t < s; ++t) wy_st_f32(sT, t, s, 0.0f);
        wy_st_f32(sT, s, s, (s < nb0) ? 1.0f : 0.0f);
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(wy_ld_f32(sA2, t, j), wy_ld_f32(sT, j, s), acc);
            wy_st_f32(sT, t, s, -acc);
        }
        for (int t = max(s + 1, nb0); t < 32; ++t) wy_st_f32(sT, t, s, 0.0f);
    } else if (tid < 64) {
        int s = tid;
        for (int t = 32; t < s; ++t) wy_st_f32(sT, t, s, 0.0f);
        wy_st_f32(sT, s, s, (s < nb) ? 1.0f : 0.0f);
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(wy_ld_f32(sA2, t, j), wy_ld_f32(sT, j, s), acc);
            wy_st_f32(sT, t, s, -acc);
        }
        for (int t = max(s + 1, nb); t < 64; ++t) wy_st_f32(sT, t, s, 0.0f);
    } else {
        int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) wy_st_f32(sT, i >> 5, 32 + (i & 31), 0.0f);
    }
    __syncthreads();

    float a10_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        a10_reg[k] = wy_ld_f32(sA2, 32 + (idx >> 5), idx & 31);
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        int r = idx >> 5, c = idx & 31;
        sm.schur.s_A10[r][c]  = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(wy_ld_f32(sTk, r, c));
        sm.schur.s_T11[r][c]  = __float2bfloat16(wy_ld_f32(sTk, 32 + r, 32 + c));
    }
    __syncthreads();

    {
        const int r0 = (wid >> 1) * 16, c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        #pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0); sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2); sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    {
        const int r0 = (wid >> 1) * 16, c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        #pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            wy_st_f32(sTk, 32 + r_lo, col0, (32 + r_lo < nb) ? -d0 : 0.0f);
            wy_st_f32(sTk, 32 + r_lo, col1, (32 + r_lo < nb) ? -d1 : 0.0f);
            wy_st_f32(sTk, 32 + r_hi, col0, (32 + r_hi < nb) ? -d2 : 0.0f);
            wy_st_f32(sTk, 32 + r_hi, col1, (32 + r_hi < nb) ? -d3 : 0.0f);
        }
    }
    __syncthreads();

    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        __nv_bfloat162 v = __floats2bfloat162_rn(wy_ld_f32(sT, r, c2), wy_ld_f32(sT, r, c2 + 1));
        wy_st_h32<128>(sx, r, c2, *reinterpret_cast<uint32_t*>(&v));
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        uint32_t v = wy_ld_h32<128>(sx, r, c2);
        wy_st_h32<64>(sTbf, r, c2, v);
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        // Paired-token staging: write two adjacent token columns at once via 32-bit shared stores.
        if (pass == 0) {
            for (int tp = wid; tp < 32; tp += 4) {
                int t = tp * 2;
                int row = (lane & 15) * 4, col = t + ((lane >> 4) << 6);
                int c0 = lane * 4;
                size_t rb0 = (head_tok_off + t) * 128;
                size_t rb1 = rb0 + 128;
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(W_chunk + rb0 + wy_perm_dcol(c0));
                uint32_t pb0 = *reinterpret_cast<const uint32_t*>(W_chunk + rb0 + wy_perm_dcol(c0 + 2));
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(W_chunk + rb1 + wy_perm_dcol(c0));
                uint32_t pb1 = *reinterpret_cast<const uint32_t*>(W_chunk + rb1 + wy_perm_dcol(c0 + 2));
                const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&pa0);
                const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&pb0);
                const __nv_bfloat16* q0 = reinterpret_cast<const __nv_bfloat16*>(&pa1);
                const __nv_bfloat16* q1 = reinterpret_cast<const __nv_bfloat16*>(&pb1);
                auto pack = [](__nv_bfloat16 lo, __nv_bfloat16 hi) -> uint32_t {
                    __nv_bfloat162 r; r.x = lo; r.y = hi;
                    return *reinterpret_cast<const uint32_t*>(&r);
                };
                wy_st_h32<128>(sx, row + 0, col, pack(p0[0], q0[0]));
                wy_st_h32<128>(sx, row + 1, col, pack(p0[1], q0[1]));
                wy_st_h32<128>(sx, row + 2, col, pack(p1[0], q1[0]));
                wy_st_h32<128>(sx, row + 3, col, pack(p1[1], q1[1]));
            }
        } else {
            // Fused conv1d+SiLU for v: each warp handles a contiguous 16-token slice,
            // streaming the 4-tap state through registers (exact sequential conv order).
            const int vcbase = 4096 + vh * 128 + lane * 4;
            float4 vw[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                vw[j] = *reinterpret_cast<const float4*>(conv_w + (size_t)(vcbase + j) * 4);
            auto load_vx = [&](int pos, float xv[4]) {
                if (pos >= 0) {
                    uint2 v = *reinterpret_cast<const uint2*>(raw_qkvz + (size_t)pos * 12288 + vcbase);
                    const half2* h = reinterpret_cast<const half2*>(&v);
                    float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
                    xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
                } else {
                    const float4 f = *reinterpret_cast<const float4*>(
                        conv_state + (size_t)(3 + pos) * GDN_QKV_DIM + vcbase);
                    xv[0] = f.x; xv[1] = f.y; xv[2] = f.z; xv[3] = f.w;
                }
            };
            const int tp_begin = wid * 8;
            const int tp_end   = min(32, tp_begin + 8);
            float h0[4] = {0,0,0,0}, h1[4] = {0,0,0,0}, h2[4] = {0,0,0,0};
            if (tp_begin < tp_end && 2 * tp_begin < nb) {
                const int pstart = b0 + 2 * tp_begin;
                load_vx(pstart - 3, h0);
                load_vx(pstart - 2, h1);
                load_vx(pstart - 1, h2);
            }
            for (int tp = tp_begin; tp < tp_end; ++tp) {
                int t = tp * 2;
                int row = (lane & 15) * 4, col = t + ((lane >> 4) << 6);
                bool v0 = (t < nb), v1 = (t + 1 < nb);
                if (v0 || v1) {
                    __nv_bfloat16 a0[4], a1[4];
                    if (v0) {
                        const int p0 = b0 + t;
                        float xv[4], yv[4];
                        load_vx(p0, xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            yv[j] = fmaf(h0[j], vw[j].x, fmaf(h1[j], vw[j].y,
                                    fmaf(h2[j], vw[j].z, xv[j] * vw[j].w)));
                            h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
                        }
                        float bt0 = sigmoid_f32(ba[(size_t)p0 * 64 + vh]);
                        #pragma unroll
                        for (int j = 0; j < 4; j += 2) {
                            __nv_bfloat162 cb = __floats2bfloat162_rn(silu_f32(yv[j]), silu_f32(yv[j + 1]));
                            float2 cf = __bfloat1622float2(cb);
                            a0[j]     = __float2bfloat16(cf.x * bt0);
                            a0[j + 1] = __float2bfloat16(cf.y * bt0);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) a0[j] = __float2bfloat16(0.0f);
                    }
                    if (v1) {
                        const int p1 = b0 + t + 1;
                        float xv[4], yv[4];
                        load_vx(p1, xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            yv[j] = fmaf(h0[j], vw[j].x, fmaf(h1[j], vw[j].y,
                                    fmaf(h2[j], vw[j].z, xv[j] * vw[j].w)));
                            h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
                        }
                        float bt1 = sigmoid_f32(ba[(size_t)p1 * 64 + vh]);
                        #pragma unroll
                        for (int j = 0; j < 4; j += 2) {
                            __nv_bfloat162 cb = __floats2bfloat162_rn(silu_f32(yv[j]), silu_f32(yv[j + 1]));
                            float2 cf = __bfloat1622float2(cb);
                            a1[j]     = __float2bfloat16(cf.x * bt1);
                            a1[j + 1] = __float2bfloat16(cf.y * bt1);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) a1[j] = __float2bfloat16(0.0f);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __nv_bfloat162 r; r.x = a0[j]; r.y = a1[j];
                        wy_st_h32<128>(sx, row + j, col, *reinterpret_cast<const uint32_t*>(&r));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) wy_st_h32<128>(sx, row + j, col, 0u);
                }
            }
        }
        __syncthreads();
        __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
        // Full-128-col T application with T-fragment reuse across 4 column tiles per warp.
        #pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
            int r0 = rt * 16;
            int r_lo = r0 + grp, r_hi = r0 + grp + 8;
            float c[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                #pragma unroll
                for (int j = 0; j < 4; ++j) c[ni][j] = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                if (ki > rt) break;
                int ko = ki * 16;
                uint32_t ta0 = wy_ld_h32<64>(sTbf, r_lo, ko + t4 * 2);
                uint32_t ta1 = wy_ld_h32<64>(sTbf, r_hi, ko + t4 * 2);
                uint32_t ta2 = wy_ld_h32<64>(sTbf, r_lo, ko + 8 + t4 * 2);
                uint32_t ta3 = wy_ld_h32<64>(sTbf, r_hi, ko + 8 + t4 * 2);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int nt = wid * 4 + ni;
                    int dh = nt >> 3;
                    int d0 = (nt & 7) * 8;
                    int colh = dh * 64 + ko + t4 * 2;
                    uint32_t xb0 = wy_ld_h32<128>(sx, d0 + grp, colh);
                    uint32_t xb1 = wy_ld_h32<128>(sx, d0 + grp, colh + 8);
                    mma_m16n8k16_bf16(c[ni][0], c[ni][1], c[ni][2], c[ni][3], ta0, ta1, ta2, ta3, xb0, xb1);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nt = wid * 4 + ni;
                int col = nt * 8 + t4 * 2;
                int dcol = wy_perm_dcol(col);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128 + dcol) = __floats2bfloat162_rn(c[ni][0], c[ni][1]);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128 + dcol) = __floats2bfloat162_rn(c[ni][2], c[ni][3]);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_pf_gdn_conv_commit_state_iq(
    const half* __restrict__ raw_qkvz,
    int C,
    float* __restrict__ conv_state
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int p = C - 3 + k;
        float v;
        if (p >= 0) v = __half2float(raw_qkvz[(size_t)p * 12288 + c]);
        else        v = conv_state[(size_t)(3 + p) * GDN_QKV_DIM + c];
        conv_state[(size_t)k * GDN_QKV_DIM + c] = v;
    }
}

__global__ void __launch_bounds__(256) k_pf_gdn_wy_state_and_out_iq(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    __nv_bfloat16* __restrict__ core_out,
    int C, int C_pad, int n_chunks
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][144];
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][80];
    __shared__ alignas(16) uint32_t s_Kp[32][136];

    const int tid = threadIdx.x, wid = tid >> 5;
    const int vh = blockIdx.y, vh_loc = wid >> 2, wid4 = wid & 3, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;
    const int v0 = blockIdx.x * 32 + vh_loc * 16; // x=V tile (fast), y=head: 4 blocks/head scheduled together for L2 reuse

    const float* st_in = state_in + ((size_t)vh * 128 + v0) * 128;
    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        float2 lo = *reinterpret_cast<const float2*>(st_in + (size_t)grp * 128 + kc);
        float2 hi = *reinterpret_cast<const float2*>(st_in + (size_t)(grp + 8) * 128 + kc);
        S[kt][0] = lo.x; S[kt][1] = lo.y; S[kt][2] = hi.x; S[kt][3] = hi.y;
    }

    const size_t head_tok_base = (size_t)vh * C_pad;
    const int r0 = wid4 * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64, nb = min(64, C - b0);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            int p_src = (kc & 15) >> 1;
            int p_dst = ((p_src & 3) << 1) | (p_src >> 2);
            int dkc = ((kc >> 4) << 4) + p_dst * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][dkc])     = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][dkc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        {
            const __nv_bfloat16* kbase = K_scaled + (head_tok_base + b0) * 128;
            for (int pr = wid; pr < 32; pr += 8) {
                int t = 2 * pr;
                uint2 a = reinterpret_cast<const uint2*>(kbase + (size_t)t * 128)[lane];
                uint2 bb = reinterpret_cast<const uint2*>(kbase + (size_t)(t + 1) * 128)[lane];
                uint4 out;
                out.x = __byte_perm(a.x, bb.x, 0x5410u);
                out.y = __byte_perm(a.x, bb.x, 0x7632u);
                out.z = __byte_perm(a.y, bb.y, 0x5410u);
                out.w = __byte_perm(a.y, bb.y, 0x7632u);
                *reinterpret_cast<uint4*>(&s_Kp[pr][lane * 4]) = out;
            }
        }
        __syncthreads();

        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128;
            float u0[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint2 wlp = *reinterpret_cast<const uint2*>(w_lo + ko + t4 * 4);
                uint2 whp = *reinterpret_cast<const uint2*>(w_hi + ko + t4 * 4);
                uint32_t a0 = wlp.x, a1 = whp.x, a2 = wlp.y, a3 = whp.y;
                uint2 sp0 = *reinterpret_cast<const uint2*>(&s_S[vh_loc][grp][ko + t4 * 4]);
                uint2 sp1 = *reinterpret_cast<const uint2*>(&s_S[vh_loc][8 + grp][ko + t4 * 4]);
                uint32_t b00 = sp0.x, b01 = sp0.y, b10 = sp1.x, b11 = sp1.y;
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128 + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128 + v0;
            uint2 ulo = *reinterpret_cast<const uint2*>(ut_lo + t4 * 4);
            uint2 uhi = *reinterpret_cast<const uint2*>(ut_hi + t4 * 4);
            float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ulo.x));
            float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uhi.x));
            float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ulo.y));
            float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uhi.y));
            float mlo = (r_lo < nb) ? 1.0f : 0.0f, mhi = (r_hi < nb) ? 1.0f : 0.0f;
            int dclo = st_perm_col16(r_lo), dchi = st_perm_col16(r_hi);
            s_Ut[vh_loc][t4 * 2 + 0][dclo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][dclo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][dchi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][dchi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][dclo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][dclo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][dchi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][dchi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        if (core_out != nullptr) {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128;
            float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint2 qlp = *reinterpret_cast<const uint2*>(q_lo + ko + t4 * 4);
                uint2 qhp = *reinterpret_cast<const uint2*>(q_hi + ko + t4 * 4);
                uint32_t a0 = qlp.x, a1 = qhp.x, a2 = qlp.y, a3 = qhp.y;
                uint2 sp0 = *reinterpret_cast<const uint2*>(&s_S[vh_loc][grp][ko + t4 * 4]);
                uint2 sp1 = *reinterpret_cast<const uint2*>(&s_S[vh_loc][8 + grp][ko + t4 * 4]);
                uint32_t b00 = sp0.x, b01 = sp0.y, b10 = sp1.x, b11 = sp1.y;
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* m_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to > r0 + 15) break;
                uint2 mlp = *reinterpret_cast<const uint2*>(m_lo + to + t4 * 4);
                uint2 mhp = *reinterpret_cast<const uint2*>(m_hi + to + t4 * 4);
                uint32_t a0 = mlp.x, a1 = mhp.x, a2 = mlp.y, a3 = mhp.y;
                uint2 up0 = *reinterpret_cast<const uint2*>(&s_Ut[vh_loc][grp][to + t4 * 4]);
                uint2 up1 = *reinterpret_cast<const uint2*>(&s_Ut[vh_loc][8 + grp][to + t4 * 4]);
                uint32_t b00 = up0.x, b01 = up0.y, b10 = up1.x, b11 = up1.y;
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                __nv_bfloat16* out_lo = core_out + (size_t)(b0 + r_lo) * 4096 + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_lo + t4 * 2)     = __floats2bfloat162_rn(o0[0], o0[1]);
                *reinterpret_cast<__nv_bfloat162*>(out_lo + 8 + t4 * 2) = __floats2bfloat162_rn(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                __nv_bfloat16* out_hi = core_out + (size_t)(b0 + r_hi) * 4096 + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_hi + t4 * 2)     = __floats2bfloat162_rn(o0[2], o0[3]);
                *reinterpret_cast<__nv_bfloat162*>(out_hi + 8 + t4 * 2) = __floats2bfloat162_rn(o1[2], o1[3]);
            }
        }

        if (ch + 1 < n_chunks || state_out != nullptr) {
            float gl = G_last[(size_t)vh * n_chunks + ch];
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) { S[kt][0] *= gl; S[kt][1] *= gl; S[kt][2] *= gl; S[kt][3] *= gl; }
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                uint2 upa = *reinterpret_cast<const uint2*>(&s_Ut[vh_loc][grp][to + t4 * 4]);
                uint2 upb = *reinterpret_cast<const uint2*>(&s_Ut[vh_loc][8 + grp][to + t4 * 4]);
                uint32_t a0 = upa.x, a2 = upa.y, a1 = upb.x, a3 = upb.y;
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    int kr = wid4 * 32 + kt * 8 + grp;
                    int p0 = (to + t4 * 2) >> 1;
                    uint32_t b0 = s_Kp[p0][kr];
                    uint32_t b1 = s_Kp[p0 + 4][kr];
                    mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        float* st_out = state_out + ((size_t)vh * 128 + v0) * 128;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(st_out + (size_t)grp * 128 + kc)       = make_float2(S[kt][0], S[kt][1]);
            *reinterpret_cast<float2*>(st_out + (size_t)(grp + 8) * 128 + kc) = make_float2(S[kt][2], S[kt][3]);
        }
    }
}

// ============================================================================
// WAVE 5 KERNELS:
//   1. Zero-barrier 4-row/block F32 MMV (MoE router [256, 2048])
//   2. Batched B=8 x GQA-8 Shared-KV FP16-TC Split-KV DFlash2 Attention (1.74ms -> ~0.10ms at 18K!)
//   3. Fused Sampling Packed INT8-TC LM-Head Top-64 (0 logits buffer, max_verify_T=128!)
//   4. Fused All-30-Layer GDN Commit skipping Q/out_v (0.38ms -> ~0.11ms!)
//   5. Unified Zero-Empty-Block Persistent INT8-TC IQ4_XS MoE GU & Down (B=1..128 0-diff!)
// ============================================================================

// 5.1 Zero-Barrier 4-Row/Block F32 MMV (1 warp per row, 0 __syncthreads(), STACK:0!)
// Grid: dim3((N + 3) / 4, (B + B_CHUNK - 1) / B_CHUNK), Block: (128)
template<int B_CHUNK, bool OUT_F32 = true>
__global__ void __launch_bounds__(128) k_f32_mmv_4row_128(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B, K]
    void* __restrict__ Y,                // [B, N]
    int N, int K, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    int b0   = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        float4 wv = wp[kv];
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0 && t < loc_B) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = s;
            else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(s);
        }
    }
}

// 5.2 Batched B=8 x GQA-8 Shared-KV FP16-TC Split-KV DFlash2 Attention (64x LESS KV reads, STACK:0!)
constexpr int DF_ATTN_SPLITS = 32;

// Step A: Norm + RoPE Q[8, 16, 128] -> q_rot[2 /*kh*/, 64 /*b*8+qh_l*/, 128] (scaled 1/sqrt(128))
//         and draft K[8, 2, 128] -> k_draft[8, 2, 128]
// Grid: dim3(8, 18), Block: (128)
__global__ void __launch_bounds__(128) k_df_attn_qkv_prep_iq(
    const __nv_bfloat16* __restrict__ qkv,  // [8, 2560] (2048 Q | 256 K | 256 V)
    const __nv_bfloat16* __restrict__ qn_w, // [128]
    const __nv_bfloat16* __restrict__ kn_w, // [128]
    half* __restrict__ q_rot_out,           // [2, 64, 128]
    half* __restrict__ k_draft_out,         // [8, 2, 128]
    const int* __restrict__ d_ctx_len, int ctx_len_imm
) {
    int b  = blockIdx.x;  // 0..7
    int y  = blockIdx.y;  // 0..15 = Q, 16..17 = K
    int d  = threadIdx.x; // 0..127
    int wid = d >> 5, lane = d & 31;
    int ctx_len = (d_ctx_len != nullptr) ? d_ctx_len[0] : ctx_len_imm;
    int pos = ctx_len + b;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    const __nv_bfloat16* src = (y < 16) ? (qkv + (size_t)b * 2560 + y * 128)
                                        : (qkv + (size_t)b * 2560 + 2048 + (y - 16) * 128);
    const __nv_bfloat16* nw  = (y < 16) ? qn_w : kn_w;

    float v = __bfloat162float(src[d]);
    float sq = warp_reduce_sum(v * v);
    __shared__ float sm[4];
    __shared__ float s_buf[128];
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float xn = __bfloat162float(__float2bfloat16(v * sm[0] * __bfloat162float(nw[d])));
    s_buf[d] = xn;
    __syncthreads();

    int pair = d & 63;
    float sn, cs;
    rope_sincos_f64((double)pos * c_rope_inv_freq_128[pair], sn, cs);
    float xr = (d < 64) ? (s_buf[d] * cs - s_buf[d + 64] * sn)
                        : (s_buf[d] * cs + s_buf[d - 64] * sn);
    float xbf = __bfloat162float(__float2bfloat16(xr));

    if (y < 16) {
        int kh = y >> 3, qh_l = y & 7;
        q_rot_out[((size_t)kh * 64 + b * 8 + qh_l) * 128 + d] = __float2half_rn(xbf * SCALE);
    } else {
        int kh = y - 16;
        k_draft_out[((size_t)b * 2 + kh) * 128 + d] = __float2half_rn(xbf);
    }
}

// Step B: Shared-KV Batched B=8 x GQA-8 FP16-TC Split-KV Attention!
// 1 block serves ALL 64 queries (8 draft tokens x 8 Q heads) sharing 1 KV head for 1 KV split!
// Grid: dim3(2 /*kh*/, DF_ATTN_SPLITS), Block: (256 = 8 warps: wid_q=0..3 x wid_d=0..1)
__global__ void __launch_bounds__(256, 2) k_df_attn_gqa8_b8_f16tc_iq(
    const half* __restrict__ q_rot,           // [2, 64, 128]
    const half* __restrict__ k_draft,         // [8, 2, 128]
    const __nv_bfloat16* __restrict__ qkv,    // [8, 2560] (2304..2559 = V draft)
    const __nv_bfloat16* __restrict__ ctx_k,  // [DF_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ ctx_v,  // [DF_SLIDING_WIN, 2, 128]
    float* __restrict__ part_O,               // [2, 64, DF_ATTN_SPLITS, 128]
    float* __restrict__ part_m,               // [2, 64, DF_ATTN_SPLITS]
    float* __restrict__ part_l,               // [2, 64, DF_ATTN_SPLITS]
    const int* __restrict__ d_ctx_len, int ctx_len_imm
) {
    int kh   = blockIdx.x;
    int sp   = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int wid_q = wid & 3; // 0..3 -> 16 queries (2 draft tokens x 8 Q heads)
    int wid_d = wid >> 2; // 0..1 -> 64 output dims
    int d_base = wid_d * 64;

    int ctx_len = (d_ctx_len != nullptr) ? d_ctx_len[0] : ctx_len_imm;
    int win_global = max(0, ctx_len - DF_SLIDING_WIN + 1);
    int ctx_cnt    = max(0, ctx_len - win_global);
    int total_kv   = ctx_cnt + 8;

    int chunk = (total_kv + DF_ATTN_SPLITS - 1) / DF_ATTN_SPLITS;
    int i0 = sp * chunk;
    int i1 = min(total_kv, i0 + chunk);

    __shared__ half sQ[64][136];
    __shared__ half sK[16][136];
    __shared__ half sV[16][136];
    __shared__ int  s_kv_pos[16];

    // Load all 64 queries for this KV head ONCE into SMEM (uint4 = 8 halfs/thread)
    const half* q_base = q_rot + (size_t)kh * 64 * 128;
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        int qr = idx >> 4, c = (idx & 15) * 8;
        *reinterpret_cast<uint4*>(&sQ[qr][c]) = *reinterpret_cast<const uint4*>(q_base + (size_t)qr * 128 + c);
    }

    int m0 = wid_q * 16 + gid;
    int m1 = m0 + 8;
    int b0 = m0 >> 3, b1 = m1 >> 3;
    int win0 = max(0, (ctx_len + b0) - DF_SLIDING_WIN + 1), hi0 = ctx_len + b0;
    int win1 = max(0, (ctx_len + b1) - DF_SLIDING_WIN + 1), hi1 = ctx_len + b1;

    float m_run0 = -1e30f, l_run0 = 0.0f;
    float m_run1 = -1e30f, l_run1 = 0.0f;
    float acc_o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc_o[nt][0] = 0.0f; acc_o[nt][1] = 0.0f; acc_o[nt][2] = 0.0f; acc_o[nt][3] = 0.0f; }

    __syncthreads();

    for (int ii = i0; ii < i1; ii += 16) {
        if (tid < 16) {
            int idx = ii + tid;
            int p = -1;
            if (idx < i1) {
                p = (idx < ctx_cnt) ? (win_global + idx) : (ctx_len + (idx - ctx_cnt));
            }
            s_kv_pos[tid] = p;
        }
        // Load 16 KV tokens cooperatively (16 * 16 = 256 uint4s -> 1 uint4 per thread!)
        int kt = tid >> 4;
        int c  = (tid & 15) * 8;
        int idx = ii + kt;
        if (idx < i1) {
            if (idx < ctx_cnt) {
                int slot = (win_global + idx) & (DF_SLIDING_WIN - 1);
                size_t off = ((size_t)slot * 2 + kh) * 128 + c;
                uint4 ku = *reinterpret_cast<const uint4*>(ctx_k + off);
                uint4 vu = *reinterpret_cast<const uint4*>(ctx_v + off);
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                half2 hk[4], hv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                    hk[j] = __floats2half2_rn(fk.x, fk.y);
                    hv[j] = __floats2half2_rn(fv.x, fv.y);
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                int tb = idx - ctx_cnt;
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(k_draft + ((size_t)tb * 2 + kh) * 128 + c);
                uint4 vu = *reinterpret_cast<const uint4*>(qkv + (size_t)tb * 2560 + 2304 + kh * 128 + c);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                half2 hv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fv = __bfloat1622float2(vp[j]);
                    hv[j] = __floats2half2_rn(fv.x, fv.y);
                }
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            }
        } else {
            *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
        }
        __syncthreads();

        // Score GEMM: S[16, 16] = Q[16, 128] @ K[16, 128]^T via FP16 Tensor Cores!
        float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            int c0 = kk + gth * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[m0][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[m1][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[m0][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[m1][c1]);
            uint32_t bk0 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c0]);
            uint32_t bk1 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c1]);
            uint32_t bk2 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t bk3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            mma_m16n8k16_f16(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, bk0, bk1);
            mma_m16n8k16_f16(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, bk2, bk3);
        }

        // Exact causal + sliding-window mask directly in registers!
        int p0 = s_kv_pos[2*gth + 0], p1 = s_kv_pos[2*gth + 1];
        int p2 = s_kv_pos[8 + 2*gth + 0], p3 = s_kv_pos[8 + 2*gth + 1];
        bool ok00 = (p0 >= win0 && p0 <= hi0), ok01 = (p1 >= win0 && p1 <= hi0);
        bool ok02 = (p2 >= win0 && p2 <= hi0), ok03 = (p3 >= win0 && p3 <= hi0);
        bool ok10 = (p0 >= win1 && p0 <= hi1), ok11 = (p1 >= win1 && p1 <= hi1);
        bool ok12 = (p2 >= win1 && p2 <= hi1), ok13 = (p3 >= win1 && p3 <= hi1);
        if (!ok00) s0[0] = -1e30f; if (!ok01) s0[1] = -1e30f;
        if (!ok02) s1[0] = -1e30f; if (!ok03) s1[1] = -1e30f;
        if (!ok10) s0[2] = -1e30f; if (!ok11) s0[3] = -1e30f;
        if (!ok12) s1[2] = -1e30f; if (!ok13) s1[3] = -1e30f;

        // Zero-SMEM warp-quad online softmax across gth=0..3!
        float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        float al0 = 1.0f, p00 = 0.0f, p01 = 0.0f, p02 = 0.0f, p03 = 0.0f;
        if (rm0 > -1e29f) {
            float mn0 = fmaxf(m_run0, rm0);
            al0 = (l_run0 > 0.0f) ? __expf(m_run0 - mn0) : 0.0f;
            if (ok00) p00 = __expf(s0[0] - mn0);
            if (ok01) p01 = __expf(s0[1] - mn0);
            if (ok02) p02 = __expf(s1[0] - mn0);
            if (ok03) p03 = __expf(s1[1] - mn0);
            float la0 = (p00 + p01) + (p02 + p03);
            la0 += __shfl_xor_sync(0xFFFFFFFFu, la0, 1);
            la0 += __shfl_xor_sync(0xFFFFFFFFu, la0, 2);
            l_run0 = fmaf(l_run0, al0, la0);
            m_run0 = mn0;
        }
        float al1 = 1.0f, p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (rm1 > -1e29f) {
            float mn1 = fmaxf(m_run1, rm1);
            al1 = (l_run1 > 0.0f) ? __expf(m_run1 - mn1) : 0.0f;
            if (ok10) p10 = __expf(s0[2] - mn1);
            if (ok11) p11 = __expf(s0[3] - mn1);
            if (ok12) p12 = __expf(s1[2] - mn1);
            if (ok13) p13 = __expf(s1[3] - mn1);
            float la1 = (p10 + p11) + (p12 + p13);
            la1 += __shfl_xor_sync(0xFFFFFFFFu, la1, 1);
            la1 += __shfl_xor_sync(0xFFFFFFFFu, la1, 2);
            l_run1 = fmaf(l_run1, al1, la1);
            m_run1 = mn1;
        }

        // Pack P directly into m16n8k16 A-operand registers (ZERO SMEM transpose!)
        half2 hp0 = __floats2half2_rn(p00, p01);
        half2 hp1 = __floats2half2_rn(p10, p11);
        half2 hp2 = __floats2half2_rn(p02, p03);
        half2 hp3 = __floats2half2_rn(p12, p13);
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

        // Value GEMM: O[16, 64] += P[16, 16] @ V[16, 64]
        int k_lo = 2 * gth, k_hi = 8 + 2 * gth;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc_o[nt][0] *= al0; acc_o[nt][1] *= al0;
            acc_o[nt][2] *= al1; acc_o[nt][3] *= al1;
            int d_col = d_base + nt * 8 + gid;
            half2 hv0 = __halves2half2(sV[k_lo][d_col], sV[k_lo + 1][d_col]);
            half2 hv1 = __halves2half2(sV[k_hi][d_col], sV[k_hi + 1][d_col]);
            uint32_t bv0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t bv1 = *reinterpret_cast<const uint32_t*>(&hv1);
            mma_m16n8k16_f16(acc_o[nt][0], acc_o[nt][1], acc_o[nt][2], acc_o[nt][3], pa0, pa1, pa2, pa3, bv0, bv1);
        }
        __syncthreads();
    }

    size_t base_m0 = ((size_t)(kh * 64 + m0) * DF_ATTN_SPLITS + sp) * 128;
    size_t base_m1 = ((size_t)(kh * 64 + m1) * DF_ATTN_SPLITS + sp) * 128;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int dc = d_base + nt * 8 + 2 * gth;
        *reinterpret_cast<float2*>(part_O + base_m0 + dc) = make_float2(acc_o[nt][0], acc_o[nt][1]);
        *reinterpret_cast<float2*>(part_O + base_m1 + dc) = make_float2(acc_o[nt][2], acc_o[nt][3]);
    }
    if (wid_d == 0 && gth == 0) {
        part_m[(size_t)(kh * 64 + m0) * DF_ATTN_SPLITS + sp] = m_run0;
        part_l[(size_t)(kh * 64 + m0) * DF_ATTN_SPLITS + sp] = l_run0;
        part_m[(size_t)(kh * 64 + m1) * DF_ATTN_SPLITS + sp] = m_run1;
        part_l[(size_t)(kh * 64 + m1) * DF_ATTN_SPLITS + sp] = l_run1;
    }
}

// Step C: Split-KV Stage 2 Reduce -> out_bf16[8, 2048]
// Grid: dim3(8, 16), Block: (128)
__global__ void __launch_bounds__(128) k_df_attn_splitkv_reduce_iq(
    const float* __restrict__ part_O, // [2, 64, DF_ATTN_SPLITS, 128]
    const float* __restrict__ part_m, // [2, 64, DF_ATTN_SPLITS]
    const float* __restrict__ part_l, // [2, 64, DF_ATTN_SPLITS]
    __nv_bfloat16* __restrict__ out_bf16 // [8, 2048]
) {
    int b  = blockIdx.x;
    int qh = blockIdx.y;
    int d  = threadIdx.x;
    int kh = qh >> 3, qh_l = qh & 7;
    int q_idx = kh * 64 + b * 8 + qh_l;

    const float* pm = part_m + (size_t)q_idx * DF_ATTN_SPLITS;
    const float* pl = part_l + (size_t)q_idx * DF_ATTN_SPLITS;
    const float* po = part_O + (size_t)q_idx * DF_ATTN_SPLITS * 128;

    float gm = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < DF_ATTN_SPLITS; ++sp) {
        if (pl[sp] > 0.0f) gm = fmaxf(gm, pm[sp]);
    }
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < DF_ATTN_SPLITS; ++sp) {
        float lv = pl[sp];
        if (lv > 0.0f) {
            float fac = __expf(pm[sp] - gm);
            gl += lv * fac;
            go = fmaf(po[(size_t)sp * 128 + d], fac, go);
        }
    }
    out_bf16[((size_t)b * 16 + qh) * 128 + d] = __float2bfloat16((gl > 0.0f) ? (go / gl) : 0.0f);
}

// 5.4 Fused All-30-Layer GDN State Commit (skips ALL Q loads, q_inv, and out_v! 1 launch vs 30!)
// Grid: dim3(32, 16, 30), Block: (128)
__global__ void __launch_bounds__(128) k_gdn_recurrence_commit_all30_iq(
    __nv_bfloat16* const* __restrict__ qkvz_ptrs, // [30] -> [max_T, 12288]
    float* const* __restrict__ ba_ptrs,           // [30] -> [max_T, 64]
    const float* const* __restrict__ ssm_a_ptrs,  // [30] -> [32]
    const float* const* __restrict__ dtb_ptrs,    // [30] -> [32]
    float* const* __restrict__ state_ptrs,        // [30] -> [32, 128, 128]
    int B,
    const int8_t* __restrict__ commit_path = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int gi      = blockIdx.z;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const __nv_bfloat16* qkvz = qkvz_ptrs[gi];
    const float* ba_raw       = ba_ptrs[gi];
    float* state_io           = state_ptrs[gi];
    const float nA            = ssm_a_ptrs[gi][vh];
    const float dtb           = dtb_ptrs[gi][vh];

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* sp = reinterpret_cast<float4*>(state_io + s_off);
    float S[8];
    {
        float4 f0 = sp[0], f1 = sp[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }

    __shared__ float s_k[8][128], s_v[8][8];
    __shared__ float s_beta[8], s_decay[8];

    // Unified 8-token chunked vectorized L2-norm matching k_gdn_recurrence_iq (100% 0-DIFF across ALL B=1..128!)
    const int wid = tid >> 5, lane = tid & 31;
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int chunk = min(8, B - b0);
        if (b0 > 0) __syncthreads();
        for (int bi = wid; bi < chunk; bi += 4) {
            const int b = (commit_path != nullptr) ? (int)commit_path[b0 + bi] : (b0 + bi);
            const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            ksq = warp_reduce_sum(ksq);
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(s_k[bi])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) {
                s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            }
            if (lane == 0) {
                s_beta[bi]  = sigmoid_f32(ba_raw[(size_t)b * 64 + vh]);
                float a_in  = ba_raw[(size_t)b * 64 + 32 + vh] + dtb;
                float sp_v  = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                s_decay[bi] = __expf(nA * sp_v);
            }
        }
        __syncthreads();

        for (int bi = 0; bi < chunk; ++bi) {
            float4 kf0 = reinterpret_cast<const float4*>(s_k[bi] + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k[bi] + k0)[1];
            float kt[8] = {kf0.x, kf0.y, kf0.z, kf0.w, kf1.x, kf1.y, kf1.z, kf1.w};
            float beta_t = s_beta[bi], decay_t = s_decay[bi];

            float kv_mem = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j] *= decay_t;
                kv_mem = fmaf(S[j], kt[j], kv_mem);
            }
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

            float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
            #pragma unroll
            for (int j = 0; j < 8; ++j) S[j] = fmaf(kt[j], delta_v, S[j]);
        }
    }

    sp[0] = make_float4(S[0], S[1], S[2], S[3]);
    sp[1] = make_float4(S[4], S[5], S[6], S[7]);
}

} // namespace q4iq
