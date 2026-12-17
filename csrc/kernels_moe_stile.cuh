#pragma once
// Hot decode + prefill MoE stile kernels. Kept in a separate header/TU
// (kernels_moe.cu) so MoE tuning does not rebuild engine_iq.cu.
namespace q4iq {

// 5.5 Wave 6 Coalesced Super-Tile (IQ4_XS + Q4_K!) Persistent INT8-TC MoE Gate+Up & Down!
// 100% coalesced 256B warp LDG.E.64 reads, <=2.08 KB SMEM (max occupancy!), STACK:0, 0 extra bytes VRAM/RAM!
// Works identically for B=1..128 -> 100% BIT-EXACT Gate A 0-DIFF across nospec/dflash2/hybrid!
__device__ __forceinline__ int iq_expand_sign4(uint32_t sg, int sh) {
    uint32_t n = (sg >> sh) & 0xFu;
    // Bit-exact SWAR expansion of 4 nibble sign bits to 0x00/0xFF bytes:
    // nibble bit i -> byte i. Avoids __vcmpne4 + shifts.
    uint32_t x = (n * 0x00204081u) & 0x01010101u;
    return (int)(x * 0xFFu);
}
// Bit-exact byte-wise __vsub4(v ^ sa, sa) for sign masks sa in {0x00,0xFF}/byte.
// Every IQ grid table byte is nonzero, so (v^sa) is never 0xFF for sa=0xFF and
// the per-byte +1 (added as 0x01 per negative byte) cannot carry across bytes.
__device__ __forceinline__ uint32_t iq_sign4_apply(uint32_t v, uint32_t sa) {
    return (v ^ sa) + (sa & 0x01010101u);
}
// Fused nibble-sign expansion + apply: avoids materializing the 0xFF mask and
// reuses x (0x01 per negative byte) for the +1.
__device__ __forceinline__ uint32_t iq_sign4_apply_fused(uint32_t v, uint32_t sg, int sh) {
    uint32_t n = (sg >> sh) & 0xFu;
    uint32_t x = (n * 0x00204081u) & 0x01010101u;
    return (v ^ (x * 0xFFu)) + x;
}

// IQ1_S / IQ1_M stile helpers: expand one iq1s_grid entry into 4 signed int8 bytes
// matching unpack32_s8_iq bit-for-bit (8 * nibble - delta).
__device__ __forceinline__ uint32_t stile_iq1_word_from_grid(uint32_t grid, int wh, uint32_t d8) {
    uint32_t nib = wh ? ((grid >> 4) & 0x0F0F0F0Fu) : (grid & 0x0F0F0F0Fu);
    return (uint32_t)__vsub4((int)(nib << 3), (int)d8);
}

__device__ __forceinline__ void stile_iq1s_regs(
    const s8tc_stile_iq1_s* st, int sub8, int gid, int gth,
    float d0, float d1, const uint32_t* __restrict__ grid_tbl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& dw0, float& dw1
) {
    uint32_t qh0 = st->qh[sub8][gid], qh1 = st->qh[sub8][gid + 8];
    uint32_t qs0 = st->qs[sub8][gid], qs1 = st->qs[sub8][gid + 8];
    int l0 = gth >> 1, wh = gth & 1, l1 = l0 + 2;
    uint32_t d80 = (qh0 & 0x8000u) ? 0x09090909u : 0x07070707u;
    uint32_t d81 = (qh1 & 0x8000u) ? 0x09090909u : 0x07070707u;
    uint32_t g00 = grid_tbl[((qs0 >> (8 * l0)) & 0xFFu) | (((qh0 >> (3 * l0)) & 7u) << 8)];
    uint32_t g02 = grid_tbl[((qs0 >> (8 * l1)) & 0xFFu) | (((qh0 >> (3 * l1)) & 7u) << 8)];
    uint32_t g10 = grid_tbl[((qs1 >> (8 * l0)) & 0xFFu) | (((qh1 >> (3 * l0)) & 7u) << 8)];
    uint32_t g12 = grid_tbl[((qs1 >> (8 * l1)) & 0xFFu) | (((qh1 >> (3 * l1)) & 7u) << 8)];
    a0 = stile_iq1_word_from_grid(g00, wh, d80);
    a1 = stile_iq1_word_from_grid(g10, wh, d81);
    a2 = stile_iq1_word_from_grid(g02, wh, d80);
    a3 = stile_iq1_word_from_grid(g12, wh, d81);
    dw0 = d0 * (float)(2 * (int)((qh0 >> 12) & 7u) + 1);
    dw1 = d1 * (float)(2 * (int)((qh1 >> 12) & 7u) + 1);
}

__device__ __forceinline__ float stile_iq1m_db(const s8tc_stile_iq1_m* st, int r) {
    uint32_t s0 = st->sc[0][r], s1 = st->sc[1][r], s2 = st->sc[2][r], s3 = st->sc[3][r];
    uint32_t du = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
    iq1m_scale_t scale;
    scale.u16 = (uint16_t)du;
    return __half2float(scale.f16) * 0.125f;
}

__device__ __forceinline__ void stile_iq1m_regs(
    const s8tc_stile_iq1_m* st, int sub8, int gid, int gth,
    float db0, float db1, const uint32_t* __restrict__ grid_tbl,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& s00, float& s01, float& s10, float& s11
) {
    uint32_t qh0 = st->qh[sub8][gid], qh1 = st->qh[sub8][gid + 8];
    uint32_t qs0 = st->qs[sub8][gid], qs1 = st->qs[sub8][gid + 8];
    int l0 = gth >> 1, wh = gth & 1, l1 = l0 + 2;
    auto dec = [&](uint32_t qh, uint32_t qs, int l) -> uint32_t {
        uint32_t nib = (qh >> (4 * l)) & 0xFu;
        uint32_t grid = grid_tbl[((qs >> (8 * l)) & 0xFFu) | ((nib & 7u) << 8)];
        uint32_t d8 = (nib & 8u) ? 0x09090909u : 0x07070707u;
        return stile_iq1_word_from_grid(grid, wh, d8);
    };
    a0 = dec(qh0, qs0, l0); a1 = dec(qh1, qs1, l0);
    a2 = dec(qh0, qs0, l1); a3 = dec(qh1, qs1, l1);
    uint32_t sh = 6u * (uint32_t)(sub8 & 1);
    uint32_t t0 = (uint32_t)st->sc[sub8 >> 1][gid] >> sh;
    uint32_t t1 = (uint32_t)st->sc[sub8 >> 1][gid + 8] >> sh;
    s00 = db0 * (float)(2 * (int)(t0 & 7u) + 1);
    s01 = db0 * (float)(2 * (int)((t0 >> 3) & 7u) + 1);
    s10 = db1 * (float)(2 * (int)(t1 & 7u) + 1);
    s11 = db1 * (float)(2 * (int)((t1 >> 3) & 7u) + 1);
}

template<int GTYPE>
__device__ __forceinline__ void stile_kbx_mma_1x8(
    const uint8_t* __restrict__ base, int st_idx, int kbx, int m, int lane, int gid, int gth, int t0, int t1,
    const block_q8_1* __restrict__ xg, const block_q8_1* __restrict__ x0, const block_q8_1* __restrict__ x1,
    const uint32_t* __restrict__ tbl32,
    float acc[4]
) {
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const s8tc_stile_iq4_xs* st = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        uint32_t sh0 = (uint32_t)st->sh[gid], sh1 = (uint32_t)st->sh[gid + 8];
        uint32_t sl0 = st->sl[gid], sl1 = st->sl[gid + 8];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            int ls0 = ((sl0 >> (sub8 * 4)) & 0x0F) | (((sh0 >> (2 * sub8)) & 0x03) << 4);
            int ls1 = ((sl1 >> (sub8 * 4)) & 0x0F) | (((sh1 >> (2 * sub8)) & 0x03) << 4);
            float dw0 = d0 * (float)(ls0 - 32);
            float dw1 = d1 * (float)(ls1 - 32);
            uint2 qv = st->q[sub8][lane];
            int2 v0 = get_int_from_table_16((int)qv.x);
            int2 v1 = get_int_from_table_16((int)qv.y);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, (uint32_t)v0.x, (uint32_t)v1.x, (uint32_t)v0.y, (uint32_t)v1.y, xb0, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
            acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
            acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
            acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const s8tc_stile_q4_K* st = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st_idx;
        float2 dm0 = __half22float2(st->dm[gid]), dm1 = __half22float2(st->dm[gid + 8]);
        uint32_t w00 = st->sc0[gid],     w01 = st->sc1[gid],     w02 = st->sc2[gid];
        uint32_t w10 = st->sc0[gid + 8], w11 = st->sc1[gid + 8], w12 = st->sc2[gid + 8];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            int sc0, mn0, sc1, mn1;
            get_scale_min_k4_u32(sub8, w00, w01, w02, sc0, mn0);
            get_scale_min_k4_u32(sub8, w10, w11, w12, sc1, mn1);
            float dw0 = dm0.x * (float)sc0, dmin0 = dm0.y * (float)mn0;
            float dw1 = dm1.x * (float)sc1, dmin1 = dm1.y * (float)mn1;
            uint2 qv = st->q[sub8][lane];
            uint32_t a0 = qv.x & 0x0F0F0F0Fu, a2 = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t a1 = qv.y & 0x0F0F0F0Fu, a3 = (qv.y >> 4) & 0x0F0F0F0Fu;
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
            float2 ds0 = (t0 < m) ? __half22float2(x0[blk_k].ds) : make_float2(0.0f, 0.0f);
            float2 ds1 = (t1 < m) ? __half22float2(x1[blk_k].ds) : make_float2(0.0f, 0.0f);
            acc[0] = fmaf((float)id0, dw0 * ds0.x, fmaf(-dmin0, ds0.y, acc[0]));
            acc[1] = fmaf((float)id1, dw0 * ds1.x, fmaf(-dmin0, ds1.y, acc[1]));
            acc[2] = fmaf((float)id2, dw1 * ds0.x, fmaf(-dmin1, ds0.y, acc[2]));
            acc[3] = fmaf((float)id3, dw1 * ds1.x, fmaf(-dmin1, ds1.y, acc[3]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const s8tc_stile_iq3_xxs* st = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int sh_lo = (gth >> 1) * 7;
        int sh_hi = sh_lo + 14;
        uint32_t smask = (gth & 1) ? 0x80402010u : 0x08040201u;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            uint32_t aux0 = st->aux[sub8][gid], aux1 = st->aux[sub8][gid + 8];
            float dw0 = d0 * (0.5f + (float)(aux0 >> 28)) * 0.5f;
            float dw1 = d1 * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            uint32_t qw = st->q[sub8][lane];
            uint32_t sl0 = unpack_ksigns((uint8_t)(aux0 >> sh_lo));
            uint32_t sh0 = unpack_ksigns((uint8_t)(aux0 >> sh_hi));
            uint32_t sl1 = unpack_ksigns((uint8_t)(aux1 >> sh_lo));
            uint32_t sh1 = unpack_ksigns((uint8_t)(aux1 >> sh_hi));
            int sa0 = __vcmpne4((int)(sl0 & smask), 0);
            int sa2 = __vcmpne4((int)(sh0 & smask), 0);
            int sa1 = __vcmpne4((int)(sl1 & smask), 0);
            int sa3 = __vcmpne4((int)(sh1 & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(tbl32[(qw      ) & 0xFFu]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(tbl32[(qw >>  8) & 0xFFu]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(tbl32[(qw >> 16) & 0xFFu]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(tbl32[(qw >> 24) & 0xFFu]), (uint32_t)sa3);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
            acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
            acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
            acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const s8tc_stile_iq3_s* st = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        uint32_t sc0 = st->sc[gid], sc1 = st->sc[gid + 8];
        int sh_lo = gth * 4, sh_hi = 16 + gth * 4;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            float dw0 = d0 * (float)(1 + 2 * (int)((sc0 >> (sub8 * 4)) & 0x0Fu));
            float dw1 = d1 * (float)(1 + 2 * (int)((sc1 >> (sub8 * 4)) & 0x0Fu));
            uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
            uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
            uint32_t qw  = st->q[sub8][lane];
            uint32_t qh0s = qh0 >> gth, qh1s = qh1 >> gth;
            uint32_t idx0 = __byte_perm(qw, 0u, 0x4440u) | ((qh0s << 8) & 0x100u);
            uint32_t idx2 = __byte_perm(qw, 0u, 0x4441u) | ((qh0s << 4) & 0x100u);
            uint32_t idx1 = __byte_perm(qw, 0u, 0x4442u) | ((qh1s << 8) & 0x100u);
            uint32_t idx3 = __byte_perm(qw, 0u, 0x4443u) | ((qh1s << 4) & 0x100u);
            uint32_t a0 = iq_sign4_apply_fused((uint32_t)tbl32[idx0], sg0, sh_lo);
            uint32_t a2 = iq_sign4_apply_fused((uint32_t)tbl32[idx2], sg0, sh_hi);
            uint32_t a1 = iq_sign4_apply_fused((uint32_t)tbl32[idx1], sg1, sh_lo);
            uint32_t a3 = iq_sign4_apply_fused((uint32_t)tbl32[idx3], sg1, sh_hi);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
            acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
            acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
            acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const s8tc_stile_iq2_s* st = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st_idx;
        const uint32_t* g_u32 = tbl32;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int qh_sh = l_lo * 2;
        int sg_lo = gth * 4, sg_hi = 16 + gth * 4;
        const uint32_t sel_lo = 0x4440u | (uint32_t)l_lo;
        const uint32_t sel_hi = 0x4440u | (uint32_t)(l_lo + 2);
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            uint32_t scb0 = (uint32_t)st->sc[sub8][gid], scb1 = (uint32_t)st->sc[sub8][gid + 8];
            float ls0_0 = fmaf(__int2float_rn((int)(scb0 & 0x0Fu)), 0.25f, 0.125f);
            float ls0_1 = fmaf(__int2float_rn((int)(scb0 >> 4)),   0.25f, 0.125f);
            float ls1_0 = fmaf(__int2float_rn((int)(scb1 & 0x0Fu)), 0.25f, 0.125f);
            float ls1_1 = fmaf(__int2float_rn((int)(scb1 >> 4)),   0.25f, 0.125f);
            uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
            uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
            uint32_t q0  = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            uint32_t qh0s = qh0 >> qh_sh, qh1s = qh1 >> qh_sh;
            uint32_t j0 = (__byte_perm(q0, 0u, sel_lo) * 2u + (uint32_t)wh) | ((qh0s << 9) & 0x600u);
            uint32_t j2 = (__byte_perm(q0, 0u, sel_hi) * 2u + (uint32_t)wh) | ((qh0s << 5) & 0x600u);
            uint32_t j1 = (__byte_perm(q1, 0u, sel_lo) * 2u + (uint32_t)wh) | ((qh1s << 9) & 0x600u);
            uint32_t j3 = (__byte_perm(q1, 0u, sel_hi) * 2u + (uint32_t)wh) | ((qh1s << 5) & 0x600u);
            uint32_t a0 = iq_sign4_apply_fused(g_u32[j0], sg0, sg_lo);
            uint32_t a2 = iq_sign4_apply_fused(g_u32[j2], sg0, sg_hi);
            uint32_t a1 = iq_sign4_apply_fused(g_u32[j1], sg1, sg_lo);
            uint32_t a3 = iq_sign4_apply_fused(g_u32[j3], sg1, sg_hi);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            int ih0 = 0, ih1 = 0, ih2 = 0, ih3 = 0;
            mma_m16n8k16_s8(id0, id1, id2, id3, a0, a1, xb0);
            mma_m16n8k16_s8(ih0, ih1, ih2, ih3, a2, a3, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, acc[0]);
            acc[1] = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, acc[1]);
            acc[2] = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, acc[2]);
            acc[3] = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const s8tc_stile_iq2_xs* st = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st_idx;
        const uint32_t* g_u32 = tbl32;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int q_sh = l_lo * 16;
        uint32_t smask = wh ? 0x80402010u : 0x08040201u;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            uint8_t scb0 = st->sc[sub8][gid], scb1 = st->sc[sub8][gid + 8];
            float ls0_0 = (0.5f + (float)(scb0 & 0x0Fu)) * 0.25f;
            float ls0_1 = (0.5f + (float)(scb0 >> 4))    * 0.25f;
            float ls1_0 = (0.5f + (float)(scb1 & 0x0Fu)) * 0.25f;
            float ls1_1 = (0.5f + (float)(scb1 >> 4))    * 0.25f;
            uint64_t q0 = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            uint32_t ql0 = (uint32_t)(q0 >> q_sh) & 0xFFFFu;
            uint32_t qh0 = (uint32_t)(q0 >> (q_sh + 32)) & 0xFFFFu;
            uint32_t ql1 = (uint32_t)(q1 >> q_sh) & 0xFFFFu;
            uint32_t qh1 = (uint32_t)(q1 >> (q_sh + 32)) & 0xFFFFu;
            int sa0 = __vcmpne4((int)(unpack_ksigns((uint8_t)(ql0 >> 9)) & smask), 0);
            int sa2 = __vcmpne4((int)(unpack_ksigns((uint8_t)(qh0 >> 9)) & smask), 0);
            int sa1 = __vcmpne4((int)(unpack_ksigns((uint8_t)(ql1 >> 9)) & smask), 0);
            int sa3 = __vcmpne4((int)(unpack_ksigns((uint8_t)(qh1 >> 9)) & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(g_u32[(ql0 & 0x1FFu) * 2 + wh]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(g_u32[(qh0 & 0x1FFu) * 2 + wh]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(g_u32[(ql1 & 0x1FFu) * 2 + wh]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(g_u32[(qh1 & 0x1FFu) * 2 + wh]), (uint32_t)sa3);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            int ih0 = 0, ih1 = 0, ih2 = 0, ih3 = 0;
            mma_m16n8k16_s8(id0, id1, id2, id3, a0, a1, xb0);
            mma_m16n8k16_s8(ih0, ih1, ih2, ih3, a2, a3, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, acc[0]);
            acc[1] = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, acc[1]);
            acc[2] = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, acc[2]);
            acc[3] = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const s8tc_stile_iq2_xxs* st = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st_idx;
        const uint32_t* g_u32 = tbl32;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int q_sh = l_lo * 8;
        int sh_lo = l_lo * 7, sh_hi = sh_lo + 14;
        uint32_t smask = wh ? 0x80402010u : 0x08040201u;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            uint32_t aux0 = st->aux[sub8][gid], aux1 = st->aux[sub8][gid + 8];
            float dw0 = d0 * (0.5f + (float)(aux0 >> 28)) * 0.25f;
            float dw1 = d1 * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            uint32_t q0 = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            int sa0 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux0 >> sh_lo)) & smask), 0);
            int sa2 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux0 >> sh_hi)) & smask), 0);
            int sa1 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux1 >> sh_lo)) & smask), 0);
            int sa3 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux1 >> sh_hi)) & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(g_u32[(((q0 >>  q_sh      ) & 0xFFu) * 2) + wh]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(g_u32[(((q0 >> (q_sh + 16)) & 0xFFu) * 2) + wh]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(g_u32[(((q1 >>  q_sh      ) & 0xFFu) * 2) + wh]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(g_u32[(((q1 >> (q_sh + 16)) & 0xFFu) * 2) + wh]), (uint32_t)sa3);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
            acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
            acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
            acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_S) {
        const s8tc_stile_iq1_s* st = reinterpret_cast<const s8tc_stile_iq1_s*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]) * 0.125f;
        float d1 = __half2float(st->d[gid + 8]) * 0.125f;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            uint32_t a0, a1, a2, a3;
            float dw0, dw1;
            stile_iq1s_regs(st, sub8, gid, gth, d0, d1, tbl32, a0, a1, a2, a3, dw0, dw1);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
            acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
            acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
            acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const s8tc_stile_iq1_m* st = reinterpret_cast<const s8tc_stile_iq1_m*>(base) + st_idx;
        float db0 = stile_iq1m_db(st, gid), db1 = stile_iq1m_db(st, gid + 8);
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int blk_k = kbx * 8 + sub8;
            uint32_t a0, a1, a2, a3;
            float s00, s01, s10, s11;
            stile_iq1m_regs(st, sub8, gid, gth, db0, db1, tbl32, a0, a1, a2, a3, s00, s01, s10, s11);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            int ih0 = 0, ih1 = 0, ih2 = 0, ih3 = 0;
            mma_m16n8k16_s8(id0, id1, id2, id3, a0, a1, xb0);
            mma_m16n8k16_s8(ih0, ih1, ih2, ih3, a2, a3, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf(fmaf((float)ih0, s01, (float)id0 * s00), dx0, acc[0]);
            acc[1] = fmaf(fmaf((float)ih1, s01, (float)id1 * s00), dx1, acc[1]);
            acc[2] = fmaf(fmaf((float)ih2, s11, (float)id2 * s10), dx0, acc[2]);
            acc[3] = fmaf(fmaf((float)ih3, s11, (float)id3 * s10), dx1, acc[3]);
        }
    }
}

template<int GTYPE>
__device__ __forceinline__ void stile_kbx_mma_2x8_smem(
    const uint8_t* __restrict__ base, int st_idx, int lane, int gid, int gth, int tb0, bool do0, bool do1,
    const int sXq[64][65], const half2 sXds[64][9],
    float& c00, float& c01, float& c02, float& c03,
    float& c10, float& c11, float& c12, float& c13
) {
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const s8tc_stile_iq4_xs* st = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        uint32_t sh0 = (uint32_t)st->sh[gid], sh1 = (uint32_t)st->sh[gid + 8];
        uint32_t sl0 = st->sl[gid], sl1 = st->sl[gid + 8];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int ls0 = ((sl0 >> (sub8 * 4)) & 0x0F) | (((sh0 >> (2 * sub8)) & 0x03) << 4);
            int ls1 = ((sl1 >> (sub8 * 4)) & 0x0F) | (((sh1 >> (2 * sub8)) & 0x03) << 4);
            float dw0 = d0 * (float)(ls0 - 32), dw1 = d1 * (float)(ls1 - 32);
            uint2 qv = st->q[sub8][lane];
            int2 v0 = get_int_from_table_16((int)qv.x);
            int2 v1 = get_int_from_table_16((int)qv.y);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, (uint32_t)v0.x,(uint32_t)v1.x,(uint32_t)v0.y,(uint32_t)v1.y, b0,b1);
                c00 = fmaf((float)id0, dw0 * dx0, c00); c01 = fmaf((float)id1, dw0 * dx1, c01);
                c02 = fmaf((float)id2, dw1 * dx0, c02); c03 = fmaf((float)id3, dw1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, (uint32_t)v0.x,(uint32_t)v1.x,(uint32_t)v0.y,(uint32_t)v1.y, b0,b1);
                c10 = fmaf((float)id0, dw0 * dx0, c10); c11 = fmaf((float)id1, dw0 * dx1, c11);
                c12 = fmaf((float)id2, dw1 * dx0, c12); c13 = fmaf((float)id3, dw1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const s8tc_stile_q4_K* st = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st_idx;
        float2 dm0 = __half22float2(st->dm[gid]), dm1 = __half22float2(st->dm[gid + 8]);
        uint32_t w00 = st->sc0[gid],     w01 = st->sc1[gid],     w02 = st->sc2[gid];
        uint32_t w10 = st->sc0[gid + 8], w11 = st->sc1[gid + 8], w12 = st->sc2[gid + 8];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int sc0, mn0, sc1, mn1;
            get_scale_min_k4_u32(sub8, w00, w01, w02, sc0, mn0);
            get_scale_min_k4_u32(sub8, w10, w11, w12, sc1, mn1);
            float dw0 = dm0.x * (float)sc0, dmin0 = dm0.y * (float)mn0;
            float dw1 = dm1.x * (float)sc1, dmin1 = dm1.y * (float)mn1;
            uint2 qv = st->q[sub8][lane];
            uint32_t a0 = qv.x & 0x0F0F0F0Fu, a2 = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t a1 = qv.y & 0x0F0F0F0Fu, a3 = (qv.y >> 4) & 0x0F0F0F0Fu;
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float2 ds0 = __half22float2(sXds[t0][sub8]), ds1 = __half22float2(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c00 = fmaf((float)id0, dw0 * ds0.x, fmaf(-dmin0, ds0.y, c00));
                c01 = fmaf((float)id1, dw0 * ds1.x, fmaf(-dmin0, ds1.y, c01));
                c02 = fmaf((float)id2, dw1 * ds0.x, fmaf(-dmin1, ds0.y, c02));
                c03 = fmaf((float)id3, dw1 * ds1.x, fmaf(-dmin1, ds1.y, c03));
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float2 ds0 = __half22float2(sXds[t0][sub8]), ds1 = __half22float2(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c10 = fmaf((float)id0, dw0 * ds0.x, fmaf(-dmin0, ds0.y, c10));
                c11 = fmaf((float)id1, dw0 * ds1.x, fmaf(-dmin0, ds1.y, c11));
                c12 = fmaf((float)id2, dw1 * ds0.x, fmaf(-dmin1, ds0.y, c12));
                c13 = fmaf((float)id3, dw1 * ds1.x, fmaf(-dmin1, ds1.y, c13));
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const s8tc_stile_iq3_xxs* st = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int sh_lo = (gth >> 1) * 7;
        int sh_hi = sh_lo + 14;
        uint32_t smask = (gth & 1) ? 0x80402010u : 0x08040201u;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t aux0 = st->aux[sub8][gid], aux1 = st->aux[sub8][gid + 8];
            float dw0 = d0 * (0.5f + (float)(aux0 >> 28)) * 0.5f;
            float dw1 = d1 * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            uint32_t qw = st->q[sub8][lane];
            uint32_t sl0 = unpack_ksigns((uint8_t)(aux0 >> sh_lo));
            uint32_t sh0 = unpack_ksigns((uint8_t)(aux0 >> sh_hi));
            uint32_t sl1 = unpack_ksigns((uint8_t)(aux1 >> sh_lo));
            uint32_t sh1 = unpack_ksigns((uint8_t)(aux1 >> sh_hi));
            int sa0 = __vcmpne4((int)(sl0 & smask), 0);
            int sa2 = __vcmpne4((int)(sh0 & smask), 0);
            int sa1 = __vcmpne4((int)(sl1 & smask), 0);
            int sa3 = __vcmpne4((int)(sh1 & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(iq3xxs_grid[(qw      ) & 0xFFu]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(iq3xxs_grid[(qw >>  8) & 0xFFu]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(iq3xxs_grid[(qw >> 16) & 0xFFu]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(iq3xxs_grid[(qw >> 24) & 0xFFu]), (uint32_t)sa3);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c00 = fmaf((float)id0, dw0 * dx0, c00); c01 = fmaf((float)id1, dw0 * dx1, c01);
                c02 = fmaf((float)id2, dw1 * dx0, c02); c03 = fmaf((float)id3, dw1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c10 = fmaf((float)id0, dw0 * dx0, c10); c11 = fmaf((float)id1, dw0 * dx1, c11);
                c12 = fmaf((float)id2, dw1 * dx0, c12); c13 = fmaf((float)id3, dw1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const s8tc_stile_iq3_s* st = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        uint32_t sc0 = st->sc[gid], sc1 = st->sc[gid + 8];
        int sh_lo = gth * 4, sh_hi = 16 + gth * 4;
        #pragma unroll 2
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            float dw0 = d0 * (float)(1 + 2 * (int)((sc0 >> (sub8 * 4)) & 0x0Fu));
            float dw1 = d1 * (float)(1 + 2 * (int)((sc1 >> (sub8 * 4)) & 0x0Fu));
            uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
            uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
            uint32_t qw  = st->q[sub8][lane];
            uint32_t qh0s = qh0 >> gth, qh1s = qh1 >> gth;
            uint32_t idx0 = __byte_perm(qw, 0u, 0x4440u) | ((qh0s << 8) & 0x100u);
            uint32_t idx2 = __byte_perm(qw, 0u, 0x4441u) | ((qh0s << 4) & 0x100u);
            uint32_t idx1 = __byte_perm(qw, 0u, 0x4442u) | ((qh1s << 8) & 0x100u);
            uint32_t idx3 = __byte_perm(qw, 0u, 0x4443u) | ((qh1s << 4) & 0x100u);
            uint32_t a0 = iq_sign4_apply_fused((uint32_t)iq3s_grid[idx0], sg0, sh_lo);
            uint32_t a2 = iq_sign4_apply_fused((uint32_t)iq3s_grid[idx2], sg0, sh_hi);
            uint32_t a1 = iq_sign4_apply_fused((uint32_t)iq3s_grid[idx1], sg1, sh_lo);
            uint32_t a3 = iq_sign4_apply_fused((uint32_t)iq3s_grid[idx3], sg1, sh_hi);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c00 = fmaf((float)id0, dw0 * dx0, c00); c01 = fmaf((float)id1, dw0 * dx1, c01);
                c02 = fmaf((float)id2, dw1 * dx0, c02); c03 = fmaf((float)id3, dw1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c10 = fmaf((float)id0, dw0 * dx0, c10); c11 = fmaf((float)id1, dw0 * dx1, c11);
                c12 = fmaf((float)id2, dw1 * dx0, c12); c13 = fmaf((float)id3, dw1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const s8tc_stile_iq2_s* st = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st_idx;
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(iq2s_grid);
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int qh_sh = l_lo * 2;
        int sg_lo = gth * 4, sg_hi = 16 + gth * 4;
        const uint32_t sel_lo = 0x4440u | (uint32_t)l_lo;
        const uint32_t sel_hi = 0x4440u | (uint32_t)(l_lo + 2);
        #pragma unroll 2
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t scb0 = (uint32_t)st->sc[sub8][gid], scb1 = (uint32_t)st->sc[sub8][gid + 8];
            float ls0_0 = fmaf(__int2float_rn((int)(scb0 & 0x0Fu)), 0.25f, 0.125f);
            float ls0_1 = fmaf(__int2float_rn((int)(scb0 >> 4)),   0.25f, 0.125f);
            float ls1_0 = fmaf(__int2float_rn((int)(scb1 & 0x0Fu)), 0.25f, 0.125f);
            float ls1_1 = fmaf(__int2float_rn((int)(scb1 >> 4)),   0.25f, 0.125f);
            uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
            uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
            uint32_t q0  = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            uint32_t qh0s = qh0 >> qh_sh, qh1s = qh1 >> qh_sh;
            uint32_t j0 = (__byte_perm(q0, 0u, sel_lo) * 2u + (uint32_t)wh) | ((qh0s << 9) & 0x600u);
            uint32_t j2 = (__byte_perm(q0, 0u, sel_hi) * 2u + (uint32_t)wh) | ((qh0s << 5) & 0x600u);
            uint32_t j1 = (__byte_perm(q1, 0u, sel_lo) * 2u + (uint32_t)wh) | ((qh1s << 9) & 0x600u);
            uint32_t j3 = (__byte_perm(q1, 0u, sel_hi) * 2u + (uint32_t)wh) | ((qh1s << 5) & 0x600u);
            uint32_t a0 = iq_sign4_apply_fused(g_u32[j0], sg0, sg_lo);
            uint32_t a2 = iq_sign4_apply_fused(g_u32[j2], sg0, sg_hi);
            uint32_t a1 = iq_sign4_apply_fused(g_u32[j1], sg1, sg_lo);
            uint32_t a3 = iq_sign4_apply_fused(g_u32[j3], sg1, sg_hi);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c00 = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, c00);
                c01 = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, c01);
                c02 = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, c02);
                c03 = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c10 = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, c10);
                c11 = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, c11);
                c12 = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, c12);
                c13 = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const s8tc_stile_iq2_xs* st = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st_idx;
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(iq2xs_grid);
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int q_sh = l_lo * 16;
        uint32_t smask = wh ? 0x80402010u : 0x08040201u;
        #pragma unroll 2
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint8_t scb0 = st->sc[sub8][gid], scb1 = st->sc[sub8][gid + 8];
            float ls0_0 = (0.5f + (float)(scb0 & 0x0Fu)) * 0.25f;
            float ls0_1 = (0.5f + (float)(scb0 >> 4))    * 0.25f;
            float ls1_0 = (0.5f + (float)(scb1 & 0x0Fu)) * 0.25f;
            float ls1_1 = (0.5f + (float)(scb1 >> 4))    * 0.25f;
            uint64_t q0 = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            uint32_t ql0 = (uint32_t)(q0 >> q_sh) & 0xFFFFu;
            uint32_t qh0 = (uint32_t)(q0 >> (q_sh + 32)) & 0xFFFFu;
            uint32_t ql1 = (uint32_t)(q1 >> q_sh) & 0xFFFFu;
            uint32_t qh1 = (uint32_t)(q1 >> (q_sh + 32)) & 0xFFFFu;
            int sa0 = __vcmpne4((int)(unpack_ksigns((uint8_t)(ql0 >> 9)) & smask), 0);
            int sa2 = __vcmpne4((int)(unpack_ksigns((uint8_t)(qh0 >> 9)) & smask), 0);
            int sa1 = __vcmpne4((int)(unpack_ksigns((uint8_t)(ql1 >> 9)) & smask), 0);
            int sa3 = __vcmpne4((int)(unpack_ksigns((uint8_t)(qh1 >> 9)) & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(g_u32[(ql0 & 0x1FFu) * 2 + wh]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(g_u32[(qh0 & 0x1FFu) * 2 + wh]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(g_u32[(ql1 & 0x1FFu) * 2 + wh]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(g_u32[(qh1 & 0x1FFu) * 2 + wh]), (uint32_t)sa3);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c00 = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, c00);
                c01 = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, c01);
                c02 = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, c02);
                c03 = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c10 = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, c10);
                c11 = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, c11);
                c12 = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, c12);
                c13 = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const s8tc_stile_iq2_xxs* st = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st_idx;
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(iq2xxs_grid);
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int q_sh = l_lo * 8;
        int sh_lo = l_lo * 7, sh_hi = sh_lo + 14;
        uint32_t smask = wh ? 0x80402010u : 0x08040201u;
        #pragma unroll 2
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t aux0 = st->aux[sub8][gid], aux1 = st->aux[sub8][gid + 8];
            float dw0 = d0 * (0.5f + (float)(aux0 >> 28)) * 0.25f;
            float dw1 = d1 * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            uint32_t q0 = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            int sa0 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux0 >> sh_lo)) & smask), 0);
            int sa2 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux0 >> sh_hi)) & smask), 0);
            int sa1 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux1 >> sh_lo)) & smask), 0);
            int sa3 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux1 >> sh_hi)) & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(g_u32[(((q0 >>  q_sh      ) & 0xFFu) * 2) + wh]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(g_u32[(((q0 >> (q_sh + 16)) & 0xFFu) * 2) + wh]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(g_u32[(((q1 >>  q_sh      ) & 0xFFu) * 2) + wh]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(g_u32[(((q1 >> (q_sh + 16)) & 0xFFu) * 2) + wh]), (uint32_t)sa3);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c00 = fmaf((float)id0, dw0 * dx0, c00); c01 = fmaf((float)id1, dw0 * dx1, c01);
                c02 = fmaf((float)id2, dw1 * dx0, c02); c03 = fmaf((float)id3, dw1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c10 = fmaf((float)id0, dw0 * dx0, c10); c11 = fmaf((float)id1, dw0 * dx1, c11);
                c12 = fmaf((float)id2, dw1 * dx0, c12); c13 = fmaf((float)id3, dw1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_S) {
        const s8tc_stile_iq1_s* st = reinterpret_cast<const s8tc_stile_iq1_s*>(base) + st_idx;
        const uint32_t* gtbl = reinterpret_cast<const uint32_t*>(iq1s_grid_gpu);
        float d0 = __half2float(st->d[gid]) * 0.125f;
        float d1 = __half2float(st->d[gid + 8]) * 0.125f;
        #pragma unroll 2
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t a0, a1, a2, a3;
            float dw0, dw1;
            stile_iq1s_regs(st, sub8, gid, gth, d0, d1, gtbl, a0, a1, a2, a3, dw0, dw1);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c00 = fmaf((float)id0, dw0 * dx0, c00); c01 = fmaf((float)id1, dw0 * dx1, c01);
                c02 = fmaf((float)id2, dw1 * dx0, c02); c03 = fmaf((float)id3, dw1 * dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c10 = fmaf((float)id0, dw0 * dx0, c10); c11 = fmaf((float)id1, dw0 * dx1, c11);
                c12 = fmaf((float)id2, dw1 * dx0, c12); c13 = fmaf((float)id3, dw1 * dx1, c13);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const s8tc_stile_iq1_m* st = reinterpret_cast<const s8tc_stile_iq1_m*>(base) + st_idx;
        const uint32_t* gtbl = reinterpret_cast<const uint32_t*>(iq1s_grid_gpu);
        float db0 = stile_iq1m_db(st, gid), db1 = stile_iq1m_db(st, gid + 8);
        #pragma unroll 2
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t a0, a1, a2, a3;
            float s00, s01, s10, s11;
            stile_iq1m_regs(st, sub8, gid, gth, db0, db1, gtbl, a0, a1, a2, a3, s00, s01, s10, s11);
            int soff = sub8 * 8;
            if (do0) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c00 = fmaf(fmaf((float)ih0, s01, (float)id0 * s00), dx0, c00);
                c01 = fmaf(fmaf((float)ih1, s01, (float)id1 * s00), dx1, c01);
                c02 = fmaf(fmaf((float)ih2, s11, (float)id2 * s10), dx0, c02);
                c03 = fmaf(fmaf((float)ih3, s11, (float)id3 * s10), dx1, c03);
            }
            if (do1) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = __low2float(sXds[t0][sub8]), dx1 = __low2float(sXds[t1][sub8]);
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c10 = fmaf(fmaf((float)ih0, s01, (float)id0 * s00), dx0, c10);
                c11 = fmaf(fmaf((float)ih1, s01, (float)id1 * s00), dx1, c11);
                c12 = fmaf(fmaf((float)ih2, s11, (float)id2 * s10), dx0, c12);
                c13 = fmaf(fmaf((float)ih3, s11, (float)id3 * s10), dx1, c13);
            }
        }
    }
}


template<int GTYPE> struct stile_xds_t { using type = float; };
template<> struct stile_xds_t<GGML_TYPE_Q4_K> { using type = half2; };

template<int GTYPE, int NG = 4, bool FULL = false, bool SGRID = false>
__device__ __forceinline__ void stile_kbx_mma_4x8_smem(
    const uint8_t* __restrict__ base, int st_idx, int lane, int gid, int gth, int tb0, int m,
    const int sXq[64][68], const typename stile_xds_t<GTYPE>::type sXds[8][64],
    float c[NG][4]
) {
    extern __shared__ uint32_t s_grid_dyn[];
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const s8tc_stile_iq4_xs* st = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st_idx;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        uint32_t sh0 = (uint32_t)st->sh[gid], sh1 = (uint32_t)st->sh[gid + 8];
        uint32_t sl0 = st->sl[gid], sl1 = st->sl[gid + 8];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int ls0 = ((sl0 >> (sub8 * 4)) & 0x0F) | (((sh0 >> (2 * sub8)) & 0x03) << 4);
            int ls1 = ((sl1 >> (sub8 * 4)) & 0x0F) | (((sh1 >> (2 * sub8)) & 0x03) << 4);
            float dw0 = d0 * (float)(ls0 - 32), dw1 = d1 * (float)(ls1 - 32);
            uint2 qv = st->q[sub8][lane];
            int2 v0 = get_int_from_table_16((int)qv.x);
            int2 v1 = get_int_from_table_16((int)qv.y);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, (uint32_t)v0.x,(uint32_t)v1.x,(uint32_t)v0.y,(uint32_t)v1.y, b0,b1);
                c[g][0] = fmaf((float)id0, dw0 * dx0, c[g][0]); c[g][1] = fmaf((float)id1, dw0 * dx1, c[g][1]);
                c[g][2] = fmaf((float)id2, dw1 * dx0, c[g][2]); c[g][3] = fmaf((float)id3, dw1 * dx1, c[g][3]);
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const s8tc_stile_q4_K* st = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st_idx;
        float2 dm0 = __half22float2(st->dm[gid]), dm1 = __half22float2(st->dm[gid + 8]);
        uint32_t w00 = st->sc0[gid],     w01 = st->sc1[gid],     w02 = st->sc2[gid];
        uint32_t w10 = st->sc0[gid + 8], w11 = st->sc1[gid + 8], w12 = st->sc2[gid + 8];
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            int sc0, mn0, sc1, mn1;
            get_scale_min_k4_u32(sub8, w00, w01, w02, sc0, mn0);
            get_scale_min_k4_u32(sub8, w10, w11, w12, sc1, mn1);
            float dw0 = dm0.x * (float)sc0, dmin0 = dm0.y * (float)mn0;
            float dw1 = dm1.x * (float)sc1, dmin1 = dm1.y * (float)mn1;
            uint2 qv = st->q[sub8][lane];
            uint32_t a0 = qv.x & 0x0F0F0F0Fu, a2 = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t a1 = qv.y & 0x0F0F0F0Fu, a3 = (qv.y >> 4) & 0x0F0F0F0Fu;
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float2 ds0 = __half22float2(sXds[sub8][t0]), ds1 = __half22float2(sXds[sub8][t1]);
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c[g][0] = fmaf((float)id0, dw0 * ds0.x, fmaf(-dmin0, ds0.y, c[g][0]));
                c[g][1] = fmaf((float)id1, dw0 * ds1.x, fmaf(-dmin0, ds1.y, c[g][1]));
                c[g][2] = fmaf((float)id2, dw1 * ds0.x, fmaf(-dmin1, ds0.y, c[g][2]));
                c[g][3] = fmaf((float)id3, dw1 * ds1.x, fmaf(-dmin1, ds1.y, c[g][3]));
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const s8tc_stile_iq3_xxs* st = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st_idx;
        const uint32_t* gtab = SGRID ? s_grid_dyn : iq3xxs_grid;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int sh_lo = (gth >> 1) * 7;
        int sh_hi = sh_lo + 14;
        uint32_t smask = (gth & 1) ? 0x80402010u : 0x08040201u;
        #pragma unroll
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t aux0 = st->aux[sub8][gid], aux1 = st->aux[sub8][gid + 8];
            float dw0 = d0 * (0.5f + (float)(aux0 >> 28)) * 0.5f;
            float dw1 = d1 * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            uint32_t qw = st->q[sub8][lane];
            uint32_t sl0 = unpack_ksigns((uint8_t)(aux0 >> sh_lo));
            uint32_t sh0 = unpack_ksigns((uint8_t)(aux0 >> sh_hi));
            uint32_t sl1 = unpack_ksigns((uint8_t)(aux1 >> sh_lo));
            uint32_t sh1 = unpack_ksigns((uint8_t)(aux1 >> sh_hi));
            int sa0 = __vcmpne4((int)(sl0 & smask), 0);
            int sa2 = __vcmpne4((int)(sh0 & smask), 0);
            int sa1 = __vcmpne4((int)(sl1 & smask), 0);
            int sa3 = __vcmpne4((int)(sh1 & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(gtab[(qw      ) & 0xFFu]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(gtab[(qw >>  8) & 0xFFu]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(gtab[(qw >> 16) & 0xFFu]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(gtab[(qw >> 24) & 0xFFu]), (uint32_t)sa3);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c[g][0] = fmaf((float)id0, dw0 * dx0, c[g][0]); c[g][1] = fmaf((float)id1, dw0 * dx1, c[g][1]);
                c[g][2] = fmaf((float)id2, dw1 * dx0, c[g][2]); c[g][3] = fmaf((float)id3, dw1 * dx1, c[g][3]);
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const s8tc_stile_iq3_s* st = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st_idx;
        const uint32_t* gtab = SGRID ? s_grid_dyn : iq3s_grid;
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        uint32_t sc0 = st->sc[gid], sc1 = st->sc[gid + 8];
        int sh_lo = gth * 4, sh_hi = 16 + gth * 4;
        #pragma unroll 8
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            float dw0 = d0 * (float)(1 + 2 * (int)((sc0 >> (sub8 * 4)) & 0x0Fu));
            float dw1 = d1 * (float)(1 + 2 * (int)((sc1 >> (sub8 * 4)) & 0x0Fu));
            uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
            uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
            uint32_t qw  = st->q[sub8][lane];
            uint32_t qh0s = qh0 >> gth, qh1s = qh1 >> gth;
            uint32_t idx0 = __byte_perm(qw, 0u, 0x4440u) | ((qh0s << 8) & 0x100u);
            uint32_t idx2 = __byte_perm(qw, 0u, 0x4441u) | ((qh0s << 4) & 0x100u);
            uint32_t idx1 = __byte_perm(qw, 0u, 0x4442u) | ((qh1s << 8) & 0x100u);
            uint32_t idx3 = __byte_perm(qw, 0u, 0x4443u) | ((qh1s << 4) & 0x100u);
            uint32_t a0 = iq_sign4_apply_fused((uint32_t)gtab[idx0], sg0, sh_lo);
            uint32_t a2 = iq_sign4_apply_fused((uint32_t)gtab[idx2], sg0, sh_hi);
            uint32_t a1 = iq_sign4_apply_fused((uint32_t)gtab[idx1], sg1, sh_lo);
            uint32_t a3 = iq_sign4_apply_fused((uint32_t)gtab[idx3], sg1, sh_hi);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if constexpr (!FULL) { if (tbase >= m) break; }

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c[g][0] = fmaf((float)id0, dw0 * dx0, c[g][0]); c[g][1] = fmaf((float)id1, dw0 * dx1, c[g][1]);
                c[g][2] = fmaf((float)id2, dw1 * dx0, c[g][2]); c[g][3] = fmaf((float)id3, dw1 * dx1, c[g][3]);
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const s8tc_stile_iq2_s* st = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st_idx;
        const uint32_t* g_u32 = SGRID ? s_grid_dyn : reinterpret_cast<const uint32_t*>(iq2s_grid);
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int qh_sh = l_lo * 2;
        int sg_lo = gth * 4, sg_hi = 16 + gth * 4;
        const uint32_t sel_lo = 0x4440u | (uint32_t)l_lo;
        const uint32_t sel_hi = 0x4440u | (uint32_t)(l_lo + 2);
        #pragma unroll 8
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t scb0 = (uint32_t)st->sc[sub8][gid], scb1 = (uint32_t)st->sc[sub8][gid + 8];
            float ls0_0 = fmaf(__int2float_rn((int)(scb0 & 0x0Fu)), 0.25f, 0.125f);
            float ls0_1 = fmaf(__int2float_rn((int)(scb0 >> 4)),   0.25f, 0.125f);
            float ls1_0 = fmaf(__int2float_rn((int)(scb1 & 0x0Fu)), 0.25f, 0.125f);
            float ls1_1 = fmaf(__int2float_rn((int)(scb1 >> 4)),   0.25f, 0.125f);
            uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
            uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
            uint32_t q0  = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            uint32_t qh0s = qh0 >> qh_sh, qh1s = qh1 >> qh_sh;
            uint32_t j0 = (__byte_perm(q0, 0u, sel_lo) * 2u + (uint32_t)wh) | ((qh0s << 9) & 0x600u);
            uint32_t j2 = (__byte_perm(q0, 0u, sel_hi) * 2u + (uint32_t)wh) | ((qh0s << 5) & 0x600u);
            uint32_t j1 = (__byte_perm(q1, 0u, sel_lo) * 2u + (uint32_t)wh) | ((qh1s << 9) & 0x600u);
            uint32_t j3 = (__byte_perm(q1, 0u, sel_hi) * 2u + (uint32_t)wh) | ((qh1s << 5) & 0x600u);
            uint32_t a0 = iq_sign4_apply_fused(g_u32[j0], sg0, sg_lo);
            uint32_t a2 = iq_sign4_apply_fused(g_u32[j2], sg0, sg_hi);
            uint32_t a1 = iq_sign4_apply_fused(g_u32[j1], sg1, sg_lo);
            uint32_t a3 = iq_sign4_apply_fused(g_u32[j3], sg1, sg_hi);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c[g][0] = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, c[g][0]);
                c[g][1] = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, c[g][1]);
                c[g][2] = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, c[g][2]);
                c[g][3] = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, c[g][3]);
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const s8tc_stile_iq2_xs* st = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st_idx;
        const uint32_t* g_u32 = SGRID ? s_grid_dyn : reinterpret_cast<const uint32_t*>(iq2xs_grid);
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int q_sh = l_lo * 16;
        uint32_t smask = wh ? 0x80402010u : 0x08040201u;
        #pragma unroll 8
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint8_t scb0 = st->sc[sub8][gid], scb1 = st->sc[sub8][gid + 8];
            float ls0_0 = (0.5f + (float)(scb0 & 0x0Fu)) * 0.25f;
            float ls0_1 = (0.5f + (float)(scb0 >> 4))    * 0.25f;
            float ls1_0 = (0.5f + (float)(scb1 & 0x0Fu)) * 0.25f;
            float ls1_1 = (0.5f + (float)(scb1 >> 4))    * 0.25f;
            uint64_t q0 = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            uint32_t ql0 = (uint32_t)(q0 >> q_sh) & 0xFFFFu;
            uint32_t qh0 = (uint32_t)(q0 >> (q_sh + 32)) & 0xFFFFu;
            uint32_t ql1 = (uint32_t)(q1 >> q_sh) & 0xFFFFu;
            uint32_t qh1 = (uint32_t)(q1 >> (q_sh + 32)) & 0xFFFFu;
            int sa0 = __vcmpne4((int)(unpack_ksigns((uint8_t)(ql0 >> 9)) & smask), 0);
            int sa2 = __vcmpne4((int)(unpack_ksigns((uint8_t)(qh0 >> 9)) & smask), 0);
            int sa1 = __vcmpne4((int)(unpack_ksigns((uint8_t)(ql1 >> 9)) & smask), 0);
            int sa3 = __vcmpne4((int)(unpack_ksigns((uint8_t)(qh1 >> 9)) & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(g_u32[(ql0 & 0x1FFu) * 2 + wh]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(g_u32[(qh0 & 0x1FFu) * 2 + wh]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(g_u32[(ql1 & 0x1FFu) * 2 + wh]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(g_u32[(qh1 & 0x1FFu) * 2 + wh]), (uint32_t)sa3);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c[g][0] = fmaf(fmaf((float)ih0, ls0_1, (float)id0 * ls0_0), d0 * dx0, c[g][0]);
                c[g][1] = fmaf(fmaf((float)ih1, ls0_1, (float)id1 * ls0_0), d0 * dx1, c[g][1]);
                c[g][2] = fmaf(fmaf((float)ih2, ls1_1, (float)id2 * ls1_0), d1 * dx0, c[g][2]);
                c[g][3] = fmaf(fmaf((float)ih3, ls1_1, (float)id3 * ls1_0), d1 * dx1, c[g][3]);
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const s8tc_stile_iq2_xxs* st = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st_idx;
        const uint32_t* g_u32 = SGRID ? s_grid_dyn : reinterpret_cast<const uint32_t*>(iq2xxs_grid);
        float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
        int l_lo = gth >> 1, wh = gth & 1;
        int q_sh = l_lo * 8;
        int sh_lo = l_lo * 7, sh_hi = sh_lo + 14;
        uint32_t smask = wh ? 0x80402010u : 0x08040201u;
        #pragma unroll 8
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t aux0 = st->aux[sub8][gid], aux1 = st->aux[sub8][gid + 8];
            float dw0 = d0 * (0.5f + (float)(aux0 >> 28)) * 0.25f;
            float dw1 = d1 * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            uint32_t q0 = st->q[sub8][gid], q1 = st->q[sub8][gid + 8];
            int sa0 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux0 >> sh_lo)) & smask), 0);
            int sa2 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux0 >> sh_hi)) & smask), 0);
            int sa1 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux1 >> sh_lo)) & smask), 0);
            int sa3 = __vcmpne4((int)(unpack_ksigns((uint8_t)(aux1 >> sh_hi)) & smask), 0);
            uint32_t a0 = iq_sign4_apply((uint32_t)(g_u32[(((q0 >>  q_sh      ) & 0xFFu) * 2) + wh]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(g_u32[(((q0 >> (q_sh + 16)) & 0xFFu) * 2) + wh]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(g_u32[(((q1 >>  q_sh      ) & 0xFFu) * 2) + wh]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(g_u32[(((q1 >> (q_sh + 16)) & 0xFFu) * 2) + wh]), (uint32_t)sa3);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;

                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c[g][0] = fmaf((float)id0, dw0 * dx0, c[g][0]); c[g][1] = fmaf((float)id1, dw0 * dx1, c[g][1]);
                c[g][2] = fmaf((float)id2, dw1 * dx0, c[g][2]); c[g][3] = fmaf((float)id3, dw1 * dx1, c[g][3]);
            
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_S) {
        const s8tc_stile_iq1_s* st = reinterpret_cast<const s8tc_stile_iq1_s*>(base) + st_idx;
        const uint32_t* gtbl = SGRID ? s_grid_dyn : reinterpret_cast<const uint32_t*>(iq1s_grid_gpu);
        float d0 = __half2float(st->d[gid]) * 0.125f;
        float d1 = __half2float(st->d[gid + 8]) * 0.125f;
        #pragma unroll 4
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t a0, a1, a2, a3;
            float dw0, dw1;
            stile_iq1s_regs(st, sub8, gid, gth, d0, d1, gtbl, a0, a1, a2, a3, dw0, dw1);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;
                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0;
                mma_m16n8k32_s8(id0,id1,id2,id3, a0,a1,a2,a3, b0,b1);
                c[g][0] = fmaf((float)id0, dw0 * dx0, c[g][0]); c[g][1] = fmaf((float)id1, dw0 * dx1, c[g][1]);
                c[g][2] = fmaf((float)id2, dw1 * dx0, c[g][2]); c[g][3] = fmaf((float)id3, dw1 * dx1, c[g][3]);
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const s8tc_stile_iq1_m* st = reinterpret_cast<const s8tc_stile_iq1_m*>(base) + st_idx;
        const uint32_t* gtbl = SGRID ? s_grid_dyn : reinterpret_cast<const uint32_t*>(iq1s_grid_gpu);
        float db0 = stile_iq1m_db(st, gid), db1 = stile_iq1m_db(st, gid + 8);
        #pragma unroll 4
        for (int sub8 = 0; sub8 < 8; ++sub8) {
            uint32_t a0, a1, a2, a3;
            float s00, s01, s10, s11;
            stile_iq1m_regs(st, sub8, gid, gth, db0, db1, gtbl, a0, a1, a2, a3, s00, s01, s10, s11);
            int soff = sub8 * 8;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int tbase = tb0 + 8 * g;
                if (tbase >= m) break;
                int tg = tbase + gid, t0 = tbase + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXds[sub8][t0], dx1 = sXds[sub8][t1];
                int id0=0,id1=0,id2=0,id3=0, ih0=0,ih1=0,ih2=0,ih3=0;
                mma_m16n8k16_s8(id0,id1,id2,id3, a0,a1, b0);
                mma_m16n8k16_s8(ih0,ih1,ih2,ih3, a2,a3, b1);
                c[g][0] = fmaf(fmaf((float)ih0, s01, (float)id0 * s00), dx0, c[g][0]);
                c[g][1] = fmaf(fmaf((float)ih1, s01, (float)id1 * s00), dx1, c[g][1]);
                c[g][2] = fmaf(fmaf((float)ih2, s11, (float)id2 * s10), dx0, c[g][2]);
                c[g][3] = fmaf(fmaf((float)ih3, s11, (float)id3 * s10), dx1, c[g][3]);
            }
        }
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(256, 3) k_moe_gu_silu_s8tc_stile(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off
) {
    // Wave 7/8: 8-Warp Split-K=2 (STACK:0 via launch_bounds(256,3) + unroll 1, 4.1 KB SMEM!)
    int n_act = n_active_ptr[0];
    int total_work = n_act * 16;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int wid_r  = wid & 1;
    int wid_gu = (wid >> 1) & 1;
    int wid_k  = wid >> 2; // 0: kbx 0..3, 1: kbx 4..7

    __shared__ int   s_tok[8];
    __shared__ float s_g[2][8][32];
    __shared__ float s_u[2][8][32];
    constexpr int TBL_U32 = (GTYPE == GGML_TYPE_IQ2_S) ? 2048 :
                            (GTYPE == GGML_TYPE_IQ2_XS) ? 1024 :
                            (GTYPE == GGML_TYPE_IQ2_XXS) ? 512 :
                            (GTYPE == GGML_TYPE_IQ3_S) ? 512 :
                            (GTYPE == GGML_TYPE_IQ3_XXS) ? 256 :
                            (GTYPE == GGML_TYPE_IQ1_S || GTYPE == GGML_TYPE_IQ1_M) ? 2048 : 1;
    __shared__ __align__(16) uint32_t s_tbl[TBL_U32];
    if constexpr (TBL_U32 > 1) {
        const uint32_t* gsrc = nullptr;
        if constexpr (GTYPE == GGML_TYPE_IQ2_S) gsrc = reinterpret_cast<const uint32_t*>(iq2s_grid);
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) gsrc = reinterpret_cast<const uint32_t*>(iq2xs_grid);
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) gsrc = reinterpret_cast<const uint32_t*>(iq2xxs_grid);
        else if constexpr (GTYPE == GGML_TYPE_IQ3_S) gsrc = iq3s_grid;
        else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) gsrc = iq3xxs_grid;
        else if constexpr (GTYPE == GGML_TYPE_IQ1_S || GTYPE == GGML_TYPE_IQ1_M) gsrc = iq1s_grid_gpu;
        constexpr int N4 = TBL_U32 / 4;
        uint4* s4 = reinterpret_cast<uint4*>(s_tbl);
        const uint4* g4 = reinterpret_cast<const uint4*>(gsrc);
        for (int i = threadIdx.x; i < N4; i += blockDim.x) s4[i] = g4[i];
        __syncthreads();
    }

    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 4;
        int blk     = work & 15;
        int exp_id  = active_exps[act_idx];
        int start   = exp_offsets[exp_id];
        int cnt     = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;

        const uint8_t* base = exp_ptrs[exp_id] + (wid_gu ? up_off : 0);
        int st0 = (blk * 2 + wid_r) * 8;

        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) s_tok[tid] = sorted_tok[start + chunk + tid];
            __syncthreads();

            int tok_g = (gid < m) ? s_tok[gid] : 0;
            int tok_0 = (t0  < m) ? s_tok[t0]  : 0;
            int tok_1 = (t1  < m) ? s_tok[t1]  : 0;
            const block_q8_1* xg = x_q8 + (size_t)tok_g * 64;
            const block_q8_1* x0 = x_q8 + (size_t)tok_0 * 64;
            const block_q8_1* x1 = x_q8 + (size_t)tok_1 * 64;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int kbx0 = wid_k * 4;
            #pragma unroll 1
            for (int ki = 0; ki < 4; ++ki) {
                int kbx = kbx0 + ki;
                stile_kbx_mma_1x8<GTYPE>(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, s_tbl, acc);
            }

            float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
            int lr0 = wid_r * 16 + gid, lr1 = lr0 + 8;
            if (t0 < m) { dst_sm[t0][lr0] = acc[0]; dst_sm[t0][lr1] = acc[2]; }
            if (t1 < m) { dst_sm[t1][lr0] = acc[1]; dst_sm[t1][lr1] = acc[3]; }
            __syncthreads();

            if (wid < m) {
                float g = s_g[0][wid][lane] + s_g[1][wid][lane];
                float u = s_u[0][wid][lane] + s_u[1][wid][lane];
                float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
                int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
                block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
            }
        }
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(128) k_moe_down_s8tc_stile(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_off
) {
    int n_act = n_active_ptr[0];
    int total_work = n_act * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;

    __shared__ int   s_tok[8];
    __shared__ int   s_slot[8];
    __shared__ float s_tw[8];
    constexpr int TBL_U32 = (GTYPE == GGML_TYPE_IQ2_S) ? 2048 :
                            (GTYPE == GGML_TYPE_IQ2_XS) ? 1024 :
                            (GTYPE == GGML_TYPE_IQ2_XXS) ? 512 :
                            (GTYPE == GGML_TYPE_IQ3_S) ? 512 :
                            (GTYPE == GGML_TYPE_IQ3_XXS) ? 256 :
                            (GTYPE == GGML_TYPE_IQ1_S || GTYPE == GGML_TYPE_IQ1_M) ? 2048 : 1;
    __shared__ __align__(16) uint32_t s_tbl[TBL_U32];
    if constexpr (TBL_U32 > 1) {
        const uint32_t* gsrc = nullptr;
        if constexpr (GTYPE == GGML_TYPE_IQ2_S) gsrc = reinterpret_cast<const uint32_t*>(iq2s_grid);
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) gsrc = reinterpret_cast<const uint32_t*>(iq2xs_grid);
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) gsrc = reinterpret_cast<const uint32_t*>(iq2xxs_grid);
        else if constexpr (GTYPE == GGML_TYPE_IQ3_S) gsrc = iq3s_grid;
        else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) gsrc = iq3xxs_grid;
        else if constexpr (GTYPE == GGML_TYPE_IQ1_S || GTYPE == GGML_TYPE_IQ1_M) gsrc = iq1s_grid_gpu;
        constexpr int N4 = TBL_U32 / 4;
        uint4* s4 = reinterpret_cast<uint4*>(s_tbl);
        const uint4* g4 = reinterpret_cast<const uint4*>(gsrc);
        for (int i = threadIdx.x; i < N4; i += blockDim.x) s4[i] = g4[i];
        __syncthreads();
    }

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 5;
        int tile64  = work & 31;
        int exp_id  = active_exps[act_idx];
        int start   = exp_offsets[exp_id];
        int cnt     = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;

        const uint8_t* base = exp_ptrs[exp_id] + dn_off;
        int r0 = tile64 * 64 + wid * 16 + gid;
        int r1 = r0 + 8;
        int st0 = (tile64 * 4 + wid) * 2;

        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) {
                int pos = start + chunk + tid;
                int tok = sorted_tok[pos], sl = sorted_slot[pos];
                s_tok[tid]  = tok;
                s_slot[tid] = sl;
                s_tw[tid]   = topk_w[(size_t)tok * TOP_K + sl];
            }
            __syncthreads();

            const block_q8_1* xg = inter_q8 + (size_t)(start + chunk + min(gid, m - 1)) * 16;
            const block_q8_1* x0 = inter_q8 + (size_t)(start + chunk + min(t0,  m - 1)) * 16;
            const block_q8_1* x1 = inter_q8 + (size_t)(start + chunk + min(t1,  m - 1)) * 16;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kbx = 0; kbx < 2; ++kbx) {
                stile_kbx_mma_1x8<GTYPE>(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, s_tbl, acc);
            }

            if (t0 < m) {
                size_t out_base = ((size_t)s_tok[t0] * TOP_K + s_slot[t0]) * HIDDEN_SIZE;
                float tw = s_tw[t0];
                moe_part8[out_base + r0] = acc[0] * tw;
                moe_part8[out_base + r1] = acc[2] * tw;
            }
            if (t1 < m) {
                size_t out_base = ((size_t)s_tok[t1] * TOP_K + s_slot[t1]) * HIDDEN_SIZE;
                float tw = s_tw[t1];
                moe_part8[out_base + r0] = acc[1] * tw;
                moe_part8[out_base + r1] = acc[3] * tw;
            }
            __syncthreads();
        }
    }
}

// 5.6 Wave 6 Coalesced Super-Tile 64-Token Prefill MoE Gate+Up & Down (IQ4_XS + Q4_K!)
template<int GTYPE>
__global__ void __launch_bounds__(256, 2) k_moe_gu_silu_s8tc_pf_stile(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off
) {
    int n_tiles = n_tiles_ptr[0];
    int blk     = blockIdx.y;
    int tid     = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid     = lane >> 2, gth = lane & 3;
    int rt      = wid & 1;
    int bt_w    = wid >> 1;
    int tb0     = bt_w * 16;

    __shared__ int   sXq[64][65];
    __shared__ half2 sXds[64][9];
    __shared__ int   s_tok[64];

    for (int tidx = blockIdx.x; tidx < n_tiles; tidx += gridDim.x) {
        int exp_id = tile_exp[tidx];
        int start  = tile_start[tidx];
        int m      = tile_cnt[tidx];
        if (m <= 0) continue;

        if (tid < m) s_tok[tid] = sorted_tok[start + tid];
        __syncthreads();

        const uint8_t* base_g = exp_ptrs[exp_id];
        const uint8_t* base_u = base_g + up_off;
        int st0 = (blk * 2 + rt) * 8;

        bool do0 = (tb0 < m), do1 = (tb0 + 8 < m);
        float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
        float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;

        for (int kbx = 0; kbx < 8; ++kbx) {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int idx = tid + rep * 256;
                int t   = idx >> 3;
                int s8  = idx & 7;
                int off = s8 * 8;
                if (t < m) {
                    const block_q8_1* bx = x_q8 + (size_t)s_tok[t] * 64 + kbx * 8 + s8;
                    const int* q = reinterpret_cast<const int*>(bx->qs);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sXq[t][off + j] = q[j];
                    sXds[t][s8] = bx->ds;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sXq[t][off + j] = 0;
                    sXds[t][s8] = __floats2half2_rn(0.0f, 0.0f);
                }
            }
            __syncthreads();

            if (do0 || do1) {
                stile_kbx_mma_2x8_smem<GTYPE>(base_g, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
                stile_kbx_mma_2x8_smem<GTYPE>(base_u, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    au00,au01,au02,au03, au10,au11,au12,au13);
            }
            __syncthreads();
        }

        float* s_rg = reinterpret_cast<float*>(sXq);
        float* s_ru = s_rg + 64 * 32;
        int r0 = rt * 16 + gid, r1 = r0 + 8;
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        if (do0) {
            s_rg[t0 * 32 + r0] = ag00; s_rg[t1 * 32 + r0] = ag01;
            s_rg[t0 * 32 + r1] = ag02; s_rg[t1 * 32 + r1] = ag03;
            s_ru[t0 * 32 + r0] = au00; s_ru[t1 * 32 + r0] = au01;
            s_ru[t0 * 32 + r1] = au02; s_ru[t1 * 32 + r1] = au03;
        }
        if (do1) {
            s_rg[(t0 + 8) * 32 + r0] = ag10; s_rg[(t1 + 8) * 32 + r0] = ag11;
            s_rg[(t0 + 8) * 32 + r1] = ag12; s_rg[(t1 + 8) * 32 + r1] = ag13;
            s_ru[(t0 + 8) * 32 + r0] = au10; s_ru[(t1 + 8) * 32 + r0] = au11;
            s_ru[(t0 + 8) * 32 + r1] = au12; s_ru[(t1 + 8) * 32 + r1] = au13;
        }
        __syncthreads();

        for (int t = wid; t < m; t += 8) {
            float g = s_rg[t * 32 + lane];
            float u = s_ru[t * 32 + lane];
            float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
            float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
            int sq = __reduce_add_sync(0xFFFFFFFFu, q);
            block_q8_1* dst = inter_q8 + (size_t)(start + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
        __syncthreads();
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(256, 2) k_moe_down_s8tc_pf_stile(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_off
) {
    int n_tiles = n_tiles_ptr[0];
    int blk     = blockIdx.y;
    int tid     = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid     = lane >> 2, gth = lane & 3;
    int rt      = wid & 1;
    int bt_w    = wid >> 1;
    int tb0     = bt_w * 16;

    __shared__ int   sXq[64][65];
    __shared__ half2 sXds[64][9];

    for (int tidx = blockIdx.x; tidx < n_tiles; tidx += gridDim.x) {
        int exp_id = tile_exp[tidx];
        int start  = tile_start[tidx];
        int m      = tile_cnt[tidx];
        if (m <= 0) continue;

        const uint8_t* base = exp_ptrs[exp_id] + dn_off;
        int st0 = (blk * 2 + rt) * 2;

        bool do0 = (tb0 < m), do1 = (tb0 + 8 < m);
        float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;

        for (int kbx = 0; kbx < 2; ++kbx) {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int idx = tid + rep * 256;
                int t   = idx >> 3;
                int s8  = idx & 7;
                int off = s8 * 8;
                if (t < m) {
                    const block_q8_1* bx = inter_q8 + (size_t)(start + t) * 16 + kbx * 8 + s8;
                    const int* q = reinterpret_cast<const int*>(bx->qs);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sXq[t][off + j] = q[j];
                    sXds[t][s8] = bx->ds;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sXq[t][off + j] = 0;
                    sXds[t][s8] = __floats2half2_rn(0.0f, 0.0f);
                }
            }
            __syncthreads();

            if (do0 || do1) {
                stile_kbx_mma_2x8_smem<GTYPE>(base, st0 + kbx, lane, gid, gth, tb0, do0, do1, sXq, sXds,
                    a00,a01,a02,a03, a10,a11,a12,a13);
            }
            __syncthreads();
        }

        float* s_r = reinterpret_cast<float*>(sXq);
        int r0 = rt * 16 + gid, r1 = r0 + 8;
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        if (do0) {
            s_r[t0 * 32 + r0] = a00; s_r[t1 * 32 + r0] = a01;
            s_r[t0 * 32 + r1] = a02; s_r[t1 * 32 + r1] = a03;
        }
        if (do1) {
            s_r[(t0 + 8) * 32 + r0] = a10; s_r[(t1 + 8) * 32 + r0] = a11;
            s_r[(t0 + 8) * 32 + r1] = a12; s_r[(t1 + 8) * 32 + r1] = a13;
        }
        __syncthreads();

        for (int t = wid; t < m; t += 8) {
            int pos = start + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] =
                s_r[t * 32 + lane] * topk_w[(size_t)tok * 8 + slot];
        }
        __syncthreads();
    }
}


template<int GTYPE>
__global__ void __launch_bounds__(256, 3) k_moe_gu_silu_s8tc_pf_stile4(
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
    size_t up_off
) {
    int n_tiles = n_tiles_ptr[0];
    if (blockIdx.y >= (unsigned)n_tiles) return;
    extern __shared__ uint32_t s_grid_dyn[];
    {
        const uint32_t* gsrc = nullptr; int gn = 0;
        if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) { gsrc = reinterpret_cast<const uint32_t*>(iq3xxs_grid); gn = 256; }
        else if constexpr (GTYPE == GGML_TYPE_IQ3_S) { gsrc = reinterpret_cast<const uint32_t*>(iq3s_grid); gn = 512; }
        else if constexpr (GTYPE == GGML_TYPE_IQ2_S) { gsrc = reinterpret_cast<const uint32_t*>(iq2s_grid); gn = 2048; }
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) { gsrc = reinterpret_cast<const uint32_t*>(iq2xs_grid); gn = 1024; }
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) { gsrc = reinterpret_cast<const uint32_t*>(iq2xxs_grid); gn = 512; }
        else if constexpr (GTYPE == GGML_TYPE_IQ1_S || GTYPE == GGML_TYPE_IQ1_M) { gsrc = reinterpret_cast<const uint32_t*>(iq1s_grid_gpu); gn = 2048; }
        if (gn > 0) {
            for (int i = (int)threadIdx.x; i < gn; i += 256) s_grid_dyn[i] = gsrc[i];
            __syncthreads();
        }
    }

    int blk_pair = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int sub  = wid >> 2;     // 0/1: two 32-column blocks share the staged X tile
    int lwid = wid & 3;
    int rt   = lwid & 1;     // 16-row half of the 32-row block
    int mat  = lwid >> 1;    // 0=gate, 1=up
    int blk  = blk_pair * 2 + sub;

    __shared__ __align__(16) int sXq[64][68];
    using XdsT = typename stile_xds_t<GTYPE>::type;
    __shared__ __align__(16) XdsT sXds[8][64];

    for (int tidx = blockIdx.y; tidx < n_tiles; tidx += gridDim.y) {
        int exp_id = tile_exp[tidx];
        int start  = tile_start[tidx];
        int m      = tile_cnt[tidx];
        if (m <= 0) continue;

        const uint8_t* base_g = exp_ptrs[exp_id];
        const uint8_t* base_u = base_g + up_off;
        const uint8_t* base_m = mat ? base_u : base_g;
        int st0 = (blk * 2 + rt) * 8;

        float c[8][4] = {};

        for (int kbx = 0; kbx < 8; ++kbx) {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int idx = tid + rep * 256;
                int t   = idx >> 3;
                int s8  = idx & 7;
                int off = s8 * 8;
                if (t < m) {
                    int tok = sorted_tok[start + t];
                    const uint4* src = reinterpret_cast<const uint4*>(x_qs + (size_t)tok * HIDDEN_SIZE + kbx * 256 + s8 * 32);
                    uint4 q0 = src[0], q1 = src[1];
                    reinterpret_cast<uint4*>(&sXq[t][off])[0] = q0;
                    reinterpret_cast<uint4*>(&sXq[t][off])[1] = q1;
                    half2 ds = x_ds[(size_t)tok * 64 + kbx * 8 + s8];
                    if constexpr (GTYPE == GGML_TYPE_Q4_K) sXds[s8][t] = ds;
                    else sXds[s8][t] = __low2float(ds);
                } else {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(&sXq[t][off])[0] = z;
                    reinterpret_cast<uint4*>(&sXq[t][off])[1] = z;
                    if constexpr (GTYPE == GGML_TYPE_Q4_K) sXds[s8][t] = __floats2half2_rn(0.0f, 0.0f);
                    else sXds[s8][t] = 0.0f;
                }
            }
            __syncthreads();

            if (m > 0) {
                if (m > 56)
                    stile_kbx_mma_4x8_smem<GTYPE, 8, true, true>(base_m, st0 + kbx, lane, gid, gth, 0, m, sXq, sXds, c);
                else
                    stile_kbx_mma_4x8_smem<GTYPE, 8, false, true>(base_m, st0 + kbx, lane, gid, gth, 0, m, sXq, sXds, c);
            }
            __syncthreads();
        }

        // Chunked epilogue: both sub-blocks share sXq as 2 x 8 KB scratch
        // (32 tokens x 64 floats each) so all 8 warps work concurrently.
        float* s_sub = reinterpret_cast<float*>(sXq) + sub * 2048;
        float* s_rg = s_sub;
        float* s_ru = s_sub + 1024;
        float* s_rm = mat ? s_ru : s_rg;
        int r0 = rt * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            if (32 * ch >= m) break;
            #pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
                const int g = 4 * ch + gg;
                const int tbase = 8 * g;
                if (tbase >= m) break;
                const int t0 = 8 * gg + 2 * gth, t1 = t0 + 1;
                const int sw = ((t0 >> 1) & 3) << 3;
                s_rm[t0 * 32 + (r0 ^ sw)] = c[g][0]; s_rm[t1 * 32 + (r0 ^ sw)] = c[g][1];
                s_rm[t0 * 32 + (r1 ^ sw)] = c[g][2]; s_rm[t1 * 32 + (r1 ^ sw)] = c[g][3];
            }
            __syncthreads();
            int lim = min(32, m - 32 * ch);
            for (int tl = lwid; tl < lim; tl += 4) {
                int t = 32 * ch + tl;
                int swcol = lane ^ (((tl >> 1) & 3) << 3);
                float g = s_rg[tl * 32 + swcol];
                float u = s_ru[tl * 32 + swcol];
                float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
                int sq = __reduce_add_sync(0xFFFFFFFFu, q);
                int pos_i = start + t;
                inter_qs[(size_t)pos_i * MOE_INTER + blk * 32 + lane] = (int8_t)q;
                if (lane == 0) inter_ds[(size_t)pos_i * 16 + blk] = __floats2half2_rn(d, d * (float)sq);
            }
            __syncthreads();
        }
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(256, 3) k_moe_down_s8tc_pf_stile4(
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
    size_t dn_off
) {
    int n_tiles = n_tiles_ptr[0];
    if (blockIdx.y >= (unsigned)n_tiles) return;
    extern __shared__ uint32_t s_grid_dyn[];
    {
        const uint32_t* gsrc = nullptr; int gn = 0;
        if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) { gsrc = reinterpret_cast<const uint32_t*>(iq3xxs_grid); gn = 256; }
        else if constexpr (GTYPE == GGML_TYPE_IQ3_S) { gsrc = reinterpret_cast<const uint32_t*>(iq3s_grid); gn = 512; }
        else if constexpr (GTYPE == GGML_TYPE_IQ2_S) { gsrc = reinterpret_cast<const uint32_t*>(iq2s_grid); gn = 2048; }
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) { gsrc = reinterpret_cast<const uint32_t*>(iq2xs_grid); gn = 1024; }
        else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) { gsrc = reinterpret_cast<const uint32_t*>(iq2xxs_grid); gn = 512; }
        else if constexpr (GTYPE == GGML_TYPE_IQ1_S || GTYPE == GGML_TYPE_IQ1_M) { gsrc = reinterpret_cast<const uint32_t*>(iq1s_grid_gpu); gn = 2048; }
        if (gn > 0) {
            for (int i = (int)threadIdx.x; i < gn; i += 256) s_grid_dyn[i] = gsrc[i];
            __syncthreads();
        }
    }

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int sub  = wid >> 2;     // 0/1: two 64-row blocks share the staged X tile
    int lwid = wid & 3;
    int rt   = lwid;         // 4x16 row quarters => 64 output rows per sub-block
    int blk  = blockIdx.x * 2 + sub;

    __shared__ __align__(16) int sXq[64][68];
    using XdsT = typename stile_xds_t<GTYPE>::type;
    __shared__ __align__(16) XdsT sXds[8][64];

    for (int tidx = blockIdx.y; tidx < n_tiles; tidx += gridDim.y) {
        int exp_id = tile_exp[tidx];
        int start  = tile_start[tidx];
        int m      = tile_cnt[tidx];
        if (m <= 0) continue;

        const uint8_t* base = exp_ptrs[exp_id] + dn_off;
        int st0 = (blk * 4 + rt) * 2;

        float c[8][4] = {};

        for (int kbx = 0; kbx < 2; ++kbx) {
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int idx = tid + rep * 256;
                int t   = idx >> 3;
                int s8  = idx & 7;
                int off = s8 * 8;
                if (t < m) {
                    size_t pos_i = (size_t)(start + t);
                    const uint4* src = reinterpret_cast<const uint4*>(inter_qs + pos_i * MOE_INTER + kbx * 256 + s8 * 32);
                    uint4 q0 = src[0], q1 = src[1];
                    reinterpret_cast<uint4*>(&sXq[t][off])[0] = q0;
                    reinterpret_cast<uint4*>(&sXq[t][off])[1] = q1;
                    half2 ds = inter_ds[pos_i * 16 + kbx * 8 + s8];
                    if constexpr (GTYPE == GGML_TYPE_Q4_K) sXds[s8][t] = ds;
                    else sXds[s8][t] = __low2float(ds);
                } else {
                    uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4*>(&sXq[t][off])[0] = z;
                    reinterpret_cast<uint4*>(&sXq[t][off])[1] = z;
                    if constexpr (GTYPE == GGML_TYPE_Q4_K) sXds[s8][t] = __floats2half2_rn(0.0f, 0.0f);
                    else sXds[s8][t] = 0.0f;
                }
            }
            __syncthreads();

            if (m > 0) {
                if (m > 56)
                    stile_kbx_mma_4x8_smem<GTYPE, 8, true, true>(base, st0 + kbx, lane, gid, gth, 0, m, sXq, sXds, c);
                else
                    stile_kbx_mma_4x8_smem<GTYPE, 8, false, true>(base, st0 + kbx, lane, gid, gth, 0, m, sXq, sXds, c);
            }
            __syncthreads();
        }

        // Chunked epilogue: both sub-blocks share sXq as 2 x 8 KB scratch
        // (32 tokens x 64 floats each) so all 8 warps work concurrently.
        float* s_r = reinterpret_cast<float*>(sXq) + sub * 2048;
        int r0 = rt * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            if (32 * ch >= m) break;
            #pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
                const int g = 4 * ch + gg;
                const int tbase = 8 * g;
                if (tbase >= m) break;
                const int t0 = 8 * gg + 2 * gth, t1 = t0 + 1;
                const int sw = ((t0 >> 1) & 3) << 3;
                s_r[t0 * 64 + (r0 ^ sw)] = c[g][0]; s_r[t1 * 64 + (r0 ^ sw)] = c[g][1];
                s_r[t0 * 64 + (r1 ^ sw)] = c[g][2]; s_r[t1 * 64 + (r1 ^ sw)] = c[g][3];
            }
            __syncthreads();
            int lim = min(32, m - 32 * ch);
            for (int tl = lwid; tl < lim; tl += 4) {
                int t = 32 * ch + tl;
                int pos = start + t;
                int tok = sorted_tok[pos], slot = sorted_slot[pos];
                float tw = topk_w[(size_t)tok * 8 + slot];
                half* dst = reinterpret_cast<half*>(moe_part8) + ((size_t)tok * 8 + slot) * 2048 + blk * 64;
                int swl = lane ^ (((tl >> 1) & 3) << 3);
                dst[lane]      = __float2half(s_r[tl * 64 + swl]        * tw);
                dst[lane + 32] = __float2half(s_r[tl * 64 + (swl + 32)] * tw);
            }
            __syncthreads();
        }
    }
}

// Experimental 128-thread 2-row-group IQ3_S gate/up kernel: each warp computes
// 32 output rows and reuses each x_q8 fragment across both row groups.
__device__ __forceinline__ void iq3s_load_params(
    const s8tc_stile_iq3_s* st, int gid,
    float& d0, float& d1, uint32_t& sc0, uint32_t& sc1)
{
    d0 = __half2float(st->d[gid]);
    d1 = __half2float(st->d[gid + 8]);
    sc0 = st->sc[gid];
    sc1 = st->sc[gid + 8];
}

__device__ __forceinline__ void iq3s_mma_sub8(
    const s8tc_stile_iq3_s* st, float d0, float d1, uint32_t sc0, uint32_t sc1,
    int sub8, int lane, int gid, int gth, int sh_lo, int sh_hi,
    const uint32_t* __restrict__ tbl32, uint32_t xb0, uint32_t xb1,
    float dx0, float dx1, float acc[4])
{
    float dw0 = d0 * (float)(1 + 2 * (int)((sc0 >> (sub8 * 4)) & 0x0Fu));
    float dw1 = d1 * (float)(1 + 2 * (int)((sc1 >> (sub8 * 4)) & 0x0Fu));
    uint32_t qh0 = (uint32_t)st->qh[sub8][gid], qh1 = (uint32_t)st->qh[sub8][gid + 8];
    uint32_t sg0 = st->signs[sub8][gid], sg1 = st->signs[sub8][gid + 8];
    uint32_t qw  = st->q[sub8][lane];
    int sa0 = iq_expand_sign4(sg0, sh_lo);
    int sa2 = iq_expand_sign4(sg0, sh_hi);
    int sa1 = iq_expand_sign4(sg1, sh_lo);
    int sa3 = iq_expand_sign4(sg1, sh_hi);
    uint32_t a0 = iq_sign4_apply((uint32_t)(tbl32[((qw      ) & 0xFFu) | (((qh0 >>  gth     ) & 1u) << 8)]), (uint32_t)sa0);
    uint32_t a2 = iq_sign4_apply((uint32_t)(tbl32[((qw >>  8) & 0xFFu) | (((qh0 >> (gth + 4)) & 1u) << 8)]), (uint32_t)sa2);
    uint32_t a1 = iq_sign4_apply((uint32_t)(tbl32[((qw >> 16) & 0xFFu) | (((qh1 >>  gth     ) & 1u) << 8)]), (uint32_t)sa1);
    uint32_t a3 = iq_sign4_apply((uint32_t)(tbl32[((qw >> 24) & 0xFFu) | (((qh1 >> (gth + 4)) & 1u) << 8)]), (uint32_t)sa3);
    int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
    mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
    acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
    acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
    acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
    acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
}

__global__ void __launch_bounds__(128, 4) k_moe_gu_silu_s8tc_stile_iq3s_r2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off
) {
    int n_act = n_active_ptr[0];
    int total_work = n_act * 16;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int wid_gu = wid & 1;
    int wid_k  = wid >> 1;
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;

    __shared__ int   s_tok[8];
    __shared__ float s_g[2][8][32];
    __shared__ float s_u[2][8][32];
    __shared__ uint32_t s_tbl[512];
    for (int i = tid; i < 512; i += 128) s_tbl[i] = iq3s_grid[i];
    __syncthreads();

    int sh_lo = gth * 4, sh_hi = 16 + gth * 4;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 4;
        int blk     = work & 15;
        int exp_id  = active_exps[act_idx];
        int start   = exp_offsets[exp_id];
        int cnt     = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;
        const uint8_t* base = exp_ptrs[exp_id] + (wid_gu ? up_off : 0);
        int st0 = (blk * 2 + 0) * 8;
        int st1 = (blk * 2 + 1) * 8;
        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) s_tok[tid] = sorted_tok[start + chunk + tid];
            __syncthreads();
            int tok_g = (gid < m) ? s_tok[gid] : 0;
            int tok_0 = (t0  < m) ? s_tok[t0]  : 0;
            int tok_1 = (t1  < m) ? s_tok[t1]  : 0;
            const block_q8_1* xg = x_q8 + (size_t)tok_g * 64;
            const block_q8_1* x0 = x_q8 + (size_t)tok_0 * 64;
            const block_q8_1* x1 = x_q8 + (size_t)tok_1 * 64;
            float accA[4] = {0,0,0,0}, accB[4] = {0,0,0,0};
            int kbx0 = wid_k * 4;
            #pragma unroll 1
            for (int ki = 0; ki < 4; ++ki) {
                int kbx = kbx0 + ki;
                const s8tc_stile_iq3_s* stA = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + (st0 + kbx);
                const s8tc_stile_iq3_s* stB = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + (st1 + kbx);
                float dA0, dA1, dB0, dB1;
                uint32_t scA0, scA1, scB0, scB1;
                iq3s_load_params(stA, gid, dA0, dA1, scA0, scA1);
                iq3s_load_params(stB, gid, dB0, dB1, scB0, scB1);
                #pragma unroll
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    uint32_t xb0 = 0u, xb1 = 0u;
                    if (gid < m) {
                        const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                        xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
                    }
                    float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
                    float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
                    iq3s_mma_sub8(stA, dA0, dA1, scA0, scA1, sub8, lane, gid, gth, sh_lo, sh_hi, s_tbl, xb0, xb1, dx0, dx1, accA);
                    iq3s_mma_sub8(stB, dB0, dB1, scB0, scB1, sub8, lane, gid, gth, sh_lo, sh_hi, s_tbl, xb0, xb1, dx0, dx1, accB);
                }
            }
            float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
            int lr0 = gid, lr1 = gid + 8, lr2 = gid + 16, lr3 = gid + 24;
            if (t0 < m) { dst_sm[t0][lr0] = accA[0]; dst_sm[t0][lr1] = accA[2]; dst_sm[t0][lr2] = accB[0]; dst_sm[t0][lr3] = accB[2]; }
            if (t1 < m) { dst_sm[t1][lr0] = accA[1]; dst_sm[t1][lr1] = accA[3]; dst_sm[t1][lr2] = accB[1]; dst_sm[t1][lr3] = accB[3]; }
            __syncthreads();
            for (int tq = wid; tq < m; tq += 4) {
                float g = s_g[0][tq][lane] + s_g[1][tq][lane];
                float u = s_u[0][tq][lane] + s_u[1][tq][lane];
                float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
                int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
                block_q8_1* dst = inter_q8 + (size_t)(start + chunk + tq) * 16 + blk;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
            }
            __syncthreads();
        }
    }
}


// ---------------------------------------------------------------------------
// Experimental transformed-layout IQ3_S hot decode kernels (vectorized q4).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void iq3s_hot_kbx_mma(
    const uint8_t* __restrict__ base, int st_idx, int kbx, int m,
    int lane, int gid, int gth, int t0, int t1,
    const block_q8_1* __restrict__ xg, const block_q8_1* __restrict__ x0,
    const block_q8_1* __restrict__ x1, const uint32_t* __restrict__ tbl32,
    float acc[4]
) {
    const s8tc_stile_iq3_s_hot* st = reinterpret_cast<const s8tc_stile_iq3_s_hot*>(base) + st_idx;
    float d0 = __half2float(st->d[gid]), d1 = __half2float(st->d[gid + 8]);
    uint32_t sc0 = st->sc[gid], sc1 = st->sc[gid + 8];
    int sh_lo = gth * 4, sh_hi = 16 + gth * 4;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint4 qv = st->q4[g][lane];
        uint32_t qws[4] = { qv.x, qv.y, qv.z, qv.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sub8 = g * 4 + j;
            int blk_k = kbx * 8 + sub8;
            uint32_t qw = qws[j];
            float dw0 = d0 * (float)(1 + 2 * (int)((sc0 >> (sub8 * 4)) & 0x0Fu));
            float dw1 = d1 * (float)(1 + 2 * (int)((sc1 >> (sub8 * 4)) & 0x0Fu));
            uint32_t qhp = (uint32_t)st->qh2[sub8][gid];
            uint32_t qh0 = qhp & 0xFFu, qh1 = qhp >> 8;
            uint2 sgp = st->signs2[sub8][gid];
            uint32_t sg0 = sgp.x, sg1 = sgp.y;
            int sa0 = iq_expand_sign4(sg0, sh_lo);
            int sa2 = iq_expand_sign4(sg0, sh_hi);
            int sa1 = iq_expand_sign4(sg1, sh_lo);
            int sa3 = iq_expand_sign4(sg1, sh_hi);
            uint32_t a0 = iq_sign4_apply((uint32_t)(tbl32[((qw      ) & 0xFFu) | (((qh0 >>  gth     ) & 1u) << 8)]), (uint32_t)sa0);
            uint32_t a2 = iq_sign4_apply((uint32_t)(tbl32[((qw >>  8) & 0xFFu) | (((qh0 >> (gth + 4)) & 1u) << 8)]), (uint32_t)sa2);
            uint32_t a1 = iq_sign4_apply((uint32_t)(tbl32[((qw >> 16) & 0xFFu) | (((qh1 >>  gth     ) & 1u) << 8)]), (uint32_t)sa1);
            uint32_t a3 = iq_sign4_apply((uint32_t)(tbl32[((qw >> 24) & 0xFFu) | (((qh1 >> (gth + 4)) & 1u) << 8)]), (uint32_t)sa3);
            uint32_t xb0 = 0u, xb1 = 0u;
            if (gid < m) {
                const int* xq = reinterpret_cast<const int*>(xg[blk_k].qs);
                xb0 = (uint32_t)xq[gth]; xb1 = (uint32_t)xq[gth + 4];
            }
            int id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            mma_m16n8k32_s8(id0, id1, id2, id3, a0, a1, a2, a3, xb0, xb1);
            float dx0 = (t0 < m) ? __low2float(x0[blk_k].ds) : 0.0f;
            float dx1 = (t1 < m) ? __low2float(x1[blk_k].ds) : 0.0f;
            acc[0] = fmaf((float)id0, dw0 * dx0, acc[0]);
            acc[1] = fmaf((float)id1, dw0 * dx1, acc[1]);
            acc[2] = fmaf((float)id2, dw1 * dx0, acc[2]);
            acc[3] = fmaf((float)id3, dw1 * dx1, acc[3]);
        }
    }
}

__global__ void __launch_bounds__(256, 3) k_moe_gu_silu_s8tc_stile_iq3s_hot(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t up_off
) {
    int n_act = n_active_ptr[0];
    int total_work = n_act * 16;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int wid_r = wid & 1, wid_gu = (wid >> 1) & 1, wid_k = wid >> 2;
    __shared__ int s_tok[8];
    __shared__ float s_g[2][8][32];
    __shared__ float s_u[2][8][32];
    __shared__ uint32_t s_tbl[512];
    for (int i = tid; i < 512; i += 256) s_tbl[i] = iq3s_grid[i];
    __syncthreads();
    int t0 = 2 * gth, t1 = t0 + 1;
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 4, blk = work & 15;
        int exp_id = active_exps[act_idx];
        int start = exp_offsets[exp_id];
        int cnt = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;
        const uint8_t* base = exp_ptrs[exp_id] + (wid_gu ? up_off : 0);
        int st0 = (blk * 2 + wid_r) * 8;
        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) s_tok[tid] = sorted_tok[start + chunk + tid];
            __syncthreads();
            int tok_g = (gid < m) ? s_tok[gid] : 0;
            int tok_0 = (t0 < m) ? s_tok[t0] : 0;
            int tok_1 = (t1 < m) ? s_tok[t1] : 0;
            const block_q8_1* xg = x_q8 + (size_t)tok_g * 64;
            const block_q8_1* x0 = x_q8 + (size_t)tok_0 * 64;
            const block_q8_1* x1 = x_q8 + (size_t)tok_1 * 64;
            float acc[4] = {0,0,0,0};
            int kbx0 = wid_k * 4;
            #pragma unroll 1
            for (int ki = 0; ki < 4; ++ki) {
                int kbx = kbx0 + ki;
                iq3s_hot_kbx_mma(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, s_tbl, acc);
            }
            float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
            int lr0 = wid_r * 16 + gid, lr1 = lr0 + 8;
            if (t0 < m) { dst_sm[t0][lr0] = acc[0]; dst_sm[t0][lr1] = acc[2]; }
            if (t1 < m) { dst_sm[t1][lr0] = acc[1]; dst_sm[t1][lr1] = acc[3]; }
            __syncthreads();
            if (wid < m) {
                float g = s_g[0][wid][lane] + s_g[1][wid][lane];
                float u = s_u[0][wid][lane] + s_u[1][wid][lane];
                float v = __bfloat162float(__float2bfloat16(silu_bitexact_f32(g) * u));
                float amax = __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(fabsf(v))));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * __fdiv_rn(127.0f, amax)))) : 0;
                int sum_q = __reduce_add_sync(0xFFFFFFFFu, q);
                block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) k_moe_down_s8tc_stile_iq3s_hot(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_off
) {
    int n_act = n_active_ptr[0];
    int total_work = n_act * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, gth = lane & 3;
    int t0 = 2 * gth, t1 = t0 + 1;
    __shared__ int s_tok[8];
    __shared__ int s_slot[8];
    __shared__ float s_tw[8];
    __shared__ uint32_t s_tbl[512];
    for (int i = tid; i < 512; i += 128) s_tbl[i] = iq3s_grid[i];
    __syncthreads();
    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int act_idx = work >> 5, tile64 = work & 31;
        int exp_id = active_exps[act_idx];
        int start = exp_offsets[exp_id];
        int cnt = exp_offsets[exp_id + 1] - start;
        if (cnt <= 0) continue;
        const uint8_t* base = exp_ptrs[exp_id] + dn_off;
        int r0 = tile64 * 64 + wid * 16 + gid, r1 = r0 + 8;
        int st0 = (tile64 * 4 + wid) * 2;
        for (int chunk = 0; chunk < cnt; chunk += 8) {
            int m = min(8, cnt - chunk);
            if (tid < m) {
                int pos = start + chunk + tid;
                int tok = sorted_tok[pos], sl = sorted_slot[pos];
                s_tok[tid] = tok; s_slot[tid] = sl;
                s_tw[tid] = topk_w[(size_t)tok * TOP_K + sl];
            }
            __syncthreads();
            const block_q8_1* xg = inter_q8 + (size_t)(start + chunk + min(gid, m - 1)) * 16;
            const block_q8_1* x0 = inter_q8 + (size_t)(start + chunk + min(t0,  m - 1)) * 16;
            const block_q8_1* x1 = inter_q8 + (size_t)(start + chunk + min(t1,  m - 1)) * 16;
            float acc[4] = {0,0,0,0};
            #pragma unroll
            for (int kbx = 0; kbx < 2; ++kbx)
                iq3s_hot_kbx_mma(base, st0 + kbx, kbx, m, lane, gid, gth, t0, t1, xg, x0, x1, s_tbl, acc);
            if (t0 < m) {
                size_t out_base = ((size_t)s_tok[t0] * TOP_K + s_slot[t0]) * HIDDEN_SIZE;
                float tw = s_tw[t0];
                moe_part8[out_base + r0] = acc[0] * tw;
                moe_part8[out_base + r1] = acc[2] * tw;
            }
            if (t1 < m) {
                size_t out_base = ((size_t)s_tok[t1] * TOP_K + s_slot[t1]) * HIDDEN_SIZE;
                float tw = s_tw[t1];
                moe_part8[out_base + r0] = acc[1] * tw;
                moe_part8[out_base + r1] = acc[3] * tw;
            }
            __syncthreads();
        }
    }
}

#define DISPATCH_MOE_STILE_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_IQ4_XS:  MACRO_CALL(GGML_TYPE_IQ4_XS);  break; \
        case GGML_TYPE_Q4_K:    MACRO_CALL(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_IQ3_XXS: MACRO_CALL(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_IQ3_S:   MACRO_CALL(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ2_S:   MACRO_CALL(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  MACRO_CALL(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: MACRO_CALL(GGML_TYPE_IQ2_XXS); break; \
        default: break; \
    }

} // namespace q4iq
