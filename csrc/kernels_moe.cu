// Separate translation unit for the stile MoE kernels (hot decode + prefill).
// Keeps the large MoE template instantiations out of engine_iq.cu so kernel
// tuning only recompiles this object and relinks.
#include <cstdlib>
#define Q4IQ_COMMON_NO_DEVICE_KERNELS
#include "ggml_iq_common.cuh"
#include "kernels_moe_prelude.cuh"
#include "kernels_moe_stile.cuh"
#include "kernels_moe_api.hpp"

namespace q4iq {

#define Q4IQ_MOE_STILE_DISPATCH(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_IQ4_XS:  MACRO_CALL(GGML_TYPE_IQ4_XS);  break; \
        case GGML_TYPE_Q4_K:    MACRO_CALL(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_IQ3_XXS: MACRO_CALL(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_IQ3_S:   MACRO_CALL(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ2_S:   MACRO_CALL(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  MACRO_CALL(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: MACRO_CALL(GGML_TYPE_IQ2_XXS); break; \
        case GGML_TYPE_IQ1_S:   MACRO_CALL(GGML_TYPE_IQ1_S);   break; \
        case GGML_TYPE_IQ1_M:   MACRO_CALL(GGML_TYPE_IQ1_M);   break; \
        default: break; \
    }

void launch_moe_gu_stile(
    uint32_t gtype, int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const block_q8_1* x_q8,
    block_q8_1* inter_q8, size_t up_off)
{
    static const bool use_r2 = []() {
        const char* e = std::getenv("QWEN4_MOE_R2");
        return e && e[0] != '0';
    }();
    if (use_r2 && gtype == GGML_TYPE_IQ3_S && grid_x >= 184 && grid_x <= 230) {
        k_moe_gu_silu_s8tc_stile_iq3s_r2<<<dim3(grid_x), 128, 0, stream>>>(
            exp_ptrs, active_exps, n_active_ptr, exp_offsets, sorted_tok, x_q8, inter_q8, up_off);
        return;
    }
#define CALL(GT) k_moe_gu_silu_s8tc_stile<GT><<<dim3(grid_x), 256, 0, stream>>>( \
    exp_ptrs, active_exps, n_active_ptr, exp_offsets, sorted_tok, x_q8, inter_q8, up_off)
    Q4IQ_MOE_STILE_DISPATCH(gtype, CALL);
#undef CALL
}

void launch_moe_gu_stile_iq3s_r2(
    int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const block_q8_1* x_q8,
    block_q8_1* inter_q8, size_t up_off)
{
    k_moe_gu_silu_s8tc_stile_iq3s_r2<<<dim3(grid_x), 128, 0, stream>>>(
        exp_ptrs, active_exps, n_active_ptr, exp_offsets, sorted_tok, x_q8, inter_q8, up_off);
}

void launch_moe_gu_stile_iq3s_hot(
    int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const block_q8_1* x_q8,
    block_q8_1* inter_q8, size_t up_off)
{
    k_moe_gu_silu_s8tc_stile_iq3s_hot<<<dim3(grid_x), 256, 0, stream>>>(
        exp_ptrs, active_exps, n_active_ptr, exp_offsets, sorted_tok, x_q8, inter_q8, up_off);
}

void launch_moe_down_stile_iq3s_hot(
    int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const int* sorted_slot,
    const float* topk_w, const block_q8_1* inter_q8, float* moe_part8, size_t dn_off)
{
    k_moe_down_s8tc_stile_iq3s_hot<<<dim3(grid_x), 128, 0, stream>>>(
        exp_ptrs, active_exps, n_active_ptr, exp_offsets, sorted_tok, sorted_slot,
        topk_w, inter_q8, moe_part8, dn_off);
}

void launch_moe_down_stile(
    uint32_t gtype, int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const int* sorted_slot,
    const float* topk_w, const block_q8_1* inter_q8, float* moe_part8, size_t dn_off)
{
#define CALL(GT) k_moe_down_s8tc_stile<GT><<<dim3(grid_x), 128, 0, stream>>>( \
    exp_ptrs, active_exps, n_active_ptr, exp_offsets, sorted_tok, sorted_slot, \
    topk_w, inter_q8, moe_part8, dn_off)
    Q4IQ_MOE_STILE_DISPATCH(gtype, CALL);
#undef CALL
}

static void ensure_pf_stile_attrs() {
    static const bool done = []() {
#define Q4IQ_SET_PF_ATTR(GT) do { \
        cudaFuncSetAttribute(q4iq::k_moe_gu_silu_s8tc_pf_stile4<GT>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(q4iq::k_moe_down_s8tc_pf_stile4<GT>,      cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
    } while (0)
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ4_XS);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_Q4_K);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ3_XXS);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ3_S);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ2_S);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ2_XS);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ2_XXS);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ1_S);
        Q4IQ_SET_PF_ATTR(GGML_TYPE_IQ1_M);
#undef Q4IQ_SET_PF_ATTR
        return true;
    }();
    (void)done;
}

void launch_moe_gu_pf_stile4(
    uint32_t gtype, int grid_x, int grid_y, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* tile_exp, const int* tile_start,
    const int* tile_cnt, const int* n_tiles_ptr, const int* sorted_tok,
    const block_q8_1* x_q8, block_q8_1* inter_q8, size_t up_off)
{
    ensure_pf_stile_attrs();
    // The prefill gate/up kernel covers two 32-column blocks per 256-thread
    // block sharing staged X, so its x grid is half the historical 16 blocks.
    int gx = (grid_x + 1) >> 1;
#define CALL(GT) k_moe_gu_silu_s8tc_pf_stile4<GT><<<dim3(gx, grid_y), 256, 0, stream>>>( \
    exp_ptrs, tile_exp, tile_start, tile_cnt, n_tiles_ptr, sorted_tok, x_q8, inter_q8, up_off)
    Q4IQ_MOE_STILE_DISPATCH(gtype, CALL);
#undef CALL
}

void launch_moe_down_pf_stile4(
    uint32_t gtype, int grid_x, int grid_y, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* tile_exp, const int* tile_start,
    const int* tile_cnt, const int* n_tiles_ptr, const int* sorted_tok,
    const int* sorted_slot, const float* topk_w, const block_q8_1* inter_q8,
    float* moe_part8, size_t dn_off)
{
    ensure_pf_stile_attrs();
    // The prefill down kernel covers 128 hidden rows per 256-thread block
    // (two 64-row sub-blocks sharing staged X), so its x grid is a quarter
    // of the historical 64-block grid.
    int gx = (grid_x + 3) >> 2;
#define CALL(GT) k_moe_down_s8tc_pf_stile4<GT><<<dim3(gx, grid_y), 256, 0, stream>>>( \
    exp_ptrs, tile_exp, tile_start, tile_cnt, n_tiles_ptr, sorted_tok, sorted_slot, \
    topk_w, inter_q8, moe_part8, dn_off)
    Q4IQ_MOE_STILE_DISPATCH(gtype, CALL);
#undef CALL
}

#undef Q4IQ_MOE_STILE_DISPATCH

} // namespace q4iq
