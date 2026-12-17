#pragma once
// Thin host-callable launchers for the hot MoE stile kernels.
// Implementations live in kernels_moe.cu so tuning those kernels does not
// require rebuilding the rest of engine_iq.cu.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include "ggml_iq_common.cuh"

namespace q4iq {

void launch_moe_gu_stile(
    uint32_t gtype, int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const block_q8_1* x_q8,
    block_q8_1* inter_q8, size_t up_off);

void launch_moe_gu_stile_iq3s_r2(
    int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const block_q8_1* x_q8,
    block_q8_1* inter_q8, size_t up_off);

void launch_moe_gu_stile_iq3s_hot(
    int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const block_q8_1* x_q8,
    block_q8_1* inter_q8, size_t up_off);

void launch_moe_down_stile_iq3s_hot(
    int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const int* sorted_slot,
    const float* topk_w, const block_q8_1* inter_q8, float* moe_part8, size_t dn_off);

void launch_moe_down_stile(
    uint32_t gtype, int grid_x, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* active_exps, const int* n_active_ptr,
    const int* exp_offsets, const int* sorted_tok, const int* sorted_slot,
    const float* topk_w, const block_q8_1* inter_q8, float* moe_part8, size_t dn_off);

void launch_moe_gu_pf_stile4(
    uint32_t gtype, int grid_x, int grid_y, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* tile_exp, const int* tile_start,
    const int* tile_cnt, const int* n_tiles_ptr, const int* sorted_tok,
    const int8_t* x_qs, const half2* x_ds, int8_t* inter_qs, half2* inter_ds,
    size_t up_off);

void launch_moe_down_pf_stile4(
    uint32_t gtype, int grid_x, int grid_y, cudaStream_t stream,
    const uint8_t* const* exp_ptrs, const int* tile_exp, const int* tile_start,
    const int* tile_cnt, const int* n_tiles_ptr, const int* sorted_tok,
    const int* sorted_slot, const float* topk_w, const int8_t* inter_qs,
    const half2* inter_ds, float* moe_part8, size_t dn_off);

} // namespace q4iq
