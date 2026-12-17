#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Fallback so this header also builds standalone; engine.cu / engine_iq.cu define
// CUDA_CHECK before including it and the real macro wins there.
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)
#endif

namespace q4iq {

// ============================================================================
// Fast zero-copy CSV int64 parser (std::from_chars) + IEEE CRC32 for GEN_D IPC
// ============================================================================
static inline std::vector<int64_t> parse_i64_csv_fast(const char* p, size_t len) {
    std::vector<int64_t> v;
    if (!p || len == 0) return v;
    v.reserve(len / 5 + 8);
    const char* cur = p;
    const char* end = p + len;
    while (cur < end) {
        while (cur < end && (*cur == ',' || *cur == ' ' || *cur == '\t')) ++cur;
        if (cur >= end) break;
        const char* tok_end = cur;
        while (tok_end < end && *tok_end != ',') ++tok_end;
        int64_t val = 0;
        auto res = std::from_chars(cur, tok_end, val);
        if (res.ec == std::errc{}) {
            v.push_back(val);
        }
        cur = (tok_end < end) ? (tok_end + 1) : end;
    }
    return v;
}

static inline std::vector<int64_t> parse_i64_csv_fast(const std::string& s) {
    return parse_i64_csv_fast(s.data(), s.size());
}

// Standard IEEE 802.3 CRC32 over little-endian int64_t token bytes (matches Python zlib.crc32(array('q', ids))).
static inline uint32_t crc32_i64_prefix(const int64_t* ids, size_t n) {
    static uint32_t table[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        inited = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(ids);
    const size_t nbytes = n * sizeof(int64_t);
    for (size_t i = 0; i < nbytes; ++i) {
        crc = table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

// ============================================================================
// Hybrid Prefix Cache for Qwen4-35B-A3B (30x GDN + PLE + 10x QSA tail + DF2)
// Shared cleanly by both engine_iq.cu (GdnConvT=float, ~73.0 MiB/slot) and
// Blackwell engine.cu (GdnConvT=__nv_bfloat16, ~71.6 MiB/slot).
//
// Checkpoints are strictly 64-token aligned (pos % 64 == 0), matching QSA's
// compress_ratio=4 and GDN Chunk-64 WY. All QSA KV for tokens [0..pos-1] stays
// valid in-place in VRAM; only GDN/PLE/indexer/DFlash state is copied out.
// ============================================================================
template<
    typename GdnConvT = float,
    int GDN_CONV_D    = 8192,
    int HC_D          = 8192,
    int NUM_QSA       = 10,
    int DF_WIN        = 2048,
    int DF_LAYERS     = 5
>
struct HybridPrefixCacheT {
    static constexpr size_t GDN_STATE_BYTES = 32ULL * 128 * 128 * sizeof(float);              // 2 MiB
    static constexpr size_t GDN_CONV_BYTES  = 3ULL * (size_t)GDN_CONV_D * sizeof(GdnConvT);   // 96 KiB (f32) / 48 KiB (bf16)
    static constexpr size_t PLE_CONV_BYTES  = 9ULL * (size_t)HC_D * sizeof(__nv_bfloat16);    // 144 KiB
    static constexpr size_t PLE_PREV_BYTES  = 2ULL * sizeof(int64_t);                         // 16 B
    static constexpr size_t IDX_TAIL_BYTES  = 3ULL * 128 * sizeof(__nv_bfloat16);             // 768 B
    static constexpr size_t DF_KV_BYTES     = (size_t)DF_WIN * 2 * 128 * sizeof(__nv_bfloat16); // 1 MiB

    struct Slot {
        int pos = 0; // token count captured (always > 0 and pos % 64 == 0 when valid)
        uint64_t stamp = 0;
        std::vector<int64_t> prefix_ids;
        uint8_t* h_blob = nullptr;
        size_t blob_bytes = 0;
        bool has_df = false;

        // Offsets inside h_blob
        size_t off_gdn_state = 0;
        size_t off_gdn_conv  = 0;
        size_t off_ple_conv  = 0;
        size_t off_ple_prev  = 0;
        size_t off_idx_tail  = 0;
        size_t off_df_k      = 0;
        size_t off_df_v      = 0;
    };

    // Invariant: every valid slot's prefix_ids is a prefix of the tokens
    // currently resident in KV. A miss/reset invalidates all slots, a hit
    // invalidates slots deeper than the restored pos, and only prefill
    // saves new slots -- so matching compares slot.prefix_ids to the new
    // ids alone, with no separate live-token tracking.
    std::vector<Slot> slots;
    uint64_t clock_tick = 0;
    bool enabled = false;

    // Optional single-slot device mirror of the most recently saved checkpoint.
    // Avoids the ~73 MiB pinned H2D restore on the next cached turn; the host
    // blob is flushed lazily on a side stream so it never blocks prompt TTFT.
    bool gpu_mirror_enabled = false;
    uint8_t* d_mirror = nullptr;
    size_t d_mirror_bytes = 0;
    int mirror_slot = -1;
    bool host_dirty = false;
    bool host_flush_pending = false;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t ev_mirror_ready = nullptr;
    cudaEvent_t ev_host_flush = nullptr;

    void enable_gpu_mirror() { gpu_mirror_enabled = true; }

    static size_t align64(size_t n) { return (n + 63ULL) & ~63ULL; }

    void init(int num_slots, bool with_dflash) {
        destroy();
        if (num_slots <= 0) {
            enabled = false;
            return;
        }
        slots.resize(num_slots);
        for (int i = 0; i < num_slots; ++i) {
            Slot& s = slots[i];
            s.has_df = with_dflash;
            size_t cur = 0;
            s.off_gdn_state = cur; cur += align64(30ULL * GDN_STATE_BYTES);
            s.off_gdn_conv  = cur; cur += align64(30ULL * GDN_CONV_BYTES);
            s.off_ple_conv  = cur; cur += align64(PLE_CONV_BYTES);
            s.off_ple_prev  = cur; cur += align64(PLE_PREV_BYTES);
            s.off_idx_tail  = cur; cur += align64((size_t)NUM_QSA * IDX_TAIL_BYTES);
            if (with_dflash) {
                s.off_df_k = cur; cur += align64((size_t)DF_LAYERS * DF_KV_BYTES);
                s.off_df_v = cur; cur += align64((size_t)DF_LAYERS * DF_KV_BYTES);
            }
            s.blob_bytes = cur;
            cudaError_t rc = cudaHostAlloc(&s.h_blob, s.blob_bytes, cudaHostAllocDefault);
            if (rc != cudaSuccess) {
                cudaGetLastError();
                fprintf(stderr, "WARNING: HybridPrefixCache failed to allocate %.1f MiB pinned RAM for slot %d; truncating to %d slots.\n",
                        (double)s.blob_bytes / (1024.0 * 1024.0), i, i);
                slots.resize(i);
                break;
            }
        }
        enabled = !slots.empty();
        if (enabled) {
            double mb_each = (double)slots[0].blob_bytes / (1024.0 * 1024.0);
            fprintf(stderr, "HybridPrefixCache initialized: %zu slots x %.1f MiB = %.1f MiB pinned RAM\n",
                   slots.size(), mb_each, mb_each * (double)slots.size());
        }
        if (enabled && gpu_mirror_enabled) {
            size_t bytes = slots[0].blob_bytes;
            if (cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_mirror_ready, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&ev_host_flush, cudaEventDisableTiming) == cudaSuccess &&
                cudaMalloc(&d_mirror, bytes) == cudaSuccess) {
                d_mirror_bytes = bytes;
                fprintf(stderr, "HybridPrefixCache GPU mirror: %.1f MiB VRAM (latest-slot D2D restore)\n",
                        (double)bytes / (1024.0 * 1024.0));
            } else {
                cudaGetLastError();
                if (ev_host_flush) { cudaEventDestroy(ev_host_flush); ev_host_flush = nullptr; }
                if (ev_mirror_ready) { cudaEventDestroy(ev_mirror_ready); ev_mirror_ready = nullptr; }
                if (d2h_stream) { cudaStreamDestroy(d2h_stream); d2h_stream = nullptr; }
                if (d_mirror) { cudaFree(d_mirror); d_mirror = nullptr; }
                d_mirror_bytes = 0;
            }
        }
    }

    void destroy() {
        if (d2h_stream && host_flush_pending) {
            cudaStreamSynchronize(d2h_stream);
        }
        host_flush_pending = false;
        host_dirty = false;
        mirror_slot = -1;
        if (d_mirror) { cudaFree(d_mirror); d_mirror = nullptr; d_mirror_bytes = 0; }
        if (ev_host_flush) { cudaEventDestroy(ev_host_flush); ev_host_flush = nullptr; }
        if (ev_mirror_ready) { cudaEventDestroy(ev_mirror_ready); ev_mirror_ready = nullptr; }
        if (d2h_stream) { cudaStreamDestroy(d2h_stream); d2h_stream = nullptr; }
        for (auto& s : slots) {
            if (s.h_blob) {
                cudaError_t rc = cudaFreeHost(s.h_blob);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) cudaGetLastError();
                s.h_blob = nullptr;
            }
        }
        slots.clear();
        enabled = false;
    }

    ~HybridPrefixCacheT() { destroy(); }

    void invalidate_all() {
        for (auto& s : slots) {
            s.pos = 0;
            s.prefix_ids.clear();
        }
    }

    // Drop checkpoints deeper than the restored prefix (and anything that
    // diverged from it is already gone via invalidate_all on miss).
    void invalidate_after(int valid_len) {
        for (auto& s : slots) {
            if (s.pos > valid_len) {
                s.pos = 0;
                s.prefix_ids.clear();
            }
        }
    }

    // Find the deepest slot whose prefix_ids exactly match new_ids, with
    // pos < new_ids.size() so at least 1 token remains for prefill.
    int find_best_slot(const std::vector<int64_t>& new_ids, bool need_df = false) const {
        if (!enabled || new_ids.size() <= 64) return -1;
        int best_idx = -1;
        int best_pos = 0;
        for (int i = 0; i < (int)slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.pos <= 0 || (size_t)s.pos >= new_ids.size()) continue;
            if (need_df && !s.has_df) continue;
            if ((int)s.prefix_ids.size() != s.pos) continue;
            if (std::memcmp(s.prefix_ids.data(), new_ids.data(), (size_t)s.pos * sizeof(int64_t)) == 0) {
                if (s.pos > best_pos) {
                    best_pos = s.pos;
                    best_idx = i;
                }
            }
        }
        return best_idx;
    }

    int choose_victim_slot(int pos) const {
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == pos) return i;
        }
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (slots[i].pos == 0) return i;
        }
        int victim = 0;
        uint64_t min_stamp = slots[0].stamp;
        for (int i = 1; i < (int)slots.size(); ++i) {
            if (slots[i].stamp < min_stamp) {
                min_stamp = slots[i].stamp;
                victim = i;
            }
        }
        return victim;
    }

    void copy_live_to_blob(
        uint8_t* blob,
        float* const* d_gdn_state,
        GdnConvT* const* d_gdn_conv_state,
        const __nv_bfloat16* d_ple_conv_state,
        const int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool copy_df,
        cudaStream_t stream,
        cudaMemcpyKind kind
    ) const {
        const Slot& L = slots[0];
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(blob + L.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            d_gdn_state[i], GDN_STATE_BYTES, kind, stream));
            CUDA_CHECK(cudaMemcpyAsync(blob + L.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            d_gdn_conv_state[i], GDN_CONV_BYTES, kind, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(blob + L.off_ple_conv, d_ple_conv_state, PLE_CONV_BYTES, kind, stream));
        CUDA_CHECK(cudaMemcpyAsync(blob + L.off_ple_prev, d_ple_prev, PLE_PREV_BYTES, kind, stream));
        if (d_idx_tail) {
            for (int q = 0; q < NUM_QSA; ++q) {
                if (d_idx_tail[q]) {
                    CUDA_CHECK(cudaMemcpyAsync(blob + L.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                                    d_idx_tail[q], IDX_TAIL_BYTES, kind, stream));
                }
            }
        }
        if (copy_df && d_df_k_cache && d_df_v_cache) {
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(blob + L.off_df_k + (size_t)l * DF_KV_BYTES,
                                    d_df_k_cache[l], DF_KV_BYTES, kind, stream));
                }
                if (d_df_v_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(blob + L.off_df_v + (size_t)l * DF_KV_BYTES,
                                    d_df_v_cache[l], DF_KV_BYTES, kind, stream));
                }
            }
        }
    }

    void copy_blob_to_live(
        const uint8_t* blob,
        float* const* d_gdn_state,
        GdnConvT* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool copy_df,
        cudaStream_t stream,
        cudaMemcpyKind kind
    ) const {
        const Slot& L = slots[0];
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], blob + L.off_gdn_state + (size_t)i * GDN_STATE_BYTES,
                            GDN_STATE_BYTES, kind, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], blob + L.off_gdn_conv + (size_t)i * GDN_CONV_BYTES,
                            GDN_CONV_BYTES, kind, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, blob + L.off_ple_conv, PLE_CONV_BYTES, kind, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, blob + L.off_ple_prev, PLE_PREV_BYTES, kind, stream));
        if (d_idx_tail) {
            for (int q = 0; q < NUM_QSA; ++q) {
                if (d_idx_tail[q]) {
                    CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], blob + L.off_idx_tail + (size_t)q * IDX_TAIL_BYTES,
                                    IDX_TAIL_BYTES, kind, stream));
                }
            }
        }
        if (copy_df && d_df_k_cache && d_df_v_cache) {
            for (int l = 0; l < DF_LAYERS; ++l) {
                if (d_df_k_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], blob + L.off_df_k + (size_t)l * DF_KV_BYTES,
                                    DF_KV_BYTES, kind, stream));
                }
                if (d_df_v_cache[l]) {
                    CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], blob + L.off_df_v + (size_t)l * DF_KV_BYTES,
                                    DF_KV_BYTES, kind, stream));
                }
            }
        }
    }

    void launch_host_flush(const Slot& s) {
        CUDA_CHECK(cudaStreamWaitEvent(d2h_stream, ev_mirror_ready, 0));
        CUDA_CHECK(cudaMemcpyAsync(s.h_blob, d_mirror, s.blob_bytes, cudaMemcpyDeviceToHost, d2h_stream));
        CUDA_CHECK(cudaEventRecord(ev_host_flush, d2h_stream));
        host_flush_pending = true;
    }

    // Start the background pinned-host flush once sampling/TTFT is already complete.
    void kick_host_flush() {
        if (!d_mirror || !host_dirty || host_flush_pending) return;
        if (mirror_slot < 0 || slots[mirror_slot].pos <= 0) { host_dirty = false; return; }
        launch_host_flush(slots[mirror_slot]);
    }

    void save_checkpoint(
        int pos,
        const int64_t* tokens_ptr,
        float* const* d_gdn_state,
        GdnConvT* const* d_gdn_conv_state,
        const __nv_bfloat16* d_ple_conv_state,
        const int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream,
        bool allow_unaligned = false
    ) {
        if (!enabled || pos <= 0 || (!allow_unaligned && (pos & 63) != 0)) return;
        if (d_mirror) {
            if (host_flush_pending) {
                CUDA_CHECK(cudaEventSynchronize(ev_host_flush));
                host_flush_pending = false;
                host_dirty = false;
            }
            if (mirror_slot >= 0 && host_dirty && slots[mirror_slot].pos > 0) {
                launch_host_flush(slots[mirror_slot]);
                CUDA_CHECK(cudaEventSynchronize(ev_host_flush));
                host_flush_pending = false;
            }
            host_dirty = false;
        }
        int idx = choose_victim_slot(pos);
        Slot& s = slots[idx];
        s.pos = pos;
        s.stamp = ++clock_tick;
        s.has_df = has_dflash && (s.off_df_k > 0 || s.off_df_v > 0);
        s.prefix_ids.assign(tokens_ptr, tokens_ptr + pos);

        const bool copy_df = has_dflash && s.has_df;
        if (d_mirror) {
            copy_live_to_blob(d_mirror, d_gdn_state, d_gdn_conv_state, d_ple_conv_state,
                              d_ple_prev, d_idx_tail, d_df_k_cache, d_df_v_cache, copy_df,
                              stream, cudaMemcpyDeviceToDevice);
            mirror_slot = idx;
            host_dirty = true;
            CUDA_CHECK(cudaEventRecord(ev_mirror_ready, stream));
        } else {
            copy_live_to_blob(s.h_blob, d_gdn_state, d_gdn_conv_state, d_ple_conv_state,
                              d_ple_prev, d_idx_tail, d_df_k_cache, d_df_v_cache, copy_df,
                              stream, cudaMemcpyDeviceToHost);
        }
    }

    int restore_checkpoint(
        int slot_idx,
        float* const* d_gdn_state,
        GdnConvT* const* d_gdn_conv_state,
        __nv_bfloat16* d_ple_conv_state,
        int64_t* d_ple_prev,
        __nv_bfloat16* const* d_idx_tail,
        __nv_bfloat16* const* d_df_k_cache,
        __nv_bfloat16* const* d_df_v_cache,
        bool has_dflash,
        cudaStream_t stream
    ) {
        Slot& s = slots[slot_idx];
        s.stamp = ++clock_tick;
        const bool copy_df = has_dflash && s.has_df;
        if (d_mirror && mirror_slot == slot_idx) {
            copy_blob_to_live(d_mirror, d_gdn_state, d_gdn_conv_state, d_ple_conv_state,
                              d_ple_prev, d_idx_tail, d_df_k_cache, d_df_v_cache, copy_df,
                              stream, cudaMemcpyDeviceToDevice);
            return s.pos;
        }
        copy_blob_to_live(s.h_blob, d_gdn_state, d_gdn_conv_state, d_ple_conv_state,
                          d_ple_prev, d_idx_tail, d_df_k_cache, d_df_v_cache, copy_df,
                          stream, cudaMemcpyHostToDevice);
        return s.pos;
    }
};

using HybridPrefixCache = HybridPrefixCacheT<float, 8192, 8192, 10, 2048, 5>;

} // namespace q4iq
