// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <atomic>
#include <array>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <future>
#include <charconv>
#include <optional>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define fseeko _fseeki64
#define ftello _ftelli64
struct WinMmapUVA {
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
    void*  view  = nullptr;
    size_t map_len = 0;
    size_t view_delta = 0;
    bool   registered = false;

    WinMmapUVA() = default;
    WinMmapUVA(const WinMmapUVA&) = delete;
    WinMmapUVA& operator=(const WinMmapUVA&) = delete;
    ~WinMmapUVA() { close(); }

    const uint8_t* host_ptr() const {
        return view ? (reinterpret_cast<const uint8_t*>(view) + view_delta) : nullptr;
    }

    void close() {
        if (view) {
            if (registered) {
                cudaError_t rc = cudaHostUnregister(view);
                if (rc != cudaSuccess && rc != cudaErrorCudartUnloading) {
                    cudaGetLastError();
                }
                registered = false;
            }
            UnmapViewOfFile(view);
            view = nullptr;
        }
        map_len = 0;
        view_delta = 0;
        if (hMap) {
            CloseHandle(hMap);
            hMap = nullptr;
        }
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
    }

    // Map [file_off, file_off + nbytes) read-only and pin for zero-copy GPU UVA access.
    // Avoids consuming ~11.5 GiB of Windows pagefile commit charge under WDDM.
    bool open_and_pin(const std::string& path, uint64_t file_off, uint64_t nbytes, const void** out_dev_ptr) {
        close();
        hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { close(); return false; }
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        uint64_t gran = (si.dwAllocationGranularity > 0) ? (uint64_t)si.dwAllocationGranularity : 65536ULL;
        uint64_t aligned_off = (file_off / gran) * gran;
        uint64_t delta = file_off - aligned_off;
        map_len = (size_t)(delta + nbytes);
        view_delta = (size_t)delta;
        view = MapViewOfFile(hMap, FILE_MAP_READ, (DWORD)(aligned_off >> 32), (DWORD)(aligned_off & 0xFFFFFFFFULL), map_len);
        if (!view) { close(); return false; }
        cudaError_t rc = cudaHostRegister(view, map_len, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        registered = true;
        void* dev_base = nullptr;
        rc = cudaHostGetDevicePointer(&dev_base, view, 0);
        if (rc != cudaSuccess) {
            cudaGetLastError();
            close();
            return false;
        }
        *out_dev_ptr = reinterpret_cast<const uint8_t*>(dev_base) + delta;
        return true;
    }
};
#elif defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

static inline void q4_cpu_pause() {
#if defined(_MSC_VER)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

#include "model_format_iq.hpp"
#include "ple_table_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "kernels_moe_api.hpp"
#include "host_wait.hpp"
#include "cpu_moe_iq.hpp"
#include "gguf_trunk.hpp"
#include "sampling.cuh"

// ---------------------------------------------------------------------------------------
// Generation cancellation: the Python server sends SIGUSR1 when the HTTP client disappears
// mid-stream, so the decode loop can break at the next step instead of burning the remaining
// max_new tokens while the single engine lock is held (see tools/serve.py request_cancel()).
#if defined(SIGUSR1)
static volatile std::sig_atomic_t g_q4_cancel_req = 0;
static void q4_on_cancel_signal(int) { g_q4_cancel_req = 1; }
static inline bool q4_cancel_pending() {
    if (g_q4_cancel_req == 0) return false;
    g_q4_cancel_req = 0;
    return true;
}
#endif

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

#include "prefix_cache.cuh"  // after CUDA_CHECK so its memcpys are checked; PR #8/#6 (see header)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Same manifest surface as Q4IQFile, backed by a direct GGUF trunk
// reader (auto-detected by magic). Entry bytes are pack-identical to
// tools/pack_gguf_iq.py output, streamed per tensor / expert slice.
struct TrunkView {
    std::string path;
    bool is_gguf = false;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;
    Q4IQFile q4iq;
    gguf_trunk::TrunkReader gguf;

    static bool has_gguf_magic(const std::string& p) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        char m[4] = {0};
        const size_t n = std::fread(m, 1, 4, f);
        std::fclose(f);
        return n == 4 && std::memcmp(m, "GGUF", 4) == 0;
    }
    void open(const std::string& p) {
        path = p;
        is_gguf = has_gguf_magic(p);
        if (!is_gguf) {
            q4iq.open(p);
            hdr = q4iq.hdr; map = q4iq.map;
            return;
        }
        std::string err;
        if (!gguf.open(p, err)) {
            fprintf(stderr, "ERROR: GGUF trunk load failed: %s\n", err.c_str());
            std::exit(1);
        }
        hdr.magic = Q4IQ_MAGIC; hdr.version = 1;
        hdr.n_tensors = (uint32_t)gguf.entries.size();
        for (const auto& e : gguf.entries) {
            Q4IQTensorEntry te{};
            std::memset(te.name, 0, sizeof(te.name));
            std::snprintf(te.name, sizeof(te.name), "%s", e.name.c_str());
            te.ggml_type = e.ggml_type; te.ndim = e.ndim; te.nbytes = e.nbytes;
            for (int i = 0; i < 4; ++i) te.shape[i] = e.shape[i];
            map[e.name] = te;
        }
        printf("Direct GGUF trunk: %s (%zu packed entries, pack-identical to .q4iq)\n",
               p.c_str(), gguf.entries.size());
    }
    const Q4IQTensorEntry& entry(const std::string& name) const {
        if (!is_gguf) return q4iq.entry(name);
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }
    bool has(const std::string& name) const {
        return is_gguf ? (map.find(name) != map.end()) : q4iq.has(name);
    }
    void read_tensor_host(const std::string& name, void* dst) {
        if (!is_gguf) { q4iq.read_tensor_host(name, dst); return; }
        std::string err;
        if (!gguf.read(name, dst, err)) {
            fprintf(stderr, "ERROR: GGUF read of '%s' failed: %s\n", name.c_str(), err.c_str());
            std::exit(1);
        }
    }
    void close() { q4iq.close(); gguf.close(); }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    const uint8_t** d_exp_ptrs = nullptr; // device array [256] of VRAM/UVA pointers!
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// (GGUF parsing/validation for the external PLE table moved to csrc/ple_table_iq.hpp)

static inline bool cuda_host_alloc_mapped_retry(void** out, size_t bytes) {
    cudaError_t last = cudaSuccess;
    for (int attempt = 0; attempt < 8; ++attempt) {
        last = cudaHostAlloc(out, bytes, cudaHostAllocMapped);
        if (last == cudaSuccess) return true;
        cudaGetLastError();
        if (attempt == 0) {
            fprintf(stderr, "[qwen4_fast_iq] cudaHostAlloc(%.2f GiB) failed: %s; retrying...\n",
                    (double)bytes / 1073741824.0, cudaGetErrorString(last));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(350));
    }
    fprintf(stderr, "[qwen4_fast_iq] cudaHostAlloc(%.2f GiB) failed after retries: %s\n",
            (double)bytes / 1073741824.0, cudaGetErrorString(last));
    return false;
}

static inline bool alloc_numa_interleaved_mapped(uint8_t** out_host, size_t bytes) {
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
#if defined(SYS_mbind)
        unsigned long nodemask = ~0UL;
        (void)syscall(SYS_mbind, p, bytes, 3 /* MPOL_INTERLEAVE */, &nodemask, 64UL, 0U);
#endif
        // Fault pages in parallel across physical CPUs (interleaves across all NUMA nodes even if seccomp blocks mbind!)
        auto pcpus = discover_physical_cpus();
        int n_touch = std::min(4, std::max(1, (int)pcpus.size()));
        const size_t chunk = (bytes + (size_t)n_touch - 1) / (size_t)n_touch;
        std::vector<std::thread> ths;
        for (int ti = 0; ti < n_touch; ++ti) {
            int pin_cpu = pcpus.empty() ? -1 : pcpus[(size_t)ti * pcpus.size() / (size_t)n_touch];
            ths.emplace_back([p, bytes, ti, n_touch, pin_cpu]() {
                if (pin_cpu >= 0) pin_current_thread_cpu(pin_cpu);
                volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(p);
                // Stride by 2 MiB stripes across threads -> 25/25/25/25 NUMA balance!
                const size_t stripe = 2ULL << 20;
                for (size_t base = (size_t)ti * stripe; base < bytes; base += (size_t)n_touch * stripe) {
                    size_t end = std::min(bytes, base + stripe);
                    for (size_t off = base; off < end; off += 4096) vp[off] = 0;
                }
            });
        }
        (void)chunk;
        for (auto& th : ths) th.join();
        if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            *out_host = reinterpret_cast<uint8_t*>(p);
            return true;
        }
        munmap(p, bytes);
    }
#endif
    return cuda_host_alloc_mapped_retry(reinterpret_cast<void**>(out_host), bytes);
}

struct alignas(64) HostPollBuf {
    alignas(64) int64_t draft_block[8];
    TreeSpecIQ tree;
    int verify_len;
    int _pad0;
    alignas(64) int64_t verify_ids[128];
    alignas(64) float topk_v[128 * 64];
    alignas(64) int topk_i[128 * 64];
    alignas(64) volatile uint32_t draft_flag;
    uint32_t _pad1[15];
    alignas(64) volatile uint32_t verify_flag;
    uint32_t _pad2[15];
};

__global__ void k_publish_draft_poll(
    HostPollBuf* __restrict__ p,
    const int64_t* __restrict__ blk,
    const TreeSpecIQ* __restrict__ tree,
    const int* __restrict__ vlen,
    int64_t* __restrict__ tok_ids,
    uint32_t* __restrict__ seq_counter
) {
    int tid = threadIdx.x;
    if (tid < 8) { int64_t v = blk[tid]; p->draft_block[tid] = v; tok_ids[tid] = v; }
    if (tid < (int)(sizeof(TreeSpecIQ) / 4))
        reinterpret_cast<uint32_t*>(&p->tree)[tid] = reinterpret_cast<const uint32_t*>(tree)[tid];
    if (tid == 0) p->verify_len = (vlen != nullptr) ? vlen[0] : 8;
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        uint32_t s = atomicAdd(seq_counter, 1u) + 1u;
        *(volatile uint32_t*)&p->draft_flag = s;
    }
}

__global__ void k_publish_verify_poll(
    HostPollBuf* __restrict__ p,
    const int64_t* __restrict__ ids,
    const float* __restrict__ tv,
    const int* __restrict__ ti,
    int B,
    uint32_t* __restrict__ seq_counter
) {
    int tid = threadIdx.x, nt = blockDim.x;
    for (int i = tid; i < B; i += nt) p->verify_ids[i] = ids[i];
    if (tv != nullptr && ti != nullptr) {
        int n = B * 64;
        for (int i = tid; i < n; i += nt) { p->topk_v[i] = tv[i]; p->topk_i[i] = ti[i]; }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        uint32_t s = atomicAdd(seq_counter, 1u) + 1u;
        *(volatile uint32_t*)&p->verify_flag = s;
    }
}

__global__ void __launch_bounds__(32) k_filter_hot_tiles_iq(
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const uint8_t* __restrict__ in_vram,
    int* __restrict__ hot_exp,
    int* __restrict__ hot_start,
    int* __restrict__ hot_cnt,
    int* __restrict__ hot_n_tiles,
    int* __restrict__ host_hot_cnt,
    uint32_t* __restrict__ host_flag,
    uint32_t seq
) {
    if (threadIdx.x == 0) {
        const int nt = n_tiles_ptr[0];
        int k = 0;
        for (int i = 0; i < nt; ++i) {
            const int e = tile_exp[i];
            if (in_vram[e]) {
                hot_exp[k] = e;
                hot_start[k] = tile_start[i];
                hot_cnt[k] = tile_cnt[i];
                ++k;
            }
        }
        hot_n_tiles[0] = k;
        *host_hot_cnt = k;
        __threadfence_system();
        *(volatile uint32_t*)host_flag = seq;
    }
}

struct ProgCopyOps {
    int n;
    struct Op { const uint8_t* src; uint8_t* dst; unsigned long long bytes; } op[64];
};

__global__ void __launch_bounds__(256) k_prog_stage_copy_ops(ProgCopyOps ops) {
    int oi = blockIdx.y;
    if (oi >= ops.n) return;
    const ProgCopyOps::Op& o = ops.op[oi];
    const size_t n16 = (size_t)(o.bytes >> 4);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const uint4* src = reinterpret_cast<const uint4*>(o.src);
    uint4* dst = reinterpret_cast<uint4*>(o.dst);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride)
        dst[i] = src[i];
    const size_t tail = n16 << 4;
    if (tail < o.bytes && blockIdx.x == 0) {
        const size_t rem = (size_t)(o.bytes - tail);
        if ((size_t)threadIdx.x < rem)
            o.dst[tail + threadIdx.x] = o.src[tail + threadIdx.x];
    }
}

__global__ void __launch_bounds__(256) k_pf_build_groups_iq(
    const int* __restrict__ exp_off,
    const uint8_t* __restrict__ in_vram,
    const int16_t* __restrict__ pred_slot,
    const uint8_t* const* __restrict__ exp_ptrs,
    uint8_t* const* __restrict__ stage_bases,
    size_t bsz_a,
    const uint8_t** __restrict__ stage_ptr_out,
    int* __restrict__ te0, int* __restrict__ ts0, int* __restrict__ tc0, int* __restrict__ n0,
    int* __restrict__ te1, int* __restrict__ ts1, int* __restrict__ tc1, int* __restrict__ n1,
    int* __restrict__ te2, int* __restrict__ ts2, int* __restrict__ tc2, int* __restrict__ n2,
    int* __restrict__ miss_exp, int* __restrict__ miss_slot, int* __restrict__ miss_cnt,
    int* __restrict__ ovf_exp, int* __restrict__ ovf_slot, int* __restrict__ ovf_cnt,
    int32_t* __restrict__ prompt_hits,
    int num_experts,
    int* __restrict__ ovf_safe_out,
    uint32_t* __restrict__ host_flag,
    uint32_t host_flag_seq
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    __shared__ uint8_t s_used[256];
    __shared__ int s_free[256];
    __shared__ int s_hits[256];
    __shared__ int s_nfree[1];
    __shared__ int s_nhits[1];
    __shared__ int s_wsum[8];
    s_used[tid] = 0;
    __syncthreads();

    uint8_t* sbase[8];
    for (int i = 0; i < 8; ++i) sbase[i] = stage_bases[i];

    int e = tid;
    bool valid = (e < num_experts);
    int st = 0, cnt = 0, sl = -1;
    bool active = false, in_v = false, is_hot = false, cflag = false, sl_valid = false;
    if (valid) {
        st = exp_off[e];
        cnt = exp_off[e + 1] - st;
        active = (cnt > 0);
        in_v = (in_vram[e] != 0);
        sl = (int)pred_slot[e];
        sl_valid = (sl >= 0 && sl < 256);
        is_hot = active && (in_v || sl_valid);
        cflag = active && !in_v && !sl_valid;
        if (active) prompt_hits[e] += cnt;
        if (active && !in_v && sl_valid) s_used[sl] = 1;
    }
    __syncthreads();
    if (tid == 0) {
        int nf = 0, nh = 0;
        for (int i = 0; i < 256; ++i) {
            if (!s_used[i]) s_free[nf++] = i;
            else            s_hits[nh++] = i;
        }
        s_nfree[0] = nf;
        s_nhits[0] = nh;
    }
    __syncthreads();
    const int n_free = s_nfree[0];

    auto block_excl_scan = [&](int val, int& total) -> int {
        int x = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int y = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= off) x += y;
        }
        if (lane == 31) s_wsum[wid] = x;
        __syncthreads();
        if (wid == 0) {
            int w = (lane < 8) ? s_wsum[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int y = __shfl_up_sync(0xFFFFFFFFu, w, off);
                if (lane >= off) w += y;
            }
            if (lane < 8) s_wsum[lane] = w;
        }
        __syncthreads();
        int base = (wid > 0) ? s_wsum[wid - 1] : 0;
        total = s_wsum[7];
        int res = base + x - val;
        __syncthreads();
        return res;
    };

    int total_cand = 0;
    int miss_idx = block_excl_scan(cflag ? 1 : 0, total_cand);
    bool is_miss = cflag && (miss_idx < n_free);
    bool is_ovf  = cflag && (miss_idx >= n_free);
    const int n_ovf_total = (total_cand > n_free) ? (total_cand - n_free) : 0;
    const bool ovf_safe = (n_ovf_total > 0 && n_ovf_total <= s_nhits[0]);
    int nt = active ? ((cnt + 63) >> 6) : 0;

    int totalA = 0, totalB = 0, totalC = 0;
    int offA = block_excl_scan(is_hot  ? nt : 0, totalA);
    int offB = block_excl_scan(is_miss ? nt : 0, totalB);
    int offC = block_excl_scan(is_ovf  ? nt : 0, totalC);

    auto stage_ptr = [&](int slot) -> const uint8_t* {
        return sbase[slot >> 5] + (size_t)(slot & 31) * bsz_a;
    };
    if (valid) {
        if (!active) {
            stage_ptr_out[e] = exp_ptrs[e];
        } else if (in_v) {
            stage_ptr_out[e] = exp_ptrs[e];
        } else if (sl_valid) {
            stage_ptr_out[e] = stage_ptr(sl);
        } else if (is_miss) {
            int msl = s_free[miss_idx];
            stage_ptr_out[e] = stage_ptr(msl);
        } else {
            int oi = miss_idx - n_free;
            int osl = ovf_safe ? s_hits[oi] : oi;
            stage_ptr_out[e] = stage_ptr(osl);
        }
        if (is_miss) {
            int msl = s_free[miss_idx];
            miss_exp[miss_idx] = e;
            miss_slot[miss_idx] = msl;
        } else if (is_ovf) {
            int oi = miss_idx - n_free;
            int osl = ovf_safe ? s_hits[oi] : oi;
            ovf_exp[oi] = e;
            ovf_slot[oi] = osl;
        }
        auto add_tiles = [&](int* te, int* ts, int* tc, int base, int& k) {
            for (int q = 0; q < nt; ++q) {
                int idx = base + q;
                te[idx] = e;
                ts[idx] = st + q * 64;
                tc[idx] = (cnt - q * 64 < 64) ? (cnt - q * 64) : 64;
            }
            k += nt;
        };
        if (is_hot)  { int k = 0; add_tiles(te0, ts0, tc0, offA, k); }
        if (is_miss) { int k = 0; add_tiles(te1, ts1, tc1, offB, k); }
        if (is_ovf)  { int k = 0; add_tiles(te2, ts2, tc2, offC, k); }
    }
    if (tid == 0) {
        n0[0] = totalA;
        n1[0] = totalB;
        n2[0] = totalC;
        miss_cnt[0] = (total_cand < n_free) ? total_cand : n_free;
        ovf_cnt[0] = n_ovf_total;
        ovf_safe_out[0] = ovf_safe ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0 && host_flag != nullptr) {
        __threadfence_system();
        *(volatile uint32_t*)host_flag = host_flag_seq;
    }
}

__global__ void __launch_bounds__(32) k_publish_pf_prep_flag(uint32_t* flag, uint32_t seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*)flag = seq;
    }
}

__global__ void k_sec_stamp(unsigned long long* __restrict__ out) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (threadIdx.x == 0) *out = t;
}

// Keep the GPU boosted while long CPU-only init phases (PLE page-cache preload)
// run, so prompt prefill starts at full P0 clocks instead of ramping from idle.
__global__ void __launch_bounds__(256) k_gpu_keepwarm(volatile uint32_t* stop) {
    float x = (float)(threadIdx.x + blockIdx.x * 256) * 1e-4f + 0.5f;
    const float y = 1.0000001f, z = 1e-7f;
    int cnt = 0;
    for (;;) {
        #pragma unroll 8
        for (int i = 0; i < 256; ++i) x = fmaf(x, y, z);
        if (((++cnt) & 127) == 0 && *stop != 0) break;
    }
    if (x == 123456.0f && threadIdx.x == 0) *(volatile uint32_t*)stop = 2;
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
struct Qwen4IQEngine {
    static constexpr int PF_BUFS = 8; // 8 buffers x 32 slots cover all cold experts per layer for prefetch
    cudaStream_t stream      = nullptr;
    cudaStream_t stream_aux  = nullptr;
    cudaStream_t stream_copy = nullptr;
    cudaStream_t stream_adapt = nullptr;
    cudaEvent_t  ev_fork     = nullptr;
    cudaEvent_t  ev_join     = nullptr;
    cudaEvent_t  ev_dma[PF_BUFS]{};
    cudaEvent_t  ev_comp[PF_BUFS]{};
    cudaEvent_t  ev_pf_free = nullptr, ev_pf_B = nullptr,
                 ev_pf_C = nullptr, ev_pf_Bdone = nullptr;
    cudaEvent_t  ev_pf_pref = nullptr, ev_pf_Adone = nullptr;
    static constexpr int PF_PRED_MAX = 256;
    std::vector<std::vector<int>> pf_pred_exp;
    std::vector<int16_t> pf_pred_upload;
    int16_t*     d_pf_pred_slot = nullptr;
    uint8_t*     d_pf_meta = nullptr;
    int*         d_pf_exp_off_dev = nullptr;
    uint8_t**    d_pf_stage_bases = nullptr;
    int*         d_pf_miss_exp = nullptr;
    int*         d_pf_miss_slot = nullptr;
    int*         d_pf_miss_cnt = nullptr;
    int*         d_pf_ovf_exp = nullptr;
    int*         d_pf_ovf_slot = nullptr;
    int*         d_pf_ovf_cnt = nullptr;
    int32_t*     d_pf_prompt_hits_dev = nullptr;
    int32_t*     h_pf_prompt_hits_map = nullptr; // mapped host mirror of per-layer prompt hits
    cudaEvent_t  ev_prog_adapt[NUM_LAYERS]{};
    bool         pf_prog_adapt_chunk = false;
    bool         pf_prog_dirty = false;
    bool         pf_prog_enabled = true;
    int          pf_prog_per_layer = 48;
    int*         h_pf_class_buf = nullptr;
    int*         d_pf_class_buf = nullptr;
    int*         h_pf_miss_exp_pin = nullptr;
    int*         h_pf_miss_slot_pin = nullptr;
    int*         h_pf_ovf_exp_pin = nullptr;
    int*         h_pf_ovf_slot_pin = nullptr;
    int*         h_pf_miss_cnt_pin = nullptr;
    int*         h_pf_ovf_cnt_pin = nullptr;
    int*         h_pf_ovf_safe_pin = nullptr;
    int*         d_pf_ovf_safe_pin = nullptr;
    uint32_t*    h_pf_class_flag = nullptr;
    int*         d_pf_miss_exp_pin = nullptr;
    int*         d_pf_miss_slot_pin = nullptr;
    int*         d_pf_ovf_exp_pin = nullptr;
    int*         d_pf_ovf_slot_pin = nullptr;
    int*         d_pf_miss_cnt_pin = nullptr;
    int*         d_pf_ovf_cnt_pin = nullptr;
    uint32_t*    d_pf_class_flag = nullptr;
    uint32_t     pf_class_seq = 0;
    cudaEvent_t  ev_adapt_dma = nullptr;
    cudaEvent_t  ev_stage_fork = nullptr;
    cudaEvent_t  ev_stage_half = nullptr;
    cudaEvent_t  ev_stage_join = nullptr;
    bool         adapt_dma_pending = false;
    bool         adapt_async_busy = false;
    uint32_t*    h_pf_prep_flag = nullptr;
    uint32_t*    d_pf_prep_flag = nullptr;
    int*         d_pf_exp_off_mapped = nullptr;
    uint32_t     pf_prep_seq = 0;
    int*         d_pf_hot_cnt = nullptr;
    int*         h_pf_hot_cnt = nullptr;
    uint32_t*    d_pf_hot_flag = nullptr;
    uint32_t*    h_pf_hot_flag = nullptr;
    uint32_t     pf_hot_seq = 0;
    uint32_t     pf_hot_expected = 0;
    int*         d_hot_tile_exp = nullptr;
    int*         d_hot_tile_start = nullptr;
    int*         d_hot_tile_cnt = nullptr;
    int*         d_hot_n_tiles = nullptr;
    int*         d_adapt_flags = nullptr;
    int*         d_adapt_progress = nullptr;
    uint64_t*    d_adapt_ctrl = nullptr;
    uint64_t*    h_adapt_ctrl = nullptr;
    uint32_t     adapt_seq = 0;
    int          adapt_bucket_layers = 2;
    int          uva_cold_min = 2;
    int          gpu_cold_pct = 50;
    int          cpu_hot_experts = 0;
    bool         pf_exact_hits_active = false;
    bool         skip_prompt_adapt = false;
    const uint8_t** d_dec_exp_ptrs = nullptr;
    const uint8_t** d_exp_ptr_slab = nullptr;
    int*         d_gpu_cold_ids    = nullptr;
    struct CapBucket { size_t cap = 0; std::vector<int> slots; };
    std::vector<CapBucket> cap_buckets;
    cublasHandle_t cublas_h  = nullptr;
    cublasLtHandle_t cublasLt_h = nullptr;
    struct LtEntry {
        int N = 0, M = 0, K = 0;
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t lW = nullptr, lX = nullptr, lY = nullptr;
        cublasLtMatmulAlgo_t algo{};
        size_t ws = 0;
    };
    std::vector<LtEntry> lt_cache;
    bool matmul_lt_half(int N, int M, int K, const half* W, const half* X, half* Y,
                        half al, half be, cudaStream_t st) {
        if (cublasLt_h == nullptr) return false;
        LtEntry* e = nullptr;
        for (auto& x : lt_cache) {
            if (x.N == N && x.M == M && x.K == K) { e = &x; break; }
        }
        if (e == nullptr) {
            LtEntry ne;
            ne.N = N; ne.M = M; ne.K = K;
            if (cublasLtMatmulDescCreate(&ne.op, CUBLAS_COMPUTE_16F, CUDA_R_16F) != CUBLAS_STATUS_SUCCESS)
                return false;
            cublasOperation_t tr = CUBLAS_OP_T, nn = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(ne.op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr));
            cublasLtMatmulDescSetAttribute(ne.op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn));
            cublasLtMatrixLayoutCreate(&ne.lW, CUDA_R_16F, K, N, K);
            cublasLtMatrixLayoutCreate(&ne.lX, CUDA_R_16F, K, M, K);
            cublasLtMatrixLayoutCreate(&ne.lY, CUDA_R_16F, N, M, N);
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t wsbytes = 4ULL << 20;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsbytes, sizeof(wsbytes));
            std::vector<cublasLtMatmulHeuristicResult_t> res(16);
            int got = 0;
            cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                cublasLt_h, ne.op, ne.lW, ne.lX, ne.lY, ne.lY, pref, 16, res.data(), &got);
            cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || got <= 0) {
                if (ne.op) cublasLtMatmulDescDestroy(ne.op);
                if (ne.lW) cublasLtMatrixLayoutDestroy(ne.lW);
                if (ne.lX) cublasLtMatrixLayoutDestroy(ne.lX);
                if (ne.lY) cublasLtMatrixLayoutDestroy(ne.lY);
                return false;
            }
            int pick = 0;
            if      (N == 12288 && K == 2048) pick = 3;
            else if (N == 264   && K == 8192) pick = 3;
            else if (N == 8192  && K == 2048) pick = 1;
            else if (N == 512   && K == 2048) pick = 6;
            else if (N == 2048  && K == 512)  pick = 2;
            else if (N == 640   && K == 2048) pick = 4;
            else if (N == 2048  && K == 4096) pick = 7;
            if (M >= 4096) {
                if      (N == 12288 && K == 2048) pick = 2;
                else if (N == 264   && K == 8192) pick = 0;
                else if (N == 512   && K == 2048) pick = 7;
                else if (N == 2048  && K == 4096) pick = 5;
            }
            if (pick < 0 || pick >= got) pick = 0;
            // Ensure selected algorithm fits available workspace; fall back to any fitting result.
            if (res[pick].workspaceSize > wsbytes) {
                pick = -1;
                for (int i = 0; i < got; ++i)
                    if (res[i].workspaceSize <= wsbytes) { pick = i; break; }
            }
            if (pick < 0) {
                if (ne.op) cublasLtMatmulDescDestroy(ne.op);
                if (ne.lW) cublasLtMatrixLayoutDestroy(ne.lW);
                if (ne.lX) cublasLtMatrixLayoutDestroy(ne.lX);
                if (ne.lY) cublasLtMatrixLayoutDestroy(ne.lY);
                return false;
            }
            ne.algo = res[pick].algo;
            ne.ws = res[pick].workspaceSize;
            lt_cache.push_back(ne);
            e = &lt_cache.back();
        }
        cublasStatus_t stt = cublasLtMatmul(
            cublasLt_h, e->op, &al, W, e->lW, X, e->lX, &be,
            Y, e->lY, Y, e->lY, &e->algo, d_cublas_ws, e->ws, st);
        return stt == CUBLAS_STATUS_SUCCESS;
    }
    void* d_cublas_ws = nullptr;
    int max_seq = 65536;
    int max_groups = 16384;
    bool qsa_packed_i8_prefill = false;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256;
    int max_verify_T = 8;
    int idx_batch = 64;
    int num_sms = 82;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool force_embed_uva = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    float df_conf_thresh = 0.0f;

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4/8: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (compact ~108 MiB @ 98K vocab!)
    bool     df_lm_q4_compact = false;
    size_t   df_lm_q4_bytes   = 0;
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on <=12GB GPUs)
    uint8_t* d_exp_uva_dev  = nullptr;

    // Wave 9: Hybrid CPU+GPU Co-Execution, Dynamic Adaptive VRAM Expert Cache & DMA-Staged Prefill (<=12GB GPUs!)
    static constexpr int PF_STAGE_CAP = 32;
    static constexpr int PF_TILE_CAP  = 2560;  // covers 16K-token chunks: B/8 + 252 max tiles
    bool     hybrid_offload = false;
    uint8_t* d_phase_union  = nullptr; // Aliased scratch slab for <=16GB GPUs (saves ~380 MiB at pf_chunk=2048!)
    uint8_t* h_exp_all      = nullptr; // Full host pinned copy of all s8tc_stile experts (0 D2H on eviction!)
    const uint8_t* h_exp_host_ptrs[NUM_LAYERS * NUM_EXPERTS]{};
    const uint8_t* h_ptrs_mirror[NUM_LAYERS][NUM_EXPERTS]{};
    uint8_t  h_exp_in_vram[NUM_LAYERS * NUM_EXPERTS]{};
    uint8_t* d_exp_in_vram  = nullptr; // [40 * 256]
    int32_t* d_step_exp_hits= nullptr; // [40 * 256]
    int32_t  h_step_exp_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int32_t  h_pf_prompt_hits[NUM_LAYERS * NUM_EXPERTS]{};
    int      exp_vram_slot[NUM_LAYERS * NUM_EXPERTS]{};
    std::vector<uint32_t> h_prof_cnts; // per-(layer,expert) prompt profile for prefill lookahead
    float    exp_ema[NUM_LAYERS * NUM_EXPERTS]{};
    size_t   exp_blob_size[NUM_LAYERS * NUM_EXPERTS]{};
    std::vector<int>    slot_owner;
    std::vector<size_t> slot_byte_off;
    std::vector<size_t> slot_cap;
    uint8_t*        d_pf_stage[PF_BUFS]{};
    const uint8_t** d_pf_stage_ptrs[PF_BUFS]{};
    const uint8_t** h_pf_stage_ptrs[PF_BUFS]{};
    int*     d_pf_tile_exp[PF_BUFS]{};
    int*     d_pf_tile_start[PF_BUFS]{};
    int*     d_pf_tile_cnt[PF_BUFS]{};
    int*     d_pf_n_tiles[PF_BUFS]{};
    int*     h_pf_exp_off   = nullptr;
    int*     h_pf_hot_buf   = nullptr; // pinned [3 * 1024 + 1] for HOT work-tiles (disjoint from cold double-buf!)
    int*     h_pf_tile_buf[PF_BUFS]{}; // pinned [3 * 1024 + 1] per cold staging buffer
    HybridMoEDoorbell* h_doorbell = nullptr;
    HybridMoEDoorbell* d_doorbell = nullptr;
    uint32_t* d_doorbell_seq     = nullptr;
    uint32_t* d_doorbell_exp_seq = nullptr;
    HybridCpuMoEPool cpu_pool;
    int adapt_step_ctr = 0;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (11.52 GB host pinned RAM)
    uint8_t* h_ple_uva      = nullptr;
    const block_iq4_nl* d_ple_tbl = nullptr;
    // --ple-io direct (Linux O_DIRECT): bounded per-batch staging instead of the 11.5 GiB UVA table
    bool        ple_direct_mode = false;
    bool        ple_preload_on = false;
    PleDirect   ple_direct;
    uint32_t    ple_fmt = PLE_FMT_IQ4_NL;
    uint32_t    ple_row_bytes = 72;
    std::vector<int64_t> h_ple_mult, h_ple_offs, h_ple_vsz;  // host copies of pack hash constants
    uint8_t*    h_ple_stage = nullptr;    // pinned mapped staging [stage_rows, row_bytes]
    void*       d_ple_stage = nullptr;    // UVA device pointer of h_ple_stage
    size_t      ple_stage_rows = 0;
    std::vector<int64_t> ple_row_scratch;
    cudaEvent_t ple_stage_ev = nullptr;
    int64_t     h_ple_prev_cpu[2] = {PLE_EOS_ID, PLE_EOS_ID};  // replica of d_ple_prev for staging
    bool ple_debug = false;
    bool profile_decode = false;
    cudaStream_t stream_commit = nullptr;
    cudaEvent_t ev_df_done = nullptr;
    cudaEvent_t ev_tgt_done = nullptr;
    int64_t* d_commit_tok_ids = nullptr;
    int* d_commit_pos = nullptr;
    int64_t* h_commit_tok_pin = nullptr;
    int* h_commit_pos_pin = nullptr;
    int8_t* h_commit_path_pin = nullptr;
    HostPollBuf* h_poll = nullptr;
    HostPollBuf* d_poll = nullptr;
    uint32_t* d_poll_draft_seq = nullptr;
    uint32_t* d_poll_verify_seq = nullptr;
    bool host_poll_enabled = false;
    int* h_pos_pin = nullptr;
    int* h_df_ctx_len_pin = nullptr;
    int64_t* h_anchor_pin = nullptr;
    bool sec_prof = false;
    bool sec_stamp_mode = false;
    bool sec_stamp_printed = false;
    unsigned long long* d_sec_stamps = nullptr;
    int sec_ev_n = 0;
    std::vector<cudaEvent_t> sec_evs;
    bool prof_prefill = false;
    bool prof_prelude = false;
    bool pf_layer_prof = false;
    int  pf_cur_layer = -1;
    std::vector<cudaEvent_t> pf_evs;
    std::vector<std::string> pf_labels;
    inline void pf_mark(const char* label) {
        if (!prof_prefill || !graphs_captured) return;
        cudaEvent_t e = nullptr;
        cudaEventCreate(&e);
        cudaEventRecord(e, stream);
        pf_evs.push_back(e);
        if (pf_layer_prof && pf_cur_layer >= 0) {
            char buf[96];
            snprintf(buf, sizeof(buf), "%s_L%02d", label, pf_cur_layer);
            pf_labels.emplace_back(buf);
        } else {
            pf_labels.emplace_back(label);
        }
    }
    inline void sec_mark(cudaStream_t st) {
        if (!sec_prof) return;
        if (sec_stamp_mode) {
            if (sec_ev_n < 512) k_sec_stamp<<<1, 1, 0, st>>>(d_sec_stamps + sec_ev_n);
            sec_ev_n++;
        } else if (sec_ev_n < (int)sec_evs.size()) {
            cudaEventRecord(sec_evs[sec_ev_n++], st);
        }
    }
    inline void sec_mark_sub(cudaStream_t st) {
        if (!sec_prof || !sec_stamp_mode) return;
        if (sec_ev_n < 512) k_sec_stamp<<<1, 1, 0, st>>>(d_sec_stamps + sec_ev_n);
        sec_ev_n++;
    }
    double ple_stage_total_ms = 0;
    double pf_prep_sync_ms = 0, pf_prep_build_ms = 0, pf_prep_stage_ms = 0;
    uint64_t ple_stage_calls = 0;
    PleReadStats ple_pf, ple_dec;
    double ple_prefetch_wait_ms = 0, ple_sync_io_ms = 0;
    int ple_prefetch_batches = 0;

    void log_ple_stats() const {
        if (!ple_debug) return;
        auto report = [](const char* phase, const PleReadStats& stats) {
            fprintf(stderr, "[ple-debug] phase=%s rows=%llu hits=%llu hit_pct=%.2f blocks=%llu read_bytes=%llu io_ms=%.3f",
                    phase, (unsigned long long)stats.rows, (unsigned long long)stats.hits,
                    stats.rows ? 100.0 * stats.hits / stats.rows : 0.0,
                    (unsigned long long)stats.blocks, (unsigned long long)stats.bytes, stats.io_ms);
        };
        report("prefill", ple_pf);
        fprintf(stderr, " sync_io_ms=%.3f prefetch_batches=%d prefetch_wait_ms=%.3f\n",
                ple_sync_io_ms, ple_prefetch_batches, ple_prefetch_wait_ms);
        report("decode", ple_dec);
        fprintf(stderr, "\n");
    }

    // Optional lookahead writes pageable memory while CUDA reads mapped staging.
    bool ple_prefetch = false;
    std::vector<uint8_t> ple_prefetch_stage;
#ifdef _WIN32
    WinMmapUVA win_ple_mmap;
    WinMmapUVA win_embed_mmap;
    WinMmapUVA win_df_pred_mmap;
    WinMmapUVA win_df_succ_mmap;
#endif

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    int prefix_cache_slots = 0;           // opt-in via --prefix-cache-slots (default off); --no-prefix-cache forces 0
    int pf_chunk_override = 0;            // --pf-chunk N (4096|8192); 0 = VRAM-tier auto
    uint64_t pf_last_reused = 0, pf_last_prefilled = 0;  // per-request counts for stderr reporting
    HybridPrefixCache prefix_cache;
    // Persistent incremental 4-gram index (avoids 25-45 ms 128K unordered_map rebuild on follow-up turns)
    struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
    std::unordered_map<uint64_t, PosRing> persist_ngram4_pos;
    std::vector<int64_t>                  persist_ngram4_toks;
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    float* d_gdn_preconv[30]{};           // [8, 8192]
    float** d_gdn_conv_ptrs = nullptr;
    float** d_gdn_preconv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_qkvz_save_ptrs = nullptr;
    float** d_gdn_ba_save_ptrs = nullptr;
    const float** d_gdn_neg_A_ptrs = nullptr;
    const float** d_gdn_dt_bias_ptrs = nullptr;
    float** d_gdn_state_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [8, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    int8_t* d_k_perm = nullptr; // shared lane-permuted int8 K scratch for prefill fast path
    // Prefill-only VRAM mirror of the host INT4 KV spill (same packed bytes/scales)
    static constexpr int PF_HI4_CAP = 40960;
    uint8_t* d_k_hi4[NUM_QSA_LAYERS]{};
    uint8_t* d_v_hi4[NUM_QSA_LAYERS]{};
    half*    d_k_hi4_sc[NUM_QSA_LAYERS]{};
    half*    d_v_hi4_sc[NUM_QSA_LAYERS]{};
    bool     d_hi4_allocated = false;
    bool     prefill_hi4_active = false;
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    // Host-backed int4 KV spill (full max_seq) + VRAM prefix hot cache (0..kv_vram_cap-1)
    void* d_k_cache_hi[NUM_QSA_LAYERS]{};
    void* d_v_cache_hi[NUM_QSA_LAYERS]{};
    half* d_k_scales_hi[NUM_QSA_LAYERS]{};
    half* d_v_scales_hi[NUM_QSA_LAYERS]{};
    uint8_t* h_k_cache_hi[NUM_QSA_LAYERS]{};
    uint8_t* h_v_cache_hi[NUM_QSA_LAYERS]{};
    half* h_k_scales_hi[NUM_QSA_LAYERS]{};
    half* h_v_scales_hi[NUM_QSA_LAYERS]{};
    // Reusable per-layer VRAM stage for host-spilled KV during long-context prefill.
    uint8_t* d_kv_stage = nullptr;
    uint8_t* d_kv_stage_k = nullptr;
    uint8_t* d_kv_stage_v = nullptr;
    half* d_kv_stage_ks = nullptr;
    half* d_kv_stage_vs = nullptr;
    int kv_stage_tokens = 0;
    void** d_k_cache_hi_ptrs = nullptr;
    void** d_v_cache_hi_ptrs = nullptr;
    half** d_k_scales_hi_ptrs = nullptr;
    half** d_v_scales_hi_ptrs = nullptr;
    uint8_t* d_kv_pool = nullptr;
    int32_t* d_kv_tags = nullptr;
    uint8_t** d_kv_pool_slots = nullptr;   // [NUM_QSA_LAYERS] device pointer slots (filled lazily)
    int32_t** d_kv_tags_slots = nullptr;
    int kv_pool_sets = 2048;
    int kv_pool_slots = 4096;
    void* h_kv_offload_base = nullptr;
    bool kv_offloaded = false;
    bool kv_prefix_i8 = false;
    int kv_vram_cap = 0;
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]
    // Wave 24D: All-10-layer QSA pointer arrays + speculative tree indexer buffer (<2 KB VRAM!)
    void** d_k_cache_ptrs = nullptr;
    void** d_v_cache_ptrs = nullptr;
    half** d_k_scales_ptrs = nullptr;
    half** d_v_scales_ptrs = nullptr;
    __nv_bfloat16** d_idx_tail_ptrs = nullptr;
    __nv_bfloat16** d_idx_raw_save_ptrs = nullptr;
    int8_t** d_idx_k_grp_ptrs = nullptr;
    float**  d_idx_k_sc_ptrs = nullptr;
    const float** d_idx_kn_ptrs = nullptr;
    int8_t* d_idx_spec_k_s8 = nullptr; // [8, 128]
    float*  d_idx_spec_k_sc = nullptr; // [8]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [max_verify_T]
    // Exact Qwen4 top-k / top-p / temp sampling buffers (allocated only when enable_sampling==true)
    bool     enable_sampling = false;
    q4_sample::SampleConfig sample_cfg;
    float*   d_sample_logits = nullptr; // [max_verify_T, VOCAB_SIZE]
    float*   d_topk_part_v   = nullptr; // [max_verify_T, 64 * 64]
    int*     d_topk_part_i   = nullptr; // [max_verify_T, 64 * 64]
    float*   d_topk_v        = nullptr; // [max_verify_T, 64]
    int*     d_topk_i        = nullptr; // [max_verify_T, 64]
    float*   h_topk_v_pin    = nullptr; // [max_verify_T, 64]
    int64_t* h_verify_ids_pin = nullptr; // [128] greedy verify output host copy
    int*     h_topk_i_pin    = nullptr; // [max_verify_T, 64]
    int*     d_pos        = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr, *d_ple_gvn_pf = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    float*  d_qsa_lmax = nullptr;   // [idx_batch, 512] partial max per score warp
    float*  d_rope_tbl = nullptr;   // [max_rows, 32, 2] float sin/cos table per prefill chunk
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    float *d_sk2_part = nullptr; // Wave 8: [2, max_verify_T, 2048] Split-K=2 FP32 partials for gdn_out + attn_o
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;
    __nv_bfloat16* d_sh_W_bf16 = nullptr;   // dedicated shared-expert FP16 dequant scratch (overlaps router GEMM)
    __nv_bfloat16* sh_w_override = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    half  *d_df_q_rot = nullptr, *d_df_k_draft = nullptr;
    float *d_df_part_m = nullptr, *d_df_part_l = nullptr;
    int   *d_df_verify_len = nullptr, *h_df_verify_len_pin = nullptr;
    // Wave 24D: Lattice-DDTree + Suffix-Grafting buffers & config (<1 KB VRAM!)
    bool  use_tree         = true;
    float tree_temp        = 1.25f;
    float tree_temp_sample = 1.60f;
    float tree_decay       = 0.95f;
    int   tree_max_width   = 4;
    int   suffix_ngram     = 12;
    float tree_stop_p      = -1.0f; // <0 = auto (0.0 on full VRAM; 0.22 adaptive T in {4,6,8} on 8-12GB hybrid_offload!)
    TreeSpecIQ*   d_tree_spec    = nullptr;
    TreeSpecIQ*   h_tree_pin     = nullptr;
    int64_t*      h_df_block_pin = nullptr;
    float*        d_tree_temp    = nullptr;
    SuffixHintIQ* d_suf_hint     = nullptr;
    int8_t*       d_commit_path  = nullptr;

    // CUDA Graphs (0 CPU launch overhead for T=1/2/3/4/5/6/8/16/32/64/128, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t2_dense         = nullptr;
    cudaGraphExec_t graph_t2_sparse        = nullptr;
    cudaGraphExec_t graph_t3_dense         = nullptr;
    cudaGraphExec_t graph_t3_sparse        = nullptr;
    cudaGraphExec_t graph_t4_dense         = nullptr;
    cudaGraphExec_t graph_t4_sparse        = nullptr;
    cudaGraphExec_t graph_t5_dense         = nullptr;
    cudaGraphExec_t graph_t5_sparse        = nullptr;
    cudaGraphExec_t graph_t6_dense         = nullptr;
    cudaGraphExec_t graph_t6_sparse        = nullptr;
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t4_tree_dense    = nullptr;
    cudaGraphExec_t graph_t4_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t6_tree_dense    = nullptr;
    cudaGraphExec_t graph_t6_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t8_tree_dense    = nullptr;
    cudaGraphExec_t graph_t8_tree_sparse   = nullptr;
    cudaGraphExec_t graph_t8_tree_a_dense = nullptr, graph_t8_tree_a_sparse = nullptr;
    cudaGraphExec_t graph_t8_tree_b_dense = nullptr, graph_t8_tree_b_sparse = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    cudaGraphExec_t graph_commit_tree[8]{};
    cudaGraphExec_t graph_commit_df[8]{};
    cudaGraphExec_t graph_commit_tgt[8]{};
    cudaGraphExec_t graph_commit_tree_df[8]{};
    cudaGraphExec_t graph_commit_tree_tgt[8]{};
    bool graphs_captured = false;

#define Q4_SCRATCH_PTR_LIST(X) \
    X(__nv_bfloat16*, hyper) X(__nv_bfloat16*, normed) X(float*, hc_down_inj_f32) \
    X(__nv_bfloat16*, hc_down) X(__nv_bfloat16*, mixed) X(float*, inj_w) \
    X(block_q8_1*, q8_2048) X(__nv_bfloat16*, block_out) X(uint8_t*, phase_union) \
    X(__nv_bfloat16*, ple_emb) X(__nv_bfloat16*, ple_k) X(__nv_bfloat16*, ple_kn) \
    X(__nv_bfloat16*, ple_qn) X(__nv_bfloat16*, ple_v) X(__nv_bfloat16*, ple_gv) \
    X(__nv_bfloat16*, ple_gvn_pf) X(__nv_bfloat16*, gdn_qkvz) X(float*, gdn_ba_f32) \
    X(__nv_bfloat16*, gdn_core) X(__nv_bfloat16*, wy_W) X(__nv_bfloat16*, wy_U) \
    X(__nv_bfloat16*, wy_Q) X(__nv_bfloat16*, wy_K) X(__nv_bfloat16*, wy_Mqk) \
    X(float*, wy_Glast) X(__nv_bfloat16*, q_raw) \
    X(__nv_bfloat16*, k_raw) X(__nv_bfloat16*, v_raw) X(__nv_bfloat16*, idx_qk) \
    X(__nv_bfloat16*, q_rot) X(__nv_bfloat16*, q_gate) X(__nv_bfloat16*, attn_out) \
    X(int8_t*, idx_q_s8) X(float*, idx_q_sc) X(int*, qsa_topk) \
    X(float*, part_O) X(float*, part_m) X(float*, part_l) \
    X(float*, router_logits) X(block_q8_1*, moe_inter_q8) X(float*, moe_part8) \
    X(__nv_bfloat16*, sh_g) X(__nv_bfloat16*, sh_u) X(__nv_bfloat16*, sh_act) \
    X(__nv_bfloat16*, sh_out) X(float*, sh_gate_f32) X(__nv_bfloat16*, hc_up) \
    X(float*, qsa_scores) X(__nv_bfloat16*, pf_W_bf16) X(half*, pf_A_f16) \
    X(__nv_bfloat16*, df_taps) X(__nv_bfloat16*, df_ctx_h) X(__nv_bfloat16*, df_ctx_kv)

    struct ScratchPtrs {
#define X(t, n) t n = nullptr;
        Q4_SCRATCH_PTR_LIST(X)
#undef X
    };
    struct ScratchSet {
        ScratchPtrs p;
        std::vector<void*> allocs;
        int C = 0;
        bool allocated = false;
    };
    ScratchSet pf_scratch, dec_scratch;
    bool wy_enabled = false;
    bool phase_alias_enabled = false;

    void apply_scratch(const ScratchPtrs& p) {
#define X(t, n) d_##n = p.n;
        Q4_SCRATCH_PTR_LIST(X)
#undef X
    }
    // Prefill-only split aligned Q8 layout aliasing the legacy block_q8_1 slabs.
    // Each token's qs bytes are contiguous 2 KB-aligned, with scales stored in a
    // separate half2 array (scale.x = d, scale.y = d * sum(qs) for Q4_K paths).
    int8_t* pf_x_qs() const { return reinterpret_cast<int8_t*>(d_q8_2048); }
    half2*  pf_x_ds() const { return reinterpret_cast<half2*>(reinterpret_cast<uint8_t*>(d_q8_2048) + (size_t)pf_chunk * HIDDEN_SIZE); }
    int8_t* pf_inter_qs() const { return reinterpret_cast<int8_t*>(d_moe_inter_q8); }
    half2*  pf_inter_ds() const { return reinterpret_cast<half2*>(reinterpret_cast<uint8_t*>(d_moe_inter_q8) + (size_t)pf_chunk * 8 * MOE_INTER); }

    void alloc_scratch_set(ScratchSet& S, int C, bool big_set) {
        S.p = ScratchPtrs{};
        S.allocs.clear();
        S.C = C;
        S.allocated = true;
        // Coalesce all non-phase buffers into one slab so scratch set
        // free/realloc costs two cudaMalloc/cudaFree calls instead of ~16.
        const size_t score_rows = big_set ? (size_t)idx_batch : (size_t)std::max(1, max_verify_T);
        const size_t tap_rows = (size_t)std::max(1, std::min(C, DF_SLIDING_WIN));
        const size_t sz_hyper       = align256((size_t)C * HC_DIM * sizeof(__nv_bfloat16));
        const size_t sz_normed      = align256((size_t)C * HC_DIM * sizeof(__nv_bfloat16));
        const size_t sz_hc_inj      = align256((size_t)C * 264 * sizeof(float));
        const size_t sz_hc_down     = align256((size_t)C * 256 * sizeof(__nv_bfloat16));
        const size_t sz_mixed       = align256((size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16));
        const size_t sz_inj_w       = align256((size_t)C * 4 * sizeof(float));
        const size_t sz_q8_2048     = align256((size_t)C * 64 * sizeof(block_q8_1));
        const size_t sz_block_out   = align256((size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16));
        const size_t sz_qsa_scores  = align256(score_rows * (size_t)max_groups * sizeof(float));
        const size_t sz_pf_W        = big_set ? align256((size_t)12288 * 2048 * sizeof(__nv_bfloat16)) : 0;
        const size_t sz_pf_A        = (big_set && wy_enabled) ? align256((size_t)C * 4096 * sizeof(half)) : 0;
        const size_t sz_df_taps     = has_dflash ? align256(tap_rows * 10240 * sizeof(__nv_bfloat16)) : 0;
        const size_t sz_df_h        = has_dflash ? align256(tap_rows * 2048 * sizeof(__nv_bfloat16)) : 0;
        const size_t sz_df_kv       = has_dflash ? align256(tap_rows * 512 * sizeof(__nv_bfloat16)) : 0;
        const size_t slab_total = sz_hyper + sz_normed + sz_hc_inj + sz_hc_down +
            sz_mixed + sz_inj_w + sz_q8_2048 + sz_block_out + sz_qsa_scores +
            sz_pf_W + sz_pf_A + sz_df_taps + sz_df_h + sz_df_kv;
        size_t max_part_slots = std::max<size_t>((size_t)max_verify_T * 16 * 16, (size_t)C * 16);
        const size_t moe_part_esize = big_set ? sizeof(half) : sizeof(float);
        size_t C_pad_sz = ((size_t)C + 63) / 64 * 64;
        int C_pad = (int)C_pad_sz;
        int n_ch_max = C_pad / 64;
        size_t union_sz = 0;
        if (phase_alias_enabled) {
            size_t szA = align256((size_t)C * PLE_IN_DIM * 2) + align256((size_t)C * HC_DIM * 2) * 4
                       + align256((size_t)C * HIDDEN_SIZE * 2);
            size_t szB = align256((size_t)C * 12288 * 2) + align256((size_t)C * 64 * 4) + align256((size_t)C * 4096 * 2);
            if (wy_enabled) {
                szB += align256((size_t)32 * C_pad * 128 * 2) * 4
                     + align256((size_t)32 * n_ch_max * 64 * 64 * 2)
                     + align256((size_t)32 * n_ch_max * 4);
            }
            size_t szC = align256((size_t)C * 8192 * 2) + align256((size_t)C * 512 * 2) * 2
                       + align256((size_t)C * 640 * 2) + align256((size_t)C * 4096 * 2) * 3
                       + align256((size_t)C * 4 * 128) + align256((size_t)C * 4 * 4)
                       + align256((size_t)C * 512 * 4)
                       + align256(max_part_slots * 256 * 4) + align256(max_part_slots * 4) * 2;
            size_t szD = align256((size_t)C * 256 * 4) + align256((size_t)C * 8 * 16 * sizeof(block_q8_1))
                       + align256((size_t)C * 8 * HIDDEN_SIZE * moe_part_esize)
                       + align256((size_t)C * 512 * 2) * 3 + align256((size_t)C * HIDDEN_SIZE * 2)
                       + align256((size_t)C * 4);
            size_t szE = align256((size_t)C * HC_DIM * 2);
            union_sz = std::max({szA, szB, szC, szD, szE});
        }
        uint8_t* slab = nullptr;
        if (slab_total > 0) CUDA_CHECK(cudaMalloc(&slab, slab_total));
        size_t so = 0;
#define CARVE_SC(field, type, sz) do { \
            S.p.field = reinterpret_cast<type>(slab + so); so += (sz); \
        } while (0)
        CARVE_SC(hyper, __nv_bfloat16*, sz_hyper);
        CARVE_SC(normed, __nv_bfloat16*, sz_normed);
        CARVE_SC(hc_down_inj_f32, float*, sz_hc_inj);
        CARVE_SC(hc_down, __nv_bfloat16*, sz_hc_down);
        CARVE_SC(mixed, __nv_bfloat16*, sz_mixed);
        CARVE_SC(inj_w, float*, sz_inj_w);
        CARVE_SC(q8_2048, block_q8_1*, sz_q8_2048);
        CARVE_SC(block_out, __nv_bfloat16*, sz_block_out);
        CARVE_SC(qsa_scores, float*, sz_qsa_scores);
        if (sz_pf_W > 0) CARVE_SC(pf_W_bf16, __nv_bfloat16*, sz_pf_W);
        if (sz_pf_A > 0) CARVE_SC(pf_A_f16, half*, sz_pf_A);
        if (sz_df_taps > 0) CARVE_SC(df_taps, __nv_bfloat16*, sz_df_taps);
        if (sz_df_h > 0) CARVE_SC(df_ctx_h, __nv_bfloat16*, sz_df_h);
        if (sz_df_kv > 0) CARVE_SC(df_ctx_kv, __nv_bfloat16*, sz_df_kv);
        if (slab != nullptr) S.allocs.push_back(slab);
#undef CARVE_SC

        if (phase_alias_enabled) {
            // ple_kn is written in-place over ple_k by grouped RMSNorm (register-safe),
            // so alias them and save one [C, HC_DIM] buffer from the phase-A union.
            uint8_t* base = nullptr;
            CUDA_CHECK(cudaMalloc(&base, union_sz));
            S.p.phase_union = base;
            S.allocs.push_back(base);
            size_t o = 0;
            S.p.ple_emb    = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * PLE_IN_DIM * 2);
            S.p.ple_k      = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * HC_DIM * 2);
            S.p.ple_kn     = S.p.ple_k;  // in-place grouped RMSNorm
            S.p.ple_qn     = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * HC_DIM * 2);
            S.p.ple_v      = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            S.p.ple_gv     = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * HC_DIM * 2);
            S.p.ple_gvn_pf = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * HC_DIM * 2);
            o = 0;
            S.p.gdn_qkvz   = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 12288 * 2);
            S.p.gdn_ba_f32 = reinterpret_cast<float*>(base + o);         o += align256((size_t)C * 64 * 4);
            S.p.gdn_core   = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 4096 * 2);
            if (wy_enabled) {
                S.p.wy_W     = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)32 * C_pad * 128 * 2);
                S.p.wy_U     = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)32 * C_pad * 128 * 2);
                S.p.wy_Q     = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)32 * C_pad * 128 * 2);
                S.p.wy_K     = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)32 * C_pad * 128 * 2);
                S.p.wy_Mqk   = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)32 * n_ch_max * 64 * 64 * 2);
                S.p.wy_Glast = reinterpret_cast<float*>(base + o);         o += align256((size_t)32 * n_ch_max * 4);
            }
            o = 0;
            S.p.q_raw    = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 8192 * 2);
            S.p.k_raw    = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 512 * 2);
            S.p.v_raw    = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 512 * 2);
            S.p.idx_qk   = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 640 * 2);
            S.p.q_rot    = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 4096 * 2);
            S.p.q_gate   = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 4096 * 2);
            S.p.attn_out = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 4096 * 2);
            S.p.idx_q_s8 = reinterpret_cast<int8_t*>(base + o);        o += align256((size_t)C * 4 * 128);
            S.p.idx_q_sc = reinterpret_cast<float*>(base + o);         o += align256((size_t)C * 4 * 4);
            S.p.qsa_topk = reinterpret_cast<int*>(base + o);           o += align256((size_t)C * 512 * 4);
            S.p.part_O   = reinterpret_cast<float*>(base + o);         o += align256(max_part_slots * 256 * 4);
            S.p.part_m   = reinterpret_cast<float*>(base + o);         o += align256(max_part_slots * 4);
            S.p.part_l   = reinterpret_cast<float*>(base + o);         o += align256(max_part_slots * 4);
            o = 0;
            S.p.router_logits = reinterpret_cast<float*>(base + o);      o += align256((size_t)C * 256 * 4);
            S.p.moe_inter_q8  = reinterpret_cast<block_q8_1*>(base + o); o += align256((size_t)C * 8 * 16 * sizeof(block_q8_1));
            S.p.moe_part8     = reinterpret_cast<float*>(base + o);      o += align256((size_t)C * 8 * HIDDEN_SIZE * moe_part_esize);
            S.p.sh_g          = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 512 * 2);
            S.p.sh_u          = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 512 * 2);
            S.p.sh_act        = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * 512 * 2);
            S.p.sh_out        = reinterpret_cast<__nv_bfloat16*>(base + o); o += align256((size_t)C * HIDDEN_SIZE * 2);
            S.p.sh_gate_f32   = reinterpret_cast<float*>(base + o);      o += align256((size_t)C * 4);
            S.p.hc_up = reinterpret_cast<__nv_bfloat16*>(base);
        } else {
#define ALLOC_PH(field, type, bytes) do { \
            type ptr_ = nullptr; \
            CUDA_CHECK(cudaMalloc(&ptr_, (bytes))); \
            S.p.field = ptr_; \
            S.allocs.push_back(ptr_); \
        } while (0)
            ALLOC_PH(hc_up, __nv_bfloat16*, (size_t)C * HC_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_emb, __nv_bfloat16*, (size_t)C * PLE_IN_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_k, __nv_bfloat16*, (size_t)C * HC_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_kn, __nv_bfloat16*, (size_t)C * HC_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_qn, __nv_bfloat16*, (size_t)C * HC_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_v, __nv_bfloat16*, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_gv, __nv_bfloat16*, (size_t)C * HC_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(ple_gvn_pf, __nv_bfloat16*, (size_t)C * HC_DIM * sizeof(__nv_bfloat16));
            ALLOC_PH(gdn_qkvz, __nv_bfloat16*, (size_t)C * 12288 * sizeof(__nv_bfloat16));
            ALLOC_PH(gdn_ba_f32, float*, (size_t)C * 64 * sizeof(float));
            ALLOC_PH(gdn_core, __nv_bfloat16*, (size_t)C * 4096 * sizeof(__nv_bfloat16));
            ALLOC_PH(q_raw, __nv_bfloat16*, (size_t)C * 8192 * sizeof(__nv_bfloat16));
            ALLOC_PH(k_raw, __nv_bfloat16*, (size_t)C * 512 * sizeof(__nv_bfloat16));
            ALLOC_PH(v_raw, __nv_bfloat16*, (size_t)C * 512 * sizeof(__nv_bfloat16));
            ALLOC_PH(idx_qk, __nv_bfloat16*, (size_t)C * 640 * sizeof(__nv_bfloat16));
            ALLOC_PH(q_rot, __nv_bfloat16*, (size_t)C * 4096 * sizeof(__nv_bfloat16));
            ALLOC_PH(q_gate, __nv_bfloat16*, (size_t)C * 4096 * sizeof(__nv_bfloat16));
            ALLOC_PH(attn_out, __nv_bfloat16*, (size_t)C * 4096 * sizeof(__nv_bfloat16));
            ALLOC_PH(idx_q_s8, int8_t*, (size_t)C * 4 * 128 * sizeof(int8_t));
            ALLOC_PH(idx_q_sc, float*, (size_t)C * 4 * sizeof(float));
            ALLOC_PH(qsa_topk, int*, (size_t)C * 512 * sizeof(int));
            ALLOC_PH(part_O, float*, max_part_slots * 256 * sizeof(float));
            ALLOC_PH(part_m, float*, max_part_slots * sizeof(float));
            ALLOC_PH(part_l, float*, max_part_slots * sizeof(float));
            ALLOC_PH(router_logits, float*, (size_t)C * 256 * sizeof(float));
            ALLOC_PH(moe_inter_q8, block_q8_1*, (size_t)C * 8 * 16 * sizeof(block_q8_1));
            ALLOC_PH(moe_part8, float*, (size_t)C * 8 * HIDDEN_SIZE * (big_set ? sizeof(half) : sizeof(float)));
            ALLOC_PH(sh_g, __nv_bfloat16*, (size_t)C * 512 * sizeof(__nv_bfloat16));
            ALLOC_PH(sh_u, __nv_bfloat16*, (size_t)C * 512 * sizeof(__nv_bfloat16));
            ALLOC_PH(sh_act, __nv_bfloat16*, (size_t)C * 512 * sizeof(__nv_bfloat16));
            ALLOC_PH(sh_out, __nv_bfloat16*, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16));
            ALLOC_PH(sh_gate_f32, float*, (size_t)C * sizeof(float));
            if (wy_enabled) {
                ALLOC_PH(wy_W, __nv_bfloat16*, (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
                ALLOC_PH(wy_U, __nv_bfloat16*, (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
                ALLOC_PH(wy_Q, __nv_bfloat16*, (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
                ALLOC_PH(wy_K, __nv_bfloat16*, (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16));
                ALLOC_PH(wy_Mqk, __nv_bfloat16*, (size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16));
                ALLOC_PH(wy_Glast, float*, (size_t)32 * n_ch_max * sizeof(float));
            }
#undef ALLOC_PH
        }
    }

    void free_scratch_set(ScratchSet& S) {
        if (!S.allocated) return;
        for (void* q : S.allocs) if (q != nullptr) cudaFree(q);
        S.allocs.clear();
        S.p = ScratchPtrs{};
        S.C = 0;
        S.allocated = false;
    }

    void ensure_kv_pool() {
        if (kv_mode != 2 || !kv_prefix_i8 || kv_pool_sets <= 0 || kv_pool_slots <= 0) return;
        if (d_kv_pool != nullptr) return;
        const size_t pool_bytes = (size_t)NUM_QSA_LAYERS * kv_pool_slots * 2304;
        const size_t tag_bytes  = (size_t)NUM_QSA_LAYERS * kv_pool_slots * sizeof(int32_t);
        if (cudaMalloc(&d_kv_pool, pool_bytes) != cudaSuccess) {
            cudaGetLastError();
            d_kv_pool = nullptr;
            fprintf(stderr, "[qwen4_fast_iq] WARN: KV page cache VRAM alloc failed; host fallback only\n");
            return;
        }
        if (cudaMalloc(&d_kv_tags, tag_bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(d_kv_pool); d_kv_pool = nullptr;
            fprintf(stderr, "[qwen4_fast_iq] WARN: KV page cache tag alloc failed; host fallback only\n");
            return;
        }
        CUDA_CHECK(cudaMemset(d_kv_tags, 0xFF, tag_bytes));
        std::vector<uint8_t*> hp(NUM_QSA_LAYERS);
        std::vector<int32_t*> ht(NUM_QSA_LAYERS);
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            hp[q] = d_kv_pool + (size_t)q * kv_pool_slots * 2304;
            ht[q] = d_kv_tags + (size_t)q * kv_pool_slots;
        }
        CUDA_CHECK(cudaMemcpy(d_kv_pool_slots, hp.data(), NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv_tags_slots, ht.data(), NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
        fprintf(stderr, "[qwen4_fast_iq] KV page cache: %d 4-token pages/layer x10 (%.1f MiB int4)\n",
                kv_pool_slots, (double)pool_bytes / 1048576.0);
    }

    void release_kv_pool() {
        if (d_kv_pool == nullptr && d_kv_tags == nullptr) return;
        if (d_kv_pool_slots != nullptr) CUDA_CHECK(cudaMemset(d_kv_pool_slots, 0, NUM_QSA_LAYERS * sizeof(void*)));
        if (d_kv_tags_slots != nullptr) CUDA_CHECK(cudaMemset(d_kv_tags_slots, 0, NUM_QSA_LAYERS * sizeof(void*)));
        if (d_kv_tags != nullptr) { cudaFree(d_kv_tags); d_kv_tags = nullptr; }
        if (d_kv_pool != nullptr) { cudaFree(d_kv_pool); d_kv_pool = nullptr; }
        // Make slot nulling visible before any graph replay.
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Rebuild per-layer cold-expert slot tables after adaptive cache swaps; every
    // currently non-resident expert gets a unique stage slot (up to PF_PRED_MAX=256)
    // so the entire cold weight set can be prefetched behind attention/GDN compute.
    void rebuild_pf_pred_tables(cudaStream_t st) {
        if (!hybrid_offload || d_pf_pred_slot == nullptr) return;
        static const int pf_pred_p = []() {
            const char* e = std::getenv("QWEN4_PF_PRED_P");
            int v = e ? std::atoi(e) : PF_PRED_MAX;
            return std::max(0, std::min(PF_PRED_MAX, v));
        }();
        if ((int)pf_pred_exp.size() != NUM_LAYERS) pf_pred_exp.assign(NUM_LAYERS, {});
        pf_pred_upload.assign((size_t)NUM_LAYERS * NUM_EXPERTS, (int16_t)-1);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            pf_pred_exp[l].clear();
            int sl = 0;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (exp_vram_slot[l * NUM_EXPERTS + e] < 0 && sl < pf_pred_p) {
                    pf_pred_upload[(size_t)l * NUM_EXPERTS + e] = (int16_t)sl;
                    pf_pred_exp[l].push_back(e);
                    ++sl;
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pf_pred_slot, pf_pred_upload.data(),
                                   pf_pred_upload.size() * sizeof(int16_t),
                                   cudaMemcpyHostToDevice, st));
    }

    // Stage host-spilled INT4 KV for [kv_vram_cap, end_pos) into VRAM once per QSA layer
    // during long-context prefill so the attention kernel reads HBM instead of PCIe.
    bool ensure_kv_stage(int need_tokens) {
        static const bool kv_stage_enabled = []() {
            const char* e = std::getenv("QWEN4_KV_STAGE");
            return !(e && e[0] == '0');
        }();
        if (!kv_stage_enabled) return false;
        if (!kv_offloaded || kv_mode != 2 || !kv_prefix_i8) return false;
        if (need_tokens <= kv_vram_cap) return false;
        if (need_tokens <= kv_stage_tokens) return true;
        int ntok = std::max(32768, kv_stage_tokens);
        while (ntok < need_tokens && ntok < max_seq) ntok *= 2;
        if (ntok > max_seq) ntok = max_seq;
        if (ntok < need_tokens) ntok = need_tokens;
        if (d_kv_stage != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(d_kv_stage));
            d_kv_stage = d_kv_stage_k = d_kv_stage_v = nullptr;
            d_kv_stage_ks = d_kv_stage_vs = nullptr;
            kv_stage_tokens = 0;
        }
        size_t data_b = (size_t)ntok * 2 * 128;
        size_t scale_b = (size_t)ntok * 2 * 8 * sizeof(half);
        size_t total = 2 * data_b + 2 * scale_b;
        void* p = nullptr;
        if (cudaMalloc(&p, total) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        d_kv_stage = reinterpret_cast<uint8_t*>(p);
        d_kv_stage_k = d_kv_stage;
        d_kv_stage_v = d_kv_stage + data_b;
        d_kv_stage_ks = reinterpret_cast<half*>(d_kv_stage + 2 * data_b);
        d_kv_stage_vs = reinterpret_cast<half*>(d_kv_stage + 2 * data_b + scale_b);
        kv_stage_tokens = ntok;
        if (std::getenv("QWEN4_KV_STAGE_LOG") != nullptr) {
            fprintf(stderr, "[qwen4_fast_iq] KV prefill stage: %d tokens (%.1f MiB VRAM, ctx=%d)\n",
                    ntok, (double)total / 1048576.0, need_tokens);
            fflush(stderr);
        }
        return true;
    }

    void stage_kv_layer(int qi, int end_pos) {
        const int n = end_pos - kv_vram_cap;
        if (n <= 0) return;
        const size_t data_off = (size_t)kv_vram_cap * 2 * 128;
        const size_t scale_off = (size_t)kv_vram_cap * 2 * 8;
        const size_t data_bytes = (size_t)n * 2 * 128;
        const size_t scale_bytes = (size_t)n * 2 * 8 * sizeof(half);
        CUDA_CHECK(cudaMemcpyAsync(d_kv_stage_k, reinterpret_cast<const uint8_t*>(d_k_cache_hi[qi]) + data_off,
                                   data_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_kv_stage_v, reinterpret_cast<const uint8_t*>(d_v_cache_hi[qi]) + data_off,
                                   data_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_kv_stage_ks, reinterpret_cast<const uint8_t*>(d_k_scales_hi[qi]) + scale_off * sizeof(half),
                                   scale_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_kv_stage_vs, reinterpret_cast<const uint8_t*>(d_v_scales_hi[qi]) + scale_off * sizeof(half),
                                   scale_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    void ensure_prefill_scratch() {
        if (!pf_scratch.allocated) {
            size_t fr = 0, tt = 0;
            if (cudaMemGetInfo(&fr, &tt) == cudaSuccess && fr < (760ULL << 20)) {
                release_kv_pool();
            }
            alloc_scratch_set(pf_scratch, pf_chunk, true);
        }
        apply_scratch(pf_scratch.p);
    }
    bool ensure_prefill_hi4() {
        if (d_hi4_allocated) return true;
        static const bool hi4_on = []() {
            const char* e = std::getenv("QWEN4_QSA_HI4");
            return !(e && e[0] == '0');
        }();
        if (!hi4_on) return false;
        const size_t kbytes = align256((size_t)PF_HI4_CAP * 2 * 128);
        const size_t sbytes = align256((size_t)PF_HI4_CAP * 2 * 8 * sizeof(half));
        const size_t per_layer = kbytes * 2 + sbytes * 2;
        uint8_t* slab = nullptr;
        if (cudaMalloc(&slab, per_layer * NUM_QSA_LAYERS) != cudaSuccess) {
            cudaGetLastError();
            fprintf(stderr, "[qwen4_fast_iq] WARN: QSA prefill INT4 spill VRAM cache alloc failed\n");
            return false;
        }
        size_t o = 0;
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            d_k_hi4[q]    = slab + o; o += kbytes;
            d_v_hi4[q]    = slab + o; o += kbytes;
            d_k_hi4_sc[q] = reinterpret_cast<half*>(slab + o); o += sbytes;
            d_v_hi4_sc[q] = reinterpret_cast<half*>(slab + o); o += sbytes;
        }
        d_hi4_allocated = true;
        fprintf(stderr, "[qwen4_fast_iq] QSA prefill INT4 spill VRAM cache: %d tokens x %d layers (%.1f MiB VRAM)\n",
                PF_HI4_CAP, NUM_QSA_LAYERS, (double)(per_layer * NUM_QSA_LAYERS) / 1048576.0);
        return true;
    }
    void release_prefill_scratch() {
        static const bool keep_pf_scratch = []() {
            const char* e = std::getenv("QWEN4_KEEP_PF_SCRATCH");
            return !(e && e[0] == '0');
        }();
        apply_scratch(dec_scratch.p);
        if (!(keep_pf_scratch && kv_pool_sets <= 0)) free_scratch_set(pf_scratch);
        ensure_kv_pool();
        if (d_kv_tags != nullptr) {
            const size_t tag_bytes = (size_t)NUM_QSA_LAYERS * (size_t)kv_pool_slots * sizeof(int32_t);
            CUDA_CHECK(cudaMemsetAsync(d_kv_tags, 0xFF, tag_bytes, stream));
        }
        size_t fr = 0, tt = 0;
        if (cudaMemGetInfo(&fr, &tt) == cudaSuccess) {
            fprintf(stderr, "[qwen4_fast_iq] Decode scratch active: VRAM free %.2f / %.2f GiB\n",
                    fr / 1073741824.0, tt / 1073741824.0);
        }
    }

    int cur_pos = 0;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // ========================================================================
    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false,
        cudaStream_t st_override = nullptr, bool out_half = false,
        const half* X_half_in = nullptr
    ) {
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        __nv_bfloat16* const W_buf = sh_w_override ? sh_w_override : d_pf_W_bf16;
        bool use_exact = exact_verify || (B <= 64);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if (W.N <= 128 && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if ((W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, st>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (W.N >= 128 && (W.K & 3) == 0) {
                // Wave 7: High-occupancy 256-block 1-row/block F32 MMV (0.855 ms -> ~0.16 ms, 100% 0-diff B=1..128!)
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_128_exact<true> <<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_128_exact<false><<<g, 128, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, st>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            auto launch_packed = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r<GT, BT, true>     <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_64r<GT, BT, false>    <<<dim3(g, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true> <<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4<GT, BT, false><<<dim3(n_tiles, gy), 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
            else              launch_packed(std::integral_constant<int, 4>{});
            return;
        }

        if (!W.is_s8tc && X_q8 != nullptr && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
                int g = (W.N + 15) / 16;
                if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                return;
            }
            if (B >= 2 && W.K == 2048 && W.N >= 512) {
                #define CALL_MMVQ_SX(GT) do { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                    else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
                #undef CALL_MMVQ_SX
                return;
            }
            auto launch_mmvq = [&](auto b_tag) {
                constexpr int BT = decltype(b_tag)::value;
                #define CALL_MMVQ(GT) do { \
                    if (W.K == 256) { \
                        int g = (W.N + 15) / 16; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.K == 512) { \
                        int g = (W.N + 7) / 8; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else { \
                        int g = (W.N + 3) / 4; \
                        if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, st>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
                #undef CALL_MMVQ
            };
            if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
            else        launch_mmvq(std::integral_constant<int, 8>{});
            return;
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
        if (!out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
            const half* A_h = X_half_in;
            if (A_h == nullptr) {
                size_t n_a = (size_t)B * W.K;
                k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, st>>>(X_bf16, d_pf_A_f16, n_a);
                A_h = d_pf_A_f16;
            }
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(W_buf);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, st>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            if (!matmul_lt_half(W.N, B, W.K, W_h, A_h, reinterpret_cast<half*>(Y), al16, be16, st)) {
                CUBLAS_CHECK(cublasGemmEx(
                    cublas_h,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    W.N, B, W.K,
                    &al16,
                    W_h,  CUDA_R_16F, W.K,
                    A_h,  CUDA_R_16F, W.K,
                    &be16,
                    Y,    CUDA_R_16F, W.N,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
            }
            if (!out_half) {
                size_t n_y = (size_t)B * W.N;
                k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, st>>>(Y, n_y);
            }
            return;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, st>>>(reinterpret_cast<const float*>(W.ptr), W_buf, nw);
            W_bf = W_buf;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
            if (W.N == 260 && out_f32) N_eff = 264;
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, st>>>(W.ptr, W_buf, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = W_buf;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(W_buf);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, st>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, st>>>(W_buf, nw);
            W_bf = W_buf;
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_eff, B, W.K,
            &alpha,
            W_bf,   CUDA_R_16BF, W.K,
            X_bf16, CUDA_R_16BF, W.K,
            &beta,
            Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale,
        const std::string& ple_io, size_t ple_cache_rows, bool prefetch_ple
    ) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_qsa_lmax, (size_t)128 * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rope_tbl, (size_t)8192 * 32 * 2 * sizeof(float)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_adapt, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_commit, cudaStreamNonBlocking));
        adapt_bucket_layers = 2;
        if (const char* abe = std::getenv("QWEN4_ADAPT_BUCKET")) {
            int v = std::atoi(abe);
            if (v >= 2 && v <= NUM_LAYERS) adapt_bucket_layers = v;
        }
        CUDA_CHECK(cudaHostAlloc(&h_pf_prep_flag, sizeof(uint32_t), cudaHostAllocMapped));
        *h_pf_prep_flag = 0;
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pf_prep_flag), h_pf_prep_flag, 0));
        CUDA_CHECK(cudaHostAlloc(&h_pf_hot_cnt, sizeof(int), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc(&h_pf_hot_flag, sizeof(uint32_t), cudaHostAllocMapped));
        *h_pf_hot_cnt = 0; *h_pf_hot_flag = 0;
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pf_hot_cnt), h_pf_hot_cnt, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pf_hot_flag), h_pf_hot_flag, 0));
        CUDA_CHECK(cudaMalloc(&d_hot_tile_exp, PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hot_tile_start, PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hot_tile_cnt, PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hot_n_tiles, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_adapt_flags, 64 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_adapt_progress, 64 * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_adapt_flags, 0, 64 * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_adapt_progress, 0, 64 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_adapt_ctrl, 2 * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_adapt_ctrl, 0, 2 * sizeof(uint64_t)));
        CUDA_CHECK(cudaHostAlloc(&h_adapt_ctrl, 2 * sizeof(uint64_t), cudaHostAllocDefault));
        h_adapt_ctrl[0] = 0; h_adapt_ctrl[1] = 0; adapt_seq = 0;
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_df_done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_tgt_done, cudaEventDisableTiming));
        for (int i = 0; i < PF_BUFS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[i],  cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < NUM_LAYERS; ++i)
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_prog_adapt[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_free,  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_B,     cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_C,     cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_Bdone, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_pref,  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_Adone, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_adapt_dma, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_half, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_join, cudaEventDisableTiming));
        { const char* hp = std::getenv("QWEN4_HOST_POLL");
          if (!(hp && hp[0] == '0') && cudaHostAlloc(reinterpret_cast<void**>(&h_poll), sizeof(HostPollBuf), cudaHostAllocMapped) == cudaSuccess) {
            memset(h_poll, 0, sizeof(HostPollBuf));
            if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_poll), h_poll, 0) == cudaSuccess) {
                if (cudaMalloc(&d_poll_draft_seq, sizeof(uint32_t)) == cudaSuccess &&
                    cudaMalloc(&d_poll_verify_seq, sizeof(uint32_t)) == cudaSuccess) {
                    cudaMemset(d_poll_draft_seq, 0, sizeof(uint32_t));
                    cudaMemset(d_poll_verify_seq, 0, sizeof(uint32_t));
                    host_poll_enabled = true;
                }
            }
          }
        }
        if (const char* ev = std::getenv("QWEN4_GPU_UVA_MIN")) uva_cold_min = std::atoi(ev);
        if (const char* ev = std::getenv("QWEN4_GPU_COLD_PCT")) gpu_cold_pct = std::atoi(ev);
{ const char* e = std::getenv("QWEN4_CPU_HOT_EXPERTS"); if (e) cpu_hot_experts = std::max(0, std::atoi(e)); }
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        if (cublasLtCreate(&cublasLt_h) != CUBLAS_STATUS_SUCCESS) cublasLt_h = nullptr;
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUDA_CHECK(cudaMalloc(&d_cublas_ws, 4ULL << 20));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        num_sms = std::max(1, prop.multiProcessorCount);
        qsa_packed_i8_prefill = prop.major == 8 && prop.minor == 6 && std::getenv("QWEN4_NO_QSA_PACKED") == nullptr;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        TrunkView mf;
        mf.open(model_path);

        // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
        // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
        size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
        size_t mf_total_bytes = 0;
        for (const auto& kv : mf.map) mf_total_bytes += kv.second.nbytes;
        const auto& emb_ent = mf.entry("embed_tokens");
        if (emb_ent.ggml_type != GGML_TYPE_BF16) {
            fprintf(stderr, "ERROR: embed_tokens must be BF16 (got ggml_type=%u). Re-pack with latest tools/pack_gguf_iq.py.\n",
                    emb_ent.ggml_type);
            std::exit(1);
        }
        bool embed_in_uva = force_embed_uva
                         || (eff_total_b < (20ULL << 30))
                         || (mf_total_bytes + (5120ULL << 20) > eff_total_b);
        use_s8tc_packed   = (eff_total_b >= (5ULL << 30));
        if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
        else if (eff_total_b >= (14ULL << 30)) max_verify_T = 16;
        else                                   max_verify_T = 8;
        // Wave 6/8/9: Chunked d_sample_logits (max 16 tokens = 15.9 MiB) + compact DF2-Q4 LM (~108 MiB @ 98K vocab)!
        // Wave 9D: Phase-aliased scratch lets 8 GB & 12 GB GPUs run pf_chunk = 4096 (2x fewer PCIe DMA prefill passes!)
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (15ULL << 30)) pf_chunk = 2048;
        else if (eff_total_b >= (10ULL << 30)) pf_chunk = 4096;
        else if (eff_total_b >= (7ULL << 30))  pf_chunk = 2048; // 8 GB GPU tier: frees ~294 MiB for +250 more hot experts!
        else                                   pf_chunk = 1024; // 6 GB GPU tier: frees extra scratch for VRAM expert cache!
        if (pf_chunk_override > 0) pf_chunk = pf_chunk_override;
        bool make_df_lm_q4 = (!dflash_path.empty() && eff_total_b >= (5ULL << 30));

        // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
        size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
        std::vector<std::string> dense_names, pack_names;
        for (const auto& kv : mf.map) {
            const std::string& name = kv.first;
            if (name.find(".moe.blobs") != std::string::npos) continue;
            if (name.find(".moe.meta")  != std::string::npos) continue;
            if (embed_in_uva && name == "embed_tokens") continue;
            const auto& e = kv.second;
            bool can_pack = use_s8tc_packed && (name != "embed_tokens") && gtype_supports_s8tc(e.ggml_type)
                         && e.ndim == 2 && (e.shape[1] % 32 == 0) && e.shape[0] >= 16;
            if (can_pack) {
                pack_names.push_back(name);
                size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
                s8tc_slab_bytes += align256(pb);
                if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
            } else {
                dense_names.push_back(name);
                dense_slab_bytes += align256(e.nbytes);
            }
        }
        std::sort(dense_names.begin(), dense_names.end());
        std::sort(pack_names.begin(), pack_names.end());

        double t0 = now_sec();
        CUDA_CHECK(cudaMalloc(&d_dense_slab, dense_slab_bytes));
        if (s8tc_slab_bytes > 0) CUDA_CHECK(cudaMalloc(&d_dense_s8tc, s8tc_slab_bytes));
        std::unordered_map<std::string, uint8_t*> dev_ptrs;
        std::unordered_map<std::string, bool> is_packed;
        {
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : dense_names) {
                const auto& e = mf.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                mf.read_tensor_host(name, hbuf.data());
                CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                dev_ptrs[name] = d_dense_slab + cur;
                is_packed[name] = false;
                cur += align256(e.nbytes);
            }
            if (!pack_names.empty()) {
                uint8_t* d_tmp = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tmp, max_pack_raw));
                size_t pcur = 0;
                for (const auto& name : pack_names) {
                    const auto& e = mf.entry(name);
                    if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                    mf.read_tensor_host(name, hbuf.data());
                    CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = ((N + 15) >> 4) * (K >> 5);
                    #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, N, K, rb)
                    DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                    #undef CALL_RP
                    if (make_df_lm_q4 && name == "lm_head") {
                        df_lm_q4_compact = (df_vocab_limit > 0 && df_vocab_limit < 248032);
                        int q4_tiles = df_lm_q4_compact ? (((df_vocab_limit + 15) >> 4) + 4) : ((N + 15) >> 4);
                        int q4_total_w = q4_tiles * (K >> 5);
                        df_lm_q4_bytes = (size_t)q4_total_w * sizeof(s8tc_tile_q4_0);
                        CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                        #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(q4_total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb, df_lm_q4_compact ? df_vocab_limit : 0)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                        #undef CALL_Q4LM
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    dev_ptrs[name] = d_dense_s8tc + pcur;
                    is_packed[name] = true;
                    size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                    pcur += align256(pb);
                }
                CUDA_CHECK(cudaFree(d_tmp));
            }
        }
        if (embed_in_uva) {
            const auto& e = mf.entry("embed_tokens");
#ifdef _WIN32
            const void* dev_mapped = nullptr;
            if (!mf.is_gguf && win_embed_mmap.open_and_pin(model_path, e.offset, e.nbytes, &dev_mapped)) {
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_mapped);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA mmap pinned RAM (0 commit, saves VRAM!)\n", e.nbytes / 1073741824.0);
            } else
#endif
            {
                CUDA_CHECK(cudaHostAlloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped));
                mf.read_tensor_host("embed_tokens", h_embed_uva);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
                d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
                printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
            }
        } else {
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
        }

        auto is_supported_quant_dispatch = [](uint32_t t) -> bool {
            switch (t) {
                case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ1_S: return true;
                default: return false;
            }
        };
        auto get_mat = [&](const std::string& name) -> GMat {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_BF16 && e.ggml_type != GGML_TYPE_F32 && !is_supported_quant_dispatch(e.ggml_type)) {
                fprintf(stderr, "ERROR: unsupported dense tensor '%s' ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            GMat m;
            m.ptr = dev_ptrs.at(name);
            m.gtype = e.ggml_type;
            m.N = (int)e.shape[0];
            m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = e.nbytes;
            m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
            m.is_s8tc = is_packed[name];
            return m;
        };
        auto get_f32 = [&](const std::string& name) -> const float* {
            const auto& e = mf.entry(name);
            if (e.ggml_type != GGML_TYPE_F32) {
                fprintf(stderr, "ERROR: tensor '%s' must be GGML_TYPE_F32 (0), got ggml_type=%u\n", name.c_str(), e.ggml_type);
                std::exit(1);
            }
            return reinterpret_cast<const float*>(dev_ptrs.at(name));
        };

        w_lm_head     = get_mat("lm_head");
        w_out_hc_norm = get_f32("output_hc.norm");
        w_out_hc_down = get_mat("output_hc.down");
        w_out_hc_up   = get_mat("output_hc.up");
        d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
        d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
        d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
        w_ple_key     = get_mat("ple.key_proj");
        w_ple_val     = get_mat("ple.value_proj");
        w_ple_nk      = get_f32("ple.norm_key");
        w_ple_nq      = get_f32("ple.norm_query");
        w_ple_nc      = get_f32("ple.norm_conv");
        w_ple_conv    = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d"));

        size_t total_exp_bytes = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.ahc_norm     = get_f32(lp + "ahc.norm");
            lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
            lw.ahc_up       = get_mat(lp + "ahc.up");
            lw.mhc_norm     = get_f32(lp + "mhc.norm");
            lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
            lw.mhc_up       = get_mat(lp + "mhc.up");
            if (l % 4 != 3) {
                lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
                lw.gdn_ba      = get_mat(lp + "gdn.ba");
                lw.gdn_conv    = get_f32(lp + "gdn.conv");
                lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
                lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
                lw.gdn_norm    = get_f32(lp + "gdn.norm");
                lw.gdn_out     = get_mat(lp + "gdn.out");
            } else {
                lw.attn_q      = get_mat(lp + "attn.q");
                lw.attn_k      = get_mat(lp + "attn.k");
                lw.attn_v      = get_mat(lp + "attn.v");
                lw.attn_q_norm = get_f32(lp + "attn.q_norm");
                lw.attn_k_norm = get_f32(lp + "attn.k_norm");
                lw.attn_o      = get_mat(lp + "attn.o");
                lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
                lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
                lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
            }
            lw.moe_router  = get_mat(lp + "moe.router");
            lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
            lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
            lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
            lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? (df_lm_q4_compact ? " + compact DF2-Q4 LM" : " + 0.27 GiB DF2-Q4 LM") : "", now_sec() - t0);

        // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
        if (!dflash_path.empty()) {
            Q4IQFile df;
            df.open(dflash_path);
            size_t df_gpu_bytes = 0, df_max_raw = 0;
            std::vector<std::string> df_gpu_names;
            for (const auto& kv : df.map) {
                if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                df_gpu_names.push_back(kv.first);
                const auto& e = kv.second;
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type)) : e.nbytes;
                df_gpu_bytes += align256(bsz);
                if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
            }
            std::sort(df_gpu_names.begin(), df_gpu_names.end());
            CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
            uint8_t* d_df_tmp = nullptr;
            if (df_max_raw > 0) CUDA_CHECK(cudaMalloc(&d_df_tmp, df_max_raw));
            std::unordered_map<std::string, uint8_t*> df_ptrs;
            std::unordered_map<std::string, bool> df_packed;
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : df_gpu_names) {
                const auto& e = df.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                df.read_tensor_host(name, hbuf.data());
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                if (can_p) {
                    CUDA_CHECK(cudaMemcpy(d_df_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = (N >> 4) * (K >> 5);
                    if (e.ggml_type == GGML_TYPE_Q4_0) k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    else                               k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = true;
                    cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_df_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = false;
                    cur += align256(e.nbytes);
                }
            }
            if (d_df_tmp) CUDA_CHECK(cudaFree(d_df_tmp));
            // pred_cb + succ_cb in zero-copy UVA pinned RAM (0 MiB VRAM!)
            const auto& ep = df.entry("sel.pred_cb");
            const auto& es = df.entry("sel.succ_cb");
#ifdef _WIN32
            const void *dev_p_cb = nullptr, *dev_s_cb = nullptr;
            if (win_df_pred_mmap.open_and_pin(dflash_path, ep.offset, ep.nbytes, &dev_p_cb) &&
                win_df_succ_mmap.open_and_pin(dflash_path, es.offset, es.nbytes, &dev_s_cb)) {
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_p_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(dev_s_cb);
            } else {
                win_df_pred_mmap.close();
                win_df_succ_mmap.close();
#else
            {
#endif
                size_t cb_tot = align256(ep.nbytes) + align256(es.nbytes);
                CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, cb_tot, cudaHostAllocMapped));
                df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
                df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
                void* dev_cb = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
                d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
                d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));
            }

            auto df_mat = [&](const std::string& name) -> GMat {
                const auto& e = df.entry(name);
                GMat m; m.ptr = df_ptrs.at(name); m.gtype = e.ggml_type;
                m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes; m.row_bytes = e.nbytes / (size_t)m.N;
                m.is_s8tc = df_packed[name];
                return m;
            };
            df_fc        = df_mat("fc");
            df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
            df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
            df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                std::string dp = "D" + std::to_string(l) + ".";
                auto& dl = df_layers[l];
                dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
                dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
                dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
                dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
                dl.qkv        = df_mat(dp + "qkv");
                dl.o          = df_mat(dp + "o");
                dl.gu         = df_mat(dp + "gu");
                dl.dn         = df_mat(dp + "dn");
                dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
                dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
                dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
                dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
            }
            df.close();
            has_dflash = true;
            printf("Loaded DFlash2 drafter (%.1f MiB VRAM + 0-VRAM UVA codebooks)\n", df_gpu_bytes / 1048576.0);
        }

        // 3. Load optional Control Vector (--cvec)
        if (!cvec_path.empty()) {
            Q4IQFile cf;
            cf.open(cvec_path);
            std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
            cf.read_tensor_host("cvec.dirs", dirs.data());
            cf.read_tensor_host("cvec.scales", h_cvec_scales);
            CUDA_CHECK(cudaMalloc(&d_cvec_dirs, dirs.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
            cf.close();
            has_cvec = true;
            printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
        }

        // 4. Load PLE table: --ple-io ram (full zero-copy UVA pinned RAM, default)
        //    or direct (Linux O_DIRECT: fd + bounded per-batch staging, page cache bypassed)
        {
            double tp = now_sec();
            PleGgufInfo pinfo;
            if (!ple_parse_gguf(ple_gguf_path, pinfo, true)) {
                fprintf(stderr, "ERROR: %s\n", pinfo.err.c_str());
                std::exit(1);
            }
            ple_fmt = ple_fmt_of_type(pinfo.ggml_type);  // IQ4_NL / Q8_0 / BF16 (parse validated)
            ple_row_bytes = pinfo.row_bytes;
            if (pinfo.rows != (uint64_t)PLE_N_ROWS) {
                fprintf(stderr, "ERROR: PLE GGUF rows=%llu, expected %lld for the Qwen4 PLE pack (%s)\n",
                        (unsigned long long)pinfo.rows, (long long)PLE_N_ROWS, ple_gguf_path.c_str());
                std::exit(1);
            }
            // Host copies of the pack's hash constants (mirror of the device arrays) — both I/O modes
            h_ple_mult.resize(3); h_ple_offs.resize(16); h_ple_vsz.resize(16);
            {
                const auto& em = mf.entry("ple.multipliers");
                const auto& eo = mf.entry("ple.offsets");
                const auto& ev = mf.entry("ple.vocab_sizes");
                if (em.nbytes != 24 || eo.nbytes != 128 || ev.nbytes != 128) {
                    fprintf(stderr, "ERROR: ple.* metadata arrays malformed in %s\n", model_path.c_str());
                    std::exit(1);
                }
                mf.read_tensor_host("ple.multipliers", h_ple_mult.data());
                mf.read_tensor_host("ple.offsets",     h_ple_offs.data());
                mf.read_tensor_host("ple.vocab_sizes", h_ple_vsz.data());
            }
            for (int h = 0; h < PLE_NUM_HEADS; ++h) {
                if (h_ple_offs[h] < 0 || h_ple_vsz[h] <= 0 ||
                    h_ple_offs[h] + h_ple_vsz[h] > (int64_t)pinfo.rows) {
                    fprintf(stderr, "ERROR: PLE head %d range [%lld, %lld) exceeds table rows %llu\n",
                            h, (long long)h_ple_offs[h], (long long)(h_ple_offs[h] + h_ple_vsz[h]),
                            (unsigned long long)pinfo.rows);
                    std::exit(1);
                }
            }
            if (ple_io == "direct") {
#if defined(__linux__) || defined(_WIN32)
                std::string derr;
                if (!ple_direct.open(ple_gguf_path, pinfo, derr)) {
                    fprintf(stderr, "ERROR: %s\n", derr.c_str());
                    std::exit(1);
                }
                ple_direct_mode = true;
                ple_stage_rows = (size_t)std::max(std::max(pf_chunk, max_verify_T), 8) * 16;
                CUDA_CHECK(cudaHostAlloc(&h_ple_stage, ple_stage_rows * ple_row_bytes, cudaHostAllocMapped));
                CUDA_CHECK(cudaHostGetDevicePointer(&d_ple_stage, h_ple_stage, 0));
                ple_row_scratch.resize(ple_stage_rows);
                CUDA_CHECK(cudaEventCreateWithFlags(&ple_stage_ev, cudaEventDisableTiming));
                if (ple_cache_rows && !ple_direct.set_row_cache(ple_cache_rows, derr)) {
                    fprintf(stderr, "ERROR: %s\n", derr.c_str());
                    std::exit(1);
                }
                ple_preload_on = true;
                if (const char* ppe = std::getenv("QWEN4_PLE_PRELOAD")) ple_preload_on = !(ppe[0] == '0');
                ple_prefetch = prefetch_ple;
#if defined(_WIN32)
                printf("PLE %s table (%.2f GiB on disk) via Windows unpinned mmap: "
                       "staging %.1f MiB/batch, 0.00 GiB pinned RAM (%.2fs)\n",
                       ple_fmt_name(ple_fmt), pinfo.table_bytes / 1073741824.0,
                       ple_stage_rows * ple_row_bytes / 1048576.0, now_sec() - tp);
#else
                printf("PLE %s table (%.2f GiB on disk) via direct I/O (fd %d, alg %u B): "
                       "staging %.1f MiB/batch, page cache bypassed, table NOT resident in RAM (%.2fs)\n",
                       ple_fmt_name(ple_fmt), pinfo.table_bytes / 1073741824.0, ple_direct.fd,
                       ple_direct.alg, ple_stage_rows * ple_row_bytes / 1048576.0, now_sec() - tp);
                printf("PLE direct: row cache %zu rows (%.2f MiB data), prefetch %s\n",
                       ple_cache_rows, ple_cache_rows * ple_row_bytes / 1048576.0,
                       ple_prefetch ? "on" : "off");
#endif
#else
                fprintf(stderr, "ERROR: --ple-io direct is only supported on Linux and Windows builds\n");
                std::exit(1);
#endif
            } else if (ple_io == "ram") {
                uint64_t ple_bytes = pinfo.table_bytes;
                // Feasibility guard: the whole table must fit in available RAM (pinned, unswappable)
                {
                    unsigned long long mem_avail_kb = 0;
                    FILE* mif = fopen("/proc/meminfo", "r");
                    if (mif) {
                        char line[256];
                        while (fgets(line, sizeof(line), mif))
                            if (sscanf(line, "MemAvailable: %llu kB", &mem_avail_kb) == 1) break;
                        fclose(mif);
                    }
                    if (mem_avail_kb && ple_bytes + (2ULL << 30) > mem_avail_kb * 1024ULL) {
                        fprintf(stderr,
                                "ERROR: --ple-io ram needs %.2f GiB (+2 GiB headroom) for the PLE table but only "
                                "%.2f GiB is available. Use --ple-io direct (Linux) or free memory.\n",
                                ple_bytes / 1073741824.0, mem_avail_kb * 1024.0 / 1073741824.0);
                        std::exit(1);
                    }
                }
#ifdef _WIN32
                const void* dev_mapped = nullptr;
                if (win_ple_mmap.open_and_pin(ple_gguf_path, pinfo.data_off, ple_bytes, &dev_mapped)) {
                    d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_mapped);
                    printf("Loaded PLE %s table (%.2f GiB) via zero-copy UVA mmap in %.2fs\n",
                           ple_fmt_name(ple_fmt), ple_bytes / 1073741824.0, now_sec() - tp);
                } else
#endif
                {
                    if (!alloc_numa_interleaved_mapped(&h_ple_uva, ple_bytes)) {
                        fprintf(stderr, "ERROR: Failed to allocate pinned PLE buffer (%.2f GiB)\n", ple_bytes / 1073741824.0);
                        std::exit(1);
                    }
                    FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
                    fseeko(pf, (int64_t)pinfo.data_off, SEEK_SET);
                    size_t done = 0;
                    while (done < ple_bytes) {
                        size_t chunk = std::min<size_t>(ple_bytes - done, 256ULL << 20);
                        size_t got = fread(h_ple_uva + done, 1, chunk, pf);
                        if (got == 0) { fprintf(stderr, "Short PLE read\n"); std::exit(1); }
                        done += got;
                    }
                    fclose(pf);
                    void* dev_p = nullptr;
                    CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
                    d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_p);
                    printf("Loaded PLE %s table (%.2f GiB) into zero-copy UVA RAM in %.2fs\n",
                           ple_fmt_name(ple_fmt), ple_bytes / 1073741824.0, now_sec() - tp);
                }
            } else {
                fprintf(stderr, "ERROR: --ple-io must be ram|direct (got '%s')\n", ple_io.c_str());
                std::exit(1);
            }
        }

        // 5. Auto-select highest-precision KV mode & allocate states + KV + scratch!
        max_seq = req_max_seq;
        max_groups = (max_seq + 3) / 4;
        if (req_kv_mode >= 0) {
            kv_mode = req_kv_mode;
        } else {
            // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
            if (eff_total_b >= (20ULL << 30)) {
                if (max_seq <= 65536) kv_mode = 0;
                else if (max_seq <= 524544) kv_mode = 1;
                else kv_mode = 2;
            } else if (eff_total_b >= (10ULL << 30)) {
                kv_mode = (max_seq <= 131072) ? 1 : 2;
            } else if (eff_total_b >= (7ULL << 30)) {
                kv_mode = 2; // 8 GB GPU tier: INT4 KV host-offloaded with small VRAM prefix
            } else {
                kv_mode = 2; // 6 GB GPU tier: INT4 KV preserves VRAM for hot experts!
            }
        }
        allocate_states_and_scratch(!disable_wy && eff_total_b >= (5ULL << 30), eff_total_b < (20ULL << 30));

        // 6. Auto-Resident Expert Placement (100% VRAM on >=16GB; Wave 9 Hybrid CPU+GPU + Adaptive Cache + DMA Prefill on <=12GB!)
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        size_t res_b = (size_t)((eff_total_b < (10ULL << 30) && vram_reserve_mb == 384) ? 224 : vram_reserve_mb) << 20;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }

        // Check whether all experts fit in VRAM; if not and all layers support Hybrid CPU+DMA, enable Wave 9 Hybrid Offload!
        auto gtype_supports_hybrid = [](uint32_t gt) -> bool {
            return gtype_supports_moe_stile(gt) || gtype_supports_moe_s8tc(gt);
        };
        size_t all_exp_aligned_bytes = 0, max_bsz_a = 0;
        bool all_hybrid = true;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            size_t bsz_a = align256(layers[l].blob_bytes);
            all_exp_aligned_bytes += (size_t)NUM_EXPERTS * bsz_a;
            if (bsz_a > max_bsz_a) max_bsz_a = bsz_a;
            if (!gtype_supports_hybrid(layers[l].gu_type) || !gtype_supports_hybrid(layers[l].dn_type)) {
                all_hybrid = false;
            }
        }
        bool want_hybrid = (all_exp_aligned_bytes > avail_for_exp) && all_hybrid;
        size_t stage_reserve = want_hybrid ? ((size_t)PF_BUFS * PF_STAGE_CAP * max_bsz_a + (4ULL << 20)) : 0ULL;
        if (want_hybrid && avail_for_exp > stage_reserve + (256ULL << 20)) {
            avail_for_exp -= stage_reserve;
        } else {
            want_hybrid = false;
        }

        // Build priority order of (layer, expert) from Q4EP measured histogram if present!
        std::vector<std::pair<int, int>> order;
        order.reserve(NUM_LAYERS * NUM_EXPERTS);
        std::vector<uint32_t> prof_cnts(NUM_LAYERS * NUM_EXPERTS, 0);
        bool loaded_prof = false;
        if (!exp_prof_path.empty()) {
            FILE* ef = fopen(exp_prof_path.c_str(), "rb");
            if (ef) {
                uint32_t magic = 0;
                if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                    if (fread(prof_cnts.data(), 4, prof_cnts.size(), ef) == prof_cnts.size()) {
                        std::vector<std::pair<uint32_t, int>> ranked;
                        ranked.reserve(prof_cnts.size());
                        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
                            ranked.push_back({prof_cnts[idx], idx});
                        }
                        std::stable_sort(ranked.begin(), ranked.end(),
                            [](const auto& a, const auto& b){ return a.first > b.first; });
                        for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                        loaded_prof = true;
                    }
                }
                fclose(ef);
            }
        }
        h_prof_cnts = prof_cnts;
        if (!loaded_prof) {
            order.clear();
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    order.push_back({l, e});
        }

        // Partition experts into VRAM vs Host RAM
        std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
        size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
        vram_experts = 0;
        for (const auto& le : order) {
            size_t bsz = align256(layers[le.first].blob_bytes);
            if (vram_exp_bytes + bsz <= avail_for_exp) {
                in_vram[le.first * 256 + le.second] = true;
                vram_exp_bytes += bsz;
                vram_experts++;
            } else {
                uva_exp_bytes += bsz;
            }
        }

        double te = now_sec();
        // Allocate host-mapped UVA/hybrid expert buffer BEFORE the large VRAM expert slab so
        // Windows WDDM does not starve GART/page-table mappings after VRAM reaches ~98%.
        if (want_hybrid) {
            // NUMA-interleaved pinned host allocation for ALL experts (4x higher RAM BW on multi-NUMA EPYC, 0 D2H on eviction!)
            if (alloc_numa_interleaved_mapped(&h_exp_all, all_exp_aligned_bytes)) {
                hybrid_offload = true;
                void* dp = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_all, 0));
                d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
            } else {
                // Low host RAM fallback -> standard static UVA
                cudaGetLastError();
                want_hybrid = false;
            }
        }
        if (!hybrid_offload && uva_exp_bytes > 0) {
            if (!cuda_host_alloc_mapped_retry(reinterpret_cast<void**>(&h_exp_uva), uva_exp_bytes)) {
                fprintf(stderr, "ERROR: unable to allocate %.2f GiB of mapped host memory for cold experts\n",
                        (double)uva_exp_bytes / 1073741824.0);
                std::exit(1);
            }
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
            d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        }
        if (vram_exp_bytes > 0) CUDA_CHECK(cudaMalloc(&d_exp_vram, vram_exp_bytes));
        CUDA_CHECK(cudaMalloc(&d_exp_ptr_slab, (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t*)));

        // Seed initial EMA scores from profile for Adaptive VRAM Expert Cache
        uint32_t max_pc = 1;
        for (auto c : prof_cnts) if (c > max_pc) max_pc = c;
        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
            exp_vram_slot[idx] = -1;
            h_exp_in_vram[idx] = in_vram[idx] ? 1 : 0;
            exp_ema[idx] = loaded_prof ? (0.3f + 2.5f * ((float)prof_cnts[idx] / (float)max_pc)) : 0.5f;
        }
        if (hybrid_offload) {
            slot_owner.assign(vram_experts, -1);
            slot_byte_off.assign(vram_experts, 0);
            slot_cap.assign(vram_experts, 0);
        }

        size_t v_cur = 0, u_cur = 0, all_cur = 0;
        int slot_cur = 0;
        std::vector<uint8_t> layer_buf;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            std::string bname = "L" + std::to_string(l) + ".moe.blobs";
            const auto& e_ent = mf.entry(bname);
            if (layer_buf.size() < e_ent.nbytes) layer_buf.resize(e_ent.nbytes);
            mf.read_tensor_host(bname, layer_buf.data());
            size_t bsz = layers[l].blob_bytes;
            size_t bsz_a = align256(bsz);
            uint32_t l_gu_t = layers[l].gu_type;
            uint32_t l_dn_t = layers[l].dn_type;
            bool rp_gu = gtype_supports_moe_stile(l_gu_t);
            bool rp_dn = gtype_supports_moe_stile(l_dn_t);
            if (rp_gu || rp_dn) {
                const size_t up_off_l = layers[l].up_off;
                const size_t dn_off_l = layers[l].dn_off;
                auto worker = [&](int e0, int e1) {
                    for (int e = e0; e < e1; ++e) {
                        uint8_t* ptr = layer_buf.data() + (size_t)e * bsz;
                        if (rp_gu) {
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr,            MOE_INTER,   HIDDEN_SIZE);
                            repack_moe_matrix_to_stile_host(l_gu_t, ptr + up_off_l, MOE_INTER,   HIDDEN_SIZE);
                        }
                        if (rp_dn) {
                            repack_moe_matrix_to_stile_host(l_dn_t, ptr + dn_off_l, HIDDEN_SIZE, MOE_INTER);
                        }
                    }
                };
                std::thread t0(worker,   0,  64);
                std::thread t1(worker,  64, 128);
                std::thread t2(worker, 128, 192);
                worker(192, 256);
                t0.join(); t1.join(); t2.join();
            }
            const uint8_t* h_ptrs[NUM_EXPERTS];
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                const int idx = l * NUM_EXPERTS + e;
                const uint8_t* src = layer_buf.data() + (size_t)e * bsz;
                exp_blob_size[idx] = bsz;
                if (hybrid_offload) {
                    memcpy(h_exp_all + all_cur, src, bsz);
                    h_exp_host_ptrs[idx] = h_exp_all + all_cur;
                    if (in_vram[idx]) {
                        CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                        h_ptrs[e] = d_exp_vram + v_cur;
                        exp_vram_slot[idx] = slot_cur;
                        slot_owner[slot_cur] = idx;
                        slot_byte_off[slot_cur] = v_cur;
                        slot_cap[slot_cur] = bsz_a;
                        slot_cur++;
                        v_cur += bsz_a;
                    } else {
                        h_ptrs[e] = d_exp_uva_dev + all_cur;
                    }
                    h_ptrs_mirror[l][e] = h_ptrs[e];
                    all_cur += bsz_a;
                } else if (in_vram[idx]) {
                    CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                    h_ptrs[e] = d_exp_vram + v_cur;
                    v_cur += bsz_a;
                } else {
                    memcpy(h_exp_uva + u_cur, src, bsz);
                    h_ptrs[e] = d_exp_uva_dev + u_cur;
                    u_cur += bsz_a;
                }
            }
            layers[l].d_exp_ptrs = d_exp_ptr_slab + (size_t)l * NUM_EXPERTS;
            CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        mf.close();

        if (hybrid_offload) {
            CUDA_CHECK(cudaMalloc(&d_exp_in_vram,   NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemcpy(d_exp_in_vram, h_exp_in_vram, NUM_LAYERS * NUM_EXPERTS, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_step_exp_hits, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(d_step_exp_hits, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_seq,     sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_doorbell_exp_seq, 4 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_seq,     0, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_doorbell_exp_seq, 0, 4 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_dec_exp_ptrs,     NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMalloc(&d_gpu_cold_ids,     PF_STAGE_CAP * sizeof(int)));
            cap_buckets.clear();
            for (int s = 0; s < vram_experts; ++s) {
                size_t cap = slot_cap[s];
                bool found = false;
                for (auto& b : cap_buckets) {
                    if (b.cap == cap) { b.slots.push_back(s); found = true; break; }
                }
                if (!found) {
                    CapBucket nb; nb.cap = cap; nb.slots.push_back(s);
                    cap_buckets.push_back(std::move(nb));
                }
            }
            CUDA_CHECK(cudaHostAlloc(&h_doorbell, sizeof(HybridMoEDoorbell), cudaHostAllocMapped));
            memset(h_doorbell, 0, sizeof(HybridMoEDoorbell));
            void* dp_db = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp_db, h_doorbell, 0));
            d_doorbell = reinterpret_cast<HybridMoEDoorbell*>(dp_db);

            for (int b = 0; b < PF_BUFS; ++b) {
                CUDA_CHECK(cudaMalloc(&d_pf_stage[b],      (size_t)PF_STAGE_CAP * max_bsz_a));
                CUDA_CHECK(cudaMalloc(&d_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_stage_ptrs[b], NUM_EXPERTS * sizeof(uint8_t*), cudaHostAllocDefault));
                memset(h_pf_stage_ptrs[b], 0, NUM_EXPERTS * sizeof(uint8_t*));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_exp[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_start[b], PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_tile_cnt[b],   PF_TILE_CAP * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_pf_n_tiles[b],    sizeof(int)));
                CUDA_CHECK(cudaHostAlloc(&h_pf_tile_buf[b], (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));
            }
            CUDA_CHECK(cudaHostAlloc(&h_pf_exp_off, 257 * sizeof(int), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostAlloc(&h_pf_hot_buf, (3 * PF_TILE_CAP + 1) * sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pf_exp_off_mapped), h_pf_exp_off, 0));
            CUDA_CHECK(cudaHostAlloc(&h_pf_class_buf, 6144, cudaHostAllocMapped));
            memset(h_pf_class_buf, 0, 6144);
            CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_pf_class_buf), h_pf_class_buf, 0));
            {
                int* hbase = h_pf_class_buf;
                int* dbase = d_pf_class_buf;
                h_pf_miss_exp_pin  = hbase + 0;    d_pf_miss_exp_pin  = dbase + 0;
                h_pf_miss_slot_pin = hbase + 256;  d_pf_miss_slot_pin = dbase + 256;
                h_pf_ovf_exp_pin   = hbase + 512;  d_pf_ovf_exp_pin   = dbase + 512;
                h_pf_ovf_slot_pin  = hbase + 768;  d_pf_ovf_slot_pin  = dbase + 768;
                h_pf_miss_cnt_pin  = hbase + 1024; d_pf_miss_cnt_pin  = dbase + 1024;
                h_pf_ovf_cnt_pin   = hbase + 1025; d_pf_ovf_cnt_pin   = dbase + 1025;
                h_pf_class_flag    = reinterpret_cast<uint32_t*>(hbase + 1026);
                d_pf_class_flag    = reinterpret_cast<uint32_t*>(dbase + 1026);
                h_pf_ovf_safe_pin  = hbase + 1027; d_pf_ovf_safe_pin  = dbase + 1027;
            }

            uint32_t gu_t[NUM_LAYERS], dn_t[NUM_LAYERS];
            size_t gu_rb[NUM_LAYERS], dn_rb[NUM_LAYERS], up_o[NUM_LAYERS], dn_o[NUM_LAYERS];
            for (int l = 0; l < NUM_LAYERS; ++l) {
                gu_t[l]  = layers[l].gu_type;      dn_t[l]  = layers[l].dn_type;
                gu_rb[l] = layers[l].gu_row_bytes; dn_rb[l] = layers[l].dn_row_bytes;
                up_o[l]  = layers[l].up_off;       dn_o[l]  = layers[l].dn_off;
            }
            int req_cpu = 0;
            if (const char* ev = std::getenv("QWEN4_CPU_THREADS")) req_cpu = std::atoi(ev);
            cpu_pool.start(h_doorbell, h_exp_host_ptrs, gu_t, dn_t, gu_rb, dn_rb, up_o, dn_o, req_cpu);
        }

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
        printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, %s RAM = %.2f GiB, profile=%s%s) loaded in %.2fs\n",
               vram_experts, total_experts, 100.0 * vram_experts / total_experts,
               vram_exp_bytes / 1073741824.0,
               hybrid_offload ? "Hybrid-CPU+DMA" : "UVA",
               (hybrid_offload ? all_exp_aligned_bytes : uva_exp_bytes) / 1073741824.0,
               loaded_prof ? "yes" : "round-robin",
               hybrid_offload ? (cpu_pool.use_avx2 ? ", AVX2+AdaptCache" : ", Scalar+AdaptCache") : "",
               now_sec() - te);
        if (hybrid_offload) {
            printf("Wave 9 Hybrid Offload ON: %d CPU threads (%s) + %d-slot Adaptive VRAM Cache + 2x%d DMA Prefill Staging\n",
                   cpu_pool.n_threads, cpu_pool.use_avx2 ? "AVX2+FMA exact-INT8" : "scalar", vram_experts, PF_STAGE_CAP);
        }
        printf("Ready! max_seq=%d (%s KV, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               max_seq, kv_str, (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0);

        // Build per-layer prefill expert lookahead lists (all currently non-resident
        // experts, enumerated into the 256 stage slots) used to prefetch cold
        // experts behind each layer's GDN/QSA/HC compute before MoE launch.
        pf_pred_exp.assign(NUM_LAYERS, {});
        if (hybrid_offload) {
            {
                auto meta_align = [](size_t x) { return (x + 255u) & ~size_t(255u); };
                size_t meta_sz = 0;
                size_t o_pred_slot   = meta_sz; meta_sz += meta_align((size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(int16_t));
                size_t o_exp_off     = meta_sz; meta_sz += meta_align(257 * sizeof(int));
                size_t o_stage_bases = meta_sz; meta_sz += meta_align(PF_BUFS * sizeof(uint8_t*));
                size_t o_miss_exp    = meta_sz; meta_sz += meta_align(PF_PRED_MAX * sizeof(int));
                size_t o_miss_slot   = meta_sz; meta_sz += meta_align(PF_PRED_MAX * sizeof(int));
                size_t o_miss_cnt    = meta_sz; meta_sz += meta_align(sizeof(int));
                size_t o_ovf_exp     = meta_sz; meta_sz += meta_align(NUM_EXPERTS * sizeof(int));
                size_t o_ovf_slot    = meta_sz; meta_sz += meta_align(NUM_EXPERTS * sizeof(int));
                size_t o_ovf_cnt     = meta_sz; meta_sz += meta_align(sizeof(int));
                size_t o_prompt_hits = meta_sz; meta_sz += meta_align((size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t));
                CUDA_CHECK(cudaMalloc(&d_pf_meta, meta_sz));
                d_pf_pred_slot  = reinterpret_cast<int16_t*>(d_pf_meta + o_pred_slot);
                d_pf_exp_off_dev = reinterpret_cast<int*>(d_pf_meta + o_exp_off);
                d_pf_stage_bases = reinterpret_cast<uint8_t**>(d_pf_meta + o_stage_bases);
                d_pf_miss_exp   = reinterpret_cast<int*>(d_pf_meta + o_miss_exp);
                d_pf_miss_slot  = reinterpret_cast<int*>(d_pf_meta + o_miss_slot);
                d_pf_miss_cnt   = reinterpret_cast<int*>(d_pf_meta + o_miss_cnt);
                d_pf_ovf_exp    = reinterpret_cast<int*>(d_pf_meta + o_ovf_exp);
                d_pf_ovf_slot   = reinterpret_cast<int*>(d_pf_meta + o_ovf_slot);
                d_pf_ovf_cnt    = reinterpret_cast<int*>(d_pf_meta + o_ovf_cnt);
                CUDA_CHECK(cudaHostAlloc(&h_pf_prompt_hits_map, sizeof(h_pf_prompt_hits), cudaHostAllocMapped));
                void* hits_dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&hits_dev_p, h_pf_prompt_hits_map, 0));
                d_pf_prompt_hits_dev = reinterpret_cast<int32_t*>(hits_dev_p);
                uint8_t* hb[PF_BUFS];
                for (int i = 0; i < PF_BUFS; ++i) hb[i] = d_pf_stage[i];
                CUDA_CHECK(cudaMemcpy(d_pf_stage_bases, hb, PF_BUFS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(d_pf_prompt_hits_dev, 0, (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t)));
                rebuild_pf_pred_tables(stream);
            }
        }
        CUDA_CHECK(cudaEventRecord(ev_pf_free, stream));
        // Request full 100 KB shared-memory carveout for high-shared prefill kernels so
        // 3 blocks/SM (WY prep/state) fit instead of the default carveout.
        cudaFuncSetAttribute(k_pf_gdn_wy_prep_iq, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_pf_gdn_wy_state_and_out_iq, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        // KV_MODE=3 (staged INT4 spill / long-context QSA) uses 24 KB smem; full carveout
        // lifts residency from 2-3 to 4 blocks/SM on sm_86.
        cudaFuncSetAttribute(k_qsa_gqa8_f16tc_iq<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(k_qsa_gqa8_prefill_mixed_perm, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        // Warm up cuBLAS BF16-TC + FP16-TC kernels during init() so the very first cold prefill pays ZERO JIT overhead!
        {
            float al = 1.0f, be = 0.0f;
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            int wb = pf_chunk;
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 264, wb, 8192, &al,
                d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
                d_hc_down_inj_f32, CUDA_R_32F, 264, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
                d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
                d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (d_pf_A_f16 != nullptr) {
                CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                    d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                    d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                // Prime cublasLt heuristic/JIT for every prefill FP16 GEMM shape.
                half* Ww = reinterpret_cast<half*>(d_pf_W_bf16);
                const half* Xn = reinterpret_cast<const half*>(d_normed);
                matmul_lt_half(264,   wb, 8192, Ww, Xn, reinterpret_cast<half*>(d_hc_down_inj_f32), al16, be16, stream);
                matmul_lt_half(12288, wb, 2048, Ww, d_pf_A_f16, reinterpret_cast<half*>(d_gdn_qkvz), al16, be16, stream);
                matmul_lt_half(8192,  wb, 2048, Ww, Xn, reinterpret_cast<half*>(d_hyper), al16, be16, stream);
                matmul_lt_half(512,   wb, 2048, Ww, Xn, reinterpret_cast<half*>(d_mixed), al16, be16, stream);
                matmul_lt_half(640,   wb, 2048, Ww, Xn, reinterpret_cast<half*>(d_mixed), al16, be16, stream);
                matmul_lt_half(2048,  wb, 4096, Ww, d_pf_A_f16, reinterpret_cast<half*>(d_mixed), al16, be16, stream);
                matmul_lt_half(2048,  wb, 512,  Ww, Xn, reinterpret_cast<half*>(d_mixed), al16, be16, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        // Warmup done with the big prefill scratch; decode graphs bind to the tiny decode slab.
        apply_scratch(dec_scratch.p);

        if (kv_mode == 2 && kv_prefix_i8) {
            if (const char* pse = std::getenv("QWEN4_KV_POOL_SETS")) {
                int v = std::atoi(pse);
                if (v == 0) kv_pool_sets = 0;
                else if (v >= 256 && v <= 8192 && (v & (v - 1)) == 0) kv_pool_sets = v;
            }
            kv_pool_slots = kv_pool_sets * 2;
            if (kv_pool_sets > 0) {
                CUDA_CHECK(cudaMalloc(&d_kv_pool_slots, NUM_QSA_LAYERS * sizeof(void*)));
                CUDA_CHECK(cudaMalloc(&d_kv_tags_slots, NUM_QSA_LAYERS * sizeof(void*)));
                CUDA_CHECK(cudaMemset(d_kv_pool_slots, 0, NUM_QSA_LAYERS * sizeof(void*)));
                CUDA_CHECK(cudaMemset(d_kv_tags_slots, 0, NUM_QSA_LAYERS * sizeof(void*)));
            }
        }
        {
            const char* pme = std::getenv("QWEN4_PREFIX_GPU_MIRROR");
            if (!(pme && pme[0] == '0')) prefix_cache.enable_gpu_mirror();
        }
        prefix_cache.init(prefix_cache_slots, has_dflash);
        reset_state();
        capture_graphs();
#ifdef _WIN32
        {
            size_t post_free = 0, post_total = 0;
            if (cudaMemGetInfo(&post_free, &post_total) == cudaSuccess && post_free < (192ULL << 20)) {
                printf("  [WDDM-WARN] Only %.2f GiB VRAM free after graph capture (reserve=%d MiB); Windows WDDM may silently page VRAM!\n"
                       "              Consider increasing --vram-reserve-mb (e.g. %d).\n",
                       post_free / 1073741824.0, vram_reserve_mb, vram_reserve_mb + 256);
            }
        }
#endif
        // Preload PLE rows into the OS file cache only after all large pinned host
        // allocations (cold experts, KV slab, scratch) are done, otherwise those
        // allocations evict the cached pages before decode even starts.
        if (ple_direct_mode && ple_preload_on) {
            cudaStream_t warm_stream = nullptr;
            uint32_t* h_warm_stop = nullptr;
            uint32_t* d_warm_stop = nullptr;
            bool warm_started = false;
            if (cudaStreamCreateWithFlags(&warm_stream, cudaStreamNonBlocking) == cudaSuccess &&
                cudaHostAlloc(&h_warm_stop, sizeof(uint32_t), cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer((void**)&d_warm_stop, h_warm_stop, 0) == cudaSuccess) {
                *h_warm_stop = 0;
                k_gpu_keepwarm<<<dim3(std::max(1, num_sms) * 4), 256, 0, warm_stream>>>(d_warm_stop);
                warm_started = true;
            }
            double psec = 0.0; uint64_t pbytes = 0;
            std::string perr;
            const double pt0 = now_sec();
            if (ple_direct.preload_table(perr, &psec, &pbytes)) {
                if (pbytes)
                    fprintf(stderr, "[qwen4_fast_iq] PLE table preloaded into OS RAM cache: %.2f GiB in %.2fs (wall %.2fs)\n",
                            (double)pbytes / 1073741824.0, psec, now_sec() - pt0);
#ifdef _WIN32
                static const bool ple_prefault_on = []() {
                    const char* e = std::getenv("QWEN4_PLE_PREFAULT");
                    return e && e[0] == '1';
                }();
                if (ple_prefault_on) {
                    double fsec = 0.0; std::string ferr;
                    const double ft0 = now_sec();
                    if (ple_direct.prefault_table(ferr, &fsec)) {
                        fprintf(stderr, "[qwen4_fast_iq] PLE table PTEs prefaulted in %.2fs (wall %.2fs)\n",
                                fsec, now_sec() - ft0);
                    } else {
                        fprintf(stderr, "[qwen4_fast_iq] WARN: PLE prefault skipped: %s\n", ferr.c_str());
                    }
                }
#endif
            } else {
                fprintf(stderr, "[qwen4_fast_iq] WARN: PLE preload skipped: %s\n", perr.c_str());
            }
            if (warm_started) {
                *(volatile uint32_t*)h_warm_stop = 1;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                cudaStreamSynchronize(warm_stream);
                cudaStreamDestroy(warm_stream);
                cudaFreeHost(h_warm_stop);
            } else if (warm_stream != nullptr) {
                cudaStreamDestroy(warm_stream);
            }
        }
        warmup_prefill_kernels();
    }

    // Pre-load the MoE prefill kernel specializations into the CUDA context before
    // the first timed prompt. Lazy function loading on the first launch of each
    // quantization type otherwise stalls the stream ~1.3-1.7 ms per specialization.
    // n_tiles=0 makes each warm launch exit immediately without touching weights.
    void warmup_prefill_kernels() {
        if (!hybrid_offload || d_pf_n_tiles[0] == nullptr) return;
        CUDA_CHECK(cudaMemsetAsync(d_pf_n_tiles[0], 0, sizeof(int), stream));
        bool seen_gu[256] = {}, seen_dn[256] = {};
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const uint32_t gt = layers[l].gu_type;
            if (gt < 256 && !seen_gu[gt]) {
                seen_gu[gt] = true;
                if (gtype_supports_moe_stile(gt)) {
                    q4iq::launch_moe_gu_pf_stile4(gt, 16, 1, stream,
                        nullptr, nullptr, nullptr, nullptr, d_pf_n_tiles[0],
                        nullptr, nullptr, nullptr, nullptr, nullptr, layers[l].up_off);
                } else if (gtype_supports_moe_s8tc(gt)) {
                    #define CALL_WARM_GU(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(1, 16), 256, 0, stream>>>( \
                        nullptr, nullptr, nullptr, nullptr, d_pf_n_tiles[0], nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0)
                    DISPATCH_MOE_S8TC_TYPE(gt, CALL_WARM_GU);
                    #undef CALL_WARM_GU
                }
            }
            const uint32_t dt = layers[l].dn_type;
            if (dt < 256 && !seen_dn[dt]) {
                seen_dn[dt] = true;
                if (gtype_supports_moe_stile(dt)) {
                    q4iq::launch_moe_down_pf_stile4(dt, 64, 1, stream,
                        nullptr, nullptr, nullptr, nullptr, d_pf_n_tiles[0],
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, layers[l].dn_off);
                } else if (gtype_supports_moe_s8tc(dt)) {
                    #define CALL_WARM_DN(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(1, 64), 256, 0, stream>>>( \
                        nullptr, nullptr, nullptr, nullptr, d_pf_n_tiles[0], nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0)
                    DISPATCH_MOE_S8TC_TYPE(dt, CALL_WARM_DN);
                    #undef CALL_WARM_DN
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void allocate_states_and_scratch(bool enable_wy, bool use_phase_alias = false) {
        wy_enabled = enable_wy;
        phase_alias_enabled = use_phase_alias;
        CUDA_CHECK(cudaMalloc(&d_ple_prev, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_state[i],     32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv[i],    (size_t)max_verify_T * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_save[i],    (size_t)max_verify_T * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save[i],  (size_t)max_verify_T * 12288 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        const float* h_neg_A[30];
        const float* h_dt_bias[30];
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3;
            h_neg_A[gi]   = layers[l].gdn_neg_A;
            h_dt_bias[gi] = layers[l].gdn_dt_bias;
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save_ptrs, 30 * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_ba_save_ptrs,   30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_neg_A_ptrs,     30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_dt_bias_ptrs,   30 * sizeof(const float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_state_ptrs,     30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_qkvz_save_ptrs, d_gdn_qkvz_save, 30 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_ba_save_ptrs,   d_gdn_ba_save,   30 * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_neg_A_ptrs,     h_neg_A,         30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_dt_bias_ptrs,   h_dt_bias,       30 * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_state_ptrs,     d_gdn_state,     30 * sizeof(float*),         cudaMemcpyHostToDevice));

        // KV Cache (10 QSA layers). INT4 KV is host-backed in pinned mapped RAM
        // (full 256K context) with a small VRAM prefix hot cache so short/medium
        // contexts run entirely out of HBM while long contexts spill to host RAM.
        kv_offloaded = false;
        kv_vram_cap = max_seq;
        size_t kv_host_per_layer = 0;
        uint8_t* kv_host_base_h = nullptr;
        uint8_t* kv_host_base_d = nullptr;
        kv_prefix_i8 = false;
        if (kv_mode == 2) {
            const char* offe = std::getenv("QWEN4_KV_OFFLOAD");
            bool off_req = !(offe && offe[0] == '0');
            int pref = 16384;
            if (const char* pe = std::getenv("QWEN4_KV_VRAM_TOKENS")) pref = std::atoi(pe);
            if (pref < 512) pref = 512;
            pref &= ~3;  // keep INT8/INT4 boundary aligned to QSA 4-token groups
            if (off_req && pref < max_seq) {
                kv_vram_cap = pref;
                size_t data_bytes = (size_t)max_seq * 2 * 128;
                size_t scale_bytes = (size_t)max_seq * 2 * 8 * sizeof(half);
                size_t dbytes = align256(data_bytes), sbytes = align256(scale_bytes);
                kv_host_per_layer = 2 * dbytes + 2 * sbytes;
                size_t total_host = (size_t)NUM_QSA_LAYERS * kv_host_per_layer;
                void* hb = nullptr;
                if (cuda_host_alloc_mapped_retry(&hb, total_host)) {
                    void* db = nullptr;
                    if (cudaHostGetDevicePointer(&db, hb, 0) == cudaSuccess) {
                        h_kv_offload_base = hb;
                        kv_host_base_h = reinterpret_cast<uint8_t*>(hb);
                        kv_host_base_d = reinterpret_cast<uint8_t*>(db);
                        kv_offloaded = true;
                    } else {
                        cudaFreeHost(hb);
                    }
                }
                if (!kv_offloaded) {
                    fprintf(stderr, "[qwen4_fast_iq] WARN: INT4 KV host allocation failed; keeping KV in VRAM\n");
                    kv_vram_cap = max_seq;
                } else {
                    const char* pie = std::getenv("QWEN4_KV_PREFIX_I8");
                    kv_prefix_i8 = !(pie && pie[0] == '0');
                }
            }
        }
        (void)kv_host_base_h;
        if (kv_mode == 1 || (kv_mode == 2 && kv_prefix_i8)) {
            size_t kperm_bytes = (size_t)kv_vram_cap * 2 * 256;
            if (cudaMalloc(&d_k_perm, kperm_bytes) != cudaSuccess) {
                cudaGetLastError();
                d_k_perm = nullptr;
            }
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(int8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            } else {
                const size_t vram_tok = kv_offloaded ? (size_t)kv_vram_cap : (size_t)max_seq;
                size_t kb = vram_tok * 2 * (kv_prefix_i8 ? 256 : 128) * sizeof(uint8_t);
                size_t sb = vram_tok * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
                if (kv_offloaded) {
                    size_t data_bytes = (size_t)max_seq * 2 * 128;
                    size_t scale_bytes = (size_t)max_seq * 2 * 8 * sizeof(half);
                    size_t dbytes = align256(data_bytes), sbytes = align256(scale_bytes);
                    size_t o = (size_t)q * kv_host_per_layer;
                    d_k_cache_hi[q] = kv_host_base_d + o;
                    h_k_cache_hi[q] = kv_host_base_h + o; o += dbytes;
                    d_v_cache_hi[q] = kv_host_base_d + o;
                    h_v_cache_hi[q] = kv_host_base_h + o; o += dbytes;
                    d_k_scales_hi[q] = reinterpret_cast<half*>(kv_host_base_d + o);
                    h_k_scales_hi[q] = reinterpret_cast<half*>(kv_host_base_h + o); o += sbytes;
                    d_v_scales_hi[q] = reinterpret_cast<half*>(kv_host_base_d + o);
                    h_v_scales_hi[q] = reinterpret_cast<half*>(kv_host_base_h + o);
                }
            }
            CUDA_CHECK(cudaMalloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_k_sc[q],  (size_t)max_groups * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_tail[q],  3 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_k_cache_hi_ptrs,   NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_v_cache_hi_ptrs,   NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_k_scales_hi_ptrs,  NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_v_scales_hi_ptrs,  NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMemcpy(d_k_cache_hi_ptrs,  d_k_cache_hi,  NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_cache_hi_ptrs,  d_v_cache_hi,  NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_scales_hi_ptrs, d_k_scales_hi, NUM_QSA_LAYERS * sizeof(half*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_scales_hi_ptrs, d_v_scales_hi, NUM_QSA_LAYERS * sizeof(half*), cudaMemcpyHostToDevice));
        if (kv_offloaded) {
            const size_t data_b = (size_t)kv_vram_cap * 2 * 2 * (kv_prefix_i8 ? 256 : 128);
            const size_t scale_b = (size_t)kv_vram_cap * 2 * 2 * 8 * sizeof(half);
            const size_t prefix_bytes = data_b + scale_b;
            fprintf(stderr, "[qwen4_fast_iq] INT4 KV host offload: %.2f GiB pinned RAM, %d-token %s VRAM prefix (%.1f MiB)\n",
                    (double)((size_t)NUM_QSA_LAYERS * kv_host_per_layer) / 1073741824.0,
                    kv_vram_cap, kv_prefix_i8 ? "INT8" : "INT4",
                    (double)((size_t)NUM_QSA_LAYERS * prefix_bytes) / 1048576.0);
        }
        // Wave 24D: All-10-layer QSA pointer arrays + speculative tree indexer buffer (<2 KB VRAM)
        const float* h_idx_kn[NUM_QSA_LAYERS];
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) h_idx_kn[q] = layers[q * 4 + 3].attn_idx_kn;
        CUDA_CHECK(cudaMalloc(&d_k_cache_ptrs,      NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_v_cache_ptrs,      NUM_QSA_LAYERS * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_k_scales_ptrs,     NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_v_scales_ptrs,     NUM_QSA_LAYERS * sizeof(half*)));
        CUDA_CHECK(cudaMalloc(&d_idx_tail_ptrs,     NUM_QSA_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_idx_raw_save_ptrs, NUM_QSA_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_grp_ptrs,    NUM_QSA_LAYERS * sizeof(int8_t*)));
        CUDA_CHECK(cudaMalloc(&d_idx_k_sc_ptrs,     NUM_QSA_LAYERS * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_idx_kn_ptrs,       NUM_QSA_LAYERS * sizeof(const float*)));
        CUDA_CHECK(cudaMemcpy(d_k_cache_ptrs,      d_k_cache,      NUM_QSA_LAYERS * sizeof(void*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_cache_ptrs,      d_v_cache,      NUM_QSA_LAYERS * sizeof(void*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_scales_ptrs,     d_k_scales,     NUM_QSA_LAYERS * sizeof(half*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_scales_ptrs,     d_v_scales,     NUM_QSA_LAYERS * sizeof(half*),          cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_tail_ptrs,     d_idx_tail,     NUM_QSA_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_raw_save_ptrs, d_idx_raw_save, NUM_QSA_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_k_grp_ptrs,    d_idx_k_grp,    NUM_QSA_LAYERS * sizeof(int8_t*),        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_k_sc_ptrs,     d_idx_k_sc,     NUM_QSA_LAYERS * sizeof(float*),         cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx_kn_ptrs,       h_idx_kn,       NUM_QSA_LAYERS * sizeof(const float*),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_idx_spec_k_s8, 8 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_idx_spec_k_sc, 8 * sizeof(float)));

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMalloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            }
        }

        int C = pf_chunk;
        CUDA_CHECK(cudaMalloc(&d_tok_ids, C * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_len, sizeof(int)));

        size_t exact_max_B = (size_t)std::max(max_verify_T, 64);
        CUDA_CHECK(cudaMalloc(&d_q8_8192, exact_max_B * 256 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_256,  exact_max_B * 8   * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_4096, exact_max_B * 128 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_512,  exact_max_B * 16  * sizeof(block_q8_1)));
        // Verify-only persistent d_ple_gvn (read by commit_verify_state_body after Layer 39); prefill aliases Phase A!
        CUDA_CHECK(cudaMalloc(&d_ple_gvn, (size_t)(use_phase_alias ? max_verify_T : C) * HC_DIM * sizeof(__nv_bfloat16)));

        // Score buffer rows: idx_batch tokens during prefill; decode graphs only need max_verify_T.
        idx_batch = (max_groups <= 65536) ? 128 : ((max_groups <= 131072) ? 32 : 16);
        if (const char* ibe = std::getenv("QWEN4_IDX_BATCH")) {
            int v = std::atoi(ibe);
            if (v >= 1 && v <= 128) idx_batch = v;
        }
        CUDA_CHECK(cudaMalloc(&d_topk_ids,      (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,        (size_t)C * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_cnt,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_off,       257 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act_exp,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_act,         sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok,    (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_slot,   (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_exp,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_start,    PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_cnt,      PF_TILE_CAP * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_tiles,       sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hc_part4,      (size_t)8 * exact_max_B * 260 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sk2_part,      (size_t)2 * exact_max_B * HIDDEN_SIZE * sizeof(float)));

        // Dual C-scaled scratch sets: big prefill slab is freed after prefill to
        // leave ~0.35-0.6 GiB VRAM headroom during decode; captures bind to tiny decode slab.
        alloc_scratch_set(pf_scratch, C, true);
        alloc_scratch_set(dec_scratch, std::max(1, max_verify_T), false);
        apply_scratch(pf_scratch.p);
        CUDA_CHECK(cudaMalloc(&d_sh_W_bf16, (size_t)2048 * 2048 * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&h_verify_ids_pin, 128 * sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_pos_pin, sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_ctx_len_pin, sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_anchor_pin, sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d_commit_tok_ids, 128 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_commit_pos, sizeof(int)));
        CUDA_CHECK(cudaHostAlloc(&h_commit_tok_pin, 128 * sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_commit_pos_pin, sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_commit_path_pin, 8 * sizeof(int8_t), cudaHostAllocDefault));
        if (enable_sampling) {
            using namespace q4_sample;
            int sample_chunk = std::min(max_verify_T, 16); // <= 15.9 MiB even when max_verify_T=128!
            CUDA_CHECK(cudaMalloc(&d_sample_logits, (size_t)sample_chunk * VOCAB_SIZE * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_v,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_part_i,   (size_t)max_verify_T * SAMPLE_TOPK_PARTS * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_topk_v,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_topk_i,        (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_topk_v_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(float), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_topk_i_pin, (size_t)max_verify_T * SAMPLE_TOPK * sizeof(int),   cudaHostAllocDefault));
        }

        if (has_dflash) {
            CUDA_CHECK(cudaMalloc(&d_df_x,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_xn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_c1,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_coeffs,   8 * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_qkv,      8 * 2560 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_attn,     8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_o,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_gu,       8 * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_dn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_hproj,    8 * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_10240, 64 * 320 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_2048,  64 * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_6144,  8 * 192 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_part_v,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_i,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_v,  7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_i,  7 * 16 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_anchor,   sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_block,    8 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_q_rot,    2 * 64 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_k_draft,  8 * 2 * 128 * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_df_part_m,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_l,   2 * 64 * DF_ATTN_SPLITS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_verify_len, sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_df_verify_len_pin, sizeof(int), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_tree_spec, sizeof(TreeSpecIQ)));
            CUDA_CHECK(cudaHostAlloc(&h_tree_pin, sizeof(TreeSpecIQ), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_df_block_pin, 8 * sizeof(int64_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_tree_temp, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sec_stamps, 512 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_sec_stamps, 0, 512 * sizeof(unsigned long long)));
        sec_stamp_mode = (std::getenv("QWEN4_STAMP_GRAPH") != nullptr);
        prof_prefill = (std::getenv("QWEN4_PROF_PREFILL") != nullptr);
        prof_prelude = (std::getenv("QWEN4_PROF_PRELUDE") != nullptr);
        pf_layer_prof = (std::getenv("QWEN4_PF_LAYER_PROF") != nullptr);
            CUDA_CHECK(cudaMalloc(&d_suf_hint, sizeof(SuffixHintIQ)));
            CUDA_CHECK(cudaMalloc(&d_commit_path, 8 * sizeof(int8_t)));
            k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            float t0_v = use_tree ? tree_temp : 0.0f;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_temp, &t0_v, sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
            int8_t lin_p[8] = {0,1,2,3,4,5,6,7};
            CUDA_CHECK(cudaMemcpyAsync(d_commit_path, lin_p, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
        }
    }

    struct PoolGuard {
        HybridCpuMoEPool& pool;
        bool en;
        PoolGuard(HybridCpuMoEPool& p, bool enable) : pool(p), en(enable) {
            if (en) pool.set_active(true);
        }
        ~PoolGuard() {
            if (en) pool.set_active(false);
        }
    };

    // Wave 10.5: Zero-Thrash, Async-Overlapped Adaptive Dynamic VRAM Expert Cache Swapper!
    void maybe_adapt_vram_cache(int max_swaps, float decay, bool from_prefill, bool async_copy = false) {
        if (!hybrid_offload || vram_experts <= 0) return;
        if (adapt_async_busy) {
            CUDA_CHECK(cudaStreamSynchronize(stream_adapt));
            adapt_async_busy = false;
        }
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        const int total_e = NUM_LAYERS * NUM_EXPERTS;
        const int32_t* hits = nullptr;
        cudaStream_t cstream = async_copy ? stream_copy : stream;
        if (from_prefill) {
            hits = h_pf_prompt_hits;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_step_exp_hits, d_step_exp_hits, total_e * sizeof(int32_t), cudaMemcpyDeviceToHost, cstream));
            CUDA_CHECK(cudaMemsetAsync(d_step_exp_hits, 0, total_e * sizeof(int32_t), cstream));
            CUDA_CHECK(cudaStreamSynchronize(cstream));
            hits = h_step_exp_hits;
        }

        // Update EMA scores & collect genuinely hot cold-candidates (prevent 1-hit PCIe thrashing!)
        float h_scale = 1.0f;
        int64_t tot_lookups = 0, vram_hits = 0;
        if (from_prefill) {
            int32_t max_h = 1;
            for (int idx = 0; idx < total_e; ++idx) if (hits[idx] > max_h) max_h = hits[idx];
            h_scale = 4.0f / (float)max_h;
        }
        static const float prefill_min_admit = []() {
            const char* e = std::getenv("QWEN4_PREFILL_MIN_ADMIT");
            return e ? std::stof(e) : 0.50f;
        }();
        static const float prefill_min_margin = []() {
            const char* e = std::getenv("QWEN4_PREFILL_MARGIN");
            return e ? std::stof(e) : 0.25f;
        }();
        const float min_admit_sc = from_prefill ? prefill_min_admit : 0.0f;
        std::vector<std::pair<float, int>> cold_cands;
        cold_cands.reserve(256);
        for (int idx = 0; idx < total_e; ++idx) {
            int32_t h = hits[idx];
            if (!from_prefill && h > 0) {
                tot_lookups += h;
                if (exp_vram_slot[idx] >= 0) vram_hits += h;
            }
            float sc = exp_ema[idx] * decay + (float)h * h_scale;
            exp_ema[idx] = sc;
            if (exp_vram_slot[idx] < 0 && h > 0 && sc >= min_admit_sc) {
                cold_cands.push_back({sc, idx});
            }
        }
        if (cold_cands.empty()) return;
        if (max_swaps <= 0) return;
        // Hit-rate-aware swap throttling: once the decode hot set is already
        // hitting well, aggressive per-step promotion competes with cold-expert
        // staging on PCIe for little hit-rate gain.
        static const bool hit_throttle_on = []() {
            const char* e = std::getenv("QWEN4_ADAPT_HIT_THROTTLE");
            return !(e && e[0] == '0');
        }();
        if (hit_throttle_on && !from_prefill && tot_lookups > 0) {
            const float hit_frac = (float)vram_hits / (float)tot_lookups;
            if (hit_frac >= 0.75f) max_swaps = std::min(max_swaps, 32);
        }
        int top_c = std::min((int)cold_cands.size(), max_swaps * 2);
        std::partial_sort(cold_cands.begin(), cold_cands.begin() + top_c, cold_cands.end(),
            [](const auto& a, const auto& b){ return a.first > b.first; });

        // Fast O(N) top-K coldest victims per precomputed size bucket (no unordered_map, no full sort!)
        std::vector<std::vector<std::pair<float, int>>> b_victims(cap_buckets.size());
        std::vector<size_t> b_cur(cap_buckets.size(), 0);
        for (size_t bi = 0; bi < cap_buckets.size(); ++bi) {
            const auto& slots = cap_buckets[bi].slots;
            auto& v = b_victims[bi];
            v.reserve(slots.size());
            for (int s : slots) v.push_back({exp_ema[slot_owner[s]], s});
            int k_need = std::min((int)v.size(), max_swaps);
            if (k_need > 0 && k_need < (int)v.size()) {
                std::nth_element(v.begin(), v.begin() + k_need, v.end(),
                    [](const auto& a, const auto& b){ return a.first < b.first; });
                v.resize(k_need);
            }
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
        }

        bool layer_dirty[NUM_LAYERS]{};
        struct AdaptOp { int layer; int c_idx; size_t bsz; uint8_t* vptr; };
        std::vector<AdaptOp> ops;
        if (max_swaps > 0) ops.reserve((size_t)max_swaps);
        int swaps = 0;
        const float min_margin = from_prefill ? prefill_min_margin : 0.45f;
        for (int ci = 0; ci < top_c && swaps < max_swaps; ++ci) {
            int c_idx = cold_cands[ci].second;
            float c_sc = cold_cands[ci].first;
            size_t need_bsz = align256(exp_blob_size[c_idx]);
            size_t bi = 0;
            for (; bi < cap_buckets.size(); ++bi) if (cap_buckets[bi].cap == need_bsz) break;
            if (bi >= cap_buckets.size()) continue;
            size_t& vi = b_cur[bi];
            if (vi >= b_victims[bi].size()) continue;
            int s = b_victims[bi][vi].second;
            int h_idx = slot_owner[s];
            if (c_sc < exp_ema[h_idx] + min_margin) continue;
            vi++;

            size_t bsz = exp_blob_size[c_idx];
            uint8_t* vptr = d_exp_vram + slot_byte_off[s];
            int hl = h_idx / NUM_EXPERTS, he = h_idx % NUM_EXPERTS;
            int cl = c_idx / NUM_EXPERTS, ce = c_idx % NUM_EXPERTS;
            exp_vram_slot[h_idx] = -1;
            h_exp_in_vram[h_idx] = 0;
            h_ptrs_mirror[hl][he] = d_exp_uva_dev + (size_t)(h_exp_host_ptrs[h_idx] - h_exp_all);
            layer_dirty[hl] = true;

            exp_vram_slot[c_idx] = s;
            slot_owner[s] = c_idx;
            h_exp_in_vram[c_idx] = 1;
            h_ptrs_mirror[cl][ce] = vptr;
            layer_dirty[cl] = true;
            ops.push_back({cl, c_idx, bsz, vptr});
            swaps++;
        }

        if (swaps > 0) {
            if (async_copy) {
                // Per-layer paced swap DMA: layer l's copies wait for layer l-1's router
                // to start (progress flag) and each layer's router waits for its own flag
                // before reading expert tables, so PCIe swap traffic overlaps the verify graph.
                adapt_seq++;
                const uint32_t seq = adapt_seq;
                const int abl = adapt_bucket_layers;
                const int n_buckets = (NUM_LAYERS + abl - 1) / abl;
                uint64_t mask = 0;
                for (const auto& op : ops) mask |= (1ull << (op.layer / abl));
                h_adapt_ctrl[0] = mask;
                h_adapt_ctrl[1] = (uint64_t)seq;
                // Control/table updates go on the compute stream (ordered after the draft
                // graph and before verify), so every router sees the new tables without
                // per-layer row copies. Swap DMA is paced per 5-layer bucket on stream_adapt.
                CUDA_CHECK(cudaMemcpyAsync(d_adapt_ctrl, h_adapt_ctrl, 2 * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_exp_in_vram, h_exp_in_vram, total_e * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_exp_ptr_slab, h_ptrs_mirror, sizeof(h_ptrs_mirror), cudaMemcpyHostToDevice, stream));
                for (int b = 0; b < n_buckets; ++b) {
                    bool any = false;
                    for (const auto& op : ops) if (op.layer / abl == b) { any = true; break; }
                    if (!any) continue;
                    // Issue bucket copies back-to-back on stream_adapt; routers wait on
                    // the per-bucket flag before touching a layer's swapped slots.
                    for (const auto& op : ops) {
                        if (op.layer / abl != b) continue;
                        CUDA_CHECK(cudaMemcpyAsync(op.vptr, h_exp_host_ptrs[op.c_idx], op.bsz, cudaMemcpyHostToDevice, stream_adapt));
                    }
                    k_adapt_set_flag_iq<<<1, 1, 0, stream_adapt>>>(d_adapt_flags, b, (int)seq);
                }
                adapt_dma_pending = false;
                adapt_async_busy = true;
            } else {
                for (const auto& op : ops) {
                    CUDA_CHECK(cudaMemcpyAsync(op.vptr, h_exp_host_ptrs[op.c_idx], op.bsz, cudaMemcpyHostToDevice, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(d_exp_in_vram, h_exp_in_vram, total_e * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_exp_ptr_slab, h_ptrs_mirror, sizeof(h_ptrs_mirror), cudaMemcpyHostToDevice, stream));
            }
        }
        static const bool log_cache = (std::getenv("QWEN4_LOG_CACHE") != nullptr);
        if (log_cache) {
            if (from_prefill) fprintf(stderr, "[AdaptCache prefill] swaps=%d\n", swaps);
            else if (tot_lookups > 0) fprintf(stderr, "[AdaptCache decode] hit=%.1f%% (%lld/%lld) swaps=%d\n",
                100.0 * (double)vram_hits / (double)tot_lookups, (long long)vram_hits, (long long)tot_lookups, swaps);
        }
    }

    void progressive_prefill_adapt_layer(int l, bool staged) {
        if (!hybrid_offload || !pf_prog_enabled || pf_prog_per_layer <= 0 || !staged) return;
        if (h_pf_prompt_hits_map == nullptr || exp_vram_slot == nullptr || slot_owner.empty()) return;
        const int base_idx = l * NUM_EXPERTS;
        const volatile int32_t* hits = h_pf_prompt_hits_map + base_idx;
        int max_h = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            int he = (int)hits[e];
            if (exp_vram_slot[base_idx + e] < 0 && he > max_h) max_h = he;
        }
        if (max_h <= 0) return;
        const float h_scale = 4.0f / (float)max_h;
        struct PCand { float sc; int idx; };
        std::vector<PCand> cand;
        cand.reserve(64);
        const float decay = 0.60f;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            int idx = base_idx + e;
            int he = (int)hits[e];
            float sc = exp_ema[idx] * decay + (float)he * h_scale;
            exp_ema[idx] = sc;
            if (exp_vram_slot[idx] < 0 && he > 0 && sc >= 0.50f) cand.push_back({sc, idx});
        }
        if (cand.empty()) return;
        std::sort(cand.begin(), cand.end(), [](const PCand& a, const PCand& b) { return a.sc > b.sc; });
        if ((int)cand.size() > pf_prog_per_layer) cand.resize(pf_prog_per_layer);
        struct PVic { float ema; int slot; };
        std::vector<PVic> vic;
        vic.reserve(64);
        const int ns = (int)slot_owner.size();
        for (int sl = 0; sl < ns; ++sl) {
            int own = slot_owner[sl];
            if (own >= 0 && own / NUM_EXPERTS == l) vic.push_back({exp_ema[own], sl});
        }
        if (vic.empty()) return;
        std::sort(vic.begin(), vic.end(), [](const PVic& a, const PVic& b) { return a.ema < b.ema; });
        const int n = std::min((int)cand.size(), (int)vic.size());
        if (n <= 0) return;
        // Expert slots of layer l are only used by its MoE, which is guarded by ev_pf_free.
        bool any = false;
        bool waited = false;
        ProgCopyOps copy_ops{};
        copy_ops.n = 0;
        for (int i = 0; i < n; ++i) {
            int c_idx = cand[i].idx;
            int sl = vic[i].slot;
            int h_idx = slot_owner[sl];
            if (h_idx < 0 || exp_vram_slot[c_idx] >= 0) continue;
            if (cand[i].sc < exp_ema[h_idx] + 0.25f) continue;
            int hl = h_idx / NUM_EXPERTS, he = h_idx % NUM_EXPERTS;
            int cl = c_idx / NUM_EXPERTS, ce = c_idx % NUM_EXPERTS;
            size_t bsz = exp_blob_size[c_idx];
            uint8_t* vptr = d_exp_vram + slot_byte_off[sl];
            if (bsz == 0 || vptr == nullptr) continue;
            exp_vram_slot[h_idx] = -1;
            h_exp_in_vram[h_idx] = 0;
            h_ptrs_mirror[hl][he] = d_exp_uva_dev + (size_t)(h_exp_host_ptrs[h_idx] - h_exp_all);
            exp_vram_slot[c_idx] = sl;
            slot_owner[sl] = c_idx;
            h_exp_in_vram[c_idx] = 1;
            h_ptrs_mirror[cl][ce] = vptr;
            exp_ema[c_idx] = cand[i].sc;
            exp_ema[h_idx] = 0.0f;
            uint8_t* src_stage = nullptr;
            if (staged && exp_blob_size[c_idx] == layers[l].blob_bytes) {
                int sl_pred = (int)pf_pred_upload[(size_t)l * NUM_EXPERTS + ce];
                if (sl_pred >= 0 && sl_pred < PF_PRED_MAX) {
                    size_t stride = align256(layers[l].blob_bytes);
                    src_stage = d_pf_stage[sl_pred >> 5] + (size_t)(sl_pred & 31) * stride;
                }
            }
            if (!waited) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_adapt, ev_pf_free, 0));
                waited = true;
            }
            if (src_stage != nullptr && copy_ops.n < 64) {
                copy_ops.op[copy_ops.n].src = src_stage;
                copy_ops.op[copy_ops.n].dst = vptr;
                copy_ops.op[copy_ops.n].bytes = (unsigned long long)bsz;
                copy_ops.n++;
            } else {
                CUDA_CHECK(cudaMemcpyAsync(vptr, h_exp_host_ptrs[c_idx], bsz,
                                           cudaMemcpyHostToDevice, stream_adapt));
            }
            any = true;
        }
        if (copy_ops.n > 0) {
            k_prog_stage_copy_ops<<<dim3(32, copy_ops.n), 256, 0, stream_adapt>>>(copy_ops);
        }
        if (any) {
            // Ensure the stage-buffer reads complete before layer l+1 prefetch overwrites them.
            CUDA_CHECK(cudaEventRecord(ev_prog_adapt[l], stream_adapt));
            CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_prog_adapt[l], 0));
            pf_prog_dirty = true;
        }
    }

    void reset_state() {
        if (adapt_async_busy) {
            CUDA_CHECK(cudaStreamSynchronize(stream_adapt));
            adapt_async_busy = false;
        }
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        cur_pos = 0;
        df_ctx_len = 0;
        prefix_cache.invalidate_all();  // PR #8/#6: cold reset drops all checkpoints
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        h_ple_prev_cpu[0] = h_ple_prev_cpu[1] = PLE_EOS_ID;
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        if (d_kv_tags != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(d_kv_tags, 0xFF, (size_t)NUM_QSA_LAYERS * kv_pool_slots * sizeof(int32_t), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            if (d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            if (d_suf_hint)  CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8 verify, or B<=256 prefill!)
    // ========================================================================
    // Stage PLE rows for the upcoming batch (direct mode only). Resolves rows on the CPU
    // (exact mirror of the RAM-mode GPU hash; h_ple_prev_cpu tracks d_ple_prev) and reads
    // them from the table via O_DIRECT into the pinned staging buffer the kernel reads.
    void ple_stage_batch(const int64_t* ids, int B, const TreeSpecIQ* hts, int start_tok = 0) {
        if (!ple_direct_mode) return;
        if ((size_t)B * 16 > ple_stage_rows) {
            fprintf(stderr, "ERROR: PLE staging batch %d exceeds capacity %zu rows\n", B, ple_stage_rows);
            std::exit(1);
        }
        // An unrecorded CUDA event is already complete, including on the first fill.
        CUDA_CHECK(cudaEventSynchronize(ple_stage_ev));
        ple_resolve_rows(ids, B, h_ple_prev_cpu, hts, h_ple_mult.data(), h_ple_offs.data(),
                         h_ple_vsz.data(), ple_row_scratch.data());
        if (start_tok < 0) start_tok = 0;
        if (start_tok >= B) return;
        const size_t r0 = (size_t)start_tok * 16;
        const size_t rn = (size_t)(B - start_tok) * 16;
        std::string err;
        const double _pst0 = profile_decode ? now_sec() : 0.0;
        if (!ple_direct.read_rows(ple_row_scratch.data() + r0, rn,
                                  h_ple_stage + r0 * ple_row_bytes, err)) {
            fprintf(stderr, "ERROR: PLE direct staging failed: %s\n", err.c_str());
            std::exit(1);
        }
        if (profile_decode) {
            ple_stage_total_ms += (now_sec() - _pst0) * 1000.0;
            ple_stage_calls++;
        }
    }
    // Pre-stage the PLE rows of the draft anchor (token 0 of every draft block) while the
    // GPU is running graph_df_draft. Token 0 is always the current anchor and its two
    // PLE context tokens are already mirrored in h_ple_prev_cpu, so these 16 rows are
    // known before the draft finishes; the remaining tokens are staged after the sync.
    void ple_prestage_token0(int64_t anchor_tok) {
        if (!ple_direct_mode) return;
        ple_resolve_rows(&anchor_tok, 1, h_ple_prev_cpu, nullptr, h_ple_mult.data(),
                         h_ple_offs.data(), h_ple_vsz.data(), ple_row_scratch.data());
        std::string err;
        const double _pst0 = profile_decode ? now_sec() : 0.0;
        if (!ple_direct.read_rows(ple_row_scratch.data(), 16, h_ple_stage, err)) {
            fprintf(stderr, "ERROR: PLE direct pre-staging failed: %s\n", err.c_str());
            std::exit(1);
        }
        if (profile_decode) {
            ple_stage_total_ms += (now_sec() - _pst0) * 1000.0;
            ple_stage_calls++;
        }
    }
    void ple_stage_done() {
        if (ple_direct_mode) CUDA_CHECK(cudaEventRecord(ple_stage_ev, stream));
    }
    static void CUDART_CB ple_row_check_delay(void*) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }

    // --ple-row-check: run the unified PLE lookup kernel for a fixed token batch through
    // this process's I/O path and compare every bf16 output against the CPU dequant of
    // the same rows (RAM: table buffer | direct: O_DIRECT staged rows). Exits nonzero on
    // any mismatch. GPU hash+decode (RAM) and O_DIRECT staging+decode (direct) validated.
    bool ple_row_check_gpu() {
        const int B = 8;
        const std::vector<int64_t> toks = {1, 42, 999, 248044, 123456, 7, 248043, 8};
        const int64_t prev2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        printf("PLE row check: fmt=%s row_bytes=%u mode=%s\n",
               ple_fmt_name(ple_fmt), ple_row_bytes, ple_direct_mode ? "direct" : "ram");

        // CPU expectation: resolve rows, fetch row bytes via the active I/O path, dequant, to bf16 RN
        std::vector<int64_t> rows((size_t)B * PLE_NUM_HEADS);
        ple_resolve_rows(toks.data(), B, prev2, nullptr, h_ple_mult.data(), h_ple_offs.data(),
                         h_ple_vsz.data(), rows.data());
        std::vector<uint16_t> expect((size_t)B * PLE_IN_DIM);
        // decode + convert per row (shared by both modes)
        auto decode_all = [&](const uint8_t* staged) {
            std::vector<float> f(PLE_HEAD_DIM);
            for (size_t i = 0; i < rows.size(); ++i) {
                ple_dequant_row_cpu(ple_fmt, staged + i * ple_row_bytes, f.data());
                for (int d = 0; d < PLE_HEAD_DIM; ++d)
                    expect[i * PLE_HEAD_DIM + d] = ple_f32_to_bf16_rn(f[d]);
            }
        };
        if (ple_direct_mode) {
            std::vector<uint8_t> staged((size_t)rows.size() * ple_row_bytes);
            std::string err;
            if (!ple_direct.read_rows(rows.data(), rows.size(), staged.data(), err)) {
                fprintf(stderr, "PLE row check: direct read failed: %s\n", err.c_str());
                return false;
            }
            decode_all(staged.data());
        } else {
            const uint8_t* ple_host = h_ple_uva;
#ifdef _WIN32
            if (!ple_host) ple_host = win_ple_mmap.host_ptr();
#endif
            std::vector<uint8_t> staged((size_t)rows.size() * ple_row_bytes);
            for (size_t i = 0; i < rows.size(); ++i)
                memcpy(staged.data() + i * ple_row_bytes, ple_host + (size_t)rows[i] * ple_row_bytes, ple_row_bytes);
            decode_all(staged.data());
        }

        // GPU run through the exact forward-pass launch shape
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, toks.data(), B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, prev2, sizeof(prev2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (ple_direct_mode) {
            ple_stage_batch(toks.data(), B, nullptr);
            // Give the next CPU fill time to overtake this lookup if the fence is wrong.
            CUDA_CHECK(cudaLaunchHostFunc(stream, ple_row_check_delay, nullptr));
            k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                (const uint8_t*)d_ple_stage, ple_fmt, ple_row_bytes,
                nullptr, nullptr, nullptr, nullptr, nullptr, d_ple_emb);
            ple_stage_done();
            auto next_toks = toks;
            for (auto& tok : next_toks) ++tok;
            ple_stage_batch(next_toks.data(), B, nullptr);
        } else {
            k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(d_ple_tbl), ple_fmt, ple_row_bytes,
                d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_prev, d_tok_ids, d_ple_emb, nullptr);
        }
        std::vector<uint16_t> got((size_t)B * PLE_IN_DIM);
        CUDA_CHECK(cudaMemcpy(got.data(), d_ple_emb, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        size_t bad = 0, first = SIZE_MAX;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != expect[i]) { ++bad; if (first == SIZE_MAX) first = i; }
        }
        if (bad == 0) {
            printf("PLE row check: PASS (%zu bf16 outputs, %s, GPU vs CPU bit-identical)\n",
                   got.size(), ple_direct_mode ? "direct staged" : "RAM zero-copy");
            return true;
        }
        size_t b = first / PLE_IN_DIM, s = (first % PLE_IN_DIM) / PLE_HEAD_DIM, d = first % PLE_HEAD_DIM;
        fprintf(stderr, "PLE row check: FAIL %zu/%zu mismatches (first b=%zu head=%zu d=%zu got=0x%04x want=0x%04x row=%lld)\n",
                bad, got.size(), b, s, d, got[first], expect[first], (long long)rows[b * PLE_NUM_HEADS + s]);
        return false;
    }

    // Prefill HC-up projection: keep FP16 output in d_hc_up (same buffer size) so the
    // fused mix kernel can consume half directly without a bf16 round-trip.
    void matmul_hc_up_f16(const GMat& W, int B) {
        size_t n_a = (size_t)B * W.K;
        k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(d_hc_down, d_pf_A_f16, n_a);
        int n_tiles = (W.N + 15) >> 4;
        int total_w = n_tiles * (W.K >> 5);
        half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
        #define CALL_DQ_HCUP_16(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
        DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_HCUP_16);
        #undef CALL_DQ_HCUP_16
        half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
        half* Y_h = reinterpret_cast<half*>(d_hc_up);
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            W.N, B, W.K,
            &al16,
            W_h,        CUDA_R_16F, W.K,
            d_pf_A_f16, CUDA_R_16F, W.K,
            &be16,
            Y_h,        CUDA_R_16F, W.N,
            CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head, bool use_tree_spec = false,
                             std::future<void>* ple_fill = nullptr, int l_begin = 0, int l_end = -1) {
        if (l_end < 0) l_end = NUM_LAYERS;
        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        bool exact_path    = (is_verify || B <= 64);
        bool need_dense_q8 = exact_path;
        const bool use_rope_tbl = (!exact_path && !is_verify && !use_tree_spec && pos_ptr == nullptr &&
                                   B > 64 && B <= 8192 && d_rope_tbl != nullptr);
        if (use_rope_tbl) {
            int n_rt = B * 32;
            k_qsa_rope_table_iq<<<(n_rt + 127) / 128, 128, 0, stream>>>(d_rope_tbl, pos_imm, B);
        }
        const TreeSpecIQ* ts = (use_tree_spec && is_verify && B <= 8) ? d_tree_spec : nullptr;
        static const int prof_skip = []() { const char* e = std::getenv("QWEN4_PROF_SKIP"); return e ? std::atoi(e) : 0; }();
        const bool skip_attn   = (prof_skip & 1) != 0;
        const bool skip_shared = (prof_skip & 2) != 0;
        const bool skip_moe    = (prof_skip & 4) != 0;
        const bool skip_lm     = (prof_skip & 8) != 0;
        const bool skip_dma    = (prof_skip & 16) != 0;
        const bool skip_stg    = (prof_skip & 32) != 0;
        const bool skip_cpuw   = (prof_skip & 64) != 0;
        const bool skip_hot    = (prof_skip & 128) != 0;

        // 1. Embed + widen to 4 streams [B, 8192] (skipped for continuation graphs l_begin>0)
        if (l_begin == 0) {
            k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
            // Initial grouped RMSNorm for Layer 0 attn HC
            k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm,
                exact_path ? d_normed : nullptr, need_dense_q8 ? d_q8_8192 : nullptr,
                exact_path ? nullptr : reinterpret_cast<half*>(d_normed));
        }

        int gdn_idx = 0, qsa_idx = 0, tap_idx = 0;
        for (int ll = 0; ll < l_begin; ++ll) {
            if (ll % 4 != 3) gdn_idx++; else qsa_idx++;
            if (has_dflash && tap_idx < DF_NUM_TAPS && ll == DF_TAP_LAYERS[tap_idx]) tap_idx++;
        }

        // Wave 7: 8-way multi-block split-K HC down_inj (17*8=136 blocks = 100% SM saturation!)
        auto run_hc_down_inj = [&](const GMat& W) {
            if (exact_path && W.is_s8tc && (W.K & 255) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
                #define CALL_HC_SK8_1(GT) k_s8tc_packed_16r_sk8x4_part<GT, 1><<<dim3(n_tiles, 8, (B + 7) / 8),   128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_2(GT) k_s8tc_packed_16r_sk8x4_part<GT, 2><<<dim3(n_tiles, 8, (B + 15) / 16), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                #define CALL_HC_SK8_4(GT) k_s8tc_packed_16r_sk8x4_part<GT, 4><<<dim3(n_tiles, 8, (B + 31) / 32), 128, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_2); }
                else              { DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK8_4); }
                #undef CALL_HC_SK8_1
                #undef CALL_HC_SK8_2
                #undef CALL_HC_SK8_4
                k_hc_down_silu_q8_inj_sk8<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else if (!exact_path && W.is_s8tc && W.N == 260 && W.K == 8192 && d_pf_W_bf16 != nullptr) {
                // Prefill fast path: FP16-16F projection (2.1x faster at M=260,K=8192),
                // then FP16 post-op. d_normed holds the FP16-normalized input.
                const int N_eff = 264;
                half* Wh = reinterpret_cast<half*>(d_pf_W_bf16);
                int total_w = ((W.N + 15) >> 4) * (W.K >> 5);
                #define CALL_DQ_HCD_H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, Wh, W.N, W.K)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_HCD_H);
                #undef CALL_DQ_HCD_H
                half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
                half* Yh = reinterpret_cast<half*>(d_hc_down_inj_f32);
                if (!matmul_lt_half(N_eff, B, W.K, Wh, reinterpret_cast<const half*>(d_normed), Yh, al16, be16, stream)) {
                    CUBLAS_CHECK(cublasGemmEx(
                        cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        N_eff, B, W.K,
                        &al16,
                        Wh, CUDA_R_16F, W.K,
                        reinterpret_cast<const half*>(d_normed), CUDA_R_16F, W.K,
                        &be16,
                        Yh, CUDA_R_16F, N_eff,
                        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
                k_hc_down_silu_q8_inj_half<<<B, 256, 0, stream>>>(Yh, d_hc_down, d_moe_inter_q8, d_inj_w, N_eff);
            } else {
                matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
                int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
            }
        };

        // Wave 7: Fused 80x HC Up + Mix + Q8_1 (eliminates 80 launches + 20 MB/step d_hc_up!)
        auto run_hc_up_mix = [&](const GMat& W_up, block_q8_1* q8_out, bool split_out = false, half* mixed_half_out = nullptr) -> bool {
            bool wrote_half = false;
            const bool do_split_out = split_out && !exact_path && q8_out != nullptr &&
                W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK && d_moe_inter_q8 != nullptr;
            int8_t* split_qs = do_split_out ? reinterpret_cast<int8_t*>(q8_out) : nullptr;
            half2*  split_ds = do_split_out ? pf_x_ds() : nullptr;
            if (exact_path && W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK) {
                #define CALL_HC_UM_1(GT) k_hc_up_mix_q8_fused<GT, 1><<<dim3((B + 7) / 8, 64),   256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_2(GT) k_hc_up_mix_q8_fused<GT, 2><<<dim3((B + 15) / 16, 64), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                #define CALL_HC_UM_4(GT) k_hc_up_mix_q8_fused<GT, 4><<<dim3((B + 31) / 32, 64), 256, 0, stream>>>(W_up.ptr, d_q8_256, d_normed, d_mixed, q8_out, B)
                if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_1); }
                else if (B <= 16) { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_2); }
                else              { DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_4); }
                #undef CALL_HC_UM_1
                #undef CALL_HC_UM_2
                #undef CALL_HC_UM_4
            } else if (!exact_path && W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK && d_moe_inter_q8 != nullptr) {
                // Fused prefill HC-up + mix + Q8_1: consumes the Q8_256 emitted by the
                // HC-down post-op and the FP16 normed state directly (one kernel instead of
                // cuBLAS projection + half->bf16 cast + mix finalize).
                #define CALL_HC_UM_PF4(GT) k_hc_up_mix_q8_fused<GT, 4, true><<<dim3((B + 31) / 32, 64), 256, 0, stream>>>( \
                    W_up.ptr, reinterpret_cast<const block_q8_1*>(d_moe_inter_q8), reinterpret_cast<const half*>(d_normed), d_mixed, do_split_out ? nullptr : q8_out, B, split_qs, split_ds, mixed_half_out)
                DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UM_PF4);
                #undef CALL_HC_UM_PF4
                wrote_half = (mixed_half_out != nullptr);
            } else if (!exact_path && W_up.is_s8tc && W_up.K <= 4096 && d_pf_A_f16 != nullptr) {
                matmul_hc_up_f16(W_up, B);
                if (B <= 32) k_hc_mix_finalize_q8_f16<<<dim3(B, 4), 64, 0, stream>>>(reinterpret_cast<const half*>(d_normed), reinterpret_cast<const half*>(d_hc_up), d_mixed, q8_out);
                else         k_hc_mix_finalize_q8_f16<<<B, 256, 0, stream>>>(reinterpret_cast<const half*>(d_normed), reinterpret_cast<const half*>(d_hc_up), d_mixed, q8_out);
            } else {
                matmul_iq(W_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
                if (B <= 32) k_hc_mix_finalize_q8<<<dim3(B, 4), 64, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
                else         k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, q8_out);
            }
            return wrote_half;
        };

        std::vector<int> h_cpu_tok_buf, h_cpu_slot_buf;
        std::vector<float> h_cpu_w_buf;
        static const bool pf_pred_env_on = []() {
            const char* e = std::getenv("QWEN4_PF_PRED");
            return !(e && e[0] == '0');
        }();
        static const bool pf_pred_css_on = []() {
            const char* e = std::getenv("QWEN4_CPU_SHARE");
            return e && e[0] != '0';
        }();
        static const int pf_pred_css_chunk = []() {
            const char* e = std::getenv("QWEN4_CPU_SHARE_MAX_CHUNK");
            return e ? std::atoi(e) : 3072;
        }();
        for (int l = l_begin; l < l_end; ++l) {
            pf_cur_layer = l;
            const auto& lw = layers[l];
            const bool pf_pred_layer = pf_pred_env_on && !exact_path && hybrid_offload && B > 64 &&
                (gtype_supports_moe_stile(lw.gu_type) || gtype_supports_moe_s8tc(lw.gu_type)) &&
                gtype_supports_moe_stile(lw.dn_type) &&
                !(pf_pred_css_on && B <= pf_pred_css_chunk);
            // Start layer-l predicted cold-expert prefetch at the very top of the layer so
            // the stream_copy H2D runs behind this layer's GDN/QSA/HC compute instead of
            // stalling MoE launch. ev_pf_free still guards reuse of the stage buffers from
            // the previous layer's MoE; ev_pf_pref is awaited right before MoE group A.
            if (pf_pred_layer) {
                const size_t pbsz = lw.blob_bytes;
                const size_t pbsz_a = align256(pbsz);
                CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_pf_free, 0));
                const auto& plist = pf_pred_exp[l];
                const int pn = (int)plist.size();
                for (int sl = 0; sl < pn; ) {
                    int e0 = plist[sl];
                    if (exp_vram_slot[l * NUM_EXPERTS + e0] >= 0) { ++sl; continue; }
                    int run = 1;
                    while (sl + run < pn && plist[sl + run] == e0 + run &&
                           ((sl + run) >> 5) == (sl >> 5) &&
                           exp_vram_slot[l * NUM_EXPERTS + plist[sl + run]] < 0) ++run;
                    uint8_t* dst = d_pf_stage[sl >> 5] + (size_t)(sl & 31) * pbsz_a;
                    CUDA_CHECK(cudaMemcpyAsync(dst, h_exp_host_ptrs[l * NUM_EXPERTS + e0],
                                               (size_t)run * pbsz_a, cudaMemcpyHostToDevice, stream_copy));
                    sl += run;
                }
                CUDA_CHECK(cudaEventRecord(ev_pf_pref, stream_copy));
            }
            pf_mark("start");
            sec_mark(stream);

            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                if (ple_direct_mode) {
                    if (ple_fill && ple_fill->valid()) {  // single-chunk direct staging overlapped with layer 0
                        const double wait_start = ple_debug ? now_sec() : 0;
                        ple_fill->get();
                        if (ple_debug) ple_prefetch_wait_ms += (now_sec() - wait_start) * 1000;
                    }
                    k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                        (const uint8_t*)d_ple_stage, ple_fmt, ple_row_bytes,
                        nullptr, nullptr, nullptr, nullptr, nullptr, d_ple_emb);
                } else {
                    k_ple_lookup_iq<<<dim3(B, 16), 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_ple_tbl), ple_fmt, ple_row_bytes,
                        d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_prev, d_tok_ids, d_ple_emb, ts);
                }
                matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, exact_path);
                matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, exact_path);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                __nv_bfloat16* ple_gvn_buf = (is_verify || d_ple_gvn_pf == nullptr) ? d_ple_gvn : d_ple_gvn_pf;
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, ple_gvn_buf);
                if (!is_verify && ts == nullptr && B >= 64) {
                    k_ple_dilated_conv_add_prefill_iq<<<dim3(32, (B + 63) / 64), 256, 0, stream>>>(
                        d_hyper, d_ple_gv, ple_gvn_buf, w_ple_conv, d_ple_conv_state, B, 64);
                } else {
                    k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                        d_hyper, d_ple_gv, ple_gvn_buf, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B, ts, nullptr);
                }
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B, nullptr);
                }
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm,
                    exact_path ? d_normed : nullptr, need_dense_q8 ? d_q8_8192 : nullptr,
                    exact_path ? nullptr : reinterpret_cast<half*>(d_normed));
            }

            // Attention Hyper-Connection Input Mix
            pf_mark("ple");
            run_hc_down_inj(lw.ahc_down_inj);
            pf_mark("hc_attn_down");
            static const bool pf_hc_half_on = []() {
                const char* e = std::getenv("QWEN4_HC_HALF");
                return !(e && e[0] == '0');
            }();
            const bool attn_hc_need_half = (pf_hc_half_on && !exact_path && d_pf_A_f16 != nullptr);
            bool attn_hc_half_ready = run_hc_up_mix(lw.ahc_up, need_dense_q8 ? d_q8_2048 : nullptr,
                                                    false, attn_hc_need_half ? d_pf_A_f16 : nullptr);
            pf_mark("hc_attn_up");

            // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}!
            // Only the last DF_SLIDING_WIN rows of large prefill chunks are ever committed.
            if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                int tap_off  = (B > DF_SLIDING_WIN) ? (B - DF_SLIDING_WIN) : 0;
                int tap_rows = B - tap_off;
                k_df_capture_tap_iq<<<dim3(tap_rows, 8), 256, 0, stream>>>(
                    d_mixed + (size_t)tap_off * HIDDEN_SIZE, d_df_taps, tap_idx);
                tap_idx++;
            }

            // Attention / GDN Sub-Block
            bool used_sk2_out = false;
            bool attn_block_out_half = false;
            pf_mark("pre_attn");
            if (!skip_attn) {
            auto launch_out_sk2 = [&](const GMat& W_out) -> bool {
                if (exact_path && W_out.is_s8tc && W_out.N == HIDDEN_SIZE && W_out.K == 4096 && d_sk2_part != nullptr) {
                    int n_tiles = (W_out.N + 15) >> 4; // 128 * 2 = 256 blocks = 3.12 waves on 82 SMs!
                    #define CALL_OUT_SK2_1(GT) k_s8tc_packed_16r_sk2x4_part<GT, 1><<<dim3(n_tiles, 2, (B + 7) / 8),   128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_2(GT) k_s8tc_packed_16r_sk2x4_part<GT, 2><<<dim3(n_tiles, 2, (B + 15) / 16), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    #define CALL_OUT_SK2_4(GT) k_s8tc_packed_16r_sk2x4_part<GT, 4><<<dim3(n_tiles, 2, (B + 31) / 32), 128, 0, stream>>>(W_out.ptr, d_q8_4096, d_sk2_part, W_out.N, W_out.K, B)
                    if      (B <= 8)  { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_1); }
                    else if (B <= 16) { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_2); }
                    else              { DISPATCH_S8TC_TYPE(W_out.gtype, CALL_OUT_SK2_4); }
                    #undef CALL_OUT_SK2_1
                    #undef CALL_OUT_SK2_2
                    #undef CALL_OUT_SK2_4
                    return true;
                }
                return false;
            };
            if (l % 4 != 3) {
                int gi = gdn_idx++;
                // Wave 7/8: Direct save buffer + 2-stream concurrent overlap of gdn_ba on stream_aux!
                __nv_bfloat16* qkvz_buf = is_verify ? d_gdn_qkvz_save[gi] : d_gdn_qkvz;
                float*         ba_buf   = is_verify ? d_gdn_ba_save[gi]   : d_gdn_ba_f32;
                bool par_ba = (exact_path && B <= 16);
                if (par_ba) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, exact_path, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                }
                matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz_buf, B, false, false, exact_path, nullptr, !exact_path,
                          attn_hc_half_ready ? d_pf_A_f16 : nullptr);
                pf_mark("gdn_qkvz");
                if (!par_ba) {
                    matmul_iq(lw.gdn_ba, d_mixed, d_q8_2048, ba_buf, B, true, false, exact_path);
                }
                pf_mark("gdn_gemm_in");
                if (!is_verify && !exact_path && B >= 64 && d_wy_W != nullptr) {
                    // Wave 4.5: Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (53ms -> ~15ms!)
                    int n_ch  = (B + 63) / 64;
                    int C_pad = n_ch * 64;
                    pf_mark("gdn_conv");
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        reinterpret_cast<const half*>(qkvz_buf), ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        lw.gdn_conv, d_gdn_conv_state[gi],
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_conv_commit_state_iq<<<(GDN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const half*>(qkvz_buf), B, d_gdn_conv_state[gi]);
                    pf_mark("gdn_wy_prep");
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(4, 32), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
                    pf_mark("gdn_wy_state");
                } else {
                    if (ts != nullptr) {
                        k_gdn_conv1d_silu_tree_iq<<<128, 512, 0, stream>>>(
                            qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                            is_verify ? d_gdn_preconv[gi] : nullptr, B, ts);
                    } else {
                        k_gdn_conv1d_silu_fast_iq<<<128, 64, 0, stream>>>(
                            qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                            is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B, ts);
                    }
                    if (par_ba) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                    }
                    // Unified 8-token chunked exact GDN recurrence (TREE_MODE=true for Wave 24D Lattice-DDTree!)
                    if (ts != nullptr) {
                        k_gdn_recurrence_iq<true><<<dim3(32, 8), 256, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], nullptr, nullptr, d_gdn_core, B, ts);
                    } else {
                        k_gdn_recurrence_iq<false><<<dim3(32, 8), 256, 0, stream>>>(
                            qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                            d_gdn_core, B, nullptr);
                    }
                }
                pf_mark("gdn_wy");
                const bool gdn_out_half = (!exact_path && lw.gdn_out.is_s8tc && lw.gdn_out.K <= 4096 && d_pf_A_f16 != nullptr);
                if (gdn_out_half) {
                    k_gdn_norm_gate_q8<true><<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, nullptr);
                } else {
                    k_gdn_norm_gate_q8<false><<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                }
                pf_mark("gdn_norm");
                used_sk2_out = launch_out_sk2(lw.gdn_out);
                if (!used_sk2_out) {
                    matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path,
                              nullptr, gdn_out_half, gdn_out_half ? reinterpret_cast<const half*>(d_gdn_core) : nullptr);
                    attn_block_out_half = gdn_out_half;
                }
                pf_mark("gdn_out");
            } else {
                int qi = qsa_idx++;
                const bool attn_q_half = (!exact_path && lw.attn_q.is_s8tc && lw.attn_q.K <= 4096 && d_pf_A_f16 != nullptr);
                bool par_qsa = (exact_path && B <= 16);
                if (par_qsa) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw,  B, false, false, exact_path, stream_aux);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw,  B, false, false, exact_path, stream_aux);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path, stream_aux);
                    CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw,  B, false, false, exact_path);
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
                } else {
                    const bool qsa_reuse_a = attn_q_half &&
                        lw.attn_k.K == lw.attn_q.K && lw.attn_v.K == lw.attn_q.K && lw.attn_idx_qk.K == lw.attn_q.K;
                    const half* qsa_a_half = nullptr;
                    if (qsa_reuse_a) {
                        if (!attn_hc_half_ready) {
                            size_t n_a = (size_t)B * lw.attn_q.K;
                            k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(d_mixed, d_pf_A_f16, n_a);
                        }
                        qsa_a_half = d_pf_A_f16;
                    }
                    matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw, B, false, false, exact_path, nullptr, attn_q_half, qsa_a_half);
                    matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path, nullptr, false, qsa_a_half);
                    matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path, nullptr, false, qsa_a_half);
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path, nullptr, false, qsa_a_half);
                }

                pf_mark("qsa_gemms");
                const bool use_perm_k = (!exact_path && B > 64 && qsa_packed_i8_prefill &&
                    (kv_mode == 1 || (kv_mode == 2 && kv_prefix_i8)) &&
                    pos_ptr == nullptr && d_k_perm != nullptr);
                #define LAUNCH_QKV_ROPE(QH) k_qsa_qkv_rope_store_kv_iq<QH><<<dim3(B, 13), 256, 0, stream>>>( \
                    d_q_raw, d_k_raw, d_v_raw, d_idx_qk, \
                    lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn, \
                    d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc, \
                    d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], \
                    d_idx_k_grp[qi], d_idx_k_sc[qi], \
                    is_verify ? d_idx_raw_save[qi] : nullptr, \
                    pos_ptr, pos_imm, kv_mode, ts, \
                    ts ? d_idx_spec_k_s8 : nullptr, ts ? d_idx_spec_k_sc : nullptr, \
                    d_k_cache_hi[qi], d_v_cache_hi[qi], d_k_scales_hi[qi], d_v_scales_hi[qi], kv_vram_cap, \
                    kv_prefix_i8 ? 1 : 0, use_perm_k ? d_k_perm : nullptr, use_rope_tbl ? d_rope_tbl : nullptr, \
                    prefill_hi4_active ? d_k_hi4[qi] : nullptr, prefill_hi4_active ? d_v_hi4[qi] : nullptr, \
                    prefill_hi4_active ? d_k_hi4_sc[qi] : nullptr, prefill_hi4_active ? d_v_hi4_sc[qi] : nullptr, \
                    PF_HI4_CAP)
                if (attn_q_half) { LAUNCH_QKV_ROPE(true); }
                else             { LAUNCH_QKV_ROPE(false); }
                #undef LAUNCH_QKV_ROPE
                if (!is_verify) {
                    k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                        d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                }

                pf_mark("qsa_qkv");
                // Native QSA Top-512 Groups Sparse Selection when use_sparse (else exact dense!)
                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, 1, nullptr);
                        k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, nullptr);
                    } else if (B <= 8) {
                        k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, B, ts);
                        if (ts != nullptr) {
                            k_qsa_idx_score_spec_tail_iq<<<dim3(B, 2), 128, 0, stream>>>(
                                d_idx_q_s8, d_idx_q_sc, d_idx_spec_k_s8, d_idx_spec_k_sc,
                                d_qsa_scores, pos_ptr, pos_imm, max_groups, ts);
                        }
                        k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups, ts);
                    } else {
                        // Wave 4.5: Batched 64-query concurrent QSA indexer (27ms -> ~3ms at B=1024!)
                        for (int q0 = 0; q0 < B; q0 += idx_batch) {
                            int qb = std::min(idx_batch, B - q0);
                            int n_q8 = (qb + 7) / 8;
                            // Keep ~128-256 persistent blocks per launch: each block reuses its
                            // Q fragments across many group slices (fewer blocks reloading a_reg).
                            int n_sp = std::max(8, std::min(128, 256 / std::max(1, n_q8)));
                            if (pos_ptr == nullptr) {
                                // One block-x slice covers 32 groups (4 warps x 8 groups).
                                // Launch only the slices the current position prefix needs.
                                int ng_max = (pos_imm + q0 + qb + 3) >> 2;
                                int need = (ng_max + 31) >> 5;
                                n_sp = std::max(1, std::min(n_sp, need));
                            }
                            k_qsa_idx_score_s8tc_batched<<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                pos_ptr, pos_imm + q0, max_groups, qb,
                                d_qsa_lmax, n_sp * 4);
                            k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                                d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups, nullptr,
                                d_qsa_lmax, n_sp * 4);
                        }
                    }
                    topk_arg = d_qsa_topk;
                    if (kv_prefix_i8 && kv_pool_sets > 0 && B <= 8) {
                        k_qsa_kv_cache_prefetch_iq<<<dim3(512, 1), 128, 0, stream>>>(
                            topk_arg, B, 512, pos_ptr, pos_imm,
                            reinterpret_cast<const uint8_t*>(d_k_cache_hi[qi]),
                            reinterpret_cast<const uint8_t*>(d_v_cache_hi[qi]),
                            d_k_scales_hi[qi], d_v_scales_hi[qi],
                            reinterpret_cast<const uint8_t* const*>(d_kv_pool_slots + qi),
                            reinterpret_cast<const int32_t* const*>(d_kv_tags_slots + qi),
                            kv_pool_sets, kv_vram_cap);
                    }
                }

                pf_mark("qsa_idx_topk");
                // Wave 5/24D: Universal GQA-8 FP16-TC QSA Attention (0-overhead 1-CTA-per-query Tree-QSA!)
                static const int q4_attn_splits = []() {
                    const char* e = std::getenv("QWEN4_ATTN_SPLITS");
                    int v = e ? std::atoi(e) : 16;
                    return (v >= 2 && v <= 16) ? v : 16;
                }();
                int n_splits = (is_verify || B == 1) ? q4_attn_splits : 1;
                const bool attn_o_half = (!exact_path && lw.attn_o.is_s8tc && lw.attn_o.K <= 4096 && d_pf_A_f16 != nullptr);
                bool fused_attn_out = false;
                if (kv_mode == 0) {
                    k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts,
                        nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0);
                } else if (kv_mode == 1 && qsa_packed_i8_prefill &&
                           !exact_path && pos_ptr == nullptr) {
                    if (use_perm_k) {
                        k_qsa_gqa8_prefill_i8_perm<<<dim3(B, 2, 1), 128, 0, stream>>>(
                            d_q_rot, d_k_perm, reinterpret_cast<const int8_t*>(d_v_cache[qi]), d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_imm,
                            d_q_gate, reinterpret_cast<void*>(d_attn_out), attn_o_half);
                        fused_attn_out = true;
                    } else {
                        k_qsa_gqa8_f16tc_iq<1, true><<<dim3(B, 2, 1), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, nullptr, pos_imm, 1, nullptr,
                            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0);
                    }
                } else if (kv_mode == 1) {
                    k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts,
                        nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0);
                } else if (kv_mode == 2 && kv_prefix_i8) {
                    const bool use_pool = (kv_pool_sets > 0 && B <= 8);
                    const void* k_hi_use = d_k_cache_hi[qi];
                    const void* v_hi_use = d_v_cache_hi[qi];
                    const half* ks_hi_use = d_k_scales_hi[qi];
                    const half* vs_hi_use = d_v_scales_hi[qi];
                    if (prefill_hi4_active) {
                        k_hi_use = d_k_hi4[qi];
                        v_hi_use = d_v_hi4[qi];
                        ks_hi_use = d_k_hi4_sc[qi];
                        vs_hi_use = d_v_hi4_sc[qi];
                    } else if (!exact_path && !is_verify && pos_ptr == nullptr && (pos_imm + B) > kv_vram_cap) {
                        const int stage_end = pos_imm + B;
                        pf_mark("kvstage_pre");
                        if (ensure_kv_stage(stage_end)) {
                            stage_kv_layer(qi, stage_end);
                            k_hi_use = d_kv_stage_k;
                            v_hi_use = d_kv_stage_v;
                            ks_hi_use = d_kv_stage_ks;
                            vs_hi_use = d_kv_stage_vs;
                        }
                        pf_mark("kvstage");
                    }
                    if (!exact_path && !is_verify && pos_ptr == nullptr && qsa_packed_i8_prefill) {
                        k_qsa_gqa8_prefill_mixed_perm<<<dim3(B, 2, 1), 128, 0, stream>>>(
                            d_q_rot, reinterpret_cast<const int8_t*>(d_k_cache[qi]),
                            reinterpret_cast<const int8_t*>(d_v_cache[qi]),
                            d_k_scales[qi], d_v_scales[qi],
                            k_hi_use, v_hi_use, ks_hi_use, vs_hi_use, kv_vram_cap,
                            topk_arg, d_part_O, d_part_m, d_part_l, pos_imm,
                            d_q_gate, reinterpret_cast<void*>(d_attn_out), attn_o_half);
                        fused_attn_out = true;
                    } else {
                        k_qsa_gqa8_f16tc_iq<3><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts,
                            k_hi_use, v_hi_use, ks_hi_use, vs_hi_use, kv_vram_cap,
                            use_pool ? reinterpret_cast<const uint8_t* const*>(d_kv_pool_slots + qi) : nullptr,
                            use_pool ? reinterpret_cast<const int32_t* const*>(d_kv_tags_slots + qi) : nullptr,
                            use_pool ? kv_pool_sets : 0);
                    }
                } else {
                    k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, ts,
                        d_k_cache_hi[qi], d_v_cache_hi[qi], d_k_scales_hi[qi], d_v_scales_hi[qi], kv_vram_cap,
                        nullptr, nullptr, 0);
                }
                pf_mark("qsa_attn");
                if (!fused_attn_out) {
                    if (attn_o_half) {
                        k_qsa_splitkv_stage2_gate_q8<true><<<dim3(B, 16), 256, 0, stream>>>(
                            d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, nullptr, n_splits);
                    } else {
                        k_qsa_splitkv_stage2_gate_q8<false><<<dim3(B, 16), 256, 0, stream>>>(
                            d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
                    }
                }
                pf_mark("qsa_stage2");
                used_sk2_out = launch_out_sk2(lw.attn_o);
                if (!used_sk2_out) {
                    matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path,
                              nullptr, attn_o_half, attn_o_half ? reinterpret_cast<const half*>(d_attn_out) : nullptr);
                    attn_block_out_half = attn_o_half;
                }
                pf_mark("qsa_out");
            }
            }

            pf_mark("attn");
            sec_mark(stream);
            // Attn HC Combine (fused Split-K=2 sum!) + Next FFN HC Norm + Inline Q8_1
            if (attn_block_out_half) {
                k_hc_combine_cvec_norm_q8_b4<true><<<B, 256, 0, stream>>>(
                    d_hyper, d_block_out, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm,
                    nullptr, nullptr,
                    nullptr, 0,
                    reinterpret_cast<half*>(d_normed),
                    nullptr, nullptr, nullptr, nullptr, nullptr);
            } else {
                k_hc_combine_cvec_norm_q8_b4<false><<<B, 256, 0, stream>>>(
                    d_hyper, d_block_out, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm,
                    exact_path ? d_normed : nullptr, need_dense_q8 ? d_q8_8192 : nullptr,
                    used_sk2_out ? d_sk2_part : nullptr, used_sk2_out ? B : 0,
                    exact_path ? nullptr : reinterpret_cast<half*>(d_normed),
                    nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            pf_mark("hc_combine");

            // FFN Hyper-Connection Input Mix (always emit d_q8_2048 for MoE_GU!)
            run_hc_down_inj(lw.mhc_down_inj);
            pf_mark("hc_ffn_down");
            const bool pf_sh_half = (!exact_path && gtype_supports_moe_stile(lw.dn_type) &&
                lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc && lw.moe_sh_d.is_s8tc &&
                lw.moe_sh_g.K <= 4096 && lw.moe_sh_u.K <= 4096 && lw.moe_sh_d.K <= 4096 &&
                d_pf_A_f16 != nullptr);
            bool ffn_hc_half_ready = run_hc_up_mix(lw.mhc_up, d_q8_2048, !exact_path,
                                                   (pf_hc_half_on && pf_sh_half) ? d_pf_A_f16 : nullptr);

            pf_mark("hc_in");
            sec_mark(stream);
            // Wave 7/9: Overlap Shared Expert on stream_aux concurrently behind Router + MoE!
            // Prefill also overlaps shared expert matmuls with MoE compute (cuBLAS handle is
            // temporarily bound to stream_aux and the prefill scratch is unused by MoE kernels).
            bool par_shared = !skip_shared &&
                ((exact_path && (B <= 8 || lw.moe_sh_d.is_s8tc)) ||
                 (!exact_path && B > 64 && !skip_moe));
            auto launch_shared_expert = [&](cudaStream_t sh_st) {
                k_sh_gate_dot_f32<<<B, 256, 0, sh_st>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
                if (pf_sh_half) {
                    if (!ffn_hc_half_ready) {
                        size_t n_a = (size_t)B * HIDDEN_SIZE;
                        k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, sh_st>>>(d_mixed, d_pf_A_f16, n_a);
                    }
                    matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, false, sh_st, true, d_pf_A_f16);
                    matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, false, sh_st, true, d_pf_A_f16);
                    k_swiglu_512_half_to_half<<<dim3(B, 16), 32, 0, sh_st>>>(
                        reinterpret_cast<const half*>(d_sh_g), reinterpret_cast<const half*>(d_sh_u),
                        reinterpret_cast<half*>(d_sh_act));
                    matmul_iq(lw.moe_sh_d, d_sh_act, nullptr, d_sh_out, B, false, false, false, sh_st, true,
                              reinterpret_cast<const half*>(d_sh_act));
                } else {
                if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
                    && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
                    int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4);
                    auto launch_sh_dual = [&](auto bt_tag) {
                        constexpr int BT = decltype(bt_tag)::value;
                        int gy = (B + BT * 8 - 1) / (BT * 8);
                        #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, sh_st>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                        DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                        #undef CALL_SH_DUAL
                    };
                    if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                    else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                    else              launch_sh_dual(std::integral_constant<int, 4>{});
                } else {
                    matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path, sh_st);
                    matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path, sh_st);
                }
                k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, sh_st>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
                matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path, sh_st);
                }
            };
            if (!skip_shared) {
                if (exact_path) {
                    if (par_shared) {
                        CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                        CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                        launch_shared_expert(stream_aux);
                        CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
                    } else {
                        launch_shared_expert(stream);
                    }
                } else if (!par_shared) {
                    launch_shared_expert(stream);
                }
            }

            if (!skip_shared && !exact_path && par_shared) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                CUBLAS_CHECK(cublasSetStream(cublas_h, stream_aux));
                sh_w_override = d_sh_W_bf16;
                launch_shared_expert(stream_aux);
                sh_w_override = nullptr;
                CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
                CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
            }

            bool moe_part8_half = false;
            if (!skip_moe) {
            // MoE Router (F32) -> Wave 8/9 Fused Top-8 Softmax + Group Sort (or Hybrid GPU+CPU Doorbell on <=12GB!)
            matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
            pf_mark("moe_router_gemm");
            bool use_stile_gu = gtype_supports_moe_stile(lw.gu_type);
            bool use_stile_dn = gtype_supports_moe_stile(lw.dn_type);
            bool use_hyb_gu   = use_stile_gu || gtype_supports_moe_s8tc(lw.gu_type);
            bool use_hyb_dn   = use_stile_dn || gtype_supports_moe_s8tc(lw.dn_type);
            moe_part8_half = (!exact_path && B > 64 && use_stile_dn);
            bool use_hybrid_dec = (hybrid_offload && exact_path && B <= 8 && d_exp_hist == nullptr && use_hyb_gu && use_hyb_dn);
            bool use_fused_rg   = (exact_path && B <= 8 && d_exp_hist == nullptr && (use_stile_gu || use_stile_dn));
            static const int dec_stage_split = []() {
                const char* e = std::getenv("QWEN4_STAGE_SPLIT");
                int v = e ? std::atoi(e) : 8;
                return std::max(0, std::min(PF_STAGE_CAP, v));
            }();
            if (use_hybrid_dec) {
                size_t bsz_a = align256(lw.blob_bytes);
                k_router_topk8_group_hybrid_iq<<<1, 256, 0, stream>>>(
                    d_router_logits, B, l, d_exp_in_vram + l * NUM_EXPERTS, d_q8_2048,
                    d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                    d_step_exp_hits + l * NUM_EXPERTS, d_doorbell_seq, d_doorbell_exp_seq, d_doorbell,
                    lw.d_exp_ptrs, d_dec_exp_ptrs, d_gpu_cold_ids, d_pf_stage[0], bsz_a, PF_STAGE_CAP, uva_cold_min, gpu_cold_pct, cpu_hot_experts,
                    d_adapt_flags, d_adapt_ctrl, d_adapt_progress, adapt_bucket_layers, dec_stage_split);
                // Wave 12.5: 16 persistent blocks on stream_copy (saturates 25 GB/s PCIe with ZERO SM starvation of HOT MoE!)
                CUDA_CHECK(cudaEventRecord(ev_stage_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_stage_fork, 0));
                static const int dec_stage_blocks = []() {
                    const char* e = std::getenv("QWEN4_STAGE_BLOCKS");
                    int v = e ? std::atoi(e) : 5;
                    return std::max(1, std::min(32, v));
                }();
                static const int dec_stage_unroll = []() {
                    const char* e = std::getenv("QWEN4_STAGE_UNROLL");
                    int v = e ? std::atoi(e) : 4;
                    if (v != 1 && v != 2 && v != 8) v = 4;
                    return v;
                }();
                auto launch_stage_chunk = [&](int chunk) {
                    if (skip_dma) return;
                    const uint32_t* cnt_ptr = d_doorbell_exp_seq + (chunk == 0 ? 2 : 3);
                    const uint32_t s0 = (chunk == 0) ? 0u : (uint32_t)dec_stage_split;
                    if (dec_stage_unroll == 1) {
                        k_stage_uva_cold_iq<1><<<dec_stage_blocks, 256, 0, stream_copy>>>(
                            lw.d_exp_ptrs, d_gpu_cold_ids, cnt_ptr, s0, d_pf_stage[0], lw.blob_bytes, bsz_a);
                    } else if (dec_stage_unroll == 2) {
                        k_stage_uva_cold_iq<2><<<dec_stage_blocks, 256, 0, stream_copy>>>(
                            lw.d_exp_ptrs, d_gpu_cold_ids, cnt_ptr, s0, d_pf_stage[0], lw.blob_bytes, bsz_a);
                    } else if (dec_stage_unroll == 8) {
                        k_stage_uva_cold_iq<8><<<dec_stage_blocks, 256, 0, stream_copy>>>(
                            lw.d_exp_ptrs, d_gpu_cold_ids, cnt_ptr, s0, d_pf_stage[0], lw.blob_bytes, bsz_a);
                    } else {
                        k_stage_uva_cold_iq<4><<<dec_stage_blocks, 256, 0, stream_copy>>>(
                            lw.d_exp_ptrs, d_gpu_cold_ids, cnt_ptr, s0, d_pf_stage[0], lw.blob_bytes, bsz_a);
                    }
                };
                launch_stage_chunk(0);
                CUDA_CHECK(cudaEventRecord(ev_stage_half, stream_copy));
                launch_stage_chunk(1);
                CUDA_CHECK(cudaEventRecord(ev_stage_join, stream_copy));
            } else if (use_fused_rg) {
                k_router_topk8_group_b8_iq<<<1, 256, 0, stream>>>(
                    d_router_logits, B, d_topk_w, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot);
            } else {
                k_router_topk8_1bar_iq<<<(B + 7) / 8, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w, B);
                if (d_exp_hist != nullptr && !is_verify) {
                    launch_acc_exp_hist(l, B);
                }
                if (!is_verify && pf_exact_hits_active) {
                    int n_hits = B * TOP_K;
                    k_acc_topk8_hits_iq<<<(n_hits + 255) / 256, 256, 0, stream>>>(
                        d_topk_ids, n_hits, d_step_exp_hits + (size_t)l * NUM_EXPERTS);
                }
            }

            sec_mark(stream);
            // (Shared expert for prefill was launched earlier, overlapping the router GEMM.)
            // MoE Routed Experts (Unified Hot-VRAM / Wave 9 Hybrid CPU+DMA!)
            if (exact_path && B == 1 && !use_stile_gu && !use_stile_dn && !use_hybrid_dec) {
                #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
                #undef CALL_MOE_GU_T1
                #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
                #undef CALL_MOE_DN_T1
            } else {
                bool use_wl = (!exact_path);
                const bool pf_hybrid_offsets = (!exact_path && hybrid_offload && B > 64 && use_hyb_gu && use_hyb_dn);
                const bool pf_pred_offsets = pf_hybrid_offsets && pf_pred_layer;
                uint32_t pf_group_seq = 0;
                if (!use_fused_rg && !use_hybrid_dec) {
                    if (pf_hybrid_offsets && !pf_pred_layer) pf_group_seq = ++pf_prep_seq;
                    k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt,
                        pf_pred_offsets ? d_pf_exp_off_dev : (pf_hybrid_offsets ? d_pf_exp_off_mapped : d_exp_off),
                        d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        (use_wl && !pf_pred_offsets) ? d_tile_exp : nullptr,
                        (use_wl && !pf_pred_offsets) ? d_tile_start : nullptr,
                        (use_wl && !pf_pred_offsets) ? d_tile_cnt : nullptr,
                        (use_wl && !pf_pred_offsets) ? d_n_tiles : nullptr,
                        (pf_hybrid_offsets && !pf_pred_layer) ? d_pf_prep_flag : nullptr, pf_group_seq);
                    if (pf_hybrid_offsets && !pf_pred_layer) {
                        pf_hot_expected = ++pf_hot_seq;
                        k_filter_hot_tiles_iq<<<1, 32, 0, stream>>>(
                            d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles,
                            d_exp_in_vram + (size_t)l * NUM_EXPERTS,
                            d_hot_tile_exp, d_hot_tile_start, d_hot_tile_cnt, d_hot_n_tiles,
                            d_pf_hot_cnt, d_pf_hot_flag, pf_hot_expected);
                    }
                }
                pf_mark("moe_router");
                static const int moe_gu_mult = []() { const char* e = std::getenv("QWEN4_MOE_GU_MULT"); return e ? std::atoi(e) : 8; }();
                static const int moe_dn_mult = []() { const char* e = std::getenv("QWEN4_MOE_DN_MULT"); return e ? std::atoi(e) : 8; }();
                int max_exp_grid = (B == 1) ? 8 : ((B <= 8) ? 64 : ((B <= 16) ? 128 : 256));
                int gu_grid = (B == 1) ? std::max(128, num_sms * 2) : (num_sms * std::max(1, moe_gu_mult));
                int dn_grid = (B == 1) ? std::max(256, num_sms * 6) : (num_sms * std::max(1, moe_dn_mult));
                if (exact_path) {
                    // 1. Run HOT VRAM experts IMMEDIATELY on `stream` (100% pure HBM, overlapped with cold PCIe staging + CPU!)
                    if (!skip_hot) {
                    const uint8_t* const* hot_ptrs = lw.d_exp_ptrs;
                    if (use_stile_gu) {
                        q4iq::launch_moe_gu_stile(lw.gu_type, gu_grid, stream,
                            hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok,
                            d_q8_2048, d_moe_inter_q8, lw.up_off);
                    } else {
                        #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                        #undef CALL_MOE_GU_PF8
                    }
                    if (use_stile_dn) {
                        q4iq::launch_moe_down_stile(lw.dn_type, dn_grid, stream,
                            hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot,
                            d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off);
                    } else {
                        #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(max_exp_grid, 256), 128, 0, stream>>>(hot_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                        #undef CALL_MOE_DN_GRP
                    }
                    }
                    sec_mark_sub(stream);
                    if (use_hybrid_dec) {
                        // 2. Two-chunk overlap: chunk0 compute starts as soon as chunk0 staging lands
                        // while chunk1 stages on stream_copy; then chunk1 computes after join.
                        sec_mark_sub(stream);
                        if (!skip_stg) {
                        static const int stg_gu_mult = []() { const char* e = std::getenv("QWEN4_STG_GU_MULT"); return e ? std::max(1, std::atoi(e)) : 3; }();
                        static const int stg_dn_mult = []() { const char* e = std::getenv("QWEN4_STG_DN_MULT"); return e ? std::max(1, std::atoi(e)) : 10; }();
                        int stg_gu_grid = num_sms * stg_gu_mult;
                        int stg_dn_grid = num_sms * stg_dn_mult;
                        auto launch_staged = [&](int chunk) {
                            const int* d_n_gc = reinterpret_cast<const int*>(d_doorbell_exp_seq + (chunk == 0 ? 2 : 3));
                            const int* ids = d_gpu_cold_ids + (chunk == 0 ? 0 : dec_stage_split);
                            if (use_stile_gu) {
                                q4iq::launch_moe_gu_stile(lw.gu_type, stg_gu_grid, stream,
                                    d_dec_exp_ptrs, ids, d_n_gc, d_exp_off, d_sorted_tok,
                                    d_q8_2048, d_moe_inter_q8, lw.up_off);
                            } else {
                                #define CALL_MOE_GU_PF2(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(PF_STAGE_CAP, 16), 256, 0, stream>>>(d_dec_exp_ptrs, ids, d_n_gc, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF2);
                                #undef CALL_MOE_GU_PF2
                            }
                            if (use_stile_dn) {
                                q4iq::launch_moe_down_stile(lw.dn_type, stg_dn_grid, stream,
                                    d_dec_exp_ptrs, ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot,
                                    d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_off);
                            } else {
                                #define CALL_MOE_DN_GRP2(GT) k_moe_down_grouped<GT><<<dim3(PF_STAGE_CAP, 256), 128, 0, stream>>>(d_dec_exp_ptrs, ids, d_n_gc, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP2);
                                #undef CALL_MOE_DN_GRP2
                            }
                        };
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_half, 0));
                        launch_staged(0);
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_join, 0));
                        launch_staged(1);
                        }
                        sec_mark_sub(stream);
                        // 3. Wait for NUMA-interleaved CPU AVX2 cold experts and scatter cold rows into d_moe_part8!
                        if (!skip_cpuw) {
                        k_hybrid_wait_cpu_iq<<<1, 32, 0, stream>>>(d_doorbell, d_doorbell_exp_seq);
                        k_hybrid_scatter_cold_iq<<<64, 256, 0, stream>>>(d_doorbell, d_doorbell_exp_seq, d_moe_part8);
                        }
                    }
                } else if (hybrid_offload && use_hyb_gu && use_hyb_dn) {
                    // Wave 9 Prefill (B > 64 on <=12GB GPUs): Overlap HOT-VRAM MoE with Double-Buffered 25 GB/s DMA Staging
                    // + idle CPU pool share for cold experts with few tokens (few PCIe bytes saved per hop)!
                    static const int cpu_share_chunk_max = []() {
                        const char* e = std::getenv("QWEN4_CPU_SHARE_MAX_CHUNK");
                        return e ? std::atoi(e) : 3072;
                    }();
                    static const int cpu_share_chunk_toks = []() {
                        const char* e = std::getenv("QWEN4_CPU_SHARE_MAX_TOKENS");
                        int v = e ? std::atoi(e) : 8;
                        return std::max(1, std::min(8, v));
                    }();
                    static const int cpu_share_max_pairs = []() {
                        const char* e = std::getenv("QWEN4_CPU_SHARE_MAX_PAIRS");
                        int v = e ? std::atoi(e) : 512;
                        return std::max(0, std::min(HYBRID_MAX_PAIRS, v));
                    }();
                    static const bool cpu_share_log = std::getenv("QWEN4_CPU_SHARE_LOG") != nullptr;
                    static const bool cpu_share_env_on = []() {
                        const char* e = std::getenv("QWEN4_CPU_SHARE");
                        return e && e[0] != '0';
                    }();
                    const bool cpu_share_enabled = cpu_share_env_on && hybrid_offload && (B <= cpu_share_chunk_max) &&
                                                   (B <= HYBRID_MAX_TOKENS) && (B > 64) &&
                                                   use_stile_gu && use_stile_dn;
                    if (pf_pred_layer) {
                        // GPU classifier builds groups/pointers and publishes miss/overflow
                        // lists to pinned mapped memory. Group A is queued BEFORE the host
                        // waits on the classifier flag, so the GPU never idles; misses are
                        // then staged with DMA copy-engine memcpys overlapped with group A.
                        const size_t bsz = lw.blob_bytes;
                        const size_t bsz_a = align256(bsz);
                        const uint32_t cls_seq = ++pf_class_seq;
                        k_pf_build_groups_iq<<<1, 256, 0, stream>>>(
                            d_pf_exp_off_dev,
                            d_exp_in_vram + (size_t)l * NUM_EXPERTS,
                            d_pf_pred_slot + (size_t)l * NUM_EXPERTS,
                            lw.d_exp_ptrs, d_pf_stage_bases, bsz_a,
                            d_pf_stage_ptrs[0],
                            d_pf_tile_exp[0], d_pf_tile_start[0], d_pf_tile_cnt[0], d_pf_n_tiles[0],
                            d_pf_tile_exp[1], d_pf_tile_start[1], d_pf_tile_cnt[1], d_pf_n_tiles[1],
                            d_pf_tile_exp[2], d_pf_tile_start[2], d_pf_tile_cnt[2], d_pf_n_tiles[2],
                            d_pf_miss_exp_pin, d_pf_miss_slot_pin, d_pf_miss_cnt_pin,
                            d_pf_ovf_exp_pin, d_pf_ovf_slot_pin, d_pf_ovf_cnt_pin,
                            d_pf_prompt_hits_dev + (size_t)l * NUM_EXPERTS,
                            NUM_EXPERTS, d_pf_ovf_safe_pin, d_pf_class_flag, cls_seq);
                        static const int pf_grid_y_override = []() {
                            const char* e = std::getenv("QWEN4_PF_GRID_Y");
                            return e ? std::atoi(e) : 0;
                        }();
                        int pf_grid_y = pf_grid_y_override > 0 ? pf_grid_y_override
                            : ((B * TOP_K + 63 * NUM_EXPERTS) / 64);
                        pf_grid_y = std::max(1, std::min(PF_TILE_CAP, pf_grid_y));
                        auto launch_group = [&](int idx) {
                            if (use_stile_gu) {
                                q4iq::launch_moe_gu_pf_stile4(lw.gu_type, 16, pf_grid_y, stream,
                                    d_pf_stage_ptrs[0], d_pf_tile_exp[idx], d_pf_tile_start[idx],
                                    d_pf_tile_cnt[idx], d_pf_n_tiles[idx], d_sorted_tok,
                                    pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.up_off);
                            } else {
                                // Non-stile gate/up quant (e.g. IQ1_S/IQ1_M): the generic s8tc
                                // tile kernel consumes the same staged pointer table and
                                // tile list built by the GPU classifier.
                                #define CALL_MOE_GU_PF_PRED(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(pf_grid_y, 16), 256, 0, stream>>>( \
                                    d_pf_stage_ptrs[0], d_pf_tile_exp[idx], d_pf_tile_start[idx], \
                                    d_pf_tile_cnt[idx], d_pf_n_tiles[idx], d_sorted_tok, \
                                    pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.gu_row_bytes, lw.up_off)
                                DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_PF_PRED);
                                #undef CALL_MOE_GU_PF_PRED
                            }
                            q4iq::launch_moe_down_pf_stile4(lw.dn_type, 64, pf_grid_y, stream,
                                d_pf_stage_ptrs[0], d_pf_tile_exp[idx], d_pf_tile_start[idx],
                                d_pf_tile_cnt[idx], d_pf_n_tiles[idx], d_sorted_tok, d_sorted_slot,
                                d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_off);
                        };
                        pf_mark("moe_class");
                        static const bool pf_dbg = std::getenv("QWEN4_PF_DEBUG") != nullptr;
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_pf_pref, 0));
                        pf_mark("moe_g0_pre");
                        launch_group(0);
                        pf_mark("moe_g0");
                        CUDA_CHECK(cudaEventRecord(ev_pf_Adone, stream));
                        while (*(volatile uint32_t*)h_pf_class_flag != cls_seq) { q4_cpu_pause(); }
                        std::atomic_thread_fence(std::memory_order_acquire);
                        const int n_miss = h_pf_miss_cnt_pin[0];
                        const int n_ovf  = h_pf_ovf_cnt_pin[0];
                        if (pf_dbg) {
                            fprintf(stderr, "[PFDBG] l=%d plist=%zu in_vram=%d miss=%d ovf=%d\n",
                                    l, pf_pred_exp[l].size(), 0, n_miss, n_ovf);
                            fflush(stderr);
                        }
                        if (n_miss > 0) {
                            for (int i = 0; i < n_miss; ++i) {
                                const int e  = h_pf_miss_exp_pin[i];
                                const int sl = h_pf_miss_slot_pin[i];
                                uint8_t* dst = d_pf_stage[sl >> 5] + (size_t)(sl & 31) * bsz_a;
                                CUDA_CHECK(cudaMemcpyAsync(dst, h_exp_host_ptrs[l * NUM_EXPERTS + e], bsz,
                                                           cudaMemcpyHostToDevice, stream_copy));
                            }
                            CUDA_CHECK(cudaEventRecord(ev_pf_B, stream_copy));
                            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_pf_B, 0));
                            pf_mark("moe_g1_pre");
                            launch_group(1);
                            pf_mark("moe_g1");
                        }
                        if (n_ovf > 0) {
                            CUDA_CHECK(cudaEventRecord(ev_pf_Bdone, stream));
                            const bool safe = (h_pf_ovf_safe_pin[0] != 0);
                            CUDA_CHECK(cudaStreamWaitEvent(stream_copy, safe ? ev_pf_Adone : ev_pf_Bdone, 0));
                            for (int i = 0; i < n_ovf; ++i) {
                                const int e  = h_pf_ovf_exp_pin[i];
                                const int sl = h_pf_ovf_slot_pin[i];
                                uint8_t* dst = d_pf_stage[sl >> 5] + (size_t)(sl & 31) * bsz_a;
                                CUDA_CHECK(cudaMemcpyAsync(dst, h_exp_host_ptrs[l * NUM_EXPERTS + e], bsz,
                                                           cudaMemcpyHostToDevice, stream_copy));
                            }
                            CUDA_CHECK(cudaEventRecord(ev_pf_C, stream_copy));
                            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_pf_C, 0));
                            launch_group(2);
                            pf_mark("moe_g2");
                        }
                    } else {
                    const double _prep_t0 = prof_prefill ? now_sec() : 0.0;
                    while (*(volatile uint32_t*)h_pf_prep_flag != pf_group_seq) { q4_cpu_pause(); }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (cpu_share_enabled) {
                        const size_t n_sort = (size_t)B * 8;
                        h_cpu_tok_buf.resize(n_sort);
                        h_cpu_slot_buf.resize(n_sort);
                        h_cpu_w_buf.resize(n_sort);
                        CUDA_CHECK(cudaMemcpyAsync(h_cpu_tok_buf.data(),  d_sorted_tok,  n_sort * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_cpu_slot_buf.data(), d_sorted_slot, n_sort * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_cpu_w_buf.data(),    d_topk_w,      n_sort * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    if (prof_prefill) pf_prep_sync_ms += (now_sec() - _prep_t0) * 1000.0;
                    const double _prep_t1 = prof_prefill ? now_sec() : 0.0;

                    // Build active GPU/CPU COLD expert list; HOT tile list is built on-device.
                    int cold_all[NUM_EXPERTS];
                    int n_cold_all = 0;
                    for (int e = 0; e < NUM_EXPERTS; ++e) {
                        int st = h_pf_exp_off[e];
                        int cnt = h_pf_exp_off[e + 1] - st;
                        if (cnt <= 0) continue;
                        h_pf_prompt_hits[l * NUM_EXPERTS + e] += cnt;
                        if (exp_vram_slot[l * NUM_EXPERTS + e] < 0) {
                            cold_all[n_cold_all++] = e;
                        }
                    }
                    int cpu_ent_exp[HYBRID_MAX_EXPERTS];
                    int cpu_ent_st[HYBRID_MAX_EXPERTS];
                    int cpu_ent_cnt[HYBRID_MAX_EXPERTS];
                    int n_cpu_ent = 0, n_cpu_pairs = 0;
                    bool cpu_sel[NUM_EXPERTS] = {};
                    if (cpu_share_enabled && n_cold_all > 0 && cpu_share_max_pairs > 0) {
                        // Smallest cold experts first: best DMA saved per CPU chunk.
                        int order[NUM_EXPERTS];
                        for (int i = 0; i < n_cold_all; ++i) order[i] = cold_all[i];
                        std::sort(order, order + n_cold_all, [&](int a, int b) {
                            int ca = h_pf_exp_off[a + 1] - h_pf_exp_off[a];
                            int cb = h_pf_exp_off[b + 1] - h_pf_exp_off[b];
                            return (ca != cb) ? (ca < cb) : (a < b);
                        });
                        for (int oi = 0; oi < n_cold_all; ++oi) {
                            const int e = order[oi];
                            const int st = h_pf_exp_off[e];
                            const int cnt = h_pf_exp_off[e + 1] - st;
                            const int chunks = (cnt + cpu_share_chunk_toks - 1) / cpu_share_chunk_toks;
                            if (n_cpu_pairs + cnt > cpu_share_max_pairs) break; // sorted ascending
                            if (n_cpu_ent + chunks > HYBRID_MAX_EXPERTS) break;
                            if (n_cpu_pairs + cnt > HYBRID_MAX_PAIRS) break;
                            cpu_sel[e] = true;
                            n_cpu_pairs += cnt;
                            for (int k = 0; k < cnt; k += cpu_share_chunk_toks) {
                                cpu_ent_exp[n_cpu_ent] = e;
                                cpu_ent_st[n_cpu_ent]  = st + k;
                                cpu_ent_cnt[n_cpu_ent] = std::min(cpu_share_chunk_toks, cnt - k);
                                n_cpu_ent++;
                            }
                        }
                    }
                    int cold_list[NUM_EXPERTS];
                    int n_cold_act = 0;
                    for (int i = 0; i < n_cold_all; ++i) {
                        const int e = cold_all[i];
                        if (!cpu_sel[e]) cold_list[n_cold_act++] = e;
                    }
                    static const bool pf_pred_log = std::getenv("QWEN4_PF_PRED_LOG") != nullptr;
                    if (pf_pred_log) {
                        int active_n = 0, hot_n = 0, cold_n = 0;
                        int pred_hits[4] = {0,0,0,0};
                        const int Ptest[4] = {64, 96, 128, 160};
                        std::vector<int> nr;
                        for (int e = 0; e < NUM_EXPERTS; ++e) {
                            if (h_pf_exp_off[e + 1] > h_pf_exp_off[e]) {
                                active_n++;
                                if (exp_vram_slot[l * NUM_EXPERTS + e] >= 0) hot_n++; else cold_n++;
                            }
                            if (exp_vram_slot[l * NUM_EXPERTS + e] < 0) nr.push_back(e);
                        }
                        std::sort(nr.begin(), nr.end(), [&](int a, int b) {
                            uint32_t ca = h_prof_cnts[l * NUM_EXPERTS + a];
                            uint32_t cb = h_prof_cnts[l * NUM_EXPERTS + b];
                            return (ca != cb) ? (ca > cb) : (a < b);
                        });
                        uint8_t is_act[256] = {};
                        for (int e = 0; e < NUM_EXPERTS; ++e)
                            if (h_pf_exp_off[e + 1] > h_pf_exp_off[e]) is_act[e] = 1;
                        for (int pi = 0; pi < (int)nr.size(); ++pi)
                            for (int q = 0; q < 4; ++q)
                                if (pi < Ptest[q] && is_act[nr[pi]]) pred_hits[q]++;
                        fprintf(stderr, "[PF-PRED] L%d active=%d hot=%d cold=%d cand=%d P64=%d P96=%d P128=%d P160=%d\n",
                                l, active_n, hot_n, cold_n, (int)nr.size(), pred_hits[0], pred_hits[1], pred_hits[2], pred_hits[3]);
                    }
                    bool cpu_job_active = false;
                    if (n_cpu_ent > 0) {
                        CUDA_CHECK(cudaMemcpy(h_doorbell->x_q8, d_q8_2048,
                                              (size_t)B * 64 * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
                        h_doorbell->layer = l;
                        h_doorbell->B = B;
                        h_doorbell->n_cold_exp = n_cpu_ent;
                        h_doorbell->n_cold_pairs = n_cpu_pairs;
                        int pair = 0;
                        for (int ci = 0; ci < n_cpu_ent; ++ci) {
                            const int st = cpu_ent_st[ci];
                            const int cnt = cpu_ent_cnt[ci];
                            h_doorbell->cold_exp_id[ci] = cpu_ent_exp[ci];
                            h_doorbell->cold_off[ci] = pair;
                            for (int i = 0; i < cnt; ++i) {
                                const int tok = h_cpu_tok_buf[st + i];
                                const int slot = h_cpu_slot_buf[st + i];
                                h_doorbell->cold_tok[pair] = tok;
                                h_doorbell->cold_slot[pair] = slot;
                                h_doorbell->cold_w[pair] = h_cpu_w_buf[(size_t)tok * 8 + slot];
                                pair++;
                            }
                        }
                        h_doorbell->cold_off[n_cpu_ent] = pair;
                        cpu_pool.host_job_submit();
                        cpu_job_active = true;
                    }
                    // Stage batch 0 as soon as the cold list is ready, so host submit time
                    // overlaps filter_hot_tiles and DMA overlaps the end of filter_hot + hot compute.
                    const size_t bsz = lw.blob_bytes;
                    const size_t bsz_a = align256(bsz);
                    auto stage_cold_batch = [&](int b_idx, int c0, int c1) -> int {
                        const int buf = b_idx & (PF_BUFS - 1);
                        if (b_idx >= PF_BUFS) {
                            // Ensure host staging arrays for `buf` are done transferring and GPU compute is done!
                            CUDA_CHECK(cudaEventSynchronize(ev_dma[buf]));
                            CUDA_CHECK(cudaStreamWaitEvent(stream_copy, ev_comp[buf], 0));
                        }
                        int n_btiles = 0;
                        int* te = h_pf_tile_buf[buf];
                        int* ts = te + PF_TILE_CAP;
                        int* tc = ts + PF_TILE_CAP;
                        int slot = 0;
                        for (int ci = c0; ci < c1; ) {
                            int e_start = cold_list[ci];
                            int run = 1;
                            while (ci + run < c1 && cold_list[ci + run] == e_start + run) run++;
                            size_t copy_bytes = (size_t)(run - 1) * bsz_a + bsz;
                            CUDA_CHECK(cudaMemcpyAsync(
                                d_pf_stage[buf] + (size_t)slot * bsz_a,
                                h_exp_host_ptrs[l * NUM_EXPERTS + e_start],
                                copy_bytes, cudaMemcpyHostToDevice, stream_copy));
                            for (int r = 0; r < run; ++r) {
                                int e = e_start + r;
                                h_pf_stage_ptrs[buf][e] = d_pf_stage[buf] + (size_t)(slot + r) * bsz_a;
                                int st = h_pf_exp_off[e];
                                int cnt = h_pf_exp_off[e + 1] - st;
                                for (int off = 0; off < cnt; off += 64) {
                                    te[n_btiles] = e;
                                    ts[n_btiles] = st + off;
                                    tc[n_btiles] = std::min(64, cnt - off);
                                    n_btiles++;
                                }
                            }
                            slot += run;
                            ci += run;
                        }
                        te[3 * PF_TILE_CAP] = n_btiles;
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_stage_ptrs[buf], h_pf_stage_ptrs[buf], NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_exp[buf],   te, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_start[buf], ts, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_tile_cnt[buf],   tc, n_btiles * sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaMemcpyAsync(d_pf_n_tiles[buf],    &te[3 * PF_TILE_CAP], sizeof(int), cudaMemcpyHostToDevice, stream_copy));
                        CUDA_CHECK(cudaEventRecord(ev_dma[buf], stream_copy));
                        return n_btiles;
                    };
                    if (prof_prefill) pf_prep_build_ms += (now_sec() - _prep_t1) * 1000.0;
                    const double _prep_t2 = prof_prefill ? now_sec() : 0.0;
                    int n_batches = (n_cold_act + PF_STAGE_CAP - 1) / PF_STAGE_CAP;
                    int next_ntiles = 0;
                    if (n_batches > 0) {
                        next_ntiles = stage_cold_batch(0, 0, std::min(PF_STAGE_CAP, n_cold_act));
                    }
                    if (prof_prefill) pf_prep_stage_ms += (now_sec() - _prep_t2) * 1000.0;
                    while (*(volatile uint32_t*)h_pf_hot_flag != pf_hot_expected) { q4_cpu_pause(); }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    pf_mark("moe_prep_wait");
                    const int n_hot_tiles = h_pf_hot_cnt[0];
                    if (cpu_share_log) {
                        fprintf(stderr, "[CPU-SHARE] L%d hot_exp=%d hot_tiles=%d cpu_ent=%d/%d cpu_pairs=%d gpu_cold=%d\n",
                                l, n_hot_tiles / 2, n_hot_tiles, n_cpu_ent, n_cold_all, n_cpu_pairs, n_cold_act);
                    }



                    pf_mark("moe_prep");
                    // 2. Launch HOT VRAM MoE on stream while Batch 0 is staging.
                    if (n_hot_tiles > 0) {
                        int hot_grid = std::max(1, n_hot_tiles);
                        if (use_stile_gu) {
                            q4iq::launch_moe_gu_pf_stile4(lw.gu_type, 16, hot_grid, stream,
                                lw.d_exp_ptrs, d_hot_tile_exp, d_hot_tile_start, d_hot_tile_cnt, d_hot_n_tiles,
                                d_sorted_tok, pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.up_off);
                        } else {
                            #define CALL_MOE_GU_HOTW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(hot_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_hot_tile_exp, d_hot_tile_start, d_hot_tile_cnt, d_hot_n_tiles, d_sorted_tok, pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_HOTW);
                            #undef CALL_MOE_GU_HOTW
                        }
                        if (use_stile_dn) {
                            q4iq::launch_moe_down_pf_stile4(lw.dn_type, 64, hot_grid, stream,
                                lw.d_exp_ptrs, d_hot_tile_exp, d_hot_tile_start, d_hot_tile_cnt, d_hot_n_tiles,
                                d_sorted_tok, d_sorted_slot, d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_off);
                        } else {
                            #define CALL_MOE_DN_HOTW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(hot_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_hot_tile_exp, d_hot_tile_start, d_hot_tile_cnt, d_hot_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_HOTW);
                            #undef CALL_MOE_DN_HOTW
                        }
                    }

                    // 3. Double-buffered async DMA staging for remaining COLD experts!
                    for (int b = 0; b < n_batches; ++b) {
                        const int buf = b & (PF_BUFS - 1);
                        const int cur_ntiles = next_ntiles;
                        // Kick off next batch DMA into the other buffer BEFORE launching compute!
                        if (b + 1 < n_batches) {
                            int c0 = (b + 1) * PF_STAGE_CAP;
                            int c1 = std::min(c0 + PF_STAGE_CAP, n_cold_act);
                            next_ntiles = stage_cold_batch(b + 1, c0, c1);
                        }
                        pf_mark("moe_pre_wait");
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_dma[buf], 0));
                        pf_mark("moe_post_wait");
                        int cg = std::max(1, cur_ntiles);
                        if (use_stile_gu) {
                            q4iq::launch_moe_gu_pf_stile4(lw.gu_type, 16, cg, stream,
                                d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf],
                                d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok,
                                pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.up_off);
                        } else {
                            #define CALL_MOE_GU_STGW(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(cg, 16), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.gu_row_bytes, lw.up_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_STGW);
                            #undef CALL_MOE_GU_STGW
                        }
                        if (use_stile_dn) {
                            q4iq::launch_moe_down_pf_stile4(lw.dn_type, 64, cg, stream,
                                d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf],
                                d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot,
                                d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_off);
                        } else {
                            #define CALL_MOE_DN_STGW(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(cg, 64), 256, 0, stream>>>(d_pf_stage_ptrs[buf], d_pf_tile_exp[buf], d_pf_tile_start[buf], d_pf_tile_cnt[buf], d_pf_n_tiles[buf], d_sorted_tok, d_sorted_slot, d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                            DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_STGW);
                            #undef CALL_MOE_DN_STGW
                        }
                        CUDA_CHECK(cudaEventRecord(ev_comp[buf], stream));
                        pf_mark("moe_post_comp");
                    }
                    // Ensure stream_copy is synchronized before next layer touches h_pf_tile_buf[0]
                    if (n_batches > 0) {
                        CUDA_CHECK(cudaStreamSynchronize(stream_copy));
                    }
                    if (cpu_job_active) {
                        const double cw0 = cpu_share_log ? now_sec() : 0.0;
                        cpu_pool.host_job_wait();
                        if (cpu_share_log) {
                            fprintf(stderr, "[CPU-SHARE] L%d wait_ms=%.3f\n", l, (now_sec() - cw0) * 1000.0);
                        }
                        if (n_cpu_pairs > 0) {
                            k_prefill_scatter_cpu_iq<<<n_cpu_pairs, 256, 0, stream>>>(
                                d_doorbell, d_moe_part8, n_cpu_pairs);
                        }
                    }
                    }
                } else {
                    // Wave 4.6/6 Prefill (B > 64, 100% VRAM): Coalesced Super-Tile & 64-Token Work-Tile Direct-INT8-TC!
                    // The non-stile kernels handle one tile per block. Each expert can waste 63 rows.
                    constexpr auto max_tiles = [](int rows) { return (rows * TOP_K + 63 * NUM_EXPERTS) / 64; };
                    // 4096 tokens can route 129 rows to 252 experts and 65 rows to the other four.
                    static_assert(max_tiles(4096) >= 252 * 3 + 4 * 2 && max_tiles(8192) <= PF_TILE_CAP);
                    const int wl_grid = max_tiles(B);
                    if (use_stile_gu) {
                        q4iq::launch_moe_gu_pf_stile4(lw.gu_type, 16, wl_grid, stream,
                            lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles,
                            d_sorted_tok, pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.up_off);
                    } else if (gtype_supports_moe_s8tc(lw.gu_type)) {
                        #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, pf_x_qs(), pf_x_ds(), pf_inter_qs(), pf_inter_ds(), lw.gu_row_bytes, lw.up_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                        #undef CALL_MOE_GU_WL
                    } else {
                        #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                        #undef CALL_MOE_GU_PF
                    }
                    if (use_stile_dn) {
                        q4iq::launch_moe_down_pf_stile4(lw.dn_type, 64, wl_grid, stream,
                            lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles,
                            d_sorted_tok, d_sorted_slot, d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_off);
                    } else if (gtype_supports_moe_s8tc(lw.dn_type)) {
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, pf_inter_qs(), pf_inter_ds(), d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                        #undef CALL_MOE_DN_WL
                    } else {
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                        #undef CALL_MOE_DN_PF
                    }
                }
            }
            }

            if (!exact_path && hybrid_offload && B > 64) {
                CUDA_CHECK(cudaEventRecord(ev_pf_free, stream));
            }
            if (par_shared) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
            }
            pf_mark("moe");
            sec_mark(stream);

            // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
            // Wave 5: 1-read MoE[8]+Shared pre-reducer for ALL B (100% bit-identical BF16, eliminates 4x moe_part8 reads!)
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
            float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
            const bool last_layer = (l + 1 >= NUM_LAYERS);
            const bool norm_as_bf16 = (exact_path || last_layer);
            const bool fuse_moe_combine = (!exact_path && moe_part8_half && pf_sh_half && B > 32);
            const bool fuse_moe_combine_f32 = (!moe_part8_half);
            if (!fuse_moe_combine && !fuse_moe_combine_f32) {
                if (moe_part8_half) {
                    if (pf_sh_half) {
                        if (B <= 32) k_moe_reduce8_shared_iq_half2<<<dim3(B, 4), 64, 0, stream>>>(reinterpret_cast<const half*>(d_moe_part8), reinterpret_cast<const half*>(d_sh_out), d_sh_gate_f32, d_block_out);
                        else         k_moe_reduce8_shared_iq_half2<<<B, 256, 0, stream>>>(reinterpret_cast<const half*>(d_moe_part8), reinterpret_cast<const half*>(d_sh_out), d_sh_gate_f32, d_block_out);
                    } else {
                        if (B <= 32) k_moe_reduce8_shared_iq_half<<<dim3(B, 4), 64, 0, stream>>>(reinterpret_cast<const half*>(d_moe_part8), d_sh_out, d_sh_gate_f32, d_block_out);
                        else         k_moe_reduce8_shared_iq_half<<<B, 256, 0, stream>>>(reinterpret_cast<const half*>(d_moe_part8), d_sh_out, d_sh_gate_f32, d_block_out);
                    }
                } else {
                    if (B <= 32) k_moe_reduce8_shared_iq<<<dim3(B, 4), 64, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
                    else         k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
                }
            }
            pf_mark("reduce8");
            if (fuse_moe_combine) {
                k_hc_combine_cvec_norm_q8_b4<false, true><<<B, 256, 0, stream>>>(
                    d_hyper, d_block_out, d_inj_w,
                    cvec_v, cvec_s, next_nw,
                    norm_as_bf16 ? d_normed : nullptr,
                    (l + 1 < NUM_LAYERS && need_dense_q8) ? d_q8_8192 : nullptr,
                    nullptr, 0,
                    norm_as_bf16 ? nullptr : reinterpret_cast<half*>(d_normed),
                    reinterpret_cast<const half*>(d_moe_part8),
                    reinterpret_cast<const half*>(d_sh_out),
                    d_sh_gate_f32, nullptr, nullptr);
            } else if (fuse_moe_combine_f32) {
                k_hc_combine_cvec_norm_q8_b4<false, false, true><<<B, 256, 0, stream>>>(
                    d_hyper, d_block_out, d_inj_w,
                    cvec_v, cvec_s, next_nw,
                    norm_as_bf16 ? d_normed : nullptr,
                    (l + 1 < NUM_LAYERS && need_dense_q8) ? d_q8_8192 : nullptr,
                    nullptr, 0,
                    norm_as_bf16 ? nullptr : reinterpret_cast<half*>(d_normed),
                    nullptr, nullptr, d_sh_gate_f32,
                    reinterpret_cast<const float*>(d_moe_part8), d_sh_out);
            } else {
                k_hc_combine_cvec_norm_q8_b4<false><<<B, 256, 0, stream>>>(
                    d_hyper, d_block_out, d_inj_w,
                    cvec_v, cvec_s, next_nw,
                    norm_as_bf16 ? d_normed : nullptr,
                    (l + 1 < NUM_LAYERS && need_dense_q8) ? d_q8_8192 : nullptr,
                    nullptr, 0,
                    norm_as_bf16 ? nullptr : reinterpret_cast<half*>(d_normed),
                    nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            pf_mark("ffn");
            sec_mark(stream);
            if (pf_prog_adapt_chunk) progressive_prefill_adapt_layer(l, pf_pred_layer);
        }
        pf_cur_layer = -1;

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head && !skip_lm && l_end == NUM_LAYERS) {
            int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            launch_output_hc_and_lmhead(norm_src, lm_B);
        }
        pf_mark("lm");
        sec_mark(stream);
        if (is_verify && run_lm_head && d_poll != nullptr && l_end == NUM_LAYERS) {
            k_publish_verify_poll<<<1, 256, 0, stream>>>(d_poll, d_out_ids, d_topk_v, d_topk_i, B, d_poll_verify_seq);
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path);
    void launch_acc_exp_hist(int layer, int B);
    void enable_expert_profiler() {
        if (!d_exp_hist) {
            CUDA_CHECK(cudaMalloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_sections() {
        const int NEV = NUM_LAYERS * 6 + 1;
        auto report = [&](const char* tag, const double seg[6], double total, double wall_ms) {
            fprintf(stderr, "[SECTIONS %s] gpu_total=%.2f wall=%.2f ms | attn+gdn+inHC=%.2f | hc+ffnHC=%.2f | shared+router=%.2f | MoE=%.2f | layerHC=%.2f | lmhead+out=%.2f\n",
                    tag, total, wall_ms, seg[0], seg[1], seg[2], seg[3], seg[4], seg[5]);
        };
        auto alloc_evs = [&]() {
            sec_evs.assign(NEV, nullptr);
            for (int i = 0; i < NEV; ++i) CUDA_CHECK(cudaEventCreate(&sec_evs[i]));
        };
        auto free_evs = [&]() {
            for (auto e : sec_evs) if (e) cudaEventDestroy(e);
            sec_evs.clear();
        };
        auto collect = [&](const char* tag, double wall_ms) {
            double seg[6] = {0,0,0,0,0,0};
            for (int l = 0; l < NUM_LAYERS; ++l) {
                const int b = 6 * l;
                for (int k = 0; k < 5; ++k) {
                    float d = 0; cudaEventElapsedTime(&d, sec_evs[b+k], sec_evs[b+k+1]); seg[k] += d;
                }
            }
            float d = 0; cudaEventElapsedTime(&d, sec_evs[6*NUM_LAYERS-1], sec_evs[6*NUM_LAYERS]); seg[5] += d;
            report(tag, seg, seg[0]+seg[1]+seg[2]+seg[3]+seg[4]+seg[5], wall_ms);
        };
        auto make_prompt = [](int n, uint64_t seed) {
            std::vector<int64_t> pr(n);
            uint64_t st = seed;
            for (auto& x : pr) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; x = (int64_t)(st % 248000ULL); }
            return pr;
        };
        // 1) Prefill chunk sections (2048 random tokens, warmed with a different 2048-token prompt)
        {
            auto warm = make_prompt(2048, 0x1234567890abcdefULL);
            auto pr   = make_prompt(2048, 88172645463325252ULL);
            reset_state();
            prefill(warm, nullptr, nullptr);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            reset_state();
            alloc_evs();
            sec_ev_n = 0; sec_prof = true;
            const double t0 = now_sec();
            prefill(pr, nullptr, nullptr);
            sec_prof = false;
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const double wall_ms = (now_sec() - t0) * 1000.0;
            collect("prefill2048", wall_ms);
            free_evs();
        }
        // 2) Verify T=8 sections (warmed once)
        {
            std::vector<int64_t> ids(8);
            uint64_t st = 123456789123ULL;
            for (auto& x : ids) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; x = (int64_t)(st % 248000ULL); }
            auto setup_v = [&]() {
                reset_state();
                int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
                CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
                h_ple_prev_cpu[0] = h_ple_prev_cpu[1] = PLE_EOS_ID;
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data(), ids.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                int pos0 = 64;
                int64_t anch = ids[0];
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &pos0, sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anch, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ple_stage_batch(ids.data(), 8, nullptr);
            };
            alloc_evs();
            setup_v();
            {
                PoolGuard pg(cpu_pool, hybrid_offload);
                forward_target_body(8, true, false, d_pos, 0, true, false);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            ple_stage_done();
            setup_v();
            {
                PoolGuard pg(cpu_pool, hybrid_offload);
                sec_ev_n = 0; sec_prof = true;
                const double t0 = now_sec();
                forward_target_body(8, true, false, d_pos, 0, true, false);
                sec_prof = false;
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const double wall_ms = (now_sec() - t0) * 1000.0;
                collect("verify8", wall_ms);
            }
            free_evs();
            ple_stage_done();
            reset_state();
        }
    }

    void profile_step_latency() {
        PoolGuard _pg(cpu_pool, hybrid_offload);
        const std::vector<int64_t> ids(max_verify_T, 1);
        auto prepare_ple = [&](int width) {
            if (!width) return;
            h_ple_prev_cpu[0] = h_ple_prev_cpu[1] = ids.front();
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data(), (size_t)width * sizeof(int64_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, h_ple_prev_cpu, sizeof(h_ple_prev_cpu),
                                       cudaMemcpyHostToDevice, stream));
            ple_stage_batch(ids.data(), width, nullptr);
        };
        auto ple_rows_hash = [&](int width) {
            const size_t count = (size_t)width * PLE_NUM_HEADS;
            std::vector<int64_t> ram_rows;
            const int64_t* rows = ple_row_scratch.data();
            if (!ple_direct_mode) {
                std::vector<int64_t> tokens(width);
                int64_t prev[2];
                CUDA_CHECK(cudaMemcpyAsync(tokens.data(), d_tok_ids, tokens.size() * sizeof(tokens[0]),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(prev, d_ple_prev, sizeof(prev), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ram_rows.resize(count);
                ple_resolve_rows(tokens.data(), width, prev, nullptr, h_ple_mult.data(),
                                 h_ple_offs.data(), h_ple_vsz.data(), ram_rows.data());
                rows = ram_rows.data();
            }
            uint64_t hash = 14695981039346656037ULL;
            for (size_t i = 0; i < count; ++i) hash = (hash ^ (uint64_t)rows[i]) * 1099511628211ULL;
            return hash;
        };
        auto bench = [&](const char* name, auto fn, int iters, int ple_width = 0) {
            prepare_ple(ple_width);
            const uint64_t first = ple_width ? ple_rows_hash(ple_width) : 0;
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const uint64_t timed = ple_width ? ple_rows_hash(ple_width) : 0;
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            ple_stage_done();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE] %-22s: %.3f ms GPU graph time\n", name, ms / iters);
            if (ple_width) {
                const uint64_t after = ple_rows_hash(ple_width);
                printf("  [PROFILE PLE] T=%d first=%016llx timed=%016llx after=%016llx\n", ple_width,
                       (unsigned long long)first, (unsigned long long)timed, (unsigned long long)after);
            }
        };
        int p0 = 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        bench("T=1 dense (graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 30, 1);
        bench("T=8 verify (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20, 8);
        if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15, 16);
        if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10, 32);
        if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10, 64);
        if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8, 128);
        if (has_dflash) {
            bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
            bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
            // The RAM-only fused graph overwrites d_tok_ids, so run it after the shared cases.
            if (!ple_direct_mode)
                bench("DF+Verify mega (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 20);
        }
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    // tap_row0 (PR #8/#6): row of d_df_taps holding the first of the n_tok tokens; prefill commits a chunk tail in place.
    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, cudaStream_t st_override = nullptr,
                            int tap_row0 = 0) {
        if (!has_dflash || n_tok <= 0) return;
        cudaStream_t st = (st_override != nullptr) ? st_override : stream;
        const __nv_bfloat16* taps = d_df_taps + (size_t)tap_row0 * 10240;
        bool need_q8 = (n_tok <= 64);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, st>>>(taps, d_df_q8_10240, 10240);
        matmul_iq(df_fc, taps, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false, false, false, st);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, st>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false, false, false, st);
            k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, st>>>(
                d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
        }
        if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm) {
        k_df_embed_block_iq<<<dim3(8, 8), 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
        k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);

            matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
            // Wave 5: Shared-KV Batched B=8 x GQA-8 FP16-TC Split-KV DFlash2 Attention (1.74ms -> ~0.10ms at 18K!)
            k_df_attn_qkv_prep_iq<<<dim3(8, 18), 128, 0, stream>>>(
                d_df_qkv, dl.q_norm, dl.k_norm, d_df_q_rot, d_df_k_draft, ctx_len_ptr, ctx_len_imm);
            k_df_attn_gqa8_b8_f16tc_iq<<<dim3(2, DF_ATTN_SPLITS), 256, 0, stream>>>(
                d_df_q_rot, d_df_k_draft, d_df_qkv, d_df_k_cache[l], d_df_v_cache[l],
                d_part_O, d_df_part_m, d_df_part_l, ctx_len_ptr, ctx_len_imm);
            k_df_attn_splitkv_reduce_iq<<<dim3(8, 16), 128, 0, stream>>>(
                d_part_O, d_df_part_m, d_df_part_l, d_df_attn);
            k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
            matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);

            GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
            matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
            k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
            matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
        }

        // Wave 4/8: 8-Warp High-Occupancy Coalesced INT8-TC DFlash2 Top-16 LM-Head (~0.16 ms @ 98K vocab!)
        if (d_df_lm_q4 != nullptr) {
            k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 256, 0, stream>>>(
                d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, df_lm_q4_compact);
        } else if (w_lm_head.is_s8tc) {
            #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 256, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, false)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
            #undef CALL_DFLM_P
        } else {
            switch (w_lm_head.gtype) {
                case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<7, 256, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);

        GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
        if (use_tree && df_conf_thresh <= 0.0f) {
            float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
            k_df_selector_tree_iq<<<1, 512, 0, stream>>>(
                d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb,
                d_df_block, d_tree_spec, d_tree_temp, tree_decay, tree_max_width, d_suf_hint,
                d_df_verify_len, eff_sp);
            if (eff_sp > 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            }
        } else {
            k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
                d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block,
                d_df_verify_len, df_conf_thresh);
            if (d_tree_spec != nullptr) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
            if (df_conf_thresh > 0.0f) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (d_poll != nullptr) {
            k_publish_draft_poll<<<1, 256, 0, stream>>>(d_poll, d_df_block, d_tree_spec, d_df_verify_len, d_tok_ids, d_poll_draft_seq);
        }
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t2_dense);         clr(graph_t2_sparse);
        clr(graph_t3_dense);         clr(graph_t3_sparse);
        clr(graph_t4_dense);         clr(graph_t4_sparse);
        clr(graph_t5_dense);         clr(graph_t5_sparse);
        clr(graph_t6_dense);         clr(graph_t6_sparse);
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t4_tree_dense);    clr(graph_t4_tree_sparse);
        clr(graph_t6_tree_dense);    clr(graph_t6_tree_sparse);
        clr(graph_t8_tree_dense);    clr(graph_t8_tree_sparse);
        clr(graph_t8_tree_a_dense);  clr(graph_t8_tree_a_sparse);
        clr(graph_t8_tree_b_dense);  clr(graph_t8_tree_b_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_df_draft);
        clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
        for (int i = 0; i < 8; ++i) {
            clr(graph_commit[i]); clr(graph_commit_tree[i]);
            clr(graph_commit_df[i]); clr(graph_commit_tgt[i]);
            clr(graph_commit_tree_df[i]); clr(graph_commit_tree_tgt[i]);
        }

        auto cap = [&](auto fn, int stamp_base = 0) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            sec_ev_n = stamp_base; sec_prof = sec_stamp_mode;
            fn();
            sec_prof = false;
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        int64_t dummy[128];
        for (int i = 0; i < 128; ++i) dummy[i] = 1;
        {
            PoolGuard _pg(cpu_pool, hybrid_offload);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            ple_stage_batch(dummy, 1, nullptr);
            forward_target_body(1, false, false, d_pos, 0, true);
            ple_stage_done();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        reset_state();

        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        if (has_dflash && df_conf_thresh > 0.0f) {
            graph_t2_dense  = cap([&]() { forward_target_body(2, true, false, d_pos, 0, true); });
            graph_t2_sparse = cap([&]() { forward_target_body(2, true, true,  d_pos, 0, true); });
            graph_t3_dense  = cap([&]() { forward_target_body(3, true, false, d_pos, 0, true); });
            graph_t3_sparse = cap([&]() { forward_target_body(3, true, true,  d_pos, 0, true); });
            graph_t4_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true); });
            graph_t4_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true); });
            graph_t5_dense  = cap([&]() { forward_target_body(5, true, false, d_pos, 0, true); });
            graph_t5_sparse = cap([&]() { forward_target_body(5, true, true,  d_pos, 0, true); });
            graph_t6_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true); });
            graph_t6_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true); });
        }
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
        const float eff_sp_cap = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
        if (has_dflash) {
            const float eff_sp = eff_sp_cap;
            const bool tree_mega = (use_tree && df_conf_thresh <= 0.0f && eff_sp <= 0.0f);
            graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
            if (use_tree && df_conf_thresh <= 0.0f && (eff_sp > 0.0f || ple_direct_mode)) {
                if (eff_sp > 0.0f) {
                    graph_t4_tree_dense  = cap([&]() { forward_target_body(4, true, false, d_pos, 0, true, true); });
                    graph_t4_tree_sparse = cap([&]() { forward_target_body(4, true, true,  d_pos, 0, true, true); });
                    graph_t6_tree_dense  = cap([&]() { forward_target_body(6, true, false, d_pos, 0, true, true); });
                    graph_t6_tree_sparse = cap([&]() { forward_target_body(6, true, true,  d_pos, 0, true, true); });
                }
                graph_t8_tree_dense  = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true); });
                graph_t8_tree_sparse = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true, true); });
                graph_t8_tree_a_dense  = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true, nullptr, 0, 1); }, 0);
                graph_t8_tree_a_sparse = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true, true, nullptr, 0, 1); }, 0);
                graph_t8_tree_b_dense  = cap([&]() { forward_target_body(8, true, false, d_pos, 0, true, true, nullptr, 1, NUM_LAYERS); }, 9);
                graph_t8_tree_b_sparse = cap([&]() { forward_target_body(8, true, true,  d_pos, 0, true, true, nullptr, 1, NUM_LAYERS); }, 9);
            }
            if (!ple_direct_mode && df_conf_thresh <= 0.0f && !(use_tree && eff_sp > 0.0f)) {
            graph_df_verify_dense = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                if (tree_mega) {
                    // Overlap 256 B D2H (block + TreeSpecIQ) on stream_aux behind Layer 0 verify!
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_aux));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream_aux));
                }
                forward_target_body(8, true, false, d_pos, 0, true, tree_mega);
            });
            graph_df_verify_sparse = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                if (tree_mega) {
                    CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_aux));
                    CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream_aux));
                }
                forward_target_body(8, true, true, d_pos, 0, true, tree_mega);
            });
            }
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            if (!has_dflash) {
                graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0, false); });
            }
            if (has_dflash) {
                graph_commit_df[n_acc - 1] = cap([&, n_acc]() {
                    commit_verify_state_body(n_acc, d_commit_pos, 0, false, d_commit_tok_ids, 1);
                });
            }
            graph_commit_tgt[n_acc - 1] = cap([&, n_acc]() {
                commit_verify_state_body(n_acc, d_commit_pos, 0, false, d_commit_tok_ids, 2);
            });
            if (has_dflash) {
                graph_commit_tree_df[n_acc - 1] = cap([&, n_acc]() {
                    commit_verify_state_body(n_acc, d_commit_pos, 0, true, d_commit_tok_ids, 1);
                });
                graph_commit_tree_tgt[n_acc - 1] = cap([&, n_acc]() {
                    commit_verify_state_body(n_acc, d_commit_pos, 0, true, d_commit_tok_ids, 2);
                });
            }
        }
        graphs_captured = true;
        printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d%s)!\n",
               max_verify_T, pf_chunk, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit,
               (has_dflash && use_tree && df_conf_thresh <= 0.0f) ? ", Lattice-DDTree ON" : "");
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids, std::mt19937_64* rng = nullptr,
                    const q4_sample::TokenTracker* tracker = nullptr) {
        const bool pft_on = std::getenv("QWEN4_PREFILL_TIMING") != nullptr;
        const double pft0 = pft_on ? now_sec() : 0.0;
        if (adapt_async_busy) {
            CUDA_CHECK(cudaStreamSynchronize(stream_adapt));
            adapt_async_busy = false;
        }
        ensure_prefill_scratch();
        prefill_hi4_active = false;
        const double pft_scratch = pft_on ? now_sec() : 0.0;
        cudaEvent_t pfb_r0 = nullptr, pfb_r1 = nullptr;
        std::vector<std::pair<cudaEvent_t,cudaEvent_t>> pfb_commits, pfb_saves;
        cudaEvent_t pfb_s0 = nullptr, pfb_p1 = nullptr;
        if (pft_on) {
            cudaEventCreate(&pfb_r0); cudaEventCreate(&pfb_r1);
            cudaEventCreate(&pfb_s0); cudaEventCreate(&pfb_p1);
            cudaEventRecord(pfb_r0, stream);
        }
        int N = (int)ids.size();
        pf_last_reused = 0;
        pf_last_prefilled = 0;
        // PR #8/#6 (opt-in): resume from the deepest checkpoint still resident in KV.
        // A hit also needs to restore the DFlash anchor and reset the tree state.
        int start_pos = 0;
        if (prof_prelude) pf_mark("pf_pre0");
        int slot_idx = prefix_cache.find_best_slot(ids);
        if (slot_idx >= 0) {
            if (adapt_dma_pending) {  // adaptive-DMA safety: never restore over in-flight swaps
                CUDA_CHECK(cudaStreamSynchronize(stream_copy));
                adapt_dma_pending = false;
            }
            start_pos = prefix_cache.restore_checkpoint(
                slot_idx, d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream);
            cur_pos = start_pos;
            df_ctx_len = start_pos;
            *h_pos_pin = cur_pos;
            *h_df_ctx_len_pin = df_ctx_len;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, h_df_ctx_len_pin, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (has_dflash) {
                const int64_t anchor_tok = ids[start_pos - 1];  // last restored token
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anchor_tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                if (d_tree_spec) k_set_linear_tree_spec_iq<<<1, 32, 0, stream>>>(d_tree_spec);
                if (d_suf_hint) CUDA_CHECK(cudaMemsetAsync(d_suf_hint, 0, sizeof(SuffixHintIQ), stream));
            }
            // Mirror restored d_ple_prev on CPU for --ple-io direct mode
            h_ple_prev_cpu[0] = (start_pos >= 2) ? ids[start_pos - 2] : PLE_EOS_ID;
            h_ple_prev_cpu[1] = (start_pos >= 1) ? ids[start_pos - 1] : PLE_EOS_ID;
            prefix_cache.invalidate_after(start_pos);
            pf_last_reused = (uint64_t)start_pos;
        } else {
            reset_state();
        }
        if (pft_on) cudaEventRecord(pfb_r1, stream);
        if (prof_prelude) pf_mark("pf_restore");
        if (ple_debug) {
            ple_pf = {};
            ple_dec = {};
            ple_prefetch_wait_ms = ple_sync_io_ms = 0;
            ple_prefetch_batches = 0;
            ple_direct.stats = &ple_pf;
        }
        pf_exact_hits_active = false;
        pf_prog_dirty = false;
        if (hybrid_offload) {
            rebuild_pf_pred_tables(stream);
            memset(h_pf_prompt_hits, 0, sizeof(h_pf_prompt_hits));
            if (d_pf_prompt_hits_dev != nullptr)
                CUDA_CHECK(cudaMemsetAsync(d_pf_prompt_hits_dev, 0, sizeof(h_pf_prompt_hits), stream));
            if (N - start_pos > 0 && N - start_pos <= 64) {
                pf_exact_hits_active = true;
                CUDA_CHECK(cudaMemsetAsync(d_step_exp_hits, 0,
                    (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t), stream));
            }
        }
        // PR #8/#6: checkpoint at the last boundary this loop reaches anyway, so chunk boundaries stay
        // identical with cache on/off and on resume; DFlash window is anchored to it for independence from N.
        // Optional QWEN4_PREFIX_CKPT_END=1 saves at the exact prompt end (arbitrary alignment) so the next
        // agent turn reuses the full previous prompt instead of only the previous pf_chunk boundary.
        if (d_kv_tags != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(d_kv_tags, 0xFF, (size_t)NUM_QSA_LAYERS * kv_pool_slots * sizeof(int32_t), stream));
        }
        static const bool ckpt_end = []() {
            const char* e = std::getenv("QWEN4_PREFIX_CKPT_END");
            return !(e && e[0] == '0');
        }();
        const int base_ckpt_target = ((N - 1) / pf_chunk) * pf_chunk;
        int ckpt_target = prefix_cache.enabled
            ? ((ckpt_end && N > 64) ? N : base_ckpt_target)
            : 0;
        int df_win_start = std::max(0, (prefix_cache.enabled ? ckpt_target : N) - DF_SLIDING_WIN);
        prefill_hi4_active = false;
        if (kv_mode == 2 && kv_prefix_i8 && kv_offloaded && qsa_packed_i8_prefill &&
            N > kv_vram_cap && (N - kv_vram_cap) <= PF_HI4_CAP) {
            if (ensure_prefill_hi4()) prefill_hi4_active = true;
        }
        const double pft_setup = pft_on ? now_sec() : 0.0;
        std::future<std::string> next_ple;
        static const bool balanced_chunks = []() {
            const char* e = std::getenv("QWEN4_BALANCED_CHUNK");
            return !(e && e[0] == '0');
        }();
        const int rem_total = N - start_pos;
        const int n_chunks_plan = balanced_chunks ? std::max(1, (rem_total + pf_chunk - 1) / pf_chunk) : 1;
        const int chunk_step = balanced_chunks ? ((rem_total + n_chunks_plan - 1) / n_chunks_plan) : pf_chunk;
        for (int p = start_pos; p < N; p += chunk_step) {
            int B = balanced_chunks ? std::min(chunk_step, N - p) : std::min(pf_chunk, N - p);
            PoolGuard _pg_tail(cpu_pool, hybrid_offload && B <= 8);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            std::future<void> single_ple;
            if (next_ple.valid()) {
                const double wait_start = ple_debug ? now_sec() : 0;
                const std::string err = next_ple.get();
                if (ple_debug) {
                    ++ple_prefetch_batches;
                    ple_prefetch_wait_ms += (now_sec() - wait_start) * 1000;
                }
                if (!err.empty()) {
                    fprintf(stderr, "ERROR: PLE lookahead failed: %s\n", err.c_str());
                    std::exit(1);
                }
                CUDA_CHECK(cudaEventSynchronize(ple_stage_ev));
                memcpy(h_ple_stage, ple_prefetch_stage.data(), (size_t)B * PLE_NUM_HEADS * ple_row_bytes);
            } else if (ple_direct_mode && ple_prefetch && B >= 512 && p == start_pos) {
                // First prefill chunk: overlap direct staging with embed/L0 (next chunk prefetch is queued after forward, once this future has completed).
                single_ple = std::async(std::launch::async, [this, toks = ids.data() + p, B] {
                    ple_stage_batch(toks, B, nullptr);
                });
                if (ple_debug) ++ple_prefetch_batches;
            } else {
                const double before = ple_debug ? ple_pf.io_ms : 0;
                ple_stage_batch(ids.data() + p, B, nullptr);
                if (ple_debug) ple_sync_io_ms += ple_pf.io_ms - before;
            }
            pf_mark("host_gap");
            pf_prog_adapt_chunk = is_last && pf_prog_enabled && hybrid_offload && (N - start_pos > 64) && (B > 64);
            forward_target_body(B, false, sparse, nullptr, p, is_last, false, &single_ple);
            pf_prog_adapt_chunk = false;
            pf_mark("chunk_tail");
            ple_stage_done();
            // Queue the next chunk's PLE rows while the GPU still executes this chunk's forward.
            const int nb = balanced_chunks ? std::min(chunk_step, N - (p + B)) : std::min(pf_chunk, N - (p + B));
            if (ple_prefetch && nb > 64) {
                ple_prefetch_stage.resize((size_t)nb * PLE_NUM_HEADS * ple_row_bytes);
                std::array<int64_t, 2> prev{ids[p + B - 2], ids[p + B - 1]};
                next_ple = std::async(std::launch::async, [this, toks = ids.data() + p + B, nb, prev] {
                    ple_resolve_rows(toks, nb, prev.data(), nullptr, h_ple_mult.data(), h_ple_offs.data(),
                                     h_ple_vsz.data(), ple_row_scratch.data());
                    std::string err;
                    if (!ple_direct.read_rows(ple_row_scratch.data(), (size_t)nb * PLE_NUM_HEADS,
                                               ple_prefetch_stage.data(), err)) err = err.empty() ? std::string("read_rows failed") : err;
                    return err;
                });
            }
            // Mirror k_ple_prev_commit_iq (non-verify: commits the chunk's last two tokens)
            if (B >= 2) { h_ple_prev_cpu[0] = ids[p + B - 2]; h_ple_prev_cpu[1] = ids[p + B - 1]; }
            else        { h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = ids[p]; }
            if (hybrid_offload && B <= 8) CUDA_CHECK(cudaStreamSynchronize(stream));
            if (has_dflash && p + B > df_win_start) {
                // Commit the chunk tail from the windowed tap buffer (last min(B, DF_SLIDING_WIN) rows).
                int skip = std::max({0, df_win_start - p, B - DF_SLIDING_WIN});
                int tap_off = (B > DF_SLIDING_WIN) ? (B - DF_SLIDING_WIN) : 0;
                if (pft_on) { cudaEvent_t a=nullptr,b=nullptr; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a, stream); dflash2_commit_ctx(B - skip, nullptr, p + skip, nullptr, skip - tap_off); cudaEventRecord(b, stream); pfb_commits.push_back({a,b}); }
                else dflash2_commit_ctx(B - skip, nullptr, p + skip, nullptr, skip - tap_off);
            }
            cur_pos = p + B;
            if (prefix_cache.enabled && cur_pos == ckpt_target && cur_pos > start_pos) {
                if (pft_on) { cudaEvent_t a=nullptr,b=nullptr; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a, stream); prefix_cache.save_checkpoint(
                    cur_pos, ids.data(), d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                    d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream, ckpt_end); cudaEventRecord(b, stream); pfb_saves.push_back({a,b}); }
                else prefix_cache.save_checkpoint(
                    cur_pos, ids.data(), d_gdn_state, d_gdn_conv_state, d_ple_conv_state, d_ple_prev,
                    d_idx_tail, d_df_k_cache, d_df_v_cache, has_dflash, stream, ckpt_end);
            }
        }
        pf_last_prefilled = (uint64_t)(N - start_pos);
        const double pft_loop = pft_on ? now_sec() : 0.0;
        if (pft_on) cudaEventRecord(pfb_s0, stream);
        int64_t next_tok = 0;
        if (enable_sampling && sample_cfg.needs_topk() && rng != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            next_tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg, tracker), *rng);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (pft_on) {
            cudaEventRecord(pfb_p1, stream);
            cudaEventSynchronize(pfb_p1);
            float r_ms=0, c_ms=0, s_ms=0, p_ms=0;
            cudaEventElapsedTime(&r_ms, pfb_r0, pfb_r1);
            for (auto& pr : pfb_commits) { float x=0; cudaEventElapsedTime(&x, pr.first, pr.second); c_ms += x; cudaEventDestroy(pr.first); cudaEventDestroy(pr.second); }
            for (auto& pr : pfb_saves)    { float x=0; cudaEventElapsedTime(&x, pr.first, pr.second); s_ms += x; cudaEventDestroy(pr.first); cudaEventDestroy(pr.second); }
            cudaEventElapsedTime(&p_ms, pfb_s0, pfb_p1);
            fprintf(stderr, "[PF-BREAK] restore=%.2f commit=%.2f save=%.2f sample_tail=%.2f ms\n", r_ms, c_ms, s_ms, p_ms);
            cudaEventDestroy(pfb_r0); cudaEventDestroy(pfb_r1); cudaEventDestroy(pfb_s0); cudaEventDestroy(pfb_p1);
        }
        prefix_cache.kick_host_flush();
        if (hybrid_offload && pf_exact_hits_active) {
            pf_exact_hits_active = false;
            CUDA_CHECK(cudaMemcpy(h_pf_prompt_hits, d_step_exp_hits, sizeof(h_pf_prompt_hits),
                cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemsetAsync(d_step_exp_hits, 0,
                (size_t)NUM_LAYERS * NUM_EXPERTS * sizeof(int32_t), stream));
        }
        if (hybrid_offload && d_pf_prompt_hits_dev != nullptr) {
            for (int i = 0; i < NUM_LAYERS * NUM_EXPERTS; ++i)
                h_pf_prompt_hits[i] += h_pf_prompt_hits_map[i];
        }
        const bool prog_ran = pf_prog_dirty;
        if (prog_ran) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            CUDA_CHECK(cudaStreamSynchronize(stream_adapt));
            CUDA_CHECK(cudaMemcpyAsync(d_exp_in_vram, h_exp_in_vram,
                                       NUM_LAYERS * NUM_EXPERTS * sizeof(uint8_t),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_exp_ptr_slab, h_ptrs_mirror, sizeof(h_ptrs_mirror),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            pf_prog_dirty = false;
        }
        if (hybrid_offload && N >= 16 && !skip_prompt_adapt && !prog_ran) {
            // Promote this prompt's hottest cold experts into VRAM BEFORE Token 1 decode!
            static const int pf_adapt_swaps = []() {
                const char* e = std::getenv("QWEN4_PREFILL_ADAPT_SWAPS");
                return e ? std::max(0, std::atoi(e)) : 384;
            }();
            static const float pf_adapt_decay = []() {
                const char* e = std::getenv("QWEN4_PREFILL_ADAPT_DECAY");
                return e ? std::stof(e) : 0.60f;
            }();
            static const bool pf_adapt_async_env = []() {
                const char* e = std::getenv("QWEN4_PREFILL_ADAPT_ASYNC");
                return !(e && e[0] == '0');
            }();
            bool all_layers_hybrid_router = (d_exp_hist == nullptr);
            if (all_layers_hybrid_router) {
                for (int l = 0; l < NUM_LAYERS && all_layers_hybrid_router; ++l) {
                    const auto& lw = layers[l];
                    const bool gu_ok = gtype_supports_moe_stile(lw.gu_type) || gtype_supports_moe_s8tc(lw.gu_type);
                    const bool dn_ok = gtype_supports_moe_stile(lw.dn_type) || gtype_supports_moe_s8tc(lw.dn_type);
                    if (!gu_ok || !dn_ok) all_layers_hybrid_router = false;
                }
            }
            const bool pf_adapt_async = pf_adapt_async_env && all_layers_hybrid_router;
            if (pf_adapt_swaps > 0) maybe_adapt_vram_cache(pf_adapt_swaps, pf_adapt_decay, true, pf_adapt_async);
        }
        const double pft_adapt = pft_on ? now_sec() : 0.0;
        // Reclaim the large prefill scratch slab for decode; graphs use dec_scratch.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double pft_sync = pft_on ? now_sec() : 0.0;
        if (prof_prefill && pf_evs.size() > 1) {
            CUDA_CHECK(cudaEventSynchronize(pf_evs.back()));
            std::unordered_map<std::string, double> agg;
            double total = 0.0;
            for (size_t i = 1; i < pf_evs.size(); ++i) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, pf_evs[i - 1], pf_evs[i]) == cudaSuccess) {
                    agg[pf_labels[i]] += ms;
                    total += ms;
                }
            }
            fprintf(stderr, "[PROF-PREFILL] total=%.2f ms", total);
            for (const auto& kv : agg) fprintf(stderr, " %s=%.1f", kv.first.c_str(), kv.second);
            fprintf(stderr, " | prep_sync=%.1f prep_build=%.1f prep_stage=%.1f\n",
                    pf_prep_sync_ms, pf_prep_build_ms, pf_prep_stage_ms);
            pf_prep_sync_ms = pf_prep_build_ms = pf_prep_stage_ms = 0;
            for (auto e : pf_evs) cudaEventDestroy(e);
            pf_evs.clear(); pf_labels.clear();
        }
        release_prefill_scratch();
        if (pft_on) {
            const double pft_end = now_sec();
            fprintf(stderr, "[PF-TIME] scratch=%.2f setup=%.2f loop=%.2f adapt=%.2f sync=%.2f report+release=%.2f total=%.2f ms (start=%d N=%d)\n",
                    (pft_scratch - pft0) * 1000.0, (pft_setup - pft_scratch) * 1000.0,
                    (pft_loop - pft_setup) * 1000.0, (pft_adapt - pft_loop) * 1000.0,
                    (pft_sync - pft_adapt) * 1000.0, (pft_end - pft_sync) * 1000.0,
                    (pft_end - pft0) * 1000.0, start_pos, N);
        }
        prefill_hi4_active = false;
        if (ple_debug) ple_direct.stats = &ple_dec;
        return next_tok;
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.needs_topk());
        std::mt19937_64 rng(sample_cfg.seed);
        q4_sample::TokenTracker tracker;
        if (use_sampling) tracker.init(prompt_ids, sample_cfg);
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids, &rng, use_sampling ? &tracker : nullptr);
        pf_sec = now_sec() - t0;
        if (use_sampling) tracker.on_emit(tok);

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        static const bool pool_pause_ns = (std::getenv("QWEN4_POOL_PAUSE") != nullptr);
        PoolGuard _pg(cpu_pool, hybrid_offload && !pool_pause_ns);
        auto pool_on_ns  = [&]() { if (pool_pause_ns && hybrid_offload) cpu_pool.set_active(true); };
        auto pool_off_ns = [&]() { if (pool_pause_ns && hybrid_offload) cpu_pool.set_active(false); };
        int ns_steps = 0;
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
#if defined(SIGUSR1)
            if (q4_cancel_pending()) break;  // client disconnected mid-stream: free the GPU now
#endif
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            *h_pos_pin = cur_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, sizeof(int), cudaMemcpyHostToDevice, stream));
            ple_stage_batch(&tok, 1, nullptr);
            cudaGraphExec_t g = (cur_pos + 1 > 2051) ? graph_t1_sparse : graph_t1_dense;
            pool_on_ns();
            CUDA_CHECK(cudaGraphLaunch(g, stream));
            ple_stage_done();
            h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = tok;
            if (use_sampling) {
                CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                tok = q4_sample::sample_from_dist(q4_sample::build_sample_dist(h_topk_v_pin, h_topk_i_pin, sample_cfg, &tracker), rng);
                tracker.on_emit(tok);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            pool_off_ns();
            ns_steps++;
            if (hybrid_offload && (ns_steps % 8 == 0)) {
                maybe_adapt_vram_cache(48, 0.92f, false, false);
            }
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit exactly n_acc (1..128) verified tokens (linear OR Wave 24D DFS tree commit_path!)
    // part: 0 = both DF + target (legacy/profile), 1 = DF only, 2 = target only.
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, bool tree_commit = false,
                                  const int64_t* tok_ids_override = nullptr, int part = 0) {
        const int8_t* cpath = (tree_commit && d_commit_path != nullptr) ? d_commit_path : nullptr;
        const int64_t* tok_src = (tok_ids_override != nullptr) ? tok_ids_override : d_tok_ids;
        // Wave 7/24D: Overlap in-place tap gather + dflash2_commit_ctx on stream_aux behind all-30-layer GDN commit!
        const bool do_df = (part != 2) && has_dflash;
        const bool do_target = (part != 1);
        bool par_df = do_target && do_df && (n_acc <= 64 && (n_acc <= 8 || df_fc.is_s8tc));
        if (do_df) {
            if (part == 1) {
                if (cpath != nullptr && n_acc > 1) {
                    k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
                }
                dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream);
                return;
            }
            if (par_df) {
                CUDA_CHECK(cudaEventRecord(ev_fork, stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux, ev_fork, 0));
                if (cpath != nullptr && n_acc > 1) {
                    k_gather_df_tap_inplace_iq<<<5, 256, 0, stream_aux>>>(d_df_taps, cpath, n_acc);
                }
                dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream_aux);
                CUDA_CHECK(cudaEventRecord(ev_join, stream_aux));
            } else if (part == 1) {
                if (cpath != nullptr && n_acc > 1) {
                    k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
                }
                dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm, stream);
            }
            if (part != 0) return;
        }
        if (!do_target) return;
        // Wave 5/12.5/24D: Fused all-30-layer exact 8-token chunked GDN commit (linear or DFS commit_path!)
        k_gdn_recurrence_commit_all30_iq<<<dim3(32, 16, 30), 128, 0, stream>>>(
            d_gdn_qkvz_save_ptrs, d_gdn_ba_save_ptrs, d_gdn_neg_A_ptrs, d_gdn_dt_bias_ptrs,
            d_gdn_state_ptrs, n_acc, cpath);
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, 30), 256, 0, stream>>>(d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc, cpath);
        k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc, nullptr, cpath);
        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, tok_src, n_acc, cpath);
        if (cpath != nullptr && n_acc > 1) {
            if (kv_mode == 0) {
                k_qsa_kv_compact_commit_iq<0><<<dim3(NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs,
                    d_k_cache_hi_ptrs, d_v_cache_hi_ptrs, d_k_scales_hi_ptrs, d_v_scales_hi_ptrs,
                    pos_ptr, base_pos_imm, cpath, n_acc, kv_vram_cap, kv_prefix_i8 ? 1 : 0);
            } else if (kv_mode == 1) {
                k_qsa_kv_compact_commit_iq<1><<<dim3(NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs,
                    d_k_cache_hi_ptrs, d_v_cache_hi_ptrs, d_k_scales_hi_ptrs, d_v_scales_hi_ptrs,
                    pos_ptr, base_pos_imm, cpath, n_acc, kv_vram_cap, kv_prefix_i8 ? 1 : 0);
            } else {
                k_qsa_kv_compact_commit_iq<2><<<dim3(NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
                    d_k_cache_ptrs, d_v_cache_ptrs, d_k_scales_ptrs, d_v_scales_ptrs,
                    d_k_cache_hi_ptrs, d_v_cache_hi_ptrs, d_k_scales_hi_ptrs, d_v_scales_hi_ptrs,
                    pos_ptr, base_pos_imm, cpath, n_acc, kv_vram_cap, kv_prefix_i8 ? 1 : 0);
            }
        }
        // Single all-10-layer launch for QSA Group-4 commit (on tree) + tail commit!
        k_qsa_idx_commit_tree_iq<<<NUM_QSA_LAYERS, 128, 0, stream>>>(
            d_idx_tail_ptrs, d_idx_raw_save_ptrs, d_idx_k_grp_ptrs, d_idx_k_sc_ptrs, d_idx_kn_ptrs,
            pos_ptr, base_pos_imm, n_acc, cpath);
        if (par_df) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join, 0));
        } else if (do_df && part == 0) {
            if (cpath != nullptr && n_acc > 1) {
                k_gather_df_tap_inplace_iq<<<5, 256, 0, stream>>>(d_df_taps, cpath, n_acc);
            }
            dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm);
        }
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        const bool use_sampling = (enable_sampling && sample_cfg.needs_topk());
        std::mt19937_64 rng(sample_cfg.seed);
        q4_sample::TokenTracker tracker;
        if (use_sampling) tracker.init(prompt_ids, sample_cfg);
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids, &rng, use_sampling ? &tracker : nullptr);
        pf_sec = now_sec() - t0;
        if (use_sampling) tracker.on_emit(anchor);

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        // Persistent incremental index: on follow-up turns sharing a prefix, only index the newly appended tail.
        auto& ngram4_pos = persist_ngram4_pos;
        auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
            uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)c * 0x94D049BB133111EBULL;
            h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
            return h;
        };
        auto insert4 = [&](int idx) {
            if (idx < 3) return;
            auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
            ring.p[ring.n & 3] = idx;
            ring.n++;
        };
        if (use_prompt_lookup) {
            const int target_idx_len = (int)hist.size() - 1;  // prompt_ids.size()
            const bool prefix_match = !persist_ngram4_toks.empty()
                && persist_ngram4_toks.size() <= (size_t)target_idx_len
                && std::memcmp(persist_ngram4_toks.data(), hist.data(),
                               persist_ngram4_toks.size() * sizeof(int64_t)) == 0;
            int idx_start = 3;
            if (prefix_match) {
                idx_start = std::max(3, (int)persist_ngram4_toks.size());
            } else {
                ngram4_pos.clear();
                ngram4_pos.reserve(std::min<size_t>((size_t)target_idx_len + 4096, 262144));
            }
            for (int i = idx_start; i < target_idx_len; ++i) insert4(i);
            persist_ngram4_toks.assign(hist.begin(), hist.begin() + target_idx_len);
        }

        double td0 = now_sec();
        double prof_total_ms = 0, prof_draft_ms = 0, prof_ple_ms = 0, prof_verify_ms = 0, prof_adapt_ms = 0;
        double prof_ad_total_ms = 0, prof_ad_draft_ms = 0, prof_ad_verify_ms = 0;
        int prof_steps = 0, prof_lookup_steps = 0, prof_adapt_steps = 0;
        uint64_t prof_ple_calls = 0;
        double prof_h_ga = 0, prof_h_gb = 0, prof_h_memcpy = 0, prof_h_sync = 0, prof_h_poll = 0, prof_h_glaunch_ga = 0, prof_h_glaunch_gb = 0;
        const bool prof_host = profile_decode && (std::getenv("QWEN4_PROF_HOST") != nullptr);
        const uint64_t ple_calls_start = ple_stage_calls;
        static const bool pool_pause = (std::getenv("QWEN4_POOL_PAUSE") != nullptr);
        PoolGuard _pg(cpu_pool, hybrid_offload && !pool_pause);
        auto pool_on  = [&]() { if (pool_pause && hybrid_offload) cpu_pool.set_active(true); };
        auto pool_off = [&]() { if (pool_pause && hybrid_offload) cpu_pool.set_active(false); };
        static const bool host_poll_env = []() {
            const char* e = std::getenv("QWEN4_HOST_POLL");
            return !(e && e[0] == '0');
        }();
        const bool host_poll_on = host_poll_enabled && host_poll_env;
        auto poll_read = [](volatile uint32_t* fp) -> uint32_t { return *(const volatile uint32_t*)fp; };
        auto poll_wait = [](volatile uint32_t* fp, uint32_t old) {
            while (*(const volatile uint32_t*)fp == old) { q4_cpu_pause(); }
            std::atomic_thread_fence(std::memory_order_acquire);
        };
        int steps = 0, total_acc = 0;
        bool adapt_deferred = false;
        int adapt_def_swaps = 0;
        float adapt_def_decay = 0.90f;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int64_t draft_blk[128], verify_ids[128], emitted[128];
        const bool tree_active = (has_dflash && use_tree && df_conf_thresh <= 0.0f);
        const float eff_sp = (tree_stop_p >= 0.0f) ? tree_stop_p : (hybrid_offload ? 0.22f : 0.0f);
        const bool tree_adapt = (tree_active && eff_sp > 0.0f);
        bool commit_df_pending = false, commit_tgt_pending = false;
        auto wait_commit_df = [&]() {
            if (commit_df_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_df_done, 0));
                commit_df_pending = false;
            }
        };
        auto wait_commit_tgt = [&]() {
            if (commit_tgt_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_tgt_done, 0));
                commit_tgt_pending = false;
                commit_df_pending = false;
            }
        };
        if (tree_active && d_tree_temp != nullptr) {
            float eff_tt = (sample_cfg.temp > 0.0f) ? tree_temp_sample : tree_temp;
            CUDA_CHECK(cudaMemcpyAsync(d_tree_temp, &eff_tt, sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
#if defined(SIGUSR1)
            if (q4_cancel_pending()) break;  // client disconnected mid-stream: free the GPU now
#endif
            const double _t_step0 = profile_decode ? now_sec() : 0.0;
            const double _ple_mark = ple_stage_total_ms;
            double _draft_ms = 0, _verify_ms = 0, _adapt_ms = 0;
            auto run_deferred_adapt = [&](bool allow_gate = true) {
                if (!adapt_deferred) return;
                adapt_deferred = false;
                const double _ta = profile_decode ? now_sec() : 0.0;
                maybe_adapt_vram_cache(adapt_def_swaps, adapt_def_decay, false, allow_gate);
                if (profile_decode) _adapt_ms += (now_sec() - _ta) * 1000.0;
            };
            int T = 8;
            bool got_lookup = false;
            bool poll_verify_pending = false;
            uint32_t poll_verify_old = 0;
            SuffixHintIQ suf_hint{};
            suf_hint.match_len = 0;
            if (use_prompt_lookup && hist.size() >= 4) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
                if (it4 != ngram4_pos.end()) {
                    const auto& ring = it4->second;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 4) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                if (avail >= 4) {
                    bool do_linear_bypass = !tree_active
                                         || (suffix_ngram >= 4 && best_ctx >= suffix_ngram)
                                         || (pl_win >= 16 && best_ctx >= 6);
                    if (do_linear_bypass) {
                        int rem_new = max_new - (int)out.size();
                        // High-confidence verbatim block match (>=8 consecutive tokens matching source file) -> fast ramp!
                        if (best_ctx >= 8 && avail >= 32) pl_win = std::max(pl_win, std::min(32, max_verify_T));
                        int cap_win = std::min(pl_win, max_verify_T);
                        if      (cap_win >= 128 && avail >= 64 && rem_new >= 64 && cur_pos + 128 < max_seq) T = 128;
                        else if (cap_win >= 64  && avail >= 32 && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                        else if (cap_win >= 32  && avail >= 16 && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                        else if (cap_win >= 16  && avail >= 8  && rem_new >= 8  && cur_pos + 16  < max_seq) T = 16;
                        else T = 8;
                        draft_blk[0] = anchor;
                        for (int k = 1; k < T; ++k) {
                            draft_blk[k] = (k <= avail) ? hist[mpos + k] : hist[mpos + avail];
                        }
                        got_lookup = true;
                    } else if (best_ctx >= 6) {
                        // Wave 24D: Graft 6..11-gram suffix match directly into Lattice-DDTree (cures 2K window blindness!)
                        suf_hint.match_len = best_ctx;
                        for (int k = 0; k < 7; ++k) {
                            suf_hint.tok[k] = (k + 1 <= avail) ? hist[mpos + 1 + k] : hist[mpos + avail];
                        }
                    }
                }
            }

            *h_pos_pin = cur_pos;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (cur_pos + T > 2051);
            const double _tb = profile_decode ? now_sec() : 0.0;
            if (got_lookup) {
                run_deferred_adapt(T <= 8);  // gated handoff only for B<=8 graphs with hybrid router
                if (adapt_dma_pending) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                    adapt_dma_pending = false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                ple_stage_batch(draft_blk, T, nullptr);
                cudaGraphExec_t g = nullptr;
                if      (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                pool_on();
                wait_commit_tgt();
                CUDA_CHECK(cudaGraphLaunch(g, stream));
                ple_stage_done();
            } else if (has_dflash) {
                *h_anchor_pin = anchor;
                *h_df_ctx_len_pin = df_ctx_len;
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, h_anchor_pin, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, h_df_ctx_len_pin, sizeof(int), cudaMemcpyHostToDevice, stream));
                if (df_conf_thresh > 0.0f) {
                    wait_commit_df();
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    run_deferred_adapt();
                    if (ple_direct_mode) ple_prestage_token0(anchor);
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (profile_decode) _draft_ms = (now_sec() - _tb) * 1000.0;
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gd = nullptr;
                    if      (T == 2) gd = sp_df ? graph_t2_sparse : graph_t2_dense;
                    else if (T == 3) gd = sp_df ? graph_t3_sparse : graph_t3_dense;
                    else if (T == 4) gd = sp_df ? graph_t4_sparse : graph_t4_dense;
                    else if (T == 5) gd = sp_df ? graph_t5_sparse : graph_t5_dense;
                    else if (T == 6) gd = sp_df ? graph_t6_sparse : graph_t6_dense;
                    else           { T = 8; gd = sp_df ? graph_t8_sparse : graph_t8_dense; }
                    ple_stage_batch(draft_blk, T, nullptr, 1);
                        pool_on();
                        wait_commit_tgt();
                        CUDA_CHECK(cudaGraphLaunch(gd, stream));
                    ple_stage_done();
                } else if (tree_adapt && !ple_direct_mode) {
                    if (d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    const bool use_poll = host_poll_on && d_poll != nullptr;
                    uint32_t df_old = use_poll ? poll_read(&h_poll->draft_flag) : 0u;
                    wait_commit_df();
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    run_deferred_adapt();
                    if (ple_direct_mode) ple_prestage_token0(anchor);
                    if (use_poll) {
                        poll_wait(&h_poll->draft_flag, df_old);
                        if (profile_decode) _draft_ms = (now_sec() - _tb) * 1000.0;
                        memcpy(h_df_block_pin, h_poll->draft_block, 8 * sizeof(int64_t));
                        memcpy(h_tree_pin, &h_poll->tree, sizeof(TreeSpecIQ));
                        h_df_verify_len_pin[0] = h_poll->verify_len;
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (profile_decode) _draft_ms = (now_sec() - _tb) * 1000.0;
                    }
                    T = h_df_verify_len_pin[0];
                    bool sp_df = (cur_pos + T > 2051);
                    cudaGraphExec_t gt = nullptr;
                    if      (T == 4) gt = sp_df ? graph_t4_tree_sparse : graph_t4_tree_dense;
                    else if (T == 6) gt = sp_df ? graph_t6_tree_sparse : graph_t6_tree_dense;
                    else           { T = 8; gt = sp_df ? graph_t8_tree_sparse : graph_t8_tree_dense; }
                    ple_stage_batch(h_df_block_pin, T, h_tree_pin, 1);
                    pool_on();
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    if (use_poll) { poll_verify_pending = true; poll_verify_old = poll_read(&h_poll->verify_flag); }
                    wait_commit_tgt();
                    CUDA_CHECK(cudaGraphLaunch(gt, stream));
                    ple_stage_done();
                } else if (ple_direct_mode) {
                    // Direct I/O cannot stage rows for tokens produced mid-graph: split the
                    // draft+verify mega graph; the draft/verify graphs publish their tiny
                    // outputs to mapped pinned memory and bump a flag, so the host spins on
                    // the flag instead of paying a WDDM stream-sync round-trip every step.
                    T = 8;
                    if (tree_active && d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                    const bool use_poll = host_poll_on && d_poll != nullptr;
                    uint32_t df_old = use_poll ? poll_read(&h_poll->draft_flag) : 0u;
                    wait_commit_df();
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    run_deferred_adapt();
                    if (ple_direct_mode) ple_prestage_token0(anchor);
                    if (use_poll) {
                        poll_wait(&h_poll->draft_flag, df_old);
                        if (profile_decode) _draft_ms = (now_sec() - _tb) * 1000.0;
                        memcpy(h_df_block_pin, h_poll->draft_block, 8 * sizeof(int64_t));
                        memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
                        if (tree_active) {
                            memcpy(h_tree_pin, &h_poll->tree, sizeof(TreeSpecIQ));
                            h_df_verify_len_pin[0] = h_poll->verify_len;
                        }
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_df_block_pin, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                        if (tree_active) {
                            CUDA_CHECK(cudaMemcpyAsync(h_tree_pin, d_tree_spec, sizeof(TreeSpecIQ), cudaMemcpyDeviceToHost, stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_df_verify_len_pin, d_df_verify_len, sizeof(int), cudaMemcpyDeviceToHost, stream));
                        }
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (profile_decode) _draft_ms = (now_sec() - _tb) * 1000.0;
                        memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
                    }
                    if (tree_active) {
                        int Tv = h_df_verify_len_pin[0];
                        if (Tv == 4 || Tv == 6) T = Tv; else T = 8;
                    }
                    bool sp8 = (cur_pos + 8 > 2051);
                    if (tree_active && T < 8) {
                        bool spT = (cur_pos + T > 2051);
                        cudaGraphExec_t gt = (T == 4) ? (spT ? graph_t4_tree_sparse : graph_t4_tree_dense)
                                                      : (spT ? graph_t6_tree_sparse : graph_t6_tree_dense);
                        ple_stage_batch(draft_blk, T, h_tree_pin, 1);
                        pool_on();
                        if (adapt_dma_pending) { CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0)); adapt_dma_pending = false; }
                        if (use_poll) { poll_verify_pending = true; poll_verify_old = poll_read(&h_poll->verify_flag); }
                        wait_commit_tgt();
                        CUDA_CHECK(cudaGraphLaunch(gt, stream));
                    } else if (tree_active && h_tree_pin->is_linear == 0) {
                        cudaGraphExec_t ga = sp8 ? graph_t8_tree_a_sparse : graph_t8_tree_a_dense;
                        cudaGraphExec_t gb = sp8 ? graph_t8_tree_b_sparse : graph_t8_tree_b_dense;
                        static const bool no_split_verify = []() {
                            const char* e = std::getenv("QWEN4_NO_SPLIT_VERIFY");
                            return e && e[0] != '0';
                        }();
                        if (ga != nullptr && gb != nullptr && !no_split_verify) {
                            // Split verify graph: launch layer-0 graph first, then stage the
                            // remaining verify PLE rows on the host while layer 0 executes,
                            // then launch layers 1..N-1 + LM head.
                            pool_on();
                            if (adapt_dma_pending) { CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0)); adapt_dma_pending = false; }
                            double _h0 = prof_host ? now_sec() : 0.0;
                            wait_commit_tgt();
                            CUDA_CHECK(cudaGraphLaunch(ga, stream));
                            if (prof_host) { double _h1 = now_sec(); prof_h_glaunch_ga += (_h1 - _h0) * 1000.0; _h0 = _h1; }
                            ple_stage_batch(draft_blk, 8, h_tree_pin, 1);
                            if (prof_host) { double _h1 = now_sec(); prof_h_ga += (_h1 - _h0) * 1000.0; _h0 = _h1; }
                            if (use_poll) { poll_verify_pending = true; poll_verify_old = poll_read(&h_poll->verify_flag); }
                            CUDA_CHECK(cudaGraphLaunch(gb, stream));
                            if (prof_host) { double _h1 = now_sec(); prof_h_glaunch_gb += (_h1 - _h0) * 1000.0; }
                        } else {
                            ple_stage_batch(draft_blk, 8, h_tree_pin, 1);
                            pool_on();
                            if (adapt_dma_pending) { CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0)); adapt_dma_pending = false; }
                            if (use_poll) { poll_verify_pending = true; poll_verify_old = poll_read(&h_poll->verify_flag); }
                            wait_commit_tgt();
                            CUDA_CHECK(cudaGraphLaunch(sp8 ? graph_t8_tree_sparse : graph_t8_tree_dense, stream));
                        }
                    } else {
                        ple_stage_batch(draft_blk, 8, nullptr, 1);
                        pool_on();
                        if (adapt_dma_pending) { CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0)); adapt_dma_pending = false; }
                        if (use_poll) { poll_verify_pending = true; poll_verify_old = poll_read(&h_poll->verify_flag); }
                        wait_commit_tgt();
                        CUDA_CHECK(cudaGraphLaunch(sp8 ? graph_t8_sparse : graph_t8_dense, stream));
                    }
                    ple_stage_done();
                } else {
                    if (adapt_dma_pending) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_adapt_dma, 0));
                        adapt_dma_pending = false;
                    }
                    T = 8;
                    if (tree_active && d_suf_hint != nullptr) {
                        CUDA_CHECK(cudaMemcpyAsync(d_suf_hint, &suf_hint, sizeof(SuffixHintIQ), cudaMemcpyHostToDevice, stream));
                    }
                        pool_on();
                        wait_commit_tgt();
                        CUDA_CHECK(cudaGraphLaunch(sparse ? graph_df_verify_sparse : graph_df_verify_dense, stream));
                        run_deferred_adapt();
                    if (!tree_active) {
                        CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    }
                }
            } else {
                break;
            }
            const double _tv = profile_decode ? now_sec() : 0.0;
            if (poll_verify_pending) {
                poll_wait(&h_poll->verify_flag, poll_verify_old);
                if (prof_host) prof_h_poll += (now_sec() - _tv) * 1000.0;
                if (use_sampling) {
                    memcpy(h_topk_v_pin, h_poll->topk_v, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(float));
                    memcpy(h_topk_i_pin, h_poll->topk_i, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(int));
                } else {
                    memcpy(verify_ids, h_poll->verify_ids, (size_t)T * sizeof(int64_t));
                }
            } else {
                static const int wait_mode = []() { const char* e = std::getenv("QWEN4_WAIT_MODE"); return e ? std::atoi(e) : 2; }();
                double _hm0 = prof_host ? now_sec() : 0.0;
                if (use_sampling) {
                    CUDA_CHECK(cudaMemcpyAsync(h_topk_v_pin, d_topk_v, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_topk_i_pin, d_topk_i, (size_t)T * q4_sample::SAMPLE_TOPK * sizeof(int),   cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    cudaError_t qe = q4_wait_verify_ids(wait_mode, stream, d_out_ids, T, verify_ids, h_verify_ids_pin);
                    CUDA_CHECK(qe);
                }
                if (prof_host) {
                    double _hm1 = now_sec();
                    prof_h_memcpy += (_hm1 - _hm0) * 1000.0;
                }
            }
            pool_off();
            if (profile_decode) _verify_ms = (now_sec() - _tv) * 1000.0;
            static const std::vector<int> stamp_steps = []() {
                std::vector<int> v{6, 16};
                if (const char* e = std::getenv("QWEN4_STAMP_STEPS")) {
                    v.clear();
                    const char* p = e;
                    while (*p) {
                        char* end = nullptr;
                        long x = std::strtol(p, &end, 10);
                        if (end == p) break;
                        v.push_back((int)x);
                        p = end;
                        while (*p == ',' || *p == ' ') ++p;
                    }
                }
                return v;
            }();
            bool want_stamp = false;
            for (int sv : stamp_steps) if (steps == sv) { want_stamp = true; break; }
            if (sec_stamp_mode && profile_decode && want_stamp) {
                constexpr int MPL = 9;
                unsigned long long hs[NUM_LAYERS * MPL + 1];
                CUDA_CHECK(cudaMemcpy(hs, d_sec_stamps, sizeof(hs), cudaMemcpyDeviceToHost));
                double seg[9] = {0,0,0,0,0,0,0,0,0};
                double lhot[NUM_LAYERS], ltot[NUM_LAYERS], lattn[NUM_LAYERS];
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    const int b = MPL * l;
                    double lv[9];
                    for (int k = 0; k < 9; ++k) lv[k] = (double)(hs[b+k+1] - hs[b+k]) * 1e-6;
                    for (int k = 0; k < 8; ++k) seg[k] += lv[k];
                    lhot[l] = lv[3]; ltot[l] = lv[0]+lv[1]+lv[2]+lv[3]+lv[4]+lv[5]+lv[6]+lv[7];
                    lattn[l] = lv[0];
                }
                const int last = NUM_LAYERS * MPL;
                seg[8] = (double)(hs[last] - hs[last - 1]) * 1e-6;
                fprintf(stderr, "[GRAPH-STAMP] step=%d total=%.2f ms | attn=%.2f hcffn=%.2f sh+router=%.2f | hot=%.2f joinDMA=%.2f staged=%.2f cpuwait=%.2f | layerHC=%.2f lm=%.2f\n",
                        steps, (double)(hs[last] - hs[0]) * 1e-6, seg[0], seg[1], seg[2], seg[3], seg[4], seg[5], seg[6], seg[7], seg[8]);
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    if (l < 8 || l == 1) fprintf(stderr, "  [LAYER %d] total=%.2f hot=%.2f join=%.2f stg=%.2f cpu=%.2f attn=%.2f\n", l, ltot[l],
                        lhot[l], (double)(hs[MPL*l+5]-hs[MPL*l+4])*1e-6, (double)(hs[MPL*l+6]-hs[MPL*l+5])*1e-6,
                        (double)(hs[MPL*l+7]-hs[MPL*l+6])*1e-6, lattn[l]);
                }
            }

            if (!got_lookup && tree_active) {
                memcpy(draft_blk, h_df_block_pin, 8 * sizeof(int64_t));
            }
            const bool is_tree_step = (!got_lookup && tree_active && h_tree_pin->is_linear == 0);
            int8_t h_cpath[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            int n_acc = 0;

            if (is_tree_step) {
                // Exact lossless tree verification (100.000% 0-diff vs nospec for temp=0 AND temp>0 same seed!)
                int cur = 0;
                while (n_acc < T) {
                    h_cpath[n_acc] = (int8_t)cur;
                    int64_t pred = 0;
                    if (use_sampling) {
                        auto dist = q4_sample::build_sample_dist(
                            h_topk_v_pin + cur * q4_sample::SAMPLE_TOPK,
                            h_topk_i_pin + cur * q4_sample::SAMPLE_TOPK,
                            sample_cfg,
                            &tracker
                        );
                        pred = q4_sample::sample_from_dist(dist, rng);
                        tracker.on_emit(pred);
                    } else {
                        pred = verify_ids[cur];
                    }
                    emitted[n_acc++] = pred;
                    int next_c = -1;
                    for (int c = cur + 1; c < T; ++c) {
                        if ((int)h_tree_pin->parent[c] == cur && draft_blk[c] == pred) {
                            next_c = c;
                            break;
                        }
                    }
                    if (next_c < 0) break;
                    cur = next_c;
                }
            } else {
                // Linear verification (exact 1-RNG-call-per-token sampling for 100.000% 0-diff parity!)
                n_acc = 1;
                if (use_sampling) {
                    for (int k = 0; k < T; ++k) {
                        auto dist = q4_sample::build_sample_dist(
                            h_topk_v_pin + k * q4_sample::SAMPLE_TOPK,
                            h_topk_i_pin + k * q4_sample::SAMPLE_TOPK,
                            sample_cfg,
                            &tracker
                        );
                        int64_t pred = q4_sample::sample_from_dist(dist, rng);
                        tracker.on_emit(pred);
                        emitted[k] = pred;
                        if (k + 1 < T && pred == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                } else {
                    for (int k = 0; k < T; ++k) {
                        emitted[k] = verify_ids[k];
                        if (k + 1 < T && verify_ids[k] == draft_blk[k + 1]) n_acc++;
                        else break;
                    }
                }
            }
            if (got_lookup) {
                if (n_acc == T)          pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T)  pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 8;
            }
            if (has_dflash && (is_tree_step || n_acc <= 8)) {
                int tok_n = got_lookup ? T : 8;
                if (tok_n < 1) tok_n = 1;
                if (tok_n > 128) tok_n = 128;
                *h_commit_pos_pin = cur_pos;
                memcpy(h_commit_tok_pin, draft_blk, (size_t)tok_n * sizeof(int64_t));
                CUDA_CHECK(cudaMemcpyAsync(d_commit_pos, h_commit_pos_pin, sizeof(int), cudaMemcpyHostToDevice, stream_commit));
                CUDA_CHECK(cudaMemcpyAsync(d_commit_tok_ids, h_commit_tok_pin, (size_t)tok_n * sizeof(int64_t), cudaMemcpyHostToDevice, stream_commit));
                if (is_tree_step) {
                    memcpy(h_commit_path_pin, h_cpath, 8 * sizeof(int8_t));
                    CUDA_CHECK(cudaMemcpyAsync(d_commit_path, h_commit_path_pin, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream_commit));
                    CUDA_CHECK(cudaGraphLaunch(graph_commit_tree_df[n_acc - 1], stream_commit));
                    CUDA_CHECK(cudaEventRecord(ev_df_done, stream_commit));
                    CUDA_CHECK(cudaGraphLaunch(graph_commit_tree_tgt[n_acc - 1], stream_commit));
                    CUDA_CHECK(cudaEventRecord(ev_tgt_done, stream_commit));
                } else {
                    CUDA_CHECK(cudaGraphLaunch(graph_commit_df[n_acc - 1], stream_commit));
                    CUDA_CHECK(cudaEventRecord(ev_df_done, stream_commit));
                    CUDA_CHECK(cudaGraphLaunch(graph_commit_tgt[n_acc - 1], stream_commit));
                    CUDA_CHECK(cudaEventRecord(ev_tgt_done, stream_commit));
                }
                commit_df_pending = true;
                commit_tgt_pending = true;
            } else if (is_tree_step) {
                CUDA_CHECK(cudaMemcpyAsync(d_commit_path, h_cpath, 8 * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(graph_commit_tree[n_acc - 1], stream));
            } else if (n_acc <= 8) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else {
                commit_verify_state_body(n_acc, d_pos, 0, false);
            }
            if (ple_direct_mode) {
                // Host mirror of k_ple_prev_commit_iq (indexes verify-input tokens, linear or tree path)
                if (n_acc >= 2) {
                    int i0 = is_tree_step ? h_cpath[n_acc - 2] : (n_acc - 2);
                    int i1 = is_tree_step ? h_cpath[n_acc - 1] : (n_acc - 1);
                    h_ple_prev_cpu[0] = draft_blk[i0];
                    h_ple_prev_cpu[1] = draft_blk[i1];
                } else {
                    h_ple_prev_cpu[0] = h_ple_prev_cpu[1];
                    h_ple_prev_cpu[1] = draft_blk[is_tree_step ? h_cpath[0] : 0];
                }
            }
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            static const int adapt_early_swaps = []() { const char* e = std::getenv("QWEN4_ADAPT_EARLY_SWAPS"); return e ? std::atoi(e) : 128; }();
            static const int adapt_late_swaps  = []() { const char* e = std::getenv("QWEN4_ADAPT_SWAPS"); return e ? std::atoi(e) : 64; }();
            static const int adapt_early_until = []() { const char* e = std::getenv("QWEN4_ADAPT_EARLY_UNTIL"); return e ? std::atoi(e) : 12; }();
            static const int adapt_early_period = []() { const char* e = std::getenv("QWEN4_ADAPT_EARLY_PERIOD"); return e ? std::atoi(e) : 1; }();
            static const int adapt_late_period  = []() { const char* e = std::getenv("QWEN4_ADAPT_LATE_PERIOD"); return e ? std::atoi(e) : 1; }();
            const bool adapt_now = (steps <= adapt_early_until)
                ? (adapt_early_period > 0 && (steps % adapt_early_period) == 0)
                : (adapt_late_period > 0 && (steps % adapt_late_period) == 0);
            if (hybrid_offload && adapt_now) {
                // Defer host cache swap selection to the next draft launch window so it
                // overlaps the DFlash2 draft GPU work instead of extending the step tail.
                adapt_deferred = true;
                adapt_def_swaps = (steps <= adapt_early_until) ? adapt_early_swaps : adapt_late_swaps;
                adapt_def_decay = (steps <= adapt_early_until) ? 0.90f : 0.92f;
            }

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = emitted[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup) {
                    const int new_idx = (int)hist.size() - 2;
                    if (new_idx >= 3) insert4(new_idx);
                    if (persist_ngram4_toks.size() == (size_t)new_idx) {
                        persist_ngram4_toks.push_back(hist[new_idx]);
                    }
                }
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
            anchor = emitted[n_acc - 1];
            if (profile_decode) {
                prof_steps++;
                if (got_lookup) prof_lookup_steps++;
                prof_total_ms += (now_sec() - _t_step0) * 1000.0;
                prof_draft_ms += _draft_ms;
                prof_ple_ms += ple_stage_total_ms - _ple_mark;
                prof_verify_ms += _verify_ms;
                prof_adapt_ms += _adapt_ms;
                if (_adapt_ms > 0) {
                    prof_adapt_steps++;
                    prof_ad_total_ms += (now_sec() - _t_step0) * 1000.0;
                    prof_ad_draft_ms += _draft_ms;
                    prof_ad_verify_ms += _verify_ms;
                }
            }
        }
        if (adapt_deferred) {
            // No next draft launch to overlap: skip the trailing cache-swap promotion
            // (pure latency tail on the final step; next prompt adapt rebuilds hot set).
            adapt_deferred = false;
        }
        if (adapt_dma_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_copy));
            adapt_dma_pending = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (commit_df_pending || commit_tgt_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_commit));
            commit_df_pending = commit_tgt_pending = false;
        }
        dec_sec = now_sec() - td0;
        if (profile_decode && prof_steps > 0) {
            const double n = (double)prof_steps;
            const double other = prof_total_ms - prof_draft_ms - prof_ple_ms - prof_verify_ms - prof_adapt_ms;
            fflush(stdout);
            fprintf(stderr, "[PROF-DEC] steps=%d lookup=%d | per-step ms: total=%.2f draft_sync=%.2f ple_stage=%.2f verify_sync=%.2f adapt=%.2f other=%.2f | ple_calls=%llu\n",
                    prof_steps, prof_lookup_steps, prof_total_ms / n, prof_draft_ms / n, prof_ple_ms / n,
                    prof_verify_ms / n, prof_adapt_ms / n, other / n,
                    (unsigned long long)(ple_stage_calls - ple_calls_start));
            if (prof_adapt_steps > 0) {
                const double m = (double)prof_adapt_steps;
                fprintf(stderr, "[PROF-ADAPT] steps=%d total=%.2f draft=%.2f verify=%.2f | nonadapt total=%.2f\n",
                        prof_adapt_steps, prof_ad_total_ms / m, prof_ad_draft_ms / m, prof_ad_verify_ms / m,
                        (prof_steps > prof_adapt_steps) ? (prof_total_ms - prof_ad_total_ms) / (prof_steps - prof_adapt_steps) : 0.0);
            }
            if (prof_host) {
                fprintf(stderr, "[PROF-HOST] per-step ms: launch_ga=%.2f batch_stage=%.2f launch_gb=%.2f memcpy=%.2f sync=%.2f poll=%.2f\n",
                        prof_h_glaunch_ga / n, prof_h_ga / n, prof_h_glaunch_gb / n,
                        prof_h_memcpy / n, prof_h_sync / n, prof_h_poll / n);
            }
        }
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    matmul_iq(w_out_hc_down, norm_src, nullptr, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);

    if (enable_sampling) {
        using namespace q4_sample;
        for (int b0 = 0; b0 < lm_B; b0 += 16) {
            int cb = std::min(16, lm_B - b0);
            matmul_iq(w_lm_head, d_mixed + (size_t)b0 * HIDDEN_SIZE, d_q8_2048 + (size_t)b0 * 64,
                      d_sample_logits, cb, true, false, true);
            size_t part_off = (size_t)b0 * SAMPLE_TOPK_PARTS * SAMPLE_TOPK;
            k_logits_topk64_stage1<<<dim3(SAMPLE_TOPK_PARTS, cb), 256, 0, stream>>>(
                d_sample_logits, d_topk_part_v + part_off, d_topk_part_i + part_off
            );
        }
        k_logits_topk64_stage2<<<lm_B, 256, 0, stream>>>(
            d_topk_part_v, d_topk_part_i, d_topk_v, d_topk_i, d_out_ids
        );
        return;
    }

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    constexpr int lm_parts = 492;
    if (w_lm_head.is_s8tc) {
        auto launch_lm_p = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            int gy = (lm_B + BT * 8 - 1) / (BT * 8);
            #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
            #undef CALL_LMP
        };
        if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
        else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
        else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
        else                 launch_lm_p(std::integral_constant<int, 8>{});
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

__global__ void __launch_bounds__(256) k_f32_to_f16_vec_iq(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

void Qwen4IQEngine::dump_logits(const std::vector<std::vector<int64_t>>& prompts, const std::string& out_path) {
    constexpr int CHUNK = 8;
    // Hybrid offload: the exact-path MoE kernel publishes a doorbell and spins in
    // k_hybrid_wait_cpu_iq until the host MoE pool answers. generate_*/prefill
    // activate it with PoolGuard; this direct forward_target_body loop must too,
    // otherwise a dump on a <=12 GB hybrid profile hangs forever after init.
    PoolGuard _pg(cpu_pool, hybrid_offload);
    uint32_t total_toks = 0;
    for (const auto& pr : prompts) total_toks += (uint32_t)pr.size();
    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { fprintf(stderr, "Cannot open %s for writing\n", out_path.c_str()); std::exit(1); }
    uint32_t hdr[4] = {0x474C3451u, total_toks, (uint32_t)VOCAB_SIZE, 16u}; // "Q4LG", N, V, FP16
    fwrite(hdr, sizeof(uint32_t), 4, fout);

    float* d_logits_f32 = nullptr;
    __half* d_logits_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits_f32, (size_t)CHUNK * VOCAB_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_f16, (size_t)CHUNK * VOCAB_SIZE * sizeof(__half)));
    std::vector<uint16_t> h_f16((size_t)CHUNK * VOCAB_SIZE);

    double t0 = now_sec();
    size_t pi = 0;
    for (const auto& pr : prompts) {
        fprintf(stderr, "[KLD] prompt %zu/%zu (%zu tokens)\n", ++pi, prompts.size(), pr.size());
        fflush(stderr);
        reset_state();
        int N = (int)pr.size();
        for (int p = 0; p < N; p += CHUNK) {
            int C = std::min(CHUNK, N - p);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, pr.data() + p, (size_t)C * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (p + C > 2051);
            ple_stage_batch(pr.data() + p, C, nullptr);
            forward_target_body(C, false, sparse, d_pos, p, false);
            ple_stage_done();
            if (C >= 2) { h_ple_prev_cpu[0] = pr[p + C - 2]; h_ple_prev_cpu[1] = pr[p + C - 1]; }
            else        { h_ple_prev_cpu[0] = h_ple_prev_cpu[1]; h_ple_prev_cpu[1] = pr[p]; }
            matmul_iq(w_out_hc_down, d_normed, nullptr, d_hc_down_inj_f32, C, true, false, true);
            k_out_hc_silu_256<<<C, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
            matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, C, false, false, true);
            k_hc_mix_finalize_q8<<<C, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, d_q8_2048);
            matmul_iq(w_lm_head, d_mixed, d_q8_2048, d_logits_f32, C, true, false, true);
            size_t tot = (size_t)C * VOCAB_SIZE;
            k_f32_to_f16_vec_iq<<<(tot + 255) / 256, 256, 0, stream>>>(d_logits_f32, d_logits_f16, tot);
            CUDA_CHECK(cudaMemcpyAsync(h_f16.data(), d_logits_f16, tot * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fwrite(h_f16.data(), sizeof(uint16_t), tot, fout);
        }
    }
    fclose(fout);
    CUDA_CHECK(cudaFree(d_logits_f32));
    CUDA_CHECK(cudaFree(d_logits_f16));
    printf("[KLD] Dumped %u x %d FP16 logits to %s in %.2fs\n", total_toks, VOCAB_SIZE, out_path.c_str(), now_sec() - t0);
    fflush(stdout);
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    return q4iq::parse_i64_csv_fast(s);
}

static unsigned long long host_available_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return (unsigned long long)st.ullAvailPhys;
    return 0;
#else
    FILE* f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        unsigned long long kb = 0;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
        }
        fclose(f);
        if (kb) return kb * 1024ULL;
    }
    long pages = sysconf(_SC_AVPHYS_PAGES);
    long page_sz = sysconf(_SC_PAGESIZE);
    return (pages > 0 && page_sz > 0) ? (unsigned long long)pages * (unsigned long long)page_sz : 0;
#endif
}

int main(int argc, char** argv) {
#ifdef _WIN32
    // Load all CUDA/cuBLAS/cuBLASLt modules at context init instead of lazily on the
    // first prefill GEMM shape (avoids 4-8 ms first-touch stalls inside prompt TTFT).
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) setenv("CUDA_MODULE_LOADING", "EAGER", 1);
#endif
    std::string model_path   = "/root/models/qwen4_iq.q4iq";
    std::string ple_path     = "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_logits  = "";
    std::string ple_io       = "auto";
    bool ple_row_check_flag  = false;
    std::optional<size_t> ple_cache_rows_cli;
    std::optional<bool> ple_prefetch_cli;
    std::string mode         = "both";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
#ifdef _WIN32
    // Windows WDDM: keep 768 MiB. The desktop session's own VRAM use moves by
    // 300+ MiB while browsers/compositors animate; 512 MiB fits more resident
    // experts on an idle desktop but was measured to leave 0.01 GiB free (WDDM
    // paging) once the desktop grew, so 512 is only an explicit opt-in tuning.
    int max_seq = 262144, max_new = 128, kv_mode = -1, vram_res = 768, force_vram = 0, df_vocab = 160000;
#else
    int max_seq = 262144, max_new = 128, kv_mode = -1, vram_res = 384, force_vram = 0, df_vocab = 160000;
#endif
    int prefix_cache_slots = 0;  // PR #8/#6 opt-in (default off)
    int pf_chunk_cli = 0;
    float cvec_scale = 1.0f, df_conf = -1.0f;
    bool use_tree = true;
    float tree_temp = 1.25f, tree_temp_sample = 1.60f, tree_decay = 0.95f, tree_stop_p = -1.0f;
    int tree_max_width = 4, suffix_ngram = 12;
    bool profile_step = false;
    bool profile_decode = false;
    bool profile_sections = false;
    bool no_wy = false;
    bool embed_uva = false;
    bool serve_stdin = false;
    bool debug = false;
    bool allow_sampling = false;
    q4_sample::SampleConfig sample_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--ple-io")          ple_io       = next();
        else if (a == "--debug=true") debug = true;
        else if (a == "--debug=false") debug = false;
        else if (a == "--debug" || a.rfind("--debug=", 0) == 0) {
            fprintf(stderr, "ERROR: expected --debug=true or --debug=false\n");
            return 1;
        }
        else if (a == "--ple-direct-cache") {
            const std::string value = next();
            const auto end = value.data() + value.size();
            size_t rows = 0;
            const auto parsed = std::from_chars(value.data(), end, rows);
            if (parsed.ec != std::errc{} || parsed.ptr != end || rows > PLE_DIRECT_CACHE_MAX) {
                fprintf(stderr, "ERROR: --ple-direct-cache expects an integer from 0 to %zu\n", PLE_DIRECT_CACHE_MAX);
                return 1;
            }
            ple_cache_rows_cli = rows;
        }
        else if (a == "--ple-prefetch")    ple_prefetch_cli = true;
        else if (a == "--no-ple-prefetch") ple_prefetch_cli = false;
        else if (a == "--ple-row-check")   ple_row_check_flag = true;
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--df-conf")         df_conf      = std::stof(next());
        else if (a == "--no-tree")         use_tree     = false;
        else if (a == "--tree-temp")       tree_temp    = std::stof(next());
        else if (a == "--tree-temp-sample") tree_temp_sample = std::stof(next());
        else if (a == "--tree-decay")      tree_decay   = std::stof(next());
        else if (a == "--tree-max-width")  tree_max_width = std::stoi(next());
        else if (a == "--tree-stop-p")     tree_stop_p  = std::stof(next());
        else if (a == "--suffix-n")        suffix_ngram = std::stoi(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-logits")         dump_logits = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--profile-sections") profile_sections = true;
        else if (a == "--profile-decode")  profile_decode = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--embed-uva")       embed_uva    = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--prefix-cache-slots") {
            const std::string value = next();
            const auto end = value.data() + value.size();
            long long n = 0;
            const auto parsed = std::from_chars(value.data(), end, n);
            if (parsed.ec != std::errc{} || parsed.ptr != end || n < 0 || n > 32) {
                fprintf(stderr, "ERROR: --prefix-cache-slots expects an integer from 0 to 32\n");
                return 1;
            }
            prefix_cache_slots = (int)n;
        }
        else if (a == "--no-prefix-cache") prefix_cache_slots = 0;
        else if (a == "--pf-chunk") {
            const std::string value = next();
            const auto end = value.data() + value.size();
            long long n = 0;
            const auto parsed = std::from_chars(value.data(), end, n);
            if (parsed.ec != std::errc{} || parsed.ptr != end || n < 256 || n > 16384 || (n & (n - 1)) != 0) {
                fprintf(stderr, "ERROR: --pf-chunk expects a power of two from 256 to 16384\n");
                return 1;
            }
            pf_chunk_cli = (int)n;
        }
        else if (a == "--allow-sampling")  allow_sampling = true;
        else if (a == "--temp")               { sample_cfg.temp = std::stof(next()); if (sample_cfg.temp > 0.0f) allow_sampling = true; }
        else if (a == "--top-p")              sample_cfg.top_p = std::stof(next());
        else if (a == "--top-k")              sample_cfg.top_k = std::stoi(next());
        else if (a == "--seed")               sample_cfg.seed  = (uint64_t)std::stoull(next());
        else if (a == "--presence-penalty")   { sample_cfg.presence_penalty = std::stof(next()); if (sample_cfg.presence_penalty != 0.0f) allow_sampling = true; }
        else if (a == "--frequency-penalty")  { sample_cfg.frequency_penalty = std::stof(next()); if (sample_cfg.frequency_penalty != 0.0f) allow_sampling = true; }
        else if (a == "--repetition-penalty") { sample_cfg.repetition_penalty = std::stof(next()); if (sample_cfg.repetition_penalty != 1.0f) allow_sampling = true; }
        else if (a == "--min-p")              sample_cfg.min_p = std::stof(next());
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    if (ple_io == "auto") {
        // Host memory needed for the zero-copy RAM table path: 10.73 GiB PLE
        // table + 11.28 GiB cold experts + 0.95 GiB embeddings + OS headroom.
        // 32 GB Windows boxes cannot pin all of that; stage from NVMe instead.
        const unsigned long long avail_ram = host_available_ram_bytes();
        ple_io = (avail_ram >= (30ULL << 30)) ? "ram" : "direct";
        fprintf(stderr, "[qwen4_fast_iq] PLE I/O auto: %.1f GiB host RAM available -> %s%s\n",
                (double)avail_ram / 1073741824.0, ple_io.c_str(),
                ple_io == "direct" ? " (NVMe/page-cache staging, 0 GiB pinned PLE RAM)" : " (zero-copy host RAM table)");
    } else if (ple_io != "ram" && ple_io != "direct") {
        fprintf(stderr, "ERROR: --ple-io must be auto|ram|direct (got '%s')\n", ple_io.c_str());
        return 1;
    }
    const bool direct = ple_io == "direct";
    const size_t ple_cache_rows = ple_cache_rows_cli.value_or(direct ? PLE_DIRECT_CACHE_DEFAULT : 0);
    const bool ple_prefetch = ple_prefetch_cli.value_or(direct);
    if (!direct && (ple_cache_rows || ple_prefetch)) {
        fprintf(stderr, "ERROR: PLE cache and lookahead require --ple-io direct\n");
        return 1;
    }
    Qwen4IQEngine& eng = *new Qwen4IQEngine(); // heap: keep main-thread stack clear for cuBLASLt heuristics
    eng.df_vocab_limit = df_vocab;
    eng.use_tree = use_tree && (tree_temp > 0.0f);
    eng.tree_temp = tree_temp;
    eng.tree_temp_sample = tree_temp_sample;
    eng.tree_decay = tree_decay;
    eng.tree_max_width = tree_max_width;
    eng.tree_stop_p = tree_stop_p;
    eng.suffix_ngram = suffix_ngram;
    eng.df_conf_thresh = (df_conf >= 0.0f) ? df_conf : (eng.use_tree ? 0.0f : 0.35f);
    if (eng.df_conf_thresh > 0.0f) eng.use_tree = false;
    eng.disable_wy = no_wy;
    eng.prefix_cache_slots = prefix_cache_slots;
    eng.pf_chunk_override = pf_chunk_cli;
    eng.force_embed_uva = embed_uva;
    eng.enable_sampling = allow_sampling;
    eng.sample_cfg = sample_cfg;
    if (std::getenv("QWEN4_SCHED_SPIN") != nullptr) (void)cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale, ple_io, ple_cache_rows, ple_prefetch);
#ifdef _WIN32
    // Optional main-thread affinity/priority so host staging/scheduling is not
    // starved by the pinned CPU expert workers (use together with CPU_THREADS=7
    // to reserve the last physical core, e.g. QWEN4_MAIN_CPU=15).
    if (const char* mce = std::getenv("QWEN4_MAIN_CPU")) {
        int cpu = std::atoi(mce);
        if (cpu >= 0 && cpu < 64) (void)SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << cpu);
    }
    if (const char* mpe = std::getenv("QWEN4_MAIN_PRIO")) {
        int pr = std::atoi(mpe);
        if (pr != 0) (void)SetThreadPriority(GetCurrentThread(), pr);
    }
#endif
    if (ple_row_check_flag) {
        return eng.ple_row_check_gpu() ? 0 : 1;
    }
    eng.ple_debug = debug && direct;
    eng.profile_decode = profile_decode;
    eng.skip_prompt_adapt = (max_new <= 1);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_sections) eng.profile_sections();
    if (profile_step) eng.profile_step_latency();

    auto stop_ids = parse_i64_csv(stop_str);

    if (!dump_logits.empty()) {
        std::vector<std::vector<int64_t>> kprompts;
        if (!ids_file.empty()) {
            std::ifstream ifs(ids_file);
            if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
            std::string line;
            while (std::getline(ifs, line)) {
                if (!line.empty()) kprompts.push_back(parse_i64_csv(line));
            }
        } else {
            kprompts.push_back(parse_i64_csv(ids_str));
        }
        eng.dump_logits(kprompts, dump_logits);
        return 0;
    }

    if (serve_stdin) {
        const auto default_sample = eng.sample_cfg;
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
#if defined(SIGUSR1)
        // Advertise cancellation + delta_prompt + sample_penalties IPC so tools/serve.py knows all are supported.
        std::signal(SIGUSR1, q4_on_cancel_signal);
        printf("CAPS cancel_sigusr1 delta_prompt sample_penalties\n");
        fflush(stdout);
#else
        printf("CAPS delta_prompt sample_penalties\n");
        fflush(stdout);
#endif
        printf("READY\n");
        fflush(stdout);
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::vector<int64_t> last_prompt_ids;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            // Parse header tokens without copying the potentially 850 KB CSV payload into istringstream.
            const char* p = line.data();
            const char* end = p + line.size();
            auto next_tok = [&]() -> std::pair<const char*, size_t> {
                while (p < end && (*p == ' ' || *p == '\t')) ++p;
                const char* s0 = p;
                while (p < end && *p != ' ' && *p != '\t') ++p;
                return {s0, (size_t)(p - s0)};
            };
            auto parse_i32_tok = [&](int& out_v) -> bool {
                auto t = next_tok();
                if (t.second == 0) return false;
                auto r = std::from_chars(t.first, t.first + t.second, out_v);
                return r.ec == std::errc{} && r.ptr == t.first + t.second;
            };
            auto parse_u64_tok = [&](uint64_t& out_v, int base = 10) -> bool {
                auto t = next_tok();
                if (t.second == 0) return false;
                auto r = std::from_chars(t.first, t.first + t.second, out_v, base);
                return r.ec == std::errc{} && r.ptr == t.first + t.second;
            };
            auto parse_f32_tok = [&](float& out_v) -> bool {
                auto t = next_tok();
                if (t.second == 0) return false;
                std::string tmp(t.first, t.second);
                char* ep = nullptr;
                out_v = std::strtof(tmp.c_str(), &ep);
                return ep == tmp.c_str() + tmp.size();
            };

            auto cmd_t = next_tok();
            std::string cmd(cmd_t.first, cmd_t.second);
            std::string req_mode, req_stops_str;
            int req_max_new = 512;
            eng.sample_cfg = default_sample;
            bool is_delta = false;
            size_t delta_plen = 0;
            uint32_t delta_crc = 0;

            if (cmd == "GEN_S" || cmd == "GEN_DS" || cmd == "GEN_SP" || cmd == "GEN_DSP") {
                is_delta = (cmd == "GEN_DS" || cmd == "GEN_DSP");
                const bool has_pen = (cmd == "GEN_SP" || cmd == "GEN_DSP");
                auto mode_t = next_tok();
                float r_temp = 0.0f, r_top_p = 1.0f;
                float r_pres = 0.0f, r_freq = 0.0f, r_rep = 1.0f, r_minp = 0.0f;
                int r_top_k = 0;
                uint64_t r_seed = 42ULL;
                if (mode_t.second == 0 || !parse_i32_tok(req_max_new) || !parse_f32_tok(r_temp) ||
                    !parse_f32_tok(r_top_p) || !parse_i32_tok(r_top_k) || !parse_u64_tok(r_seed)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                if (has_pen) {
                    if (!parse_f32_tok(r_pres) || !parse_f32_tok(r_freq) ||
                        !parse_f32_tok(r_rep) || !parse_f32_tok(r_minp)) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                }
                req_mode.assign(mode_t.first, mode_t.second);
                auto stops_t = next_tok();
                if (stops_t.second == 0) { printf("ERR bad_request\n"); fflush(stdout); continue; }
                req_stops_str.assign(stops_t.first, stops_t.second);
                if (is_delta) {
                    uint64_t plen_u = 0, crc_u = 0;
                    if (!parse_u64_tok(plen_u, 10) || !parse_u64_tok(crc_u, 16)) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                    delta_plen = (size_t)plen_u;
                    delta_crc  = (uint32_t)crc_u;
                }
                eng.sample_cfg.temp               = r_temp;
                eng.sample_cfg.top_p              = r_top_p;
                eng.sample_cfg.top_k              = r_top_k;
                eng.sample_cfg.seed               = r_seed;
                eng.sample_cfg.presence_penalty   = r_pres;
                eng.sample_cfg.frequency_penalty  = r_freq;
                eng.sample_cfg.repetition_penalty = r_rep;
                eng.sample_cfg.min_p              = r_minp;
            } else if (cmd == "GEN" || cmd == "GEN_D") {
                is_delta = (cmd == "GEN_D");
                auto mode_t = next_tok();
                if (mode_t.second == 0 || !parse_i32_tok(req_max_new)) {
                    printf("ERR bad_request\n");
                    fflush(stdout);
                    continue;
                }
                req_mode.assign(mode_t.first, mode_t.second);
                auto stops_t = next_tok();
                if (stops_t.second == 0) { printf("ERR bad_request\n"); fflush(stdout); continue; }
                req_stops_str.assign(stops_t.first, stops_t.second);
                if (is_delta) {
                    uint64_t plen_u = 0, crc_u = 0;
                    if (!parse_u64_tok(plen_u, 10) || !parse_u64_tok(crc_u, 16)) {
                        printf("ERR bad_request\n");
                        fflush(stdout);
                        continue;
                    }
                    delta_plen = (size_t)plen_u;
                    delta_crc  = (uint32_t)crc_u;
                }
            } else {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto ids_t = next_tok();
            if (ids_t.second == 0) {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            std::vector<int64_t> req_prompt;
            if (is_delta) {
                if (delta_plen > last_prompt_ids.size() ||
                    q4iq::crc32_i64_prefix(last_prompt_ids.data(), delta_plen) != delta_crc) {
                    printf("ERR prefix_mismatch\n");
                    fflush(stdout);
                    continue;
                }
                std::vector<int64_t> suf;
                if (!(ids_t.second == 1 && ids_t.first[0] == '-')) {
                    suf = q4iq::parse_i64_csv_fast(ids_t.first, ids_t.second);
                }
                req_prompt.reserve(delta_plen + suf.size());
                req_prompt.assign(last_prompt_ids.begin(), last_prompt_ids.begin() + delta_plen);
                req_prompt.insert(req_prompt.end(), suf.begin(), suf.end());
            } else {
                req_prompt = q4iq::parse_i64_csv_fast(ids_t.first, ids_t.second);
            }
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            last_prompt_ids = req_prompt;
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                fflush(stdout);
                continue;
            }
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-") ? stop_ids : parse_i64_csv(req_stops_str);
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
#if defined(SIGUSR1)
            g_q4_cancel_req = 0;  // clear any late SIGUSR1 from the previous request
#endif
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            if (eng.prefix_cache.enabled) {
                fprintf(stderr, "[prefix-cache] reused=%llu prefilled=%llu\n",
                        (unsigned long long)eng.pf_last_reused, (unsigned long long)eng.pf_last_prefilled);
                fflush(stderr);
            }
            eng.log_ple_stats();
            // PR #8/#6: on a cache hit only the unreused suffix is freshly prefilled.
            double pf_tps = (pf_s > 0.0) ? ((double)eng.pf_last_prefilled / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            fflush(stdout);
        }
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            eng.log_ple_stats();
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, (double)eng.pf_last_prefilled / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            eng.log_ple_stats();
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, (double)eng.pf_last_prefilled / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
