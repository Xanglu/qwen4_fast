#pragma once
// ============================================================================
// Wave 9: 100% Bit-Exact Hybrid CPU AVX2+FMA Cold-Expert Co-Execution Engine
//   - Zero external build flags (-fopenmp / -mavx2 NOT required on CLI!)
//   - Persistent C++17 std::thread pool (0% CPU when idle, <1 us spin wake)
//   - Triggered from INSIDE static CUDA Graphs via mapped pinned memory doorbell
//   - Computes exact int8 x int8 -> int32 sub-block dots identical to GPU mma_s8
//     on s8tc_stile_{iq3_xxs, iq4_xs, q4_K} -> 100% 0-DIFF Gate A Parity!
// ============================================================================

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#include "ggml_iq_tables_host.hpp"

namespace q4iq {

static constexpr int8_t h_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static inline float h_fp16_to_f32(half h) {
    uint16_t bits;
    memcpy(&bits, &h, 2);
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t fbits;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            fbits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float res;
    memcpy(&res, &fbits, 4);
    return res;
}

static inline half h_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    uint16_t out;
    if (exp <= 0) {
        if (exp < -10) out = (uint16_t)sign;
        else {
            mant |= 0x00800000u;
            int sh = 14 - exp;
            uint32_t round_bit = 1u << (sh - 1);
            uint32_t m = mant >> sh;
            if ((mant & ((1u << sh) - 1u)) > round_bit ||
                ((mant & ((1u << sh) - 1u)) == round_bit && (m & 1u))) m++;
            out = (uint16_t)(sign | m);
        }
    } else if (exp >= 31) {
        out = (uint16_t)(sign | 0x7C00u);
    } else {
        uint32_t m = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            m++;
            if (m == 0x0400u) { m = 0; exp++; }
        }
        out = (exp >= 31) ? (uint16_t)(sign | 0x7C00u) : (uint16_t)(sign | ((uint32_t)exp << 10) | m);
    }
    half h;
    memcpy(&h, &out, 2);
    return h;
}

static inline float h_bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static inline float h_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline void h_get_scale_min_k4_u32(int j, uint32_t w0, uint32_t w1, uint32_t w2, int& sc, int& mn) {
    if (j < 4) {
        sc = (w0 >> (j * 8)) & 63u;
        mn = (w1 >> (j * 8)) & 63u;
    } else {
        int s = (j - 4) * 8;
        sc = ((w2 >> s) & 0x0Fu) | (((w0 >> s) >> 2) & 0x30u);
        mn = ((w2 >> (s + 4)) & 0x0Fu) | (((w1 >> s) >> 2) & 0x30u);
    }
}

// ============================================================================
// Shared Pinned Mapped Doorbell Slot (GPU <-> CPU inside static CUDA Graphs + prefill CPU share!)
// ============================================================================
static constexpr int HYBRID_MAX_EXPERTS = 1024;  // virtual <=8-token CPU-share chunks + decode experts
static constexpr int HYBRID_MAX_PAIRS   = 2048;  // prefill CPU share: <=256 experts x 8 tokens
static constexpr int HYBRID_MAX_TOKENS  = 4096;  // prefill chunk token capacity (pf_chunk <= 4096)

struct alignas(64) HybridMoEDoorbell {
    volatile uint32_t gpu_seq;       // Written by GPU with __threadfence_system()
    uint32_t          pad0[15];
    volatile uint32_t cpu_seq;       // Written by CPU with release fence + sfence
    uint32_t          pad1[15];
    int32_t           layer;         // Active layer 0..39
    int32_t           B;             // Batch size 1..8 (decode) or <=4096 (prefill CPU share)
    int32_t           n_cold_exp;    // 0..256 unique cold experts
    int32_t           n_cold_pairs;  // 0..2048 total (tok, slot) pairs routed to cold experts
    int32_t           cold_exp_id[HYBRID_MAX_EXPERTS];
    int32_t           cold_off[HYBRID_MAX_EXPERTS + 1];
    int32_t           cold_tok[HYBRID_MAX_PAIRS];
    int32_t           cold_slot[HYBRID_MAX_PAIRS];
    float             cold_w[HYBRID_MAX_PAIRS];
    alignas(64) block_q8_1 x_q8[HYBRID_MAX_TOKENS][64];   // [tokens, 64] (64B-aligned!)
    alignas(64) float      out_f32[HYBRID_MAX_PAIRS][2048]; // [pairs, 2048] (64B-aligned for float4 __ldcg!)
};
static_assert(offsetof(HybridMoEDoorbell, x_q8) % 16 == 0, "x_q8 16B align");
static_assert(offsetof(HybridMoEDoorbell, out_f32) % 16 == 0, "out_f32 16B align");

static inline bool cpu_supports_avx2_fma() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    bool os_avx = ((info[2] & (1 << 27)) != 0) && ((info[2] & (1 << 28)) != 0) && ((info[2] & (1 << 12)) != 0);
    if (!os_avx) return false;
    if ((_xgetbv(0) & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

static inline bool cpu_supports_avx512_vnni() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("avx512vbmi");
#elif defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 1);
    bool os_avx = ((info[2] & (1 << 27)) != 0) && ((info[2] & (1 << 28)) != 0);
    if (!os_avx) return false;
    // XCR0: SSE/AVX (bits 1,2) + opmask/ZMM_Hi256/Hi16_ZMM (bits 5,6,7)
    if ((_xgetbv(0) & 0xE6ULL) != 0xE6ULL) return false;
    __cpuidex(info, 7, 0);
    bool f  = (info[1] & (1 << 16)) != 0;
    bool bw = (info[1] & (1 << 30)) != 0;
    bool vl = (info[1] & (1 << 31)) != 0;
    bool vnni = (info[2] & (1 << 11)) != 0;
    bool vbmi = (info[2] & (1 << 1)) != 0;
    return f && bw && vl && vnni && vbmi;
#else
    return false;
#endif
#else
    return false;
#endif
}

static inline int read_cgroup_cpu_quota() {
#if defined(__linux__)
    // cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    if (FILE* f = fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char qbuf[64]{};
        long long period = 0;
        if (fscanf(f, "%63s %lld", qbuf, &period) == 2 && period > 0 && strcmp(qbuf, "max") != 0) {
            long long quota = strtoll(qbuf, nullptr, 10);
            fclose(f);
            if (quota > 0) return (int)(quota / period);
        } else {
            fclose(f);
        }
    }
    // cgroup v1 fallback
    long long q1 = -1, p1 = -1;
    if (FILE* f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (fscanf(f, "%lld", &q1) != 1) q1 = -1;
        fclose(f);
    }
    if (FILE* f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
        if (fscanf(f, "%lld", &p1) != 1) p1 = -1;
        fclose(f);
    }
    if (q1 > 0 && p1 > 0) return (int)(q1 / p1);
#endif
    return 0;
}

static inline std::vector<int> discover_physical_cpus() {
    std::vector<int> out;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    bool has_aff = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    bool seen[512]{};
    for (int cpu = 0; cpu < 512; ++cpu) {
        if (has_aff && cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &allowed)) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        int first = -1;
        if (fscanf(f, "%d", &first) == 1 && first >= 0 && first < 512 && !seen[first]) {
            if (!has_aff || first >= CPU_SETSIZE || CPU_ISSET(first, &allowed)) {
                seen[first] = true;
                out.push_back(first);
            }
        }
        fclose(f);
    }
#elif defined(_WIN32)
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    bool has_aff = (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0);
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
            size_t off = 0;
            while (off < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                    const GROUP_AFFINITY& ga = info->Processor.GroupMask[0];
                    if (ga.Group == 0) {
                        KAFFINITY mask = has_aff ? (ga.Mask & proc_mask) : ga.Mask;
                        if (mask != 0) {
                            unsigned long bit = 0;
                            if (_BitScanForward64(&bit, (unsigned long long)mask)) {
                                out.push_back((int)bit);
                            }
                        }
                    }
                }
                if (info->Size == 0) break;
                off += info->Size;
            }
        }
    }
#endif
    return out;
}

static inline void pin_current_thread_cpu(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
#elif defined(_WIN32)
    if (cpu_id < 0 || cpu_id >= 64) return;
    (void)SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << cpu_id);
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#if defined(THREAD_POWER_THROTTLING_CURRENT_VERSION)
    THREAD_POWER_THROTTLING_STATE qos{};
    qos.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    qos.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    qos.StateMask = 0;
    (void)SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &qos, sizeof(qos));
#endif
#else
    (void)cpu_id;
#endif
}

static inline float h_reduce32_butterfly(float v[32]) {
    for (int i = 0; i < 16; ++i) v[i] += v[i + 16];
    for (int i = 0; i <  8; ++i) v[i] += v[i +  8];
    for (int i = 0; i <  4; ++i) v[i] += v[i +  4];
    for (int i = 0; i <  2; ++i) v[i] += v[i +  2];
    return v[0] + v[1];
}

static inline float h_reduce16_butterfly(float v[16]) {
    for (int i = 0; i < 8; ++i) v[i] += v[i + 8];
    for (int i = 0; i < 4; ++i) v[i] += v[i + 4];
    for (int i = 0; i < 2; ++i) v[i] += v[i + 2];
    return v[0] + v[1];
}

// ============================================================================
// Persistent Hybrid CPU MoE Worker Pool (Zero-Contention Static Partitioning!)
// ============================================================================
struct HybridCpuMoEPool {
    static constexpr int MAX_COLD_PAIRS = HYBRID_MAX_PAIRS;
    static constexpr int MAX_THREADS    = 64;

    struct alignas(64) PaddedAtomicU32 { std::atomic<uint32_t> v{0}; };
    struct alignas(64) PaddedAtomicI32 { std::atomic<int>      v{0}; };
    struct alignas(64) PaddedQ8        { block_q8_1 b; };

    // Precomputed host LUTs for AVX2/scalar IQ1/IQ2/IQ3/IQ4
    alignas(64) int8_t  ksigns_lut[128][8];
    alignas(64) int8_t  sign8_lut[256][8];
    alignas(64) uint8_t iq4_abs_lut[16];
    alignas(64) int8_t  iq4_sgn_lut[16];
    alignas(32) uint32_t iq3s_qh_lut[256][8];   // 0 or 0x100 per grid index high bit
    alignas(16) uint32_t iq2s_qh_lut[256][4];   // 0,0x100,0x200,0x300 per index high bits
    alignas(64) uint8_t  iq3s_perm[8][64];      // byte selector: K-group g, row r -> st.q byte
    alignas(64) uint8_t  iq2s_perm[4][64];      // byte selector: 8-weight entry e, row r -> st.q byte
    alignas(64) uint8_t  iq3xxs_perm[8][64];    // IQ3_XXS: 16 rows -> st.q byte index for K-group g
    alignas(64) uint32_t sign_lut32[128];       // h_ksigns_iq2xs expanded to 32-bit lanes for gathers
    alignas(64) uint8_t  shuf_bcast4[64];       // byte0 of each dword replicated x4
    alignas(64) uint8_t  sign_bit_byte[64];     // per dword bytes 1,2,4,8

    // Model expert host pointers: host_exp_ptr[l * 256 + e]
    const uint8_t* const* host_exp_ptrs = nullptr; // [40 * 256]
    uint32_t layer_gu_type[40]{};
    uint32_t layer_dn_type[40]{};
    size_t   layer_gu_row_bytes[40]{};
    size_t   layer_dn_row_bytes[40]{};
    size_t   layer_up_off[40]{};
    size_t   layer_dn_off[40]{};

    HybridMoEDoorbell* slot = nullptr;
    bool use_avx2 = false;
    bool use_avx512 = false;
    bool job_prefill_accum = false;  // prefill GPU kernels accumulate kbx 0..8 in one chain
    int  n_threads = 0;

    // Heap-backed work buffers (the pool object lives on the engine stack).
    // inter_q8: [MAX_COLD_PAIRS][16] cache-line-padded Q8_1 intermediate blocks.
    std::vector<PaddedQ8> inter_q8;
    // Pre-unpacked float x_d / x_s per token for current layer: [HYBRID_MAX_TOKENS][64].
    std::vector<float> x_d;
    std::vector<float> x_s;
    std::vector<uint8_t> job_needed;

    // Zero-contention static worker coordination (0 atomic fetch_add per layer!)
    std::vector<std::thread> threads;
    std::vector<int>         pin_cpus;
    std::mutex               sleep_mu;
    std::condition_variable  sleep_cv;
    std::atomic<bool>        stop_flag{false};
    std::atomic<bool>        active_flag{false};
    alignas(64) std::atomic<uint32_t> work_epoch{0};
    // Host-submitted prefill CPU-share job handshake (workers sleep between jobs).
    alignas(64) std::atomic<uint32_t> host_req_seq{0};
    alignas(64) std::atomic<uint32_t> host_done_seq{0};
    // Dynamic per-layer work queues (block-granular phase 1, row-chunk phase 2) so
    // threads stay balanced even when n_cold_experts is not a multiple of n_threads.
    alignas(64) std::atomic<int> next_p1{0};
    alignas(64) std::atomic<int> p1_arrived{0};
    alignas(64) std::atomic<int> next_p2{0};
    PaddedAtomicU32          worker_done[MAX_THREADS];
    PaddedAtomicI32          exp_p1_done[MAX_COLD_PAIRS];
    int                      cur_n_ce = 0;
    uint32_t                 last_gpu_seq = 0;

    HybridCpuMoEPool() {
        for (int i = 0; i < 128; ++i) {
            uint8_t s = h_ksigns_iq2xs[i];
            for (int b = 0; b < 8; ++b) {
                ksigns_lut[i][b] = (s & (1u << b)) ? (int8_t)-1 : (int8_t)1;
            }
        }
        for (int i = 0; i < 256; ++i) {
            for (int b = 0; b < 8; ++b) {
                sign8_lut[i][b] = (i & (1u << b)) ? (int8_t)-1 : (int8_t)1;
            }
        }
        for (int i = 0; i < 16; ++i) {
            int v = (int)h_kvalues_iq4nl[i];
            iq4_abs_lut[i] = (uint8_t)(v < 0 ? -v : v);
            iq4_sgn_lut[i] = (int8_t)(v < 0 ? -1 : 1);
        }
        for (int q = 0; q < 256; ++q) {
            for (int i = 0; i < 8; ++i) iq3s_qh_lut[q][i] = ((q >> i) & 1) ? 0x100u : 0u;
            for (int i = 0; i < 4; ++i) iq2s_qh_lut[q][i] = (uint32_t)(((q >> (2 * i)) & 3) << 8);
        }
        for (int g = 0; g < 8; ++g) {
            for (int r = 0; r < 16; ++r) {
                const int rh = (r >= 8) ? 1 : 0;
                const int gid = r & 7;
                const int gth = g & 3;
                const int byte_sel = ((g < 4) ? 0 : 1) + (rh ? 2 : 0);
                iq3s_perm[g][4 * r + 0] = (uint8_t)((gid * 4 + gth) * 4 + byte_sel);
                iq3s_perm[g][4 * r + 1] = 0;
                iq3s_perm[g][4 * r + 2] = 0;
                iq3s_perm[g][4 * r + 3] = 0;
            }
        }
        for (int e = 0; e < 4; ++e) {
            for (int r = 0; r < 16; ++r) {
                iq2s_perm[e][4 * r + 0] = (uint8_t)(4 * r + e);
                iq2s_perm[e][4 * r + 1] = 0;
                iq2s_perm[e][4 * r + 2] = 0;
                iq2s_perm[e][4 * r + 3] = 0;
            }
        }
        for (int g = 0; g < 8; ++g) {
            const int off_lo = (g < 4) ? (g * 4) : ((g - 4) * 4 + 1);  // q0..q3 byte0 (g=0..3) or byte1 (g=4..7)
            for (int k = 0; k < 64; ++k) iq3xxs_perm[g][k] = 0;
            for (int r = 0; r < 16; ++r) {
                const int gid = r & 7;
                const int off = gid * 16 + off_lo + ((r >= 8) ? 2 : 0);
                iq3xxs_perm[g][r] = (uint8_t)off;
            }
        }
        for (int i = 0; i < 128; ++i) sign_lut32[i] = (uint32_t)h_ksigns_iq2xs[i];
        for (int i = 0; i < 64; ++i) {
            const int k = i & 15;
            shuf_bcast4[i] = (uint8_t)((k >> 2) * 4);
            sign_bit_byte[i] = (uint8_t)(1u << (i & 3));
        }
        inter_q8.resize((size_t)MAX_COLD_PAIRS * 16);
        x_d.resize((size_t)HYBRID_MAX_TOKENS * 64);
        x_s.resize((size_t)HYBRID_MAX_TOKENS * 64);
        job_needed.resize(HYBRID_MAX_TOKENS);
        use_avx2 = cpu_supports_avx2_fma();
        use_avx512 = use_avx2 && cpu_supports_avx512_vnni();
    }

    ~HybridCpuMoEPool() {
        shutdown();
    }

    void start(
        HybridMoEDoorbell* doorbell,
        const uint8_t* const* h_ptrs,
        const uint32_t* gu_t, const uint32_t* dn_t,
        const size_t* gu_rb, const size_t* dn_rb,
        const size_t* up_off, const size_t* dn_off,
        int req_threads = 0
    ) {
        shutdown();
        slot = doorbell;
        host_exp_ptrs = h_ptrs;
        for (int l = 0; l < 40; ++l) {
            layer_gu_type[l]      = gu_t[l];
            layer_dn_type[l]      = dn_t[l];
            layer_gu_row_bytes[l] = gu_rb[l];
            layer_dn_row_bytes[l] = dn_rb[l];
            layer_up_off[l]       = up_off[l];
            layer_dn_off[l]       = dn_off[l];
        }
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 8;
        if (req_threads > 0) {
            n_threads = std::min(req_threads, MAX_THREADS);
        } else {
            // Physical core count bounded by Linux cgroup CPU quota - 2 (leaves headroom for CUDA spin + server -> 0 CFS throttling!)
            int phys = (hw >= 8) ? (hw / 2) : hw;
            if (phys < 4) phys = hw;
            if (phys > 16) phys = 16;
            int cg = read_cgroup_cpu_quota();
            if (cg >= 4 && phys > cg - 2) phys = cg - 2;
            else if (cg >= 2 && phys > cg - 1) phys = cg - 1;
            n_threads = std::max(1, std::min(phys, MAX_THREADS));
        }
        stop_flag.store(false, std::memory_order_relaxed);
        active_flag.store(false, std::memory_order_relaxed);
        work_epoch.store(0, std::memory_order_relaxed);
        host_req_seq.store(0, std::memory_order_relaxed);
        host_done_seq.store(0, std::memory_order_relaxed);
        next_p1.store(0, std::memory_order_relaxed);
        p1_arrived.store(0, std::memory_order_relaxed);
        next_p2.store(0, std::memory_order_relaxed);
        for (int i = 0; i < MAX_THREADS; ++i) worker_done[i].v.store(0, std::memory_order_relaxed);
        for (int i = 0; i < MAX_COLD_PAIRS; ++i) exp_p1_done[i].v.store(0, std::memory_order_relaxed);
        last_gpu_seq = doorbell->gpu_seq;

        pin_cpus = discover_physical_cpus();
        threads.reserve(n_threads);
        threads.emplace_back([this]() {
            if (!pin_cpus.empty()) pin_current_thread_cpu(pin_cpus[0]);
            leader_loop();
        });
        for (int t = 1; t < n_threads; ++t) {
            threads.emplace_back([this, t]() {
                if ((size_t)t < pin_cpus.size()) pin_current_thread_cpu(pin_cpus[t]);
                worker_loop(t);
            });
        }
    }

    void set_active(bool on) {
        if (n_threads <= 0) return;
        if (on) {
            std::lock_guard<std::mutex> lk(sleep_mu);
            active_flag.store(true, std::memory_order_release);
            sleep_cv.notify_all();
        } else {
            active_flag.store(false, std::memory_order_release);
        }
    }

    void shutdown() {
        if (threads.empty()) return;
        {
            std::lock_guard<std::mutex> lk(sleep_mu);
            stop_flag.store(true, std::memory_order_release);
            active_flag.store(true, std::memory_order_release);
            work_epoch.fetch_add(1, std::memory_order_release);
            sleep_cv.notify_all();
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
        threads.clear();
        n_threads = 0;
    }

    // ------------------------------------------------------------------------
    // Portable scalar + AVX2+FMA exact dot products for s8tc_stile_{iq3_xxs, iq4_xs, q4_K}
    // Computes 16 rows (one super-tile) across kbx in [kbx_beg, kbx_end) for m <= 8 tokens!
    // ------------------------------------------------------------------------
    void stile_rows16_scalar(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        if (gtype == GGML_TYPE_IQ3_XXS) {
            const s8tc_stile_iq3_xxs* tiles = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        uint32_t q3 = st.q[sub8][gid * 4 + 3];
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            uint32_t aux = st.aux[sub8][r];
                            float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.5f;
                            uint32_t gvals[8];
                            int sh_lo = rh * 16;
                            int sh_hi = sh_lo + 8;
                            gvals[0] = h_iq3xxs_grid[(q0 >> sh_lo) & 0xFFu];
                            gvals[1] = h_iq3xxs_grid[(q1 >> sh_lo) & 0xFFu];
                            gvals[2] = h_iq3xxs_grid[(q2 >> sh_lo) & 0xFFu];
                            gvals[3] = h_iq3xxs_grid[(q3 >> sh_lo) & 0xFFu];
                            gvals[4] = h_iq3xxs_grid[(q0 >> sh_hi) & 0xFFu];
                            gvals[5] = h_iq3xxs_grid[(q1 >> sh_hi) & 0xFFu];
                            gvals[6] = h_iq3xxs_grid[(q2 >> sh_hi) & 0xFFu];
                            gvals[7] = h_iq3xxs_grid[(q3 >> sh_hi) & 0xFFu];
                            const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                            int8_t w_s8[32];
                            for (int l = 0; l < 4; ++l) {
                                const int8_t* sg = ksigns_lut[(aux >> (7 * l)) & 0x7Fu];
                                for (int j = 0; j < 8; ++j) w_s8[l * 8 + j] = (int8_t)(wmag[l * 8 + j] * sg[j]);
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ4_XS) {
            const s8tc_stile_iq4_xs* tiles = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq4_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            int ls = (int)(((st.sl[r] >> (sub8 * 4)) & 0x0Fu) | (((st.sh[r] >> (2 * sub8)) & 0x03u) << 4));
                            float dw = d_r[r] * (float)(ls - 32);
                            int8_t w_s8[32];
                            for (int gth = 0; gth < 4; ++gth) {
                                uint2 qv = st.q[sub8][gid * 4 + gth];
                                uint32_t w = (rh == 0) ? qv.x : qv.y;
                                for (int b = 0; b < 4; ++b) {
                                    uint8_t by = (uint8_t)((w >> (b * 8)) & 0xFFu);
                                    w_s8[gth * 4 + b]      = h_kvalues_iq4nl[by & 0x0Fu];
                                    w_s8[16 + gth * 4 + b] = h_kvalues_iq4nl[by >> 4];
                                }
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_Q4_K) {
            const s8tc_stile_q4_K* tiles = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_q4_K& st = tiles[kbx];
                float dm_x[16], dm_y[16];
                for (int r = 0; r < 16; ++r) {
                    const half* hp = reinterpret_cast<const half*>(&st.dm[r]);
                    dm_x[r] = h_fp16_to_f32(hp[0]);
                    dm_y[r] = h_fp16_to_f32(hp[1]);
                }
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            int sc, mn;
                            h_get_scale_min_k4_u32(sub8, st.sc0[r], st.sc1[r], st.sc2[r], sc, mn);
                            float dw = dm_x[r] * (float)sc;
                            float dmin = dm_y[r] * (float)mn;
                            uint8_t w_u8[32];
                            for (int gth = 0; gth < 4; ++gth) {
                                uint2 qv = st.q[sub8][gid * 4 + gth];
                                uint32_t w = (rh == 0) ? qv.x : qv.y;
                                for (int b = 0; b < 4; ++b) {
                                    uint8_t by = (uint8_t)((w >> (b * 8)) & 0xFFu);
                                    w_u8[gth * 4 + b]      = by & 0x0Fu;
                                    w_u8[16 + gth * 4 + b] = by >> 4;
                                }
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_u8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], fmaf(-dmin, xs_ptrs[t][blk_k], acc[t][r]));
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ3_S) {
            const s8tc_stile_iq3_s* tiles = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        uint32_t q3 = st.q[sub8][gid * 4 + 3];
                        int rows[2] = { gid, gid + 8 };
                        for (int rh = 0; rh < 2; ++rh) {
                            int r = rows[rh];
                            float dw = d_r[r] * (float)(1 + 2 * (int)((st.sc[r] >> (sub8 * 4)) & 0x0Fu));
                            uint32_t qh = (uint32_t)st.qh[sub8][r];
                            uint32_t sg = st.signs[sub8][r];
                            int sh_lo = rh * 16, sh_hi = sh_lo + 8;
                            uint32_t gvals[8];
                            gvals[0] = h_iq3s_grid[((q0 >> sh_lo) & 0xFFu) | ((qh << 8) & 0x100u)];
                            gvals[1] = h_iq3s_grid[((q1 >> sh_lo) & 0xFFu) | ((qh << 7) & 0x100u)];
                            gvals[2] = h_iq3s_grid[((q2 >> sh_lo) & 0xFFu) | ((qh << 6) & 0x100u)];
                            gvals[3] = h_iq3s_grid[((q3 >> sh_lo) & 0xFFu) | ((qh << 5) & 0x100u)];
                            gvals[4] = h_iq3s_grid[((q0 >> sh_hi) & 0xFFu) | ((qh << 4) & 0x100u)];
                            gvals[5] = h_iq3s_grid[((q1 >> sh_hi) & 0xFFu) | ((qh << 3) & 0x100u)];
                            gvals[6] = h_iq3s_grid[((q2 >> sh_hi) & 0xFFu) | ((qh << 2) & 0x100u)];
                            gvals[7] = h_iq3s_grid[((q3 >> sh_hi) & 0xFFu) | ((qh << 1) & 0x100u)];
                            const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                            int8_t w_s8[32];
                            for (int k = 0; k < 32; ++k) {
                                int v = (int)wmag[k];
                                w_s8[k] = (int8_t)(((sg >> k) & 1u) ? -v : v);
                            }
                            for (int t = 0; t < m; ++t) {
                                const int8_t* xq = x_ptrs[t][blk_k].qs;
                                int32_t dot = 0;
                                for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                                acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            const s8tc_stile_iq2_s* tiles = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint8_t scb = st.sc[sub8][r];
                        float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        uint32_t qh = (uint32_t)st.qh[sub8][r];
                        uint32_t sg = st.signs[sub8][r];
                        uint32_t qv = st.q[sub8][r];
                        uint64_t gvals[4];
                        gvals[0] = h_iq2s_grid[((qv      ) & 0xFFu) | ((qh << 8) & 0x300u)];
                        gvals[1] = h_iq2s_grid[((qv >>  8) & 0xFFu) | ((qh << 6) & 0x300u)];
                        gvals[2] = h_iq2s_grid[((qv >> 16) & 0xFFu) | ((qh << 4) & 0x300u)];
                        gvals[3] = h_iq2s_grid[((qv >> 24) & 0xFFu) | ((qh << 2) & 0x300u)];
                        const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                        int8_t w_s8[32];
                        for (int k = 0; k < 32; ++k) {
                            int v = (int)wmag[k];
                            w_s8[k] = (int8_t)(((sg >> k) & 1u) ? -v : v);
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf(fmaf((float)s1, ls1, (float)s0 * ls0), d_r[r] * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            const s8tc_stile_iq2_xs* tiles = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint8_t scb = st.sc[sub8][r];
                        float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        uint64_t qv = st.q[sub8][r];
                        uint16_t q2[4] = {
                            (uint16_t)(qv      ), (uint16_t)(qv >> 16),
                            (uint16_t)(qv >> 32), (uint16_t)(qv >> 48)
                        };
                        uint64_t gvals[4];
                        for (int l = 0; l < 4; ++l) gvals[l] = h_iq2xs_grid[q2[l] & 0x1FFu];
                        const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                        int8_t w_s8[32];
                        for (int l = 0; l < 4; ++l) {
                            const int8_t* sg = ksigns_lut[(q2[l] >> 9) & 0x7Fu];
                            for (int j = 0; j < 8; ++j) w_s8[l * 8 + j] = (int8_t)(wmag[l * 8 + j] * sg[j]);
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf(fmaf((float)s1, ls1, (float)s0 * ls0), d_r[r] * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            const s8tc_stile_iq2_xxs* tiles = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint32_t aux = st.aux[sub8][r];
                        float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.25f;
                        uint32_t qv = st.q[sub8][r];
                        uint64_t gvals[4] = {
                            h_iq2xxs_grid[(qv      ) & 0xFFu], h_iq2xxs_grid[(qv >>  8) & 0xFFu],
                            h_iq2xxs_grid[(qv >> 16) & 0xFFu], h_iq2xxs_grid[(qv >> 24) & 0xFFu]
                        };
                        const uint8_t* wmag = reinterpret_cast<const uint8_t*>(gvals);
                        int8_t w_s8[32];
                        for (int l = 0; l < 4; ++l) {
                            const int8_t* sg = ksigns_lut[(aux >> (7 * l)) & 0x7Fu];
                            for (int j = 0; j < 8; ++j) w_s8[l * 8 + j] = (int8_t)(wmag[l * 8 + j] * sg[j]);
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t dot = 0;
                            for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_S) {
            const s8tc_stile_iq1_s* tiles = reinterpret_cast<const s8tc_stile_iq1_s*>(base) + st0;
            auto dec_word = [](uint32_t grid, int wh, uint32_t d8) -> uint32_t {
                uint32_t nib = wh ? ((grid >> 4) & 0x0F0F0F0Fu) : (grid & 0x0F0F0F0Fu);
                uint32_t x = nib << 3, res = 0;
                for (int k = 0; k < 4; ++k) {
                    uint8_t xb = (uint8_t)(x >> (8 * k)), db = (uint8_t)(d8 >> (8 * k));
                    res |= (uint32_t)((uint8_t)(xb - db)) << (8 * k);
                }
                return res;
            };
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq1_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]) * 0.125f;
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint32_t qh = st.qh[sub8][r];
                        uint32_t qs = st.qs[sub8][r];
                        uint32_t d8 = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
                        int8_t w_s8[32];
                        for (int l = 0; l < 4; ++l) {
                            uint32_t grid = h_iq1s_grid_gpu[((qs >> (8 * l)) & 0xFFu) | (((qh >> (3 * l)) & 7u) << 8)];
                            uint32_t w0 = dec_word(grid, 0, d8), w1 = dec_word(grid, 1, d8);
                            for (int k = 0; k < 4; ++k) {
                                w_s8[8 * l + k]     = (int8_t)((w0 >> (8 * k)) & 0xFFu);
                                w_s8[8 * l + 4 + k] = (int8_t)((w1 >> (8 * k)) & 0xFFu);
                            }
                        }
                        float dw = d_r[r] * (float)(2 * (int)((qh >> 12) & 7u) + 1);
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t dot = 0;
                            for (int k = 0; k < 32; ++k) dot += (int32_t)w_s8[k] * (int32_t)xq[k];
                            acc[t][r] = fmaf((float)dot, dw * xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_M) {
            const s8tc_stile_iq1_m* tiles = reinterpret_cast<const s8tc_stile_iq1_m*>(base) + st0;
            auto dec_word = [](uint32_t grid, int wh, uint32_t d8) -> uint32_t {
                uint32_t nib = wh ? ((grid >> 4) & 0x0F0F0F0Fu) : (grid & 0x0F0F0F0Fu);
                uint32_t x = nib << 3, res = 0;
                for (int k = 0; k < 4; ++k) {
                    uint8_t xb = (uint8_t)(x >> (8 * k)), db = (uint8_t)(d8 >> (8 * k));
                    res |= (uint32_t)((uint8_t)(xb - db)) << (8 * k);
                }
                return res;
            };
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq1_m& st = tiles[kbx];
                float db_r[16];
                for (int r = 0; r < 16; ++r) {
                    uint16_t s0 = st.sc[0][r], s1 = st.sc[1][r], s2 = st.sc[2][r], s3 = st.sc[3][r];
                    uint16_t du = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
                    iq1m_scale_t scale; scale.u16 = du;
                    db_r[r] = h_fp16_to_f32(scale.f16) * 0.125f;
                }
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    for (int r = 0; r < 16; ++r) {
                        uint32_t tmp = (uint32_t)st.sc[sub8 >> 1][r] >> (6 * (sub8 & 1));
                        float dw0 = db_r[r] * (float)(2 * (int)(tmp & 7u) + 1);
                        float dw1 = db_r[r] * (float)(2 * (int)((tmp >> 3) & 7u) + 1);
                        uint32_t qh = st.qh[sub8][r];
                        uint32_t qs = st.qs[sub8][r];
                        int8_t w_s8[32];
                        for (int l = 0; l < 4; ++l) {
                            uint32_t nib = (qh >> (4 * l)) & 0xFu;
                            uint32_t grid = h_iq1s_grid_gpu[((qs >> (8 * l)) & 0xFFu) | ((nib & 7u) << 8)];
                            uint32_t d8 = (nib & 8u) ? 0x09090909u : 0x07070707u;
                            uint32_t w0 = dec_word(grid, 0, d8), w1 = dec_word(grid, 1, d8);
                            for (int k = 0; k < 4; ++k) {
                                w_s8[8 * l + k]     = (int8_t)((w0 >> (8 * k)) & 0xFFu);
                                w_s8[8 * l + 4 + k] = (int8_t)((w1 >> (8 * k)) & 0xFFu);
                            }
                        }
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int32_t s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int32_t)w_s8[k] * (int32_t)xq[k];
                            float inner = fmaf((float)s1, dw1, (float)s0 * dw0);
                            acc[t][r] = fmaf(inner, xd_ptrs[t][blk_k], acc[t][r]);
                        }
                    }
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma"), always_inline))
#endif
    static inline int32_t hsum_i32_avx2(__m256i v) {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s  = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma"), always_inline))
#endif
    static inline int32_t hsum4_i32_avx2(__m128i s) {
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma")))
#endif
    void stile_rows16_avx2(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        const __m256i ones16 = _mm256_set1_epi16(1);

        if (gtype == GGML_TYPE_IQ3_XXS) {
            const s8tc_stile_iq3_xxs* tiles = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        const uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        const uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        const uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        const uint32_t q3 = st.q[sub8][gid * 4 + 3];

                        // Row gid
                        {
                            const int r = gid;
                            const uint32_t aux = st.aux[sub8][r];
                            const float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.5f;
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3xxs_grid[(q0      ) & 0xFFu], (int)h_iq3xxs_grid[(q1      ) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2      ) & 0xFFu], (int)h_iq3xxs_grid[(q3      ) & 0xFFu],
                                (int)h_iq3xxs_grid[(q0 >>  8) & 0xFFu], (int)h_iq3xxs_grid[(q1 >>  8) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2 >>  8) & 0xFFu], (int)h_iq3xxs_grid[(q3 >>  8) & 0xFFu]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, ksigns_lut[(aux      ) & 0x7Fu], 8);
                            memcpy(&s1, ksigns_lut[(aux >>  7) & 0x7Fu], 8);
                            memcpy(&s2, ksigns_lut[(aux >> 14) & 0x7Fu], 8);
                            memcpy(&s3, ksigns_lut[(aux >> 21) & 0x7Fu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                        // Row gid + 8
                        {
                            const int r = gid + 8;
                            const uint32_t aux = st.aux[sub8][r];
                            const float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.5f;
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3xxs_grid[(q0 >> 16) & 0xFFu], (int)h_iq3xxs_grid[(q1 >> 16) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2 >> 16) & 0xFFu], (int)h_iq3xxs_grid[(q3 >> 16) & 0xFFu],
                                (int)h_iq3xxs_grid[(q0 >> 24) & 0xFFu], (int)h_iq3xxs_grid[(q1 >> 24) & 0xFFu],
                                (int)h_iq3xxs_grid[(q2 >> 24) & 0xFFu], (int)h_iq3xxs_grid[(q3 >> 24) & 0xFFu]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, ksigns_lut[(aux      ) & 0x7Fu], 8);
                            memcpy(&s1, ksigns_lut[(aux >>  7) & 0x7Fu], 8);
                            memcpy(&s2, ksigns_lut[(aux >> 14) & 0x7Fu], 8);
                            memcpy(&s3, ksigns_lut[(aux >> 21) & 0x7Fu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ4_XS) {
            const __m128i lut_abs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_abs_lut));
            const __m128i lut_sgn = _mm_loadu_si128(reinterpret_cast<const __m128i*>(iq4_sgn_lut));
            const __m128i mask0f  = _mm_set1_epi8(0x0F);
            const s8tc_stile_iq4_xs* tiles = reinterpret_cast<const s8tc_stile_iq4_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq4_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t rx[4], ry[4];
                        for (int gth = 0; gth < 4; ++gth) {
                            uint2 qv = st.q[sub8][gid * 4 + gth];
                            rx[gth] = qv.x;
                            ry[gth] = qv.y;
                        }
                        for (int rh = 0; rh < 2; ++rh) {
                            const int r = gid + rh * 8;
                            int ls = (int)(((st.sl[r] >> (sub8 * 4)) & 0x0Fu) | (((st.sh[r] >> (2 * sub8)) & 0x03u) << 4));
                            float dw = d_r[r] * (float)(ls - 32);
                            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rh == 0 ? rx : ry));
                            __m128i lo_n = _mm_and_si128(raw, mask0f);
                            __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                            __m256i w_u8  = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut_abs, lo_n)), _mm_shuffle_epi8(lut_abs, hi_n), 1);
                            __m256i w_sgn = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_shuffle_epi8(lut_sgn, lo_n)), _mm_shuffle_epi8(lut_sgn, hi_n), 1);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_Q4_K) {
            const __m128i mask0f = _mm_set1_epi8(0x0F);
            const s8tc_stile_q4_K* tiles = reinterpret_cast<const s8tc_stile_q4_K*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_q4_K& st = tiles[kbx];
                float dm_x[16], dm_y[16];
                for (int r = 0; r < 16; ++r) {
                    const half* hp = reinterpret_cast<const half*>(&st.dm[r]);
                    dm_x[r] = h_fp16_to_f32(hp[0]);
                    dm_y[r] = h_fp16_to_f32(hp[1]);
                }
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8], sx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                        sx[t] = xs_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        uint32_t rx[4], ry[4];
                        for (int gth = 0; gth < 4; ++gth) {
                            uint2 qv = st.q[sub8][gid * 4 + gth];
                            rx[gth] = qv.x;
                            ry[gth] = qv.y;
                        }
                        for (int rh = 0; rh < 2; ++rh) {
                            const int r = gid + rh * 8;
                            int sc, mn;
                            h_get_scale_min_k4_u32(sub8, st.sc0[r], st.sc1[r], st.sc2[r], sc, mn);
                            float dw = dm_x[r] * (float)sc;
                            float dmin = dm_y[r] * (float)mn;
                            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rh == 0 ? rx : ry));
                            __m128i lo_n = _mm_and_si128(raw, mask0f);
                            __m128i hi_n = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                            __m256i w_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo_n), hi_n, 1);
                            for (int t = 0; t < m; ++t) {
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xv[t]);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], fmaf(-dmin, sx[t], acc[t][r]));
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ3_S) {
            const s8tc_stile_iq3_s* tiles = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int gid = 0; gid < 8; ++gid) {
                        const uint32_t q0 = st.q[sub8][gid * 4 + 0];
                        const uint32_t q1 = st.q[sub8][gid * 4 + 1];
                        const uint32_t q2 = st.q[sub8][gid * 4 + 2];
                        const uint32_t q3 = st.q[sub8][gid * 4 + 3];
                        // Row gid
                        {
                            const int r = gid;
                            const float dw = d_r[r] * (float)(1 + 2 * (int)((st.sc[r] >> (sub8 * 4)) & 0x0Fu));
                            const uint32_t qh = (uint32_t)st.qh[sub8][r];
                            const uint32_t sg = st.signs[sub8][r];
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3s_grid[((q0      ) & 0xFFu) | ((qh << 8) & 0x100u)],
                                (int)h_iq3s_grid[((q1      ) & 0xFFu) | ((qh << 7) & 0x100u)],
                                (int)h_iq3s_grid[((q2      ) & 0xFFu) | ((qh << 6) & 0x100u)],
                                (int)h_iq3s_grid[((q3      ) & 0xFFu) | ((qh << 5) & 0x100u)],
                                (int)h_iq3s_grid[((q0 >>  8) & 0xFFu) | ((qh << 4) & 0x100u)],
                                (int)h_iq3s_grid[((q1 >>  8) & 0xFFu) | ((qh << 3) & 0x100u)],
                                (int)h_iq3s_grid[((q2 >>  8) & 0xFFu) | ((qh << 2) & 0x100u)],
                                (int)h_iq3s_grid[((q3 >>  8) & 0xFFu) | ((qh << 1) & 0x100u)]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, sign8_lut[(sg      ) & 0xFFu], 8);
                            memcpy(&s1, sign8_lut[(sg >>  8) & 0xFFu], 8);
                            memcpy(&s2, sign8_lut[(sg >> 16) & 0xFFu], 8);
                            memcpy(&s3, sign8_lut[(sg >> 24) & 0xFFu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                        // Row gid + 8
                        {
                            const int r = gid + 8;
                            const float dw = d_r[r] * (float)(1 + 2 * (int)((st.sc[r] >> (sub8 * 4)) & 0x0Fu));
                            const uint32_t qh = (uint32_t)st.qh[sub8][r];
                            const uint32_t sg = st.signs[sub8][r];
                            const __m256i w_u8 = _mm256_setr_epi32(
                                (int)h_iq3s_grid[((q0 >> 16) & 0xFFu) | ((qh << 8) & 0x100u)],
                                (int)h_iq3s_grid[((q1 >> 16) & 0xFFu) | ((qh << 7) & 0x100u)],
                                (int)h_iq3s_grid[((q2 >> 16) & 0xFFu) | ((qh << 6) & 0x100u)],
                                (int)h_iq3s_grid[((q3 >> 16) & 0xFFu) | ((qh << 5) & 0x100u)],
                                (int)h_iq3s_grid[((q0 >> 24) & 0xFFu) | ((qh << 4) & 0x100u)],
                                (int)h_iq3s_grid[((q1 >> 24) & 0xFFu) | ((qh << 3) & 0x100u)],
                                (int)h_iq3s_grid[((q2 >> 24) & 0xFFu) | ((qh << 2) & 0x100u)],
                                (int)h_iq3s_grid[((q3 >> 24) & 0xFFu) | ((qh << 1) & 0x100u)]);
                            int64_t s0, s1, s2, s3;
                            memcpy(&s0, sign8_lut[(sg      ) & 0xFFu], 8);
                            memcpy(&s1, sign8_lut[(sg >>  8) & 0xFFu], 8);
                            memcpy(&s2, sign8_lut[(sg >> 16) & 0xFFu], 8);
                            memcpy(&s3, sign8_lut[(sg >> 24) & 0xFFu], 8);
                            const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                            for (int t = 0; t < m; ++t) {
                                __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                                __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                                acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                            }
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            const s8tc_stile_iq2_s* tiles = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_s& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t scb = st.sc[sub8][r];
                        const float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        const uint32_t qh = (uint32_t)st.qh[sub8][r];
                        const uint32_t sg = st.signs[sub8][r];
                        const uint32_t qv = st.q[sub8][r];
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2s_grid[((qv      ) & 0xFFu) | ((qh << 8) & 0x300u)],
                            (int64_t)h_iq2s_grid[((qv >>  8) & 0xFFu) | ((qh << 6) & 0x300u)],
                            (int64_t)h_iq2s_grid[((qv >> 16) & 0xFFu) | ((qh << 4) & 0x300u)],
                            (int64_t)h_iq2s_grid[((qv >> 24) & 0xFFu) | ((qh << 2) & 0x300u)]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, sign8_lut[(sg      ) & 0xFFu], 8);
                        memcpy(&s1, sign8_lut[(sg >>  8) & 0xFFu], 8);
                        memcpy(&s2, sign8_lut[(sg >> 16) & 0xFFu], 8);
                        memcpy(&s3, sign8_lut[(sg >> 24) & 0xFFu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            acc[t][r] = fmaf(fmaf((float)sumi1, ls1, (float)sumi0 * ls0), d_r[r] * dx[t], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            const s8tc_stile_iq2_xs* tiles = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int r = 0; r < 16; ++r) {
                        const uint8_t scb = st.sc[sub8][r];
                        const float ls0 = (0.5f + (float)(scb & 0x0Fu)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))    * 0.25f;
                        const uint64_t qv = st.q[sub8][r];
                        const uint32_t q0 = (uint32_t)(qv      ) & 0xFFFFu;
                        const uint32_t q1 = (uint32_t)(qv >> 16) & 0xFFFFu;
                        const uint32_t q2 = (uint32_t)(qv >> 32) & 0xFFFFu;
                        const uint32_t q3 = (uint32_t)(qv >> 48) & 0xFFFFu;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xs_grid[q0 & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q1 & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2 & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q3 & 0x1FFu]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(q0 >> 9) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(q1 >> 9) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(q2 >> 9) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(q3 >> 9) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            acc[t][r] = fmaf(fmaf((float)sumi1, ls1, (float)sumi0 * ls0), d_r[r] * dx[t], acc[t][r]);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            const s8tc_stile_iq2_xxs* tiles = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st0;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xxs& st = tiles[kbx];
                float d_r[16];
                for (int r = 0; r < 16; ++r) d_r[r] = h_fp16_to_f32(st.d[r]);
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    int blk_k = kbx * 8 + sub8;
                    __m256i xv[8];
                    float dx[8];
                    for (int t = 0; t < m; ++t) {
                        xv[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        dx[t] = xd_ptrs[t][blk_k];
                    }
                    for (int r = 0; r < 16; ++r) {
                        const uint32_t aux = st.aux[sub8][r];
                        const float dw = d_r[r] * (0.5f + (float)(aux >> 28)) * 0.25f;
                        const uint32_t qv = st.q[sub8][r];
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xxs_grid[(qv      ) & 0xFFu],
                            (int64_t)h_iq2xxs_grid[(qv >>  8) & 0xFFu],
                            (int64_t)h_iq2xxs_grid[(qv >> 16) & 0xFFu],
                            (int64_t)h_iq2xxs_grid[(qv >> 24) & 0xFFu]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(aux      ) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(aux >>  7) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(aux >> 14) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(aux >> 21) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xs  = _mm256_sign_epi8(xv[t], w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            acc[t][r] = fmaf((float)hsum_i32_avx2(p32), dw * dx[t], acc[t][r]);
                        }
                    }
                }
            }
        }
    }
#endif

#if defined(__x86_64__) || defined(_M_X64)
    static inline void h_prefetch_tile(const void* p, size_t bytes) {
        const char* c = reinterpret_cast<const char*>(p);
        for (size_t o = 0; o < bytes; o += 64) _mm_prefetch(c + o, _MM_HINT_T0);
    }
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,avx2,fma")))
#endif
    void stile_rows16_avx512(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
        if (gtype != GGML_TYPE_IQ3_S && gtype != GGML_TYPE_IQ2_S &&
            gtype != GGML_TYPE_IQ2_XS && gtype != GGML_TYPE_IQ2_XXS &&
            gtype != GGML_TYPE_IQ3_XXS && gtype != GGML_TYPE_IQ1_S &&
            gtype != GGML_TYPE_IQ1_M) {
            stile_rows16_avx2(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
            return;
        }
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        const __m256i zero256 = _mm256_setzero_si256();

        if (gtype == GGML_TYPE_IQ3_S) {
            const s8tc_stile_iq3_s* tiles = reinterpret_cast<const s8tc_stile_iq3_s*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512i bcast4 = _mm512_load_si512(reinterpret_cast<const void*>(shuf_bcast4));
            const __m512i bitbytes = _mm512_load_si512(reinterpret_cast<const void*>(sign_bit_byte));
            const __mmask64 k_byte0 = 0x1111111111111111ULL;
            const __m512 zerof = _mm512_setzero_ps();
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_s& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                const __m512 drv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.d[0])));
                const __m512i scv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.sc[0]));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qA = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][0]));
                    const __m512i qB = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][16]));
                    const __m128i qh16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&st.qh[sub8][0]));
                    const __m512i sgnv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.signs[sub8][0]));
                    __m512i wv0,wv1,wv2,wv3,wv4,wv5,wv6,wv7;
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[0])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 0))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv0 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[1])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 1))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv1 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[2])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 2))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv2 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[3])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 3))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv3 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[4])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 4))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv4 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[5])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 5))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv5 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[6])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 6))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv6 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3s_perm[7])); __m512i idx = _mm512_maskz_permutex2var_epi8(k_byte0, qA, pidx, qB); const __mmask16 qm = _mm_test_epi8_mask(qh16, _mm_set1_epi8((char)(1u << 7))); idx = _mm512_add_epi32(idx, _mm512_maskz_set1_epi32(qm, 0x100)); wv7 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3s_grid), 4); }
                    unsigned long long sm0,sm1,sm2,sm3,sm4,sm5,sm6,sm7;
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 0), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm0 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 4), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm1 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 8), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm2 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 12), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm3 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 16), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm4 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 20), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm5 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 24), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm6 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 28), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm7 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    const __m512i scf_i = _mm512_and_si512(
                        _mm512_srli_epi32(scv, sub8 * 4), _mm512_set1_epi32(0x0F));
                    const __m512 dwv = _mm512_mul_ps(drv,
                        _mm512_fmadd_ps(_mm512_set1_ps(2.0f), _mm512_cvtepi32_ps(scf_i), _mm512_set1_ps(1.0f)));
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dotv = zero512;
                        { __m512i xg = _mm512_set1_epi32((int)xw[0]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm0, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv0, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[1]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm1, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv1, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[2]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm2, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv2, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[3]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm3, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv3, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[4]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm4, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv4, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[5]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm5, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv5, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[6]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm6, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv6, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[7]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm7, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv7, xs); }
                        const __m512 sums = _mm512_cvtepi32_ps(dotv);
                        const __m512 sc = _mm512_mul_ps(dwv, _mm512_set1_ps(xd_ptrs[t][blk_k]));
                        accv[t] = _mm512_fmadd_ps(sums, sc, accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        } else if (gtype == GGML_TYPE_IQ2_S) {
            const s8tc_stile_iq2_s* tiles = reinterpret_cast<const s8tc_stile_iq2_s*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512 zerof = _mm512_setzero_ps();
            const __m512i bcast4 = _mm512_load_si512(reinterpret_cast<const void*>(shuf_bcast4));
            const __m512i bitbytes = _mm512_load_si512(reinterpret_cast<const void*>(sign_bit_byte));
            const __mmask64 k_byte0 = 0x1111111111111111ULL;
            const __m512i sel_lo = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            const __m512i sel_hi = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_s& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                const __m512 drv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.d[0])));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qz = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][0]));
                    const __m128i qh16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&st.qh[sub8][0]));
                    const __m512i qh32 = _mm512_cvtepu8_epi32(qh16);
                    const __m512i sgnv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.signs[sub8][0]));
                    __m512i wv0,wv1,wv2,wv3,wv4,wv5,wv6,wv7;
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq2s_perm[0])); __m512i idx = _mm512_maskz_permutexvar_epi8(k_byte0, pidx, qz); __m512i hi = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qh32, 0), _mm512_set1_epi32(3)), 8); idx = _mm512_add_epi32(idx, hi); const __m256i ilo = _mm512_castsi512_si256(idx); const __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); const __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2s_grid), 8); const __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2s_grid), 8); wv0 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv1 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq2s_perm[1])); __m512i idx = _mm512_maskz_permutexvar_epi8(k_byte0, pidx, qz); __m512i hi = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qh32, 2), _mm512_set1_epi32(3)), 8); idx = _mm512_add_epi32(idx, hi); const __m256i ilo = _mm512_castsi512_si256(idx); const __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); const __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2s_grid), 8); const __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2s_grid), 8); wv2 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv3 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq2s_perm[2])); __m512i idx = _mm512_maskz_permutexvar_epi8(k_byte0, pidx, qz); __m512i hi = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qh32, 4), _mm512_set1_epi32(3)), 8); idx = _mm512_add_epi32(idx, hi); const __m256i ilo = _mm512_castsi512_si256(idx); const __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); const __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2s_grid), 8); const __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2s_grid), 8); wv4 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv5 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq2s_perm[3])); __m512i idx = _mm512_maskz_permutexvar_epi8(k_byte0, pidx, qz); __m512i hi = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qh32, 6), _mm512_set1_epi32(3)), 8); idx = _mm512_add_epi32(idx, hi); const __m256i ilo = _mm512_castsi512_si256(idx); const __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); const __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2s_grid), 8); const __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2s_grid), 8); wv6 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv7 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    unsigned long long sm0,sm1,sm2,sm3,sm4,sm5,sm6,sm7;
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 0), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm0 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 4), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm1 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 8), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm2 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 12), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm3 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 16), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm4 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 20), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm5 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 24), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm6 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sgnv, 28), _mm512_set1_epi32(0x0F)); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm7 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    const __m128i scb8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&st.sc[sub8][0]));
                    const __m512i scv = _mm512_cvtepu8_epi32(scb8);
                    const __m512 ls0v = _mm512_mul_ps(_mm512_add_ps(_mm512_set1_ps(0.5f),
                        _mm512_cvtepi32_ps(_mm512_and_si512(scv, _mm512_set1_epi32(0x0F)))), _mm512_set1_ps(0.25f));
                    const __m512 ls1v = _mm512_mul_ps(_mm512_add_ps(_mm512_set1_ps(0.5f),
                        _mm512_cvtepi32_ps(_mm512_srli_epi32(scv, 4))), _mm512_set1_ps(0.25f));
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dot0 = zero512, dot1 = zero512;
                        { __m512i xg = _mm512_set1_epi32((int)xw[0]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm0, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv0, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[1]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm1, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv1, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[2]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm2, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv2, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[3]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm3, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv3, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[4]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm4, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv4, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[5]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm5, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv5, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[6]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm6, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv6, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[7]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm7, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv7, xs); }
                        const __m512 s0 = _mm512_cvtepi32_ps(dot0);
                        const __m512 s1 = _mm512_cvtepi32_ps(dot1);
                        const __m512 inner = _mm512_fmadd_ps(s1, ls1v, _mm512_mul_ps(s0, ls0v));
                        const __m512 sc = _mm512_mul_ps(drv, _mm512_set1_ps(xd_ptrs[t][blk_k]));
                        accv[t] = _mm512_fmadd_ps(inner, sc, accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            const s8tc_stile_iq2_xs* tiles = reinterpret_cast<const s8tc_stile_iq2_xs*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512 zerof = _mm512_setzero_ps();
            const __m512i bcast4 = _mm512_load_si512(reinterpret_cast<const void*>(shuf_bcast4));
            const __m512i bitbytes = _mm512_load_si512(reinterpret_cast<const void*>(sign_bit_byte));
            const __m512i m7f = _mm512_set1_epi32(0x7F);
            const __m512i m1ff = _mm512_set1_epi64(0x1FF);
            const __m512i m0f = _mm512_set1_epi32(0x0F);
            const __m512i sel_lo = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            const __m512i sel_hi = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xs& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                const __m512 drv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.d[0])));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qlo = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][0]));
                    const __m512i qhi = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][8]));
                    __m512i wv0,wv1,wv2,wv3,wv4,wv5,wv6,wv7;
                    __m512i sg = zero512;
                    { __m512i vlo = _mm512_and_si512(_mm512_srli_epi64(qlo, 0), m1ff); __m512i vhi = _mm512_and_si512(_mm512_srli_epi64(qhi, 0), m1ff); __m256i ilo = _mm512_cvtepi64_epi32(vlo); __m256i ihi = _mm512_cvtepi64_epi32(vhi); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); wv0 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv1 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); __m256i slo = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qlo, 9), m7f)); __m256i shi = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qhi, 9), m7f)); __m512i sidx = _mm512_inserti64x4(_mm512_castsi256_si512(slo), shi, 1); __m512i sv = _mm512_i32gather_epi32(sidx, reinterpret_cast<const int*>(sign_lut32), 4); sg = _mm512_or_si512(sg, _mm512_slli_epi32(sv, 0)); }
                    { __m512i vlo = _mm512_and_si512(_mm512_srli_epi64(qlo, 16), m1ff); __m512i vhi = _mm512_and_si512(_mm512_srli_epi64(qhi, 16), m1ff); __m256i ilo = _mm512_cvtepi64_epi32(vlo); __m256i ihi = _mm512_cvtepi64_epi32(vhi); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); wv2 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv3 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); __m256i slo = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qlo, 25), m7f)); __m256i shi = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qhi, 25), m7f)); __m512i sidx = _mm512_inserti64x4(_mm512_castsi256_si512(slo), shi, 1); __m512i sv = _mm512_i32gather_epi32(sidx, reinterpret_cast<const int*>(sign_lut32), 4); sg = _mm512_or_si512(sg, _mm512_slli_epi32(sv, 8)); }
                    { __m512i vlo = _mm512_and_si512(_mm512_srli_epi64(qlo, 32), m1ff); __m512i vhi = _mm512_and_si512(_mm512_srli_epi64(qhi, 32), m1ff); __m256i ilo = _mm512_cvtepi64_epi32(vlo); __m256i ihi = _mm512_cvtepi64_epi32(vhi); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); wv4 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv5 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); __m256i slo = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qlo, 41), m7f)); __m256i shi = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qhi, 41), m7f)); __m512i sidx = _mm512_inserti64x4(_mm512_castsi256_si512(slo), shi, 1); __m512i sv = _mm512_i32gather_epi32(sidx, reinterpret_cast<const int*>(sign_lut32), 4); sg = _mm512_or_si512(sg, _mm512_slli_epi32(sv, 16)); }
                    { __m512i vlo = _mm512_and_si512(_mm512_srli_epi64(qlo, 48), m1ff); __m512i vhi = _mm512_and_si512(_mm512_srli_epi64(qhi, 48), m1ff); __m256i ilo = _mm512_cvtepi64_epi32(vlo); __m256i ihi = _mm512_cvtepi64_epi32(vhi); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xs_grid), 8); wv6 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv7 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); __m256i slo = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qlo, 57), m7f)); __m256i shi = _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srli_epi64(qhi, 57), m7f)); __m512i sidx = _mm512_inserti64x4(_mm512_castsi256_si512(slo), shi, 1); __m512i sv = _mm512_i32gather_epi32(sidx, reinterpret_cast<const int*>(sign_lut32), 4); sg = _mm512_or_si512(sg, _mm512_slli_epi32(sv, 24)); }
                    unsigned long long sm0,sm1,sm2,sm3,sm4,sm5,sm6,sm7;
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 0), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm0 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 4), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm1 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 8), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm2 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 12), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm3 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 16), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm4 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 20), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm5 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 24), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm6 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 28), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm7 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    const __m128i scb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&st.sc[sub8][0]));
                    const __m512i scv = _mm512_cvtepu8_epi32(scb);
                    const __m512 ls0v = _mm512_mul_ps(_mm512_add_ps(_mm512_set1_ps(0.5f),
                        _mm512_cvtepi32_ps(_mm512_and_si512(scv, m0f))), _mm512_set1_ps(0.25f));
                    const __m512 ls1v = _mm512_mul_ps(_mm512_add_ps(_mm512_set1_ps(0.5f),
                        _mm512_cvtepi32_ps(_mm512_srli_epi32(scv, 4))), _mm512_set1_ps(0.25f));
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dot0 = zero512, dot1 = zero512;
                        { __m512i xg = _mm512_set1_epi32((int)xw[0]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm0, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv0, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[1]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm1, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv1, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[2]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm2, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv2, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[3]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm3, zero512, xg); dot0 = _mm512_dpbusd_epi32(dot0, wv3, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[4]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm4, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv4, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[5]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm5, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv5, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[6]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm6, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv6, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[7]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm7, zero512, xg); dot1 = _mm512_dpbusd_epi32(dot1, wv7, xs); }
                        const __m512 inner = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(dot1), ls1v,
                            _mm512_mul_ps(_mm512_cvtepi32_ps(dot0), ls0v));
                        const __m512 sc = _mm512_mul_ps(drv, _mm512_set1_ps(xd_ptrs[t][blk_k]));
                        accv[t] = _mm512_fmadd_ps(inner, sc, accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            const s8tc_stile_iq2_xxs* tiles = reinterpret_cast<const s8tc_stile_iq2_xxs*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512 zerof = _mm512_setzero_ps();
            const __m512i bcast4 = _mm512_load_si512(reinterpret_cast<const void*>(shuf_bcast4));
            const __m512i bitbytes = _mm512_load_si512(reinterpret_cast<const void*>(sign_bit_byte));
            const __m512i m7f = _mm512_set1_epi32(0x7F);
            const __m512i m0f = _mm512_set1_epi32(0x0F);
            const __m512i sel_lo = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            const __m512i sel_hi = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq2_xxs& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                const __m512 drv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.d[0])));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][0]));
                    __m512i wv0,wv1,wv2,wv3,wv4,wv5,wv6,wv7;
                    { __m512i idx = _mm512_and_si512(_mm512_srli_epi32(qv, 0), _mm512_set1_epi32(0xFF)); __m256i ilo = _mm512_castsi512_si256(idx); __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); wv0 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv1 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    { __m512i idx = _mm512_and_si512(_mm512_srli_epi32(qv, 8), _mm512_set1_epi32(0xFF)); __m256i ilo = _mm512_castsi512_si256(idx); __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); wv2 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv3 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    { __m512i idx = _mm512_and_si512(_mm512_srli_epi32(qv, 16), _mm512_set1_epi32(0xFF)); __m256i ilo = _mm512_castsi512_si256(idx); __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); wv4 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv5 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }
                    { __m512i idx = _mm512_and_si512(_mm512_srli_epi32(qv, 24), _mm512_set1_epi32(0xFF)); __m256i ilo = _mm512_castsi512_si256(idx); __m256i ihi = _mm512_extracti64x4_epi64(idx, 1); __m512i glo = _mm512_i32gather_epi64(ilo, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); __m512i ghi = _mm512_i32gather_epi64(ihi, reinterpret_cast<const long long*>(h_iq2xxs_grid), 8); wv6 = _mm512_permutex2var_epi32(glo, sel_lo, ghi); wv7 = _mm512_permutex2var_epi32(glo, sel_hi, ghi); }

                    const __m512i auxv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.aux[sub8][0]));
                    __m512i sg = _mm512_i32gather_epi32(_mm512_and_si512(auxv, m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    __m512i s1 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(auxv, 7), m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    __m512i s2 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(auxv, 14), m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    __m512i s3 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(auxv, 21), m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    sg = _mm512_or_si512(sg, _mm512_slli_epi32(s1, 8));
                    sg = _mm512_or_si512(sg, _mm512_slli_epi32(s2, 16));
                    sg = _mm512_or_si512(sg, _mm512_slli_epi32(s3, 24));
                    unsigned long long sm0,sm1,sm2,sm3,sm4,sm5,sm6,sm7;
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 0), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm0 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 4), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm1 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 8), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm2 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 12), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm3 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 16), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm4 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 20), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm5 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 24), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm6 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 28), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm7 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    const __m512 scv = _mm512_add_ps(_mm512_set1_ps(0.5f),
                        _mm512_cvtepi32_ps(_mm512_srli_epi32(auxv, 28)));
                    const __m512 dwv = _mm512_mul_ps(_mm512_mul_ps(drv, scv), _mm512_set1_ps(0.25f));
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dotv = zero512;
                        { __m512i xg = _mm512_set1_epi32((int)xw[0]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm0, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv0, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[1]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm1, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv1, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[2]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm2, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv2, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[3]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm3, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv3, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[4]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm4, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv4, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[5]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm5, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv5, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[6]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm6, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv6, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[7]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm7, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv7, xs); }
                        const __m512 sc = _mm512_mul_ps(dwv, _mm512_set1_ps(xd_ptrs[t][blk_k]));
                        accv[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dotv), sc, accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        } else if (gtype == GGML_TYPE_IQ1_S) {
            const s8tc_stile_iq1_s* tiles = reinterpret_cast<const s8tc_stile_iq1_s*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512 zerof = _mm512_setzero_ps();
            const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
            const __m512i c7 = _mm512_set1_epi32(0x07070707);
            const __m512i c9 = _mm512_set1_epi32(0x09090909);
            const __m512i m_hi = _mm512_set1_epi32(0x8000);
            const __m512i m_ff = _mm512_set1_epi32(0xFF);
            const __m512i m7 = _mm512_set1_epi32(7);
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq1_s& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                const __m512 drv = _mm512_mul_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.d[0]))),
                    _mm512_set1_ps(0.125f));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qhv = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.qh[sub8][0])));
                    const __m512i qsv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.qs[sub8][0]));
                    const __m512i scv = _mm512_and_si512(_mm512_srli_epi32(qhv, 12), m7);
                    const __m512 scalev = _mm512_add_ps(
                        _mm512_mul_ps(_mm512_cvtepi32_ps(scv), _mm512_set1_ps(2.0f)),
                        _mm512_set1_ps(1.0f));
                    const __m512 dwv = _mm512_mul_ps(drv, scalev);
                    const __mmask16 dm = _mm512_test_epi32_mask(qhv, m_hi);
                    const __m512i dvec = _mm512_mask_blend_epi32(dm, c7, c9);
                    __m512i wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7;
                    unsigned long long nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7;
                    #define IQ1_DEC_L(L, WVLO, WVHI, NMLO, NMHI) do { \
                        const __m512i idx = _mm512_or_si512( \
                            _mm512_and_si512(_mm512_srli_epi32(qsv, 8 * (L)), m_ff), \
                            _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(qhv, 3 * (L)), m7), 8)); \
                        const __m512i g = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq1s_grid_gpu), 4); \
                        const __m512i nlo = _mm512_and_si512(g, m0f); \
                        const __m512i wlo = _mm512_sub_epi8(_mm512_slli_epi32(nlo, 3), dvec); \
                        NMLO = (unsigned long long)_mm512_movepi8_mask(wlo); \
                        WVLO = _mm512_abs_epi8(wlo); \
                        const __m512i nhi = _mm512_and_si512(_mm512_srli_epi32(g, 4), m0f); \
                        const __m512i whi = _mm512_sub_epi8(_mm512_slli_epi32(nhi, 3), dvec); \
                        NMHI = (unsigned long long)_mm512_movepi8_mask(whi); \
                        WVHI = _mm512_abs_epi8(whi); \
                    } while (0)
                    IQ1_DEC_L(0, wv0, wv1, nm0, nm1);
                    IQ1_DEC_L(1, wv2, wv3, nm2, nm3);
                    IQ1_DEC_L(2, wv4, wv5, nm4, nm5);
                    IQ1_DEC_L(3, wv6, wv7, nm6, nm7);
                    #undef IQ1_DEC_L
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dotv = zero512;
                        #define IQ1_DOT(J, WV, NM) do { \
                            const __m512i xg = _mm512_set1_epi32((int)xw[J]); \
                            const __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)(NM), zero512, xg); \
                            dotv = _mm512_dpbusd_epi32(dotv, (WV), xs); \
                        } while (0)
                        IQ1_DOT(0, wv0, nm0); IQ1_DOT(1, wv1, nm1);
                        IQ1_DOT(2, wv2, nm2); IQ1_DOT(3, wv3, nm3);
                        IQ1_DOT(4, wv4, nm4); IQ1_DOT(5, wv5, nm5);
                        IQ1_DOT(6, wv6, nm6); IQ1_DOT(7, wv7, nm7);
                        #undef IQ1_DOT
                        const __m512 sc = _mm512_mul_ps(dwv, _mm512_set1_ps(xd_ptrs[t][blk_k]));
                        accv[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dotv), sc, accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        } else if (gtype == GGML_TYPE_IQ1_M) {
            const s8tc_stile_iq1_m* tiles = reinterpret_cast<const s8tc_stile_iq1_m*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512 zerof = _mm512_setzero_ps();
            const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
            const __m512i c7 = _mm512_set1_epi32(0x07070707);
            const __m512i c9 = _mm512_set1_epi32(0x09090909);
            const __m512i m_ff = _mm512_set1_epi32(0xFF);
            const __m512i m7 = _mm512_set1_epi32(7);
            const __m512i m8 = _mm512_set1_epi32(8);
            const __m512i mf = _mm512_set1_epi32(0xF);
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq1_m& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                __m512i s0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.sc[0][0])));
                __m512i s1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.sc[1][0])));
                __m512i s2 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.sc[2][0])));
                __m512i s3 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.sc[3][0])));
                const __m512i du = _mm512_or_si512(
                    _mm512_or_si512(_mm512_srli_epi32(s0, 12),
                                    _mm512_and_si512(_mm512_srli_epi32(s1, 8), _mm512_set1_epi32(0xF0))),
                    _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(s2, 4), _mm512_set1_epi32(0xF00)),
                                    _mm512_and_si512(s3, _mm512_set1_epi32(0xF000))));
                const __m512 dbv = _mm512_mul_ps(
                    _mm512_cvtph_ps(_mm512_cvtepi32_epi16(du)), _mm512_set1_ps(0.125f));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qhv = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.qh[sub8][0])));
                    const __m512i qsv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.qs[sub8][0]));
                    __m512i scraw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.sc[sub8 >> 1][0])));
                    if (sub8 & 1) scraw = _mm512_srli_epi32(scraw, 6);
                    const __m512i sc0 = _mm512_and_si512(scraw, m7);
                    const __m512i sc1 = _mm512_and_si512(_mm512_srli_epi32(scraw, 3), m7);
                    const __m512 dw0v = _mm512_mul_ps(dbv, _mm512_add_ps(
                        _mm512_mul_ps(_mm512_cvtepi32_ps(sc0), _mm512_set1_ps(2.0f)),
                        _mm512_set1_ps(1.0f)));
                    const __m512 dw1v = _mm512_mul_ps(dbv, _mm512_add_ps(
                        _mm512_mul_ps(_mm512_cvtepi32_ps(sc1), _mm512_set1_ps(2.0f)),
                        _mm512_set1_ps(1.0f)));
                    __m512i wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7;
                    unsigned long long nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7;
                    #define IQ1M_DEC_L(L, WVLO, WVHI, NMLO, NMHI) do { \
                        const __m512i nibv = _mm512_and_si512(_mm512_srli_epi32(qhv, 4 * (L)), mf); \
                        const __m512i idx = _mm512_or_si512( \
                            _mm512_and_si512(_mm512_srli_epi32(qsv, 8 * (L)), m_ff), \
                            _mm512_slli_epi32(_mm512_and_si512(nibv, m7), 8)); \
                        const __m512i g = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq1s_grid_gpu), 4); \
                        const __m512i dvec = _mm512_mask_blend_epi32(_mm512_test_epi32_mask(nibv, m8), c7, c9); \
                        const __m512i nlo = _mm512_and_si512(g, m0f); \
                        const __m512i wlo = _mm512_sub_epi8(_mm512_slli_epi32(nlo, 3), dvec); \
                        NMLO = (unsigned long long)_mm512_movepi8_mask(wlo); \
                        WVLO = _mm512_abs_epi8(wlo); \
                        const __m512i nhi = _mm512_and_si512(_mm512_srli_epi32(g, 4), m0f); \
                        const __m512i whi = _mm512_sub_epi8(_mm512_slli_epi32(nhi, 3), dvec); \
                        NMHI = (unsigned long long)_mm512_movepi8_mask(whi); \
                        WVHI = _mm512_abs_epi8(whi); \
                    } while (0)
                    IQ1M_DEC_L(0, wv0, wv1, nm0, nm1);
                    IQ1M_DEC_L(1, wv2, wv3, nm2, nm3);
                    IQ1M_DEC_L(2, wv4, wv5, nm4, nm5);
                    IQ1M_DEC_L(3, wv6, wv7, nm6, nm7);
                    #undef IQ1M_DEC_L
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dotA = zero512, dotB = zero512;
                        #define IQ1M_DOT(J, WV, NM, ACC) do { \
                            const __m512i xg = _mm512_set1_epi32((int)xw[J]); \
                            const __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)(NM), zero512, xg); \
                            ACC = _mm512_dpbusd_epi32(ACC, (WV), xs); \
                        } while (0)
                        IQ1M_DOT(0, wv0, nm0, dotA); IQ1M_DOT(1, wv1, nm1, dotA);
                        IQ1M_DOT(2, wv2, nm2, dotA); IQ1M_DOT(3, wv3, nm3, dotA);
                        IQ1M_DOT(4, wv4, nm4, dotB); IQ1M_DOT(5, wv5, nm5, dotB);
                        IQ1M_DOT(6, wv6, nm6, dotB); IQ1M_DOT(7, wv7, nm7, dotB);
                        #undef IQ1M_DOT
                        const __m512 inner = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(dotB), dw1v,
                            _mm512_mul_ps(_mm512_cvtepi32_ps(dotA), dw0v));
                        accv[t] = _mm512_fmadd_ps(inner, _mm512_set1_ps(xd_ptrs[t][blk_k]), accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        } else { // GGML_TYPE_IQ3_XXS
            const s8tc_stile_iq3_xxs* tiles = reinterpret_cast<const s8tc_stile_iq3_xxs*>(base) + st0;
        if (kbx_beg < kbx_end) {
            h_prefetch_tile(&tiles[kbx_beg], sizeof(tiles[0]));
            if (kbx_beg + 1 < kbx_end) h_prefetch_tile(&tiles[kbx_beg + 1], sizeof(tiles[0]));
        }
            const __m512i zero512 = _mm512_setzero_si512();
            const __m512 zerof = _mm512_setzero_ps();
            const __m512i bcast4 = _mm512_load_si512(reinterpret_cast<const void*>(shuf_bcast4));
            const __m512i bitbytes = _mm512_load_si512(reinterpret_cast<const void*>(sign_bit_byte));
            const __m512i m7f = _mm512_set1_epi32(0x7F);
            const __m512i m0f = _mm512_set1_epi32(0x0F);
            __m512 accv[8];
            for (int t = 0; t < m; ++t) accv[t] = zerof;
            for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                const s8tc_stile_iq3_xxs& st = tiles[kbx];
                if (kbx + 2 < kbx_end) h_prefetch_tile(&tiles[kbx + 2], sizeof(tiles[0]));
                const __m512 drv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&st.d[0])));
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = kbx * 8 + sub8;
                    const __m512i qlo = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][0]));
                    const __m512i qhi = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.q[sub8][16]));
                    __m512i wv0,wv1,wv2,wv3,wv4,wv5,wv6,wv7;
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[0])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv0 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[1])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv1 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[2])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv2 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[3])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv3 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[4])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv4 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[5])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv5 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[6])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv6 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }
                    { const __m512i pidx = _mm512_load_si512(reinterpret_cast<const void*>(iq3xxs_perm[7])); __m512i b16 = _mm512_maskz_permutex2var_epi8(0xFFFFu, qlo, pidx, qhi); __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(b16)); wv7 = _mm512_i32gather_epi32(idx, reinterpret_cast<const int*>(h_iq3xxs_grid), 4); }

                    const __m512i auxv = _mm512_loadu_si512(reinterpret_cast<const void*>(&st.aux[sub8][0]));
                    __m512i sg = _mm512_i32gather_epi32(_mm512_and_si512(auxv, m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    __m512i s1 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(auxv, 7), m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    __m512i s2 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(auxv, 14), m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    __m512i s3 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(auxv, 21), m7f), reinterpret_cast<const int*>(sign_lut32), 4);
                    sg = _mm512_or_si512(sg, _mm512_slli_epi32(s1, 8));
                    sg = _mm512_or_si512(sg, _mm512_slli_epi32(s2, 16));
                    sg = _mm512_or_si512(sg, _mm512_slli_epi32(s3, 24));
                    unsigned long long sm0,sm1,sm2,sm3,sm4,sm5,sm6,sm7;
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 0), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm0 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 4), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm1 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 8), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm2 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 12), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm3 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 16), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm4 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 20), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm5 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 24), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm6 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    { __m512i nib = _mm512_and_si512(_mm512_srli_epi32(sg, 28), m0f); __m512i nb = _mm512_shuffle_epi8(nib, bcast4); sm7 = (unsigned long long)_mm512_test_epi8_mask(nb, bitbytes); }
                    const __m512 scv = _mm512_add_ps(_mm512_set1_ps(0.5f),
                        _mm512_cvtepi32_ps(_mm512_srli_epi32(auxv, 28)));
                    const __m512 dwv = _mm512_mul_ps(_mm512_mul_ps(drv, scv), _mm512_set1_ps(0.5f));
                    for (int t = 0; t < m; ++t) {
                        const uint32_t* xw = reinterpret_cast<const uint32_t*>(x_ptrs[t][blk_k].qs);
                        __m512i dotv = zero512;
                        { __m512i xg = _mm512_set1_epi32((int)xw[0]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm0, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv0, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[1]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm1, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv1, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[2]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm2, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv2, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[3]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm3, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv3, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[4]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm4, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv4, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[5]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm5, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv5, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[6]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm6, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv6, xs); }
                        { __m512i xg = _mm512_set1_epi32((int)xw[7]); __m512i xs = _mm512_mask_sub_epi8(xg, (__mmask64)sm7, zero512, xg); dotv = _mm512_dpbusd_epi32(dotv, wv7, xs); }
                        const __m512 sc = _mm512_mul_ps(dwv, _mm512_set1_ps(xd_ptrs[t][blk_k]));
                        accv[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dotv), sc, accv[t]);
                    }
                }
            }
            for (int t = 0; t < m; ++t)
                _mm512_storeu_ps(&acc[t][0], accv[t]);
        }
    }
#endif

    void stile_rows16(
        uint32_t gtype, const uint8_t* base, int st0, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs,
        float acc[8][16]
    ) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx512 && (gtype == GGML_TYPE_IQ1_S || gtype == GGML_TYPE_IQ1_M ||
                           gtype == GGML_TYPE_IQ3_S || gtype == GGML_TYPE_IQ2_S ||
                           gtype == GGML_TYPE_IQ3_XXS || gtype == GGML_TYPE_IQ2_XXS ||
                           gtype == GGML_TYPE_IQ2_XS)) {
            stile_rows16_avx512(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
            return;
        }
        if (gtype == GGML_TYPE_IQ1_S || gtype == GGML_TYPE_IQ1_M) {
            stile_rows16_scalar(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
            return;
        }
        if (use_avx2) {
            stile_rows16_avx2(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
            return;
        }
#endif
        stile_rows16_scalar(gtype, base, st0, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, xs_ptrs, acc);
    }

    // ========================================================================
    // Raw GGML IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S 16-row kernels
    // Exact bit-for-bit match to csrc/ggml_iq_common.cuh dot256_sub8_*!
    // ========================================================================
    void raw_rows16_scalar(
        uint32_t gtype, const uint8_t* base, int row0, size_t row_bytes, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs,
        float acc[8][16]
    ) const {
        for (int t = 0; t < m; ++t)
            for (int r = 0; r < 16; ++r) acc[t][r] = 0.0f;

        if (gtype == GGML_TYPE_IQ3_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq3_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all    = bp + 2;
                    const uint8_t* qh_all    = bp + 2 + 64;
                    const uint8_t* signs_all = bp + 2 + 64 + 8;
                    const uint8_t* sc_all    = bp + 2 + 64 + 8 + 32;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* qs = qs_all + sub8 * 8;
                        const int qh = qh_all[sub8];
                        const uint8_t* sg = signs_all + sub8 * 4;
                        const float dw = db * (float)(1 + 2 * ((sc_all[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint32_t g0 = h_iq3s_grid[qs[2*l + 0] | ((qh << (8 - 2*l)) & 0x100)];
                            uint32_t g1 = h_iq3s_grid[qs[2*l + 1] | ((qh << (7 - 2*l)) & 0x100)];
                            const int8_t* s8 = sign8_lut[sg[l]];
                            for (int k = 0; k < 4; ++k) {
                                w[8*l + k]     = (int8_t)((int)((g0 >> (8*k)) & 0xFFu) * (int)s8[k]);
                                w[8*l + 4 + k] = (int8_t)((int)((g1 >> (8*k)) & 0xFFu) * (int)s8[4 + k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumi = 0;
                            for (int k = 0; k < 32; ++k) sumi += (int)w[k] * (int)xq[k];
                            acc[t][r] += dw * xd_ptrs[t][blk_k] * (float)sumi;
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq2_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all    = bp + 2;
                    const uint8_t* signs_all = bp + 2 + 32;
                    const uint8_t* qh_all    = bp + 2 + 64;
                    const uint8_t* sc_all    = bp + 2 + 64 + 8;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* qs = qs_all + sub8 * 4;
                        const uint8_t* sg = signs_all + sub8 * 4;
                        const int qh = qh_all[sub8];
                        const float ls0 = (0.5f + (float)(sc_all[sub8] & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(sc_all[sub8] >> 4))   * 0.25f;
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint64_t g64 = h_iq2s_grid[qs[l] | ((qh << (8 - 2*l)) & 0x300)];
                            const int8_t* s8 = sign8_lut[sg[l]];
                            for (int k = 0; k < 8; ++k) {
                                w[8*l + k] = (int8_t)((int)((g64 >> (8*k)) & 0xFFu) * (int)s8[k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int)w[k] * (int)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int)w[k] * (int)xq[k];
                            acc[t][r] += db * xd_ptrs[t][blk_k] * ((float)s0 * ls0 + (float)s1 * ls1);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq2_xs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all = bp + 2;
                    const uint8_t* sc_all = bp + 2 + 64;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        uint16_t q2[4];
                        memcpy(q2, qs_all + sub8 * 8, 8);
                        const float ls0 = (0.5f + (float)(sc_all[sub8] & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(sc_all[sub8] >> 4))   * 0.25f;
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint64_t g64 = h_iq2xs_grid[q2[l] & 0x1FFu];
                            const int8_t* s8 = ksigns_lut[(q2[l] >> 9) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                w[8*l + k] = (int8_t)((int)((g64 >> (8*k)) & 0xFFu) * (int)s8[k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int s0 = 0, s1 = 0;
                            for (int k = 0; k < 16; ++k) s0 += (int)w[k] * (int)xq[k];
                            for (int k = 16; k < 32; ++k) s1 += (int)w[k] * (int)xq[k];
                            acc[t][r] += db * xd_ptrs[t][blk_k] * ((float)s0 * ls0 + (float)s1 * ls1);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq2_xxs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all = bp + 2;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* p = qs_all + sub8 * 8;
                        uint32_t aux32; memcpy(&aux32, p + 4, 4);
                        const float dw = db * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                        int8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            uint64_t g64 = h_iq2xxs_grid[p[l]];
                            const int8_t* s8 = ksigns_lut[(aux32 >> (7 * l)) & 0x7Fu];
                            for (int k = 0; k < 8; ++k) {
                                w[8*l + k] = (int8_t)((int)((g64 >> (8*k)) & 0xFFu) * (int)s8[k]);
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumi = 0;
                            for (int k = 0; k < 32; ++k) sumi += (int)w[k] * (int)xq[k];
                            acc[t][r] += dw * xd_ptrs[t][blk_k] * (float)sumi;
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_M) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq1_m);
                    const uint8_t* qs_all = bp;
                    const uint8_t* qh_all = bp + 32;
                    uint16_t sc[4]; memcpy(sc, bp + 48, 8);
                    uint16_t d_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    half dh; memcpy(&dh, &d_u16, 2);
                    const float db = h_fp16_to_f32(dh);
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const uint8_t* qs = qs_all + sub8 * 4;
                        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
                        const float sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
                        const float sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
                        uint8_t w[32];
                        float delta[4];
                        for (int l = 0; l < 4; ++l) {
                            int qhl = qh_all[2 * sub8 + (l >> 1)] >> (4 * (l & 1));
                            uint32_t grid = h_iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
                            delta[l] = (qhl & 0x08) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                            for (int k = 0; k < 4; ++k) {
                                uint8_t gb = (uint8_t)((grid >> (8*k)) & 0xFFu);
                                w[8*l + k]     = gb & 0x0Fu;
                                w[8*l + 4 + k] = gb >> 4;
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumi0 = 0, sumi1 = 0;
                            float sumf0 = 0.0f, sumf1 = 0.0f;
                            for (int l = 0; l < 4; ++l) {
                                int sumy = 0, si = 0;
                                for (int k = 0; k < 8; ++k) {
                                    int xv = (int)xq[8*l + k];
                                    sumy += xv;
                                    si += (int)w[8*l + k] * xv;
                                }
                                if (l < 2) { sumi0 += si; sumf0 += delta[l] * (float)sumy; }
                                else       { sumi1 += si; sumf1 += delta[l] * (float)sumy; }
                            }
                            acc[t][r] += xd_ptrs[t][blk_k] * (((float)sumi0 + sumf0) * sc0 + ((float)sumi1 + sumf1) * sc1);
                        }
                    }
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                for (int kbx = kbx_beg; kbx < kbx_end; ++kbx) {
                    const uint8_t* bp = rp + (size_t)kbx * sizeof(block_iq1_s);
                    half dh; memcpy(&dh, bp, sizeof(half));
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all = bp + 2;
                    const uint8_t* qh_all = bp + 34;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        uint16_t qh16; memcpy(&qh16, qh_all + sub8 * 2, 2);
                        const float sc = db * (float)(2 * ((qh16 >> 12) & 7) + 1);
                        const float delta = (qh16 & 0x8000) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
                        uint8_t w[32];
                        for (int l = 0; l < 4; ++l) {
                            const int qhl = qh16 >> (3 * l);
                            uint32_t grid = h_iq1s_grid_gpu[qs_all[sub8 * 4 + l] | ((qhl & 0x07) << 8)];
                            for (int k = 0; k < 4; ++k) {
                                uint8_t gb = (uint8_t)((grid >> (8 * k)) & 0xFFu);
                                w[8 * l + k]     = gb & 0x0Fu;
                                w[8 * l + 4 + k] = gb >> 4;
                            }
                        }
                        const int blk_k = kbx * 8 + sub8;
                        for (int t = 0; t < m; ++t) {
                            const int8_t* xq = x_ptrs[t][blk_k].qs;
                            int sumy = 0, sumi = 0;
                            for (int k = 0; k < 32; ++k) {
                                int xv = (int)xq[k];
                                sumy += xv;
                                sumi += (int)w[k] * xv;
                            }
                            acc[t][r] += xd_ptrs[t][blk_k] * (((float)sumi + delta * (float)sumy) * sc);
                        }
                    }
                }
            }
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((target("avx2,fma")))
#endif
    void raw_rows16_avx2(
        uint32_t gtype, const uint8_t* base, int row0, size_t row_bytes, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs,
        float acc[8][16]
    ) const {
        // Sequential row-outer streaming + exact 0-ULP GPU butterfly summation (matches dot256_sub8_* bit-for-bit!)
        const int n_kbx = kbx_end - kbx_beg; // 8 for Gate/Up, 2 for Down
        const __m256i ones16 = _mm256_set1_epi16(1);

        if (gtype == GGML_TYPE_IQ3_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq3_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* qs = bp + 2 + sub8 * 8;
                        const int qh = bp[66 + sub8];
                        const uint8_t* sg = bp + 74 + sub8 * 4;
                        const float dw = db * (float)(1 + 2 * ((bp[106 + (sub8 >> 1)] >> ((sub8 & 1) << 2)) & 0x0F));
                        const __m256i w_u8 = _mm256_setr_epi32(
                            (int)h_iq3s_grid[qs[0] | ((qh << 8) & 0x100)],
                            (int)h_iq3s_grid[qs[1] | ((qh << 7) & 0x100)],
                            (int)h_iq3s_grid[qs[2] | ((qh << 6) & 0x100)],
                            (int)h_iq3s_grid[qs[3] | ((qh << 5) & 0x100)],
                            (int)h_iq3s_grid[qs[4] | ((qh << 4) & 0x100)],
                            (int)h_iq3s_grid[qs[5] | ((qh << 3) & 0x100)],
                            (int)h_iq3s_grid[qs[6] | ((qh << 2) & 0x100)],
                            (int)h_iq3s_grid[qs[7] | ((qh << 1) & 0x100)]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, sign8_lut[sg[0]], 8);
                        memcpy(&s1, sign8_lut[sg[1]], 8);
                        memcpy(&s2, sign8_lut[sg[2]], 8);
                        memcpy(&s3, sign8_lut[sg[3]], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            float term = (dw * xd_ptrs[t][blk_k]);
                            float si   = (float)hsum_i32_avx2(p32);
                            lv[t][lane] = (kbx < 4) ? (term * si) : fmaf(term, si, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_S) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq2_s);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* qs = bp + 2 + sub8 * 4;
                        const uint8_t* sg = bp + 34 + sub8 * 4;
                        const int qh      = bp[66 + sub8];
                        const uint8_t scb = bp[74 + sub8];
                        const float ls0 = (0.5f + (float)(scb & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))   * 0.25f;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2s_grid[qs[0] | ((qh << 8) & 0x300)],
                            (int64_t)h_iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                            (int64_t)h_iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                            (int64_t)h_iq2s_grid[qs[3] | ((qh << 2) & 0x300)]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, sign8_lut[sg[0]], 8);
                        memcpy(&s1, sign8_lut[sg[1]], 8);
                        memcpy(&s2, sign8_lut[sg[2]], 8);
                        memcpy(&s3, sign8_lut[sg[3]], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float inner = fmaf((float)sumi1, ls1, (float)sumi0 * ls0);
                            float sc    = db * xd_ptrs[t][blk_k];
                            lv[t][lane] = (kbx < 4) ? (sc * inner) : fmaf(sc, inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq2_xs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        uint16_t q2[4]; memcpy(q2, bp + 2 + sub8 * 8, 8);
                        const uint8_t scb = bp[66 + sub8];
                        const float ls0 = (0.5f + (float)(scb & 0x0F)) * 0.25f;
                        const float ls1 = (0.5f + (float)(scb >> 4))   * 0.25f;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xs_grid[q2[0] & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2[1] & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2[2] & 0x1FFu],
                            (int64_t)h_iq2xs_grid[q2[3] & 0x1FFu]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(q2[0] >> 9) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(q2[1] >> 9) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(q2[2] >> 9) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(q2[3] >> 9) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float inner = fmaf((float)sumi1, ls1, (float)sumi0 * ls0);
                            float sc    = db * xd_ptrs[t][blk_k];
                            lv[t][lane] = (kbx < 4) ? (sc * inner) : fmaf(sc, inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ2_XXS) {
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq2_xxs);
                    half dh; memcpy(&dh, bp, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* p = bp + 2 + sub8 * 8;
                        uint32_t aux32; memcpy(&aux32, p + 4, 4);
                        const float dw = db * (0.5f + (float)(aux32 >> 28)) * 0.25f;
                        const __m256i w_u8 = _mm256_setr_epi64x(
                            (int64_t)h_iq2xxs_grid[p[0]],
                            (int64_t)h_iq2xxs_grid[p[1]],
                            (int64_t)h_iq2xxs_grid[p[2]],
                            (int64_t)h_iq2xxs_grid[p[3]]);
                        int64_t s0, s1, s2, s3;
                        memcpy(&s0, ksigns_lut[(aux32      ) & 0x7Fu], 8);
                        memcpy(&s1, ksigns_lut[(aux32 >>  7) & 0x7Fu], 8);
                        memcpy(&s2, ksigns_lut[(aux32 >> 14) & 0x7Fu], 8);
                        memcpy(&s3, ksigns_lut[(aux32 >> 21) & 0x7Fu], 8);
                        const __m256i w_sgn = _mm256_setr_epi64x(s0, s1, s2, s3);
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i xs  = _mm256_sign_epi8(xv, w_sgn);
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xs);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            float term = dw * xd_ptrs[t][blk_k];
                            float si   = (float)hsum_i32_avx2(p32);
                            lv[t][lane] = (kbx < 4) ? (term * si) : fmaf(term, si, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_M) {
            const __m256i ones8 = _mm256_set1_epi8(1);
            // Precompute sumy_f[t][blk_k][4] once for all 16 rows (tiny: 8*64*4*4 = 8 KB!)
            float sumy_all[8][64][4];
            for (int kbx = 0; kbx < n_kbx; ++kbx) {
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                    for (int t = 0; t < m; ++t) {
                        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        __m256i sy16 = _mm256_maddubs_epi16(ones8, xv);
                        __m256i sy32 = _mm256_madd_epi16(sy16, ones16);
                        int32_t tmp8[8];
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8), sy32);
                        sumy_all[t][blk_k][0] = (float)(tmp8[0] + tmp8[1]);
                        sumy_all[t][blk_k][1] = (float)(tmp8[2] + tmp8[3]);
                        sumy_all[t][blk_k][2] = (float)(tmp8[4] + tmp8[5]);
                        sumy_all[t][blk_k][3] = (float)(tmp8[6] + tmp8[7]);
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq1_m);
                    uint16_t sc[4]; memcpy(sc, bp + 48, 8);
                    uint16_t d_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
                    half dh; memcpy(&dh, &d_u16, 2);
                    const float db = h_fp16_to_f32(dh);
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        const uint8_t* qs = bp + sub8 * 4;
                        const uint8_t* qh = bp + 32 + 2 * sub8;
                        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
                        const float sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
                        const float sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
                        int qhl0 = qh[0] & 0x0F, qhl1 = qh[0] >> 4;
                        int qhl2 = qh[1] & 0x0F, qhl3 = qh[1] >> 4;
                        uint32_t gr0 = h_iq1s_grid_gpu[qs[0] | ((qhl0 & 0x07) << 8)];
                        uint32_t gr1 = h_iq1s_grid_gpu[qs[1] | ((qhl1 & 0x07) << 8)];
                        uint32_t gr2 = h_iq1s_grid_gpu[qs[2] | ((qhl2 & 0x07) << 8)];
                        uint32_t gr3 = h_iq1s_grid_gpu[qs[3] | ((qhl3 & 0x07) << 8)];
                        const float d0 = (qhl0 & 0x08) ? -1.125f : -0.875f;
                        const float d1 = (qhl1 & 0x08) ? -1.125f : -0.875f;
                        const float d2 = (qhl2 & 0x08) ? -1.125f : -0.875f;
                        const float d3 = (qhl3 & 0x08) ? -1.125f : -0.875f;
                        const __m256i w_u8 = _mm256_setr_epi32(
                            (int)( gr0       & 0x0F0F0F0Fu), (int)((gr0 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr1       & 0x0F0F0F0Fu), (int)((gr1 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr2       & 0x0F0F0F0Fu), (int)((gr2 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr3       & 0x0F0F0F0Fu), (int)((gr3 >> 4) & 0x0F0F0F0Fu));
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xv);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float sf0 = fmaf(d1, sumy_all[t][blk_k][1], d0 * sumy_all[t][blk_k][0]);
                            float sf1 = fmaf(d3, sumy_all[t][blk_k][3], d2 * sumy_all[t][blk_k][2]);
                            float inner = fmaf((float)sumi1 + sf1, sc1, ((float)sumi0 + sf0) * sc0);
                            lv[t][lane] = (kbx < 4) ? (xd_ptrs[t][blk_k] * inner) : fmaf(xd_ptrs[t][blk_k], inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        } else if (gtype == GGML_TYPE_IQ1_S) {
            const __m256i ones8 = _mm256_set1_epi8(1);
            float sumy_all[8][64];
            for (int kbx = 0; kbx < n_kbx; ++kbx) {
                for (int sub8 = 0; sub8 < 8; ++sub8) {
                    const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                    for (int t = 0; t < m; ++t) {
                        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                        __m256i sy16 = _mm256_maddubs_epi16(ones8, xv);
                        __m256i sy32 = _mm256_madd_epi16(sy16, ones16);
                        int32_t tmp8[8];
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp8), sy32);
                        int total = 0;
                        for (int q = 0; q < 8; ++q) total += tmp8[q];
                        sumy_all[t][blk_k] = (float)total;
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                const uint8_t* rp = base + (size_t)(row0 + r) * row_bytes;
                float lv[8][32];
                for (int kbx = 0; kbx < n_kbx; ++kbx) {
                    const uint8_t* bp = rp + (size_t)(kbx_beg + kbx) * sizeof(block_iq1_s);
                    half dh; memcpy(&dh, bp, sizeof(half));
                    const float db = h_fp16_to_f32(dh);
                    const uint8_t* qs_all = bp + 2;
                    const uint8_t* qh_all = bp + 34;
                    const int sb0 = kbx & 3;
                    for (int sub8 = 0; sub8 < 8; ++sub8) {
                        const int blk_k = (kbx_beg + kbx) * 8 + sub8;
                        const int lane  = sb0 * 8 + sub8;
                        uint16_t qh16; memcpy(&qh16, qh_all + sub8 * 2, 2);
                        const int qhl0 = (qh16 >> 0) & 7, qhl1 = (qh16 >> 3) & 7;
                        const int qhl2 = (qh16 >> 6) & 7, qhl3 = (qh16 >> 9) & 7;
                        uint32_t gr0 = h_iq1s_grid_gpu[qs_all[4 * sub8 + 0] | (qhl0 << 8)];
                        uint32_t gr1 = h_iq1s_grid_gpu[qs_all[4 * sub8 + 1] | (qhl1 << 8)];
                        uint32_t gr2 = h_iq1s_grid_gpu[qs_all[4 * sub8 + 2] | (qhl2 << 8)];
                        uint32_t gr3 = h_iq1s_grid_gpu[qs_all[4 * sub8 + 3] | (qhl3 << 8)];
                        const float sc = db * (float)(2 * ((qh16 >> 12) & 7) + 1);
                        const float delta = (qh16 & 0x8000) ? -1.125f : -0.875f;
                        const __m256i w_u8 = _mm256_setr_epi32(
                            (int)( gr0       & 0x0F0F0F0Fu), (int)((gr0 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr1       & 0x0F0F0F0Fu), (int)((gr1 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr2       & 0x0F0F0F0Fu), (int)((gr2 >> 4) & 0x0F0F0F0Fu),
                            (int)( gr3       & 0x0F0F0F0Fu), (int)((gr3 >> 4) & 0x0F0F0F0Fu));
                        for (int t = 0; t < m; ++t) {
                            __m256i xv  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][blk_k].qs));
                            __m256i p16 = _mm256_maddubs_epi16(w_u8, xv);
                            __m256i p32 = _mm256_madd_epi16(p16, ones16);
                            int sumi0 = hsum4_i32_avx2(_mm256_castsi256_si128(p32));
                            int sumi1 = hsum4_i32_avx2(_mm256_extracti128_si256(p32, 1));
                            float inner = ((float)(sumi0 + sumi1) + delta * sumy_all[t][blk_k]) * sc;
                            lv[t][lane] = (kbx < 4) ? (xd_ptrs[t][blk_k] * inner) : fmaf(xd_ptrs[t][blk_k], inner, lv[t][lane]);
                        }
                    }
                }
                for (int t = 0; t < m; ++t) {
                    acc[t][r] = (n_kbx == 8) ? h_reduce32_butterfly(lv[t]) : h_reduce16_butterfly(lv[t]);
                }
            }
        }
    }
#endif

    void raw_rows16(
        uint32_t gtype, const uint8_t* base, int row0, size_t row_bytes, int kbx_beg, int kbx_end,
        int m, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs,
        float acc[8][16]
    ) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2) {
            raw_rows16_avx2(gtype, base, row0, row_bytes, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, acc);
            return;
        }
#endif
        raw_rows16_scalar(gtype, base, row0, row_bytes, kbx_beg, kbx_end, m, x_ptrs, xd_ptrs, acc);
    }

    // Compute Gate+Up+SiLU+Q8_1 for one block `blk` (32 rows) of expert `ce`, writing into `dst_inter[i]` (stride `dst_stride` blocks)
    void run_phase1_block(int ce, int blk, block_q8_1* dst_base, int dst_pair_stride, int dst_blk_stride) {
        const int l      = slot->layer;
        const int exp_id = slot->cold_exp_id[ce];
        const int start  = slot->cold_off[ce];
        const int cnt    = slot->cold_off[ce + 1] - start;
        if (cnt <= 0) return;

        const uint8_t* base_g = host_exp_ptrs[l * 256 + exp_id];
        const uint8_t* base_u = base_g + layer_up_off[l];
        const uint32_t gu_t   = layer_gu_type[l];

        const block_q8_1* x_ptrs[8];
        const float*      xd_ptrs[8];
        const float*      xs_ptrs[8];
        for (int i = 0; i < cnt; ++i) {
            int tok = slot->cold_tok[start + i];
            x_ptrs[i]  = slot->x_q8[tok];
            xd_ptrs[i] = &x_d[(size_t)tok * 64];
            xs_ptrs[i] = &x_s[(size_t)tok * 64];
        }

        float g0[8][16], g1[8][16], u0[8][16], u1[8][16];
        if (gtype_supports_moe_stile(gu_t)) {
            const int st_a = (blk * 2 + 0) * 8;
            const int st_b = (blk * 2 + 1) * 8;
            if (job_prefill_accum) {
                // Prefill GPU kernels (k_moe_gu_silu_s8tc_pf_stile) accumulate kbx 0..8
                // in one chain; mirror that order for bit-exact CPU-share results.
                stile_rows16(gu_t, base_g, st_a, 0, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, g0);
                stile_rows16(gu_t, base_g, st_b, 0, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, g1);
                stile_rows16(gu_t, base_u, st_a, 0, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, u0);
                stile_rows16(gu_t, base_u, st_b, 0, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, u1);
            } else {
                // Decode K-split kernels accumulate kbx 0..3 and 4..7 separately, then add.
                float g_hi0[8][16], g_hi1[8][16], u_hi0[8][16], u_hi1[8][16];
                stile_rows16(gu_t, base_g, st_a, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, g0);
                stile_rows16(gu_t, base_g, st_a, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, g_hi0);
                stile_rows16(gu_t, base_g, st_b, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, g1);
                stile_rows16(gu_t, base_g, st_b, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, g_hi1);
                stile_rows16(gu_t, base_u, st_a, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, u0);
                stile_rows16(gu_t, base_u, st_a, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, u_hi0);
                stile_rows16(gu_t, base_u, st_b, 0, 4, cnt, x_ptrs, xd_ptrs, xs_ptrs, u1);
                stile_rows16(gu_t, base_u, st_b, 4, 8, cnt, x_ptrs, xd_ptrs, xs_ptrs, u_hi1);
                for (int i = 0; i < cnt; ++i) {
                    for (int r = 0; r < 16; ++r) {
                        g0[i][r] += g_hi0[i][r]; g1[i][r] += g_hi1[i][r];
                        u0[i][r] += u_hi0[i][r]; u1[i][r] += u_hi1[i][r];
                    }
                }
            }
        } else {
            const size_t rb = layer_gu_row_bytes[l];
            raw_rows16(gu_t, base_g, blk * 32 +  0, rb, 0, 8, cnt, x_ptrs, xd_ptrs, g0);
            raw_rows16(gu_t, base_g, blk * 32 + 16, rb, 0, 8, cnt, x_ptrs, xd_ptrs, g1);
            raw_rows16(gu_t, base_u, blk * 32 +  0, rb, 0, 8, cnt, x_ptrs, xd_ptrs, u0);
            raw_rows16(gu_t, base_u, blk * 32 + 16, rb, 0, 8, cnt, x_ptrs, xd_ptrs, u1);
        }

        for (int i = 0; i < cnt; ++i) {
            float v[32];
            float amax = 0.0f;
            for (int r = 0; r < 16; ++r) {
                v[r] = h_bf16_round(silu_bitexact_f32(g0[i][r]) * u0[i][r]);
                float av = fabsf(v[r]);
                if (av > amax) amax = av;
            }
            for (int r = 0; r < 16; ++r) {
                v[16 + r] = h_bf16_round(silu_bitexact_f32(g1[i][r]) * u1[i][r]);
                float av = fabsf(v[16 + r]);
                if (av > amax) amax = av;
            }
            float d = amax * (1.0f / 127.0f);
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
            block_q8_1& dst = *reinterpret_cast<block_q8_1*>(
                reinterpret_cast<uint8_t*>(dst_base) + (size_t)i * dst_pair_stride + (size_t)blk * dst_blk_stride);
            for (int j = 0; j < 32; ++j) {
                int q = (amax > 0.0f) ? (int)lrintf(v[j] * inv) : 0;
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                dst.qs[j] = (int8_t)q;
                sum_q += q;
            }
            half hds[2] = { h_f32_to_fp16(d), h_f32_to_fp16(d * (float)sum_q) };
            memcpy(&dst.ds, hds, 4);
        }
    }

    // Compute Down projection for `st_row` range `[sr0, sr1)` (each `st_row` = 16 output rows) of expert `ce`
    void run_phase2_range(int ce, int sr0, int sr1, const block_q8_1* const* x_ptrs, const float* const* xd_ptrs, const float* const* xs_ptrs) {
        const int l      = slot->layer;
        const int exp_id = slot->cold_exp_id[ce];
        const int start  = slot->cold_off[ce];
        const int cnt    = slot->cold_off[ce + 1] - start;
        if (cnt <= 0) return;

        const uint8_t* base_d = host_exp_ptrs[l * 256 + exp_id] + layer_dn_off[l];
        const uint32_t dn_t   = layer_dn_type[l];
        const bool is_stile   = gtype_supports_moe_stile(dn_t);
        const size_t rb       = layer_dn_row_bytes[l];

        float acc[8][16];
        for (int st_row = sr0; st_row < sr1; ++st_row) {
            const int row0 = st_row * 16;
            if (is_stile) {
                stile_rows16(dn_t, base_d, st_row * 2, 0, 2, cnt, x_ptrs, xd_ptrs, xs_ptrs, acc);
            } else {
                raw_rows16(dn_t, base_d, row0, rb, 0, 2, cnt, x_ptrs, xd_ptrs, acc);
            }
            for (int i = 0; i < cnt; ++i) {
                const float w = slot->cold_w[start + i];
                float* out = slot->out_f32[start + i] + row0;
                for (int r = 0; r < 16; ++r) out[r] = acc[i][r] * w;
            }
        }
    }

    static inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }

    void participate_in_work(int tid) {
        const int n_ce = cur_n_ce;
        const int nt   = n_threads;
        if (n_ce <= 0) return;

        if (nt <= 1) {
            // Single-thread path: keep the inter Q8 in L1 and walk all blocks/rows.
            alignas(64) block_q8_1 local_inter[8][16];
            float id_buf[8][16], is_buf[8][16];
            const block_q8_1* x_ptrs[8];
            const float* xd_ptrs[8];
            const float* xs_ptrs[8];
            for (int ce = 0; ce < n_ce; ++ce) {
                const int start = slot->cold_off[ce];
                const int cnt   = slot->cold_off[ce + 1] - start;
                if (cnt <= 0) continue;
                for (int blk = 0; blk < 16; ++blk) {
                    run_phase1_block(ce, blk, &local_inter[0][0], (int)(16 * sizeof(block_q8_1)), (int)sizeof(block_q8_1));
                }
                for (int i = 0; i < cnt; ++i) {
                    x_ptrs[i] = local_inter[i];
                    for (int k = 0; k < 16; ++k) {
                        const half* hp = reinterpret_cast<const half*>(&local_inter[i][k].ds);
                        id_buf[i][k] = h_fp16_to_f32(hp[0]);
                        is_buf[i][k] = h_fp16_to_f32(hp[1]);
                    }
                    xd_ptrs[i] = id_buf[i];
                    xs_ptrs[i] = is_buf[i];
                }
                run_phase2_range(ce, 0, 128, x_ptrs, xd_ptrs, xs_ptrs);
            }
            return;
        }

        // Dynamic block-granular scheduling: all threads pull (expert, block) units for
        // gate+up, then (expert, 4 super-rows) units for down. This removes the tail
        // imbalance when n_ce is not a multiple of nt, with bit-identical per-row math.
        const int total_p1 = n_ce * 16;
        for (;;) {
            const int u = next_p1.fetch_add(1, std::memory_order_relaxed);
            if (u >= total_p1) break;
            const int ce  = u >> 4;
            const int blk = u & 15;
            const int start = slot->cold_off[ce];
            run_phase1_block(ce, blk, &inter_q8[(size_t)start * 16].b,
                             (int)(16 * sizeof(PaddedQ8)), (int)sizeof(PaddedQ8));
            exp_p1_done[ce].v.fetch_add(1, std::memory_order_acq_rel);
        }

        constexpr int kP2StRows = 4;               // 64 output rows per work unit
        constexpr int kP2Units  = 128 / kP2StRows; // 32 units per expert
        const int total_p2 = n_ce * kP2Units;
        alignas(64) block_q8_1 loc_q8[8][16];
        float id_buf[8][16], is_buf[8][16];
        const block_q8_1* x_ptrs[8];
        const float* xd_ptrs[8];
        const float* xs_ptrs[8];
        int last_ce = -1;
        for (;;) {
            const int u = next_p2.fetch_add(1, std::memory_order_relaxed);
            if (u >= total_p2) break;
            const int ce = u / kP2Units;
            const int sr0 = (u - ce * kP2Units) * kP2StRows;
            const int sr1 = sr0 + kP2StRows;
            const int start = slot->cold_off[ce];
            const int cnt   = slot->cold_off[ce + 1] - start;
            if (cnt <= 0) continue;
            if (ce != last_ce) {
                while (exp_p1_done[ce].v.load(std::memory_order_acquire) < 16) cpu_pause();
                for (int i = 0; i < cnt; ++i) {
                    for (int k = 0; k < 16; ++k) {
                        loc_q8[i][k] = inter_q8[(size_t)(start + i) * 16 + k].b;
                        const half* hp = reinterpret_cast<const half*>(&loc_q8[i][k].ds);
                        id_buf[i][k] = h_fp16_to_f32(hp[0]);
                        is_buf[i][k] = h_fp16_to_f32(hp[1]);
                    }
                    x_ptrs[i]  = loc_q8[i];
                    xd_ptrs[i] = id_buf[i];
                    xs_ptrs[i] = is_buf[i];
                }
                last_ce = ce;
            }
            run_phase2_range(ce, sr0, sr1, x_ptrs, xd_ptrs, xs_ptrs);
        }
    }

    void process_cold_job(bool host_job) {
        const int B = slot->B;
        const int n_ce = slot->n_cold_exp;
        if (n_ce <= 0) return;
        if (B <= 8) {
            for (int b = 0; b < B; ++b) {
                for (int k = 0; k < 64; ++k) {
                    const half* hp = reinterpret_cast<const half*>(&slot->x_q8[b][k].ds);
                    x_d[(size_t)b * 64 + k] = h_fp16_to_f32(hp[0]);
                    x_s[(size_t)b * 64 + k] = h_fp16_to_f32(hp[1]);
                }
            }
        } else {
            const int np = slot->n_cold_pairs;
            memset(job_needed.data(), 0, (size_t)B);
            for (int p = 0; p < np; ++p) {
                const int tok = slot->cold_tok[p];
                if (tok >= 0 && tok < B) job_needed[tok] = 1;
            }
            for (int b = 0; b < B; ++b) {
                if (!job_needed[b]) continue;
                const size_t base = (size_t)b * 64;
                for (int k = 0; k < 64; ++k) {
                    const half* hp = reinterpret_cast<const half*>(&slot->x_q8[b][k].ds);
                    x_d[base + k] = h_fp16_to_f32(hp[0]);
                    x_s[base + k] = h_fp16_to_f32(hp[1]);
                }
            }
        }
        cur_n_ce = n_ce;
        job_prefill_accum = host_job;
        next_p1.store(0, std::memory_order_relaxed);
        for (int i = 0; i < n_ce; ++i) exp_p1_done[i].v.store(0, std::memory_order_relaxed);
        p1_arrived.store(0, std::memory_order_relaxed);
        next_p2.store(0, std::memory_order_relaxed);
        uint32_t next_ep = work_epoch.load(std::memory_order_relaxed) + 1u;
        if (host_job) {
            std::lock_guard<std::mutex> lk(sleep_mu);
            work_epoch.store(next_ep, std::memory_order_release);
            sleep_cv.notify_all();
        } else {
            work_epoch.store(next_ep, std::memory_order_release);
            sleep_cv.notify_all();
        }
        participate_in_work(0);
        for (int t = 1; t < n_threads; ++t) {
            while (worker_done[t].v.load(std::memory_order_acquire) != next_ep) cpu_pause();
        }
    }

    void host_job_submit() {
        std::lock_guard<std::mutex> lk(sleep_mu);
        const uint32_t seq = host_req_seq.load(std::memory_order_relaxed) + 1u;
        host_req_seq.store(seq, std::memory_order_release);
        sleep_cv.notify_all();
    }

    void host_job_wait() {
        const uint32_t seq = host_req_seq.load(std::memory_order_acquire);
        while (host_done_seq.load(std::memory_order_acquire) != seq) std::this_thread::yield();
    }

    void leader_loop() {
        uint32_t last_host_seq = 0;
        while (!stop_flag.load(std::memory_order_acquire)) {
            bool have_host = false, have_gpu = false;
            uint32_t host_seq = 0, gpu_cur = 0;
            if (active_flag.load(std::memory_order_acquire)) {
                gpu_cur = slot->gpu_seq;
                have_gpu = (gpu_cur != last_gpu_seq);
            } else {
                host_seq = host_req_seq.load(std::memory_order_acquire);
                have_host = (host_seq != last_host_seq);
            }
            if (!have_host && !have_gpu) {
                if (active_flag.load(std::memory_order_acquire)) { cpu_pause(); continue; }
                std::unique_lock<std::mutex> lk(sleep_mu);
                sleep_cv.wait(lk, [&]() {
                    return stop_flag.load(std::memory_order_acquire) ||
                           active_flag.load(std::memory_order_acquire) ||
                           slot->gpu_seq != last_gpu_seq ||
                           host_req_seq.load(std::memory_order_acquire) != last_host_seq;
                });
                if (stop_flag.load(std::memory_order_acquire)) break;
                continue;
            }
            if (have_host) {
                last_host_seq = host_seq;
                std::atomic_thread_fence(std::memory_order_acquire);
                process_cold_job(true);
                std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
                _mm_sfence();
#endif
                host_done_seq.store(host_seq, std::memory_order_release);
            } else {
                last_gpu_seq = gpu_cur;
                static const bool cpu_job_log = (std::getenv("QWEN4_CPU_LOG") != nullptr);
                static int cpu_job_log_n = 0;
                auto _jt0 = cpu_job_log ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                std::atomic_thread_fence(std::memory_order_acquire);
                process_cold_job(false);
                if (cpu_job_log && cpu_job_log_n < 120) {
                    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - _jt0).count();
                    fprintf(stderr, "[CPUJOB] layer=%d exp=%d pairs=%d us=%.1f\n", slot->layer, slot->n_cold_exp, slot->n_cold_pairs, us);
                    cpu_job_log_n++;
                }
                std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
                _mm_sfence();
#endif
                slot->cpu_seq = gpu_cur;
            }
        }
    }

    void worker_loop(int tid) {
        uint32_t seen_epoch = 0;
        while (!stop_flag.load(std::memory_order_acquire)) {
            if (!active_flag.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(sleep_mu);
                sleep_cv.wait(lk, [this, seen_epoch]() {
                    return stop_flag.load(std::memory_order_acquire) ||
                           active_flag.load(std::memory_order_acquire) ||
                           work_epoch.load(std::memory_order_acquire) != seen_epoch;
                });
                if (stop_flag.load(std::memory_order_acquire)) break;
            }
            uint32_t ep = work_epoch.load(std::memory_order_acquire);
            if (ep == seen_epoch) {
                cpu_pause();
                continue;
            }
            seen_epoch = ep;
            if (stop_flag.load(std::memory_order_acquire)) break;
            participate_in_work(tid);
            worker_done[tid].v.store(ep, std::memory_order_release);
        }
    }
};

#ifdef __CUDACC__
// ============================================================================
// Wave 9 GPU Hybrid Doorbell Kernels (STACK:0, static CUDA Graph safe!)
// ============================================================================
__global__ void __launch_bounds__(32) k_adapt_wait_progress_iq(int* progress, int idx, int seq) {
    if (threadIdx.x == 0) {
        while (atomicAdd(&progress[idx], 0) != seq) { __nanosleep(64); }
        __threadfence();
    }
}
__global__ void __launch_bounds__(256) k_acc_topk8_hits_iq(const int* topk_ids, int n, int* hits) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&hits[topk_ids[i]], 1u);
}
__global__ void __launch_bounds__(32) k_adapt_set_flag_iq(int* flags, int layer, int seq) {
    if (threadIdx.x == 0) {
        __threadfence();
        atomicExch(&flags[layer], seq);
    }
}

__global__ void __launch_bounds__(256) k_router_topk8_group_hybrid_iq(
    const float* __restrict__ logits,       // [B, 256]
    int B,
    int layer_id,
    const uint8_t* __restrict__ in_vram,    // [256] (1=VRAM hot, 0=RAM cold)
    const block_q8_1* __restrict__ x_q8,    // [B, 64]
    float* __restrict__ topk_w,             // [B, 8]
    int* __restrict__ exp_offsets,          // [257] (HOT only)
    int* __restrict__ active_exps,          // [256] (HOT only)
    int* __restrict__ n_active_out,         // [1]   (HOT only)
    int* __restrict__ sorted_tok,           // [B * 8] (HOT only)
    int* __restrict__ sorted_slot,          // [B * 8] (HOT only)
    int* __restrict__ step_hits,            // [256] optional per-layer hit counter for adaptive cache
    uint32_t* __restrict__ d_seq_ctr,       // [1] monotonic doorbell counter
    uint32_t* __restrict__ d_expected_seq,  // [3]: [0]=cpu_seq, [1]=n_cold_pairs, [2]=n_gpu_cold
    HybridMoEDoorbell* __restrict__ doorbell,
    const uint8_t* const* __restrict__ orig_exp_ptrs, // [256]
    const uint8_t** __restrict__ dec_exp_ptrs,        // [256] rewritten with staged HBM ptrs!
    int* __restrict__ gpu_cold_ids,                   // [stage_cap]
    uint8_t* __restrict__ stage_buf,                  // d_pf_stage[0] (reused during decode, 0 extra VRAM!)
    size_t blob_stride,
    int stage_cap,
    int uva_cold_min = 2,
    int gpu_cold_pct = 50,
    int cpu_hot_target = 0,
    int* __restrict__ adapt_flags = nullptr,
    const uint64_t* __restrict__ adapt_ctrl = nullptr,
    int* __restrict__ adapt_progress = nullptr,
    int adapt_bucket_layers = 1,
    int stage_split = 32
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (adapt_ctrl != nullptr) {
        const uint64_t amask = adapt_ctrl[0];
        if (amask != 0ull) {
            const int aseq = (int)adapt_ctrl[1];
            const int abl = (adapt_bucket_layers > 0) ? adapt_bucket_layers : 1;
            if ((layer_id % abl) == 0) {
                const int ab = layer_id / abl;
                if (tid == 0) {
                    if ((amask >> ab) & 1ull) {
                        while (atomicAdd(&adapt_flags[ab], 0) != aseq) { __nanosleep(64); }
                        __threadfence();
                    }
                    if (adapt_progress != nullptr) {
                        __threadfence();
                        atomicExch(&adapt_progress[ab], aseq);
                    }
                }
            }
            __syncthreads();
        }
    }
    __shared__ int   s_ids[64];
    __shared__ float s_tw[64];
    __shared__ int   s_cnt[256];
    __shared__ int   s_hot_off[257];
    __shared__ int   s_cold_off[257];
    __shared__ int     s_w_hc[8], s_w_ha[8], s_w_cc[8], s_w_ca[8];
    __shared__ int     s_cold_act, s_cold_pairs, s_cold_tot, s_gpu_cold_cnt, s_cpu_taken, s_hot_taken;
    __shared__ uint8_t s_route_gpu[256];
    __shared__ uint8_t s_cpu_sel[256];

    s_cnt[tid] = 0;
    s_cpu_sel[tid] = 0;
    if (tid == 0) { s_cold_tot = 0; s_gpu_cold_cnt = 0; s_cpu_taken = 0; s_hot_taken = 0; }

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
            float nw = s_tw[wid * 8 + lane] / wsum;
            s_tw[wid * 8 + lane] = nw;
            topk_w[(size_t)wid * 8 + lane] = nw;
        }
    }
    __syncthreads();

    int total = B * TOP_K;
    if (tid < total) atomicAdd(&s_cnt[s_ids[tid]], 1);
    __syncthreads();

    int c_all = s_cnt[tid];
    if (c_all > 0 && step_hits != nullptr) step_hits[tid] += c_all;
    bool is_hot = (in_vram[tid] != 0);
    if (c_all > 0 && !is_hot) atomicAdd(&s_cold_tot, 1);
    __syncthreads();

    // Wave 12.5 Optimal Asymmetric Cold Split:
    //   - HOT VRAM experts -> d_act_exp (runs IMMEDIATELY on `stream` at full HBM speed!)
    //   - ~gpu_cold_pct% of cold experts (all m>=2 + remaining m=1, up to stage_cap) -> d_gpu_cold_ids
    //     (staged on `stream_copy` via 16 persistent blocks CONCURRENTLY with HOT VRAM!)
    //   - Remaining ~(100 - gpu_cold_pct)% single-token cold experts -> CPU AVX2 pool (100% hidden behind PCIe!)
    int n_cpu_target = s_cold_tot;
    if (s_cold_tot >= uva_cold_min) {
        if (gpu_cold_pct >= 100)     n_cpu_target = 0;
        else if (gpu_cold_pct <= 0)  n_cpu_target = s_cold_tot;
        else                         n_cpu_target = max(1, (s_cold_tot * (100 - gpu_cold_pct) + 50) / 100);
    }
    // Choose the smallest cold experts (regardless of whether 1..8 tree tokens hit them)
    // for the CPU pool, up to the target count. Weight decode dominates CPU work, so
    // multi-token cold chunks are nearly as cheap as single-token ones on the CPU.
    if (n_cpu_target >= s_cold_tot) {
        if (c_all > 0 && !is_hot) s_cpu_sel[tid] = 1;
    } else if (n_cpu_target > 0) {
        #pragma unroll
        for (int cc = 1; cc <= 8; ++cc) {
            if (c_all == cc && !is_hot) {
                int r = atomicAdd(&s_cpu_taken, 1);
                if (r < n_cpu_target) s_cpu_sel[tid] = 1;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    // Optional hot-VRAM expert offload to the idle CPU AVX-512 pool: pick the
    // smallest-token hot experts so CPU work stays cheap while GPU skips whole
    // expert weight decodes. Skipped on layer 1 (raw IQ1_M CPU path is slow).
    if (cpu_hot_target > 0 && layer_id != 1) {
        #pragma unroll
        for (int cc = 1; cc <= 8; ++cc) {
            if (c_all == cc && is_hot) {
                int r = atomicAdd(&s_hot_taken, 1);
                if (r < cpu_hot_target) s_cpu_sel[tid] = 1;
            }
            __syncthreads();
        }
    }
    bool route_gpu = is_hot && (s_cpu_sel[tid] == 0);
    bool is_gpu_staged = false;
    const uint8_t* eptr = orig_exp_ptrs[tid];
    if (c_all > 0 && !is_hot) {
        bool want_cpu = (s_cpu_sel[tid] != 0);
        if (!want_cpu) {
            int s = atomicAdd(&s_gpu_cold_cnt, 1);
            if (s < stage_cap) {
                gpu_cold_ids[s] = tid;
                eptr = stage_buf + (size_t)s * blob_stride;
                route_gpu = true;
                is_gpu_staged = true;
            }
        }
    }
    s_route_gpu[tid] = route_gpu ? 1 : 0;
    dec_exp_ptrs[tid] = eptr;
    int ch = route_gpu ? c_all : 0;
    int cc = route_gpu ? 0 : c_all;

    int p_hc = ch, p_ha = (ch > 0 && !is_gpu_staged) ? 1 : 0;
    int p_cc = cc, p_ca = (cc > 0) ? 1 : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int v0 = __shfl_up_sync(0xFFFFFFFFu, p_hc, off); if (lane >= off) p_hc += v0;
        int v1 = __shfl_up_sync(0xFFFFFFFFu, p_ha, off); if (lane >= off) p_ha += v1;
        int v2 = __shfl_up_sync(0xFFFFFFFFu, p_cc, off); if (lane >= off) p_cc += v2;
        int v3 = __shfl_up_sync(0xFFFFFFFFu, p_ca, off); if (lane >= off) p_ca += v3;
    }
    if (lane == 31) {
        s_w_hc[wid] = p_hc; s_w_ha[wid] = p_ha;
        s_w_cc[wid] = p_cc; s_w_ca[wid] = p_ca;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int whc = s_w_hc[lane], wha = s_w_ha[lane];
        int wcc = s_w_cc[lane], wca = s_w_ca[lane];
        int thc = whc, tha = wha, tcc = wcc, tca = wca;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int x0 = __shfl_up_sync(0xFFu, thc, off); if (lane >= off) thc += x0;
            int x1 = __shfl_up_sync(0xFFu, tha, off); if (lane >= off) tha += x1;
            int x2 = __shfl_up_sync(0xFFu, tcc, off); if (lane >= off) tcc += x2;
            int x3 = __shfl_up_sync(0xFFu, tca, off); if (lane >= off) tca += x3;
        }
        s_w_hc[lane] = thc - whc; s_w_ha[lane] = tha - wha;
        s_w_cc[lane] = tcc - wcc; s_w_ca[lane] = tca - wca;
        if (lane == 7) {
            s_hot_off[256]  = thc;
            exp_offsets[256]= thc;
            n_active_out[0] = tha;
            s_cold_off[256] = tcc;
            s_cold_act      = tca;
            s_cold_pairs    = tcc;
            if (tca > 0) doorbell->cold_off[tca] = tcc;
        }
    }
    __syncthreads();

    int my_hoff = s_w_hc[wid] + (p_hc - ch);
    s_hot_off[tid]   = my_hoff;
    exp_offsets[tid] = my_hoff;
    if (ch > 0 && !is_gpu_staged) active_exps[s_w_ha[wid] + (p_ha - 1)] = tid;

    int my_coff = s_w_cc[wid] + (p_cc - cc);
    s_cold_off[tid] = my_coff;
    if (cc > 0) {
        int ci = s_w_ca[wid] + (p_ca - 1);
        doorbell->cold_exp_id[ci] = tid;
        doorbell->cold_off[ci]    = my_coff;
    }

    s_cnt[tid] = 0;
    __syncthreads();

    if (tid < total) {
        int e = s_ids[tid];
        if (s_route_gpu[e] != 0) {
            int pos = s_hot_off[e] + atomicAdd(&s_cnt[e], 1);
            sorted_tok[pos]  = tid >> 3;
            sorted_slot[pos] = tid & 7;
        } else {
            int pos = s_cold_off[e] + atomicAdd(&s_cnt[e], 1);
            doorbell->cold_tok[pos]  = tid >> 3;
            doorbell->cold_slot[pos] = tid & 7;
            doorbell->cold_w[pos]    = s_tw[tid];
        }
    }

    // Cooperatively copy x_q8[0..B-1][0..63] into pinned doorbell ONLY if cold experts exist!
    if (s_cold_act > 0) {
        const int n_u32 = B * 64 * (int)(sizeof(block_q8_1) / sizeof(uint32_t));
        const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8);
        uint32_t* dst       = reinterpret_cast<uint32_t*>(doorbell->x_q8);
        for (int i = tid; i < n_u32; i += 256) dst[i] = src[i];
    }
    __syncthreads();

    if (tid == 0) {
        int nc = s_cold_act;
        if (nc > 0) {
            uint32_t seq = d_seq_ctr[0] + 1u;
            if (seq == 0u) seq = 1u;  // 0 is the no-cold sentinel
            d_seq_ctr[0] = seq;
            d_expected_seq[0]      = seq;
            d_expected_seq[1]      = (uint32_t)s_cold_pairs;
            doorbell->layer        = layer_id;
            doorbell->B            = B;
            doorbell->n_cold_exp   = nc;
            doorbell->n_cold_pairs = s_cold_pairs;
            __threadfence_system();
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&doorbell->gpu_seq), "r"(seq) : "memory");
        } else {
            d_expected_seq[0] = 0u;
            d_expected_seq[1] = 0u;
        }
        int ngc = s_gpu_cold_cnt;
        int tot = (ngc < stage_cap) ? ngc : stage_cap;
        int sp = stage_split;
        if (sp < 0) sp = 0;
        if (sp > stage_cap) sp = stage_cap;
        int c0 = (tot < sp) ? tot : sp;
        d_expected_seq[2] = (uint32_t)c0;
        d_expected_seq[3] = (uint32_t)(tot - c0);
    }
}

template<int UNROLL>
__global__ void __launch_bounds__(256) k_stage_uva_cold_iq(
    const uint8_t* const* __restrict__ orig_exp_ptrs,
    const int* __restrict__ gpu_cold_ids,
    const uint32_t* __restrict__ cnt_ptr, // chunk count
    uint32_t s_begin,
    uint8_t* __restrict__ stage_buf,
    size_t blob_bytes,
    size_t blob_stride
) {
    uint32_t n_gc = cnt_ptr[0];
    if (n_gc == 0u) return;
    const int n_u4   = (int)(blob_bytes >> 4);
    const int stride = (int)gridDim.x * 256;
    const int base_i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    for (uint32_t s = 0u; s < n_gc; ++s) {
        int e = gpu_cold_ids[s_begin + s];
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(orig_exp_ptrs[e]);
        uint4* __restrict__ dst       = reinterpret_cast<uint4*>(stage_buf + (size_t)(s_begin + s) * blob_stride);
        int i = base_i;
        for (; i + (UNROLL - 1) * stride < n_u4; i += UNROLL * stride) {
            uint4 v[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) v[u] = src[i + u * stride];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) dst[i + u * stride] = v[u];
        }
        for (; i < n_u4; i += stride) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(32) k_hybrid_wait_cpu_iq(
    const HybridMoEDoorbell* __restrict__ doorbell,
    const uint32_t* __restrict__ d_expected_seq
) {
    if (threadIdx.x == 0) {
        uint32_t exp_seq = d_expected_seq[0];
        if (exp_seq != 0u) {
            uint32_t cur = 0u;
            int spins = 0;
            do {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(cur) : "l"(&doorbell->cpu_seq) : "memory");
                if (cur != exp_seq && ++spins > 32) { __nanosleep(64); spins = 32; }
            } while (cur != exp_seq);
        }
    }
}

__global__ void __launch_bounds__(256) k_hybrid_scatter_cold_iq(
    const HybridMoEDoorbell* __restrict__ doorbell,
    const uint32_t* __restrict__ d_expected_seq,
    float* __restrict__ moe_part8
) {
    if (d_expected_seq[0] == 0u) return;
    uint32_t n_pairs = d_expected_seq[1];
    int p = blockIdx.x;
    if ((uint32_t)p >= n_pairs) return;
    __shared__ int s_tok, s_slot;
    if (threadIdx.x == 0) {
        s_tok  = __ldcg(&doorbell->cold_tok[p]);
        s_slot = __ldcg(&doorbell->cold_slot[p]);
    }
    __syncthreads();
    const float4* src = reinterpret_cast<const float4*>(doorbell->out_f32[p]);
    float4* dst = reinterpret_cast<float4*>(moe_part8 + (size_t)(s_tok * 8 + s_slot) * HIDDEN_SIZE);
    int tid = threadIdx.x;
    dst[tid]       = __ldcg(&src[tid]);
    dst[tid + 256] = __ldcg(&src[tid + 256]);
}

__global__ void __launch_bounds__(256) k_prefill_scatter_cpu_iq(
    const HybridMoEDoorbell* __restrict__ doorbell,
    float* __restrict__ moe_part8,
    int n_pairs
) {
    const int p = blockIdx.x;
    if (p >= n_pairs) return;
    __shared__ int s_tok, s_slot;
    if (threadIdx.x == 0) {
        s_tok  = __ldcg(&doorbell->cold_tok[p]);
        s_slot = __ldcg(&doorbell->cold_slot[p]);
    }
    __syncthreads();
    const float4* src = reinterpret_cast<const float4*>(doorbell->out_f32[p]);
    float4* dst = reinterpret_cast<float4*>(moe_part8 + (size_t)(s_tok * 8 + s_slot) * HIDDEN_SIZE);
    const int tid = threadIdx.x;
    dst[tid]       = __ldcg(&src[tid]);
    dst[tid + 256] = __ldcg(&src[tid + 256]);
}
#endif

} // namespace q4iq
