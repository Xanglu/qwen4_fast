// ple_table_iq.hpp — external PLE n-gram GGUF table: metadata parse/validation, CPU row
// resolution (exact mirror of k_ple_lookup_iq's GPU hash), CPU dequant, and Linux O_DIRECT
// reader with bounded staging. Pure C++ (no CUDA), shared by qwen4_fast_iq and CPU tests.
//
// The PLE table is the first GGUF tensor: per_layer_token_embd.weight [128, rows]
// (ne0 = 128 fast axis => one row per n-gram head entry, row_bytes = 4 blocks):
//   IQ4_NL: 4 x 18 B = 72 B/row, Q8_0: 4 x 34 B = 136 B/row, BF16: 128 x 2 B = 256 B/row.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <cstdlib>

#include "model_format_iq.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <cerrno>
#include <sys/stat.h>
#include <sys/syscall.h>
#endif

namespace q4iq {

static inline uint32_t ple_fmt_of_type(uint32_t ggml_type) {
    if (ggml_type == GGML_TYPE_IQ4_NL) return PLE_FMT_IQ4_NL;
    if (ggml_type == GGML_TYPE_Q8_0)   return PLE_FMT_Q8_0;
    if (ggml_type == GGML_TYPE_BF16)   return PLE_FMT_BF16;
    return 0xFFFFFFFFu;
}
static inline const char* ple_fmt_name(uint32_t fmt) {
    switch (fmt) {
        case PLE_FMT_IQ4_NL: return "IQ4_NL";
        case PLE_FMT_Q8_0:   return "Q8_0";
        case PLE_FMT_BF16:   return "BF16";
    }
    return "?";
}

// ============================================================================
// GGUF first-tensor parse + PLE validation
// ============================================================================

struct PleGgufInfo {
    std::string tensor_name;
    uint32_t    ggml_type   = 0;
    uint64_t    data_off    = 0;   // absolute file offset of tensor data
    uint64_t    ne0 = 0, ne1 = 0;  // dims (ne0 = fast axis = row width)
    uint64_t    rows = 0;          // ne1
    uint32_t    row_bytes = 0;     // ne0 / blck * type_size
    uint64_t    table_bytes = 0;   // rows * row_bytes
    uint64_t    file_size = 0;
    std::string err;
};

static bool ple_parse_gguf(const std::string& path, PleGgufInfo& out, bool validate) {
    out = PleGgufInfo{};
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { out.err = "cannot open " + path; return false; }
    auto fail = [&](const std::string& m) { out.err = m; fclose(f); return false; };
    if (fseeko(f, 0, SEEK_END) != 0) return fail("cannot seek GGUF: " + path);
    const auto size = ftello(f);
    if (size < 0 || fseeko(f, 0, SEEK_SET) != 0) return fail("cannot size GGUF: " + path);
    out.file_size = (uint64_t)size;

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) return fail("not a GGUF: " + path);
    auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) { out.err = "truncated GGUF header"; return 0; } return v; };
    auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) { out.err = "truncated GGUF header"; return 0; } return v; };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t l = rd_u64();
        if (l > (1u << 20)) { out.err = "GGUF string too long"; return false; }
        s.resize((size_t)l);
        if (l && fread(&s[0], 1, (size_t)l, f) != l) { out.err = "truncated GGUF header"; return false; }
        return out.err.empty();
    };
    auto skip_bytes = [&](uint64_t n) {
        const auto pos = ftello(f);
        return out.err.empty() && pos >= 0 && (uint64_t)pos <= out.file_size &&
               n <= out.file_size - (uint64_t)pos && fseeko(f, (int64_t)n, SEEK_CUR) == 0;
    };
    std::function<bool(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt == 0 || vt == 1 || vt == 7) return skip_bytes(1);
        if (vt == 2 || vt == 3) return skip_bytes(2);
        if (vt == 4 || vt == 5 || vt == 6) return skip_bytes(4);
        if (vt == 10 || vt == 11 || vt == 12) return skip_bytes(8);
        if (vt == 8) return skip_bytes(rd_u64());
        if (vt != 9) return false;
        uint32_t et = rd_u32();
        uint64_t n = rd_u64();
        for (uint64_t i = 0; i < n; ++i) {
            if (!skip_val(et)) return false;
        }
        return out.err.empty();
    };

    uint32_t ver = rd_u32();
    if (ver < 2 || ver > 3) return fail("unsupported GGUF version " + std::to_string(ver) + ": " + path);
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k;
        if (!rd_str(k)) return fail(out.err);
        uint32_t vt = rd_u32();
        if (k == "general.alignment") {
            if (vt != 4) return fail("invalid GGUF general.alignment type: " + path);
            align = rd_u32();
        } else if (!skip_val(vt)) {
            return fail("invalid or truncated GGUF metadata: " + path);
        }
    }
    if (align == 0 || align % 8 != 0) return fail("invalid GGUF general.alignment: " + path);
    if (nt == 0) return fail("no tensors in GGUF: " + path);

    uint64_t tensor_off = 0;
    struct TensorRange { uint64_t offset, bytes; };
    std::vector<TensorRange> other_tensors;
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name;
        if (!rd_str(name)) return fail(out.err);
        uint32_t nd = rd_u32();
        if (nd > 4 || (i == 0 && validate && nd != 2))
            return fail("unsupported GGUF tensor rank in " + path);
        uint64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; ++d) ne[d] = rd_u64();
        uint32_t tt = rd_u32();
        uint64_t toff = rd_u64();
        if (!out.err.empty()) return fail(out.err);
        if (i == 0) {
            out.tensor_name = name;
            out.ggml_type = tt;
            out.ne0 = ne[0];
            out.ne1 = ne[1];
            tensor_off = toff;
        } else if (validate) {
            const size_t block = ggml_blck_size(tt), type_bytes = ggml_type_size(tt);
            if (block == 0 || type_bytes == 0 || ne[0] % block != 0)
                return fail("cannot determine GGUF tensor extent for '" + name + "': " + path);
            if (toff % align != 0 || toff > out.file_size)
                return fail("invalid GGUF tensor data offset for '" + name + "': " + path);
            ne[0] /= block;
            uint64_t bytes = type_bytes;
            const uint64_t limit = out.file_size - toff;
            for (uint64_t dim : ne) {
                if (dim == 0) return fail("cannot determine GGUF tensor extent for '" + name + "': " + path);
                if (bytes > limit / dim)
                    return fail("tensor '" + name + "' exceeds GGUF file extent: " + path);
                bytes *= dim;
            }
            other_tensors.push_back({toff, bytes});
        }
    }
    const auto pos = ftello(f);
    if (pos < 0 || (uint64_t)pos > out.file_size) return fail("truncated GGUF descriptors: " + path);
    const uint64_t cur = (uint64_t)pos;
    const uint64_t padding = (align - cur % align) % align;
    if (padding > out.file_size - cur || tensor_off % align != 0 ||
        tensor_off > out.file_size - cur - padding)
        return fail("invalid GGUF tensor data offset: " + path);
    const uint64_t data_start = cur + padding;
    out.data_off = data_start + tensor_off;
    fclose(f);

    if (!validate) return true;

    // parse phase is done and `f` is closed; validation only records the error
    auto verr = [&](const std::string& m) { out.err = m; return false; };

    if (out.tensor_name != "per_layer_token_embd.weight")
        return verr("PLE GGUF first tensor is '" + out.tensor_name + "', expected per_layer_token_embd.weight: " + path);
    if (out.ne0 != (uint64_t)PLE_HEAD_DIM)
        return verr("PLE GGUF ne[0]=" + std::to_string(out.ne0) + ", expected 128: " + path);
    if (out.ggml_type != GGML_TYPE_IQ4_NL && out.ggml_type != GGML_TYPE_Q8_0 && out.ggml_type != GGML_TYPE_BF16)
        return verr("PLE GGUF tensor type " + std::to_string(out.ggml_type) +
                    " unsupported (supported: IQ4_NL, Q8_0, BF16): " + path);
    out.rows = out.ne1;
    out.row_bytes = (uint32_t)((out.ne0 / ggml_blck_size(out.ggml_type)) * ggml_type_size(out.ggml_type));
    if (out.rows == 0 || out.rows > (out.file_size - out.data_off) / out.row_bytes)
        return verr("invalid PLE GGUF row count or truncated table: " + path);
    out.table_bytes = out.rows * out.row_bytes;
    const uint64_t data_bytes = out.file_size - data_start;
    const uint64_t ple_end = tensor_off + out.table_bytes;
    for (const auto& tensor : other_tensors) {
        if (tensor.offset > data_bytes || tensor.bytes > data_bytes - tensor.offset)
            return verr("another tensor exceeds GGUF file extent: " + path);
        if (tensor.offset < ple_end && tensor_off < tensor.offset + tensor.bytes)
            return verr("tensor at relative offset " + std::to_string(tensor.offset) + " overlaps PLE: " + path);
    }
    return true;
}

// ============================================================================
// CPU row resolution — exact mirror of the k_ple_lookup_iq RAM-mode hash
// (linear sliding window, EOS boundary reset, TreeSpec ple_prev indirection).
// ============================================================================
static void ple_resolve_rows(const int64_t* tok, int B, const int64_t* prev2, const TreeSpecIQ* ts,
                             const int64_t* mult, const int64_t* offs, const int64_t* vsz,
                             int64_t* out_rows /* [B*16] token-major, head-major */) {
    for (int b = 0; b < B; ++b) {
        int64_t t0 = tok[b];
        int64_t t1, t2;
        if (ts != nullptr && !ts->is_linear) {
            int p0 = (int)ts->ple_prev[b][0];
            int p1 = (int)ts->ple_prev[b][1];
            t2 = (p0 >= 0) ? tok[p0] : prev2[2 + p0];
            t1 = (p1 >= 0) ? tok[p1] : prev2[2 + p1];
        } else {
            t1 = (b >= 1) ? tok[b - 1] : prev2[1];
            t2 = (b >= 2) ? tok[b - 2] : ((b == 1) ? prev2[1] : prev2[0]);
        }
        if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
        for (int h = 0; h < PLE_NUM_HEADS; ++h) {
            int64_t mixed = (t0 * mult[0]) ^ (t1 * mult[1]);
            if (h >= 8) mixed ^= (t2 * mult[2]);
            int64_t vs = vsz[h];
            int64_t rem = mixed % vs;
            if (rem < 0) rem += vs;
            out_rows[(size_t)b * PLE_NUM_HEADS + h] = rem + offs[h];
        }
    }
}

// ============================================================================
// CPU dequant (one row = PLE_HEAD_DIM elements) for row checks / tests
// ============================================================================
// Host copy of kvalues_iq4nl (ggml-common.h) for CPU decode — used by tests/row-checks.
static const int8_t kvalues_iq4nl_host[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                               1,   13,  25, 38, 53, 69, 89, 113};

static inline uint16_t ple_f32_to_bf16_rn(float v) {
    // round-to-nearest-even f32 -> bf16 (host mirror of __float2bfloat16)
    uint32_t u;
    memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);  // NaN/Inf passthrough
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float ple_f16_to_f32(uint16_t h) {
    // IEEE half -> float (host mirror of __half2float; scale fields are ggml_half)
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;  // +-0
        } else {          // subnormal -> normalized
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; exp--; }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);  // inf/NaN
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static void ple_dequant_row_cpu(uint32_t fmt, const uint8_t* row, float* out128) {
    if (fmt == PLE_FMT_BF16) {
        // bf16 -> f32 is exact: bits << 16
        for (int d = 0; d < PLE_HEAD_DIM; ++d) {
            uint16_t bits = (uint16_t)row[(size_t)d * 2] | ((uint16_t)row[(size_t)d * 2 + 1] << 8);
            uint32_t u = (uint32_t)bits << 16;
            memcpy(&out128[d], &u, 4);
        }
        return;
    }
    const uint32_t blk_bytes = (fmt == PLE_FMT_Q8_0) ? 34 : 18;
    for (int d = 0; d < PLE_HEAD_DIM; ++d) {
        int blk = d >> 5, inb = d & 31;
        const uint8_t* bp = row + (size_t)blk * blk_bytes;
        float scale = ple_f16_to_f32((uint16_t)(bp[0] | (bp[1] << 8)));
        float val;
        if (fmt == PLE_FMT_IQ4_NL) {
            uint8_t byte_q = bp[2 + (inb & 15)];
            int nib = (inb < 16) ? (byte_q & 0xF) : (byte_q >> 4);
            val = scale * (float)kvalues_iq4nl_host[nib];
        } else {
            val = scale * (float)(int8_t)bp[2 + inb];
        }
        out128[d] = val;
    }
}

struct PleReadStats {
    uint64_t rows = 0, hits = 0, blocks = 0, bytes = 0;
    double io_ms = 0;
};

static constexpr size_t PLE_DIRECT_CACHE_DEFAULT = 262144;
static constexpr size_t PLE_DIRECT_CACHE_MAX = 524288;

// ============================================================================
// Linux O_DIRECT reader: one fd, persistent pread worker pool, bounded staging
// ============================================================================
#if defined(__linux__)

struct PleDirect {
    std::string path;
    int      fd = -1;      // O_DIRECT
    int      fd_buf = -1;  // plain buffered fd for the file-tail partial block (O_DIRECT needs full blocks)
    uint64_t tensor_off = 0;
    uint64_t rows_total = 0;
    uint64_t file_size = 0;
    uint32_t row_bytes = 0;
    uint32_t alg = 4096;          // logical read block size and arena stride
    uint32_t fmt = PLE_FMT_IQ4_NL;

    // bounded read arena (n_blocks * alg) + staging happens in caller-owned pinned buffer
    uint8_t* arena = nullptr;
    size_t   arena_blocks = 0;

    // A FIFO of complete rows. The reader is used by one caller at a time.
    size_t cache_next = 0;
    std::unordered_map<uint32_t, uint32_t> cache_map;
    std::vector<uint32_t> cache_keys;
    std::vector<uint8_t> cache_data;
    PleReadStats* stats = nullptr;

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_bulk, cv_done;
    size_t small_workers = 0;
    bool bulk_batch = false;
    const std::vector<uint32_t>* blocks = nullptr;  // set by main per batch, stable until done
    uint64_t gen = 0;                               // batch generation (pool handshake)
    std::atomic<size_t> next_idx{0}, done_cnt{0};
    bool quit = false;
    std::atomic<bool> io_failed{false};
    std::string io_err;

    bool open(const std::string& p, const PleGgufInfo& info, std::string& err) {
        path = p;
        tensor_off = info.data_off;
        rows_total = info.rows;
        file_size = info.file_size;
        row_bytes = info.row_bytes;
        fmt = ple_fmt_of_type(info.ggml_type);
        fd = ::open(p.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            err = "open(O_DIRECT) failed for " + p + ": " + strerror(errno) +
                  " (filesystem does not support O_DIRECT? use --ple-io ram)";
            return false;
        }
        alg = 4096;
#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
        struct statx stx{};
        if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 &&
            (stx.stx_mask & STATX_DIOALIGN)) {
            const uint32_t mem = stx.stx_dio_mem_align, off = stx.stx_dio_offset_align;
            if (mem == 0 && off == 0) {
                err = "statx reports that the file does not support direct I/O: " + p;
                return false;
            }
            if (mem == 0 || off == 0) {
                err = "statx reports inconsistent direct-I/O alignment (memory=" + std::to_string(mem) +
                      ", offset=" + std::to_string(off) + "): " + p;
                return false;
            }
            alg = std::max({alg, mem, off});
            // Every block's address and file offset advance by the same stride.
            if (alg > 65536 || (alg & (alg - 1)) || alg % sizeof(void*) || alg % mem || alg % off) {
                err = "unsupported direct-I/O alignment (memory=" + std::to_string(mem) +
                      ", offset=" + std::to_string(off) + "): " + p;
                return false;
            }
        }
#endif
        if (row_bytes == 0 || row_bytes > alg) {
            err = "PLE row size does not fit direct-I/O block size " + std::to_string(alg);
            return false;
        }
        if ((tensor_off + info.table_bytes - 1) / alg > UINT32_MAX) {
            err = "PLE table exceeds direct-I/O block index range: " + p;
            return false;
        }
        fd_buf = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_buf < 0) {
            err = "cannot open buffered PLE tail reader for " + p + ": " + strerror(errno);
            return false;
        }
        small_workers = std::min<size_t>(8, std::max<size_t>(2, std::thread::hardware_concurrency() / 2));
        for (size_t i = 0; i < 4 * small_workers; ++i) {
            workers.emplace_back([this, bulk_only = i >= small_workers]() { worker_loop(bulk_only); });
        }
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_work.notify_all();
        cv_bulk.notify_all();
        for (auto& t : workers) t.join();
        workers.clear();
        free(arena); arena = nullptr; arena_blocks = 0;
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (fd_buf >= 0) { ::close(fd_buf); fd_buf = -1; }
    }

    ~PleDirect() { close(); }

    void worker_loop(bool bulk_only) {
        auto& wake = bulk_only ? cv_bulk : cv_work;
        uint64_t seen = 0;
        for (;;) {
            const std::vector<uint32_t>* my = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                wake.wait(lk, [&] { return quit || (gen != seen && (!bulk_only || bulk_batch)); });
                if (quit) return;
                seen = gen;
                my = blocks;
            }
            for (;;) {
                size_t i = next_idx.fetch_add(1);
                if (i >= my->size()) break;
                uint64_t off = (uint64_t)(*my)[i] * alg;  // absolute alg-aligned file offset
                uint8_t* dst = arena + i * alg;
                size_t done = 0;
                size_t want = (off >= file_size) ? 0 : std::min<size_t>(alg, (size_t)std::min<uint64_t>(alg, file_size - off));
                int rfd = (want < alg) ? fd_buf : fd;  // partial tail block: buffered fd (O_DIRECT length must be block-aligned)
                while (done < want) {
                    ssize_t g = ::pread(rfd, dst + done, want - done, (off_t)(off + done));
                    if (g < 0) {
                        if (errno == EINTR) continue;
                        if (!io_failed.exchange(true)) io_err = std::string("pread failed at block ") +
                            std::to_string((*my)[i]) + ": " + strerror(errno);
                        break;
                    }
                    if (g == 0) {
                        if (!io_failed.exchange(true)) io_err = "pread hit EOF (truncated PLE table)";
                        break;
                    }
                    done += (size_t)g;
                }
                if (want < alg) memset(dst + want, 0, alg - want);  // tail block: zero-pad past EOF
                if (done < want) next_idx.store(my->size());  // short read: bail out of remaining reads
            }
            {
                std::lock_guard<std::mutex> lk(mu);  // predicate under mu: no lost wakeup
                done_cnt.fetch_add(1);
            }
            cv_done.notify_all();
        }
    }

    bool preload_table(std::string&, double* out_sec = nullptr, uint64_t* out_bytes = nullptr) {
        if (out_sec) *out_sec = 0.0;
        if (out_bytes) *out_bytes = 0;
        return true;
    }

    bool set_row_cache(size_t cap_rows, std::string& err) {
        if (cap_rows > PLE_DIRECT_CACHE_MAX || (cap_rows && (fd < 0 || rows_total > UINT32_MAX))) {
            err = "unsupported PLE row cache capacity or table";
            return false;
        }
        cache_map.clear();
        cache_next = 0;
        try {
            cache_keys.assign(cap_rows, UINT32_MAX);
            cache_data.resize(cap_rows * row_bytes);
            cache_map.reserve(cap_rows);
        } catch (const std::bad_alloc&) {
            cache_keys.clear();
            cache_data.clear();
            cache_map.clear();
            err = "failed to allocate a " + std::to_string(cap_rows) + "-row PLE cache";
            return false;
        }
        return true;
    }

    // Reads `rows[n]` (validated table row indices) into dst[n * row_bytes] using O_DIRECT.
    bool read_rows(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool use_cache = true) {
        if (stats) return read_batch<true>(rows, n, dst, err, use_cache);
        return read_batch<false>(rows, n, dst, err, use_cache);
    }

    template<bool measure>
    bool read_batch(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool use_cache) {
        if (n == 0) return true;
        if constexpr (measure) stats->rows += n;
        io_failed = false;
        io_err.clear();
        // Freeze hits before collecting both blocks of each crossing miss.
        const bool cached = use_cache && !cache_keys.empty();
        std::vector<uint32_t> row_slots;
        if (cached) row_slots.resize(n, UINT32_MAX);
        std::vector<uint32_t> blocks_v;
        blocks_v.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            int64_t r = rows[i];
            if (r < 0 || (uint64_t)r >= rows_total) { err = "row index out of range"; return false; }
            if (cached) {
                auto it = cache_map.find((uint32_t)r);
                if (it != cache_map.end()) {
                    row_slots[i] = it->second;
                    if constexpr (measure) ++stats->hits;
                    continue;
                }
            }
            uint64_t off = tensor_off + (uint64_t)r * row_bytes;
            blocks_v.push_back((uint32_t)(off / alg));
            if (off % alg + row_bytes > alg) blocks_v.push_back((uint32_t)(off / alg + 1));
        }
        std::sort(blocks_v.begin(), blocks_v.end());
        blocks_v.erase(std::unique(blocks_v.begin(), blocks_v.end()), blocks_v.end());
        if (!blocks_v.empty()) {
            // 2. ensure arena
            if (arena_blocks < blocks_v.size()) {
                free(arena);
                arena_blocks = blocks_v.size();
                if (posix_memalign((void**)&arena, alg, arena_blocks * (size_t)alg) != 0) {
                    arena = nullptr; arena_blocks = 0;
                    err = "failed to allocate direct-I/O arena";
                    return false;
                }
            }
            // Keep the extra I/O workers asleep for small decode/verify batches.
            using Clock = std::chrono::steady_clock;
            Clock::time_point start;
            if constexpr (measure) start = Clock::now();
            const bool bulk = blocks_v.size() >= 256;
            const size_t participants = bulk ? workers.size() : small_workers;
            {
                std::lock_guard<std::mutex> lk(mu);
                next_idx.store(0);
                done_cnt.store(0);
                gen++;
                bulk_batch = bulk;
                blocks = &blocks_v;
                cv_work.notify_all();
                if (bulk) cv_bulk.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&] { return done_cnt.load() == participants; });
            }
            if (io_failed) { err = io_err; return false; }
            if constexpr (measure) {
                stats->io_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                stats->blocks += blocks_v.size();
                // Successful reads fill every unique block except the buffered EOF tail.
                uint64_t last = uint64_t(blocks_v.back()) * alg;
                stats->bytes += (blocks_v.size() - 1) * uint64_t(alg) + std::min<uint64_t>(alg, file_size - last);
            }
        }
        // 3. assemble rows into the caller's (pinned) staging buffer; cache hits come
        //    from the row cache, misses from the arena.
        for (size_t i = 0; i < n; ++i) {
            int64_t r = rows[i];
            uint8_t* d = dst + i * row_bytes;
            if (cached && row_slots[i] != UINT32_MAX) {
                memcpy(d, cache_data.data() + (size_t)row_slots[i] * row_bytes, row_bytes);
                continue;
            }
            uint64_t off = tensor_off + (uint64_t)r * row_bytes;
            uint64_t b0 = off / alg;
            size_t   in  = (size_t)(off % alg);
            size_t   slot = (size_t)(std::lower_bound(blocks_v.begin(), blocks_v.end(), (uint32_t)b0) - blocks_v.begin());
            const uint8_t* src = arena + slot * alg + in;
            if (in + row_bytes <= alg) {
                memcpy(d, src, row_bytes);
            } else {
                size_t first = alg - in;
                memcpy(d, src, first);
                memcpy(d + first, arena + (slot + 1) * alg, row_bytes - first);
            }
        }
        // 4. insert this batch's misses only after every row was assembled, so cache
        //    eviction can never overwrite a hit slot still pending in step 3.
        if (cached) {
            for (size_t i = 0; i < n; ++i) {
                if (row_slots[i] != UINT32_MAX) continue;
                uint32_t row = (uint32_t)rows[i];
                if (cache_map.find(row) != cache_map.end()) continue;
                uint32_t old = cache_keys[cache_next];
                if (old != UINT32_MAX) cache_map.erase(old);
                memcpy(cache_data.data() + cache_next * row_bytes, dst + i * row_bytes, row_bytes);
                cache_keys[cache_next] = row;
                cache_map.emplace(row, (uint32_t)cache_next);
                cache_next = (cache_next + 1) % cache_keys.size();
            }
        }
        return true;
    }

};


#elif defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// Windows unpinned NVMe-mmap reader for `--ple-io direct`:
// Maps the PLE GGUF read-only via CreateFileMappingA / MapViewOfFile WITHOUT cudaHostRegister,
// keeping pinned host RAM usage at 0 GiB (avoids WDDM GART / pinned-RAM OOM on 32 GiB Windows hosts
// while leveraging the OS standby file cache for hot rows).
static std::vector<int> ple_io_worker_cpus() {
    std::vector<int> primary, allowed, siblings;
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool has_aff = GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0;
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const int ncpu = (int)si.dwNumberOfProcessors;
    for (int i = 0; i < ncpu && i < 64; ++i)
        if (!has_aff || (proc_mask & ((DWORD_PTR)1 << i))) allowed.push_back(i);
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
                            if (_BitScanForward64(&bit, (unsigned long long)mask)) primary.push_back((int)bit);
                        }
                    }
                }
                if (info->Size == 0) break;
                off += info->Size;
            }
        }
    }
    for (int c : allowed)
        if (std::find(primary.begin(), primary.end(), c) == primary.end()) siblings.push_back(c);
    return siblings;
}

struct PleDirect {
    int            fd         = -1;
    uint32_t       alg        = 4096;
    uint64_t       rows_total = 0;
    uint64_t       tensor_off = 0;
    uint64_t       file_size  = 0;
    uint32_t       row_bytes  = 0;
    HANDLE         h_file     = INVALID_HANDLE_VALUE;
    HANDLE         h_dio      = INVALID_HANDLE_VALUE;
    HANDLE         h_ovl      = INVALID_HANDLE_VALUE;   // buffered overlapped reader from OS cache
    std::vector<HANDLE>     ovl_events;
    std::vector<OVERLAPPED> ovl_ovs;
    std::string    file_path;
    bool           preloaded  = false;
    bool           map_prefaulted = false;
    HANDLE         h_map      = nullptr;
    const uint8_t* map_base   = nullptr;
    const uint8_t* tbl_base   = nullptr;
    PleReadStats*  stats      = nullptr;
    // Windows overlapped unbuffered reader for small (decode) batches.
    std::vector<HANDLE>     dio_events;
    std::vector<OVERLAPPED> dio_ovs;
    std::vector<int>        dio_slot_block;
    std::vector<uint8_t>    dio_slot_async;
    std::vector<uint64_t>   dio_blocks;
    uint8_t*                dio_arena = nullptr;
    size_t                  dio_arena_bytes = 0;
    size_t                  dio_arena_cap = 0;

    // Decode stages 128 scattered rows per verify step. When those pages are not in the
    // Windows standby cache, a single thread serializes up to 128 page-ins; a small pool
    // issues the faults concurrently (and still does plain cached copies when warm).
    std::vector<std::thread> io_workers;
    std::mutex               io_mu;
    std::condition_variable  io_cv_work, io_cv_done;
    const int64_t* io_rows = nullptr;
    uint8_t*       io_dst  = nullptr;
    size_t         io_n    = 0;
    uint64_t       io_gen  = 0;
    std::atomic<size_t> io_next{0}, io_done{0};
    bool io_quit = false;
    int  io_worker_count = 0;

    // Host-side row cache + reusable prefetch/miss buffers (Windows previously relied only
    // on the OS standby cache and had no row cache, unlike the Linux O_DIRECT path).
    std::vector<int64_t> cache_keys;
    std::vector<uint8_t> cache_data;
    std::unordered_map<int64_t, uint32_t> cache_map;
    size_t cache_next = 0;
    std::vector<int> io_miss_idx;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> prefetch_ranges;

    ~PleDirect() { close(); }

    bool open(const std::string& p, const PleGgufInfo& info, std::string& err) {
        close();
        file_path = p;
        preloaded = false;
        map_prefaulted = false;
        h_file = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            err = "CreateFileA failed for PLE file: " + p;
            return false;
        }
        // Buffered overlapped reader: when the table is preloaded into the OS cache,
        // reads copy straight from the system cache without process PTE faults.
        h_ovl = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
        if (h_ovl != INVALID_HANDLE_VALUE) {
            const int K = 48;
            ovl_events.resize(K);
            ovl_ovs.resize(K);
            bool ok = true;
            for (int k = 0; k < K; ++k) {
                ovl_events[k] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
                if (!ovl_events[k]) { ok = false; break; }
            }
            if (!ok) {
                for (auto h : ovl_events) if (h) CloseHandle(h);
                ovl_events.clear(); ovl_ovs.clear();
                CloseHandle(h_ovl); h_ovl = INVALID_HANDLE_VALUE;
            }
        }
        h_map = CreateFileMappingA(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            close();
            err = "CreateFileMappingA failed for PLE file: " + p;
            return false;
        }
        map_base = reinterpret_cast<const uint8_t*>(MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0));
        if (!map_base) {
            close();
            err = "MapViewOfFile failed for PLE file: " + p;
            return false;
        }
        rows_total = info.rows;
        tensor_off = info.data_off;
        file_size  = info.file_size;
        row_bytes  = info.row_bytes;
        tbl_base   = map_base + info.data_off;
        h_dio = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h_dio != INVALID_HANDLE_VALUE) {
            const int K = 32;
            dio_events.resize(K);
            dio_ovs.resize(K);
            dio_slot_block.assign(K, -1);
            dio_slot_async.assign(K, 0);
            bool ok = true;
            for (int k = 0; k < K; ++k) {
                dio_events[k] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
                if (!dio_events[k]) { ok = false; break; }
            }
            if (!ok) {
                for (auto h : dio_events) if (h) CloseHandle(h);
                dio_events.clear(); dio_ovs.clear();
                CloseHandle(h_dio); h_dio = INVALID_HANDLE_VALUE;
            }
        }
        if (const char* e = std::getenv("QWEN4_PLE_IO_THREADS")) {
            io_worker_count = std::atoi(e);
        } else {
            // With the OS file cache preloaded, serial copies are ~0.2 ms and waking
            // helper threads costs ~1.4 ms on this Windows host. Keep the pool off by
            // default; QWEN4_PLE_IO_THREADS can re-enable it for cold/unbuffered runs.
            io_worker_count = 0;
        }
        if (io_worker_count < 0) io_worker_count = 0;
        if (io_worker_count > 32) io_worker_count = 32;
        const std::vector<int> io_cpus = ple_io_worker_cpus();
        io_quit = false;
        io_workers.reserve((size_t)io_worker_count);
        for (int t = 0; t < io_worker_count; ++t) {
            const int cpu = io_cpus.empty() ? -1 : io_cpus[(size_t)t % io_cpus.size()];
            io_workers.emplace_back([this, cpu]() {
                if (cpu >= 0 && cpu < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << cpu);
                io_worker_loop();
            });
        }
        return true;
    }

    bool set_row_cache(size_t cap_rows, std::string& err) {
        cache_keys.clear(); cache_data.clear(); cache_map.clear(); cache_next = 0;
        if (cap_rows == 0) return true;
        if (cap_rows > PLE_DIRECT_CACHE_MAX) {
            err = "unsupported PLE row cache capacity";
            return false;
        }
        try {
            cache_keys.assign(cap_rows, (int64_t)-1);
            cache_data.resize(cap_rows * (size_t)row_bytes);
            cache_map.reserve(cap_rows);
        } catch (const std::bad_alloc&) {
            cache_keys.clear(); cache_data.clear(); cache_map.clear();
            err = "failed to allocate PLE row cache";
            return false;
        }
        return true;
    }
    // Warm the OS file cache for the full PLE table so later scattered row reads
    // are RAM-speed instead of cold NVMe page faults. Pages remain reclaimable.
    bool preload_table(std::string& err, double* out_sec = nullptr, uint64_t* out_bytes = nullptr) {
        if (!tbl_base) { err = "PLE mmap not open"; return false; }
        if (preloaded) return true;
        auto t0 = std::chrono::steady_clock::now();
        HANDLE hf = CreateFileA(file_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) { err = "cannot open PLE file for preload"; return false; }
        LARGE_INTEGER li; li.QuadPart = (LONGLONG)tensor_off;
        if (!SetFilePointerEx(hf, li, nullptr, FILE_BEGIN)) { CloseHandle(hf); err = "PLE preload seek failed"; return false; }
        const size_t CHUNK = 8u << 20;
        std::vector<uint8_t> buf(CHUNK);
        uint64_t rem = rows_total * (uint64_t)row_bytes;
        if (const char* mbe = std::getenv("QWEN4_PLE_PRELOAD_MB")) {
            long long mb = atoll(mbe);
            if (mb > 0) rem = std::min<uint64_t>(rem, (uint64_t)mb << 20);
        }
        const uint64_t rem_total = rem;
        while (rem > 0) {
            DWORD want = (DWORD)std::min<uint64_t>(rem, CHUNK);
            DWORD got = 0;
            if (!ReadFile(hf, buf.data(), want, &got, nullptr) || got == 0) {
                CloseHandle(hf);
                err = "PLE preload read failed";
                return false;
            }
            rem -= got;
        }
        CloseHandle(hf);
        preloaded = true;
        stop_workers();
        if (out_sec) *out_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (out_bytes) *out_bytes = rem_total;
        return true;
    }
    size_t row_cache_rows() const { return cache_keys.size(); }

    // Resolve process PTEs for the entire mapped tensor once (pairs with preload_table so
    // subsequent row copies are plain RAM memcpy instead of per-batch PTE soft faults).
    bool prefault_table(std::string& err, double* out_sec = nullptr) {
        if (!tbl_base) { err = "PLE mmap not open"; return false; }
        if (map_prefaulted) { if (out_sec) *out_sec = 0.0; return true; }
        auto t0 = std::chrono::steady_clock::now();
        const uint64_t total = rows_total * (uint64_t)row_bytes;
        const uint64_t CHUNK = 256ULL << 20;
        for (uint64_t off = 0; off < total; off += CHUNK) {
            WIN32_MEMORY_RANGE_ENTRY e;
            e.VirtualAddress = const_cast<uint8_t*>(tbl_base + off);
            e.NumberOfBytes = (SIZE_T)std::min<uint64_t>(CHUNK, total - off);
            if (!PrefetchVirtualMemory(GetCurrentProcess(), 1, &e, 0)) {
                err = "PLE prefault failed";
                return false;
            }
        }
        map_prefaulted = true;
        if (out_sec) *out_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    void stop_workers() {
        if (io_workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(io_mu);
            io_quit = true;
            io_gen++;
        }
        io_cv_work.notify_all();
        for (auto& th : io_workers) if (th.joinable()) th.join();
        io_workers.clear();
        io_worker_count = 0;
    }

    void close() {
        stop_workers();
        if (h_dio != INVALID_HANDLE_VALUE) { CloseHandle(h_dio); h_dio = INVALID_HANDLE_VALUE; }
        if (h_ovl != INVALID_HANDLE_VALUE) { CloseHandle(h_ovl); h_ovl = INVALID_HANDLE_VALUE; }
        for (auto h : ovl_events) if (h) CloseHandle(h);
        ovl_events.clear(); ovl_ovs.clear();
        for (auto h : dio_events) if (h) CloseHandle(h);
        dio_events.clear(); dio_ovs.clear(); dio_slot_block.clear(); dio_slot_async.clear();
        if (dio_arena) { VirtualFree(dio_arena, 0, MEM_RELEASE); dio_arena = nullptr; }
        dio_arena_bytes = dio_arena_cap = 0;
        if (map_base) { UnmapViewOfFile(map_base); map_base = nullptr; tbl_base = nullptr; }
        if (h_map)    { CloseHandle(h_map); h_map = nullptr; }
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
    }

    void io_run_slice() {
        const size_t rb = row_bytes;
        const uint8_t* base = tbl_base;
        const int64_t* rows = io_rows;
        uint8_t* dst = io_dst;
        const size_t n = io_n;
        for (;;) {
            size_t j = io_next.fetch_add(1, std::memory_order_relaxed);
            if (j >= n) break;
            size_t i = (size_t)io_miss_idx[j];
            memcpy(dst + i * rb, base + (size_t)rows[i] * rb, rb);
        }
    }

    void io_worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(io_mu);
                io_cv_work.wait(lk, [&]() { return io_quit || io_gen != seen; });
                if (io_quit) return;
                seen = io_gen;
            }
            io_run_slice();
            {
                std::lock_guard<std::mutex> lk(io_mu);
                io_done.fetch_add(1, std::memory_order_release);
                if (io_done.load(std::memory_order_relaxed) == (size_t)io_worker_count)
                    io_cv_done.notify_all();
            }
        }
    }

    bool read_miss_blocks_unbuffered(const int64_t* rows, uint8_t* dst, std::string& err) {
        const size_t rb = row_bytes;
        const size_t n_miss = io_miss_idx.size();
        dio_blocks.clear();
        dio_blocks.reserve(n_miss * 2);
        for (size_t j = 0; j < n_miss; ++j) {
            const int64_t r = rows[io_miss_idx[j]];
            const uint64_t off = tensor_off + (uint64_t)r * rb;
            const uint64_t b0 = off >> 12;
            dio_blocks.push_back(b0);
            if ((size_t)(off & 4095) + rb > 4096) dio_blocks.push_back(b0 + 1);
        }
        std::sort(dio_blocks.begin(), dio_blocks.end());
        dio_blocks.erase(std::unique(dio_blocks.begin(), dio_blocks.end()), dio_blocks.end());
        const size_t nb = dio_blocks.size();
        const size_t need = nb * 4096;
        if (need > dio_arena_cap) {
            if (dio_arena) VirtualFree(dio_arena, 0, MEM_RELEASE);
            dio_arena = reinterpret_cast<uint8_t*>(VirtualAlloc(nullptr, need, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            dio_arena_cap = dio_arena ? need : 0;
            if (!dio_arena) { err = "VirtualAlloc PLE read arena failed"; return false; }
        }
        dio_arena_bytes = need;
        const int K = (int)dio_events.size();
        auto fill_from_map = [&](size_t bj) {
            const uint64_t off = dio_blocks[bj] * 4096ULL;
            uint8_t* d = dio_arena + bj * 4096;
            if (off < file_size) {
                const size_t avail = (size_t)std::min<uint64_t>(4096, file_size - off);
                memcpy(d, map_base + off, avail);
                if (avail < 4096) memset(d + avail, 0, 4096 - avail);
            } else {
                memset(d, 0, 4096);
            }
        };
        auto issue = [&](int slot, size_t bj) {
            dio_slot_block[slot] = (int)bj;
            ResetEvent(dio_events[slot]);
            OVERLAPPED& o = dio_ovs[slot];
            memset(&o, 0, sizeof(o));
            o.hEvent = dio_events[slot];
            const uint64_t off = dio_blocks[bj] * 4096ULL;
            if (off + 4096 > file_size) {
                fill_from_map(bj);
                dio_slot_async[slot] = 0;
                SetEvent(dio_events[slot]);
                return;
            }
            o.Offset = (DWORD)(off & 0xFFFFFFFFULL);
            o.OffsetHigh = (DWORD)(off >> 32);
            BOOL ok = ReadFile(h_dio, dio_arena + bj * 4096, 4096, nullptr, &o);
            if (ok) {
                dio_slot_async[slot] = 0;
                SetEvent(dio_events[slot]);
            } else if (GetLastError() == ERROR_IO_PENDING) {
                dio_slot_async[slot] = 1;
            } else {
                CancelIoEx(h_dio, &o);
                fill_from_map(bj);
                dio_slot_async[slot] = 0;
                SetEvent(dio_events[slot]);
            }
        };
        size_t next_blk = 0, completed = 0;
        for (int s = 0; s < K && next_blk < nb; ++s) issue(s, next_blk++);
        while (completed < nb) {
            DWORD w = WaitForMultipleObjects((DWORD)K, dio_events.data(), FALSE, INFINITE);
            if (w < WAIT_OBJECT_0 || w >= WAIT_OBJECT_0 + (DWORD)K) {
                err = "WaitForMultipleObjects failed in PLE unbuffered reader";
                return false;
            }
            const int s = (int)(w - WAIT_OBJECT_0);
            const int bj = dio_slot_block[s];
            if (bj < 0) { err = "PLE unbuffered slot state error"; return false; }
            if (dio_slot_async[s]) {
                DWORD got = 0;
                BOOL ok = GetOverlappedResult(h_dio, &dio_ovs[s], &got, FALSE);
                if (!ok || got != 4096) {
                    fill_from_map((size_t)bj);
                }
            }
            completed++;
            if (next_blk < nb) {
                issue(s, next_blk++);
            } else {
                ResetEvent(dio_events[s]);
                dio_slot_block[s] = -1;
            }
        }
        for (size_t j = 0; j < n_miss; ++j) {
            const size_t i = (size_t)io_miss_idx[j];
            const int64_t r = rows[i];
            const uint64_t off = tensor_off + (uint64_t)r * rb;
            const uint64_t b0 = off >> 12;
            const size_t in = (size_t)(off & 4095);
            const size_t bj = (size_t)(std::lower_bound(dio_blocks.begin(), dio_blocks.end(), b0) - dio_blocks.begin());
            const uint8_t* src = dio_arena + bj * 4096 + in;
            uint8_t* d = dst + i * rb;
            if (in + rb <= 4096) {
                memcpy(d, src, rb);
            } else {
                const size_t first = 4096 - in;
                memcpy(d, src, first);
                const size_t bj2 = bj + 1;
                memcpy(d + first, dio_arena + bj2 * 4096, rb - first);
            }
        }
        return true;
    }

    bool read_rows(const int64_t* rows, size_t n, uint8_t* dst, std::string& err, bool count_stats = true) {
        if (!tbl_base) { err = "PLE mmap not open"; return false; }
        for (size_t i = 0; i < n; ++i) {
            const int64_t r = rows[i];
            if (r < 0 || (uint64_t)r >= rows_total) {
                err = "PLE row out of bounds";
                return false;
            }
        }
        if (count_stats && stats) {
            stats->rows += n;
            stats->bytes += n * row_bytes;
        }
        if (n == 0) return true;
        const size_t rb = row_bytes;
        const bool cached = !cache_keys.empty();
        io_miss_idx.clear();
        if (cached) io_miss_idx.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const int64_t r = rows[i];
            if (cached) {
                auto it = cache_map.find(r);
                if (it != cache_map.end()) {
                    memcpy(dst + i * rb, cache_data.data() + (size_t)it->second * rb, rb);
                    if (count_stats && stats) ++stats->hits;
                    continue;
                }
            }
            io_miss_idx.push_back((int)i);
        }
        const size_t n_miss = io_miss_idx.size();
        if (n_miss == 0) return true;

        static const bool async_unbuffered = []() {
            const char* e = std::getenv("QWEN4_PLE_ASYNC");
            return e && e[0] != '0';  // opt-in; mapped page cache path is faster on this host
        }();
        if (async_unbuffered && h_dio != INVALID_HANDLE_VALUE && n <= 1024) {
            if (!read_miss_blocks_unbuffered(rows, dst, err)) return false;
            if (cached) {
                for (size_t j = 0; j < n_miss; ++j) {
                    const size_t i = (size_t)io_miss_idx[j];
                    const int64_t r = rows[i];
                    if (cache_map.find(r) != cache_map.end()) continue;
                    const int64_t old = cache_keys[cache_next];
                    if (old >= 0) cache_map.erase(old);
                    memcpy(cache_data.data() + cache_next * rb, dst + i * rb, rb);
                    cache_keys[cache_next] = r;
                    cache_map.emplace(r, (uint32_t)cache_next);
                    cache_next = (cache_next + 1) % cache_keys.size();
                }
            }
            return true;
        }

        static const bool ple_trace = []() { return std::getenv("QWEN4_PLE_TRACE") != nullptr; }();
        auto trace_t0 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        static const bool use_win_readfile = []() {
            const char* e = std::getenv("QWEN4_PLE_WIN_READFILE");
            return e && e[0] == '1';
        }();
        if (preloaded && h_ovl != INVALID_HANDLE_VALUE && use_win_readfile) {
            // Batched overlapped ReadFile straight from the OS cache: cache hits copy
            // synchronously, occasional misses overlap in parallel; no mmap PTE faults.
            const size_t BATCH = ovl_events.size();
            std::vector<uint8_t> pending_j(BATCH);
            for (size_t base = 0; base < n_miss; base += BATCH) {
                const size_t cnt = std::min(BATCH, n_miss - base);
                size_t np = 0;
                HANDLE pend_h[64];
                memset(pending_j.data(), 0, cnt);
                for (size_t j = 0; j < cnt; ++j) {
                    const size_t i = (size_t)io_miss_idx[base + j];
                    const uint64_t off = tensor_off + (uint64_t)rows[i] * rb;
                    OVERLAPPED& ov = ovl_ovs[j];
                    memset(&ov, 0, sizeof(ov));
                    ov.Offset = (DWORD)(off & 0xFFFFFFFFULL);
                    ov.OffsetHigh = (DWORD)(off >> 32);
                    ov.hEvent = ovl_events[j];
                    ResetEvent(ov.hEvent);
                    DWORD got = 0;
                    BOOL ok = ReadFile(h_ovl, dst + i * rb, (DWORD)rb, &got, &ov);
                    if (!ok) {
                        DWORD ec = GetLastError();
                        if (ec != ERROR_IO_PENDING) {
                            err = "PLE buffered ReadFile failed";
                            return false;
                        }
                        pending_j[j] = 1;
                        pend_h[np++] = ov.hEvent;
                    } else if (got != (DWORD)rb) {
                        err = "PLE buffered ReadFile short read";
                        return false;
                    }
                }
                if (np > 0) {
                    DWORD wr = WaitForMultipleObjects((DWORD)np, pend_h, TRUE, INFINITE);
                    if (wr == WAIT_FAILED) { err = "PLE WaitForMultipleObjects failed"; return false; }
                    for (size_t j = 0; j < cnt; ++j) {
                        if (!pending_j[j]) continue;
                        DWORD got = 0;
                        if (!GetOverlappedResult(h_ovl, &ovl_ovs[j], &got, FALSE) || got != (DWORD)rb) {
                            err = "PLE overlapped ReadFile failed";
                            return false;
                        }
                    }
                }
            }
            auto trace_t2 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cached) {
                for (size_t j = 0; j < n_miss; ++j) {
                    const size_t i = (size_t)io_miss_idx[j];
                    const int64_t r = rows[i];
                    if (cache_map.find(r) != cache_map.end()) continue;
                    const int64_t old = cache_keys[cache_next];
                    if (old >= 0) cache_map.erase(old);
                    memcpy(cache_data.data() + cache_next * rb, dst + i * rb, rb);
                    cache_keys[cache_next] = r;
                    cache_map.emplace(r, (uint32_t)cache_next);
                    cache_next = (cache_next + 1) % cache_keys.size();
                }
            }
            if (ple_trace) {
                auto trace_t3 = std::chrono::steady_clock::now();
                auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                fprintf(stderr, "[PLE-READ] n=%zu miss=%zu preloaded=%d cached=%d readfile=%.3f copy=%.3f cache=%.3f ms\n",
                        n, n_miss, (int)preloaded, (int)cached,
                        ms(trace_t0, trace_t2), 0.0, ms(trace_t2, trace_t3));
            }
            return true;
        }
        // Large prefill batches: page-in and copy the scattered rows with a few
        // short-lived host threads (Windows PrefetchVirtualMemory calls are slow
        // serially: ~29 ms for 65k PLE rows vs ~6 ms with 6 threads).
        if (preloaded && n_miss >= 1024) {
            auto t0 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const int NT = 6;
            const size_t per = (n_miss + NT - 1) / (size_t)NT;
            {
                std::vector<std::thread> pf;
                pf.reserve(NT);
                for (int t = 0; t < NT; ++t) {
                    size_t j0 = (size_t)t * per;
                    size_t j1 = std::min(n_miss, j0 + per);
                    if (j0 >= j1) continue;
                    pf.emplace_back([&, j0, j1]() {
                        std::vector<WIN32_MEMORY_RANGE_ENTRY> rng(2048);
                        for (size_t j = j0; j < j1; ) {
                            size_t cnt = std::min<size_t>(2048, j1 - j);
                            for (size_t q = 0; q < cnt; ++q) {
                                size_t i = (size_t)io_miss_idx[j + q];
                                rng[q].VirtualAddress = const_cast<uint8_t*>(tbl_base + (size_t)rows[i] * rb);
                                rng[q].NumberOfBytes = (SIZE_T)rb;
                            }
                            PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)cnt, rng.data(), 0);
                            j += cnt;
                        }
                    });
                }
                for (auto& th : pf) th.join();
            }
            auto t1 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            {
                std::vector<std::thread> cp;
                cp.reserve(NT);
                const uint8_t* base = tbl_base;
                uint8_t* out = dst;
                for (int t = 0; t < NT; ++t) {
                    size_t j0 = (size_t)t * per;
                    size_t j1 = std::min(n_miss, j0 + per);
                    if (j0 >= j1) continue;
                    cp.emplace_back([&, j0, j1, base, out]() {
                        for (size_t j = j0; j < j1; ++j) {
                            size_t i = (size_t)io_miss_idx[j];
                            memcpy(out + i * rb, base + (size_t)rows[i] * rb, rb);
                        }
                    });
                }
                for (auto& th : cp) th.join();
            }
            auto t2 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (cached) {
                for (size_t j = 0; j < n_miss; ++j) {
                    const size_t i = (size_t)io_miss_idx[j];
                    const int64_t r = rows[i];
                    if (cache_map.find(r) != cache_map.end()) continue;
                    const int64_t old = cache_keys[cache_next];
                    if (old >= 0) cache_map.erase(old);
                    memcpy(cache_data.data() + cache_next * rb, dst + i * rb, rb);
                    cache_keys[cache_next] = r;
                    cache_map.emplace(r, (uint32_t)cache_next);
                    cache_next = (cache_next + 1) % cache_keys.size();
                }
            }
            if (ple_trace) {
                auto t3 = std::chrono::steady_clock::now();
                auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                fprintf(stderr, "[PLE-READ] n=%zu miss=%zu preloaded=%d cached=%d prefetch=%.3f copy=%.3f cache=%.3f ms (mt)\n",
                        n, n_miss, (int)preloaded, (int)cached, ms(t0, t1), ms(t1, t2), ms(t2, t3));
            }
            return true;
        }
        // Ask the OS to page in scattered rows concurrently (skip when the table was
        // already preloaded into the OS cache; the extra API call only adds latency).
        if (n_miss >= 8) {
            prefetch_ranges.resize(n_miss);
            for (size_t j = 0; j < n_miss; ++j) {
                const size_t i = (size_t)io_miss_idx[j];
                prefetch_ranges[j].VirtualAddress = const_cast<uint8_t*>(tbl_base + (size_t)rows[i] * rb);
                prefetch_ranges[j].NumberOfBytes = (SIZE_T)rb;
            }
            const size_t kBatch = 2048;
            for (size_t j = 0; j < n_miss; j += kBatch) {
                const size_t cnt = std::min(kBatch, n_miss - j);
                PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)cnt, prefetch_ranges.data() + j, 0);
            }
        }
        auto trace_t1 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (n_miss < 16 || io_worker_count == 0 || preloaded) {
            for (size_t j = 0; j < n_miss; ++j) {
                const size_t i = (size_t)io_miss_idx[j];
                memcpy(dst + i * rb, tbl_base + (size_t)rows[i] * rb, rb);
            }
        } else {
            {
                std::lock_guard<std::mutex> lk(io_mu);
                io_rows = rows;
                io_dst  = dst;
                io_n    = n_miss;
                io_next.store(0, std::memory_order_relaxed);
                io_done.store(0, std::memory_order_relaxed);
                io_gen++;
            }
            io_cv_work.notify_all();
            io_run_slice();
            {
                std::unique_lock<std::mutex> lk(io_mu);
                io_cv_done.wait(lk, [&]() {
                    return io_done.load(std::memory_order_acquire) == (size_t)io_worker_count;
                });
            }
        }
        auto trace_t2 = ple_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (cached) {
            for (size_t j = 0; j < n_miss; ++j) {
                const size_t i = (size_t)io_miss_idx[j];
                const int64_t r = rows[i];
                if (cache_map.find(r) != cache_map.end()) continue;
                const int64_t old = cache_keys[cache_next];
                if (old >= 0) cache_map.erase(old);
                memcpy(cache_data.data() + cache_next * rb, dst + i * rb, rb);
                cache_keys[cache_next] = r;
                cache_map.emplace(r, (uint32_t)cache_next);
                cache_next = (cache_next + 1) % cache_keys.size();
            }
        }
        if (ple_trace) {
            auto trace_t3 = std::chrono::steady_clock::now();
            auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            fprintf(stderr, "[PLE-READ] n=%zu miss=%zu preloaded=%d cached=%d prefetch=%.3f copy=%.3f cache=%.3f ms\n",
                    n, n_miss, (int)preloaded, (int)cached,
                    ms(trace_t0, trace_t1), ms(trace_t1, trace_t2), ms(trace_t2, trace_t3));
        }
        return true;
    }
};

#else  // !__linux__ && !_WIN32

struct PleDirect {
    bool open(const std::string&, const PleGgufInfo&, std::string& err) {
        err = "PLE direct I/O requires Linux (O_DIRECT) or Windows (unpinned MapViewOfFile)";
        return false;
    }
    bool set_row_cache(size_t, std::string&) { return false; }
    bool preload_table(std::string&, double* out_sec = nullptr, uint64_t* out_bytes = nullptr) {
        if (out_sec) *out_sec = 0.0;
        if (out_bytes) *out_bytes = 0;
        return true;
    }
    PleReadStats* stats = nullptr;
    size_t row_cache_rows() const { return 0; }
    void close() {}
    bool read_rows(const int64_t*, size_t, uint8_t*, std::string& err, bool = true) { err = "direct I/O unavailable"; return false; }
};

#endif  // __linux__ / _WIN32

}  // namespace q4iq


