#include "host_wait.hpp"
#include <cstring>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

static inline void q4host_pause() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#else
    __builtin_ia32_pause();
#endif
}

cudaError_t q4_wait_verify_ids(
    int mode, cudaStream_t stream, const int64_t* d_ids, int T,
    int64_t* out_ids, int64_t* pin_buf)
{
    if (T <= 0) return cudaSuccess;
    const size_t bytes = (size_t)T * sizeof(int64_t);
    if (mode == 0 || pin_buf == nullptr) {
        cudaError_t e = cudaMemcpyAsync(out_ids, d_ids, bytes, cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        return cudaStreamSynchronize(stream);
    }
    cudaError_t e = cudaMemcpyAsync(pin_buf, d_ids, bytes, cudaMemcpyDeviceToHost, stream);
    if (e != cudaSuccess) return e;
    if (mode == 2) {
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
    } else {
        cudaError_t q = cudaStreamQuery(stream);
        if (mode == 3) {
            while (q == cudaErrorNotReady) {
                for (int i = 0; i < 32; ++i) q4host_pause();
                q = cudaStreamQuery(stream);
            }
        } else {
            while (q == cudaErrorNotReady) {
                q4host_pause();
                q = cudaStreamQuery(stream);
            }
        }
        if (q != cudaSuccess) return q;
    }
    std::memcpy(out_ids, pin_buf, bytes);
    return cudaSuccess;
}

cudaError_t q4_wait_stream_ids(
    int mode, cudaStream_t stream, const int64_t* d_ids, int T,
    int64_t* out_ids, int64_t* pin_buf)
{
    return q4_wait_verify_ids(mode, stream, d_ids, T, out_ids, pin_buf);
}
