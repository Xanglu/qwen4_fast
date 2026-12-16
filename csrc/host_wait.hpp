#pragma once
// Host-side result wait policy for decode verification / draft results.
// Compiled as plain C++ (cl.exe) so wait-policy tuning does not require nvcc.
#include <cuda_runtime.h>
#include <cstdint>

// Wait for stream and copy T int64 token ids from d_ids into out_ids.
// pin_buf must be pinned host memory of at least T int64 elements.
// mode:
//   0 = async copy into pageable out_ids + cudaStreamSynchronize (legacy)
//   1 = async copy into pinned pin_buf + cudaStreamQuery busy spin
//   2 = async copy into pinned pin_buf + cudaStreamSynchronize
//   3 = async copy into pinned pin_buf + throttled cudaStreamQuery spin
cudaError_t q4_wait_verify_ids(
    int mode, cudaStream_t stream, const int64_t* d_ids, int T,
    int64_t* out_ids, int64_t* pin_buf);

// Wait for graph/draft completion with the same policy (copy optional).
cudaError_t q4_wait_stream_ids(
    int mode, cudaStream_t stream, const int64_t* d_ids, int T,
    int64_t* out_ids, int64_t* pin_buf);
