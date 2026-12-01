// src/ling/ling_ds4_compat.cu - the one ds4_iq symbol upstream's maya-ling calls and this tree's src/ds4 copy does not
// carry: maya::ds4::gguf::iq::mv_heads, the heads of a 3D matrix (an attention k_b / v_b) as H jobs that differ only in
// their offsets.  src/ds4's lane has mv(), which takes an array of jobs and launches them kMaxJobs (8) at a time, each
// row's sums its own - and mv_heads is defined as exactly that ("H jobs alike but for their offsets ... each row's sums
// as mv's", v1.1.84:src/ds4/ds4_iq.cuh:166), so this is the H offset jobs handed to mv(): the same kernels, the same
// bits, H/8 launches a call instead of the heads kernel's one.  An adapter here rather than new kernels in src/ds4, so
// the engine DeepSeek runs keeps the object code it has; if the heads GEMV ever needs its speed back, the kernel to
// take is v1.1.84:src/ds4/ds4_iq.cu's mv_heads_kernel family.
#include "ds4_iq.cuh"    // (this folder's: src/ds4/ds4_iq.cuh and the declaration defined below)

#include <algorithm>

namespace maya::ds4::gguf::iq {
namespace {
constexpr int kHeadBatch = 8;   // (mv's own kMaxJobs: what one mv() launch takes a grid)
}  // namespace

bool mv_heads(const MvJob& b, int H, size_t w_stride, size_t xq_stride, size_t xd_stride, size_t y_stride,
              cudaStream_t s) {
    if (H <= 0 || b.n <= 0) return false;
    for (int h0 = 0; h0 < H; h0 += kHeadBatch) {
        MvJob jobs[kHeadBatch];
        const int nh = std::min(H - h0, kHeadBatch);
        for (int i = 0; i < nh; ++i) {   // (job h = b with the h-th head's offsets, the strides in bytes)
            MvJob j = b;
            j.w = b.w + (size_t) (h0 + i) * w_stride;
            j.xq = b.xq + (size_t) (h0 + i) * xq_stride;
            j.xd = b.xd + (size_t) (h0 + i) * xd_stride;
            j.y = reinterpret_cast<float*>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(b.y)) +
                                           (size_t) (h0 + i) * y_stride);
            jobs[i] = j;
        }
        if (!mv(jobs, nh, s)) return false;   // (a type or size mv refuses: the same false mv_heads gives)
    }
    return true;
}

}  // namespace maya::ds4::gguf::iq
