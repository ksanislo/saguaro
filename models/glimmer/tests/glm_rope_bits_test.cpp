// The trunk's RoPE lands the CPU twin's bits (review S2): glm_rope_step - the device kernel on a card build,
// the CPU backend otherwise - against glm_rope_table + glm_rope_rotate on the host, bit for bit, at small
// positions and near 1M (where cosf takes its slow path), both head_dims the tree carries.  No fixtures.
#include "glimmer/glm_mem.hpp"
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_rope.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace gk = glimmer::kernels;
namespace gm = glimmer::model;

int main() {
    int fail = 0, checks = 0;
    const int64_t positions[] = {0, 1, 7, 2047, 2048, 65535, 262143, 999983, 1048575};
    const int64_t rows = (int64_t) (sizeof(positions) / sizeof(positions[0]));
    for (const int64_t hd : {64, 128}) {
        const int64_t heads = 3;
        const float base = 10000.0f;
        const size_t n = (size_t) (rows * heads * hd);
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i) x[i] = (float) ((int) (i * 2654435761u % 2001) - 1000) / 337.0f;
        std::vector<float> want = x;
        const float ts = gk::glm_rope_theta_scale(base, hd);
        float ct[128], st[128];
        for (int64_t r = 0; r < rows; ++r) {
            gk::glm_rope_table(ct, st, hd, ts, (float) positions[r]);
            for (int64_t h = 0; h < heads; ++h) gk::glm_rope_rotate(want.data() + (r * heads + h) * hd, ct, st, hd);
        }
        auto* dx = (float*) gm::dev_alloc(n * 4);
        auto* pos = (int64_t*) gm::pinned_alloc((size_t) rows * 8);
        std::memcpy(pos, positions, (size_t) rows * 8);
        gm::h2d(dx, x.data(), n * 4);
        gk::glm_rope_step(dx, pos, rows, heads, hd, base, nullptr);
        gm::sync();
        std::vector<float> got(n);
        gm::d2h(got.data(), dx, n * 4);
        size_t off = 0;
        for (size_t i = 0; i < n; ++i) off += std::memcmp(&got[i], &want[i], 4) != 0;
        ++checks;
        if (off) {
            ++fail;
            std::fprintf(stderr, "FAIL head_dim %lld: %zu of %zu values differ from the CPU twin's bits\n",
                         (long long) hd, off, n);
        }
        gm::dev_free(dx);
        gm::pinned_free(pos);
    }
    std::printf("glm_rope_bits_test: %d checks, %d failed%s\n", checks, fail,
                gm::device_backend() ? " (the device kernel)" : " (the CPU backend)");
    return fail ? 1 : 0;
}
