// A prompt with pictures read in pieces has the positions of one whole read, wherever a piece ends or is stopped.
#include "ling_mrope.hpp"

#include <algorithm>
#include <cstdio>

int main() {
    using namespace ling;
    const std::vector<MropeSpan> spans = {{100, 16, 16}, {356, 3, 5}, {400, 1, 1}};   // (two of them side by side)
    const int N = 460;
    std::vector<int> whole;
    mrope_table(spans, 0, N, 0, whole);
    int bad = 0;
    auto check = [&](bool ok, const char* what, int a, int b) {
        if (!ok && ++bad < 10) std::printf("FAILED %s (%d, %d)\n", what, a, b);
    };
    check(whole[99] == 99 && whole[100] == 100 && whole[355] == 100 && whole[356] == 101 && whole[371] == 102, "the picture's index", 0, 0);
    check(whole[N + 100] == 100 - 7 && whole[2 * N + 355] == 100 + 8, "the picture's grid", 0, 0);
    const int last = mrope_delta(spans, 0, N, N, whole);
    check(last == whole[N - 1] + 1 - N, "the whole read's delta", last, 0);
    for (int piece : {1, 7, 64, 128, 200, 300}) {
        for (int early : {0, 1, 50}) {   // every other piece stopped `early` tokens before its end
            std::vector<int> t;
            int pos = 0, delta = 0;
            for (int k = 0; pos < N; ++k) {
                const int n = std::min(piece, N - pos), done = k % 2 ? std::max(1, n - early) : n;
                mrope_table(spans, pos, n, delta, t);
                for (int i = 0; i < done; ++i)
                    for (int d = 0; d < 3; ++d)
                        check(t[(size_t) (d * n + i)] == whole[(size_t) (d * N + pos + i)], "a piece's position", piece, pos + i);
                delta = mrope_delta(spans, pos, n, done, t);
                pos += done;
            }
            check(delta == last, "the delta at the end", piece, early);
        }
    }
    std::printf("ling_mrope_test: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
