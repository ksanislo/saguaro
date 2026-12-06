// tests/read_layers_test.cpp - include/maya/program/read_layers.hpp (int-134 card smoke: the non-QFN engines' read
// beats moved only at chunk ends).  Host only: an engine's prompt layer loop is simulated by tick() calls, the Beats
// scope turns them into RHB lines (captured through a pipe on fd 1); the lines must move WITHIN a chunk, never walk
// back, and nothing is printed with no read installed.
#include "../include/maya/program/read_layers.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
#define EXPECT(cond, msg)                                                                     \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);              \
            ++g_fail;                                                                         \
        }                                                                                     \
    } while (0)

namespace {

std::string capture(const std::function<void()>& fn) {
    std::fflush(stdout);
    int p[2];
    if (pipe(p) != 0) return {};
    const int saved = dup(1);
    dup2(p[1], 1);
    close(p[1]);
    fn();
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::string out;
    char buf[4096];
    ssize_t n;
    while ((n = read(p[0], buf, sizeof buf)) > 0) out.append(buf, (size_t) n);
    close(p[0]);
    return out;
}

std::vector<long> dones(const std::string& s) {
    std::vector<long> v;
    for (size_t at = s.find("done="); at != std::string::npos; at = s.find("done=", at + 5))
        v.push_back(std::atol(s.c_str() + at + 5));
    return v;
}

void pause_beat() { std::this_thread::sleep_for(std::chrono::milliseconds(240)); }   // (past ReadBeat's 230 ms gate)

}  // namespace

int main() {
    namespace RL = maya::program::read_layers;
    // no read installed: a tick is nothing
    {
        const std::string out = capture([] { RL::tick(0, 0, 3, 10, 4096); });
        EXPECT(out.empty(), "no Scope: tick prints nothing");
    }
    // one card, one 4096-token chunk of a 8192-token read (1000 reused), 10 layers: the beats move layer by layer
    // inside the chunk - before the chunk's end
    {
        maya::program::ReadBeat beat;
        double ms = 0.0;
        const std::string out = capture([&] {
            RL::Beats b(beat, 0, 1000, 9192, 10, [&] { return ms; });
            for (int pass = 1; pass <= 4; ++pass) {
                ms += 250.0;
                RL::tick(0, 1000, pass, 10, 4096);
                pause_beat();
            }
        });
        const auto d = dones(out);
        EXPECT(d.size() == 4, "four beats inside the first chunk");
        if (d.size() == 4) {
            EXPECT(d[0] > 0 && d[0] < 4096, "the first layer's beat counts part of the chunk");
            EXPECT(d[0] < d[1] && d[1] < d[2] && d[2] < d[3], "the figure climbs layer by layer");
            EXPECT(d[3] == 4096 * 4 / 10, "4 of 10 layers of a 4096-token chunk: 1638");
        }
        EXPECT(out.find("rid=0 ") != std::string::npos && out.find("new=8192") != std::string::npos &&
                   out.find("reused=1000") != std::string::npos, "the line's read fields");
    }
    // a 2-card split (layers 0-4 and 5-9): the second card behind the first never walks the figure back; the chunk
    // end gives full credit
    {
        maya::program::ReadBeat beat;
        const std::string out = capture([&] {
            RL::Beats b(beat, 7, 0, 8192, 10, [] { return 100.0; });
            RL::tick(0, 0, 5, 5, 4096);        // card A finished chunk 0
            pause_beat();
            RL::tick(0, 4096, 2, 5, 4096);     // card A into chunk 1, card B starts chunk 0
            RL::tick(5, 0, 1, 5, 4096);
            pause_beat();
            b.chunk_end(4096);                 // card B finished chunk 0: every layer of [0, 4096)
            pause_beat();
            EXPECT(b.done() >= 4096, "the chunk end is full credit");
        });
        const auto d = dones(out);
        EXPECT(d.size() >= 2, "beats on the split");
        for (size_t i = 1; i < d.size(); ++i) EXPECT(d[i] >= d[i - 1], "never walks back");
    }
    // the Scope ends with the read: ticks after it print nothing, and a nested read gives the outer one back
    {
        maya::program::ReadBeat beat;
        const std::string out = capture([&] {
            {
                RL::Beats outer(beat, 1, 0, 1000, 4, [] { return 1.0; });
                {
                    RL::Beats inner(beat, 2, 0, 1000, 4, [] { return 1.0; });
                    RL::tick(0, 0, 1, 4, 1000);
                }
                pause_beat();
                RL::tick(0, 0, 2, 4, 1000);
            }
            pause_beat();
            RL::tick(0, 0, 3, 4, 1000);
        });
        EXPECT(out.find("rid=2 ") != std::string::npos && out.find("rid=1 ") != std::string::npos,
               "the inner read's beat, then the outer's again");
        EXPECT(dones(out).size() == 2, "nothing after the read ended");
    }
    if (g_fail) {
        std::fprintf(stderr, "read_layers_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("read_layers_test: OK\n");
    return 0;
}
