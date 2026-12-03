// SAGUARO_VRAM_GIVEWAY's pure parts (include/strata/core/vram_giveway.hpp, vram_others.hpp): the give/take policy
// on a scripted card, the DRM fdinfo parser, and the AMD sampler on a fake /sys + /proc tree.  CPU only.
#include "strata/core/vram_giveway.hpp"
#include "strata/core/vram_others.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <unistd.h>

using namespace strata::core::giveway;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr int64_t M = kMiB;
constexpr int64_t G = 1024 * M;

// a 16 GiB card: the engine holds `engine_b` besides its cache, the others `others_b`
Sample at(double t, int64_t cache_b, int64_t others_b, int64_t engine_b = 2 * G) {
    Sample s;
    s.t_s = t;
    s.total_b = 16 * G;
    s.used_b = engine_b + cache_b + others_b;
    s.others_b = others_b;
    return s;
}
Cache cache(int64_t now_b) { return Cache{now_b, 10 * G, 1 * G, 512 * M}; }

void write(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p) << text;
}
}  // namespace

int main() {
    // ---- the policy
    {
        Config c;   // 3 GiB reserve, 512 MiB margin, 45 s hold, 2 GiB a take-back round
        Policy p(c);
        // full size and 1 GiB of others: 16 - 2 - 10 - 1 = 3 GiB free = the reserve: nothing to do
        Decision d = p.decide(at(0, 10 * G, 1 * G), cache(10 * G));
        check(d.act == Act::None && d.why == Why::Steady, "steady at full size");
        check(d.free_b == 3 * G, "free figure");
        // a game takes 2.3 GiB more: short 2.3 GiB -> give 2.5 GiB (whole segments) at once
        d = p.decide(at(1, 10 * G, 3 * G + 300 * M), cache(10 * G));
        check(d.act == Act::Give && d.why == Why::Give, "others grew: give");
        check(d.target_b == 10 * G - 2560 * M, "give rounds up to segments");
        p.applied(d, 1, 10 * G, d.target_b);
        check(p.gives() == 1, "give counted");
        // the next second, before the driver counted the give back: no second give for the same shortfall
        d = p.decide(at(2, 10 * G, 3 * G + 300 * M), cache(10 * G - 2560 * M));
        check(d.act == Act::None && d.why == Why::Settling, "settling: not given twice");
        // the game keeps growing past what was given: the rest goes at once even while settling
        d = p.decide(at(2.5, 10 * G, 6 * G), cache(10 * G - 2560 * M));
        check(d.act == Act::Give, "more than the settling give: give the rest");
        // never below the floor
        d = p.decide(at(10, 2 * G, 13 * G), cache(2 * G));
        check(d.act == Act::Give && d.why == Why::GiveAtMin && d.target_b == 1 * G, "give stops at the floor");
        p.applied(d, 10, 2 * G, 1 * G);
        d = p.decide(at(20, 1 * G, 13 * G), cache(1 * G));
        check(d.act == Act::None && d.why == Why::AtMin, "at the floor: nothing left to give");
    }
    {
        Policy p;
        Decision d = p.decide(at(-1, 10 * G, 0), cache(10 * G));      // the first reading: 4 GiB free
        check(d.act == Act::None && p.reserve_now() == 3 * G, "the configured reserve when the start left more");
        d = p.decide(at(0, 10 * G, 3 * G), cache(10 * G));             // 1 GiB free: give 2 GiB
        check(d.act == Act::Give && d.target_b == 8 * G, "give 2 GiB");
        p.applied(d, 0, 10 * G, 8 * G);
        // the game exits: 6 GiB free -> room past reserve + margin, but the hold runs first
        d = p.decide(at(10, 8 * G, 0), cache(8 * G));
        check(d.act == Act::None && d.why == Why::Hold, "hold before a take-back");
        d = p.decide(at(40, 8 * G, 0), cache(8 * G));
        check(d.why == Why::Hold && d.hold_left_s > 14.0 && d.hold_left_s < 16.0, "hold counts down");
        // the others grew in between: the hold starts again
        d = p.decide(at(41, 8 * G, 300 * M), cache(8 * G));
        check(d.why == Why::Hold && d.hold_left_s > 44.0, "others' jump restarts the hold");
        d = p.decide(at(86, 8 * G, 300 * M), cache(8 * G));
        check(d.act == Act::Take && d.why == Why::Take, "take back after the hold");
        // room = 16 - 2 - 8 - 0.3 - 3 - 0.5 = 2.2 GiB; at most 2 GiB a round, whole segments
        check(d.target_b == 10 * G, "take 2 GiB");
        p.applied(d, 86, 8 * G, 10 * G);
        check(p.takes() == 1, "take counted");
        d = p.decide(at(87, 10 * G, 300 * M), cache(10 * G));
        check(d.act == Act::None && d.why == Why::Full, "full again");
        // a give right after the take: the hold doubles
        d = p.decide(at(90, 10 * G, 3 * G), cache(10 * G));
        check(d.act == Act::Give, "give after a take");
        p.applied(d, 90, 10 * G, d.target_b);
        check(p.hold_now_s() == 90.0, "thrash doubles the hold");
        // long quiet: back to the base hold
        d = p.decide(at(90 + 400, d.target_b, 3 * G), cache(8 * G));
        check(p.hold_now_s() == 45.0, "a long quiet stretch halves the hold");
    }
    {
        // the engine's own late allocations took 600 MiB of the load's reserve: the first full-size reading's free
        // VRAM is the reserve from then on - nothing given at the start, the others' growth past it is
        Policy p;
        Decision d = p.decide(at(0, 10 * G, 0, 3672 * M), cache(10 * G));
        check(d.act == Act::None && p.reserve_now() == 2472 * M, "the first reading's free VRAM is the reserve");
        d = p.decide(at(1, 10 * G, 1 * G, 3672 * M), cache(10 * G));
        check(d.act == Act::Give && d.target_b == 9 * G, "others' 1 GiB is given back, the start's 600 MiB is not");
        Policy q;   // never below the floor reserve
        d = q.decide(at(0, 10 * G, 0, 5900 * M), cache(10 * G));
        check(q.reserve_now() == 512 * M && d.act == Act::Give, "a first reading under the floor keeps the floor");
    }
    {
        Policy p;
        // room for less than a whole segment: no take; the last, shorter step of the arena is taken whole
        Cache k{9900 * M, 10 * G, 1 * G, 512 * M};
        Decision d = p.decide(at(0, 9900 * M, 0), k);
        check(d.why == Why::Hold, "a short last step waits its hold too");
        d = p.decide(at(50, 9900 * M, 0), k);
        check(d.act == Act::Take && d.target_b == 10 * G, "the last partial step is taken whole");
        // no room past the margin
        d = p.decide(at(60, 9 * G, 1700 * M), cache(9 * G));
        check(d.act == Act::None && d.why == Why::NoRoom, "no room past the margin");
        // no reading: nothing moves
        Sample s;
        d = p.decide(s, cache(9 * G));
        check(d.act == Act::None && d.why == Why::NoReading, "no reading");
        // others unknown (-1): the free figure alone decides
        Policy p2;
        (void) p2.decide(at(69, 10 * G, 0), cache(10 * G));
        Sample u = at(70, 10 * G, 3 * G);
        u.others_b = -1;
        d = p2.decide(u, cache(10 * G));
        check(d.act == Act::Give, "others unknown: free decides");
    }
    // ---- the fdinfo parser
    {
        FdInfo f;
        check(!parse_fdinfo("pos:\t0\nflags:\t02\nmnt_id:\t25\n", f), "a plain file is not a DRM client");
        check(parse_fdinfo("pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t17\n"
                           "drm-memory-vram:\t2048 KiB\ndrm-memory-gtt:\t4 KiB\n", f), "amdgpu fdinfo");
        check(f.driver == "amdgpu" && f.pdev == "0000:03:00.0" && f.client_id == 17 && f.vram_b == 2 * M, "fields");
        check(parse_fdinfo("drm-driver:\tamdgpu\ndrm-client-id:\t5\ndrm-resident-vram:\t3 MiB\n", f) && f.vram_b == 3 * M,
              "drm-resident-vram");
        check(norm_pci("00000000:0A:00.0") == "0000:0a:00.0", "NVML bus id");
        check(norm_pci("0000:03:00.0\n") == "0000:03:00.0", "sysfs bus id");
        check(norm_pci("nonsense").empty(), "not a bus id");
        check(parse_size("12 GiB") == 12 * G && parse_size("77") == 77 && parse_size("x") == -1, "sizes");
        check(token_name("Cyberpunk 2077.exe") == "Cyberpunk_2077.exe", "token name");
    }
    // ---- the AMD sampler on a fake tree
    {
        namespace fs = std::filesystem;
        const fs::path root = fs::temp_directory_path() / ("vram_giveway_test." + std::to_string(getpid()));
        fs::remove_all(root);
        const std::string pci = "0000:03:00.0";
        write(root / "sys/bus/pci/devices" / pci / "mem_info_vram_total", "17163091968\n");
        write(root / "sys/bus/pci/devices" / pci / "mem_info_vram_used", "12884901888\n");
        auto client = [&](int pid, int fd, const char* name, uint64_t id, int64_t kib, const char* pdev, bool drm = true) {
            const fs::path pd = root / "proc" / std::to_string(pid);
            write(pd / "comm", std::string(name) + "\n");
            fs::create_directories(pd / "fd");
            fs::create_symlink(drm ? "/dev/dri/renderD128" : "/home/x/file", pd / "fd" / std::to_string(fd));
            write(pd / "fdinfo" / std::to_string(fd),
                  "pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t" + std::string(pdev) + "\ndrm-client-id:\t" +
                      std::to_string(id) + "\ndrm-memory-vram:\t" + std::to_string(kib) + " KiB\n");
        };
        client(100, 5, "saguaro-qfn", 1, 10 * 1024 * 1024, pci.c_str());   // this process: 10 GiB
        client(200, 7, "game bin", 2, 3 * 1024 * 1024, pci.c_str());        // a game: 3 GiB
        client(200, 8, "game bin", 2, 3 * 1024 * 1024, pci.c_str());        // the same file dup'ed: counted once
        client(201, 3, "game-child", 2, 3 * 1024 * 1024, pci.c_str());      // ...and inherited by a child: once
        client(300, 4, "firefox", 3, 512 * 1024, pci.c_str());              // a browser: 512 MiB
        client(400, 9, "other-card", 4, 1024 * 1024, "0000:04:00.0");       // another card: not counted
        client(500, 2, "notdrm", 5, 1024 * 1024, pci.c_str(), false);       // not a /dev/dri file: not read
        Sampler s;
        std::string why;
        check(s.open("0000:03:00.0", 100, why, root.string()) && s.kind() == Sampler::Kind::Amd, "open the fake card");
        Reading r = s.read(false);
        check(r.ok && r.total_b == 17163091968LL && r.used_b == 12 * G && r.others_b == -1, "whole-card figures");
        r = s.read(true);
        check(r.others_b == 3 * G + 512 * M, "others: each client once, this card only");
        check(r.self_b == 10 * G, "self");
        check(r.top.size() == 2 && r.top[0].pid == 200 && r.top[0].name == "game_bin" && r.top[1].name == "firefox",
              "top processes, largest first");
        Sampler none;
        check(!none.open("0000:09:00.0", 100, why, root.string()), "no such card");
        fs::remove_all(root);
    }
    std::printf("vram_giveway_test: %d checks passed\n", checks);
    return 0;
}
