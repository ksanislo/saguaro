// models/ik2/tests/ik2_fake_vision.cpp - the fake picture reader (ik2-pictures-144): maya_vision.cpp's protocol
// (tools/vision/maya_vision.cpp:16-19) without a model - "READY <n_embd>" at the start, one "ENC <image> <out>"
// at a time over stdin, "QUIT" at the end.  An image whose path says "fail" is refused ("ERR ...", the tower's
// ERR path); every other picture gets one SVE1 record - 2 rows of 4 floats, the rows 1 and 2 for the first
// picture and 3 and 4 for the second, so the tower's join keeps prompt order and the test can tell the
// pictures apart.  The tower test's program; nothing else reads it.  No GPU, no model, no card.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

int main() {
    std::printf("READY 4\n");
    std::fflush(stdout);
    int call = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        // maya_vision.cpp's parse_cmd: the command is the first word, the media path ends at the last " "
        const size_t sp0 = line.find(' ');
        if (sp0 == std::string::npos || line.compare(0, sp0, "ENC") != 0) {
            std::printf("ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const std::string rest = line.substr(sp0 + 1);
        const size_t sp = rest.rfind(' ');
        if (sp == std::string::npos || sp == 0) {
            std::printf("ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const std::string img = rest.substr(0, sp), out = rest.substr(sp + 1);
        if (img.find("fail") != std::string::npos) {
            std::printf("ERR the fake reader refuses this one\n");
            std::fflush(stdout);
            continue;
        }
        ++call;
        std::FILE* f = std::fopen(out.c_str(), "wb");
        if (!f) {
            std::printf("ERR cannot write %s\n", out.c_str());
            std::fflush(stdout);
            continue;
        }
        const int32_t hdr[5] = {0x31455653, 2, 1, 2, 4};   // SVE1: magic, n_tokens, nx, ny, n_embd (img1.hpp's)
        float rows[2][4];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j) rows[i][j] = (float) ((call - 1) * 2 + i + 1);   // 1, 2 then 3, 4
        const bool ok = std::fwrite(hdr, 4, 5, f) == 5 && std::fwrite(rows, 4, 8, f) == 8;
        std::fclose(f);
        if (!ok) {
            std::printf("ERR short write to %s\n", out.c_str());
            std::fflush(stdout);
            continue;
        }
        std::printf("OK 2 1 2 1\n");
        std::fflush(stdout);
    }
    return 0;
}