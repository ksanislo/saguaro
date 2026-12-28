// models/glm/tests/fake_vision_glm.cpp - a fake vision-glm for glm_pic_tower_test (glm-pictures-144 unit 6).
// It speaks vision-glm's protocol (tools/vision/maya_vision.cpp:16) with deterministic stand-in embeddings -
// no mtmd, no mmproj, no device - because what the test checks is the tower's lifecycle over the program
// (the lazy start, the READY width check, the ENC round trip, the refusals, the restart), not the encoder.
//
//   fake_vision_glm --mmproj <path> [--model <path>] [--gpu] [--threads N] [--max-tokens N] [--no-flash-attn]
// Prints "READY 8", then per stdin line (the paths end at the last " ", maya_vision.cpp's parse_cmd):
//   ENC <image> <out>  ->  "OK <n_tokens> <nx> <ny> 1"  or  "ERR <message>"
//   QUIT
// The answer is one SVE1 record: GLM-5.3's image tokens take no positions (maya_vision.cpp:283's grid rule),
// so the record is n_tokens rows of one column (nx = n, ny = 1); the n-th ENC this program has seen writes
// row t's column j as (float)(n * 1000 + t * 10 + j), so the test checks the join's order exactly.
// Test hooks (the shapes glimmer's fake_vision_reader.cpp established):
//   * "<image>.hold" present: the encode is held ("<image>.held" appears, the file goes within 10 s, then
//     the ENC answers as usual) - the tower's lock is across the wait (gl-pictures-141 review F1's shape);
//   * "<image>.die" present: the program ends before it answers (a program that dies mid-encode);
//   * "glm-fake-reject-gpu" beside the program's own directory and started with --gpu: the ENC answers
//     "ERR the card refused the picture" (the tower's card-encode-failed road's trigger);
//   * FAKE_VISION_GLM_ENV: the cards this program sees are logged there ("cuda|hip", one_card_env's product).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kSve1Magic = 0x31455653;   // 'SVE1' (serve/img1.py's SVE1_MAGIC)
constexpr int kN = 4, kNx = 4, kNy = 1, kNEmb = 8;   // (nx = n, ny = 1: GLM-5.3 has no M-RoPE grid)

bool file_exists(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

// "ENC <image> <out>": the media path ends at the last " " (maya_vision.cpp's parse_cmd's rule)
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    const size_t sp0 = line.find(' ');
    if (sp0 == std::string::npos || line.substr(0, sp0) != "ENC") return false;
    const std::string rest = line.substr(sp0 + 1);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

bool write_sve1(const std::string& path, int which) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const int32_t head[5] = {kSve1Magic, kN, kNx, kNy, kNEmb};
    const bool ok = std::fwrite(head, sizeof(head), 1, f) == 1;
    if (ok) {
        std::vector<float> rows(static_cast<size_t>(kN) * kNEmb);
        for (int t = 0; t < kN; ++t)
            for (int j = 0; j < kNEmb; ++j)
                rows[static_cast<size_t>(t) * kNEmb + j] = (float) (which * 1000 + t * 10 + j);
        if (std::fwrite(rows.data(), sizeof(float), rows.size(), f) != rows.size()) {
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--max-tokens" || a == "--threads") next();
        else if (a == "--no-flash-attn" || a == "--no-warmup") { /* accepted, ignored */ }
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: fake_vision_glm --mmproj <path>\n");
        return 2;
    }
    if (const char* log = std::getenv("FAKE_VISION_GLM_ENV")) {   // (the test's hook: the cards this program sees)
        const char *cuda = std::getenv("CUDA_VISIBLE_DEVICES"), *hip = std::getenv("HIP_VISIBLE_DEVICES");
        if (std::FILE* f = std::fopen(log, "wb")) {
            std::fprintf(f, "%s|%s", cuda ? cuda : "", hip ? hip : "");
            std::fclose(f);
        }
    }
    if (const char* log = std::getenv("FAKE_VISION_GLM_ARGS")) {   // (the test's hook: the arguments as given)
        if (std::FILE* f = std::fopen(log, "wb")) {
            for (int i = 1; i < argc; ++i) std::fprintf(f, "%s%s", i > 1 ? " " : "", argv[i]);
            std::fclose(f);
        }
    }
    std::printf("READY %d\n", kNEmb);
    std::fflush(stdout);
    int encodes = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) {
            std::printf("ERR expected: ENC <image> <output>\n");
            std::fflush(stdout);
            continue;
        }
        // the hold (review F1's shape): the tower's lock is across this wait
        const std::string hold_file = img + ".hold";
        if (file_exists(hold_file)) {
            std::FILE* mf = std::fopen((img + ".held").c_str(), "wb");
            if (mf) {
                std::fputs("1", mf);
                std::fclose(mf);
            }
            for (int i = 0; i < 1000 && file_exists(hold_file); ++i)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            std::remove((img + ".held").c_str());
        }
        if (file_exists(img + ".die")) {
            std::fflush(stdout);
            std::exit(1);   // the test's program that dies mid-encode (stdout closes: the tower sees EOF)
        }
        // (the test's hook) a GPU program beside the reject marker refuses the picture: the tower's card
        // encode that failed runs again on the CPU, this request only (qfn_tower.cpp's encode)
        if (gpu && file_exists("glm-fake-reject-gpu")) {
            std::printf("ERR the card refused the picture\n");
            std::fflush(stdout);
            continue;
        }
        // (the test's hook, glm-pictures-144 step 3) a program beside the reject-ALL marker refuses the
        // picture on either backend: a picture that does not fit ends that request alone - the tower answers
        // false and stays usable for the next picture
        if (file_exists("glm-fake-reject-all")) {
            std::printf("ERR the picture does not fit\n");
            std::fflush(stdout);
            continue;
        }
        if (!write_sve1(out, encodes)) {
            std::printf("ERR cannot write %s\n", out.c_str());
            std::fflush(stdout);
            continue;
        }
        ++encodes;
        std::printf("OK %d %d %d 1\n", kN, kNx, kNy);
        std::fflush(stdout);
    }
    return 0;
}
