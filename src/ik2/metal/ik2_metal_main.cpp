// src/ik2/metal/ik2_metal_main.cpp - saguaro-ik2-metal: Inkling-2-Mini (UD-Q4_K_XL) decode on Apple Metal.
//
//   saguaro-ik2-metal --gguf F --ids 1,2,3 [--n 32] [--max-context N] [--cpu] [--logits-out F]
//
// --ids: the prompt's token ids (the server tokenizes); prints the greedy continuation's ids and the speed.
// --cpu: the same engine over the CPU reference ops (ik2_metal_ref.hpp) - the parity runs' other side.
#include "ik2_metal_engine.hpp"
#include "mtl_ops.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ik2;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ','))
        if (!t.empty()) v.push_back(std::atoi(t.c_str()));
    return v;
}

void usage() {
    std::printf(
        "saguaro-ik2-metal - Inkling-2-Mini on Apple Metal (UD-Q4_K_XL, text)\n"
        "  --gguf F            the model (llama.cpp-master inkling2_loop layout)\n"
        "  --ids a,b,c         prompt token ids; --ids-file F: the same from a file\n"
        "  --n N               greedy tokens to generate (default 32)\n"
        "  --max-context N     context (default 8192)\n"
        "  --cpu               the CPU reference ops instead of Metal (slow; parity runs)\n"
        "  --logits-out F      write the last position's logits (F32) after the prompt and each token\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string path, ids_s, logits_out;
    int n = 32, ctx = 8192;
    bool cpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--gguf" || a == "--model") path = next();
        else if (a == "--ids") ids_s = next();
        else if (a == "--ids-file") { std::ifstream f(next()); std::stringstream ss; ss << f.rdbuf(); ids_s = ss.str(); }
        else if (a == "--n") n = std::atoi(next().c_str());
        else if (a == "--max-context") ctx = std::atoi(next().c_str());
        else if (a == "--cpu") cpu = true;
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    if (path.empty()) { usage(); return 2; }
    for (char& ch : ids_s) if (ch == ' ' || ch == '\n') ch = ',';
    const std::vector<int> ids = parse_ids(ids_s);
    if (ids.empty()) { std::fprintf(stderr, "no prompt ids\n"); return 2; }

    std::string err;
    gguf::File f;
    metal::Ik2Config c;
    if (!f.open(path, err) || !metal::parse_config(f, c, err)) { std::fprintf(stderr, "ik2-metal: %s\n", err.c_str()); return 3; }
    std::unique_ptr<mtl::Context> mctx;
    std::unique_ptr<metal::MetalOps> mo;
    metal::CpuOps co;
    if (!cpu) {
        mctx = std::make_unique<mtl::Context>();
        if (!mctx->has_family_apple(7)) { std::fprintf(stderr, "ik2-metal: needs an Apple7 GPU (M1 or newer)\n"); return 3; }
        mo = std::make_unique<metal::MetalOps>(*mctx);
        size_t span = 0;
        for (const auto& kv : f.tensors) span = std::max(span, (size_t) kv.second.bytes);
        mo->wrap_mapping(f.mapped(), f.mapped_bytes(), span);
    }
    metal::Engine eng;
    const double t0 = now_s();
    if (!eng.load(f, c, ctx, cpu ? (metal::Ops&) co : (metal::Ops&) *mo, err)) {
        std::fprintf(stderr, "ik2-metal: %s\n", err.c_str());
        return 3;
    }
    std::fprintf(stderr, "ik2-metal: %d layers (%d visits), C %d, %d experts (%d a token), loaded in %.1f s (%s)\n",
                 c.n_layer, c.n_visit, c.C, c.E, c.K, now_s() - t0, cpu ? "CPU ops" : mctx->device_name().c_str());
    FILE* lf = logits_out.empty() ? nullptr : std::fopen(logits_out.c_str(), "wb");
    const double t1 = now_s();
    std::vector<int> out;
    double t_first = 0;
    eng.generate_cb(ids, n, [&](int step, int tok, const float* logits, int n_rows) {
        if (step == 0) t_first = now_s();
        if (lf) std::fwrite(logits, 4, (size_t) n_rows, lf);
        if (tok >= 0) {
            out.push_back(tok);
            std::printf("%d%s", tok, (int) out.size() == n ? "\n" : ",");
            std::fflush(stdout);
        }
    }, lf != nullptr);
    const double t2 = now_s();
    if (lf) std::fclose(lf);
    std::fprintf(stderr, "ik2-metal: prompt %zu tokens in %.2f s (%.1f tok/s), %d tokens in %.2f s (%.2f tok/s)\n",
                 ids.size(), t_first - t1, ids.size() / (t_first - t1), (int) out.size(), t2 - t_first,
                 out.size() > 1 ? (out.size() - 1) / (t2 - t_first) : 0.0);
    return 0;
}
