// models/nemochonk/model/run_main.cpp - nemochonk_model_run: the Model alone on one conversation, the card checks'
// entry (N1.1's owed G1 / G2 / 32K smoke; N1.8's harness grows from it).  Not an engine: no server, no runtime -
// the parts live in nc_state.hpp's stand-in arena.
//
//   nemochonk_model_run --pack <gguf> --tokens <file> [--mtp <gguf>] [--cells N] [--chunk N] [--logits <out.f32>]
//                       [--decode N] [--draft D] [--f32-ref]
//
//   --tokens    whitespace-separated token ids (the prompt)
//   --mtp       the MTP block's own GGUF (the release's two-file layout), when the pack carries none
//   --logits    every prompt position's f32 logits, row-major (positions x vocab) - G2's KL input
//   --decode    N greedy tokens after the prompt; --draft D drafts D tokens a step with the MTP head and verifies
//               them in one decode step (greedy acceptance), printing the acceptance
//   --f32-ref   the f32 reference store (tests only; never a serving format)
#include "nemochonk/model/nc_model.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace nemochonk::model;
namespace sm = saguaro::model;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    std::string pack, mtp_pack, tokens_path, logits_path;
    int64_t cells = 0;
    int decode_n = 0, draft = 0;
    NcOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") pack = next();
        else if (a == "--mtp") mtp_pack = next();
        else if (a == "--tokens") tokens_path = next();
        else if (a == "--logits") logits_path = next();
        else if (a == "--cells") cells = std::stoll(next());
        else if (a == "--chunk") opt.max_chunk = std::stoi(next());
        else if (a == "--decode") decode_n = std::stoi(next());
        else if (a == "--draft") draft = std::stoi(next());
        else if (a == "--f32-ref") opt.kv_f32_ref = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (pack.empty() || tokens_path.empty()) {
        std::fprintf(stderr, "usage: nemochonk_model_run --pack <gguf> --tokens <file> [--mtp <gguf>] [--cells N] "
                             "[--chunk N] [--logits <out.f32>] [--decode N] [--draft D] [--f32-ref]\n");
        return 2;
    }
    std::vector<int32_t> prompt;
    {
        std::ifstream in(tokens_path);
        long long v;
        while (in >> v) prompt.push_back((int32_t) v);
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "no tokens in %s\n", tokens_path.c_str());
        return 2;
    }
    opt.max_width = 1 + std::max(draft, 3);
    sm::ModelConfig cfg;
    cfg.pack = pack;
    cfg.mtp_pack = mtp_pack;
    cfg.drafter = true;
    NcModel m(cfg, opt);
    double t0 = now();
    sm::Status st = m.bind({});
    if (!st.ok) {
        std::fprintf(stderr, "bind: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("bind %.1f s, weights on the device %.2f GB\n", now() - t0, m.weight_device_bytes() / 1e9);
    const int V = (int) m.geo().V;
    if (cells <= 0) cells = (int64_t) prompt.size() + decode_n + opt.max_width + 8;
    PartArena arena;
    arena.alloc(m.layout(), cells);
    std::printf("parts for %lld cells: %.2f GB on the device\n", (long long) cells, arena.device_bytes() / 1e9);
    sm::SeqView sv;
    sv.conv = 1;
    sv.kv = arena.kv();

    std::vector<float> last((size_t) V);
    t0 = now();
    if (!logits_path.empty()) {
        std::vector<float> lg;
        st = m.prefill_logits(sv, prompt, lg);
        if (st.ok) {
            std::ofstream out(logits_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize) (lg.size() * sizeof(float)));
            std::memcpy(last.data(), lg.data() + lg.size() - (size_t) V, (size_t) V * 4);
        }
    } else {
        dev::Buf lb((size_t) V * 4);
        saguaro::sample::LogitsWindow lw;
        lw.rows = lb.as<float>();
        lw.n_rows = 1;
        lw.vocab = V;
        sm::ReadCtx ctx;
        ctx.logits = &lw;
        st = m.prefill(sv, prompt, ctx);
        dev::d2h(last.data(), lb.get(), (size_t) V * 4);
    }
    dev::sync();
    const double tr = now() - t0;
    if (!st.ok) {
        std::fprintf(stderr, "prefill: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("read %zu tokens in %.2f s (%.1f tok/s)\n", prompt.size(), tr, prompt.size() / tr);

    auto argmax = [&](const float* x) {
        int b = 0;
        for (int i = 1; i < V; ++i)
            if (x[i] > x[b]) b = i;
        return b;
    };
    int64_t pos = (int64_t) prompt.size();
    int32_t next = argmax(last.data());
    std::vector<int32_t> out_tokens;
    size_t drafted = 0, accepted = 0, steps = 0;
    dev::Buf wb((size_t) opt.max_width * V * 4);
    std::vector<float> wh((size_t) opt.max_width * V);
    t0 = now();
    while ((int) out_tokens.size() < decode_n) {
        std::vector<int32_t> toks{next}, d;
        if (draft > 0 && m.drafter()) {
            sv.pos = pos;
            st = m.draft(sv, next, draft, d);
            if (!st.ok) {
                std::fprintf(stderr, "draft: %s\n", st.message.c_str());
                return 1;
            }
            toks.insert(toks.end(), d.begin(), d.end());
        }
        const int w = (int) toks.size();
        sv.pos = pos;
        std::vector<sm::SeqView> rows{sv};
        sm::HandleSet hs;
        sm::Step s{rows, toks, sm::StepShape{1, w}, sm::ScratchView{}, hs};
        sm::StepOut so;
        so.logits.rows = wb.as<float>();
        so.logits.n_rows = 1;
        so.logits.width = w;
        so.logits.vocab = V;
        so.logits.where = dev::on_device() ? saguaro::sample::Where::kDevice : saguaro::sample::Where::kHost;
        st = m.decode(s, so);
        if (!st.ok) {
            std::fprintf(stderr, "decode: %s\n", st.message.c_str());
            return 1;
        }
        dev::d2h(wh.data(), wb.get(), (size_t) w * V * 4);
        ++steps;
        // greedy acceptance: cell c's argmax is the token after toks[c]
        out_tokens.push_back(next);
        int c = 0;
        while (c + 1 < w && argmax(wh.data() + (size_t) c * V) == toks[(size_t) c + 1]) {
            ++c;
            out_tokens.push_back(toks[(size_t) c]);
        }
        drafted += (size_t) (w - 1);
        accepted += (size_t) c;
        pos += c + 1;
        next = argmax(wh.data() + (size_t) c * V);
    }
    dev::sync();
    const double td = now() - t0;
    std::printf("decoded %zu tokens in %zu steps, %.2f s (%.1f tok/s)", out_tokens.size(), steps, td,
                out_tokens.size() / std::max(td, 1e-9));
    if (draft > 0) std::printf(", drafts accepted %zu / %zu", accepted, drafted);
    std::printf("\ntokens:");
    for (int32_t t : out_tokens) std::printf(" %d", t);
    std::printf("\n");
    return 0;
}
