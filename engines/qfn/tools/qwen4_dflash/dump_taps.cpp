// dump_taps.cpp - the DFlash2 drafter's context taps of Qwen4-35B-A3B from llama.cpp on the CPU (no GPU): the input of
// layers L + 1 (the mean of the hyper-connection streams) for L in the drafter's target layers, for a prompt and its greedy answer.
// Build against a llama.cpp with qwen4exp; output: int32 n, int32 n_prompt, int32 n_embd, int32 ntap, tokens[n], taps[n][ntap][n_embd] f32.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: dump_taps MODEL.gguf PROMPT.txt N_GEN OUT.bin [threads]\n");
        return 2;
    }
    const int n_gen = std::atoi(argv[3]);
    const int threads = argc > 5 ? std::atoi(argv[5]) : 16;
    const int taps[5] = {20, 24, 28, 32, 36};   // the drafter's target layers 19 .. 35, plus one (layer inputs)
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::string text;
    {
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) return 1;
        char buf[4096];
        size_t k;
        while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, k);
        std::fclose(f);
    }
    std::vector<llama_token> toks(text.size() + 16);
    const int np = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), false, true);
    if (np <= 0) return 1;
    toks.resize((size_t) np);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    for (int t : taps) llama_set_embeddings_layer_inp(ctx, (uint32_t) t, true);
    const int N = llama_model_n_embd(model);
    std::vector<float> all;
    std::vector<llama_token> seq = toks;
    auto run = [&](const llama_token* p, int n, int pos0) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = p[i];
            b.pos[i] = pos0 + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i == n - 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); std::exit(1); }
        for (int i = 0; i < n; ++i)
            for (int t : taps) {
                const float* r = llama_get_embeddings_layer_inp(ctx, (uint32_t) t) + (size_t) i * N;
                all.insert(all.end(), r, r + N);
            }
        llama_batch_free(b);
        const float* lg = llama_get_logits_ith(ctx, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        int best = 0;
        for (int v = 1; v < nv; ++v)
            if (lg[v] > lg[best]) best = v;
        return best;
    };
    int nx = -1;
    for (int at = 0; at < np; at += 512) nx = run(toks.data() + at, std::min(512, np - at), at);
    for (int i = 0; i < n_gen; ++i) {
        seq.push_back(nx);
        std::fprintf(stderr, "%d ", nx);
        nx = run(&seq.back(), 1, (int) seq.size() - 1);
    }
    seq.push_back(nx);   // (the last pick: its taps are not dumped)
    std::fprintf(stderr, "\n");
    FILE* o = std::fopen(argv[4], "wb");
    const int32_t hdr[4] = {(int32_t) seq.size(), np, N, 5};
    std::fwrite(hdr, 4, 4, o);
    std::fwrite(seq.data(), 4, seq.size(), o);
    std::fwrite(all.data(), 4, all.size(), o);
    std::fclose(o);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
