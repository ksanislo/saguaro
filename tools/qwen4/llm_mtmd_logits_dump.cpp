// tools/qwen4/llm_mtmd_logits_dump.cpp - one picture prompt through llama.cpp master (CPU): mtmd reads the picture,
// the prompt is decoded with it (the image rows as an embedding batch at mtmd's M-RoPE positions), then `n_gen` greedy
// tokens one at a time.  Writes what the runtime driver needs to repeat it exactly:
//   <out>.ids    the prompt's ids, the picture as <|image_pad|> (248056) cells - the same run the server sends
//   <out>.sve    the picture's rows (a strata-vision file: 'SVE1', n, nx, ny, n_embd, then n x n_embd floats)
//   <out>.gen    llama.cpp's greedy tokens (the driver is teacher-forced on them)
//   <out>.f32    logits rows: after the prompt, then after each of the first n_gen - 1 greedy tokens (n_gen x n_vocab)
//
//   llm_mtmd_logits_dump <model.gguf> <mmproj.gguf> <image> <prompt text with <__media__>> <n_gen> <out prefix>
//
// Built against a llama.cpp CPU build (tools/qwen4/vision_smoke.py --build-dump does this):
//   g++ -O2 -std=c++17 -I L/include -I L/ggml/include -I L/tools/mtmd llm_mtmd_logits_dump.cpp -o llm_mtmd_logits_dump \
//       -L B/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,B/bin
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr llama_token kImagePad = 248056;

int argmax(const float* v, int n) {
    int a = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[a]) a = i;
    return a;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf> <image> <prompt with %s> <n_gen> <out prefix>\n", argv[0],
                     mtmd_default_marker());
        return 2;
    }
    const std::string out = argv[6];
    const int n_gen = std::max(1, std::atoi(argv[5]));

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // the CPU backend: the reference
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = 2048;
    cp.n_ubatch = 2048;
    cp.no_perf = true;
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) { std::fprintf(stderr, "context init failed\n"); return 1; }

    mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.print_timings = false;
    mtmd_context* mctx = mtmd_init_from_file(argv[2], model, vp);
    if (!mctx) { std::fprintf(stderr, "mmproj load failed\n"); return 1; }

    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(mctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!bw.bitmap) { std::fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    mtmd_input_text txt{argv[4], std::strlen(argv[4]), false, true};
    const mtmd_bitmap* bms[1] = {bw.bitmap};
    if (mtmd_tokenize(mctx, chunks, &txt, bms, 1) != 0) { std::fprintf(stderr, "tokenize failed\n"); return 1; }
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    if (n_chunks < 2 || mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, n_chunks - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        std::fprintf(stderr, "the prompt must have one picture and text after it\n");
        return 1;
    }

    std::vector<llama_token> ids;
    llama_pos n_past = 0;
    int n_img = 0;
    for (size_t c = 0; c + 1 < n_chunks; ++c) {
        const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token* t = mtmd_input_chunk_get_tokens_text(ch, &n);
            ids.insert(ids.end(), t, t + n);
            llama_pos np = 0;
            if (mtmd_helper_eval_chunk_single(mctx, lctx, ch, n_past, 0, (int32_t) cp.n_batch, false, &np) != 0) {
                std::fprintf(stderr, "text decode failed\n");
                return 1;
            }
            n_past = np;
            continue;
        }
        if (n_img++) { std::fprintf(stderr, "one picture only\n"); return 1; }
        if (mtmd_encode_chunk(mctx, ch) != 0) { std::fprintf(stderr, "encode failed\n"); return 1; }
        const int n = (int) mtmd_input_chunk_get_n_tokens(ch), n_embd = llama_model_n_embd_inp(model);
        std::vector<float> rows(mtmd_get_output_embd(mctx), mtmd_get_output_embd(mctx) + (size_t) n * n_embd);
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(mtmd_input_chunk_get_tokens_image(ch), 0, (size_t) n - 1);
        const int32_t hdr[5] = {0x31455653, n, (int32_t) last.x + 1, (int32_t) last.y + 1, n_embd};
        std::FILE* f = std::fopen((out + ".sve").c_str(), "wb");
        if (!f || std::fwrite(hdr, 4, 5, f) != 5 || std::fwrite(rows.data(), 4, rows.size(), f) != rows.size()) {
            std::fprintf(stderr, "cannot write %s.sve\n", out.c_str());
            return 1;
        }
        std::fclose(f);
        std::fprintf(stderr, "picture: %d rows, grid %d x %d, at position %d\n", n, hdr[2], hdr[3], (int) n_past);
        ids.insert(ids.end(), (size_t) n, kImagePad);
        llama_pos np = 0;
        if (mtmd_helper_decode_image_chunk(mctx, lctx, ch, rows.data(), n_past, 0, (int32_t) cp.n_batch, &np, nullptr,
                                           nullptr) != 0) {
            std::fprintf(stderr, "picture decode failed\n");
            return 1;
        }
        n_past = np;
    }
    // the last text chunk, one token at a time; logits from its last token on
    size_t n_tail = 0;
    const llama_token* tail = mtmd_input_chunk_get_tokens_text(mtmd_input_chunks_get(chunks, n_chunks - 1), &n_tail);
    ids.insert(ids.end(), tail, tail + n_tail);
    std::FILE* lf = std::fopen((out + ".f32").c_str(), "wb");
    if (!lf) { std::fprintf(stderr, "cannot write %s.f32\n", out.c_str()); return 1; }
    std::vector<llama_token> gen;
    llama_batch b = llama_batch_init(1, 0, 1);
    auto step = [&](llama_token t, bool keep) -> bool {
        b.n_tokens = 1;
        b.token[0] = t;
        b.pos[0] = n_past++;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = keep;
        if (llama_decode(lctx, b) != 0) return false;
        if (keep) {
            const float* lg = llama_get_logits_ith(lctx, 0);
            std::fwrite(lg, sizeof(float), (size_t) n_vocab, lf);
            gen.push_back(argmax(lg, n_vocab));
        }
        return true;
    };
    for (size_t i = 0; i < n_tail; ++i)
        if (!step(tail[i], i + 1 == n_tail)) { std::fprintf(stderr, "decode failed\n"); return 1; }
    while ((int) gen.size() < n_gen)
        if (!step(gen.back(), true)) { std::fprintf(stderr, "decode failed\n"); return 1; }
    std::fclose(lf);
    llama_batch_free(b);

    std::FILE* f = std::fopen((out + ".ids").c_str(), "w");
    for (size_t i = 0; i < ids.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", ids[i]);
    std::fclose(f);
    f = std::fopen((out + ".gen").c_str(), "w");
    for (size_t i = 0; i < gen.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", gen[i]);
    std::fclose(f);
    std::string text;
    for (llama_token t : gen) {
        char buf[256];
        const int n = llama_token_to_piece(vocab, t, buf, sizeof buf, 0, true);
        if (n > 0) text.append(buf, (size_t) n);
    }
    std::printf("prompt %zu ids (%d picture), greedy: %s\n", ids.size(), n_img, text.c_str());
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bw.bitmap);
    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
