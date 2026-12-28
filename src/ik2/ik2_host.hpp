// src/ik2/ik2_host.hpp - the Inkling 2 engine as a library: ik2_main.cu's own load and its one-chat step, called by the
// model host's family (models/ik2/ik2_model.cpp) with the conversation's state in the caller's memory. Built from
// ik2_main.cu with SAGUARO_IK2_HOSTED; the engine runs on one thread of its own. One engine a process (its state is
// global) and its VRAM goes with the process.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace ik2::host {

// A layer's experts in host memory: expert e at base + e * stride (whole pages), its gate, up and down bytes in a row.
struct HostLayer {
    const uint8_t* base = nullptr;
    size_t stride = 0, bytes = 0;
};

struct Config {
    std::string model;     // the GGUF (its first shard)
    int ctx = 0;           // the context (sizes the attention's work buffers)
    int chunk = 2048;      // the most tokens a forward pass reads; the sliding layers' rings hold window + chunk rows
    int tp = 1;            // the members: visible GPUs 0 .. tp - 1
    size_t keep = 0;       // VRAM a GPU leaves free for the caller's own (the conversations' state, the logits)
    double cache_gb = 0;   // the experts' VRAM at most, GiB (0: what is free)
    // Every layer's experts in host memory, asked for only when they do not all fit in VRAM (null: refused then). The
    // memory stays the caller's and outlives the engine; the engine registers it with the driver.
    std::function<bool(std::vector<HostLayer>&, std::string&)> experts;
};

// One layer visit's state on its member's GPU. k, v: [cap][KV x D] rows (FP16 or FP8, SAGUARO_IK2_KV); the convs'
// histories [3][KV x D] and [3][C] floats.
//
// rec_old / rec_x (docs/design/IK2-ON-HOST.md unit 2): the verify window's records of the visit's four short convs -
// rec_old the history before the last window ([3][C'] floats), rec_x the window's inputs ([kBlock][C'] floats), the
// block path's conv_block writes them and block_rollback reads them to undo a partly accepted window. A conversation's
// family keeps them as a state part (ik2_spec.hpp's draft_rec), so they follow it through a park or a save; null where
// the conversation has no window recorded (the one-token path never reads them).
struct VisitState {
    void *k = nullptr, *v = nullptr;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
    int cap = 0;           // rows: a full layer's positions, a sliding layer's ring
    bool operator==(const VisitState&) const = default;
};

// Loads the model; false + err. One GPU whose VRAM does not hold every expert keeps a cache of them there (the engine's
// dynamic offload path) and fetches the others from host memory.
bool load(const Config& c, std::string& err);

// n tokens at pos .. pos + n - 1 of the conversation whose state is *st ([member x visits + visit]). pos 0 starts it: the
// convs' histories are zeroed.
//
// win_base / win_n (a window row, ik2_host.hpp's window()): the first position and the width of the conversation's
// LAST verify window, win_base -1 for none. A call whose pos falls inside that window continues it: the engine rolls
// the convs back to it (block_rollback, pos - win_base tokens) before it runs this row's window, so a partly accepted
// window's conv tail is undone (docs/design/IK2-ON-HOST.md unit 2). The family reads them from the conversation's
// draft_meta part and writes the new window's back after the call.
struct Row {
    const std::vector<VisitState>* st = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    int64_t pos = 0;
    int64_t win_base = -1;
    int win_n = 0;
};
inline constexpr int kMaxRows = 8;   // the rows one pass takes (the engine's kParMax)
inline constexpr int kWindowMax = 8; // the block path's most tokens in a verify window (ik2_main.cu's kBlockMax)

// The rows' tokens through the model. Rows of one token each go through one pass where one GPU holds every expert, else
// one after another. logits: each row's last token's, [rows][n_vocab] floats, in device memory (dev >= 0), host memory
// (-1), or not wanted (null). stop: looked at between passes. done: the tokens written, all rows together.
bool forward(std::span<const Row> rows, float* logits, int dev, const std::atomic<bool>* stop, int64_t& done, std::string& err);

// The rows' verify windows (a decode step of width > 1: each row's anchor and its drafts), one row at a time through
// the engine's block path (fast_block). Each row's n tokens at pos .. pos + n - 1 are one window; every cell's logits
// go to logits [rows][n][n_vocab] floats, in device memory (dev >= 0) or host memory (-1). A row whose pos falls inside
// its last window (win_base) has its convs rolled back to it first. The convs end each window as if all n of its tokens
// were accepted; the host verifies and the next call's win_base / pos undoes the tail. done: the rows written. One
// window at a time (the block path is one window); a row past the block path's most (kBlockMax) is refused.
bool window(std::span<const Row> rows, float* logits, int dev, int64_t& done, std::string& err);

}  // namespace ik2::host
