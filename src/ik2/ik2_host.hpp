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

// (ik2-drive) Where the family's experts stand, for the engine's host-served copies.
struct DriveSource {
    std::vector<const uint8_t*> table;   // [n_layer * E]: a standing copy's place, null where the copy is gone
    // One expert's bytes: its standing place, or - when the copy is gone - the pack file read into a staging slot
    // first.  False + err when the read failed: the answer ends with it, never with wrong numbers.  The pointer
    // stays valid until the next call to miss (the family holds the staging slot meanwhile).
    std::function<bool(int layer, int expert, const uint8_t** out, std::string& err)> miss;
    // Gives `bytes` of the store's RAM back, coldest first; the answer is what really went back, and `table` comes
    // back rebuilt (a given expert's place is no longer readable by the card).  Runs on the engine's thread at a
    // quiet point (give_ram), no step under way.
    std::function<uint64_t(uint64_t want, std::vector<const uint8_t*>& table)> give;
};

struct Config {
    std::string model;     // the GGUF (its first shard)
    int ctx = 0;           // the context (sizes the attention's work buffers)
    int chunk = 2048;      // the most tokens a forward pass reads; the sliding layers' rings hold window + chunk rows
    int tp = 1;            // the members: visible GPUs 0 .. tp - 1
    size_t keep = 0;       // VRAM a GPU leaves free for the caller's own (the conversations' state, the logits)
    // (ik2-give, unit 3 step 1: the same figure at the load's cells - the state the conversations hold when the
    // load ends, not at the full context.  The choice between every expert in VRAM and the offload path keeps
    // using `keep`; only the offload path's cache is sized with this (SAGUARO_IK2_HOST_GIVE), and the chats'
    // growth takes the rest back through give() / take().  0: no figure - the cache is sized with `keep`.)
    size_t keep_now = 0;
    double cache_gb = 0;   // the experts' VRAM at most, GiB (0: what is free)
    // Every layer's experts in host memory, asked for only when they do not all fit in VRAM (null: refused then). The
    // memory stays the caller's and outlives the engine; the engine registers it with the driver.
    std::function<bool(std::vector<HostLayer>&, std::string&)> experts;
    // (ik2-drive: SAGUARO_IK2_HOST_DRIVE - the family's experts do not all stand in RAM (a load whose experts do not
    // fit the RAM starts with the rest from the drive).  Set where Config::experts is set: the engine then serves
    // every expert through the host - a standing copy from its place in the table, a gone one through miss() - and
    // registers no page of the store, so no page that may be given away is ever read by the card.  The store and its
    // memory stay the caller's and outlive the engine, as `experts`' do.)
    std::function<bool(DriveSource&, std::string&)> drive;
};

// One layer visit's state on its member's GPU. k, v: [cap][KV x D] rows (FP16 or FP8, SAGUARO_IK2_KV); the convs'
// histories [3][KV x D] and [3][C] floats.
struct VisitState {
    void *k = nullptr, *v = nullptr;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    int cap = 0;           // rows: a full layer's positions, a sliding layer's ring
    bool operator==(const VisitState&) const = default;
};

// Loads the model; false + err. One GPU whose VRAM does not hold every expert keeps a cache of them there (the engine's
// dynamic offload path) and fetches the others from host memory.
bool load(const Config& c, std::string& err);

// n tokens at pos .. pos + n - 1 of the conversation whose state is *st ([member x visits + visit]). pos 0 starts it: the
// convs' histories are zeroed.
struct Row {
    const std::vector<VisitState>* st = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    int64_t pos = 0;
};
inline constexpr int kMaxRows = 8;   // the rows one pass takes (the engine's kParMax)

// The rows' tokens through the model. Rows of one token each go through one pass where one GPU holds every expert, else
// one after another. logits: each row's last token's, [rows][n_vocab] floats, in device memory (dev >= 0), host memory
// (-1), or not wanted (null). stop: looked at between passes. done: the tokens written, all rows together.
bool forward(std::span<const Row> rows, float* logits, int dev, const std::atomic<bool>* stop, int64_t& done, std::string& err);

// (ik2-give, unit 3: the offload tier gives `bytes` of VRAM back to the driver - whole units off the pools' ends,
// the experts they held fetched from the RAM copies again on the next miss - and take() takes it back at a quiet
// point.  Both run on the engine's thread like a step (the CallGate), every stream idle first.  The answer is what
// really moved (the bytes `mapped` fell / rose by); false + err where nothing could move - the switch off, no
// offload path, the tier at its floor, or a refused driver call.)
uint64_t give(int dev, uint64_t bytes, std::string& err);
uint64_t take(int dev, uint64_t bytes, std::string& err);

// (ik2-drive: SAGUARO_IK2_HOST_DRIVE - the family's expert RAM store gives `bytes` back, coldest first, at a quiet
// point: the call runs on the engine's thread like a step (the CallGate), so no copy is under way when a page goes
// back, and an expert a reader holds is never given (the store's fence).  The RAM tier is global (no card); the
// answer is what really went back.  0 with the switch off, silently (the base class's answer, as give / take's).)
uint64_t give_ram(uint64_t bytes, std::string& err);

}  // namespace ik2::host
