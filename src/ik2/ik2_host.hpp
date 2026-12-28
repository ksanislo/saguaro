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
    std::string draft;     // the DSpark drafter pack (mtp.safetensors or a GGUF of it, ik2_draft.hpp's load); empty: none
    int ctx = 0;           // the context (sizes the attention's work buffers)
    int chunk = 2048;      // the most tokens a forward pass reads; the sliding layers' rings hold window + chunk rows
    int tp = 1;            // the members: visible GPUs 0 .. tp - 1
    // (ik2-kvstream-144, docs/design/IK2-ON-HOST.md unit 5) the family's K/V window: the host's Store keeps the
    // newest cells of kv_global on the card and the older ones in its pinned host tier (Tier::both), and the calls'
    // VisitStates carry the split (below).  > 0: the engine allocates the staging pair its reads go through and the
    // family must be one card's (the old engine refuses --tp with --kv-streaming on, ik2_main.cu:12394).  0: no
    // window - every cell in VRAM, as before this unit.  The engine's own --kv-streaming ring is never used here
    // (the hosted load passes it "off"): the window's reads are the engine's staging pair read through the split.
    int64_t kv_window = 0;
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
//
// hk / hv / split (ik2-kvstream-144, docs/design/IK2-ON-HOST.md unit 5): the K/V window.  A full visit whose K / V
// stand in the host tier (the family's kv_global is Tier::both): k, v are the card's window rows placed at position 0
// (the region's base less split x a row - position p's row is at k + p x a row for p >= split), and hk, hv the host
// tier's rows at position 0 (position p's row at hk + p x a row for p < split), split the first position on the card.
// cap is then split + the window's cells - the whole conversation.  A call's span stays within the window (the host's
// rule: store.hpp's window), so a write never falls below split.  Null hk: no host rows - every cell in VRAM, as
// before this unit.  The engine reads the host rows through its staging pair (ik2_main.cu's stage_visit).
//
// rec_old / rec_x (docs/design/IK2-ON-HOST.md unit 2): the verify window's records of the visit's four short convs -
// rec_old the history before the last window ([3][C'] floats), rec_x the window's inputs ([kBlock][C'] floats), the
// block path's conv_block writes them and block_rollback reads them to undo a partly accepted window. A conversation's
// family keeps them as a state part (ik2_spec.hpp's draft_rec), so they follow it through a park or a save; null where
// the conversation has no window recorded (the one-token path never reads them).
struct VisitState {
    void *k = nullptr, *v = nullptr;
    void *hk = nullptr, *hv = nullptr;   // (ik2-kvstream-144) the host tier's K / V rows at position 0; null: none
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
    int cap = 0;           // rows: a full layer's positions, a sliding layer's ring
    int split = 0;         // (ik2-kvstream-144) the first position on the card (0: every cell in VRAM)
    bool operator==(const VisitState&) const = default;
};

// (ik2-pictures-144: one picture's rows for a prefill call - the host's picture step's answer (model.hpp's
// PictureRows, the tower's SVE1 records built into spans), the picture's first image token at `pos` (absolute,
// the prompt's own position, the IMG1 record's `start`), `n` rows of the model's width, f32 row-major.  The
// family's prefill intersects them with its chunk (model.hpp:318: a chunk may hold part of a span; the
// positions never move) and seats them for the call - hosted_row fills the engine's g_img from them, and the
// engine's place_pictures copies the rows over the embeddings at their positions as the GENI path's own
// pictures are copied (ik2_main.cu:2446).  The rows live as long as the call (the host's encoded file outlives
// the read, model.hpp:320); a call without them seats none - an earlier call's rows are that call's no more.)
struct Picture {
    int64_t pos = 0;
    const float* rows = nullptr;   // n x C f32, row-major
    int n = 0;
};
// The template's picture placeholder - <|unused_200054|> (tools/ik2/chat_template.jinja:87), the token the
// engine's own picture intake matches rows to (ik2_main.cu:12256's load_pictures, --image-token's default).
// The family's prefill checks the prompt's picture positions carry it, as the GENI path's matching does.
inline constexpr int kImageToken = 200054;

// Loads the model; false + err. One GPU whose VRAM does not hold every expert keeps a cache of them there (the engine's
// dynamic offload path) and fetches the others from host memory.
bool load(const Config& c, std::string& err);

// n tokens at pos .. pos + n - 1 of the conversation whose state is *st ([member x visits + visit]). pos 0 starts it: the
// convs' histories are zeroed.
//
// win_base / win_n (a window row, ik2_host.hpp's window(); read by every row, window_open below): the first position
// and the width of the conversation's LAST verify window, win_base -1 for none. A call whose pos falls inside that
// window continues it: the engine rolls the convs back to it (pos - win_base tokens) before it runs - on every path
// the call runs, the block path's window(), the one-token path's forward() (hosted_row) and a shared step's par_step
// (hosted_par) alike - so a partly accepted window's conv tail is undone (docs/design/IK2-ON-HOST.md unit 2). A call
// that was not the window disarms it after (the family clears draft_meta, ik2_model.cpp's run), so the next window
// never rolls back through a stale record (NemoChonk clears its window at every begin, nc_model.cpp:1215-1216). The
// family reads them from the conversation's draft_meta part and writes the new window's back after the call.
struct Row {
    const std::vector<VisitState>* st = nullptr;
    const int32_t* tokens = nullptr;
    int n = 0;
    int64_t pos = 0;
    int64_t win_base = -1;
    int win_n = 0;
    // (ik2-pictures-144) the read's pictures' rows at their positions (empty: a text read).  A prefill row's:
    // hosted_row seats them for the call (its own chunk's intersection with the read's picture set, the family's
    // prefill) and the engine's place_pictures puts them over the embeddings.  A decode row's: none - the rows of
    // an earlier call are that call's no more (hosted_par / hosted_window clear them; a decode's positions are past
    // the prompt's, so a stale span could not be read there anyway - the clear is the rule, not the arithmetic).
    std::span<const Picture> pics;
    uint64_t conv = 0;   // the conversation's id (the host's), for the drafter's context (draft()): which
                         // conversation's rows the engine's last pass ran and the context cache holds
};
inline constexpr int kMaxRows = 8;   // the rows one pass takes (the engine's kParMax)
inline constexpr int kWindowMax = 8; // the block path's most tokens in a verify window (ik2_main.cu's kBlockMax)

// A call whose pos falls inside the conversation's last verify window continues it: the engine rolls the convs back
// to pos first (the Row contract above), on whatever path the call runs.  win_base -1 or win_n 0: no window.
inline bool window_open(int64_t win_base, int win_n, int64_t pos) {
    return win_base >= 0 && win_n > 0 && pos >= win_base && pos < win_base + win_n;
}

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

// The rows' verify windows (a decode step of width > 1: each row's anchor and its drafts), one row at a time through
// the engine's block path (fast_block). Each row's n tokens at pos .. pos + n - 1 are one window; every cell's logits
// go to logits [rows][n][n_vocab] floats, in device memory (dev >= 0) or host memory (-1). A row whose pos falls inside
// its last window (win_base) has its convs rolled back to it first. The convs end each window as if all n of its tokens
// were accepted; the host verifies and the next call's win_base / pos undoes the tail. done: the tokens written. One
// window at a time (the block path is one window); a row past the block path's most (kBlockMax) is refused.
bool window(std::span<const Row> rows, float* logits, int dev, int64_t& done, std::string& err);

// One row's draft request (draft() below): the conversation (its id), the anchor (the last sampled token, at pos,
// not run yet) and the most drafts the row's step leaves.
struct DraftRow {
    uint64_t conv = 0;
    int32_t anchor = 0;
    int64_t pos = 0;
    int max_drafts = 0;
};

// Whether the load took a DSpark drafter (Config::draft named and the engine's own fit kept it).
bool has_drafter();

// The rows' drafts through the engine's DSpark drafter (ik2_draft.cu), one row at a time: out [rows][stride] tokens,
// n[r] the drafts written for it (0: none - the drafter's context is not that conversation's current one, or the
// engine has none). The drafter's context is one cache (the engine's rule since the CLI: a drafter's state is one
// conversation's), so a row drafts only where the engine's last pass ran its conversation and the context holds its
// rows; elsewhere it proposes nothing - the host verifies every token, so no drafts is always safe. Widths, sampling
// and acceptance are the host's; the proposals are the drafter's best tokens (no noise). false + err where the call
// itself failed (no drafter loaded, the engine stopped).
bool draft(std::span<const DraftRow> rows, int32_t* out, int stride, int* n, std::string& err);

}  // namespace ik2::host
