// app/model_host/tests/toy_family.hpp - "toy", a test family on include/saguaro/model/model.hpp: the model host's
// CPU tests drive the loop through it (no weights, no GPU).
//
// It keeps the contract a real family keeps and checks the runtime keeps its side:
//   - every bit of state lives in the runtime's parts: "cells" (per cell, position-major: the token at each
//     position), "acc" (fixed: the running hash and its length, recurrent state like NemoChonk's), "win" (fixed:
//     the last decode window's per-cell hashes, the roll-back NemoChonk's windows give), "meta" (fixed, host tier);
//   - pos == length continues, pos 0 starts over, pos inside the last decode window rolls back, anything else is
//     refused - NemoChonk's rule (models/nemochonk/model/nc_state.hpp);
//   - every call re-derives the hash from the cells and refuses a state whose "acc" disagrees, so a park /
//     restore / save that loses a byte fails the call;
//   - the logits peak on next_token(hash) (+10 over a small hash-derived floor), so greedy decoding is
//     toy_greedy() below exactly, and a sampled request sees a real distribution;
//   - the drafter proposes next_token chains, every third draft wrong, so drafts are accepted and rejected.
// Host memory only: a region on a gpu::fake "device" is host memory underneath.
//
// The picture step (host-pictures-141): a pack whose name carries "pic" gets the family's synthetic tower
// (SyntheticTower below - the plan's "CPU tests with a synthetic encoder": no mmproj, no card, deterministic
// rows) and its spec declares it (caps.images, ModelSpec::vision); the Model hands the tower over through
// tower(), and every prefill that carries pictures records them (PicSeen) so a test can check the rows'
// places, counts and bits.  A pack carrying "slow" decodes 3 ms a step (the row a picture must not wait for).
// The "join" pack (read-join-144) says the family can take a waiting prompt into a running read:
// Model::reads_yield and Model::reads_together 4, and a shared read (read_begin(span<ReadPart>)) that ends
// at its next part when a cancel or a new request arrived (the host's stop flag / ReadCtx::yield), as QFN's
// ReadPath does - a prompt that arrived while another is read gets its rows in that read's next call.
// The "hold" pack (cancel-test-145) is the cancel test's known point: a row that decodes past kHoldAt tokens
// holds (Model's wait, the host's memory-hold path) instead of answering, so the answer cannot run to the
// context's end on its own - the test's cancel is the only thing that ends it (bdone "cancel"). It lets
// test_greedy_drafting_two_cancel_continue land the cancel at a point the host has provably not passed, with
// no sleep and no longer answer; kHoldAt sits above every other request's token count in that test.
#pragma once

#include "saguaro/model/model.hpp"

#include <chrono>
#include <thread>
#include <mutex>
#include <deque>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <vector>

namespace toy {

inline constexpr int kVocab = 256;   // a byte vocabulary: the server's ByteIdTokenizer serves a chat over it
inline constexpr int kMaxWin = 8;
inline constexpr int64_t kContext = 1024;
// (cancel-test-145) the "hold" pack's known point: a row holding once its state reaches this position, so the
// answer cannot run to kContext on its own and the test's cancel is the only end. Above every other request's
// token count in test_greedy_drafting_two_cancel_continue (its two chats reach ~91), below kContext.
inline constexpr int64_t kHoldAt = 200;

uint64_t mix(uint64_t h, int32_t tok);
int32_t next_token(uint64_t h);
// The logits row the model writes at the state `h` (host-logprobs-142: the tests' known logits).
void write_logits(float* row, uint64_t h);
// The greedy continuation of `prompt`: n tokens, stopping after `stop` when it is >= 0.
std::vector<int32_t> toy_greedy(const std::vector<int32_t>& prompt, int n, int32_t stop = -1);

saguaro::model::ModelSpec describe(const saguaro::model::ModelConfig& cfg);
std::unique_ptr<saguaro::model::Model> make(const saguaro::model::ModelConfig& cfg);
void register_toy();

// ---- the synthetic tower (host-pictures-141: the plan's "CPU tests with a synthetic encoder") -------------------

// The seat's (saguaro::model::vision::Tower) CPU stand-in: encode reads the IMG1 blob's pictures and
// writes one SVE1 record per picture - the rows a deterministic fold of the picture's pixels, so the
// answer changes when a picture does and the same picture twice gives the same rows.  The knobs are the
// tests': hold_ms makes an encode take a moment (a text answer keeps running beside it), gate / gate_open
// hold one until the test releases it (the overlap check, deterministic), fail_msg makes the tower refuse,
// drop_records makes it answer fewer records than the blob has pictures.
class SyntheticTower : public saguaro::model::vision::Tower {
public:
    explicit SyntheticTower(int n_embd = 8, int tokens_per_picture = 4, uint64_t loan = 1u << 20);

    uint64_t peak_bytes() const override { return loan_; }
    void loan(uint64_t bytes) { loan_ = bytes; }
    int tokens_per_picture() const override { return tokens_; }
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;
    bool on_gpu() const override { return on_gpu_; }

    // (gl-pictures-141 step 5) the place seam (R1's order): place_mode 0 answers the GPU when the free
    // VRAM covers the loan and the CPU otherwise - never a park (the fake card's free figure is not the
    // tests' to set); 1 answers the fixed plan (place_gpu / place_park); 2 the GPU with everything
    // parkable parked - the parking cases' knobs.
    saguaro::model::vision::PlacePlan place(const saguaro::model::vision::PlaceFacts& f) const override;
    // the backend the loop told (the tests read it: the loop's pic_place calls set_gpu before pic_start)
    void set_device(int dev) override { told_dev = dev; }
    void release() override {
        ++releases;
        while (release_held) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    void set_gpu(bool gpu) override {
        last_gpu_ = gpu;
        ++gpu_calls_;
    }
    // a program of its own on the card (QFN's reader): there from its first encode on the card until its idle time is up
    int device() const override { return own_card ? 0 : -1; }
    bool resident() const override { return on_card.load(); }
    bool release_idle() override { return !own_card || (idle_up && (on_card = false, true)); }
    bool own_card = false;
    std::atomic<bool> on_card{false}, idle_up{false};
    bool last_gpu() const { return last_gpu_; }
    int gpu_calls() const { return gpu_calls_.load(); }

    int encodes() const { return encodes_.load(); }
    void set_on_gpu(bool v) { on_gpu_ = v; }
    // the knobs (the tests' side)
    int hold_ms = 0;
    std::atomic<bool> gate{false}, gate_open{false};
    std::string fail_msg;
    int drop_records = 0;
    int place_mode = 0;          // (step 5) 0: GPU when the free VRAM covers the loan, else CPU (never parks);
                                 //    1: the fixed plan below; 2: the GPU with everything parkable parked
    bool place_gpu = false;      // (step 5) modes 1/2's answer
    mutable saguaro::model::vision::PlaceFacts facts;   // what the last place() was told
    int told_dev = -1;            // the card the loop named
    mutable std::deque<saguaro::model::vision::PlacePlan> plans;   // ... or one after the other, first
    mutable int places = 0;
    std::atomic<int> releases{0};
    std::atomic<bool> release_held{false};  // the test holds a release until it lets go
    std::atomic<bool> fail_on_gpu{false};   // an encode told the card fails
    std::vector<bool> ran_on_gpu() const {  // where each encode was told to run as it began
        std::lock_guard lk(mu_);
        return ran_;
    }
    uint64_t place_park = 0;     // (step 5) mode 1's park room

private:
    int n_embd_, tokens_;
    uint64_t loan_;
    bool on_gpu_ = false;
    std::atomic<int> encodes_{0};   // (host-pictures-141 step 4) the encode thread counts, the test reads
    std::atomic<bool> last_gpu_{false};   // (step 5) the backend the loop's pic_place told
    mutable std::mutex mu_;
    std::vector<bool> ran_;
    std::atomic<int> gpu_calls_{0};       // (step 5) how many times it told
};

// ---- what a Model's prefill saw (the picture step's record, for the tests) --------------------------------------

struct PicSeen {
    int count = 0;                              // the pictures the read carried
    std::vector<std::pair<int64_t, int64_t>> spans;   // (pos, n) per picture, in order
    int n_embd = 0;
    double row_sum = 0;                         // the rows' sum: the bits' fingerprint
};

// The model's synthetic tower (null when the family has none - a pack without "pic").
SyntheticTower* synth_tower(saguaro::model::Model& m);
// The model's prefill picture log (host-pictures-141: every prefill that carried pictures).
std::vector<PicSeen>& pic_log_of(saguaro::model::Model& m);
// (gl-pictures-141 review F1) the tower the model hands out: the tests swap the family's synthetic tower
// for one of their own (the test owns it - the model does not), so the loop's picture step runs under a
// real family seat adapter (GlimmerTower over the fake program - the toy's own set_gpu is a lock-free
// store, so only a real tower holds the shape the review's F1 froze the loop thread in).  The loop holds
// the tower at construction: swap before building the HostLoop.  nullptr: the family's own (the default).
void set_tower(saguaro::model::Model& m, saguaro::model::vision::Tower* t);

// Failure injection (the tests'): decode call number `fail_at` (1-based; 0: never) fails; with `lose` it also
// sets `lost` - a sticky device error the test's memory then reports on every copy.
struct Faults {
    int fail_at = 0;
    bool lose = false;
    bool lost = false;
    bool read = false;   // the next prefill fails instead
    int read_at = 0;     // ... or prefill number `read_at` (1-based)
    int copy_at = 0;     // a row of logits on its way to the host, number `copy_at` (1-based): the copy fails
    bool always = false; // every decode call fails, once `fail_at` is reached
    bool recovers = false;   // the model goes on after a lost device (Model::after_fault); what a failed call had is garbled
    // (read-join-144) the "join" pack's shared read (Model::read_begin(span)): hold_ms is slept after every
    // part read (the cancel tests' window to cancel mid-call); refuse/fail name the conversation whose part of
    // the next shared call is refused for card memory (Status::wait) or fails (the others go on).
    int join_hold_ms = 0;
    std::function<bool(uint64_t conv)> join_refuse = nullptr;
    std::function<bool(uint64_t conv)> join_fail = nullptr;
    // (PLAN-read-beside-chunk-145) a prefill of at least 512 tokens (the host's rate-measurement threshold)
    // sleeps this long before it returns: the read's own measured rate becomes slow enough for the by-time
    // chunk sizing to bite (the tests' window into "about a second of the read's own rate").
    int read_hold_ms = 0;
    // (PLAN-slow-read-chat-145) the family's smallest good read chunk when the host sizes a read's chunk by TIME
    // (HostConfig::read_wait_chunk / read_chunk's beside path; Model::read_chunk_least).  0: the family declares
    // none, so the host's beside_least binds - every case before this plan.  A family that reads very slowly
    // (NemoChonk's 14-21 tok/s, most experts in RAM) declares a small one so the chunk beside a chat stays a few
    // seconds instead of the 512-token floor's 25 s; the tests set it to watch the chunk and the chat's pause bound.
    int read_chunk_least = 0;
};
Faults& faults();
// What a call that never ended leaves of a chat: its fixed parts and the cells from its position on are anything.
void garble(const saguaro::model::SeqView& row);

// (read-join-144) the "join" pack's read figures: `calls` the read calls the model took (a prefill or a
// shared read), `parts` the read parts it processed (a shared call's rows), and `by_conv` the parts of each
// conversation - the tests count the chunks each prompt waited with these.
struct ReadCounts {
    int calls = 0, parts = 0;
    std::map<uint64_t, int64_t> by_conv;
};
ReadCounts& read_counts_of(saguaro::model::Model& m);

// (mm3-joined-144 step 1) the threads the model's engine calls came from, in order: every prefill, decode
// (and so begin), the shared read and the drafter's propose.  The engine's ordering - the feeds, the taps
// buffer, the ring - assumes they are all one thread (src/mm3/mm3_model.cu's chunk_ runs on the host loop's);
// a case pins exactly that, even with a picture's encode running on its own thread beside.
std::vector<std::thread::id> call_threads_of(saguaro::model::Model& m);

}  // namespace toy
