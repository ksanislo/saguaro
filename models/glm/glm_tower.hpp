// models/glm/glm_tower.hpp - GLM-5.3-Flash's pictures on the model host: the external reader vision-glm
// (tools/vision/maya_vision.cpp, llama.cpp's mtmd) behind the runtime's vision::Tower seat (ARCH 3's
// Model::tower()), as QFN's reader drives vision-qfn (models/qfn/qfn_tower.hpp) and Glimmer's drives
// vision-glimmer (models/glimmer/vision/glm_tower.hpp).  The reader takes one image file a call
// (serve/server.py's Vision), so a request's IMG1 blob goes to it picture by picture, each a BMP with the
// server's pixels, and its SVE1 records are joined in prompt order (the host's picture step splices them at
// the image tokens' places, host-pictures-141 step 1).
//
// Q9 (ref/DECISIONS-ken-glimmer.md): nothing is resident between pictures - the program starts at the first
// encode, takes the card's room per encode (the loan the plan counted, glm_pictures.hpp's kVisionLoanEstimate)
// and leaves it after its idle time (release_idle); a card encode that failed runs again on the CPU, this
// request only.  The old program keeps working unchanged: this drives the same vision-glm the old server's
// Vision class does (serve/server.py), with the same READY / ENC / SVE1 protocol (maya_vision.cpp:16).
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

namespace glimmer::vision {
class VisionProc;   // the vision program's child process (models/glimmer/vision/glm_proc.hpp - QFN's reader
                    // drives it too; one program, one line in flight, the tower's encode the only writer)
}

namespace saguaro::model::glm {

class GlmTower final : public vision::Tower {
public:
    struct Config {
        std::string exe, mmproj, model;   // the reader, its mmproj, the text model's GGUF (the program opens it
                                          // vocab-only for the markers, maya_vision.cpp:155; empty: the mmproj's
                                          // own markers - the Inkling 2's road, maya_vision.cpp:153)
        int64_t n_embd = 0;               // the model's embedding width: the READY line's check (the mmproj's
                                          // clip.vision.projection_dim, maya_vision.cpp:176)
        int max_tokens = 4096;            // the image-token cap (--max-tokens; the seat's tokens_per_picture)
        int threads = 0;                  // the program's threads (0: its own)
        bool gpu = true;                  // it may run on a card (place() still chooses per encode, R1's order)
        bool no_flash_attn = false;       // --no-flash-attn (the old config's "no_flash_attn")
        double idle_s = 30;               // it leaves the card this long after its last picture (QFN's
                                          // "elastic_idle_s", qfn_tower.hpp's Config)
    };

    explicit GlmTower(const Config& cfg);   // throws std::runtime_error: a file is missing
    ~GlmTower() override;
    GlmTower(const GlmTower&) = delete;
    GlmTower& operator=(const GlmTower&) = delete;

    /// The loan the planner counts (D-031): the encoder's whole footprint on the card while it runs - the
    /// mmproj's weights, its work buffers and the old server's slack (glm_pictures.hpp's kVisionLoanEstimate,
    /// an ESTIMATE until the card measures it: vision-glm --measure's MEM line).  Never 0 for a tower that
    /// takes pictures (the seat's contract); 0 when the config keeps it off cards.
    uint64_t peak_bytes() const override;
    /// The cap the program reads at (--max-tokens): the seat's tokens_per_picture - the server scales every
    /// picture to it before encoding (the seat's contract).
    int tokens_per_picture() const override { return cfg_.max_tokens; }
    /// On the card, else - it did not start there, or ran out of memory - on the CPU, this request only.
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;
    bool on_gpu() const override { return on_gpu_; }
    /// R1's order (qfn_tower.cpp's place, on the seat's loan - the loan carries the weights here, unlike
    /// Glimmer's place which adds them): the free VRAM now; else the K/V park then the encode; else the CPU.
    vision::PlacePlan place(const vision::PlaceFacts& f) const override;
    void set_gpu(bool gpu) override {   // (the loop's thread: no lock - gl-pictures-141's review F1, the store
                                        // must not wait for an in-flight encode's readline)
        want_gpu_.store(gpu && cfg_.gpu);
        used_.store(now());
    }
    /// The card the encodes run on, as this process numbers it (the loop's pic_place / tower_room: a tower
    /// that computes on a card takes its loan through the card's lend path - the old engine's VLEND's road).
    int device() const override { return dev_.load(); }
    void set_device(int dev) override { dev_.store(dev); }   // (before the first encode)
    /// The card's room goes back at once where chats were parked for the last encode (the loop's rule).
    void release() override;
    /// It stands on a card now - its next encode needs no room.
    bool resident() const override { return on_card_.load(); }
    /// True once nothing of it stands on a card any more, stopping it after its own idle time; never waits.
    bool release_idle() override;

private:
    bool encode_once(const std::string& blob, const std::string& out, bool gpu, std::string& err,
                     const std::atomic<bool>* abandon);
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    bool ensure_running(bool gpu, std::string& err);
    bool start(const std::string& exe, bool gpu, std::string& err);
    void stop_locked(bool now = false);

    Config cfg_;
    std::mutex mu_;
    std::unique_ptr<glimmer::vision::VisionProc> proc_;
    bool started_ = false, running_gpu_ = false;
    std::atomic<bool> on_gpu_{false}, want_gpu_{false}, on_card_{false};
    std::atomic<double> used_{0};
    std::atomic<int> dev_{0};
};

}  // namespace saguaro::model::glm
