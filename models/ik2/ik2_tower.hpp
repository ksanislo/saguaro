// models/ik2/ik2_tower.hpp - Inkling 2's pictures on the model host: the external reader vision-glm
// (tools/vision/maya_vision.cpp over llama.cpp's mtmd with tools/vision/inkling2v_patch.py's inkling2v
// projector) behind the vision::Tower seat, as QFN's tower drives vision-qfn (models/qfn/qfn_tower.hpp) and
// Glimmer's drives vision-glimmer (models/glimmer/vision/glm_tower.hpp).  The reader takes one image file a
// call, so a request's IMG1 blob goes to it picture by picture, each a BMP with the server's pixels, and its
// SVE1 records are joined in prompt order (the seat's contract, model.hpp's vision::Tower).
//
// No text model is named: Inkling 2's reader reads its pictures from the mmproj alone (maya_vision.cpp:152 -
// the pinned llama.cpp has no "inkling2" architecture to open the GGUF with, and the encoder needs only the
// mmproj).  The protocol is the shared one (READY <n_embd>, ENC <img> <out> -> OK <n_tokens> <nx> <ny> <ms>
// or ERR <msg>, QUIT); the process wrapper is glimmer::vision::VisionProc's (glm_proc.hpp - the host's one
// child-process precedent).  The lifecycle is QFN's: the program starts at the first encode (Q9: nothing
// resident at load - the loan is counted in the plan, not reserved), the READY handshake checks the width
// against the model's, one ENC at a time (the host's picture step serialises them), a program that dies is
// said so by name and started again at the next encode, and release() / release_idle() give its card back.
// R1's order is place()'s (glm_tower.hpp's: free VRAM now, else the K/V park then the encode, else the CPU).
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

namespace glimmer::vision {
class VisionProc;
}

namespace saguaro::model::ik2 {

class Ik2Tower final : public vision::Tower {
public:
    struct Config {
        std::string exe, mmproj;   // the reader (vision-glm) and its mmproj file - no text model (Inkling 2's)
        int64_t n_embd = 0;        // the model's embedding width: the READY line is checked against it
        bool gpu = true;           // the config's "vision" entry's "gpu" (serve/families/ik2.py's to_host)
        int max_tokens = 4096;     // the reader's image-token cap (inkling2v_patch.py's set_limit_image_tokens)
        int threads = 0;           // 0: the program's own default
        uint64_t loan = 0;         // its VRAM while it runs (ik2_spec.hpp's kVisionLoan - the T4 measurement)
        double idle_s = 30;        // it leaves the card this long after its last picture ("elastic_idle_s")
    };

    explicit Ik2Tower(const Config& cfg);   // throws std::runtime_error: a file is missing
    ~Ik2Tower() override;
    Ik2Tower(const Ik2Tower&) = delete;
    Ik2Tower& operator=(const Ik2Tower&) = delete;

    // The activation loan at the tower's maximum input (Q9 / D-031): the plan's figure - kVisionLoan, the T4
    // measurement docs/INKLING2.md's section 10 keeps.  Between encodes nothing is resident; the program's own
    // use while it runs is the loan (the measurement replaces the figure term by term, as QFN's does).
    uint64_t peak_bytes() const override { return cfg_.gpu ? cfg_.loan : 0; }
    int tokens_per_picture() const override { return cfg_.max_tokens; }

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture (the
    // program writes it; the host's picture step reads it back and splices the rows at each `start`).
    // False + err: the program refused (its words), died, or its answer is not an OK line.  A card encode that
    // fails is read on the CPU for this request (QFN's retry, qfn_tower.cpp:169).
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // Where the last encode ran (the backend its program was started at; the place() of that encode).
    bool on_gpu() const override { return on_gpu_; }

    // R1's order (GlimmerTower::place / QfnTower::place): free VRAM now, else the K/V park then the encode,
    // else the CPU.  The need is the loan; none where the program already runs on the card - it holds it.
    vision::PlacePlan place(const vision::PlaceFacts& f) const override;

    // The backend the loop tells this tower's next encode to run at (place()'s answer); recorded lock-free
    // (the review's F1, glm_tower.hpp:82) and the restart is the encoder thread's, at the next encode.
    void set_gpu(bool gpu) override {
        want_gpu_.store(gpu && cfg_.gpu);
        used_.store(now());
    }
    int device() const override { return dev_.load(); }
    void set_device(int dev) override { dev_.store(dev); }   // (before the first encode)
    void release() override;   // the program ends: its weights, buffers and context go with it
    bool resident() const override { return on_card_.load(); }
    bool release_idle() override;   // true once nothing of it stands on a card any more; never waits

private:
    bool encode_once(const std::string& blob, const std::string& out, bool gpu, std::string& err,
                     const std::atomic<bool>* abandon);
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool ensure_running(bool gpu, std::string& err);
    bool start(const std::string& exe, bool gpu, std::string& err);
    void stop_locked();

    Config cfg_;
    std::mutex mu_;   // the program's lifecycle - encode (the encoder thread) vs ~Ik2Tower (the host's thread)
    std::unique_ptr<glimmer::vision::VisionProc> proc_;
    bool started_ = false, running_gpu_ = false;
    std::atomic<bool> on_gpu_{false}, want_gpu_{false}, on_card_{false};
    std::atomic<double> used_{0};
    std::atomic<int> dev_{0};
};

}  // namespace saguaro::model::ik2