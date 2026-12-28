// models/glm/glm_tower.cpp - see glm_tower.hpp.  The shape is QFN's reader's (models/qfn/qfn_tower.cpp):
// the program starts at the first encode (nothing starts here - Q9), one image a call (the reader takes a
// file, not the blob), the records joined in prompt order, a card encode that failed runs again on the CPU
// this request only, and the program is restarted fresh at the other backend (Q9's place is per encode).
// The program's own protocol is maya_vision.cpp's: READY <n_embd>, ENC <image> <out> -> OK / ERR, QUIT.
#include "glm/glm_tower.hpp"

#include "glm/glm_pictures.hpp"   // kVisionLoanEstimate: the loan the planner counts (one place)

#include "glimmer/vision/glm_proc.hpp"
#include "saguaro/sched/img1.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace saguaro::model::glm {

namespace fs = std::filesystem;

namespace {

struct File {
    std::FILE* f = nullptr;
    ~File() { close(); }
    bool close() {
        const bool ok = f == nullptr || std::fclose(f) == 0;
        f = nullptr;
        return ok;
    }
};

// 24-bit BMP, bottom row first: every image reader takes it and the pixels stay what they are
// (qfn_tower.cpp's write_bmp - the reader is the same mtmd behind both towers).
bool write_bmp(const std::string& path, const std::vector<uint8_t>& rgb, int32_t w, int32_t h) {
    const size_t line = ((size_t) w * 3 + 3) / 4 * 4;
    std::vector<uint8_t> b(54 + line * (size_t) h, 0);
    auto u32 = [&](size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); };
    b[0] = 'B', b[1] = 'M';
    u32(2, (uint32_t) b.size());
    u32(10, 54);
    u32(14, 40);
    u32(18, (uint32_t) w);
    u32(22, (uint32_t) h);
    b[26] = 1, b[28] = 24;
    u32(34, (uint32_t) (line * (size_t) h));
    for (int32_t y = 0; y < h; ++y) {
        const uint8_t* s = rgb.data() + (size_t) (h - 1 - y) * (size_t) w * 3;
        uint8_t* d = b.data() + 54 + (size_t) y * line;
        for (int32_t x = 0; x < w; ++x) d[x * 3] = s[x * 3 + 2], d[x * 3 + 1] = s[x * 3 + 1], d[x * 3 + 2] = s[x * 3];
    }
    File f{std::fopen(path.c_str(), "wb")};
    return f.f != nullptr && std::fwrite(b.data(), 1, b.size(), f.f) == b.size() && f.close();
}

bool append(const std::string& path, std::FILE* to) {
    File f{std::fopen(path.c_str(), "rb")};
    if (f.f == nullptr) return false;
    std::vector<char> b(1 << 20);
    size_t n = 0;
    while ((n = std::fread(b.data(), 1, b.size(), f.f)) > 0)
        if (std::fwrite(b.data(), 1, n, to) != n) return false;
    return std::ferror(f.f) == 0;
}

}  // namespace

GlmTower::GlmTower(const Config& cfg) : cfg_(cfg), proc_(std::make_unique<glimmer::vision::VisionProc>()) {
    std::error_code ec;
    if (cfg_.exe.empty() || !fs::is_regular_file(cfg_.exe, ec))
        throw std::runtime_error("the picture reader " +
                                 (cfg_.exe.empty() ? std::string("is not named (--vision-exe)") : cfg_.exe + " is not a file"));
    if (!fs::is_regular_file(cfg_.mmproj, ec))
        throw std::runtime_error("the picture reader's mmproj " + cfg_.mmproj + " is not a file");
    if (!cfg_.model.empty() && !fs::is_regular_file(cfg_.model, ec))
        throw std::runtime_error("the picture reader's text model " + cfg_.model + " is not a file");
}

GlmTower::~GlmTower() {
    std::lock_guard lk(mu_);
    stop_locked();
}

uint64_t GlmTower::peak_bytes() const {   // (the seat's contract: never 0 for a tower that takes pictures -
    return cfg_.gpu ? kVisionLoanEstimate : 0;   // the config keeping it off cards is the one road to 0)
}

void GlmTower::stop_locked(bool now) {
    proc_->stop(now);   // (an abandoned encode's program is killed at once - its answer is nobody's)
    started_ = false;
    running_gpu_ = false;
    on_card_ = false;
}

void GlmTower::release() {
    std::lock_guard lk(mu_);
    if (started_ && running_gpu_) stop_locked();
}

bool GlmTower::release_idle() {
    if (now() - used_.load() < cfg_.idle_s) return false;
    std::unique_lock lk(mu_, std::try_to_lock);
    if (!lk.owns_lock()) return false;   // (an encode runs)
    if (started_ && running_gpu_) stop_locked();
    return true;
}

vision::PlacePlan GlmTower::place(const vision::PlaceFacts& f) const {   // (qfn_tower.cpp's place, on the
    // seat's loan - the loan carries the weights here, unlike Glimmer's place which adds them; and a program
    // already on the card holds its room, glimmer_tower.cpp:58's shape)
    vision::PlacePlan plan;
    if (!cfg_.gpu) return plan;
    const uint64_t all = running_gpu_ ? 0 : f.loan;
    if (f.free_vram >= all) {
        plan.gpu = true;
        return plan;
    }
    const uint64_t need = all - f.free_vram;
    if (f.parkable >= need && f.host_ram >= need) {
        plan.gpu = true;
        plan.park_bytes = need;
    }
    return plan;
}

bool GlmTower::start(const std::string& exe, bool gpu, std::string& err) {
    // the program's own arguments (maya_vision.cpp:82-97): the mmproj, the text model's markers (optional),
    // the backend, the threads and the image-token cap.  The warm-up stays on (the GPU program allocates its
    // work buffers at the largest picture before READY - maya_vision.cpp:194 - which is what the loan covers).
    std::vector<std::string> args = {exe, "--mmproj", cfg_.mmproj};
    if (!cfg_.model.empty()) args.push_back("--model"), args.push_back(cfg_.model);
    if (gpu) args.push_back("--gpu");
    if (cfg_.threads > 0) args.push_back("--threads"), args.push_back(std::to_string(cfg_.threads));
    if (cfg_.max_tokens > 0) args.push_back("--max-tokens"), args.push_back(std::to_string(cfg_.max_tokens));
    if (cfg_.no_flash_attn) args.push_back("--no-flash-attn");
    if (!proc_->start(args, err, gpu ? glimmer::vision::one_card_env(dev_) : glimmer::vision::ProcEnv{})) {
        err = "the picture reader could not start: " + err;
        return false;
    }
    std::string line;
    auto answer = [&] { return line.rfind("READY ", 0) == 0 || line.rfind("ERR ", 0) == 0; };
    while (proc_->readline(line, err) && !answer()) {}   // (a reader that dies may print a debugger's lines first)
    if (line.rfind("READY ", 0) != 0) {
        err = "the picture reader did not start" + (answer() ? ": " + line.substr(4) : std::string(" (its own message is in the log above)"));
        proc_->stop();
        return false;
    }
    // the width check: the rows the program writes must be the model's embedding width (the mmproj's
    // clip.vision.projection_dim - NcTower's n_out != geo.E refusal's shape, nc_model.cpp:322)
    if (const int64_t n = std::atoll(line.c_str() + 6); cfg_.n_embd > 0 && n != cfg_.n_embd) {
        err = "the picture reader's rows are " + std::to_string(n) + " wide, the model's " + std::to_string(cfg_.n_embd);
        proc_->stop();
        return false;
    }
    started_ = true;
    running_gpu_ = gpu;
    on_gpu_ = gpu;
    on_card_ = gpu;
    return true;
}

bool GlmTower::ensure_running(bool gpu, std::string& err) {
    if (started_ && proc_->alive() && running_gpu_ == gpu) return true;
    // a program that died, or running at the other backend: a fresh one for this encode (QFN's restart;
    // Q9's place is per encode - a backend switch is a restart, never a reconfiguration)
    if (started_) stop_locked();
    return start(cfg_.exe, gpu, err);
}

bool GlmTower::encode(const std::string& blob, const std::string& out, std::string& err, const std::atomic<bool>* abandon) {
    std::lock_guard lk(mu_);
    const bool gpu = want_gpu_;
    if (encode_once(blob, out, gpu, err, abandon)) return true;
    // (a card encode that failed runs again on the CPU, this request only - the request's answer does not end
    // on a card's shortage; qfn_tower.cpp's encode)
    if (!gpu || (abandon != nullptr && abandon->load())) return false;
    std::fprintf(stderr, "[host] the pictures could not be read on the card (%s); this request's are read on the CPU\n", err.c_str());
    stop_locked();
    err.clear();
    return encode_once(blob, out, false, err, abandon);
}

bool GlmTower::encode_once(const std::string& blob, const std::string& out, bool gpu, std::string& err,
                           const std::atomic<bool>* abandon) {
    std::vector<sched::Img1Header> heads;
    if (!sched::img1_headers(blob, heads, err)) return false;
    File in{std::fopen(blob.c_str(), "rb")};
    if (in.f == nullptr || std::fseek(in.f, 8, SEEK_SET) != 0) return err = "the picture file cannot be read: " + blob, false;
    if (!ensure_running(gpu, err)) return false;
    File to{std::fopen(out.c_str(), "wb")};
    if (to.f == nullptr) return err = "cannot write " + out, false;
    const std::string pic = out + ".bmp", rows = out + ".one";
    struct Gone {
        const std::string &a, &b;
        ~Gone() {
            std::error_code e;
            fs::remove(a, e);
            fs::remove(b, e);
        }
    } gone{pic, rows};
    std::vector<uint8_t> rgb;
    for (const sched::Img1Header& h : heads) {
        if (abandon != nullptr && abandon->load()) return err = "the encode was abandoned", false;
        rgb.resize((size_t) h.width * (size_t) h.height * 3);
        if (std::fseek(in.f, 16, SEEK_CUR) != 0 || std::fread(rgb.data(), 1, rgb.size(), in.f) != rgb.size())
            return err = "not an IMG1 picture file (pixels)", false;
        if (!write_bmp(pic, rgb, h.width, h.height)) return err = "cannot write " + pic, false;
        std::string line;
        auto answer = [&] { return line.rfind("OK ", 0) == 0 || line.rfind("ERR ", 0) == 0; };
        bool said = proc_->writeline("ENC " + pic + " " + rows, err);
        while (said && (said = proc_->readline(line, err, abandon)) && !answer()) {}   // (a debugger's lines, as above)
        if (abandon != nullptr && abandon->load()) {   // (the program ends with it - its answer is nobody's)
            stop_locked(true);
            return err = "the encode was abandoned", false;
        }
        if (!said) {
            err = "the picture reader ended: " + err;
            stop_locked();
            return false;
        }
        if (line.rfind("OK ", 0) != 0) {
            // the program's words (maya_vision.cpp's ERR line); the program lives - the next encode tries again
            err = line.rfind("ERR ", 0) == 0 ? line.substr(4) : line;
            if (err.empty()) err = "the picture reader's answer is not an OK line";
            return false;
        }
        if (!append(rows, to.f)) return err = "the picture reader's rows could not be read", false;
    }
    used_.store(now());
    return to.close() || (err = "cannot write " + out, false);
}

}  // namespace saguaro::model::glm
