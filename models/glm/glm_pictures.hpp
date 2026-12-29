// models/glm/glm_pictures.hpp - the GLM family's picture facts (glm-pictures-144, unit 6): the tower's loan,
// the picture's token cap, the config's picture settings, and the read's picture rows as the engine's image
// rows (Glm5Model::set_image_rows).  Host code, no device, no engine.
//
// The tower is the external vision-glm program (tools/vision/maya_vision.cpp, llama.cpp's mtmd) over the
// config's mmproj - the seat adapter is glm_tower.hpp's GlmTower, the same shape QFN's reader drives
// (models/qfn/qfn_tower.hpp) and Glimmer's drives (models/glimmer/vision/glm_tower.hpp).  The old program
// keeps working unchanged and stays the default: serve/server.py's Vision drives the same program the same
// way, and this is the port onto the shared model host (docs/design/GLM-ON-HOST.md).
#pragma once

#include "saguaro/model/model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

namespace saguaro::model::glm {

// ---- the loan and the cap (D-031; the seat's contract: a picture-serving tower's peak is never 0) --------------

// The loan's planning figure: the encoder's whole footprint on the card while it runs - the mmproj's weights
// (1,164,010,176 B, BF16: tools/glm/all_quants.json's mmproj-BF16) + its work buffers at the largest picture
// + the 256 MiB of slack the old server's measurement adds (serve/server.py's vision_footprint: used + base +
// 256 MB).  The old server MEASURED it on the card (vision-glm --measure's MEM line, cached per mmproj and
// card in vision-memory.json); this is the ESTIMATE until the card measures it - the shape is glimmer's
// kVisionLoanEstimate (glm_place.hpp:729; serve/server.py:3680's "the encoder's ~2 GB") and QFN's kVisionLoan
// (qfn_spec.hpp:57).  Only during an encode; nothing is reserved at load (Q9).
inline constexpr uint64_t kVisionLoanEstimate = (uint64_t) 2 * 1024 * 1024 * 1024;

// The image-token cap a picture is read at by default: the old server's - the largest of 4096 / 2048 / 1024
// whose measured footprint stays within 15% of the card (serve/server.py's vision_footprint; vision_max_cap's
// "the config's max_tokens when it names one, else ... (4096)").  The config names it ("max_tokens", below);
// the tower passes it to the program (--max-tokens) and the seat reports it as tokens_per_picture().
inline constexpr int kVisionTokensDefault = 4096;

// ---- the config's picture settings (ModelConfig::settings, then the family's environment, then the default -
// mm3_spec.hpp's setting()'s shape: the serve/ switch-over fills the config, until then the environment answers,
// as before) ---------------------------------------------------------------------------------------------

inline std::string vision_setting(const ModelConfig& cfg, const char* key, const char* env_name) {
    const auto it = cfg.settings.find(key);
    if (it != cfg.settings.end() && !it->second.empty()) return it->second;
    const char* v = std::getenv(env_name);
    return v == nullptr ? std::string() : std::string(v);
}

inline int vision_setting_int(const ModelConfig& cfg, const char* key, const char* env_name, int def, int lo, int hi) {
    const std::string s = vision_setting(cfg, key, env_name);
    return s.empty() ? def : std::clamp(std::atoi(s.c_str()), lo, hi);
}

inline bool vision_setting_bool(const ModelConfig& cfg, const char* key, const char* env_name, bool def) {
    const std::string s = vision_setting(cfg, key, env_name);
    if (s.empty()) return def;
    return !(s == "0" || s == "false" || s == "no" || s == "off");
}

// The tower's tuning (glm_tower.hpp's Config's knobs): the image-token cap, the program's threads, whether it
// may run on a card at all (place() still chooses per encode - R1's order), the program's flash-attention
// switch, and the idle time after which it leaves the card (QFN's elastic reader's shape, qfn_tower.hpp's
// idle_s).  The old config's "vision" entry's names (serve/server.py's VISION_KEEP: gpu, threads,
// max_tokens, no_flash_attn, resident), so the server side's mapping is one to one.
struct VisionTuning {
    int max_tokens = kVisionTokensDefault;
    int threads = 0;
    bool gpu = true;
    bool no_flash_attn = false;
    double idle_s = 30;
};

inline VisionTuning vision_tuning_of(const ModelConfig& cfg) {
    VisionTuning t;
    t.max_tokens = vision_setting_int(cfg, "max_tokens", "SAGUARO_GLM_VISION_MAX_TOKENS", kVisionTokensDefault, 64, 65536);
    t.threads = vision_setting_int(cfg, "threads", "SAGUARO_GLM_VISION_THREADS", 0, 0, 4096);
    t.gpu = vision_setting_bool(cfg, "gpu", "SAGUARO_GLM_VISION_GPU", true);
    t.no_flash_attn = vision_setting_bool(cfg, "no_flash_attn", "SAGUARO_GLM_VISION_NO_FA", false);
    const std::string idle = vision_setting(cfg, "idle_s", "SAGUARO_GLM_VISION_IDLE_S");
    if (!idle.empty()) t.idle_s = std::atof(idle.c_str());
    return t;
}

// ---- the read's pictures as the engine's image rows (glm_model.hpp's set_image_rows) ----------------------------

// The rows' positions and matrix for the engine: one absolute position per row (the picture's span,
// [pos, pos + n) - the IMG1 record's start, the prompt's own positions; GLM-5.3's image tokens take no
// positions of their own, the rows only replace the embeddings, generate.cpp:5487's GENI rule) and the rows
// contiguous in prompt order (one n_embd row a position, generate.cpp:5790's cur_img_rows).  False + err: a
// picture's rows are not the model's width, or a picture carries none.  The host's picture step has already
// checked the spans fit the prompt and do not overlap (host_loop.cpp's pic_build); this is the family's own
// check against the engine's embedding width - a read it refuses ends that request alone (the host's rule,
// host_loop.cpp's fail()).
inline bool seat_image_rows(std::span<const PictureRows> pics, int64_t n_embd,
                            std::vector<int64_t>& pos, std::vector<float>& rows, std::string& err) {
    pos.clear();
    rows.clear();
    size_t total = 0;
    for (const PictureRows& p : pics) {
        if (p.n_embd != n_embd) {
            err = "the picture rows are " + std::to_string(p.n_embd) + "-wide, the model's embedding is " +
                  std::to_string(n_embd) + "-wide";
            return false;
        }
        if (p.n <= 0 || p.rows == nullptr) {
            err = "the picture carries no rows";
            return false;
        }
        total += (size_t) p.n;
    }
    pos.reserve(total);
    rows.reserve(total * (size_t) std::max<int64_t>(0, n_embd));
    for (const PictureRows& p : pics) {
        for (int64_t i = 0; i < p.n; ++i) pos.push_back(p.pos + i);
        rows.insert(rows.end(), p.rows, p.rows + (size_t) p.n * (size_t) n_embd);
    }
    return true;
}

}  // namespace saguaro::model::glm
