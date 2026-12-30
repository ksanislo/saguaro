// models/ds4/ds4_settings.hpp - the DeepSeek family's own settings at the load (ds4-tiers-145 step 1, the experts'
// RAM/SSD store's unit 7 of docs/design/DS4-ON-HOST.md): the three flags that size the store are family settings
// now - the config's "settings" block where the host names them, else the family's environment (the serve/ port
// writes them: SAGUARO_DS4_MMAP_EXPERTS / SAGUARO_DS4_SSD_CACHE / SAGUARO_DS4_SSD_POLICY, serve/families/ds4.py),
// else the engine's own defaults, as without them.  Each value means what the old program's flag meant
// (src/ds4/ds4_main.cpp:5418-5439): --mmap-experts on|off|auto, --ssd-cache a size in GB|auto|off,
// --ssd-policy lru|lfu.  A value the flag never took is refused here by name (the port refuses by name, never
// drops in silence), as the old program refused it at its parse.
#pragma once

#include "ds4_model.hpp"

#include <saguaro/model/model.hpp>

#include <cstdlib>
#include <string>

namespace saguaro::model::ds4 {

/// One of the family's settings: the config's "settings" block's `key` where it names one, else the
/// environment's `env_name`, else empty (the family reads its own environment, as before - mm3's pattern,
/// models/mm3/mm3_spec.hpp:67).
inline std::string ds4_setting(const ModelConfig& cfg, const char* key, const char* env_name) {
    const auto it = cfg.settings.find(key);
    if (it != cfg.settings.end() && !it->second.empty()) return it->second;
    const char* v = std::getenv(env_name);
    return v == nullptr ? std::string() : std::string(v);
}

/// The store's three settings into the engine's Options, each with the meaning the old program's flag had:
/// o.mmap_experts (1 on, 0 off, -1 auto), o.ssd_cache_gb (GB; < 0 auto, 0 off), o.ssd_policy (0 lru, 1 lfu).
/// Empty settings leave the Options as they are (the engine's defaults).  False with `err` where a value is not
/// one the flag took - named, as the port refuses by name.
inline bool expert_settings(const ModelConfig& cfg, maya::ds4::Options& o, std::string& err) {
    const std::string me = ds4_setting(cfg, "mmap_experts", "SAGUARO_DS4_MMAP_EXPERTS");
    if (!me.empty()) {
        if (me == "on") o.mmap_experts = 1;
        else if (me == "off") o.mmap_experts = 0;
        else if (me == "auto") o.mmap_experts = -1;
        else {
            err = "the experts' setting mmap_experts (" + me + ") is on, off or auto";
            return false;
        }
    }
    const std::string sc = ds4_setting(cfg, "ssd_cache", "SAGUARO_DS4_SSD_CACHE");
    if (!sc.empty()) {
        char* end = nullptr;
        const double gb = std::strtod(sc.c_str(), &end);
        if (sc == "auto") o.ssd_cache_gb = -1.0;
        else if (sc == "off") o.ssd_cache_gb = 0.0;
        else if (!sc.empty() && end != sc.c_str() && *end == '\0' && gb >= 0.0 && gb <= 1e6) o.ssd_cache_gb = gb;
        else {
            err = "the experts' setting ssd_cache needs a size in GB, auto or off, not \"" + sc + "\"";
            return false;
        }
    }
    const std::string sp = ds4_setting(cfg, "ssd_policy", "SAGUARO_DS4_SSD_POLICY");
    if (!sp.empty()) {
        if (sp == "lru") o.ssd_policy = 0;
        else if (sp == "lfu") o.ssd_policy = 1;
        else {
            err = "the experts' setting ssd_policy needs lru or lfu, not \"" + sp + "\"";
            return false;
        }
    }
    return true;
}

}  // namespace saguaro::model::ds4