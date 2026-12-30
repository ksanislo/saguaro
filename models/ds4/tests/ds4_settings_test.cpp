// models/ds4/tests/ds4_settings_test.cpp - the family's experts' store settings (ds4_settings.hpp, ds4-tiers-145
// step 1): each value means what the old program's flag meant (src/ds4/ds4_main.cpp:5418-5439) - --mmap-experts
// on|off|auto, --ssd-cache a size in GB|auto|off, --ssd-policy lru|lfu; the config's "settings" block names them
// first, else the family's environment, else the engine's defaults; a value the flag never took is refused by
// name.  CPU only: no engine, no pack, no card.
#include "ds4_settings.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace saguaro::model;
using saguaro::model::ds4::expert_settings;
using maya::ds4::Options;

static int checks = 0;

#define CHECK(x)                                                    \
    do {                                                            \
        ++checks;                                                   \
        if (!(x)) {                                                 \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
            std::exit(1);                                           \
        }                                                           \
    } while (0)

namespace {

void set_env(const char* name, const char* value) {
    if (value == nullptr) ::unsetenv(name);
    else ::setenv(name, value, 1);
}

void clear_env() {
    set_env("SAGUARO_DS4_MMAP_EXPERTS", nullptr);
    set_env("SAGUARO_DS4_SSD_CACHE", nullptr);
    set_env("SAGUARO_DS4_SSD_POLICY", nullptr);
}

// the engine's defaults, as the old program's Options left them with no flag given
void defaults(Options& o) {
    o = Options();
    CHECK(o.mmap_experts == -1 && o.ssd_cache_gb == 0.0 && o.ssd_policy == 0);
}

void test_no_setting_leaves_the_defaults() {
    clear_env();
    ModelConfig cfg;
    Options o;
    defaults(o);
    std::string err;
    CHECK(expert_settings(cfg, o, err));
    CHECK(o.mmap_experts == -1 && o.ssd_cache_gb == 0.0 && o.ssd_policy == 0);
    CHECK(err.empty());
}

void test_environment_means_what_the_flag_meant() {
    clear_env();
    {   // --mmap-experts on|off|auto (ds4_main.cpp:5418-5421)
        ModelConfig cfg;
        Options o;
        defaults(o);
        std::string err;
        set_env("SAGUARO_DS4_MMAP_EXPERTS", "on");
        CHECK(expert_settings(cfg, o, err) && o.mmap_experts == 1);
        set_env("SAGUARO_DS4_MMAP_EXPERTS", "off");
        CHECK(expert_settings(cfg, o, err) && o.mmap_experts == 0);
        set_env("SAGUARO_DS4_MMAP_EXPERTS", "auto");
        CHECK(expert_settings(cfg, o, err) && o.mmap_experts == -1);
    }
    {   // --ssd-cache GB|auto|off (ds4_main.cpp:5421-5431): auto -1.0, off 0.0, the size itself
        ModelConfig cfg;
        Options o;
        defaults(o);
        std::string err;
        set_env("SAGUARO_DS4_SSD_CACHE", "auto");
        CHECK(expert_settings(cfg, o, err) && o.ssd_cache_gb == -1.0);
        set_env("SAGUARO_DS4_SSD_CACHE", "off");
        CHECK(expert_settings(cfg, o, err) && o.ssd_cache_gb == 0.0);
        set_env("SAGUARO_DS4_SSD_CACHE", "40");
        CHECK(expert_settings(cfg, o, err) && o.ssd_cache_gb == 40.0);
        set_env("SAGUARO_DS4_SSD_CACHE", "0");
        CHECK(expert_settings(cfg, o, err) && o.ssd_cache_gb == 0.0);
        set_env("SAGUARO_DS4_SSD_CACHE", "2.5");
        CHECK(expert_settings(cfg, o, err) && o.ssd_cache_gb == 2.5);
    }
    {   // --ssd-policy lru|lfu (ds4_main.cpp:5432-5439)
        ModelConfig cfg;
        Options o;
        defaults(o);
        std::string err;
        set_env("SAGUARO_DS4_SSD_POLICY", "lfu");
        CHECK(expert_settings(cfg, o, err) && o.ssd_policy == 1);
        set_env("SAGUARO_DS4_SSD_POLICY", "lru");
        CHECK(expert_settings(cfg, o, err) && o.ssd_policy == 0);
    }
    clear_env();
}

void test_a_value_the_flag_never_took_is_refused_by_name() {
    clear_env();
    ModelConfig cfg;
    Options o;
    defaults(o);
    std::string err;
    set_env("SAGUARO_DS4_MMAP_EXPERTS", "yes");
    CHECK(!expert_settings(cfg, o, err));
    CHECK(err.find("mmap_experts") != std::string::npos && err.find("yes") != std::string::npos);
    set_env("SAGUARO_DS4_MMAP_EXPERTS", nullptr);
    set_env("SAGUARO_DS4_SSD_CACHE", "40x");
    CHECK(!expert_settings(cfg, o, err));
    CHECK(err.find("ssd_cache") != std::string::npos);
    set_env("SAGUARO_DS4_SSD_CACHE", "-1");
    CHECK(!expert_settings(cfg, o, err));   // (the flag's own bounds: 0 .. 1e6)
    set_env("SAGUARO_DS4_SSD_CACHE", nullptr);
    set_env("SAGUARO_DS4_SSD_POLICY", "fifo");
    CHECK(!expert_settings(cfg, o, err));
    CHECK(err.find("ssd_policy") != std::string::npos);
    clear_env();
    // the refused values changed nothing of the Options (the refusal stands before any of them is taken)
    CHECK(o.mmap_experts == -1 && o.ssd_cache_gb == 0.0 && o.ssd_policy == 0);
}

void test_the_settings_block_names_them_first() {
    clear_env();
    set_env("SAGUARO_DS4_SSD_CACHE", "off");
    ModelConfig cfg;
    cfg.settings["ssd_cache"] = "auto";
    cfg.settings["mmap_experts"] = "on";
    cfg.settings["ssd_policy"] = "lfu";
    Options o;
    defaults(o);
    std::string err;
    CHECK(expert_settings(cfg, o, err));
    CHECK(o.ssd_cache_gb == -1.0 && o.mmap_experts == 1 && o.ssd_policy == 1);
    // an empty setting there falls back to the environment, as mm3's does (models/mm3/mm3_spec.hpp:67-72)
    cfg.settings["ssd_cache"] = "";
    CHECK(expert_settings(cfg, o, err));
    CHECK(o.ssd_cache_gb == 0.0);
    clear_env();
}

}  // namespace

int main() {
    test_no_setting_leaves_the_defaults();
    test_environment_means_what_the_flag_meant();
    test_a_value_the_flag_never_took_is_refused_by_name();
    test_the_settings_block_names_them_first();
    clear_env();
    std::fprintf(stderr, "ds4_settings_test: %d checks ok\n", checks);
    return 0;
}