// sm61_join_off_test - the three sm_61 settings joined on this branch (sm61_hc_fp32_rows, sm61_batch_gdn,
// sm61_batch_attn; PR59, PR60, PR61): with the settings off every gate says no - so the kernels, the buffers
// and the graphs are today's, and the settings file the model host and saguaro-qfn read the same way takes
// the three keys and defaults them off.  Header-only, no GPU.  Built twice: as the CUDA build sees the
// rules, and with SAGUARO_USE_HIP, where every answer is no anyway.
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/core/settings_file.hpp"
#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"
#include "saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace hc = strata::prefill::hc_fp32;
namespace bg = strata::kernels::batch_gdn;
namespace ba = strata::kernels::batch_attn;
using strata::core::Settings;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL %s\n", what);
    ++fails;
}

namespace {

std::string write_config(const std::string& json) {
    static int serial = 0;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strata_sm61_join_off_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / ("config" + std::to_string(++serial) + ".json")).string();
    std::ofstream out(path, std::ios::binary);
    out << json;
    return path;
}

}  // namespace

int main() {
#if defined(SAGUARO_USE_HIP)
    constexpr bool cuda = false;
#else
    constexpr bool cuda = true;
#endif
    // The store holds the schema's defaults before any publish (a standalone binary, --plan): all three off
    check(!strata::core::kernel_switches().sm61_hc_fp32_rows, "the store defaults sm61_hc_fp32_rows off");
    check(!strata::core::kernel_switches().sm61_batch_gdn, "the store defaults sm61_batch_gdn off");
    check(!strata::core::kernel_switches().sm61_batch_attn, "the store defaults sm61_batch_attn off");

    // With the setting off, no card takes the new path - each gate's first argument is the setting, so off
    // answers no on every compute capability, pre-sm_75 build or not (the kernels, buffers and graphs stay
    // today's).  And with the setting on, the card rule is the one the PRs state (the test is not a tautology
    // of "false is false"): a Pascal card (cc 6.x) in a pre-sm_75 build takes hc_fp32's rows; batch_gdn takes
    // the card with gdn_p40; batch_attn takes it with attn_p40 and scores_p40.
    for (int cc : {0, 60, 61, 62, 70, 75, 80, 86, 89, 90, 100, 120}) {
        check(!hc::takes_card(false, true, cc), "hc_fp32 off: no card");
        check(!hc::takes_card(false, false, cc), "hc_fp32 off: no card");
        check(!bg::takes_card(false, true, cc), "batch_gdn off: no card");
        check(!bg::takes_card(false, false, cc), "batch_gdn off: no card");
        check(!ba::takes_card(false, true, true, cc), "batch_attn off: no card");
        check(!ba::takes_card(false, false, false, cc), "batch_attn off: no card");
        if (cuda) {
            check(hc::takes_card(true, true, cc) == (cc > 0 && cc < 70), "hc_fp32 on: the Pascal rule");
            check(bg::takes_card(true, true, cc) == (cc == 6), "batch_gdn on: the Pascal rule");
            check(ba::takes_card(true, true, true, cc) == (cc == 6), "batch_attn on: the Pascal rule");
            check(!ba::takes_card(true, true, false, cc), "batch_attn needs scores_p40");
            check(!bg::takes_card(true, false, cc), "batch_gdn needs gdn_p40");
        }
    }
    // The window and K/V rules are the settings' own, unchanged by the join: a spot check of each (an AMD
    // build refuses every window and every K/V, as its stubs do)
    {
        const int ntok2[2] = {3, 2};
        check(ba::takes_window(ntok2, 2) == cuda, "batch_attn's window rule");
        const int ntok1[1] = {5};
        check(!ba::takes_window(ntok1, 1), "batch_attn leaves a lone slot alone");
        check(bg::takes_window(ntok2, 2) == cuda, "batch_gdn's window rule");
        check(!bg::takes_window(ntok1, 1), "batch_gdn leaves a lone slot alone");
        check(ba::takes_kv(1, false) == cuda, "batch_attn's K/V rule");
        check(!ba::takes_kv(0, false), "batch_attn refuses another K/V format");
    }
    // The buffer rule beside the settings: with the setting off the path asks for no bytes (fp32_rows_bytes
    // is 0 without it), and a cache asked for nothing keeps every slot beside it - fits() with extra 0 is
    // the no-buffer case the model host's seam stands on.
    {
        const hc::Room room{24ll << 30, 1024ll << 20, 40ll << 20, 4096};
        check(hc::fits(room, 0), "no buffer asked: every expert slot stays");
        check(hc::slots(room, 0) == hc::slots(room, 256ll << 20) || hc::slots(room, 256ll << 20) < hc::slots(room, 0),
              "a buffer only ever takes slots, never invents them");
    }

    // The settings file both binaries read the same way (QfnEngine::load -> load_settings_file ->
    // publish_kernel_switches): the three keys are known, default off, and read into the store when on
    check(strata::core::settings_key_known("sm61_hc_fp32_rows"), "sm61_hc_fp32_rows is a settings key");
    check(strata::core::settings_key_known("sm61_batch_gdn"), "sm61_batch_gdn is a settings key");
    check(strata::core::settings_key_known("sm61_batch_attn"), "sm61_batch_attn is a settings key");
    {
        Settings s;
        std::string error;
        const std::string path = write_config(R"({"settings": {"sm61_hc_fp32_rows": true, "sm61_batch_gdn": true,
                                                                "sm61_batch_attn": true}})");
        if (!strata::core::load_settings_file(path, s, error)) {
            check(false, "a block with the three keys on loads");
        } else {
            check(s.switches.sm61_hc_fp32_rows && s.switches.sm61_batch_gdn && s.switches.sm61_batch_attn,
                  "the three keys read into the switches");
            strata::core::publish_kernel_switches(s.switches);
            check(strata::core::kernel_switches().sm61_hc_fp32_rows &&
                      strata::core::kernel_switches().sm61_batch_gdn &&
                      strata::core::kernel_switches().sm61_batch_attn,
                  "the loaded switches reach the store the kernels consult");
            // and back to the defaults, so nothing below or after sees them on
            Settings d;
            strata::core::load_settings_file(write_config(R"({"settings": {}})"), d, error);
            strata::core::publish_kernel_switches(d.switches);
            check(!strata::core::kernel_switches().sm61_hc_fp32_rows &&
                      !strata::core::kernel_switches().sm61_batch_gdn &&
                      !strata::core::kernel_switches().sm61_batch_attn,
                  "the defaults reach the store again");
        }
        Settings s2;
        if (strata::core::load_settings_file(write_config(R"({"settings": {}})"), s2, error))
            check(!s2.switches.sm61_hc_fp32_rows && !s2.switches.sm61_batch_gdn && !s2.switches.sm61_batch_attn,
                  "the three default off with no block");
        else
            check(false, "an empty settings block loads");
    }

    if (fails == 0) {
        std::printf("sm61_join_off_test: OK\n");
        return 0;
    }
    std::printf("sm61_join_off_test: %d FAIL\n", fails);
    return 1;
}