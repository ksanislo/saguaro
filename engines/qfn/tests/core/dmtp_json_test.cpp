// dmtp_json_test.cpp - PLAN-engine-json-depth-146: the DMTP loader's JSON reader
// (saguaro_qfn/core/dmtp_json.hpp - the parser moved out of src/core/dmtp.cpp verbatim, code motion
// only; it reads --draft-model DIR's config.json and model.safetensors header) descends no deeper
// than maya::kMaxJsonDepth (include/saguaro/json_depth.hpp, the one shared limit): a document nested
// past the limit is the parser's own error (parse returns false, the caller names the file), never a
// stack overflow - the plan's CPU probes SIGSEGVed it at 100K and 5M levels.  Header-only, CPU: no
// checkpoint, no model, no GPU (the settings_file_test pattern).
//
//     ctest -R dmtp_json_test
//     (or standalone: g++ -std=c++17 -Wall -Wextra -I include -I ../../include
//      tests/core/dmtp_json_test.cpp -o dmtp_json_test)

#include "saguaro_qfn/core/dmtp_json.hpp"

#include "saguaro/json_depth.hpp"

#include <cstdio>
#include <string>

using strata::core::dmtp_json::J;
using strata::core::dmtp_json::parse;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

// an array chain nested `levels` deep as the whole document (the root value is level 1)
std::string deep(int levels) {
    std::string s;
    s.reserve((size_t) levels * 2 + 8);
    s.append((size_t) levels, '[');
    s.append((size_t) levels, ']');
    return s;
}

}  // namespace

int main() {
    // a config.json-shaped document still reads: the loader's own shapes are far below the limit
    {
        J j;
        const bool ok = parse("{\"dflash_config\":{\"hidden_size\":2048,\"num_taps\":4,"
                              "\"target_layer_ids\":[1,2],\"mask_mode\":\"consecutive\"}}", j);
        CHECK(ok);
        CHECK(j.k == J::Obj);
        const J* dc = j.get("dflash_config");
        CHECK(dc != nullptr && dc->k == J::Obj);
        CHECK(dc->get("hidden_size") != nullptr && dc->get("hidden_size")->n == 2048);
        CHECK(dc->get("mask_mode") != nullptr && dc->get("mask_mode")->s == "consecutive");
    }
    // the limit does not bind at the limit: 256 nested arrays parse
    {
        J j;
        CHECK(parse(deep(maya::kMaxJsonDepth), j));
        CHECK(j.k == J::Arr);
    }
    // one level past the limit, and the plan's probe depths: refused (false), the process lives
    {
        J j;
        CHECK(!parse(deep(maya::kMaxJsonDepth + 1), j));
        CHECK(!parse(deep(1000), j));
        CHECK(!parse(deep(100000), j));
        CHECK(!parse(deep(5000000), j));
    }
    // a malformed document is still just malformed (the refusal did not change shape)
    {
        J j;
        CHECK(!parse("{\"dflash_config\":", j));
        CHECK(!parse("not json", j));
    }
    if (fails == 0) std::printf("dmtp_json_test: ok\n");
    return fails == 0 ? 0 : 1;
}