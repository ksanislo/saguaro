// loop_adapter_json_test.cpp - PLAN-engine-json-depth-146: the Looped adapter loader's JSON reader
// (saguaro_qfn/kernels/loop_adapter_json.hpp - the parser moved out of src/kernels/cuda/
// loop_adapter.cu verbatim, code motion only; it reads --loop-adapter FILE's safetensors header and
// optional sidecar .json) descends no deeper than maya::kMaxJsonDepth
// (include/saguaro/json_depth.hpp, the one shared limit): a document nested past the limit is the
// parser's own error (parse_json returns false, the caller names the file), never a stack overflow -
// the plan's CPU probes SIGSEGVed it at 100K and 5M levels.  Header-only, CPU: no checkpoint, no
// model, no GPU (the loop_adapter_test pattern).
//
//     ctest -R loop_adapter_json_test
//     (or standalone: g++ -std=c++17 -Wall -Wextra -I include -I ../../include
//      src/kernels/loop_adapter_json_test.cpp -o loop_adapter_json_test)

#include "saguaro_qfn/kernels/loop_adapter_json.hpp"

#include "saguaro/json_depth.hpp"

#include <cstdio>
#include <string>

using strata::kernels::loop_adapter_json::JsonVal;
using strata::kernels::loop_adapter_json::parse_json;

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
    // a safetensors-header-shaped document still reads: the loader's own shapes are far below the limit
    {
        JsonVal v;
        const bool ok = parse_json("{\"blk0.weight\":{\"dtype\":\"BF16\",\"shape\":[64,32],"
                                   "\"data_offsets\":[0,4096]},\"__metadata__\":{}}", v);
        CHECK(ok);
        CHECK(v.type == JsonVal::kObj);
        auto it = v.obj.find("blk0.weight");
        CHECK(it != v.obj.end());
        CHECK(it->second.obj.at("dtype").str == "BF16");
        CHECK(it->second.obj.at("shape").arr.size() == 2);
        CHECK(it->second.obj.at("data_offsets").arr[1].num == 4096);
    }
    // the limit does not bind at the limit: 256 nested arrays parse
    {
        JsonVal v;
        CHECK(parse_json(deep(maya::kMaxJsonDepth), v));
        CHECK(v.type == JsonVal::kArr);
    }
    // one level past the limit, and the plan's probe depths: refused (false), the process lives
    {
        JsonVal v;
        CHECK(!parse_json(deep(maya::kMaxJsonDepth + 1), v));
        CHECK(!parse_json(deep(1000), v));
        CHECK(!parse_json(deep(100000), v));
        CHECK(!parse_json(deep(5000000), v));
    }
    // a malformed document is still just malformed (the refusal did not change shape)
    {
        JsonVal v;
        CHECK(!parse_json("{\"blk0\":", v));
        CHECK(!parse_json("not json", v));
    }
    if (fails == 0) std::printf("loop_adapter_json_test: ok\n");
    return fails == 0 ? 0 : 1;
}