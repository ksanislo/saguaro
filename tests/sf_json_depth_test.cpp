// tests/sf_json_depth_test.cpp - PLAN-engine-json-depth-146: the tree's JSON reader
// (src/strata_fmt/sf_json.h, strata_fmt::json_parse - the --settings-file / --facts / .strata
// manifest / host-config reader) descends no deeper than maya::kMaxJsonDepth
// (include/saguaro/json_depth.hpp, the one shared limit): a document nested past the limit is the
// parser's own error (std::runtime_error naming the limit), never a stack overflow - the plan's CPU
// probes SIGSEGVed the parser at 100K and 5M levels (10 MB of "[...]").  Header-only, CPU: no pack,
// no model, no GPU.
//
//     ctest -R sf_json_depth_test
//     (or standalone: g++ -std=c++17 -Wall -Wextra -I src -I include tests/sf_json_depth_test.cpp -o sf_json_depth_test)

#include "strata_fmt/sf_json.h"

#include <cstdio>
#include <stdexcept>
#include <string>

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

// `levels` objects nested under one key ("a"), 1 at the bottom
std::string deep_obj(int levels) {
    std::string s;
    s.reserve((size_t) levels * 7 + 8);
    for (int i = 0; i < levels; ++i) s += "{\"a\":";
    s += "1";
    for (int i = 0; i < levels; ++i) s += "}";
    return s;
}

// true when json_parse refuses the document with the depth error - the parser's own error
bool refused_deep(const std::string& text) {
    try {
        strata_fmt::json_parse(text);
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        return m.find("nested deeper than") != std::string::npos &&
               m.find(std::to_string(maya::kMaxJsonDepth)) != std::string::npos;
    }
    return false;
}

}  // namespace

int main() {
    // the limit does not bind at the limit: the deepest legal document parses, structure and all
    {
        const strata_fmt::JVal v = strata_fmt::json_parse(deep(maya::kMaxJsonDepth));
        CHECK(v.t == strata_fmt::JVal::ARR);
        CHECK(v.a.size() == 1);
    }
    {
        const strata_fmt::JVal v = strata_fmt::json_parse(deep_obj(maya::kMaxJsonDepth));
        CHECK(v.t == strata_fmt::JVal::OBJ);
        const strata_fmt::JVal* p = &v;
        for (int i = 1; i < maya::kMaxJsonDepth; ++i) p = &p->at("a");
        CHECK(p->t == strata_fmt::JVal::OBJ);          // the 256th object, level 256: the limit's edge
        CHECK(p->at("a").t == strata_fmt::JVal::NUM); // its value parses one level deeper, a scalar
        CHECK(p->at("a").i() == 1);
    }
    // one level past the limit, and the plan's probe depths: the parser's error, the process lives
    CHECK(refused_deep(deep(maya::kMaxJsonDepth + 1)));
    CHECK(refused_deep(deep_obj(maya::kMaxJsonDepth + 1)));
    CHECK(refused_deep("{\"a\":" + deep(1000) + "}"));
    CHECK(refused_deep(deep(1000)));
    CHECK(refused_deep(deep(100000)));
    CHECK(refused_deep(deep(5000000)));
    // a shallow document still reads as before: the limit changes nothing below it
    {
        const strata_fmt::JVal v =
            strata_fmt::json_parse("{\"n\":-2.5e3,\"s\":\"a\\tb\",\"b\":true,\"z\":null,\"a\":[1,{\"k\":2}]}");
        CHECK(v.t == strata_fmt::JVal::OBJ);
        CHECK(v.at("n").f() == -2500.0);
        CHECK(v.at("s").str() == "a\tb");
        CHECK(v.at("b").bv());
        CHECK(v.at("z").t == strata_fmt::JVal::NUL);
        CHECK(v.at("a")[1].at("k").i() == 2);
    }
    if (fails == 0) std::printf("sf_json_depth_test: ok\n");
    return fails == 0 ? 0 : 1;
}