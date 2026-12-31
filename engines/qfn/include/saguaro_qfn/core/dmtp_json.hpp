// include/saguaro_qfn/core/dmtp_json.hpp - the DMTP loader's small JSON reader (config.json and the
// safetensors header of --draft-model DIR), moved out of src/core/dmtp.cpp verbatim so a CPU test can
// run the same code the CUDA / HIP build runs (the MU-11 shape: the host half, backend-neutral).
// The parser is the loader's own: a value is a bool, false = malformed, no message (the caller names
// the file).
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "saguaro/json_depth.hpp"   // maya::kMaxJsonDepth: the one depth limit (PLAN-engine-json-depth-146)

namespace strata::core::dmtp_json {

struct J {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    double n = 0;
    bool b = false;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    const J* get(const std::string& key) const {
        for (const auto& kv : o)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct Parser {
    const char* p;
    const char* e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if ((size_t) (e - p) >= n && std::memcmp(p, w, n) == 0) { p += n; return true; }
        return false;
    }
    std::string str() {
        std::string out;
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'u': out += '?'; p += std::min<ptrdiff_t>(4, e - p - 1); break;
                    default: out += *p; break;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (p >= e) ok = false;
        else ++p;
        return out;
    }
    // depth is the value's nesting level (the root value is 1): a container deeper than
    // maya::kMaxJsonDepth is this parser's error (ok = false), never a stack overflow
    J val(int depth) {
        J v;
        ws();
        if (p >= e) { ok = false; return v; }
        if (*p == '{') {
            if (depth > maya::kMaxJsonDepth) { ok = false; return v; }
            v.k = J::Obj;
            ++p;
            ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws();
                if (p >= e || *p != '"') { ok = false; break; }
                std::string key = str();
                ws();
                if (p >= e || *p != ':') { ok = false; break; }
                ++p;
                v.o.emplace_back(std::move(key), val(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            if (depth > maya::kMaxJsonDepth) { ok = false; return v; }
            v.k = J::Arr;
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.a.push_back(val(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (*p == '"') {
            v.k = J::Str;
            v.s = str();
        } else if (lit("true")) {
            v.k = J::Bool;
            v.b = true;
        } else if (lit("false")) {
            v.k = J::Bool;
        } else if (lit("null")) {
        } else {
            char* end = nullptr;
            v.n = std::strtod(p, &end);
            if (end == p) ok = false;
            v.k = J::Num;
            p = end;
        }
        return v;
    }
};

inline bool parse(const std::string& text, J& out) {
    Parser ps{text.data(), text.data() + text.size()};
    out = ps.val(1);
    return ps.ok;
}

}  // namespace strata::core::dmtp_json
