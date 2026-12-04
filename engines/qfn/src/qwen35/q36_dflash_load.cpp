// q36_dflash_load.cpp - see q36_dflash_load.hpp.
#include "q36_dflash_load.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

namespace strata::qwen35::dflash {
namespace {

// ---- a small JSON reader (config.json and the safetensors header: objects, arrays, strings, numbers, literals)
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
        ++p;   // the opening quote
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'u': out += '?'; p += std::min<ptrdiff_t>(4, e - p - 1); break;   // (no names need it)
                    default: out += *p;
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
    J val() {
        J v;
        ws();
        if (p >= e) { ok = false; return v; }
        if (*p == '{') {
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
                v.o.emplace_back(std::move(key), val());
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            v.k = J::Arr;
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.a.push_back(val());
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

bool parse(const std::string& text, J& out) {
    Parser ps{text.data(), text.data() + text.size()};
    out = ps.val();
    return ps.ok;
}

bool slurp(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[65536];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, k);
    std::fclose(f);
    return true;
}

uint16_t f32_f16(float f) {   // round to nearest even, as the hardware conversion
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0));
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((uint32_t) exp << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (sign | h);
}

float f16_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ffu, x;
    if (exp == 0) {
        if (man == 0) x = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            x = sign | (exp << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (man << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

}  // namespace

float bf16_f32(uint16_t h) {
    const uint32_t x = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

const Checkpoint::T* Checkpoint::find(const std::string& name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

const uint16_t* Checkpoint::bf16(const std::string& name) const {
    const T* t = find(name);
    return t ? reinterpret_cast<const uint16_t*>(data.data() + t->off) : nullptr;
}

bool read_config(const std::string& dir, Config& c, std::string& err) {
    std::string text;
    if (!slurp(dir + "/config.json", text)) { err = "dflash: cannot read " + dir + "/config.json"; return false; }
    J j;
    if (!parse(text, j) || j.k != J::Obj) { err = "dflash: config.json does not parse"; return false; }
    const J* dc = j.get("dflash_config");
    auto num = [&](const J* o, const char* k, double dflt) {
        const J* v = o ? o->get(k) : nullptr;
        return v && v->k == J::Num ? v->n : dflt;
    };
    if (const J* a = j.get("architectures"); !a || a->k != J::Arr || a->a.empty() || a->a[0].s != "DFlash2DraftModel") {
        err = "dflash: config.json is not a DFlash2DraftModel";
        return false;
    }
    if (!dc) { err = "dflash: config.json has no dflash_config"; return false; }
    c.N = (int) num(&j, "hidden_size", 0);
    c.L = (int) num(&j, "num_hidden_layers", 0);
    c.NH = (int) num(&j, "num_attention_heads", 0);
    c.NKV = (int) num(&j, "num_key_value_heads", 0);
    c.HD = (int) num(&j, "head_dim", 0);
    c.I = (int) num(&j, "intermediate_size", 0);
    c.vocab = (int64_t) num(&j, "vocab_size", 0);
    c.window = (int) num(&j, "sliding_window", 0);
    c.eps = (float) num(&j, "rms_norm_eps", 1e-6);
    const J* rp = j.get("rope_parameters");
    c.theta = (float) num(rp ? rp : j.get("rope_scaling"), "rope_theta", num(&j, "rope_theta", 1e7));
    const J* ic = j.get("is_causal");
    if (!ic || ic->k != J::Bool) ic = dc->get("causal");
    c.causal = ic && ic->k == J::Bool ? ic->b : false;
    c.block = (int) num(dc, "block_size", num(&j, "block_size", 8));
    c.mask = (int) num(dc, "mask_token_id", -1);
    c.ks = (int) num(dc, "conv_kernel_size", 0);
    c.group = (int) num(dc, "conv_group_size", 0);
    c.rank = (int) num(dc, "selector_rank", 0);
    c.topk = (int) num(dc, "selector_top_k", 0);
    c.out_mult = (float) num(dc, "output_multiplier", 1.0);
    c.taps.clear();
    if (const J* t = dc->get("target_layer_ids"); t && t->k == J::Arr)
        for (const J& v : t->a) c.taps.push_back((int) v.n);
    if (const J* sc = dc->get("final_logit_softcapping"); sc && sc->k == J::Num) { err = "dflash: a selector softcap is not supported"; return false; }
    if (const J* sb = dc->get("attention_sink_bias"); sb && sb->k == J::Bool && sb->b) { err = "dflash: attention sinks are not supported"; return false; }
    if (const J* am = dc->get("attention_mode"); am && am->k == J::Str && am->s != "gqa") { err = "dflash: attention_mode " + am->s + " is not supported"; return false; }
    // what the kernels were written for (QFN's DFlash2 kernels + the GQA attention here)
    if (c.HD != 128 || c.ks != 2 || c.rank != 256 || c.topk != 16 || c.block != 8 || c.N % 512 || c.I % 512 || c.N > 3072 ||
        c.NH % c.NKV || (c.NH / c.NKV) % 4 || c.window > 2048 || c.window < 16 || c.mask < 0 || c.taps.empty() || c.L > 8 ||
        c.group <= 0 || c.N % c.group || c.out_mult != 1.0f) {
        err = "dflash: this drafter's shape is not one the kernels take (head_dim 128, conv 2 taps, selector 256 / 16, block 8, "
              "hidden a multiple of 512 up to 3072, 4k query heads per key head, window <= 2048)";
        return false;
    }
    return true;
}

bool read_checkpoint(const std::string& dir, Checkpoint& ck, std::string& err) {
    if (!read_config(dir, ck.cfg, err)) return false;
    const std::string path = dir + "/model.safetensors";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "dflash: cannot open " + path; return false; }
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> fc(f, std::fclose);
    uint64_t hn = 0;
    if (std::fread(&hn, 8, 1, f) != 1 || hn > (64u << 20)) { err = "dflash: " + path + " is not a safetensors file"; return false; }
    std::string hdr(hn, ' ');
    if (std::fread(hdr.data(), 1, hn, f) != hn) { err = "dflash: the safetensors header is cut short"; return false; }
    J j;
    if (!parse(hdr, j) || j.k != J::Obj) { err = "dflash: the safetensors header does not parse"; return false; }
    uint64_t end = 0;
    for (const auto& kv : j.o) {
        if (kv.first == "__metadata__") continue;
        const J* dt = kv.second.get("dtype");
        const J* sh = kv.second.get("shape");
        const J* of = kv.second.get("data_offsets");
        if (!dt || !sh || !of || of->a.size() != 2) { err = "dflash: tensor " + kv.first + ": bad header entry"; return false; }
        if (dt->s != "BF16") { err = "dflash: tensor " + kv.first + " is " + dt->s + " (BF16 expected)"; return false; }
        Checkpoint::T t;
        for (const J& d : sh->a) t.shape.push_back((int64_t) d.n);
        t.off = (uint64_t) of->a[0].n;
        t.bytes = (uint64_t) of->a[1].n - t.off;
        int64_t cnt = 1;
        for (int64_t d : t.shape) cnt *= d;
        if ((uint64_t) cnt * 2 != t.bytes) { err = "dflash: tensor " + kv.first + ": size does not match its shape"; return false; }
        end = std::max(end, t.off + t.bytes);
        ck.tensors[kv.first] = t;
    }
    ck.data.resize(end);
    if (std::fread(ck.data.data(), 1, end, f) != end) { err = "dflash: " + path + " is shorter than its header says"; return false; }
    const Config& c = ck.cfg;
    const int64_t G = c.N / c.group, ntap = (int64_t) c.taps.size();
    auto want = [&](const std::string& name, std::vector<int64_t> shape) {
        const Checkpoint::T* t = ck.find(name);
        if (!t) { err = "dflash: tensor " + name + " is missing"; return false; }
        if (t->shape != shape) { err = "dflash: tensor " + name + " has an unexpected shape"; return false; }
        return true;
    };
    bool ok = want("fc.weight", {c.N, ntap * c.N}) && want("hidden_norm.weight", {c.N}) && want("norm.weight", {c.N}) &&
              want("candidate_selector.hidden_projection.weight", {c.rank, c.N}) &&
              want("candidate_selector.predecessor_codebook", {c.vocab, c.rank}) &&
              want("candidate_selector.successor_codebook", {c.vocab, c.rank});
    for (int l = 0; ok && l < c.L; ++l)
        ok = want(lname(l, "input_layernorm.weight"), {c.N}) && want(lname(l, "post_attention_layernorm.weight"), {c.N}) &&
             want(lname(l, "attention_conv.base_kernel"), {2, c.ks, c.N}) && want(lname(l, "mlp_conv.base_kernel"), {2, c.ks, c.N}) &&
             want(lname(l, "attention_conv.kernel_projection.weight"), {2 * c.ks * G, c.N}) &&
             want(lname(l, "mlp_conv.kernel_projection.weight"), {2 * c.ks * G, c.N}) &&
             want(lname(l, "self_attn.q_proj.weight"), {(int64_t) c.NH * c.HD, c.N}) &&
             want(lname(l, "self_attn.k_proj.weight"), {(int64_t) c.NKV * c.HD, c.N}) &&
             want(lname(l, "self_attn.v_proj.weight"), {(int64_t) c.NKV * c.HD, c.N}) &&
             want(lname(l, "self_attn.o_proj.weight"), {c.N, (int64_t) c.NH * c.HD}) &&
             want(lname(l, "self_attn.q_norm.weight"), {c.HD}) && want(lname(l, "self_attn.k_norm.weight"), {c.HD}) &&
             want(lname(l, "mlp.gate_proj.weight"), {c.I, c.N}) && want(lname(l, "mlp.up_proj.weight"), {c.I, c.N}) &&
             want(lname(l, "mlp.down_proj.weight"), {c.N, c.I});
    return ok;
}

void quantize_q8_0(const uint16_t* src, int64_t rows, int64_t cols, uint8_t* out, int threads) {
    const int64_t nb = cols / 32;
    auto work = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t* x = src + r * cols + b * 32;
                uint8_t* o = out + (r * nb + b) * 34;
                float v[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    v[i] = bf16_f32(x[i]);
                    amax = std::max(amax, std::fabs(v[i]));
                }
                const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
                const uint16_t dh = f32_f16(d);
                o[0] = (uint8_t) (dh & 0xff);
                o[1] = (uint8_t) (dh >> 8);
                for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::lround(v[i] * id);
            }
    };
    threads = (int) std::max<int64_t>(1, std::min<int64_t>(threads, rows / 64));
    if (threads <= 1) { work(0, rows); return; }
    std::vector<std::thread> th;
    const int64_t per = (rows + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const int64_t a = t * per, b = std::min(rows, a + per);
        if (a < b) th.emplace_back(work, a, b);
    }
    for (auto& t : th) t.join();
}

void dequantize_q8_0(const uint8_t* blocks, int64_t n, float* out) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint8_t* o = blocks + b * 34;
        const float d = f16_f32((uint16_t) (o[0] | (o[1] << 8)));
        for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) (int8_t) o[2 + i];
    }
}

}  // namespace strata::qwen35::dflash
