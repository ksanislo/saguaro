// q36_dflash_load.hpp - the DFlash2 block drafter for Qwen4 (RadixArk/Qwen4-35B-A3B-Dflash2): its config.json and BF16
// model.safetensors read on the host, the matrices quantized to GGUF Q8_0 blocks for the GPU.  No CUDA here (the CPU test
// links it alone); the GPU drafter is q36_dflash.cuh.  The design: DESIGN-qwen4-dflash.md.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::qwen35::dflash {

struct Config {
    int N = 2048, L = 5, NH = 16, NKV = 2, HD = 128, I = 6144;
    int window = 2048, group = 16, ks = 2, rank = 256, topk = 16, block = 8, mask = 248077;
    int64_t vocab = 0;
    float theta = 1e7f, eps = 1e-6f, out_mult = 1.0f;
    bool causal = true;
    std::vector<int> taps;   // the target layers whose outputs (the next layer's input) feed fc, in fc's column order
};

/// The checkpoint: the file's bytes and its tensors (BF16 only, as RadixArk ships it).
struct Checkpoint {
    Config cfg;
    struct T {
        std::vector<int64_t> shape;
        uint64_t off = 0, bytes = 0;   // in `data`
        int64_t rows() const { return shape.empty() ? 0 : shape[0]; }
        int64_t cols() const {
            int64_t c = 1;
            for (size_t i = 1; i < shape.size(); ++i) c *= shape[i];
            return c;
        }
        int64_t count() const { return rows() * cols(); }
    };
    std::map<std::string, T> tensors;
    std::vector<uint8_t> data;
    const uint16_t* bf16(const std::string& name) const;   // null if missing
    const T* find(const std::string& name) const;
};

bool read_config(const std::string& dir, Config& c, std::string& err);
/// config.json + model.safetensors of `dir`; checks every tensor the drafter reads (names, shapes).
bool read_checkpoint(const std::string& dir, Checkpoint& ck, std::string& err);

float bf16_f32(uint16_t h);
/// GGUF Q8_0 blocks (fp16 d, 32 int8) of rows x cols BF16 values (cols a multiple of 32), ggml's rounding; `threads` > 1 splits rows.
void quantize_q8_0(const uint16_t* src, int64_t rows, int64_t cols, uint8_t* out, int threads = 8);
/// The values those blocks hold (the CPU test's weights: what the GPU multiplies by).
void dequantize_q8_0(const uint8_t* blocks, int64_t n, float* out);

/// A layer's tensor name.
inline std::string lname(int l, const char* rest) { return "layers." + std::to_string(l) + "." + rest; }

}  // namespace strata::qwen35::dflash
