// include/saguaro/kernels/router_sigmoid.hpp - the glm5-next MoE router (sigmoid + selection bias).
//
// Phase 2 of docs/GLM5-FLASH.md.  The qwen4exp router (`router_top10.hpp`) is softmax over all
// experts with renormalised weights; glm5-next is DeepSeek noaux_tc, whose semantics
// (`ref/glm.py::moe_ffn`, transcribed from llama-graph.cpp's build_moe_ffn) are easy to blur in
// exactly one place, and the parity harness exists because of it:
//
//     p        = sigmoid(logits)              UNBIASED - this is what the weights are made of
//     sel      = p + bias                     the bias enters the SELECTION ONLY (ffn_exp_probs_b)
//     ids      = stable argsort(-sel)[:k]     ties break toward the LOWER index
//     w        = gather(p, ids)
//     w       /= max(sum(w), 6.103515625e-5)  the 2**-14 clamp, on the renormalisation
//     w       *= w_scale                      routed_scaling_factor (2.5 on the real model)
//
// THE TRAP: applying the bias to the weights too.  DeepSeek's own reference adds the bias for the
// top-k and then uses the UNBIASED sigmoid values as weights; llama.cpp keeps them separate
// ("leave probs unbiased as it's later used to get expert weights"), and so does the oracle.
#pragma once

#include <cstdint>

namespace maya::kernels {

/// logits (n_tokens, n_expert) f32; `bias` may be null (then sel == p); `norm_w` is the config's
/// norm_topk_prob.  ids (n_tokens, k) and weights (n_tokens, k) are device buffers, the same
/// contract the doorbell and the expert pool already consume from router_top10.
void router_sigmoid(const float* logits, const float* bias, int n_tokens, int n_expert, int k,
                    float w_scale, bool norm_w, int* ids, float* weights, void* stream);

/// Grouped sigmoid MoE router (Ling-3.2-air / bailingmoe3), the grouped form of the router above:
/// p = sigmoid(logits), sel = p + bias, the top-2 sum per group, the top n_group_used groups kept, the
/// top n_used experts by sel, weights = p renormalised by max(sum(p), 2**-14) * w_scale.  Deterministic
/// lower-index tie-breaking matching ref/ling.py.  T tokens, n_exp <= 512, n_group <= 16, n_used <= 16.
/// err_flag (optional): a device int the kernel sets to 1 when any logit is non-finite (that row then
/// falls back to all-zero ids/weights).  Moved here from src/ling/ling_kernels.cu (ling-kernels-145
/// step 1): the same launches, the same bits; the engine and the model host call it from here.
void router_grouped(const float* logits, const float* bias, int T, int n_exp, int n_used, int n_group,
                    int n_group_used, bool w_norm, float w_scale, int* ids_out, float* w_out, void* stream,
                    int* err_flag = nullptr);

}  // namespace maya::kernels
