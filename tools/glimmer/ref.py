"""Muse Glimmer forward pass in numpy: our transcription of llama.cpp 3cf03257's graph (src/models/muse-glimmer.cpp,
llama-graph.cpp build_norm / build_qkv / build_attn_mha / build_ffn, ggml-cpu rms_norm / rope / soft_max), kept to
the same numerics: every weight is F32 so no activation rounding happens; matmuls, softmax and the head accumulate
in float64 and round to f32; rms_norm follows ggml-cpu's op order; RoPE replicates ggml_rope_cache_init's
incremental f32 theta (theta starts at the position, multiplied by powf(freq_base, -2/n_rot) each pair) and
rotate_pairs' consecutive-pair rotation for GGML_ROPE_TYPE_NORMAL.

Every seam llama.cpp's graph names is returned by the same name (see goldens.PAIRS), plus "logits" = the
softcapped output. The attention mask is causal for all layers and, on the local (is_swa) layers, also the
sliding window (llama_hparams::is_masked_swa: masked when p1 - p0 >= n_swa); the global layer runs NoPE.
"""
from __future__ import annotations

import numpy as np

from . import gguf

F32 = np.float32


def rms_norm(x, w, eps):
    """ggml_rms_norm (+ ggml_mul) in ggml-cpu's order: double sum of f32 squares, f32 mean and scale,
    f32 (x * scale) * w."""
    x = np.asarray(x, dtype=F32)
    mean = ((x * x).astype(np.float64).sum(-1, keepdims=True) / x.shape[-1]).astype(F32)
    y = x * (F32(1.0) / np.sqrt(mean + F32(eps)))
    return y * np.asarray(w, dtype=F32) if w is not None else y


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))).astype(np.float32)


def silu(x):
    x = np.asarray(x, dtype=np.float64)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


class Model:
    def __init__(self, path):
        self.r = gguf.Reader(path)
        r = self.r
        a = "muse-glimmer"
        self.p = {
            "dim": r.value(f"{a}.embedding_length"),
            "vocab": r.value(f"{a}.vocab_size", len(r.value("tokenizer.ggml.tokens", []))),
            "n_layer": r.value(f"{a}.block_count"),
            "heads": r.value(f"{a}.attention.head_count"),
            "kv_heads": r.value(f"{a}.attention.head_count_kv", r.value(f"{a}.attention.head_count")),
            "head_dim": r.value(f"{a}.attention.key_length"),
            "eps": r.value(f"{a}.attention.layer_norm_rms_epsilon"),
            "post_eps": 1e-8,                      # muse-glimmer.cpp's fixed post_norm_eps
            "freq_base": r.value(f"{a}.rope.freq_base"),
            "freq_base_swa": r.value(f"{a}.rope.freq_base_swa", r.value(f"{a}.rope.freq_base")),
            "rope_dim": r.value(f"{a}.rope.dimension_count", r.value(f"{a}.attention.key_length")),
            "window": r.value(f"{a}.attention.sliding_window"),
            "pattern": r.value(f"{a}.attention.sliding_window_pattern"),
            "softcap": r.value(f"{a}.final_logit_softcapping", 0.0),
            "logit_scale": r.value(f"{a}.logit_scale", 1.0),
        }
        assert self.p["rope_dim"] == self.p["head_dim"], "ref.py rotates the full head dim"
        self.W = {n: gguf.decode(t.type_name, r.raw(n), t.shape) for n, t in r.tensors.items()}

    def mm(self, name, x):
        """ggml_mul_mat(W, x) for x (..., in) -> (..., out), float64 accumulation rounded to f32."""
        W = self.W[name]
        return (np.asarray(x, np.float64) @ W.astype(np.float64).T).astype(np.float32)

    def rope(self, x, pos, base):
        """ggml_rope_ext, GGML_ROPE_TYPE_NORMAL: per position the cache walks theta = pos, theta *= theta_scale
        (f32), cos/sin of each; consecutive pairs (2i, 2i+1) rotate by (cos, sin). x (..., head_dim)."""
        n = self.p["rope_dim"]
        ts = F32(np.float32(base) ** np.float32(-2.0 / n))                 # powf(freq_base, -2/n_dims)
        out = np.array(x, dtype=F32, copy=True)
        for t, ppos in enumerate(pos):
            theta = F32(ppos)
            cos = np.empty(n // 2, F32)
            sin = np.empty(n // 2, F32)
            for i in range(n // 2):
                cos[i] = F32(np.cos(np.float64(theta)))
                sin[i] = F32(np.sin(np.float64(theta)))
                theta = F32(theta * ts)
            v0, v1 = out[t, ..., 0::2].copy(), out[t, ..., 1::2].copy()
            out[t, ..., 0::2] = v0 * cos - v1 * sin
            out[t, ..., 1::2] = v0 * sin + v1 * cos
        return out

    def attn(self, il, x, out):
        """muse-glimmer.cpp's attention block: QKV, gate from the pre-norm input, QK-norm, RoPE on the local
        layers, GQA causal attention (kq_scale = 1/sqrt(head_dim)), sigmoid gate between attn_out and o_proj."""
        p = self.p
        pre = f"blk.{il}."
        nh, nkv, hd = p["heads"], p["kv_heads"], p["head_dim"]
        T = x.shape[0]
        q = self.mm(pre + "attn_q.weight", x).reshape(T, nh, hd)
        k = self.mm(pre + "attn_k.weight", x).reshape(T, nkv, hd)
        v = self.mm(pre + "attn_v.weight", x).reshape(T, nkv, hd)
        gate = self.mm(pre + "attn_gate.weight", x)
        out[f"attn_gate_proj-{il}"] = gate
        q = rms_norm(q, self.W[pre + "attn_q_norm.weight"], p["eps"])
        k = rms_norm(k, self.W[pre + "attn_k_norm.weight"], p["eps"])
        out[f"Qcur_normed-{il}"] = q
        out[f"Kcur_normed-{il}"] = k
        local = bool(p["pattern"][il])
        if local:
            q = self.rope(q, np.arange(T), p["freq_base_swa"])   # get_rope_freq_base: is_swa -> freq_base_swa
            k = self.rope(k, np.arange(T), p["freq_base_swa"])
            out[f"Qcur_rope-{il}"] = q
            out[f"Kcur_rope-{il}"] = k
        g = nh // nkv
        kg, vg = k[:, np.arange(nh) // g], v[:, np.arange(nh) // g]
        att = np.einsum("thd,shd->ths", q.astype(np.float64), kg.astype(np.float64)) * F32(1.0 / np.sqrt(hd))
        idx = np.arange(T)
        ok = idx[None, :] <= idx[:, None]
        if local:
            ok &= (idx[:, None] - idx[None, :]) < p["window"]              # is_masked_swa: p1 - p0 >= n_swa
        att = np.where(ok[:, None, :], att, -np.inf)
        att = att - att.max(-1, keepdims=True)
        att = np.exp(att)
        att = att / att.sum(-1, keepdims=True)
        o = np.einsum("ths,shd->thd", att, vg.astype(np.float64)).astype(np.float32).reshape(T, nh * hd)
        out[f"attn_out-{il}"] = o
        gs = sigmoid(gate)
        out[f"attn_gate_sig-{il}"] = gs
        gated = (o * gs).astype(F32)
        out[f"attn_gated-{il}"] = gated
        y = self.mm(pre + "attn_output.weight", gated)
        out[f"attn_o_proj-{il}"] = y
        return y

    def forward(self, tokens) -> dict:
        p, out = self.p, {}
        eps = p["eps"]
        x = self.W["token_embd.weight"][np.asarray(tokens, dtype=np.int64)]
        out["embd"] = x
        x = rms_norm(x, None, eps)
        out["embd_norm"] = x
        for il in range(p["n_layer"]):
            pre = f"blk.{il}."
            xin = x
            cur = rms_norm(xin, self.W[pre + "attn_norm.weight"], eps)
            out[f"attn_norm-{il}"] = cur
            y = self.attn(il, cur, out)
            pa = rms_norm(y, None, p["post_eps"]) * self.W[pre + "post_attention_norm.weight"]
            out[f"attn_post_norm-{il}"] = pa
            ffn_inp = (pa + xin).astype(F32)
            out[f"ffn_inp-{il}"] = ffn_inp
            cur = rms_norm(ffn_inp, self.W[pre + "ffn_norm.weight"], eps)
            out[f"ffn_norm-{il}"] = cur
            up = self.mm(pre + "ffn_up.weight", cur)
            gt = self.mm(pre + "ffn_gate.weight", cur)
            act = (silu(gt) * up).astype(F32)
            y = self.mm(pre + "ffn_down.weight", act)
            out[f"ffn_out-{il}"] = y
            pf = rms_norm(y, None, p["post_eps"]) * self.W[pre + "post_ffw_norm.weight"]
            out[f"ffn_post_norm-{il}"] = pf
            x = (pf + ffn_inp).astype(F32)                                 # l_out = ffn_inp + post_ffn
            out[f"l_out-{il}"] = x
        h = rms_norm(x, self.W["output_norm.weight"], eps)
        out["result_norm"] = h
        lh = self.mm("output.weight", h)
        out["logits_head"] = lh
        ls = (lh * F32(p["logit_scale"])).astype(F32)
        out["logits_scaled"] = ls
        if p["softcap"] > 0:
            cap = F32(p["softcap"])
            t = np.tanh((ls * (F32(1.0) / cap)).astype(np.float64)).astype(F32)
            out["logits"] = (t * cap).astype(F32)
            out["result_output"] = out["logits"]
        else:
            out["logits"] = out["result_output"] = ls
        return out