#!/usr/bin/env python3
"""tools/qwen4/exact_ref.py - an exact (float64, numpy) teacher-forced forward of a Qwen4 (qwen4exp) GGUF, written from
llama.cpp master's graph (src/models/qwen4exp.cpp): hyper-connection mixers, PLE, GDN, gated attention with the QSA
k-pool selection, MoE + shared expert, the head mixer. Weights are dequantized by gguf-py; activations are never
rounded, so it is the floor both engines are measured against (llama_xcheck.py --exact).

    exact_ref.py --model FIRST_SHARD.gguf --tokens ID,ID,... --rows FIRST --out LOGITS.f32 [--dump DIR]

Writes the logits of positions FIRST .. len(tokens)-1 (float32, vocab each). --dump writes each layer's l_last rows.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, "/data/llm/llama.cpp-qwen4/gguf-py")
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

A = "qwen4exp."


class Model:
    def __init__(self, first: pathlib.Path):
        paths = [first]
        name = first.name
        if "-00001-of-" in name:
            n = int(name.split("-of-")[1].split(".")[0])
            paths = [first.with_name(name.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(1, n + 1)]
        self.t, self.kv = {}, {}
        for p in paths:
            r = GGUFReader(str(p))
            self.t.update({x.name: x for x in r.tensors})
            for k, f in r.fields.items():
                if k.startswith(A) or k.startswith("tokenizer.ggml.eos"):
                    self.kv[k] = f.contents()

    def has(self, n):
        return n in self.t

    def w(self, n, rows=None):
        """[out][in] float64 (rows: a subset of the outer index: token rows, or experts of a 3-D tensor)."""
        t = self.t[n]
        d = t.data if rows is None else t.data[rows]
        return dequantize(np.ascontiguousarray(d), t.tensor_type).astype(np.float64)

    def vec(self, n):
        return self.w(n).reshape(-1)

    def k(self, key, default=None):
        return self.kv.get(A + key, default)


sig = lambda v: 1.0 / (1.0 + np.exp(-v))
silu = lambda v: v * sig(v)


def rms(x, w=None, eps=1e-6):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return y if w is None else y * w


def rope(x, pos, n_rot, base):
    """neox-pairs partial rotary on the first n_rot dims; x [T][heads][D], pos [T] (M-RoPE text: one position)."""
    half = n_rot // 2
    th = base ** (-np.arange(half) * 2.0 / n_rot)
    ang = pos[:, None] * th[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    y = x.copy()
    x1, x2 = x[..., :half], x[..., half:n_rot]
    y[..., :half] = x1 * c - x2 * s
    y[..., half:n_rot] = x1 * s + x2 * c
    return y


def ple_rows(toks, ngram, per_gram, eos, mult, offs, vocab):
    out = np.zeros((len(toks), (ngram - 1) * per_gram), dtype=np.int64)
    for i in range(len(toks)):
        ctx, cut = [int(toks[i])], False
        for k in range(1, ngram):
            j = i - k
            t = int(toks[j]) if (not cut and j >= 0) else -1
            cut = cut or t < 0 or t == eos
            ctx.append(eos if cut else t)
        for n in range(2, ngram + 1):
            mixed = (ctx[0] * mult[0]) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * mult[j]) & 0xFFFFFFFFFFFFFFFF
            for g in range(per_gram):
                h = (n - 2) * per_gram + g
                out[i, h] = mixed % vocab[h] + offs[h]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--tokens", required=True, help="ids, comma separated, or @FILE")
    ap.add_argument("--rows", type=int, required=True, help="first position whose logits are written")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--dump", type=pathlib.Path, default=None)
    a = ap.parse_args()
    spec = pathlib.Path(a.tokens[1:]).read_text() if a.tokens.startswith("@") else a.tokens
    toks = np.array([int(x) for x in spec.replace("\n", ",").split(",") if x.strip()], dtype=np.int64)
    m = Model(a.model)
    t0 = time.time()
    Tn, N = len(toks), int(m.k("embedding_length"))
    hc, lr = int(m.k("hyper_connection.count")), int(m.k("hyper_connection.low_rank"))
    eps = float(m.k("attention.layer_norm_rms_epsilon"))
    nl = int(m.k("block_count")) - int(m.k("nextn_predict_layers", 0))
    recr = m.k("attention.recurrent_layers")
    H, HKV, HD = int(m.k("attention.head_count")), int(m.k("attention.head_count_kv")), int(m.k("attention.key_length"))
    n_rot, base = int(m.k("rope.dimension_count")), float(m.k("rope.freq_base"))
    S, HK, HV = int(m.k("ssm.state_size")), int(m.k("ssm.group_count")), int(m.k("ssm.time_step_rank"))
    ne, ku = int(m.k("expert_count")), int(m.k("expert_used_count"))
    ews = float(m.k("expert_weights_scale", 1.0))
    ihd, ihn, itk = int(m.k("attention.indexer.key_length")), int(m.k("attention.indexer.head_count")), int(m.k("attention.indexer.top_k"))
    ratios = m.k("attention.compress_ratios")
    pos = np.arange(Tn, dtype=np.float64)
    if a.dump:
        a.dump.mkdir(parents=True, exist_ok=True)

    def mix(X, pfx, with_inj=True):
        xn = rms(X.reshape(Tn, hc, N), eps=eps) * m.vec(pfx + "_norm.weight").reshape(hc, N)
        xf = xn.reshape(Tn, hc * N)
        if m.has(pfx + "_down_inject.weight"):
            di = xf @ m.w(pfx + "_down_inject.weight").T / hc
            lo, inj = di[:, :lr], di[:, lr:]
        else:
            lo = xf @ m.w(pfx + "_down.weight").T / hc
            inj = xf @ m.w(pfx + "_inject.weight").T / hc if with_inj and m.has(pfx + "_inject.weight") else None
        g = silu(lo) @ m.w(pfx + "_up.weight").T
        mixed = (xf * sig(g)).reshape(Tn, hc, N).mean(1)
        return mixed, inj

    def combine(X, blk, inj):
        return X + blk[:, None, :] * (2.0 * sig(inj))[:, :, None]

    X = np.repeat(m.w("token_embd.weight", toks)[:, None, :], hc, axis=1)
    ple_layers = list(m.k("ple.layers") or [])
    if ple_layers:
        ng, pg = int(m.k("ple.ngram_size")), int(m.k("ple.heads_per_ngram"))
        rows = ple_rows(toks, ng, pg, int(m.k("ple.eos_token_id")), [int(v) for v in m.k("ple.layer_multipliers")],
                        [int(v) for v in m.k("ple.head_offsets")], [int(v) for v in m.k("ple.head_vocab_sizes")])
        emb = m.w("per_layer_token_embd.weight", rows.reshape(-1)).reshape(Tn, -1)
        kern, dil = int(m.k("ple.conv_kernel")), ng

    for l in range(nl):
        p = f"blk.{l}."
        if l in ple_layers:
            gn = lambda x, w: rms(x.reshape(Tn, hc, N), eps=eps) * m.vec(w).reshape(hc, N)
            key = gn(emb @ m.w(p + "ple_key.weight").T, p + "ple_norm_key.weight")
            qry = gn(X, p + "ple_norm_query.weight")
            s = (key * qry).sum(-1) / np.sqrt(N)
            gate = sig(np.sign(s) * np.sqrt(np.clip(np.abs(s), 1e-6, None)))
            gated = (emb @ m.w(p + "ple_value.weight").T)[:, None, :] * gate[:, :, None]
            nrm = gn(gated, p + "ple_norm_conv.weight").reshape(Tn, hc * N)
            cw = m.w(p + "ple_conv1d.weight").reshape(hc * N, kern)
            conv = np.zeros_like(nrm)
            for kk in range(kern):
                sh = (kern - 1 - kk) * dil
                if sh < Tn:
                    conv[sh:] += nrm[:Tn - sh] * cw[:, kk]
            X = X + gated + silu(conv).reshape(Tn, hc, N)
        h, inj = mix(X, p + "hc_attn")
        if recr[l]:
            C = 2 * HK * S + HV * S
            if m.has(p + "attn_qkv_gate.weight"):
                qkvz = h @ m.w(p + "attn_qkv_gate.weight").T
                qkv, z = qkvz[:, :C], qkvz[:, C:]
            else:
                qkv, z = h @ m.w(p + "attn_qkv.weight").T, h @ m.w(p + "attn_gate.weight").T
            if m.has(p + "ssm_beta_alpha.weight"):
                ba = h @ m.w(p + "ssm_beta_alpha.weight").T
                beta, alpha = sig(ba[:, :HV]), ba[:, HV:]
            else:
                beta, alpha = sig(h @ m.w(p + "ssm_beta.weight").T), h @ m.w(p + "ssm_alpha.weight").T
            g = np.logaddexp(0.0, alpha + m.vec(p + "ssm_dt.bias")) * m.vec(p + "ssm_a")
            ck = int(m.k("ssm.conv_kernel"))
            cw = m.w(p + "ssm_conv1d.weight").reshape(C, ck)
            xp = np.vstack([np.zeros((ck - 1, C)), qkv])
            co = sum(xp[kk:kk + Tn] * cw[:, kk] for kk in range(ck))
            co = silu(co)
            q = co[:, :HK * S].reshape(Tn, HK, S)
            k = co[:, HK * S:2 * HK * S].reshape(Tn, HK, S)
            v = co[:, 2 * HK * S:].reshape(Tn, HV, S)
            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + eps)
            k = k / np.sqrt((k * k).sum(-1, keepdims=True) + eps)
            hm = np.arange(HV) % HK
            St = np.zeros((HV, S, S))
            o = np.zeros((Tn, HV, S))
            for t in range(Tn):
                kk_, qq = k[t, hm], q[t, hm]
                St *= np.exp(g[t])[:, None, None]
                d = (v[t] - np.einsum("hi,hij->hj", kk_, St)) * beta[t][:, None]
                St += kk_[:, :, None] * d[:, None, :]
                o[t] = np.einsum("hi,hij->hj", qq, St) / np.sqrt(S)
            on = rms(o, m.vec(p + "ssm_norm.weight"), eps) * sig(z.reshape(Tn, HV, S))
            blk = on.reshape(Tn, -1) @ m.w(p + "ssm_out.weight").T
        else:
            qg = (h @ m.w(p + "attn_q.weight").T).reshape(Tn, H, 2 * HD)
            q, gate = qg[..., :HD], qg[..., HD:].reshape(Tn, -1)
            k = (h @ m.w(p + "attn_k.weight").T).reshape(Tn, HKV, HD)
            v = (h @ m.w(p + "attn_v.weight").T).reshape(Tn, HKV, HD)
            q = rope(rms(q, m.vec(p + "attn_q_norm.weight"), eps), pos, n_rot, base)
            k = rope(rms(k, m.vec(p + "attn_k_norm.weight"), eps), pos, n_rot, base)
            vis = np.tril(np.ones((Tn, Tn), dtype=bool))
            R = int(ratios[l]) if ratios else 0
            if R > 0 and (Tn // R) > itk // R:   # the k-pool selection: rows that see more pools than the budget
                kr = h @ m.w(p + "indexer.k_proj.weight").T
                nb = Tn // R
                kp = rms(kr[:nb * R].reshape(nb, R, ihd).mean(1), m.vec(p + "indexer.k_norm.weight"), eps)
                kp = rope(kp[:, None, :], np.arange(nb, dtype=np.float64) * R, n_rot, base)[:, 0]
                qi = (h @ m.w(p + "indexer.q_proj.weight").T).reshape(Tn, ihn, ihd)
                qi = rope(rms(qi, m.vec(p + "indexer.q_norm.weight"), eps), pos, n_rot, base)
                take = itk // R
                for t in range(Tn):
                    nv = (t + 1) // R   # pools that end at or before t
                    if nv <= take:
                        continue
                    sc = (np.maximum(qi[t] @ kp[:nv].T, 0.0)).sum(0) / np.sqrt(ihd)
                    best = np.argsort(-sc, kind="stable")[:take]
                    row = np.zeros(Tn, dtype=bool)
                    for b in best:
                        row[b * R:(b + 1) * R] = True
                    row[nv * R:t + 1] = True
                    vis[t] = row
            o = np.zeros((Tn, H, HD))
            for hh in range(H):
                kv = hh // (H // HKV)
                s = q[:, hh] @ k[:, kv].T / np.sqrt(HD)
                s = np.where(vis, s, -np.inf)
                pr = np.exp(s - s.max(1, keepdims=True))
                pr /= pr.sum(1, keepdims=True)
                o[:, hh] = pr @ v[:, kv]
            blk = (o.reshape(Tn, -1) * sig(gate)) @ m.w(p + "attn_output.weight").T
        X = combine(X, blk, inj)
        h, inj = mix(X, p + "hc_ffn")
        lg = h @ m.w(p + "ffn_gate_inp.weight").T
        pr = np.exp(lg - lg.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        ids = np.argsort(-pr, axis=1, kind="stable")[:, :ku]
        wts = np.take_along_axis(pr, ids, 1)
        wts = wts / wts.sum(1, keepdims=True) * ews
        out = np.zeros((Tn, N))
        for e in np.unique(ids):
            rows_e, slot = np.nonzero(ids == e)
            he = h[rows_e]
            if m.has(p + "ffn_gate_up_exps.weight"):
                gu = he @ m.w(p + "ffn_gate_up_exps.weight", int(e)).T
                ff = gu.shape[1] // 2
                act = silu(gu[:, :ff]) * gu[:, ff:]
            else:
                act = silu(he @ m.w(p + "ffn_gate_exps.weight", int(e)).T) * (he @ m.w(p + "ffn_up_exps.weight", int(e)).T)
            out[rows_e] += (act @ m.w(p + "ffn_down_exps.weight", int(e)).T) * wts[rows_e, slot][:, None]
        if m.has(p + "ffn_up_shexp.weight"):
            sh = (silu(h @ m.w(p + "ffn_gate_shexp.weight").T) * (h @ m.w(p + "ffn_up_shexp.weight").T)) @ m.w(p + "ffn_down_shexp.weight").T
            out += sh * sig(h @ m.vec(p + "ffn_gate_inp_shexp.weight"))[:, None]
        X = combine(X, out, inj)
        if a.dump:
            X.astype("<f4").tofile(a.dump / f"l_last-{l}.f32")
        print(f"exact_ref: layer {l} done ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)

    hfin = X[a.rows:]
    xn = rms(hfin, eps=eps) * m.vec("output_hc_norm.weight").reshape(hc, N)
    xf = xn.reshape(len(hfin), hc * N)
    g = silu(xf @ m.w("output_hc_down.weight").T / hc) @ m.w("output_hc_up.weight").T
    res = (xf * sig(g)).reshape(len(hfin), hc, N).mean(1)
    V = int(m.t["output.weight"].data.shape[0])
    logits = np.zeros((len(hfin), V))
    for r0 in range(0, V, 16384):
        logits[:, r0:r0 + 16384] = res @ m.w("output.weight", np.arange(r0, min(V, r0 + 16384))).T
    logits.astype("<f4").tofile(a.out)
    print(f"exact_ref: {len(hfin)} rows x {V} to {a.out} ({time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
