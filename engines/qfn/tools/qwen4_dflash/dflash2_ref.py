"""A numpy reference of the DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2; SGLang's DFlash2DraftModel, z-lab's
DFlash2) for Qwen4-35B-A3B, CPU only, fp32.

The target's embedding and head are dequantized from its GGUF (gguf-py of a llama.cpp checkout: LLAMA_GGUF_PY or the
default below).  Context features: per position the input of target layers L + 1 (the mean of the hyper-connection
streams) for L in dflash_config.target_layer_ids, concatenated in that order (llama.cpp's DFlash path, conversion/qwen.py).

  python dflash2_ref.py accept DRAFT_DIR TARGET.gguf TAPS.bin       acceptance per anchor over a tap dump (dump_taps.cpp)
  python dflash2_ref.py case DRAFT_DIR TARGET.gguf TAPS.bin OUT.bin a reference case for the C++ test (q36_dflash_test)
"""
import json
import os
import struct
import sys

import numpy as np

GGUF_PY = os.environ.get("LLAMA_GGUF_PY", "/data/llm/llama.cpp-qwen4/gguf-py")


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = np.frombuffer(f.read(b - a), dtype=np.uint16)
            assert v["dtype"] == "BF16", (k, v["dtype"])
            out[k] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
    return out


def gguf_matrix(paths, name):
    sys.path.insert(0, GGUF_PY)
    import gguf
    from gguf.quants import dequantize
    for p in paths:
        r = gguf.GGUFReader(p)
        for t in r.tensors:
            if t.name == name:
                return np.ascontiguousarray(dequantize(t.data, t.tensor_type).astype(np.float32).reshape(-1, int(t.shape[0])))
    raise KeyError(name)


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class Drafter:
    def __init__(self, draft_dir, embed, head):
        cfg = json.load(open(os.path.join(draft_dir, "config.json")))
        dc = cfg["dflash_config"]
        self.H, self.L = cfg["hidden_size"], cfg["num_hidden_layers"]
        self.NH, self.NKV, self.HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.win = cfg["sliding_window"]
        self.theta = cfg["rope_parameters"]["rope_theta"]
        self.eps = cfg["rms_norm_eps"]
        self.causal = bool(cfg.get("is_causal", dc.get("causal", False)))
        self.gs, self.ks = dc["conv_group_size"], dc["conv_kernel_size"]
        self.mask_id, self.top_k = dc["mask_token_id"], dc["selector_top_k"]
        self.block = dc["block_size"]
        self.taps = dc["target_layer_ids"]
        self.w = load_safetensors(os.path.join(draft_dir, "model.safetensors"))
        self.embed, self.head = embed, head
        self.inv_freq = 1.0 / (self.theta ** (np.arange(0, self.HD, 2, dtype=np.float64) / self.HD))
        self.Kc = self.Vc = None

    def cos_sin(self, pos):
        fr = np.asarray(pos, np.float64)[:, None] * self.inv_freq[None, :]
        e = np.concatenate([fr, fr], -1)
        return np.cos(e).astype(np.float32), np.sin(e).astype(np.float32)

    def set_context(self, feats):
        """feats [n, taps * H]: row j = position j."""
        w = self.w
        h = rms(feats @ w["fc.weight"].T, w["hidden_norm.weight"], self.eps)
        n = h.shape[0]
        cos, sin = self.cos_sin(np.arange(n))
        self.Kc, self.Vc = [], []
        for l in range(self.L):
            p = "layers.%d.self_attn." % l
            k = rms((h @ w[p + "k_proj.weight"].T).reshape(n, self.NKV, self.HD), w[p + "k_norm.weight"], self.eps)
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
            v = (h @ w[p + "v_proj.weight"].T).reshape(n, self.NKV, self.HD)
            self.Kc.append(k.transpose(1, 0, 2))
            self.Vc.append(v.transpose(1, 0, 2))

    def conv(self, x, dyn, base):
        b, H = x.shape
        g = H // self.gs
        xb = x.reshape(b, g, self.gs)
        out = np.zeros_like(xb)
        for o in range(base.shape[0]):
            vals = xb if o == 0 else np.concatenate([np.zeros((o, g, self.gs), np.float32), xb[:-o]], 0)
            out += (base[o].reshape(1, g, self.gs) + dyn[:, o, :, None]) * vals
        return out.reshape(b, H)

    def draft(self, s, anchor, b=None):
        """The block for `anchor` at position s (context: positions < s): the selector's path (b - 1 tokens), the final rows."""
        w = self.w
        b = b or self.block
        NH, NKV, HD, H = self.NH, self.NKV, self.HD, self.H
        g = H // self.gs
        h = self.embed[[anchor] + [self.mask_id] * (b - 1)].astype(np.float32)
        pos = np.arange(s, s + b)
        cos, sin = self.cos_sin(pos)
        lo = max(0, s - self.win + 1)
        kpos = np.concatenate([np.arange(lo, s), pos])
        d = pos[:, None] - kpos[None, :]
        vis = (d < self.win) & ((d >= 0) if self.causal else True)
        for l in range(self.L):
            p = "layers.%d." % l
            r = h
            x = rms(h, w[p + "input_layernorm.weight"], self.eps)
            dyn = (x @ w[p + "attention_conv.kernel_projection.weight"].T).reshape(b, 2, self.ks, g)
            base = w[p + "attention_conv.base_kernel"]
            x = self.conv(x, dyn[:, 0], base[0])
            q = rms((x @ w[p + "self_attn.q_proj.weight"].T).reshape(b, NH, HD), w[p + "self_attn.q_norm.weight"], self.eps)
            k = rms((x @ w[p + "self_attn.k_proj.weight"].T).reshape(b, NKV, HD), w[p + "self_attn.k_norm.weight"], self.eps)
            v = (x @ w[p + "self_attn.v_proj.weight"].T).reshape(b, NKV, HD)
            q = q * cos[:, None] + rotate_half(q) * sin[:, None]
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
            K = np.concatenate([self.Kc[l][:, lo:s], k.transpose(1, 0, 2)], 1)
            V = np.concatenate([self.Vc[l][:, lo:s], v.transpose(1, 0, 2)], 1)
            rep = NH // NKV
            Kx, Vx = np.repeat(K, rep, 0), np.repeat(V, rep, 0)
            sc = np.einsum("bhd,hkd->hbk", q, Kx) / np.sqrt(HD)
            sc = np.where(vis[None], sc, -np.inf)
            sc = sc - sc.max(-1, keepdims=True)
            att = np.exp(sc)
            att /= att.sum(-1, keepdims=True)
            o = np.einsum("hbk,hkd->bhd", att, Vx).reshape(b, NH * HD) @ w[p + "self_attn.o_proj.weight"].T
            o = self.conv(o, dyn[:, 1], base[1])
            h = r + o
            r = h
            x = rms(h, w[p + "post_attention_layernorm.weight"], self.eps)
            dyn = (x @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(b, 2, self.ks, g)
            base = w[p + "mlp_conv.base_kernel"]
            x = self.conv(x, dyn[:, 0], base[0])
            gt = x @ w[p + "mlp.gate_proj.weight"].T
            m = (gt / (1.0 + np.exp(-gt)) * (x @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
            h = r + self.conv(m, dyn[:, 1], base[1])
        fin = rms(h, w["norm.weight"], self.eps)
        out = fin[1:]
        logits = out @ self.head.T
        cand = np.argsort(-logits, axis=-1, kind="stable")[:, : self.top_k]
        unary = np.take_along_axis(logits, cand, -1)
        hp = out @ w["candidate_selector.hidden_projection.weight"].T
        A, B = w["candidate_selector.predecessor_codebook"], w["candidate_selector.successor_codebook"]
        pred, path = anchor, []
        for i in range(b - 1):
            sc = unary[i] + B[cand[i]] @ (A[pred] * hp[i])
            pred = int(cand[i][int(np.argmax(sc))])
            path.append(pred)
        self.last_fin, self.last_cand, self.last_unary = fin, cand, unary
        return path


def read_taps(path):
    with open(path, "rb") as f:
        n, n_prompt, N, nt = struct.unpack("<4i", f.read(16))
        toks = np.frombuffer(f.read(4 * n), np.int32)
        taps = np.frombuffer(f.read(), np.float32).reshape(-1, nt * N)
    return n_prompt, toks, taps


def target(paths):
    cache = os.environ.get("DFLASH_NPY_DIR")   # (embd.npy / head.npy saved from an earlier run: the dequantization takes minutes)
    if cache and os.path.exists(os.path.join(cache, "head.npy")):
        return np.load(os.path.join(cache, "embd.npy"), mmap_mode="r"), np.load(os.path.join(cache, "head.npy"))
    head = gguf_matrix(paths, "output.weight")
    embed = gguf_matrix(paths, "token_embd.weight")
    return embed, head


def main():
    mode, ddir, tgt, taps_path = sys.argv[1:5]
    paths = [tgt] + ([tgt.replace("00001-of", "00002-of")] if "00001-of" in tgt else [])
    n_prompt, toks, taps = read_taps(taps_path)
    embed, head = target(paths)
    D = Drafter(ddir, embed, head)
    if mode == "accept":
        # anchors in the answer: token at s (the greedy pick), context taps of 0 .. s - 1; accepted = drafts equal to the
        # greedy continuation, in order
        D.set_context(taps)
        total, steps, hist = 0, 0, []
        ends = len(taps)   # taps exist for positions 0 .. ends - 1; tokens to ends
        for s in range(n_prompt, ends - 1, int(os.environ.get("STRIDE", "1"))):
            path = D.draft(s, int(toks[s]))
            ref = toks[s + 1 : s + 1 + len(path)]
            a = 0
            while a < len(ref) and path[a] == int(ref[a]):
                a += 1
            total += a + 1
            steps += 1
            hist.append(a)
            if os.environ.get("VERBOSE"):
                print("s=%d a=%d drafts=%s ref=%s" % (s, a, path, ref.tolist()), flush=True)
        print("anchors %d, accepted drafts per step %.2f, tokens per verify step %.2f, histogram %s" % (
            steps, (total - steps) / steps, total / steps, np.bincount(hist, minlength=8).tolist()))
    elif mode == "case":
        out = sys.argv[5]
        s = int(os.environ.get("ANCHOR", str(n_prompt + 8)))
        D.set_context(taps[:s])
        path = D.draft(s, int(toks[s]))
        with open(out, "wb") as f:
            f.write(struct.pack("<4i", s, int(toks[s]), taps.shape[1], D.block))
            f.write(np.ascontiguousarray(taps[:s]).tobytes())
            f.write(np.asarray(path, np.int32).tobytes())
            f.write(np.ascontiguousarray(D.last_fin, np.float32).tobytes())
            f.write(np.ascontiguousarray(embed[[int(toks[s]), D.mask_id]], np.float32).tobytes())
            f.write(np.ascontiguousarray(D.last_cand, np.int32).tobytes())
            f.write(np.ascontiguousarray(D.last_unary, np.float32).tobytes())
        print("case: anchor %d at %d, path %s" % (int(toks[s]), s, path))


if __name__ == "__main__":
    main()
