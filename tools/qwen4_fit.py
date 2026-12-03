"""tools/qwen4_fit.py - the Qwen4 family on saguaro-qfn: the catalog (tools/qwen4/models.json), what a model's quant
needs and where it runs - for the setup (saguaro.py), the docs' table and tools/qwen4_dayone.py.  No GPU is touched:
the caller passes the cards ({"name", "vram_gb", "arch"}) and the RAM, so it is unit-testable.

The engine is QFN's (the qwen4exp graph).  A MoE model keeps its dense weights and a resident K/V window on the cards
and its experts where they fit - VRAM, then a pinned RAM tier (RAM less RAM_SPARE_GB), then the SSD - as Qwen3.8-
Flash-Next does (tools/qfn_fit.py, whose measured constants this reuses).  A dense model has no experts to stream:
all of its weights must sit in VRAM, split by layers across up to four cards.  Sizes are estimates from the
parameter count and the quant's nominal bits until the quant's file exists (weights_gib then reads its size).

    python tools/qwen4_fit.py --table     the docs' per-hardware table
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import qfn_fit as QF

GIB = 1 << 30
CATALOG = Path(os.path.dirname(os.path.abspath(__file__))) / "qwen4" / "models.json"
KV_BYTES_LAYER = QF.KV_BYTES // 12                    # int8 K/V a token per full-attention (QSA) layer (Flash-Next's)
KV_RESIDENT = QF.KV_RESIDENT
ACTIVATIONS_GIB = QF.ACTIVATIONS_GIB
RESERVE_GIB = QF.RESERVE_GIB
RAM_SPARE_GB = QF.RAM_SPARE_GB
RAM_SYSTEM_GIB = QF.RAM_SYSTEM_GIB
MAX_GROUP = QF.MAX_GROUP
EMBED_B = 248320 * 2048 * 2 / 1e9                     # (Qwen3.5's vocabulary, in and out, at hidden 2048)
# the machines Saguaro is tested on (README's columns) and the ones the briefing names: cards, RAM, backend
HARDWARE = {
    "1x T4": {"cards": [15.0], "ram": 64, "backend": "cuda", "arch": "sm_75"},
    "2x T4": {"cards": [15.0] * 2, "ram": 128, "backend": "cuda", "arch": "sm_75"},
    "4x T4": {"cards": [15.0] * 4, "ram": 251, "backend": "cuda", "arch": "sm_75"},
    "RX 9070 XT": {"cards": [16.0], "ram": 96, "backend": "hip", "arch": "gfx1201"},
    "Tesla P40": {"cards": [24.0], "ram": 32, "backend": "cuda", "arch": "sm_61"},
    "M2 Max 32 GB": {"cards": [24.0], "ram": 32, "backend": "metal", "arch": "apple"},
}
NO_METAL = "no Metal engine for Qwen4 yet (engines/qfn/metal runs Qwen3.8-Flash-Next only)"


def catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def models() -> dict:
    return catalog()["models"]


def model(key: str) -> dict:
    m = models().get(key)
    if m is None:
        raise KeyError(f"no Qwen4 model {key!r} in {CATALOG} (known: {', '.join(models())})")
    return m


def released() -> list:
    """The model keys the setup offers: released with a repo named."""
    return [k for k, m in models().items() if m.get("released") and m.get("repo")]


def quant_type(key: str, quant: str) -> str:
    return model(key)["quants"][quant]["type"]


def file_name(key: str, quant: str) -> str:
    """The quant's GGUF as tools/qwen4_dayone.py writes it: <Name>-<TYPE>.gguf."""
    return f"{model(key)['name']}-{quant_type(key, quant)}.gguf"


def weights_gib(key: str, quant: str, gguf: Path | None = None) -> float:
    """The quant's weights: its file's size when it exists, else parameters x nominal bits."""
    if gguf is not None and Path(gguf).is_file():
        return Path(gguf).stat().st_size / GIB
    m = model(key)
    return m["params_b"] * 1e9 * m["quants"][quant]["bpw"] / 8 / GIB


def dense_fraction(key: str) -> float:
    """The share of a MoE's weights that is not routed experts (attention, embeddings, shared expert, router): the
    active parameters less the routed experts a token uses, over all of them.  1.0 for a dense model."""
    m = model(key)
    if m["kind"] != "moe":
        return 1.0
    g = m.get("geometry") or {}
    ff = g.get("moe_intermediate_size")
    routed = (g["num_hidden_layers"] * g["num_experts_per_tok"] * 3 * g["hidden_size"] * ff / 1e9) if ff else \
        m["active_b"] * 0.4
    dense_b = max(m["active_b"] - routed, EMBED_B)
    return min(1.0, dense_b / m["params_b"])


def kv_layers(key: str) -> int:
    g = model(key).get("geometry") or {}
    return max(1, int(g.get("num_hidden_layers", 48)) // int(g.get("full_attention_interval", 4)))


def kv_gib(key: str, tokens: int) -> float:
    return kv_layers(key) * KV_BYTES_LAYER * tokens / GIB


def runtime(key: str) -> bool:
    """The engine's runtime path (the q36 driver): no pack, one conversation, no drafter, no pictures."""
    return model(key).get("path") == "runtime"


def max_cards(key: str) -> int:
    """A dense model on the runtime driver runs on one GPU (no layer split); the rest split up to MAX_GROUP."""
    return 1 if runtime(key) and model(key)["kind"] != "moe" else MAX_GROUP


def fit(key: str, quant: str, cards: list, ram_gb: float, backend: str = "cuda", ctx: int = 65536,
        gguf: Path | None = None) -> dict:
    """Where `key`'s `quant` runs on these cards (VRAM in GB each, up to MAX_GROUP of them, layers split) and RAM:
    {"runs": bool, "where": "vram" | "ram" | "ssd" | None, "why": one plain line, "weights_gib", "per_card_gib"}.
    "vram": everything on the cards; "ram": the experts that do not fit in a pinned RAM tier; "ssd": some read from
    the SSD as they route (slow); None: it cannot run here (the line says why)."""
    m = model(key)
    w = weights_gib(key, quant, gguf)
    out = {"weights_gib": round(w, 1), "per_card_gib": None}
    if backend == "metal":
        return {**out, "runs": False, "where": None, "why": NO_METAL}
    cards = [float(c) for c in cards][:max_cards(key)]
    if not cards:
        return {**out, "runs": False, "where": None, "why": "no GPU"}
    n = len(cards)
    dense = w * dense_fraction(key)
    kv = kv_gib(key, min(ctx, KV_RESIDENT))
    need = dense / n + kv / n + ACTIVATIONS_GIB + RESERVE_GIB
    out["per_card_gib"] = round(need, 1)
    small = min(cards)
    name = f"{m['name']} {quant_type(key, quant)}"
    if small < need:
        why = (f"{name} needs about {need:.1f} GB on each of {n} card(s) - "
               + ("all of its weights stay in VRAM (a dense model)" if m["kind"] != "moe" else
                  "its dense weights, the resident K/V and the activations") + f"; the smallest has {small:.0f} GB")
        return {**out, "runs": False, "where": None, "why": why}
    if m["kind"] != "moe":
        return {**out, "runs": True, "where": "vram",
                "why": f"{name}: {w:.1f} GB of weights over {n} card(s), about {need:.1f} GB each"}
    experts = w - dense
    room = sum(c - need for c in cards)
    if room >= experts:
        return {**out, "runs": True, "where": "vram", "why": f"{name}: every expert in VRAM ({w:.1f} GB in all)"}
    if ram_gb and ram_gb < dense + RAM_SYSTEM_GIB:
        return {**out, "runs": False, "where": None,
                "why": f"{name} needs at least {dense + RAM_SYSTEM_GIB:.0f} GB of RAM ({ram_gb:.0f} here)"}
    tier = max(0.0, ram_gb - RAM_SPARE_GB)
    if room + tier >= experts:
        return {**out, "runs": True, "where": "ram",
                "why": f"{name}: {room:.0f} GB of experts in VRAM, {experts - room:.0f} GB in a RAM tier"}
    return {**out, "runs": True, "where": "ssd",
            "why": f"{name}: {experts - room - tier:.0f} GB of experts read from the SSD as they route (slow)"}


def layers(key: str) -> int:
    return int((model(key).get("geometry") or {}).get("num_hidden_layers", QF.LAYERS))


def layer_split(key: str, cards: list) -> str | None:
    """The config's "layer_split" (the first layer of each later card) over this model's layers, in proportion to
    each card's VRAM; None for one card."""
    n, total = len(cards), layers(key)
    if n <= 1:
        return None
    vram = [float(g.get("vram_gb") or 0) for g in cards]
    if any(v <= 0 for v in vram):
        vram = [1.0] * n
    out, cum = [], 0.0
    for i, v in enumerate(vram[:-1]):
        cum += v
        b = round(total * cum / sum(vram))
        out.append(min(max(b, (out[-1] if out else 0) + 1), total - (n - 1 - i)))
    return ",".join(str(b) for b in out)


def best_quant(key: str, cards: list, ram_gb: float, backend: str = "cuda") -> str | None:
    """The largest offered quant that runs without the SSD, else the smallest that runs at all, else None."""
    qs = sorted(model(key)["quants"], key=lambda q: model(key)["quants"][q]["bpw"], reverse=True)
    fits = [(q, fit(key, q, cards, ram_gb, backend)) for q in qs]
    good = [q for q, f in fits if f["runs"] and f["where"] != "ssd"]
    if good:
        return good[0]
    runs = [q for q, f in fits if f["runs"]]
    return runs[-1] if runs else None


def table() -> str:
    """The docs' table: each model's default and largest quant on each machine of HARDWARE."""
    mark = {"vram": "VRAM", "ram": "VRAM + RAM", "ssd": "slow (SSD)", None: "-"}
    cols = list(HARDWARE)
    rows = ["| | " + " | ".join(cols) + " |", "| :-- |" + " :-: |" * len(cols)]
    for key, m in models().items():
        for q in m["quants"]:
            cells = []
            for h in cols:
                hw = HARDWARE[h]
                f = fit(key, q, hw["cards"], hw["ram"], hw["backend"])
                cells.append(mark[f["where"]] if f["runs"] else ("no engine" if hw["backend"] == "metal" else "-"))
            rows.append(f"| {m['name']} {m['quants'][q]['type']} (~{weights_gib(key, q):.0f} GB) | "
                        + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    import sys
    if "--table" in sys.argv:
        print(table())
    else:
        for k, m in models().items():
            print(k, m["name"], "released" if k in released() else "not released",
                  {q: round(weights_gib(k, q), 1) for q in m["quants"]})
