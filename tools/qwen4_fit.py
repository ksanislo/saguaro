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
    "4x T4": {"cards": [15.0] * 4, "ram": 251, "backend": "cuda", "arch": "sm_75", "peer": 2},   # (2+2 sockets)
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


def published(key: str) -> bool:
    """The model's GGUFs are on Hugging Face (its catalog "gguf": the setup downloads them, nothing is converted)."""
    return bool(model(key).get("gguf"))


def files(key: str, quant: str) -> list:
    """A published quant's files [(name, size, sha256)] in order: the model, then its n-gram (engram) table."""
    return [(n, v[0], v[1]) for n, v in (model(key)["quants"][quant].get("files") or {}).items()]


def offered(key: str) -> list:
    """The quants the setup's question lists: the model's "ladder" (one per card size), else every quant; the rest
    are taken by their id."""
    lad = model(key).get("ladder")
    return [r["quant"] for r in lad] if lad else list(model(key)["quants"])


def ladder_card(key: str, quant: str):
    """The card size (GB) a ladder row is picked for, None for one picked for quality (Q8_0)."""
    return next((r["card_gb"] for r in model(key).get("ladder") or [] if r["quant"] == quant), None)


def resolve_quant(key: str, name: str) -> str | None:
    """A quant by its key, its type ("UD-Q4_K_XL", "Q8_0") or an alias ("q4", "q8"), any case; None if unknown."""
    m, low = model(key), str(name or "").strip().lower()
    if low in m["quants"]:
        return low
    if low in (m.get("aliases") or {}):
        return m["aliases"][low]
    return next((q for q, e in m["quants"].items() if e["type"].lower() == low), None)


def file_name(key: str, quant: str) -> str:
    """The quant's model GGUF: a published one's first shard, else <Name>-<TYPE>.gguf (tools/qwen4_dayone.py's)."""
    fs = files(key, quant)
    return fs[0][0] if fs else f"{model(key)['name']}-{quant_type(key, quant)}.gguf"


def engram_gib(key: str, quant: str) -> float:
    """The quant's n-gram (engram) table: its shard 2 (or "engram_bytes" of a one-file quant), read on demand from
    RAM / the page cache, never VRAM."""
    inside = model(key)["quants"][quant].get("engram_bytes")
    return (inside if inside else sum(f[1] for f in files(key, quant)[1:])) / GIB


def quant_bytes(key: str, quant: str) -> float:
    """What a quant is ordered by: its model file's size, else its nominal bits."""
    fs = files(key, quant)
    return fs[0][1] - (model(key)["quants"][quant].get("engram_bytes") or 0) if fs else \
        model(key)["quants"][quant]["bpw"] * 1e9


def weights_gib(key: str, quant: str, gguf: Path | None = None) -> float:
    """The quant's weights: its file's size when it exists, else parameters x nominal bits."""
    if gguf is not None and Path(gguf).is_file():
        return Path(gguf).stat().st_size / GIB
    if files(key, quant):
        return quant_bytes(key, quant) / GIB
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


def kv_set_aside_gib(ctx: int) -> float:
    """The K/V the runtime path sets aside on the card for a --max-context of ctx (the catalog's kv_bytes_position)."""
    return catalog()["kv_bytes_position"] * ctx / GIB


def resident_gib(key: str, quant: str, gguf: Path | None = None) -> float:
    """What the card holds beside the K/V and the experts: the dense part, the activations and the reserve."""
    return weights_gib(key, quant, gguf) * dense_fraction(key) + ACTIVATIONS_GIB + RESERVE_GIB


def default_context(key: str, quant: str, cards: list) -> int:
    """The largest of the context menu up to "context_aim" (256K) whose K/V fits the best card beside the model's
    resident part; the menu's smallest where none does."""
    cat = catalog()
    vram = max([float(c) for c in cards] or [0.0])
    room = vram - resident_gib(key, quant)
    fits = [c for c in cat["contexts"] if c <= cat["context_aim"] and kv_set_aside_gib(c) <= room]
    return max(fits) if fits else min(cat["contexts"])


def kv_gib(key: str, tokens: int) -> float:
    return kv_layers(key) * KV_BYTES_LAYER * tokens / GIB


def path_of(key: str, path: str | None = None) -> str:
    """The engine path: `path` (what saguaro-qfn --print-path said of the file), else the catalog's; its "auto"
    (decided by the file) counts as runtime until the file is there - the more limited of the two."""
    p = path or model(key).get("path") or "auto"
    return "runtime" if p == "auto" else p


def runtime(key: str, path: str | None = None) -> bool:
    """The engine's runtime path (the q36 driver): no pack, no drafter, no pictures."""
    return path_of(key, path) == "runtime"


def max_cards(key: str, path: str | None = None) -> int:
    """Every path splits its layers across up to MAX_GROUP cards: the runtime driver with --split-gpus (a dense model
    over a peer group; a MoE over the cards moe_cards picks, each card's hottest experts in its VRAM, the rest computed
    on the CPU), the compiled path with its layer split."""
    return MAX_GROUP


def print_path(exe, gguf) -> dict:
    """saguaro-qfn --print-path <gguf>: {"path": compiled|runtime|refused, "row", "reason", "dims"}; a file it
    refuses (exit 1) says so in "path" - and an engine without the flag reads {"path": None, "reason": ...}."""
    import subprocess
    try:
        r = subprocess.run([str(exe), "--print-path", str(gguf)], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"path": None, "reason": f"{exe} --print-path did not run: {e}"}
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.strip().startswith("{")), "")
    try:
        got = json.loads(line)
    except ValueError:
        return {"path": None, "reason": f"{exe} --print-path printed no JSON line (exit {r.returncode})"}
    if r.returncode != 0:
        got["path"] = "refused"
    return got


def has_ple(info: dict) -> bool:
    """Whether --print-path's dims name an n-gram (PLE) table: a dense file with one is refused under --split-gpus."""
    dims = (info or {}).get("dims") or {}
    return any("ple" in str(k).lower() and v not in (None, 0, False, [], "") for k, v in dims.items())


def card_rank(g: dict) -> tuple:
    """How good a card is for one-GPU work: more VRAM, then the higher compute capability, then more memory bandwidth
    ("bandwidth_gbs" where the PC check read it)."""
    cc = str(g.get("arch") or "")
    return (float(g.get("vram_gb") or 0), int(cc) if cc.isdigit() else 0, float(g.get("bandwidth_gbs") or 0))


def best_cards(cards: list, n: int = 1) -> list:
    """The n best cards by card_rank (a tie keeps the PC's order)."""
    return sorted(cards, key=card_rank, reverse=True)[:n]


def peer_group(cards: list, numa_of) -> list:
    """The cards a dense split takes: the largest group on one NUMA node (one socket pair: peer copies work there),
    of equal groups the one whose best card ranks highest, its cards best first; every card when no node is known."""
    groups: dict = {}
    for g in cards:
        groups.setdefault(numa_of(g), []).append(g)
    if None in groups and len(groups) == 1:
        return best_cards(cards, len(cards))
    best = max((v for k, v in groups.items() if k is not None),
               key=lambda v: (len(v), card_rank(best_cards(v)[0])))
    return best_cards(best, len(best))


def moe_cards(key: str, quant: str, cards: list, numa_of=None, ctx: int = 65536, gguf: Path | None = None,
              path: str | None = None) -> list:
    """The cards a runtime MoE runs on: the fewest that hold every expert in VRAM - the best card alone, then one
    socket pair (peer_group), then all of them - else the set with the most VRAM (fewer cards on a tie): what VRAM
    does not hold is computed on the CPU, slower than a layer handed to another card.  Best card first."""
    cands = [best_cards(cards, 1)]
    if numa_of is not None:
        cands.append(peer_group(cards, numa_of))
    cands.append(best_cards(cards, len(cards)))
    seen, uniq = set(), []
    for c in cands:
        k = tuple(id(g) for g in c)
        if c and k not in seen:
            seen.add(k)
            uniq.append(c[:MAX_GROUP])
    uniq.sort(key=len)
    for c in uniq:
        f = fit(key, quant, [g.get("vram_gb") or 0 for g in c], 0, ctx=ctx, gguf=gguf, path=path)
        if f["runs"] and f["where"] == "vram":
            return c
    return max(uniq, key=lambda c: (sum(float(g.get("vram_gb") or 0) for g in c), -len(c)))


def split_line(key: str, quant: str, cards: list, ctx: int = 65536, gguf: Path | None = None,
               path: str | None = None) -> str:
    """What the setup says of a MoE split: "Qwen4-35B-A3B on 2 GPUs: every expert in VRAM" or "... 24 of 36 GB of
    experts in VRAM, the rest computed on the CPU"."""
    f = fit(key, quant, [g.get("vram_gb") or 0 for g in cards], 0, ctx=ctx, gguf=gguf, path=path)
    w = f["weights_gib"]
    experts = w * (1 - dense_fraction(key))
    head = f"{model(key)['name']} on {len(cards)} GPUs (layers split, each card its layers' hottest experts)"
    if f.get("where") == "vram":
        return f"{head}: every expert in VRAM"
    held = max(0.0, experts - f.get("spill_gib", experts))
    return f"{head}: about {held:.0f} of {experts:.0f} GB of experts in VRAM, the rest computed on the CPU"


def fit(key: str, quant: str, cards: list, ram_gb: float, backend: str = "cuda", ctx: int | None = None,
        gguf: Path | None = None, path: str | None = None) -> dict:
    """Where `key`'s `quant` runs on these cards (VRAM in GB each, up to MAX_GROUP of them, layers split) and RAM:
    {"runs": bool, "where": "vram" | "ram" | "ssd" | None, "why": one plain line, "weights_gib", "per_card_gib"}.
    "vram": everything on the cards; "ram": the experts that do not fit in a pinned RAM tier; "ssd": some read from
    the SSD as they route (slow); None: it cannot run here (the line says why)."""
    m = model(key)
    w = weights_gib(key, quant, gguf)
    out = {"weights_gib": round(w, 1), "per_card_gib": None}
    if backend == "metal":
        return {**out, "runs": False, "where": None, "why": NO_METAL}
    cards = [float(c) for c in cards][:max_cards(key, path)]
    if not cards:
        return {**out, "runs": False, "where": None, "why": "no GPU"}
    n = len(cards)
    dense = w * dense_fraction(key)
    ctx = ctx or 65536                                 # (the cards' quant rows are judged at 64K)
    if runtime(key, path) and m.get("kv_set_aside"):   # (the runtime path: all of ctx's K/V on the card)
        kv = kv_set_aside_gib(ctx)
    else:
        kv = kv_gib(key, min(ctx, KV_RESIDENT))
    out["ctx"] = ctx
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
    eg = engram_gib(key, quant)
    tier = max(0.0, ram_gb - RAM_SPARE_GB)
    if ram_gb and ram_gb < dense + RAM_SYSTEM_GIB:
        return {**out, "runs": False, "where": None,
                "why": f"{name} needs at least {dense + RAM_SYSTEM_GIB:.0f} GB of RAM ({ram_gb:.0f} here)"}
    out["spill_gib"] = round(max(0.0, experts - room), 2)   # (experts computed on the CPU from RAM)
    left = tier - max(0.0, experts - room)             # (RAM left for the n-gram table after the experts)
    table = "" if not eg else (f"; its {eg:.0f} GB n-gram table in RAM" if left >= eg else
                               f"; its {eg:.0f} GB n-gram table read from the SSD on demand")
    out["engram_gib"] = round(eg, 1)
    if room >= experts:
        return {**out, "runs": True, "where": "vram",
                "why": f"{name}: every expert in VRAM ({w:.1f} GB in all){table}"}
    if room + tier >= experts:
        return {**out, "runs": True, "where": "ram",
                "why": f"{name}: {room:.0f} GB of experts in VRAM, {experts - room:.0f} GB "
                       + ("computed on the CPU from RAM" if runtime(key, path) else "in a RAM tier") + table}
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


RAM_HEADROOM_GIB = 8.0                                # (RAM left beside the CPU-side experts and the n-gram table)


def ram_holds(key: str, quant: str, cards: list, ram_gb: float, backend: str = "cuda") -> bool:
    """The quant runs here with its CPU-side experts and its n-gram table in RAM and RAM_HEADROOM_GIB to spare - at the
    context it would default to (its K/V takes card room the experts then leave to RAM)."""
    f = fit(key, quant, cards, ram_gb, backend,
            ctx=default_context(key, quant, cards) if model(key).get("kv_set_aside") else None)
    return f["runs"] and ram_gb >= f.get("spill_gib", 0.0) + engram_gib(key, quant) + RAM_HEADROOM_GIB


def ladder_default(key: str, cards: list, ram_gb: float, backend: str = "cuda") -> str:
    """The default of a model with a quant ladder: its default (UD-Q4_K_XL) wherever RAM holds what the card does not
    - one T4 with 70 % of the experts in pinned RAM writes 43.6 tok/s, the CPU pool keeps this 3B-active MoE fast -
    else the largest row RAM + VRAM hold, else the largest whole on the card, else the smallest that runs at all."""
    d = model(key)["default_quant"]
    if ram_holds(key, d, cards, ram_gb, backend):
        return d
    rows = sorted(offered(key), key=lambda q: quant_bytes(key, q), reverse=True)
    for q in rows:
        if ram_holds(key, q, cards, ram_gb, backend):
            return q
    whole = [q for q in rows if fit(key, q, cards, ram_gb, backend)["where"] == "vram"]   # (all of it on the card)
    if whole:
        return whole[0]
    runs = [q for q in rows if fit(key, q, cards, ram_gb, backend)["runs"]]
    return runs[-1] if runs else d


def best_quant(key: str, cards: list, ram_gb: float, backend: str = "cuda") -> str | None:
    """The quant the setup recommends: the largest offered one up to the model's default that runs without the
    SSD (the default itself where it does - a larger one only by choice), else the smallest that runs, else None.
    A model with a quant ladder: ladder_default."""
    if model(key).get("ladder"):
        return ladder_default(key, cards, ram_gb, backend) if fit(key, model(key)["default_quant"], cards, ram_gb,
                                                                  backend)["why"] != NO_METAL else None
    top = quant_bytes(key, model(key)["default_quant"])
    qs = sorted((q for q in offered(key) if quant_bytes(key, q) <= top), key=lambda q: quant_bytes(key, q),
                reverse=True)
    fits = [(q, fit(key, q, cards, ram_gb, backend)) for q in qs]
    good = [q for q, f in fits if f["runs"] and f["where"] != "ssd"]
    if good:
        return good[0]
    runs = [q for q, f in fits if f["runs"]]
    return runs[-1] if runs else None


def table() -> str:
    """The docs' table: each model's offered quants on each machine of HARDWARE (a published quant's size: its
    model file + its n-gram table, GB)."""
    mark = {"vram": "VRAM", "ram": "VRAM + RAM", "ssd": "slow (SSD)", None: "-"}
    cols = list(HARDWARE)
    rows = ["| | " + " | ".join(cols) + " |", "| :-- |" + " :-: |" * len(cols)]
    for key, m in models().items():
        for q in offered(key):
            cells = []
            for h in cols:
                hw = HARDWARE[h]
                cards = hw["cards"][:hw.get("peer", MAX_GROUP)] if m["kind"] != "moe" else hw["cards"]
                f = fit(key, q, cards, hw["ram"], hw["backend"])
                cells.append(mark[f["where"]] if f["runs"] else ("no engine" if hw["backend"] == "metal" else "-"))
            eg = engram_gib(key, q) * GIB / 1e9
            size = (f"{weights_gib(key, q) * GIB / 1e9:.1f} + {eg:.1f} GB" if eg else
                    f"~{weights_gib(key, q):.0f} GB")
            rows.append(f"| {m['name']} {m['quants'][q]['type']} ({size}) | "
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
