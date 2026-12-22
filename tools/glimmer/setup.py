"""tools/glimmer/setup.py - Muse Glimmer 1.5 30B's setup side (PLAN-glimmer GL1.6).

The family in the stock setup, written so it only needs the family's registered name (the brief's base note):
the catalog (tools/glimmer/models.json) names the published files, the per-host offer, the fit figures and the
download notice; this module reads them and gates them.  The engine is the model host (saguaro-model: GL1.1's
Model on the 1.4 runtime, the family registered in it as NemoChonk is) - host_config() below is the config it
serves; the fit is the host's `--plan` (the family's placement, ENGINE below), the figures here are the plan's
pre-engine ones (ref/PLAN-glimmer.md §§3/6).  Until the family is registered (families/, the model question) nothing offers it - and by Q2 it is
served only once GL1 ships.

The gate (Q5): every file offered for download is a published one, pinned by Hugging Face revision and sha256
- Saguaro makes no quant of its own, nothing here is re-quantized.  The catalog's pins are the manager's
(ref/hf-pins-20261220.txt - the Hugging Face trees at each repo's pinned revision); pinned() below still holds
any file whose name, exact size or sha256 is missing or malformed (the house's published gate as
tools/hy4/download.json's), so nothing unpinned is ever offered.  The license files come down by name from the
pinned revision (the house's LICENSE handling: nothing to match on).

Q16: the download shows notice()'s two lines and install_licenses() puts the repo's LICENSE (Apache-2.0) and
USAGE_POLICY.md next to the model.  Q17: never_default - Glimmer stays an extra model whatever the tests say.

CPU only; no GPU, no engine, no card, no download.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

CATALOG = Path(__file__).resolve().parent / "models.json"

FAMILY = "glimmer"                                   # the family's registered name (the setup side needs nothing else)
NAME = "Muse-Glimmer-1.5-30B"                        # the model's own name (meta-models/Muse-Glimmer-1.5-30B)
ENGINE = {"target": "saguaro-model", "exe": "saguaro-model", "planner": True}
# (the model host serves the family - "engine": "model-host" in its config, serve/model_host.py; the fit is the
#  host's --plan over the family's placement; the figures below and the catalog's hosts are the plan's
#  pre-engine ones, ref/PLAN-glimmer.md §§3/6)

SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# The model's own figures (ref/PLAN-glimmer.md §3, from the Q4_K GGUF's tensor table): what a decode step reads,
# the drafter beside it, the tower streamed per encode (Q9: never resident), the K/V a conversation holds.
WEIGHTS_GIB = 13.89          # the Q4_K weights on a card, the embedding in host RAM (14.92 GB)
EMBED_GIB = 0.70             # the embedding, kept in host RAM and dequantised per token (0.756 GB)
DRAFTER_GIB = 1.74           # the DFlash-2 drafter, Q4_K (1.87 GB)
MMPROI_GIB = 1.55            # the mmproj, streamed per encode on every host, never resident (1.66 GB; Q9)
KV_GIB_PER_M = 4.06          # a conversation's global K/V at 1M tokens, INT4 g32 as trained (Q3)
LOCAL_RING_MB = 82           # the 39 local layers' fixed ring a conversation holds (FP16, window 2048 + 16)
CONTEXT_MAX = 1048576        # the trained context (1,048,576)
DRAFT = 15                   # the host's --draft with the drafter: its block less one (dflash.block_size 16)
PACK_ROLES = ("model", "drafter", "mmproj")          # the Q5 default pack's parts, in order


def catalog() -> dict:
    """The family's catalog (tools/glimmer/models.json): the published files, the per-host offer, the pins."""
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def hosts() -> dict:
    """{host: profile} - the hosts the per-host offer is judged on (mangonel / mortar / paul / mac), their
    pre-engine fit figures from ref/PLAN-glimmer.md §6 and the published files they are offered beside the
    default pack (\"extra\"; Q5: ggml-org's Q8_0 on mangonel only)."""
    return {k: v for k, v in catalog()["hosts"].items() if not k.startswith("_")}


def _entry(role: str, spec: dict, repo: str | None, revision: str | None, folder: str = "") -> dict:
    """One catalog file as an offer entry: its role, its name, its published size (GB, and the exact bytes when
    pinned), its sha256, and the repo + revision it is fetched from (null until pinned)."""
    return {"role": role, "name": spec.get("name"), "gb": spec.get("gb"), "size": spec.get("size"),
            "sha256": spec.get("sha256"), "repo": repo, "revision": revision, "folder": folder}


def default_pack() -> list:
    """The Q5 default on every host: Meta's INT4 Q4_K + its DFlash-2 drafter (Q4_K) + the mmproj, from the
    catalog's \"default\" at the pinned revision."""
    cat = catalog()
    return [_entry(role, cat["default"]["files"][role], cat["repo"], cat["revision"]) for role in PACK_ROLES]


def others() -> dict:
    """The catalog's \"others\" - the published files importable as published (Q5), per repo:
    {repo-id: {\"repo\", \"revision\", \"license\", \"files\": {path: [size, sha256]}}}.  Saguaro makes none of
    them and re-quantizes none; --import-model matches a local copy by size and sha256 (importable below)."""
    return {k: v for k, v in catalog()["others"].items() if not k.startswith("_")}


def extra_files(ref: str) -> list:
    """The published file a host is offered beside the default pack (\"extra\" in its profile, Q5): one entry for
    the \"repo-id/repo-path\" the reference names, from that repo's own revision and pin in \"others\" (the
    house's per-file pins, as tools/hy4/download.json's)."""
    repo_id, _, path = ref.partition("/")
    o = others().get(repo_id)
    if o is None:
        raise KeyError(f"no published repo {repo_id!r} in {CATALOG.name}'s \"others\" (known: "
                       + ", ".join(others()) + ")")
    files = o.get("files") or {}
    if path not in files:
        raise KeyError(f"{repo_id} has no file {path!r} in {CATALOG.name} (known: " + ", ".join(files) + ")")
    size, sha = files[path]
    return [_entry(path, {"name": path, "size": size, "sha256": sha}, o.get("repo"), o.get("revision"))]


def importable() -> list:
    """Every published GGUF file --import-model can match a local copy against (Q5: importable as published,
    never re-quantized): the default pack's three files and every ggml-org / unsloth file, each
    {\"name\", \"size\", \"sha256\", \"repo\", \"revision\"}.  The gate holds any file not pinned() - an unpinned
    one is never matched or offered."""
    keys = ("name", "size", "sha256", "repo", "revision")
    out = [{k: e[k] for k in keys} for e in default_pack() if pinned(e)]
    for o in others().values():
        for path, (size, sha) in (o.get("files") or {}).items():
            e = _entry(path, {"name": path, "size": size, "sha256": sha}, o.get("repo"), o.get("revision"))
            if pinned(e):
                out.append({k: e[k] for k in keys})
    return out


def license_entries() -> list:
    """The repo's LICENSE (Apache-2.0) and USAGE_POLICY.md, installed next to the model at download (Q16):
    entries of their own (role \"license\") - they come down by name from the pinned revision, the house's
    LICENSE handling (nothing to match on; saguaro.py's QFN MTP LICENSE is the same)."""
    cat = catalog()
    return [_entry("license", {"name": name}, cat["repo"], cat["revision"]) for name in cat["license_files"]]


def offered_for(host: str) -> list:
    """The files the setup offers for `host`: the default pack (Q5: on every host), the host's \"extra\"
    published files (mangonel: ggml-org's Q8_0, the high-accuracy option - and only there) and the license
    files (Q16).  The offer is the catalog's data; whether a file may be downloaded is pinned()'s."""
    h = hosts().get(host)
    if h is None:
        raise KeyError(f"no host {host!r} in {CATALOG.name} (known: " + ", ".join(hosts()) + ")")
    files = default_pack()
    files += [e for extra in (h.get("extra") or []) for e in extra_files(extra)]
    return files + license_entries()


def pinned(entry: dict) -> bool:
    """Whether a catalog file entry is pinned for download: its name, its exact size and its sha256 all there
    (the sha a 64-hex digest).  The gate (Q5): the setup offers and downloads a file only once pinned - the
    house's published gate, as tools/hy4/download.json's - so a file the repo's tree has not pinned yet (name,
    size or sha256 null) is never offered.  The license files are exempt: they come down by name from the
    pinned revision (the house's LICENSE handling)."""
    if entry.get("role") == "license":
        return True
    name, size, sha = entry.get("name"), entry.get("size"), entry.get("sha256")
    return bool(name) and isinstance(size, int) and size > 0 and isinstance(sha, str) and SHA_RE.match(sha) is not None


def unpinned(entries: list) -> list:
    """The entries the gate holds (not pinned()), by role - what the pins must fill before the pack downloads."""
    return [e["role"] for e in entries if not pinned(e)]


def downloadable(host: str) -> list:
    """The files of `host`'s offer the gate lets through (pinned(); the license files always)."""
    return [e for e in offered_for(host) if pinned(e)]


def download_gb(host: str) -> float:
    """What `host`'s downloadable files weigh in GB (1e9) - the offer's size for the download's free-disk check,
    as the other models' (saguaro.py offer_download: m[\"download_gb\"]).  (0 if the gate holds the whole offer - nothing pinned, nothing to weigh.)"""
    return sum(e["size"] for e in downloadable(host) if e.get("size")) / 1e9


def url(entry: dict) -> str:
    """The file's Hugging Face address at its pinned revision (the downloader's; saguaro.py file_url's shape)."""
    folder = (entry.get("folder") or "").strip("/")
    path = f"{folder}/{entry['name']}" if folder else entry["name"]
    return f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{path}"


def notice() -> str:
    """The two lines the setup shows at download (Q16): the Muse Glimmer Usage Policy applies; not for users
    under 18."""
    return "\n".join(catalog()["notice"])


def license_files() -> list:
    """The files installed next to the model at download (Q16): the repo's LICENSE (Apache-2.0) and
    USAGE_POLICY.md."""
    return list(catalog()["license_files"])


def install_licenses(model_dir, src=None) -> list:
    """The license files next to the model (Q16): each of the repo's LICENSE and USAGE_POLICY.md copied from
    `src` (the folder the download filled - the repo's own layout) into `model_dir`, the model's folder.  A file
    `src` does not have is skipped (the download brings it; the gate's notice says so).  The names installed."""
    d = Path(model_dir)
    d.mkdir(parents=True, exist_ok=True)
    installed = []
    for name in license_files():
        source = Path(src) / name if src else None
        if source is None or not source.is_file():
            continue
        dst = d / name
        if not dst.is_file() or dst.stat().st_size != source.stat().st_size:
            shutil.copyfile(source, dst)
        installed.append(name)
    return installed


def fit(host: str) -> dict:
    """The host's pre-engine fit (ref/PLAN-glimmer.md §6): the cards, the weights a card holds, the extras and
    the one-line reading.  The engine's --plan --json (GL1.1) is the fit authority once it ships - ENGINE's
    planner above; these figures are the plan's, the setup's fit check (saguaro.py setup_plan_check) asks the
    engine where there is one."""
    h = hosts().get(host)
    if h is None:
        raise KeyError(f"no host {host!r} in {CATALOG.name} (known: " + ", ".join(hosts()) + ")")
    return {"host": host, "cards": list(h["cards"]), "ram_gb": h["ram_gb"], "backend": h["backend"],
            "arch": h["arch"], "weights_gib": h["weights_gib"], "extra": list(h.get("extra") or []),
            "said": h["said"], "planner": ENGINE["planner"]}


def host_config(model_dir, exe, devices=None, *, parallel: int = 2, max_context: int = CONTEXT_MAX,
                files: dict | None = None) -> dict:
    """The config the model host serves Glimmer from (serve/model_host.py's keys, as a NemoChonk config's): the
    trunk as the pack, the DFlash-2 drafter as its second file (the host's --mtp: the family's drafter is a
    separate GGUF), the tokenizer and chat template read from the pack's own GGUF, the cards (absent: every
    visible one, the family's placement over them), the context and the conversations at once.  The K/V window
    is the host's own (absent: every cell in VRAM while that plan holds, else the window the cards fit).  `files`:
    {role: file name} (default: the Q5 default pack's); with a drafter the draft width is DRAFT.  The mmproj is not served yet (the tower is GL1.5's)."""
    names = files or {r: e["name"] for r, e in (catalog()["default"]["files"]).items()}
    d = Path(model_dir)
    cfg = {"engine": "model-host", "exe": str(exe), "family": FAMILY, "model_name": NAME,
           "pack": str(d / names["model"]), "tokenizer": "gguf", "parallel": int(parallel),
           "max_context": int(max_context), "installer": {"family": FAMILY}}
    if names.get("drafter"):            # (the host's --draft defaults to 0: without the width the drafter is idle)
        cfg["mtp_pack"] = str(d / names["drafter"])
        cfg["draft"] = DRAFT
    if devices is not None:
        cfg["devices"] = [int(x) for x in (devices if isinstance(devices, (list, tuple)) else [devices])]
    return cfg


def about() -> str:
    """The setup's model row for Muse Glimmer (the family's line when GL1's engine ships and the family is
    registered; Q17: an extra model, never a host's, agent's or Hermes default)."""
    return (f"Meta's {NAME} - a dense 27.8B text model with a 1.8B vision tower, up to a 1M context - on "
            "Saguaro's model host, saguaro-model: INT4 Q4_K (Meta's trained recipe) with its DFlash-2 drafter and the picture "
            "tower, about 19 GB of files; NVIDIA from Pascal 6.1 on (the Tesla P40 on its FP32 / DP4A kernels) and "
            "AMD, the Mac inside metal-unify; tool calls, its ATEM thinking (the default xhigh), pictures and video. "
            "An extra model: never a default (Q17). " + catalog()["license"] + " (LICENSE + USAGE_POLICY.md next to "
            "the model).")


def entry(host: str) -> dict:
    """The download entry the setup's offer_download reads for `host` (the shape saguaro.py's hy4_entry builds):
    repo, revision, the files with their sizes and sha256, each file's source, download_gb, about.  Raises
    ValueError while the catalog's pins are unfilled - the gate holds the pack until then (the message names what
    to fill, from where)."""
    files = downloadable(host)
    gguf = [e for e in files if e["role"] != "license"]
    if not gguf:
        held = unpinned(offered_for(host))
        raise ValueError(f"{NAME}: the catalog's pins are not filled - {', '.join(held)} (and the host's extras) "
                         f"have no name, size or sha256 yet; fill them from the repo's tree at "
                         f"{catalog()['repo']}@{catalog()['revision']} before the pack is offered (Q5: a published "
                         "file, pinned, never re-quantized)")
    cat = catalog()
    m = {"about": about(), "format": "glimmer-gguf", "repo": cat["repo"], "revision": cat["revision"],
         "folder": "", "files": {}, "sha256": {}, "sources": {}, "download_gb": 0.0,
         "license": cat["license"], "license_files": license_files(), "notice": notice()}
    for e in files:
        if e["role"] == "license":
            continue
        m["files"][e["name"]] = e["size"]
        m["sha256"][e["name"]] = e["sha256"]
        m["sources"][e["name"]] = (e["repo"], e["revision"])
    m["download_gb"] = sum(m["files"].values()) / 1e9
    return m


if __name__ == "__main__":
    import sys
    if "--table" in sys.argv:
        for h in hosts():
            f = fit(h)
            print(f"{h}: {f['weights_gib']} GiB a card on {len(f['cards'])} card(s) ({f['backend']}/{f['arch']}); "
                  f"extras: {', '.join(f['extra']) or 'none'}")
            print(f"    {f['said']}")
    else:
        cat = catalog()
        print(cat["repo"], "@" + cat["revision"], "-", cat["license"])
        for h in hosts():
            off = offered_for(h)
            print(f"{h}: offered {len(off)} files, {len(downloadable(h))} downloadable, "
                  f"{download_gb(h):.1f} GB; gate holds: {', '.join(unpinned(off)) or 'none'}")
        for repo_id, o in others().items():
            print(f"{repo_id}: {len(o.get('files') or {})} importable files @ {o['revision']}")
        print(f"importable: {len(importable())} published files (--import-model matches them by size and sha256)")