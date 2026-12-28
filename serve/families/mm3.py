"""serve/families/mm3.py - a saguaro-mm3 config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_MM3_HOST (in the config's "env", or in the shell): not set, saguaro-mm3 serves - the plan's
default until the card tests pass (DEFAULT_HOST below is the one constant that flips it); 0: saguaro-mm3;
1: the model host or no start.  On a Mac or Windows saguaro-mm3 serves unless asked.  The shared shape is
serve/families/host_port.py (PLAN-ports-server-144); this module is MiniMax's own tables and reading of them.
to_host() gives the model-host config that serve/model_host.py starts, from the same file saguaro-mm3 is started
from: every engine option the config makes is either the host's (a key of the model-host config), the engine's
own (an environment variable the MM3 engine reads wherever it runs: SAGUARO_MM3_CHUNK / _STAGING / _PROFILE /
_PROFILE_OUT, where the config is silent), the host's own way (a note beside it), or refused by name - never
dropped in silence.  The MiniMax family's host side is models/mm3 over src/mm3's engine (docs/design/MM3-ON-HOST.md,
units 1-4): the K/V window, the learned profile and the pack's own vision tower run; the drafters, tensor
parallel and the measuring modes are refused by name until their units land.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve.families import host_port

SWITCH = "SAGUARO_MM3_HOST"
DEFAULT_HOST = False        # (PLAN-ports-server-144, the one constant: True serves a MiniMax config on the model
                            #  host by default where this install's saguaro-model carries the family; False -
                            #  until the card tests pass - keeps saguaro-mm3 the default)
PROGRAM = "saguaro-mm3"
SHOWN = "MiniMax-M3.1-Flash"
FAMILY = "mm3"
CARRIES = b"saguaro-model: carries the MiniMax family"   # (app/model_host/main.cpp: in a build with SAGUARO_HOST_MM3=ON)
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on {PROGRAM} instead'

# the host does these in its own way, whatever their value: option -> what stands there instead (one note at the
# start, never a silent drop).  The value-dependent ones (--dspark, --vision, --kv-cache, --layer-split) are not
# here: Mm3Port.translate reads their values and refuses the ones the host does not run.
HOST_WAY = {
    "--serve": "the host serves",
    "--kv-streaming": "the model host slides its own K/V window - pinned RAM beside the card's rows; the engine's "
                      "streaming ring is not used here",
    "--reserve-gb": "the host's plan prices the card's room at its load",
    "--resident-cap": "the model host's plan sizes the experts' pool from the card's room; the cap --resident-cap "
                      "names is not a host key (placement only, the answers the same)",
    "--cache-gb": "the model host's plan sizes the experts' pool from the card's room; the cap --cache-gb names is "
                  "not a host key (placement only, the answers the same)",
    "--eos": "the tokenizer's",
    "--verbose": "the host's own log lines",
}

# refused by name: the host has no part of it, or running it would change what a request does
REFUSED = {
    "--dspark-conf": "the model host serves no MiniMax drafts yet (a later unit)",
    "--dspark-cost": "the model host serves no MiniMax drafts yet (a later unit)",
    "--suffix-draft": "the model host serves no MiniMax drafts yet (a later unit)",
    "--tp": "tensor parallel is not on the model host yet (a later unit)",
    "--tp-chunk": "tensor parallel is not on the model host yet (a later unit)",
    "--tp-ffn-rows": "tensor parallel is not on the model host yet (a later unit)",
    "--expert-profile": "the model host reads the learned expert profile from the family's own setting; "
                        "--expert-profile is not a key there",
    "--profile-out": "the model host saves the learned profile at its quiet points to the family's own setting; "
                     "--profile-out is not a key there",
    "--kv-resident": "the model host slides its own K/V window; --kv-resident is the engine's streaming key",
    "--vision-gpu": "the model host places the pack's vision tower on the engine's card; --vision-gpu is not a "
                    "host key",
    "--cpu-threads": "the host's engine takes the PC's cores for its lane",
    "--no-fast-decode": "the host's engine runs its own decode path",
    "--no-pin-pool": "the host's engine runs its own pinned pool",
    "--no-prefill-tune": "the host's plan prices the prefill at its load",
    "--no-promote": "the host's engine runs its own promotions",
    "--prefill-gemm": "the host's plan prices the prefill at its load",
    "--prefill-tune": "the host's plan prices the prefill at its load",
    "--promote-lag": "the host's engine runs its own promotions",
    "--batch": "a one-shot flag; the server's requests carry their own prompts",
    "--ids": "a one-shot flag; the server's requests carry their own prompts",
    "--gen": "a one-shot flag; the server's requests carry their own max_new",
    "--last": "a one-shot flag; the host keeps its own conversations",
    "--images": "a one-shot flag; the server's requests carry their own pictures",
    "--encode-image": "a one-shot flag; the host serves picture requests",
    "--dump-image": "a one-shot flag; the host serves picture requests",
    "--size": "a one-shot flag; the host serves picture requests",
    "--dump-logits": "a bench flag; the host serves requests",
    "--score": "a bench flag; the host serves requests",
    "--write-ref": "a bench flag; the host serves requests",
    "--rows-check": "a test flag; it stays in saguaro-mm3",
    "--ppl": "a measuring mode; it stays in saguaro-mm3",
    "--calibrate-prefill": "a measuring mode; it stays in saguaro-mm3",
    "--calibrate-decode": "a measuring mode; it stays in saguaro-mm3",
    "--ablate": "an ablation; it stays in saguaro-mm3",
    "--ablate-default": "an ablation; it stays in saguaro-mm3",
    "--ablate-layer": "an ablation; it stays in saguaro-mm3",
    "--ablate-scale": "an ablation; it stays in saguaro-mm3",
}

# the old serve loop's saved-conversation keys: the host keeps its own conversation store beside the model
IGNORED_ENV = frozenset({"SAGUARO_MM3_SLOT_DIR", "SAGUARO_MM3_SLOT_KEEP"})

# mm3::k::kv_parse's spellings (src/mm3/mm3_kv_fmt.hpp): the host's K/V is kKvI8 - INT8, rotated rows
_KV_NAMES = {"bf16": "bf16", "16": "bf16", "int8": "int8", "i8": "int8",
             "fp8": "fp8", "8": "fp8", "fp4": "fp4", "4": "fp4"}


def _kv_cache_formats(v) -> tuple[str, str]:
    """The K and V formats a --kv-cache value names, as the engine's parse reads them ("K,V" or kXvY)."""
    s = str(v)
    if "," in s:
        kf, vf = s.split(",", 1)
    elif len(s) > 2 and s[0] == "k" and "v" in s:
        kf, vf = s[1:s.index("v")], s[s.index("v") + 1:]
    else:
        kf = vf = s
    return _KV_NAMES.get(kf, kf), _KV_NAMES.get(vf, vf)


class Mm3Port(host_port.Port):
    """MiniMax's reading of the shared shape (host_port.Port): the family's own settings go as the environment the
    engine reads wherever it runs (the host's config names no family settings yet), the K/V cache stays INT8, and
    the drafters and tensor parallel are refused by name."""

    def translate(self, cfg: dict, opts: dict, env: dict, var, way: list) -> tuple[dict, list]:
        ds = self.take(opts, "--dspark")
        if ds is not None:
            if str(ds).lower() == "off":
                way.append("--dspark off: the model host serves no MiniMax drafts: none run")
            else:
                self.refuse(f"--dspark {ds} is not served by the model host: its drafters are a later unit")
        vis = self.take(opts, "--vision")
        if vis is not None:
            if str(vis).lower() == "on":
                way.append("--vision on: the model host serves the pack's own vision tower")
            else:
                way.append("--vision off: the model host loads the pack's vision tower when the pack has one "
                           "(its room is lent from the experts' staging slots); --vision off is not a host key - "
                           "placement only, the answers the same")
        kc = self.take(opts, "--kv-cache")
        if kc is not None:
            kf, vf = _kv_cache_formats(kc)
            if kf == "int8" and vf == "int8":
                way.append(f"--kv-cache {kc}: the model host keeps MiniMax's K/V as INT8, the window's format")
            else:
                self.refuse(f"the model host keeps MiniMax's K/V as INT8; --kv-cache {kc} is not its key")
        ls = self.take(opts, "--layer-split")
        if ls is not None:
            if str(ls).lower() != "auto":
                self.refuse("a hand layer split is not on the model host (its placement is the engine's own split "
                            "rule over the cards' memory)")
            else:
                way.append("--layer-split auto: the model host's placement is the engine's own split rule over "
                           "the cards' memory")
        prof = self.take(opts, "--profile")
        if isinstance(prof, str) and prof:
            env["SAGUARO_MM3_PROFILE"] = prof       # (the family reads its setting, else this: mm3_spec.hpp)
        chunk = self.take(opts, "--chunk")
        if chunk is not None:
            env["SAGUARO_MM3_CHUNK"] = str(chunk)
        staging = self.take(opts, "--staging")
        if staging is not None:
            env["SAGUARO_MM3_STAGING"] = str(staging)
        return self.base(cfg, opts, way), []


PORT = Mm3Port(
    family=FAMILY, inst_family="minimax", program=PROGRAM, shown=SHOWN, carries=CARRIES, switch_name=SWITCH,
    exe_prefixes=("saguaro-mm3", "maya-mm3"),
    host_way=HOST_WAY, refused=REFUSED, ignored_env=IGNORED_ENV)


def is_mm3(cfg: dict) -> bool:
    """Whether this config is a MiniMax-M3.1-Flash one: its installer record, or the engine's name."""
    return PORT.is_cfg(cfg)


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    return PORT.switch(cfg)


def carries_mm3(exe) -> bool:
    """Whether this saguaro-model was built with the MiniMax family (read from the file, nothing is started)."""
    return PORT.carries_exe(exe)


def wanted(cfg: dict) -> bool:
    """Whether the model host serves this saguaro-mm3 config."""
    return PORT.wanted(cfg, DEFAULT_HOST)


def served(cfg: dict, args) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-mm3 serves it although the model host is wanted - or "")."""
    return PORT.served(cfg, args, DEFAULT_HOST)


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/saguaro-mm3."""
    return PORT.host_exe(cfg)


def to_host(cfg: dict, args: list) -> dict:
    """The model-host config for a saguaro-mm3 config whose engine options are `args`; ValueError names what the
    host does not do."""
    return PORT.to_host(cfg, args)