"""serve/families/hy4.py - a saguaro-hy4 config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_HY4_HOST (in the config's "env", or in the shell): not set, saguaro-hy4 serves - the plan's
default until the card tests pass (DEFAULT_HOST below is the one constant that flips it); 0: saguaro-hy4;
1: the model host or no start.  The switch is the engine family's own gate too: models/hy4's bind() answers
SAGUARO_HY4_HOST=1 only (docs/design/HY4-ON-HOST.md), and the translated config carries it.  On a Mac or Windows
saguaro-hy4 serves unless asked.  The shared shape is serve/families/host_port.py (PLAN-ports-server-144); this
module is Hy4's own tables and reading of them.  to_host() gives the model-host config that serve/model_host.py
starts: every engine option the config makes is either the host's (a key of the model-host config), the engine's
own (an environment variable the Hy4 engine reads wherever it runs), the host's own way (a note beside it), or
refused by name - never dropped in silence.  The Hy4 family's host side is models/hy4 over src/hy4's engine
(docs/design/HY4-ON-HOST.md, unit 1): one card, one conversation at a time - several cards, the drafters and K/V
streaming are refused by name until their units land.  The pack's own vision tower serves pictures (unit 7,
hy4-pictures-144): --vision is the host's way (a note - the tower loads when the pack has one), and a request's
pictures ride the server's picture step (serve/families/hy4_pictures.py) to the host's seat over the engine's
tower (models/hy4/hy4_tower.cpp).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from pathlib import Path

from serve.families import host_port

SWITCH = "SAGUARO_HY4_HOST"
DEFAULT_HOST = False        # (PLAN-ports-server-144, the one constant: True serves a Hy4 config on the model
                            #  host by default where this install's saguaro-model carries the family; False -
                            #  until the card tests pass - keeps saguaro-hy4 the default)
PROGRAM = "saguaro-hy4"
SHOWN = "Hy4-Flash"
FAMILY = "hy4"
CARRIES = b"saguaro-model: carries the Hy4 family"    # (app/model_host/main.cpp: in a build with SAGUARO_HOST_HY4=ON)
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on {PROGRAM} instead'

# the host does these in its own way, whatever their value: option -> what stands there instead (one note at the
# start, never a silent drop).  The value-dependent ones (--tp, --vision, --drafting, --draft) are not here:
# Hy4Port.translate reads their values and refuses the ones the host does not run.
HOST_WAY = {
    "--serve": "the host serves",
    "--chunk": "the model host reads 1024 tokens a pass (models/hy4/hy4_spec.hpp's kChunk)",
    "--reserve-gb": "the host's plan prices the card's room at its load (the family books its late allocations)",
    "--vram-experts": "the family turns the plan's expert slots into the share of every layer's experts",
    "--eos": "the tokenizer's",
    "--verbose": "the host's own log lines",
    "-v": "the host's own log lines",
}

# refused by name: the host has no part of it, or running it would change what a request does
REFUSED = {
    "--profile": "the model host reads no Hy4 expert profile yet",
    "--profile-out": "the host does not save an expert profile",
    "--gpu-fetch": "the engine's GPU fetch is gone: the CPU lane runs the experts VRAM does not hold",
    "--main-gpu": "tensor parallel's main card is not on the model host (it runs Hy4 on one card)",
    "--layer-split": "a hand layer split is not on the model host (its split is the family's even one)",
    "--snap-every": "the host keeps its own conversation store; the engine's restore points are not read",
    "--kv": "the model host serves no Hy4 K/V streaming yet (a later unit); its K/V is the card's state parts",
    "--kv-streaming": "the model host serves no Hy4 K/V streaming yet (a later unit)",
    "--kv-resident": "the model host serves no Hy4 K/V streaming yet (a later unit)",
    "--kv-spill": "the model host serves no Hy4 K/V streaming yet (a later unit)",
    "--kv-spill-dir": "the model host serves no Hy4 K/V streaming yet (a later unit)",
    "--mtp": "the model host serves no Hy4 drafters yet (a later unit)",
    "--dfly2": "the model host serves no Hy4 drafters yet (a later unit)",
    "--draft-trial": "a drafter's trial; the model host serves no Hy4 drafters yet",
    "--cpu-threads": "the host's engine takes the PC's cores for its lane",
    "--room-report": "a bench flag; the host serves requests",
    "--images": "a one-shot flag; the model host's requests carry their own pictures",
    "--encode-image": "a one-shot flag; the model host's requests carry their own pictures",
    "--size": "a one-shot flag; the model host's requests carry their own pictures",
    "--dump-image": "a one-shot flag; the model host's requests carry their own pictures",
    "--ids": "a one-shot flag; the server's requests carry their own prompts",
    "--gen": "a one-shot flag; the server's requests carry their own max_new",
    "--chunks": "a bench flag; the host serves requests",
    "--top": "a bench flag; the host serves requests",
    "--trace": "a bench flag; the host serves requests",
    "--kld": "a bench flag; the host serves requests",
    "--kld-topk": "a bench flag; the host serves requests",
    "--kld-save": "a bench flag; the host serves requests",
    "--bench-lane": "a bench flag; the host serves requests",
    "--bench-experts": "a bench flag; the host serves requests",
    "--bench-tokens": "a bench flag; the host serves requests",
}

# the learned expert placement's hot window (SAGUARO_HY4_HOT, the measured 4x T4 layout's own) does not settle on
# the host path yet (docs/design/HY4-ON-HOST.md unit 4): the start names it instead of dropping it
REFUSED_ENV = ("SAGUARO_HY4_HOT",)

# read by saguaro-hy4's own serve loop alone, or by a part the host path does not run: named as without effect
IGNORED_ENV = frozenset({"SAGUARO_HY4_VISION_F16", "SAGUARO_HY4_SLOT_DIR", "SAGUARO_HY4_SLOT_KEEP"})


class Hy4Port(host_port.Port):
    """Hy4's reading of the shared shape (host_port.Port): one card and one conversation at a time (the family's
    bind() refuses more), no drafters, the pack's own vision tower serving pictures (unit 7), and the packed folder
    the family reads (not the GGUF)."""

    def translate(self, cfg: dict, opts: dict, env: dict, var, way: list) -> tuple[dict, list]:
        vis = self.take(opts, "--vision")
        if vis is not None:
            if str(vis).lower() == "on":
                way.append("--vision on: the model host serves the pack's own vision tower")
            else:
                way.append("--vision off: the model host loads the pack's vision tower when the pack has one "
                           "(a picture's room is lent from the prompt buffers while one is read); --vision off is "
                           "not a host key - placement only, the answers the same")
        tp = self.take(opts, "--tp")
        if tp is not None:
            if str(tp) == "1" or str(tp).lower() == "auto":
                way.append(f"--tp {tp}: the model host runs Hy4 on one card")
            else:
                self.refuse(f"--tp {tp} is not served by the model host: it runs Hy4 on one card yet (several "
                            f"cards are a later unit)")
        dr = self.take(opts, "--drafting")
        if dr is not None:
            if str(dr).lower() in ("off", "none", "0"):
                way.append("--drafting off: the model host serves no Hy4 drafters: none run")
            else:
                self.refuse(f"--drafting {dr} is not served by the model host: its drafters are a later unit")
        dn = self.take(opts, "--draft")
        if dn is not None:
            if str(dn) == "0":
                way.append("--draft 0: the model host serves no Hy4 drafters: none run")
            else:
                self.refuse(f"--draft {dn} is not served by the model host: its drafters are a later unit")
        updates = self.base(cfg, opts, way)
        if len(updates["devices"]) > 1:
            self.refuse("the model host runs Hy4 on one card yet; several cards are a later unit")
        pack = Path(updates["pack"])
        if pack.is_file():
            self.refuse("serving Hy4-Flash needs its packed folder (the GGUF is read in place by today's engine; "
                        "name the folder tools/hy4/pack_gguf.py built)")
        return updates, []


PORT = Hy4Port(
    family=FAMILY, inst_family=FAMILY, program=PROGRAM, shown=SHOWN, carries=CARRIES, switch_name=SWITCH,
    exe_prefixes=("saguaro-hy4", "maya-hy4"),
    host_way=HOST_WAY, refused=REFUSED, refused_env=REFUSED_ENV, ignored_env=IGNORED_ENV)


def is_hy4(cfg: dict) -> bool:
    """Whether this config is a Hy4-Flash one: its installer record, or the engine's name."""
    return PORT.is_cfg(cfg)


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    return PORT.switch(cfg)


def carries_hy4(exe) -> bool:
    """Whether this saguaro-model was built with the Hy4 family (read from the file, nothing is started)."""
    return PORT.carries_exe(exe)


def wanted(cfg: dict) -> bool:
    """Whether the model host serves this saguaro-hy4 config."""
    return PORT.wanted(cfg, DEFAULT_HOST)


def served(cfg: dict, args) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-hy4 serves it although the model host is wanted - or "")."""
    return PORT.served(cfg, args, DEFAULT_HOST)


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/saguaro-hy4."""
    return PORT.host_exe(cfg)


def to_host(cfg: dict, args: list) -> dict:
    """The model-host config for a saguaro-hy4 config whose engine options are `args`; ValueError names what the
    host does not do."""
    return PORT.to_host(cfg, args)