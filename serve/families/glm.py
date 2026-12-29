"""serve/families/glm.py - a saguaro-glm config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_GLM_HOST (in the config's "env", or in the shell): not set, saguaro-glm serves - the plan's
default until the card tests pass (DEFAULT_HOST below is the one constant that flips it); 0: saguaro-glm;
1: the model host or no start.  On a Mac or Windows saguaro-glm serves unless asked.  The shared shape is
serve/families/host_port.py (PLAN-ports-server-144); this module is GLM's own tables and reading of them.
to_host() gives the model-host config that serve/model_host.py starts, from the same file saguaro-glm is started
from: every engine option the config makes is either the host's (a key of the model-host config), the engine's
own (an environment variable the GLM engine reads wherever it runs: SAGUARO_GLM_KV_INT8 and the rest), the host's
own way (a note beside it), or refused by name - never dropped in silence.  The GLM family's host side is
models/glm over src/core's engine (docs/design/GLM-ON-HOST.md); the host serves the GGUF packs of this model
only - an EXL3 pack is refused by name.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from pathlib import Path

from serve.families import host_port

SWITCH = "SAGUARO_GLM_HOST"
DEFAULT_HOST = False        # (PLAN-ports-server-144, the one constant: True serves a GLM config on the model
                            #  host by default where this install's saguaro-model carries the family; False -
                            #  until the card tests pass - keeps saguaro-glm the default)
PROGRAM = "saguaro-glm"
SHOWN = "GLM-5.3-Flash"
FAMILY = "glm"
CARRIES = b"saguaro-model: carries the GLM family"   # (app/model_host/main.cpp: in a build with SAGUARO_HOST_GLM=ON)
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on {PROGRAM} instead'

# the host does these in its own way, whatever their value: option -> what stands there instead (one note at the
# start, never a silent drop).  The value-dependent ones (--expert-cache, --prefill, --layer-split, --kv) are not
# here: GlmPort.translate reads their values and refuses the ones the host does not run.
HOST_WAY = {
    "--serve": "the host serves",
    "--kv-streaming": "the model host keeps a chat's K/V in its own state parts on the card; its plan prices the "
                      "context's K/V at its load (the engine's streaming ring is not run here)",
    "--vram-reserve-mib": "the host's plan prices the card's room at its load",
    "--vram-reserve-later-mib": "the host's plan prices the card's room at its load",
    "--temperature": "each request's sampling, as the server sends it",
    "--top-k": "each request's sampling, as the server sends it",
    "--top-p": "each request's sampling, as the server sends it",
    "--seed": "each request's sampling, as the server sends it",
    "--verbose": "the host's own log lines",
}

# refused by name: the host has no part of it, or running it would change what a request does.  Drafts, the K/V
# window and pictures are NOT here since glm-joined-144 - the host does them (units 4, 5, 6) and GlmPort.translate
# turns their old settings into the host's keys; DFlash stays refused (docs/design/GLM-ON-HOST.md's unit 4).
REFUSED = {
    "--dflash": "the model host serves no DFlash drafts - DFlash stays open (docs/design/GLM-ON-HOST.md unit 4); "
                "the host's drafts are the pack's MTP / NextN block, which --mtp names",
    "--expert-profile": "the model host reads no GLM expert profile yet (a later unit)",
    "--expert-profile-save": "the model host saves no GLM expert profile yet (a later unit)",
    "--expert-profile-save-every": "the model host saves no GLM expert profile yet (a later unit)",
}

# the engine switches the family refuses at its bind (models/glm/glm_pack.hpp's refused_switch): the host path does
# not run them, so the start names them instead of dropping them (the old program serves with them)
REFUSED_ENV = ("SAGUARO_GLM_SLOW", "SAGUARO_GLM_DFLASH", "SAGUARO_GLM_EXPERT_HELPER",
               "SAGUARO_GLM_KV_RESIDENT", "SAGUARO_GLM_SEQS")

# read by saguaro-glm's own serve loop alone: the host keeps its own conversation store beside the model
IGNORED_ENV = frozenset({"SAGUARO_GLM_SLOT_DIR", "SAGUARO_GLM_SLOT_KEEP"})


class GlmPort(host_port.Port):
    """GLM's reading of the shared shape (host_port.Port): the value-dependent flags, the int8 K/V the engine
    reads from its environment, and the pack the family serves (the GGUF packs of this model only)."""

    def translate(self, cfg: dict, opts: dict, env: dict, var, way: list) -> tuple[dict, list]:
        # pictures (unit 6): the host serves them by the config's mmproj (the tower) and vision_exe (the vision
        # program) keys - GlmTower over the external vision-glm program (glm_tower.hpp).  The old program's picture
        # switch and tower name become those keys; the picture keys a request carries are the host's own plumbing.
        vision = cfg.get("vision")
        mmproj = self.take(opts, "--vision-mmproj")
        vision_exe = None
        if isinstance(vision, dict) and vision:
            mmproj = vision.get("mmproj") or mmproj
            vision_exe = vision.get("exe") or vision_exe
        if opts.pop("--vision", None) is not None:
            way.append("--vision: the host's pictures are the config's mmproj (the tower) and vision_exe (the "
                       "vision program); --vision alone names neither")
        # the K/V window (unit 5): the host's windowed K/V part is its streaming - the old engine's --kv-resident
        # window becomes the config's kv_window (the cells kept on the cards, the rest in the host tier).  The
        # engine's own streaming knob SAGUARO_GLM_KV_RESIDENT stays refused (REFUSED_ENV; the family refuses it at
        # its bind, glm_pack.hpp's refused_switch) - the host does not run the engine's ring.
        kvr = self.take(opts, "--kv-resident")
        # MTP drafts (unit 4): the host's drafter is the pack's MTP / NextN block.  --mtp names it; --spec caps the
        # verify window - the old --spec is the window's width in tokens, the host's draft is the drafts a window
        # carries (its width is 1 + draft), so --spec N (N >= 2) becomes draft N - 1.
        mtp = self.take(opts, "--mtp")
        spec = self.take(opts, "--spec")
        # the value-dependent ones: the host runs the "auto" reading, refuses the rest by name
        ec = self.take(opts, "--expert-cache")
        if ec is not None:
            if str(ec).lower() == "auto":
                way.append("--expert-cache auto: the host's plan sizes the expert pool from the card's room "
                           "at its load")
            else:
                self.refuse(f"--expert-cache {ec} is not served by the model host: its plan sizes the expert "
                            f"pool from the card's room")
        pf = self.take(opts, "--prefill")
        if pf is not None:
            if str(pf).lower() == "auto":
                way.append("--prefill auto: the host's plan prices the prompt chunk from the card's room at "
                           "its load")
            else:
                self.refuse(f"--prefill {pf} is not served by the model host: its plan prices the prompt chunk "
                            f"from the card's room")
        ls = self.take(opts, "--layer-split")
        layout = None
        if ls is not None:
            if str(ls).lower() == "auto":
                way.append("--layer-split auto: the host's split is the cards' memory even one")
            else:
                layout = str(ls)                 # (the host's --layout is the engine's --layer-split: K1,K2,..)
        kv = self.take(opts, "--kv")
        if kv is not None:
            k = str(kv).lower()
            if k == "int8":
                env["SAGUARO_GLM_KV_INT8"] = "1"   # (the family reads it wherever the engine runs: glm_pack.hpp)
            elif k not in ("fp16", "f16", ""):
                self.refuse(f"the model host keeps GLM's K/V as f16 or int8, this config asks for {kv} (--kv)")
        updates = self.base(cfg, opts, way)
        if layout is not None:
            updates["layout"] = layout
        if mmproj:
            updates["mmproj"] = str(mmproj)
            way.append("--vision-mmproj / the config's vision entry: the host's picture tower is the config's "
                       "mmproj key (the external vision-glm program's tower over it)")
        if vision_exe:
            updates["vision_exe"] = str(vision_exe)
        if kvr is not None:
            updates["kv_window"] = host_port.whole("--kv-resident", kvr)
            way.append("--kv-resident: the model host's K/V window is the config's kv_window (the cells kept on "
                       "the cards, the rest in the host tier); the engine's streaming ring is not run here")
        if mtp is not None:
            updates["mtp_pack"] = str(mtp)
            way.append("--mtp: the host's MTP drafts are the pack's MTP / NextN block; --mtp names it (the host "
                       "also probes mtp-<pack> beside the pack on its own)")
        if spec is not None:
            n = host_port.whole("--spec", spec)
            if n >= 2:
                updates["draft"] = n - 1
                way.append(f"--spec {n}: the host's draft is the drafts a verify window carries (its width is "
                           f"1 + draft); --spec {n} caps the window at {n} tokens, so the drafts are {n - 1}")
        pack = Path(updates["pack"])             # (the family serves the GGUF packs of this model only: an EXL3
        if (pack / "exl3.txt").exists() or (pack / "pack" / "exl3.txt").exists():   #  pack is refused by name,
            self.refuse("the model host serves the GGUF packs of this model only; this pack is EXL3")
        return updates, []


PORT = GlmPort(
    family=FAMILY, inst_family=FAMILY, program=PROGRAM, shown=SHOWN, carries=CARRIES, switch_name=SWITCH,
    exe_prefixes=("saguaro-glm", "maya-glm"), exe_equals=("maya",),
    host_way=HOST_WAY, refused=REFUSED, refused_env=REFUSED_ENV, ignored_env=IGNORED_ENV,
    pack_flags=("--glm-pack", "--gguf"))


def is_glm(cfg: dict) -> bool:
    """Whether this config is a GLM-5.3-Flash one: its installer record, or the engine's name."""
    return PORT.is_cfg(cfg)


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    return PORT.switch(cfg)


def carries_glm(exe) -> bool:
    """Whether this saguaro-model was built with the GLM family (read from the file, nothing is started)."""
    return PORT.carries_exe(exe)


def wanted(cfg: dict) -> bool:
    """Whether the model host serves this saguaro-glm config."""
    return PORT.wanted(cfg, DEFAULT_HOST)


def served(cfg: dict, args) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-glm serves it although the model host is wanted - or "")."""
    return PORT.served(cfg, args, DEFAULT_HOST)


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/saguaro-glm."""
    return PORT.host_exe(cfg)


def to_host(cfg: dict, args: list) -> dict:
    """The model-host config for a saguaro-glm config whose engine options are `args`; ValueError names what the
    host does not do."""
    return PORT.to_host(cfg, args)