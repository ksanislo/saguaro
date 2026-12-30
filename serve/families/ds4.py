"""serve/families/ds4.py - a saguaro-ds4 config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_DS4_HOST (in the config's "env", or in the shell): not set, saguaro-ds4 serves - the plan's
default until the card tests pass (DEFAULT_HOST below is the one constant that flips it); 0: saguaro-ds4;
1: the model host or no start.  On a Mac or Windows saguaro-ds4 serves unless asked.  The shared shape is
serve/families/host_port.py (PLAN-ports-server-144); this module is DeepSeek's own tables and reading of them.
to_host() gives the model-host config that serve/model_host.py starts, from the same file saguaro-ds4 is started
from: every engine option the config makes is either the host's (a key of the model-host config), the engine's
own (an environment variable the DS4 engine reads wherever it runs), the host's own way (a note beside it), or
refused by name - never dropped in silence.  The DeepSeek family's host side is models/ds4 over src/ds4's engine
(docs/design/DS4-ON-HOST.md, units 1b, 5's layer split, 6 and 7 done): several cards run a layer split
(ds4-layer-split-145: the host's plan cuts the family's per-layer costs over the named cards, --devices names
them) - tensor parallel and ERNIE's MLA caches are refused by name until their units land; the drafters are done (ds4-joined item 4: --dspark is
translated, not refused), the pictures are done (ds4-pictures-144 unit 6: the pack's own vision tower behind the
host's seat, --vision translated, not refused) and the experts' RAM/SSD store is (ds4-tiers-145 step 1:
--mmap-experts / --ssd-cache / --ssd-policy are family settings, translated with the engine's own meaning).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

from serve.families import host_port

SWITCH = "SAGUARO_DS4_HOST"
DEFAULT_HOST = False        # (PLAN-ports-server-144, the one constant: True serves a DeepSeek config on the model
                            #  host by default where this install's saguaro-model carries the family; False -
                            #  until the card tests pass - keeps saguaro-ds4 the default)
PROGRAM = "saguaro-ds4"
SHOWN = "DeepSeek-V4.1-Flash"
FAMILY = "ds4"
CARRIES = b"saguaro-model: carries the DeepSeek family"   # (app/model_host/main.cpp: in a build with SAGUARO_HOST_DS4=ON)
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on {PROGRAM} instead'

DRAFT_WIDTH = 15             # (the host's drafting width: the verify window holds kWin = 16 tokens
                             # (src/ds4/ds4_kernels.cuh:22), so a window carries at most 15 drafts beside the step's
                             # own token; the host weighs the width it offers by the drafter's block and the
                             # conversations at once (its draft_width), so this is the cap the config names)

# the host does these in its own way, whatever their value: option -> what stands there instead (one note at the
# start, never a silent drop).  The value-dependent ones (--dspark, --vision, --tp) are not here: Ds4Port.translate
# reads their values - --dspark's and --vision's are the host's now (translated), the ones the host does not run
# are refused.
HOST_WAY = {
    "--serve": "the host serves",
    "--threads": "the model host does not run the engine's thread lane; its read path prices the prompt chunk at "
                 "its load",
    "--reserve-mib": "the host's plan prices the card's room at its load",
    "--vram-experts": "the host's plan sizes the experts' cache from the card's room",
    "--prefill-chunk": "the host's plan prices the prompt chunk at its load; the engine takes no longer chunk "
                       "than the planned one",
    "--expert-profile": "the model host reads the expert profile at the pack's own path; the file --expert-profile "
                        "names is not its key (placement only, the answers the same)",
    "--profile-readonly": "the model host reads the expert profile read-only already",
    "--eos": "the tokenizer's",
    "--verbose": "the host's own log lines",
    "-v": "the host's own log lines",
}

# refused by name: the host has no part of it, or running it would change what a request does
REFUSED = {
    "--cpu-threads": "the host's engine takes the PC's cores for its lane",
    "--layer-split": "a hand layer split is not on the model host (its split is the family's even one)",
    "--images": "a one-shot flag; the server's requests carry their own pictures",
    "--encode-image": "a one-shot flag; the host serves picture requests",
    "--dump-image": "a one-shot flag; the host serves picture requests",
    "--size": "a one-shot flag; the host serves picture requests",
    "--ids": "a one-shot flag; the server's requests carry their own prompts",
    "--n": "a one-shot flag; the server's requests carry their own max_new",
    "--window": "a bench flag; the host serves requests",
    "--dump-logits": "a bench flag; the host serves requests",
    "--ppl": "a measuring mode; it stays in saguaro-ds4",
    "--ablate": "an ablation; it stays in saguaro-ds4",
    "--ablate-layer": "an ablation; it stays in saguaro-ds4",
    "--ablate-scale": "an ablation; it stays in saguaro-ds4",
    "--multi-check": "a test flag; it stays in saguaro-ds4",
    "--parts-check": "a test flag; it stays in saguaro-ds4",
    "--yield-check": "a test flag; it stays in saguaro-ds4",
    "--marks-check": "a test flag; it stays in saguaro-ds4",
    "--rewind-check": "a test flag; it stays in saguaro-ds4",
    "--pack-info": "a describing mode; it stays in saguaro-ds4",
    "--profile-run": "a measuring mode; it stays in saguaro-ds4",
    "--profile-out": "the host does not save an expert profile",
    "--spec-eval": "a measuring mode; it stays in saguaro-ds4",
    "--sampler-test": "a test flag; it stays in saguaro-ds4",
}

# expert-parallel decode is not on the host (docs/design/DS4-ON-HOST.md's item 4): the setup writes it on a
# multi-GPU AMD box, which this port refuses by name anyway - the key is named here too, never dropped
REFUSED_ENV = ("SAGUARO_DS4_EP",)

# read by saguaro-ds4's own serve loop alone: the host keeps its own conversation store beside the model's, and
# weighs the width it offers by the drafts' probabilities and acceptance rates (its DraftWidth) - so
# SAGUARO_DS4_DRAFT_COST, the old program's width policy, is named here too, never dropped
IGNORED_ENV = frozenset({"SAGUARO_DS4_SLOT_DIR", "SAGUARO_DS4_SLOT_KEEP", "SAGUARO_DS4_DRAFT_COST"})


class Ds4Port(host_port.Port):
    """DeepSeek's reading of the shared shape (host_port.Port): its cards run a layer split (ds4-layer-split-145),
    its drafters and its pictures (translated), no tensor parallel, no ERNIE."""

    def translate(self, cfg: dict, opts: dict, env: dict, var, way: list) -> tuple[dict, list]:
        inst = cfg.get("installer") or {}
        if str(inst.get("ds4_quant") or inst.get("quant") or "").lower().startswith("ernie"):
            self.refuse("ERNIE-5.5's MLA caches are not on the model host yet")
        ds = self.take(opts, "--dspark")
        if self.take(opts, "--dspark-conf") is not None:
            way.append("--dspark-conf: the host has no confidence floor to set; its DraftWidth weighs the width it "
                       "offers by the drafts' own probabilities and acceptance rates")
        vis = self.take(opts, "--vision")
        if vis is not None:
            if str(vis).lower() == "on":
                way.append("--vision on: the model host serves the pack's own vision tower")
            else:
                way.append("--vision off: the model host loads the pack's vision tower when the pack has one "
                           "(its room is the engine's own vision loan, taken during an encode); --vision off is "
                           "not a host key - placement only, the answers the same")
        tp = self.take(opts, "--tp")
        if tp is not None:
            if str(tp) == "1":
                way.append("--tp 1: the model host runs DeepSeek without tensor parallelism - the named cards run "
                           "a layer split (ds4-layer-split-145)")
            else:
                self.refuse(f"--tp {tp} is not served by the model host: tensor parallelism is a later unit "
                            f"(ds4: bind() refuses tp > 1)")
        # (ds4-tiers-145 step 1: the experts' RAM/SSD store is the family's own - the three flags that size it
        # become family settings with the engine's own meaning: the value goes on as it was given (the family
        # reads it at the load, models/ds4/ds4_settings.hpp, and a value the engine's flag never took is
        # refused there by name), the engine takes it as its --mmap-experts / --ssd-cache / --ssd-policy took it)
        me = self.take(opts, "--mmap-experts")
        if me is not None:
            env["SAGUARO_DS4_MMAP_EXPERTS"] = str(me)
            way.append(f"--mmap-experts {me}: the family's setting - the CPU lane's experts read in place from "
                       f"the model's files (auto: where the RAM this process can get does not hold them), as the "
                       f"engine's flag took it")
        sc = self.take(opts, "--ssd-cache")
        if sc is not None:
            env["SAGUARO_DS4_SSD_CACHE"] = str(sc)
            way.append(f"--ssd-cache {sc}: the family's setting - the in-place experts kept whole in a RAM store "
                       f"of this size (a size in GB, auto, off), read past the page cache, as the engine's flag "
                       f"took it")
        sp = self.take(opts, "--ssd-policy")
        if sp is not None:
            env["SAGUARO_DS4_SSD_POLICY"] = str(sp)
            way.append(f"--ssd-policy {sp}: the family's setting - which expert of the RAM store gives way "
                       f"(lru: the least recently asked for, lfu: the lowest heat), as the engine's flag took it")
        updates = self.base(cfg, opts, way)
        # (ds4-layer-split-145 step 4: several cards are a layer split now, not a refusal - base() names them as
        # the host's devices and the family's describe_host cuts the split over them through exec's cost rule.)
        # (ds4-joined-144 item 4: drafting - the host does it, so it is translated, not refused.  The old program's
        # --dspark has three values (src/ds4/ds4_main.cpp:5406-5411): none (o.dspark false - not even loaded), off
        # (loaded, spec off - nothing drafts it), on (loaded and drafting).  The host loads its drafter with the
        # pack's env SAGUARO_DS4_HOST_DRAFT (models/ds4/ds4_pack.hpp's host_draft_on: the drafter's rings and
        # weights are planned with it) and offers drafts only with the config's "draft" above 0
        # (host_loop.cpp:175-177), so the three values map one to one: on -> the env and the window's width;
        # off -> the env alone (loaded, nothing offered); none -> neither.  The old program drafted across
        # --parallel's rows too (ds4_main.cpp:446), as the host does across its conversations.)
        if ds is not None:
            v = str(ds).lower()
            if v == "none":
                way.append("--dspark none: the host plans no drafter for this config: none run")
            else:
                env["SAGUARO_DS4_HOST_DRAFT"] = "1"
                if v == "off":
                    way.append("--dspark off: the host loads the drafter and offers nothing from it (the old "
                               "program's off: loaded, nothing drafts)")
                else:
                    updates["draft"] = DRAFT_WIDTH
                    way.append(f"--dspark on: the host drafts at the verify window's width (up to {DRAFT_WIDTH} of "
                               f"the {DRAFT_WIDTH + 1} tokens a window holds; its own policy weighs the width)")
        return updates, []


PORT = Ds4Port(
    family=FAMILY, inst_family="deepseek", program=PROGRAM, shown=SHOWN, carries=CARRIES, switch_name=SWITCH,
    exe_prefixes=("saguaro-ds4", "maya-ds4", "strata-ds4"),
    host_way=HOST_WAY, refused=REFUSED, refused_env=REFUSED_ENV, ignored_env=IGNORED_ENV)


def is_ds4(cfg: dict) -> bool:
    """Whether this config is a DeepSeek-V4.1-Flash one: its installer record, or the engine's name."""
    return PORT.is_cfg(cfg)


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    return PORT.switch(cfg)


def carries_ds4(exe) -> bool:
    """Whether this saguaro-model was built with the DeepSeek family (read from the file, nothing is started)."""
    return PORT.carries_exe(exe)


def wanted(cfg: dict) -> bool:
    """Whether the model host serves this saguaro-ds4 config."""
    return PORT.wanted(cfg, DEFAULT_HOST)


def served(cfg: dict, args) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-ds4 serves it although the model host is wanted - or "")."""
    return PORT.served(cfg, args, DEFAULT_HOST)


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/saguaro-ds4."""
    return PORT.host_exe(cfg)


def to_host(cfg: dict, args: list) -> dict:
    """The model-host config for a saguaro-ds4 config whose engine options are `args`; ValueError names what the
    host does not do."""
    return PORT.to_host(cfg, args)