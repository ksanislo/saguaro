"""serve/families/ling.py - a saguaro-ling config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_LING_HOST (in the config's "env", or in the shell): not set, the model host serves on one or two
NVIDIA cards where this install's saguaro-model carries the Ling family, as SAGUARO_QFN_HOST's unset switch does, and
saguaro-ling elsewhere (AMD, more cards, a Mac, Windows); 0: saguaro-ling; 1: the model host or no start.  to_host() gives the
model-host config that serve/model_host.py starts, from the same file saguaro-ling is started from: every engine
option the config makes is either the host's (a key of the model-host config), the engine's own (an environment
variable ling::Model reads wherever it runs: LING_CAL_FILE, LING_PROFILE), the host's own way (the host plans it -
nothing to set, one line at the load), or refused by name.  Likewise the environment: the engine's own keys go
along unchanged (the elastic K/V and YaRN gates, the RAM tier's give-back), the old serve loop's are named as
without effect.  serve/qfn_host.py is the pattern; the Ling family's host side is models/ling over src/ling's
engine (docs/design/LING-ON-HOST.md).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import mmap
import os
import re
import sys
from pathlib import Path

SWITCH = "SAGUARO_LING_HOST"
DEFAULT_HOST = True         # (1.4.4: False would keep saguaro-ling the default everywhere)
HOST_CARDS = 2              # (measured on a T4, a pair of T4s and a P40; an RX 9070 XT writes at 36 to 59 tokens/s on
                            #  the host where saguaro-ling writes at 75, so AMD stays there until that is fixed)
DRAFT_MAX = 3               # (kWindow - 1: models/ling/ling_spec.hpp:44's window holds kWindow = 4 tokens a step, so
                            #  a row drafts at most 3; the host's scheduler caps cfg_.max_draft at the drafter's own
                            #  most - LingDrafter's is kWindow - 1 - and the plan books 1 + draft cells a row)
PROGRAM = "saguaro-ling"    # (the old engine: serve/server.py's one loop names it when the host does not serve)
SHOWN = "Ling-3.2-air"      # (the load's line: "the model host ... serves this Ling-3.2-air config")

# read by saguaro-ling's own serve loop and driver alone (src/ling/ling_main.cu:1206, :1458): the model host does not
# run that loop, so the start names the ones that are set instead of dropping them.  The engine's own environment
# keys keep their meaning on the model host and go along with the whole environment: SAGUARO_LING_ELASTIC_KV and
# SAGUARO_LING_YARN_ELASTIC (src/ling/ling_model.cu:1293, :1320 - the elastic gates, their defaults unchanged) and
# SAGUARO_LING_GIVE_BACK (src/ling/ling_model.cu:2797 - the RAM tier's give-back).
IGNORED_ENV = frozenset({"SAGUARO_LING_RESTORE_BG", "SAGUARO_LING_READ_PIECE"})

# the host does these in its own way: option -> what stands there instead (one line at the load, serve/server.py's
# "its own way:" - never dropped in silence).  The value-dependent ones are not here: to_host() reads their values -
# the drafting ones (--drafting, --spec-k, --mtp) become the host's "draft" (unit 4: the engine's MTP drafter is on
# the host now), --offload and --lookahead / --lookup are taken or refused by name.
HOST_WAY = {
    "--serve": "the host serves",
    "--prefill": "the host's plan prices the prompt chunk from the card's room at its load",
    "--prefill-chunk": "the host's plan prices the prompt chunk from the card's room at its load",
    "--reserve-gb": "the host's plan prices the card's room at its load (the family books its late allocations)",
    "--pin-ram-gib": "the host's plan prices the pinned RAM at its load",
    "--no-ep": "the host runs no EP prefill relay",
    "--no-auto-sort-gpus": "the host's plan's cards, in its order",
    "--no-direct": "buffered SSD reads, as the host runs them",
    "--temp": "each request's sampling, as the server sends it (the engine's serve loop reads no command line one)",
    "--top-k": "each request's sampling, as the server sends it",
    "--top-p": "each request's sampling, as the server sends it",
    "--seed": "each request's sampling, as the server sends it",
    "--print-text": "the server's protocol answers; the engine's serve loop prints no text",
    "--no-stop": "the host stops on the stops it is given per request (the model's own end ids)",
}

# refused by name: the host has no part of it, or running it would change what a request does
REFUSED = {
    "--mmi1": "a one-shot flag; the server's requests carry their own pictures",
    "--image": "a one-shot flag; the server's requests carry their own pictures",
    "--vision-dump-emb": "a debug flag; the host's tower runs inside it and dumps no embeddings",
    "--tp": "tensor parallel is not on the model host (saguaro-ling --tp serves it)",
    "--layer-split": "a hand layer split is not on the model host (its split is the family's even one)",
    "--expert-vram-gib": "the model host's plan sizes the experts' pool from the card's room",
    "--cpu-threads": "the host's engine takes the PC's cores for its lane",
    "--mix-k-gpu": "the host's split is the engine's measured one at its load",
    "--prefill-block": "the host's plan prices the prompt blocks at its load",
    "--recalibrate": "the host reads the calibration file as given",
    "--repeatable": "the model host's answers are not repeatable across splits yet",
    "--lane-parity": "the model host's answers are not lane-parity yet",
    "--no-promo": "the host's engine runs its own promotions",
    "--auto-sort-gpus": "the host's plan's cards, in its order",
    "--direct": "buffered SSD reads, as the host runs them",
    "--ep": "the host runs no EP prefill relay",
    "--prompt-ids": "a one-shot flag; the server's requests carry their own prompts",
    "--prompt": "a one-shot flag; the server's requests carry their own prompts",
    "--tokenize-bin": "a one-shot flag; the server tokenizes with the model's own tokenizer",
    "--n-predict": "a one-shot flag; the server's requests carry their own max_new",
    "--profile-out": "the host does not save an expert profile",
    "--bench-lane": "a bench flag; the host serves requests",
    "--dump-decode-logits": "a bench flag; the host serves requests",
}

CARRIES = b"saguaro-model: carries the Ling family"   # (app/model_host/main.cpp: in a build with SAGUARO_HOST_LING=ON)
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on saguaro-ling instead'
_carries: dict = {}


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    v = str((cfg.get("env") or {}).get(SWITCH, os.environ.get(SWITCH, ""))).strip()
    return v if v in ("", "1") else "0"


def is_ling(cfg: dict) -> bool:
    """Whether this config is a Ling-3.2-air one: its installer record, or the engine's name."""
    if (cfg.get("installer") or {}).get("family") == "ling":
        return True
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return exe.startswith(("saguaro-ling", "maya-ling"))


def carries_ling(exe) -> bool:
    """Whether this saguaro-model was built with the Ling family (read from the file, nothing is started)."""
    try:
        st = os.stat(exe)
        key = (str(exe), st.st_mtime_ns, st.st_size)
        if key not in _carries:
            with open(exe, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                _carries[key] = m.find(CARRIES) >= 0
        return _carries[key]
    except (OSError, ValueError):
        return False


def wanted(cfg: dict) -> bool:
    """Whether the model host serves this saguaro-ling config."""
    if not is_ling(cfg):
        return False
    if sys.platform == "darwin" or cfg.get("backend") == "metal":
        return False
    v = switch(cfg)
    if v:
        return v == "1"
    if not DEFAULT_HOST:
        return False
    if sys.platform == "win32" or cfg.get("backend", "cuda") != "cuda":
        return False
    try:
        if len(cards(cfg)) > HOST_CARDS:
            return False
        return carries_ling(host_exe(cfg))
    except ValueError:                     # (no saguaro-model here)
        return False


def served(cfg: dict, args) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-ling serves it although the model host is wanted - or "").  `args`:
    the engine options, or a function giving them.  A config the host does not serve goes to saguaro-ling, unless
    SAGUARO_LING_HOST=1 asks for the host: then ValueError.  The =1 where this install's saguaro-model does not
    carry the family (a 1.4.3 host, or one built without -DSAGUARO_HOST_LING=ON) is refused here in plain words -
    with the way back beside it (serve/server.py's ap.error) - rather than started to fail inside the engine
    ("no family 'ling' is registered", app/model_host/host_main.cpp), the small-fixes2-144 item 5's rule the
    Port families (glm, ds4, hy4, mm3) already answer with."""
    if not wanted(cfg):
        return cfg, ""
    if switch(cfg) == "1":
        exe = host_exe(cfg)          # (ValueError: no saguaro-model here - plain, with the way back)
        if not carries_ling(exe):
            raise ValueError(f"{SWITCH}=1 asks for the model host, but this install's saguaro-model "
                             f"({exe}) was not built with the ling family")
    try:
        return to_host(cfg, args() if callable(args) else args), ""
    except ValueError as e:
        if switch(cfg) == "1":
            raise
        return cfg, str(e)


def cards(cfg: dict) -> list:
    """The config's "gpu" as a list: 2, "0,2" or [0, 2]; without one, empty (the engine's own card 0)."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x)) for x in items if str(x).strip()]


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/saguaro-ling ("host_exe" names another)."""
    if cfg.get("host_exe"):
        return str(cfg["host_exe"])
    exe = Path(str(cfg["exe"]))
    name = "saguaro-model.exe" if exe.suffix == ".exe" else "saguaro-model"
    for d in (exe.parent, exe.parent.parent):
        if (d / name).is_file():
            return str(d / name)
    raise ValueError(f"{SWITCH}=1 needs {name} in {exe.parent} (run setup again, or name it as \"host_exe\")")


def options(args: list) -> dict:
    """--name -> its value (True: none); the engine's short spellings (-m) ride too.  A flag repeated in the args
    keeps its LAST value at its LAST position, so a consumer reading the dict in order sees what the engine's
    sequential parse ends at (REVIEW-RESULT-ling-joined-144 N2: folding a repeat into its FIRST position made
    `--spec-k 2 --drafting off --spec-k 3` translate to draft 0, where the old engine ends at 3)."""
    out, i = {}, 0
    args = [str(a) for a in args]
    while i < len(args):
        k = args[i]
        i += 1
        if not (k.startswith("--") or (len(k) == 2 and k.startswith("-"))):
            raise ValueError(f"the config's args hold {k!r} where an option is expected")
        if k in out:
            del out[k]           # (a repeat rides at its last position with its last value: the engine's parse
        out[k] = True            #  takes the last, so consumers in dict order see the same ending)
        if i < len(args) and not re.match(r"-{1,2}[a-zA-Z]", args[i]):
            out[k] = args[i]
            i += 1
    return out


def _whole(key: str, v):
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} {v}: a whole number is expected") from None


def to_host(cfg: dict, args: list) -> dict:
    """The model-host config for a saguaro-ling config whose engine options are `args`; ValueError names what the
    host does not do."""
    opts = options(args)
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    way: list[str] = []

    def take(*names):
        """The value of the last of `names` the args carry (the engine's parse takes the last), popped."""
        got = None
        for k in [k for k in opts if k in names]:       # (the args' own order)
            got = opts.pop(k)
        if got is True:
            raise ValueError(f"the config's args carry {names[-1]} without its value")
        return got

    pack = take("--gguf", "--model", "-m")
    if not isinstance(pack, str) or not pack:
        raise ValueError("the config's args have no --gguf: the model host reads the GGUF")
    ctx = take("--ctx", "--max-context")
    ctx = _whole("--max-context", ctx) if ctx is not None else None
    kv = opts.pop("--kv", None)
    if isinstance(kv, str):
        kv = kv.lower()
        if kv in ("fp16", "f16"):
            kv = "f16"
        elif kv != "q8":
            raise ValueError(f"the model host keeps Ling's K/V as f16 or q8, this config asks for {kv} (--kv)")
    n = take("--gpus", "--device")
    if isinstance(n, str):
        n = len([x for x in n.split(",") if x.strip()])
    elif n is None:
        n = len(cards(cfg)) or 1
    par = take("--parallel")
    par = _whole("--parallel", par) if isinstance(par, str) else None   # (None: two-chats-default-144 - the
    # host's own default decides: two chats where the plan has room for two at the full context, else one)

    # the flags the host does in its own way, whatever their value
    for k in HOST_WAY:
        if opts.pop(k, None) is not None:
            way.append(f"{k}: {HOST_WAY[k]}")
    # the value-dependent ones: the host runs the "off" reading, refuses the rest by name
    off = opts.pop("--offload", None)
    if off is not None:
        if str(off).lower() == "auto":
            way.append("--offload auto: the host's engine measures the split at its load")
        else:
            raise ValueError(f"--offload {off} is not served by the model host: its engine measures the split at its "
                             f"load - start with {SWITCH}=0")
    # (ports-hip-paths-144 step 2: --ram-cap-gib is the setup's answer to the RAM question (saguaro.py's
    # ling_ram_question) and the old engine's cap on its RAM expert tier (src/ling/ling_main.cu:2909,
    # ling_model.cu:2246 - the experts past it are read from the SSD).  It has a key on the host now:
    # "expert_ram_gib" (host_main.cpp's --expert-ram-gib caps the family's ask - host_plan.hpp's cap_expert_ram -
    # the plan grants what the room leaves, and models/ling/ling_host.cu:170 hands the grant to the engine as its
    # ram_cap_gib, the rest read from the drive as the old engine's cap does).  The grant is min(cap, the room):
    # a cap above the room takes the room, never more than the cap.)
    ram_cap = opts.pop("--ram-cap-gib", None)
    ram_cap_gib = None
    if ram_cap is not None:
        if ram_cap is True:
            raise ValueError("the config's args carry --ram-cap-gib without its value")
        try:
            ram_cap_gib = float(ram_cap)
        except (TypeError, ValueError):
            raise ValueError(f"--ram-cap-gib {ram_cap}: a number of GiB is expected") from None
        if ram_cap_gib < 0:
            raise ValueError(f"--ram-cap-gib {ram_cap}: the cap is not negative")
        way.append(f"--ram-cap-gib {ram_cap}: the host's plan sizes the experts' RAM store and the cap has a key there "
                   f"(\"expert_ram_gib\"): the store asks for at most {ram_cap_gib:g} GiB, the plan grants what the room "
                   f"leaves - never more than the cap - and the experts past it are read from the drive, as the old "
                   f"engine's cap does")
    # (unit 4: the engine's MTP drafter is on the model host now (models/ling/ling_draft.hpp).  --lookahead and
    # --lookup are the old program's lookup (suffix) drafter, which Ling's host family does not carry - its drafter
    # is the MTP block only - so "on" is still refused by name and "off" a no-op said.)
    for k in ("--lookahead", "--lookup"):
        v = opts.pop(k, None)
        if v is not None:
            if str(v).lower() in ("off", "0"):
                way.append(f"{k} off: the model host runs no Ling lookup drafts (the MTP block is the only drafter)")
            else:
                raise ValueError(f"{k} {v} is not served by the model host: it runs no Ling lookup drafts - start "
                                 f"with {SWITCH}=0")
    # (--drafting and --spec-k are the old program's two spellings of one setting; the last in the args wins, as the
    # engine's parse takes the last.  The host's "draft": 0 offers none and a number its window clamps to kWindow - 1;
    # a value <= 0 is drafting OFF outright - the scheduler's gate reads > 0 (runtime/sched/src/host_loop.cpp's
    # max_draft > 0 ? m_.drafter() : nullptr) - so the old program's "drafts by the engine's own window" (-1 in
    # src/ling/ling_drafting.hpp, --spec-k auto, --drafting auto/on/mtp/1) maps to the family's ceiling DRAFT_MAX:
    # the loop caps the width at the drafter's own most and the plan books 1 + draft cells a row, so 3 matches the
    # engine's window exactly and the load line stays true.  The width is fixed at that number - Ling's drafter does
    # not weigh it per step (LingDrafter::width_by_cost() false, models/ling/ling_draft.hpp) - and the notes say what
    # the host really does (the load-line honesty rule behind fd366b1122).  With neither flag the host's own default
    # (0, none) stands: the old program's default for this model, which serve/models.py's ling_draft_of also reads as
    # "none".)
    draft = None
    for k in [k for k in opts if k in ("--drafting", "--spec-k")]:   # (the args' own order)
        v = opts.pop(k)
        if v is True:
            raise ValueError(f"the config's args carry {k} without its value")
        if k == "--spec-k":
            if str(v) == "auto":
                draft = DRAFT_MAX
                way.append(f"--spec-k auto: the MTP block drafts at the family's ceiling - up to {DRAFT_MAX} drafts a "
                           f"row, {DRAFT_MAX + 1} tokens at most a step; the host runs no one-start measurement and "
                           "the width is fixed, it does not follow acceptance per step")
            else:
                n = _whole("--spec-k", v)
                # (clamped as the old program clamped at parse - src/ling/ling_main.cu's max(0, min(kMaxWin - 1,
                # atoi)) - because the host's plan books 1 + draft cells a row (host_main.cpp:588) while the loop
                # caps the width at 3: an unclamped --spec-k 512 would book 513 cells for 3 drafts)
                draft = min(n, DRAFT_MAX) if n > 0 else 0
                if draft == 0:
                    way.append(f"--spec-k {n}: the host offers none")
                elif n > DRAFT_MAX:
                    way.append(f"--spec-k {n}: the host offers up to {draft} drafts a row - its window clamps {n} "
                               "to the family's ceiling")
                else:
                    way.append(f"--spec-k {n}: the host offers up to {draft} drafts a row, its window clamping the "
                               "width")
        else:   # --drafting
            d = str(v).lower()
            if d in ("off", "none", "0"):
                draft = 0
                way.append("--drafting off: no drafts run (the host's draft is 0)")
            elif d in ("auto", "on", "mtp", "1"):
                draft = DRAFT_MAX
                measure = (" the host runs no one-start measurement and" if d == "auto" else "")
                way.append(f"--drafting {d}: the MTP block drafts at the family's ceiling - up to {DRAFT_MAX} drafts "
                           f"a row, {DRAFT_MAX + 1} tokens at most a step;{measure} the width is fixed, it does not "
                           "follow acceptance per step")
            else:
                raise ValueError(f"--drafting {v} is not a value the engine takes (off, none, 0, auto, on, mtp, 1)")
    # (--mtp loads the MTP block - which the host loads by default where the pack carries it and the head card has
    # room - so there is nothing to set; on its own the old program drafts nothing with it (its spec-k stays 0), and
    # the host's default (0) keeps that.  --mtp-check verifies the block at the start, which the host does not do;
    # --draft-floor / --draft-cum cut the old draft chain by confidence - the host has no part of that for Ling: its
    # draft width is fixed (LingDrafter::width_by_cost() false), nothing weighs it per step.  Each is said, not
    # dropped.)
    if opts.pop("--mtp", None) is not None:
        way.append("--mtp: the host loads the MTP block by default where the pack carries it; --drafting / --spec-k "
                   "choose the drafts (on its own the old program drafts nothing with it)")
    if opts.pop("--mtp-check", None) is not None:
        way.append("--mtp-check: the host loads the MTP block but runs no start-up block check")
    for k in ("--draft-floor", "--draft-cum"):
        v = opts.pop(k, None)
        if v is not None:
            way.append(f"{k} {v}: the host runs a fixed draft width for Ling - no confidence cut has a part there")

    # the engine's own environment: the calibration file and the expert profile it reads wherever it runs
    cal = take("--cal-file")
    if isinstance(cal, str) and cal:
        env["LING_CAL_FILE"] = cal
    prof = take("--profile")
    if isinstance(prof, str) and prof:
        env["LING_PROFILE"] = prof
    if opts.pop("--no-profile", None) is not None:
        env["LING_PROFILE"] = ""           # (the engine reads it: an empty path loads no profile)

    # (step 4: the old saved conversations are dropped, said in one plain line - saves are a cache, D-060.  The line
    #  stands for every start on the host: the host never reads a .lingrp, named or beside the model)
    rest = take("--restore-dir")
    rest_mb = opts.pop("--restore-dir-max-mb", None)
    where = rest if isinstance(rest, str) and rest else "beside the model"
    notes = [f"the engine's restore points under {where} are not read on the model host (saves are a cache, "
             "D-060); it keeps its own conversation store"]
    if rest_mb is not None:
        notes[0] += f" (--restore-dir-max-mb {rest_mb} rides with them)"

    # the picture tower: --mmproj names the file the host loads Ling's tower from (its clip.vision.* geometry and
    # weights); --vision off turns pictures off (the old program's --vision off clears the mmproj path too,
    # src/ling/ling_main.cu:2905).  No --mmproj, or --vision off: this start serves no pictures.
    mmproj = take("--mmproj")
    vision = opts.pop("--vision", None)
    if vision is not None:
        if vision is True:
            raise ValueError("the config's args carry --vision without its value")
        if str(vision).lower() in ("off", "0"):
            mmproj = None
            way.append("--vision off: the model host serves no Ling pictures")
        else:
            raise ValueError(f"--vision {vision} is not served by the model host: it serves pictures or none "
                             f"(--vision off) - start with {SWITCH}=0")

    if opts:
        named = "; ".join(f"{k} ({REFUSED[k]})" if k in REFUSED else k for k in sorted(opts))
        raise ValueError(f"not served by the model host yet: {named} - start with {SWITCH}=0")

    out = {k: v for k, v in cfg.items() if k not in ("args", "user_args")}
    out.update(engine="model-host", exe=host_exe(cfg), family="ling", pack=pack,
               devices=list(range(int(n))))
    if par is not None:
        out["parallel"] = int(par)
    if ctx is not None:
        out["max_context"] = ctx
    if isinstance(kv, str):
        out["kv"] = kv
    if ram_cap_gib is not None:   # (ports-hip-paths-144 step 2: --ram-cap-gib -> the host's expert RAM cap)
        out["expert_ram_gib"] = ram_cap_gib
    if draft is not None:   # (unit 4: --drafting / --spec-k -> the host's "draft"; absent: the host's own default)
        out["draft"] = draft
    if isinstance(mmproj, str) and mmproj:
        out["mmproj"] = mmproj           # (the host loads Ling's tower from it; model_host.py passes --mmproj)
    out["session_dir"] = str(cfg.get("session_dir") or (Path(pack).parent / "saguaro-ling" / "host"))
    out["env"] = dict(env, **{SWITCH: "1"})
    out["host_notes"] = sorted(way) + notes
    var = lambda k: str(env.get(k, os.environ.get(k, ""))).strip()  # noqa: E731
    out["host_ignored"] = sorted(k for k in IGNORED_ENV if var(k))
    return out