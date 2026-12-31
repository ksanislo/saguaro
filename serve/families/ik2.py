"""serve/families/ik2.py - a saguaro-ik2 config served by the shared model host (saguaro-model) instead.

One switch, SAGUARO_IK2_HOST (in the config's "env", or in the shell): not set, saguaro-ik2 serves an Inkling 2 config
until the card tests pass (HOST_DEFAULT below - one constant flips it, docs/design/IK2-ON-HOST.md unit 9); 0: saguaro-ik2;
1: the model host or no start.  On a Mac and on Windows always saguaro-ik2.  to_host() gives the model-host config that
serve/model_host.py starts, from the same file saguaro-ik2 is started from: every engine option the config makes is
either the load's (the host reads the GGUF itself), the host's (a key of the model-host config), the host's own way
(a note beside it), or refused by name - never dropped in silence (serve/qfn_host.py is the pattern).  A layout the
host does not run yet (docs/design/IK2-ON-HOST.md's "What is refused, by name") falls back to saguaro-ik2 with one
log line, unless SAGUARO_IK2_HOST=1 asks for the host: then the refusal stands.

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import mmap
import os
import sys
from pathlib import Path

from serve import qfn_host

SWITCH = "SAGUARO_IK2_HOST"
HOST_DEFAULT = False            # (the plan's one constant: saguaro-ik2 stays the default until the card tests pass -
                                #  docs/design/IK2-ON-HOST.md unit 9; True flips an Inkling 2 config to the host)
PROGRAM = "saguaro-ik2"         # (the old engine: serve/server.py's one loop names it when the host does not serve)
SHOWN = "Inkling 2"             # (the load's line: "the model host ... serves this Inkling 2 config")

# the build stamp: app/model_host/families.hpp's ik2 row ({"ik2", ..., {"inkling2", "inkling2_loop"}}) compiles the
# literal into every GPU build's saguaro-model; serve/qfn_host.py reads the QFN line the same way
CARRIES = b"inkling2_loop"
WAY_BACK = f'{SWITCH}=0 (in the config\'s "env", or in the shell) starts this config on saguaro-ik2 instead'
_carries: dict = {}

# the host does these in its own way: option -> what stands there instead (a note at the start, never a silent drop)
HOST_WAY = {
    "--serve": "the host serves", "--serve-ik2": "the host serves",
    # (ik2-lane-145 step 2: the host runs the CPU lane now, but it sizes itself - the load's timing and the decode's
    #  size trial (SAGUARO_IK2_LANE_TUNE) - the way saguaro-ik2 does, its speed being the mark.  The engine's --threads
    #  sized its own pinned expert load and its SAGUARO_IK2_CPU pool (src/ik2/ik2_main.cu:14250, :12938), neither of
    #  which the host runs (the family loads the experts, the CPU-only path is refused); naming it as the lane's width
    #  would fix that width and drop the trial.  A fixed width is SAGUARO_IK2_LANE_THREADS', which goes as it is.)
    "--threads": "the host's CPU lane sizes itself (the load's timing, the decode's size trial); --threads was the "
                 "engine's own pinned-load / CPU-pool count, which the host does not run - a fixed lane width is "
                 "SAGUARO_IK2_LANE_THREADS'",
    "--cache-gb": "the host's plan sizes the expert cache (ik2_spec.hpp's placement)",
    "--eos": "the tokenizer's", "--image-token": "the tokenizer's", "--user-token": "the tokenizer's",
    "--kv-streaming": "the model host slides its own K/V window - the family's kv_global is the host's windowed part "
                      "(models/ik2/ik2_spec.hpp's Tier::both: the newest cells on the card, the older ones in pinned "
                      "RAM, the engine reading them through its staging pair, src/ik2/ik2_main.cu's stage_visit); the "
                      "engine's streaming ring is not run here, and the host's own rule sizes the window "
                      "(app/model_host/host_main.cpp's resolve_window) - this flag does not",
}

# read by saguaro-ik2's own serve loop / saved conversations alone: nothing here acts on them, so the start names
# the ones that are set (the host keeps its own conversations over the declared parts)
IGNORED_ENV = frozenset("SAGUARO_IK2_" + k for k in """SLOT_DAYS SLOT_GB SLOT_MIN SLOT_BG
 DRAFT_ADAPT DRAFT_ATTN DRAFT_BACKOFF DRAFT_BF16_COLS DRAFT_CONF DRAFT_COUPLE DRAFT_COUPLE_T DRAFT_CTX DRAFT_DECAY
 DRAFT_FILE DRAFT_FOLD DRAFT_FORCE DRAFT_GATE DRAFT_GPU DRAFT_GRAPH DRAFT_HEAD_TILES DRAFT_IDS DRAFT_KV DRAFT_LEARN
 DRAFT_MEASURE DRAFT_POLICY DRAFT_POS_DECAY DRAFT_PROBE DRAFT_PROBE_W DRAFT_Q8COLS DRAFT_REST DRAFT_SHORTLIST
 DRAFT_SNAP DRAFT_SNAP_RINGS DRAFT_START DRAFT_TIE DRAFT_TOKENS DRAFT_TRUST DRAFT_WIDTH
 KV_START LOOKUP LOOKUP_MATCH LOOKUP_WIDTH SNAP_MSG SNAP SNAPSHOT_COPY_THREADS""".split())

# answers or the layout would come out different without them: refused, never dropped (the two-GPU modes are unit 6's,
# and the CPU-only decode path is no card's - both outside what the host runs, docs/design/IK2-ON-HOST.md's "What is
# refused, by name").  The CPU lane's own settings are NOT here since ik2-lane-145: the host runs the lane (LANE_ENV
# below), so they go to the engine as they are - their old meaning - instead of being refused.
REFUSED_ENV = ("SAGUARO_IK2_EP", "SAGUARO_IK2_TP", "SAGUARO_IK2_CPU")

# (ik2-lane-145 step 2: the CPU lane's settings, translated with their old meaning - the engine reads them at its load
# (src/ik2/ik2_main.cu's lane_init and its SAGUARO_IK2_LANE* getenvs) exactly as it reads them in saguaro-ik2.  They
# ride in the config's "env" to the host process (serve/server.py's child_env), so the hosted load sees them.  The
# lane's width is SAGUARO_IK2_LANE_THREADS' (unset: the load's timing and the decode's size trial choose it, the way
# saguaro-ik2 does); --threads is not it (HOST_WAY above).)
LANE_ENV = ("SAGUARO_IK2_LANE", "SAGUARO_IK2_LANE_THREADS", "SAGUARO_IK2_LANE_ROWS", "SAGUARO_IK2_LANE_NUMA",
            "SAGUARO_IK2_LANE_TUNE")

KV_OK = ("", "f16", "fp16", "fp8", "e4m3")     # models/ik2/ik2_spec.hpp's kv_value_bytes: q4 is not on the host

DRAFT_WIDTH = 7              # (the host's drafting width: the verify window holds kWindowMax = 8 tokens with the
                             #  bonus, so 7 drafts - src/ik2/ik2_host.hpp's kWindowMax, models/ik2/ik2_model.cpp's
                             #  run_window bound, and both of the family's drafters' max_drafts)


def is_ik2(cfg: dict) -> bool:
    """Whether this config is an Inkling 2 one (the installer record's family, or the engine's own name)."""
    inst = cfg.get("installer") or {}
    if inst.get("family") == "ik2":
        return True
    exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return exe.startswith(("saguaro-ik2", "maya-ik2")) and not exe.startswith("saguaro-ik2-metal")


def switch(cfg: dict) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    v = str((cfg.get("env") or {}).get(SWITCH, os.environ.get(SWITCH, ""))).strip()
    if v not in ("0", "1"):   # (mmap / pinned: saguaro-ik2's older setting of this name, where the experts' copy lies)
        v = ""
    return v if v in ("", "1") else "0"


def carries_ik2(exe) -> bool:
    """Whether this saguaro-model was built with the Inkling 2 family (read from the file, nothing is started)."""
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
    """Whether the model host serves this Inkling 2 config."""
    if not is_ik2(cfg) or sys.platform == "darwin" or cfg.get("backend") in ("metal", "intel"):
        return False
    v = switch(cfg)
    if v:
        return v == "1"
    if not HOST_DEFAULT:                                  # (the default stays saguaro-ik2 until the card tests pass)
        return False
    if sys.platform == "win32" or cfg.get("backend", "cuda") not in ("cuda", "hip"):
        return False
    try:
        return carries_ik2(host_exe(cfg))
    except ValueError:                                    # (no saguaro-model here)
        return False


def served(cfg: dict, args) -> tuple[dict, str]:
    """(the config the server starts, why saguaro-ik2 serves it although the model host would - or "").  `args`:
    the engine options, or a function giving them.  A config the host does not serve goes to saguaro-ik2, unless
    SAGUARO_IK2_HOST=1 asks for the host: then ValueError.  The =1 where this install's saguaro-model does not
    carry the family (a build from before 1.4.5) is refused here in plain words - with
    the way back beside it (serve/server.py's ap.error) - rather than started to fail inside the engine ("no
    family 'ik2' is registered", app/model_host/host_main.cpp), the small-fixes2-144 item 5's rule the Port
    families (glm, ds4, hy4, mm3) already answer with."""
    if not wanted(cfg):
        return cfg, ""
    if switch(cfg) == "1":
        exe = host_exe(cfg)          # (ValueError: no saguaro-model here - plain, with the way back)
        if not carries_ik2(exe):
            raise ValueError(f"{SWITCH}=1 asks for the model host, but this install's saguaro-model "
                             f"({exe}) was not built with the ik2 family")
    try:
        return to_host(cfg, args() if callable(args) else args), ""
    except ValueError as e:
        if switch(cfg) == "1":
            raise
        return cfg, str(e)


def host_exe(cfg: dict) -> str:
    """saguaro-model of the same install: build/saguaro-model beside build/saguaro-ik2 ("host_exe" names another)."""
    if cfg.get("host_exe"):
        return str(cfg["host_exe"])
    exe = Path(str(cfg["exe"]))
    name = "saguaro-model.exe" if exe.suffix == ".exe" else "saguaro-model"
    for d in (exe.parent.parent, exe.parent):
        if (d / name).is_file():
            return str(d / name)
    raise ValueError(f"{SWITCH}=1 needs {name} in {exe.parent.parent} (run setup again, or name it as \"host_exe\")")


def _whole(opts: dict, key: str):
    v = opts.pop(key, None)
    if v is None or v == "auto":
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} {v}: a whole number is expected") from None


def _is_strata(path) -> bool:
    """Whether the GGUF is a Strata pack (its magic; read_geometry refuses those on the host path)."""
    try:
        with open(path, "rb") as f:
            return f.read(6) == b"STRATA"
    except OSError:
        return False


def to_host(cfg: dict, args: list) -> dict:
    """The model-host config for a saguaro-ik2 config whose engine options are `args`.  ValueError names what the
    host does not do (serve/served's fallback then says so in one line)."""
    opts = qfn_host.options(args)
    env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    var = lambda k: env.get(k, os.environ.get(k, "")).strip()  # noqa: E731
    on = lambda k: var(k) not in ("", "0")  # noqa: E731
    for k in REFUSED_ENV:
        if on(k):
            raise ValueError(f"{k} is not served by the model host yet: start with {SWITCH}=0")
    kv = var("SAGUARO_IK2_KV").lower()
    if kv not in KV_OK:
        raise ValueError(f"the model host keeps Inkling 2's K/V as f16 or fp8, this config asks for {kv} "
                         f"(SAGUARO_IK2_KV)")
    model = opts.pop("--model", None)
    if not isinstance(model, str) or not model:
        raise ValueError("the config's args have no --model: the model host reads the GGUF")
    if _is_strata(model):
        raise ValueError(f"{model} is a Strata pack: the host path reads Inkling 2 from a GGUF so far")
    for k in ("--dump", "--tokens", "--gen", "--check-sampling", "--kv-resident"):
        if k in opts:
            raise ValueError(f"{k} is not served by the model host yet: start with {SWITCH}=0")
    out = {k: v for k, v in cfg.items() if k != "args"}
    gpus, tp = _whole(opts, "--gpus"), _whole(opts, "--tp")
    if tp is not None and tp != 2:
        raise ValueError(f"--tp {tp}: the model host runs a pair as tensor parallel over two cards, and one card alone")
    n = gpus if gpus is not None else len(qfn_host.cards(cfg))
    if tp == 2 and n >= 4 and n % 2 == 0:
        # (inkling-copies-145 step 2: --tp 2 over 2n cards is n pairs, the way Glimmer's copies run - serve/
        #  host_copies.py starts one engine per group, each a tensor-parallel pair (tp2).  The two old configs
        #  (one card, one pair, no --tp) keep their shapes: below two pairs and without --tp, nothing changes.)
        out["copies"] = [[2 * k, 2 * k + 1] for k in range(n // 2)]
    elif tp == 2 and n > 2:
        raise ValueError(f"--tp 2 with {n} cards: the model host runs a pair as tensor parallel and the cards pair "
                         f"up - an odd count leaves a card over")
    elif n > 2:
        raise ValueError(f"--gpus {n}: the model host runs Inkling 2 on one or two cards")
    if tp == 1 and n == 2:
        raise ValueError("--tp 1 with two cards: the model host runs a pair as tensor parallel only")
    if tp == 2 and n == 1:
        raise ValueError("--tp 2 with one card: the model host's tensor parallel runs on a pair")
    # (ik2-kvstream-144 unit 5: --kv-streaming is translated, not refused - the host slides its own K/V window
    # (HOST_WAY's note; the family's kv_global is Tier::both, the engine reads the host rows through its staging
    # pair).  The window is one card's: the engine refuses --tp with --kv-streaming on (src/ik2/ik2_main.cu:12486)
    # and the hosted load refuses a window with a pair (ik2_host.hpp's load), so a pair runs without it - and so
    # does every copy (inkling-copies-145: the copies are separate engines, they never stream in lockstep, and a
    # pair's window is inkling-pair-window-145's, not this job's).)
    if opts.get("--kv-streaming") == "on" and (tp == 2 or n == 2):
        raise ValueError("--kv-streaming on is one card's: the model host's K/V window is one card's, and a pair "
                         "runs tensor parallel (the engine refuses --tp with --kv-streaming on); start with "
                         + SWITCH + "=0")
    notes = [f"{k}: {HOST_WAY[k]}" for k in sorted(opts) if k in HOST_WAY]
    # (ik2-lane-145 step 2: the CPU lane's settings go to the engine as they are (LANE_ENV's comment) - one note at
    #  the start naming the ones set, so a config that turns the lane on says so, never a silent pass-through)
    lane_set = [k for k in LANE_ENV if var(k) != ""]
    if lane_set:
        notes.append("the CPU lane: " + ", ".join(sorted(lane_set)) + " go to the engine as they are - the host runs "
                     "the lane (ik2-lane-145), its rows joining the shared step; its width is SAGUARO_IK2_LANE_THREADS' "
                     "or the size trial's, not --threads'")
    # (ik2-pictures-144 item 3: pictures - the config's "vision" entry becomes the host's tower, as QFN's does
    # (serve/qfn_host.py:319): mmproj + vision_exe are the host's --mmproj / --vision-exe (app/model_host/
    # host_main.cpp:847-851), the family's declaration carries the vision fact (models/ik2/ik2_spec.hpp's
    # describe) and the plan books the loan (host_main.cpp:492, D-031).  The encoder's "gpu" does not carry
    # over: the host's picture step decides per encode (R1's order - ik2_tower.hpp's place), and a card encode
    # that fails is read on the CPU for that request (the reader's own fallback, maya_vision.cpp:120).  The
    # server's picture step reads the geometry from the mmproj itself (serve/families/ik2_vision.py).)
    vision = cfg.get("vision")
    if isinstance(vision, dict) and vision:
        mmproj = vision.get("mmproj")
        if not isinstance(mmproj, str) or not mmproj:
            raise ValueError('the config\'s "vision" entry names no mmproj file: the host reads Inkling 2\'s '
                             "pictures with it (the encoder's own file, the config's \"vision\" entry)")
        if not str(vision.get("exe") or ""):
            raise ValueError('the config\'s "vision" entry names no encoder ("exe"): the host starts the '
                             "picture reader from it (vision-glm, tools/vision/)")
        out["mmproj"] = str(mmproj)
        out["vision_exe"] = str(vision["exe"])
        notes.append('"vision": the host reads the pictures with its own tower (the mmproj and the encoder '
                     "named here), not a resident encoder; the loan is booked in the plan")
    if gpus == 2 or tp == 2:
        out["layout"] = "tp2"
        notes.append("--gpus 2 / --tp 2: the host runs a pair as tensor parallel (tp2), not the old engine's split")
    if out.get("copies"):
        notes.append(f"--tp 2 with {n} cards: the host runs {len(out['copies'])} copies, each a tensor-parallel pair "
                     "(tp2), the way Glimmer's copies run (serve/host_copies.py)")
    # (ik2-joined item 4: drafting - the host does it, so it is translated, not refused.  The engine's --drafting
    # on/auto turns on the drafter and the prompt lookup; --draft alone names a drafter's GGUF and means drafting
    # on, and --drafting off clears the path (ik2_main.cu's load: drafting = draft_path.empty() ? off : on, then
    # off clears the path).  The host asks its drafters only with the config's "draft" above 0 (host_loop.cpp:174
    # -176) - off by default, which is this model's old-program default (its configs carry --drafting off) and
    # stays so: no key, no drafting.  The width is the verify window's: kWindowMax tokens with the bonus, so
    # kWindowMax - 1 = 7 drafts.  The engine's "auto" measures the drafter's width once on this PC; the host does
    # not measure - on is on at the window's width.)
    draft_path = opts.pop("--draft", None)
    drafting = opts.pop("--drafting", None)
    if draft_path is not None and not isinstance(draft_path, str):
        raise ValueError("--draft needs the drafter's GGUF path")
    if drafting is not None and (not isinstance(drafting, str) or drafting not in ("auto", "on", "off")):
        raise ValueError(f"--drafting {drafting}: auto, on or off (the old program dies on any other value too)")
    if drafting == "off":
        if draft_path is not None:
            notes.append("--draft dropped: --drafting off clears the drafter's path, as the old program does")
            draft_path = None
    elif drafting or draft_path is not None:   # (neither named: off, as the old program starts)
        out["draft"] = DRAFT_WIDTH
        if drafting == "auto":
            notes.append("--drafting auto: the host does not measure the drafter; drafting is on at the window's width")
        elif drafting == "on":
            notes.append(f"--drafting on: the host drafts at the verify window's width ({DRAFT_WIDTH} of the 8 tokens)")
        if draft_path is not None:
            if out.get("layout") == "tp2":
                notes.append(f"--draft {draft_path}: the pair serves the prompt lookup only - the drafter is one "
                             "card's, so the family names none on a pair")
            else:
                out["mtp_pack"] = draft_path
                notes.append(f"--draft {draft_path}: the host names it as the pack's mtp_pack")
    if "--spec" in opts:   # (QFN's drafting flag: no Inkling 2 program - old or host - knows it)
        raise ValueError("--spec is QFN's drafting flag: the Inkling 2 engine does not know it (the old program "
                         "dies on it too)")
    ctx = _whole(opts, "--max-context") or _whole(opts, "--ctx")
    par = _whole(opts, "--parallel")
    chunk = _whole(opts, "--chunk")   # (auto, or none: the host's 2048)
    left = [k for k in opts if k not in HOST_WAY and k not in ("--gpus", "--tp", "--max-context", "--ctx", "--parallel")]
    if left:
        raise ValueError(f"not served by the model host yet: {', '.join(sorted(left))} - start with {SWITCH}=0")
    out.update(engine="model-host", exe=host_exe(cfg), family="ik2", pack=model, devices=list(range(n)))
    if ctx:
        out["max_context"] = ctx
    if chunk:
        out["chunk"] = max(256, min(8192, chunk))
    par = par if par else cfg.get("parallel")   # (the args' --parallel, or the config's own "parallel")
    if par is None:
        out.pop("parallel", None)               # (two-chats-default-144: neither named one - the host's own
    else:                                       #  default decides: two chats where the plan has room, else one)
        out["parallel"] = int(par) or 1
    if out.get("parallel", 1) > 1 and "draft" in out:
        # (the old program turns drafting off with --parallel - a drafter's state is one conversation's; the host
        #  drafts across its rows instead, so the note says which of the two answers this config gets)
        notes.append(f"--parallel {out['parallel']}: the host drafts across its rows (the old program turned "
                     "drafting off there)")
    slot_dir = env.get("SAGUARO_IK2_SLOT_DIR") or os.environ.get("SAGUARO_IK2_SLOT_DIR")
    if slot_dir:
        out["session_dir"] = str(Path(str(slot_dir)) / "host")   # (the host's own files: the old engine's stay, unread)
        notes.append("SAGUARO_IK2_SLOT_DIR: the host keeps its conversations in a folder of its own beside them")
    out["env"] = env | {SWITCH: "1"}
    out["host_notes"] = notes or ["nothing: every setting went as it was"]
    out["host_ignored"] = sorted(k for k in IGNORED_ENV if var(k))
    return out