"""serve/model_host.py - the server's driver for `saguaro-model`, the generic model host (PLAN-migration P4 item 3 /
MU-6; ref/ARCH-saguaro.md section 1's wire 3): a family with a Model (include/saguaro/model/model.hpp) served by
the host, over serve/engine_client.py's frame mode.

The engine protocol the Service drives (generate(ids, max_new, sampling, cancel) yielding token ids and None
heartbeats; `multi`, `max_context`, `last`, `info`) on top of the host's batch protocol - QFN's (wire/schema.toml):
every request is a bgen the HOST places (D-003), answered by bplace with its slot handle; the slot's frames
(batch_token, bq/bwait, brp, bra, bre, bdone) come back on that slot's queue.  A request that leaves early sends
bstop and drains to its bdone before the slot's queue is used again (QE's "STOP + drain to this slice's DONE").

A config selects it with "engine": "model-host" (or an exe named saguaro-model*); "family", "pack", "devices",
"numa", "p2p", "layout", "parallel", "max_context", "draft", "chunk", "session_dir", "resident", "keep", "save_delay",
"kv_window", "prompt_cache_root", "decode_share", "session_keep_free_gb", "mtp_pack", "expert_ram_gib" become the host's flags.
"root_doc" (off by default): a request's named shared-document cut - sampling's `_root_doc`, sent as the
bgen k=v `root_doc` - is kept as a shared opening (docs/research/SHARED-OPENINGS.md). "copies": several engines
(serve/host_copies.py; "copies_move" there: off, and not to be turned on yet).
"tokenizer": "bytes" serves a pack without a tokenizer (the test packs): ByteIdTokenizer below.
"tokenizer": "gguf" builds it from the pack itself (tokenizer.ggml.* + tokenizer.chat_template): gguf_tokenizer_dir
writes tools/strata_tokenizer.py's tokenizer/ folder once into the server's var folder, keyed by the pack's content
sample, and the server reads that as any pack's tokenizer folder.  "tokenizer": "<dir>" names a folder as before.
"kv_window" (the VRAM window of the K/V, in cells; --kv-window) keeps the newest cells on the cards and the rest in
the host tier, so a 1M context costs VRAM only for what a conversation uses (QFN's --kv-resident).
"""
from __future__ import annotations

import itertools
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from config_values import is_model_host, seen_devices, set_flag  # noqa: E402
from serve import logctx, logit_bias as bias_api  # noqa: E402
from serve import turbo_live  # noqa: E402
from serve.engine_client import EngineClient, EngineGone, _read_frame  # noqa: E402
from serve.logprobs import LpToken, logprobs_asked, parse_lp  # noqa: E402

__all__ = ["ModelHostEngine", "ByteIdTokenizer", "host_args", "is_model_host", "seen_devices", "gguf_tokenizer_dir"]

MAX_SLOTS = 256
# the engine's penalty window cap (docs/SETTINGS.md): a request's penalty_last_n of -1 - llama.cpp's "the whole
# context" - asks for this, and the host clamps anything above it down to it (admission_parse.hpp's kPenaltyWindowCap)
PENALTY_WINDOW_MAX = 4096
MEMORY_END = ("(The answer was stopped here: no memory for its context to grow for 120 s, and nothing left that could "
              "give some. The conversation is kept - ask it to continue.)")
# PLAN-turn-reuse-families-144: the families whose chat template keeps an earlier turn's reasoning in the next
# prompt (Qwen's is the reference, tools/qwen4/chat_template.jinja's preserve_thinking) - a reply that comes back
# without its thinking is not read again (serve/qfn_engine.py's TurnReuse, as for qfn since c648f3bfb1).  GLM's
# (serve/glm5_chat_template.jinja: clear_thinking false's default renders a past turn's reasoning), Ling's
# (tools/ling/chat_template.jinja: preserve_thinking true's default), NemoChonk's (tools/mistral5/chat_template.
# jinja: [THINK] ... [/THINK] ahead of the turn), Inkling 2's (tools/ik2/chat_template.jinja: <|content_thinking|>
# segment), MiniMax-M3.1's (tools/mm3/chat_template.jinja: every assistant turn's thinking) and Glimmer's
# (tools/glimmer/chat_template.jinja: the to=self message) templates render the reasoning they are given, so the
# engine's own tokens are always the right ones to put back.  DeepSeek (serve/ds41_encoding.py's drop_thinking -
# its own serving drops an earlier turn's reasoning at the next user turn) and Hy4-flash (its template:
# preserved_thinking false without tools) expect the thinking gone, so the splice would put it back where the
# model expects it gone - REPORT-turn-reuse-families-144.md's table asks the manager.
TURN_REUSE_FAMILIES = frozenset({"qfn", "glm", "ling", "mm3", "ik2", "nemochonk", "glimmer"})


def host_args(cfg: dict) -> list[str]:
    """The host's command line from a config."""
    args = [str(cfg["exe"]), "--serve", "--pack", str(cfg["pack"])]
    if cfg.get("family"):
        args += ["--family", str(cfg["family"])]
    if cfg.get("mtp_pack"):            # the release's separate MTP GGUF (absent: mtp-<pack name> beside the pack)
        args += ["--mtp", str(cfg["mtp_pack"])]
    if cfg.get("mmproj"):              # the vision tower's mmproj (absent: the family serves no pictures)
        args += ["--mmproj", str(cfg["mmproj"])]
    if cfg.get("vision_exe"):          # the vision program's path (gl-pictures-141: Glimmer's tower drives it;
        args += ["--vision-exe", str(cfg["vision_exe"])]   # absent: a family whose tower is in the host)
    devs = seen_devices(cfg)
    if devs is not None:
        args += ["--devices", ",".join(str(d) for d in (devs if isinstance(devs, list) else [devs]))]
    numa = cfg.get("numa")             # the cards' NUMA nodes, one per device (absent: the host's probe)
    if numa is not None:
        args += ["--numa", ",".join(str(n) for n in (numa if isinstance(numa, list) else [numa]))]
    p2p = cfg.get("p2p")               # the P2P pairs [[0, 1], [2, 3]] ([] = none; absent: the host's probe)
    if p2p is not None:
        args += ["--p2p", ",".join(f"{int(a)}-{int(b)}" for a, b in p2p) or "none"]
    if cfg.get("layout"):              # the family's layout row, or "exec" (absent: the family's default)
        args += ["--layout", str(cfg["layout"])]
    for key, flag in (("parallel", "--parallel"), ("max_context", "--max-context"), ("draft", "--draft"),
                      ("chunk", "--chunk"), ("cells", "--cells"), ("session_dir", "--session-dir"),
                      ("resident", "--resident"), ("keep", "--keep"), ("save_delay", "--save-delay"), ("idle_give_s", "--idle-give"),
                      ("kv_window", "--kv-window"), ("prompt_cache_root", "--prompt-cache-root"),
                      ("decode_share", "--decode-share"), ("session_keep_free_gb", "--session-keep-free-gb"),
                      ("session_gib", "--session-gib"), ("session_old", "--session-old"), ("session_old_days", "--session-old-days"),
                      ("save_min_tokens", "--save-min-tokens"), ("write_budget_gib", "--write-budget-gib"), ("session_append", "--session-append"),
                      ("pick", "--pick"), ("kv", "--kv"), ("expert_ram_gib", "--expert-ram-gib")):
        if cfg.get(key) is not None:
            args += [flag, str(cfg[key])]
    if int(cfg.get("copy_count") or 1) > 1:   # (one of several engines of this model here: serve/host_copies.py)
        args += ["--copies", str(int(cfg["copy_count"]))]
    if cfg.get("draft_fixed"):         # every step verifies all drafts (absent: the width follows acceptance and cost)
        args.append("--draft-fixed")
    if cfg.get("save_quiet"):
        args.append("--save-quiet")
    if cfg.get("exit_save") is False:
        args.append("--no-exit-save")
    if cfg.get("root_doc"):            # a request's named shared-document cut is a root (absent: off)
        args.append("--root-doc")
    return args


NEW_FLAGS = {"--root-token": 1, "--prompt-cache-root": 1, "--decode-share": 1, "--session-keep-free-gb": 1, "--pick": 1,
             "--kv": 1, "--idle-give": 1, "--session-gib": 1, "--session-old": 1, "--session-old-days": 1,
             "--save-min-tokens": 1, "--write-budget-gib": 1, "--session-append": 1, "--save-quiet": 0, "--no-exit-save": 0,
             "--draft-fixed": 0, "--root-doc": 0, "--vision-exe": 1, "--expert-ram-gib": 1}   # (flags since 1.4.1 -> how many values)


def known_args(args: list[str], env=None) -> list[str]:
    """args without the new flags an older host does not know: --update keeps the engine from before when the new one
    does not build, and a host ends at an argument it does not know.  Asked once a start, only when one is there."""
    if not any(a in NEW_FLAGS for a in args):
        return args
    try:
        said = subprocess.run([args[0], "--help"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
                              env=env, errors="replace")
        text = said.stdout + said.stderr
    except (OSError, subprocess.TimeoutExpired):
        return args
    if "usage: saguaro-model" not in text:
        return args
    out, i, left = [], 0, []
    while i < len(args):
        n = NEW_FLAGS.get(args[i])
        if n is not None and args[i] not in text:
            left.append(args[i])
            i += 1 + n
            continue
        out.append(args[i])
        i += 1
    if left:
        print(f"[saguaro] the model host is an older build: started without {', '.join(left)} (update it: "
              "./saguaro.sh --update)", flush=True)
    return out


def _pack_sample(path: Path) -> str:
    """A pack file's content key: its size and a hash of its whole GGUF metadata block (the header and every key up to
    the tensor table's end - the tokenizer's tokens, merges and template are all in it, past any first MiB: F10),
    and of its last MiB."""
    import hashlib
    from gguf_reader import GGUFFile
    size = path.stat().st_size
    end = GGUFFile(path).header_end
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        left = end
        while left > 0:
            b = f.read(min(left, 16 << 20))
            if not b:
                break
            h.update(b)
            left -= len(b)
        if size > end + (1 << 20):
            f.seek(size - (1 << 20))
            h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def gguf_tokenizer_dir(pack, var_dir) -> Path:
    """The pack's tokenizer folder built from the GGUF itself ("tokenizer": "gguf"): tools/strata_tokenizer.py's
    extract() (vocab.json, merges.txt, token_type.json, tokenizer.json with the pre-tokenizer, the GGUF's
    chat_template.jinja) written once under <var_dir>/tokenizers/<pack stem>-<content key>/tokenizer, then reused.
    Two starts at once each extract into their own temporary folder and rename it into place; the folder in place is
    only ever a finished one (a rename), so the second's rename fails onto it and that start uses it (F9)."""
    pack = Path(pack)
    out = Path(var_dir) / "tokenizers" / f"{pack.stem}-{_pack_sample(pack)}"
    tdir = out / "tokenizer"
    if (tdir / "vocab.json").is_file() and (tdir / "tokenizer.json").is_file():
        return tdir
    import shutil
    import strata_tokenizer as ST
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        ST.extract(str(pack), str(tmp))
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(tmp, out)   # (fails onto a folder another start put there first)
        except OSError:
            if not (tdir / "vocab.json").is_file():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return tdir


class ByteIdTokenizer:
    """One id per UTF-8 byte INSIDE a small vocabulary: the specials take the ids 248.. (bytes that never occur in
    UTF-8), so a 256-entry test vocabulary serves a chat.  The pack's own tokenizer replaces it for a real model."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    BASE = 248
    special_tokens = {s: 248 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": BASE + 1}

    def encode(self, text, parse_special=False, plain=()):
        if not parse_special:
            return list(text.encode("utf-8"))
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if text.startswith(s, i) and not any(a <= i < b for a, b in plain):
                    out.append(self.BASE + k)
                    i += len(s)
                    break
            else:
                j = i
                while j < len(text) and text[j] != "<":
                    j += 1
                j = max(j, i + 1)
                out.extend(text[i:j].encode("utf-8"))
                i = j
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            t = int(t)
            raw += self.SPECIALS[t - self.BASE].encode() if self.BASE <= t < self.BASE + len(self.SPECIALS) \
                else bytes([t & 0xFF])
        return raw.decode("utf-8", errors=errors)


def _sampling_kv(sampling: dict, stop_ids) -> dict:
    """The request's sampling as the bgen's kv (QE's sampling_keys names); no temperature = greedy."""
    kv = {}
    n_top = logprobs_asked(sampling)
    if n_top is not None:
        # (host-logprobs-142: the request asks - the host writes each token's logprob row (blp) before its
        #  batch_token; 0..20 as logprobs_of validated, the host clamps to what it reports)
        kv["logprobs"] = n_top
    t = sampling.get("temperature")
    if isinstance(t, (int, float)) and float(t) > 0.0:
        kv["temperature"] = float(t)
        for k in ("top_p", "min_p"):
            v = sampling.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                kv[k] = float(v)
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            kv["top_k"] = tk if 1 <= tk <= 64 else 64
    pens = {"repetition_penalty": "penalty_repeat", "frequency_penalty": "penalty_freq",
            "presence_penalty": "penalty_present"}
    # penalty_last_n=0 is llama.cpp's "no penalties at all" (docs/SETTINGS.md's Repetition penalties), and the line
    # driver sends no penalty key for it (StrataEngine.penalty_keys, serve/server.py): this table sends none either,
    # so the same request gets the same answer on the host as on the engine (ling-server-144 step 2)
    n0 = sampling.get("penalty_last_n")
    no_pen = isinstance(n0, int) and not isinstance(n0, bool) and n0 == 0
    on = False
    if not no_pen:
        for k, w in pens.items():
            v = sampling.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != (1.0 if k == "repetition_penalty" else 0.0):
                kv[w] = float(v)
                on = True
    if on:
        n = sampling.get("penalty_last_n")
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            kv["penalty_last_n"] = n
        elif n == -1 and not isinstance(n, bool):
            # -1 is llama.cpp's "the whole context": the host would clamp it to 0 (no penalties), so it goes out
            # as the engine's window, as StrataEngine.penalty_keys does (serve/server.py) and docs/SETTINGS.md promises
            kv["penalty_last_n"] = PENALTY_WINDOW_MAX
        else:
            kv["penalty_last_n"] = 64
    seed = sampling.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        kv["seed"] = seed
    if stop_ids:
        kv["stop"] = ",".join(str(int(s)) for s in stop_ids)
    return kv


def _identity_fields(sampling: dict) -> dict:
    """The request's conversation key, its generation tail and its rank as the bgen's own fields (QE's
    sampling_keys: _conv_id -> conv=, _gen_tail -> gt=, _rank -> rank=; absent = anonymous, rank 5)."""
    out = {}
    cid = sampling.get("_conv_id")
    if isinstance(cid, int) and not isinstance(cid, bool) and cid > 0:
        out["conv"] = cid
    gt = sampling.get("_gen_tail")
    if isinstance(gt, int) and not isinstance(gt, bool) and gt > 0:
        out["gt"] = gt
    rk = sampling.get("_rank")
    if isinstance(rk, int) and not isinstance(rk, bool) and 0 <= rk <= 9:
        out["rank"] = rk
    return out


class ModelHostEngine:
    """One `saguaro-model` process, driven over wire 3."""

    QUIET_S = 0.5          # a heartbeat (None) when the slot has been quiet this long
    known_ctx = 0          # the last context reported: outlives a failed restart, so the next request starts the host again
    PLACE_S = 120.0        # the bplace answer's wait, and how long the host may show no sign of life and stay ended
    ACT_EVERY_S = 0.5      # (host-slow-read-144) how often the place wait samples the host's CPU/disk while it waits
    DRAIN_S = 60.0         # an early leave's drain to its bdone
    keeps_stopped_read = True   # a stopped request's conversation stays at the token it reached: the next goes on there
    closes_thinking = False     # (the host reads no _think_budget: the server closes the thinking, Service.host_close)
    LOAD_END_S = 180.0     # abort's wait
    QUIT_S = 15.0          # the stop's grace for quit, then for SIGTERM (QFN's close: SAGUARO_SHUTDOWN_S, 15 s)

    def __init__(self, cfg: dict, stop_ids=(), log_path=None, env=None, died=RuntimeError, overflow=ValueError,
                 turn_token=None, root_token=None, tls=None, started=None, nice=0):
        """`died` / `overflow`: the server's EngineDied / ContextOverflow (serve/server.py passes its own; the request
        path catches them by name, as QFN's driver's deaths are re-cast there - _as_death).  `turn_token`: the
        tokenizer's turn-start id (<|im_start|>): the host keeps a read's reply-start checkpoint before the prompt's
        last one (QFN's held_prefix).  `root_token`: the turn-start id a prompt's shared opening is found by, for a
        family whose template has no <|im_start|>.  `tls`: the per-request state (last, reused, ...) of the engine
        this one is a copy in (serve/host_copies.py).  `started(self)`: called at each start, once the process is
        there and before its load.  `nice`: Linux, the host's own nice value."""
        self.args = host_args(cfg)
        self.nice = nice
        if isinstance(turn_token, int) and turn_token >= 0:
            self.args += ["--turn-token", str(turn_token)]
        if isinstance(root_token, int) and root_token >= 0:
            self.args += ["--root-token", str(root_token)]
        self.args = known_args(self.args, env)
        self.stop_ids = [int(s) for s in stop_ids]
        self.picture_limits = dict(cfg.get("picture_limits") or {})   # (a family whose pictures the server resizes to a limit)
        # (ik2-pictures-144: the tower's mmproj file - the family's server-side preprocessor reads the picture
        # geometry from it (serve/families/ik2_vision.py); empty for a family whose tower needs no server-side
        # geometry, as the host's config names none)
        self.mmproj = str(cfg.get("mmproj") or "")
        self.log_path, self.env = log_path, env
        # (what the server's card check asks before a start: what this command line keeps on each card)
        self.spawn = (self.args[0], self.args[1:], None, log_path, env)
        self.plan_question = [*self.args, "--plan", "--json"]
        self.Died, self.Overflow = died, overflow
        self._tls = tls if tls is not None else threading.local()
        self._sent, self._sent_lock, self._sent_ids = {}, threading.Lock(), itertools.count(1)
        self.proc, self._started = None, started
        self._start()

    def _start(self):
        self.exit_save = None              # (when, seconds): the host's own word at quit
        # (PLAN-log-size-145: the run's log through the one capped handle; a capped log moves its file at the cap,
        #  so the host's stderr goes through a pump thread into it, never an inherited descriptor of the moved file)
        rot = logctx.open_log(self.log_path) if self.log_path else None
        log = subprocess.DEVNULL if rot is None else (subprocess.PIPE if rot.max_bytes > 0 else rot)
        self._log_from = os.path.getsize(self.log_path) if self.log_path else 0
        try:
            self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                         env=self.env, bufsize=0,
                                         **({"preexec_fn": lambda: os.nice(self.nice) and None} if self.nice else {}))
        finally:
            if rot is not None and rot.max_bytes <= 0:
                rot.close()                           # (the child holds its own copy of the descriptor)
        if rot is not None and rot.max_bytes > 0:
            threading.Thread(target=logctx.copy_bytes, args=(self.proc.stderr, rot), daemon=True).start()
        self.client = EngineClient(self.proc, mode="frame")
        if self._started is not None:
            self._started(self)
        try:
            self.hello = self.client.handshake({})
        except EOFError:
            raise self._ended_early() from None
        except Exception:
            self._kill()
            raise
        self.info: dict = {}
        self.max_context = 0
        # (host-pictures-141 step 1: the host's announcement carries the pictures' fact - caps images=1
        #  when the family's pack has a vision tower.  An absent key is a host that serves no pictures:
        #  the server then refuses a picture request before it sends one, as it does for any text-only
        #  engine.)
        caps = self.hello.get("caps") if isinstance(self.hello, dict) else None
        self.images = bool(caps and int(caps.get("images") or 0)) if isinstance(caps, dict) else False
        from serve import wire
        while True:                                    # the load: info, then ready (or fatal)
            try:
                name, fields = wire.decode_frame(_read_frame(self.proc.stdout))
            except EOFError:
                raise self._ended_early() from None
            if name == "info":
                self.info.update(fields.get("entries") or {})
            elif name == "ready":
                self.max_context = self.known_ctx = int(fields.get("max_context") or 0)
                break
            elif name == "fatal":
                self._kill()
                raise RuntimeError(f"the model host refused to load: {fields.get('msg')}")
        self.multi = int(self.info.get("multi") or 1)
        self.family = self.info.get("family")
        if self.family in TURN_REUSE_FAMILIES:   # (as saguaro-qfn's driver: a reply that comes back without its thinking is not read again)
            from serve.qfn_engine import TurnReuse
            if getattr(self, "turn_reuse", None) is None:
                self.turn_reuse = TurnReuse()
            self.turn_reuse.forget()
        self.control: queue.Queue = queue.Queue()
        self._placed: queue.Queue = queue.Queue()
        self._intake = threading.Lock()
        self.client.ended = False                      # (the client starts ended: the stream is open from here)
        self.client.open(lines=self.control, slot_queues=[queue.Queue() for _ in range(MAX_SLOTS)],
                         on_message=self._on_message)
        self.slots = self.client.slot_queues           # (the reader's own list: a placement replaces its entry)
        self._errs = threading.Thread(target=self._control_loop, args=(self.control,), daemon=True)
        self._errs.start()

    def _ended_early(self) -> RuntimeError:
        """The host's end before it was ready, in its own words: the line it refused a start with, else its exit code and
        its last lines (what the page of a crashed start shows)."""
        try:
            code = self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            code = None
        self._kill()
        lines = []
        if self.log_path:
            try:
                with open(self.log_path, "rb") as f:
                    size = f.seek(0, os.SEEK_END)
                    start = max(self._log_from, size - 65536)
                    if start > size:
                        start = 0                              # (PLAN-log-size-145: the log moved at its cap:
                    f.seek(start)                              #  read the new file from its start)
                    lines = [x.rstrip()[:500] for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()][-20:]
            except OSError:
                pass
        said = [x.partition("saguaro-model: ")[2] for x in lines if "saguaro-model: " in x]
        if code == 1 and said:
            return RuntimeError(f"the model host did not start: {said[-1]}")
        e = RuntimeError(f"the model host ended during its load (exit {code}); see its log")
        e.exit_code, e.lines = code, lines
        return e

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and not self.client.ended

    def exit_code(self):
        return self.proc.poll() if self.proc is not None else None

    def set_context(self, n: int):
        """The next start's context (restart() runs it): the dashboard's Context size."""
        self.args = set_flag(self.args, "--max-context", int(n))

    def restart(self):
        """The Service's restart of a dead host (ensure_engine): the same command line, a fresh stream."""
        self.close()
        self._start()

    def abort(self):
        """Ends a host that is still loading.  It takes the SIGTERM once the load is over (stop_signals.hpp) and leaves
        the cards itself: SIGKILL in the middle of a load can wedge a card, so that comes only after LOAD_END_S."""
        try:
            self.proc.terminate()
            self.proc.wait(self.LOAD_END_S)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()

    def _gone(self, what=None):
        return self.Died(f"the model host {what or 'is gone'} ({self.client.last_err or 'its pipe closed'})")

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the host process has used so far; None without psutil.
        (host-slow-read-144: StrataEngine's _activity, serve/server.py - the process's own work, the sign behind
        "a silent engine that is working is never ended".)"""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:                             # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    @staticmethod
    def _worked(base, now, window_s):
        """The host did work between two _activity samples: its disk moved (a read under way, however slow the
        drive) or it used CPU past an idle thread's poll.  (host-slow-read-144: StrataEngine's engine_frozen,
        serve/server.py:1708, turned around - the drive's read is the sign the frame stream cannot carry.)"""
        return (now[1] - base[1]) > 0 or (now[0] - base[0]) > max(0.5, 0.02 * window_s)

    # ---- the stream

    def _on_message(self, name, fields):
        """The reader thread, in frame order.  Each placement reads its own queue (QE's pump, qfn_engine.py:1552-1557):
        the host may place a bgen on a handle the moment the previous request's bdone is out, before that consumer
        read its tail - the frames before this bplace stay in the old queue, the rest are the new request's."""
        if name == "bplace":
            slot = fields.get("slot")
            q = None
            if isinstance(slot, int) and 0 <= slot < MAX_SLOTS:
                q = self.slots[slot] = queue.Queue()
            self._placed.put((fields, q))
            return True
        if name == "conv_sent":
            with self._sent_lock:
                q = self._sent.pop(fields.get("id"), None)
            if q is not None:
                q.put(fields)
            elif fields.get("ok"):                     # (nobody waits any more: the conversation stays here)
                self.take_in(fields["file"])
            return True
        slot = fields.get("slot")
        if isinstance(slot, int) and 0 <= slot < MAX_SLOTS:
            self.slots[slot].put((name, fields))
            return True
        if name == "badm":
            self._placed.put((fields, None))
            return True
        return False

    def _control_loop(self, control):
        while True:
            item = control.get()
            if item is None:
                return
            name, fields = item
            if name == "err":
                print(f"[saguaro] model host: {fields.get('msg')}", flush=True)
            elif name == "info" and "exit_save_s" in (fields.get("entries") or {}):
                self.exit_save = (time.monotonic(), float(fields["entries"]["exit_save_s"]))

    # ---- a conversation to or from another engine of the same model (serve/host_copies.py)

    def send_out(self, ids, timeout: float):
        """The idle conversation `ids` continues leaves this engine: a generator of None heartbeats whose value is its
        file's path, or None (it stays here: busy, no session folder, a failed write, or not within `timeout`)."""
        n, q = next(self._sent_ids), queue.Queue()
        with self._sent_lock:
            self._sent[n] = q
        end = time.monotonic() + timeout
        try:
            self.client.send_message("conv_out", {"id": n, "tokens": [int(t) for t in ids]})
            while time.monotonic() < end and self.alive():
                try:
                    f = q.get(timeout=self.QUIET_S)
                    return f["file"] if f.get("ok") else None
                except queue.Empty:
                    yield None
            return None
        except EngineGone:
            return None
        finally:
            with self._sent_lock:
                late = self._sent.pop(n, None) is None and not q.empty()
            if late:                                   # (answered between the last look and here)
                f = q.get()
                if f.get("ok"):
                    self.take_in(f["file"])

    def take_in(self, path) -> bool:
        """The saved conversation at `path` is this engine's now, for every request sent after this."""
        try:
            self.client.send_message("conv_in", {"file": str(path)})
            return True
        except EngineGone:
            return False

    # ---- the engine protocol

    @property
    def last(self) -> dict:
        return getattr(self._tls, "last", {})

    @last.setter
    def last(self, v: dict):
        self._tls.last = v

    @property
    def reused(self):
        return getattr(self._tls, "reused", None)

    @reused.setter
    def reused(self, v):
        self._tls.reused = v

    def collect_tail(self, on: bool = True):
        """QFN's: a cut answer's next pass takes the tokens the host wrote past the consumer's last one (take_spill),
        so its prompt runs one token past the kept state and continues it."""
        self._tls.collect = on

    def take_spill(self):
        spill, self._tls.spill = getattr(self._tls, "spill", None), None
        return spill

    def _refusal(self, msg: str):
        """A bre's text as the server's kind (QE: an engine ERR is the request's ValueError): the context (ERR-1,
        ContextOverflow with OpenAI's wording), a failed model step (the engine's fault: EngineDied, the next request
        restarts it), else the request's ValueError."""
        if "does not fit the context" in msg or "positions, the context is" in msg:
            return self.Overflow(f"maximum context length is {self.max_context} tokens; {msg}")
        if msg.startswith(("prefill:", "decode:", "the device failed:")):
            return self.Died(f"the model host failed a step: {msg}")
        return ValueError(f"the model host refused the request: {msg}")

    def _remember_turn(self, ids, made, sampling, cancel) -> None:
        """An answer that ended by itself, for the next turn's prompt (TurnReuse)."""
        turn = (sampling or {}).get("_turn")
        if getattr(self, "turn_reuse", None) is None or turn is None or cancel.is_set():
            return
        hist = sampling.get("_turn_hist")
        hist = hist if isinstance(hist, int) and not isinstance(hist, bool) and 0 < hist <= len(ids) else None
        self.turn_reuse.remember(ids, made, sampling.get("_gen_tail"), turn, hist)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.reused = None
        self._tls.own_pp = None
        self._tls.collect, self._tls.spill = False, None
        on_read = getattr(self._tls, "on_read", None)     # (the server's read counter: Service._note_read)
        fields = {"max_new": int(max_new), "tokens": [int(t) for t in ids],
                  "sampling": _sampling_kv(sampling or {}, self.stop_ids)}
        fields.update(_identity_fields(sampling or {}))
        # (host-pictures-141 step 1: a picture request is the wire's bgeni - bgen's form with the
        #  IMG1 blob's path (the server's picture step writes it); the host's picture step encodes it
        #  with the family's tower and the rows go in at the image tokens' places.  The identity and
        #  sampling keys ride as they do on bgen.)
        name = "bgen"
        if embeddings is not None:
            name = "bgeni"
            fields["file"] = str(embeddings)
        # (host-pictures-141 step 4) the request's picture keys, comma-joined hex in prompt order (the
        # server's hash of each picture's prepared pixels - QFN #2228's img_keys): the conversation's
        # identity - the host's store matches a record only while its own keys are a prefix of these, so
        # a changed picture is another chat.  Absent / not a list of non-empty strings: none sent (the
        # token match alone, as before)
        ik = (sampling or {}).get("strata_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k for k in ik):
            fields["sampling"]["img_keys"] = ",".join(ik)
        rd = (sampling or {}).get("_root_doc")   # (shared-openings-gl-142: the named document cut, if the
        if isinstance(rd, int) and not isinstance(rd, bool) and rd >= 0:   #  server's resolver named one)
            fields["sampling"]["root_doc"] = rd
        for kv in turbo_live.turbo_keys(sampling or {}).split():   # turbo_drop=<n>, turbo_skip=ssd|ram
            k, _, v = kv.partition("=")
            fields["sampling"][k] = int(v) if v.isdigit() else v
        bias = bias_api.engine_key(sampling.get("logit_bias")) if sampling else ""
        if bias:
            if self.info.get("logit_bias") != 1:   # (an older host: refused, never dropped - ERR-2)
                raise ValueError("logit_bias is not supported by this model host: update it (./saguaro.sh --update)")
            fields["sampling"]["logit_bias"] = bias.partition("=")[2]
        if not self.alive():
            raise self._gone()
        with self._intake:
            try:
                self.client.send_message(name, fields)
            except EngineGone:                         # (its pipe closed since the look above)
                raise self._gone() from None
            client, answers = self.client, self._placed
            # (host-slow-read-144: a long read call is not a dead engine.  The host places a request at its
            #  intake, on the thread that drives the reads, so a request that arrives while another's prompt
            #  read runs - a slow drive's read of a wide prompt, minutes inside one prefill() call - waits for
            #  its place while the host is very much alive.  Wait for that place while the host shows a sign
            #  of life: a frame of the read under way arriving (brp's progress events), or the process working
            #  (its disk or CPU up since the last look - a silent drive read, StrataEngine's rule, the
            #  _stall_check / engine_frozen of serve/server.py).  Say so to the client's stream with a
            #  heartbeat each QUIET_S of the wait; only a host with no sign of life at all for PLACE_S is
            #  ended, and ended cleanly as F14 below asks.)
            last_life = time.monotonic()
            last_heard, act, act_t = client.last_heard, self._activity(), time.monotonic()
            beat, placed, q, dead = last_life, None, None, False
            left, closed = False, False   # (place-wait-cancel-144 L2: the client cancelled or closed the
                                          #  generator during the wait: the request stops at the host)
            while True:
                try:
                    placed, q = answers.get(timeout=min(1.0, self.PLACE_S))
                    break
                except queue.Empty:
                    if client.ended:                   # (it died before it answered: nothing to wait for)
                        if closed:
                            return         # (the client is gone and so is the host: the request went with it)
                        raise self._gone() from None
                    now, lived = time.monotonic(), False
                    if client.last_heard != last_heard:
                        last_heard, lived = client.last_heard, True
                    elif now - act_t >= self.ACT_EVERY_S:
                        act_t, cur = now, self._activity()
                        if cur is not None:
                            lived = act is not None and self._worked(act, cur, now - last_life)
                            act = cur
                    if lived:
                        last_life = now
                    elif now - last_life >= self.PLACE_S:
                        dead = True                    # (no sign of life for PLACE_S: frozen or gone)
                        break
                    if cancel.is_set():
                        left = True                    # (a cancel during the wait: no more heartbeats - the
                                                       #  main loop's first turn stops the request at its place)
                    elif now - beat >= self.QUIET_S and not left:
                        beat = now
                        try:
                            yield None                 # (a heartbeat: the host lives, its place is coming)
                        except GeneratorExit:
                            # (place-wait-cancel-144 L2: the client closed the generator during the wait.  The
                            #  request is sent already, so the wait runs to the place without yielding again -
                            #  a closing generator yields nothing - and the request is stopped there through
                            #  the main loop's own _stop path below.  QFN's own wait ends the same way from
                            #  the other side: it checks the cancel every round and simply never sends what
                            #  has no place yet (qfn_engine.py's _take_control, "if cancel.is_set():
                            #  return False", and the room wait's "if cancel.is_set(): return").  The host
                            #  drops a request that has no place yet at once - a bstop answered from its
                            #  queue ends it unread (host_loop.cpp's queued-cancel branch, bdone "cancel") -
                            #  and ends one already reading at its next piece, so the slot is free again and
                            #  the conversation's record stands as before the request.)
                            left, closed = True, True
            if dead:
                # (F14: a late bplace would answer the NEXT request and every placement after it: the stream is out
                #  of step for good - the host is stopped, its exit save kept, and the next request starts a fresh one)
                self._stop_host()
                if closed:
                    return             # (the client is gone: the host is ended cleanly, nothing to tell it)
                raise self._gone("did not place the request in time") from None
            if closed:
                # (the place came after the close: stop the request through the main loop's _stop path and
                #  drain the slot's queue to its bdone - "STOP + drain to this slice's DONE", the header's
                #  rule - so nothing of it is left for the handle's next request.  A refusal or a bad handle
                #  placed nothing: there is no request to stop.)
                if placed.get("ok") is not False and q is not None:
                    try:
                        self._stop(int(placed["slot"]), q)
                    except EngineGone:
                        return         # (the host went with the request: nothing left to stop or drain)
                    end = time.monotonic() + self.DRAIN_S
                    while time.monotonic() < end:
                        try:
                            item = q.get(timeout=0.5)
                        except queue.Empty:
                            if not self.alive():
                                break
                            continue
                        if item is None or item[0] == "bdone":
                            break
                return
        if placed.get("ok") is False:
            raise ValueError(f"the model host refused the request ({placed.get('reason')})")
        if q is None:
            raise self._gone("placed the request on a handle out of range")
        slot = int(placed["slot"])
        done, err, stopped, produced = False, None, False, 0
        made: list[int] = []
        t0 = time.time()
        stats = {"prompt": len(ids), "prompt_tokens": len(ids), "mode": placed.get("mode")}
        # host-logprobs-142: what the request asks for (None: it does not ask - no logprobs key goes, no blp is
        # expected) and the blp just read, the next batch_token's logprob row
        n_top = logprobs_asked(sampling)
        lp_wait = None

        def book(f):
            self.last = dict(stats, generated=int(f.get("produced") or produced), finish=f.get("finish"),
                             decode_ms=float(f.get("ms") or 0.0),
                             drafts_accepted=f.get("drafts_accepted"), drafts_offered=f.get("drafts_offered"),
                             total_ms=(time.time() - t0) * 1000)
        try:
            while True:
                if cancel.is_set() and not stopped:
                    try:
                        self._stop(slot, q)
                    except EngineGone:
                        raise self._gone() from None
                    stopped = True
                try:
                    item = q.get(timeout=self.QUIET_S)
                except queue.Empty:
                    if not self.alive():
                        raise self._gone() from None
                    if not stopped:
                        yield None                     # a heartbeat
                    continue
                if item is None:
                    raise self._gone()
                name, f = item
                if name == "blp":
                    lp_wait = f.get("lp")   # (the next token's logprob row: the blp precedes its batch_token)
                elif name == "batch_token":
                    for t in f.get("tokens") or ():
                        produced += 1
                        if stopped:
                            continue
                        made.append(int(t))
                        if n_top is None:
                            yield int(t)
                            continue
                        # (host-logprobs-142: an answer that asked comes with every token's entry - the line
                        #  before this token and of this token; anything else is a stream out of step, and the
                        #  request is refused with a clear sentence, never answered with a missing entry)
                        tk = LpToken(int(t))
                        got = parse_lp(lp_wait.split()) if isinstance(lp_wait, str) else None
                        if got is None or got[0] != int(t):
                            raise ValueError("the model host did not write the logprobs of a token it wrote")
                        tk.lp = (got[1], got[2])
                        lp_wait = None
                        yield tk
                elif name == "brp":                    # the read's progress: the page, the Monitor, the log line
                    new, ms = int(f.get("new_read") or 0), float(f.get("read_ms") or 0.0)
                    rate = new / (ms / 1000.0) if new and ms > 0 else None
                    self._tls.own_pp = ((int(f["pos"]), int(f["total"])), rate)
                    if on_read is not None:
                        on_read(new, rate, False, False, ms or None)
                    if not stopped:
                        yield None
                elif name == "bra":
                    self.reused = int(f.get("reused") or 0)
                    new, ms = max(0, len(ids) - self.reused), float(f.get("read_ms") or 0.0)
                    if on_read is not None:
                        on_read(new, new / (ms / 1000.0) if new and ms > 0 else None, True, False, ms or None)
                    stats.update(reused=self.reused, prompt_ms=float(f.get("read_ms") or 0.0),
                                 wait_ms=float(f.get("wait_ms") or 0.0))
                elif name == "bre":
                    err = f.get("msg")
                elif name == "bdone":
                    done = True
                    if f.get("finish") == "cancel" and not stopped:
                        # (nobody here asked: the host's own stop ended the request - a death, never a short reply)
                        raise self._gone("stopped")
                    book(f)
                    if f.get("finish") == "memory":    # (D-054: nothing could make room; the server says it in the answer)
                        self.last = {**self.last, "memory_end": MEMORY_END}
                    if f.get("finish") == "error":
                        raise self._refusal(err or "no reason given")
                    self._remember_turn(ids, made, sampling, cancel)
                    return
        finally:
            if not done:
                if made and made[-1] in self.stop_ids:   # (the server leaves at the stop token, before the bdone)
                    self._remember_turn(ids, made, sampling, cancel)
                if not stopped:
                    try:
                        self._stop(slot, q)
                    except Exception:
                        pass
                spill = [] if getattr(self._tls, "collect", False) else None
                end = time.monotonic() + self.DRAIN_S
                while time.monotonic() < end:
                    try:
                        item = q.get(timeout=0.5)
                    except queue.Empty:
                        if not self.alive():
                            break
                        continue
                    if item is not None and item[0] == "blp":
                        lp_wait = item[1].get("lp")   # (the next token's row, as in the loop above: the blp
                                                      #  precedes its batch_token - a cut leaves the rows of the
                                                      #  tokens written ahead in this queue, not dropped)
                    elif item is not None and item[0] == "batch_token" and spill is not None:
                        # (pause-logprobs-145: a paused answer's tokens written ahead of the cut come with their
                        #  entries like every other asked token's - the drain pairs the row the same way the loop
                        #  above does, so the spill the server hands on carries one entry per token, in order)
                        for t in item[1].get("tokens") or ():
                            if n_top is None:
                                spill.append(int(t))
                                continue
                            tk = LpToken(int(t))
                            got = parse_lp(lp_wait.split()) if isinstance(lp_wait, str) else None
                            if got is None or got[0] != int(t):
                                raise ValueError("the model host did not write the logprobs of a token it wrote")
                            tk.lp = (got[1], got[2])
                            lp_wait = None
                            spill.append(tk)
                    if item is not None and item[0] == "bdone":
                        # (the server leaves at the stop token, before the bdone: these are still its figures -
                        #  without them every answer that ended by itself reported 0 cached tokens)
                        book(item[1])
                    if item is None or item[0] == "bdone":
                        break
                self._tls.spill = spill

    def _stop(self, slot: int, q):
        """bstop, only while the handle is still this request's (QE's _release_slot_when_done, qfn_engine.py:2339):
        placed again, this request has ended already (its bdone is in q), and a bstop would stop the request placed
        there now.  The host hands handles out in turn (engine_server.cpp's take_slot), so a freed handle is not
        placed again before every other one was - the window between this check and the host reading the bstop."""
        if self.slots[slot] is q:
            self.client.cancel_slot(slot)

    def close(self):
        self._stop_host()

    def _stop_host(self):
        """End the host: quit (its rows end, its exit save runs), then SIGTERM (the same clean stop, for a host whose
        reader no longer reads), then SIGKILL - QFN's close (qfn_engine.py:3554: STOP + QUIT, SAGUARO_SHUTDOWN_S of
        grace, then SIGKILL) with the SIGTERM step QFN skips: its engine ignores SIGTERM, the host takes it."""
        if self.proc is None or self.proc.poll() is not None:
            self._kill()
            return
        try:
            self.client.send_message("quit")
        except Exception:
            pass
        for step in ("quit", "term"):
            try:
                self._wait_exit(self.QUIT_S)
                break
            except subprocess.TimeoutExpired:
                if step == "quit":
                    print("[saguaro] model host: quit did not end it; SIGTERM", flush=True)
                    try:
                        self.proc.terminate()
                    except OSError:
                        pass
        if self.proc.poll() is None:
            print("[saguaro] model host: SIGTERM did not end it; killing it", flush=True)
        self._kill()

    def _wait_exit(self, grace: float):
        """`grace` seconds for the host to end, longer once it says how long its exit save may take (QFN's close)."""
        t0 = time.monotonic()
        while True:
            said = self.__dict__.get("exit_save")
            end = max(t0 + grace, said[0] + said[1] + grace if said else 0.0)
            left = end - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired("quit", grace)
            try:
                self.proc.wait(timeout=min(left, 1.0))
                return
            except subprocess.TimeoutExpired:
                continue

    def _kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass
        if self.proc and self.proc.poll() is not None and self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            rd = getattr(getattr(self, "client", None), "reader", None)
            if rd is not None:
                rd.join(timeout=2)                     # (its stdout is the reader's until EOF ends it)
            if rd is None or not rd.is_alive():
                try:
                    self.proc.stdout.close()
                except OSError:
                    pass
