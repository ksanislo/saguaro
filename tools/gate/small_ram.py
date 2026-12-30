#!/usr/bin/env python3
"""tools/gate/small_ram.py - PLAN-gate-small-ram-144: the release gate's small-RAM step, one model at a time.

Found 12-29 by hand, by no gate step: Ling on the host fails every short prompt when GPU + RAM do not hold the
model (ref/9070xt-ram8.txt - "prefill: layer 0 needs 18 experts from the drive at once, its cache holds 16",
the engine ended and the next request started it again); saguaro-ik2 runs out of GPU memory when the FIRST
request is a long prompt; a short chat stands still beside a long read (ref/p40-wait-chunk.txt - "chat at 2 s:
first 16.79s, 3.0 tok/s" while the read runs).  This tool runs those shapes against one model's config, four
scenarios (the plan's a-d), each on a fresh start the step stops again:

  (a) first-long-read   a fresh start whose FIRST request is a 20K+ token prompt (the plan: 20K+; the tool
                        builds ~26K tokens of text and asks the server for its prompt_tokens when it reports
                        them) - the ik2 first-read OOM and the Ling first-request failures' shape;
  (b) capped            a start with the experts' RAM capped so that some come from the drive
                        (--ram-cap-gib or the host's --expert-ram-gib - the flag the config already carries,
                        else the one the engine's own --help knows; an engine that knows neither skips (b)
                        with a line: the plan names these two), the cap worked out from the load's own
                        figures (the load log's "RAM store up to X GiB of Y GiB asked for" line - app/model_host/
                        host_main.cpp - the cap is half of what was asked, so the rest is read from the
                        drive), then three short prompts, a long read, a follow-up;
  (c) wait              a short chat 2 s and 20 s into a long read, with a pause of 3 s between its two
                        turns: first words and tok/s of each turn (the read-starvation figures' shape; the
                        derived config carries --parallel at least 2, or no chat can run beside the read -
                        "a config's own --parallel always wins" is lifted here with a note, the scenario
                        needs two conversations at once);
  (d) stock             the start from the STOCK setup's own config, UNCHANGED (only the command line's
                        --port names the gate's port), one short chat - the stock start per model.

Pass / fail (the plan's item 2): an error, an empty or broken answer, an engine that ended = FAIL.  Speeds
are printed beside their bound (and recorded in the --out JSON, to be read beside the last release's
figures); FAIL only past the bound given per step.  Greedy texts are never compared for equality - an answer
is judged on coming back, non-empty, finished, and at a speed the step's bound allows.

The whole of the step for one model stays within --deadline-s (the plan: 15 minutes a model on a P40): a
scenario that would run past the deadline does not start, and the step FAILs with the figures (item 3).
The step stops ONLY the server it started itself: a port already answering /health before its start is a
FAIL naming it, never a stop, never a use (item 3).

The model list (which models the step covers) is the install's own: --list-models prints
"name<TAB>config<TAB>model-path" lines - every config the install serves (tools/config_names.py's
list_configs) plus the tree's Inkling reference configs (configs/Inkling-2-Mini-UD-Q4_K_XL*.json, the variant
whose cards fit the host's card count preferred), deduped by model path.  The gate's step script skips a
model whose file is not on the host machine with one line (the plan's skip rule).

    python3 tools/gate/small_ram.py --config CONFIG.json --root INSTALL --port 8091 [--out DIR]
    python3 tools/gate/small_ram.py --root INSTALL --list-models [--cards N]

Exit 0 when every scenario of the model passed or was skipped with its line; 1 when any failed.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent          # tools/gate
ROOT = HERE.parents[1]                                  # the tree (the install when the gate runs it)
for _p in (str(ROOT / "tools"), str(HERE), str(ROOT / "tools" / "qwen4"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gate_work as GW                                   # noqa: E402  (the work folder on disk, removed when the run ends)

# The plan's "20K+ prompt" (a): the text is built with a margin over the bound, and the server's own
# prompt_tokens is recorded when it reports one.
MIN_PROMPT_TOKENS = 20000
LONG_PROMPT_TOKENS = 26000
# One sentence of about ten tokens, repeated: the read's text (no needle - greedy texts are never compared,
# the plan's item 2).
_READ_SENTENCE = "The quick brown fox jumps over the lazy dog while the engine reads it from the drive. "
_SHORT_PROMPTS = (
    "What is the capital of France? Answer in one short sentence.",
    "Name one prime number between 2 and 10.",
    "What colour is the sky on a clear day? Answer in one short sentence.",
)
_FOLLOW_UP = "Now name the key idea of the text I just gave you, in one sentence."

# The per-step bounds (the plan's item 2: FAIL only past the bound given per step; the speeds print beside
# them and into the --out JSON, to be read beside the last release's figures).  --min-tok-s and
# --c-max-first-s move them (the toy-engine tests pin the verdicts with moved bounds, no slow card needed).
# One bound per scenario: a decode bound per step, and (c)'s chat first-words bound.
MIN_TOK_S = 2.0            # a decode slower than this fails (a) and (b)'s read, (b)'s shorts, (d)
C_MIN_TOK_S = 0.5          # (c)'s chats: a chat beside a read decodes slower than a lone one - its own bound
C_MAX_FIRST_S = 180.0      # (c): a chat's first words later than this fail - the chat stood still (the read
                           # starvation's pathological end; the 16.8 s of ref/p40-wait-chunk.txt prints, it
                           # does not fail: the bound catches a chat that never comes)
BOUNDS = {"a": {"min_tok_s": MIN_TOK_S},
          "b": {"min_tok_s": MIN_TOK_S},
          "c": {"min_tok_s": C_MIN_TOK_S, "max_first_s": C_MAX_FIRST_S},
          "d": {"min_tok_s": MIN_TOK_S}}
REQ_TIMEOUT = 1800.0       # one request's own timeout (a 20K+ prompt's prefill is minutes on the slow hosts)
SHORT_TIMEOUT = 300.0

# The expert RAM cap's two flags (the plan names them): the config's own first, then the engine's --help.
CAP_FLAGS = ("--expert-ram-gib", "--ram-cap-gib")
# The load's own figures (host_main.cpp:1003's line): "RAM store up to 8.00 GiB of 8.00 GiB asked for".
RAM_STORE_RE = re.compile(r"RAM store up to ([0-9.]+) GiB of ([0-9.]+) GiB asked for")
# The engine log's stop lines: release_gate's own parse (the gate and the hosts read them one way), with a
# local copy for a tree that cannot import it (the tool runs from any checkout of it).
try:
    sys.path.insert(0, str(ROOT / "tools"))
    import release_gate as RG
    _stop_lines = RG.soak_stop_lines
except Exception:                                        # noqa: BLE001 - the local copy below is the fallback
    _STOP_RE = re.compile(r"no progress for|fatal|illegal|out of memory|killed by signal|"
                          r"the engine had stopped|stopped unexpectedly|the engine exited", re.IGNORECASE)

    def _stop_lines(text: str) -> list:
        return [ln.strip() for ln in text.splitlines() if _STOP_RE.search(ln)]


# ------------------------------------------------------------- the model list (the install's own)
def model_path_of(cfg: dict, root) -> pathlib.Path | None:
    """The model file a config runs from: the args' --model / --gguf / --pack / --glm-pack value (saguaro.py's
    flag-per-family rule), else a model host config's pack key (config_values.host_pack); resolved against
    `root` when it is not absolute.  None when the config names none."""
    args = cfg.get("args") or []
    for flag in ("--model", "--gguf", "--pack", "--glm-pack"):
        if flag in args[:-1]:
            p = pathlib.Path(args[args.index(flag) + 1])
            return p if p.is_absolute() else (pathlib.Path(root) / p)
    try:
        import config_values as CV
        pack = CV.host_pack(cfg)
    except Exception:                                    # noqa: BLE001 - no pack to find
        pack = None
    if pack is None and cfg.get("pack"):
        p = pathlib.Path(str(cfg["pack"]))
        pack = p if p.is_absolute() else (pathlib.Path(root) / p)
    return pack


def _cards_of(cfg: dict) -> int:
    """How many cards a config names: its "gpu" key, else its args' --gpus."""
    gpus = cfg.get("gpu")
    if isinstance(gpus, list):
        return len(gpus)
    if isinstance(gpus, int):
        return 1
    args = cfg.get("args") or []
    if "--gpus" in args[:-1]:
        try:
            return max(1, len([g for g in args[args.index("--gpus") + 1].split(",") if g.strip()]))
        except ValueError:
            return 1
    return 1


def _read_cfg(p):
    try:
        data = json.loads(pathlib.Path(p).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def inkling_configs(root, cards: int | None = None) -> list:
    """The tree's Inkling reference configs (configs/Inkling-2-Mini-UD-Q4_K_XL*.json), the variant whose cards
    fit the host's card count first (the .1card variant exists for the one-card hosts), then the rest."""
    import config_names as CN
    folder = pathlib.Path(root) / "configs"
    found = sorted(folder.glob("Inkling-2-Mini-UD-Q4_K_XL*.json")) if folder.is_dir() else []
    out = []
    for p in found:
        if not CN.is_config_name(p.name) and not p.name.startswith("Inkling"):
            continue
        cfg = _read_cfg(p)
        if not cfg:
            continue
        n = _cards_of(cfg)
        fits = cards is None or cards <= 0 or n <= cards
        out.append((0 if fits else 1, -n, p))
    out.sort(key=lambda t: (t[0], t[1], str(t[2])))
    return [p for _, _, p in out]


def model_list(root, cards: int | None = None) -> list:
    """[(name, config path, model path|None)] - every model the install serves by default (its own run configs,
    tools/config_names.py's list_configs) plus the tree's Inkling reference configs, deduped by model path (the
    install's config wins over the tree's reference of the same model).  `cards` names the host's card count
    for the Inkling variant's pick."""
    import config_names as CN
    root = pathlib.Path(root)
    seen, out = set(), []

    def add(name: str, p):
        cfg = _read_cfg(p)
        mp = model_path_of(cfg, root)
        key = str(mp.resolve()) if mp else None
        if key and key in seen:
            return
        if key:
            seen.add(key)
        out.append((name, str(p), str(mp) if mp else None))

    for p in CN.list_configs(str(root)):
        add(CN.bare(p.name.removesuffix(".json")), p)
    for p in inkling_configs(root, cards):
        if p.resolve() not in {pathlib.Path(c).resolve() for _, c, _ in out}:
            add("Inkling-2-Mini", p)
    return out


# ------------------------------------------------------------- the expert RAM cap (b): flag and figures
def ram_store_asked(text: str) -> float | None:
    """The RAM store the load asked for, from the load's own log line ("RAM store up to X GiB of Y GiB asked
    for" - the last one wins); None when the log carries no such line."""
    asked = None
    for m in RAM_STORE_RE.finditer(text or ""):
        asked = float(m.group(2))
    return asked


def ram_cap_from(text: str) -> float | None:
    """The cap for the capped start, worked out from the load's own figures: half of what the load asked for
    (at least 1 GiB) stays in the RAM store, the rest is read from the drive - "capped so that some come from
    the drive" (the plan's item b).  None when the log carries no RAM store line."""
    asked = ram_store_asked(text)
    if asked is None or asked <= 0:
        return None
    return max(1.0, asked / 2.0)


def probe_help(exe) -> str:
    """An engine's own --help (the model host's known_args idiom: asked once, never at a start's mercy).  ""
    when the engine cannot be run (a missing file is the answer: the config names no engine that knows a cap)."""
    try:
        r = subprocess.run([str(exe), "--help"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=30, errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""
    return (r.stdout or "") + (r.stderr or "")


def cap_flag_for(cfg: dict, root, probe=None) -> str | None:
    """The expert RAM cap's flag for this model: the one the config already carries (its args' --expert-ram-gib
    / --ram-cap-gib, or its expert_ram_gib key - the host's), else the one the engine's own --help knows (the
    plan names these two; --resident-budget-gib is the setup's RAM tier, not the plan's cap).  None when the
    model takes neither: (b) skips with a line."""
    args = cfg.get("args") or []
    for flag in CAP_FLAGS:
        if flag in args:
            return flag
    if cfg.get("expert_ram_gib") is not None:
        return "--expert-ram-gib"
    exe = cfg.get("exe")
    if not exe:
        return None
    exe = pathlib.Path(str(exe))
    if not exe.is_absolute():
        exe = pathlib.Path(root) / exe
    text = (probe or probe_help)(exe)
    for flag in CAP_FLAGS:
        if flag in text:
            return flag
    return None


def capped_cfg(cfg: dict, flag: str, cap: float) -> dict:
    """The config with the experts' RAM capped at `cap` GiB through `flag`: the config's own key or arg value
    replaced, the flag appended to the args when neither carries it.  A copy - the config on disk is never
    touched."""
    out = json.loads(json.dumps(cfg))
    args = list(out.get("args") or [])
    done = False
    if flag == "--expert-ram-gib":
        if out.get("expert_ram_gib") is not None:
            out["expert_ram_gib"] = cap
            done = True
        elif "--expert-ram-gib" in args[:-1]:
            args[args.index("--expert-ram-gib") + 1] = f"{cap:g}"
            done = True
    if not done and flag in args[:-1]:
        args[args.index(flag) + 1] = f"{cap:g}"
        done = True
    if not done:
        args += [flag, f"{cap:g}"]
    out["args"] = args
    return out


# ------------------------------------------------------------- the server the step starts (and stops)
class StartedServer:
    """A server the step started: its process group, its log, its health.  stop() stops ONLY what was started
    (the plan's item 3: no step stops a server it did not start) - an instance of this exists only for a start
    this tool itself made."""

    def __init__(self, cmd: list, cwd, log_path, port: int, wait_s: float, deadline_at: float | None = None):
        self.cmd = [str(c) for c in cmd]
        self.cwd = str(cwd)
        self.log_path = pathlib.Path(log_path)
        self.port = port
        self.wait_s = wait_s
        self.deadline_at = deadline_at      # the step's deadline: the wait never runs past it (item 3)
        self.p = None
        self.started_at = None

    def start(self) -> tuple:
        """(ok, why): the process up and /health answering, or the reason not (the process ended, the log's
        tail; the wait over; the deadline over)."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w", encoding="utf-8")
        self.p = subprocess.Popen(self.cmd, cwd=self.cwd, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        self.started_at = time.time()
        t0 = time.time()
        while True:
            if self.p.poll() is not None:
                log.close()
                return False, f"the server exited ({self.p.returncode}); {self.log_path} says:\n{self.tail()}"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                    if r.status == 200:
                        log.close()
                        return True, f"ready in {time.time() - t0:.0f} s"
            except (urllib.error.URLError, OSError):
                pass
            if time.time() - t0 > self.wait_s:
                log.close()
                self.stop()
                return False, f"the server did not come up in {self.wait_s:.0f} s; {self.log_path} says:\n{self.tail()}"
            if self.deadline_at is not None and time.time() >= self.deadline_at:
                log.close()
                self.stop()
                return False, (f"the server did not come up within the step's deadline "
                               f"({time.time() - t0:.0f} s of {self.deadline_at - self.t0:.0f} s left); "
                               f"{self.log_path} says:\n{self.tail()}")
            time.sleep(2)

    @property
    def t0(self):
        return self.started_at or time.time()

    def alive(self) -> bool:
        """Its process still runs (a dead engine ends the step's verdicts: an engine that ended = FAIL)."""
        return self.p is not None and self.p.poll() is None

    def tail(self, lines: int = 8) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "(the log cannot be read)"
        return "\n".join(text.splitlines()[-lines:])

    def stop(self):
        """The start it made down: SIGTERM to its group, a moment, SIGKILL, the port verified free.  Only ever
        called on what start() started."""
        if self.p is None:
            return
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
                self.p.wait(timeout=30)
        except (ProcessLookupError, OSError):
            pass
        finally:
            holders = ""
            try:
                holders = subprocess.run(["lsof", "-ti", f":{self.port}"], capture_output=True, text=True,
                                         timeout=10).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
            if holders:
                print(f"NOTE small-ram: the port {self.port} is still held after the stop: {holders}")


# ------------------------------------------------------------- the requests
# The step's deadline (item 3: the whole within --deadline-s a model): run_model sets it for its run, ask()
# checks it - a hung stream does not run the step past the plan's 15 minutes.  None outside a run.
_DEADLINE: float | None = None
_KEY = ""   # the stock config's api_key: (d) starts it as it is


class Answer:
    """One request's shape: the text, the finish, the first words' time, the decode speed, the tokens, the
    error (None when it came back).  A broken answer (no choices, no text, a stream that ended without its
    [DONE]) keeps finish=None and .broken says so - the verdicts judge these, never the text's equality (the
    plan's item 2: greedy texts are never compared for equality)."""

    def __init__(self, **kw):
        self.text = kw.get("text", "")
        self.finish = kw.get("finish")
        self.ttft_s = kw.get("ttft_s")
        self.tok_s = kw.get("tok_s")
        self.n_tokens = kw.get("n_tokens", 0)
        self.prompt_tokens = kw.get("prompt_tokens")
        self.error = kw.get("error")
        self.broken = kw.get("broken", False)

    @property
    def ok(self) -> bool:
        return not self.error and not self.broken and bool(self.text.strip())


def long_prompt(n_tokens: int | None = None) -> str:
    """The read's prompt: the sentence repeated to n_tokens tokens' worth of text (about its word count plus
    the punctuation's tokens a repetition), then the ask.  The server's prompt_tokens is recorded when it
    reports one; the bound is the plan's 20K+ (LONG_PROMPT_TOKENS at call time - the toy-engine tests run a
    smaller read: the byte tokenizer of a configless mock counts bytes as tokens)."""
    n_tokens = n_tokens or LONG_PROMPT_TOKENS
    per_rep = len(_READ_SENTENCE.split()) + 2          # (the sentence's words, plus the period's)
    reps = max(1, int(n_tokens / per_rep))
    return (_READ_SENTENCE * reps +
            "\nSummarise the text above in one sentence.")


def ask(port: int, messages: list, max_tokens: int, timeout: float = REQ_TIMEOUT, stream: bool = False,
        model: str = "small-ram") -> Answer:
    """One chat completion, streamed or not: the first content delta's time is the first words, the tokens the
    server reports (usage) or the deltas' count, the speed the decode's own (tokens over first words to last).
    An error (HTTP, connection, a broken body, the step's deadline over) comes back in .error - never
    raised: the scenario's verdict is the step's, not an exception's."""
    if _DEADLINE is not None and time.time() >= _DEADLINE:
        return Answer(error="the step's deadline is over (the plan's 15 minutes a model) - the request did not "
                            "start; the run FAILs with the figures")
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if stream:
        body["stream"] = True
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + _KEY} if _KEY else {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if not stream:
                resp = json.loads(r.read())
                return _from_json(resp, t0)
            text, finish, done, chunks = "", None, False, 0
            ttft, last = None, t0
            for raw in r:
                if _DEADLINE is not None and time.time() >= _DEADLINE:
                    return Answer(text=text, finish=finish, ttft_s=ttft, n_tokens=chunks,
                                  error="the step's deadline is over (the plan's 15 minutes a model) - the "
                                        "stream was cut; the run FAILs with the figures")
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                try:
                    ch = json.loads(data)
                except ValueError:
                    continue
                choices = ch.get("choices") or []
                usage = ch.get("usage") or {}
                if usage.get("completion_tokens"):
                    chunks = int(usage["completion_tokens"])
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")   # (a thinking model may spend the cap on it)
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text += piece
                    chunks += 1
                    last = time.time()
                finish = choices[0].get("finish_reason") or finish
            n = chunks
            span = (last - (t0 + (ttft or 0))) if ttft is not None and last - (t0 + (ttft or 0)) > 0.05 \
                else max(1e-6, last - t0)
            broken = bool(text.strip()) and not done and finish is None
            return Answer(text=text, finish=finish, ttft_s=ttft, tok_s=(n / span) if n else None,
                          n_tokens=n, broken=broken,
                          error=None if (text.strip() or done) else "the stream ended without an answer")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:                                # noqa: BLE001 - the status is the reason enough
            pass
        return Answer(error=f"HTTP {e.code}: {detail or e.reason}", ttft_s=time.time() - t0)
    except Exception as e:                               # noqa: BLE001 - a connection refused IS the engine ending
        return Answer(error=f"{type(e).__name__}: {e}", ttft_s=time.time() - t0)


def _from_json(resp: dict, t0: float) -> Answer:
    t = time.time() - t0
    choices = resp.get("choices") or []
    if not choices:
        return Answer(error=f"no choices in the answer ({json.dumps(resp)[:200]})", ttft_s=t)
    c = choices[0]
    m = c.get("message") or {}
    text = m.get("content") or m.get("reasoning_content") or ""
    usage = resp.get("usage") or {}
    n = usage.get("completion_tokens")
    n = int(n) if n else (len(text) // 4 or 1)
    return Answer(text=text, finish=c.get("finish_reason"), ttft_s=t, tok_s=n / max(1e-6, t),
                  n_tokens=n, prompt_tokens=usage.get("prompt_tokens"),
                  error=None if text.strip() else "the answer is empty")


# ------------------------------------------------------------- the verdicts (the plan's item 2)
def answer_verdict(a: Answer, what: str, min_tok_s: float = MIN_TOK_S, max_first_s: float | None = None,
                   engine_alive: bool = True) -> str | None:
    """None when the answer passes; the reason when it does not: an error, an empty or broken answer, an engine
    that ended, a first words past max_first_s, a decode under min_tok_s.  The text itself is never compared -
    greedy texts are not equal across engines, and the plan says so (item 2)."""
    if not engine_alive:
        return f"{what}: the engine ended (its process is gone; the run's log names why)"
    if a.error:
        return f"{what}: the request failed: {a.error}"
    if not a.text.strip():
        return f"{what}: the answer is empty"
    if a.broken:
        return (f"{what}: the answer is broken (the stream ended without its [DONE] or a finish_reason; "
                f"finish={a.finish})")
    if max_first_s is not None and a.ttft_s is not None and a.ttft_s > max_first_s:
        return (f"{what}: the first words came after {a.ttft_s:.1f} s, past the {max_first_s:.1f} s bound - "
                f"the chat stood still beside the read")
    if a.tok_s is not None and a.tok_s < min_tok_s:
        return f"{what}: {a.tok_s:.1f} tok/s is under the {min_tok_s:.1f} tok/s bound"
    return None


# ------------------------------------------------------------- the scenarios
def _scenario(name: str, ok: bool, why: str, speeds: dict) -> dict:
    return {"scenario": name, "ok": ok, "why": why, "speeds": speeds}


def scenario_a(srv: StartedServer, port: int, bounds: dict, engine_log: str) -> dict:
    """(a) a fresh start whose first request is a 20K+ prompt: the request IS the scenario's test - no request
    before it (the first-request failures' shape)."""
    prompt = long_prompt()
    a = ask(port, [{"role": "user", "content": prompt}], max_tokens=64, timeout=REQ_TIMEOUT, stream=True)
    why = answer_verdict(a, "(a) first-long-read", bounds.get("min_tok_s", MIN_TOK_S),
                         engine_alive=srv.alive())
    why = why or _log_stop(engine_log, "(a) first-long-read")
    prompt_tokens = a.prompt_tokens
    note = "" if prompt_tokens is None else f" (the server's own prompt_tokens: {prompt_tokens})"
    if prompt_tokens is not None and prompt_tokens < MIN_PROMPT_TOKENS:
        why = why or f"(a) first-long-read: the prompt was {prompt_tokens} tokens, under the " \
                     f"{MIN_PROMPT_TOKENS} the plan names"
    return _scenario("a", why is None, why or f"the first request was a {len(prompt)}-character read{note}",
                     {"ttft_s": a.ttft_s, "tok_s": a.tok_s, "n_tokens": a.n_tokens,
                      "prompt_tokens": prompt_tokens, "prompt_chars": len(prompt)})


def _log_stop(engine_log: str, what: str) -> str | None:
    """The engine log's stop lines since the load (the watchdog, the fault words, the ended-engine marks -
    release_gate's own parse): the first one is the verdict's reason."""
    try:
        text = pathlib.Path(engine_log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    bad = _stop_lines(text)
    return f"{what}: the engine log carries a stop line: {bad[0][:200]}" if bad else None


def scenario_b(srv: StartedServer, port: int, bounds: dict, engine_log: str) -> dict:
    """(b) the capped start: three short prompts, a long read, a follow-up - the model whose experts are read
    from the drive beside conversations."""
    why = None
    speeds = {}
    for i, q in enumerate(_SHORT_PROMPTS):
        a = ask(port, [{"role": "user", "content": q}], max_tokens=64, timeout=SHORT_TIMEOUT)
        why = answer_verdict(a, f"(b) capped short {i + 1}", bounds.get("min_tok_s", MIN_TOK_S),
                             engine_alive=srv.alive())
        speeds[f"short{i + 1}"] = {"ttft_s": a.ttft_s, "tok_s": a.tok_s, "n_tokens": a.n_tokens}
        if why:
            return _scenario("b", False, why, speeds)
    read = ask(port, [{"role": "user", "content": long_prompt()}], max_tokens=64, timeout=REQ_TIMEOUT, stream=True)
    why = answer_verdict(read, "(b) capped long read", bounds.get("min_tok_s", MIN_TOK_S),
                         engine_alive=srv.alive())
    speeds["read"] = {"ttft_s": read.ttft_s, "tok_s": read.tok_s, "n_tokens": read.n_tokens}
    if why is None:
        follow = ask(port, [{"role": "user", "content": long_prompt()},
                            {"role": "assistant", "content": read.text or "the read's answer"},
                            {"role": "user", "content": _FOLLOW_UP}], max_tokens=64, timeout=SHORT_TIMEOUT)
        why = answer_verdict(follow, "(b) capped follow-up", bounds.get("min_tok_s", MIN_TOK_S),
                             engine_alive=srv.alive())
        speeds["follow"] = {"ttft_s": follow.ttft_s, "tok_s": follow.tok_s, "n_tokens": follow.n_tokens}
    why = why or _log_stop(engine_log, "(b) capped")
    return _scenario("b", why is None, why or "three short prompts, a long read and a follow-up answered on the "
                     "capped start", speeds)


# (c)'s clock (the plan: a short chat 2 s and 20 s into a long read, with a pause of 3 s between its two
# turns).  Module constants so the tests run the shapes without paying the clock; a test pins them at the
# plan's numbers.
C_TURN1_S = 2.0
C_TURN2_S = 20.0
C_PAUSE_S = 3.0


def scenario_c(port: int, bounds: dict, engine_log: str, srv: StartedServer | None = None,
               read_start: float | None = None) -> dict:
    """(c) a short chat 2 s and 20 s into a long read, with a pause of 3 s between its two turns: the first
    words and tok/s of each turn.  The read runs in the background (its own thread); the chat's turns go out
    on the clock the plan names.  The speeds print; the bound catches a chat that never comes (C_MAX_FIRST_S)
    or crawls (MIN_TOK_S)."""
    speeds, why = {}, None
    read_out = {}

    def run_read():
        read_out["a"] = ask(port, [{"role": "user", "content": long_prompt()}], max_tokens=256,
                            timeout=REQ_TIMEOUT, stream=True)

    th = threading.Thread(target=run_read, daemon=True)
    t_start = time.time()
    th.start()
    if read_start is None:                               # (the tool's own start: the read begins now)
        read_start = t_start

    def at(seconds: float):
        left = read_start + seconds - time.time()
        if left > 0:
            time.sleep(left)

    at(C_TURN1_S)
    turn1 = ask(port, [{"role": "user", "content": _SHORT_PROMPTS[0]}], max_tokens=64, timeout=SHORT_TIMEOUT)
    speeds["turn1"] = {"ttft_s": turn1.ttft_s, "tok_s": turn1.tok_s, "n_tokens": turn1.n_tokens,
                       "at_s": time.time() - read_start}
    why = answer_verdict(turn1, "(c) chat turn 1", bounds.get("min_tok_s", C_MIN_TOK_S),
                         bounds.get("max_first_s", C_MAX_FIRST_S), engine_alive=srv.alive() if srv else True)
    if why is None:
        # (the plan: a pause of 3 s between its two turns - and the second turn goes 20 s into the read)
        pause_until = time.time() + C_PAUSE_S
        at(C_TURN2_S)
        left = pause_until - time.time()
        if left > 0:
            time.sleep(left)
        turn2 = ask(port, [{"role": "user", "content": _SHORT_PROMPTS[1]}], max_tokens=64, timeout=SHORT_TIMEOUT)
        speeds["turn2"] = {"ttft_s": turn2.ttft_s, "tok_s": turn2.tok_s, "n_tokens": turn2.n_tokens,
                           "at_s": time.time() - read_start}
        why = answer_verdict(turn2, "(c) chat turn 2", bounds.get("min_tok_s", C_MIN_TOK_S),
                             bounds.get("max_first_s", C_MAX_FIRST_S), engine_alive=srv.alive() if srv else True)
    th.join(timeout=REQ_TIMEOUT)
    read = read_out.get("a")
    if read is not None:
        speeds["read"] = {"ttft_s": read.ttft_s, "tok_s": read.tok_s, "n_tokens": read.n_tokens}
        if why is None and not read.ok:
            why = f"(c) wait: the read failed: {read.error or 'the answer is empty'}"
    if why is None and (srv is not None) and not srv.alive():
        why = "(c) wait: the engine ended"
    why = why or _log_stop(engine_log, "(c) wait")
    return _scenario("c", why is None, why or "both chat turns answered beside the read", speeds)


def scenario_d(srv: StartedServer, port: int, bounds: dict) -> dict:
    """(d) the start from the STOCK setup's own config, unchanged: one short chat - the stock start per model
    (the config file is never touched; only the command line's --port names the gate's port)."""
    a = ask(port, [{"role": "user", "content": _SHORT_PROMPTS[0]}], max_tokens=64, timeout=SHORT_TIMEOUT)
    why = answer_verdict(a, "(d) stock", bounds.get("min_tok_s", MIN_TOK_S), engine_alive=srv.alive())
    return _scenario("d", why is None, why or "the stock config's start answered one chat",
                     {"ttft_s": a.ttft_s, "tok_s": a.tok_s, "n_tokens": a.n_tokens})


# ------------------------------------------------------------- one model's run
def derived_cfg(cfg: dict, root, work: pathlib.Path, port: int, cap: float | None = None,
                cap_flag: str | None = None, parallel2: bool = False) -> dict:
    """The config the step starts a scenario with: a copy with only its port, log and saved-conversation
    folder moved (served_smoke's rule - the config on disk is never touched), the expert RAM cap when `cap`
    names one, and --parallel at least 2 for the chat-beside-a-read scenario (c: a config's own --parallel
    always wins, and the scenario needs two conversations at once - lifted here with a note)."""
    out = json.loads(json.dumps(cfg))
    out["port"] = port
    out["log"] = str(work / "server.log")
    out.pop("api_key", None)                            # (the test server is local, on its own port)
    args = list(out.get("args") or [])
    if "--session-dir" in args[:-1]:
        args[args.index("--session-dir") + 1] = str(work / "sessions")
    out["args"] = args
    env = dict(out.get("env") or {})
    if env.get("SAGUARO_IK2_SLOT_DIR"):                 # (the Inkling config's session folder, by its env key)
        env["SAGUARO_IK2_SLOT_DIR"] = str(work / "sessions")
    if env:
        out["env"] = env
    if "session_dir" in out:
        out["session_dir"] = str(work / "sessions")
    if cap is not None and cap_flag:
        out = capped_cfg(out, cap_flag, cap)
    if parallel2:
        have = int(out.get("parallel") or 1)
        if have < 2:
            out["parallel"] = 2
    return out


def server_cmd(root, python: str, cfg_path, port: int) -> list:
    """The server's own command (served_smoke's: the install's own server.py, --root the install, on the
    gate's own port) - the step's start, never production's."""
    return [python, str(pathlib.Path(root) / "serve" / "server.py"), "--config", str(cfg_path),
            "--port", str(port), "--host", "127.0.0.1"]


def mock_server_cmd(root, python: str, cfg_path, port: int) -> list:
    """The TOY engine's start (the plan's item 4: the tests run the step against it, no card, no model):
    serve/server.py --engine mock - the scripted engine (serve/server.py's MockEngine: it replays a scripted
    answer, SAGUARO_MOCK_TOK_S sets its speed).  The config is passed too: the step's own derived configs are
    what it must start from whatever the engine behind them."""
    return [python, str(pathlib.Path(root) / "serve" / "server.py"), "--engine", "mock",
            "--config", str(cfg_path), "--port", str(port), "--host", "127.0.0.1"]


def run_model(cfg_path, root, port: int, out_dir=None, deadline_s: float = 900.0, wait_s: float = 600.0,
              min_tok_s: float = MIN_TOK_S, c_max_first_s: float = C_MAX_FIRST_S, python: str | None = None,
              probe=None, work: pathlib.Path | None = None, keep_work: bool = False,
              launcher=None) -> dict:
    """One model's four scenarios, in the plan's order (a, b, c, d), each on its own fresh start.  The result
    dict (also written to --out's small-ram-<stem>.json): the model's name, the config, every scenario's
    verdict, the cap (b) worked out and its flag, the elapsed seconds, and the whole's ok.  `launcher` names
    the start command builder (root, python, cfg_path, port) -> cmd: server_cmd by default, the toy engine's
    mock_server_cmd in the tests (the plan's item 4)."""
    global _DEADLINE, _KEY
    root = pathlib.Path(root)
    cfg_path = pathlib.Path(cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    name = cfg.get("model_name") or cfg_path.stem
    python = python or sys.executable
    work = work or GW.default_work(root, "small-ram-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline_at = t_start + deadline_s
    started_servers = []                     # (item 3: only the servers this run started are stopped, in the finally)
    # (the plan's item 2: a bound given per step - --min-tok-s moves every step's decode bound,
    #  --c-max-first-s (c)'s chat first-words bound)
    bounds = {k: dict(v) for k, v in BOUNDS.items()}
    if min_tok_s != MIN_TOK_S:
        for k in bounds:
            bounds[k]["min_tok_s"] = min_tok_s
    if c_max_first_s != C_MAX_FIRST_S:
        bounds["c"]["max_first_s"] = c_max_first_s
    results = {}
    notes = []

    def over() -> str | None:
        return ("the step's deadline is over" if time.time() >= deadline_at else None)

    def budget(what: str) -> dict | None:
        """The budget's FAIL (item 3: the whole within --deadline-s): a scenario that would run past it does
        not start, and the step FAILs with the figures."""
        if over():
            why = (f"({what}) the step's {deadline_s:.0f} s deadline is over "
                   f"({time.time() - t_start:.0f} s used): the scenario did not run")
            print(f"FAIL small-ram [{name}] {why}", flush=True)
            return _scenario(what, False, why, {})
        return None

    # the port is the step's own: a server already answering on it is not stopped and not used (item 3)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            if r.status == 200:
                raise SystemExit(f"FAIL small-ram [{name}]: the port {port} already answers /health - a server "
                                 f"this step did not start holds it; it is neither stopped nor used "
                                 f"(the plan's item 3: no step stops a server it did not start)")
    except SystemExit:
        raise
    except (urllib.error.URLError, OSError):
        pass

    # (a) first-long-read: the fresh start whose first request is the 20K+ prompt.  Its log is also (b)'s cap
    # source (the load's own figures), so (a) runs first.
    #
    # (item 3: the whole within the deadline, and only the servers THIS run started are stopped - the finally
    #  below stops them however the run ends: a verdict, an exception, a signal (GW.run_main's SystemExit))
    old_deadline = _DEADLINE
    _DEADLINE = deadline_at
    _KEY = str(cfg.get("api_key") or "")
    try:
        b = budget("a")
        if b is not None:
            results["a"] = b
        if b is None:
            cfg_a = derived_cfg(cfg, root, work, port)
            path_a = work / "a.json"
            path_a.write_text(json.dumps(cfg_a, indent=1), encoding="utf-8")
            srv = StartedServer((launcher or server_cmd)(root, python, path_a, port), root, work / "a-server.out", port,
                                min(wait_s, max(1.0, deadline_at - time.time())), deadline_at)
            started_servers.append(srv)
            ok, why = srv.start()
            if not ok:
                results["a"] = _scenario("a", False, f"(a) first-long-read: the start failed: {why}", {})
            else:
                print(f"small-ram [{name}] (a) first-long-read: started ({why})", flush=True)
                results["a"] = scenario_a(srv, port, bounds["a"], str(work / "a-server.out"))
                print_result(name, "a", results["a"])
            srv.stop()

        # (b) capped: the cap from (a)'s load's own figures; the flag the config or the engine's --help names.
        b = budget("b")
        if b is not None:
            results["b"] = b
        if b is None:
            log_a = ""
            try:
                log_a = (work / "a-server.out").read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
            cap = ram_cap_from(log_a)
            flag = cap_flag_for(cfg, root, probe)
            if cap is None or flag is None:
                why = (f"(b) capped: skipped - " +
                       ("the load prints no RAM store line (no figure to cap from)" if cap is None else
                        "the config's engine takes no expert RAM cap of the plan's two (--expert-ram-gib / "
                        "--ram-cap-gib)"))
                notes.append(why)
                print(f"SKIP small-ram [{name}] {why}", flush=True)
                results["b"] = _scenario("b", True, why, {})
            else:
                cap_cfg = derived_cfg(cfg, root, work, port, cap=cap, cap_flag=flag)
                path_b = work / "b.json"
                path_b.write_text(json.dumps(cap_cfg, indent=1), encoding="utf-8")
                srv = StartedServer((launcher or server_cmd)(root, python, path_b, port), root, work / "b-server.out", port,
                                    min(wait_s, max(1.0, deadline_at - time.time())), deadline_at)
                started_servers.append(srv)
                ok, why = srv.start()
                if not ok:
                    results["b"] = _scenario("b", False, f"(b) capped: the start failed: {why}", {})
                else:
                    print(f"small-ram [{name}] (b) capped: started with {flag} {cap:g} (the load asked "
                          f"{ram_store_asked(log_a):g} GiB; half stays, the rest is read from the drive)", flush=True)
                    results["b"] = scenario_b(srv, port, bounds["b"], str(work / "b-server.out"))
                    print_result(name, "b", results["b"])
                srv.stop()

        # (c) wait: the chat beside the read - --parallel at least 2, or no chat can run beside it.
        b = budget("c")
        if b is not None:
            results["c"] = b
        if b is None:
            cfg_c = derived_cfg(cfg, root, work, port, parallel2=True)
            path_c = work / "c.json"
            path_c.write_text(json.dumps(cfg_c, indent=1), encoding="utf-8")
            srv = StartedServer((launcher or server_cmd)(root, python, path_c, port), root, work / "c-server.out", port,
                                min(wait_s, max(1.0, deadline_at - time.time())), deadline_at)
            started_servers.append(srv)
            ok, why = srv.start()
            if not ok:
                results["c"] = _scenario("c", False, f"(c) wait: the start failed: {why}", {})
            else:
                print(f"small-ram [{name}] (c) wait: started (the chat's turns go 2 s and 20 s into the read, "
                      f"3 s between them)", flush=True)
                results["c"] = scenario_c(port, bounds["c"], str(work / "c-server.out"), srv=srv)
                print_result(name, "c", results["c"])
            srv.stop()

        # (d) stock: the STOCK setup's own config, unchanged - only the command line's --port names the gate's port.
        b = budget("d")
        if b is not None:
            results["d"] = b
        if b is None:
            srv = StartedServer((launcher or server_cmd)(root, python, cfg_path, port), root, work / "d-server.out", port,
                                min(wait_s, max(1.0, deadline_at - time.time())), deadline_at)
            started_servers.append(srv)
            ok, why = srv.start()
            if not ok:
                results["d"] = _scenario("d", False, f"(d) stock: the start failed: {why}", {})
            else:
                print(f"small-ram [{name}] (d) stock: started from the stock config {cfg_path} unchanged", flush=True)
                results["d"] = scenario_d(srv, port, bounds["d"])
                print_result(name, "d", results["d"])
            srv.stop()
    finally:
        for s in started_servers:
            s.stop()                       # (idempotent: a server already stopped stays stopped)
        _DEADLINE = old_deadline

    elapsed = time.time() - t_start
    ok = all(r.get("ok") for r in results.values()) and len(results) == 4
    result = {"model": name, "config": str(cfg_path), "scenarios": results, "notes": notes,
              "bounds": bounds, "elapsed_s": round(elapsed, 1), "deadline_s": deadline_s, "ok": ok}
    if out_dir:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"small-ram-{cfg_path.stem}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        # (the step's logs out with it: the work folder goes when the run ends - the gate's rule, PLAN
        #  gate-tool-fixes-1311 item 1 - so the logs a FAIL points at are copied to --out first)
        for lg in sorted(work.glob("*-server.out")) + sorted(work.glob("[abcd].json")):
            try:
                shutil.copy2(lg, out_dir / f"small-ram-{cfg_path.stem}-{lg.name}")
            except OSError:
                pass
    print(f"small-ram [{name}]: {'PASS' if ok else 'FAIL'} ({elapsed:.0f} s of {deadline_s:.0f} s"
          f"{'; logs in ' + str(work) if keep_work else ''})", flush=True)
    return result


def print_result(name: str, key: str, r: dict) -> None:
    verdict = "PASS" if r.get("ok") else "FAIL"
    bits = []
    for k, v in (r.get("speeds") or {}).items():
        if not isinstance(v, dict):
            continue
        t, n, s = v.get("ttft_s"), v.get("n_tokens"), v.get("tok_s")
        if t is None:
            bits.append(f"{k}: no first words")
        else:
            bits.append(f"{k}: {t:.1f} s first, {n} tokens"
                        + (f", {s:.1f} tok/s" if s is not None else ""))
    print(f"{verdict} small-ram [{name}] ({key}): {r.get('why', '')}"
          f"{(' | ' + '; '.join(bits)) if bits else ''}", flush=True)


# ------------------------------------------------------------- the entry
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="the install (the tree)")
    ap.add_argument("--config", type=pathlib.Path, default=None, help="the model's config")
    ap.add_argument("--list-models", action="store_true",
                    help="print 'name<TAB>config<TAB>model-path' lines - every model the install serves plus "
                         "the tree's Inkling reference configs - and exit")
    ap.add_argument("--cards", type=int, default=None, help="the host's card count (the Inkling variant's pick "
                                                            "with --list-models)")
    ap.add_argument("--port", type=int, default=8091, help="the gate's own port (never production's)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="the gate's own out dir: the run's JSON "
                                                                   "goes there (small-ram-<stem>.json)")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--deadline-s", type=float, default=900.0,
                    help="the whole of the step for one model (the plan: 15 minutes a model on a P40)")
    ap.add_argument("--wait-s", type=float, default=600.0, help="one start's wait for /health")
    ap.add_argument("--min-tok-s", type=float, default=MIN_TOK_S,
                    help="the decode bound every scenario's speeds are read against (the plan's item 2: FAIL "
                         "only past the bound)")
    ap.add_argument("--c-max-first-s", type=float, default=C_MAX_FIRST_S,
                    help="(c)'s chat first-words bound")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    if a.list_models:
        for name, cfg, model in model_list(a.root, a.cards):
            print(f"{name}\t{cfg}\t{model or ''}")
        return 0
    if not a.config:
        ap.error("--config is needed (or --list-models)")
    result = run_model(a.config, a.root, a.port, out_dir=a.out, deadline_s=a.deadline_s, wait_s=a.wait_s,
                       min_tok_s=a.min_tok_s, c_max_first_s=a.c_max_first_s, python=a.python,
                       work=a.work, keep_work=a.keep_work)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))