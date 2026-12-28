#!/usr/bin/env python3
"""tools/card_tests/pause_pressure.py - the card test that makes chats pause for memory (PLAN-pause-pressure-144).

    ./tools/card_tests/pause_pressure.py CONFIG --port 8095 [--chats N] [--items M] [--max-tokens K]
                               [--minutes M] [--ask-timeout S] [--python PY] [--out scratch/pause-pressure]
                               [--dry-run]

A chat that decodes is paused to RAM when every waiting answer needs card memory - the host's own line
"[host] slot S pauses at T tokens (X GB to host RAM) so that slot W can go on" (runtime/sched/src/host_loop.cpp's
pause_newest) - and goes on where it stood once the others have finished.  It has never happened in our real use;
this test makes it happen on a card and judges the answers that paused.

THE SETTING THAT MAKES THE CONFIG SHORT OF MEMORY is "parallel" (the host's --parallel: the answers at once).
The host books the conversations' state for its rows and sizes the expert cache into the room the plan leaves past
its need (app/model_host/host_main.cpp's budget, app/model_host/host_plan.hpp's cache_fit); the plan's guarantee
covers the conversations that fit at the full context together, and for a family that shares the context (Qwen:
models/qfn/qfn_spec.hpp) the host finds the largest g < parallel that fits and loads with "[host] g of the N
conversations fit at the full context together; past that the ones at rest park" (host_main.cpp).  The test copy
sets parallel to --chats - the chats sent at once - so N long-answer chats grow past the budget and the card: the
cache gives way (store.cpp's make_room), the card refuses (dev_alloc / card_take), and the newest waiting answer
pauses to RAM.  The load line is read back and printed: it is the evidence the copy is short of memory at all.
A Qwen config is served by the model host (SAGUARO_QFN_HOST=1 in the copy): the pause is the model host's.

THE CHATS are counting tasks whose right answer is known: the tool writes the list (random.Random, seeded per
chat), the prompt asks for every item back numbered and the count as a TOTAL line - 2,000+ tokens of answer at
the default --items 300.  The plan's order: the N chats run at once FIRST (the pressure - a conversation left
resident by a lone run parks for room under pressure, store.cpp's park_for_room, and would absorb the very
pressure the test asks for), then each chat runs ALONE (its reference; a lone one never pauses, host_loop.cpp),
and the answers' text is checked for sense by the known right answer - NOT by equality with the lone run.  Wrong
item, repeated block, cut answer: FAIL, with the place.  A pause that did not go on afterwards - the answer ended
at the memory clock ("(The answer was stopped here: no memory ...)", serve/model_host.py's MEMORY_END) - is the
FAIL this test exists for.

VERDICT: PASS - at least 3 pauses that went on afterwards and every answer whole against the known right answer.
NOT TESTED - no pause happened (or fewer than 3 went on, or an answer never finished): said plainly, with the
counts and the load line.  Exit 0 PASS, 1 FAIL, 2 NOT TESTED.  Under 10 minutes: --minutes caps the pressure
phase (the load's own time is the box's).

The server is a test copy (cardrun.py: own port, log, session folder under --out; the live config is only read)
and it is stopped by port owner on the way out.  The plan named real_use.py's Server class; real_use.py is not in
this branch (it lives on saguaro/q1-qfn-host-compare-144), so the importable Server class used here is
cardrun.CardServer - the one helper the card checks share.  Nothing here touches a GPU: the tool starts the
server and speaks HTTP to it - the card work is the server's and the engine's, on the box the manager runs this
on."""
from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun  # noqa: E402

PAUSE_RE = re.compile(r"\[host\] slot (\d+) pauses at (\d+) tokens \(([\d.]+) GB to host RAM\) "
                      r"so that slot (\d+) can go on")
END_RE = re.compile(r"\[host\] slot (\d+) ends at (\d+) tokens: no memory for")
RESTORE_RE = re.compile(r"\[host\] conv: a chat of (\d+) tokens back onto the cards")
FIT_RE = re.compile(r"\[host\] (\d+) of the (\d+) conversations fit at the full context together")
GIVE_RE = re.compile(r"\[host\] card (\d+): mem\.give")
MEMORY_END_MARK = "The answer was stopped here: no memory"

NOUNS = ("valve pump ledger harbour signal turbine archive lantern bridge furnace orchard cable station "
         "mirror anchor copper cedar iron willow marble granite").split()


def make_task(seed: int, items: int, back: int = 0):
    """(the prompt, the expected item names): a counting task whose right answer the tool knows - the list it
    wrote and the count.  At --items 300's default the answer runs 2,000+ tokens."""
    r = random.Random(f"pause-pressure-{seed}")
    names = [f"{r.choice(NOUNS)}-{r.choice(NOUNS)}-{i:03d}" for i in range(items)]
    listing = "\n".join(f"{i + 1}. {n}" for i, n in enumerate(names))
    if back and back < items:                 # (a long prompt, a short answer: the card's next step lies in the answer)
        return (f"Here is a list of {items} items, one per line:\n{listing}\n\n"
                f"Write items 1 to {back} back exactly as they stand above: every item on its own line as 'N. name', in "
                f"order, with nothing added, dropped or changed. End with the line 'TOTAL {back}'."), names[:back]
    prompt = (f"Here is a list of {items} items, one per line:\n{listing}\n\n"
              f"Count the items, then write the whole list back exactly as it stands above: every item on its own "
              f"line as 'N. name', numbered from 1 to {items} in order, with nothing added, dropped or changed. "
              f"End with the line 'TOTAL {items}'.")
    return prompt, names


def repeated_block(text: str):
    """A block of 24+ characters written three times in a row - the degeneration a paused answer must not show
    (real_use.py's bad_text, in the same spirit) - or None."""
    return re.search(r"(.{24,300}?)\1{2,}", text, re.S)


ITEM_RE = re.compile(r"(?m)^\s*(\d+)[.)]\s+(.+?)\s*$")


def judge(text: str, names, finish):
    """None when the answer is whole against the known right answer, else the FAIL's words with the place."""
    if MEMORY_END_MARK in text:
        return "cut answer: the memory clock ended it - " + text[text.index(MEMORY_END_MARK):][:120]
    m = repeated_block(text)
    if m:
        return f"repeated block: {m.group(1)[:60]!r} from character {m.start()}"
    got = {}
    for num, name in ITEM_RE.findall(text):
        got.setdefault(int(num), name)
    for i, want in enumerate(names, 1):
        have = got.get(i)
        if have is None:
            place = f", the answer's last line at character {len(text.rstrip())}" if text.strip() else ", and it is empty"
            return f"cut answer: item {i} of {len(names)} is missing - the answer holds {len(got)} item lines{place}"
        if have.strip() != want:
            return f"wrong item at line {i}: the list says {want!r}, the answer says {have.strip()!r}"
    if not re.search(rf"TOTAL\s+{len(names)}\b", text):
        return f"cut answer: the list is whole but the answer never wrote the 'TOTAL {len(names)}' line (it ends at character {len(text)})"
    if finish not in ("length", "stop"):
        return f"cut answer: the stream ended with finish_reason {finish!r}"
    return None


class Ask(threading.Thread):
    """One streamed chat (real_use.py's Ask, in the plan's style): the text, its finish_reason, when tokens
    landed - a pause shows as a quiet stretch - and the end's error, if any."""

    def __init__(self, port: int, model: str, messages: list, max_tokens: int, timeout: float):
        super().__init__(daemon=True)
        self.port, self.timeout = port, timeout
        self.body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                     "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False},
                     "reasoning_effort": "off"}
        self.parts, self.stamps, self.finish, self.error = [], [], None, None
        self.t0 = self.t1 = 0.0

    def run(self):
        self.t0 = time.monotonic()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                         data=json.dumps(self.body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                for raw in r:
                    ln = raw.decode("utf-8", "replace").strip()
                    if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
                        continue
                    d = json.loads(ln[5:])
                    if d.get("error"):
                        self.error = str(d["error"])[:300]
                    for ch in d.get("choices") or []:
                        dl = ch.get("delta") or {}
                        t = dl.get("content") or ""      # (the answer alone: a thinking text has no line end before it)
                        if t:
                            self.parts.append(t)
                        if t or dl.get("reasoning_content"):
                            self.stamps.append(time.monotonic())
                        self.finish = ch.get("finish_reason") or self.finish
        except Exception as e:                                         # noqa: BLE001 - any end is this request's record
            self.error = self.error or f"{type(e).__name__}: {e}"
        finally:
            self.t1 = time.monotonic()

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def wait(self) -> "Ask":
        self.join()
        return self


def verdict(code: str, line: str) -> int:
    """The one line the plan asks for - PASS, FAIL or plainly NOT TESTED - and the exit code."""
    print({"pass": "PASS: ", "fail": "FAIL: ", "not tested": "NOT TESTED: "}[code] + line, flush=True)
    return {"pass": 0, "fail": 1, "not tested": 2}[code]


def main(argv: list) -> int:
    a = cardrun.parse_common("pause_pressure", argv, desc=__doc__, extra=[
        (["--chats"], {"type": int, "default": 4,
                       "help": "the chats sent at once, and the test copy's parallel (default %(default)s)"}),
        (["--items"], {"type": int, "default": 300,
                       "help": "the counting task's items - its answer is 2,000+ tokens at 300 (default %(default)s)"}),
        (["--max-tokens"], {"type": int, "default": 4096,
                            "help": "each answer's cap (default %(default)s)"}),
        (["--answer-items"], {"type": int, "default": 0,
                              "help": "ask for the first N items only (default: the whole list)"}),
        (["--rounds"], {"type": int, "default": 1,
                        "help": "how often the chats are sent at once, new lists each time (default %(default)s)"}),
        (["--no-lone"], {"action": "store_true", "help": "leave the lone runs out"}),
        (["--minutes"], {"type": float, "default": 6.0,
                         "help": "the pressure phase's cap in minutes - the plan asks for under 10 (default %(default)s)"}),
        (["--ask-timeout"], {"type": float, "default": 900.0,
                             "help": "one request's timeout in seconds (default %(default)s)"}),
        (["--python"], {"default": None,
                        "help": "the Python that runs the server (the install's venv, else $PYTHON, else this one)"}),
        (["--dry-run"], {"action": "store_true",
                         "help": "write the test copy and size the tasks, start nothing"}),
    ])
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder, not '%s'" % a.out, file=sys.stderr)
        return 2
    if a.chats < 2:
        return verdict("not tested", f"--chats {a.chats}: a lone chat never pauses (host_loop.cpp's pause_newest "
                                     "waits for another waiting answer); the test needs at least 2")
    try:
        cfg_path, tc, exe = cardrun.write_test_config(Path(a.config), out, a.port)
    except ValueError as e:
        return verdict("not tested", f"the test copy would write into the install - refusing to start: {e}")
    # THE SETTING: parallel = the chats at once - the config's own key and the engine's flags, whichever the
    # config carries (qfn_host.to_host reads --batch / --slots before the key)
    tc["parallel"] = a.chats
    args = list(tc.get("args") or [])
    for flag in ("--batch", "--slots"):
        if flag in args:
            args = cardrun.set_flag(args, flag, a.chats)
    if args:
        tc["args"] = args
    env = dict(tc.get("env") or {})
    env["SAGUARO_QFN_HOST"] = "1"   # the pause is the model host's: a Qwen config runs on the host or not at all
    tc["env"] = env
    out.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    tasks = [make_task(1000 + k, a.items, a.answer_items) for k in range(a.chats * max(1, a.rounds))]
    print(f"pause-pressure: config {a.config} -> {cfg_path} on :{a.port}, exe {exe}, out {out}", flush=True)
    print(f"  the setting that makes the copy short of memory: parallel {a.chats} "
          f"(the chats sent at once; the host's budget and the plan's guarantee stand on it)", flush=True)
    if a.dry_run:
        for k, (prompt, _names) in enumerate(tasks, 1):
            print(f"  chat {k}: a {a.items}-item counting task, {len(prompt)} characters of prompt", flush=True)
        return 0
    py = a.python or os.environ.get("PYTHON") or ""
    if not py:
        v = Path("/opt/llm/saguaro/.venv/bin/python")
        py = str(v) if v.is_file() else sys.executable
    srv = cardrun.CardServer(cfg_path, a.port, out, python=py)
    t_all = time.monotonic()
    try:
        srv.start()
        srv.wait_ready(timeout_s=1800)
        model = cardrun.model_id(a.port)
        fit = FIT_RE.search(srv.read_engine_log())
        short = f"short of memory: {fit.group(0)}" if fit else \
            ("no line says the conversations are past what fits at the full context - every one fits, or the "
             "family does not search: the copy may not be short of memory")
        print(f"  the load: {short}", flush=True)

        # the pressure: the N chats at once, until all finished or the cap (the caps stand on the ready time:
        # the load's own time is the box's, and a long load must not eat the lone phase's share)
        t_ready = time.monotonic()
        mark = cardrun.log_mark(srv.engine_log)
        asks = [Ask(a.port, model, [{"role": "user", "content": prompt}], a.max_tokens, a.ask_timeout)
                for prompt, _names in tasks]
        cap = t_ready + a.minutes * 60
        sent = []
        for first in range(0, len(asks), a.chats):
            if first and time.monotonic() > cap - 0.3 * a.minutes * 60:
                break                                                  # (a round started late would only be cut)
            now = asks[first:first + a.chats]
            sent += now
            for ask in now:
                ask.start()
            while any(t.is_alive() for t in now) and time.monotonic() < cap:
                time.sleep(0.5)
        asks, tasks = sent, tasks[:len(sent)]
        timed_out = any(t.is_alive() for t in asks)
        for k, ask in enumerate(asks, 1):
            (out / f"answer-{k:02d}.txt").write_text(ask.text, encoding="utf-8")
        log = cardrun.read_log(srv.engine_log, mark)
        pauses, ends = PAUSE_RE.findall(log), END_RE.findall(log)
        restores, gives = RESTORE_RE.findall(log), GIVE_RE.findall(log)
        for line in log.splitlines():
            if PAUSE_RE.search(line):
                print(f"  {line.strip()}", flush=True)

        # the lone runs: each chat alone afterwards (its reference; the plan judges by the known right answer,
        # not by equality with these) - capped so the whole run stays near the plan's ten minutes
        lone, lone_err = [], None
        lone_cap = t_ready + (a.minutes + 2) * 60
        try:
            for prompt, _names in ([] if a.no_lone else tasks[:a.chats]):
                if time.monotonic() > lone_cap:
                    lone_err = "the lone phase ended at its cap"
                    break
                ask = Ask(a.port, model, [{"role": "user", "content": prompt}], a.max_tokens, a.ask_timeout)
                ask.start()
                lone.append(ask.wait())
        except Exception as e:                                         # noqa: BLE001 - the references are a note
            lone_err = f"{type(e).__name__}: {e}"

        # the verdict
        notes, bad = [], []
        for k, ask in enumerate(asks, 1):
            if ask.error or ask.finish is None:
                notes.append(f"chat {k} never finished" + (f" ({ask.error})" if ask.error else
                             (" (the pressure phase ended at its cap)" if timed_out else " (the stream ended "
                              "without a finish_reason)")))
            else:
                why = judge(ask.text, tasks[k - 1][1], ask.finish)
                if why:
                    bad.append(f"chat {k}: {why}")
        for k, ask in enumerate(lone, 1):
            if ask.error or ask.finish is None:
                notes.append(f"the lone run of chat {k} never finished" +
                             (f" ({ask.error})" if ask.error else ""))
            else:
                why = judge(ask.text, tasks[k - 1][1], ask.finish)
                if why:
                    notes.append(f"the lone run of chat {k} is not whole either: {why}")
        if lone_err:
            notes.append(f"the lone runs did not complete: {lone_err}")
        went_on = max(0, len(pauses) - len(ends))
        line = (f"{len(pauses)} pauses, {went_on} went on afterwards, {len(restores)} back onto the cards, "
                f"{len(gives)} cache gives, {len(ends)} answers ended at the memory clock; the load: {short}; "
                f"{time.monotonic() - t_all:.0f} s")
        if notes:
            line += " | " + "; ".join(notes)
        if any(ask.error or ask.finish is None for ask in asks):
            return verdict("not tested", "the pressure run never finished every chat - " + line)
        if not pauses:
            return verdict("not tested", f"no pause happened - {line}")
        if bad:
            return verdict("fail", "; ".join(bad) + " | " + line)
        if went_on < 3:
            return verdict("not tested", f"fewer than 3 pauses went on afterwards - {line}")
        return verdict("pass", line)
    except Exception as e:                                             # noqa: BLE001 - a dead server is the record
        return verdict("not tested", f"{type(e).__name__}: {e}; see {srv.serve_log} and {srv.engine_log}")
    finally:
        srv.stop()


if __name__ == "__main__":
    sys.exit(main(sys.argv))