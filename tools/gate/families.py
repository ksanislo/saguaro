#!/usr/bin/env python3
"""tools/gate/families.py - PLAN-gate-families-145: the release gate's families step, one model at a time.

The faults found by hand on 12-28/12-29 (a first question of 24K tokens, two chats beside a long read, a chat
back after a restart, a RAM cap) would not have failed today's gate: no step knows a family's host-default
constant, the restart-with-cached-tokens shape lives only inside restart-saves (one Qwen4-shaped config) and
long-ctx (qfn/ds4/glm at 200K), and small-ram's chat-beside-a-read is one chat on the models the beta carries.
This tool runs those shapes per family - for each installed model whose family is on the host by default
(DEFAULT_HOST/HOST_DEFAULT True in serve/families/*.py and serve/qfn_host.py - Ling since 1.4.4, Inkling and
the others follow) or named with --families - four scenarios, each on a fresh start the step stops again:

  (shorts)        the three short questions (small_ram's own _SHORT_PROMPTS): answered, non-empty, finished;
  (first-long)    a 24K-token FIRST question on a fresh start (no request before it - the first-request
                  failures' shape; the text is built with a margin over the bound, the server's own
                  prompt_tokens recorded when it reports one);
  (chat-beside)   a chat beside that read: the read is this start's first request (background thread), the
                  chat's turn 1 goes 2 s into it and turn 2 3 s after turn 1 came back (small_ram's clock
                  constants) - the first words, the pause and the speeds of each turn;
  (restart)       a chat turn, the server stopped, a fresh start from the SAME derived config (same port, same
                  session folder), the chat goes on with its cached tokens: the follow-up on turn 1's history.

Pass / fail (the plan's item 2) is about behaviour - answered, cached, no error line, no hang - never about
identical text; speeds are written, not judged (every verdict passes min_tok_s=0.0 and no first-words bound;
the figures print beside the verdict and into the --out JSON).  The cached rule (restart): the conversation
was saved before the stop (the engine's own save line) and taken back after it (release_gate's own restore
lines); saves with no restore lines = FAIL (the turn re-read from 0 - the 12-28/29 fault's shape); an engine
that writes no saved conversation at all (the toy engine, a config without a session folder) gets a NOTE -
the rule cannot be proved there, the answered rule still judges.

The whole of the step for one model stays within --deadline-s (the plan: 6 minutes a model): a scenario that
would run past the deadline does not start, and the step FAILs with the figures.  A request that hangs is cut
by its own timeout and by the deadline.  The step stops ONLY the server it started itself: a port already
answering /health before its start is a FAIL naming it, never a stop, never a use.  The card hold is the
gate's (release_gate wraps every MODEL_STEPS entry with it - _card_hold_block); the tool itself never claims
a card.

The model list (which models the step covers) is the install's own plus the tree's Inkling references
(small_ram's model_list), filtered by family: --list-models prints "name<TAB>config<TAB>model-path<TAB>family"
lines for every selected model - host-default families and --families-named ones - whether or not the model
file is on this host (the gate's step script skips the models whose file is not on the host machine by name,
the plan's skip rule); a family named with --families that no installed model of it was found is SKIPped by
name here.

    python3 tools/gate/families.py --config CONFIG.json --root INSTALL --port 8092 [--out DIR]
    python3 tools/gate/families.py --root INSTALL --list-models [--families lm3,glm] [--cards N]

Exit 0 when every scenario of the model passed; 1 when any failed.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import shutil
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
import maya_quants as MQ                                 # noqa: E402  (the config's engine family: family_of)
import small_ram as SR                                   # noqa: E402  (item 3: the helpers are reused, never copied)

# The plan's numbers: a 24K-token first question, at most 6 minutes a model.
DEADLINE_S = 360.0
MIN_PROMPT_TOKENS = 24000
LONG_PROMPT_TOKENS = 30000          # the read's text is built with a margin over the bound (small_ram's rule)
SHORT_TIMEOUT = 120.0               # one short question's own timeout (the 6-minute budget's own reason)
SAVE_WAIT_S = 3.0                   # the turn's save line's room (vision_smoke's wait for the lagging writer)
RESTORE_POLL_S = 30.0               # long_ctx_check.py:120 RESTORE_EVIDENCE_TIMEOUT's reason: a genuine
                                    # restore's line is already there when the answer comes back; the poll is
                                    # for a lagging writer, bounded by the step's deadline
_RESTART_FOLLOW_UP = "What did my first question ask? Answer in one short sentence."

# The restore evidence lines: release_gate's own parse (the gate and the hosts read them one way), with a
# local copy for a tree that cannot import it (the tool runs from any checkout of it) - small_ram's rule.
try:
    import release_gate as RG
    _restore_lines = RG.longctx_restore_lines
except Exception:                                        # noqa: BLE001 - the local copy below is the fallback
    _RESTORE_RE = re.compile(r"ctx_source=(?:disk|ram)\b|sess_event=restored|conversation cache: restored"
                             r"|back from disk|read back a saved conversation"
                             r"|took back a \d+-token conversation"
                             r"|glm slots: fast take \d+ positions(?! from RAM)"
                             r"|\[host\] conv: a chat of \d+ tokens read back from its file")

    def _restore_lines(text: str) -> list:
        return [ln.strip() for ln in text.splitlines() if _RESTORE_RE.search(ln)]

# The save evidence lines: long_ctx_check.py's own three (a turn save's server event, DS4's slot keep's note,
# GLM's slot writer - the RAM moves stay out; the definitions are the engines' own lines, not this tool's).
_SAVE_RES = (
    re.compile(r"sess_event=(turn_saved|wrote)\b.*?sess_tokens=(\d+)"),    # long_ctx_check.py:106 SAVE_EVENT_RE
    re.compile(r"wrote a conversation to\b"),                             # long_ctx_check.py:124 DS4_SAVE_RE
    re.compile(r"glm slots: (?:fast )?save (\d+) positions(?! to RAM)"),  # long_ctx_check.py:125 GLM_SAVE_RE
    re.compile(r"\[host\] conv: a chat of (\d+) tokens saved:"),         # long_ctx_check.py's HOST_SAVE_RE
)


def _save_lines(text: str) -> list:
    return [ln.strip() for ln in text.splitlines() if any(r.search(ln) for r in _SAVE_RES)]


def _read_text(p) -> str:
    try:
        return pathlib.Path(p).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


# ------------------------------------------------------------- the family list (the host-default constant)
# maya_quants.family_of's names to the module that carries the family's host-default constant.  qfn's module
# (serve/qfn_host.py) has SWITCH but no DEFAULT_HOST: Qwen4 is never host-default by the constant, only
# nameable with --families.  ik2's constant is HOST_DEFAULT (serve/families/ik2.py:24 - the plan's "one
# constant that flips it" under its own name); both names are read.
FAMILY_MODULES = {
    "qfn": "serve/qfn_host.py",
    "deepseek": "serve/families/ds4.py",
    "glm": "serve/families/glm.py",
    "ling": "serve/families/ling.py",
    "ik2": "serve/families/ik2.py",
    "hy4": "serve/families/hy4.py",
    "minimax": "serve/families/mm3.py",
    "glimmer": "serve/families/glimmer.py",
    "mistral5": "serve/families/mistral5.py",
}


def host_default_of(family: str, root) -> bool | None:
    """True/False when the family's module carries DEFAULT_HOST (or ik2's HOST_DEFAULT) as a literal; None
    when the family has no module or no such constant.  Read from the file's AST - never imported (the family
    modules pull in the server's own dependencies; the constant is the one line the step needs)."""
    rel = FAMILY_MODULES.get(family)
    if rel is None:
        return None
    try:
        tree = ast.parse((pathlib.Path(root) / rel).read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("DEFAULT_HOST", "HOST_DEFAULT") \
                        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                    return node.value.value
    return None


def select_models(root, families=None, cards=None):
    """(runs, skipped) - the models the step runs: every model the install serves (small_ram's model_list: the
    install's own configs plus the tree's Inkling references) whose family is host-default (the constant True)
    or named with --families.  runs: [(name, config path, model path|None, family)]; skipped: [(name, why)] -
    a model file not on this host is skipped BY NAME (the plan's item 2), and a family named with --families
    that no installed model of it was found is named too."""
    fams = {f.strip() for f in (families or []) if f.strip()}
    runs, skipped, seen_families = [], [], set()
    for name, cfg_path, model in SR.model_list(root, cards):
        cfg = SR._read_cfg(cfg_path)
        if not cfg:
            skipped.append((name, f"the config {cfg_path} cannot be read"))
            continue
        family = MQ.family_of(cfg)
        seen_families.add(family)
        if host_default_of(family, root) is not True and family not in fams:
            continue
        runs.append((name, cfg_path, model, family))
    for f in sorted(fams - seen_families):
        skipped.append((f, f"the family is named with --families but no installed model of it was found"))
    return runs, skipped


# ------------------------------------------------------------- the verdicts (the plan's item 2)
def cached_verdict(pre_text: str, restores: list) -> tuple:
    """(ok, why, note) for the restart's cached rule: the conversation was saved before the stop and taken
    back after it.  Saves with no restore lines = FAIL (the turn re-read the prompt from 0 instead of its
    cached tokens - the 12-28/29 fault's shape).  No save lines at all: the engine keeps no saved conversation
    (the toy engine, a config without a session folder) - the rule cannot be proved there, the note says so
    and the answered rule judges (item 2: the figures are written, never judged)."""
    if restores:
        return True, None, f"cached: the restarted server took the conversation back ({restores[0][:160]})"
    saves = _save_lines(pre_text)
    if saves:
        return False, (f"cached: the conversation was saved (the first server's log carries {len(saves)} save "
                       f"line(s)) but the restarted server's log carries no restore line - the turn re-read "
                       f"the prompt from 0 instead of its cached tokens"), None
    return True, None, ("cached: not provable on this engine - it writes no saved conversation (no save line "
                        "in the first server's log); the chat went on (the answered rule judges)")


def restore_evidence(log_path, deadline_at: float | None = None) -> list:
    """The post-restart log's restore lines, polled briefly for a lagging writer (RESTORE_POLL_S's reason;
    bounded by the step's deadline - a hung log writer never runs the step past it)."""
    end = time.time() + RESTORE_POLL_S
    lines = []
    while True:
        lines = _restore_lines(_read_text(log_path))
        if lines or time.time() >= end:
            return lines
        if deadline_at is not None and time.time() >= deadline_at:
            return lines
        time.sleep(1.0)
        if deadline_at is not None:
            end = min(end, deadline_at)


# ------------------------------------------------------------- the scenarios
def scenario_shorts(srv: SR.StartedServer, port: int, engine_log: str) -> dict:
    """(shorts) the three short questions (small_ram's own _SHORT_PROMPTS), each on this start: answered,
    non-empty, finished - the speeds written, not judged."""
    why, speeds = None, {}
    for i, q in enumerate(SR._SHORT_PROMPTS):
        a = SR.ask(port, [{"role": "user", "content": q}], max_tokens=64, timeout=SHORT_TIMEOUT)
        why = SR.answer_verdict(a, f"(shorts) short {i + 1}", 0.0, engine_alive=srv.alive())
        speeds[f"short{i + 1}"] = {"ttft_s": a.ttft_s, "tok_s": a.tok_s, "n_tokens": a.n_tokens}
        if why:
            return SR._scenario("shorts", False, why, speeds)
    why = why or SR._log_stop(engine_log, "(shorts)")
    return SR._scenario("shorts", why is None, why or "the three short questions answered", speeds)


def scenario_first_long(srv: SR.StartedServer, port: int, engine_log: str) -> dict:
    """(first-long) a 24K-token FIRST question on a fresh start: no request before it (the first-request
    failures' shape - small_ram's (a) at the plan's 24K).  The text is built with a margin over the bound
    (LONG_PROMPT_TOKENS at call time); the server's own prompt_tokens is recorded when it reports one."""
    prompt = SR.long_prompt(LONG_PROMPT_TOKENS)
    a = SR.ask(port, [{"role": "user", "content": prompt}], max_tokens=64, timeout=SR.REQ_TIMEOUT, stream=True)
    why = SR.answer_verdict(a, "(first-long) the 24K first question", 0.0, engine_alive=srv.alive())
    speeds = {"ttft_s": a.ttft_s, "tok_s": a.tok_s, "n_tokens": a.n_tokens,
              "prompt_tokens": a.prompt_tokens, "prompt_chars": len(prompt)}
    note = "" if a.prompt_tokens is None else f" (the server's own prompt_tokens: {a.prompt_tokens})"
    if a.prompt_tokens is not None and a.prompt_tokens < MIN_PROMPT_TOKENS:
        why = why or (f"(first-long): the prompt was {a.prompt_tokens} tokens, under the "
                      f"{MIN_PROMPT_TOKENS} the plan names")
    why = why or SR._log_stop(engine_log, "(first-long)")
    return SR._scenario("first-long", why is None,
                        why or f"the first request was a {len(prompt)}-character read{note}", speeds)


def scenario_chat_beside(srv: SR.StartedServer, port: int, engine_log: str) -> dict:
    """(chat-beside) a chat beside that read: the 24K read is this start's first request (its own thread),
    the chat's turn 1 goes small_ram's C_TURN1_S (2 s) into it and turn 2 small_ram's C_PAUSE_S (3 s) after
    turn 1 came back - the first words, the pause and the speeds of each turn, written not judged.  The
    derived config carries --parallel at least 2 (SR.derived_cfg's parallel2), or no chat can run beside the
    read."""
    speeds, why = {}, None
    read_out = {}

    def run_read():
        read_out["a"] = SR.ask(port, [{"role": "user", "content": SR.long_prompt(LONG_PROMPT_TOKENS)}],
                               max_tokens=256, timeout=SR.REQ_TIMEOUT, stream=True)

    th = threading.Thread(target=run_read, daemon=True)
    t_start = time.time()
    th.start()

    def at(seconds: float):
        left = t_start + seconds - time.time()
        if left > 0:
            time.sleep(left)

    at(SR.C_TURN1_S)
    turn1 = SR.ask(port, [{"role": "user", "content": SR._SHORT_PROMPTS[0]}], max_tokens=64,
                   timeout=SHORT_TIMEOUT)
    speeds["turn1"] = {"ttft_s": turn1.ttft_s, "tok_s": turn1.tok_s, "n_tokens": turn1.n_tokens,
                       "at_s": time.time() - t_start}
    why = SR.answer_verdict(turn1, "(chat-beside) chat turn 1", 0.0, engine_alive=srv.alive())
    if why is None:
        pause_until = time.time() + SR.C_PAUSE_S
        left = pause_until - time.time()
        if left > 0:
            time.sleep(left)
        turn2 = SR.ask(port, [{"role": "user", "content": SR._SHORT_PROMPTS[1]}], max_tokens=64,
                       timeout=SHORT_TIMEOUT)
        speeds["turn2"] = {"ttft_s": turn2.ttft_s, "tok_s": turn2.tok_s, "n_tokens": turn2.n_tokens,
                           "at_s": time.time() - t_start, "pause_s": SR.C_PAUSE_S}
        why = SR.answer_verdict(turn2, "(chat-beside) chat turn 2", 0.0, engine_alive=srv.alive())
    th.join(timeout=SR.REQ_TIMEOUT)
    read = read_out.get("a")
    if read is not None:
        speeds["read"] = {"ttft_s": read.ttft_s, "tok_s": read.tok_s, "n_tokens": read.n_tokens}
        if why is None and not read.ok:
            why = f"(chat-beside) the read beside the chat failed: {read.error or 'the answer is empty'}"
    if why is None and not srv.alive():
        why = "(chat-beside) the engine ended"
    why = why or SR._log_stop(engine_log, "(chat-beside)")
    return SR._scenario("chat-beside", why is None,
                        why or "the chat's two turns answered beside the 24K read (first words and pause "
                               "recorded)", speeds)


def scenario_restart(srv: SR.StartedServer, port: int, engine_log: str, start_second,
                     deadline_at: float | None = None) -> dict:
    """(restart) a chat turn, the server stopped, a fresh start from the SAME derived config (same port, same
    session folder - SR.derived_cfg moved it under the work folder and the config file is the same one), the
    chat goes on: the follow-up on turn 1's history.  The cached rule (cached_verdict): the conversation was
    saved before the stop and taken back after it; the answered rule judges the follow-up.  start_second()
    starts and returns the restarted server (run_families' factory: it registers the server so the finally
    stops it however the run ends)."""
    speeds, why, note = {}, None, None
    srv2 = None
    a1 = SR.ask(port, [{"role": "user", "content": SR._SHORT_PROMPTS[0]}], max_tokens=64,
                timeout=SHORT_TIMEOUT)
    why = SR.answer_verdict(a1, "(restart) turn 1", 0.0, engine_alive=srv.alive())
    speeds["turn1"] = {"ttft_s": a1.ttft_s, "tok_s": a1.tok_s, "n_tokens": a1.n_tokens}
    if why is None:
        time.sleep(SAVE_WAIT_S)                     # the turn's save line's room (vision_smoke's wait)
        pre_text = _read_text(engine_log)
        srv.stop()
        srv2, ok, why2 = start_second()
        if not ok:
            why = f"(restart) the restarted server did not come up: {why2}"
        else:
            a2 = SR.ask(port, [{"role": "user", "content": SR._SHORT_PROMPTS[0]},
                               {"role": "assistant", "content": a1.text},
                               {"role": "user", "content": _RESTART_FOLLOW_UP}],
                        max_tokens=64, timeout=SHORT_TIMEOUT)
            why = SR.answer_verdict(a2, "(restart) the chat went on", 0.0, engine_alive=srv2.alive())
            speeds["turn2"] = {"ttft_s": a2.ttft_s, "tok_s": a2.tok_s, "n_tokens": a2.n_tokens}
            restores = []
            if _save_lines(pre_text):               # (no saves: nothing to restore - no poll to pay)
                restores = restore_evidence(srv2.log_path, deadline_at)
            cok, cwhy, cnote = cached_verdict(pre_text, restores)
            note = cnote
            why = why or cwhy
    why = why or SR._log_stop(engine_log, "(restart)")
    why = why or (SR._log_stop(srv2.log_path, "(restart)") if srv2 is not None else None)
    return SR._scenario("restart", why is None,
                        why or ("the chat went on after the restart" + (f"; {note}" if note else "")), speeds)


# ------------------------------------------------------------- one model's run
SCENARIOS = ("shorts", "first-long", "chat-beside", "restart")


def run_families(cfg_path, root, port: int, out_dir=None, deadline_s: float = DEADLINE_S, wait_s: float = 600.0,
                 python: str | None = None, work: pathlib.Path | None = None, keep_work: bool = False,
                 launcher=None) -> dict:
    """One model's four scenarios, in the plan's order (shorts, first-long, chat-beside, restart), each on its
    own fresh start the step stops again.  The result dict (also written to --out's families-<stem>.json): the
    model's name, the config, its family, every scenario's verdict, the elapsed seconds, and the whole's ok.
    `launcher` names the start command builder (root, python, cfg_path, port) -> cmd: server_cmd by default,
    the toy engine's mock_server_cmd in the tests (the plan's item 4)."""
    old_deadline = SR._DEADLINE
    root = pathlib.Path(root)
    cfg_path = pathlib.Path(cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    name = cfg.get("model_name") or cfg_path.stem
    family = MQ.family_of(cfg)
    python = python or sys.executable
    work = work or GW.default_work(root, "families-")
    GW.register(work)
    work.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    deadline_at = t_start + deadline_s
    started_servers = []                # (item 3: only the servers this run started are stopped, in the finally)
    results = {}
    notes = []

    def over() -> str | None:
        return ("the step's deadline is over" if time.time() >= deadline_at else None)

    def budget(what: str) -> dict | None:
        """The budget's FAIL (the plan's 6 minutes a model): a scenario that would run past it does not
        start, and the step FAILs with the figures."""
        if over():
            why = (f"({what}) the step's {deadline_s:.0f} s deadline is over "
                   f"({time.time() - t_start:.0f} s used): the scenario did not run")
            print(f"FAIL families [{name}] {why}", flush=True)
            return SR._scenario(what, False, why, {})
        return None

    # the port is the step's own: a server already answering on it is not stopped and not used (item 3)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            if r.status == 200:
                raise SystemExit(f"FAIL families [{name}]: the port {port} already answers /health - a server "
                                 f"this step did not start holds it; it is neither stopped nor used "
                                 f"(the plan's item 3: no step stops a server it did not start)")
    except SystemExit:
        raise
    except (urllib.error.URLError, OSError):
        pass

    SR._DEADLINE = deadline_at          # (ask()'s own deadline check: a hung request does not run the step
    try:                                #  past the plan's 6 minutes; restored in the finally)
        for key in SCENARIOS:
            b = budget(key)
            if b is not None:
                results[key] = b
                continue
            cfg_k = SR.derived_cfg(cfg, root, work, port, parallel2=(key == "chat-beside"))
            path_k = work / f"{key}.json"
            path_k.write_text(json.dumps(cfg_k, indent=1), encoding="utf-8")
            log_k = work / f"{key}-server.out"
            srv = SR.StartedServer((launcher or SR.server_cmd)(root, python, path_k, port), root, log_k, port,
                                   min(wait_s, max(1.0, deadline_at - time.time())), deadline_at)
            started_servers.append(srv)
            ok, why = srv.start()
            if not ok:
                results[key] = SR._scenario(key, False, f"({key}): the start failed: {why}", {})
                continue
            print(f"families [{name}] ({key}): started ({why})", flush=True)
            if key == "shorts":
                results[key] = scenario_shorts(srv, port, str(log_k))
            elif key == "first-long":
                results[key] = scenario_first_long(srv, port, str(log_k))
            elif key == "chat-beside":
                results[key] = scenario_chat_beside(srv, port, str(log_k))
            else:
                cmd_k = (launcher or SR.server_cmd)(root, python, path_k, port)
                log2 = work / "restart2-server.out"

                def start_second(_cmd=cmd_k, _log2=log2):
                    srv2 = SR.StartedServer(_cmd, root, _log2, port,
                                            min(wait_s, max(1.0, deadline_at - time.time())), deadline_at)
                    started_servers.append(srv2)
                    ok2, why2 = srv2.start()
                    return srv2, ok2, why2

                results[key] = scenario_restart(srv, port, str(log_k), start_second, deadline_at)
            print_result(name, key, results[key])
            srv.stop()
    finally:
        for s in started_servers:
            s.stop()                      # (idempotent: a server already stopped stays stopped)
        SR._DEADLINE = old_deadline

    elapsed = time.time() - t_start
    ok = all(r.get("ok") for r in results.values()) and len(results) == len(SCENARIOS)
    result = {"model": name, "config": str(cfg_path), "family": family, "scenarios": results, "notes": notes,
              "elapsed_s": round(elapsed, 1), "deadline_s": deadline_s, "ok": ok}
    if out_dir:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"families-{cfg_path.stem}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        # (the step's logs out with it: the work folder goes when the run ends - the gate's rule, PLAN
        #  gate-tool-fixes-1311 item 1 - so the logs a FAIL points at are copied to --out first)
        for lg in sorted(work.glob("*-server.out")) + sorted(work.glob("*.json")):
            try:
                shutil.copy2(lg, out_dir / f"families-{cfg_path.stem}-{lg.name}")
            except OSError:
                pass
    print(f"families [{name}] ({family}): {'PASS' if ok else 'FAIL'} ({elapsed:.0f} s of {deadline_s:.0f} s"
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
    print(f"{verdict} families [{name}] ({key}): {r.get('why', '')}"
          f"{(' | ' + '; '.join(bits)) if bits else ''}", flush=True)


# ------------------------------------------------------------- the entry
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="the install (the tree)")
    ap.add_argument("--config", type=pathlib.Path, default=None, help="the model's config")
    ap.add_argument("--list-models", action="store_true",
                    help="print 'name<TAB>config<TAB>model-path<TAB>family' lines - every installed model whose "
                         "family is host-default (DEFAULT_HOST/HOST_DEFAULT True) or named with --families - "
                         "and exit")
    ap.add_argument("--cards", type=int, default=None, help="the host's card count (the Inkling variant's pick "
                                                            "with --list-models)")
    ap.add_argument("--families", action="append", default=None,
                    help="a family to run beside the host-default ones (comma-separated, repeatable)")
    ap.add_argument("--port", type=int, default=8092, help="the gate's own port (never production's)")
    ap.add_argument("--python", default=sys.executable, help="the server's Python (the setup's venv)")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="the gate's own out dir: the run's JSON "
                                                                    "goes there (families-<stem>.json)")
    ap.add_argument("--work", type=pathlib.Path, default=None)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--deadline-s", type=float, default=DEADLINE_S,
                    help="the whole of the step for one model (the plan: 6 minutes a model)")
    ap.add_argument("--wait-s", type=float, default=600.0, help="one start's wait for /health")
    a = ap.parse_args()
    GW.set_keep(a.keep_work)
    fams = [f for s in (a.families or []) for f in s.split(",")]
    if a.list_models:
        runs, skipped = select_models(a.root, fams, a.cards)
        for name, cfg, model, family in runs:
            print(f"{name}\t{cfg}\t{model or ''}\t{family}")
        for name, why in skipped:
            print(f"SKIP families [{name}]: {why}", file=sys.stderr)
        return 0
    if not a.config:
        ap.error("--config is needed (or --list-models)")
    result = run_families(a.config, a.root, a.port, out_dir=a.out, deadline_s=a.deadline_s, wait_s=a.wait_s,
                          python=a.python, work=a.work, keep_work=a.keep_work)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(GW.run_main(main))