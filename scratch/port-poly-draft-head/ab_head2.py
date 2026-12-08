#!/usr/bin/env python3
"""scratch/port-poly-draft-head/ab_head2.py - the SAGUARO_MTP_HEAD2 card check: on one card, does the Qwen4-35B-A3B
MTP drafter's 2-bit draft head (PolyStrata's ef3f90eab, ported) answer the SAME and how fast, on versus off?

    CFG=/path/saguaro-qwen4-35b-a3b.json SAGUARO_TEST_EXE=/path/build-cuda \
        ./scratch/port-poly-draft-head/ab_head2.py --port 8391 [--pairs 3] [--max-tokens 150] [--out DIR]

It measures, it does not decide (the p40_sweep philosophy): the switch CHANGES THE GUESSES, so the answers are
expected to be equal on most prompts and to turn on the few where two tokens are close (upstream documents the
flips; the verify window decides every emitted token).  What the manager grades is the pair of numbers per prompt:
the decode tok/s on versus off (their RTX 4060: Russian +22 %, Japanese +7 %, Chinese +4 %, English within the
spread) and the answer-identity rate.

The tool runs the SAME config twice per pair - a test copy each time (cardrun: its own log and session folder, no
api_key, the TEST build's exe when SAGUARO_TEST_EXE names one) - with the switch set EXPLICITLY per arm (the off
arm "0", never unset: p40_sweep's lesson), the pair's order rotated so a warming card cannot favour an arm.  Each
run asks five fixed greedy prompts - Russian, Japanese, Chinese, English and a code question, the languages the
switch is for (tokens past the draft head's first-65536 prefix are about half of Russian text and 40-80% of
Korean, Arabic or Japanese) - and reads the engine's own facts out of its log.  The QFN engine under serve speaks
the batch protocol (serve/qfn_engine.py: BGEN / BDONE), so the per-request facts are the BDONE lines - the slot's
generated count, finish, decode ms and the drafts accepted / offered tail (generate.cpp:14841's bdone_stats) -
plus the bind line that says whether the 2-bit copy actually took ("the draft's guesses from a 2-bit copy") or
was refused ("SAGUARO_MTP_HEAD2=1 refused: ...").  An on-arm that was refused is a tool FAIL (it would measure
off against off), not a result.  The config's own args are kept as they are (the arms differ in the switch and
nothing else), --batch-mtp included: both arms then run the same draft path and the BDONE tails compare like
with like.

Exit: 0 the measurement ran (answers may differ - that is the measurement); 1 a run failed or the on-arm did not
activate the switch; 2 a bad shape / config.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "card_tests"))
import cardrun                     # noqa: E402

# the five prompts: the switch's own languages (upstream's evidence: RU / JA / ZH / EN) plus code
PROMPTS = [
    ("ru", "Напиши короткий детективный рассказ на русском языке (около 150 слов) с неожиданной развязкой. "
           "Только рассказ, без пояснений."),
    ("ja", "日本語で短い探偵物語を書いてください（約150文字）。意外な結末をつけてください。物語のみ。"),
    ("zh", "用中文写一个短的侦探故事（约150字），要有出人意料的结局。只写故事，不要解释。"),
    ("en", "Write a short detective story in English (about 150 words) with an unexpected ending. Story only."),
    ("code", "Write a Python function `lcs(a, b)` returning the length of the longest common subsequence of two "
             "strings. Code only, no explanation."),
]

INFO_RE = re.compile(r"\bmtp=(\d+)\b")
# the engine's per-request line under serve (the batch protocol, serve/qfn_engine.py): BDONE <slot> <generated>
# <finish> <decode_ms> <hits> <lookups> <drafts accepted> <drafts offered> - the tail is bdone_stats
# (engines/qfn/src/program/generate.cpp:14841), the slot's own figures
BDONE_RE = re.compile(r"^BDONE\s+(\d+)\s+(\d+)\s+(\S+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)")
HEAD2_ON_RE = re.compile(r"the draft's guesses from a 2-bit copy of the output matrix")
HEAD2_OFF_RE = re.compile(r"SAGUARO_MTP_HEAD2=1 refused: ([^\n]*)")


def bdone_facts(engine_log: str) -> list:
    """One dict per BDONE line, in order: the run's per-request drafts and decode time."""
    out = []
    for line in engine_log.splitlines():
        m = BDONE_RE.match(line)
        if m:
            out.append({"generated": int(m.group(2)), "decode_ms": float(m.group(4)),
                        "accepted": int(m.group(7)), "offered": int(m.group(8))})
    return out


def head2_state(engine_log: str) -> str:
    """What the engine's bind said about the switch: 'on', 'refused: <reason>', or 'not active'."""
    refused = HEAD2_OFF_RE.search(engine_log)
    if refused:
        return "refused: " + refused.group(1).strip()
    if HEAD2_ON_RE.search(engine_log):
        return "on"
    return "not active"


def tok_s(fact: dict) -> float | None:
    if fact.get("decode_ms", 0) and fact.get("generated", 0):
        return fact["generated"] / (fact["decode_ms"] / 1000.0)
    return None


def run_variant(tag: str, cfg: dict, out: Path, port: int, exe: str | None, max_tokens: int, head2: str) -> dict:
    """One run of the A/B: a test copy of `cfg` on `port` with SAGUARO_MTP_HEAD2=<head2> in its engine env, asked
    PROMPTS greedily.  Returns the per-prompt answers, the per-prompt DONE facts and the bind's head2 state."""
    run_out = out / tag
    run_out.mkdir(parents=True, exist_ok=True)
    tc = cardrun.test_config(cfg, run_out, port, exe=exe)
    env = dict(tc.get("env") or {})
    env["SAGUARO_MTP_HEAD2"] = head2          # explicit per arm, never unset (p40_sweep's lesson)
    tc["env"] = env
    cfg_path = run_out / "config.json"
    cfg_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")
    mc = 32768
    args = tc.get("args") or []
    for flag in ("--max-context", "--ctx"):
        if flag in args and args.index(flag) + 1 < len(args) and str(args[args.index(flag) + 1]).isdigit():
            mc = int(args[args.index(flag) + 1])
    srv = cardrun.CardServer(cfg_path, port, run_out)
    try:
        srv.start()
        srv.wait_ready()
        model = cardrun.model_id(port)
        answers, facts = [], []
        for name, text in PROMPTS:
            pc, _ = cardrun.tokenize_count(port, [{"role": "user", "content": text}])
            why = cardrun.context_guard(mc, pc, max_tokens)
            if why:
                raise RuntimeError(f"{tag}: {why}")
            reply = cardrun.ask(port, {"model": model, "temperature": 0, "max_tokens": max_tokens,
                                       "messages": [{"role": "user", "content": text}]})
            got, finish, _ = cardrun.answer_of(reply)
            answers.append({"name": name, "text": got, "finish": finish})
        log = srv.read_engine_log()
        facts = bdone_facts(log)
        if len(facts) != len(PROMPTS):
            raise RuntimeError(f"{tag}: the engine logged {len(facts)} BDONE lines for {len(PROMPTS)} requests")
        return {"answers": answers, "facts": facts, "head2": head2_state(log),
                "mtp": (INFO_RE.search(log).group(1) if INFO_RE.search(log) else None)}
    finally:
        srv.stop()


def main(argv: list) -> int:
    a = cardrun.parse_common("ab_head2", argv, extra=[
        (["--pairs"], {"type": int, "default": 3, "help": "interleaved on/off pairs (default 3)"}),
        (["--max-tokens"], {"type": int, "default": 400, "help": "each prompt's answer cap (400 lets the stories "
                                                                 "stop naturally; tok/s is a rate either way)"}),
    ], desc=__doc__)
    out = Path(a.out)
    if str(out) in ("", ".", ".."):
        print("--out wants a dedicated folder", file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if cardrun.family_of(cfg) != "qfn":
            raise ValueError(f"this check is for the QFN engine (Qwen4's MTP); {a.config} is "
                             f"{cardrun.family_of(cfg)}")
        ca = cfg.get("args") or []
        if "--mtp" not in ca[:-1]:
            raise ValueError("the config has no --mtp: the MTP drafter (and with it the 2-bit head) is not loaded")
        if "--mtp-draft-vocab" in ca[:-1]:
            raise ValueError("the config carries --mtp-draft-vocab: the switch refuses a draft vocabulary subset "
                             "(drop the subset or test without it)")
        if "--mtp-q4" in ca[:-1]:
            raise ValueError("the config carries --mtp-q4: the switch refuses a Q4_0 re-quantized head (drop it "
                             "or test the two separately)")
        if "--mtp-max-t" in ca[:-1] and ca[ca.index("--mtp-max-t") + 1] == "1":
            raise ValueError("the config's --mtp-max-t is 1: the window is one token and the block does not guess")
        exe = cardrun.test_exe(cfg)
        exe_lbl = exe or "the config's own"
        print(f"ab_head2: config {a.config} on :{a.port}, exe {exe_lbl}, pairs {a.pairs}, "
              f"max_tokens {a.max_tokens}, out {out}", flush=True)
        per = {name: {"off": [], "on": [], "same": 0} for name, _ in PROMPTS}
        for pair in range(1, a.pairs + 1):
            order = ("off", "on") if pair % 2 == 1 else ("on", "off")   # the order rotated, as p40_sweep's
            runs = {}
            for arm in order:
                runs[arm] = run_variant(f"pair{pair}-{arm}", cfg, out, a.port, exe, a.max_tokens,
                                        "1" if arm == "on" else "0")
                st = runs[arm]["head2"]
                print(f"pair {pair} {arm}: head2 {st}" + (f", INFO mtp={runs[arm]['mtp']}"
                      if runs[arm]["mtp"] else ""), flush=True)
                if arm == "on" and st != "on":
                    print(f"FAIL: the on-arm did not activate the switch (head2 {st}) - it would measure off "
                          f"against off; fix the config or the card and re-run", file=sys.stderr)
                    return 1
            for i, (name, _) in enumerate(PROMPTS):
                off, on = runs["off"], runs["on"]
                t_off, t_on = tok_s(off["facts"][i]), tok_s(on["facts"][i])
                same = off["answers"][i]["text"] == on["answers"][i]["text"]
                per[name]["off"].append(t_off)
                per[name]["on"].append(t_on)
                per[name]["same"] += 1 if same else 0
                d = (f"{(t_on - t_off) / t_off * 100.0:+.1f}%"
                     if t_off and t_on else "?")
                cut = (" [capped at max_tokens]" if "length" in (off["answers"][i]["finish"],
                                                                 on["answers"][i]["finish"]) else "")
                print(f"  {name}: off {t_off if t_off is not None else '?'} vs on "
                      f"{t_on if t_on is not None else '?'} tok/s ({d}); drafts "
                      f"{off['facts'][i]['accepted']}/{off['facts'][i]['offered']} -> "
                      f"{on['facts'][i]['accepted']}/{on['facts'][i]['offered']}; answers "
                      f"{'same' if same else 'DIFFER'}{cut}", flush=True)
        print("\nsummary (the manager grades these; near-tie answer flips are expected - the switch changes the "
              "guesses, the verify window decides):", flush=True)
        total = same_total = 0
        for name, _ in PROMPTS:
            offs = [t for t in per[name]["off"] if t]
            ons = [t for t in per[name]["on"] if t]
            mean = lambda xs: sum(xs) / len(xs) if xs else None   # noqa: E731
            m_off, m_on = mean(offs), mean(ons)
            d = (f"{(m_on - m_off) / m_off * 100.0:+.1f}%" if m_off and m_on else "?")
            same_total += per[name]["same"]
            total += a.pairs
            print(f"  {name}: off {m_off if m_off is not None else '?'} vs on "
                  f"{m_on if m_on is not None else '?'} tok/s ({d}); answers same in "
                  f"{per[name]['same']}/{a.pairs} pairs", flush=True)
        print(f"exactness: identical answers in {same_total}/{total} prompt-runs (the rest are near-tie flips - "
              f"upstream documents them; a flip is not a failure)", flush=True)
        return 0
    except Exception as e:                     # a dead load, a refused port, a missing model: the reason, not a stack
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))