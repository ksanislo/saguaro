#!/usr/bin/env python3
"""scratch/save-tuning/agent_replay.py - the agent-like replay behind save-tuning's card run (PLAN-save-tuning
step 4): N conversations (the box's slots), each T turns, a pause of --pause-min..--pause-max s between turns -
the shape the write-behind delay's drops target (a conversation that comes back within the delay never gets its
save written) - and every request streamed, so the run reports time-to-first-token per turn: the figure a dropped
save shows up in (the conversation's file is behind, the restore re-reads).  One policy per run, same seed every
policy: the pauses and the filler are drawn from the seed alone, so the table compares policies on identical
traffic.

    python3 scratch/save-tuning/agent_replay.py --port 8391 --convs 12 --turns 3 --seed 7 \
        --out scratch/save-tuning/card/today.json

card_run.py drives it as a library (run_replay); standalone it answers against a server that is already up
(cardrun's test copy, or the live one - it only speaks HTTP to --port).  stdlib + cardrun (tools/card_tests):
no GPU, no server of its own."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "card_tests"))
import cardrun  # noqa: E402

# the filler's corpus: agent-shaped lines (a queue worker reporting status), drawn deterministically per
# (conversation, turn) so every policy sees the same messages
FILLER = [
    "The batch finished; three items were retried and two moved on.",
    "Check the queue again - the upstream job left a partial result.",
    "Summarise what changed since the last turn and what is still open.",
    "The fetch returned 404; retry with the alternate mirror and note it.",
    "Write the result to the report file and continue with the next item.",
    "Two of the shards disagree; recompute the third and compare.",
    "The schedule slipped; pull the earlier window and re-run the check.",
    "List the pending items by age and pick the oldest for the next pass.",
    "The validator rejected the last entry; show the diff and fix it.",
    "Nothing new upstream; keep the loop alive and re-check in the next turn.",
    "Compress the intermediate files and free the temporary directory.",
    "The peer node timed out; fall back to the local copy and log the fallback.",
    "Draft the status line for the dashboard from this turn's numbers.",
    "The index rebuild is halfway; report progress and the remaining shards.",
    "Close the ticket if the check passes, otherwise attach the log and keep it open.",
    "Run the consistency scan over the last hour and report any drift.",
]

SYSTEM = ("You are a background worker on a queue. Each turn: read the new instruction, do the step, "
          "report briefly. Never ask questions; the queue ends when the instruction says so.")


def _filler(conv: int, turn: int, tokens: int, seed: int) -> str:
    """~tokens of deterministic agent-shaped filler for one turn's user message."""
    rng = random.Random(seed * 1000003 + conv * 10007 + turn * 101)
    words = max(24, tokens * 3 // 4)          # ~1.33 tokens per word: the filler is plain prose
    out = []
    n = 0
    while n < words:
        line = rng.choice(FILLER)
        out.append(line)
        n += len(line.split())
    return f"Turn {turn + 1} update:\n" + "\n".join(out)


def _pct(sorted_vals: list, q: float) -> float:
    """Nearest-rank percentile (park_beside_stream's stats rule)."""
    if not sorted_vals:
        return 0.0
    i = max(0, min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def _agg(vals: list) -> dict:
    s = sorted(vals)
    if not s:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    return {"n": len(s), "p50": round(_pct(s, 0.50), 3), "p95": round(_pct(s, 0.95), 3),
            "max": round(s[-1], 3), "mean": round(sum(s) / len(s), 3)}


def one_turn(port: int, messages: list, max_tokens: int, model: str | None, timeout: int) -> dict:
    """One streamed request: (ttft_s, total_s, chars).  cardrun's stream_tokens gives the arrival time of
    every token delta; the first one is the time-to-first-token."""
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if model:
        body["model"] = model
    first: list = []
    t0 = time.monotonic()

    def on_token(n: int, t: float) -> None:
        if not first:
            first.append(t)

    text = cardrun.stream_tokens(port, body, on_token)
    t1 = time.monotonic()
    return {"ttft_s": (first[0] - t0) if first else (t1 - t0), "total_s": t1 - t0, "chars": len(text),
            "text": text}


def run_replay(port: int, convs: int = 12, turns: int = 3, pause_min: float = 3.0, pause_max: float = 120.0,
               seed: int = 7, max_tokens: int = 256, tokens: int = 1500, model: str | None = None,
               timeout: int = 1800, on_request=None) -> dict:
    """The replay itself: `convs` conversations run concurrently (one thread each - the box's slots feel the
    pressure the same way the engine does), each `turns` turns with a uniform(pause_min, pause_max) s pause
    between them.  on_request(dict) is called per finished request (card_run's progress lines).  Returns the
    per-request list and the aggregates: first_ttft / return_ttft (turn > 1 - the conversations coming back,
    the figure the delay policy's drops cost)."""
    model = model or cardrun.model_id(port)
    requests: list = []
    wall0 = time.monotonic()

    def one_conv(conv: int) -> None:
        rng = random.Random(seed * 1000 + conv)          # this conversation's pauses, alone: deterministic
        hist = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Task {conv}: work the queue; report each turn. Begin."}]
        for turn in range(turns):
            if turn:
                time.sleep(rng.uniform(pause_min, pause_max))   # the conversation goes away; the delay's target
                hist.append({"role": "user", "content": _filler(conv, turn, tokens, seed)})
            try:
                r = one_turn(port, hist, max_tokens, model, timeout)
                rec = {"conv": conv, "turn": turn + 1, "ttft_s": round(r["ttft_s"], 3),
                       "total_s": round(r["total_s"], 3), "chars": r["chars"], "err": None}
                hist.append({"role": "assistant", "content": r["text"]})
            except Exception as e:                       # one failed turn does not end the conversation
                rec = {"conv": conv, "turn": turn + 1, "ttft_s": 0.0, "total_s": 0.0, "chars": 0,
                       "err": f"{type(e).__name__}: {e}"[:200]}
            requests.append(rec)
            if on_request:
                on_request(rec)

    with ThreadPoolExecutor(max_workers=convs) as pool:
        list(pool.map(one_conv, range(convs)))

    ok = [r for r in requests if not r["err"]]
    first = _agg([r["ttft_s"] for r in ok if r["turn"] == 1])
    ret = _agg([r["ttft_s"] for r in ok if r["turn"] > 1])
    return {"model": model, "convs": convs, "turns": turns, "seed": seed,
            "pause_min": pause_min, "pause_max": pause_max, "max_tokens": max_tokens, "tokens": tokens,
            "wall_s": round(time.monotonic() - wall0, 1),
            "errors": sum(1 for r in requests if r["err"]),
            "first_ttft": first, "return_ttft": ret, "requests": requests}


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="scratch/save-tuning/agent_replay.py",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, required=True, help="the server's port (cardrun's test copy or the live one)")
    ap.add_argument("--convs", type=int, default=12, help="conversations at once (the plan: 12 slots)")
    ap.add_argument("--turns", type=int, default=3, help="turns per conversation")
    ap.add_argument("--pause-min", type=float, default=3.0, help="the shortest pause between turns (s)")
    ap.add_argument("--pause-max", type=float, default=120.0, help="the longest pause between turns (s)")
    ap.add_argument("--seed", type=int, default=7, help="the replay's seed: same seed, same traffic")
    ap.add_argument("--max-tokens", type=int, default=256, help="each answer's cap")
    ap.add_argument("--tokens", type=int, default=1500, help="each turn's user message, in ~tokens")
    ap.add_argument("--model", default=None, help="the model id (default: the server's)")
    ap.add_argument("--timeout", type=int, default=1800, help="one request's timeout (s)")
    ap.add_argument("--out", default=None, help="write the whole result (per-request + aggregates) here")
    a = ap.parse_args(argv[1:])
    rep = run_replay(a.port, convs=a.convs, turns=a.turns, pause_min=a.pause_min, pause_max=a.pause_max,
                     seed=a.seed, max_tokens=a.max_tokens, tokens=a.tokens, model=a.model, timeout=a.timeout,
                     on_request=lambda r: print(f"  conv {r['conv']:2d} turn {r['turn']}: ttft {r['ttft_s']:.2f s}"
                                                + (f"  ERR {r['err']}" if r["err"] else ""), flush=True))
    print(f"replay: {a.convs} conversations x {a.turns} turns, pauses {a.pause_min:g}-{a.pause_max:g} s, "
          f"seed {a.seed}; wall {rep['wall_s']:.0f} s, {rep['errors']} error(s)")
    print(f"  first-turn TTFT:  p50 {rep['first_ttft']['p50']:.2f} s  p95 {rep['first_ttft']['p95']:.2f} s  "
          f"max {rep['first_ttft']['max']:.2f} s  (n={rep['first_ttft']['n']})")
    print(f"  return TTFT:      p50 {rep['return_ttft']['p50']:.2f} s  p95 {rep['return_ttft']['p95']:.2f} s  "
          f"max {rep['return_ttft']['max']:.2f} s  (n={rep['return_ttft']['n']})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"  wrote {a.out}")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))