# REPORT-c1-card-checks - today's card checks as reusable tools (Saguaro 1.2.8)

PLAN-c1-card-checks.md, carried out on branch `saguaro/q1-c1-card-checks` on top of `c9d5bd9f5`.
Four hand runs the manager did on 12-02 (ref/pause_check.py, ref/mortar-h5.sh, ref/mortar-batch129b.sh,
ref/mortar-l11.sh) are now `tools/card_tests/` commands: each takes a run config and a port, starts a test
copy of that config on the port, prints ONE PASS/FAIL line with the evidence (the engine/server log lines it
relies on), and stops the server by port owner. No GPU was touched here: the tools were built and tested on
CPU only; the card runs are the manager's (listed below).

## What changed, commit by commit

1. **1d63942d7 - tools/card_tests/cardrun.py**, the one small helper the four share:
   * `test_config()` writes the test copy the way tools/card_tests/layer_pause.sh does: its own engine log
     and session/slot folder under `--out` (a `--session-dir` in args for QFN; HY4_SLOT_DIR /
     SAGUARO_MM3_SLOT_DIR / SAGUARO_IK2_SLOT_DIR / SAGUARO_DS4_SLOT_DIR in env for the others), the
     `api_key` dropped, the port set - the run config itself is only read;
   * `CardServer` starts it with `-m serve.server --config ... --port ...`, waits with health.sh's rule in
     python (ready / failed-at-once / loading), stops by port owner (ss, then lsof - the engine child
     outlives the launcher), and `restart()` for the save/restore check;
   * the hand runs' lessons as functions the tools call: `test_exe()` (SAGUARO_TEST_EXE points "exe" at the
     TEST build - a binary path, or a build folder the config's exe basename is looked up in, the mortar
     runs' shape), `raise_context()` (only ever raises --ctx/--max-context) and `context_guard()` (a prompt
     that would not fit is said BEFORE the request - never shrink the context under the prompt),
     `kv_streaming_guard()` (a bare --kv-streaming is refused: it takes a value);
   * shared `ask` / `stream_tokens` / `answer_of` (cached_tokens) / `tokenize_count` / `verdict` (the one
     PASS/FAIL line).
2. **65a578f19 - pause.py**: a low request (temperature 0) cut by a normal one mid-answer (its 30th token)
   or mid-read (3 s into a ~8000-token prompt sized by the server's own /tokenize); the low answer must come
   back identical to an uncut control's. Evidence: `[saguaro] priority: a low answer paused at N tokens ...`
   / `a low prompt read paused at X of Y prompt tokens` + `the low prompt read continued: K of Y tokens
   reused` (or the numberless wording); a missing pause line is named as the FAIL (the engine's READY must
   say `pause`).
3. **3e8c3a781 - save_restore.py**: turn 1 on a ~3000-token conversation, a displacing chat, the server
   restarted (same test config, its slot folder under --out), turn 2 replays the conversation and must read
   it back: `read back a saved conversation of N tokens in T s` (src/mm3/mm3_main.cpp, src/hy4/hy4_main.cpp;
   QFN says it as its session events - "reading ... back from disk" / "switched to ... from disk") and
   `usage.prompt_tokens_details.cached_tokens > 0`. `--kv-streaming on|off` sets the flag WITH its value.
4. **bade2cf11 - end_marker.py**: two short questions; every answer must end naturally (finish_reason
   `stop`, not `length`) with the family's turn marker never in the text (cardrun.END_MARKERS - Ling's
   `<|role_end|>`, the l10 incident's token - GLM, DeepSeek, MiniMax, Inkling, QFN theirs; `--marker` adds
   one), and any token-shaped text (`<| .. |>`, `<｜ .. ｜>`) fails whatever the family - the hy4-tagged
   `<｜hy_end:..｜>` a fixed list cannot spell.
5. **a790d0078 - elastic_start.py**: `--ctx` raises the context to the ceiling (never below the prompt), the
   engine's elastic line is read from its own log (`ling elastic: kv=on ...`; an OFF line - `kv=off`,
   `elastic KV rows off` - condemns the start), the VRAM after the load, one ~8000-token read, the VRAM
   again: the footprint must have GROWN (the elastic rule - context not in use costs nothing). Figures from
   the server's own /metrics gpu_map where the engine prints VRAM lines, else the card's own tool
   (nvidia-smi / rocm-smi, the hand run's rocm-smi row).
6. **a2195e509 - tools/card_tests/test_card_checks.py**: the CPU tests (below).

## Files

* new: tools/card_tests/cardrun.py, pause.py, save_restore.py, end_marker.py, elastic_start.py,
  test_card_checks.py
* nothing else touched: no serve/ file, no engine source, no docs/CHANGELOG (the plan asked for tools and
  CPU tests only) - so no `tools/saguaro/extract_qfn_engine.py` run was owed (serve/qfn_engine.py is not in
  any diff).

## Tests run (one module at a time, CPU only)

* `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_card_checks.py` - **36 tests, OK** (~1 s).
  Argument handling (every tool wants CONFIG + --port, argparse exit 2 without them; a non-numeric port
  too), the config surgery (key dropped, log / session-dir / slot env moved, run config untouched,
  SAGUARO_TEST_EXE as path and as build folder, bare --kv-streaming refused and repaired with its value,
  raise_context never shrinks, context_guard, family_of, answer_of's cached_tokens), health_status over a
  fake /health (ready / failed-at-once / a loading line that merely mentions "failed" stays loading / a
  closed port is loading - the states tools/test_card_tools.py pins for health.sh), and the PASS/FAIL
  parsing on recorded log snippets: the pause lines (answer / read + the reused resume; a missing pause line
  named), mm3's read-back note and QFN's session events, the `<|role_end|>` leak and the hy4-tagged marker
  caught by shape, a finish `length` refused, ling's `kv=on` against `kv=off` / hy4's elastic-rows-off, a
  refused granule counted, the VRAM grow verdict from a /metrics gpu_map.
* `py_compile` clean on all five modules; each tool's `--help` runs; a missing config answers one
  `FAIL: FileNotFoundError ...` line (rc 1), not a traceback.

## Left to the manager (GPU - nothing here ran a card)

The tools were never run against a live engine in this worktree (no GPU, no model): the CPU tests pin the
arguments and the parsing, not the card behaviour. The card rows owed:

* `pause.py` on a pause-capable engine, both modes (`--mode answer`, `--mode read`): the pause line lands,
  the resume says reused > 0, and the cut answer equals the control.
* `save_restore.py` on maya-mm3 (streamed and resident, the 86f5d7663 FIX-FIRST repro: `--kv-streaming on`
  with the drafter off and on), saguaro-hy4, saguaro-ik2, saguaro-ds4 and a QFN config: the read-back line
  and cached_tokens > 0 after the restart.
* `end_marker.py` on saguaro-ling (the l10 incident re-run, short and past the trained length) and one row
  per other family.
* `elastic_start.py` on saguaro-ling HIP (the l11 row: `ling elastic: kv=on` at the load, VRAM after load
  vs after the 8K read, the grow, a refused grow named) and the CUDA regressions (T4), plus hy4/ik2/glm
  rows where the engine prints VRAM lines (the /metrics path) and where it does not (the smi path).
* the tools' own stop-by-port-owner on a box where a previous run's engine child outlived its launcher.

## Open questions

1. elastic_start.py's grow check falls back to the card's used bytes (nvidia-smi / rocm-smi) for engines
   that print no VRAM lines (saguaro-ling today) - on a shared card another process's memory moves that
   figure. Should the tool refuse to judge the grow when the engine says no `kv` part, or is the hand run's
   "print both figures" enough and the manager reads them?
2. pause.py's read mode expects a `prompt read continued` line; an engine whose READY says no `keepread`
   legitimately has none (its cut read is dropped). The FAIL names the missing line - should the tool read
   READY's words (via /metrics' engine facts) and call that mode N/A instead?
3. save_restore.py assumes the engine saves the displaced conversation. QFN saves on its own schedule
   (turn / exit / park); a QFN config without SAGUARO_TURN_SAVE may legitimately show no save line before
   the restart. Should the tool set SAGUARO_TURN_SAVE=1 in the test copy's env for qfn configs?
4. end_marker.py's generic `<| .. |>` shape check could fail an answer that legitimately prints such text
   (rare); there is no --allow-raw escape. Keep it strict?
5. The four tools print the exe they started, but nothing pins SAGUARO_TEST_EXE actually exists - a wrong
   path fails at the load (the failed /health names the log). Worth an existence check in test_exe()?
