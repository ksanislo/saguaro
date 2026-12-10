# REVIEW-RESULT-port-qwen4-tool-markup

VERDICT: MERGE-WITH-NITS - no blocking or major finding; two nits, neither needing a code change.

Reviewed read-only: `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (5 commits: the WIP c5a5128272, the
three steps ccfaf4cc37 / a458747d97 / 9843a0bcf7, the report 18435f332f) against PLAN-port-qwen4-tool-markup.md and
REPORT-port-qwen4-tool-markup.md. Only this file written; no code touched, nothing committed but this file. All
verification CPU-only - no GPU of any kind (no engine, no CUDA/HIP binaries, no nvidia-smi).

## Findings

### Blocking / major

None.

### Nits (non-blocking)

1. **Stale line citation in the report** - REPORT-port-qwen4-tool-markup.md:174-175 (open question 1) cites the
   `_TOOL_PROTOCOL_MARKUP` sites as "frontend.py:862/:1815". In HEAD the regex is defined at serve/frontend.py:862
   (correct) but its use in `_raw_prefix` is at serve/frontend.py:1823 - :1815 was correct in the WIP file
   (c5a5128272), before step 1's insertions shifted it. Report prose only; no code impact.
2. **The drop-on-any-call assumption, for the record** - the hold drops on ANY announced or parsed call
   (serve/frontend.py:1805, :2221), so a dead block for tool A followed by a real call for tool B drops A's block.
   This is upstream PR 598's behaviour (their hold is dropped by a following call too) and the report states the
   rationale ("the block is the same call written as markup", REPORT :43-45). Noted, no action owed.

### Considered and ruled out (so the next reviewer need not redo it)

* **Deferred-flush vs the quoted-call rule (Strata #1058)** - the content-branch flush (serve/frontend.py:2091-2094)
  defers the block while the buf is a call-mark prefix or starts with a mark, and the `i < 0` branch (:2133-2137)
  holds whitespace and an arriving mark with it. An order inversion (the held block released after text that
  follows it) cannot occur: a block is held only if its own mark was NOT quoted as inside code (otherwise it never
  reaches the malformed arm, :2193), and nothing between the held block and a following mark changes the
  fence/inline-code state - the held text bypasses `_track` (the disclosed edge, REPORT :88-91), and any other
  continuing text flushes the block first at :2091-2094. So `in_code` at the next mark equals it at the held
  block's mark. Verified by reading `_feed`'s content branch end to end.
* **`_release_raw` restructure** (serve/frontend.py:1774-1783) - with nothing held the return is identical to the
  old `[]` on both the holding-true and holding-false paths; the flush adds events only when a block is held, which
  is the fix itself. The finished-guard moved ahead of the holding check but keeps the same result.
* **finish()/release() ordering** - the held block goes out before the `dsml.finish()` / `dsml.release()` output
  (:2234-2235, :1780-1782); pre-fix the block went out at the malformed arm, i.e. also before any finish/release
  output - the same relative order, only later in time (disclosed, REPORT :82-85).
* **The non-finite release path** (server.py:8188: release then raise, no finish()) - `_release_raw`'s flush covers
  it ("what was written stands"); the report discloses it is verified by code reading, not pinned by a test
  (REPORT :186-188). Agree - the path needs an engine fault and the flush is the same call finish() uses.
* **Logging / stdout** - `parser.malformed` still gets the body at hold time (serve/frontend.py:2203, before the
  :2210 hold), so the server's malformed log line (server.py:6900-6905, drained at :8084 and :8318) is unchanged;
  the diff adds no print, no thread, no lock, and touches no lock nesting. The Serving test's `threading.Event`
  is the existing Service.run cancel argument.

## Verification performed

1. **The new module**: `serve.test_qwen4_tool_markup` - 8/8 OK.
2. **The report's "tests catch the bug" claims, reproduced without touching a tracked file**: the pre-fix parser
   (39e2655b) and the WIP parser (c5a5128272) loaded in-process from scratch copies
   (scratch/review-prefix/run_old.py): pre-fix 5 of 8 fail, WIP 3 of 8 fail, HEAD 8 of 8 - exactly REPORT :63-65
   and :127-129.
3. **Feature-OFF byte-identity**: a differential harness (scratch/review-prefix/diffcheck.py) ran 12 feature-off
   shapes (prose; one and two well-formed calls; the GLM form; a typed argument; an announced-then-malformed call;
   a fenced example; inline backticks; a mid-sentence unterminated mark; an unterminated call; the call-marks
   shape; a thinking parser) at whole and steps 1/3/7 through BOTH parsers: identical event lists (strict
   per-event comparison, chunk granularity included), identical parser state (`malformed`, `buf`,
   `fence`/`line`/`ticks`), and post-fix streamed == post-fix whole at every split. 48 runs, 0 problems. This is
   the "behaviour with the feature OFF unchanged (byte-identical paths)" check.
4. **Every standing module the report names, one at a time** - all green at the report's exact counts (table
   below), including the #613 `MalformedToolCallAnswers` in serve/test_server.py:3521.
5. **Compile checks**: `py_compile` clean on serve/frontend.py and serve/test_qwen4_tool_markup.py.
6. **Plan conformance**: the base claim checked - the serve/ tree is identical between v1.3.5 (4e48ba2871) and
   39e2655b (`git diff` empty) and 1.3.5 is an ancestor (`git merge-base --is-ancestor` OK); the no-model repro
   exists as a serve unit test (the new module, parser events plus the scripted server engine); the credit is in
   NOTICE.md (serve/NOTICE.md:26-32, after the Strata packs and the Unsloth graft paragraphs, MIT + copyright +
   repo URL + the no-code-copied note) and in the commit bodies; the CHANGELOG gained exactly one line under the
   first "### Saguaro 1.3.6 (unreleased)" heading (the duplicate empty heading is pre-existing in the base,
   CHANGELOG.md:22 and :26 - disclosed at REPORT :182-184); every existing tool-call test is green.
7. **The generated-file rule**: `git diff --name-only` lists only CHANGELOG.md, NOTICE.md,
   REPORT-port-qwen4-tool-markup.md, serve/frontend.py and serve/test_qwen4_tool_markup.py - serve/qfn_engine.py
   and engines/qfn/serve/server.py untouched, the generator rule not engaged.
8. **CI pickup**: the discover lane (.github/workflows/tests.yml:100-106, `unittest discover -s serve -p
   "test_*.py"`) picks up serve/test_qwen4_tool_markup.py without registration - the report's claim holds.
9. **Hygiene**: per-commit stats checked - named paths only, never `-A`; zero attribution lines across the commit
   bodies (Co-Authored-By / Claude-Session / Assisted-by); the WIP commit touches serve/frontend.py only and sits
   directly on the base; the PLAN is uncommitted; scratch/ is gitignored (.gitignore:22) and holds only the
   review's own temp copies; the working tree is clean; the diff contains no paths outside the repo and no
   secrets (the "PLAN.md" in the test module is a fixture string inside a scripted tool-call argument, never
   opened); the report's server-side citations spot-checked - server.py:4214, :6900-6905, :7905, :7933-7934,
   :8129, :8188, :8316 all say what REPORT claims, as do frontend.py:859, :884-948, :1713-1717, :1774-1783,
   :1802-1805, :2086-2094, :2133-2137, :2193-2212, :2218-2221, :2234.

## Tests run (CPU-only, one module at a time, /opt/llm/saguaro/.venv/bin/python)

| module | result | report's claim |
|---|---|---|
| serve.test_qwen4_tool_markup | 8 OK | 8 OK |
| serve.test_tools | 29 OK | 29 OK |
| serve.test_qwen4_tool_tags | 12 OK | 12 OK |
| serve.test_server | 245 OK | 245 OK |
| serve.test_deepseek_tool_block | 6 OK | 6 OK |
| serve.test_responses_tools | 15 OK | 15 OK |
| serve.test_qwen4_frontend | 14 OK | 14 OK |
| serve.test_qwen4_segments | 6 ran, 5 skipped | same (skip pre-existing: no Qwen4 pack tokenizer dir) |
| serve.test_qwen4_yield | 2 OK | 2 OK |
| serve.test_inkling2_frontend | 46 ran, 1 skipped | same |
| serve.test_inkling2_nothink | 17 OK | 17 OK |
| serve.test_minimax_frontend | 13 ran, 1 skipped | same |
| serve.test_hy4_frontend | 34 ran, 3 skipped | same |
| serve.test_ds41_conformance | 36 OK | 36 OK |
| serve.test_loop_guard | 67 OK | 67 OK |
| serve.test_think_budget | 11 OK | 11 OK |

Plus the two in-process differential runs against the pre-fix and WIP parsers (5/8 and 3/8 failures, as claimed)
and the 48-run feature-off differential (0 problems). Every count matches the report exactly.

## GPU / card checks left to the manager (none run here)

Nothing in this change is GPU-bound (serve-layer Python, no engine rebuild), per REPORT :160-168:

* **A served Qwen4 tool-call smoke per host class** (T4 sm_75, P40 sm_61, RX 9070 XT gfx1201): a live tool turn
  parses as before; if the degenerate turn recurs (upstream: 1 in 8 on their box) the dead XML no longer renders
  beside the call. The leak is model behaviour and cannot be forced deterministically on a card - the unit tests
  pin the parser; the smoke confirms no regression on the real path.
* **CI**: the serve discover lane runs the new module automatically (tests.yml:100-106) - nothing owed.

## Verdict

MERGE-WITH-NITS. The fix is correct on every shape examined, the feature-off path is byte-identical (the 48-run
differential plus 15 green modules at the report's exact counts), every verifiable claim in the report reproduced,
and the two nits are report-prose / record items needing no code change.