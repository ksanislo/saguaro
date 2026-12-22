# REVIEW-RESULT-picture-waits-for-answer

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 1929e4d48d9486c000e798cce12d943005587def..HEAD` (4 commits: a4f648523, e38539cca, f6e1ebde1,
d45d72297) against PLAN-picture-waits-for-answer.md and REPORT-picture-waits-for-answer.md. Diff: serve/server.py
(+15/-10), serve/test_picture_beside_answer.py (new, 236 lines), CHANGELOG.md (+6), REPORT (+100). No other file
touched; serve/qfn_engine.py untouched.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this tree; the diff changes no SPEC-covered
behaviour - the change is FIFO admission order for the picture's encode turn, admission-only, no engine code, no
sampling).

## Plan conformance

| Plan item | Status |
|---|---|
| 1. Find the hold (file:line), with a test on the fake engine that fails now | done (a4f648523 test; hold named in REPORT: prepare's all-places turn, serve/server.py:6849 region, the GLM-era rule from a813352e4) - reviewer re-verified: the test FAILS on the pre-fix tree (a4f648523 extracted to scratch/pre-fix: `bgeni` 27 ms after `text_done`, the reported shape) and passes on HEAD |
| 2. Fix by porting the batch driver's slot admission, named; keep one-encode-at-a-time | done (e38539cca): `beside = lend or bool(getattr(self.engine, "slot_admit", False))` (serve/server.py:6848), the turn takes `units=1` on those engines (serve/server.py:6849), the one-encode rule stands via `_vision_enc` for both ways in (serve/server.py:6855) |
| 3a. Check CUDA/HIP paths share the code, say so in REPORT | done (d45d72297, REPORT "CUDA / HIP paths share the code"): the fix lives in the shared server only and reads the driver's `slot_admit` word (serve/qfn_engine.py:1311) from the engines/qfn shared INFO line (engines/qfn/src/program/generate.cpp:15355, no backend condition) - reviewer verified all three file:line claims |
| 3b. Serve suite per module | done (REPORT, coder's scratch/serve_suite.log) - reviewer re-ran the whole suite per module on HEAD: 131/131 OK, 0 failures (scratch/review_serve_suite.log) |
| 3c. Tools touched -> tests | done, N/A: no file under tools/ is in the diff |
| 3d. CHANGELOG 1.4.0 bullet | done (f6e1ebde1) |

No required item is absent or pushed to a later pass; no test was weakened (the new test's assertions were checked
against the pre-fix tree above; no existing test changed).

## Findings

### Correctness / locks / threads / stdout (the brief's checks)

- Behaviour with the feature OFF is unchanged: on an engine that does not say `slot_admit=1`, `beside` reduces to
  `lend` (serve/server.py:6848), so `units` and `enc_lock` take exactly the pre-fix values (serve/server.py:6849,
  6855) - the byte-identical path holds; `getattr(..., False)` also covers a `None`/unloaded engine.
- Locks: no nested acquire of the non-reentrant `_vision_enc` (serve/server.py:4681). The encode path takes a FIFO
  place first, then `_vision_enc` (serve/server.py:6849 -> 6855-6856); the idle stop takes `_vision_enc`
  non-blocking and never blocks on the FIFO under it (serve/vision/elastic.py:131-144), and the non-lending idle
  stop takes the FIFO without `_vision_enc` (serve/vision/elastic.py:145-157) - no lock-order inversion, no
  deadlock. Two pictures serialize on `_vision_enc` while each holds its own one-place FIFO turn (bounded, the
  second test pins it).
- Threads / stdout interleaving: no new prints on the server path; the test's fake engine writes its event file and
  prints its multi-line replies under one lock (serve/test_picture_beside_answer.py:48-56).
- Generated file: serve/qfn_engine.py is not in the diff. The task note's generator paths do not exist in this
  tree (verified: no engines/qfn/serve/server.py, no tools/saguaro/extract_qfn_engine.py) and serve/qfn_engine.py:3
  says "This file is the source: edit it directly" - the REPORT's note on this is accurate.
- No paths outside the repo and no secrets in the diff (the test's state file lives in a `tempfile` directory,
  serve/test_picture_beside_answer.py:132-136).
- The test really exercises the change: verified independently - it fails on the pre-fix tree with the reported
  shape and passes on HEAD (2 tests, 18.9 s).

### Nits (non-blocking)

1. serve/vision/elastic.py:26-30 - `_vision_up`'s docstring still says "Without one the caller holds every FIFO
   place (no conversation decodes, the engine takes the VRAM command between requests)". Since serve/server.py:6848
   a slot_admit engine's caller holds only its own place, so the `vram_reserve` branch (serve/vision/elastic.py:78)
   can now send the command while slots decode - the engine refuses it
   (engines/qfn/src/program/generate.cpp:24744, "VRAM: not while batch slots are decoding") and the refusal path
   starts the encoder anyway. This is exactly the REPORT's first open question: the path is unchanged by the fix,
   guarded by `vision_room()` (serve/vision/elastic.py:86-92), and wants one on-card look - worth a docstring touch
   when that look happens.
2. serve/server.py:559 - the FairLock docstring still lists "an image encode" unconditionally among what "needs the
   engine to itself"; it is now conditional on the engine's `slot_admit` / VLEND word.

### Not run here (and why)

- CUDA build: the plan does not name one (step 3 is the code-sharing check, verified above; the diff touches no
  C++). nvcc is present at /usr/local/cuda-13.1/bin/nvcc should the manager want the full build anyway.
- HIP syntax check: RUN by the reviewer, as the harness commands - `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`:
  clean for gfx1201, engines/qfn 264/264, ggml 56, models 17, runtime 6, scratch 6, src 186, tests 75, tools 2 -
  matching the REPORT's counts exactly.
- GPU tests: left to the manager, as the REPORT lists them (the Mac/Metal reproduction of the fix, stall_gate.sh,
  tools/ci/check.sh T1 per host, maya golden/nightly, bench speeds). None run here; no GPU was touched.

## Verdict

MERGE-WITH-NITS: every plan item done and verified (including an independent re-run of the failing-then test and
the whole serve suite, 131/131 OK, and the HIP syntax check), the feature-OFF path is unchanged, no lock or thread
hazard found; the two stale docstrings and the REPORT's documented non-lending-elastic open question are nits for
the manager's on-card look, not blockers.