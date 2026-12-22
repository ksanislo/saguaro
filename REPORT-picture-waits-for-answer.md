# REPORT-picture-waits-for-answer

A picture question must not wait for a running text answer. Base: saguaro/q1-int-14s (1929e4d48). CPU only, one
commit per plan step. Done: the hold found, the test that failed on it, the fix, the suite, the CHANGELOG bullet.

## The hold (plan step 1)

`serve/server.py`'s `prepare()` - the picture's encode turn - took **every FIFO place** (`units=None`) unless the
engine lent VRAM (`_vision_lends()`, the VLEND elastic path): the GLM-era rule "encode only while the engine is
idle: the engine and the image encoder must not run on the GPU at the same time" (the old comment at
serve/server.py:6837, from a813352e4, the first GLM commit). A running text answer holds its one place for its
whole reply (fair slices are off by default, `SAGUARO_FAIR_SLICE_S=0`), so a picture question that arrived beside
it waited in the FIFO for the reply to end before its encode ran and its BGEN went out - exactly the Mac report
(1.3.13 / 1.4, 12-22): first token ~1.8 s after the text reply ended, the engine's log showing the picture's BGEN
arriving only then ("1 ms queued"). Picture-first worked because the encode then found the engine idle.

The test reproduces it on the fake engine: `serve/test_picture_beside_answer.py` (real QFN driver + real Service +
a fake batch engine speaking BGEN / BPLACE / BQ / BRA / BT / BDONE over HTTP). Before the fix it failed with the
reported shape: `bgeni` 19 ms **after** `text_done` (the text reply's 40-token decode), and the encode likewise.

## The fix (plan step 2)

`serve/server.py:6841-6855` - the batch driver's slot admission, ported to the picture's turn and named `beside`:

- `beside = lend or bool(getattr(self.engine, "slot_admit", False))` - the engine's own word that it admits a read
  beside its running answers: `INFO slot_admit=1` (engines/qfn/src/program/generate.cpp:15355 - every QFN build
  says it: "every admission reads into its slot"), or the VLEND lending path that already took its own place.
- The encode turn takes `units=1` on those engines - its own FIFO place, like any text request's - so the picture
  encodes and sends its BGEN while the reply still streams. Every other engine keeps `units=None` (every place,
  the engine to itself): the GLM-era stuck-request reproduction stays covered where it applies.
- The one-encode-at-a-time rule stands: `enc_lock = self._vision_enc if beside else nullcontext()` (it was
  `if lend`), so two pictures beside a running answer encode one after the other - the second test pins it
  (`test_two_pictures_never_encode_at_once`, an encode that takes 0.4 s, no overlap).
- `_vision_enc`'s comment (serve/server.py:4681) updated to name both ways in.

No engine C++ changed; `serve/qfn_engine.py` was not touched. (The task note "never edit serve/qfn_engine.py by
hand: change engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py" does not apply to this tree:
neither path exists here, and serve/qfn_engine.py:3 says "This file is the source: edit it directly".)

## Files

- `serve/server.py` - the fix (commit e38539cca).
- `serve/test_picture_beside_answer.py` - new: the failing-then test + the one-encode pin (commit a4f648523).
- `CHANGELOG.md` - the 1.4.0 bullet, beside the #31 / Metal-drafter bullets (commit f6e1ebde1).
- `scratch/run_serve_suite.sh`, `scratch/serve_suite.log` - the suite runner and its log (scratch/ is ignored).

## Tests run and results (CPU only)

- `serve/test_picture_beside_answer.py`: **FAIL before the fix** (`bgeni` 19 ms after `text_done`), **OK after**
  (both tests; the BGENI now goes out as soon as the request arrives - asserted within 2.0 s of sending, against
  the ~6 s wait of the broken turn).
- **The serve suite, per module** (one `python -m unittest` per module, the suite's canonical top level):
  **145/145 OK, 0 failures** (scratch/serve_suite.log), among them `test_server` (253 tests),
  `test_vision_elastic` (29), `test_vision_scale_server` (31), `test_vision_cache`, the four `test_qfn_vision_*`
  modules, `test_qfn_read_beats`, `test_multi`, `test_priority*`.
- Tools tests: none needed - no tool under tools/ was touched.
- **HIP syntax check** (the runnable one, CPU only): `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -
  **clean for gfx1201**: engines/qfn 264 of 264, ggml 56, models 17, runtime 6, scratch 6, src 186, tests 75,
  tools 2.

## CUDA / HIP paths share the code (plan step 3)

Yes, they share it - the fix is backend-free by construction. It lives entirely in the shared server
(`serve/server.py`, the one server every engine runs behind) and reads one attribute the shared driver sets
(`serve/qfn_engine.py:1311`, `slot_admit` from the engine's INFO). The `slot_admit=1` word itself is printed by
engines/qfn's shared batch INFO line (generate.cpp:15355) with no backend condition - the one engines/qfn CMake
project builds the CUDA, HIP and Metal engines from - so CUDA, HIP and Metal all take the new `beside` path
unchanged, and engines that do not say the word (the GLM-era ones) keep the old turn. No C++ was touched, so
there is no per-backend code to keep in step; the HIP syntax check above covers the (unchanged) C++ tree.

## GPU tests left to the manager (none run here - the cards serve other work)

- **The fix's own on-card check, the report's machine**: the Mac (Metal) run that produced the report - a long
  text reply streaming, a picture question sent beside it: its BGEN must reach the engine while the reply
  streams, and its first token must not wait for the reply's end. (Also worth one look on mangonel / mortar /
  Paul's box: same shape over CUDA / HIP.)
- `tools/card_tests/stall_gate.sh` - the no-hard-stalls gate on the cards (RELEASE-CHECKS: "the manager runs it").
- `tools/ci/check.sh` T1 runs per host (mangonel 4x T4 CUDA 13, mortar RX 9070 XT HIP, Paul's P40 sm_61).
- `tools/maya_golden.py` / `tools/maya_nightly.py` (`./saguaro.sh --bench`: saved greedy answers + speeds) - the
  change is admission-order only (no engine code, no sampling), so answers should be bit-identical; the bench
  confirms no speed change.
- `bench/` speed benchmarks, and `tests/core`'s C++ GPU unit tests (e.g. `slot_fit_pair_test.cpp`) - not needed
  for this change (no C++ touched), listed for completeness.

## Open questions

- None blocking. Two notes for the manager:
  - A **cold elastic encoder on a busy non-lending batch engine** (the `vram_reserve` path, not VLEND): the engine
    refuses the VRAM command while slots decode ("VRAM: not while batch slots are decoding",
    generate.cpp:24744) and the existing refusal path starts the encoder anyway ("the lend was refused ... start
    it anyway", serve/vision/elastic.py:72-76). That path is unchanged by this fix, but it is now reachable while
    a reply decodes where before the all-places turn kept it idle - worth one on-card look if non-lending elastic
    configs are common (the lending VLEND path, and resident encoders, are unaffected).
  - The old all-places rule is kept for engines that do not say `slot_admit=1`; if the GLM-era reproduction
    (an encode during a running request sticking it "for good") ever meets an engine that does say the word, the
    word is that engine's own claim to admit reads beside answers - the fix trusts it the same way the driver
    already does.
- `ref/forced-paul.out` (the plan's ref/): read - Paul's box bench output (beta/prod tok-s), no vision content,
  nothing to act on for this plan.