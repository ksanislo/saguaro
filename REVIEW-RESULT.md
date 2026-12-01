# Code review - PF1 QFN even chunks (`saguaro/q1-pf1-qfn-even-chunks`, 7fbad4843..ed40a689c)

**MERGE-WITH-NITS**

Reviewed `git diff 7fbad48430fc7666cc3eb49fd0bcf0f123a31d22..HEAD` (3 commits: 3be55513a rule+switch,
796c742a6 tests, ed40a689c report) against PLAN-pf1-qfn-even-chunks.md / REPORT-pf1-qfn-even-chunks.md.
The arithmetic is right, the off-arm is the old code path, the generated file is correctly untouched, and
the tests are real. Findings are documentation/expectation nits and one A/B nuance; none blocks the merge.

## Verified (the brief's checklist)

- **Correctness of `even_chunk`** (engines/qfn/include/strata/program/prefill_plan.hpp:139-148):
  `n = ceil(tokens/cap)`, chunk `= min(cap, round256up(ceil(tokens/n)))`, returns
  `min(cap, round256up(tokens))` when `n <= 1` or the old tail `< stream_all_min`. Guarded against the
  INT64 overflow the old lambda had; `(n-1)*cap < tokens` bounds the tail arithmetic. Re-derived the
  properties analytically and by an independent brute force (scratch/review/: 9 caps incl. a non-tile 5,000,
  stream-mins 0/512/1024/4096, lengths to 200K): zero counterexamples for `c <= cap`, same chunk count,
  on the 256-tile whenever `cap` is, and no new last chunk below `stream_all_min`. Probe case
  60,006@14,336 -> 12,032, last 11,878, as claimed. When the rule fires, every produced chunk is
  `>= stream_all_min` (a light tail implies `cap >= stream_all_min` implies `per >= stream_all_min`), so the
  full-stream regime the guard rests on holds for *all* chunks, not just the last.
- **Feature OFF = unchanged**: base default was opt-in OFF (`SAGUARO_PREFILL_EQUAL=1` only); with
  `SAGUARO_QFN_EVEN_CHUNKS=0` `equal_chunks=false` and `equal_chunk` degenerates to `request_chunk`
  (generate.cpp:8822-8826) - the identical old expression - the new INFO is gated (:10003), and
  `request_chunk` (:8799), `balanced_chunk` (prefill_plan.hpp:154, via `planned_chunk` generate.cpp:8831-8834),
  `pipeline_chunk` (prefill.cpp:2577) and `SAGUARO_SPLIT_SMALL_OWN`'s use of `request_chunk`
  (generate.cpp:10279) are untouched. `SAGUARO_PREFILL_EQUAL` keeps its `=1`-only meaning while the new
  name is unset (generate.cpp:8817-8821), and the new name wins when both are set - as documented.
- **Limits**: loan only shrinks (`c <= cap`, the #2090 loop generate.cpp:17045-17068 only ever handles the
  opposite); MMQ tiles stay 256-grids; `--prefill-pipe` geometry untouched; light tails stay fixed, so the
  same chunk count streams the same experts - the "same total work" claim holds.
- **Locks/threads/stdout**: no lock or thread is added; the only new I/O is one complete-line
  `fprintf(stderr, ...)` at startup between two existing ones (generate.cpp:10003-10005) - no interleaving
  exposure.
- **Generated file**: `serve/qfn_engine.py` is not in the diff and must not be - the generator's input
  (`engines/qfn/serve/server.py`, tools/saguaro/extract_qfn_engine.py:8) is unmodified; the engine child
  inherits the whole environment (`child_env` starts from `dict(os.environ)`, serve/server.py:3214-3217),
  so the Python side needs no change and no re-extraction.
- **Tests really exercise the change**: the engine now computes the chunk through `even_chunk`
  (generate.cpp:8824), and prefill_plan_test.cpp:127-159 pins it directly - the plan's sizes (2K, 14,336,
  14,337, 60,006, 1M at caps 14,336/8,192/4,096/2,048), the probe case, light-tail cases, the stream-min
  guard, and a property sweep. I ran the plan's module two ways: fresh `g++ -std=c++20 -Wall -Wextra`
  (clean compile, `prefill_plan_test: ok`, rc=0) and `ctest --test-dir scratch/b-qfn -R prefill_plan_test`
  (1/1 passed). The sm_75 build in scratch/b-qfn shows the new `--prefill`/`--prefill-pipe` help; its only
  generate.cpp warning (unused `w` at :16615) is pre-existing, outside the diff hunks.
- **Housekeeping**: no paths outside the repo and no secrets in the diff (the report's kl.py recipe names
  /opt/llm only as the manager's documented command); no Co-Authored-By / Claude-Session / Assisted-by
  trailers; the HIP syntax check was honestly recorded as unrunnable here (no ROCm) - the new code is
  host-only C++ with no CUDA runtime names, as the report says.

## Findings by severity

1. **Medium (A/B nuance, not a correctness bug): the limits table under-covers the ring.**
   `ring_slots()` switches at *two* thresholds, not one: `stream_all_min` (prefill.cpp:329,341 - covered in
   REPORT:52) and #583's byte-budget-vs-pinned ring at `g_ring_small_max` (prefill.cpp:337, set to the old
   rule's chunk at generate.cpp:8981). On a CUDA rig whose auto scan bought a byte-budget ring at
   `cap > small` (e.g. cap 14,336, small 8,192), an evened chunk can land at or below `small` - a
   15,361-16,384-token read becomes 2 x 7,936/8,192 - and that read now lays out the *pinned* ring instead
   of the budget ring, possibly a larger loan. The engine handles this by design ("the loan a chunk needs
   is NOT monotonic in the chunk", generate.cpp:17045-17049: start the loan earlier / halve with a stderr
   line), so nothing breaks, but on such a rig the ON arm's reads in that length band change ring geometry
   and can evict more experts than the scan priced - more than "the same chunk count, smaller chunks".
   The probe rig (gfx12 wmma, prefill.cpp:329) is unaffected: its ring depends only on `stream_all_min`.
   Worth a sentence in the report before the manager reads the mangonel traces.
2. **Low: `--prefill-pipe 1` is not gated by the new switch, and the help now implies it is.**
   `pipeline_chunk`'s `r == 0` arm (prefill.cpp:2577-2588) evens out whenever `--prefill-pipe 1` is given,
   regardless of `SAGUARO_QFN_EVEN_CHUNKS=0` (it never read the env; the rule only shares the formula).
   The rewritten help (generate.cpp:1125, "SAGUARO_QFN_EVEN_CHUNKS' rule") makes the off arm look broader
   than it is for pipe runs. Related stale references to the retired gate name: prefill.cpp:2550,2581 and
   prefill.hpp:180,184 still say "SAGUARO_PREFILL_EQUAL's rule"; the report's open question 5 already
   flags the duplicated formula's drift risk.
3. **Low: the new serve INFO over-promises.** generate.cpp:10003-10005 prints "prompts longer than one
   chunk read in equal chunks, no short tail" whenever the switch is on, but light tails stay fixed and
   some shapes round back onto the cap (1M@14,336 - the report's own open question 1). True as a
   default-tendency for the probe, not as an invariant.
4. **Low: `SAGUARO_QFN_EVEN_CHUNKS=""` reads as ON** (generate.cpp:8818 tests `e[0] != '0'`, and `e[0]` of
   an empty string is `'\0'`). Consistent with SETTINGS.md's "0: fixed chunks" wording, but neighbouring
   env readers guard the empty value explicitly (prefill.cpp:180,2562); an A/B script that does
   `export SAGUARO_QFN_EVEN_CHUNKS=$(...)` to an empty expansion gets the ON arm.
5. **Info: the switch itself is untested on the CPU.** The env precedence and lambda wiring
   (generate.cpp:8817-8826) live in `main` and are verified only by reading; the test pins `even_chunk`.
   Inherent to the plan's CPU-test scope - noted so nobody later mistakes the green sweep for switch
   coverage.

## Runs I performed (plan-named module only, one at a time)

| what | result |
| --- | --- |
| `g++ -std=c++20 -O1 -Wall -Wextra -I engines/qfn/include engines/qfn/tests/program/prefill_plan_test.cpp` (scratch/review/) + run | `prefill_plan_test: ok`, rc=0, no warnings |
| `ctest --test-dir scratch/b-qfn -R prefill_plan_test` | `100% tests passed, 0 tests failed out of 1` |
| independent brute force of the rule's properties (scratch/review/, Python) | 0 counterexamples over 9 caps x 4 stream-mins x lengths to 200K |
