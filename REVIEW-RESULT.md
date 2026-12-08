# REVIEW-RESULT.md - port-poly-draft-head (cycle 2: the fixes for cycle 1's FIX-FIRST)

MERGE

Review of `git diff ec20e9978..ac8840a26` (HEAD at review time): the seven SAGUARO_MTP_HEAD2 port commits
(`2710e8020`..`1b1f50a99`), cycle 1's REVIEW-RESULT (`aa1e3b7d5`), the card-script fix (`1662c22b7`) and
FIX-REPORT (`ac8840a26`). Cycle 1's verdict was FIX-FIRST on one finding (H1, the card script's speed half);
the fix is committed and re-verified below and holds. The engine port itself is unchanged since cycle 1 and was
re-verified independently here, not taken on report. No blocking finding remains; the observations are the
disclosed ones cycle 1 classified non-blocking, with their dispositions now applied.

## H1 (cycle 1, FIX-FIRST) - FIXED, verified (1662c22b7)

The tool's fact parsing read BDONE lines out of `engine.log`; BDONE is a stdout protocol line the pump consumes
in-process (`engines/qfn/src/program/generate.cpp:16055` std::printf; `serve/qfn_engine.py:985-986` spawns the
engine stdout=PIPE / stderr->log, `:1174-1177` mirrors only ERR, the slot lines route in-memory), and the tool's
sequential asks go on the solo GEN path anyway (`serve/qfn_engine.py:2145-2146/:2199-2200`), which ends in DONE,
never BDONE. Every real run would have exited 1 with zero measurements.

The fix (scratch/port-poly-draft-head/ab_head2.py) now parses the engine's real per-request stderr summary, and
I verified every premise at the source, not from the fix commit's message:

- The line exists and carries every fact the tool uses: `generate.cpp:26495-26498` prints
  "saguaro serve: prompt %lld tokens = %lld reused + %s read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms
  (%.1f tok/s)%s, drafts accepted %lld of %lld, %zu checkpoints%s" on stderr. SERVE_RE (ab_head2.py:68-72)
  matches it term for term: the `%s` read shape ("N" or the cancelled "N of M") via `\d+(?: of \d+)?`, the moved
  tail via the optional group, the drafts tail as groups 5/6; `serve_facts` (ab_head2.py:83-90) reads groups
  3/4/5/6 - generated, decode ms, accepted, offered - exactly what `tok_s` (ab_head2.py:103-106) and the grading
  prints use. The finish was never a log fact; it comes from the API reply via `cardrun.answer_of`
  (tools/card_tests/cardrun.py:232), unchanged.
- The shape follows the repo's own reader: `serve/qfn_engine.py:415` ENGINE_REQUEST is the same regex less the
  drafts tail; the golden line in `serve/test_server.py:4376-4381` (EngineRequestLine, moved tail included) is
  fed to SERVE_RE by the smoke and parses.
- Search-not-anchor is right: `serve/logctx.py:24` SAGUARO_LOG_TIME defaults on, so StampedLog stamps every
  line; an anchored `^` would have missed.
- The look-alikes cannot match: the "saguaro serve: prompt chunk ..." planning lines (generate.cpp:10387-10399)
  fail "prompt \d+ tokens"; a BDONE-only log yields zero facts - the smoke asserts both (smoke_parsers.py:69-77).
- The wait is real: the summary prints AFTER the reply's DONE (`generate.cpp:26241` printf DONE vs `:26495`
  summary), and run_variant polls until five lines are there or FACTS_WAIT_S 60 s (ab_head2.py:140-153), naming
  the run's engine.log on a miss. The only two `return 1` between DONE and the summary are failure-only
  (`generate.cpp:26305` batch-admission MTP failure, `:26461` lazy_land ERR) - both fail the run loudly rather
  than miscount.
- N3 (the INFO mtp= read, same false premise - INFO is stdout, parsed in-process at
  `serve/qfn_engine.py:1011`, never mirrored) is dropped with it; the load-bearing activation fact stays the
  bind line, which IS stderr (`engines/qfn/src/core/mtp.cpp:963` success, `:921-966` refusals) and parses
  (ab_head2.py:73-74/:93-100); head2_state's three states are asserted by the smoke (smoke_parsers.py:79-86).
- Re-run state: `bash -n` clean, `py_compile` clean on both scripts, `--help` wires through
  cardrun.parse_common, and the rewritten smoke is green when I ran it here
  (`scratch/port-poly-draft-head/smoke_parsers.py` - it feeds the parsers a faithful stamped engine log with the
  C-printf-shaped summary and the must-NOT-match decoys). The cardrun API the tool calls all exists with the
  signatures used (tools/card_tests/cardrun.py:64/:78/:91/:166/:219/:232/:263/:268/:296/:332/:410), and
  CardServer's mark-based log reads (cardrun.py:322-334) keep a re-run over the same --out from passing on the
  previous run's bind lines.
- Residual (disclosed, FIX-REPORT "Tests"): the fix is verified against the source's format strings and the
  repo's golden line, not a live log - no engine may run here. The manager's first real run must confirm the
  premise against a real engine.log (five summary lines per arm) before trusting numbers; a missing line FAILs
  loudly, so the failure mode is visible, not silent.

## The engine port - re-verified independently (unchanged since cycle 1)

- Kernels: `engines/qfn/src/kernels/cuda/mtp_head2.cu` (340 lines) diffed here against the extracted upstream
  block (`scratch/port-poly-draft-head/upstream_q4_head2.cu.txt`) modulo the documented renames and comments:
  the pack/score/final bodies match (similarity 0.907 on the normalized token stream; the only delta is OURS -
  the host wrappers `mtp_head2_bytes`/`_scratch_bytes` and the disclosed new `mtp_head2_write`,
  mtp_head2.cu:292-299/:334-338, which the upstream extraction does not contain). Layout arithmetic re-checked
  by hand: 640 bytes a row (512 codes + 64 fp16 scales, mtp_head2.cu:54-56/:303), the lane-j codes cover
  values 64j..64j+63 pairing with lane-j's x slice (:139-141/:155-163), the length-stretched scale keeps the
  dot (:104-118 vs :160-164: s*(sum(level*x) - 1.5*sum(x)) ~ sum(w*x)), scratch layout/size consistent
  (:305-308 vs :325-327), past-the-end rows clamped and not kept (:154/:166), candidate truncation at 64 after
  the delta halving (:243-264) - the screening approximations are upstream's, disclosed. 248,320 rows x 640 B =
  151.6 MiB, the "152 MiB" figure.
- Wiring: guards at `engines/qfn/src/core/mtp.cpp:918-974` (one-token window :921, not Q6_K :923, rows not
  2,048 :926, head on another card :928, --mtp-q4 :930, vocab subset :932, coupled sampler :935, no fit :944,
  pack failure :966), each refusal on stderr leaving the head as it was; the success line :963 is what
  ab_head2.py reads. The record_rest head2 branch (mtp.cpp:1496-1511) replaces the head product and the logits'
  samplers with per-row `mtp_head2_pick` on the mixer's fp32 `sample_` plus `mtp_head2_write` into
  out_ids_/probs_ - no subset remap (the copy's row IS the id), stamps 14/15 kept, and the branch sits inside
  the existing try. The subset build is skipped when the copy packs (mtp.cpp:989 `&& head2_ == nullptr`).
  --batch-mtp slots share the copy read-only and take their own scratch + guess (mtp.cpp:906-908/:976-986);
  the destructor frees what the drafter owns (mtp.cpp:210-214, `owns_head2_` false for slots). Members are
  in-class initialized (engines/qfn/include/strata/core/mtp.hpp:337-345), so no uninitialized-pointer path.
- Feature OFF unchanged: every new block is behind `head2_env()` (mtp.cpp:712) or `head2_ != nullptr`; with the
  switch unset not one line runs differently. The one exception is disclosed and kept (N1 below): the
  draft_vocab_raw file validation (mtp.cpp:302-333) runs with the switch OFF.
- N1 (loader validation rides with the merge, switch OFF): mtp.cpp:302-333 checks alignment, bounds and
  duplicates of a `--mtp-draft-vocab`/`draft_vocab.bin` file regardless of the switch - a faithful port of
  upstream's load_draft_vocab_file and a fix for a real UB (an out-of-range id was an out-of-range gather). For
  well-formed files the path is byte-identical; the shipped file verifies: I re-ran the check -
  data/draft_vocab_qwen4.bin is 106,299 int32 ids, max 248,319, no repeats, none negative, 320 at >=248000, and
  `cmp` against the extracted upstream file (scratch/port-poly-draft-head/draft_vocab_upstream.bin) is
  byte-identical. The synthesized 65536 prefix path is untouched. FIX-REPORT's merge note carries it; keep.
- N2 (over-reservation, unchanged, disclosed): bind_bytes (mtp.cpp:757-764) reserves the full copy + scratch +
  guess per drafter when the switch is on, while the copy is shared and allocated once (mtp.cpp:906-908/:941-943,
  slots take only scratch + guess :976-986) - N --batch-mtp slots reserve N x ~152 MiB more than the device
  uses, and the subset bytes go unused when the copy packs (mtp.cpp:989). Opt-in, safe direction (over-reserve
  shrinks the expert cache, never a bind overrun), disclosed in REPORT section 7 item 5 and now with the
  per-slot multiplication called out in FIX-REPORT; not a review-fix-pass change. Keep as disclosed.
- The test exercises the change for real: `engines/qfn/tests/cuda/mtp_head2_test.cpp` checks the ported pick
  against the pinned ggml's OWN Q6_K decode in double (ggml_get_type_traits, :70/:78/:90 - not a transcription
  of the kernel) over 5,000 random Q6_K rows (worst case: random codes/scales, d at 0.0005), 20 trials half
  lean (planted row exact, host-best within 1e-3, prob to 0.05) half random (prob to 0.25, exact best in all but
  2 of 20, :98-113); exit 77 without a device, SKIP_RETURN_CODE 77 + TIMEOUT 300 in CMake
  (engines/qfn/CMakeLists.txt:2004-2014). It covers pack + pick; `mtp_head2_write` is trivial and uncovered;
  the bind/record_rest wiring has no CPU test - the manager's live runs own that (listed below).
- CMake: mtp_head2.cu is in strata_kernels' source list under the CUDA/HIP gate
  (engines/qfn/CMakeLists.txt:613); the test target links strata_kernels + ggml-base + the backend runtime
  target (`_strata_gpu_runtime_target`, set at :265/:320/:324). One observation: the test sits inside the
  `SAGUARO_BUILD_TESTS AND SAGUARO_NATIVE_EXPERTS` section beside df2_head_q4_test
  (engines/qfn/CMakeLists.txt:2004), though head2 does not need native experts - harmless (NATIVE_EXPERTS is
  ON by default, :140, and the coder's build built the test), noted for tidiness only.
- HIP portability spot-check: the shuffles carry explicit width 32 (mtp_head2.cu:37/:43/:180-181), the fp16 bits
  go through __ushort_as_half()/__half_as_ushort() as upstream's do; the declarations and wiring are behind
  !SAGUARO_GPU_METAL (mtp_head2.hpp:31, mtp.cpp guards), and metal's build never sees them.

## Locks, threads, stdout

No locks added (head2_env is a function-local static, mtp.cpp:712-715 - thread-safe initialization, same pattern
as full_head_env at :704); no threads added; every new engine print is stderr (mtp.cpp:921-971, mtp_head2.cu:30),
so no stdout protocol interleaving; the tool's log polling reads the file, no race with the pump.

## Generated file, paths, secrets

`serve/qfn_engine.py` and `engines/qfn/serve/` are untouched by the whole diff (verified: `git diff
ec20e9978..HEAD -- serve/ engines/qfn/serve/` is empty) - the generated-file rule is not engaged. No secrets;
the only external paths are the sanctioned house python (/opt/llm/saguaro/.venv/bin/python, run.sh:38) and
PolyStrata's repo URL in the notices (NOTICE.md, mtp_head2.hpp:7, mtp_head2.cu:5). The full changed-file list
matches REPORT section 9 plus the three review/fix files; eleven named-path commits, no attribution trailers
(scanned: none).

## Tests run here

The plan names no test module (REPORT section 5 agrees), so none was run. CPU-only, this pass: the rewritten
smoke (green), `bash -n` on run.sh, `py_compile` on both scripts, the vocab file's counts/bounds/duplicates and
its `cmp` against the extracted upstream file, the kernel-vs-upstream normalized diff, and the source
re-verification of every line cited above. `mtp_head2_test` is a GPU binary - not run, per the no-GPU rule.

## GPU tests left to the manager (per host class)

1. Builds not compiled here: P40 sm_61 on a CUDA 12.x toolkit (sm_61 is gone from CUDA 13), RX 9070 XT gfx1201
   (--backend hip), and the gfx906 compat build (REPORT sections 7.2-7.3).
2. `mtp_head2_test` on T4 sm_75, P40 sm_61 and gfx1201 (exit 77 = no device = SKIP; 1 = FAIL; TIMEOUT 300) -
   via run.sh's exactness half or ctest.
3. The full A/B via `scratch/port-poly-draft-head/run.sh` on each applying class (T4 sm_75, P40 sm_61, gfx1201;
   Mac Metal NOT APPLICABLE - run.sh:57-61 says so and exits 0), grading POS/NEU/NEG into
   plans/q1/PORT-RESULTS.md - and on the FIRST real run confirm the tool's premise against the real engine log
   (five "saguaro serve: prompt ... tokens = ..." summary lines per arm's engine.log under pair*/) before
   trusting any numbers; a missing line FAILs loudly naming the log.
4. A live engine run with SAGUARO_MTP_HEAD2=1 on a real Qwen4 config: the bind line (mtp.cpp:963), guesses from
   the copy, and the --batch-mtp slot path (REPORT section 7 item 7: wired, not run); expect the expert cache to
   come up smaller than the 152 MiB line suggests on a --batch-mtp config (N2's disclosed direction).
5. Optional: the DMTP + switch combination (REPORT section 7 item 1, mechanically sound, untested) and the
   SAGUARO_MTP_TOP2 dead-path note (section 7 item 6; record_top2, mtp.cpp:726-742, reads head_logits_ which the
   copy leaves unwritten - it needs the coupled sampler's refusal if it is ever wired).

## Observations carried (non-blocking, dispositions applied)

- The missing-`--mtp-draft-vocab`-file refusal reason is misleading in that rare user-error case (the file's
  absence skips the subset silently, yet head2 still refuses with "the subset names what the head covers",
  mtp.cpp:919/:932) - left per cycle 1's classification; an engine-message change needs a rebuild and
  re-verification outside a review pass.
- N1 keep + merge note and N2 disclosure: above; FIX-REPORT's merge notes carry both.
- The test's NATIVE_EXPERTS gating: above, tidiness only.

## Boundary disclosures

No GPU run, no engine, no nvidia-smi; nothing outside the worktree read, listed or written (relative paths
only; the sanctioned house python for the CPU-only checks); temp work under scratch/ only; REVIEW-RESULT.md is
the only file written, committed named-path with -f past the shared info/exclude (the house way cycle 1 set);
PLAN/REPORT/FIX-REPORT untouched and uncommitted per the plan; no sub-agents, no git stash, no pkill -f /
pgrep -f; serve/qfn_engine.py and engines/qfn/serve/server.py untouched.