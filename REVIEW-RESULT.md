# REVIEW-RESULT.md - port-poly-draft-head (review of git diff ec20e9978..1b1f50a99)

Verdict: **FIX-FIRST** - the engine port itself is sound (kernels verified term-for-term against the extracted
upstream block and against the pinned ggml, the switch is default OFF with the OFF path unchanged bar one
disclosed loader fix, no locks/threads/stdout/generated-file concerns), but the card script's speed half - the
plan's required per-class grading deliverable - reads BDONE lines that can never appear in the engine log, so it
fails deterministically (exit 1, zero measurements) on every class as written. The fix is confined to
scratch/port-poly-draft-head/ab_head2.py's fact parsing. Same bug class as port-maya-960's cycle-1 FIX-FIRST
(25c812538: "the SPEED parser read the DONE lines the engine log never holds"), fixed there by parsing the
engine's real per-request stderr lines.

## H1 (FIX-FIRST) - ab_head2.py's BDONE facts are read from a log that never holds them

scratch/port-poly-draft-head/ab_head2.py:56 (BDONE_RE), :61-69 (bdone_facts), :119-122 (the per-run
`len(facts) != len(PROMPTS)` check that raises). Two independent reasons, either fatal:

1. **BDONE is a stdout protocol line; engine.log is the engine's stderr.** The engine prints BDONE with
   std::printf + fflush(stdout) (engines/qfn/src/program/generate.cpp:16055, :16298, :16418, :16484, :16503,
   :16896, :16970, :16992, :17174); serve spawns the engine with stdout=PIPE and stderr -> the config's log
   (serve/qfn_engine.py:985-986, :988), and the pump consumes stdout in-process: the only stdout lines mirrored
   to the log are ERR lines (serve/qfn_engine.py:1174-1177); BT/BDONE/BRA/BRE are routed to the in-memory slot
   queues (serve/qfn_engine.py:703, :1264-1269). The engine's own comment: "The protocol is on stdout and never
   touches the queue" (generate.cpp:3059-3061). So engine.log - the engine's stderr plus the ERR mirror and the
   start line (tools/card_tests/cardrun.py:306, :332-334; cardrun.py:98 sets cfg["log"]) - never carries BDONE.
2. **The tool's own request pattern never produces BDONE at all.** It asks five prompts one at a time
   (ab_head2.py:110-118); a request that runs alone goes on the solo GEN path - "Alone (no slot busy, nobody
   waiting): the solo path" (serve/qfn_engine.py:2145-2146; :2199-2200 `if alone and left > 1 and keep_slot is
   None: head = ... GEN`) - which ends in DONE, not BDONE (BDONE is the batch-slot end line). Sequential asks
   over five separate prompts are alone every time.

What the engine log DOES carry per request is the stderr summary "saguaro serve: prompt P tokens = C reused + N
read in R ms (PP tok/s), G generated in MS ms (TG tok/s), drafts accepted X of Y, ..." (generate.cpp:26495-26498)
- it has every fact the tool uses (generated, decode ms, drafts accepted/offered; finish comes from the API
reply via cardrun.answer_of, ab_head2.py:117), and the established QFN card tool reads exactly this line
(tools/qwen4/served_smoke.py:148, r"drafts accepted (\d+) of (\d+)", over server.out + server.log at :228).

Consequence: on any real run bdone_facts() returns [] -> run_variant raises "the engine logged 0 BDONE lines for
5 requests" -> both arms of every pair fail -> exit 1 before any tok/s or draft figure prints. The plan's rule
("the card script must run on every class ... and print per class: exactness ... and speed on vs off",
PLAN-port-poly-draft-head.md:3) cannot be met with this script.

Why the smoke test missed it: scratch/port-poly-draft-head/smoke_parsers.py feeds the parsers a synthetic
"engine log" that mixes INFO and BDONE lines in - stdout lines, the exact premise that is false on a real log
(re-run here: green, confirming the parser logic only). The INFO mtp= expectation has the same flaw
(ab_head2.py:52, :124 - INFO is stdout, serve/qfn_engine.py:1011 parses it from the pump; the print is guarded
so it would just never show - cosmetic). What IS fine: the bind-state parsing - the success/refusal lines are
stderr (engines/qfn/src/core/mtp.cpp:963, :921-966) and do land in engine.log (ab_head2.py:57-58, :72-79).

Fix direction (coder's): parse the per-request "saguaro serve: prompt ..." stderr summary - one per solo request,
in arrival order, the same arrival-order assumption the BDONE parse leaned on - and re-verify against a real or
faithful engine log rather than synthetic lines carrying stdout lines. Note the summary's decode ms is %.0f
(generate.cpp:26496), not %.1f - the parser's float() handles it.

## Nits

- **N1 - the loader validation runs with the switch OFF.** mtp.cpp:303-333: draft_vocab_raw now checks alignment,
  bounds and duplicates regardless of SAGUARO_MTP_HEAD2. For well-formed files - including the shipped
  data/draft_vocab_qwen4.bin, verified here byte-identical to the extracted upstream file (cmp) with 106,299 ids,
  min 0 / max 248,319, no repeats, none negative, 320 at >=248000 - the path is byte-identical; for a file with
  repeated ids (previously accepted, subset with repeated rows) or out-of-range ids (previously an out-of-range
  gather - undefined) the subset is now skipped and the head becomes the whole head, so guesses can differ from
  what the old code produced. Disclosed (REPORT sections 2 and 3 step 4), a faithful port of upstream's
  load_draft_vocab_file and a fix for a real UB - but strictly the plan's "behind a switch default OFF if
  numerics change" (PLAN:3) does not cover this slice. Keep, and note it in the merge.
- **N2 - per-slot over-reservation of the shared copy.** bind_bytes adds the full copy + scratch + guess per
  drafter (mtp.cpp:758-764) and generate.cpp:7177/:7585 calls bind_bytes once per --batch-mtp slot - but the copy
  is shared (mtp.cpp:906-908) and allocated once (mtp.cpp:941-943), so N slots shrink the expert cache by
  N x 152 MiB. Also, when the copy packs, the subset bytes bind_bytes reserved (mtp.cpp:746-755) go unused (the
  subset build is skipped at mtp.cpp:989) - the pre-existing over-reserve pattern, slightly amplified. Opt-in
  only, safe direction, disclosed in REPORT section 7 item 5 - the per-slot multiplication is not called out.
- **N3 - cosmetic, part of H1's premise:** the INFO mtp= print (ab_head2.py:52, :124) never fires on a real log;
  fix together with H1 or drop.

## Observations (non-blocking, verified)

- **Port fidelity re-verified independently:** the kernel bodies are identical to the extracted upstream block
  (scratch/port-poly-draft-head/upstream_q4_head2.cu.txt) modulo the documented renames (q4_head2_* ->
  mtp_head2_*, Likeliest -> MtpHead2Guess, launched() -> check(), cs(stream) -> the (cudaStream_t) cast) and two
  whitespace-only alignment diffs (mtp_head2.cu:81-82 and :315-316 vs upstream); mtp_head2_bytes /
  mtp_head2_scratch_bytes identical; mtp_head2_write is the disclosed new piece (mtp_head2.cu:293-299, :334-338).
  The vocab file is byte-identical to the extracted upstream file.
- **The test's reference is independent and correct:** h2_q6k (mtp_head2.cu:63-75) matches the pinned ggml's
  block_q6_K layout (third_party/llama.cpp/ggml/src/ggml-common.h:362-368: ql@0, qh@128, scales@192, d@208, 210
  bytes) and dequantize_row_q6_K (third_party/llama.cpp/ggml/src/ggml-quants.c:1939-1968) term for term (quad <->
  q1..q4, sc[(l>>4)+2*quad] <-> sc[is+0/2/4/6], (q-32) <-> the int8 q - 32). The test's d bits are written raw
  and both sides decode the same 16 bits, so no converter mismatch is possible.
- **The screening approximations are upstream's design and disclosed:** each warp contributes only its top-2 rows
  to the block's top-4 (mtp_head2.cu:174-186, :196-203), and candidates beyond 64 within the final delta are
  truncated in atomicAdd order (mtp_head2.cu:256-264) - the guess is not always the exact argmax; the test's
  tolerances mirror that (mtp_head2_test.cpp:98-113: lean exact + 1e-3, random within 0.25, <=2 misses of 20).
  The test does not exercise mtp_head2_write or the bind/record_rest wiring (trivial copy + the A/B's job - which
  H1 breaks).
- **Feature-OFF invariance otherwise holds:** every new branch sits behind head2_env() / head2_ != nullptr (bind
  mtp.cpp:918, :976, :989; record_rest mtp.cpp:1497-1510; bind_bytes mtp.cpp:758; destructor mtp.cpp:211-213);
  with the switch unset record_rest's else branch is the original code verbatim and the #if !SAGUARO_GPU_METAL
  wrapper drops the whole if/else on Metal (bind() returns early there, mtp.cpp:877-880); head2_env()'s
  function-local static is thread-safe (mtp.cpp:712-715); no new locks, no new threads, no new stdout output (the
  bind lines are stderr - no interleaving with the protocol); the batch-slot scratch branch hard-fails bind on
  allocation failure (mtp.cpp:976-987) - its allocations are ~39 KiB + max_t x 8 B, so that failure means the card
  is out of memory anyway; acceptable asymmetry with the main path's graceful refusal.
- **record_top2** (mtp.cpp:726-742) reads head_logits_, which the head2 branch leaves unwritten; no caller exists
  today (dead path - REPORT section 7 item 6); wiring SAGUARO_MTP_TOP2 will need the coupled sampler's refusal
  (mtp.cpp:934-935). DMTP reads the whole Q6_K head under the switch (REPORT section 7 item 1: mechanically
  sound, untested - the manager's gate).
- **A missing --mtp-draft-vocab FILE** skips the subset silently (read_file returns false with no message,
  mtp.cpp:151-156) yet still refuses head2 with "the draft vocabulary subset ... names what the head covers"
  (mtp.cpp:919, :932) - conservative, but the stated reason misleads in that rare user-error case.
- **Generated-file rule not engaged:** serve/qfn_engine.py and engines/qfn/serve/server.py untouched (the diff
  touches neither); the engine's protocol is unchanged - the new engine output is stderr-only - so no
  regeneration is owed.
- **No paths outside the repo, no secrets:** the only external path is run.sh:38's sanctioned house python
  (/opt/llm/saguaro/.venv/bin/python, with a python3 fallback); the api_key mention in ab_head2.py's docstring
  describes cardrun.test_config dropping it (tools/card_tests/cardrun.py:95).
- **Commit hygiene:** seven named-path commits, each touching only the paths its message names (checked per
  commit), no attribution trailers, the two scratch scripts mode 644 as claimed, worktree clean.
- **Build evidence corroborates the report:** scratch/port-poly-draft-head/build-cuda/qfn holds mtp.cpp.o,
  mtp_head2.cu.o, mtp_head2_test.cpp.o, saguaro-qfn (108 MB) and mtp_head2_test; the freshest build log is clean;
  the one warning in scratch/port-poly-draft-head/build-cuda.log is the pre-existing unused variable at
  generate.cpp:17535 (a file this diff does not touch).
- **HIP portability spot-check:** the compat layer forwards cuda_fp16.h to hip/hip_fp16.h
  (include/maya/hip_compat/cuda_fp16.h) and provides __shfl_xor_sync with the explicit width
  (include/maya/hip_compat/intrinsics.hpp:137, :178); existing kernels already use the same
  __half2float(__ushort_as_half(...)) pattern in HIP builds (engines/qfn/src/kernels/cuda/dequant_bf16.cu:21,
  dflash2.cu:305, fused_gr.cu:1650); the wave32 HIP build picks the .cu up through the LANGUAGE-HIP glob
  (engines/qfn/cmake/hip_backend.cmake:136-143) and the test links the backend runtime target
  (engines/qfn/CMakeLists.txt:2011). The real gfx1201 / gfx906 / sm_61 builds remain the manager's gate (no
  hipcc or CUDA-12 toolkit here; sm_61 is gone from the host's CUDA 13.1, as the report says).

## Tests

The plan names no test module to run (REPORT section 5 agrees), so none were run; the change's only test,
mtp_head2_test, is a GPU test binary and was not run per the no-GPU rule. CPU-only verifications run here: the
data-file checks (counts/bounds/duplicates + cmp byte-identity), the kernel-vs-upstream fidelity diff, the
ggml-layout cross-check, and a re-run of the coder's smoke_parsers.py (green - but see H1: it pins the parser,
not the log-content premise).

## GPU tests left to the manager (per host class)

1. The builds not compiled here (REPORT sections 7.2-7.3): P40 sm_61 on a CUDA 12.x toolkit
   (tools/build.py ... --arch 61), RX 9070 XT gfx1201 (--backend hip), and the gfx906 compat build.
2. mtp_head2_test on T4 sm_75, P40 sm_61 and gfx1201 (exit 77 = no device, read as SKIP; 1 = FAIL;
   engines/qfn/CMakeLists.txt:2013 TIMEOUT 300) - via run.sh's exactness half or ctest.
3. After H1 is fixed: the full A/B card run via scratch/port-poly-draft-head/run.sh on each applying class
   (T4, P40, gfx1201; Mac Metal NOT APPLICABLE - run.sh:57-61 says so and exits 0), grading POS/NEU/NEG into
   plans/q1/PORT-RESULTS.md - and re-check the tool's own premise against a real engine log before trusting any
   numbers (H1's class of bug produces confident-looking zero/empty output otherwise).
4. A live engine run with SAGUARO_MTP_HEAD2=1 on a real Qwen4 config: the bind line (mtp.cpp:963), guesses from
   the copy, and the --batch-mtp slot path (REPORT section 7 item 7: wired, not run).
5. Optional: the DMTP + switch combination (REPORT section 7 item 1) and the SAGUARO_MTP_TOP2 dead-path note
   (section 7 item 6) if TOP2 is ever wired.

Reviewer run: read-only in-worktree, relative paths only, no cd / git stash / pkill -f / pgrep -f, no sub-agents,
no GPU run, no engine, no nvidia-smi, no network; temp output under scratch/ only; this file is the only thing
written or committed (force-added past .git/info/exclude, the house way per f83e409e3 / 25c812538 / 4cbae8c3e);
named-path commit, no attribution lines.