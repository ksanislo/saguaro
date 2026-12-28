VERDICT: MERGE-WITH-NITS

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree - no plans/ dir; D-069 checked against the diff: no card-product-name decision, none introduced).

Review of `git diff 213d9699066ca255b5784b957e46940a3a7d61cb..HEAD` (3 commits: 6891f39374, 729676aa4e, 95e32edc2a)
against PLAN-hy4-rows-144.md, REPORT-hy4-rows-144.md and ref/RULES.md (binding). Read-only: I edited no code and
committed nothing; this file is the only thing I wrote. No GPU was touched (no CUDA/HIP test binary, no engine, no
nvidia-smi): I built GPU code, ran the CPU test, and left the card runs to the manager (listed at the end).

The change ports Hy4-Flash units 2 and 3 of docs/design/HY4-ON-HOST.md onto the shared code: the logits window can stay
on the card (SAGUARO_HY4_DEV_LOGITS, default off) with the engine's copy running device-to-device, a read's call looks
at the host's stop flag between chunks, and a decode step's rows run in ONE engine window over the conversations'
memory each (SAGUARO_HY4_ROWS, default off). Both compute switches are off by default; with both off the host runs as
unit 1 left it (verified below, byte-identical OFF paths). I found no correctness bug. The findings are nits and
observations; none blocks the merge.

## What I ran (no GPU)

- CPU test (the plan-named module): `hy4_spec_test` rebuilt in scratch/build-cpu and run - **104 checks, 0 failed**
  (matches the report). It writes its temp packs under the system tmp itself; I ran only the binary.
- CUDA build of the changed targets (nvcc 13.1, scratch/build-cuda, `-j 6`, nice -n 10, log scratch/review-cuda-build.log):
  I removed the changed translation units' objects and rebuilt `maya-hy4`, `hy4_model`, `hy4_host_check`,
  `hy4_spec_test`, `saguaro-model` - **all built, zero errors, zero warnings**. hy4_model.cu.o is a complete valid ELF
  (2 MB, 1009 sections) carrying the new `forward_rows` / `bind_rows` / `RowsWin` symbols; saguaro-model links (111 MB).
- HIP syntax check (changed files only, NOT the 737-file sweep): reusing the configure in scratch/hip-syntax
  (rocm-7.1-syntax, gfx1201, 737 entries), `-fsyntax-only` through each entry's own command (scratch/review_hip_check.py,
  log scratch/review-hip-check.log): `src/hy4/hy4_model.cu` (rocm clang++) **OK**, `models/hy4/hy4_family.cpp`
  (host c++, engine off) **OK**. The three changed headers (hy4_run.hpp, hy4_spec.hpp, hy4_model.hpp) are not standalone
  entries; they are parsed through the TUs that include them (hy4_model.cu, hy4_family.cpp). hy4_host_check.cpp and
  hy4_spec_test.cpp are not in this configure (MAYA_BUILD_TESTS=OFF, SAGUARO_HOST_HY4=OFF) - see observation 6.

## Plan conformance

The PLAN carries no numbered items; the rows below are every requirement I derived from PLAN-hy4-rows-144.md and the
ref/RULES.md it names as binding. Each is done (committed) unless noted.

| # | Requirement (source) | State |
|---|---|---|
| 1 | Base saguaro/q1-int-144, merge 213d969 (PLAN) | done - diff base is 213d969, 3 commits on top |
| 2 | CPU build and tests (PLAN) | done - hy4_spec_test 104/0 (scratch/build-cpu) |
| 3 | CUDA compile of the changed files (PLAN, RULES) | done - maya-hy4/hy4_model/hy4_host_check/hy4_spec_test/saguaro-model, zero errors |
| 4 | HIP compile of the changed files (PLAN, RULES: changed files only, no sweep) | done - hy4_model.cu + hy4_family.cpp -fsyntax-only OK |
| 5 | NO card, no model start (PLAN) | done - no GPU run by coder or reviewer; card commands left to the manager |
| 6 | A REAL port onto the shared code; the old program's loop never called or wrapped (PLAN, Ken) | done - changes in models/hy4 + src/hy4; hy4_main.cpp untouched; the family calls Model::forward/forward_rows directly, not saguaro-hy4's loop |
| 7 | Reference families quoted file:line in the report (PLAN) | done - qfn_step.cpp:415, nc_model.cpp:2620, glm_model.cpp:2880/3031, host_loop.cpp:169/204/985/1937, host_main.cpp:1248 |
| 8 | The old program (saguaro-hy4) keeps working unchanged and stays the default (PLAN) | done - hy4_main.cpp not in the diff; maya-hy4 builds; the family is behind SAGUARO_HY4_HOST=1, off by default |
| 9 | HY4-ON-HOST units 2 and 3 implemented (PLAN) | done - unit 2 (device logits + stop flag), unit 3 (forward_rows) |
| 10 | One shared step: no solo path, one chat alone keeps full speed, experts grouped over all rows (PLAN) | done - forward_rows groups rows; one row IS the single-conversation window (hy4_model.cu:14365-14396) |
| 11 | The stop flag looked at between chunks (PLAN) | done - run_row checks it before the call; one prefill call is one chunk (hy4_run.hpp:25) |
| 12 | No four-card run or script (PLAN) | done - none |
| 13 | Family's fake-card tests plus one that FAILS without the change, proven (PLAN) | done - new hy4_spec_test blocks; the stop check's fail-without-change is shown and restored (re-verified by reading, below) |
| 14 | Commit per step (PLAN, RULES) | done - 3 commits (6891f39374 steps 1-5, 729676aa4e step 6, 95e32edc2a step 7); steps 1-5 are one commit, disclosed - see nit 1 |
| 15 | Update the engine's docs/design/*-ON-HOST.md state (PLAN) | done - units 2/3 -> "this branch" (HY4-ON-HOST.md:78-79); section 3 items 3/5 updated |
| 16 | REPORT with done/not-done, card memory booked, exact card commands, known gaps (PLAN) | done - all present; no new card memory, booked by unit 1 (host_plan.hpp:176-183) |
| 17 | Every change behind its own switch, OFF until measured, one log line at load (RULES) | done - SAGUARO_HY4_DEV_LOGITS + SAGUARO_HY4_ROWS, both off by default, log line at bind (hy4_family.cpp:118-122); the stop flag is ungated but follows the reference families' ungated pattern - see nit 3 |
| 18 | Output bit-identical where it can be, else say why + KL check (RULES) | done - the OFF path is byte-identical (below); the card A/B diffs must be empty, else the switch stays off and a follow-up carries the numbers + KL |
| 19 | 1M context and elastic memory stay; book every new buffer (RULES) | done - no new card memory; the window's rows are booked by unit 1's plan (host_plan.hpp:176-183) |
| 20 | Commit per piece, REPORT short, no push (RULES) | done - 3 commits; report; nothing pushed (the manager pushes) |

No required item is absent from the work. The only deviation is commit granularity (row 14, nit 1): steps 1-5 are one
commit rather than five, disclosed by the coder with a reason; all of the code is committed and builds.

## Findings by severity

### HIGH

None.

### MEDIUM

None.

### NIT

1. **Commit granularity (PLAN row 14).** The plan says "Commit per step"; steps 1-5 are one commit (6891f39374). The
   coder disclosed it under "known gaps" ("the two units' hunks are interleaved in the same files ... splitting them
   would leave a commit that does not build"). The interleaving is real in two functions - hy4_family.cpp's `decode()`
   (unit 2's dev-window support and unit 3's `rows_on()` branch, :162-183) and hy4_model.cu's `forward()` (unit 2's
   `logits_dev` threading and unit 3's `rw_.on = false`, :14238-14312) - but units 2 and 3 also look largely separable
   (their other hunks are in different functions), so "would not build" is questionable. Either way the work is complete,
   builds and is honestly reported; there is no code action, and re-splitting committed history is not a reviewer's ask.

2. **The report's HIP note is inaccurate about the configure's contents.** REPORT lines 91-96 say "the one changed file
   the HIP build compiles: src/hy4/hy4_model.cu" and "the family is not in that configure: SAGUARO_HOST_HY4 is off
   there". `models/hy4/hy4_family.cpp` IS in that configure's compile_commands.json (built as the `hy4_model` library
   with the host compiler, engine off - SAGUARO_HOST_HY4 off only drops the engine objects, not the family library).
   The coder's check therefore skipped a changed file the database builds. I ran `-fsyntax-only` on it: OK. No substance
   lost (the file's changed engine code is `#if defined(HY4_FAMILY_ENGINE)`, off in that configure, and the file passes),
   but the claim "not in that configure" is wrong and the changed-files-only HIP check should have covered it.

3. **The stop flag is not behind a switch; the report groups it under one.** The report's intro (lines 4-7) says unit 2
   - which includes the stop flag - is "behind ... SAGUARO_HY4_DEV_LOGITS=1". It is not: `set_stop_flag`
   (hy4_family.cpp:54) and `run_row`'s check (hy4_run.hpp:25) are always active once the host sets the flag
   (host_loop.cpp:169, the base interface's virtual at model.hpp:655). This matches the reference families the plan
   names - glimmer (glm_model.cpp:3031, checked at :2881) and nemochonk (nc_model.cpp:2620) are ungated too - so it is
   a faithful port of the reference mechanism, not a RULES "behind a switch" slip: with the flag down (the measured,
   normal case) the path is byte-identical to unit 1, and with the flag up a read ends early, which is the host's
   intent. "With both off the host runs exactly as unit 1 left it" (report line 7) holds for the flag-down case. A
   clarifying sentence in the report (the stop flag is ungated, as in glimmer/nemochonk) would remove the ambiguity.

4. **forward_rows can pass a negative `want` to window() (harmless, unreachable today).** At hy4_model.cu:14379-14387,
   for a row group lying entirely before the wanted span, `w1 - w0` is negative and is passed as `want`. Every use of
   `want` is guarded by `want > 0` (head_tail :11569/:11579, window's logit_hash :11341), so nothing is written and the
   call is correct; and the only caller, run_rows, passes `want = rows.size() = total`, making `w1 - w0 >= 0` always.
   Clamping `w1 - w0` to 0 would be tidier for a future caller that asks for fewer logits than there are rows.

### Observations (no action needed)

5. **The engine-side CUDA code is exercised only by the card test.** hy4_spec_test's FakeEngine covers the family and
   template layer (the two switches' placement, the stop flag through `run_row`, and `run_rows` - one `forward_rows`
   call at the rows' own positions, tails written only after settle, the failure rule, a short memory refused before the
   engine, `logits_dev` passed through). The engine's `forward_rows` / `bind_rows` / the `rw_` branches in `attn_core`
   / the D2D logits copy run only on a card (hy4_host_check), which the manager runs. This is inherent to the plan's
   no-card boundary; the report's exact A/B commands are the engine-side verification.

6. **hy4_host_check.cpp is not HIP-checked in this configure.** It now includes <cuda_runtime.h> and calls
   cudaMalloc/cudaMemcpy/cudaFree, but the HIP syntax-check configure builds no tests (MAYA_BUILD_TESTS=OFF) and no
   card test (SAGUARO_HOST_HY4=OFF), so it has no entry there. Its CUDA APIs map through the repo's own HIP shim
   (include/saguaro/hip_compat/cuda_runtime.h - I verified it maps cudaMalloc/cudaMemcpy/cudaMemcpyDeviceToHost/cudaFree/
   cudaError_t/cudaSuccess), as models/glimmer's device tests do (models/glimmer/CMakeLists.txt:38), and hy4_host_check
   links maya_hip_runtime under MAYA_ENABLE_HIP (models/hy4/CMakeLists.txt:34-36). It is built in the CUDA build (above).
   A full HIP build (SAGUARO_HOST_HY4=ON, tests on) would compile it - left to the integration sweep / manager.

## What I verified beyond the diff's own claims

- **OFF path byte-identical.** Every rows-window branch is gated on `rw_.on`, and `forward()` clears it first
  (hy4_model.cu:14244): the afork/!afork `kv_store` (:6677/:6682, :6718), the indexer's store/pool (:6768/:6779), the
  picks (`if (rw_.on) ... else if (split)`, :6973/:7000 - `else if (split)` is the old `if (split)`), the attention
  (:6991, :7075), `win_begin`'s Engram and per-row positions (:11407/:11411, :11418/:11426), and `hot_settle`'s
  `whole`/`pend_rows` (:8625 - both false on the single-conversation path, so `keep` is unit 1's expression). With both
  switches off the host's placement says `logits_dev = -1` (hy4_spec.hpp:386), the window is host memory
  (Where::kHost), and `host_window` accepts it exactly as unit 1 did.
- **No correctness bug in the rows path.** `bind_rows`' per-layer/per-row pointer arithmetic matches `bind_state`
  (hy4_model.cu:1250-1267 vs :13350-13362); per-row positions reach the kernels through `gp.pos + at` (the position
  array is filled per row at :11418-11425, and kv_store/store_rows/ix_score/ix_select take `const int* pos`);
  `row_tok`'s tail read (`p % kStateTail`, -1 before `pos - kStateTail`) matches the single path's `tokens[]` semantics
  (an n-gram of at most 8 reaches at most 7 back, inside the 8-token tail); the wanted-logits span (`w0`/`w1`/`out`,
  :14379-14380) comes out contiguous in row order; groups are at most W tokens; and `states.reserve(rows.size())`
  before the push_backs (hy4_run.hpp:66-67) keeps every `RowCall.state` pointer stable (no reallocation).
- **Two latent hazards are unreachable on this path.** (a) An MTP pass over a rows window would call
  `attn_core(M, ...)` with `rw_.on` true and `M.il == g.n_layer` (hy4_model.cu:5780) - an out-of-bounds `rw_.kv[g.n_layer]`
  - but `forward_rows` requires `Options::external_state`, and `external_refusal` refuses `o.mtp || o.dfly2`
  (hy4_model.hpp:95), so `M.mtp` is always false here and head_tail's MTP block (:11596) never runs. (b) The `rw_`
  branches skip the KV-streaming (`wrapped()`) handling, but `external_refusal` refuses kv_streaming/kv_spill
  (hy4_model.hpp:96), so `l.res == 0` and `wrapped()` is always false on this path. Both are unit 5/6 territory; worth a
  guard or a doc note when those units land, not now.
- **Locks / threads / stdout.** No new mutex; the stop flag is `std::atomic<bool>` (loaded at hy4_run.hpp:25); the rows
  window's Engram gather is single-threaded (`engram_gather_rows`, hy4_model.cu:10191 - the multi-threaded eg_crew path
  at :11392 needs T > W, and a rows window is T <= W); bind()'s two new switch lines are load-time stderr. No nested
  acquire of a non-reentrant lock, no stdout-interleaving change.
- **Generated file.** serve/qfn_engine.py is not in the diff (no serve/ file is); its source and generator are untouched.
- **No outside-repo paths, no secrets** in the diff (scanned); **no card-product-name decision** (D-069).
- **Tests really exercise the change; none weakened.** The hy4_spec_test additions are self-contained blocks (inserted
  at :375); FakeEngine.forward's new `bool = false` parameter is backward-compatible; no existing assertion was changed,
  removed, or turned from answered to refused. 104/0 confirms. The fail-without-change claim is consistent with the code:
  taking the stop check out of run_row (hy4_run.hpp:25) makes the middle stop CHECK fail (the call binds - en.binds 2 -
  and returns stopped=false) and the following CHECK fail (en.binds 3, not 2); restoring it gives 104/0. I verified this
  by reading, not by editing (the review is read-only).

## Card runs left to the manager (I ran none - no GPU)

The report's A/B commands (REPORT lines 103-113) are the engine-side verification the CPU test cannot do; each switch run
must produce the same file as its partner (the logits hashes are the evidence): engine vs `SAGUARO_HY4_DEV_LOGITS=1`
(unit 2), host vs the same (unit 2's family level), host vs `SAGUARO_HY4_ROWS=1` (unit 3), and engine vs host (unit 1's
check, still true). Host mode must also say "the answer from the checkpoint is the same". If any diff is non-empty the
switch stays off and the numbers + KL check go in a follow-up (RULES). The end-to-end `saguaro-model --family hy4` run
with the switches off and on, comparing answers and timings, is the measurement that turns the units ON.
