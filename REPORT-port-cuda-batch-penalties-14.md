# REPORT-port-cuda-batch-penalties-14: CUDA/HIP batch slots count their own penalties (branch saguaro/q1-batch-logit-bias, base 4b2bde71b = the batch-logit-bias work on 1.4 int-14i)

CUDA's `Verifier::sample_rows` forced `penalty_last_n = 0` for every batch row (the old verify.cpp:5028), and serve
sends every request to a batch slot - so on NVIDIA and AMD cards, in production, the repetition/presence/frequency
penalties did nothing and the loop guard's penalty escalation was a no-op. 1.3.12 fixed this on the 1.3 line
(saguaro/q1-cuda-batch-penalties, ref/cuda-batch-penalties.patch); 1.4 still had the bug. This run ports the same
design onto this base: each slot's row counts its own tokens plus the window's rows (the solo path's window, cap
4096); penalties apply after the slot's logit_bias and before temperature - the order the base's sample_rows already
uses for the bias, kept on CUDA, HIP and Metal; a greedy request without penalties stays byte-identical. Metal already
applied slot penalties and is unchanged in behaviour (its `slot_hist_` moved with the member, read exactly as before).

The 1.3 patch did not apply as is (p3/p4 moved the verify code, and this base added the batch-logit-bias handling to
`sample_rows`); the design was ported, not the lines - see "What differs from the 1.3 patch" below.

Commits (base `4b2bde71b`, no tag, no push):

* `dcc8182b8` - the ported design (verify.hpp, verify.cpp, generate.cpp, host_sampler.hpp's doc).
* `12b22d827` - the tests (the host_sampler_test fixture + the source pin, ported and adapted to 1.4).
* this report.

## What changed

**engines/qfn/src/core/verify.cpp** - `Verifier::sample_rows` (:5027-5121) rewritten on the base's shape, mirroring
`metal_sample_rows` (:5162):

* each row reads its slot's sampling (`slot_sp_`) and history (`slot_hist_`, set by `set_slot_history` before the
  window launched on every backend); `h = min(penalty_last_n, 4096)` (`kPenaltyWindowCap`, :5028 - the solo window's
  cap);
* a row with a window builds it the Mac fix's way: `penalty_rows` over the slot's tokens then the slot's rows of
  this window up to t (:5046-5052, penalty_rows' rule - row t is exactly the history plain decode counts when it
  picks the token after window[t]), the last row copied into a scratch vector;
* the row is uploaded to a lazily allocated 16 KiB device buffer (`b_hist_d_`, `routed_cudaMalloc` - MEM-1, the
  house lint tools/lint/raw_alloc.py passes; freed in `~Verifier` :793 through `routed_cudaFree`) and handed to
  `sample_tokens` as its history with `sp.penalty_last_n = h` (:5064, :5091-5092) - the same call the solo path
  makes, so a greedy+penalty row takes `sampler_greedy_kernel`'s penalised argmax and a sampled row the
  split/one-block sampler with the window;
* the base's redraw decision now asks `slot_row_redraw(sp, pen, biased)` (:5043) - a greedy row without penalties
  or bias keeps the graph's pick and runs nothing extra (byte-identical, as before); a sampled request without a
  window keeps `penalty_last_n = 0` and the same nullptr history it had (:5065-5067);
* the base's host fallback (a biased row whose device bias copy failed) picks with the row's own window too
  (:5083-5086, :5102-5117) - the 1.3 base had no such path;
* allocation or copy failure returns false with the engine's err (:5056-5057, :5061-5062 -> batch_poll :5762
  `batch_ended(); return -1` - the request ends, the engine goes on; D-054: a sampling failure never crashes the
  engine);
* the `metal_sample_rows` comment (:5156-5161) no longer claims CUDA takes no penalties.

**engines/qfn/include/strata/core/verify.hpp** - `set_slot_history` (:356) and `slot_hist_` (:686) move out of
`#if defined(SAGUARO_GPU_METAL)` - every backend now hands the slot's tokens over; the doc names both consumers and
the lifetime (Metal reads it inside `batch_launch_rows`; CUDA/HIP reads it in `sample_rows` once the window's last
stage is served - the ids change only once the window's verdict is processed). `set_slot_sampling`'s doc (:327-328)
no longer says penalties are not applied in CUDA batch windows. New member `b_hist_d_` (:687).

**engines/qfn/src/program/generate.cpp** - the batch launch's `set_slot_history` hook (:20558-20565) loses its
`#if defined(SAGUARO_GPU_METAL)` guard: every stage of every backend now receives each row's slot tokens before
`batch_launch_rows` (:20566), as Metal already did.

**engines/qfn/include/strata/kernels/host_sampler.hpp** - `slot_row_redraw`'s doc (:265-270): the penalised-row
parenthetical now says both backends count the slot's penalties over set_slot_history's window (it said Metal only).

**engines/qfn/tests/core/host_sampler_test.cpp** - the batch slot window fixture (:217-303): for random slots
(tokens with repeats, ids outside the vocabulary, drafts in the window), each row t's window - `penalty_rows` over
the slot's tokens + the rows up to t, capped - must equal the plain definition (last h of the concatenated tokens,
-1 padded), and the pick built on it must equal both the kernels' mirror's pick on the same window and the solo
decode's pick at the same position (the same tokens as one history, the same draw), greedy and sampled alike, plain
and `SAGUARO_SPEC_GUMBEL=1`; three iterations go past the cap (5000 asked, 4096 counted); and the loop guard's
shape - greedy, a short repetition penalty over the last 128 - moves the pick off the repeated argmax only with the
window. The existing tallies are untouched; the fixture adds 811 row windows.

**serve/test_batch_slot_penalties.py** (new, 4 tests) - the house source-pin pattern: the batch path no longer
passes `penalty_last_n = 0` (sample_rows builds the window and passes it as the history; the old
`n_vocab_, nullptr, 0, sp,` call is refused; a greedy row without penalties keeps the graph's pick - the base's row
decision asked with the window; the window buffer is freed with the verifier through the memory route); the launch
hands the slot's tokens over on every backend (the hook out of the Metal guard, the old "CUDA's batch rows take no
penalties" claim refused); `set_slot_history` is out of the Metal guard and no doc claims the gap; the loop guard's
values reach the slot's sampler end to end (request keys -> the admission request's sampling -> `set_slot_sampling`).

## What differs from the 1.3 patch (the port, not the lines)

1. **The base's logit_bias handling stands.** 1.4's `sample_rows` draws a biased slot's rows too (the base's
   batch-logit-bias work), with a device bias upload and a host fallback when the upload fails. The port folds the
   window into that shape: the redraw decision is `slot_row_redraw(sp, pen, biased)` (1.3 had
   `sampler_greedy_request(sp) && !pen`), and the host fallback picks with the row's window (1.3 had no fallback).
   One order everywhere: bias, then penalties, then temperature - the kernels' chain and RowSampler's both.
2. **MEM-1:** the window buffer goes through `strata::mem_route::routed_cudaMalloc` / `routed_cudaFree` (1.3 used
   raw cudaMalloc/cudaFree; 1.4's lint fails on a raw allocation in engines/qfn).
3. **The loop guard's pin follows 1.4's admission shape:** the BGEN line's penalty keys parse in `adm_parse`
   (generate.cpp:21634-21637, :21667-21670 build `r.sp`), and the admission hands `j.r.sp` to the slot
   (:23542) - 1.3's pin named the solo path's `req_sp` / `admit_slot`, which this base's batch admission does not
   use. The escalation itself needed no code of its own, as in 1.3: the values were always in `slot_sp_`;
   `sample_rows`' zeroing was the only drop.
4. **The mirror's calls carry the bias argument** (1.4's `mirror_select` takes it; the fixture passes nullptr - the
   window fixture has no bias, the bias x penalty order is the kernels'/RowSampler's own chain).

## Tests run (CPU only, one at a time, logs under scratch/pp14/)

No GPU was touched: no CUDA/HIP test binary run, no engine, no nvidia-smi; the build compiled only (the
`saguaro-qfn` binary was never run); `TMPDIR` under scratch for the HIP check.

* **host_sampler_test (the plan's CPU test, named)** - built by the CUDA build's ninja (`host_sampler_test`
  target); 0 cuda libs in `ldd`. Pass plain, rc 0 - "3000 rows, 9000 lists, 5691 sampled picks (3854 not the raw
  argmax), 3309 greedy picks: all match the mirror" + "811 batch slot row windows, each agreeing with the plain
  definition, the mirror and the solo decode" (hostsampler-plain.log) - and with `SAGUARO_SPEC_GUMBEL=1`, rc 0,
  3855 + 811 (hostsampler-gumbel.log). The existing tallies are identical to every prior run (the 1.3 record:
  5691/3854/3309 plain, 3855 gumbel, 811 windows); the fixture's windows are new.
* **serve.test_batch_slot_penalties (the pin)** - 4/4 OK standalone (serve-pin.log).
* **qfn ctest (the plan's item)** - the build registered 279 entries; classified by `ldd` into 165 that link no
  libcudart/libcuda/libnvml (CPU) and 114 that do (GPU - the 114 matches the 1.3 record exactly). The 165-entry CPU
  subset, serial: **98% passed, 4 failed of 165, 5 skipped by design** (ctest_cpu.log). The failures:
  `platform_memory_test` (mlock ulimit 8192 KiB), `pool_tasks_test` (NUMA timeout), `pool_cores_test` (the NUMA
  topology assertion) - the three documented environment failures, identical to every prior run on this line - and
  `ggml_tq_overlay`, new on this host: a pure CMake script test (`cmake -P engines/qfn/cmake/ggml_tq_overlay_test.cmake`
  over the pinned llama.cpp checkout) that fails at engines/qfn/cmake/strata_ggml_tq_overlay.cmake:73 with
  "CONFIGURE_DEPENDS is invalid for script and find package modes" on this host's CMake 3.31.6 - no engine source
  of the diff is involved (the diff touches no cmake file, and the test reads none of the touched files). The 5
  skips are the suite's own (iq_parity_fixtures, expert_multi_test, native_hadamard_test, tq_cpu_parity,
  tq_cpu_parity_avx2). `host_sampler_test` (2.34 s), `slot_logit_bias_test` and `sampler_greedy_temp_test` passed
  inside the run.
* **CUDA sm_75 build of saguaro-qfn (the plan's item, build only)** - `cmake -S engines/qfn -B
  scratch/pp14/build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DSAGUARO_BUILD_TESTS=ON` (the plan's exact configure;
  nvcc 13.1.115, host g++ 14.2.0, CMake 3.31.6, "Strata: CUDA enabled, arch 75" - configure.log), then ninja:
  **rc 0, 784/784 steps, zero errors** (build-all.log, build-final.log "no work to do"). `saguaro-qfn`
  117,600,448 bytes, carries both new failure strings (`verify batch: the penalty window allocation failed` /
  `... copy failed`, `strings`), never run. Warnings: 22 g++ warnings in the full build, none in a touched file;
  the two in the touched files (verify.cpp:4211 unused 'f' in raise_flag, generate.cpp:19434 -Waddress) are
  pre-existing and identical at the base (compile-check.log; the base carries both at :4210 / :19434).
* **HIP syntax check (the plan's item, runnable here)** - `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  (TMPDIR under scratch): **91 of 91 HIP compiles clean for gfx1201, rc 0** (hip_syntax.log). The touched
  verify.cpp/generate.cpp compile through the CUDA build above; for HIP they take the same names they already used
  (cudaMemcpyAsync/cudaSuccess/cudaFree were in verify.cpp before; the allocation is routed), and
  tools/check_hip_compat.py is green (check_hip_compat.log).
* **house lints** - tools/lint/raw_alloc.py rc 0 (the new allocation routes through mem_route; raw_alloc.log);
  tools/check_hip_compat.py rc 0.

## GPU / Metal work left to the manager (none run here, by the no-GPU rule)

1. **The plan's two GPU checks** (the 1.3 brief's, the live proof on a card): greedy byte-identical vs the base on
   mangonel (one load, the same prompts), and a looping-prompt A/B with repetition_penalty 1.5 showing the output
   changes. Greedy no-penalty traffic runs the old code path (the `continue` at verify.cpp:5043), so the
   byte-identity is expected by construction; the penalised A/B is the new behaviour.
2. **The parity tests bearing on the sampler** (from the 114 GPU-linking ctest entries, listed in
   scratch/pp14/gpu_tests.txt): `sampler_parity` (+ `sampler_parity_one_block`, `sampler_parity_old`),
   `verify_parity`, `verify_batch_parity`, `spec_verify_parity`, `batch_rows_parity`, `decode_cluster_parity`. The
   kernels themselves are unchanged - `sample_tokens` is called as the solo path calls it - but
   `verify_batch_parity` / `batch_rows_parity` cover the batch row path this change touches.
3. **The Metal build + the Mac live-checks**: `slot_hist_` moved out of the Metal guard (Metal's behaviour is
   unchanged - it consumed `slot_hist_` exactly as before, and metal_sample_rows clears it inside the launch as
   before - but the Metal build has not been compiled since, and no Mac exists on this line).
4. A serve-suite run (the 1.3 plan named it; this plan does not - the pin ran standalone above), NVML-stubbed as
   every run on this line is, if the manager wants one.

## Open questions / observations

1. **The `slot_hist_` lifetime on CUDA** (verify.hpp:351-355): `sample_rows` reads the ids pointer when the window
   is served, not when it launched. The contract - the slot's ids change only once its window's verdict is
   processed - is the 1.3 review's trace, unchanged here: the sole `batch_launch_rows` caller (generate.cpp:20566)
   is preceded by the hook setting every row (:20562-20565), `sample_rows` reads only the current window's rows,
   and the ids change only where no window is in flight. If the manager wants it belt-and-braces,
   `set_slot_history` could copy the tail (<= 4096 ids, one 16 KiB memcpy per slot per window) instead of storing
   the pointer; the pointer form mirrors the reviewed Metal fix, so this port kept it. `slot_hist_` is still not
   cleared on CUDA after use (Metal clears at verify.cpp:5196) - safe by the same trace (the 1.3 review's N2).
2. **Speed** (unmeasured - no card here): a penalised batch row now costs one `penalty_rows` build (<= 8 x 4096
   int32) + one <= 16 KiB H2D copy + the sampler's window read per window row; a greedy no-penalty row costs
   nothing new. The manager's GPU run can put a number on it (the plan's mangonel A/B would show it).
3. **The per-row `all` scratch vector** (verify.cpp:5050, the Mac fix's shape, the 1.3 review's N1) stands for
   both backends - unchanged by this port.
4. **The host fallback path carries the window now** (verify.cpp:5100-5117): a biased row whose device bias copy
   failed is picked on the host with its own window - new in this port (the 1.3 base had no fallback). It is the
   same RowSampler semantics the CPU fixture pins; the path needs a device-memory failure to reach, so no CPU test
   exercises it end to end.
5. **CHANGELOG**: this plan names no CHANGELOG line (the 1.3 plan's did, under 1.3.12), and the base branch added
   none either - left as the plan has it. If the manager wants one under "Fixed since beta.8", the 1.3 line
   (commit 71ce0a0bd's) is the wording to port.

## Run discipline

CPU only - no GPU, no CUDA/HIP test binary run, no engine, no nvidia-smi (the cards serve other work); the plan's
named modules one at a time; worktree only, relative paths only (the plan's two named toolchain arguments -
/data/llm/toolchains/rocm-7.1-syntax and /data/llm/toolchains/llama.cpp-3cf03257 - passed to the tools the plan
names, nothing else read or written outside the tree), scratch for every temp file and log
(scratch/pp14/); named-path commits, never `git add -A`; no `cd`, no `git stash`, no `pkill -f` / `pgrep -f`; no
sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no tag, no push.
`serve/qfn_engine.py` untouched (the change is in engines/qfn). No test changed from answered to refused, no
assertion weakened (the host_sampler_test fixture is purely additive - the existing lines and tallies are
untouched; the 1.3 patch's pin strings adapted to 1.4's admission shape are disclosed above).