# REVIEW-RESULT - ik2-hip-moe-combine (review)

VERDICT: MERGE

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (HEAD `33064aada`) read-only per
REVIEW-BRIEF.md, against PLAN-ik2-hip-moe-combine.md and REPORT-ik2-hip-moe-combine.md. This file is the
one write. No code edited, nothing else committed, no GPU run, no engine, no nvidia-smi / rocm-smi.

## Scope of the diff

Three commits, three files, +227/-1 (`git diff --stat` / `--summary`: one new file, no mode changes, no
renames):

- `7457e759e` tests/ik2_kernels_test.cu (+11/-1) - the `moe_rows_combine` check's tolerance.
- `b101501b0` CMakeLists.txt (+5) - registers `ik2_kernels_test` with ctest.
- `33064aada` REPORT-ik2-hip-moe-combine.md (+211) - the coder's report.

Each commit touches only its named paths (verified per commit with `git show --stat`); zero attribution
trailers across all three (`git log --format=%B | grep -iE "co-authored-by|claude|assisted-by|session"`:
no match). The engine is untouched: the diff touches no `src/ik2/*` file and no compile flag of any engine
target.

## The change

The plan's symptom: `ik2_kernels_test`'s `moe_rows_combine NVFP4` fails on mortar's gfx1201 HIP build while
its neighbours `experts_rdna_gu` / `experts_rdna_down` NVFP4 pass, and the test was not in ctest's list on
HIP at all ("No tests were found"). The coder's diagnosis, which I verified: the failure is the check's
fixed `1e-5` atol losing to FP32 rounding of large cancelling rows - not the kernel. Two changes:

1. `tests/ik2_kernels_test.cu:2769-2780` - the combine check now computes `worst_o`, the outputs' largest
   sum of `|wtr[row] * y[row][c]|` (T = 4 tokens x C = 256 columns, K = 3 picks each), and scales atol with
   it: `expect(name, host(dout, ...), want_o, 1e-5, 1e-6 * worst_o)` (`:2780`) in place of the fixed
   `1e-5, 1e-5`. This is exactly the pattern the `experts_rdna_down` check two lines above already uses for
   its 128-term sums (`expect(..., want_y, 2e-4, 1e-6 * worst_mag)`, `:2757`; `worst_mag` built at
   `:2743-2747`). The kernel is untouched.
2. `CMakeLists.txt:1548-1552` - `add_test(NAME ik2_kernels_test COMMAND ik2_kernels_test)` (`:1551`) +
   `set_tests_properties(ik2_kernels_test PROPERTIES TIMEOUT 1800)` (`:1552`), inside the CUDA / HIP section
   both backends share (guard `:1472`, `_ik2_hip` set `:1468-1471`), so the test joins ctest's list on both.
   The Intel / SYCL build already carried this registration (`CMakeLists.txt:178`). The 1800 s is the card
   check's own allowance for the whole run (`tools/ik2/t4_check.py:122-123`, `timeout=1800`).

## The brief's checks (file:line)

**Correctness bugs - none found.**

- The tolerance math is sound. The kernel (`src/ik2/ik2_rdna.inc:165-185`) sums each token's K picks in FP32
  fma (`a.x = fmaf(w, v.x, a.x)`, `:181`), one block per token, launched `<<<T, 256>>>` (`:467`), each thread
  its own float4 columns - no `__shfl`, no shared memory, no atomics, no `__syncthreads`, so wave32/64 cannot
  change a bit (the plan's first hypothesis, ruled out as the report claims). Its error against the double
  reference is bounded by K half-ulps of the running partial sums, and every partial sum's magnitude is
  bounded by that output's sum of `|terms|`, so `|got - want| <= K * 0.5 * 2^-23 * m(t,c)` with
  `m(t,c) <= worst_o`. The new atol `1e-6 * worst_o` (`tests/ik2_kernels_test.cu:2780`) is therefore
  `>= 5.6x` the error bound (`1e-6 / 1.79e-7`). The `worst_o` loop (`:2769-2778`) sums exactly the terms the
  `want_o` reference sums (`:2766-2768`) - same `wtr[inv[...]]`, same `yv[inv[...] * C + c]` - so it is the
  right scaling quantity. The kernel's insertion-sort of rows ascending (`:171-175`) versus the reference's
  `inv` order does not affect the bound: the term set is identical and `expect`'s limit
  `atol + rtol * |want|` (`:82`) covers an error proportional to the sum of `|terms|` whatever the order.
- The fix does not make the test vacuous. The simulation (below) confirms a real bug - the kernel dropping
  one of the K picks - is still caught on 40951 of 40960 elements (the 9: the dropped term happened to be a
  ~0 row). A dropped pick errs by ~a term's magnitude (~1e5-1e6) against an atol of ~1-3, so it fails loudly.
- The comparison is robust to any decode error: `want_o` is built from `yv = host(dy)` (`:2764-2768`), the
  kernel's own `dy`, and the kernel reads the same `dy` - so any error in `dy` cancels in the comparison and
  only `dy`'s magnitude matters (which the tolerance now accounts for). The decode is separately validated by
  the passing `experts_rdna_down` check on the same blocks; I spot-checked the report's citations
  (host `ue4m3` `src/ik2/ik2_kernels.cu:2891-2898`, device `ue4m3_h2` `:3799-3805`, `nv_pair_h2`
  `:3806-3810` - all present as cited, and the normal-case value `2^(e-8) (1 + m/8)` matches on both sides).
- The CMake registration is correct. The `add_test` (`:1551`) sits in the shared CUDA / HIP block (`:1472`)
  with no inner `if(_ik2_hip)` / `if(NOT _ik2_hip)` between it and the block head that would exclude HIP, so
  it registers on both backends; `enable_testing()` (`:2526`) is reached under `MAYA_BUILD_TESTS` (mortar's
  and the verified configure's setting). The name does not collide within the section (this is the first
  `add_test` for `ik2_kernels_test` in the CUDA / HIP section; the Intel one at `:178` is in a mutually
  exclusive section). `set_tests_properties` targets the test the line above defines.

**Behaviour with the feature OFF unchanged (byte-identical paths) - verified.** There is no runtime switch;
the operative question is whether the engine binary changes. It does not: `saguaro-ik2` is built from
`src/ik2/ik2_main.cu` etc. (`CMakeLists.txt:1485`), none of which is in the diff, and `add_test` /
`set_tests_properties` alter no target's sources or compile flags - so the engine binary is byte-identical
before and after (the report's "answers are not affected" follows from this plus the untouched kernel). Within
the test file the change sits entirely inside `#ifdef MAYA_USE_HIP` (`:2664`-`:2786`, `test_experts_rdna` at
`:2667`), so a CUDA build compiles it out - the CUDA test binary is unchanged too.

**Locks / threads / stdout interleaving - no concern.** The change is single-threaded test code (no locks, no
threads, no atomics) plus a CMake registration (no runtime behaviour). No nested acquire of a non-reentrant
lock is introduced (there are no locks). The new code adds no stdout line - it only computes `worst_o` and
changes one argument - so the test's output interleaving is unchanged.

**Generated file (serve/qfn_engine.py) - untouched, no regeneration owed.** `git diff ec20e9978..HEAD --
serve/ engines/` is empty; the diff is exactly CMakeLists.txt, tests/ik2_kernels_test.cu and the report.
Nothing under `serve/` or `engines/qfn/` changed, so no regeneration via `tools/saguaro/extract_qfn_engine.py`
is owed (and `serve/qfn_engine.py` was never hand-edited).

**Tests that really exercise the change - yes.** The changed check still calls `k::moe_rows_combine`
(`:2763`) and holds it to the double reference (`:2780`); only the tolerance changed. The ctest registration
means the test now actually runs under `ctest` on GPU builds instead of being able to hide (the plan's
"No tests were found"). The simulation independently confirms the check still catches a real bug. The durable
verification is this committed-and-registered test, run on a card (the manager's).

**No paths outside the repo, no secrets - clean.** The code diff carries no absolute path and no secret: the
CMake uses the relative source path `tests/ik2_kernels_test.cu` and the target name; the test change is pure
arithmetic. (The report's prose names the plan's own `/tmp/gpu-status` and the manager's card paths - that is
documentation of the plan's GPU procedure for the manager, not code that reads or writes outside the repo.)

**Hygiene - clean.** Three named-path commits (verified per commit); zero attribution trailers; the worktree
was clean at review start; the report is tracked (force-added past the shared exclude, the house way);
PLAN-ik2-hip-moe-combine.md is left uncommitted (the house way).

## Independent verification (CPU-only, one at a time)

I ran no GPU binary, no engine, no card tooling. Everything below is CPU-only and stayed inside the worktree
(output under `scratch/`).

1. **Re-ran the coder's CPU simulation** - `g++ -O2 -o scratch/sim_combine_review scratch/sim_combine.cpp &&
   ./scratch/sim_combine_review` (output `scratch/sim_combine_review_out.txt`): **byte-identical** to the
   committed `scratch/sim_combine_out.txt` (`diff` clean). It reproduces the report's table: the old fixed
   tolerance fails 10 of 20 NVFP4 and 14 of 20 Q8_0 seeds at 1-2 of 1024 outputs each (the mechanism), the
   new tolerance passes 0 of 40 runs with worst use 2.1% of it, the kernel's error never exceeds its own FP32
   bound (worst 0.79 of it), and a dropped-pick bug is caught on 40951 of 40960. Fidelity points I checked:
   the simulation's `wtr` uses `frand(1.0f)` (uniform [-1,1], `scratch/sim_combine.cpp:156`), matching the
   test's `fvec(rows, 1.0f)` (`tests/ik2_kernels_test.cu:2760`, `fvec` `:48-52` filling each element with
   `frand(a)`, `:47`) - not a constant; its `rand_blocks` / decode / `act` mirror the test's; its combine
   reference and fma order mirror `:2766-2768` and `ik2_rdna.inc:171-184`. Its seed list includes the test's
   own rng seed `20261116` (`tests/ik2_kernels_test.cu:36`), and at that seed the old tolerance fails
   (1/1024 NVFP4, 2/1024 Q8_0) while the new one passes (0) - the mechanism fires on data of the test's own
   kind and the fix clears it. (The simulation's `dy` is a disclosed proxy - a sequential FP32 sum of the same
   exact products - which is sound because the comparison reads `dy` on both sides, so only its magnitude
   matters; the report states this.)
2. **Verified the ctest registration** against the coder's existing CUDA configure tree -
   `ctest --test-dir scratch/build-cuda -N -R ik2` (lists, runs nothing): `Test #101: ik2_kernels_test`, and
   `scratch/build-cuda/CTestTestfile.cmake:207-208` carries `add_test(...)` + `TIMEOUT "1800"` with
   `_BACKTRACE_TRIPLES` pointing at `CMakeLists.txt;1551;add_test` - the new line. This confirms the
   registration and the timeout from the current tree. (A HIP configure needs ROCm, absent on this box; the
   registration sits in the section both backends share, so mortar's HIP build lists it the same way - read
   off the guard, `CMakeLists.txt:1472` / `:1468-1471`.) I did not re-run a fresh configure or rebuild: the
   existing tree already reflects HEAD's CMakeLists.txt (its CTestTestfile backtrace points at the new
   `:1551`), so a fresh configure would be redundant.
3. **Scope / hygiene checks**: `git diff --name-only` / `--summary` (three files, one new, no mode/renames);
   `git diff -- serve/ engines/` empty; per-commit `git show --stat`; attribution grep (zero);
   `git check-ignore` for REVIEW-RESULT.md (the shared exclude's line 42 names it - the path git reported was
   not read or followed) and for `scratch/` (`.gitignore:22`).

Not run: the plan names `ik2_kernels_test` as the module, which is a GPU test - not run here, listed for the
manager. No other test module was run (the plan names none).

## Findings by severity

**No blocking findings and no nits.** The change is correct, independently verified, and follows the
codebase's existing patterns (the down check's `worst_mag`, the Intel / SYCL registration, t4_check's 1800 s).
The following are observations - INFO, no action owed:

- **INFO-1 (GPU-less ctest runs).** Registering a GPU test with ctest means a `ctest` run on a CUDA / HIP
  build machine with no GPU will now fail on `ik2_kernels_test` (the test exits 1 via the `CU` macro on
  `cudaGetDeviceCount` failure, `tests/ik2_kernels_test.cu:3839`, macro `:38-45`). This is consistent with the
  codebase's existing convention for GPU kernel tests - `mm3_kernels_test` (`CMakeLists.txt:1362`),
  `hy4_kernels_test` (`:1307`) and the Intel `ik2_kernels_test` (`:178`) are all registered the same way,
  without a GPU-less skip - and the plan explicitly asks for the registration so the test cannot hide. ctest
  on a GPU-less GPU build already fails on the sibling GPU tests, so this introduces no new class of problem.
  Noted so the manager is aware; no action owed.
- **INFO-2 (the proof lives in gitignored scratch/).** The report cites `scratch/sim_combine.cpp` /
  `scratch/sim_combine_out.txt` as the proof; those are in gitignored `scratch/` (`.gitignore:22`) and are not
  committed, so they are not reproducible from a fresh checkout. That is the house convention for working
  scratch, and the durable verification is the committed-and-registered `ik2_kernels_test` itself (run on a
  card). I re-ran the simulation here from the coder's worktree and it is byte-identical, so the fix's
  correctness does not rest on the uncommitted artifact. No action owed.
- **INFO-3 (a theoretical 0/0 in expect()'s printed ratio).** `expect` computes
  `worst = err / (atol + rtol * |want|)` (`tests/ik2_kernels_test.cu:87`); with the new atol `1e-6 * worst_o`,
  a `worst_o == 0` would make that 0/0 (NaN) for a zero output. Unreachable with this test's data (random
  `rand_blocks` weights and `frand` inputs make every term nonzero, so `worst_o > 0`), it would affect only
  the printed "worst ... of the tolerance" figure and not pass/fail (`err <= lim` holds at `0 <= 0`), and it
  is the same pattern as the existing down check's `worst_mag` (`:2757`). No action owed.

**Correctly identified and left alone** (the report's open question 3, which I confirmed):
`moe_rows_combine_kernel` sorts and sums at most `min(K, 16)` picks (`int r[16]`,
`src/ik2/ik2_rdna.inc:169-170`) - a hypothetical model with K > 16 experts per token would silently drop
picks 17..K. Inkling 2 takes K = 8 and the CUDA combines take any K, so this is a pre-existing latent
divergence only a hypothetical model would reach. The report notes it without fixing it (out of this plan's
scope, which is the test's tolerance); that is the right call - raising the cap would be a kernel change this
plan's proof does not ask for, and the kernel is otherwise byte-identical here.

## GPU tests left to the manager (the report's list, verified sensible)

I ran none of these (no GPU here; the cards serve other work). The report's list stands:

1. **mortar (gfx1201), the plan's run**: HIP build with `-DMAYA_BUILD_TESTS=ON`, build and run
   `ik2_kernels_test`. Expect `all passed` - in particular `moe_rows_combine NVFP4` and
   `moe_rows_combine Q8_0` ok (the fix; the neighbours were already green) - and `ctest -N -R ik2` listing the
   test / `ctest -R ik2_kernels_test` running it (the registration; the "No tests were found" gone).
2. **Greedy A/B, mortar's Inkling config** (the plan's: port 8091+, `CLAIM` in `/tmp/gpu-status`, standard
   install untouched): the engine binary is unchanged by this plan (test-only fix), so before/after greedy
   answers must be identical - run it as the regression witness and the rebuilt-tree check; a difference would
   mean the tree, not this plan, moved.
3. **Optional, a CUDA card**: a full `ik2_kernels_test` run on an NVIDIA card - the registration now covers
   CUDA builds too, and the test file changed only inside its HIP-only block, so CUDA behaviour is unchanged
   by construction; the run is a general regression check of the now-registered test.

## Closing

VERDICT: MERGE. The fix is correct (verified independently: the simulation re-run is byte-identical, the
ctest registration confirmed from the current tree, the engine byte-identical by construction), it mirrors the
codebase's existing patterns, the test still catches real bugs, and the report is thorough and honest about
its limits (open questions, the GPU runs left to the manager). The observations above are informational; none
requires action.

This file is the one write. It is committed named-path with `-f` past the shared `info/exclude` line 42 that
names REVIEW-RESULT.md (the house way, per the sibling reviews); nothing else edited or committed; no code
touched; no GPU run, no engine, no nvidia-smi / rocm-smi; no sub-agents; relative paths only, no `cd`, no
`git stash`, no `pkill -f` / `pgrep -f`; scratch files under `scratch/` only; nothing outside the worktree
read, listed or written (the shared exclude's own path was reported by `git check-ignore` and not followed).