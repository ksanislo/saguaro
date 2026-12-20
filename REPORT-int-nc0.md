# REPORT-int-nc0 - the NemoChonk N0 integration onto the 1.4 line

Base: saguaro/q1-int-14n's newest tip 15f9eb3963 (fetched; the saguaro remote's q1-int-14n was one step
behind at b782e8616 - the local tip carries the test_priority race fixes on top, so the local tip is the
newest). Branch saguaro/q1-int-nc0 from there. The plan's eleven merges: ten of the branches needed no
merge commit - nc-n0-1 .. nc-n0-10 and nc-n0-7b-iq2xxs are all ancestors of the base (merged into the
int-14h/i/j/k/l line, whose merges are in the base's history; `git merge --no-ff` on each said "Already up
to date", the int-14k p3-grow-path precedent - "satisfied by the base, no action taken"). The eleventh,
saguaro/q1-nc-n0-11 (N0.11, the gfx1201 tuning pass off-card), merged --no-ff at fa151a0aa; the three
review-nit folds follow it (250f4e7c5, 3467d8e9a, e3d88a66f). All plain messages, no attribution trailers,
no push. No VERSION change; the manager tags and pushes.

## State found

- The worktree came up with the untracked MERGE-STATUS.md and .merge-rc of an interrupted prior attempt
  (moved to scratch/int-nc0/, the int-14k precedent). Its conflict prediction - the four files below - is
  exactly what this run's merge hit; no MERGE_HEAD was left, and the merge ran from scratch.
- ref/PLAN-nemochonk.md and ref/DECISIONS-ken-nemochonk.md are in the tree (the plan's two refs); the
  NemoChonk code stays under its family dirs (models/nemochonk/, tools/nemochonk/,
  tests/fixtures/nemochonk/) per ref/PLAN-nemochonk.md section 7.

## The merges

| # | branch (tip) | result |
|---|--------------|--------|
| 1-10, 7b | nc-n0-1 .. nc-n0-10, nc-n0-7b-iq2xxs (02cc38626 .. 0c753aaf9) | already in base - merged at int-14h (n0-2, n0-3, n0-9), int-14i, int-14j (n0-4, n0-5), int-14k (n0-6), int-14l (n0-7b, n0-8, n0-10); no merge commits created |
| 11 | nc-n0-11 (2ad943c59, review MERGE-WITH-NITS) | fa151a0aa, the table below |

### nc-n0-11's merge (fa151a0aa) - the conflicts and the calls

Three merge bases (the n0-4 tip 956d218b7, the n0-6 tip 18a797392, the n0-7 tip 81f7ea668 - the branch
merged n0-4 and n0-6, both already in the base via int-14j/k). Six conflicts:

1. **models/nemochonk/CMakeLists.txt** - HEAD's union kept whole. The branch's seat carries every target
   the base has for the family and nothing more (its job commits touch only kernels and tests; its
   dependency-merge CMake work is the same union the n0-10 merge and int-14j/k already built); the base's
   side adds the n0-2 loader, n0-8 lane, n0-9 dense and n0-10 mtp targets and the 14-test WARNING the
   branch predates. The branch's side contributes no target the merged tree lacks.
2. **models/nemochonk/moe/moe_gpu.cu** - the two sides unioned in launch_expert_down: the branch's
   moe_shape() threads + dim3(nexp, isplit) grid over the base's 9x9 type dispatch (n0-7b's five IQ types
   as down types). The kernel body's item split (branch: contiguous disjoint slices by gridDim.y, 1 =
   N0.7's whole-list block) and the type-generic dots (base) auto-merged disjoint - verified: the merged
   file differs from the branch's only by n0-7b's additions and from the base's only by the branch's
   striding/split changes.
3. **models/nemochonk/tests/moe_parity_test.cpp** - both additions kept: the base's iqxxs() (n0-7b) and
   the branch's shape_table(); main() calls both. 11601 checks 0 failed (11591 + the branch's 10, the
   n0-11 review's figure).
4. **tools/hip_syntax_check.py** - the base's QFN machinery, the models/ sweep and the two-count summary
   kept; the branch's models arm split taken: models/nemochonk/moe/ keeps -DNEMOCHONK_MOE_GPU=1, the
   family's kernels take -DNEMOCHONK_BACKEND_HIP=1 (the macro the HIP CMake build sets - without it
   gdp_chunk.cu's HIP tier dispatch was not the one syntax-checked; the branch's review verified the split
   at 98/98 on its tree).
5. **REVIEW-RESULT.md / FIX-REPORT.md** (modify/delete) - the branch's task papers, resolved to deleted:
   the base dropped the root task papers (int-14m's rule, test_repo_tidy) and the plan says task papers are
   git rm --cached in the merge commit.
6. **REPORT-nc-n0-11.md** (added by the branch) - git rm --cached in the merge commit, same rule. The
   n0-3/4/5/6 reports the branch carries were left out by the recursive merge itself against the three
   bases (the base already dropped them at int-14h/j/k).

Nothing dropped: every family file the merge index holds is byte-identical to the branch's version, except
the four above and gdp_chunk.cu, which keeps the base's int-14j include fix (cuda_fp16.h on HIP too)
beside the branch's gdp_half split - the union compiled clean under both toolchains (below).

## The review nits (the plan's "fold the one-liners; list the others as owed")

Folded here (one commit each, after the merge):

- **nc-n0-10's N1** (mtp.hpp:13-15 claimed every matmul and rms norm is moe.hpp's dense_mm / rms_norm):
  the comment now says the matmuls are moe.hpp's dense_mm and the rms norms are this header's
  mtp_rms_norm (op-order-identical to moe.hpp's, which is not device-marked), and the device norm kernel
  runs its own warp-shuffle reduction (mtp.cu:4-6 states that correctly). Comment-only.
- **nc-n0-11's N1** (moe_tune.hpp had no trailing newline): added - the class N0.6's review raised and
  N0.6 fixed at ad38790e1.
- **nc-n0-7's N4** (.gitignore): `!/models/nemochonk/ref/` re-included next to the family's own
  re-include - the shared clone's info/exclude `ref/` rule ignored new files there (fixture.hpp stayed
  tracked, new files needed git add -f). The negation beats the exclude rule: git check-ignore verified
  (the path ignored before, not ignored after).

Already in the base when found (verified, no action): nc-n0-1's N1 (the gguf.py / fixture.hpp comments
already carry the NEON 1-ulp note), nc-n0-2's N1 + nc-n0-6's N1 + nc-n0-7's N8's WARNING half (the
WARNING lists all fourteen tests), nc-n0-9's N1 (the CMakeLists trailing newline).

Owed (not folded - each review's own routing, listed for the record):

- nc-n0-5's N6: dsa.cu:17-20's comment "This tree has no nvcc and no hipcc" is stale (nvcc is on this box,
  off PATH). The review: no action while dsa.cu stayed pinned to its compile point - "fold the wording
  into the next card-box touch".
- nc-n0-5's I1: ord_key's signed-zero ordering (dsa.cu:28-32) - the optional one-liner the review routed
  to "the next device touch" (the compile pin no longer binds; the manager's call).
- nc-n0-9's N2: mm_round_act never calls check()/sync() after its three kernel launches (mm and
  ffn_relu2_clamp do) - "worth folding into the card job's harness work" (the device tests need the
  device-memory harness first).
- nc-n0-7b's O1: models/nemochonk/ref/fixture.hpp's row_bytes (and decode) carry no IQ3_S (21) case -
  "belongs to nc-n0-7, not this job"; nothing fails today (no test reads an IQ3_S tensor through the
  fixture; the tiny goldens stay MXFP4 / Q8_0).
- nc-n0-7's N8's second half: the `if(TARGET ggml-cpu)` gate has no else message - the n0-10 review ruled
  N8 answered by the complete WARNING list (the root always FetchContents llama.cpp, so the gate is dead
  in every real configure); noted, not reopened.
- nc-n0-6's I1: the MQA device entries have no np <= 0 row guard (the host entries zero-fill; the device
  merge would emit NaN there) - for N1's glue that composes the device entries, not this library.
- nc-n0-11's I1: the three shape slots are unsynchronized function-local statics (write-once tuning knobs;
  if a batch ever re-toggles mid-flight, make them std::atomic<int> or guard them - the n0-4 review's N2
  mutex precedent guards state read during dispatch).

## The plan's checks (all CPU-only, nice -n 10, -j 16; logs under scratch/int-nc0/)

Host: 40-core, loadavg 40-48 from the other tenants throughout; the NVIDIA cards present but never
touched - no GPU test binary run, the engine binary built and never executed, no nvidia-smi load (the
serve suite ran against a 0-symbol NVML stub, scratch/nvml-stub - verified ELF, zero nvml symbols - with
the cards hidden via CUDA_VISIBLE_DEVICES=; TMPDIR absolute under scratch/ per the reviews'
fresh-build-dir lesson).

1. **CUDA sm_75 ninja** - rc 0. tools/build.py --nvcc /usr/local/cuda-13.1/bin/nvcc (13.1.115)
   --llama-dir /data/llm/toolchains/llama.cpp-3cf03257 (the plan-named toolchain), then
   -DMAYA_BUILD_TESTS=ON and the full build: 750 targets, rc 0. The ten family .cu through nvcc
   (gdp, gdp_chunk, dsa, dsa_launch, mqa, mqa_launch, mm, hc, moe_gpu, mtp), all seventeen nemochonk test
   binaries + the two device tests + nemochonk_describe built; the engine qfn/saguaro-qfn (117,727,816 B)
   built in 12:07, never run. 16 `warning:` lines, every one in a file the merge never touched
   (src/core/weights.cpp x9, glm_fast.cu, glm_ffn.cu, ds4_kernels.cu x2, hy4_model.cu, generate.cpp x3,
   stl_algobase.h) - zero in any nemochonk file; the merge's diff is models/nemochonk/ +
   tools/hip_syntax_check.py only. The CPU build (scratch/build-cpu, -DMAYA_BUILD_TESTS=ON, ggml at the
   toolchain): rc 0, 377 steps, 0 warnings.
2. **CPU ctest -L nemochonk** (the plan's "NemoChonk's CPU tests must pass") - 21/21 passed serially
   (43.37 s*proc), cards hidden: gdp, dense, gdp_chunk, gdp_chunk_gate (ok), fixtures, ref, loader,
   loader_py, gdp_fixture, dense_fixture, gdp_chunk_fixture, dsa, mqa, moe_parity, moe_fake, moe_ggml,
   mtp_parity, mtp_chain, moe_cpu_lane, dsa_device, mqa_device. The three merged modules re-run direct:
   nemochonk_moe_parity_test 11601 checks 0 failed (the base's 11591 + the branch's 10 shape_table
   CHECKs), nemochonk_mqa_test 913/0 (+8), nemochonk_gdp_chunk_gate_test ok (+9) - the n0-11 review's
   per-file additions to the digit. The full ctest suite was not run (not plan-named; the merge touches no
   path outside the family + the one tool, and the serve/tools suites below cover the rest).
3. **HIP syntax check** - the brief's exact command (python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
   -j 16): rc 0 - "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201", 0 FAIL. The
   101 includes the family's ten models/ files under the merged arm split (the kernels with
   NEMOCHONK_BACKEND_HIP=1 - gdp_chunk.cu's HIP WMMA tier included, with the base's int-14j include fix
   and the branch's gdp_half split - and moe_gpu.cu with NEMOCHONK_MOE_GPU=1); mm.cu / hc.cu / mtp.cu
   take their first HIP syntax check with the merged arm (they read neither macro; the arms differ only in
   the define, so their result is the same either way - now on the record).
4. **check_non_linux** - rc 0: "33 of 33 source(s) checked", 642 backend entry points declared / 564
   called / all defined in every backend (CUDA, HIP, Metal), with SAGUARO_GGML_DIR at the toolchain. The
   two SKIPs are int-14o's documented pair, outside every merged hunk: pool.cpp (the Mac-approximation
   world's platform header) and generate.cpp (the settings_file.hpp -> strata_fmt/sf_json.h chain has no
   include-path seat in that world).
5. **check_env_ban** - rc 0: "3132 reads, all in the allowlist (2281 pairs)". The merge adds no env read.
6. **The five gen_* --check** - all rc 0: gen_env_switch_table, gen_kernel_registry, gen_region_map (every
   anchor resolves), gen_settings_doc, gen_tuning_table.
7. **serve suite** - rc 0: "Ran 2528 tests in 2047.4 s - OK (skipped=24)", zero FAIL/ERROR, on the venv
   python (unittest discover -s serve -p "test_*.py" -t .), the 0-symbol NVML stub, cards hidden. The skip
   count 24 matches every record (int-14i's review 24, int-14o's 24).
8. **tools suite** - tools/run_tests.py on the venv python (the sanctioned runner): "3958 tests in
   1289.0 s - 3871 ok, 85 skipped, 2 failed". The two failures are the plan's known set, exactly
   (int-14o's record): test_rename_upstream.RealTree's test_check_passes_over_the_worktree and
   test_internal_tool_check_passes_over_the_worktree - rename_upstream.py --check's strata:: findings are
   all in files the merge never touched (serve/test_read_rate.py, src/ds4/ds4_arch_defaults.cpp,
   src/gpu/fake/gpu_fake.hpp, tools/lint/raw_alloc.py, tools/mem_route_mini/, tools/qwen4/engram_check.py).
   int-14o's three load-flakes (test_setup_tui's ctrl-c pair, test_p40_sweep_disk's trap) did not appear
   this run. test_repo_tidy passes (run one at a time and inside the suite - no tracked task papers after
   the merge; the report below is committed after the suite, the int-14o pattern). The 85 skips are the
   suite's standing environment gates (the absent third_party/llama.cpp for the ggml-gated modules, no
   installed model, optional dependencies, platform).

No card time was taken: no GPU test binary run, the engine binary built and never executed, no
nvidia-smi or NVML load (the serve suite's stub; the cards hidden). The nvcc / ROCm-clang /
check_non_linux activity is build and -fsyntax-only only.

## GPU / card work owed to the manager (none run here)

Consolidated from the eleven branches' reviews (each report's owed list stands; the family's):

1. **The N0.11 card batch itself** (REPORT-nc-n0-11.md sections 4-5): the candidate timing sweep - walk
   each kernel's table in one process load via the three set_shape toggles (gdp_chunk_set_shape,
   mqa_set_shape, moe_set_shape), time each, the winner >= candidate 0 beyond noise on every timed shape,
   decode and prefill timed separately (MoE candidate 2 is a decode no-op - expect parity with 0 at T=1);
   per-candidate VGPR / LDS / occupancy on gfx1201 (the sm_75 -Xptxas table is the proxy; the HipWmma
   tile's 49280 B and the expert's 21856 B are the LDS-side predictions); the real HIP build links and the
   alternate shape entries run (GDP scan 32 / kkt 64, MQA block 128 / 64, MoE threads 128 / isplit 4 have
   never executed anywhere).
2. **The real-weight NC BAR** (rel <= ~1.5e-2 per seam vs llama.cpp 3ea58b12, near-tie pick rule,
   unexplained flips 0; goldens outside git at /opt/llm/models/...): the N0.1 slice goldens' re-hash (the
   n0-1 review's I1 - one sha256sum on the box), the GDP / DSA / MQA / MoE / MTP seams on the published
   files, the Q2_K file's parity from goldens regenerated with the fixed ref.py (n0-7's FIX-REPORT:73-75),
   the IQ2_XXS / IQ3_XXS parity on the published unsloth files (n0-7b's list 1), and the index-key int8 KL
   at long context (the plan's NR3).
3. **Device execution past blockDim 1** for every family library, behind the device-memory harness first
   (the tests pass host std::vector pointers): gdp (the l2 / out_norm warp trees, NR2, rows), gdp_chunk
   with a tail-chunk case (T % 16 != 0 - the n0-4 F1 fix is device-only, compile-verified), dsa (the
   radix histogram's atomicAdd, the 1024 shared scan, top-2048 over 1M keys), mqa (the block sums' f64
   order, the ubatch > 64 rows and the NR4 chunk/ubatch sweep 32..4096 - #35129's gfx1201 hazard class),
   moe (device-vs-CPU bit parity of q8k_block_d / wblock256_d / the expert paths, the 9x9 dispatch's five
   new block dots, the expert item split's disjointness on real work lists), mtp (mtp_attn_launch /
   mtp_rms_norm_launch against the host path; the optional device-body-on-CPU test is the report's open
   item 3 decision).
4. **The CPU lane's avx2 / avx512 tiers** on a wider-ISA host (mortar - this box is AVX1; the n0-8 review's
   I1), plus the aarch64 scalar-build confirmation.
5. **The WMMA-MoE scoping call** (n0-11's I5): the plan's job sentence lists "WMMA where the DS4 HIP path
   uses it"; the coder's documented judgment (REPORT-nc-n0-11 section 2: DS4's HIP WMMA tiles 64 rows of
   one expert's tokens, Nano routes top-10 of 512 - a 16-row fragment rarely fills, the expert kernel is
   GEMV-bound at decode, an unverifiable new candidate would burn card time) - the manager confirms
   "ship no WMMA MoE candidate here" or schedules the follow-up (the exact-int argument, REPORT section
   6 Q4).
6. **The Q5 scoping flag** (n0-10's I5): the library's State holds f32 rows (the correctness path the tiny
   goldens judge); int8 is the runtime's memory-layout decision (N0.5's store, N0.6's kernel, N1.4's tier)
   - confirm the split or amend the scope.
7. **The dense K-quant scope call** (n0-7b's report open question 1): a name-level header read of whichever
   published file the manager runs, then the decision; and the 9x9 dispatch's build-time cost (O3 - this
   run's full CUDA build: 12:07 engine, rc 0, no growth problem seen).
8. **The inherited card obligations** of n0-5 / n0-6 / n0-7 / n0-9 (REPORT-nc-n0-5 / -6 / -7 / -9's lists,
   each confirmed still standing by the later reviews): the DSA real-weight BAR, the MQA real-weight kqv
   seams, the MoE's Q2_K / IQ3_S activation-rule parity from regenerated goldens, the mm/hc GPU-vs-CPU
   parity under MAYA_ENABLE_CUDA / _HIP at the same bars, the P40 sm_61 build-arch note.
9. The toolchain-location confirmations the n0-7 (I2) / n0-10 (I2) reviews asked for: this run used the
   brief's own paths (/data/llm/toolchains/rocm-7.1-syntax, /data/llm/toolchains/llama.cpp-3cf03257,
   /usr/local/cuda-13.1/bin/nvcc) - the plan names them, so the confirmation is implicit in the plan; the
   records stand.

## Open questions for the manager

1. **The ten no-op merges**: the plan's order is satisfied by the base (the branches are ancestors; git
   creates no commit for an already-merged branch). If the manager wants --no-ff commits recording the
   order anyway, they are empty and can be re-created on request - none exists on the branch now (the
   int-14k precedent: "satisfied by the base; no action taken").
2. **int-14n's REPORT** (the plan's known-failures reference) is in no tree and no history (the report
   drops are the house rule - int-14m dropped the 28 root REPORT-*.md; the int-14n report was never
   committed). The known-failures set was taken from REPORT-int-14o.md's record (int-14o ran on int-14n's
   tip): the two test_rename_upstream RealTree failures - the exact set this run hit.
3. **The report itself**: committed with git add -f past the shared clone's info/exclude (the house pattern
   for the integration reports - int-14o's open question 5). test_repo_tidy passes at the tools-suite run
   (before this commit) and would name this file if run after; the rc-final untracking stays the manager's
   call.
4. **The prior attempt's leftovers**: MERGE-STATUS.md / .merge-rc (untracked at start, moved to
   scratch/int-nc0/) - its four-file conflict prediction matched this run exactly; nothing else was left
   behind (no MERGE_HEAD, clean tree).
5. The n0-11 branch's own report (REPORT-nc-n0-11.md, on disk untracked after the merge's git rm --cached)
   carries the card-batch recipe and the WMMA judgment the manager needs for items 1 and 5 above.

## Run discipline

CPU only throughout: no GPU test binary run, no engine run, no nvidia-smi run as a command, no NVML load
(the serve suite's 0-symbol stub; the cards hidden via CUDA_VISIBLE_DEVICES= in every test run). Stayed
inside the worktree; relative paths only, the three sanctioned toolchain paths and the venv python
(/opt/llm/saguaro/.venv/bin/python) as arguments to the plan's own commands, nothing read or listed
outside them. Temp files and logs under scratch/ (scratch/int-nc0/, the two build dirs, scratch/nvml-stub,
scratch/tmp). No cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; named-path
adds only (never git add -A); no Co-Authored-By / Claude-Session / Assisted-by lines; no push.