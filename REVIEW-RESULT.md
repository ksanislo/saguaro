# REVIEW-RESULT: quant-kernels-one-145 (the shared quant kernels merge)

MERGE-WITH-NITS

`git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` (78 files, +1251/-5851: the 14 shared quant files
moved `src/ds4` + `src/hy4/ds4` -> `src/kernels` under family-free names, the two `iq.cu` / `iq_cpu.cpp` /
`gguf_cpu` copies merged into one behind `DS4_IQ_MIN_FORMS`, every consumer and build path rewired, `src/hy4/ds4`
deleted, the report) read against `PLAN-quant-kernels-one-145.md` and `REPORT-quant-kernels-one-145.md`, and
re-run here CPU-only with no GPU of any kind. No correctness bug found. Behaviour with the feature off is
unchanged: the minimum-rounding forms are fenced out by the preprocessor for every build that does not set the
flag, the `MF=-1` instantiation is the pre-merge ds4 body term for term, the census removes no kernel name from
any engine, and the 13 baseline CPU tests pass one at a time exactly as at the base. Every gate the plan names
was re-executed in this worktree - the CUDA build of all six engines with the four merged TUs touched first so
it is a fresh compile, the HIP syntax check of the changed files through the configure's own database, the two
tool modules, both env gates - rather than taken on the report's word. The findings are report-accuracy and
comment defects, none of which changes a bit: the report's row 1 calls hy4's `SWITCH_EXP` dispatch "inert for
ling" on a reason that is factually wrong (ling reaches the six changed sites and its loader accepts the types
the switch adds - F1 below), the report cites the CPU tests as proof of a device-kernel claim they cannot
prove (F2), and a CMake comment says `DS4_IQ_MIN_FORMS` is off for `saguaro-ik2` where the file defines it
(inertly - F3). The side taken on every row follows the plan's rule; nothing is unpushed-but-blocked, nothing
weakened, no lock nested.

## What I re-ran here (no card; every log under `scratch/`)

- **CUDA build of the changed targets** (`scratch/build-base`, the cache verified: nvcc
  `/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`, tests off). I touched
  `src/kernels/{iq.cu,iq_cpu.cpp,gguf_cpu.cpp,lt.cu}` first and rebuilt
  `saguaro-model maya-ds4 saguaro-ling saguaro-ik2 maya-mm3 maya-hy4` with `nice -n 10 ninja -j 6`:
  **rc 0**, 32 steps, all four merged TUs recompiled across the six engines, **zero warnings from any merged
  file** (`scratch/rev-engines-build.log`, `scratch/rev-engines-rebuild.log`; the coder's full log
  `scratch/step2-engines-build.log` agrees - its warnings are the pre-existing ones in files this branch does
  not touch).
- **HIP syntax check of the changed files** (`scratch/rev-hip-syntax.log`, script `scratch/hip_select_check.py`):
  through the one-time configure's 757-entry `compile_commands.json` (`scratch/hip-syntax/configure`,
  `CMAKE_HIP_COMPILER` `/data/llm/toolchains/rocm-7.1-syntax/llvm/bin/clang++`, `MAYA_GGML_DIR`
  `llama.cpp-3cf03257`, `MAYA_BUILD_TESTS=OFF`), the 58 changed C-family files select **89 TUs, 89 of 89 rc 0**
  for gfx1201, 0 errors. `src/ds4/ds4_ernie_rx.cu` (one include line changed; no database entry - it is built
  only by `tools/ds4/build_ernie_rx.sh`) I checked directly with that script's own flags under the syntax
  toolchain: **rc 0, 0 errors** (`scratch/rev-ernie-rx-hip.log`); its 26 `nodiscard`/`-Wunused-result` warnings
  are all pre-existing, on lines the branch does not touch (the file's only change is the include at :19). The
  668-file full sweep was **not** run; it stays the manager's, as the prep left it.
- **The 13 baseline CPU tests, one at a time** (`scratch/rev-cpu-tests.txt`): `ds4_iq_host_test`,
  `ds4_iq512_rows`, `ds4_iq512_rows_default`, `ds4_iq_avx1_rows`, `ds4_iq_avx1_rows_default`, `ds4_mx_rows`,
  `ds4_q6k_mmv_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `hy4_lane_concurrent_test`,
  `ling_gu_clamp_test`, `ling_unit_test`, `ling_mv_heads_test` - **13/13 passed**, matching
  `scratch/baseline-tests.txt` and `scratch/after-merge-tests.txt`.
- **The tool modules the report names**, one at a time: `tools.test_changed` **11 OK**
  (`scratch/rev-test-changed.log`), `tools.test_check_pre75` **11 OK** (`scratch/rev-test-pre75.log`) - their
  fixture paths repointed to `src/kernels/`, assertions unchanged, and the Pascal trap-guard test still pins
  the `__CUDA_ARCH__ < 700 __trap();` shape in `src/kernels/iq.cu`.
- **`tools/check_env_ban.py`**: **rc 1**, one site, `tools/gate/small_ram.py:677` reading
  `SAGUARO_IK2_SLOT_DIR`. **Verified pre-existing at the base, as the report claims**: the pair is absent from
  the base's allowlist (0 `small_ram.py` lines at `a13b49abf2`, and the same 0 at HEAD), the read is present at
  the base, and `tools/gate/small_ram.py` is unchanged base..HEAD (`scratch/rev-check-env-ban.log`). The
  allowlist is consistent with the tree otherwise: 274 `src/kernels` pairs, 0 `src/hy4/ds4`, all 23 `iq.cu` and
  11 `iq_cpu.cpp` env names listed.
- **`tools/gen_env_switch_table.py --check`**: **rc 0** (`scratch/rev-gen-env.log`).
- **The census, verified against the report's table** (`scratch/census-before.json` vs `scratch/census-after-merge.json`):
  **no kernel name removed from any engine**; maya-ds4/mm3/ling each gain exactly the 5 mv_heads-cluster
  definitions (`mv_kernel_w`, `mv_heads_kernel`, `mv_heads_reg_kernel`, `mv_heads_rows_kernel`, `mv_reg_kernel`),
  maya-hy4 gains `mv_kernel_w` + `q6k_mmv_kernel`, saguaro-ik2 is identical (185 -> 185), saguaro-model loses 5
  inputs and 14 kernel definitions to the deduplicated copy with only `mv_kernel_w` added by name.
- **The plan's line measure, recomputed on disk at HEAD**: `src/ds4` 57,204 / `src/hy4` 27,573 /
  `src/kernels` 61,269 - the report's on-disk figures exactly; `scratch/lines-step2-summary.txt`'s ninja-input
  totals (118,118 -> 113,802, 568 -> 558 sources) reconcile with it.
- **The move's integrity**: 14 files moved (13 git renames at 84-99% similarity plus `cpu_prepare_rows.hpp`, a
  same-blob move - `3da0cbb5` at both ends), `src/ds4` 78 -> 64 tree entries (exactly the 14), `src/hy4/ds4`
  0 entries at HEAD, **no stale include or build path anywhere** (grep over `src/`, `tests/`, `engines/`,
  `app/`, `CMakeLists.txt`, `.github/`: no `#include` of any `ds4_iq*`/`ds4_gguf_cpu*`/`ds4_lt*`/`ds4_q6k*`/
  `ds4_par_exp*`/`ds4_mx_kern*`/`ds4_iq512*`/`ds4_iq1_codes*`/`ds4_cpu_prepare*`/`ling_ds4_compat*` and no
  `hy4/ds4` reference survives; the only old-name hits are prose comments), no forwarding header, nothing left
  behind.

## Correctness, read term for term

- **The feature-off paths are byte-identical.** The minimum/maximum rounding forms sit under the file's existing
  fence `#if defined(MAYA_USE_HIP) && !DS4_IQ_STRICT_FP && defined(DS4_IQ_MIN_FORMS)` (`src/kernels/iq.cu:522`)
  and their dispatch is guarded `if constexpr (... && MF >= 0)`, so every CUDA build (no `MAYA_USE_HIP`) and
  ling's HIP build (the flag off - `CMakeLists.txt:2465-2470` takes it off `ling_engine`,
  `ling_mixed_gu_test`, `ling_mv_heads_parity_test`) preprocesses them out entirely. The `MF=-1` instantiation
  of `sub_dot`/`sub_dot_s` is the pre-merge ds4 body term for term (I diffed the merged file's MF=-1 path
  against `a13b49abf2:src/ds4/ds4_iq.cu`), and the merged file keeps all 74 hy4-base and 59 ds4-base function
  names and all 23 env names. `tc_rows_mult` and `mv_kernel_w`'s bodies are byte-identical to hy4's base
  (name and the `WIDE` parameter aside).
- **The dispatch change, and where it is not inert.** The six expert sites (LG_/LD_/GU_/DN_/SG_/SD_) take hy4's
  `DS4_IQ_SWITCH_EXP` (`src/kernels/iq.cu:2171,2179,2793,2802,3312,3341`), which adds `kQ6_K`/`kQ8_0` cases to
  the plain switch the base ds4 copy used at its own six sites (`a13b49abf2:src/ds4/ds4_iq.cu:2023,2031,2164,
  2173,2683,2712`). Inert for ds4 and mm3 as the report says - both gate expert load through `iq::supported`
  (`src/kernels/iq.cu:2717`, which excludes Q6_K/Q8_0) at `src/ds4/ds4_gguf.cu:1704` and
  `src/mm3/mm3_gguf.cu:286/312`, so the added cases are unreachable there. **Not inert for ling** - finding F1.
- **`DS4_IQ_MIN_FORMS` placement.** Off for the three ling targets that compile the merged `iq.cu` (the flag
  would wake the MF forms in their HIP builds - step 3's same-bits rule), on for maya-hy4, `hy4_lane_bench`,
  `hy4_experts_test`, `hy4_lane_concurrent_test` (the flag's users), and on `saguaro-ik2`/`ik2_off_test`
  inertly. I verified the inertness two ways: the flag is read by `src/kernels/iq.cu` and **no other file in
  `src/`** (grep), and neither ik2 target compiles `iq.cu` (`saguaro-ik2`'s sources are `ik2_main.cu`,
  `ik2_draft.cu`, `ik2_cpu.cpp`, `ik2_lane.cpp`, `hy4_lane.cpp`, `iq_cpu.cpp`, `gguf_cpu.cpp` over the
  `ik2_kernels` library; the census agrees - 185 -> 185 kernels, no name change). The report's row 10 states
  this correctly; the CMake comment does not (F3).
- **Locks: no nested acquire of a non-reentrant lock.** `g_lmu` is acquired once, in `light_buf`
  (`src/kernels/iq.cu:2076-2092`); the `g_give_way` callback takes hy4's `give_mu` and the give-way path
  reaches `Impl::give_way` taking `give_mu` directly, so the order `g_lmu` -> `give_mu` is one-directional and
  no callback re-enters `light_buf`. The whole mechanism is ported verbatim from `src/hy4/ds4` where it runs
  today; the merge adds no new lock and no new acquisition order. The ported statics (`tc_rows_mult`'s
  `known[64]`, `mv_rows`'s `known[64]`, `mv_reg_go`'s per-device split array) are zero-initialised aggregates
  read/written under their own atomics - no dynamic-init race.
- **Threads and stdout line interleaving.** No new thread anywhere in the diff (grep: no `std::thread`/
  `std::async`/`pthread` added). The only stderr writes the merged file adds over hy4's base are ds4's
  pre-existing one-shot Q6_K mmv notices (`src/kernels/iq.cu:1608,1611` - opt-in `SAGUARO_DS4_Q6K_MMV`, each a
  single whole-line `fprintf`), now also compiled into hy4's build; ds4 has printed them since forever.
- **A generated file changed only through its source.** `serve/qfn_engine.py` is untouched - the diff carries 0
  files under `serve/`.
- **The tests really exercise the change, and none was weakened.** I read all 17 changed test/bench files: every
  change is an include path, a comment, or a fixture path repoint - no assertion added-then-dropped, no
  "answered" case turned into a skip. The Pascal trap-guard test (`tools/test_check_pre75.py`) still removes the
  `__trap()` shape and demands the compile fail without it; `ling_mv_heads_parity_test` still pins `iq::mv_heads`
  bit-for-bit against the hand-built jobs, now against the shared `mv_heads_kernel` family instead of ling's
  deleted compat wrapper; `ling_gu_clamp_test` still builds `iq_cpu.cpp` with `MAYA_LING_SWIGLU` and checks the
  clamp against ggml-cpu's dot bit for bit.
- **hy4's default-on rows now also serve the other engines' CUDA builds.** `dn_rw4`, `ne56`, `mv8`/`mv56`,
  `q8_wide`/`decode_q8_wide`, `mv_reg` and `set_tc_kernel`'s RM default are hy4's newer tuning rows, ported per
  the plan's "newer rows win" and default-on with an env switch each (all in the allowlist). The CUDA builds
  (arch 75 here) do not take the gfx11-only RM default (`tc_rows_mult` returns 1 on CUDA - `iq.cu:2033`); the
  rest fire on shape/type gates the other engines' experts reach. Bits are argued identical in the code
  comments (int-add associativity for the RW rows; `decode_q8_wide` is `decode<kQ8_0>`'s same arithmetic) and
  the card run's parity tests exercise the merged kernels bit-for-bit where their shapes reach the arms. This
  is a consequence of the one-source merge the plan mandated, not a separate change - disclosed so the manager
  sees it is not hy4-only in effect.
- **No paths outside the repo, no secrets.** No absolute path and no key/token appears in any added line of the
  diff (the toolchain paths appear only in the configure's own arguments and this review's logs).
- **D-069 clean.** No decision keys on a card's product name: every card-keyed decision reads the ISA
  generation - `gcnArchName` prefixes (`iq.cu:1782-1783`, `:2033`, `:2589`) and the `__gfx1100__`/`__gfx1101__`
  compile fences (`:27`) - which are hy4's existing rows ported verbatim, not new. "V100" appears in comments
  recording measurements only.
- **Licence headers kept.** No moved file carried a standalone Copyright/SPDX line at the base (I checked all
  14 against `a13b49abf2`), and the attribution that does exist survives: `src/kernels/iq.cu:2`'s ggml MIT /
  llama.cpp `vecdotq.cuh` note, unchanged.

## Plan conformance

Every numbered item `PLAN-quant-kernels-one-145.md` requires, each marked done with the commit that carries it
(the plan names no PLAN-UPDATE or RCA as binding; it points at `ref/RULES.md`, `ref/PORTS.md` and the two maps,
all read):

| # | Plan item | Status |
|---|-----------|--------|
| 1 | MOVE (git mv, history kept) the shared quant files from `src/ds4` to `src/kernels`, family-free names, every CMake target and include follows, no forwarding header, no copy left behind; what is DeepSeek's alone stays | done - `c9a8815339`; 14 files moved (13 renames + the same-blob `cpu_prepare_rows.hpp`), `src/ds4` 78 -> 64 entries, no stale include or build path anywhere (verified above), `ds4_gguf.cu/.cuh`, `ds4_os.hpp`, `ds4_pdl.cuh` and friends stay |
| 2 | Hy4 uses the same files; the minimum/maximum forms become ONE compile flag; list every other difference in the report and say which side is right and why; delete `src/hy4/ds4` | done - `cab5bd3b90`; the flag is `DS4_IQ_MIN_FORMS`, `src/hy4/ds4` is deleted (0 entries), the report's ten-row table lists the differences with the side and why per row - the side is right on every row (the plan's newer-rows-wins rule), row 1's "why" for ling carries the false claim at F1 below |
| 3 | Same maths, same bits for ds4, mm3, ling, ik2: the parity tests pass before and after; compare the compiled kernels' names and count per engine before/after | done - evidence in `1f477ff7ec` and re-verified here: the census moves only additively or deduplicating (no name removed, ik2 identical), the 13/13 CPU tests pass one at a time as at the base, the MF=-1 body is term-for-term the pre-merge ds4 body; `iq_parity`/`s_gemv_parity` and the 25 registered GPU parity tests are card-machine targets, listed for the manager below, unrun here as the brief directs |
| 4 | CPU build + ctest; CUDA build of the six engines (arch 75); HIP syntax of every file that changed or includes a changed one; `tools/check_env_ban.py`; licence headers kept | done - all re-run here: the six engines fresh rc 0 with no warning from a merged file, HIP syntax 89/89 + ernie_rx rc 0, `check_env_ban` green but for the one base red (verified pre-existing), `gen_env_switch_table --check` rc 0, licence notes kept; the full ctest triage (299/370 recorded, the 68 GPU-dependent failures "no CUDA-capable device") is the coder's, consistent with this box having no device |
| 5 | One commit per step; `REPORT-quant-kernels-one-145.md` with the old lines before/after (`ninja -t inputs saguaro-model`), the step-2 differences, the card runs still owed | done - `1f477ff7ec`; the line figures reconcile with my on-disk recomputation, the ten-row difference table is there (F1/F2 are its two defects), the card-run list is complete and I restate it below with one addition |

Nothing is unaccounted for: all 78 diff files are covered above, all four plan steps plus the report
requirement are done on commits, and the only work left is the manager's card runs - which the brief itself
assigns to the manager ("list GPU tests owed for the manager"), not a coder deferral.

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified); `ref/RULES.md` checked
instead - its 12-28 addition (new `SAGUARO_*` reads allowlisted: the 15 arriving pairs are in
`config/env_reads_allow.txt`, `gen_env_switch_table.py --check` rc 0, `serve/` reads no new setting) and its
"task papers are never committed into the branch's tree" line (F6, the disclosed standing pattern); and the
brief's D-069 (no decision by a card's product name), clean above. `tools/review_lint.py` run on this file: OK.

## Findings by severity

- **F1 (MEDIUM, report accuracy - read before the card run): the report's row 1 says the `SWITCH_EXP` form is
  "inert for ling because it calls only `iq::mv`/`iq::mv_heads`". That is false, and the change is a real
  (strictly more permissive) behaviour change for ling.** `src/ling/ling_model.cu` calls `iq::gate_up` at
  `:4262`, `:4287`, `:4345`, `iq::down` at `:4267`, `:4292`, `:4350`, `iq::set_gate_up` at `:5220` and
  `iq::set_down` at `:5229` - the GU_/DN_/SG_/SD_ sites the merge switched to `SWITCH_EXP`
  (`src/kernels/iq.cu:2793,2802,3312,3341`). And ling's loader accepts Q6_K/Q8_0 experts: `:1750-1751` gates on
  `iq::expert_supported`/`iq::down_supported`, which are `t == kQ6_K || t == kQ8_0 || supported(t)`
  (`src/kernels/iq.cu:2718-2719`) - unlike `supported()` at `:2717` that ds4/mm3 gate through. So at the base a
  same-type Q6_K/Q8_0 ling expert loaded and then failed at runtime ("moe: gate_up failed", because the base
  ds4 copy's GU_/DN_/SG_/SD_ sites used the plain switch), and after the merge it dispatches. (Ling's
  mixed-type Q6_K/Q8_0 already worked at the base - the split GS2_/GS3_ sites used `SWITCH_EXP` there too - and
  ds4/mm3 are genuinely inert, the report's claim for them being right.) The side taken is correct under the
  plan's rule and the direction adds only previously-erroring configurations; no type that worked at the base
  changes bits. But the report tells the manager the change cannot reach ling, and the card-run list consequently
  carries no check for this path. **Action for the manager**: correct row 1's ling clause (the commit message
  `cab5bd3b90` repeats the claim - history is immutable, the report is the fixable artefact), and either add a
  ling same-type Q6_K/Q8_0 expert check to the card runs or confirm no Ling GGUF ships such experts. Not
  FIX-FIRST: no plan item is unaccounted for, nothing is weakened, and the code change itself is safe and
  plan-directed - this is the report misleading about it.
- **F2 (LOW, report evidence misattributed): row 2 says the MF=-1 bits are "proven by the 13/13 CPU tests
  below". None of the 13 compiles `src/kernels/iq.cu`** - they are CPU-lane and host tests (`iq_cpu.cpp`,
  `gguf_cpu.hpp`, `iq1_codes.hpp`, `q6k_mmv.hpp` on the host); the only targets that compile `iq.cu` are the
  card-run tests and benches. The claim itself is true and I proved it differently: the MF code is fenced out by
  the preprocessor for every build without the flag, the MF=-1 body is term-for-term the pre-merge ds4 body, and
  the census removes no kernel name. The 13/13 proves the CPU rows' bits (row 7's claim), not the device
  kernels'. One clause to re-point at the right evidence.
- **F3 (LOW, comment contradicts the code): `CMakeLists.txt:2465-2469` says "No DS4_IQ_MIN_FORMS here or for
  saguaro-ik2", but `saguaro-ik2` (`:2221`) and `ik2_off_test` (`:2351`) still define it.** No behavioural
  effect - I verified the flag is read only by `src/kernels/iq.cu` and neither ik2 target compiles `iq.cu`
  (above, and the census) - and the report's row 10 states it correctly ("inertly ... saguaro-ik2 and
  ik2_off_test"). The comment also overstates the risk for ik2 ("the merged `iq.cu` would wake the minimum forms
  on their HIP builds" - ik2 never compiles `iq.cu`, so it cannot). Fix the comment (or drop the flag from the
  two ik2 targets); either way no bit changes. Worth doing so a future maintainer does not trust the comment
  and add `iq.cu` to ik2's sources believing the flag is already off.
- **F4 (NIT): the report's ernie_rx sentence says "the one `nodiscard` warning is pre-existing" - the log
  carries 26** (`scratch/step2-ernie-rx-hip.log` and my `scratch/rev-ernie-rx-hip.log` agree: 26
  `-Wunused-result`), all pre-existing on lines the branch does not touch. The count is wrong; the conclusion is
  right.
- **F5 (NIT): `CMakeLists.txt:1699`'s comment still says "ds4_lt.cu"** - the file is `src/kernels/lt.cu` now.
- **F6 (NIT, disclosed by the coder): `REPORT-quant-kernels-one-145.md` is committed into the tree** (`1f477ff7ec`,
  named-path `-f` past the shared git-dir exclude) against `ref/RULES.md`'s "never committed into the branch's
  tree" line, as the standing pattern the prep followed (`REPORT-int-145-prep.md` and `REVIEW-RESULT.md` are
  tracked the same way). The report discloses it and names the house answer - the manager's merge drops it, as
  it did for the prep's papers. Recorded so the merge does so.

## The card runs the manager still owes (none run here)

Restated from `REPORT-quant-kernels-one-145.md:181-197`, unrun in this review - no GPU test binary, no engine
start, no `nvidia-smi` or `rocm-smi` load:

1. `iq_parity` and `s_gemv_parity` - the plan's step-3 parity tests, card-machine targets; the CPU-side parity
   evidence is the 13/13 above.
2. The 25 registered GPU parity tests (iq1_s_parity, the glm/mm3/nemochonk/glimmer families,
   sampler/quantize_act/router/elementwise/kv_q4) - they failed here only for the absent device.
3. `hy4_experts_test` with `HY4_EXPERTS_K` - the MF minimum-form bits, the flag's actual users; the `-1`
   instantiation is proven bit-identical to the pre-merge ds4 body, the MF-on bits need hy4's card.
4. `ling_mv_heads_parity_test` and `ling_mixed_gu_test` - ling's mv_heads and gu paths on hardware.
5. `ds4_gguf_test` - the ds4 engine's GGUF path (with `mm3_gguf_test`, the mm3 engine's).
6. hy4's perf deltas: the newer R-row mv/gu/dn bodies now serve hy4's experts; ds4's `PAIR` now applies to
   hy4's IQ2_XXS/IQ3_XXS experts; hy4's dropped non-wide NC 5/6/8 ladder leaves 5/6/7-row non-wide counts on
   the general path.
7. `libmaya_ds4_ernie_rx.so` on the AMD helper GPU (`tools/ds4/build_ernie_rx.sh`; its source is
   syntax-checked here, rc 0).
8. The full HIP sweep (668 files) - left to the manager by the prep; this branch covers its changed-file scope
   (89 compiles, all rc 0).
9. **Added by this review (F1)**: a ling same-type Q6_K/Q8_0 routed-expert check on hardware - the loader
   accepts the types (`src/ling/ling_model.cu:1750-1751`), the merged `SWITCH_EXP` sites now dispatch them, and
   no existing card-run item covers that combination; or the manager's confirmation that no Ling GGUF ships such
   experts, which makes the path unreachable and F1 report-only.

## Disclosures

- I wrote and committed `REVIEW-RESULT.md` only (named-path `-f` past the shared git-dir exclude, the standing
  pattern the prep's review followed and the manager's merge drops); no code, no test and no plan/report file
  was edited. `scratch/` holds every log and the two scripts I wrote (`scratch/hip_select_check.py` predates me
  - the coder's - and `scratch/rev-*` is all mine).
- One reviewer-side artefact outside the worktree, disclosed: an earlier verification command of mine redirected
  a base-file extraction to `/tmp/x` (`git show a13b49abf2:src/ds4/ds4_q6k_mmv.hpp > /tmp/x`). The file is the
  repo's own base content, no secret; I left it untouched because deleting it would be another out-of-worktree
  write. It is not part of the tree or the diff.
- Relative paths only throughout; the only absolute paths are the ones the brief names (the nvcc install, the
  ROCm and llama.cpp syntax toolchains, as the builds' own arguments). No `cd` out of the worktree, no
  `git stash`, no `pkill -f`/`pgrep -f`, no sub-agents, no questions asked. Test modules run one at a time.
- I touched the four merged TUs before the engine rebuild so the CUDA result is a fresh compile of the merge and
  not a relink of the coder's objects; the HIP run re-resolved the include graph over the configure's own
  database rather than reusing the coder's selection blindly (same 89 TUs, same rc 0).
- No GPU of any kind was used at any point: no GPU test binary executed, no engine started, no `nvidia-smi` or
  `rocm-smi` load.