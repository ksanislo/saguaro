MERGE-WITH-NITS

# REVIEW-RESULT-qfn-drafts-145 (re-review) - Qwen's drafters on the host's registry, one copied-text drafter for all families (S6)

Diff reviewed: `git diff 9181ed8b0929d426bf265ba1485735003385a35a..HEAD` (base = qfn-probes-145 re-review), against
`PLAN-qfn-drafts-145.md`, `REPORT-qfn-drafts-145.md`, the coder's `FIX-REPORT.md`, and the prior review's
`REVIEW-RESULT.md` (commit `eff5c06eb0`, FIX-FIRST). This is a **re-review**: the prior review's single FIX-FIRST
ground - **F1**, a verified build break - is fixed in `433a323afa` and re-verified here from a clean build; the
FIX-REPORT (`b3c4ad8bb8`) documents it. Every gate below was re-executed here CPU-only - **no GPU of any kind** (no
card test binary, no engine start, no nvidia-smi/rocm-smi); the card runs are listed as owed in the last section.

## Verdict

**MERGE-WITH-NITS.** The prior review's F1 (HIGH, the blocker) is **fixed and verified here**: the four targets that
read through `PleTable` link again (clean rebuild rc 0, `PleReader::open`/`PleTable::open` defined `T`, zero undefined
refs). No FIX-FIRST ground remains - every plan item is done on a commit, no test was flipped or weakened, the
feature-OFF path is byte-identical, D-069 is clean. The two non-blocking observations of the prior review (N1 the
DraftPolicy swap, N2 the per-seat index floor) stand unchanged; the coder correctly left both alone (they are manager
awareness items, not defects, and a change now would itself be an unmeasured behaviour change). The branch is
mergeable; the manager pushes and runs the owed card work.

## The prior review's F1 - fixed in `433a323afa`, verified here

F1 was: step 2 moved `engines/qfn/src/kernels/ngram.cpp` -> `models/qfn/qfn_ngram.cpp` and
`engines/qfn/src/ngram/ple_reader.cpp` -> `models/qfn/qfn_ple_reader.cpp` out of `strata_kernels`, taking `PleTable`
**and** `PleReader` out of the library that provided both; `PleTable`'s methods call into `PleReader`
(`models/qfn/qfn_ngram.cpp:359` `impl_->reader.open(...)`, plus issue/collect/is_open/close/cache_*/set_keepalive/
set_injected_delay_us/~PleReader), and `PleReader` is defined only in `models/qfn/qfn_ple_reader.cpp`. Four targets
that read through `PleTable` were left unlinkable. The fix (`engines/qfn/CMakeLists.txt`, the only file touched) is
exactly the prior review's verified direction - the `ple_reader_test` shape:

- `ple_parity` (`engines/qfn/CMakeLists.txt:2328`): `+ ../../models/qfn/qfn_ple_reader.cpp` next to the
  `qfn_ngram.cpp` it already compiled.
- `ple_q5_parity` (`:3925`): same addition.
- `ple_fp8_parity` (`:3932`): same addition.
- `native_expert_parity` (`:3848`): `+` **both** `../../models/qfn/qfn_ngram.cpp` and
  `../../models/qfn/qfn_ple_reader.cpp` (it was not re-pointed at all; `check_gguf_ple`/`check_load` reference
  `PleTable` unconditionally). This is the target the top-level build shadows with its own same-named target, so it
  is exercised by the standalone `engines/qfn` build (`tools/qfn/build_hip.sh`'s recipe, the `qfn-hip-compile` CI
  job).

**Verified here, independently (not the coder's logs):**

- **Top-level CUDA build** (`scratch/build-cuda`, nvcc 13.1, arch 75, `SAGUARO_QFN`/`SAGUARO_QFN_HOST` ON, `-j6`):
  the three targets' object dirs and binaries deleted first, then `ninja ple_parity ple_q5_parity ple_fp8_parity -j6`
  -> **rc 0**, each target's `qfn_ple_reader.cpp.o` + `qfn_ngram.cpp.o` recompiled fresh and linked
  (`scratch/rr/build-f1-ple-clean.log`). `nm -C` on each fresh binary: `strata::ngram::PleReader::open` defined `T`
  (1 each), **0** undefined `strata::ngram::PleReader` refs, `strata::kernels::PleTable::open` defined `T`. The only
  warning (`read_path` unused, `engines/qfn/src/kernels/ple_parity.cpp:118`) is **pre-existing** - that file is
  untouched by the branch (`git diff --name-only` confirms none of the four F1 sources are touched).
- **Standalone `engines/qfn` CUDA build** (`scratch/build-ep-cuda`, the only build that defines this
  `native_expert_parity`; nvcc 13.1, arch 75, `SAGUARO_ENABLE_CUDA`/`SAGUARO_BUILD_TESTS`/`SAGUARO_NATIVE_EXPERTS`
  ON, the pinned ggml): `CMakeFiles/native_expert_parity.dir` and the binary deleted, then
  `ninja native_expert_parity -j6` -> **rc 0**, all three TUs recompiled (`native_expert_parity.cpp` +
  `qfn_ngram.cpp` + `qfn_ple_reader.cpp`) and linked, **zero warnings in the target's three sources**
  (`scratch/rr/build-f1-native-expert.log`). `nm -C`: `PleReader::open` defined `T` (1), **0** undefined refs,
  `PleTable::open` defined `T` (2).

This closes both link failures the prior review reproduced and its symbol-analysis finding on `native_expert_parity`.
The fix adds no compiled code anywhere - it points four targets at TUs that already compile identically in
`ple_reader_test` / `SAGUARO_QFN_SRC_PROGRAM` - so it adds no behaviour and no card run of its own. REPORT section 8's
"ple_parity builds" claim was false when written; it is **true now** (the build is verified above); `ple_parity`'s
**run** is still owed (its fixtures `engines/qfn/bench/micro/ple_in.bin`/`ple_out.bin` are external artifacts absent
here), and its link precondition is now fixed.

## Findings

### F1 - FIXED (was HIGH, the blocker)

See the section above. The only FIX-FIRST ground of the prior review; it is coder-fixable, was fixed in `433a323afa`,
and is verified here by a clean rebuild of all four targets. No `BLOCKED.md` - nothing was blocked and nothing was
deferred.

### Observations (non-blocking, carried from the prior review - not new, not defects)

- **N1 - the DraftPolicy swap is not measured by the step-5 test.** `TextDrafts` now runs `maya::spec::DraftPolicy`
  instead of `strata::spec::DraftPolicy` (`models/qfn/qfn_lookup.hpp:14,97`; disclosed in REPORT "What changed"). The
  two differ beyond the drafter: the engine's carries `chain()`/`observe_chain()` and `kMaxT = kVerifyWideMaxT` (64),
  the shared one the cost-aware window (`trust()`/`observe_cost()`/`set_context()`) and `kMaxT = 16`
  (`engines/qfn/include/saguaro_qfn/spec/draft_policy.hpp:29` kMaxT = kVerifyWideMaxT = 64,
  `engines/qfn/include/saguaro_qfn/kernels/verify_kernels.hpp:29`, vs `include/saguaro/spec/draft_policy.hpp:38`
  kMaxT = 16).
  `qfn_draft_parity_test` compares the two `SuffixDrafter`s only, so the policy's window-selection change on the
  `--suffix-draft` path is unmeasured in the branch. Re-verified here: it is **speed-only** by the verify invariant
  (both headers: "It only chooses which drafts to verify: the output is unchanged"); the four signatures `TextDrafts`
  uses - ctor `DraftPolicy(int max_t, double)`, `choose(int,int,int)`, `lookup_rate(int)`,
  `observe(bool,int,int,int,double)` - are **identical** in both headers; `qfn_lookup_test` exercises `pick()` through
  the maya policy and passes. An awareness item the owed host G1 / acceptance / tok-s card runs will cover. The coder
  correctly did not change it (a change now would itself be an unmeasured behaviour change on the shared policy).
- **N2 - the per-seat copied-draft index now has a pre-allocated floor.** `models/qfn/qfn_draft.cpp:216` sizes each
  seat's index to the load's `max_context`; the shared `maya::spec::SuffixDrafter` pre-allocates its tables at
  construction (`start = min(cap_, 1<<16)` slots, **two** tables), so each seat's `SlotText` costs roughly 512 KB at
  the default 4K context and ~4 MB at >=32K, versus the engine `SlotText`'s single 1024-slot table (~32 KB) that grew
  on demand (`engines/qfn/include/saguaro_qfn/program/window_plan.hpp:114`). With `seats = state.seats()` that is
  `seats x` the floor of host RAM when `--suffix-draft` is on. It is the shared drafter's existing design (mm3/ds4/
  ik2/glm each pay it) and only on the `--suffix-draft`-ON path (OFF is unchanged), so not a defect - but the report
  quantifies neither the per-seat floor nor the two-tables-vs-one difference; worth a glance against the host's RAM
  budget at the owed card runs. The coder correctly did not change it.
- **(completeness note, not a defect) the FIX-REPORT's HIP re-verification used the prior review's pre-fix database.**
  `FIX-REPORT.md` re-ran the branch's changed-file entries on the review's once-configured 771-entry database
  (`scratch/rv/hip-cfg`), which predated the F1 fix, so it reported 16/16. This re-review reconfigured fresh
  (`scratch/rr/hip-cfg`, 772 entries) and got **17/17 clean** - the extra entry is the F1 fix's own footprint
  (`ple_parity` now compiling `qfn_ple_reader.cpp`). Both are clean; the additional entry is redundant coverage of the
  same already-verified TU. No action.

## What I verified clean (with file:line)

- **The port is faithful and OFF-invariant.** `maya::spec::SuffixDrafter::propose`
  (`src/spec/suffix_drafter.cpp:158-197`): with `burst_edit_` off (the default for every family - no shared-tree
  caller sets it; `TextDrafts` never does), `relock` (`:175`) is false, `score == len` and `best_score` tracks
  `best_len` from the same 0 init, so `score > best_score` is exactly the old `len > best_len` - byte-identical
  proposals; the `if (burst_edit_) cursor_ = ...` at `:191` is a no-op when off. `propose_after` (`:199-208`),
  `reserve` (`:111`), `history()`, the burst accessors are faithful ports of the engine's copy; `propose_after`'s
  slot positions are pre-insert indices (`p < n0`), so the `hist_.resize(n0)` cannot leave a stale `cursor_`. The new
  `SlotText` (`models/qfn/qfn_lookup.hpp:72-94`) is the engine's `window_plan::SlotText`
  (`window_plan.hpp:112-134`) - its `follow()` body (`qfn_lookup.hpp:78-88`) matches `window_plan.hpp:118-128` line
  for line; only the drafter type (`maya::spec` vs `strata::spec`) and the capacity argument differ. The shared
  drafter ctor `SuffixDrafter(min_match, max_match=32, capacity)` (`include/saguaro/spec/suffix_drafter.hpp:39`) takes
  the `drafter_(min_match, 64, capacity)` call correctly.
- **The moved TUs are comment-only moves.** `git diff -M` rename detection: `ngram.cpp` -> `qfn_ngram.cpp` and
  `ple_reader.cpp` -> `qfn_ple_reader.cpp`, both **similarity 98%**, the only hunks the leading header comment (path
  re-point + the +4-line move note). Zero non-comment changes. `df2_vram_note`'s body left
  `engines/qfn/src/spec/draft_glue.cpp` for `models/qfn/qfn_draft_glue.cpp` **verbatim** (identical text); its only
  callers (`generate.cpp`, `qfn_engine.cpp:4745`) compile the moved TU through `SAGUARO_QFN_SRC_PROGRAM`
  (`engines/qfn/cmake/qfn_host_sources.cmake:160-162`).
- **Feature-OFF path unchanged.** `TextDrafts` is constructed only when `o.suffix_draft > 0`
  (`models/qfn/qfn_draft.cpp:216`); the shared drafter's new methods are dormant for mm3/ds4/ik2/glm; `propose()` is
  byte-identical with the switch off (above). The `suffix_drafter_test` additions assert this directly (switch-off
  byte-identical to gate-down, and the randomized loop's gate-down == off).
- **`qfn_engine.cpp`'s five dropped includes are dead.** `models/qfn/qfn_engine.cpp:229-234` drops
  `draft_policy.hpp`/`draft_source.hpp`/`suffix_copy.hpp`/`suffix_drafter.hpp`/`spec_start.hpp`; the file still
  includes the two it uses (`draft_glue.hpp` for `df2_vram_note`, `window_plan.hpp` for the `Limits` POD); no uses of
  the dropped symbols remain (grepped), and both targets that compile it rebuilt rc 0 here.
- **`draft_glue.cpp`'s dropped `compiled_geo.hpp` include is safe.** The remaining code (`chain_tail`,
  `extra_sources_*`) does not reference `geo::kQwen4`/`compiled_geo` (grepped); only the moved `df2_vram_note` did.
- **The CMake link swap is correct.** `saguaro_qfn_host` drops `strata_spec` and gains `maya_spec`
  (`engines/qfn/CMakeLists.txt`, `list(REMOVE_ITEM _qfn_program_libs strata_spec)` + the link line); the Metal host
  block the same (`engines/qfn/cmake/backend_metal.cmake:271`, Mac CI referees - no Apple toolchain here). The test
  targets compile the moved/shared TUs directly: `draft_glue_test` `+ qfn_draft_glue.cpp`, `qfn_lookup_test` and
  `qfn_draft_parity_test` compile the shared `src/spec/suffix_drafter.cpp` (+ `draft_policy.cpp`) directly (the
  self-contained registry-test pattern, where the top project's `maya_spec` is not a target).
- **No lock/thread/stdout change; no generated file touched.** No new mutex/lock_guard/thread/atomic in any added
  production line (grepped); the drafter is single-threaded per seat. The only `printf`s added are the step-5 parity
  test's own output, which the plan mandates ("print both acceptance rates. State host-side time per step for both").
  `serve/qfn_engine.py` is **not in the diff** (untouched; it is edited directly since 12-05, not generated).
- **No paths outside the repo, no secrets, D-069 clean.** No absolute path, no `api_key`/`secret`/`password`/
  `PRIVATE KEY` in any added code line (grepped); no card product name (T4/T40/P40/RTX/9070/A100/H100/...) in any
  added code line - D-069 satisfied.
- **The test changes are sound.** `qfn_lookup_test.cpp`'s only change is the ctor adaptation
  (`TextDrafts t(2, 3, 5)` -> `(2, 3, 5, 1 << 12)`, the new capacity arg); every `check()` assertion is intact - no
  weakening. `suffix_drafter_test.cpp` adds substantive cases for the four ported pieces (propose_after, history/
  reserve, the burst re-lock with its byte-identical-off checks, a randomized soundness loop). `qfn_draft_parity_test`
  is new and additive (the step-5 deliverable); its only assertion - the shared drafter's acceptance is never below
  the engine's - holds. No test was changed from "answered" to "refused/fails".
- **The docs/env re-pointing is correct.** `gen_region_map.py:277` R04 -> `models/qfn/qfn_draft_glue.cpp`;
  `engram_check.py:10`, `window.cpp:853`, `stream.cpp:189` re-pointed to the moved paths (comment-only). `--check`
  rc 0 with R04 `df2_vram_note def@12 range 12-22 (moved: models/qfn/qfn_draft_glue.cpp)`.

## Gates I re-ran here (all CPU-only, no GPU of any kind)

- **CUDA build of the changed targets** (nvcc 13.1, arch 75, `-j6`): the four F1 targets clean-rebuilt **rc 0** (above,
  `scratch/rr/build-f1-ple-clean.log` + `build-f1-native-expert.log`); the primary changed targets `saguaro-model` +
  `saguaro-qfn`/`strata` relinked **rc 0** with **zero warnings in any branch-changed file** (the warnings in the log
  are pre-existing, in untouched `.cu` files - `moe_fused_iq.cu`, `mmq_nvfp4_w4a8.cu`;
  `scratch/rr/build-primary-targets.log`). The re-pointed test targets that should link - `ple_reader_test`,
  `ple_reader_stress_test`, `host_pressure_test`, `draft_glue_test`, `qfn_lookup_test`, `qfn_draft_parity_test`,
  `suffix_drafter_test` - all build rc 0 (current; `scratch/rr/build-test-targets.log`).
- **HIP syntax** (`tools/hip_syntax_check.py`, **reconfigured fresh** by me - `--rocm` rocm-7.1-syntax, `--ggml`
  llama.cpp-3cf03257, `--arch gfx1201`; 772-entry database at `scratch/rr/hip-cfg/configure/compile_commands.json`;
  its full 668-file sweep stopped at the database's writing, the integration runs it - the configure ran only
  `prepare` + `run_configure`, never the sweep): `-fsyntax-only` through the tool's own `entry_command` (reproduced by
  `scratch/rv/hip_check_changed.py`, verified line-for-line against `tools/hip_syntax_check.py:511-527`) on **only the
  changed files' entries - 17/17 clean, 0 failed** (`scratch/rr/hip-changed-fresh.log`): `draft_glue.cpp` (1),
  `qfn_draft.cpp` (1), `qfn_draft_glue.cpp` (2), `qfn_engine.cpp` (2), `qfn_ngram.cpp` (5), `qfn_ple_reader.cpp` (5),
  `src/spec/suffix_drafter.cpp` (1). The three changed headers are reached through those TUs' includes; the three test
  files have 0 database entries (`MAYA_BUILD_TESTS=OFF` in this configure, as disclosed); the two Metal sources
  (`window.cpp`, `stream.cpp`) have 0 HIP entries (Mac/Metal build) - **files with no HIP part need no HIP check, said
  here**; the three cmake + two python files are not C-family. The 668-file sweep is left to integration.
- **Test modules the plan names / that exercise the change, one at a time** (all CPU-only - `ldd` confirms none links
  a GPU runtime - all rc 0): `qfn_draft_parity_test` (the plan's step-5 deliverable) - **OK**, reproducing REPORT
  section 5's deterministic figures exactly (code 1578/1597 same, 0.5180->0.5180; prose 1590/1597, 0.5985->0.5985;
  repeated-2000-block 4800/5997, 0.5960->**0.7160**; two-chats 1575/1597, 0.5406->0.5422; overall 9543/10788 88.5%,
  0.5791->0.6523; the ~2x ns/step ratio holds, the absolute ns differing by machine); `suffix_drafter_test` - OK (the
  ported `propose_after`/`reserve`/`history`/burst cases + the randomized soundness loop); `qfn_lookup_test` - OK
  (`TextDrafts` over `maya::spec`); `draft_glue_test` - OK (`df2_vram_note`'s move); `ple_reader_test --selftest` -
  OK; `ple_reader_stress_test` - OK; `host_pressure_test` - **92 checks passed** (the report's figure). I did not
  re-run the full 290-test ctest: the report and the qfn-probes-145 re-review ran it, the changes are in the
  drafter/PLE layer these modules cover, and the F1 break was CUDA-only (not in the CPU ctest's target set).
- **`tools/check_env_ban.py`**: rc 1, **only the pre-existing base site** (`tools/gate/small_ram.py:677`,
  `SAGUARO_IK2_SLOT_DIR`; `small_ram.py` is untouched by the branch). The moved files read no env, so
  `env_reads_allow.txt` / `names.csv` need no re-pairing (REPORT section 6 accurate).
- **Docs regenerated**: `gen_settings_doc.py --check`, `gen_env_switch_table.py --check`, `gen_region_map.py --check`
  all **rc 0**; `tools.test_gen_region_map` 26/26 OK.

## Plan conformance

| PLAN item | Status |
|---|---|
| 1. List first, file:line, every drafter piece the host reaches, who else uses it, and the six engine-vs-shared differences | done - REPORT section 1 + `scratch/step1-inventory.md` (analysis, no commit, disclosed) |
| 2. The shared SuffixDrafter takes Qwen's seat; what it lacks goes into it once, off for the other families; `ngram.cpp` and `spec/*` leave `saguaro-model`'s inputs in the same commit | done (`2128f25bf8`) - the seat swap and the dormant port are correct; the move's consumer re-point, which the prior review found incomplete (F1), is completed by the fix (`433a323afa`), verified here |
| 3. The PLE reader gets a seat on the shared reader parts (M2); the MTP drafter stays for S8 | done (`39a3c9f34c`) - the reader seat is correct; the consumer re-point, the incomplete half of F1, is completed by the fix (`433a323afa`), verified here |
| 4. The strata program keeps what it needs in ITS sources only until S10; count moves honestly | done (`c8545c4a48`) - five dead includes out, three stale path refs re-pointed, the move counted honestly (REPORT section 7: 0 deleted, moved-still-compiled counted separately) |
| 5. Same drafts on recorded token streams: old and new offer the same tokens, both acceptance rates, host-side time per step | done (`7e75a9f1a5`) - `qfn_draft_parity_test`, figures reproduced here exactly |
| 6. CPU build + ctest, CUDA build of `saguaro-model` (QFN+QFN_HOST) and the old program (arch 75), HIP syntax of every changed file, `check_env_ban.py`, docs regenerated; no GPU | done (REPORT section 6) - every gate re-run here passes; the prior review's too-narrow CUDA target set is closed by the F1 fix's four targets, now verified building |

Nothing is missing or deferred by the coder; the prior review's only FIX-FIRST ground (F1) is fixed and verified, so
there is no FIX-FIRST ground now. No test was changed from "answered" to "refused/fails" and no assertion was weakened
(the parity test is new and additive; `qfn_lookup_test`'s ctor adaptation keeps every assertion). Push is the manager's
job; the branch's commits satisfy the plan's push step (nothing pushed here).

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified - no `plans/` dir); `ref/RULES.md`
(the env-read ban via `check_env_ban`, the move-not-removal counting), `ref/PORTS.md:5` (a move under a new name is
not a removal - REPORT section 7 counts it that way, honestly), and the brief's D-069 (no card product name in any
added code line) checked instead. `tools/review_lint.py` OK.

## Card runs owed (the manager's - none run here, no GPU of any kind)

Restating REPORT section 8 / FIX-REPORT, unchanged by this re-review (the F1 fix adds no behaviour, so it adds no
card run of its own): the host's **G1** (greedy text correctness) on the RULES targets; **acceptance rate and tok/s,
host (`saguaro-model`) against the old program (`saguaro-qfn`)** - the measured payoff of the shared drafter's
`LONG_ORDER` table and of the N1 policy swap; the old program's **G1 + the engine's parity gates**; the **668-file HIP
sweep** at integration (only the changed entries were run here); the **Mac build via Mac CI** (step 2's Metal host link
gained `maya_spec`, step 4's two Metal comments are comment-only); and `ple_parity`'s **run** - its fixtures
`engines/qfn/bench/micro/ple_in.bin`/`ple_out.bin` are external artifacts absent here, and its link precondition (F1)
is now fixed, so the run no longer presupposes a further build fix.

---
REVIEW-RESULT.md the only file written and committed (named-path `git add -f`, the standing pattern; the manager's
merge drops it); no code edited, nothing else committed; `scratch/rr/` for every log and the configure-only helper
(`hip_configure_only.py`); the prior review's HIP helper/database reused, not modified; relative paths only; no `cd`
out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the plan's test modules one at a time; no GPU test
binary, no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`;
nothing pushed (the manager's job).