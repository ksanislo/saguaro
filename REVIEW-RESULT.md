FIX-FIRST

# REVIEW-RESULT-qfn-drafts-145 - Qwen's drafters on the host's registry, one copied-text drafter for all families (S6)

Diff reviewed: `git diff 9181ed8b0929d426bf265ba1485735003385a35a..HEAD` (base = qfn-probes-145 re-review; the
five step commits `2128f25bf8` / `39a3c9f34c` / `c8545c4a48` / `7e75a9f1a5` / `6c5576f21c`), against
`PLAN-qfn-drafts-145.md` and `REPORT-qfn-drafts-145.md`. Every gate re-executed here CPU-only - **no GPU of any
kind** (no card test binary, no engine start, no nvidia-smi/rocm-smi); the card runs are listed as owed in the last
section. The drafter port itself is sound and honestly measured; the verdict turns on one verified build break the
step's own gates missed.

## Verdict

**FIX-FIRST.** F1 (HIGH, blocker, coder-fixable): the `ngram.cpp` / `ple_reader.cpp` move out of `strata_kernels`
left four targets that linked at the base unlinkable - `ple_parity`, `ple_q5_parity`, `ple_fp8_parity` (re-pointed
with `qfn_ngram.cpp` but **missing `qfn_ple_reader.cpp`**) and `native_expert_parity` (not re-pointed at all). Three
are link-failures I reproduced here (rc 1, undefined `strata::ngram::PleReader::*`); the fourth is the same class,
worse, verified by symbol analysis. The report's section 8 claim "ple_parity builds" is false. Everything else -
the shared-drafter port, the TextDrafts swap, the parity measurement, the moved TUs' byte-identity, the OFF-path
invariance, D-069, the docs/env gates - checks out and reproduces the report.

## Findings

### F1 - HIGH (blocker): the PLE move leaves four targets unlinkable; the report's "ple_parity builds" is false

The step moved `engines/qfn/src/kernels/ngram.cpp` -> `models/qfn/qfn_ngram.cpp` and
`engines/qfn/src/ngram/ple_reader.cpp` -> `models/qfn/qfn_ple_reader.cpp` out of `strata_kernels`
(`engines/qfn/cmake/qfn_host_sources.cmake:102` - `SAGUARO_QFN_SRC_NGRAM` is now just `direct_file.cpp`, and
`engines/qfn/CMakeLists.txt:1093` feeds that list to `strata_kernels`). At the base `strata_kernels` carried
**both** TUs, so it provided `PleTable` **and** `PleReader`; after the move it provides neither (verified:
`nm -C libstrata_kernels.a` -> 0 `PleTable`/`PleReader` symbols, 2437 other defined symbols; `libstrata_engine.a`
carries `PleTable` only as **undefined** `U` references). `PleTable`'s methods call into `PleReader`
(`models/qfn/qfn_ngram.cpp:359` `impl_->reader.open(...)`, also `issue`/`collect`/`is_open`/`close`/`cache_*`/
`set_keepalive`/`set_injected_delay_us`/`~PleReader`), and `PleReader` is defined **only** in
`models/qfn/qfn_ple_reader.cpp:385` (`PleReader::open`) - no library provides it. Four targets that read through
`PleTable` were not re-pointed completely:

- `ple_parity` - `engines/qfn/CMakeLists.txt:2326`: `add_executable(ple_parity src/kernels/ple_parity.cpp
  ../../models/qfn/qfn_ngram.cpp)`. It calls `table.open(...)` (`engines/qfn/src/kernels/ple_parity.cpp:283`,
  `:457`), `table.read_row` (`:486`), `table.gather` (`:555`) - all of which need `PleReader`. **Reproduced link
  failure here** (`scratch/build-cuda`, nvcc 13.1 arch 75): `ninja ple_parity` -> rc 1, dozens of `undefined
  reference to strata::ngram::PleReader::*` and `strata::ngram::ReaderStats::percentile` (`scratch/rv/build-ple-targets.log`).
- `ple_q5_parity` - `engines/qfn/CMakeLists.txt:3918`: same shape (`+ ../../models/qfn/qfn_ngram.cpp`, no
  `qfn_ple_reader.cpp`); calls `table.open` (`engines/qfn/src/kernels/ple_q5_parity.cpp:26`), `table.read_row`
  (`:36`). **Reproduced**: rc 1 (`scratch/rv/build-ple-q5-fp8.log`).
- `ple_fp8_parity` - `engines/qfn/CMakeLists.txt:3924`: same shape; calls `t.open`
  (`engines/qfn/src/kernels/ple_fp8_parity.cpp:42`), `t.read_row` (`:44`), `t.gather_batch` (`:48`). **Reproduced**:
  rc 1 (56 undefined `PleReader`/`ReaderStats` refs across the two, same log).
- `native_expert_parity` - `engines/qfn/CMakeLists.txt:3843`: `add_executable(native_expert_parity
  src/kernels/native_expert_parity.cpp)` - **not re-pointed at all**; it links `strata_engine strata_kernels
  strata_kernels_cpu strata_artifact` (`:3846`), none of which defines `PleTable`/`PleReader` now, and it references
  `PleTable` unconditionally - `check_gguf_ple` (`engines/qfn/src/kernels/native_expert_parity.cpp:799`,
  `ple.open` at `:820`) and `check_load` (`:840`, `ple.open` at `:889`), both called from `main` (`:925`, `:929`),
  no `#ifdef` around them. Verified by symbol analysis (the `nm` above) rather than a fresh link: the top-level
  project defines a **different** `native_expert_parity` (no `PleTable`, links `maya_kernels`,
  `CMakeLists.txt:3709-3712`) that shadows this one in the top build, so it is not a target in `scratch/build-cuda`;
  but a **standalone** `engines/qfn` build defines it (`if(NOT TARGET native_expert_parity)` at `:3842` is true
  there) and `tools/qfn/build_hip.sh:15-20` does exactly that (`cmake -S engines/qfn ... -DSAGUARO_ENABLE_HIP=ON
  -DSAGUARO_BUILD_TESTS=ON`, then `ninja all`) - the documented HIP-engine build and the manual `qfn-hip-compile`
  CI job (`.github/workflows/tests.yml:181-197`). That build would fail to link `native_expert_parity` (undefined
  `PleTable` **and** `PleReader`) and `ple_parity` (undefined `PleReader`).

These are regressions the branch introduced: all four linked at the base (where `strata_kernels` carried both TUs),
and `native_expert_parity.cpp` / `ple_parity.cpp` / `ple_q5_parity.cpp` / `ple_fp8_parity.cpp` are untouched by the
branch (`git diff --name-only` confirms). The coder's own step-3 obligation - "the tests that read through it compile
the moved TU directly" (REPORT section 3) - was carried out correctly for `ple_reader_test`
(`engines/qfn/CMakeLists.txt:2453-2454`) and `ple_reader_stress_test` (`:2461-2462`), which compile **both** moved
TUs and link and run clean here, and for `host_pressure_test` (`:377`, which needs only the reader - it references
no `PleTable`), but incompletely for the three parity targets and not at all for `native_expert_parity`. The step-6
CUDA build only built `saguaro-model` + `saguaro-qfn` (REPORT section 6), a target set that does not include any of
the four, so no gate caught it; and REPORT section 8's "ple_parity builds but its fixtures ... are external artifacts
absent here" is contradicted by the reproduced link failure.

**Fix direction (verified against the working precedent):** add `../../models/qfn/qfn_ple_reader.cpp` to
`ple_parity` (`:2326`), `ple_q5_parity` (`:3918`) and `ple_fp8_parity` (`:3924`) - each already compiles
`qfn_ngram.cpp` and links `strata_kernels` (which still carries `direct_file.cpp`'s `DirectFile`, the reader's other
dependency); add **both** `../../models/qfn/qfn_ngram.cpp` and `../../models/qfn/qfn_ple_reader.cpp` to
`native_expert_parity` (`:3843`). This is exactly the `ple_reader_test` / `ple_reader_stress_test` shape, which I
built and ran here (rc 0). Coder-fixable, so no `BLOCKED.md`.

### Observations (non-blocking)

- **N1 - the DraftPolicy swap is not measured by the step-5 test.** `TextDrafts` now runs `maya::spec::DraftPolicy`
  instead of `strata::spec::DraftPolicy` (`models/qfn/qfn_lookup.hpp:14,97`; disclosed in REPORT "What changed").
  The two differ beyond the drafter: the engine's carries `chain()`/`observe_chain()` and `kMaxT =
  kVerifyWideMaxT` (64), the shared one carries the cost-aware window (`trust()`/`observe_cost()`/`set_context()`)
  and `kMaxT = 16` (`engines/qfn/include/saguaro_qfn/spec/draft_policy.hpp:38` vs
  `include/saguaro/spec/draft_policy.hpp:38`). `qfn_draft_parity_test` compares the two `SuffixDrafter`s only, so the
  policy's window-selection change on the `--suffix-draft` path is unmeasured in the branch. It is speed-only by the
  verify invariant (both headers: "It only chooses which drafts to verify: the output is unchanged"), the signatures
  `TextDrafts` uses (`choose`/`observe`/`lookup_rate`/ctor) are identical in both, and `qfn_lookup_test` exercises
  `pick()` through the maya policy and passes - so this is an awareness item for the manager, not a defect. The owed
  host G1 / acceptance / tok-s card runs will cover it.
- **N2 - the per-seat copied-draft index now has a pre-allocated floor.** `qfn_draft.cpp:216` sizes each seat's index
  to the load's `max_context` (disclosed: "the index sized to the load's max_context"). The shared
  `maya::spec::SuffixDrafter` pre-allocates its tables at construction (`include/saguaro/spec/suffix_drafter.hpp`
  ctor: `start = min(cap_, 1<<16)` slots, **two** tables), so each seat's `SlotText` costs roughly 512 KB at the
  default 4K context and ~4 MB at >=32K, versus the engine `SlotText`'s single 1024-slot table (~32 KB) that grew on
  demand (`engines/qfn/include/saguaro_qfn/program/window_plan.hpp:114`). With `seats = state.seats()`
  (`qfn_draft.cpp:195`) that is `seats x` the floor of host RAM when `--suffix-draft` is on. It is the shared
  drafter's existing design (mm3/ds4/ik2/glm each pay it) and only on the `--suffix-draft`-ON path (OFF is
  unchanged), so not a defect - but the report quantifies neither the per-seat floor nor the two-tables-vs-one
  difference; worth a glance against the host's RAM budget at the owed card runs.

## What I verified clean (with file:line)

- **The port is faithful and OFF-invariant.** `maya::spec::SuffixDrafter::propose`
  (`src/spec/suffix_drafter.cpp:158-197`): with `burst_edit_` off (the default for every family - no shared-tree
  caller sets it; `TextDrafts` never does), `relock` is false, `score == len` and `best_score` tracks `best_len`
  from the same 0 init, so `score > best_score` is exactly the old `len > best_len` - byte-identical proposals; the
  `if (burst_edit_) cursor_ = ...` at `:191` is a no-op when off. `propose_after` (`:199-208`), `reserve` (`:111`),
  `history()`, the burst accessors are faithful ports of the engine's (`engines/qfn/src/spec/suffix_drafter.cpp`,
  `engines/qfn/include/saguaro_qfn/spec/suffix_drafter.hpp`); `propose_after`'s cursor stays `< n0` (slot positions
  are pre-insert indices) so the `hist_.resize(n0)` cannot leave a stale cursor. The new `SlotText`
  (`models/qfn/qfn_lookup.hpp:72-94`) is the engine's `window_plan::SlotText` (`window_plan.hpp:112-134`) verbatim
  (the `follow()` body matches line for line); only the drafter type and the capacity argument differ.
- **The moved TUs are comment-only moves.** Comment-stripped `diff` of `engines/qfn/src/kernels/ngram.cpp` (base) vs
  `models/qfn/qfn_ngram.cpp` and of `ple_reader.cpp` (base) vs `models/qfn/qfn_ple_reader.cpp`: zero non-comment
  changes (only the +4-line header comments). `df2_vram_note`'s body left `draft_glue.cpp` for
  `models/qfn/qfn_draft_glue.cpp` verbatim; its only callers are `generate.cpp:19546/19550` and `qfn_engine.cpp:4745`,
  all of which compile the moved TU through `SAGUARO_QFN_SRC_PROGRAM`.
- **Feature-OFF path unchanged.** `TextDrafts` is constructed only when `o.suffix_draft > 0`
  (`models/qfn/qfn_draft.cpp:216`); the shared drafter's new methods are dormant for mm3/ds4/ik2/glm (they use the
  default ctor and never call `reserve`/`set_burst_*` - grepped); `propose()` is byte-identical with the switch off.
- **No lock/thread/stdout change; no generated file touched.** No new mutex/lock_guard/thread/atomic in any added
  line (grepped); the drafter is single-threaded. `serve/qfn_engine.py` is absent from the diff (it is edited
  directly since 12-05, not generated).
- **No paths outside the repo, no secrets, D-069 clean.** No absolute path, no `api_key`/`secret`/`password`/
  `PRIVATE KEY` in any added line (grepped); no card product name (T4/T40/P40/RTX/9070/A100/H100/...) in any added
  code line - D-069 satisfied.
- **`qfn_engine.cpp`'s five dropped includes are dead.** `models/qfn/qfn_engine.cpp:229-234` drops
  `draft_policy.hpp`/`draft_source.hpp`/`suffix_copy.hpp`/`suffix_drafter.hpp`/`spec_start.hpp`; the file still
  includes the two it uses (`draft_glue.hpp` for `df2_vram_note` at `:4745`, `window_plan.hpp` for the `Limits` POD)
  and both targets that compile it rebuilt rc 0 here.
- **`gen_region_map`'s R04 re-point resolves.** `tools/gen_region_map.py:277` -> `models/qfn/qfn_draft_glue.cpp`;
  `--check` rc 0 with `R04 df2_vram_note def@12 range 12-22 (moved: models/qfn/qfn_draft_glue.cpp)`;
  `tools.test_gen_region_map` 26/26 OK.

## Gates I re-ran here (all CPU-only, no GPU of any kind)

- **CUDA build of the changed targets** (`scratch/build-cuda`, top-level, `MAYA_ENABLE_CUDA=ON`,
  `SAGUARO_QFN=ON`, `SAGUARO_QFN_HOST=ON`, arch 75, nvcc 13.1, `-j6`): with the eleven changed-TU objects deleted
  first (maya `suffix_drafter.cpp`; `strata_spec/draft_glue.cpp`; `saguaro_qfn_host` + `strata` copies of
  `qfn_draft.cpp`/`qfn_draft_glue.cpp`/`qfn_engine.cpp`/`qfn_ngram.cpp`/`qfn_ple_reader.cpp`), all recompiled fresh
  and `saguaro-model` + `saguaro-qfn` relinked, **rc 0, zero warnings in any changed file**
  (`scratch/rv/build-changed-fresh.log`). The re-pointed test targets that should link - `ple_reader_test`,
  `ple_reader_stress_test`, `host_pressure_test`, `draft_glue_test`, `qfn_lookup_test`, `qfn_draft_parity_test`,
  `suffix_drafter_test` - all build rc 0. The four F1 targets fail (F1 above).
- **HIP syntax** (`tools/hip_syntax_check.py` configured once - `--rocm` rocm-7.1-syntax, `--ggml`
  llama.cpp-3cf03257, `--arch gfx1201`; 771-entry database at `scratch/rv/hip-cfg/configure/compile_commands.json`;
  its full sweep stopped at the database's writing, the integration runs it): `-fsyntax-only` through the tool's own
  `entry_command` on **only the changed files' entries - 16/16 clean, 0 failed** (`scratch/rv/hip-changed-result.log`):
  `draft_glue.cpp` (1), `qfn_draft.cpp` (1), `qfn_draft_glue.cpp` (2), `qfn_engine.cpp` (2), `qfn_ngram.cpp` (5),
  `qfn_ple_reader.cpp` (4), `src/spec/suffix_drafter.cpp` (1) - matching REPORT section 6 exactly. The three changed
  headers are reached through those TUs' includes (`suffix_drafter.hpp`<-`suffix_drafter.cpp`,
  `qfn_lookup.hpp`<-`qfn_draft.cpp`, `draft_glue.hpp`<-`draft_glue.cpp`/`qfn_draft_glue.cpp`); the three test files
  have 0 database entries (tests off in this configure, as the report disclosed); the two Metal sources
  (`window.cpp`, `stream.cpp`) have 0 HIP entries (Mac/Metal build); the three cmake + two python files are not
  C-family. The 668-file sweep is left to integration.
- **Test modules the plan names / that exercise the change, one at a time** (all CPU-only, all rc 0):
  `qfn_draft_parity_test` (the plan's step-5 deliverable) - **OK**, reproducing REPORT section 5's deterministic
  figures exactly (code 1578/1597 same, 0.5180->0.5180; prose 1590/1597, 0.5985->0.5985; repeated-2000-block
  4800/5997, 0.5960->**0.7160**; two-chats 1575/1597, 0.5406->0.5422; overall 9543/10788 88.5%, 0.5791->0.6523; the
  ns/step ratio ~2x holds, the absolute ns differing by machine); `suffix_drafter_test` - OK (the ported
  `propose_after`/`reserve`/`history`/burst cases + the randomized soundness loop); `qfn_lookup_test` - OK
  (`TextDrafts` over `maya::spec`); `draft_glue_test` - OK (`df2_vram_note`'s move); `ple_reader_test --selftest` -
  OK; `ple_reader_stress_test` - OK; `host_pressure_test` - **92 checks passed** (the report's figure). I did not
  re-run the full 290-test ctest: the report and the qfn-probes-145 re-review ran it, the changes are in the
  drafter/PLE layer these modules cover, and the F1 break is CUDA-only (not in the CPU ctest's target set).
- **`tools/check_env_ban.py`**: rc 1, **only the pre-existing base site** (`tools/gate/small_ram.py:677`,
  `SAGUARO_IK2_SLOT_DIR`; `small_ram.py` is untouched by the branch - `git diff --name-only` confirms). The moved
  files read no env, so `env_reads_allow.txt` / `names.csv` need no re-pairing (REPORT section 6 accurate).
- **Docs regenerated**: `gen_settings_doc.py --check`, `gen_env_switch_table.py --check`, `gen_region_map.py --check`
  all **rc 0**; `tools.test_gen_region_map` 26/26 OK.

## Plan conformance

| PLAN item | Status |
|---|---|
| 1. List first, file:line, every drafter piece the host reaches, who else uses it, and the six engine-vs-shared differences | done - REPORT section 1 + `scratch/step1-inventory.md` (analysis, no commit, disclosed) |
| 2. The shared SuffixDrafter takes Qwen's seat; what it lacks goes into it once, off for the other families; `ngram.cpp` and `spec/*` leave `saguaro-model`'s inputs in the same commit | done (`2128f25bf8`) - the seat swap and the dormant port are correct; the "leave the inputs" move is **incomplete**: it left F1's four targets unlinkable |
| 3. The PLE reader gets a seat on the shared reader parts (M2); the MTP drafter stays for S8 | done (`39a3c9f34c`) - the reader seat is correct; the consumer re-point is the incomplete half of F1 |
| 4. The strata program keeps what it needs in ITS sources only until S10; count moves honestly | done (`c8545c4a48`) - five dead includes out, three stale path refs re-pointed, the move counted honestly (REPORT section 7) |
| 5. Same drafts on recorded token streams: old and new offer the same tokens, both acceptance rates, host-side time per step | done (`7e75a9f1a5`) - `qfn_draft_parity_test`, numbers reproduced here |
| 6. CPU build + ctest, CUDA build of `saguaro-model` (QFN+QFN_HOST) and the old program (arch 75), HIP syntax of every changed file, `check_env_ban.py`, docs regenerated; no GPU | done (REPORT section 6) - every gate re-run here passes; but the CUDA build's target set was too narrow to catch F1, and the "ple_parity builds" claim is false |

Nothing is missing or deferred by the coder; the FIX-FIRST ground is F1, a correctness bug (a build break) in
committed items 2/3, coder-fixable here - so no `BLOCKED.md`. No test was changed from "answered" to
"refused/fails" and no assertion was weakened (the parity test is new and additive; its only assertion - the shared
drafter's acceptance is never below the engine's - holds). Push is the manager's job; the branch's commits satisfy
the plan's push step (nothing pushed here).

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified - no `plans/` dir); `ref/RULES.md`
(the env-read ban via `check_env_ban`, the move-not-removal counting via PORTS.md:5), `ref/PORTS.md:5` (a move under
a new name is not a removal - REPORT section 7 counts it that way, honestly), and the brief's D-069 (no card product
name in any added code line) checked instead. `tools/review_lint.py` OK.

## Card runs owed (the manager's - none run here, no GPU of any kind)

Restating REPORT section 8, unchanged by this review, plus the F1 build fix needs no card run of its own (it adds no
behaviour): the host's **G1** (greedy text correctness) on the RULES targets; **acceptance rate and tok/s, host
(`saguaro-model`) against the old program (`saguaro-qfn`)** - the measured payoff of the shared drafter's
`LONG_ORDER` table (and the N1 policy swap); the old program's **G1 + the engine's parity gates**; the **668-file HIP
sweep** at integration (only the changed entries were run here); the **Mac build via Mac CI** (step 2's Metal host
link gained `maya_spec`, step 4's two Metal comments are comment-only); and `ple_parity`'s **run** (its fixtures
`engines/qfn/bench/micro/ple_in.bin`/`ple_out.bin` are external artifacts absent here) - which now also presupposes
F1's link fix, since `ple_parity` does not currently build.

---
REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared git-dir exclude, the
standing pattern; the manager's merge drops it); no code edited, nothing else committed; `scratch/rv/` for every log
and the HIP helper (`hip_check_changed.py`); relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep
-f`; no sub-agents; the plan's test modules one at a time; no GPU test binary, no engine, no nvidia-smi/rocm-smi
load; no Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed (the manager's job).