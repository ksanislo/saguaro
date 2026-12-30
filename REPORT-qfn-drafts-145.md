# REPORT-qfn-drafts-145 - Qwen's drafters on the host's registry: one copied-text drafter for all families

Base: `9181ed8b09` (qfn-probes-145 re-review). Branch `saguaro/q1-qfn-drafts-145`. Plan `./PLAN-qfn-drafts-145.md`
(MAP-qfn.md section 3 step S6, with D6 and M2). Every gate here ran CPU-only - **no GPU of any kind was touched**
(no card test binary, no engine start, no nvidia-smi/rocm-smi); the card runs are listed as owed in section 7.

Commits, one per step: step 1 is analysis (no commit - its listing is section 1 and `scratch/step1-inventory.md`);
step 2 `2128f25bf8`; step 3 `39a3c9f34c`; step 4 `c8545c4a48`; step 5 `7e75a9f1a5`; step 6 is the gates below,
documented here (it changes no file - the generated docs are already current). Nothing is pushed (the manager's job).

## What changed

The host's copied-text drafter (`--suffix-draft`, `models/qfn/qfn_lookup.hpp`'s `TextDrafts`) ran the engine's
copies - `strata::spec::SuffixDrafter` through `window_plan::SlotText`, plus `strata::spec::DraftPolicy` - so the
engine's `spec/*` and `ngram.cpp` stayed in `saguaro-model`'s inputs through `strata_spec`/`strata_kernels`. This
job puts the runtime's **shared** drafter in that seat for all families, gives the PLE reader a seat, and moves the
family-only pieces out of the shared engine's libraries:

- the shared `maya::spec::SuffixDrafter` (`src/spec/suffix_drafter.cpp`) took the pieces Qwen's copy had and it
  did not - `propose_after`, the burst-edit re-lock (default off), `history()`, `reserve()` - ported in once and
  dormant for every family until measured;
- `TextDrafts` now runs `maya::spec::{SuffixDrafter, DraftPolicy}` (the `ik2_lookup.hpp` shape), the index sized
  to the load's `max_context`;
- `ngram.cpp` -> `models/qfn/qfn_ngram.cpp`, `ple_reader.cpp` -> `models/qfn/qfn_ple_reader.cpp`, and
  `df2_vram_note`'s body -> `models/qfn/qfn_draft_glue.cpp`, all riding `SAGUARO_QFN_SRC_PROGRAM` (one copy for
  the `strata` target and the model host, both backends);
- `saguaro-model`'s link dropped `strata_spec` and gained `maya_spec`; the engine's `strata::spec` stays compiled
  for `saguaro-qfn` (the old program) until S10.

The one behavioural difference left between the engine's trigram-only drafter and the shared one's (trigram +
`LONG_ORDER=8` table) is measured in section 5: the move never loses acceptance and gains on repeated content.

## 1. The drafter inventory (plan step 1 - analysis, `scratch/step1-inventory.md`)

Every piece the host reached, file:line, who else uses it, and the six differences between the engine's
`strata::spec::SuffixDrafter` and the shared `maya::spec::SuffixDrafter`:

1. `propose_after(extra, n_extra, max_k, out)` - `--lookup-chain`; the shared one lacked it. **Ported.**
2. burst-edit re-lock (`SAGUARO_BURST_EDIT`, default off): `set_burst_edit`/`set_burst_active`/`cursor()`,
   `kRelockWindow=512`, `kRelockBonus=16`. **Ported, default off** (byte-identical proposals with the switch off).
3. `history()` - the follower's prefix check reads it. **Ported.**
4. `reserve(tokens)` - the caller-sized seat. **Ported.**
5. `replaces_launch(...)`'s fifth `grammar` argument - **NOT ported**: the shared header dropped it on purpose
   ("this tree has no grammar-carrying requests") and no family's host seat calls it. Disclosed, not a gap.
6. the shared one's **second `LONG_ORDER=8` table** (an older source of a quoted stretch survives when a common
   trigram's `WAYS` slots fill with recent repeats); the engine's copy is trigram-only. This is the one behavioural
   difference - step 5 measures it (section 5).

Also inventoried: `ngram.cpp` (716) and `ple_reader.cpp` (630) were in `strata_kernels` for the host's PLE layer;
`df2_vram_note`'s body in `draft_glue.cpp` was the host's only `strata::spec` call (`qfn_engine.cpp:4750`); and the
two `DirectFile` twins differ only in namespace, the worker pinning (`aux_cpus::pin_current_thread`) and the macOS
`F_NOCACHE` branch (`arch14-platform-dup.md:60`).

## 2. The shared drafter takes Qwen's seat (step 2, `2128f25bf8`)

`models/qfn/qfn_lookup.hpp`'s `TextDrafts` switched from `strata::spec` to `maya::spec`; `qfn_draft.cpp` passes the
load's `max_context` as the index capacity (the engine's `SlotText` ran capacity 0 + unbounded reserve; the shared
index grows to the ceiling - PLAN-ds4-elastic's shape). The four ported pieces are default-off/dormant: with
burst-edit off, `propose()`'s score comparison is exactly the `len` comparison it was, so every other family's
behaviour is unchanged by construction. `suffix_drafter_test` gained the engine's cases for the four (propose_after,
the burst gate / window-edge / outranks / reset, a randomized soundness loop) - all pass. `ngram.cpp` and
`df2_vram_note`'s body moved to the family seat; `saguaro-model`'s link dropped `strata_spec`, gained `maya_spec`
(and `backend_metal.cmake`'s host block the same - Mac CI referees, no Apple toolchain here). `gen_region_map`'s
MOVED table re-pointed R04 to `models/qfn/qfn_draft_glue.cpp`.

## 3. The PLE reader's seat (step 3, `39a3c9f34c`)

`ple_reader.cpp` (630 - the SSD row reads behind every `PleTable` gather) moved to `models/qfn/qfn_ple_reader.cpp`,
the family seat beside `qfn_ngram.cpp` (S5's pattern; the header stays `engines/qfn`'s until S10). `SAGUARO_QFN_SRC_NGRAM`
is now just `direct_file.cpp`. **Disclosed interpretation:** "a seat on the shared reader parts (M2)" is taken as the
compiled seat shared across both host targets via `SAGUARO_QFN_SRC_PROGRAM`, **not** a switch to the top tree's
`maya::platform::DirectFile` - the two DirectFiles differ in the worker pinning and the engine's macOS `F_NOCACHE`
branch, and dropping either for the host's SSD reads is an unmeasured behaviour change RULES.md:7 reserves for
measurement; that is the platform-dup pass, not this reader seat. The reader keeps `strata::platform::DirectFile`.

This step also closed a **latent break step 2 left**: `ple_reader_test` and `ple_reader_stress_test` read
`PleTable`/`ngram_rows`, which step 2 moved out of `strata_kernels` without re-pointing them - step 2 built a
narrower target set and the break (`undefined reference to strata::kernels::PleTable::open` and five others) only
surfaced when this step built them. Both now compile `qfn_ngram.cpp` directly too.

## 4. The strata program keeps what it needs (step 4, `c8545c4a48`)

`qfn_engine.cpp` (in `SAGUARO_QFN_SRC_PROGRAM`, compiled into both `saguaro-qfn` and the host) carried six
`engines/qfn` spec includes; five are dead there now - `draft_policy.hpp`, `draft_source.hpp`, `suffix_copy.hpp`,
`suffix_drafter.hpp`, `spec_start.hpp`. Every symbol they declare has zero uses in the file (the `SuffixDrafter`
mention is a comment at :4590; the rest are `generate.cpp`'s and the spec tests'). The two that stay are the ones
used: `draft_glue.hpp` (`df2_vram_note` at :4750) and `window_plan.hpp` (the `Limits` POD). Verified by rebuilding
both targets that compile it - rc 0. The three stale path references to files this job moved are re-pointed
(`window.cpp:853`, `stream.cpp:189` -> `qfn_ple_reader.cpp`; `engram_check.py:10` -> `qfn_ngram.cpp:262`); comment
/docstring only.

## 5. Same drafts (step 5, `7e75a9f1a5` - `models/qfn/tests/qfn_draft_parity_test.cpp`)

The engine's drafter (trigram-only) against the shared one (trigram + `LONG_ORDER=8`) on the plan's four
recorded-stream stand-ins - code, prose, a repeated 2,000-token block, two chats - synthesised from recurring
phrases (deterministic, fixed seed; no recordings ship with the tree). Acceptance is the proposal's longest common
prefix with the stream's real continuation; time is each drafter's host-side append+propose per step. This run:

| stream | same tokens | acceptance old -> new | host ns/step old -> new |
|---|---|---|---|
| code | 1578/1597 (98.8%) | 0.5180 -> 0.5180 | 119.5 -> 247.3 |
| prose | 1590/1597 (99.6%) | 0.5985 -> 0.5985 | 142.5 -> 286.4 |
| repeated-2000-block | 4800/5997 (80.0%) | 0.5960 -> **0.7160** | 185.8 -> 393.0 |
| two-chats | 1575/1597 (98.6%) | 0.5406 -> 0.5422 | 172.3 -> 344.3 |
| **overall** | 9543/10788 (88.5%) | **0.5791 -> 0.6523** | - |

The two differ exactly where the `LONG_ORDER` table does - the repeated block - and there the shared drafter finds
the older source of the repeated stretch the trigram table's slots had filled with recent repeats, so it proposes
the better continuation (0.596 -> 0.716). The move never loses a draft (overall 0.579 -> 0.652; the test asserts the
shared one's acceptance is never below the engine's). The one cost is the second table: about 2x the engine's host-side
index time per step, negligible against a decode step. On the ordinary streams (code, prose, two chats) the two
propose the same tokens ~99% of the time with identical acceptance.

## 6. Tests run and their results (step 6 - no GPU)

- **CPU build** (`scratch/build-cpu`, `MAYA_BUILD_TESTS=ON`, Release, CUDA/HIP/QFN OFF - the base tree): 100%,
  0 errors, 248 test binaries. (A background build is incremental; gmake resumed after a process-group SIGTERM.)
- **ctest** (290 tests): **278 passed, 0 logic failures, 12 "Not Run".** The 12 are `add_executable(...
  EXCLUDE_FROM_ALL ...)` in the **top-level** `CMakeLists.txt` (:1173-1269 - a file this job never touched):
  `ds4_engram_reader/multi_attn_plan/prompt_mem/cpu_prepare_rows/cpu_prepare_stub`, `hipblaslt_table_list`,
  `env_report`, `env_switch`, `idle_gate`, `glm_live_pf`, `granule_arena`, `granule_arena_lock`. `EXCLUDE_FROM_ALL`
  keeps them out of the default `all` target, so `ctest` registers them but their binaries were never built ->
  "Not Run 0.00 sec". Several need conditions this CPU-only, no-GPU environment does not have (hipBLASLt/AMD,
  GPU-live). This is pre-existing repo config, unrelated to the drafter/PLE/QFN changes. **Every test covering this
  job passed**: `suffix_drafter_test` (0.33s), `controller_test`, `draft_policy_test` - plus, from the CUDA build,
  `qfn_lookup_test`, `draft_glue_test`, `qfn_draft_parity_test`, `ple_reader_test --selftest`,
  `ple_reader_stress_test`, `host_pressure_test` (92 checks), `spec_start_test`, `suffix_copy_test`,
  `window_plan_test`, `qfn_faults_test`. (The prior review's "291/291" ran with those `EXCLUDE_FROM_ALL` targets
  built; a default CPU build does not build them.)
- **CUDA build** of `saguaro-model` (QFN + QFN_HOST ON) and the old program `saguaro-qfn`/`strata`, arch 75,
  nvcc 13.1: **rc 0, 0 errors** (relinked both; the binaries are current - step 5 changed no input to them).
- **HIP syntax** (`-fsyntax-only`, gfx1201, ROCm 7.1, the build's own HIP line with SAGUARO_QFN/HIP_HOST ON):
  **16/16 database entries across all 7 changed C-family files, ALL CLEAN** - `draft_glue.cpp`, `qfn_draft.cpp`,
  `qfn_draft_glue.cpp` (x2), `qfn_engine.cpp` (x2), `qfn_ngram.cpp` (x5), `qfn_ple_reader.cpp` (x4),
  `src/spec/suffix_drafter.cpp`. No-HIP-part files named: the two Metal sources (Mac/Metal build), the three test
  files (`MAYA_BUILD_TESTS=OFF`), the three headers (covered by the TUs that include them), the three cmake and
  two python files (not C-family). The 668-file sweep is left to integration; only the changed entries were run.
- **`tools/check_env_ban.py`**: rc 1, **only the pre-existing base site** (`tools/gate/small_ram.py:677`,
  `SAGUARO_IK2_SLOT_DIR`, untouched). No new env read - the moved files read none, so `env_reads_allow.txt` /
  `names.csv` need no re-pairing.
- **docs regenerated**: `gen_settings_doc.py --check`, `gen_env_switch_table.py --check`, `gen_region_map.py
  --check` all **rc 0** (current; this job changes no setting, env switch or region anchor beyond R04, already
  re-pointed in step 2). `tools.test_gen_region_map` 26/26.

## 7. Old lines before/after (the report's metric - PORTS.md:5, counted honestly)

**Deleted: 0 lines.** Nothing is removed from the build by this job - every line still compiles somewhere. The
S6 "-2,071" (spec 725 + ngram 716 + ple_reader 630) is the *host's* view (those engine sources left
`saguaro-model`'s inputs); per PORTS.md:5 a move under a new name is not a removal, so counted separately:

- **Moved (still compiled, into `saguaro-qfn` and the host via `SAGUARO_QFN_SRC_PROGRAM`):**
  - `engines/qfn/src/kernels/ngram.cpp` (716 at base) -> `models/qfn/qfn_ngram.cpp` (720 now; +4 a header comment).
  - `engines/qfn/src/ngram/ple_reader.cpp` (630) -> `models/qfn/qfn_ple_reader.cpp` (634; +4 a comment).
  - `df2_vram_note`'s body (~13, out of `draft_glue.cpp`) -> `models/qfn/qfn_draft_glue.cpp` (23 with its header).
- **Still compiled, seat unchanged (left the host's link, `saguaro-qfn` keeps them until S10):**
  - the engine's `strata::spec` (`engines/qfn/src/spec`: suffix_drafter, controller, draft_policy, draft_source,
    draft_glue - 725 at base per the map, 714 now after `df2_vram_note`'s body moved out) via `strata_spec`;
    the host dropped `strata_spec` and gained `maya_spec`.
  - `window_plan::SlotText` (the old `TextDrafts` wrapper) via `generate.cpp` in `saguaro-qfn`.
- **Net reduction in the build: 0.** The engine's `ngram`/`ple_reader` are re-added as the family's
  `qfn_ngram`/`qfn_ple_reader`; the host's `strata_spec` is re-added as the shared `maya_spec`; `saguaro-qfn`
  still compiles all of it. It becomes a true reduction only at S10, when the old program and the engine's
  `strata::spec` are retired.

## 8. Card runs owed (the manager's - none run here, no GPU of any kind)

- the host's **G1** (greedy text generation correctness) on the RULES targets;
- **acceptance rate and tok/s, host (`saguaro-model`) against the old program (`saguaro-qfn`)** - the measured
  payoff of the shared drafter's `LONG_ORDER` table (section 5 predicts the gain on repeated/quoted content);
- the old program's **G1 + the engine's parity gates** (carried from qfn-probes-145);
- the **668-file HIP sweep** at integration (only the changed entries were run here);
- the **Mac build via Mac CI** - step 4 re-pointed two Metal comments (`window.cpp`, `stream.cpp`), comment-only,
  but the Metal host link gained `maya_spec` in step 2, which Mac CI referees (no Apple toolchain here);
- `ple_parity` builds but its fixtures (`engines/qfn/bench/micro/ple_in.bin`, `ple_out.bin`) are external artifacts
  absent here, so its run stays the manager's.

## 9. Open questions / disclosed decisions

- **M2's "shared reader parts"** is read as the family seat + `SAGUARO_QFN_SRC_PROGRAM` sharing (section 3), not a
  switch to `maya::platform::DirectFile` (an unmeasured behaviour change - loses worker pinning + the macOS branch).
  If the manager wants the reader on the top-tree DirectFile, that is the platform-dup pass with its own measurement.
- **`replaces_launch`'s grammar argument** (difference 5) is deliberately not ported - the shared header dropped it
  on purpose and no host seat calls it. The old program keeps its five-argument copy until S10.
- **The 12 `EXCLUDE_FROM_ALL` ctest "Not Run"** are pre-existing (top-level CMakeLists, untouched); they are not
  built by a default CPU target and several need GPU/HIP. If the manager wants them green, they need an environment
  with those conditions (or an explicit target build), not a change from this job.
- **Step 2's latent link break** (the two ple reader tests) is closed in step 3 and called out there; it is the one
  place this job's steps interlocked, found only by building the wider target set.