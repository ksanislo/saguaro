# REPORT-p4-unit-14.md - P4 item 1's fourteenth unit: the map's R41, the session identity + the ckpt-usage counters + the park/spill preflight (conv/, M7's second slice)

Base: int-14i (saguaro/q1-int-14i, tip 7dba61084 - carries unit 9's merge 3889e3cf4 plus mu-2-mac-drain, nc-n0-9,
slot-alone-speed-14, p3-qe-refusals-reland and crash-paths-audit, per the plan's "Base: int-14i"). The unit,
verbatim from the map: ref/unit-14-section.md; the whole map: ref/REPORT-p4-split-map-3.md (sections 7.1 for the
expected conflicts, 7 for the house conventions). Line numbers are map-3's; the region was re-found at this base by
its first and last statements, as the plan says: generate.cpp 13016-13246 (231 lines) - first statement the
`// Disk sessions: what a session file is bound to.` doc comment, last the disk_checks_of closing `};` with
spill_from right after it (base 13247 starts R42 - the map's boundary "spill_from@13395 starts R42", shifted -148
from map-3's coords; the map's "~232 lines" against the 231 found is the map's own approximation). The region is
three pieces at this base: part1 13016-13099 (84 lines: the doc comment, the model_fp/config_fp declarations and the
session_identity lambda), the 10-line spill_skip_rewind block 13100-13109 (kept in main - R42's spill_from/admit
consumes it and the map's SessionIdentityState listing does not carry it), part2 13110-13246 (137 lines: the
ckpt-usage doc comment, CkptUsage, ckpt_use, ParkFrom, park_ss, park_draft, disk_checks_of with its nested state_of
and admit). Map-3's 13163-13394 is the same region at its own coords.

## 1. The unit and why

R41, conv/'s second slice (M7's), rank 1 - map-2's named successor ("M7's second slice right after unit 10"), and
the map's "the cleanest substantial region left". Contents per the map: session_identity (the model/config
fingerprints - sdir/model_fp/config_fp), the CkptUsage counters + ckpt_use (the one-line-per-checkpoint-use stderr +
the counters), ParkFrom/park_ss/park_draft, disk_checks_of (the spread set + the SAVE preflight), state_of. The
map's assessment, re-verified at this base: zero collisions across all 45 tips, no CONFLICT branch targets it (p125r's
CONFLICT edit is R42's session_log_capture site, past the boundary); "Device: none - the 2 'dev' lines are the
`#if defined(SAGUARO_USE_HIP)` backend-name strings (host preprocessor)"; "Env: SAGUARO_KV_ROT (13217) moves with
the unit (C5)"; "GPU owed: none". It consumes unit-10's ConvCheckpoint/CheckpointPool + unit-8's
sample_host_memory/ram_note + the core library's session_model_fingerprint/session_config_fingerprint/
session_save_checkpoints - all in HEAD. Makes visible: session_identity/ckpt_use/disk_checks_of/ParkFrom - R42's
admit/spill and R75's ckpt_summary consume them.

## 2. The move (ff775a462)

New files, both trailing-newline clean (unit 9's O1 nit avoided):

- `engines/qfn/include/strata/conv/session_identity.hpp` (205 lines) - the moved region as `strata::conv`, verbatim
  (section 2's chain below), plus the house move comment and the includes the body needs (conversation_cache.hpp for
  the ImgKey/ConvCheckpoint alias sources, the std headers - each with its use named, the batch_stall.hpp/
  split_search.hpp pattern). The header stays device-free: the core types the state references are forward-declared
  (the chunk_plan.hpp pattern), and the region's `using Clock` + the two conversation-cache aliases get the
  namespace's own declarations (legal same-type redeclarations; generate.cpp keeps its own for the rest of the
  file). The moved declarations: CkptUsage + the CK_* enum + ParkFrom (verbatim structs), SessionIdentityState, and
  the five functions.
- `engines/qfn/src/conv/session_identity.cpp` (217 lines) - the five bodies verbatim, with the region's one env
  read (SAGUARO_KV_ROT, the config fingerprint's kv_rot) moved with the code into the .cpp under src/ per the map's
  C5 rule.

The design decisions the move forces, all the unit-13 precedent's shape:

1. **SessionIdentityState - 49 members, the explicit state the map names.** 35 Options fields by reference (Options
   is generate.cpp's file-local type - the struct carries the fields, as strata/sched's GroupPolicy and strata/exec's
   SplitSearchState do; the map's "~20 Options fields" was its estimate, the verbatim bodies read 35), the 8 main()
   locals by reference (srcp, cvec_digest, bslot_ss, ss, slot_mtp, mtp, batch_mtp, g), the GpuStage barrier's two
   seams, and the region's own state moved with it. The map's listing - "the model_fp/config_fp cache (the mutable
   halves), CkptUsage ckpt_usage + live_since" - is the owned half: those four are the struct's members
   (`std::optional<uint64_t> model_fp{}`, `config_fp{}`, `CkptUsage ckpt_usage{}`, `Clock::time_point live_since{}`,
   the {} initializers silencing -Wmissing-field-initializers), and the main() sites that wrote them reach them
   through the state. session_identity and ckpt_use take the state mutable for the owned members (the unit-13
   run_split_search precedent); park_ss/park_draft/disk_checks_of take it const.
2. **The GpuStage seam.** The map lists "stages" among the references, but GpuStage is generate.cpp's file-local,
   cuda-typed struct (the R17 barrier) - a reference to it cannot ride a device-free header. The region's two reads
   of stages - `stages[i]->ss` and `stages.size()` - ride as the unit-13 seam: the `stage_ss` callable
   (`std::function<strata::core::SessionState&(size_t)>`, bound to `stages[i]->ss`) and the `n_stages` value (the
   vector is built once, before the state, and never resized after). The bodies read the seams verbatim otherwise.
3. **The one name collision the map's reference list forced.** The map lists "mtp" among the locals - the drafter
   (park_draft saves the main drafter's K/V); the Options `--mtp` path (the GGUF/directory) rides as `o_mtp`, the
   member comment naming it. The bodies' `mtp` reads stay the drafter's, verbatim.

generate.cpp -152 lines (32,242 -> 32,090; +134/-286), every site:

- the include after the chunk_plan.hpp seat (the map's C1 slot) with the unit's comment;
- the 221 moved lines (part1 + part2) replaced at the old region's site by the state construction (the Options
  fields, the locals, the two seams, the owned members default-initialized) and the 8 using re-exports
  (ParkFrom, CkptUsage, CK_RAM/CK_DISK/CK_SLOT/CK_BORROW/CK_PIN/CK_CHAIN - the unit-10 pattern: the R42/R43
  signatures, the ParkFrom construction sites and the ckpt-usage call shapes are untouched);
- the 10-line spill_skip_rewind block kept in main, comment and all;
- the 5 functions' 32 call sites qualified with the state as the new argument (session_identity x2, ckpt_use x7,
  park_ss x15, park_draft x6, disk_checks_of x2 - positions and arguments otherwise unchanged, the unit-12 pattern);
- the 42 ckpt_usage/live_since occurrences (31 + 11) reaching the struct's members through it - the base 13135
  live_since declaration became the struct's member, the 11 main() occurrences rewritten;
- spill_from and everything past it (R42/R43) untouched.

Build seats (the map's C3/C4):

- `engines/qfn/CMakeLists.txt`: `add_library(strata_conv STATIC src/conv/session_identity.cpp)` +
  `target_include_directories(... PUBLIC include ${_strata_gpu_include_directories})` in the GPU gate beside
  strata_mem, and `strata_conv` on the strata link line after strata_obs, before strata_platform (the unit-9
  pattern). NOT a CPU-only unit - the map's "Device: none" holds for the moved code (zero device calls; the 2 dev
  lines are host-preprocessor backend-name strings, kept verbatim), but disk_checks_of's state_of reads
  SessionState's qsa_alloc through conversation_snapshot.hpp, which reaches <cuda_runtime.h> via session.hpp (the
  unit-12 coupling REPORT-p4-unit-12 names) - so the library joins the GPU gate like strata_mem (unit 12) and links
  the GPU runtime target for the SAGUARO_USE_HIP backend-name line (the strata_platform pattern). The comment in
  the file says so. No CPU test seat (the unit-9/12 pattern).
- `engines/qfn/metal/CMakeLists.txt`: `${S}/conv/session_identity.cpp` seated in SAGUARO_METAL_HOST_SOURCES (the
  unit-8/9/12 seat the map's C4 names; it compiles under metal_compat like the prefill sources - check_non_linux's
  phase-2 full host set compiles it, section 3).
- `tools/gen_region_map.py`: MOVED gains R41 -> the .cpp (appended after R21, the keep-all convention; the
  session_identity anchor resolves in the new home - def@38 range 38-116, --check rc 0).
- `config/env_reads_allow.txt`: the moved SAGUARO_KV_ROT read's pair added via the house tool
  (`check_env_ban --write`: 3125 reads unchanged, 2272 -> 2273 pairs; the (generate.cpp, SAGUARO_KV_ROT) pair
  stays - the second read at :4063, main()'s --kv resolution (qsa_set_kv_int8_rotate's gate), remains).
  tools/test_repeatable_switches.py's NEUTRAL entry stays valid (the read still sits under src/; the map's C5
  note names it: SAGUARO_KV_ROT@342).

The verbatim chain (scratch/p4u14/verbatim.py, the unit-13 move_u13.py pattern): the script extracts the base region
from git, asserts its first/last/kept lines, applies the disclosed rewrites - the capture reads becoming the state's
member reads (the normalizer strips the `st.`/`o.` prefixes with lookbehind), the stage seam (stages[i]->ss ->
st.stage_ss(i), stages.size() -> st.n_stages), the o.mtp -> st.o_mtp - and diffs the result against the new files:
all 8 assertions OK (the 5 bodies - session_identity 76 lines, ckpt_use 25, park_ss 3, park_draft 1, disk_checks_of
47 - plus the CkptUsage struct 8 lines, the ParkFrom struct 6 lines, the enum line), zero unexplained differences.

## 3. Tests (CPU only, the plan's named checks, one at a time)

Comparison basis, as int-14i's and unit 17's: the suites were not re-run at base in this worktree; REPORT-int-14i.md's
figures plus the plan's known-failure list are the comparison. Hosts suites run with the GPU hidden, temp under
scratch/p4u14/tmp (the shell-expanded in-worktree path), the Python suites on the house venv's
/opt/llm/saguaro/.venv/bin/python.

- The verbatim chain: OK (section 2).
- The CPU build: `cmake -S engines/qfn -B scratch/build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON` (cache verified: CUDA OFF, HIP OFF, tests ON,
  conversation tests ON - int-14i's qfn configuration), then `cmake --build scratch/build-cpu -j 40`: rc 0, zero
  warnings. (Deviation caught and fixed, section 6's item 1: the first pass ran with conversation tests OFF - 146
  registered - and its ctest matched too, 140 passed / 4 skipped / the 2 known; the 180-test "as at base" figures
  below are the ON run's.)
- The qfn ctest (scratch/build-cpu, conversation tests ON): 180 tests. Run 1: 173 passed, 4 skipped
  (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - the same four as the base, no
  AVX-512 on this box), 3 failed = the known host-NUMA pair one for one (pool_tasks_test Timeout 180.14s +
  pool_cores_test Failed - the host has 2 NUMA nodes and the tests assume a single-node topology) + session_dir_test
  (the LRU cap assertion, "an append crossing the cap evicts the least recently used conversation") - the known
  flake int-14i's REVIEW-RESULT F7 names. It passed 3 consecutive standalone re-runs (201 checks each), and run 2
  under the same -j 8 load gave the clean figures: 174 passed, 4 skipped, 2 failed = the known NUMA pair -
  int-14i's 180/174/4/2 one for one. The test links no code this unit touches (strata_conv is GPU-gated and not
  built in the CPU configuration; generate.cpp is in no test binary; the test's sources are identical at base and
  here - this commit changes no strata::core file).
- The serve suite (`python -m unittest discover -s serve -t .`, venv python): 2458 tests, OK (skipped=24) -
  int-14i's figures one for one.
- The tools suite (`python tools/run_tests.py`, venv python): 3758 tests - 3704 ok, 51 skipped, 3 failed = the
  known base set one for one: test_rename_upstream RealTree x2 + test_repo_tidy (the tracked REPORT-* task files -
  this unit's report adds one more to that known failure's count, the int-14i F5 class). The 51 skip count matches
  int-14i's figure (unit 17's box saw 40 - the documented environment difference, REVIEW-RESULT F4; this box
  reproduces the 51). The 4th "FAIL:" line in the log is test-emitted output (a matching PASS line stands beside
  it, no test id) - not a failure.
- The CUDA sm_75 build of the touched files (build-only, never run): `cmake -S engines/qfn -B scratch/build-cuda
  -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=OFF` (cache verified: nvcc 13.1,
  arch 75, CUDA ON, HIP OFF, tests OFF), then `cmake --build scratch/build-cuda --target strata -j 40`: rc 0. Zero
  warnings from the new files (session_identity.cpp / session_identity.hpp) and from the moved region; the one
  generate.cpp warning is the pre-existing -Waddress at 19271 (`why == "no VRAM for its YaRN RoPE rows"`) - base
  19423, identical text, outside every hunk. Artifacts: session_identity.cpp.o 91,192 bytes, saguaro-qfn
  117,591,368 bytes - both listed, never run. `nm --defined-only` over the linked binary: all 5 strata::conv
  symbols defined (session_identity, ckpt_use, park_ss, park_draft, disk_checks_of), 0 undefined references.
- The house lints (tool checks, not test modules - the unit-13/17 precedent): check_env_ban rc 0 (3125 reads, all
  in the allowlist, 2273 pairs - the +1 pair is the moved SAGUARO_KV_ROT read); gen_env_switch_table --check rc 0;
  check_hip_compat rc 0; gen_region_map --check rc 0 - R41 resolves in its new home (def@38 range 38-116, moved:
  engines/qfn/src/conv/session_identity.cpp); check_non_linux rc 0 (phase 1: 32 of 33 platform/core sources checked,
  1 skipped named - mtp.cpp wants a llama.cpp checkout; phase 2: the backend definitions 640 declared / 561 called,
  all defined in every backend (CUDA, HIP, Metal), and the whole host set - the new conv/session_identity.cpp seat
  included - compiles in the Mac-approximation world; the named skips: mtp.cpp + native_expert.cpp want ggml,
  generate.cpp wants the Metal SDK header, pool.cpp's Mac-world branch declares nothing here).

## 4. GPU/toolchain work owed to the manager (listed, not run)

- The plan-named HIP syntax check: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - with the explicit files
  engines/qfn/src/conv/session_identity.cpp + engines/qfn/src/program/generate.cpp named (the tool's default glob
  covers REPO/src/*.cu only, the unit-17 precedent). The toolchain is on mangonel per the plan (this host is
  mangonel), but this run is worktree-bound and the tool's gates read the --rocm/--ggml trees under
  /data/llm/toolchains - outside this run's worktree rule. The in-worktree demo fails at the tool's own first gate
  (FileNotFoundError, rc 1, log scratch/p4u14/hip_demo.log), proving the gate fires before any worktree path is
  read.
- The on-card exercise of the moved region: the map's "GPU owed: none" holds for the code (zero device calls; the
  2 dev lines are host-preprocessor strings). The manager's standing list is unchanged: the engine's serve path on
  card exercises the moved code through main() - the session-dir park/spill flow, the ckpt_use lines, the
  spread-set preflight (SAGUARO_CKPT_SPREAD). The 4 skipped ctest entries are hardware-gated CPU tests (no
  AVX-512/device on this box), skipped at base too.
- The qfn-metal CI job: compiles the host set with the real SDK - the new seat's real-Metal compile is owed there
  (check_non_linux's phase-2 Mac-approximation compile passes here).

## 5. Expected conflicts per active branch (the map's 7.1 convergence class)

- C1 the include slot: keep-both with units 13-19 (the chunk_plan.hpp seat is the shared anchor; unit 17's
  stage_serve.hpp include landed at the same slot on its branch).
- C2 the MOVED dict: keep-all (R41 appended after R21; unit 17's R16 also appended - adjacent keep-all).
- C3 the CMake add_library/link lines: keep-both with unit 13's split_search.cpp seat + units 15-19's libraries
  (the strata link line gains each unit's library after strata_obs - order among them free, all resolve at strata).
- C4 the Metal host-list line: same slot keep-both (unit 17's exec/stage_serve.cpp seat adjacent).
- C5 not engaging beyond the ledger: the +1 pair is additive; branches that touch the ledger keep-both.
- qwen4-ep-build/card-ep: R14/R15's Drive edits + the off-list STAGE_SERVE guard are adjacent to (not on) this
  region - R42's spill_from/admit is the next region's territory, untouched here; the map names zero CONFLICT
  branches for R41 (p125r's edit is R42's session_log_capture site, past the boundary).

## 6. Open questions, deviations

1. The conversation-tests deviation, caught and fixed: the first CPU build ran with
   SAGUARO_BUILD_CONVERSATION_TESTS=OFF (146 registered); the plan's "as at base" means int-14i's 180-test
   configuration - reconfigured ON, rebuilt, re-ran (section 3's figures are the ON run's; the OFF run's
   140/4/2 matched the baseline too, no signal lost).
2. The session_dir_test flake: failed once under the -j 8 load (run 1), passed 3/3 standalone + run 2. int-14i's
   F7 names it ("the session_dir_test flake passed this run"); the test links nothing this unit touches. If the
   manager wants a base-vs-tree A/B on it, the test binary's sources are identical at base and here (no
   strata::core file changed by this commit).
3. The o_mtp naming: the map's state listing names "mtp" (the drafter); the Options --mtp field rides as o_mtp to
   keep the drafter's name the map gives. Behaviour identical; the member comment names it.
4. The writers take the state mutable: session_identity/ckpt_use need it for the owned members (the fingerprint
   cache, the counters) - the unit-13 run_split_search precedent; the 3 readers take it const.
5. The 35-vs-"~20" Options fields: the map's estimate; the verbatim bodies read 35, every one listed with its use
   in the header.
6. The HIP check's manager run (section 4).
7. The tools skip count 51: this box reproduces int-14i's figure (unit 17's box saw 40 - the F4 environment
   difference runs both ways by box).
8. The move commit's message says "the R28 read at :4062 remains" - the region attribution there is imprecise:
   the read at :4063 is main()'s --kv resolution, outside every region anchor of the map (R28's range at this
   base is 4534-4537). The pair's staying is verified; this report's :4063 reference is the accurate one.
   Recorded, not amended (the commits stand as made).

## 7. Rules checked

CPU-only (no GPU binary, no engine, no nvidia-smi, no card time; the CUDA build build-only, artifacts never run);
stayed in the worktree (every artifact under scratch/p4u14/ or this report; relative paths only - the one absolute
path typed is the sanctioned venv's python); no cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents, no
push, no questions asked; named paths for git add (the 7 move files; this report force-added past the shared
exclude that names REPORT-*.md - the house pattern the plan says), never git add -A; plain message, no
Co-Authored-By / Claude-Session / Assisted-by lines; serve/qfn_engine.py untouched (no serve/ code edited - the
generated-file rule does not engage); one unit per commit, the move separate from any change (ff775a462 carries the
move + the map-mandated accompaniments - C2's MOVED entry, C3/C4's build seats, C5's ledger pair - and nothing
else: no behaviour change, no test change, no drive-by edits); the plan's named test modules (the qfn ctest, the
serve suite, the tools suite) run one at a time, the house lints are tool checks not test modules (the
unit-13/17 precedent).