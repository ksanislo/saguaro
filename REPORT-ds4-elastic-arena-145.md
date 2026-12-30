# REPORT-ds4-elastic-arena-145: DeepSeek's growing chats on the shared device arena, its own elastic code deleted

The plan (PLAN-ds4-elastic-arena-145.md, base saguaro/q1-ds4-tiers-145 at aaf2475337, map ref/MAP-ds4.md section 3
step 2 and 2.4) is done in three step commits and this report: the arena takes the per-conversation reservation and
the tail give-back, with its tests (step 1, `92fec03ca7`); DeepSeek's state uses it and the engine's own elastic code
is deleted in the same commit (step 2, `9a3ecc1b29`); the seat's give-way runs under the engine's mutex, with a test
over a fake engine (step 3, `0743920112`); and the step 4 gates all ran here CPU-only with no GPU of any kind (this
report). The reference for the move was the pool's own test pattern (tests/ds4_elastic_pool_test.cpp over gpu::fake,
now runtime/mem/tests/conv_arena_test.cpp) and runtime/mem's own seams (vmm_step.hpp's pure arithmetic, the Backend
VMM family per MANAGER RULING 12-21 Q3).

## Old lines before/after

| | lines |
|---|---|
| src/ds4 at the base (aaf2475337) | 61,969 |
| src/ds4 at HEAD | 61,519 |
| net | **-450** |
| the two deleted elastic headers | -456 (ds4_elastic.hpp 440, ds4_elastic_hip.hpp 16) |
| the group header renamed, not deleted | ds4_elastic_group.hpp -> src/ds4/ds4_tp_group.hpp (+3: 35 at the base, 38 at HEAD - the engine's TP policy, kept) |
| the engine's rewiring to the arena (ds4_model.cu +12/-12, ds4_broker.hpp +4/-3) | net +1 |
| the arena in runtime/mem (conv_arena.hpp 273 + conv_arena.cpp 265 + its test 614) | +1,152 |
| runtime/mem tree | 18,045 -> 19,201 (+1,156) |
| top-level tests/ tree | 74,245 -> 73,703 (-542: the pool test's 546 gone - its scenarios are conv_arena_test.cpp's now, 614 lines in runtime/mem/tests - and the two elastic tests' comment updates net +4) |
| models/ds4 tree | 3,702 -> 4,032 (+330: ds4_giveway_test.cpp 303, the seat's lock +11, its CMake +16) |
| the whole branch | 19 files, +1,068 / -556 (net +512; per step +1,172 / -996 / +336) |

The map's step-2 estimate was -1,719 (to 48,633 on the map's own counting): the three headers (492) plus the elastic
driver range dm:11563-12790 (1,228). That range is NOT deleted - see "The engine's remaining driver code" below -
and the group header is renamed, not deleted: its arithmetic is the engine's TP policy over the arena's per-device
tails, and the arena knows no TP topology. The deleted lines are not lost: the pool's mechanics live in runtime/mem
once now (the arena, +1,152 with its test), where the next family's pool takes them - "moved, not lost", as
REPORT-ds4-tiers-145 put it for the same shape.

## Each piece and where it went

The map's 2.4 row ("what the part lacks" / "what speed rests on"), each now in runtime/mem or the engine's own
policy - and the arena is new, so no other family calls any of it: every piece sits off for them until measured
(ref/RULES.md 7).

| the piece (old file:line, the map's list) | where it is now |
|---|---|
| per-conversation reservations over a fixed VA window (2.4's lack) | conv_arena.hpp `add()`/`grow()`: cap = up(max_rows * rb), the VA standing for the buffer's life; grow backs it a granule at a time from 0 - the map's speed trick, "the whole-context reservation backed a granule at a time" (ds4_elastic.hpp:4-6) |
| the tail give-back to the experts (2.4's lack) | conv_arena.hpp `Tail` + `tail_alloc`/`tail_give`/`tail_take_back`/`tail_drop` + `taken_in`, the bytes kept as they were left; `give_out`/`refill` over it |
| the ring/compressor partial-group granule shapes (2.4's lack) | conv_arena.hpp `Buf::bytes_for = min(max_rows, tokens / ratio + 1) * rb` |
| the granule pool made at load before the experts take the rest (the speed's rest, ds4_elastic.hpp:3-7) | `ConvArena::init` + the engine's el_open/el_fill order, unchanged: the driver keeps the ordering, the arena is what it orders |
| the VMM calls (already shared: runtime/mem/src/backend_cuda.cpp) | the arena holds a `saguaro::mem::Backend*` and calls its VMM family (MANAGER RULING 12-21 Q3); the zeroing and device selection (cudaSetDevice/cudaMemset - not allocation tokens) ride the compat shim, one source for CUDA and HIP, in conv_arena.cpp where MEM-1 puts runtime/mem's raw calls (tools/lint/raw_alloc.py's boundary) |
| the take's tensor-parallel group arithmetic (ds4_elastic_group.hpp) | src/ds4/ds4_tp_group.hpp: which groups may give (their tails lay out identically, one granule index covering the same experts everywhere) and how many granules a group gives at once - the engine's policy over the arena's per-device tails, the arena knowing no TP topology |
| the seat's give-way ordering and its mutex (DS4-ON-HOST.md's gap, step 3) | models/ds4/ds4_runtime.cpp: give_way/take_back under `Impl::engine_mu` (below) |

## The commits

- `92fec03ca7` step 1 - saguaro::mem::ConvArena (runtime/mem/include/saguaro/mem/conv_arena.hpp +
  runtime/mem/src/conv_arena.cpp) with runtime/mem/tests/conv_arena_test.cpp: the pool's mechanics once, every
  scenario the deleted pool test ran plus the plan's step-4 fake-card list in full (grow, give, take back, a full
  card, two chats sharing one pool); 228 checks OK; nothing deleted, the engine untouched.
- `9a3ecc1b29` step 2 - ds4_elastic.hpp (440), ds4_elastic_hip.hpp (16) and tests/ds4_elastic_pool_test.cpp (546)
  gone; ds4_elastic_group.hpp is ds4_tp_group.hpp; the engine's el is a `std::unique_ptr<saguaro::mem::ConvArena>`
  (every member the engine touches exists on the arena one for one, no el-> call site changed); conv_arena.cpp joins
  maya-ds4's sources and flows into saguaro-model through its object filter; the tests keep their pins and names.
- `0743920112` step 3 - the seat's give_way/take_back under the engine's mutex, the doc's gap closed, and
  models/ds4/tests/ds4_giveway_test.cpp over a fake engine (below).
- this commit - step 4's gates and this report.

## The engine's remaining driver code (step 2's exact dependency)

The map's step 2 named dm:11563-12790 (1,228 lines) for deletion alongside the headers. What remains in that range
is the engine's driver over the arena, not a second copy of anything: the ElTake eviction policy (the stashed pages,
the RAM tier, the records, the bad-granule list), el_fill's load budget, the DS4_HOST_GIVE_WAY seat's hooks,
seq_reserve/seq_release's conversation API, el_report's load line - each of which calls ConvArena and none of which
duplicates what the arena does. Deleting them would stop maya-ds4 from running, which step 2's own rule forbids
("maya-ds4 must still build and run: it uses the same arena") - ds4-tiers-145 step 3's reasoning for dm:14189-16113,
the same shape. (The tree counts above are newline-based; the two deleted headers carry no final newline - git counts
440/16 lines where wc counts 439/15 - which is the 2-line difference between the -450 tree net and the -452 per-file
git net.) The range stands position-identical at HEAD (ElTake at ds4_model.cu:11622, el_report at :12651, the
range's end marker at :12790, all as at the base; the rewiring is +12/-12 net zero around and inside it). It is also
what makes the map's step-2 card run possible: DS4_CHECK_ELASTIC's byte comparison lives in it (the doc's numbers,
  DS4-ON-HOST.md:200-208). The map's -1,719 splits exactly against what was measured: the deleted headers' 456 are
  gone, and what remains is the kept - the driver range's 1,228 plus the renamed group header's 35 lines at the base
  (34 of them common with the new name): 1,228 + 35 + 456 = 1,719.

## The seat's give-way under the engine's mutex (step 3)

docs/design/DS4-ON-HOST.md's "The mutex, and the gap beside it" named the gap: give_way()/take_back() - the loop's
card_lend/card_back behind DS4_HOST_GIVE_WAY, off by default - did not take Impl::engine_mu, so a give-way could
move the tail's granules and the driver's experts under an encode in flight, and the vision-while-giving-way
combination was not serialized. Both now take the mutex for their whole body (models/ds4/ds4_runtime.cpp). The wait
the gap once avoided - the loop's own memory management waiting out the engine section in flight - is the
serialization the pair needs, and it stays bounded: nothing of the seat is called from inside the engine section
(CacheRoom's give/take are bookkeeping, host_give/host_take are the engine's own, neither calls back into the seat),
so no call site nests and there is no deadlock. The doc's paragraph is rewritten to record the closure.

The test, models/ds4/tests/ds4_giveway_test.cpp (ds4_giveway_test, CPU-only, no GPU, no engine): the engine's
objects are the model host's, so the test compiles the seat (ds4_runtime.cpp, its tower ds4_tower.cpp) over a fake
maya::ds4::Model defined in the test - every one of the 36 symbols the seat's translation unit references (nm's list:
the 30 Model methods plus Model()/~Model() over an empty Model::Impl, the four startup_* functions), the two the
give-way drives recording the bytes and the card each was asked for and what it answered, and holding a gate while
it stands; everything else the seat references refuses by name. It pins the contract and the mutex: the engine's card
answered only, the give's ordering (CacheRoom first - its 0 unbound - then the engine's experts for the whole
remainder, the partial answer accounted), the take's the other way round, and in two lock tests that a second
give-way (and a give-way against a take-back) waits for the mutex - one entry into the engine at once - instead of
entering beside the first. The pin is a real one, verified: with give_way's lock_guard removed the test fails 4
checks (both lock tests), restored and green. CacheRoom's own arithmetic stays ds4_pack_test's.

## Tests run and their results (no card)

The plan's step 4, each against the tests that carry it (all CPU-only):

- **Fake-card tests: grow, give, take back, a full card, two chats** - runtime/mem/tests/conv_arena_test.cpp
  (conv_arena_test, Passed under ctest): the plan's step-4 list in full, delivered with step 1 - 228 checks OK:
  init's granularity and refusals, add's reservations, fill's granules, grow's map + grant + zero and its
  all-or-nothing rollback, release, the tail's give / take-back with the bytes kept, give_out/refill, tail_alloc's
  retry and refusal half, tail_drop, the audit's two-places and out[]-count refusals, the VA stability across
  grow/release/regrow, the destructor - plus a full card (the fake refusing a create past its VRAM, the books left
  whole, the conversation then growing into the card's every granule) and two chats sharing one pool (the tail
  bridging a grow neither alone covers, the granules moving between them, the Ledger's rows apart, the regrow zeroed
  again).
- **ctest** - top level, -j 8: **293/293 (100%)** - the base's 292 (aaf2475337, ds4-tiers-145's REPORT), minus
  step 2's deleted ds4_elastic_pool_test, plus step 1's conv_arena_test (#114) and step 3's ds4_giveway_test (#265,
  "ds4_giveway_test: ok"); host_e2e_py passed under -j 8 (42 s, step 1's first-pass contention not recurring). The
  run's record: scratch/build-cpu/Testing/Temporary/LastTest.log; the failed-test list was not rewritten by it (it
  still holds step 1's first-pass line, which step 1's commit documents).
- **CUDA build of saguaro-model + maya-ds4** - nvcc 13.1 (/usr/local/cuda-13.1/bin/nvcc), arch 75,
  MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257, tests off, -j 6 nice: both programs linked, ds4_runtime.cpp
  compiled fresh, no warning in any file this branch touches (step 2's full build's 51 warnings are all in files this
  branch does not - its commit lists them; step 3's reconfigure-and-build recompiled the seat's TU and relinked,
  clean). One discovery, named here: scratch/build-cuda's configure carried
  SAGUARO_HOST_DS4 at its default OFF, so step 2's saguaro-model link never carried the seat or the engine at all
  (the option's own words: "saguaro-model carries the ds4 family and its engine (not measured on a card yet)");
  step 3 reconfigures the same build directory with -DSAGUARO_HOST_DS4=ON, and the link edge then carries
  ds4_runtime.cpp.o, ds4_model.cu.o and conv_arena.cpp.o - the seat, the engine and step 1's arena, the full
  DS4-on-host stack (147 MB against the 90 MB the switch-less link produced). The switch-less build of step 2 is
  still a valid build of the host; it simply proves nothing about DS4, which is why this step's gate runs with the
  switch on.
- **HIP syntax of the changed files** - tools/hip_syntax_check.py configured once (rocm-7.1-syntax toolchain,
  gfx1201, the same ggml pin); the run was stopped after the configure, per the brief - no full sweep here (the
  database's 759 entries - ds4-tiers-145's full sweep was 758, the +1 being conv_arena.cpp, which entered maya-ds4's
  sources in step 2 - are left to the manager's sweep). The changed files' entries through the
  same database with the tool's own -fsyntax-only conversion: **4/4 rc 0** (src/ds4/ds4_model.cu,
  runtime/mem/src/conv_arena.cpp, models/ds4/ds4_runtime.cpp, runtime/mem/src/device_arena_backend.cpp). The changed
  test files have no entries (the tool's configure is MAYA_BUILD_TESTS=OFF; they are CPU-only tests the HIP build
  does not carry). The changed headers are reached through those TUs (conv_arena.hpp/backend.hpp/vmm_step.hpp via
  conv_arena.cpp and ds4_model.cu; ds4_tp_group.hpp and ds4_broker.hpp via ds4_model.cu; device_arena.hpp via
  device_arena_backend.cpp).
- **tools/check_env_ban.py** - rc 1 on the one site below, which is the base's, not this branch's.
  **tools/gen_env_switch_table.py --check** - rc 0. No env read is added anywhere and no new switch: DS4_HOST_GIVE_WAY,
  DS4_CHECK_ELASTIC and the engine's DS4_ELASTIC_* reads stand where they were, and the arena adds none.

## The one red that is the base's, not this branch's

`tools/gate/small_ram.py:677: SAGUARO_IK2_SLOT_DIR` - check_env_ban's rc 1. REPORT-int-145-prep documents it as the
base's own red with the evidence and the one-line fix; tools/gate/small_ram.py is not touched by this branch, and
none of this branch's changes add an env read in a scanned tree (src/ds4's and runtime/mem's reads are the
pre-existing ones; the new files - the arena, its test, the seat's test - read no environment; models/ and docs/ are
outside the scan).

## Card runs still owed the manager

No card in this worktree; no GPU test binary, no engine, no nvidia-smi/rocm-smi load was run here.

- The map's step-2 card run: **test 3's procedure with the arena under it, the granule bytes as given**
  (DS4-ON-HOST.md:200-208, "The experts give way (unit 2; two chats)"):
  `DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1 saguaro-model --pack P --family ds4 --parallel 2 --serve`, grow one chat
  past the load's state (the experts give way), end it, let the host go idle (the experts come back), repeat three
  times. Expected: "every byte as given" (no mismatch), no "PAST THE PLAN" (app/model_host/host_plan.hpp:835), free
  VRAM back at its first figure after each idle, answers like the switch-off run's. With ConvArena under the engine
  since step 2, this run now measures the arena's granule accounting on a real card; the byte-comparison hooks are
  in the kept driver range (above).
- The pair's card test (step 3): **the give-way's switch measured with a picture chat beside it** - DS4-ON-HOST.md's
  mutex paragraph names it (the fourth test's procedure with a picture chat), owed when DS4_HOST_GIVE_WAY is measured.
  What it adds over ds4_giveway_test is the real engine's streams and the encode's borrow, not the seat's ordering
  or its mutex.
- The full HIP sweep (the tool's whole database) - configured here, stopped before the sweep per the brief; a clean
  full sweep is owed, as REPORT-ds4-tiers-145 left it.

## Disclosures

- No GPU of any kind: every build and test above is CPU-only or syntax-only; the CUDA build compiles and links, no
  binary that touches a device was run; the HIP check is -fsyntax-only, no link, no device code run; ds4_giveway_test's
  threads are host threads over a fake engine.
- Paths: everything inside the worktree except the brief's exceptions - /opt/llm/saguaro/.venv/bin/python (the two
  env tools: check_env_ban, gen_env_switch_table), /usr/local/cuda-13.1/bin/nvcc, and the HIP toolchain's paths,
  which the tool's own configure selected and recorded (scratch/hip-syntax/configure.log: /usr/bin/c++ GNU 14.2.0
  for the host compiles, /data/llm/toolchains/rocm-7.1-syntax/llvm/bin/clang++ for HIP, arch gfx1201, the same ggml
  pin as the CUDA build). The HIP tool ran as the repo script it is; nothing outside the worktree was written to.
- scratch/ for every log, build directory and driver script (scratch/build-cpu - its Testing/Temporary/LastTest.log
  is the step-4 ctest run's record -, scratch/build-cuda - reconfigured with SAGUARO_HOST_DS4=ON, scratch/hip-syntax
  - the configure, its log and its 759-entry database, scratch/hip_changed.py, scratch/commit-msg-step2.txt,
  scratch/commit-msg-step3.txt, scratch/cfg-cuda.log, scratch/build-cuda.log); no /tmp, no files outside the repo.
- REPORT-ds4-elastic-arena-145.md is named in the shared git-dir's exclude (the standing pattern for this task's
  PLAN/REPORT pair, as REPORT-ds4-tiers-145 was) and is committed here by named path -f past it; disclosed here as
  that report disclosed it.
- No sub-agents; no `cd` out of the worktree, no `git stash`, no `pkill -f`/`pgrep -f` (the HIP tool was stopped by
  its own process-group PID); `git add` by named path only, never `-A`; one commit per step, no Co-Authored-By /
  Claude-Session / Assisted-by lines; nothing pushed.