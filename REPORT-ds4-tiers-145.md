# REPORT-ds4-tiers-145: DeepSeek's experts on the shared tiers, its own store/pool/lane/picks headers deleted

The plan (PLAN-ds4-tiers-145.md, base int-145-prep, map ref/MAP-ds4.md section 3 step 1 and 2.1-2.3, 2.5) is done in
three step commits and this report: the family asks its expert RAM through `Placement::expert_ram_bytes` and the three
store flags are its settings now (step 1, `4aea89cf64`); the engine's store, worker pool, CPU-lane flow and
recent-pick ring are the shared tier's - `runtime/experts`, `saguaro_experts_tier` - with every trick the old engine
rested on moved in once (step 2, `f5b64e3260`); the four engine headers are deleted, the old program building and
running on the shared tier (step 3, `04748084ca`); and the step 4 gates all ran here CPU-only with no GPU of any kind
(this report). QFN and NemoChonk were the reference throughout (runtime/experts, models/nemochonk/moe/nc_experts.cpp).

## Old lines before/after

| | lines |
|---|---|
| src/ds4 at the base (a13b49abf2, 78 files) | 63,438 |
| src/ds4 at HEAD (74 files) | 61,969 |
| net | **-1,469** (git: +75 / -1,545 over the 7 changed src/ds4 files) |
| the four deleted headers | -1,517 (ds4_store.hpp 950, ds4_pool.hpp 271, ds4_cpu_exl3.hpp 198, ds4_prefetch_recent.hpp 98) |
| the engine's adapters to the shared tier (ds4_model.cu, ds4_kernels.cu, ds4_model.hpp) | +75 / -28 |
| the shared tier's new headers (runtime/experts/include/saguaro/experts/) | +1,607 (ram_cache.hpp 985, worker_pool.hpp 322, exl3_lane.hpp 201, recent_picks.hpp 99) |

The map's step-1 estimate was -5,365 (to 50,352); it counted the engine's CPU-lane driver range dm:14189-16113
(1,925 lines) as deletable. That range is NOT deleted - see "The engine's remaining driver code" below for the exact
dependency. The 1,517 deleted lines are not lost: 1,607 lines of the same machinery now live in the shared tier, where
the next family's port takes them (the shared copies carry the interfaces, the io/mem seams and the docstrings the
engine copies did not).

## Each trick and where it went

The map's "what makes the old engine fast and the shared part lacks" (ref/MAP-ds4.md 2.1-2.3), each now in
runtime/experts/include/saguaro/experts/ - and all four headers are new, so no other family calls any of them: every
trick sits off for the other families until measured (ref/RULES.md 7). The store itself stays opt-in per family
(--ssd-cache, step 1's setting).

| the trick (old file:line, the map's list) | where it is now |
|---|---|
| O_DIRECT reads landing each matrix at the file's page offset, nothing moved after (ds4_store.hpp:5-9) | ram_cache.hpp `read()` + `slot_layout()`: the caller's `Cfg::io.pread_direct` reads the aligned span, bytes land at `dst + off % kAlign`; a file whose unbuffered read fails where the buffered one works is read buffered from then on (`no_direct_`, the one-line note) |
| LRU/LFU eviction that never takes a pinned or in-flight expert (ds4_store.hpp:11-13) | ram_cache.hpp `victim()`: lru the least recently asked for, lfu the lowest heat among its own class's unpinned, not-reading slots |
| a demand read always before a guess, a guess asked for becomes demand, a stale guess dropped unread (ds4_store.hpp:14-19) | ram_cache.hpp `demand_q_`/`guess_q_` + `promote()` + `cancel_stale()`; the guesses' order is the caller's (recent_picks.hpp `prefetch_candidates` in the engine) |
| class floor/give-back so a late class still gets slots (ds4_store.hpp:19-24) | ram_cache.hpp `floor_`/`kept_for()`/`ram_need()`/`shrink()`/`watch()`: the room kept in the budget and in RAM, a first chunk at halfway from floor to grow_room, chunks given back from the end below floor |
| per-layer slot size classes (the map: "what the part lacks") | ram_cache.hpp `Class`/`slot_layout()`: each layer's slot its own size, layers of one size sharing a class |
| NUMA-pinned worker threads; spin-then-sleep idle (ds4_pool.hpp) | worker_pool.hpp `Pool`: `pin_thread` (pthread_setaffinity_np; Win32; no-op on Apple), `spin_us` then sleep |
| the one 64-bit ticket (generation << 32 \| next) claimed by CAS - a late worker can never take a job of the current batch (ds4_pool.hpp:3-6) | worker_pool.hpp `Pool`/`IoQueue`: `ticket_`'s `compare_exchange_weak`, the generation's release store |
| the four-step NUMA flow: each job waiting only on the jobs its sums read - bit-identical without three waits a layer for the slowest job (ds4_cpu_exl3.hpp:8-14) | exl3_lane.hpp `exl3_experts()`: steps 0-3 as four batches, the flow way waiting only within a node's batch and on the other nodes' step 1; verified bit-for-bit here (ds4_cpu_flow_test: 0 of 20 windows differ) |
| the conversation's recent picks lead the guesses (ds4_prefetch_recent.hpp, SAGUARO_DS4_PREFETCH_RECENT) | recent_picks.hpp `RecentPicks`/`prefetch_candidates`: the ring, the recents-then-heat candidates |
| the family settings themselves (the map: "what the part lacks") | step 1: models/ds4/ds4_settings.hpp (settings block first, else environment, else the engine's defaults; each value the old flag meant, ds4_main.cpp:5418-5439; a bad value refused by name) + serve/families/ds4.py's translation |

## The commits

- `4aea89cf64` step 1 - the three store flags are the family's settings with the engine's own meaning; ds4_settings_test (31 checks); serve/test_ds4_host's translation cases (23 OK, 2 skipped, no toy).
- `f5b64e3260` step 2 - the four shared headers; the engine, its tests and its benches include and call them, never a second copy; maya-ds4 links saguaro_experts_tier; the six test programs that compile ds4_kernels.cu gain runtime/experts/include; ds4_mx_bench takes os:: from ds4_os.hpp directly now the shared pool header no longer pulls it in transitively.
- `04748084ca` step 3 - the four headers deleted (-1,517), nothing left including them (the only remaining names are ref/MAP-ds4.md's own table and one test comment).
- this commit - step 4's gates and this report.

## The engine's remaining driver code (step 3's exact dependency)

The map's step 1 named dm:14189-16113 for deletion alongside the headers; the plan's step 3 fallback says to state
the exact dependency and do the largest part that deletes code. What remains in that range is the engine's driver over
the shared machinery, not a second copy of anything: the `cpu_experts_mx` / `cpu_experts_iq` / `cpu_experts_both` /
`cpu_experts_packed` / `cpu_experts` drivers with the engine's own buffers (each calling the shared `exl3_experts`),
the `init_store` setup wiring `RamCache`'s `io` and `mem` to ds4_os.hpp's handles and anonymous memory, the IoQueue
reader setup with the engine's read and advise, and the recent-picks feed. Deleting them would stop maya-ds4 from
running, which step 3's own rule forbids until DeepSeek's switch-over (map step 6, where the engine's remains move
into models/ds4). So the largest part that deletes code is what was deleted: all four headers, with the engine taking
the shared tier everywhere - "if it needs one of them, it uses the shared tier too - never a second copy" holds.

## Tests run and their results (no card)

The plan's step 4 test scenarios, each against the tests that carry it (all CPU-only, run one at a time or under the
named ctest gate):

- **byte-for-byte the experts the RAM holds against the file** - ds4_store_test (ctest #152, Passed): every ask's
  slot bytes checked against the file's matrix at its page offset (`same()`), the reads buffered (this file system
  refuses O_DIRECT - the documented fallback exercised, the one-line note printed), the landing's page offsets
  (`test_landing`, `test_slot_follows_bytes`), and the card's give-back path byte-checked too (`test_put`: the bytes
  "as VRAM would give it back" put into a slot, `same()` against the file). The card side's policy - which expert is
  resident, the swaps, the give-way ranks - is the shared tier's experts_residency_test and experts_residency_sim_test
  (fake Mover; both Passed under ctest). The card side's bytes on a real card are a manager run owed (below).
- **give-way and take-back** - ds4_store_test: `test_lru`/`test_lfu` (which expert gives way, never a pinned or
  in-flight one), `test_shrink`/`test_shrink_sizes`/`test_evict_sizes` (chunks given back below floor, across sizes),
  `test_floor`/`test_floor_hold`/`test_floor_regiven` (the room kept for a late class, not given back at once);
  take-back via `test_put`/`test_put_shrunk` and the refills (`test_hold_refilled`, `test_release_refilled` - a slot
  refilled after its window released). ALL OK standalone; Passed under ctest.
- **a pack larger than RAM** - ds4_store_test: `test_capacity` (12 experts against a budget that fits 8 - the budget
  spent by those bytes, the two of each size that fit kept, the rest never made), `test_ram_room`, the floor family
  above (a store whose budget is below the pack keeps serving, giving way as it goes).
- **ctest** - top level, -j 6: **292/292 (100%)**, 138 s. (The first run was 280/292 with 12 Not Run - the twelve
  EXCLUDE_FROM_ALL test targets the default ninja does not build; built by name as the int-145-prep run did, the
  re-run is clean. 292 against the base's 291: step 1's ds4_settings_test.) The branch's own modules one at a time:
  ds4_settings_test 31 checks ok, ds4_store_test ALL OK, ds4_pool_test all passed (500 rounds standalone; 5000 under
  ctest, Passed), ds4_cpu_flow_test built in the CUDA build (tests ON) and run: **parity 0 of 20 windows differ, flow
  against steps bit for bit**.
- **CUDA build of saguaro-model + maya-ds4** - nvcc 13.1 (/usr/local/cuda-13.1/bin/nvcc), arch 75,
  MAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257, tests off, -j 6 nice: 221/221 steps, both programs linked
  (saguaro-ds4 is maya-ds4's OUTPUT_NAME), ds4_model.cu.o and ds4_kernels.cu.o compiled fresh; re-run after the final
  CMakeLists (the six-target include fix) - clean. The warnings it prints (weights.cpp:144's format, ds4_kernels.cu's
  unused-function notes) are all at lines and files this branch does not touch. The five changed test/bench targets
  (ds4_cpu_flow_test, ds4_cpu_bench, ds4_mx_bench, ds4_lane_bench, ds4_gguf_expert_bench) also build in that build
  with tests ON.
- **HIP syntax of the changed files** - tools/hip_syntax_check.py configured once (rocm-7.1-syntax toolchain,
  gfx1201, the same ggml pin); its one full sweep completed: 758 entries, 7 FAIL - all seven from this branch: 6x
  src/ds4/ds4_kernels.cu (the six test-target compiles - ds4_attention_layout_bench, ds4_gguf_test,
  ds4_index_score_tc, ds4_multi_attn_test, ds4_peer_allreduce_test, ds4_router_rows_test - lacked
  runtime/experts/include once the engine's header became the shared one's) and 1x tests/ds4_mx_bench.cpp (its `os::`
  came transitively from the old ds4_pool.hpp's include of ds4_os.hpp). Both fixed in step 2's commit (the six targets
  gained the include directory, in both of ds4_peer_allreduce_test's branches; mx_bench includes ds4_os.hpp
  directly). The changed files' entries re-run through the same database with -fsyntax-only: **13/13 rc 0** (7x
  ds4_kernels.cu incl. maya-ds4, ds4_model.cu, the five changed test files). The re-sweep was stopped after the
  configure, per the brief; the full sweep is left to the manager. The changed headers are reached through those TUs
  (ds4_model.hpp, ram_cache.hpp, worker_pool.hpp, exl3_lane.hpp, recent_picks.hpp). ds4_pool_test.cpp and
  ds4_store_test.cpp have no HIP part (not in the configure's database, MAYA_BUILD_TESTS=OFF for the CPU-only targets
  it does carry).
- **tools/check_env_ban.py** - rc 1 on the one site below, which is the base's, not this branch's.
  tools/gen_env_switch_table.py --check - rc 0.

## The one red that is the base's, not this branch's

`tools/gate/small_ram.py:677: SAGUARO_IK2_SLOT_DIR` - check_env_ban's rc 1. REPORT-int-145-prep documents it as the
base's own red with the evidence (the read present at fb32929e75, the pair absent from the base allowlist) and the
one-line fix; tools/gate/small_ram.py is not touched by this branch, and none of this branch's changes add an env read
in a scanned tree (models/ds4 is outside the scan; the four deleted headers read no environment; the engine's
ds4_model.cu env reads are the pre-existing ones, unchanged).

## Card runs still owed the manager

No card in this worktree; no GPU test binary, no engine, no nvidia-smi/rocm-smi load was run here.

- The map's step-1 card run: **the store's answers against the old engine's over the same pack** (the give-way's
  byte-check shape, DS4-ON-HOST.md:200-208), **then decode speed** - with --ssd-cache on through the family setting,
  the RAM store's held/given-way/guess counters against the old program's over one pack.
- The full HIP sweep (the 758-entry database) - this branch ran it once to completion (the 7 failures above, all
  fixed and re-verified on the changed files); a clean full sweep is owed.
- At the switch-over (map step 6): the card side's byte-check on a real card - the experts a card holds against the
  file - which here is policy-tested only (experts_residency_test, experts_residency_sim_test, fake Mover) beside the
  RAM side's byte-for-byte (ds4_store_test).

## Disclosures

- No GPU of any kind: every build and test above is CPU-only or syntax-only; the CUDA build compiles and links, no
  binary that touches a device was run; the HIP check is -fsyntax-only, no link, no device code run.
- Paths: everything inside the worktree except the brief's three exceptions - /opt/llm/saguaro/.venv/bin/python (the
  tools: check_env_ban, gen_env_switch_table), /usr/local/cuda-13.1/bin/nvcc, and the HIP configure's
  /data/llm/toolchains/rocm-7.1-syntax + /data/llm/toolchains/llama.cpp-3cf03257. (The early ad-hoc compiles and the
  syntax-check driver ran /usr/bin/python3 and the system g++ - system interpreters, not forbidden paths; every
  gate-named tool was re-run or confirmed under the venv python.)
- scratch/ for every log, build directory and driver script (scratch/build-cpu, scratch/build-cuda,
  scratch/hip-syntax, scratch/hip_changed.py, scratch/ctest_run*.log, scratch/cuda_build.log, scratch/hip_check*.log,
  scratch/env_ban*.log); no /tmp, no files outside the repo.
- No sub-agents; test modules run one at a time (the ctest gate excepted, as the plan names it); no `cd` out of the
  worktree, no `git stash`, no `pkill -f`/`pgrep -f` (the HIP sweep was stopped by its own PID); `git add` by named
  path only, never `-A`; one commit per step, no Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed.