# REVIEW-RESULT: ds4-tiers-145 - DeepSeek's experts on the shared tiers, its own store/pool/lane/picks headers deleted

verdict: MERGE-WITH-NITS

The diff (a13b49abf2..HEAD, the three step commits 4aea89cf64 / f5b64e3260 / 04748084ca and the report cc240549bc)
read against PLAN-ds4-tiers-145.md and REPORT-ds4-tiers-145.md, and every gate the plan names re-executed here
CPU-only with no GPU of any kind. No correctness bug found; every required plan item done on a commit; two nits,
neither blocking. The four engine headers are git rename-detected into the shared tier (R086/R088/R078/R069), so the
machinery moved rather than being rewritten: I diffed each deleted header against its new home line by line -
ram_cache.hpp (985 lines) keeps the store's every rule (the per-layer slot size classes and slot_layout, the
demand_q_/guess_q_ queues with promote/cancel_stale, victim()'s lru/lfu over unpinned non-loading slots, the floor_
/kept_for/ram_need give-back, the #1580 anon_free outside mu_), with the only real change being the seam: the store's
reads and chunk memory are now the caller's (Cfg::io's pread/pread_direct/open_unbuffered/pread_unbuffered/close and
Cfg::mem's alloc/release, ram_cache.hpp:87-101), the engine wiring them to ds4_os.hpp's handles and anonymous memory
(ds4_model.cu's init_store, the c.io/c.mem lambdas) and the test to the same os:: functions (ds4_store_test.cpp's
make_store). worker_pool.hpp keeps the Pool byte for byte (the one 64-bit ticket's CAS, the spin-then-sleep loop,
run()'s try_to_lock with its one log line) and makes IoQueue's file read the caller's (ReadFn/AdviseFn,
worker_pool.hpp:229-234); the engine's read lambda (ds4_model.cu:6166-6173) is the old loop's branch order verbatim -
the direct descriptor when the range is not all resident, else the buffered read landing at dst + (off % kAlign) -
and its advise lambda is the old share-count advice; the test pins the one contract the two halves share
(static_assert IoQueue::kAlign == os::kDirectAlign, ds4_pool_test.cpp:46, both 4096: ds4_os.hpp:82,
ram_cache.hpp:66, worker_pool.hpp:202). exl3_lane.hpp and recent_picks.hpp are the deleted headers' code with the
namespace changed and nothing else. The engine's remaining driver code in dm:14189-16113 (the cpu_experts_* drivers,
init_store's io/mem wiring, the IoQueue reader setup, the recent-picks feed) is kept under the plan's step-3 fallback,
and the report states the exact dependency: each of those calls the shared tier (exl3_experts / RamCache / IoQueue /
RecentPicks) and none is a second copy; deleting them would stop maya-ds4 running, which step 3's own rule forbids
until the switch-over. Nothing outside the worktree was read; serve/qfn_engine.py (the generated file) is not in the
diff and no other generated file changed (gen_env_switch_table --check rc 0).

## The gates, re-run here (all CPU-only, no GPU test binary, no engine, no nvidia-smi/rocm-smi load)

- **CUDA build of the changed targets** - the existing tests-ON configure (nvcc /usr/local/cuda-13.1/bin/nvcc, arch
  75, MAYA_GGML_DIR the toolchain pin /data/llm/toolchains/llama.cpp-3cf03257, Ninja, Release) reused; the changed
  sources' objects deleted first (maya-ds4's ds4_model.cu.o, ds4_kernels.cu.o, ds4_runtime.cpp.o and the five changed
  test/bench objects) so it is a fresh compile: `cmake --build -j6 nice` rc 0, 22 steps, maya-ds4 and all five changed
  test/bench targets linked, ds4_settings_test linked; saguaro-model then `ninja: no work to do` (nothing in its
  graph changed - this configure carries no DS4 objects, SAGUARO_HOST_DS4 off). The 8 warnings are all at lines this
  branch does not touch (ds4_kernels.cu's unused-function notes at 2616-5203 and the extern-init note at :108, the
  same ones the report and the int-145 build named). Log scratch/review/cuda_build.log.
- **ctest** - top level in the fully-built CPU configure (scratch/build-cpu, `ninja: no work to do` against HEAD):
  **292/292 (100%)**, rc 0, 208 s - the report's 292 against the base's 291 is step 1's ds4_settings_test. The first
  ctest I ran was in the tests-ON CUDA configure mid-build (362 Not Run/failed: its 1015-step default build was not
  complete) - not the plan's gate shape; the plan's ctest is the built tree, which is what 292/292 is. Log
  scratch/review/ctest_run2.log.
- **The branch's own modules one at a time** (the report's claims re-executed): ds4_settings_test 31 checks ok;
  ds4_pool_test 5000 rounds all passed (its two-threads-in-run() line is the #1421 path the test drives);
  ds4_store_test ALL OK (the O_DIRECT refusal on this file system handled by the documented fallback - the one-line
  note printed, the bytes the same); ds4_cpu_flow_test **parity: 0 of 200 windows differ** (flow against steps, bit
  for bit; this box's timing numbers show flow slower than steps - a shared CPU, the parity is the gate). Logs
  scratch/review/cpu_flow.log.
- **serve/test_ds4_host** (the port's translation cases): 23 tests OK, 2 skipped - the report's "23 OK, 2 skipped,
  no toy".
- **HIP syntax of the changed files** - the tool configured once fresh per the brief (tools/hip_syntax_check.py
  --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201; its
  full sweep stopped after the configure wrote the 758-entry database, by its own PID; the clean full sweep is the
  manager's), then the changed files' entries through that database with -fsyntax-only (my driver
  scratch/review/hip_changed.py, its own TMPDIR): **14/14 rc 0** - 7x src/ds4/ds4_kernels.cu (incl. maya-ds4's),
  src/ds4/ds4_model.cu, models/ds4/ds4_runtime.cpp (the entry the report's 13 did not count), and the five changed
  test/bench TUs. The changed headers have no entries of their own and are reached through those TUs
  (ds4_model.hpp via ds4_model.cu/ds4_kernels.cu, the four runtime/experts headers via the model and the five test
  TUs). tests/ds4_pool_test.cpp, tests/ds4_store_test.cpp and models/ds4/tests/ds4_settings_test.cpp have no entry
  in the database and no HIP part - CPU-only host tests - so they need no HIP check (said, per the brief).
- **tools/check_env_ban.py** - rc 1 on the one site tools/gate/small_ram.py:677 (SAGUARO_IK2_SLOT_DIR), which I
  verified is the base's: the read is present at a13b49abf2 and the file is not touched by this branch (git diff
  --name-empty). None of this branch's changes add an env read in a scanned tree (the new reads are
  models/ds4/ds4_settings.hpp's, outside the scan; the four deleted headers read no environment).
  tools/gen_env_switch_table.py --check rc 0. Logs scratch/review/env_ban.log, env_table.log.

## Findings by severity

None above nit. The two nits:

- **N1 (nit)** - models/ds4/ds4_settings.hpp:35-45: the new setting refuses an mmap_experts value that is not
  on/off/auto by name, while the old program's --mmap-experts took any other string as auto (ds4_main.cpp:5419-5421:
  `v == "on" ? 1 : v == "off" ? 0 : -1` - no refusal). The header's and report's "each value the old flag meant" and
  "a value the flag never took is refused here by name" hold for ssd_cache and ssd_policy (the old flag refused
  those, ds4_main.cpp:5422-5439) but for mmap_experts the new parse is stricter than the old flag. Not a correctness
  bug - refusing by name is the port's stated rule and the value is never dropped in silence - but it is a behaviour
  difference the old program would not have had, worth a line in the report or a one-word change ("auto" for anything
  else) if exact flag parity is wanted. The ds4_settings_test's refusal case for "yes" (ds4_settings_test.cpp:371-373)
  pins the new, stricter shape (ds4_settings_test.cpp:107-109).
- **N2 (nit)** - models/ds4/ds4_settings.hpp and models/ds4/tests/ds4_settings_test.cpp both end without a trailing
  newline (the int-145 review's N4 shape).

Checked and clean: behaviour with the feature OFF is unchanged - the store stays opt-in (Options::ssd_cache_gb
defaults 0.0, ds4_model.hpp:1035, and the engine's `store` stays null without a setting), expert_settings touches
nothing when no setting names it (ds4_settings_test's no-setting and defaults cases), the shared headers are new and
no other family calls any of them (the only references outside runtime/experts are the engine's own includes and
comments), the engine's prompt-path read logic is the old IoQueue loop's verbatim through the ReadFn seam, and the
Pool/IoQueue locking is unchanged (mu_ before q_mu_, done_mu_ and w_mu_ separate, the CAS ticket and its fences
byte-identical; the new pin_thread in worker_pool.hpp is ds4_os.hpp:687-696's, with an added Apple no-op). The test
changes are additive - I grepped every removed line of every changed test file for EXPECT/CHECK/assert: the only
removed assertion is serve/test_ds4_host.py's `assertIn("--ssd-cache", why)`, moved with its case to a flag still
refused (--cpu-threads), and the new translation test covers what the old case did not; nothing weakened. No
decision by a card's product name anywhere in the diff (D-069 clean). The report's line counts verify: src/ds4
63,438 (78 files) at the base -> 61,969 (74 files) at HEAD, -1,469.

## Plan conformance

| PLAN-ds4-tiers-145.md item | status |
|---|---|
| 1. The family asks its expert RAM through Placement::expert_ram_bytes; --ssd-cache / --mmap-experts become family settings with the same meaning | done - 4aea89cf64 (expert_ram_bytes was already the family's ask, ds4_pack.hpp:498, the grant reaching the engine at ds4_runtime.cpp's o.host_ram_bytes; the three flags translated by serve/families/ds4.py and read at bind() by models/ds4/ds4_settings.hpp, ds4_settings_test 31 checks; the one difference from the old flag's parse is N1, a nit) |
| 2. The store, the card's expert pool, the promotion and the CPU lane's excerpts go through the shared tier; what made the old engine fast goes INTO the shared part once, behind a switch off for the other families until measured | done - f5b64e3260 (the four shared headers in runtime/experts, every trick the report's table names, verified line against the deleted originals; all four new, no other family calls them, the store itself still opt-in per family) |
| 3. Delete ds4_store.hpp, ds4_pool.hpp, ds4_cpu_exl3.hpp, ds4_prefetch_recent.hpp and the engine's own fetch/pool code in the same commit; maya-ds4 must still build and run; if not in one piece, say so with the exact dependency and do the largest part that deletes code | done with the plan's own fallback - 04748084ca (the four headers deleted, -1,516 lines, nothing left including them; the map's dm:14189-16113 range kept with the exact dependency stated - the engine's drivers over the shared machinery, each calling exl3_experts / RamCache / IoQueue / RecentPicks, no second copy, deletion would stop maya-ds4 running which the step's rule forbids until the switch-over; maya-ds4 + saguaro-model build on the shared tier, re-run here) |
| 4. Tests: byte-for-byte the experts a card and the RAM hold against the file (fake cards), give-way and take-back, a pack larger than RAM; ctest, CUDA build of saguaro-model + maya-ds4, HIP syntax of the changed files, tools/check_env_ban.py | done - the three scenarios carried by ds4_store_test (same() byte-for-byte incl. the page offsets and the put path; the lru/lfu/shrink/evict/floor and put/refill families; test_capacity and the floor family) re-run here ALL OK; ctest 292/292; the CUDA build fresh-compiled and linked here rc 0; the HIP check 14/14 rc 0 here; check_env_ban rc 1 on the one base site, verified pre-existing. The card side's real-card runs are owed the manager (below), as the report discloses |
| One commit per step | done - 4aea89cf64 / f5b64e3260 / 04748084ca, plus the report commit cc240549bc |
| REPORT-ds4-tiers-145.md: old lines before/after, each trick and where it went, the card runs still owed | done - cc240549bc; the line counts verify (63,438 -> 61,969), each trick's table row checked against the code, the owed runs listed |

Nothing missing, nothing deferred. Pushing is the manager's job; the local branch carries every step.

## The card runs the manager still owes (restated, unrun here - no GPU)

- The map's step-1 card run: the store's answers against the old engine's over the same pack (the give-way's
  byte-check shape, DS4-ON-HOST.md:200-208), then decode speed - with --ssd-cache on through the family setting, the
  RAM store's held/given-way/guess counters against the old program's over one pack.
- A clean full HIP sweep (the 758-entry database): this branch ran it once to completion (the 7 failures, all fixed
  and re-verified on the changed files); the brief's configure-here-then-stop was honoured.
- At the switch-over (map step 6): the card side's byte-check on a real card - the experts a card holds against the
  file - policy-tested only here (experts_residency_test, experts_residency_sim_test, fake Mover).
- The six EXCLUDE_FROM_ALL GPU test programs (ds4_gguf_test, ds4_multi_attn_test, ds4_index_score_tc,
  ds4_router_rows_test, ds4_peer_allreduce_test, ds4_attention_layout_bench) need a card to run; their compiles of
  ds4_kernels.cu are in the HIP database's 7 entries, all rc 0 here.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md and the brief's D-069
checked instead.

Disclosure: REVIEW-RESULT.md is named in the shared git-dir's exclude (the standing pattern for this task's review
file); it is committed here by named path with -f past it, as the int-145 review committed it. No code edited, only
REVIEW-RESULT.md written; scratch/review/ for every log and the HIP driver; the HIP configure's fresh database under
scratch/hip-syntax (the tool's own folder, wiped and re-configured by it); relative paths only except the brief's
three exceptions (the venv python for the tools, nvcc 13.1, the HIP toolchain args); no cd out of the worktree, no
git stash, no pkill -f/pgrep -f (the HIP sweep stopped by its own PID); no sub-agents; the test modules one at a
time; no Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed.