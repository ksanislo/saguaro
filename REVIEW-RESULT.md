# REVIEW-RESULT: int-145-prep (the six 1.4.5 branches together)

MERGE-WITH-NITS

`git diff fb32929e75be034c3349ce9786f3cea731717831..HEAD` (40 files, +2031/-138: six `--no-ff` merges, two
integration fixes, the report) read against `PLAN-int-145-prep.md` and `REPORT-int-145-prep.md`, and re-run here
CPU-only with no GPU of any kind. No correctness bug found. Every off path is byte-identical term for term, the
two merge conflicts keep both sides' meaning, no lock is nested, no test assertion was weakened, and every gate
the plan names was re-executed in this worktree green - including the CUDA build of the changed targets and the
HIP syntax check of the changed files, which I ran myself rather than take on the report's word. The nits are
one undisclosed tools-suite red that the plan's own paper rule causes, the report's flake list not matching this
box, and four carried cosmetics.

## What I re-ran here (no card; every log under `scratch/`)

- **CUDA build of the changed targets** (`scratch/build-cuda`, the cache verified against the brief's flags:
  nvcc `/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`, `MAYA_GGML_DIR` the toolchain pin,
  `MAYA_BUILD_TESTS=OFF`). I deleted the six objects of the branch's own C/CUDA sources first, so this is a
  fresh compile of the change and not a relink: `ds4_model.cu`, `ling_kernels.cu`, `ling_model.cu`,
  `ds4_runtime.cpp`, `store.cpp`, `host_loop.cpp`. `nice -n 10 ninja -j 6 saguaro-model ling_model maya-ds4`:
  **rc 0**, 12 steps, `libling_model.a` and `saguaro-ds4` linked. **One warning, `runtime/conv/src/store.cpp:1441`
  unused parameter `r` in `points_fit`** - a function the diff does not touch (`git diff` over that file carries
  no `points_fit` line), so pre-existing. `scratch/review_cuda_build.log`.
- **HIP syntax check of the changed files** (`scratch/review_hip.log`, script `scratch/hip_check.py`). Through
  the one-time configure's 758-entry `compile_commands.json` (`scratch/hip-syntax/configure`, cache verified:
  `CMAKE_HIP_COMPILER` `/data/llm/toolchains/rocm-7.1-syntax/llvm/bin/clang++`, `MAYA_GGML_DIR`
  `llama.cpp-3cf03257`, `MAYA_BUILD_TESTS=OFF`), each entry's own recorded command with `-fsyntax-only` in place
  of its `-c`/`-o`. I resolved the include graph myself over the database's entries and the configure's own
  `-I`/`-isystem` roots, so a changed header is checked through every TU that reaches it: **50 TUs, 50 rc 0,
  0 errors**. All 19 changed C-family files are covered - the 6 with their own database entry, and the 13 headers
  (every one reached by some TU; the log names none unreached). The 8 changed test programs have no HIP part
  (`MAYA_BUILD_TESTS=OFF`, they are not in the database) - said so. The 668-file sweep was **not** run; the
  manager runs it once. The warnings in the log are all pre-existing and outside the diff (`device_api.hpp`,
  `pinned_ring.hpp`, `on_device.hpp`, the ROCm headers, and the `nodiscard`/unused set in `ds4_model.cu`,
  `ling_model.cu`, `ling_kernels.cu`, `ling_main.cu`); I checked each against the diff's line ranges - the new
  `route_db_publish_kernel` (`src/ling/ling_kernels.cu:2718-2743`) and the new doorbell blocks in
  `ling_model.cu` produced none.
- **Top-level CPU `ctest -j 6`** (`scratch/review_ctest.log`): **291/291 passed**, rc 0.
- **engines/qfn CPU `ctest -j 6`** (`scratch/review_ctest_qfn*.log`), three runs: 215/216 each time, the one
  failure `async_log_test` ("a stalled log reader costs the engine no waiting step") - which **passes alone in
  0.43 s** and whose whole tree (`engines/`) is **untouched base..HEAD** (0 files), so it cannot be a regression
  from this branch. Nit N2 below.
- **The branch's own test modules, one at a time**, all green: `ds4_read_yield_test` ok; `ds4_pack_test` 3392/0;
  `mm3_spec_test` 418/0 (the failing case A 1 / B 5, the paper chain valid, dev0 must 372124100 < dev1
  411755140); `qfn_spec_test` OK (the cut 5, not 24); `glimmer_place_test` 63/0 (A 5 / B 47);
  `nemochonk_place_test` 205/0 (A 5 / B 35); `glimmer_spec_test` 54/0; `nemochonk_model_place_fake_test` 1132/0;
  `store_test` ok; `store_stress_test` ok (5 seeds, **2 forks of a parked history** - the new path is exercised);
  `host_place_test` 376/0.
- **The Python modules the plan and report name**, one at a time, `TMPDIR` short inside the worktree:
  `serve.test_log_rotation` 14 OK; `serve.test_qfn_logctx` 11 OK; `serve.test_disk_stall_writes` 11 OK;
  `serve.test_restart_recovery` 7 OK (the integration fix's two `DeletedLogFolderRestart` cases);
  `tools.test_settings_doc` 5 OK; `tools.test_cfg7_completeness` 15 OK (the integration fix's pin);
  `tools.test_page_check` 13 OK alone; `tools.test_check_env_ban` 1 failure, the base's (below).
- **The serve suite, one module per process** (177 modules, `scratch/serve_results.txt`): **177/177 rc 0**.
  (Run as one process with `unittest discover` it shows a single failure,
  `serve.test_heap_trim.test_switch_on_starts_one_thread_and_logs_one_line` - a pre-existing test-isolation
  artifact, not this branch's: `start_heap_trim` is a process-wide singleton (`serve/server.py:11798-11812`),
  so any earlier module in the same process that calls `serve()`/`main()` sets it and the later assertion gets
  `None`. I reproduced it deterministically with two modules, `serve.test_card_hold serve.test_heap_trim`, and
  neither `serve/test_heap_trim.py` nor `start_heap_trim` is in the diff.)
- **The tools suite** (`tools/run_tests.py -j 4`, `scratch/review_tools.log`): 5529 run / 5430 ok / 96 skipped /
  **3 failed** - `test_page_check`, `test_check_env_ban`, `test_repo_tidy`. The report says 2; the third is N1.
- **`tools/check_env_ban.py`**: **rc 1**, one site, `tools/gate/small_ram.py:677` reading
  `SAGUARO_IK2_SLOT_DIR`. **Verified pre-existing at the base, as the report claims**: the read is present at
  `fb32929e75` (`git show fb32929e75:tools/gate/small_ram.py`), the pair is absent from the base's allowlist
  (0 `small_ram.py` lines), and `tools/gate/small_ram.py`, `tools/check_env_ban.py` and
  `tools/test_check_env_ban.py` are all unchanged base..HEAD while the only allowlist change is the doorbell line.
  Its companion `tools.test_check_env_ban.test_the_tree_passes_today` fails for the same one site.
- **`tools/gen_env_switch_table.py --check`**: **rc 0** (`scratch/review_switch_table.log`) - the generated
  `serve/env_switches.py` carries `SAGUARO_LING_DOORBELL` and is current.
- **`tools/gen_settings_doc.py --check`**: **rc 0**. The new `"log_max_mb"` row (`docs/SETTINGS.md:2725`) sits
  outside the generated table's markers (`docs/SETTINGS.md:2980-3099`), so it is a hand-written row, not a
  generated-file edit.

## Correctness, read term for term

- **The off paths are unchanged.** `app/model_host/host_plan.hpp:178` - `if (!p.grows)` is a no-op while
  `grows` is false, and `include/saguaro/model/model.hpp:134` defaults it false, so `device_kv_bytes_per_token`
  takes the old statement and `full`/`device_must_bytes` are untouched. `models/mm3/mm3_spec.hpp:170-179` - the
  off branch is `par * (double) ctx * (double) kv_layer_bytes(g)`, the old expression with `par` hoisted out of
  the loop; `kv_layer_bytes` (`models/mm3/mm3_spec.hpp:117-119`) is `kv_bytes + ix_dim*2`, and the on branch's
  index term `ix_dim*2*min(ctx, kIndexElasticCells)` is the same shape the old engine's `el_pos` split used.
  `models/ds4/ds4_pack.hpp:395-412` - `taken_at(ctx)` reproduces the old sum addend for addend in the same order
  (all `uint64_t`, so no association difference), `pick_of` is the old `files && BORROW && FLOW && vram > taken`
  condition verbatim, and with `give` false the new `if (give && !pick.lends)` never fires.
  `src/ling/ling_model.cu` - every new statement sits behind `doorbell_` (0 by default,
  `src/ling/ling_model.hpp:726`), and each `doorbell_ == 0` arm is the old code verbatim; both `ffn_moe_decode`
  and `ffn_moe_decode_win` return before the doorbell block when `!use_lane` (`src/ling/ling_model.cu:4275`,
  `:6743`), so `doorbell_wait` is never called where no publish ran. `runtime/sched/src/host_loop.cpp:784-799` -
  the lambda's guard is the exact De Morgan negation of the old inline `if` (I checked all five terms, including
  `fed.size() <= mt.reuse` for `!(fed.size() > mt.reuse)`). `runtime/conv/src/store.cpp:1476-1478` - `parked` is
  false for every record the old code accepted (tier device), so `a = r.views[i]` as before.
- **The read's give-way cannot report a cancel.** `src/ds4/ds4_read_yield.hpp:22` `takes()` holds a yield until
  `started >= 0` and never holds a Stop; `halt_at` (`:25`) is `min(started+1, chunks)` and `halt_seen` is bounded
  by the run's chunk count (it is only raised to a `k` that `chunk_go` accepted, `src/ds4/ds4_model.cu:1390-1394`,
  and `chunk_go` refuses `k >= halt_k`), so `started + 1` cannot overflow `INT_MAX`; `tokens_read` (`:29`) returns
  `n` when `k` is out of range, matching the old `halt_k < (int) run.T.size() ? ... : n` at
  `src/ds4/ds4_model.cu:25864`. `halt_seen` is now read under `halt_mu` (`:25759`), the mutex `chunk_go` writes
  it under. The wiring is race-free by construction: `p.read_yield` is set and cleared inside `prefill`'s
  `engine_mu` section (`models/ds4/ds4_runtime.cpp:357,367,371`) on the thread that also runs the engine's wait
  loop, so the pointer is never read across threads.
- **The two conflicts keep both sides.** `models/ds4/ds4_runtime.hpp:43-48`: HEAD's "left out on purpose" comment
  is replaced by the branch's wiring note - the omission note described the state the branch removes, so the two
  rules do not contradict. `runtime/sched/src/host_loop.cpp:781-804`: HEAD's return-save2-144 rule is folded into
  the branch's `copied()` lambda with HEAD's guard verbatim and HEAD's comment moved inside, HEAD's inline block
  folded away, and **both call sites kept** (`:804` for a parked host-tier record, `:824` after
  `take_over`/`create`). I checked the double call: after a successful fork `mt.from_ckpt = false`, so the second
  call's guard returns at once and no record is forked twice; after a failed fork the record goes through
  `make_resident` and the second call forks from the device views, the old path.
- **Locks: no nested acquire of a non-reentrant lock.** `serve/logctx.py`'s `RotatingLog` uses one
  `threading.Lock`. `write` (`:231`) holds it and calls `_rotate`/`_open`, neither of which takes it; `reopen`
  (`:253`) takes it and calls `_open`. `open_log` (`:287`) holds `_REGISTRY_LOCK` across `cur.reopen()` - the
  reverse order never happens (no `RotatingLog` method calls `open_log`), so there is no cycle. `StampedLog.write`
  (`:119`) holds its own lock across `RotatingLog.write` - one direction only. `copy_lines`/`copy_bytes` call
  `write` then `flush` as two acquisitions, not nested.
- **Threads and stdout.** Every pump (`serve/qfn_engine.py:1599`, `serve/server.py:2025,3431`,
  `serve/model_host.py:356`) writes through the one shared handle under its lock, so a move happens between whole
  writes and no line is torn or lost; `serve/server.py:12696-12700` puts the tee's per-line flush back (the
  handle is no longer `buffering=1`). The engine's and the encoder's stderr go through a pipe into that handle
  rather than an inherited descriptor of the moved file, which is the only way the check mode's byte-identity
  gate and the `.log.1` replacement can mean anything.
- **A generated file changed only through its source.** `serve/env_switches.py` is generated by
  `tools/gen_env_switch_table.py` and `--check` is rc 0. `serve/qfn_engine.py` is edited directly (its generator
  is gone). `docs/SETTINGS.md`'s new row is outside the generated markers and `gen_settings_doc.py --check` is
  rc 0.
- **The tests really exercise the change, and none was weakened.** Every branch adds its own: the new
  `serve/test_log_rotation.py` (14, including a real `Popen` vision encoder across two moves),
  `models/mm3/tests/mm3_spec_test.cpp:925` (`test_index_grows`, the figures pinned at 16/24 GiB x 1/2 chats
  x 131072/65536/1048576, the growth past the load's cells, and the give-way's bounds),
  `models/qfn/tests/qfn_spec_test.cpp:60,84`, `models/glimmer/tests/glm_place_test.cpp:316,352`,
  `models/nemochonk/tests/place_test.cpp:442,525`, `runtime/conv/tests/store_test.cpp:1072` (`parked_fork`:
  the allocation-refusal loop, the failed copy, the slid and the pinned refusals),
  `runtime/conv/tests/store_stress_test.cpp:493-499` and `tests/ds4_read_yield_test.cpp` (the property loop over
  every chunk count and every `started`). I grepped every removed line of every test file in the diff for a
  `CHECK`/`assert`/`check(`: **none** - the test changes are additive.
- **No paths outside the repo, no secrets.** No absolute path appears in any added line of the diff.
- **D-069 clean.** "Tesla T4" appears only as a test fixture's card label
  (`models/glimmer/tests/glm_place_test.cpp:316,627`, `models/nemochonk/tests/place_test.cpp:439,1168-1169`);
  every decision reads `vram_bytes`/`vram_free_bytes` through `exec::plan_room_bytes`
  (`runtime/exec/include/saguaro/exec/facts.hpp:42`). `src/ling/ling_kernels.cu:2727`'s second fence is
  keyed on `__HIPCC__`, the compiler, not on a product.

## Plan conformance

Every numbered item `PLAN-int-145-prep.md` requires (the plan is one paragraph; its items are numbered below as
the report's own table numbers them), each marked done with the commit that carries it:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Base `saguaro/q1-int-144`, no card, becomes 1.4.5's base, nothing into 1.4.4 | done - base `fb32929e75` is the first merge's first parent; no card of any kind used (no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load in this review or the report's) |
| 2 | Merge one after the other, `git merge --no-ff`, plain words + `Merges <job>.` | done - `23f2b0adb1`, `4d1d798906`, `d94749abb2`, `1f533fcedd`, `55db78db21`, `c30be35f32`; I checked each has two parents and a message ending `Merges saguaro/q1-<job>.`, in the plan's order |
| 3 | The six named branches, NOT `ling-residency-144` | done - `git merge-base --is-ancestor` says all six are ancestors of HEAD and `saguaro/q1-ling-residency-144` is not |
| 4 | `REPORT-`/`REVIEW-RESULT`/`BLOCKED`/`FIX-REPORT` files do not go in | done for the merged branches' papers - `git ls-files` carries no `REVIEW-RESULT*`, `FIX-REPORT*` or branch `REPORT-*`; the one task file tracked is this integration's own report, which the plan's last line requires (nit N1) |
| 5 | Conflict: keep both sides' meaning; rules contradict -> abort, say so, go on | done - two conflicts (`models/ds4/ds4_runtime.hpp`, `runtime/sched/src/host_loop.cpp`), both settled keeping both sides, no contradiction, no abort; I re-read both resolutions above |
| 6 | After each merge: the CPU build and the tests of what it touches | done - the report lists them per merge (`REPORT:71-75`); I cannot re-run a past tree state without moving the worktree, but the final tree is green on every one of those modules (above) |
| 7 | At the end: all CPU tests | done - top `ctest` 291/291, engines/qfn 215/216 (the one failure untouched by the diff and green alone), the tools suite, the serve suite 177/177 one module per process |
| 8 | At the end: a CUDA build of `saguaro-model` | done - re-run here, rc 0, the changed targets' objects rebuilt fresh, the one warning pre-existing outside the diff |
| 9 | At the end: the HIP syntax check of the changed files | done - re-run here, 50/50 rc 0 for gfx1201 through the database's own commands, every changed header reached; the full sweep left to the manager |
| 10 | At the end: `tools/check_env_ban.py` | done - run; rc 1 on one site, verified pre-existing at the base with the evidence above |
| 11 | At the end: `tools/gen_env_switch_table.py --check` | done - rc 0 |
| 12 | New switches stay off | done - `SAGUARO_LING_DOORBELL` defaults 0 (`src/ling/ling_model.hpp:726`, `src/ling/ling_model.cu:1238-1239`), `SAGUARO_MM3_INDEX_GROWS` defaults off (`models/mm3/mm3_spec.hpp:158-161`), `SAGUARO_DS4_HOST_GIVE_WAY` defaults off (`models/ds4/ds4_pack.hpp:343-346`) |
| 13 | `REPORT-int-145-prep.md`: a line per branch and the card runs each still owes | done - `REPORT:20-30` (the table), `REPORT:129-162` (the six branches' card runs) |

Nothing missing, nothing deferred by the coder.

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified - `ls` fails); `ref/RULES.md`
checked instead: its 12-28 addition (a new `SAGUARO_*` read allowlisted, the switch table regenerated, a
`docs/SETTINGS.md` row where `serve/` reads it) - the doorbell pair is at
`config/env_reads_allow.txt:2222`, `gen_env_switch_table.py --check` rc 0, and `serve/` reads no new setting
(`log_max_mb` is a config key with a hand-written `docs/SETTINGS.md:2725` row, `tools.test_settings_doc` 5 OK);
the 12-28 addition that a test removes every folder and file it makes - `serve/test_log_rotation.py:25,143,220,259`
register `shutil.rmtree` cleanups; and the brief's D-069 (no decision by a card's product name), clean above.
`tools/review_lint.py` run on this file: OK.

## Nits (none blocking)

- **N1 - `tools/test_repo_tidy.py` is red at the tip, and the report does not say so.** The test's regex
  (`tools/test_repo_tidy.py:12`) matches any tracked `REPORT-*.md`, and `REPORT-int-145-prep.md` is tracked
  (commit `00e54a3b20`, named-path `-f` past the shared exclude). `ref/RULES.md`'s 12-28 addition says task
  papers are "never committed into the branch's tree", while the plan's last line requires this report - the two
  collide, and the house answer is the manager's product merge dropping it, which restores the test. Every prior
  integration disclosed exactly this (int-141d `73644d33b5`, int-141f `32d372ba8f`, int-141h `9cff08c4e2`); this
  report says only "the standing pattern" (`REPORT:10-11`) and its tools-suite line counts 2 failed
  (`REPORT:83-85`) where the tip has 3. **Not FIX-FIRST**: the plan requires the report, nothing is missing or
  deferred, and the red is the plan's own paper rule meeting `repo_tidy` - the manager's call at the merge, but
  it should have been named.
- **N2 - the report's qfn flake list does not match this box.** `REPORT:81-82` names `pool_tasks_test` and
  `platform_numa_test`. My three full `-j 6` runs failed `async_log_test` instead (each time; it passes alone in
  0.43 s) and `pool_tasks_test` passed in 207 s. `engines/` is untouched base..HEAD, so it is not a regression
  from this branch, and int-141a's report already names it as a known timing flake - but the list the manager
  was told to expect is not the one this box shows.
- **N3 - `test_page_check`'s stated cause is not what I reproduced.** `REPORT:125-127` blames the deep worktree
  `TMPDIR` against chromium's 107-char `sun_path`. I ran the whole tools suite with the report's own short
  `TMPDIR=scratch/t` and it still failed under `-j 4`; it passes 13/13 alone. Environmental either way (a
  load/timing abort, `chromium exited -6`), but the diagnosis in the report is not the one this box gives.
- **N4 - two new files end without a trailing newline**: `src/ds4/ds4_read_yield.hpp` (the report discloses it)
  and `serve/test_log_rotation.py`. (`runtime/conv/tests/store_stress_test.cpp`'s missing newline is pre-existing
  at the base, not new.)
- **N5 - `models/glimmer/glm_place.hpp:326`** still says "a row's fixed cut still wins" where `GlmLayoutRow`
  carries no cut - the split-free-room review's own nit, carried unchanged through the merge.
- **N6 - `runtime/sched/src/host_loop.cpp:804`** calls `store_.settle()` for a host-tier record and, when
  `copied()` did not fork, the block at `:805-806` calls `store_.settle()` again. Harmless (settle parks idle
  conversations and is idempotent in effect) but it is a second room-making pass over the same record.
- **N7 - `models/ds4/ds4_runtime.cpp:367-371`**: `p.read_yield` is not cleared if `engine.feed()` throws, leaving
  a dangling pointer in `Impl`. The only reader is `src/ds4/ds4_model.cu:25752`'s wait loop inside `feed()`, and
  every `prefill()` sets the pointer before feeding, so the stale value is never read - a `try`/`finally` would
  close it.
- **N8 - the report's "Rules checked" line overstates ref/RULES.md 7** (`REPORT:65-67`, "every change behind an
  OFF switch"). Three of the six merged branches land with no OFF switch: log-size-145's cap defaults to 100 MiB
  (the report discloses the tension and the plan's default at `REPORT:168-170`), and split-free-room-145's
  `exec::plan_room_bytes` and mac-parked-fork-145's parked fork have none at all. Each branch's own scope was
  ruled on by its own review and the plan names these six to merge, so this is not the integrator's to fix -
  recorded so the manager sees the claim is not literally true of the merged set.

## The card runs the manager still owes (none run here)

Restated from `REPORT:129-162`, unrun in this review - no GPU test binary, no engine start, no `nvidia-smi` or
`rocm-smi` load:

1. **log-size-145** - a busy host holds the log at or near 100 MB plus one line; `<name>.log.1` appears on a move
   and holds whole lines; the engine is never restarted by a move; the Monitor's figures and `/health`'s load
   progress keep moving across a move; `"log_max_mb": 0` leaves the log unlimited. Plus the manager's soak.
2. **split-free-room-145** - (a) the failing case on a real multi-card box with a desktop riding one card, per
   family (`mm3`/`qfn`/`glimmer`/`nemochonk`): `--plan` over the real topology gives A the smaller, free-priced
   share and the load the totals' 50/50 refused now loads; (b) a homogeneous box: the split unchanged and decode
   bit-identical; (c) the per-card check passes where the totals' split said SHORT, per family.
3. **mm3-index-elastic-145** - (1) `SAGUARO_MM3_INDEX_GROWS=1` against the switch off: the load line and placement
   note say it, `--plan` shows the card figure lower by the index's whole-context share (1.875 GiB at 1 chat /
   131072) and the experts' room higher by it, a grown chat never meets a full card, its greedy tokens match the
   reference within its spread, no CUDA error; (2) the full context beside the experts at the floor with a second
   chat: the plan is valid with the index out of the guarantee, both chats answer as they grow, and where the card
   cannot hold it the growth fails by name. The manager grades whether the 1.875 GiB a chat frees keeps the experts
   the room the old elastic index (`el_pos`) would have.
4. **ds4-read-yield-145** - five card tests under `SAGUARO_DS4_HOST_GIVE_WAY`: the yield inside a read
   (`--chunk 16384` against an 8192 engine chunk - the precondition that makes 1-2 bite), several cards, the
   give-way's chunk at 1M with 2 chats, the grown chats beside a lent chunk, and the switch off byte-identical.
5. **mac-parked-fork-145** - the branch carries no report and states no card runs; smoke-test that a parked chat
   restored onto a card comes back whole and first as before (the history stays parked, one copy less in RAM),
   with a kept host tier, windowed or pinned.
6. **ling-doorbell-144** - the three ordered runs: (a) base with `SAGUARO_LING_STEP_PROFILE=1`, (b)
   `SAGUARO_LING_DOORBELL=1` with the profile, (c) `SAGUARO_LING_DOORBELL=2` with the profile - (c) clean is the
   byte-identity gate, (b) vs (a) the `wait` measurement. Plus the family's eight GPU test modules, unset and
   with `SAGUARO_LING_DOORBELL=1`: `ling_unit_test`, `ling_capture_test`, `ling_kernels_test`,
   `ling_mixed_gu_test`, `ling_mv_heads_parity_test`, `ling_mv_heads_test`, `ling_yarn_test`,
   `ling_gu_clamp_test`.
7. **The full HIP sweep** - the 668-file `tools/hip_syntax_check.py` run, which the plan leaves to the integration
   and which this review deliberately did not run (only the branch's changed files and the TUs reaching them).

## Disclosures

- I wrote and committed `REVIEW-RESULT.md` only (named-path `-f` past the shared git-dir exclude, the standing
  pattern); no code, no test and no plan/report file was edited. `scratch/` holds every log and the two scripts
  I wrote (`scratch/hip_check.py`, `scratch/run_serve.sh`).
- Relative paths only throughout; the only absolute paths are the ones the brief names (the ROCm and llama.cpp
  toolchains, as the configure's own arguments) and the sanctioned `/opt/llm/saguaro/.venv/bin/python`. No `cd`
  out of the worktree, no `git stash`, no `pkill -f`/`pgrep -f`, no sub-agents, no questions asked.
- Test modules run one at a time, as instructed. The two suite-wide runs (`ctest -j 6`, `tools/run_tests.py -j 4`)
  are the plan's own "all CPU tests" gate; the serve suite I ran one module per process rather than as one
  `unittest discover`, because one process turns the pre-existing `test_heap_trim` singleton artifact into a
  false red (shown above).
- I deleted six object files under `scratch/build-cuda` before rebuilding, so the CUDA result is a fresh compile
  of the branch's own sources and not a relink of the coder's objects.
- No GPU of any kind was used at any point.