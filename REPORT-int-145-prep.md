# REPORT-int-145-prep: the reviewed 1.4.5 branches together on one branch

Branch `saguaro/q1-int-145-prep`, base `fb32929e75` (tip of `saguaro/q1-int-144`). No card of any kind was
used: no GPU test binary, no engine start, no `nvidia-smi`/`rocm-smi` load. Every build, test and log is
under `./scratch/`; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents;
nothing pushed. This branch becomes 1.4.5's base; nothing here goes into 1.4.4.

Eight commits on the base: six merges (one per branch, `--no-ff`, plain words + `Merges <job>.`) and two
integration fixes for reds the merges themselves introduced. The branches' papers (`REPORT-*`,
`REVIEW-RESULT.md`, `FIX-REPORT.md`) were dropped from every merge per the plan (they stay in each branch's
own history); this report is committed named-path `-f` past the shared git-dir exclude, the standing pattern.

Verdict: MERGE-WITH-NITS - all six branches merged, every plan item done (the table under Plan conformance),
the two merge-introduced reds fixed and green; the nits are the pre-existing base `check_env_ban` red
(reported with evidence, not fixed, a one-line fix available) and the branches' own open questions (cosmetic
or follow-up). Nothing blocking, nothing deferred.

## A line per branch

| # | Branch | Merge | Conflict and how settled | Left out and why |
|---|--------|-------|--------------------------|------------------|
| 1 | `q1-log-size-145` | `23f2b0adb1` | none (clean; `serve/server.py` auto-merged) | papers dropped per plan |
| 2 | `q1-split-free-room-145` | `4d1d798906` | none (clean) | papers dropped per plan |
| 3 | `q1-mm3-index-elastic-145` | `d94749abb2` | none (clean; `mm3_spec.hpp`/`mm3_spec_test.cpp` auto-merged with split-free-room) | papers dropped per plan |
| 4 | `q1-ds4-read-yield-145` | `1f533fcedd` | `models/ds4/ds4_runtime.hpp`, comment only: HEAD said the `ReadCtx::yield` wiring was deliberately omitted, the branch implements exactly that follow-up. Branch comment kept; the two rules do not contradict (HEAD's omission note predates the branch that removes the omission). | papers dropped per plan |
| 5 | `q1-mac-parked-fork-145` | `55db78db21` | `runtime/sched/src/host_loop.cpp`: the branch refactored the fork site into a `copied()` lambda (pre-return-save2 conditions) and added an early call for a parked host-tier record; HEAD's return-save2-144 rewrote the same rule inline. Settled by folding HEAD's rule into the lambda: guard is now HEAD's (`!mt.rec \|\| !mt.from_ckpt \|\| rec->fed.size() <= mt.reuse \|\| conv::record_followable(*rec, mt.reuse) \|\| (r.req.hint && rec->hint == r.req.hint)`), HEAD's comment moved inside the lambda, HEAD's inline block folded away, both call sites kept (the early parked fork and the call after `take_over`/`create`). Both sides' meaning kept; no rule contradiction. | papers dropped per plan (the branch carries none) |
| 6 | `q1-ling-doorbell-144` | `c30be35f32` | none (clean; `SAGUARO_LING_DOORBELL` in `config/env_reads_allow.txt:2222` and `serve/env_switches.py:1393`) | papers dropped per plan |

`q1-ling-residency-144` was **not** merged, per the plan (line 4: "NOT ling-residency-144"). No branch was
left out for any other reason; all six named branches merged whole.

## Integration fixes (merge-introduced reds, fixed here)

- `dd3613849b` `tools/test_cfg7_completeness.py:419` - added `"log_max_mb": X(DESC),` to
  `KEY_PINS["serve/server.py"]`. log-size-145 grew a new read in `serve/server.py`; the branch's own
  verification never ran the completeness scan, the tools suite did, and both its reds were this one unlisted
  read. Cleared both cfg7 reds.
- `d4f13ac29e` `serve/logctx.py` - new `RotatingLog.reopen()` and an `open_log` cache-hit branch
  (`if not os.path.exists(key): cur.reopen()`). log-size-145's one-handle-per-path registry outlived #2334's
  deleted-folder restart, so the restart's `os.path.getsize(log)` failed (`serve/qfn_engine.py:1558`,
  `serve/server.py:2014`) and `serve/test_restart_recovery.py`'s two `DeletedLogFolderRestart` cases went red.
  The fix keeps both sides: #2334's folder comes back, log-size-145's one-handle-per-path and its counted-once
  cap. Cleared the serve suite's one red.

## Plan conformance

Every numbered item the plan (`PLAN-int-145-prep.md`) requires, each marked done with its commit:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Base `saguaro/q1-int-144`, no card, becomes 1.4.5's base, nothing into 1.4.4 | done (base `fb32929e75`; no card of any kind used) |
| 2 | Merge one after the other, `git merge --no-ff`, plain words + `Merges <job>.` | done (`23f2b0adb1`, `4d1d798906`, `d94749abb2`, `1f533fcedd`, `55db78db21`, `c30be35f32`) |
| 3 | The six named branches, NOT `ling-residency-144` | done (all six merged; `ling-residency-144` not merged) |
| 4 | `REPORT-`/`REVIEW-RESULT`/`BLOCKED`/`FIX-REPORT` files do not go in | done (papers dropped from every merge, kept in each branch's history) |
| 5 | Conflict: keep both sides' meaning; rules contradict → abort, say so, go on | done (two conflicts settled by keeping both sides' meaning; no contradiction, no abort) |
| 6 | After each merge: the CPU build and the tests of what it touches | done (per-merge builds and tests under Tests below) |
| 7 | At the end: all CPU tests | done (top `ctest` 291/291, qfn 216, tools suite, serve 177/177) |
| 8 | At the end: a CUDA build of `saguaro-model` | done (rc 0, zero warnings in any touched file) |
| 9 | At the end: the HIP syntax check of the changed files | done (50 of 50 clean, gfx1201) |
| 10 | At the end: `tools/check_env_ban.py` | done (run; rc 1 on a pre-existing base site, reported with evidence) |
| 11 | At the end: `tools/gen_env_switch_table.py --check` | done (rc 0) |
| 12 | New switches stay off | done (`SAGUARO_LING_DOORBELL` default 0, `SAGUARO_MM3_INDEX_GROWS` default off) |
| 13 | `REPORT-int-145-prep.md`: a line per branch and the card runs each still owes | done (this report) |

Rules checked: `ref/RULES.md` - 7 (every change behind an OFF switch), 12-28 (env reads, allowlist, switch
table), D-069 (no decision by a card's product name); no card used, no path outside the repo, no secrets, no
`git add -A`, nothing pushed.

## Tests run and their results (no card)

Per-merge, the CPU build and the tests of what each merge touched: `serve.test_log_rotation` 14,
`serve.test_qfn_logctx` 11, `serve.test_disk_stall_writes` 11, `tools.test_settings_doc` 5; `mm3_spec_test`
418/0, `qfn_spec_test` OK, `glimmer_place_test` 63/0, `nemochonk_place_test` 205/0, `glimmer_spec_test` 54/0,
`nemochonk_model_place_fake_test` pass, `store_test`, `host_place_test`, `store_stress_test`,
`ds4_read_yield_test`, `ds4_pack_test` 3392/0. All green at their merge.

Final gate, all CPU:

- Full CPU build: 695/695, rc 0.
- Top-level `ctest -j 6`: **291/291** (after building the `EXCLUDE_FROM_ALL` test targets).
- Engines/qfn CPU build: 523 targets, rc 0; `ctest` 216 tests. `pool_tasks_test` and `platform_numa_test`
  fail under `-j 6` and pass alone - the known load flakes, not regressions.
- Tools suite (`tools/run_tests.py -j 4`): 5529 run / 5431 ok / 96 skipped / **2 failed** - `test_page_check`
  and `test_check_env_ban`, both below. The runner's `EXPECTED 5536, GOT 5529` is its documented
  discovery-vs-per-module-loader artifact, stable across runs, no crashed module.
- Serve suite: **177/177** modules (after the logctx fix).
- CUDA build (`scratch/build-cuda`, nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DMAYA_GGML_DIR=.../llama.cpp-3cf03257`, `nice -n 10 ninja -j 6 saguaro-model ling_model maya-ds4`):
  rc 0, 239 targets, **zero warnings in any merge-touched file** (the 57 warning lines are all in unchanged
  files: `exl3.cu`, `weights.cpp`, `glm_fast.cu`, `ds4_kernels.cu`, `hy4_kernels.cu`, `glm_ffn.cu`,
  `moe_*`, `engine_server.cpp`, `store.cpp:1441`).
- HIP syntax check of the changed files (`scratch/hip-syntax`, rocm-7.1-syntax, gfx1201, through the
  one-time configure's 758-entry `compile_commands.json`): **50 of 50 clean** - the 6 changed sources that
  are database entries directly, plus 44 exposure TUs reached by an include-closure trace for the changed
  headers. The 28 changed C-family files break down as 6 direct + 14 headers (no independent HIP part; checked
  through the exposure TUs that include them) + 8 CPU test programs (no HIP part - the configure runs
  `MAYA_BUILD_TESTS=OFF`). The full 668-file sweep was deliberately **not** run; the manager runs it once.
- `tools/gen_env_switch_table.py --check`: **rc 0** (the generated `serve/env_switches.py` is current).
- `tools/check_env_ban.py`: **rc 1**, one site, pre-existing at base - see below.

New switches stay off: `SAGUARO_LING_DOORBELL` defaults to 0 (`src/ling/ling_model.hpp:726`, `doorbell_ = 0`);
`SAGUARO_MM3_INDEX_GROWS` defaults off (a family development switch read in `models/mm3`, which the ban check
does not scan, consistent with the family's existing `SAGUARO_MM3_STAGES`/`SAGUARO_MM3_DEV_LOGITS`).

## The one red that is the base's, not these merges'

`tools/check_env_ban.py` exits 1 on a single site: `tools/gate/small_ram.py:677` reads
`SAGUARO_IK2_SLOT_DIR` via `env.get(...)`, and the pair is absent from `config/env_reads_allow.txt`.

It is pre-existing at the base, not introduced here. Evidence: the read is present at `fb32929e75`; the pair
is absent at `fb32929e75`; `tools/gate/small_ram.py`, `tools/check_env_ban.py` and
`tools/test_check_env_ban.py` are all unchanged base→HEAD; and the only allowlist change base→HEAD is the
doorbell line (merge 6). The base's own report (`REPORT-gate-small-ram-144.md:136`) claimed "No new
`SAGUARO_*` setting read (nothing to allowlist)", which the tool contradicts.

**Decision: reported, not fixed.** The house pattern (int-141f, int-141h) is that an integrator fixes
merge-introduced reds and reports base/environmental ones; keeping this branch to exactly the six reviewed
branches plus the two merge-introduced fixes keeps 1.4.5's base bisectable to a single branch. If the manager
wants it fixed here, the fix is one sorted line - `tools/gate/small_ram.py<TAB>SAGUARO_IK2_SLOT_DIR` in
`config/env_reads_allow.txt`, between the `tools/gate/run.py` and `tools/gate/test_gate_run.py` lines - then
re-run `check_env_ban.py`, `gen_env_switch_table.py --check`, `serve.test_legacy_env_warn` and
`tools.test_settings_doc` (RULES 12-28). `small_ram.py` is under `tools/`, not `serve/` or `saguaro.py`, so
no `docs/SETTINGS.md` row is owed.

The other tools-suite failure, `test_page_check`, is environmental: chromium aborts on the kernel's 107-char
`sun_path` cap when the suite's deep worktree `TMPDIR` is used inside the pool worker's temp dirs; it passes
13/13 alone with a short `TMPDIR` (`scratch/t`). Not a code red.

## Card runs each branch still owes the manager

1. **log-size-145** - on a busy host the log stays at or near 100 MB plus one line; `<name>.log.1` appears on
   a move and holds whole lines (no torn first/last); the engine is never restarted by a move (no second
   "engine started", requests stream through); the Monitor's figures and `/health`'s load progress keep moving
   across a move; `"log_max_mb": 0` leaves the log unlimited as today. Plus the manager's soak.
2. **split-free-room-145** - (a) the failing case on a real box: a multi-card machine with a desktop riding one
   card (A 16 total / 2 free beside B 16/16), each family (`mm3`/`qfn`/`glimmer`/`nemochonk`): `--plan` over
   the real topology shows the split giving A the smaller, free-priced share, and the load the totals' 50/50
   refused now loads; (b) a homogeneous box: the split is unchanged and decode is bit-identical; (c) the
   per-card check (`card_demand` over the free room) passes where the totals' split said SHORT, for each family.
3. **mm3-index-elastic-145** - (1) `SAGUARO_MM3_INDEX_GROWS=1` elastic on vs the switch off (reference): the
   load line and placement note say it, `--plan` shows the card figure lower by the index's whole-context share
   (1.875 GiB at 1 chat / 131072) and the experts' room higher by it, a chat grown toward the context never
   meets a full card (give-way lines, experts come back at a quiet point), the grown chat's greedy tokens match
   the reference within its spread, no CUDA error; (2) the full context beside the experts at the floor with a
   second chat: the plan is valid with the index out of the guarantee, both chats answer as they grow, and
   where the card cannot hold the whole-context index beside the experts at their floor the growth fails by
   name rather than hanging or corrupting. The manager grades whether the 1.875 GiB a chat frees keeps the
   experts the room the old engine's elastic index (`el_pos`) would have.
4. **ds4-read-yield-145** - five card tests under the switch's real name `SAGUARO_DS4_HOST_GIVE_WAY`: (1) the
   yield inside a read (`--chunk 16384` against an 8192 engine chunk), (2) several cards, (3) the give-way's
   chunk at 1M with 2 chats, (4) the grown chats beside a lent chunk, (5) the switch off byte-identical.
   Test 1's longer `--chunk` is the precondition that makes tests 1-2 bite.
5. **mac-parked-fork-145** - the branch states no card runs (it carries no report). The change is in the store
   and the host fork path; the manager should smoke-test that a parked chat restored onto a card comes back
   whole and first as before (the history stays parked and one copy less in RAM), with a kept host tier,
   windowed or pinned.
6. **ling-doorbell-144** - the three ordered card runs: (a) base with `SAGUARO_LING_STEP_PROFILE=1`,
   (b) `SAGUARO_LING_DOORBELL=1` with the profile, (c) `SAGUARO_LING_DOORBELL=2` with the profile - (c) clean
   is the byte-identity gate, (b) vs (a) is the `wait` measurement. Plus the family's eight GPU test modules,
   unset and with `SAGUARO_LING_DOORBELL=1`: `ling_unit_test`, `ling_capture_test`, `ling_kernels_test`,
   `ling_mixed_gu_test`, `ling_mv_heads_parity_test`, `ling_mv_heads_test`, `ling_yarn_test`,
   `ling_gu_clamp_test`.

## Open questions (carried from the branches, none blocking)

- **log-size-145**: a partial print segment landing exactly at the cap puts a lone newline at the top of the
  new file (cosmetic, one boundary per 100 MB); with the cap on, the engine's stderr goes through a Python pump
  thread, so a stalled disk now backs the pipe up to 64 KiB before the engine feels it (same stall, buffered);
  the one-shot refusal lines still append plainly; RULES 7's "OFF until measured" vs the plan's default-100 MB
  (the plan sets the default, so the cap is on by default, `"log_max_mb": 0` is the per-host off switch).
- **split-free-room-145**: `exec::plan_room_bytes` is now the one shape but `ling`/`ds4`/`glm` carry it inline
  (a later consistency pass, out of scope); the failing case reproduces end to end only on mm3.
- **mm3-index-elastic-145**: whether the 1.875 GiB a chat frees keeps the experts the room the old elastic
  index would have - card test 2 above grades it.
- **ds4-read-yield-145**: the `bind()` load line now carries the price clause with the switch off too (the
  figures and every computed path are identical; the OFF-path stderr text is not byte-identical - intentional
  per the branch's report); `src/ds4/ds4_read_yield.hpp` ends without a trailing newline.
- **ling-doorbell-144**: the env-parse edge shared with the family's sibling switches; the 60 s deadline; the
  P40's win (card-sized).
- **mac-parked-fork-145**: none stated (the branch carries no report).

## Disclosures

- Job counts: the full CPU build and the per-target builds ran at the job counts stated above; CUDA and HIP at
  `-j 6`, `nice -n 10`, per RULES. The HIP one-time configure was run under `setsid` and its process group
  killed after the database was written; no orphans left.
- `TMPDIR` was set to a short path inside the worktree (`scratch/t`) for the tools and serve suites, because
  the deep `scratch/int-145-prep/tmp` breaks `test_page_check`'s chromium inside the pool worker's temp dirs.
- The two QFN `ctest` flakes and the `test_page_check` environmental failure were each re-run alone and pass;
  they are recorded here so the manager does not re-diagnose them.
- No GPU of any kind was used at any point; every card run above is the manager's.