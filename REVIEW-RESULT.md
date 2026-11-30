# Code review - PR-TAKE-2 (1.2.5): the seven TAKE NOW ports, `git diff fba6d7e02..HEAD`

**MERGE-WITH-NITS** - all seven ports are faithful to upstream (the changed lines are upstream's, modulo drift the
report names), the OFF paths hold, no nested acquire of `kv_load_mu` / `pp_lane_mu`, `serve/qfn_engine.py` is
untouched and re-derives byte-identically, and every test the plan names was re-run here one at a time and matches
the report. One thing must happen before this lands (finding 1: dev moved after the pass), and everything else is a
guard for an off-default environment combination, an anchor, or a note.

## MEDIUM

1. **dev has moved since the pass - merge it in before this lands.** The report's "dev did **not** move during this
   pass" was true when it was written; `saguaro/saguaro/qfn-first` is now `97c1727eb` (2026-11-30 05:20, s10/s11/s12
   merged: the console palette + dashboard, QFN's `STRATA_*` -> `SAGUARO_*` CMake options, the TUI header), 54 commits
   past the base, and the plan's clause applies ("s8 ... and g12 ... may merge before you - if dev moves, merge dev
   into your branch and keep both"). `git merge-tree --write-tree HEAD saguaro/saguaro/qfn-first` merges **clean**
   (tree `ea897c789`, no conflicted file), and `CMakeLists.txt` is the only file both sides touched: dev still sets the
   arch default *after* `enable_language(CUDA)` (dev's `CMakeLists.txt:88-93`, ours at `:91-93`) and still has
   `option(MAYA_BUILD_TESTS ...)` at dev `:73`, so both of our hunks land on it. Everything in the REPORT's Build /
   Tests sections was measured against the pre-move base, so the merge re-run (build + the named modules) belongs to
   whoever merges.

## LOW

2. **#1381 + `SAGUARO_IK2_OFF_DYNAMIC=1` reads rows this port stopped pinning.** The dynamic cache's planner takes its
   copy source straight from the host block - `fl->src[n_fetch] = host + (size_t) top[i] * hstride`
   (`src/ik2/ik2_off.cu:141`) - with no held check, unlike the fixed-tier planner, which steps over anything the table
   already resolves (`src/ik2/ik2_off.cu:25`; that marker skip is what saves the token path, since on Linux
   `g_offs.tab` is false and that planner gets a stride too, `ik2_main.cu:4115`, `:4140`), while the dynamic planner's
   two callers always hand it `Ly.slot_bytes` (`:4129`, `:5255`). Before the port a GPU-1-held expert's rows were
   pinned, so that read had bytes behind it; after it they are never-touched anonymous pages on Linux (`ik2_main.cu:9428`
   maps the block, `:10145-10153`'s `runs_of` skips the `nopin` experts, so they are neither read into nor registered) -
   zeros, silently - and on Windows an uncommitted `MEM_RESERVE` page (`:10167-10174` commits the runs only) - a fault.
   It is off by default on two GPUs (`g_off_dynamic`, `:8765`) and it is upstream's shape - the planner also overwrites
   the pick's `blob[i]` with its own slot (`ik2_off.cu:140`), so GPU 0 computed a GPU-1-held pick before this port too -
   but that line's own comment still advertises "`=1` on two GPUs too". Either keep GPU-1-held keys out of the dynamic
   plan, or refuse the combination and drop the clause from the comment.
3. **#1386's new path check also governs `--drafter`.** `rel_path` (`tools/ds4/pack_gguf.py:548-556`) exits when the
   path relative to the model holds a space or is on another drive, and it replaced `rel` for the drafter's `.bin` too
   (`:629`) - correct for the manifest's format, but a behaviour change for a flag that has nothing to do with
   `--engram`. Byte-identical to upstream; noted so nobody reads it as this port's invention.
4. **#1381 on a forced HIP `--gpus 2`** - the report's caveat 6 is accurate as written: `rg_off` is HIP-only
   (`ik2_main.cu:7180-7185`), its group gather has no held check (`:7215`), and HIP refuses `--gpus 2` by default
   (`:7994-7995`). Leave it as upstream did, but open questions 3 and 6 should be settled before `--gpus 2` is offered
   on AMD at all.

## NIT

5. **Two anchor sets in the REPORT are stale** (the round-5/6/7 class): `CMakeLists.txt:87` is `if(MAYA_ENABLE_CUDA)` -
   the default is set at `CMakeLists.txt:92-93`; and #1355's row cites the *base's* lines - the
   `pp_lane_mu`/`pp_live` pair is at `src/hy4/hy4_model.cu:817-818` (report `:812-813`) and the three guarded lane calls
   are at `:8154-8157`, `:8207-8216` (new), `:8491-8494` (report `:8138`, `:8192`, `:8476`). Everything else I re-checked
   is exact: `hy4_model.cu:1693`, `:4090`, `:4338-4362`, `:565-568`, `:5631-5638`, `:5673-5678`;
   `ds4_model.cu:6654-6660`; `ik2_main.cu:10120-10136`, `:9438`, `:8703`, `:10305`, `:7215`, `:7995`;
   `CMakeLists.txt:288-294`.
6. **A commit hash typo**: the table's #1355 row says `fcd1b389b`; the commit is `fcd1b3899`.
7. **No test covers the ports' own lines**, and the one new test covers a half that was already in dev.
   `tests/hy4_tp_summer_test.cpp` (byte-identical to upstream's) pins `hy4_tp.cpp`'s `unsigned seen = 0`
   (`src/hy4/hy4_tp.cpp:120`), which dev already carries (`78520a49a`); I confirmed it is a real gate for *that* - the
   same test built against a scratch copy of `hy4_tp.cpp` with `gen_.load()` back at `:120` aborts with
   "deadlocked on immediate first dispatch" - but nothing in CI touches the `x16_*`/`kv_load_mu` lines, and #1355,
   #1382 and #1381 ship no test at all (neither did upstream). The report's open questions 2-4 are the real cover.

## INFO

8. `kv_load_mu` now serialises work the parallel TP load used to overlap: `cudaHostAlloc` / `GranuleArena::open`
   (`hy4_model.cu:4090-4121`) and the spill file's `measure(256 MB)` (`:1821-1850`), per layer per member. One-time
   and exactly what upstream's comment asks for; expect a slower `--tp` load.
9. Load stdout with `--gpus 2` is reordered: `two_setup`'s "two GPUs: GPU 1 ... holds N experts" block
   (`ik2_main.cu:4371-4380`) now precedes "experts in pinned memory" (`:10241`) instead of following it. Nothing in
   `serve/` or `tools/` parses that order (grepped for both strings).
10. #1241's `set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING ... FORCE)` at `CMakeLists.txt:93` now runs *before*
    `enable_language(CUDA)`, so a value supplied only through the **environment** (no cache entry) is overwritten by
    the default; `-DCMAKE_CUDA_ARCHITECTURES=NN` (the CI, the report's sm_75 build) and `native` are unaffected. Not
    testable in this fence (no nvcc).

## What I checked

**Fidelity to upstream**, hunk by hunk on the changed lines: #1355 identical (`src/hy4/hy4_model.cu` 10/6 lines, the
same three sites); #1382 identical but for the `pool`/`x3_pool` lines of `DS4_FLOW_HELPER`, which dev never carried
(`src/ds4/ds4_model.cu:6650-6660`); #1371 identical but for our G3 lazy/eager INFO block, its `hy4_tp.cpp` half
correctly *not* re-applied (dev carries it), its test file byte-identical, the CMake block and the workflow step as
upstream's; #1386 and its test byte-identical; #1395 the same five `server.py` call sites
(`serve/server.py:5961`, `:8432`, `:9364`, `:9401`, `:9514`) with `glm_dsa` correctly absent (dev has no GLM-5.3 id
wiring) - and `ChatTemplate.inkling` does exist here (`serve/frontend.py:64`), with `inkling_messages` passing the keys
through untouched (`:1194`, `:1204`) and the template consuming them (`tools/ik2/chat_template.jinja:51-64`); #1241 as
upstream. #1381's `g_two.own` (`ik2_main.cu:3570`) is 0/1 where upstream's `g_held` encodes the peer index, and the one
line that reads it is a truth test (`:10136`), so the narrower shape is fine; `pfx_reserve` genuinely does not exist in
dev, and `off_value` (`:10007`, filled at `:10015`) and `EC.loc` (final after `preload_tier()`, `:10118`) are both
settled before the early `two_setup` at `:10129`, while nothing between `:10136` and the old site `:10353` writes the
tier, and `two_setup` measures GPU 1's free memory (`:4277-4287`), which the moved GPU-0 table allocations cannot move.

**Locks**: no nested acquire of a non-reentrant lock. `kv_load_mu`'s five sites - `kv_spill_on_plan` (`:1746`), the two
*sequential* scopes in `spill_layer` (`:1769`, `:1821`), `kv_host_rows`' head (`:4090`) and the block in `caches`
(`:4339`) - never nest: `caches` calls the three locking helpers at `:4332-4333` and each returns (releasing) before
the `kv_said` block takes the lock at `:4338`, exactly upstream's split (in `pr-1371`'s file `kv_host_rows` opens at
`:3671` with its lock at `:3672`, and the block sits in `caches`, which opens at `:3688`, its lock at `:3705` - the
report's `:3671`/`:3690` name the two functions but not the lock lines). Nothing under those locks takes another mutex that could invert:
`sp_plan`/`kv_ram_holds` take none, and `Gpu::alloc` -> `give_way` (`:703`) takes `give_mu`, which never takes
`kv_load_mu`. `pp_lane_mu` (`:818`) is taken at exactly three sites, each a narrow scope that releases *before* the
GPU wait that follows (`:8154-8157`, `:8207-8216`, `:8491-8494`), so no lock is held across `cudaEventSynchronize`. The only
`info.push_back` calls in the parallel load's call tree (`load_tp`'s threads at `:3304-3327`, through `load_layer`
`:3864-4060`, `expert_slices` `:4400-4482`, `scratch` `:4483-4587`, `helper_layer`, `mat_part` and `caches`) are the four
inside those guards - `:1752`, `:1838`, `:4108`, `:4360` - so the fix covers every push a load thread can make.

**OFF paths**: #1355 takes the lock only when `pp_live` (`:8155`, `:8209`, `:8493`) and `std::defer_lock` never locks -
with HY4_PP off nothing is taken. #1371 is bookkeeping only (per-`Gpu` `x16_*` with the same conditions,
`:5631-5638`/`:5673-5678`). #1382 keeps both conditions verbatim (`reuse` = the old `S.cp >= P`, `use_stage` = the old
`c.stage != nullptr && staged`) and only moves the host-side wait ahead of queueing the ring dependency; nothing is
unregistered or freed, so P125z2 holds. #1381 changes nothing unless `pin_later && g_two.want` (`:10128`), and the
skipped rows are still read correctly because `nopin` is exactly "read it from the files' mapping" to
`ExpertCache::copy_in` (`:1680-1687`), which is what the prompt path's streamed misses use (`:3206`); a GPU-1-held
pick's table entry is `kHeldElsewhere` (`:4253`) so the fetch planners skip it (`ik2_off.cu:25`) and the expert kernels
return on it (`ik2_kernels.cu:3783`, `:6914`, `:7748`), the lane and its calibration cannot start on two GPUs
(`lw = "0"`, `ik2_main.cu:10321-10325`, and `lane_init` holds the calibration's `host_ex`/`:4699` sites), the CPU
expert pool needs `n_gpu == 1` (`:8451-8452`), the dynamic cache defaults off (`:8765`), and `kv_take` - the one writer
that points a table at `EC.host_at` (`:2344`) - returns at once without `g_kv_vmm` (`:2171`), which needs
`elastic_start`, which says no to two GPUs (`src/ik2/ik2_plan.hpp:40-44`). #1395 adds nothing unless `inkling`
(`test_other_models_as_before` and `test_deepseek_is_untouched` pin that). #1386's replacement branch needs
`a.engram` (`tools/ds4/pack_gguf.py:522`); with the flag absent `engram_set` behaves as before.

**Generated file**: `serve/qfn_engine.py` is unchanged in the diff and re-derives byte-identically
(`tools/saguaro/extract_qfn_engine.py`, 153 definitions from `engines/qfn/serve/server.py`, which this branch never
touched); `git status` clean after the re-run. Zero hand commits.

**Hygiene**: 7 commits + the report, one per PR in the report's order, messages `upstream #<n>: ... (port)`, each
commit touching only its PR's files; no `Co-Authored-By` / `Claude-Session` / `Assisted-by` in any message; #1307 left
alone (pr-eval-2 said LATER); no secrets, and no path outside the repo added (the only absolute path in the range is
`/opt/rocm` in the report's prose).

**Runs** (one at a time; this fence has no nvcc, so I rebuilt every CPU test from HEAD with `c++`):

| what | result |
|---|---|
| `hy4_tp_summer_test`, built with the CI's own command line | PASS |
| same test against `hy4_tp.cpp` with the fixed line reverted (scratch copy) | FAILS - "deadlocked on immediate first dispatch" (the gate is real) |
| `hy4_plan_test` `hy4_ring_test` `hy4_snap_test` `hy4_pstream_test` `hy4_elastic_test` | all ok |
| `ik2_plan_test` `ik2_tier_test` | ok, ok |
| `ds4_pcie_test` `ds4_engram_reader_test` | gates passed, all checks passed |
| `hy4_populate_test` | ok |
| `serve.test_inkling2_frontend` | 34 OK (ToolRoundTrip 8 + ToolRoundTripHttp 3 included) |
| `serve.test_server` | 213 OK |
| `serve.test_tools` | 29 run, 1 ERROR - and the same ERROR reproduced from a `git archive` checkout of the base `fba6d7e02`, so it is pre-existing, exactly as the report says |
| `tools.test_ds4_pack_gguf` (#1386's test) | 8 OK |
| `tools/check_hip_compat.py` | clean (the ports add no unmapped CUDA name) |
| `tools/saguaro/extract_qfn_engine.py` re-run | `serve/qfn_engine.py` byte-identical |

**Owed, not defects here**: the CUDA sm_75 builds (no nvcc in this fence - `scratch/prs-2/build-*.log` and the
`scratch/take2-sm75` tree left by the pass are the only build evidence) and the HIP syntax check the plan asked for (no ROCm in either fence); the ports add no
HIP-only construct - a mutex guard, a wait reorder, two reorderings and one condition - so a HIP slip would be a
compile error at the card box, and the four card tests in the report's open questions 1-4 are what close this out.
