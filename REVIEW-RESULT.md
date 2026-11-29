**MERGE-WITH-NITS**

# Code review - U84a upstream intake v1.1.79..v1.1.84 (diff 7ff578d52..HEAD, round 5)

Round 4 said MERGE for `ab28e4d4a..30fe793b0`; the delta since (`d007047a8`, `6bbb9f7c4`,
`ab7203c8b`) is the dev reconcile MERGE-RESULT.md ordered: merge `saguaro/qfn-first`
(7ff578d52) into the intake, three conflicting hunks keeping both sides. Every finding sits
in the documentation column - the code delta verifies against both parents, and the plan's
four modules reproduce the reported counts exactly on this HEAD.

## Verified - the dev merge (`6bbb9f7c4`)

- **Touched exactly what its FIX-REPORT claims.** Recomputing the auto-merge with
  `git merge-tree --write-tree` (parents `d007047a8` + `7ff578d52`, base `ab28e4d4a`) and
  diffing that tree against the merge commit yields exactly five files: `README.md`,
  `docs/BENCHMARKS.md`, `include/maya/core/glm_model.hpp`, `src/core/glm_fast_path.cu`,
  `src/core/glm_prefill.cu` - the three conflicts plus the two resolution helpers named.
  The nine other both-sides-modified files (`CHANGELOG.md`, `CMakeLists.txt`,
  `docs/SETTINGS.md`, `src/core/glm_model.cu`, `src/ds4/ds4_main.cpp`, `src/ds4/ds4_model.cu`,
  `src/ds4/ds4_model.hpp`, `src/hy4/hy4_main.cpp`, `src/program/generate.cpp`) are untouched
  auto-merges.
- **`src/core/glm_fast_path.cu:1706-1740` (fast_setup's lend).** P125w's keep logic is whole:
  `k_keep0`/`k_setup_keep`/`k_keep` (1711-1713, lending against `prefill_keep_slots()`),
  `k_floor`, `prompt_lend_keep` (1727, pure rule at `src/core/glm_memory.hpp:200-203`), and
  its one-way reprice - the two trims #1254 deleted became the single
  `prefill_fit_pool(per, k_try)` at 1733 under the old `k_max > 0` shape (`per - k_try > 0`).
  Case-for-case it equals both parents: borrow fits the keep -> no reprice (same test as
  HEAD's `k_extra > k_max`, and dev's `lend_of` trimmed nothing there either); does not fit
  -> one reprice against the deeper keep; give-up only past `k_deep` (1734), the richer
  cannot-lend line kept, quoting `k_deep`. Dev's second-reprice line
  (`k_deep != k_try && per - k_extra < k_try`) was unreachable in dev (each branch makes one
  half false), so collapsing it loses nothing.
- **`src/core/glm_prefill.cu` (prefill_setup's `choose`).** `S->keep_slots = keep` sits above
  the lambda (1261) and the lambda reads `S->keep_slots` on both branches - measured
  (`prefill_pool_loan(..., S->keep_slots, ...)`, 1271) and estimated (1280) - so the
  starved-chunk deepening (1333-1341: `pick.chunk` where dev read `pick.first`, `auto pick`,
  `S->keep_slots = keep_floor` + re-pick) takes effect through #1254's fit; `prefill_fit_pool`
  deepens `S->keep_slots` before re-pricing only when told to (`lend_keep >= 0 &&
  lend_keep < S->keep_slots`, 1524; declared `include/maya/core/glm_model.hpp:1167`).
  `prefill_pool_loan`/`prefill_pool_fit` cap the loan at `(per - keep)` rows
  (`include/maya/core/prefill_chunks.hpp:41-67`), so a repriced lend never eats the keep, and
  `prefill_destroy` is idempotent for the destroy-then-give-up order (upstream shape).
- **README/BENCHMARKS hunk.** README vs dev is the Strata credit only (2 added lines, frame
  intact); the two upstream v1.1.76 rows moved into `docs/BENCHMARKS.md` at their decode-order
  positions (47.2 #1242, 43.7 #1006), each appearing exactly once.
- **Auto-merged overlaps spot-checked**: upstream's `struct Held` moved to file scope
  (`src/hy4/hy4_main.cpp:757`, used at 1004/1059/1065) beside dev's SlotStore block
  (`:976-979`); upstream's DP line and stderr rewording in `src/ds4/ds4_main.cpp`
  (`:2144,:2159,:2479`) landed beside dev's elastic-KV `el_room` gates (`:1973-1990`,
  `:2016-2022`, `:2094-2100`) in the same `serve` function at disjoint lines - both sides'
  semantics stand.
- **The gate.** `scratch/u84a-merge-dev-build.log` matches its claims (rc=0 in
  `scratch/u84a-merge-dev-gate.rc`, the four engines linked at log lines 186/233/310/448,
  the only touched-file warnings the standing `glm_fast_path.cu` 5431/10339 pair and hy4's
  upstream `-Wreturn-type` at `src/hy4/hy4_model.cu:7596`), and `make --question` over
  `maya maya-ds4 maya-hy4 maya-mm3 glm_memory_test granule_arena_test` in
  `scratch/u84a-merge-dev-sm75` is rc=0 - everything up to date at this HEAD. No conflict
  markers anywhere; `prefill_trim_prestage`/`prefill_trim_chunk` survive only in FIX-REPORT
  prose; `glm_memory_test`/`granule_arena_test` binaries built here (their rc=0 runs are the
  manager's, the same pair P125w pinned; not re-run - not a plan module). HIP still
  ROCm-less on this box - CI gate, unchanged.

## The plan's four modules, one at a time on this HEAD

`serve.test_server` OK 197; `serve.test_priority` OK 85; `serve.test_tools` Ran 29 with the
single pre-existing `JsonMode.test_schema_reaches_the_model` error on
`tools/ds4/chat_template.jinja` (template and test both zero-diff vs dev);
`tools/run_qfn_serve_tests.py` OK 13. All four match FIX-REPORT.md:73-78 - the 183->197 /
80->85 rises are dev's own additions arriving with the merge.

## Standing checks re-run at this HEAD (no action)

- **Generated file**: `serve/qfn_engine.py` and all of `engines/` are zero-diff in the whole
  scope; `tools/saguaro/extract_qfn_engine.py` reproduces the file byte-identical (tree clean
  after running it) - the generator rule stays moot.
- **Kept-ours zero diffs** vs dev AND vs `ab28e4d4a`: `serve/server.py`, `serve/models.py`,
  `serve/model_pull.py`, `serve/frontend.py`, `serve/telemetry.py`, `saguaro.py`, `setup.py`,
  `maya.py`, `maya_bench.py`, `tools/test_maya_quants.py`, `tools/test_maya_refresh_targets.py`,
  `tools/test_bench.py`, `tools/test_setup_vswhere.py`, `serve/test_read_rate_true.py` -
  dev moved none of the deferred files, rounds 2-3's deferrals unchanged.
- **No `getenv("MAYA_` anywhere in the built tree** - the only hits are
  `tools/test_rename_upstream.py:46,236,335` fixtures. `src/core/glm_prefill.cu` and
  `src/core/glm_fast_path.cu` read only `SAGUARO_*` names (61/142 reads).
- **Locks/threads/stdout**: the merged GLM hunks touch no locks; hy4's `HY4_PP` worker holds
  `pp.mu` only in scoped blocks or across `cv.wait` and unlocks around `pp_chunk1`
  (`src/hy4/hy4_model.cu:9572-9603`), joins outside the lock (`:9442-9450`); ling's stage
  pipeline (`src/ling/ling_model.cu`, `Link` waits/posts) takes one link mutex at a time with
  notifies outside the scopes; the `DP` line is a single `printf` on the request thread
  directly before `DONE` (`src/ds4/ds4_main.cpp:2144,2479`), and `serve/server.py:1781`
  `_TAGGED` ignores/drops it as reported. No GPU started, nothing run on one.
- **Secrets/paths**: no credentials in the added lines; the two outside-looking strings are
  prose (`/opt/rocm/...` in FIX-REPORT.md:80 quoting CI's error, an example `--pack
  /mnt/data/models/...` in `tools/hy4/slot_keep_test.py:25`) - upstream text, no code path.
- **Report's KL-list citations re-checked at HEAD**: `SAGUARO_IQ_GU_PAIR` default-on
  (`src/ds4/ds4_iq.cu:1722-1724`), `SAGUARO_PREFILL_FAST_DEQUANT` opt-in
  (`src/prefill/moe_mmq.cu:300-303`), `split_gu` swiglu widening (`src/ds4/ds4_iq.cu:1859`),
  `prefill_pool_fit` (`include/maya/core/prefill_chunks.hpp:52`), `--tp` tolerance
  (`src/ds4/ds4_tp_kind.hpp:18`, CMakeLists.txt:227), `TOOL_WINDOW = 12`
  (`serve/loop_guard.py:299`), `HY4_PSTREAM` off-by-default (`src/hy4/hy4_model.cu:1857`)
  and `HY4_PP` (`:9292`) - all as stated; `mv_heads_rows_kernel` still exists only in
  `src/hy4/ds4/ds4_iq.cu` (gfx1100-only `SAGUARO_IQ_MV_RW` default, :2238-2246), zero hits in
  `src/ds4/ds4_iq.cu` - the Volta question unchanged. The kept quant-tool exceptions
  (`tools/maya_quant/kl_eval.py`, `zs_engine.py`) are present, and the un-adapted deletions
  (`tools/ds4/requant_gguf.py`, `tools/ds4/recipe_maya_s_test.json`) are the scope's only
  Python/JSON removals. The earlier FIX-REPORTs exist at `0ee952a73`, `53d5e6dd4`,
  `30fe793b0` as cited.

## Nit (docs only, no gate on the merge)

1. **`REPORT-u84a-merge.md`'s file:line anchors drifted across the two merges.** Written at
   `ab28e4d4a`, they now point elsewhere for the files both sides moved: `_TAGGED` is at
   `serve/server.py:1781` (report:23 says 1768), `_tls.own_pp` at `:2251` (report:56 says
   2237), the messages-less POST answer at `serve/server.py:~8060+` (report:62-63 says
   8042-8054), the `DP` prints at `src/ds4/ds4_main.cpp:2144,2479` (report:20 says
   2110,2444), `prefill_pool_fit`'s call at `src/core/glm_prefill.cu:1272` (report:154 says
   1263), `HY4_SLOT_DIR` at `src/hy4/hy4_main.cpp:977` (report:164 says 959), and
   `HY4_STREAM_PIPE` at `src/hy4/hy4_model.cu:7551` (report:165 says 7558). The names and
   claims beside them are all correct, so U84b/U84c cards can still find their targets - but
   a renumber pass (or one sentence "anchors are vs ab28e4d4a, dev merge shifted them") in
   the next docs commit would spare those cards the hunt.

## Observations (non-blocking, no action required)

- The merged `prefill_fit_pool(per, lend_keep)` path has no host-runnable end-to-end test:
  `glm_memory_test` pins its pure helpers and the sm_75 gate pins the build; the shape where
  it picks a deeper lend than either parent is card territory, and FIX-REPORT.md:97-103
  already says so and puts it on the KL list beside #1254 - consistent.
- The intake's server-test CI step filters `^\[maya\]` lines (`.github/workflows/tests.yml:60`)
  - upstream text, a no-op here (`serve/` prints no `[maya]` prefix); harmless.
- hy4's `-Wreturn-type` at `src/hy4/hy4_model.cu:7596` and `glm_fast_path.cu`'s 5431/10339
  pair stay the standing upstream/legacy warnings, as rounds 2-4 recorded.
