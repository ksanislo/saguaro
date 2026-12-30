# REPORT-mm3-promote-145 - MiniMax's promotions and lane split ride the shared parts, the engine's copies deleted

Two step commits on `saguaro/q1-mm3-promote-145` (base `496c208aba`, the mm3-experts-145 review merge), then the
gates and this report. No GPU of any kind was used: no engine was run, no card binary was run, no `nvidia-smi` or
`rocm-smi` was read - every build, compile and test below ran on the host. The plan's two deferred pieces (ref/REPORT-
mm3-experts-145.md's items 4 and 3) are done: the promotion policy and the measured CPU / staging split are the
shared parts' now, the engine's copies of both are deleted, and each move is pinned by a parity test that keeps the
old rule beside the new one.

## The commits

| commit | what moved | src/mm3 lines |
|---|---|---|
| `71bef26376` step 1 | the promotions ride experts::Residency: the decayed heat, the gain, the pending cap and the promote lag are the residency's options now (`decay` / `promote_gain` / `max_pending` / `promote_lag`, residency.hpp:272-274, OFF by default so the other families are unchanged - their tests pin it), the heat's arithmetic the old rule's like for like (float, `pow(decay, forwards since the last use)`, residency.cpp:413's `decay_to`); the engine's `use_score` / `use_last` / `kDecay` / `kPromote` / `kMaxPending` and `score()` / `consider_promotion`'s heat-and-threshold code are deleted; the engine seats the options at the load and after every rebuild (`seat_promotion`, mm3_model.cu:743's, called at :3292 and :737 - the promotion state rides `residency_from_experts`' rebuild through `PromotionState` / `restore_promotion`), and rides the policy at the old score's two sites (`note_promotion`), for the approval (`want_promotion`, the engine's own per-card pending count passed in), for the candidate's and the slots' owners' scores (`promotion_heat`) and for the lag (`promotion_mature`); the slot tables, the copies and their events stay the engine's - the policy decides, it never moves a byte | 6,154 -> 6,175 (+48/-27: the wiring; the deletions are step 1's own 27 plus what step 2 deletes) |
| `4709c34b69` step 2 | the lane's split and the load's headroom ride the shared parts: `experts::LaneCosts` + `experts::lane_stage` (cpu_lane.hpp:46, :56) are the measured CPU / staging split now - the fewest staged that bring max(CPU lane, copies) down by more than a tenth, one link or two with the helper's hand-offs as a parameter - and `experts::headroom_bytes` (ram_budget.hpp:48) is the headroom reading (the override clamped never negative, AMD 16 GB whole for ROCm's TTM pages, else a tenth of the RAM kept between 4 and 16 GB, 8 GB unknown). The engine's `lane_split` / `lane_split2` and `ram_headroom()`'s rule are deleted; `calibrate_lane`'s per-PC measurements feed the shared rule (the three cost doubles are one `ex::LaneCosts`, mm3_model.cu:1797), `lane_retime` still revises the lane's two through `LaneRetime` (mm3_lane_plan.hpp, unchanged), and the decision sites ride the shared rule: the window path's cap by half the card's slots (mm3_model.cu:3629), the token path's helper branch - two links, the copies split, the 0.1 ms hand-offs as the engine's figure (mm3_model.cu:4041) - or one link (:4045). `ram_headroom()` stays as the engine's override read (SAGUARO_MM3_RAM_HEADROOM_GB, the same file and name for check_env_ban, mm3_model.cu:1929) over the shared reading | 6,175 -> 6,144 (+31/-62) |
| this commit | the gates below and this report | - |

## Lines DELETED and lines MOVED (the plan's numbers)

Measured with `git diff --numstat 496c208aba..HEAD` (base = the review merge; no GPU, nothing estimated):

- **DELETED from the engine** (`src/mm3/mm3_model.cu`): **89 lines** across the two steps - step 1's 27
  (`use_score`, `use_last`, `kDecay = 0.95f`, `kPromote = 1.8f`, `kMaxPending = 4`, `score()`, `consider_promotion`'s
  heat-and-threshold code) and step 2's 62 (`lane_split`, `lane_split2`, `ram_headroom()`'s rule body, the three cost
  members). 79 lines went back as rewiring and comments at the seats and decision sites: net **-10** - the src/mm3
  tree 26,310 -> **26,300** lines, mm3_model.cu 6,154 -> **6,144**.
- **MOVED into the shared parts**: **142 lines** - the promotion policy into `runtime/experts` (residency.hpp +50:
  the four options :272-274, `note_forward` :280, `note_promotion` :284, `promotion_heat` :288, `want_promotion`
  :293, `promotion_mature` :297, `PromotionState` :301, `restore_promotion` :307; residency.cpp +48: `decay_to`
  :413 and the four methods), the lane's split into cpu_lane.hpp **+29** (`LaneCosts` :46, `lane_stage` :56), the
  headroom reading into ram_budget.hpp **+15** (`headroom_bytes` :48). All additive; only mm3 calls the new names -
  the other families are unchanged by construction (their tests pin the residency's off default; `plan_layer`,
  `RowSplit` and the tier are untouched, ring_lane_test unchanged).
- **Tests added**: **485 lines** - residency_test.cpp +304 (the old promotion rule kept in the test, the parity
  trace) and tests/mm3_lane_split_test.cpp +181 (the old `lane_split` / `lane_split2` / `ram_headroom` kept verbatim,
  the parity). models/mm3/CMakeLists.txt +7 (the new test's registration).
- Branch total: **8 files, +713 / -89**.

## Where each piece went

**Promotions (the report's item 4).** The shared residency carries the policy once: a pair's heat decays by `decay`
a forward the engine marks with `note_forward()`, a use counts through `note_promotion()` (decay then +1, the old
`score(key, true)`), the approval is `want_promotion(l, e, pending)` - the heat passing `promote_gain` with the
engine's own per-card pending count passed in against `max_pending` - and a slot's copy waits `promote_lag` forwards
(`promotion_mature`). The state (heats, their forwards) rides a rebuild through `PromotionState` /
`restore_promotion`, so a re-place keeps the history. The options are OFF by default (`decay = 1.0`,
`promote_gain = 0.0`, `max_pending = 0`, `promote_lag = 0`): the other families age nothing and approve nothing
until they seat them (residency_test pins it). The engine seats mm3's old constants in `seat_promotion()` and rides
the policy at the two sites the old `score()` was called.

**The lane's split (the report's item 3).** `experts::lane_stage(costs, m, links, handoff)` is the old
`lane_split` / `lane_split2` scan like for like (the same `cpu(c)` arithmetic, the same `t < bt * 0.9` greedy
descent, the same guards): one link costs `s * copy`, two links `((s + 1) / 2) * copy + handoff` with the hand-offs
the engine's 0.1 ms figure. It sits in cpu_lane.hpp beside `plan_layer` - ref/MAP-mm3.md:61 ("the split decisions are
shared: runtime/experts cpu_lane.hpp") and REVIEW-RESULT.md:132's naming of exactly what the shared part lacked
("cpu_lane.hpp has no measured CPU/staging split rule that calibrate_lane's per-PC measurements feed") - not in
pcie_model.hpp: PcieModel is QFN's least-squares fit model (a different decision rule, `pick`'s first strict
improvement), and mm3's rule is direct measurement; the plan named "cpu_lane.hpp / pcie_model.hpp" and the review
named cpu_lane.hpp, which is where the decisions belong. `calibrate_lane` (the engine's CUDA timing) stays and feeds
`lane_costs`; `lane_retime` and `LaneRetime` (mm3_lane_plan.hpp) stay OWN per the map's line 78 - the decisions
moved, the arithmetic that revises the costs did not. `helper_of_any` / `dhelper_cache` stay the engine's (Dev,
NUMA-node state); the decision sites keep their shape and call the shared rule.

**The headroom reading.** `experts::headroom_bytes(override_given, override_gb, ram_total, amd)` is the old
`ram_headroom()`'s rule once: the caller's override clamped never negative (the old `std::max(0.0, atof)` - a
negative or garbage figure gives 0, not the default), AMD 16 GB whole (ROCm's pinned host memory is TTM pages the
kernel swaps out under pressure), else a tenth of the RAM kept between 4 and 16 GB, 8 GB when the total is unknown.
The engine keeps the override's read (SAGUARO_MM3_RAM_HEADROOM_GB through `::mm3::env`, the same file and name -
check_env_ban's view is unchanged) over the shared reading. The two budget sites (the KV streaming's host cache,
mm3_model.cu:2162; the pinned pool, :3000) are unchanged in shape: `avail - ram_headroom()`.

## The gates (plan step 3), all CPU-only, no GPU of any kind

- **ctest**: **292/292, 100%** (the base's 291 plus `mm3_lane_split_test`), scratch/build-p145 (CPU,
  MAYA_BUILD_TESTS=ON), `-j 8`, records scratch/ctest-p145-s3.log and -rerun.log. The first run's 13 non-passes:
  `host_e2e_py` failed once under the parallel load (`test_a_host_that_ends_before_its_hello_says_why` - the fake
  host's stderr line raced the log read; it **passes alone**, 41.7 s, and the previous jobs recorded the same
  contention on this test) and 12 EXCLUDE_FROM_ALL targets were Not Run (the default build skips them, as
  int-145-prep found); built by name (scratch/build-p145-excl.log), the re-run clean.
- **serve.test_mm3_host**: 20 tests OK, 2 skipped (the MODEL_HOST_TEST_TOY ones - no toy build on this host; the
  skip is environmental, not the branch's).
- **CUDA build** (nvcc /usr/local/cuda-13.1/bin/nvcc, arch 75, -DSAGUARO_HOST_MM3=ON, tests off, nice -j 6,
  scratch/build-c145): **saguaro-model** (122,122,144 B) and **saguaro-mm3** (32,948,984 B) both linked, rc 0
  (scratch/build-c145-s3.log; mm3_engine itself built clean in step 2, scratch/build-mm3-engine-p145s2.log). **Zero
  warnings in any file the branch touches** - the build's 43 warnings are all in files it does not
  (src/core/weights.cpp's format specifiers, runtime/conv/src/store.cpp's unused parameter, models/nemochonk/moe/
  moe_cpu_lane.cpp's multi-line comments, and the like, as the previous jobs recorded).
- **HIP syntax** (gfx1201, /data/llm/toolchains/rocm-7.1-syntax, the check tool's own one-time configure -
  scratch/hip-syntax, its 759-entry database; the full sweep **not** run, per the brief): the branch's two changed
  compile units pass `-fsyntax-only` through the tool's own `entry_command` (scratch/hip_changed.py drives the
  tool's own `prepare` + `run_configure` + `entry_command`, no sweep): **src/mm3/mm3_model.cu OK,
  runtime/experts/src/residency.cpp OK** - 2 checked, 0 failed (scratch/hip-changed-s3.log). **Changed files with
  no HIP part**: tests/mm3_lane_split_test.cpp and runtime/experts/tests/residency_test.cpp (CPU-only tests; the
  tool's configure is MAYA_BUILD_TESTS=OFF, so they carry no database entry) and models/mm3/CMakeLists.txt (not a
  compile unit). The three changed headers (residency.hpp, cpu_lane.hpp, ram_budget.hpp) are not compile units -
  they are parsed through the two TUs above (mm3_model.cu includes all three, residency.cpp includes residency.hpp).
- **tools/check_env_ban.py**: rc 1 - the one failure is the base's own tools/gate/small_ram.py:677
  SAGUARO_IK2_SLOT_DIR (REPORT-mm3-experts-145 and the int-145 review document it as the base's red; ik2 / gate
  territory, untouched here). The branch adds **no** env read: the diff's only removed read line
  (`::mm3::env("MM3_RAM_HEADROOM_GB")`) was replaced by a same-name read in the same file.
- **tools/names_check.py --check**: rc 1 - **67 problems, all the base's own drift**: not one cites a file the
  branch touches (the list names only models/ds4, models/glm, models/hy4, models/qfn, models/nemochonk, models/ik2,
  models/ling, models/glimmer, saguaro.py, serve/qfn_host.py, serve/families/ik2.py, tools/check_tests_leave_nothing.py
  - all outside the diff, verified at the base `496c208aba`: the SAGUARO_MM3_POOL_REGISTER row and the
  SAGUARO_TEST_BUILD_* reads are the base's). The diff's two SAGUARO_* literals are comments and produced no
  problem (one is the non-name shape `SAGUARO_<FAMILY>`, the other SAGUARO_MM3_RAM_HEADROOM_GB, which the CSV
  already carries). The tool's fix (re-run names_scan --csv, review) is housekeeping across other jobs' merges,
  outside this plan's diff - noted, not done, as the previous job noted check_env_ban's base red.

## Card runs owed (the plan's)

No card ran any of this; the parity tests are the CPU-side proof (the same trace / the same timings give the same
promotions / the same splits). What the cards owe, on the plan's list (MM3-ON-HOST.md:198-274, mangonel's 4 x T4 and
the 9070) with RULES.md:3's three measures (one chat, two chats, prompt reads) against the measured table at
MM3-ON-HOST.md:276-285 as the baseline - and the mm3-experts-145 report's owed runs stand beside them (the pool's
registration on the 4 x T4 and the 9070, the HIP elastic ranges on the 9070, the give-way / take-back answers):

1. **The promotions (step 1).** Over a real pack the same promotions as the old engine: the load's and the run's
   promotion activity (which pairs promote, when, into which slots) and decode speed at the baseline - the policy's
   decisions are bit-identical by construction (the parity test counts every promotion's forward, pair and slot, the
   pending count every forward, the declines, the evictions and the slot hits equal), and the run confirms it over a
   pack the trace does not cover.
2. **The lane's split (step 2).** The same staged counts at the measured timings: the load's "CPU lane vs staging
   (measured)" line showing the same staged count as the old engine at the same measured costs, and the three
   measures at the baseline - on **mangonel's 4 x T4** (2 NUMA nodes: the DECODE_HELP helper's two-link path, the
   helper pick on the node, the split halved between the links) and on the **9070** (AMD: `headroom_bytes`'s 16 GB
   path - the pool budget beside it unchanged, the TTM reasoning holding as step 3 of mm3-experts-145 recorded).
3. **The headroom reading (step 2).** The same value by parity (the override's shapes and the machine's totals all
   pinned); the 9070 run shows the pool and the KV host cache budgeted as before (the AMD 16 GB path), and any
   NVIDIA host the override and the tenth-of-the-RAM default reading as before.

## Out of scope, noted

- `src/mm3/mm3_tp.cu` keeps its own separate promotion scoring for the tensor-parallel path (`use_score` /
  `use_last`, `kDecay = 0.95f` / `kPromote = 1.8f` / `kMaxPending = 16`, tunable by sscanf at mm3_tp.cu:602, a
  different pending cap and a per-window horizon). The plan's item 4 named the single-card path (dm:3702-3731,
  :3795-3820); the TP path is port-map-mm3 territory and was left alone.
- `mm3_lane_plan.hpp` (LaneRetime, lane_default_workers, lane_workers_of_threads) stays OWN per ref/MAP-mm3.md:78 -
  pinned cardless by mm3_lane_plan_test; the decisions moved (cpu_lane.hpp), the cost-revising arithmetic did not.
- The names.csv regeneration and the base's check_env_ban red are other jobs' housekeeping (above); the plan's gate
  is the check's run, recorded with its evidence.

## Rules

No card run, no model start; only the targets the change touches built (mm3_engine, then saguaro-model + maya-mm3,
nice -j 6); the CPU tests run close to it, one module at a time for the steps (residency_test,
experts_residency_sim_test in step 1; mm3_lane_split_test in step 2), the plan's ctest gate whole. QFN and ds4 read
first for the same things (ds4_pcie.hpp's Costs/split shape for the measured-split placement, QFN's expert_source's
headroom parameter for the reading's shape); the inventions are named above (lane_stage's links/handoff shape,
headroom_bytes' override pair). Every change is behind the plan's own step; the shared additions are off for the
other families until measured (nothing else calls them). Output bit-identical where it can be - both moves are
like-for-like by construction and pinned by the parity tests. No new SAGUARO_* setting (the one env read stands in
its file and name). scratch/ for every log, build directory and driver (scratch/hip_changed.py); no /tmp writes
outside the tests' own; relative paths only, plus the brief's three (the venv python for the tools, nvcc 13.1, the
HIP toolchain's pins); no cd out of the worktree, no git stash, no pkill -f / pgrep -f; no sub-agents; git add by
named path only, never -A; one commit per step, no Co-Authored-By / Claude-Session / Assisted-by lines; nothing
pushed (the manager's job). This report and the plan are named in the shared git-dir's exclude (the standing
pattern): the plan stays untracked, the report is committed here by named path -f past it, disclosed.