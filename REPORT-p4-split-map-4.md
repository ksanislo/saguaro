# REPORT-p4-split-map-4.md - P4 item 1's fourth map pass: what is left in QFN main() after p4 units 1-19

Base: int-14j (saguaro/q1-int-14j = v1.4.0-beta.10, 28355857e - this worktree's HEAD), branch
saguaro/q1-p4-split-map-4. Units 14-19 are the reviewed or running branches saguaro/q1-p4-unit-14 .. -19,
read as if merged per the plan; section 1 records each one's state and the line numbers taken for units 16
and 19, which may still change (unit 16's move and unit 19's review both landed during this pass). Unit 13
is not in this base: its branch (tip 659cb2f03) is merged in q1-int-14k (d8d7a1556), a descendant of the
base the plan does not name - the map marks R30 accordingly and int-14k is the scan's heaviest CLEAN tip.
Same method and sections as ref/REPORT-p4-split-map-3.md: the region map of
engines/qfn/src/program/generate.cpp as it stands, the collision landscape at every active branch's current
tip, the next six units (20-25) ranked lowest-collision first with the expected conflicts between them, and
the count of what is left of main(). Map only - no code moves, no files changed but this report (plus
scratch/ artifacts).

## 1. What changed since the third map

- generate.cpp: 32,311 -> 32,367 lines (+56 net). The ba4dc3f9b..HEAD diff is 62 hunks (+306/-250): int-14i's
  merges (unit 9's obs move, mu-2-mac-drain, nc-n0-9, slot-alone-speed-14, p3-qe-refusals-reland,
  crash-paths-audit) and int-14j's merges (planner-metal-lines, mu-1-metal-ledger, turn-save-commit-miss,
  host-guarantee-l1-l2, paul-oom-followups, mac-setup-friction, nc-n0-4, nc-n0-5 + the integration fixes).
  The int-14i->int-14j diff alone (+175/-50) touched R01/R03/R05/R06/R07/R26/R32/R42/R52/R53/R74/R75 - none
  of the unit 14-19 regions (R16/R41/R59/R67/R71/R72), so every unit diff applies to this base cleanly.
- Unit 9 is merged (int-14i 3889e3cf4): R08's BatchStallWatch/BatchStallPhase + the stall readers + R20's
  two globals + R21's obs half moved to engines/qfn/src/obs/batch_stall.cpp + the include/strata/obs/
  header; the MOVED dict carries 12 entries at this base (R04/R08/R11/R12/R18/R19/R21/R22/R24/R31/R35/R63;
  R20's definition is co-located in batch_stall.cpp with its lit anchor resolving at its call sites per the
  dict's comment).
- Unit 13 (R30, the 628-line split search -> engines/qfn/src/exec/split_search.{hpp,cpp}): not in this base;
  merged in q1-int-14k (d8d7a1556). Its branch tip moved since map-3 (c49076de7 -> 659cb2f03, the mangonel
  HIP run closing review B1). The scan treats int-14k as the one voice (section 5).
- Units 14-19 (paths verified; each branch's diff read as the plan says):
  - Unit 14 - R41 -> engines/qfn/src/conv/session_identity.{hpp,cpp} as strata::conv (the 49-member
    SessionIdentityState; strata_conv a new static library in the GPU gate beside strata_mem): tip 947ba007f,
    review MERGE-WITH-NITS; generate.cpp -152 (32,242 -> 32,090 at its base).
  - Unit 15 - R67 -> engines/qfn/include/strata/serve/admission_parse.hpp (the twelve functions
    header-inline templates - BSlot/PfPart are main()-local types) + the engines/qfn/src/serve/admission_parse.cpp
    seat (strata_serve, GPU-gated): tip f146f7114, review MERGE-WITH-NITS; generate.cpp -297
    (32,242 -> 31,945).
  - Unit 16 - R72 -> engines/qfn/include/strata/serve/read_beat.hpp + the engines/qfn/src/serve/read_beat.cpp
    seat (strata_serve's second file): the move landed 3fc99a8ec DURING this pass (the branch carried unit
    15's merge for the C6 seam only when the scan ran); UNREVIEWED - its report, the suites and the platform
    checks "follow in the report's run" per the commit. generate.cpp -122. The map's 247-line R72 range runs
    to the `auto ms` line inside adm_multi_run's br_tick (the map's cut, mid-lambda): adm_multi_run's body
    (the map's R73) stays in main() with its br_gate/br_dec_* references qualified; no MOVED entry (R72's
    anchor adm_multi_run stays, the R20 precedent). Line numbers taken: R72 = 23643-23889 at this base
    (247 lines); the branch moved the region at its own coords (its first hunk 23246-23393 over int-14i +
    unit 15).
  - Unit 17 - R16 -> engines/qfn/src/exec/stage_serve.{hpp,cpp} as strata::exec (StageServe/StagePools
    templates over Drive; the serve_fn seam binds &drive_pool_stage before start(); strata_exec a new static
    library): tip 9f7a64480, review FIX-FIRST on the deferred HIP check -> the manager's note records the
    runs (HIP 91/91 + the CUDA sm_75 build); generate.cpp -116 (32,242 -> 32,126).
  - Unit 18 - R59's yarn_move -> engines/qfn/src/conv/yarn.hpp (strata::conv, header-only): tip 8568b6bf3,
    review FIX-FIRST on two grounds -> the manager's note records CUDA + HIP run by the manager and accepts
    the partial scope (F2): yarn_fit/slot_yarn/yarn_trim stay - each names a main()-owned type
    (Give/GpuStage/BSlot/GrowWait) that no header outside the file can name, and the review verified the
    wider scope infeasible as a move-only unit. generate.cpp -30 (+18/-48).
  - Unit 19 - R71 -> engines/qfn/src/sched/read_run.{hpp,cpp} as strata::sched (the 38-member ReadRunState;
    sync_stages/read/deeper + the five read-beat statics as first-call accessors; the admission tail - 183
    lines - stays): tip bee9be192 - the review (MERGE-WITH-NITS) landed DURING this pass; the code
    (e6a789b37) is unchanged since b688b9a3a. generate.cpp -201 (32,242 -> 32,041; 220 of the region's 403
    lines move). Line numbers taken: R71 = 23240-23642 at this base (the branch cites 23143-23545 at
    7dba61084, map-3 cited 23244-23646 at ba4dc3f9b - the same region at three bases).
  - As if all six are merged on this base: 31,449 lines, main() 2685-31449 (28,765 lines) - the per-unit
    deltas -152/-297/-122/-116/-30/-201 = -918; the five units' includes land pre-main (+5) and unit 17's
    -116 is all pre-main.
- q1-int-14k - the next integrator, a DESCENDANT of this base (98 commits; HEAD is its ancestor, not the
  other way round): the five merges in its plan's order - gate-plan-precheck (6830757d9; the engine's
  recorded facts, R27:24 + R01/R85/R10/R26), p3-delete-engine-refusals row 5 only (aa31ba313; the grow
  path's table-exhausted tail loses the refusal words, R57:7 - the manager's scope call, rows 1-4/6/7 wait
  on p3-delete-engine-refusals-2), p4-unit-13 (d8d7a1556; R30 -> exec/split_search), nc-n0-6 (80be0a09c;
  the MQA-256 library, no generate.cpp), spec-pipe-default-check with the default-flip reverted OFF
  (1e152b8fb; the enable-conditions report + the A/B script, no generate.cpp) + the two integration fixes
  (d2efa17d4 the ledger regeneration, 424956d5b the CHANGELOG). generate.cpp +204/-663 -> 31,908; with
  units 14-19 as well: 30,990. Its report (REPORT-int-14k.md) records the checks: qfn 181 tests (175 passed
  + 4 skips + the known NUMA pair), serve 2460, tools 3833 with the known 3 + the load flakes, the CUDA
  sm_75 build rc 0, the HIP check 97/97 on the merged tree.
- The map-3 active set: merged into the base since - planner-metal-lines, mu-1-metal-ledger,
  turn-save-commit-miss, host-guarantee-l1-l2, paul-oom-followups, mac-setup-friction, nc-n0-4, nc-n0-5
  (their R32/R26/R03/R07/R06/R01/R42/R53/R52/R75/R74 spans are now base; map-3's R42/R53/R75 deferrals
  lifted except the CONFLICT set on them). Still active: the EP group (q1-qwen4-ep-build + q1-card-ep, the
  same spans - one voice), q1-takeover-dead-code (tip drifted 8554ec56a -> d3b29a377: item 3's
  SAGUARO_SLOT_ADMIT env drop + the report + the manager's note; the generate.cpp spans unchanged -
  R64:129/R65:81/R54:54/R78:47/R52:35 + R76:29/R53:14/R82:4/R57:3/R75:1/R01:1), q1-hip-batch-fault-grow,
  q1-port-hip-kv-graphs, q1-p125p-relief-log, q1-mac-arena-pressure, q1-f4-picture-identity, the 13
  CONFLICT branches and the CLEAN-nochange set.
- New since map-3: q1-batch-logit-bias + q1-mac-batch-logit-bias (the request's logit_bias= key through
  adm_parse/AdmReq + the verifier's set_slot_logit_bias - R67:8/R71:2/R72:3/R73:3/R76:3/R57:2 + R62:4 on
  the CUDA/HIP arm; THE collision with units 15/16's regions - section 11's Q4), q1-slot-cvec-honour
  (stacked on takeover-dead-code: cvec=0 honoured in batch slots - the AdmReq.cvec + adm_parse reads at
  R67, the consumption in the admission path at R69/R70, plus the takeover deletion; CONFLICT),
  q1-port-park-stage0-device-14 + q1-park-stage0-device (the stage-0 card selection through the audited
  paths - R76:11/R77:11/R42:10/R41:2/R43:1/R55:1/R64:1/R78:1/R82:1; the -14 port CLEAN, the original
  CONFLICT - the manager picks), q1-batch-primary-device (eslot_dev the one helper every slot site asks -
  R81:4/R31:3/R42:3/R53:3/R32:2/R40:1/R58:1/R64:1/R75:1/R80:1), q1-gate-plan-precheck (merged in int-14k),
  q1-p3-delete-engine-refusals-2 (rows 1/2/3/4/6/7 - the slot budget's env read at R05/R28 + the admission
  memory refusal becoming a wait at R57/R53/R55; CONFLICT, and its review landed during this pass
  FIX-FIRST on plan-conformance - rows incomplete), the 1.3.x release line (q1-rel13x-fwd, q1-rel-1312-rc1,
  q1-rel-1312-final, q1-int-1312d/e - the residue carrying park-stage0-device + cuda-batch-penalties +
  mac-sampling).
- generate.cpp at this base: 32,367 lines; `int main` @2796; the serve loop's `for (;;) {` @25948; the file
  ends at 32367 (teardown, R84). main() spans 2796-32367 = 29,572 lines. As if units 14-19 are merged:
  31,449 lines, main() 2685-31449 (28,765 lines).

## 2. Files

- `REPORT-p4-split-map-4.md` - this report. Force-added: the shared info/exclude names this exact file
  (`.git/info/exclude:2037`, confirmed with `git check-ignore -v`); the house pattern for reports.
- No source file changed. scratch/ artifacts (all under scratch/, per the constraint):
  - `scratch/p4map4/P4-SPLIT-MAP.md` - the first map, via `git show saguaro/q1-p4-split-map:docs/dev/P4-SPLIT-MAP.md`.
  - `scratch/p4map4/remap.py` + `mapped.tsv` - the re-anchoring (section 3's method).
  - `scratch/p4map4/density.py` + `density.tsv` - the per-region dev/env counts at HEAD.
  - `scratch/p4map4/scan_branches.sh` + `unmerged_gen.txt` - the branch scan (83 refs with unmerged
    generate.cpp commits, 58 unique tips).
  - `scratch/p4map4/simulate.py` + `sim_results.txt` + `full_spans.py` + `collision_union.py` +
    `region_collisions.tsv` - the 51 merge simulations and the section-5 tables.
  - `scratch/p4map4/beta9_to_head.diff` + `int14i_to_head.diff` + `unit{14,15,17,18,19}_gen.diff` - the
    diffs read (the plan's `git diff <their base>..saguaro/q1-p4-unit-N`).
  - `scratch/p4map4/unit_branches.txt` + `unit19_review.txt` + `int14k_report.txt` - the unit-branch and
    int-14k survey.
  - `scratch/p4map4/check.txt` + `regionmap_current.json` - `tools/gen_region_map.py --check` / `--json` output.
  - `scratch/p4map4/cmake_configure.log` + `cpu_build.log` - the CPU build's logs (build dir scratch/build-cpu).
  - `scratch/p4map4/hip_check.log` - the HIP syntax check's log.
  - `scratch/p4map4/region_table.py` + `status.tsv` + `region_table.md` + `branch_table.md` - the
    section-4/5 tables' raw output.

## 3. The shape of generate.cpp at this base

32,367 lines. `int main` @2796; the serve loop's `for (;;) {` @25948; the file ends at 32367. As if units
14-19 are merged (the deltas in section 1): 31,449 lines, main() 2685-31449.

Re-anchoring method (map-3's, re-run). Map-3's 88 region boundaries (ba4dc3f9b coords) were mapped through
the base->HEAD diff exactly: the 62 hunks' 416 context lines give old->new pairs; a boundary on a context
line maps exactly, one on a changed line pins to the next context line's new position (hunk end if none
follows in the hunk); lines outside hunks shift by the piecewise delta of the hunks before them.
Verification: the three sanity anchors exact (int main 2916->2796, serve loop 25892->25948, file end
32311->32367); the tool's anchors all fall inside their mapped ranges (79 checked - the 12 MOVED regions
resolve at their new homes; the five apparent failures are lit-anchor artifacts, not mapping errors: R01's
def@4360 and R88's def@12585+ are call sites, R91's def@9879 is a comment mention inside R33's range, R16's
def@1553 is the `struct StageServe;` fwd decl that is R14's first line by the map's own contents, and R20's
def@26195 is the `strata::obs::g_req_vram_free_mib.store` call site the MOVED dict's comment names). Region
ranges are map-3's cuts carried through the mapping; a few boundaries are approximate where the file grew
inside a region (R42 +6, R53 +38, R56 +48, R75 +60 - all real growth from the int-14i/int-14j merges, not
mapping error). The R74/R75 cut (25055) is map-2's and now sits mid-lambda: paul-oom/host-guarantee's
`foreign_host_tick` (25046-) straddles it - section 7's unit 20 discloses the seam.

Tool re-anchor. `tools/gen_region_map.py --check`: rc=0, every anchor resolves, the 12 MOVED regions
(R04/R08/R11/R12/R18/R19/R21/R22/R24/R31/R35/R63) resolve at their new homes. Quirk found: `--file` with a
RELATIVE path breaks the MOVED fallback (the `path == DEFAULT_FILE` comparison at gen_region_map.py:285 -
12 anchors report MISSING); the default invocation (the default file IS generate.cpp) or an absolute path
is required. Map-3's section 9 cited `--file engines/qfn/src/program/generate.cpp --check` at rc=0; the
check passes without --file (section 9 records this pass's exact command).

Counts: 91 first-map regions; 12 fully or partially moved in HEAD (the MOVED dict + R20's co-located
definition); 6 more move with the unit 14-19 branches as-if (R16/R41/R67/R71 whole; R59's yarn_move and
R72's read-beat partial); R30 moves with unit 13 (merged in int-14k); the moved regions leave seats in the
file - R08's SwapHome seat (606-679), R21's device half (1895-1987), R31/R38/R61/R63's unit 3-7 slivers,
the R18/R19/R20/R22/R24/R35 comment/using seats; 88 regions have lines; 41 of those are collision-free
across all 51 active tips (section 5's zero cells) + R04/R11/R12 fully moved.

## 4. The region map

Columns: `cur` = the range at HEAD (int-14j; map-3's cuts through section 3's mapping). `dev` = lines
matching `cuda|CUDA|Cuda|\.dev\b|[Dd]evice` (the house grep); `env` = lines containing `getenv`.
`unit`/`contents` carried from map-3 (units 14-19 changed only the moved rows' status; R41/R59/R67/R71/R72's
contents grew since - unit 16's landing and unit 19's seam are in the status column). `status` = MOVED
(unit, in HEAD), in review / running (unit 14-19 branch), partial (units 3-7), or "-". `collisions` = the
union of the 51 active tips' CLEAN-branch hunks in HEAD coordinates (section 5); "-" = zero across all; a
CONFLICT branch targeting the cell is named in the status column. R04/R11/R12 are fully moved and carry no
seat row (map-3's table omitted them too).

| Reg | cur | lines | dev | env | unit | contents | status | collisions (worst:lines) |
|---|---|---|---|---|---|---|---|---|
| R01 | 1-292 | 292 | 9 | 0 | platform/ (dissolves) | includes + `strata::metal_engine` fwd decls | - | 6 br: q1-int-14k:4,q1-qwen4-ep-build:2,q1-card-ep:2,q1-hip-batch-fault-grow:2,q1-gate-plan-precheck:2,q1-takeover-dead-code:1 |
| R02 | 293-306 | 14 | 1 | 0 | gpu/ | `under_wddm` - the WDDM pin cap (static `dxg`) | - (gpu/ micro-leaf; WDDM pin cap) | - |
| R03 | 307-319 | 13 | 3 | 0 | mem/ | `vram_free_note` (`cudaMemGetInfo`) | - (mem/ micro-leaf; cudaMemGetInfo, device-typed) | - |
| R05 | 332-500 | 169 | 2 | 15 | config/ | the env-switch readers: `elastic_slots_mode/give/idle`, `mtp_reserve_plan_env`, `pipe_byield_nodrain_env`, `ckpt_pool_env`, `slot_grid_buckets_env`, ... (read-once statics) | - (config/ env-switch readers; P6's) | 2 br: q1-qwen4-ep-build:2,q1-card-ep:2 |
| R06 | 498-569 | 72 | 13 | 2 | mem/ | `pin_blobs_on`, `adapt_copy_h2d`, `pin_blobs`, `unpin_blobs` | - (mem/; mu-1's merge touched it) | - |
| R07 | 569-606 | 38 | 0 | 2 | gpu/ (Metal) | `metal_vram_parts` | - (gpu/ Metal; mu-1 dropped window_vram_parts) | - |
| R08 | 606-679 | 74 | 12 | 2 | obs/ + exec/ | `BatchStallWatch`/`BatchStallPhase` (stall scopes) + `SwapHome` (cudaStream_t member - stays) | MOVED unit-9 -> obs/batch_stall (in HEAD); seat = SwapHome + pipe_dbg_env | - |
| R09 | 1128-1178 | 51 | 0 | 0 | config/ | `apply_repeatable` + its doc block | - (config/ micro-leaf; P6's) | - |
| R10 | 1179-1532 | 354 | 18 | 0 | app/ | `usage` | - (app/ usage) | 3 br: q1-int-14k:2,q1-gate-plan-precheck:2,q1-f4-picture-identity:2 |
| R13 | 1533-1552 | 20 | 0 | 0 | config/ | `parse_i64_list` | - (config/ micro-leaf; P6's) | - |
| R14 | 1553-1722 | 170 | 0 | 0 | exec/ | `StageServe` fwd + the Drive comment, `Drive`, `SplitDrive` | - (exec/ Drive; qwen4-ep-build's territory) | 2 br: q1-qwen4-ep-build:8,q1-card-ep:8 |
| R15 | 1567-1714 | 148 | 0 | 0 | exec/ | `drive_pool`, `drive_pool_multi`, `drive_fold`, `drive_sync`, `drive_pool_stage`, `drive_pool_split` | - (exec/ drive_pool*; qwen4-ep-build's territory) | 2 br: q1-qwen4-ep-build:8,q1-card-ep:8 |
| R16 | 1723-1869 | 147 | 2 | 0 | exec/ | `StageServe` (the CPU-lane serve thread) + `StagePools` | in review (unit-17 branch): StageServe/StagePools/spin_pause move to exec/stage_serve.{hpp,cpp} (strata::exec, templates over Drive); generate.cpp -116 | - |
| R17 | 1870-1893 | 24 | 7 | 0 | model/+experts/+exec (split) | `GpuStage` (the four-unit struct; the map's Q1 split decision) | - (model/+experts/+exec split; the map's Q1) | - |
| R18 | 1894-1895 | 2 | 0 | 0 | platform/ | ram_note/MemSample/mem_sample moved | MOVED unit-8 -> platform/host_telemetry (in HEAD; 2-line seat) | - |
| R19 | 1895-1895 | 1 | 0 | 0 | platform/ | file_tier_activity/drive_read_gbps/stage_text/on_rotational_disk/disk_wait_threads/launch_blocking moved | MOVED unit-8 -> platform/host_telemetry (in HEAD; 1-line seat) | - |
| R20 | 1895-1895 | 1 | 0 | 0 | mem/ | `g_req_vram_free_mib` + `kVramSafeMib` (move with unit 9 - obs/) | MOVED unit-9 -> obs/batch_stall.cpp (in HEAD; both globals moved; the lit anchor resolves at its call sites per the MOVED dict's comment) | - |
| R21 | 1895-1987 | 93 | 18 | 1 | obs/ + experts/ | `stall_report` + `adapt_nowait/lag/overlap/evict_sync` (move with unit 9); `mem_mark`/`res_check`/`res_patch_pairs`/`res_pairs_alloc` stay (device) | MOVED unit-9 (obs half) -> obs/batch_stall.cpp (in HEAD); seat = the device half (mem_mark/res_*) | - |
| R22 | 1987-1992 | 6 | 1 | 0 | conv/ | JobThread/ConvStreams/ConvSyncScope/ConvCheckpoint/CheckpointPool moved | MOVED unit-10 -> conv/checkpoint.hpp (in HEAD; seat = the pointer comment + using-declarations) | - |
| R23 | 1993-2316 | 324 | 28 | 4 | exec/ | `StageThreads` (stage worker threads) | - (exec/ StageThreads; device) | - |
| R24 | 2066-2067 | 2 | 0 | 0 | model/ | load_control_vectors moved | MOVED unit-11 -> model/control_vectors (in HEAD; 2-line seat) | - |
| R25 | 2068-2372 | 305 | 29 | 4 | platform/ + exec/ | `pcie_auto_split_ok`, `pcie_fast_link_enabled`, `g_last_h2d_gbps`, `probe_pcie_h2d_gbps`, `pcie_frac_for_gbps`, `measure_pool_affinity`, `PcieAuto` | - (platform/+exec/; device) | - |
| R26 | 2373-2795 | 423 | 70 | 6 | gpu/ + platform/ + obs/ | `ple_direct_rows_per_s`, `prime_hw_queues`, `batch_graph_layouts`, `wide_window_cap`, `vram_short`, `device_poisoned`, `arena_malloc_wait`, the ring/fatal traces | - (gpu/+platform/+obs/; planner-metal-lines merged) | 2 br: q1-int-14k:2,q1-gate-plan-precheck:2 |
| R27 | 2796-3648 | 853 | 27 | 9 | app/ + serve/ + gpu/ | main start: log-async, build stamp, kernel preload, `--gpu`, stdout fd swap | - (app/ main start; gate-plan-precheck's R27:24 merged in int-14k) | 3 br: q1-int-14k:24,q1-gate-plan-precheck:24,q1-f4-picture-identity:2 |
| R28 | 3648-5466 | 1819 | 139 | 35 | config/ + exec/ | flag resolution: layer split, primary device, prefill, `pcie_balance`, `add_foreign`, `card0`, `why_text` | - (config/+exec/ flag resolution; qwen4:7; p3-qe-2 CONFLICT's row 1 reads the env here) | 2 br: q1-qwen4-ep-build:7,q1-card-ep:7 |
| R29 | 5466-5945 | 480 | 56 | 9 | model/ | `take` (the PLE hash constants), `load_stage_weights`, stage carving begins | - (model/; qwen4:2) | 2 br: q1-qwen4-ep-build:2,q1-card-ep:2 |
| R30 | 5946-6573 | 628 | 21 | 10 | exec/ | the split search: 25 lambdas (`gdn_snapshot_bytes`...`stage_of`), PartStat, kAutoLendPct - region-local | in review (unit-13 branch, merged in q1-int-14k d8d7a1556): the whole search moves to exec/split_search.{hpp,cpp} | 1 br: q1-int-14k:629 |
| R31 | 6886-7032 | 147 | 3 | 2 | sched/ + conv/ | remainder: `slot_drop`, `bslot_ss`, the carve loop, the env IIFEs (`batch_groups_for`/`slots_in_windows` moved by units 3-4) | partial: units 3-4 moved batch_groups_for/slots_in_windows/resolve_groups_auto (seat) | 1 br: q1-batch-primary-device:3 |
| R32 | 7033-7912 | 880 | 70 | 10 | conv/ + spec/ + mem/ + sched/ | the slot-budget / give-order / solo-mode / MTP / fast-lane resolution, `fast_lane_max`, `mtp_pass_idle`, `solo_host_fit`, `back_whole` | - (conv/+spec/+mem/+sched/; planner merged; mp4/metal-slot CONFLICT) | 1 br: q1-batch-primary-device:2 |
| R33 | 8794-9894 | 1101 | 97 | 16 | experts/ | `xcache`, `shrink_to`, `cache_bytes`, `read_batch`, `fill_sized`, `fill_stage`, `helper_holds` | - (experts/; qwen4:11; device 97) | 3 br: q1-qwen4-ep-build:11,q1-card-ep:11,q1-int-14k:2 |
| R34 | 10039-10709 | 671 | 38 | 2 | sample/ + model/ + experts/ + obs/ | the graphs' capture re-capture, `graphs_stale`, `run_head`, `put_input`, `res_put`, `host_res`, the per-token accumulators, the pinned share | - (sample/+model/+experts/+obs/; int-14k:1; device) | 1 br: q1-int-14k:1 |
| R35 | 10710-10762 | 53 | 0 | 1 | mem/ | slots_from_bytes...add moved | MOVED unit-12 -> mem/chunk_plan (in HEAD; seat = the ChunkPlanState construction + injected readers + call sites) | - |
| R36 | 10763-11001 | 239 | 20 | 2 | mem/ + conv/ | `kvg_start`, `kvg_ensure`, `heat`, `freeable`, `kvg_trim` (the elastic K/V) | - (mem/+conv/ elastic K/V; port-hip-kv-graphs:2) | 1 br: q1-port-hip-kv-graphs:2 |
| R37 | 11002-11860 | 859 | 40 | 21 | experts/ | `adapt_async_off`, `decide_split_ring`, `share_default_ok`, `cache_slots_for`, `fits_one/fits`, `ring_room`, `old_pick`, `scan`, `probe` | - (experts/; device 40) | - |
| R38 | 11854-12135 | 282 | 32 | 8 | sched/ | remainder: `init_prompt_paths`, `own_fits` (`prompt_pool_of` moved by unit 5) | partial: unit 5 moved prompt_pool_of (seat) | - |
| R39 | 12136-12639 | 504 | 93 | 2 | model/ + turbo/ + exec/ | `ram_upload`, `fold_skip_usage`, `turbo_take`, `stage_ver`, `pcie_num_of`, `stage_dev`, `p2p_ok`, `p2p_handoff` | - (model/+turbo/+exec/; qwen4:2) | 2 br: q1-qwen4-ep-build:2,q1-card-ep:2 |
| R40 | 12640-13057 | 418 | 37 | 3 | spec/ + sched/ | `free_slot_mtp_rows`, `pl_prepare`, `pl_drain`, `adopt_msg_tail`, `drop`, `env_num` | - (spec/+sched/; mac-arena:3, int-14k:1, batch-primary:1) | 3 br: q1-mac-arena-pressure:3,q1-int-14k:1,q1-batch-primary-device:1 |
| R41 | 13058-13272 | 215 | 2 | 1 | conv/ + spec/ | `session_identity`, `CkptUsage`/`ckpt_use`, `ParkFrom`/`park_ss`/`park_draft`, `disk_checks_of`, `state_of` | in review (unit-14 branch): session_identity/ckpt_use/ParkFrom/park_ss/park_draft/disk_checks_of move to conv/session_identity.{hpp,cpp} (strata::conv); generate.cpp -152; the spill_skip_rewind block stays (R42's) | 1 br: q1-port-park-stage0-device-14:2 |
| R42 | 13273-14064 | 792 | 18 | 6 | conv/ + sched/ + spec/ | `admit`, `spill_from`, `state_keep`, `state_key/run_print/print/note/check`, `turn_capture`, `keep_of`, `spill_current`, `park_body`, `spill`, `draft_of`, the RAM-gate admission pass | - (conv/+sched/+spec/; p125r CONFLICT + port-park:10 + batch-primary:3) | 2 br: q1-port-park-stage0-device-14:10,q1-batch-primary-device:3 |
| R43 | 14065-14223 | 159 | 1 | 0 | conv/ + serve/ + obs/ | `live_from_checks`, `park_current`, the `pp_*` timers, `rhb_print`/`rhb_solo`/`rhb_solo_piece` | - (conv/+serve/+obs/; port-park:1 + park-stage0 CONFLICT flag; the split decision) | 1 br: q1-port-park-stage0-device-14:1 |
| R44 | 14222-14494 | 273 | 11 | 2 | conv/ + gpu/ | `nonfinite_hit`, `imgs_below`, `gpu_sync_ok`, `main_writers`, `checkpoint_at` with its save/evict body | - (conv/+gpu/; zero) | - |
| R45 | 14495-15055 | 561 | 54 | 13 | spec/ + mem/ + experts/ | the `SAGUARO_SPLIT_MTP_BATCH` preamble, `prompt_draft_kv`, `env_i`, `pcie_auto_step`, `num_of`, `res_upload`, `lazy_land`, `apply_pending`, `res_sync` | - (spec/+mem/+experts/; int-14k:1) | 1 br: q1-int-14k:1 |
| R46 | 15056-15646 | 591 | 44 | 2 | experts/ | `adapt`, `home_of`, the `a_*` state machine, `adapt_tick`, `adapt_quiesce`, `save_profile` | - (experts/; int-14k:3 + mp5 CONFLICT; device 44) | 1 br: q1-int-14k:3 |
| R47 | 15647-15918 | 272 | 9 | 2 | serve/ | `StdinShared`, the stdin reader thread + `getline_fd`, `next_line`, `tr` | - (serve/; f10 CONFLICT) | - |
| R48 | 15919-16230 | 312 | 23 | 4 | serve/ + mem/ + spec/ + sample/ | `env_on`, `vram_line`, `mtp_on`, `slot_state`, `sample` | - (serve/+mem/+spec/+sample/; device 23) | - |
| R49 | 16231-16448 | 218 | 16 | 5 | mem/ (vision loan) | `vl_mapped`, `vl_mtp_on`, `vl_slotf`, `vl_add`, `vl_split`, `relend`, `fits` | - (mem/ vision loan; zero; M18 gate lifted) | - |
| R50 | 16448-16703 | 256 | 7 | 0 | serve/ + turbo/ + sched/ | `vram_command`, `slot_turbo`, `adm_first` | - (serve/+turbo/+sched/; onemode CONFLICT) | - |
| R51 | 16569-16665 | 97 | 0 | 0 | conv/ + sched/ (split) | `BSlot` (the two-unit struct; the map's 4.1 split), `bs`, `slot_skip_live` | - (conv/+sched/ split; the map's 4.1; Q1) | - |
| R52 | 16704-16999 | 296 | 3 | 4 | obs/ + sched/ + serve/ | `bdone_stats`, `bdone_say`, `batch_stat_line`, `report_batch_window`, `plan_slot/plan_round/learn_round`, `try_next_line` | - (obs/+sched/+serve/; takeover:35 + port-lookup CONFLICT) | 1 br: q1-takeover-dead-code:35 |
| R53 | 17000-17497 | 498 | 34 | 2 | mem/ + obs/ + conv/ | `direct_slot_copy`, `sync_all`, `failed`, `eslot_dev`, `slot_mem_note`, `kmem_note`, `budget_keep` | - (mem/+obs/+conv/; takeover:14 + batch-primary:3 + p3-qe-2 risk) | 2 br: q1-takeover-dead-code:14,q1-batch-primary-device:3 |
| R54 | 17498-17730 | 233 | 23 | 0 | mem/ (Broker/give-way) | `give_top`, `give_upload`, `give_body`, `freeable`, `heat`, `give`, `fresh_room`, `rest_candidate/rest_one`, `slot_wake`, `give_parallel`, `take_back` | - (mem/ Broker/give-way; takeover:54) | 1 br: q1-takeover-dead-code:54 |
| R55 | 17731-17940 | 210 | 13 | 1 | experts/ + sched/ | the `SAGUARO_XCACHE_VERIFY` preamble, `xcache_verify`, `slot_fit`, `fits`, `slots_low_water`, `free_to_driver` | - (experts/+sched/; hip:3 + port-park:1 + p3-qe-2 risk) | 2 br: q1-hip-batch-fault-grow:3,q1-port-park-stage0-device-14:1 |
| R56 | 17941-18687 | 747 | 47 | 2 | mem/ + conv/ | `env_mib` + the VRAM-floor constants, `vlen_consume`, `floor_of`, `vram_floor`, `giveway_step`, `vlen_tick`, `kv_window_step`, `slot_follow_cells`, `slot_residency_restart`, `elastic_idle`, `give_tail` | - (mem/+conv/; zero now - mu-2/int-14i merged; device 47) | - |
| R57 | 18910-19313 | 404 | 16 | 0 | sched/ | `slot_admit_fit`, `slot_end`, `slot_grow_or_end` | - (sched/; int-14k:7 (p3-qe row 5, merged there) + takeover:3 + p3-qe-2 + check-longctx CONFLICT) | 5 br: q1-int-14k:7,q1-takeover-dead-code:3,q1-batch-logit-bias:2,q1-mac-batch-logit-bias:2,q1-hip-batch-fault-grow:2 |
| R58 | 19313-19418 | 106 | 14 | 0 | conv/ | `copy_to_slot`, `copy_from_slot`, `copy_slot_into` | - (conv/; batch-primary:1) | 1 br: q1-batch-primary-device:1 |
| R59 | 19419-19553 | 135 | 2 | 1 | conv/ + model/ | `yarn_fit`, `yarn_move`, `scale`, `slot_yarn` (the YaRN K/V rows) | partial (unit-18 branch): yarn_move moves to conv/yarn.hpp (strata::conv); yarn_fit/slot_yarn/yarn_trim stay (each names a main()-owned type - the review's F2, the manager accepted the partial); generate.cpp -30 | - |
| R60 | 19554-20216 | 663 | 13 | 3 | sample/ + experts/ + spec/ | `stage_verifier`, `gm`, `adapt_land`, `fl_dump_first`, `fl_verdict`, `pm_verdict`, `pm_collect` | - (sample/+experts/+spec/; qwen4:4 + cuda-batch-penalties CONFLICT) | 2 br: q1-qwen4-ep-build:4,q1-card-ep:4 |
| R61 | 20217-20298 | 82 | 0 | 0 | sched/ | remainder: `landed`, `group_active`, `end_slots_vram` (`regroup` moved by unit 6) | partial: unit 6 moved stage_quiet/regroup (seat; device-struck) | - |
| R62 | 20299-20760 | 462 | 15 | 0 | sched/ | `pump`, `lane_in`, `pipe_drain` | - (sched/; batch-logit-bias:4 + device) | 1 br: q1-batch-logit-bias:4 |
| R63 | 20764-20811 | 48 | 11 | 0 | sched/ | remainder: `add_main_streams` (`decode_turn` moved by unit 7) | partial: unit 7 moved decode_turn (seat; device) | - |
| R64 | 20812-21018 | 207 | 21 | 0 | conv/ | `persist_slot`, `takeover_save/restore/land/tick` | - (conv/; takeover:129 + slot-cvec CONFLICT's deletion rides it) | 3 br: q1-takeover-dead-code:129,q1-port-park-stage0-device-14:1,q1-batch-primary-device:1 |
| R65 | 21019-21347 | 329 | 11 | 4 | experts/ + exec/ | `launch`, `refill_issue/wait/one/refill/refill_lazy` | - (experts/+exec/; takeover:81 + qwen4:1) | 3 br: q1-takeover-dead-code:81,q1-qwen4-ep-build:1,q1-card-ep:1 |
| R66 | 21348-21649 | 302 | 9 | 7 | mem/ (loans) | `lend_want`, `stage_covers`, `lend` | - (mem/ loans; zero) | - |
| R67 | 21650-21968 | 319 | 0 | 0 | serve/ + sched/ | `cy_yield_line`, `AdmReq`, `adm_parse`, `img_decoding`, `conv_place` (the conv-identity placement), `adm_decide`, `adm_take`, `adm_bstop`, `adm_lines`, `read_share_set`, `ShareScope`, `read_share_now`, `adm_lend_covers`, `lent_reaches` | in review (unit-15 branch): cy_yield_line..lent_reaches + AdmReq/ShareScope move to strata/serve/admission_parse.hpp (header-inline templates) + the src/serve/admission_parse.cpp seat (strata_serve); generate.cpp -297; batch-logit-bias:8 + slot-cvec-honour CONFLICT target it | 2 br: q1-batch-logit-bias:8,q1-mac-batch-logit-bias:8 |
| R68 | 21969-22001 | 33 | 2 | 1 | model/ + sched/ | `stage_prefill`, `stage_ss`, `stage_stream` (cudaStream_t), `slot_writers`, `stage_writers` (ConvStreams), `adm_thread_cpus`, `adm_chunk_cap` | - (model/+sched/; behind R17's Q1) | - |
| R69 | 22002-22719 | 718 | 9 | 0 | sched/ + conv/ + spec/ + serve/ | `adm_loan`, `adm_host_point`, `adm_stage_ms`, `rhb_slot`, `slot_grid_settle`, `keep_stopped_read`, `adm_keep_checkpoints`, `bra_kept`, `adm_find_short`, `adm_deepest_slot`, `adm_held`, `restore_tight`, `adm_saved`, `slot_restore`, `give_back`, `part`, `draft`, `adm_seat`, `adm_load_images` | - (sched/+conv/+spec/+serve/; slot-cvec-honour CONFLICT targets it) | - |
| R70 | 22720-23239 | 520 | 19 | 2 | sched/ + model/ + serve/ | `adm_prepare`, `refuse`, `no_room`, `pre`, `note`, `adm_source`, `mrope_back_to_identity`, `adm_read` | - (sched/+model/+serve/; slot-cvec-honour CONFLICT targets it; the admission tail unit 19 left) | - |
| R71 | 23240-23642 | 403 | 18 | 3 | sched/ | `sync_stages` (ConvSyncScope + device_sync), `read` (checkpoint_restore/session_zero/drafter/yarn), `run`, `deeper` | in review (unit-19 branch; review MERGE-WITH-NITS at bee9be192): sync_stages/read/deeper + the five read-beat statics move to sched/read_run.{hpp,cpp} (strata::sched); the admission tail (183 lines) stays; generate.cpp -201; batch-logit-bias:2 + slot-cvec-honour | 2 br: q1-batch-logit-bias:2,q1-mac-batch-logit-bias:2 |
| R72 | 23643-23889 | 247 | 4 | 1 | serve/ + sched/ | `br_env_ms` + the `br_dec_*` statics + `br_gate` (BrGate), `fl_take` (the fast lane), `pre`, `adm_multi_run` | running (unit-16 branch, move landed 3fc99a8ec during this pass, unreviewed - its report/checks follow): br_env_ms + the br_dec_* statics + br_gate + fl_take + pre move to strata/serve/read_beat.hpp + the src/serve/read_beat.cpp seat (strata_serve's second file); adm_multi_run's body stays (the map's R73) with qualified references; no MOVED entry (the anchor stays, the R20 precedent); generate.cpp -122; batch-logit-bias:3 + slot-cvec-honour CONFLICT target it | 2 br: q1-batch-logit-bias:3,q1-mac-batch-logit-bias:3 |
| R73 | 23890-24772 | 883 | 13 | 0 | sched/ + serve/ | `ms`, the read-beat gate + `GateOff` + the loan sizing + the piece cap, `take`, `make_piece`, `queue_pieces`, `finish`, `at`, `cy_done` | - (sched/+serve/; batch-logit-bias:3; after R67/R71's seams - unit 16 left adm_multi_run's body here) | 2 br: q1-batch-logit-bias:3,q1-mac-batch-logit-bias:3 |
| R74 | 24773-25055 | 283 | 3 | 0 | sched/ | `adm_run`, `take` | - (sched/; zero - paul-oom merged) | - |
| R75 | 25055-25947 | 893 | 19 | 1 | mem/ + conv/ + sched/ | `ram_pressure_tick`, `park_tick`, `turn_tick`, `kv_fingerprint`, `kv_print_take/check`, `kv_verify_tick`, `eidle_tick` | - (mem/+conv/+sched/; takeover:1 + batch-primary:1) | 2 br: q1-takeover-dead-code:1,q1-batch-primary-device:1 |
| R76 | 25948-26753 | 806 | 24 | 0 | serve/ + sched/ | the main `for(;;)`: `try_next_line`, `decode_turn`, `adm_run`, `refuse`, `moving`, `blocking`, `draft_of`, `solo_draft`, `state_of`, `admit` | - (serve/+sched/; takeover:29 + port-park:11 + batch-logit-bias:3 + qwen4:1 + onemode CONFLICT) | 6 br: q1-takeover-dead-code:29,q1-port-park-stage0-device-14:11,q1-batch-logit-bias:3,q1-mac-batch-logit-bias:3,q1-qwen4-ep-build:1,q1-card-ep:1 |
| R77 | 26754-27762 | 1009 | 26 | 4 | conv/ + model/ | `put`, `upload_mrope`, `starts_with`, `yarn_skip`, `tokens_match`, `consider/consider_deep`, the conversation fetch/restore block | - (conv/+model/; port-park:11 + onemode CONFLICT) | 1 br: q1-port-park-stage0-device-14:11 |
| R78 | 27763-28317 | 555 | 13 | 7 | sched/ (ReadPipeline/pregrow) | `off_path`, `windows_ok`, `read_windows_pl`, `fail`, `think_before`, `read_windows`, `slot_pregrow_start`, `read_part` | - (sched/ ReadPipeline/pregrow; takeover:47 + port-park:1) | 2 br: q1-takeover-dead-code:47,q1-port-park-stage0-device-14:1 |
| R79 | 28318-29029 | 712 | 13 | 11 | sched/ + mem/ | `run`, `run1`, `give_way`, `env_on`, `piece_now`, `piped_decode` | - (sched/+mem/; M15's give-way holds) | - |
| R80 | 29030-29199 | 170 | 5 | 2 | conv/ + model/ | `pin_checkpoint`, `solo_yarn_rows`, `yarn_cross`, `ctx`, `merge_from`, `prefill_multi_test` | - (conv/+model/; batch-primary:1) | 1 br: q1-batch-primary-device:1 |
| R81 | 29200-29618 | 419 | 10 | 2 | conv/ | `dev_of`, `zero_slot`, `hash_slot`, `mix/mixv/mixb`, `snap_slot`, `addf/addq`, `snap_diff`, `make_job`, `list` | - (conv/; batch-primary:4; device) | 1 br: q1-batch-primary-device:4 |
| R82 | 29619-30725 | 1107 | 14 | 7 | conv/ + mem/ | `dec_snap`, `pf`, `msd`, `hash_dev`, `hash_cells`, `kv_arrays`, `span` | - (conv/+mem/; takeover:4 + port-park:1) | 2 br: q1-takeover-dead-code:4,q1-port-park-stage0-device-14:1 |
| R83 | 30726-31249 | 524 | 16 | 0 | conv/ | `on_disk`, `delta_ok`, `to_write` | - (conv/; zero; after R42's TurnHold) | - |
| R84 | 31250-32367 | 1118 | 39 | 17 | app/ + experts/ + spec/ + gpu/ | `read_ids`, `apply_pending`, `adapt`, `draft_next`, `pf`, the teardown (session_graphs_free, the cudaFrees, `return 0`) | - (app/+experts/+spec/+gpu/ teardown; M21, last) | - |
| R85 | 680-1127 | 448 | 19 | 0 | config/ + app/ | `Options` (~200 fields - the file's central shared state) | - (config/+app/ Options; the magnet: int-14k:2, f4:2; P6's) | 3 br: q1-int-14k:2,q1-gate-plan-precheck:2,q1-f4-picture-identity:2 |
| R86 | 6574-6697 | 124 | 15 | 2 | exec/ + platform/ | post-split stage setup: the profile ranking, the `--layer-split auto` weight trim, the NUMA placement | - (exec/+platform/; int-14k:2 + qwen4:1) | 3 br: q1-int-14k:2,q1-qwen4-ep-build:1,q1-card-ep:1 |
| R87 | 6698-6869 | 172 | 25 | 3 | model/ + sched/ + config/ | the sessions' sizing: CUDA0's + each stage's session carved to its layer range, the qsa elastic reset + the batch/MTP env resolution | - (model/+sched/+config/; device 25) | - |
| R88 | 7913-7956 | 44 | 5 | 0 | sample/ + model/ + gpu/ | the logits buffer's allocation + the prefill-head alias binding + the additional contexts | - (sample/+model/+gpu/; cudaMalloc-typed) | - |
| R89 | 7957-8654 | 698 | 31 | 15 | experts/ + platform/ | the CPU expert pool + the resident arena + the pleauto tier decision + the pinning + the parallel load (`node_of`) | - (experts/+platform/; p125p:2 + int-14k:1; device 31) | 2 br: q1-p125p-relief-log:2,q1-int-14k:1 |
| R90 | 8655-8793 | 139 | 26 | 0 | mem/ + conv/ + obs/ | `HostReliefScope` + the slot storage + `back_whole` + the VRAM report | - (mem/+conv/+obs/; p125p:1) | 1 br: q1-p125p-relief-log:1 |
| R91 | 9895-10038 | 144 | 13 | 2 | spec/ + experts/ + model/ | the router copy + the lookahead drafter's setup + the expert-cache hit path + the routing trace/timing | - (spec/+experts/+model/; port-strata-c1 CONFLICT) | - |

## 5. The collision landscape

Method (map-3's, re-run at current tips). Every q1- ref (local + remote; 2,714 refs, 1,468 q1-) was scanned
for unmerged direct generate.cpp commits (`git rev-list --count HEAD..branch --
engines/qfn/src/program/generate.cpp`): 83 refs, 58 unique tips after dedupe, minus the plan's as-if units
14-19 (6 tips; unit-16's tip carries unit-15's commits) and unit-13's branch tip (its work is merged in
q1-int-14k - one voice at integration, its R30 span counted once via int-14k, map-3's precedent for
as-if-merged units) = 51 active tips. For each tip: `git merge-tree --write-tree --name-only HEAD tip`;
CONFLICT when generate.cpp is among the conflicted paths (a conflict in any other file does not count -
q1-f4-picture-identity's server.py/session_folder.hpp conflicts do not touch generate.cpp); otherwise the
merged file was extracted and diffed -U0 against HEAD's version: the hunks' old-side spans are the
branch's edits in HEAD coordinates; pure insertions span (a-1, a), straddling conservatively (map-2's
convention); a span's lines count into every region containing them (the R14/R15 overlap double-counts as
map-3's table did; a straddle splits at the cut - takeover's R64:129/R65:81). The 20 CONFLICT branches'
spans cannot be extracted this way; their commit subjects were read instead (notes below) - they are the
merge-debt set, resolved by the manager at integration.

| branch | tip | unmerged | merge | top regions touched (lines) |
|---|---|---|---|---|
| q1-rel13x-fwd | 3ad2cfefe | 6 | CONFLICT | - |
| q1-rel-1312-rc1 | 0bda25fb9 | 6 | CONFLICT | - |
| q1-rel-1312-final | acdd07ce6 | 6 | CONFLICT | - |
| q1-mp5-metal-yarn | 2b944f35f | 5 | CONFLICT | - |
| q1-int-140b4 | b5acf1c12 | 4 | CONFLICT | - |
| q1-int-140b5 | 71e3d1ca7 | 4 | CONFLICT | - |
| q1-park-stage0-device | 1cea037ee | 3 | CONFLICT | - |
| q1-slot-cvec-honour | f46cfc4f6 | 2 | CONFLICT | - |
| q1-p3-delete-engine-refusals-2 | 556706e20 | 2 | CONFLICT | - |
| q1-mp4-metal-parallel-p1p2 | d088540b0 | 2 | CONFLICT | - |
| q1-int-1312e | eaf1599f9 | 2 | CONFLICT | - |
| q1-cuda-batch-penalties | c16754bdd | 2 | CONFLICT | - |
| q1-check-longctx-one-token | f31b320a8 | 2 | CONFLICT | - |
| q1-p3-delete-engine-refusals | a0dfd1828 | 1 | CONFLICT | - |
| q1-metal-slot-draft-null | 670ef847a | 1 | CONFLICT | - |
| q1-port-strata-c1-drafting | 0abd52eac | 1 | CONFLICT | - |
| q1-port-lookup-drafter-skip | 41f324239 | 1 | CONFLICT | - |
| q1-p125r-save-swap | 640100de0 | 1 | CONFLICT | - |
| q1-onemode-review-a | c35617053 | 1 | CONFLICT | - |
| q1-f10-parallel-restores | 40f58460b | 1 | CONFLICT | - |
| q1-qwen4-ep-build | 8536cb8ed | 8 | CLEAN | R33:11, R14:8, R28:7, R60:4, R01:2, R05:2 |
| q1-card-ep | a7e75225e | 8 | CLEAN | R33:11, R14:8, R28:7, R60:4, R01:2, R05:2 |
| q1-int-14k | 0517248b3 | 6 | CLEAN | R30:629, R27:24, R57:7, R01:4, R46:3, R85:2 |
| q1-batch-logit-bias | 12b22d827 | 4 | CLEAN | R67:8, R62:4, R72:3, R73:3, R76:3, R57:2 |
| q1-port-park-stage0-device-14 | 1289d7425 | 3 | CLEAN | R76:11, R77:11, R42:10, R41:2, R43:1, R55:1 |
| q1-mac-batch-logit-bias | 4b2bde71b | 3 | CLEAN | R67:8, R72:3, R73:3, R76:3, R57:2, R71:2 |
| q1-hip-batch-fault-grow | 87360d57d | 2 | CLEAN | R55:3, R01:2, R57:2 |
| q1-takeover-dead-code | d3b29a377 | 1 | CLEAN | R64:129, R65:81, R54:54, R78:47, R52:35, R76:29 |
| q1-gate-plan-precheck | 068289ded | 1 | CLEAN | R27:24, R01:2, R85:2, R10:2, R26:2 |
| q1-port-hip-kv-graphs | 6dd3c282a | 1 | CLEAN | R36:2 |
| q1-p125p-relief-log | 6e1eaa597 | 1 | CLEAN | R89:2, R90:1 |
| q1-mac-arena-pressure | d93fb1afe | 1 | CLEAN | R40:3 |
| q1-f4-picture-identity | ea4d49e6f | 1 | CLEAN | R85:2, R10:2, R27:2 |
| q1-batch-primary-device | e06a20e8c | 1 | CLEAN | R81:4, R31:3, R42:3, R53:3, R32:2, R40:1 |
| q1-hc-fuse-solo-regress | bf6f12b54 | 3 | CLEAN-nochange | - |
| q1-hc-fuse-solo-regress-2 | 4a75099c4 | 3 | CLEAN-nochange | - |
| q1-card-1215g | fc4660176 | 3 | CLEAN-nochange | - |
| q1-card-1215b | fc6e9fda7 | 3 | CLEAN-nochange | - |
| q1-mac-beside-chunks | 80460396e | 2 | CLEAN-nochange | - |
| q1-u92b-ik2-port | 7d0d2650b | 1 | CLEAN-nochange | - |
| q1-mac-sampling | 9af1ee5cd | 1 | CLEAN-nochange | - |
| q1-int-1312d | a8f647bf4 | 1 | CLEAN-nochange | - |
| q1-disk-stall-writes | 1fc9f972d | 1 | CLEAN-nochange | - |
| q1-u92-merge | c2690d70e | 1 | CLEAN-nochange | - |
| q1-pr23-review | 36422e2b2 | 1 | CLEAN-nochange | - |
| q1-pr23-kernel-check | 5465e4127 | 1 | CLEAN-nochange | - |
| q1-pr22-review | 6d585525e | 1 | CLEAN-nochange | - |
| q1-mac-sampling | 05b31c050 | 1 | CLEAN-nochange | - |
| q1-int-p40-pr1923 | ef728ea11 | 1 | CLEAN-nochange | - |
| q1-int-1312d | 1e0d5109e | 1 | CLEAN-nochange | - |
| q1-card-burst-price | d51a09b80 | 1 | CLEAN-nochange | - |

Notes on the CONFLICT set: q1-int-140b4/140b5 are the 1.4.0-beta.4/5 integration lines (mac-slotgive,
metal-ctx-check, grow-or-wait, p40-dense - superseded by beta.10's own history, still conflicting);
q1-check-longctx-one-token is 1.3.x (the BADM refusal-classification comments - the takeover-path refusal
sites, R57/R60 territory); q1-cuda-batch-penalties touches the verifier's batch sampling (R60,
stage_verifier) and is ported onto the batch-logit-bias base as port-cuda-batch-penalties-14;
q1-f10-parallel-restores the stdin reader's prefetch (R47 - so R47's zero-cell is NOT clean: f10 edits
exactly there; M6 waits for it); q1-p125r-save-swap the turn-save spool (R42's session_log_capture site);
q1-onemode-review-a the wait_commit drain (R50:16448+, R76/R77's wait sites); q1-p3-delete-engine-refusals
(a0dfd1828) the grow path's table-exhausted tail (R57) - its row 5 is merged in int-14k (aa31ba313), the
tip conflicts against this base only because the base lacks row 5; q1-p3-delete-engine-refusals-2
(9f072b7ec, review landed this pass FIX-FIRST on plan-conformance - rows incomplete) rows 1/2/3/4/6/7:
the slot budget's env read (SAGUARO_ELASTIC_SLOTS_MIB, R05/R28) + the admission memory refusal becoming a
wait marked solo (R57/R53/R55); q1-port-lookup-drafter-skip the draft-slot wiring (R52's
active_total/sure_drafts sites); q1-port-strata-c1-drafting the SuffixDrafter's consensus lookup (the
drafter setup - R91/spec territory); q1-metal-slot-draft-null the Metal MTP residual-row copy (R32/R76);
q1-mp4/q1-mp5 the Metal --batch lift and the YaRN rotation table (R32; mp5's generate.cpp edits sit around
the adaptive tier's adapt(), R46); q1-slot-cvec-honour (f46cfc4f6, stacked on takeover-dead-code) the
cvec=0 honouring - the AdmReq.cvec + adm_parse reads (R67) + the consumption in the admission path
(R69/R70) + the takeover deletion it rides; q1-park-stage0-device (1cea037ee) the original of the -14 port
(same step 1/2/4 edits + step 4's test/CHANGELOG; the port is the in-tree clean report); q1-rel13x-fwd /
q1-rel-1312-rc1 / q1-rel-1312-final / q1-int-1312e the 1.3.x release line (the residue carrying
park-stage0-device + cuda-batch-penalties + mac-sampling); q1-mac-arena-pressure and q1-int-1312d are
1.3.x residue.

int-14k's spans are NOT new feature edits on those regions alone: R30:629 is unit 13's move (the branch's
own work, merged there), R27:24 + R01:4 + R85:2 + R10:2 + R26:2 are gate-plan-precheck's (merged there),
R57:7 is p3-delete-engine-refusals row 5 (merged there), and the single-line cells (R33:2/R34:1/R40:1/
R45:1/R46:3/R86:2/R89:1) are unit 13's merge-resolution call-site rewrites around R30's removal. Once
int-14k lands, those cells empty. The EP pair (q1-qwen4-ep-build + q1-card-ep) and the batch-logit-bias
pair (+ the mac variant) are likewise one voice each.

Heavy zones (do not move now): R52-R57 + R64/R65/R78 (takeover-dead-code deletes 129/81/54/47/35 lines
there - the deletion is still unmerged, tip d3b29a377; slot-cvec-honour's CONFLICT rides the same
deletion); R57 (int-14k:7 row 5 merged there + p3-delete-engine-refusals-2's CONFLICT - its rows 2/3/4's
admission-memory-refusal waits land here and at R53/R55 - + check-longctx-one-token's CONFLICT); R53/R55
(takeover:14 + batch-primary:3; p3qe-2's risk); R32/R76/R77 (the mp4/metal-slot/onemode CONFLICT trio +
port-park:11/11 + batch-logit-bias:3 + takeover:29); R33/R14/R15/R28/R60/R29/R39 (the EP group's holder
work + qwen4-ep-build's R28:7); R42 (p125r-save-swap CONFLICT + port-park:10 + batch-primary:3 + p3qe-2's
risk); R47 (f10 CONFLICT); R50/R76/R77 (onemode CONFLICT); R60 (cuda-batch-penalties CONFLICT + qwen4:4);
R52 (port-lookup-drafter-skip CONFLICT + takeover:35); R91 (port-strata-c1-drafting CONFLICT); R05/R28
(p3qe-2's row-1 env read + qwen4:2/7).

Clean zones (zero across all 51 tips, CLEAN branches): R02, R03, R06, R07, R08, R09, R13, R16, R17, R18,
R19, R20, R21, R22, R23, R24, R25, R35, R37, R38, R44, R47, R48, R49, R50, R51, R56, R59, R61, R63, R66,
R68, R69, R70, R74, R79, R83, R84, R87, R88, R91 - 41 regions, + R04/R11/R12 fully moved. Caveats: the 20
CONFLICT branches' spans are unknown, and these cells are targeted by them - R47 (f10), R50/R76/R77
(onemode), R91 (port-strata-c1, likely), R52 (port-lookup), R67/R69/R70 (slot-cvec-honour - the cvec
consumption + the adm_parse reads), R42 (p125r), R53/R55/R57 (p3qe-2), R05/R28 (p3qe-2 row 1).
R16/R41/R59/R67/R71/R72 are moved/moving anyway (the unit 14-19 branches). The genuinely available clean
surface this pass: R44, R66, R49, R74, R83 (after R42), R37 (device), R06/R03 (micro-leaves), R51/R17 (the
two split structs), R68 (behind R17's Q1), R59's remainder (unit 18's F2 barrier), and the device-heavy
R23/R25/R34/R48/R81/R82/R87/R88/R89/R91.

Tip-drift robustness: four tips moved during this pass - unit-16's (b65caef74 -> 3fc99a8ec, the R72 move
landed; section 1), unit-19's (b688b9a3a -> bee9be192, the review landed, the code unchanged),
q1-batch-logit-bias's (12b22d827 -> 1c0a75fca, a report commit - no generate.cpp change) and
q1-p3-delete-engine-refusals-2's (556706e20 -> 9f072b7ec, the review - no generate.cpp change); the
scan's spans hold for all four. The conclusions are robust: int-14k is the integrator, and its spans are
the unit-13/p3-qe-row-5/gate-plan convergence described above.

## 6. The survey (what was struck, and why - every candidate read before the choice; line numbers current)

| candidate | struck because |
|---|---|
| R47 (serve/, stdin reader) | q1-f10-parallel-restores (CONFLICT) edits the stdin reader's prefetch; M6 waits for f10 (map-3's strike holds) |
| R50 (serve/, vram_command/slot_turbo) | q1-onemode-review-a (CONFLICT) edits the wait_commit site inside it (holds) |
| R64/R65 (conv/ persist/takeover; experts/+exec/ refill) | q1-takeover-dead-code deletes the inert SAGUARO_SLOT_TAKEOVER machinery here (R64:129, R65:81 - tip d3b29a377, spans unchanged); q1-slot-cvec-honour's CONFLICT rides the same deletion (holds) |
| R54/R78 (give-way; pregrow) | takeover-dead-code (R54:54, R78:47) + port-park:1 (holds) |
| R42 (conv/, the state half) | p125r-save-swap (CONFLICT, session_log_capture's site) + port-park:10 + batch-primary:3 + p3qe-2's risk; int-14i/turn-save merged (map-3's strike partly lifted, the CONFLICT holds); R83 waits for it anyway (TurnHold) |
| R76/R77 (the serve loop; the solo path) | onemode CONFLICT + takeover:29 + port-park:11/11 + batch-logit-bias:3 (holds; heavier than map-3) |
| R60 (sample/+experts/+spec/, the verifier) | qwen4:4 + cuda-batch-penalties (CONFLICT, the verifier's batch sampling - ported to the batch-logit-bias base as port-cuda-batch-penalties-14) (holds) |
| R14/R15 (exec/, Drive) | qwen4-ep-build + card-ep:8 each (the STAGE_SERVE holder guards) - R16 (the seat beside them) moved as unit 17, they are not (holds) |
| R62 pump/pipe_drain | device (pump's device_sync stays - map-3's strike) + batch-logit-bias:4 (new) (holds, heavier) |
| R63/R61/R38 remainders | unit-7/4's strikes hold: device via the OnDevice/device_sync chains (re-verified: R63 dev=11, R38 dev=32) |
| R31 remainders | unit-7's strikes hold: slot_drop is device; the env IIFEs are config/'s (P6's); bslot_ss feeds R81's hash_slot, which device_syncs; + batch-primary:3 (new) |
| R81 the snapshot hash/diff | collision-light (batch-primary:4) but device (hash_slot reads bslot_ss + OnDevice + device_sync()) - the chain above (holds) |
| R34/R48/R88 (sample/) | device (dev 38/23/5 - unit-7's "sample/ is exhausted of device-free slices" stands; R88's logits allocation is a cudaMalloc) + int-14k:1 (R34) |
| R37/R46/R89/R33/R23/R25/R87 (experts/, exec/, model/) | collision-free or light but device-dominant (dev 40/44/31/97/28/29/25): GPU-owed units for later waves; R46 also carries int-14k:3 + mp5's adapt() CONFLICT; R89 carries p125p:2 + int-14k:1 (holds) |
| R91 (spec/, the lookahead setup) | collision-free, but q1-port-strata-c1-drafting (CONFLICT) wires the SuffixDrafter's consensus lookup - the drafter setup is its territory; coordinate before any spec/ unit (holds) |
| R40/R45 (spec/) | mac-arena:3 + int-14k:1 + batch-primary:1 (R40); int-14k:1 (R45) - light but real, and the M8 slice wants R69's draft half first (holds) |
| R69/R70 (sched/, the admission state + prep) | zero across the CLEAN tips, but q1-slot-cvec-honour (CONFLICT) targets them - the cvec consumption lands at R69/R70 (its hunks 22149-22775 at its coords); coordinate with that branch's landing first (new strike) |
| R73 (sched/, the piece queue) | batch-logit-bias:3 (new) + the 883-line mix; "after R67/R71's seams" - unit 16 left adm_multi_run's body here; successor, not in the six |
| R72 (serve/, the read-beat) | unit 16's - the move landed mid-pass (3fc99a8ec), unreviewed; batch-logit-bias:3 + slot-cvec-honour target it |
| R59's remainder (yarn_fit/slot_yarn/yarn_trim) | unit 18's F2 (the manager accepted the partial): the review verified the wider scope infeasible as a move-only unit - Give/GpuStage/BSlot/GrowWait/slot_end/elastic_idle name main()-owned types; the barriers are R17/R51/R54 (new strike) |
| R68 (model/, the stage_prefill seam) | 33 lines, collision-free, dev=2 - but behind R17's Q1 (map-3's deferral stands) |
| R79 (sched/, give_way) | M15's give-way holds (map-3's section 8 does not count it for sched/) |
| R83 (conv/, to_write) | zero, but "after R42's state half" (TurnHold) - R42 blocked (holds) |
| R05/R85/R10/R27/R28 (config/, app/) | the collision magnets (qwen4 R05:2/R28:7, gate-plan/int-14k R85:2/R10:2/R27:24, f4, p3qe-2's row-1 CONFLICT at R05/R28); M1 stays blocked behind P6; only R09+R13 (71 lines) are clean - micro-leaves, P6's call (holds) |
| R02/R03/R06/R07 (gpu/, mem/) | collision-free micro-leaves - R03 is cudaMemGetInfo (device-typed), R02/R07 are gpu/ (not among the plan's ten target dirs), R06 (72, dev=13) is the mem/ micro-leaf available to any unit (holds; R06 named as the six's first successor) |
| R17 GpuStage / R51 BSlot | the two split structs (map 4.1): splitting them is a CHANGE, not a move - the map's Q1 still open; R51 is collision-free and device-free (dev=0) - the natural next big barrier, but not a move-only unit (holds) |
| R43 (conv/+serve/, park state + read-beat) | NOT struck - unit 25, scoped to the park half; the rhb half stays (the split decision, unit 18's precedent); the 1-line collision + the park-stage0 CONFLICT flag documented (map-3's #1 successor, kept last of the six on the flag) |
| R44/R66/R49/R74/R80 | NOT struck - units 22/21/23/20/24 (zero or one line, device-light, no CONFLICT targeting) |

## 7. The next six units, ranked (lowest-collision first)

All six are collision-free or one-line across all 51 active tips at current tips; five of the six are not
targeted by any CONFLICT branch, and unit 25's one line is (the park-stage0-device original - flagged; its
clean -14 re-port is the in-tree report). Within that they rank by device dependence, then barrier value,
then size. House conventions: one unit per commit; moves separate from changes; state structs hold main()'s
locals by reference (the unit-5/6/7/12/13/15/19 pattern); namespaces follow the tree's (strata::sched,
strata::conv, strata::mem, strata::serve - the unit-8/9/11/12/13/14/15/17/19 pattern); each move's env
reads land in the unit's .cpp under src/ (section 7.1's C5 rule - never in an include/ header, the unit-9
lesson); the CUDA-typed host surface (device_sync/OnDevice/cudaGetDevice/routed_cudaMalloc - zero `<<<` in
all six regions, verified) rides the engine's compat guards under unit 10/19's precedent, with the G0 on
the card owed after each move.

Prefer-units-that-finish-a-dir: map-3's section 8 counts, updated after 14-19 - conv/ 4-6 left, mem/ 5-6,
sched/ 4-5, spec/ 3-4, serve/ 2-3, sample/ 3, model/ 3-4, exec/ 2-3, experts/ 3-4, platform/ 1-2, gpu/
1-2, config/ 1-2, app/ 1. No dir finishes with any six; the six below take the three dirs with the most
clean surface - conv/ x3 (R44, R80, R43's park half), mem/ x2 (R66, R49), sched/ x1 (R74) - and leave
serve/, spec/, sample/, exec/, experts/, platform/, gpu/, config/ to the CONFLICT-branch and device gates
(section 6).

### 7.1 The expected conflicts between the six (so they can run in parallel on one base)

The six touch disjoint regions (R43/R44 share the 14222-14223 cut line - adjacent, keep-both); everything
below is convergence, not semantic overlap - the keep-both/keep-all class the unit-8/9/11/12/13/14/15/17/18/19
reviews already characterized, except C6:

- C1 generate.cpp's include slot (~:52, after the chunk_plan.hpp seat where units 14/17/19 seated theirs;
  units 18/16's header-only seats beside ../conv/checkpoint.hpp at ~:254): each of the six adds one include
  line (the .hpp/.cpp pairs) - one conflict region each at integration, keep-both (the unit-8/9/11/14
  pattern, verified in int-14h/int-14i/int-14k).
- C2 tools/gen_region_map.py's MOVED dict (:256-271): five appended entries (R74, R44, R66, R49, R80) -
  keep-all (the unit-7/8/14/15/17/19 append-after-R21 precedent). R43's entry depends on the split
  scoping: the park-state half moves but the rhb_print anchor stays in generate.cpp if the rhb half stays -
  no entry then (the R20/R72 precedents); an entry only if the whole region moves.
- C3 engines/qfn/CMakeLists.txt: the add_library blocks + the strata link line. Units 21/24/25 add files to
  strata_conv (unit 14's library), units 22/23 to strata_mem (unit 12's), unit 20 to strata_sched (unit
  19's branch creates the sched/ seat) - adjacent-line convergence, keep-both (the unit-15/16 C7 pattern:
  two units adding to the same library seat simultaneously).
- C4 engines/qfn/metal/CMakeLists.txt's host-source list (~:150): every unit adding a .cpp under src/ must
  seat it for the Metal strata target too - one line each, same slot, keep-both (the int-14h 39669772d /
  int-14i 3fb394dc5 lessons; units 14-19 all seated theirs).
- C5 config/env_reads_allow.txt: units 21/22/23/24 move (file, name) pairs - SAGUARO_CACHE_ROOT_RUN +
  SAGUARO_TRACE (the R44 reads; the (generate.cpp, SAGUARO_TRACE) pair STAYS - mem_mark's read at :1897
  remains); SAGUARO_LEND_LAND_PENDING + SAGUARO_READ_YIELD{,_AHEAD,_CHUNK,_LINES,_STARVE_S} +
  SAGUARO_SLOT_ADMIT_MULTI (the R66 reads - unit 19 left the (generate.cpp, SAGUARO_SLOT_ADMIT_MULTI) pair
  for the cy_on read at :21556; after unit 21 generate.cpp holds no read of it and the pair leaves the
  ledger entirely); SAGUARO_BURST_BET + SAGUARO_BURST_EDIT + SAGUARO_SPEC_CAL + SAGUARO_SPEC_COST +
  SAGUARO_SPEC_DRAFT_RULE (the R49 reads); SAGUARO_PREFILL_MULTI + SAGUARO_PREFILL_MULTI_TEST (the R80
  reads). Units 20/25 move none (env=0). Regenerate with check_env_ban --write (the unit-12/19 pattern);
  adjacent-line convergence, keep-all. The C5 rule: the reads land in the unit's .cpp under src/, never in
  an include/ header - the names are NEUTRAL-classified in tools/test_repeatable_switches.py (verify each
  entry's scan coverage at the unit's run; a read that leaves src/ for include/ orphans its entry, the
  unit-9 int-14i lesson 664148e76). Unit 16's precedent applies to unit 21's SLOT_ADMIT_MULTI read: an
  indirect read (through a reader function) is invisible to check_env_ban - the R66 reads are direct
  getenvs, so the pair moves.
- C6 the seams on the in-branch units (the map-3 C6 class): unit 20 (R74) consumes unit 15's
  AdmReq/adm_parse (take builds the AdmJob from the parsed line) and unit 19's read_run (adm_run drives the
  read) - run 20 after 15+19 land (the base carries them; map-3: "R74's adm_run consume them"). Unit 22
  (R44) consumes unit 14's ckpt_use (checkpoint_at's save/evict body lines the counters) - run after 14.
  Unit 21 (R66)'s stage_covers/lend_want are consumed by R67's moved code (21951/21956/21965 - unit 15's
  seat binds them through the state/injected readers) - run after 15. Unit 24 (R80) consumes unit 18's
  yarn_move (29071/29090) - run after 18. Unit 25 (R43) consumes unit 14's ParkFrom/park_ss/park_draft -
  run after 14. Every other pair is region-disjoint.
- C7 units 21+24+25 all land under conv/ and units 22+23 under mem/: separate files, but if two land
  simultaneously they add to the same add_library/link seat (C3) - keep-both.

### 7.2 The six

**Unit 20 - sched/ (M10's admission run): R74, current 24773-25055 (283 lines).**
Contents: adm_run (the admission-run wrapper: the Bells doorbell struct, any_busy, window_note), take (the
AdmJob builder over the parsed line), and the region's tail - foreign_host_tick (25046-, the host-pressure
give-back tick paul-oom/host-guarantee added; it straddles the map's R74/R75 cut at 25055 - the unit
re-finds the region by its first and last statements and discloses the seam, unit 19's pattern: take the R74
side or shift the cut, the manager's ratification). State struct: AdmRunState - the references the [&]
captures were (in_lines/adm_stop/the slot state bs, the verifier handles, the loan/piece figures, hbroker/
fp_mu/fp_q for foreign_host_tick), AdmJob main-local so its fields ride decomposed (unit 19's pattern), the
stage_verifier/pipe readers as callables (the unit-13 stage_dev seam). Device: dev=3 - cudaGetDevice
(&adm_main_dev) + two comments; zero `<<<` (verified). Env: none (env=0) - C5 does not engage. Consumes:
unit 15's AdmReq/adm_parse (take) + unit 19's read_run (adm_run) - C6. Makes visible: adm_run - R76's serve
loop consumes it (26006/26210); take's AdmJob feeds R73/R76's queue. GPU owed: the G0 on CUDA/HIP after the
move (the manager's - placement/behavior identity, the unit-13/19 pattern). Collisions: zero across all 51
tips; no CONFLICT branch targets it (paul-oom-followups' R74:3 merged - map-3's strike lifted). Rank 1 -
the lightest device surface of the clean set and the M10 admission move map-3 sequenced behind R67/R71's
seams (now landed/in-branch).

**Unit 21 - mem/ (the loans): R66, current 21348-21649 (302 lines).**
Contents: lend_want (the segment's need, capped by the chunk - the #340 split_small path), stage_covers (a
participant's K/V staging covers reads reaching `reach`), lend (the loan: the relayout, the device_slot
staging, the error lines), LendTime, and the region's cy_on/READ_YIELD statics (21550-21575 - the
queued-read piece sizing). State struct: LoanState - the references (o.prefill_chunk/prefill_head_alias,
the prompt path p/sp, the slot state, eslot_dev, the cy_* atomics). Device: dev=9 - the OnDevice guards +
relayout/device_slot (host-side API) + the CUDA%d error strings; zero `<<<` (verified). Env: the seven
names move with the unit (C5 - SAGUARO_LEND_LAND_PENDING :21389, SAGUARO_SLOT_ADMIT_MULTI :21556,
SAGUARO_READ_YIELD{,_CHUNK,_AHEAD,_LINES,_STARVE_S}); the (generate.cpp, SAGUARO_SLOT_ADMIT_MULTI) pair
leaves the ledger entirely after this unit (unit 19 left it for this read; generate.cpp then holds no read
of it). Consumes: the prompt path's relayout (strata::prefill, existing) - no in-branch dependency except
that R67's moved code consumes stage_covers/lend_want (21951/21956/21965 - unit 15's seat binds them), so
run after 15 (C6). Makes visible: lend - R70 (23057), R73 (23993), R81 (29442) consume it;
stage_covers/lend_want - R67's moved code + the successors. GPU owed: the G0 after the move. Collisions:
zero across all 51 tips; no CONFLICT branch targets it. Rank 2 (map-3's rule: device dependence first -
dev=9 is the lightest of the mem/ clean set) - the mem/ dir's loan machinery, the admission loan path's
foundation.

**Unit 22 - conv/ (M7's third slice): R44, current 14222-14494 (273 lines).**
Contents: checkpoint_at with its save/evict body (the turn checkpoint's capture + the RAM/disk write),
nonfinite_hit, imgs_below, gpu_sync_ok, main_writers, ReqTimes + the lap/old helpers. State struct:
CheckpointAtState - the references (o's checkpoint fields, the session/ss, the stages, the writers,
ckpt_usage from unit 14's SessionIdentityState, the conversations cache), unit 14's pattern (the state
mutable where the counters ride). Device: dev=11 - the device_sync/cudaGetErrorString/OnDevice surface
(host-side sync; zero `<<<` verified) - unit 19's precedent class. Env: SAGUARO_CACHE_ROOT_RUN (:14416) +
SAGUARO_TRACE (:14254) move with the unit (C5; the (generate.cpp, SAGUARO_TRACE) pair stays - mem_mark's
read at :1897 remains). Consumes: unit 14's ckpt_use + unit 10's ConvCheckpoint/CheckpointPool - C6. Makes
visible: checkpoint_at - R45's prompt-draft KV path (14566/14568) and R81's snapshot path (29519) consume
it; R42's admit/spill and R75's ckpt_summary consume unit 14's counters beside it. GPU owed: the G0 after
the move. Collisions: zero across all 51 tips; no CONFLICT branch targets it. Rank 3 - map-3's successor
#2 ("R44 (conv/, 273, dev=11, zero)"), the conv/ checkpoint chain's third link (unit 10 -> unit 14 -> this).

**Unit 23 - mem/ (the vision loan): R49, current 16231-16448 (218 lines).**
Contents: vl_mapped, vl_mtp_on, vl_slotf, vl_add, vl_split, relend, fits - the vision-loan sizing (the
per-device loan table over the arena/dense/session bytes; the burst-b2 AIMD bet and the spec-prior knobs
read here). State struct: VisionLoanState - the references (o, g, the stages' wt/dense, native_dense, the
mtp, remote_experts/peers, xcache). Device: dev=16 - cudaDeviceGetPCIBusId + the dev fields (host-side;
zero `<<<` verified). Env: the five names move with the unit (C5 - SAGUARO_BURST_BET :16393,
SAGUARO_BURST_EDIT, SAGUARO_SPEC_CAL :16398, SAGUARO_SPEC_COST, SAGUARO_SPEC_DRAFT_RULE, the region's
read-once statics). Consumes: strata::core's session_bytes + the device report APIs - no in-branch
dependency. Makes visible: relend - R50's vram_command consumes it (16553); the vl_* table feeds the
loan/admission sizing (R66's lend, R69/R70's admission). GPU owed: the G0 after the move. Collisions: zero
across all 51 tips; no CONFLICT branch targets it (M18's gate lifted with p3-vision-loan-engine's merge -
map-3). Rank 4 (device 16 - the heaviest of the zero set, but still host-side only; map-3's successor #5,
"M18's gate lifted").

**Unit 24 - conv/ (the pin + YaRN crossing): R80, current 29030-29199 (170 lines).**
Contents: pin_checkpoint (the request key pin=N's shared-prefix checkpoint over the ConvCheckpoint set),
solo_yarn_rows, yarn_cross (the YaRN rows across the solo path - calls unit 18's yarn_move at
29071/29090 + qsa_rope_yarn_fit), ctx, merge_from, prefill_multi_test (the SAGUARO_PREFILL_MULTI arm),
PleScope. State struct: PinCheckpointState - the references (the slot's checks, mtp, the sessions, o's
prefill-multi fields). Device: dev=5 - the routed_cudaMalloc PLE-scratch allocation (mem_route's host
wrapper) + the OnDevice guard; zero `<<<` (verified). Env: SAGUARO_PREFILL_MULTI (:29156) +
SAGUARO_PREFILL_MULTI_TEST (:29157) move with the unit (C5). Consumes: unit 18's yarn_move (C6 - run after
18) + unit 10's ConvCheckpoint + strata::core's qsa_rope_yarn_*. Makes visible: pin_checkpoint/yarn_cross -
R83's to_write + the solo path consume them. Collisions: one line - q1-batch-primary-device:1 (29175, the
PFMULTI PLE scratch's card selection through eslot_dev - CLEAN; keep-both at integration, the branch's one
line rides the moved code). No CONFLICT branch targets it. Rank 5 (one line; dev=5 light; conv/ dir
completion).

**Unit 25 - conv/ (M7's park-state half): R43, current 14065-14223 (159 lines) - scoped: the park-state
half moves, the rhb half stays.**
Contents: live_from_checks, park_current, the pp_* timers (pp_host_point/pp_run_begin/pp_run_end/
pp_running_ms/pp_stage_ms) - the conversation's park state (the map's conv/ half). The rhb_print/rhb_solo/
rhb_solo_piece lambdas (the serve/ line-protocol half - map-3's split decision, "like R68's") STAY in
main(): the unit is scoped to the conv/ half (unit 18's partial precedent, the manager accepted that shape
for R59); the rhb half is a successor serve/ unit when f10-parallel-restores lands (M6). State struct:
ParkStateState - the references (conversations, the slot state, ss/stages, the pp timers' clock,
cvec_cached/loop_key_cached). Device: dev=1 - the OnDevice guard over the checkpoint_restore loop
(host-side; zero `<<<` verified). Env: none (env=0). Consumes: unit 14's ParkFrom/park_ss/park_draft - C6
(run after 14). Makes visible: park_current - R77's conversation fetch/restore consumes it (27404/27425/
27431); live_from_checks - R83's to_write consumes it (30723). GPU owed: the G0 after the move.
Collisions: one line - q1-port-park-stage0-device-14:1 (14075, the stage-0 card selection inside the
conversation-restore's checkpoint_restore loop - CLEAN; keep-both) + the FLAG: the original
q1-park-stage0-device (CONFLICT, 1cea037ee) carries the same step-2 edit - the manager picks the port (the
in-tree clean report) and the flag clears when it lands; re-verify at merge (map-3's mp5 pattern). The
split scoping is the manager's call (open question 5). Rank 6 (one line + the CONFLICT flag + the split
decision - map-3's successor #1, kept last of the six on the flag; map-3's barrier-value case: the
park-state half feeds R42's admit/spill and R75's park_tick).

Successors (not in the six), in the order the landscape supports: R06 (mem/, 72, dev=13, zero - the
pin_blobs micro-leaf, available to any unit), R36 (mem/, 239, dev=20, port-hip-kv-graphs:2 - the elastic
K/V), R58 (conv/, 106, dev=14, batch-primary:1 - copy_from_slot/copy_slot_into; device_sync/OnDevice
host-side, zero `<<<`), R73 (sched/, 883, dev=13, batch-logit-bias:3 - after R67/R71's seams land; unit 16
left adm_multi_run's body here), R69/R70 (sched/, 718/520, dev=9/19, zero CLEAN cells - but
slot-cvec-honour's CONFLICT targets them (the cvec consumption); coordinate with that branch's landing
first), R83 (conv/, 524, dev=16, zero - after R42's TurnHold), R42 (conv/, 792 - after p125r + park-stage0
+ batch-primary land; int-14i/turn-save merged), R51 (BSlot - the big barrier, a change not a move, the
map's Q1), R17 (GpuStage - the split decision), R45/R40 (spec/, int-14k:1 + mac-arena:3 + batch-primary:1
- light but real), then the device-heavy tail (R33/R37/R46/R89/R23/R25/R87/R34/R48/R88/R62/R81/R82 -
GPU-owed waves) and the CONFLICT-blocked serve/ surface (R47+R52, R76 shell).

## 8. What is left of main(), and the realistic unit count

- main() at this base: 2796-32367 = 29,572 lines. As if units 14-19 are merged (unit 16's move included,
  section 1): 2685-31449 = 28,765 lines.
- The map's 64 main-internal regions (R27-R84 + R86-R91) carry 29,442 lines at this base (the sum, the
  overlapping cuts counted twice - R14/R15, R18-R22, R43/R44); the 24 pre-main regions (R01-R26 + R85, less
  the fully-moved R04/R11/R12) carry 3,191.
- Units 1-19 have moved, out of main(): R35's 289 (unit 12) + the unit 14-19 deltas' in-main part (R41's
  153 + R67's 298 + R72's 123 + R59's 31 + R71's 202 = 807) = ~1,096; and out of the anonymous namespace:
  R04/R11/R12/R18/R19 + unit 9's R08/R20/R21-obs + R22/R24 (~1,850, map-3's count) + unit 17's R16 (~130)
  = ~1,980. main() is still ~96% itself: of the 28,765 lines it will hold after 14-19, the six above take
  ~1,405 (R74 283 + R66 302 + R44 273 + R49 218 + R80 170 + R43 159), and ~27,360 remain inside main().
- P4 item 1's exit is main.cpp ~100-200 lines (the first map's quote of PLAN-migration). So ~27K lines
  still have to move.
- Realistic count: the remaining regions group by target unit as - conv/ 4-6 (R42, R51 split, R58, R64
  after the takeover deletion, R77 state half, R81, R82, R83), mem/ 3-4 (R03, R06, R53, R54, R56, R75,
  R90), sched/ 4-5 (R61/R63 remainders, R62, R73, R55, R57, R36, R78, R69/R70), spec/ 3-4 (R40, R45, R60
  verdicts, R69 draft half, R84 draft_next, R91), serve/ 2-3 (R47+R52, R76 shell, R43's rhb half), model/
  3-4 (R29, R39 weight half, R68, R70 read half, R87, R88 head half), exec/ 2-3 (R14, R15, R23, R39 p2p
  half, R65, R86), experts/ 3-4 (R33, R37, R46, R65 refill half, R89, R91 hit half), sample/ 3 (R34, R48,
  R60 verifier, R88), platform/ 1-2 (R25, R86 NUMA half), gpu/ 1-2 (R02, R07, R26), config/ 1-2 (R05, R09,
  R13, R85 - P6's), app/ 1 (R27, R10, R84 shell - M21, last). That is ~33-43 more units at the sizes this
  pass has been moving (106-883 lines, median ~280), on top of the 19 done or running - so ~52-62 units
  for all of P4 item 1, with the device-heavy tail (R33/R37/R46/R89/R23/R25/R87/R34/R48/R88/R62/R81/R82)
  carrying the manager's card gates and the 20 CONFLICT branches resolved ahead of the zones they sit on.

## 9. Tests run and their results

- `tools/gen_region_map.py --check` (the default file - generate.cpp): rc=0 - every anchor resolves; the
  12 MOVED regions resolve at their new homes; `--json` written to scratch/p4map4/regionmap_current.json.
  The `--file` quirk (section 3): a relative --file path breaks the MOVED fallback (12 anchors report
  MISSING); recorded as open question 9. (The plan names this check; it passes at the base with no code
  changes.)
- The CPU build: `cmake -S engines/qfn -B scratch/build-cpu -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_BUILD_TESTS=ON` (cache verified: SAGUARO_ENABLE_CUDA=OFF, SAGUARO_ENABLE_HIP=OFF) rc=0, then
  `cmake --build scratch/build-cpu -j 32` rc=0 - 155 targets built, zero warnings, zero errors
  (scratch/p4map4/cpu_build.log). generate.cpp is GPU-gated (the strata executable at
  engines/qfn/CMakeLists.txt:804 - unit 15's review names it), so the CPU build does not compile it; the
  HIP syntax check below and the units' CUDA sm_75 builds cover that TU. No test modules are named by the
  plan, so ctest was not run (map-3's precedent); no engine, no GPU binary, no nvidia-smi.
- The HIP syntax check, the preamble's command run as written: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j
  16` - rc=0, "97 of 97 HIP compiles clean for gfx1201" (scratch/p4map4/hip_check.log; the 91->97 vs unit
  19's run is the nc-n0-4/5 merge's models/ .cu files entering the scan - int-14j's own commit 62da47290
  names the models/ scan). The preamble says never defer it; run here per the preamble (unit 19's precedent:
  the toolchain trees the plan names are on this box).
- The re-anchoring verification (section 3): the tool's anchors vs the mapped ranges - all inside (79
  checked); the three sanity anchors (int main, serve loop, file end) exact.
- The branch scan + 51 merge simulations (sections 3, 5): scratch/p4map4/scan_branches.sh (83 refs, 58
  unique tips), simulate.py (20 CONFLICT / 17 CLEAN-nochange / 14 CLEAN-with-spans), collision_union.py
  (the per-region union at map-3's convention).
- No code was edited, so nothing else needed running.

## 10. GPU work left to the manager (listed, not run)

- Unit 19 (R71, the ReadPipeline's read/run): the G0 on CUDA/HIP after the move - the map's, the only
  non-empty list of 14-19; unit 19's review (bee9be192) confirms it stands, plus its open questions (the
  seam's ratification, the accessor timing).
- Units 20-25's G0s when they run: R74's cudaGetDevice, R66's relayout/OnDevice, R44's device_sync, R49's
  cudaDeviceGetPCIBusId, R80's routed_cudaMalloc, R43's OnDevice - all host-side surfaces (zero `<<<` in
  the six regions, verified), the unit-10/19 precedent class; placement/behavior identity on the card after
  each move.
- Unit 16: the move landed mid-pass (3fc99a8ec) - its report, the suites, the CUDA sm_75 build and the HIP
  check "follow in the report's run" per the commit; the review has not run. Its on-card G0 joins the list
  with the others.
- Unit 13's standing G1 (the on-card split-plan identity after R30's move - merged in int-14k) and unit 9's
  standing list (the HIP gfx906/gfx1201 hipcc builds, Metal/macOS, Windows clang-cl, the SAGUARO_QFN=ON
  parent build) - unchanged.
- The CUDA sm_75 build of any unit adding a .cpp under src/ (the house compile check - reachable here: nvcc
  13.1, the unit-15/17/19 runs + int-14k's; the preamble names the flag).
- The 20 CONFLICT branches need the manager's merge decisions when their jobs land (section 5's notes: the
  1.3.x release line, the beta.4/5 integration lines, f10, p125r, onemode, the p3-qe pair, the two port-*
  branches, metal-slot-draft-null, mp4/mp5, slot-cvec-honour, park-stage0-device's original-vs-port).
- batch-logit-bias (+ the mac variant) and slot-cvec-honour vs units 15/16: the logit_bias=/cvec= key
  edits at R67/R72 (and the cvec consumption at R69/R70) must re-apply onto admission_parse.hpp/read_beat.hpp
  (or conflict at integration) - the ordering is the manager's (section 11's Q4).
- The on-card runs of the six units' moves + the int-14k tree (its report's owed list stands).

## 11. Open questions

1. R17 `GpuStage` (1870-1893, 24 lines, collision-free): the first map's Q1 is still open - move the type
   wholesale (unblocking R68, R29, R39, R87) or wait for the 4.2 split across model/+experts/+exec? Unit
   19's ReadRunState carried the stage_dev callable (the unit-13 seam) and unit 14's SessionIdentityState
   the stage_ss callable + n_stages - the reach-through pattern works; the question gates the successors,
   not the six.
2. Unit 16: the move landed mid-pass (3fc99a8ec) but is unreviewed - its report/checks/review are pending;
   R72's line numbers taken here (23643-23889 at this base; the branch moved at its own coords, first hunk
   23246-23393) are recorded per the plan. When its review lands, re-check the seam (the adm_multi_run body
   stays as R73; the MOVED dict needs no R72 entry - the anchor stays).
3. Unit 19's review nits (N1-N6) + the seam/accessor ratification - the manager's (the review's
   open-questions list stands).
4. batch-logit-bias (+ q1-mac-batch-logit-bias) and q1-slot-cvec-honour vs units 15/16: the branches edit
   the very code units 15/16 moved (AdmReq.bias/bias_err + adm_parse's logit_bias= key; AdmReq.cvec + the
   parse; the slot_bias_set calls at R72; the cvec consumption at R69/R70). Unit 15 landed first (reviewed)
   - at integration the branches' edits re-apply onto admission_parse.hpp/read_beat.hpp (the state structs'
   fields grow) or conflict there. The ordering (branches re-based on the moved headers, vs the headers
   amended first) is the manager's call; map-3's C6 precedent (15 before 16) does not cover it.
5. R43's split scoping (unit 25): the park-state half (conv/) moves, the rhb_print half (serve/ line
   protocol) stays - the manager ratifies the scope (unit 18's partial precedent) or re-scopes; and the
   park-stage0-device original (CONFLICT) vs the -14 port (CLEAN): the port is the in-tree clean report -
   confirm it lands and the flag clears.
6. Base for the six: int-14j + units 14-19 as-if (this report) or q1-int-14k (the descendant carrying unit
   13 + p3-qe row 5 + gate-plan-precheck)? Recommendation: int-14k (or its landing) - the six's regions are
   disjoint from int-14k's changes (R30/R57/R27/R01/R85/R10/R26/R86/R33/R34/R40/R45/R46/R89), so the rebase
   is C1/C3 convergence only, and R30's move + the row-5 refusal words are already landed there.
7. R51 `BSlot` (16569-16665, 97 lines, dev=0, collision-free): the big barrier (conv::Record + sched::Row,
   map 4.1). A split is a change, not a move - its own commit after the move, touching every capturing
   region. When? It gates R77's state half and R83's TurnHold chain.
8. The 1.3.x residue (rel13x-fwd, rel-1312-rc1/final, int-1312d/e): outside the 1.4 active set. If that
   line revives, re-run the scan (scratch/p4map4/scan_branches.sh + simulate.py are the record).
9. The gen_region_map --file quirk (section 3): the MOVED fallback compares `path == DEFAULT_FILE`
   (absolute) - a relative --file path silently skips it (12 anchors report MISSING). A tool fix (resolve
   the path before comparing) is the manager's call; recorded so the next map's check command is right.
10. kAutoLendPct (map-3's Q7) - resolved, not re-asked (map-3's record stands).

## 12. Rules checked / constraints honoured

- CPU-only: no GPU binary, no engine run, no nvidia-smi. The CPU build configured and built with CUDA/HIP
  OFF (cache verified). The HIP syntax check is a compile-only syntax check (no GPU run), run as written per
  the preamble - the two toolchain trees it names are the only paths outside the worktree read (the unit-19
  precedent). Unattended: no questions asked.
- Stayed in the worktree: every artifact is under scratch/ or is this report; no path outside it read,
  listed or written beyond the preamble's own HIP command's trees. Relative paths only; no `cd`, no `cd ..`.
- No `git stash`, no `pkill -f`/`pgrep -f`, no sub-agents, no push.
- Named paths only for `git add` (this report, force-added per the house pattern - the shared exclude names
  it); never `git add -A`. No attribution lines; plain commit message.
- serve/qfn_engine.py untouched (no code was edited at all). The plan names no test modules; the checks the
  plan + the preamble name (gen_region_map --check, the CPU build, the HIP syntax check) were run, one at a
  time.
- Commit structure: the plan has no numbered steps; the deliverable is this one report, committed once (the
  map-2/map-3 precedent).